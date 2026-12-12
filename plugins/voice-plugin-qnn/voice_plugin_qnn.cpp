// Native Qualcomm QNN HTP Accelerator Plugin for Bellbird Voice Engine.
// Implements the frozen 6-function C-ABI declared in `voice_accel_plugin.h`
// using ONNX Runtime QNN EP with strict `session.disable_cpu_ep_fallback = 1`.

#include "voice_accel_plugin.h"

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_run_options_config_keys.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_PLUGIN_EXPORT
#endif

namespace {

constexpr size_t kPatchSize = 4;
constexpr size_t kFeatDim = 64;
constexpr size_t kPatchElems = kPatchSize * kFeatDim;  // 256
constexpr size_t kHiddenDim = 1024;
constexpr size_t kMuElems = 2 * kHiddenDim;            // 2048
constexpr size_t kVelElems = 2 * kPatchElems;          // 512
constexpr double kPi = 3.14159265358979323846;

constexpr const char* kInputNames[5] = {
    "x_in",
    "mu_in",
    "cond_in",
    "sin_t",
    "sin_dt",
};
constexpr const char* kOutputNames[1] = {
    "vel_out",
};

thread_local std::string g_last_error;

void set_global_error(const std::string& msg) {
    g_last_error = msg;
}

bool file_readable(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(path.c_str(), R_OK) == 0;
}

bool file_nonempty(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

void configure_adsp_env(const std::string& runtime_dir) {
    std::string adsp = runtime_dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
    ::setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
}

// Map Qualcomm Linux soc_id (when readable) to preferred Hexagon HTP arch.
// Returns 0 if unknown or unreadable.
uint16_t detect_soc_preferred_arch() {
    std::ifstream f("/sys/devices/soc0/soc_id");
    int soc_id = 0;
    if (!(f >> soc_id)) return 0;
    switch (soc_id) {
        case 457:  // SM8450 (8 Gen 1)
        case 530:  // SM8475 (8+ Gen 1 / K60)
        case 531:  // SM8475P
            return 69;
        case 519:  // SM8550 (8 Gen 2)
        case 536:
            return 73;
        case 557:  // SM8650 (8 Gen 3)
        case 603:
            return 75;
        case 618:  // SM8750 (8 Elite / Xiaomi 15)
        case 639:
            return 79;
        case 660:  // SM8850 (8 Elite Gen 5)
            return 81;
        default:
            return 0;
    }
}

bool has_htp_arch_libs(const std::string& runtime_dir, uint16_t arch) {
    char stub[64];
    char skel[64];
    std::snprintf(stub, sizeof(stub), "libQnnHtpV%uStub.so", static_cast<unsigned>(arch));
    std::snprintf(skel, sizeof(skel), "libQnnHtpV%uSkel.so", static_cast<unsigned>(arch));
    return file_readable(join_path(runtime_dir, stub)) && file_readable(join_path(runtime_dir, skel));
}

uint16_t detect_runtime_htp_arch(const std::string& runtime_dir) {
    uint16_t soc_arch = detect_soc_preferred_arch();
    if (soc_arch != 0 && has_htp_arch_libs(runtime_dir, soc_arch)) {
        return soc_arch;
    }
    static constexpr uint16_t kSupportedArches[] = {81, 79, 75, 73, 69};
    for (uint16_t arch : kSupportedArches) {
        if (has_htp_arch_libs(runtime_dir, arch)) {
            return arch;
        }
    }
    return 0;
}

std::string hex_fingerprint(const uint8_t fp[16]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (size_t i = 0; i < 16; ++i) {
        out[2 * i] = kHex[(fp[i] >> 4) & 0x0F];
        out[2 * i + 1] = kHex[fp[i] & 0x0F];
    }
    return out;
}

// Resolves QNN HTP performance mode string.
// Priority: VOICE_QNN_PERF env var > params->perf_hint > "sustained_high_performance".
const char* resolve_perf_mode(uint32_t perf_hint, std::string* env_storage) {
    if (const char* env = std::getenv("VOICE_QNN_PERF")) {
        if (env[0] != '\0') {
            if (env_storage != nullptr) {
                *env_storage = env;
                return env_storage->c_str();
            }
            return env;
        }
    }
    switch (perf_hint) {
        case VOICE_PERF_BURST:
            return "burst";
        case VOICE_PERF_SUSTAINED:
            return "sustained_high_performance";
        case VOICE_PERF_BALANCED:
            return "balanced";
        case VOICE_PERF_ECO:
            return "low_balanced";
        default:
            return "sustained_high_performance";
    }
}

Ort::Env& get_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "voice_plugin_qnn");
    return env;
}

// Matches local_dit_v2.py SinusoidalPosEmb & Rust voxcpm15.rs sinusoidal_pos_emb to <1e-6.
void sinusoidal_pos_emb(float t, size_t dim, float scale, float* out) {
    const size_t half = dim / 2;
    const double step = std::log(10000.0) / static_cast<double>(half - 1);
    const double st = static_cast<double>(scale) * static_cast<double>(t);
    for (size_t i = 0; i < half; ++i) {
        const double arg = st * std::exp(-static_cast<double>(i) * step);
        out[i] = static_cast<float>(std::sin(arg));
        out[half + i] = static_cast<float>(std::cos(arg));
    }
}

size_t tensor_numel(uint32_t rank, const uint32_t dims[4]) {
    if (rank == 0 || rank > 4) return 0;
    size_t n = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        if (dims[i] == 0) return 0;
        n *= static_cast<size_t>(dims[i]);
    }
    return n;
}

struct QnnPluginHandle {
    std::string runtime_dir;
    std::string model_path;
    std::string last_error;
    uint16_t hexagon_arch = 0;
    std::mutex run_mu;

    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info{nullptr};

    // Pre-allocated static scratch buffers (zero heap allocation in voice_accel_run!)
    std::array<float, kPatchElems> x_buf{};      // [4, 64]
    std::array<float, kMuElems> mu_buf{};        // [2, 1024]
    std::array<float, kPatchElems> cond_buf{};   // [4, 64]
    std::array<float, kHiddenDim> sin_t_buf{};   // [1, 1024]
    std::array<float, kHiddenDim> sin_dt_buf{};  // [1, 1024] (precomputed at dt = 0.0)
    std::array<float, kVelElems> vel_buf{};      // [8, 64]

    std::array<Ort::Value, 5> in_tensors{
        Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr},
        Ort::Value{nullptr}, Ort::Value{nullptr},
    };
    Ort::Value out_tensor{nullptr};
};

int32_t set_handle_error(QnnPluginHandle* h, int32_t code, const std::string& msg) {
    if (h != nullptr) {
        h->last_error = msg;
    }
    set_global_error(msg);
    return code;
}

int32_t probe_internal(const char* runtime_dir, VoiceAccelInfo* out_info, std::string* err_out) {
    if (runtime_dir == nullptr || runtime_dir[0] == '\0' || out_info == nullptr) {
        if (err_out) *err_out = "voice_accel_probe: invalid NULL/empty argument";
        return VOICE_ACCEL_ERR_INVALID;
    }

    std::memset(out_info, 0, sizeof(*out_info));
    const std::string rdir(runtime_dir);

    if (!file_readable(join_path(rdir, "libQnnHtp.so"))) {
        if (err_out) *err_out = "missing libQnnHtp.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }
    if (!file_readable(join_path(rdir, "libQnnSystem.so"))) {
        if (err_out) *err_out = "missing libQnnSystem.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }

    const uint16_t arch = detect_runtime_htp_arch(rdir);
    if (arch == 0) {
        if (err_out) *err_out = "missing matching libQnnHtpV<arch>{Stub,Skel}.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }

    if (::access("/dev/adsprpc-smd", R_OK) != 0) {
        if (err_out) *err_out = "/dev/adsprpc-smd is not accessible (R) on this device";
        return VOICE_ACCEL_ERR_UNSUP;
    }

    uint32_t flags = VOICE_ACCEL_FLAG_BALANCED;
    if (file_readable(join_path(rdir, "libQnnHtpPrepare.so"))) {
        flags |= VOICE_ACCEL_FLAG_PREPARE;
    }

    out_info->abi_version = VOICE_ACCEL_ABI_VERSION;
    out_info->max_batch = 1u;
    out_info->flags = flags;
    out_info->hexagon_arch = arch;
    out_info->reserved = 0u;
    std::snprintf(out_info->backend_name, sizeof(out_info->backend_name),
                  "qnn-htp-v%u", static_cast<unsigned>(arch));
    return VOICE_ACCEL_OK;
}

bool ensure_parent_dir(const std::string& file_path) {
    const auto slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    const std::string dir = file_path.substr(0, slash);
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    return ::mkdir(dir.c_str(), 0755) == 0;
}

}  // namespace

extern "C" {

VOICE_PLUGIN_EXPORT int32_t voice_accel_probe(const char* runtime_dir, VoiceAccelInfo* out_info) {
    std::string err;
    int32_t rc = probe_internal(runtime_dir, out_info, &err);
    if (rc != VOICE_ACCEL_OK) {
        set_global_error(err);
    } else {
        set_global_error("");
    }
    return rc;
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_prepare_cache(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
) {
    if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
        source_path == nullptr || source_path[0] == '\0' ||
        out_ctx_path == nullptr || out_ctx_path[0] == '\0') {
        set_global_error("voice_accel_prepare_cache: invalid NULL/empty argument");
        return VOICE_ACCEL_ERR_INVALID;
    }

    const std::string rdir(runtime_dir);
    const std::string src(source_path);
    const std::string dst(out_ctx_path);

    if (!file_readable(src)) {
        set_global_error("voice_accel_prepare_cache: source graph unreadable: " + src);
        return VOICE_ACCEL_ERR_IO;
    }
    if (!file_readable(join_path(rdir, "libQnnHtp.so")) ||
        !file_readable(join_path(rdir, "libQnnHtpPrepare.so"))) {
        set_global_error("voice_accel_prepare_cache: libQnnHtp.so or libQnnHtpPrepare.so missing in " + rdir);
        return VOICE_ACCEL_ERR_UNSUP;
    }

    ensure_parent_dir(dst);
    configure_adsp_env(rdir);

    const uint32_t clamped_opt = (opt_level == 0u) ? 3u : std::min<uint32_t>(opt_level, 3u);
    const std::string tmp_path = dst + ".tmp." + std::to_string(static_cast<long>(::getpid())) + ".onnx";
    ::unlink(tmp_path.c_str());

    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        opts.AddConfigEntry("ep.context_enable", "1");
        opts.AddConfigEntry("ep.context_embed_mode", "1");
        opts.AddConfigEntry("ep.context_file_path", tmp_path.c_str());

        std::unordered_map<std::string, std::string> qnn_opts;
        qnn_opts["backend_path"] = join_path(rdir, "libQnnHtp.so");
        qnn_opts["htp_performance_mode"] = "sustained_high_performance";
        qnn_opts["htp_graph_finalization_optimization_mode"] = std::to_string(clamped_opt);
        qnn_opts["enable_htp_fp16_precision"] = "1";
        qnn_opts["qnn_context_priority"] = "high";
        opts.AppendExecutionProvider("QNN", qnn_opts);

        {
            Ort::Session compile_sess(get_ort_env(), src.c_str(), opts);
            (void)compile_sess;
        }

        if (!file_nonempty(tmp_path)) {
            ::unlink(tmp_path.c_str());
            set_global_error("voice_accel_prepare_cache: QNN EP did not produce context binary at " + tmp_path);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        if (::rename(tmp_path.c_str(), dst.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            set_global_error("voice_accel_prepare_cache: atomic rename failed to " + dst);
            return VOICE_ACCEL_ERR_IO;
        }

        set_global_error("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        ::unlink(tmp_path.c_str());
        set_global_error(std::string("voice_accel_prepare_cache: ") + e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_open(
    const char*   runtime_dir,
    const char*   cache_dir,
    const uint8_t model_fp[16],
    const char*   subgraph_id,
    void**        out_handle
) {
    if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
        model_fp == nullptr ||
        subgraph_id == nullptr || subgraph_id[0] == '\0' ||
        out_handle == nullptr) {
        set_global_error("voice_accel_open: invalid NULL/empty argument");
        return VOICE_ACCEL_ERR_INVALID;
    }
    *out_handle = nullptr;

    VoiceAccelInfo info{};
    std::string probe_err;
    int32_t prc = probe_internal(runtime_dir, &info, &probe_err);
    if (prc != VOICE_ACCEL_OK) {
        set_global_error(probe_err);
        return prc;
    }

    const std::string rdir(runtime_dir);
    const std::string cdir = (cache_dir != nullptr) ? std::string(cache_dir) : std::string();
    const std::string sg(subgraph_id);
    const std::string fp_hex = hex_fingerprint(model_fp);

    configure_adsp_env(rdir);

    std::string ctx_cache_path;
    if (!cdir.empty()) {
        char fname[256];
        std::snprintf(fname, sizeof(fname), "%s_%s_v%u_v1.qnnctx",
                      fp_hex.c_str(), sg.c_str(), static_cast<unsigned>(info.hexagon_arch));
        ctx_cache_path = join_path(cdir, fname);
    }

    const std::string rt_ctx = join_path(rdir, sg + ".ctx.onnx");
    const std::string rt_onnx = join_path(rdir, sg + ".onnx");
    const std::string cdir_onnx = cdir.empty() ? std::string() : join_path(cdir, sg + ".onnx");

    std::string load_path;
    if (!ctx_cache_path.empty() && file_nonempty(ctx_cache_path)) {
        load_path = ctx_cache_path;
    } else if (file_nonempty(rt_ctx)) {
        load_path = rt_ctx;
    } else {
        std::string src_onnx;
        if (file_nonempty(rt_onnx)) {
            src_onnx = rt_onnx;
        } else if (!cdir_onnx.empty() && file_nonempty(cdir_onnx)) {
            src_onnx = cdir_onnx;
        }

        if (src_onnx.empty()) {
            set_global_error("voice_accel_open: no cached context or source ONNX found for subgraph '" + sg +
                             "' (checked " + ctx_cache_path + ", " + rt_ctx + ", " + rt_onnx + ")");
            return VOICE_ACCEL_ERR_IO;
        }

        if ((info.flags & VOICE_ACCEL_FLAG_PREPARE) == 0u) {
            set_global_error("voice_accel_open: only uncompiled ONNX found (" + src_onnx +
                             ") but libQnnHtpPrepare.so is missing in " + rdir);
            return VOICE_ACCEL_ERR_UNSUP;
        }

        if (!ctx_cache_path.empty()) {
            int32_t crc = voice_accel_prepare_cache(rdir.c_str(), src_onnx.c_str(), ctx_cache_path.c_str(), 3u);
            if (crc != VOICE_ACCEL_OK) {
                return crc;
            }
            load_path = ctx_cache_path;
        } else {
            load_path = src_onnx;
        }
    }

    try {
        auto h = std::make_unique<QnnPluginHandle>();
        h->runtime_dir = rdir;
        h->model_path = load_path;
        h->hexagon_arch = info.hexagon_arch;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");

        std::string perf_env;
        const char* init_perf = resolve_perf_mode(VOICE_PERF_SUSTAINED, &perf_env);

        std::unordered_map<std::string, std::string> qnn_opts;
        qnn_opts["backend_path"] = join_path(rdir, "libQnnHtp.so");
        qnn_opts["htp_performance_mode"] = init_perf;
        qnn_opts["htp_graph_finalization_optimization_mode"] = "3";
        qnn_opts["enable_htp_fp16_precision"] = "1";
        qnn_opts["qnn_context_priority"] = "high";
        opts.AppendExecutionProvider("QNN", qnn_opts);

        h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts);

        // Validate graph signature (5 expected inputs + 1 expected output).
        if (h->session->GetInputCount() != 5 || h->session->GetOutputCount() != 1) {
            set_global_error("voice_accel_open: unexpected graph I/O count (expected 5 inputs, 1 output)");
            return VOICE_ACCEL_ERR_INVALID;
        }

        // Precompute sin_dt once for dt = 0.0 (mean_mode = false).
        sinusoidal_pos_emb(0.0f, kHiddenDim, 1000.0f, h->sin_dt_buf.data());

        // Pre-bind Ort::Value tensors to fixed handle scratch buffers.
        h->mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 2> shape_x{4, 64};
        const std::array<int64_t, 2> shape_mu{2, 1024};
        const std::array<int64_t, 2> shape_cond{4, 64};
        const std::array<int64_t, 2> shape_sin{1, 1024};
        const std::array<int64_t, 2> shape_vel{8, 64};

        h->in_tensors[0] = Ort::Value::CreateTensor<float>(
            h->mem_info, h->x_buf.data(), h->x_buf.size(), shape_x.data(), shape_x.size());
        h->in_tensors[1] = Ort::Value::CreateTensor<float>(
            h->mem_info, h->mu_buf.data(), h->mu_buf.size(), shape_mu.data(), shape_mu.size());
        h->in_tensors[2] = Ort::Value::CreateTensor<float>(
            h->mem_info, h->cond_buf.data(), h->cond_buf.size(), shape_cond.data(), shape_cond.size());
        h->in_tensors[3] = Ort::Value::CreateTensor<float>(
            h->mem_info, h->sin_t_buf.data(), h->sin_t_buf.size(), shape_sin.data(), shape_sin.size());
        h->in_tensors[4] = Ort::Value::CreateTensor<float>(
            h->mem_info, h->sin_dt_buf.data(), h->sin_dt_buf.size(), shape_sin.data(), shape_sin.size());
        h->out_tensor = Ort::Value::CreateTensor<float>(
            h->mem_info, h->vel_buf.data(), h->vel_buf.size(), shape_vel.data(), shape_vel.size());

        *out_handle = h.release();
        set_global_error("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        set_global_error(std::string("voice_accel_open: ") + e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_run(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (handle == nullptr || params == nullptr || inputs == nullptr || outputs == nullptr) {
        set_global_error("voice_accel_run: NULL argument");
        return VOICE_ACCEL_ERR_INVALID;
    }
    auto* h = static_cast<QnnPluginHandle*>(handle);

    if (params->batch_size != 1u) {
        return set_handle_error(h, VOICE_ACCEL_ERR_UNSUP,
                                "voice_accel_run: only batch_size=1 is supported by this static HTP graph");
    }
    if (params->steps == 0u || params->steps > 100u) {
        return set_handle_error(h, VOICE_ACCEL_ERR_INVALID,
                                "voice_accel_run: steps must be in [1, 100]");
    }

    const VoiceTensorIn* t_mu = nullptr;
    const VoiceTensorIn* t_cond = nullptr;
    const VoiceTensorIn* t_noise = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (inputs[i].name == nullptr || inputs[i].data == nullptr) continue;
        if (std::strcmp(inputs[i].name, "mu") == 0) t_mu = &inputs[i];
        else if (std::strcmp(inputs[i].name, "prefix_cond") == 0) t_cond = &inputs[i];
        else if (std::strcmp(inputs[i].name, "init_noise") == 0) t_noise = &inputs[i];
    }

    const VoiceTensorOut* t_out = nullptr;
    for (uint32_t i = 0; i < n_out; ++i) {
        if (outputs[i].name == nullptr || outputs[i].data == nullptr) continue;
        if (std::strcmp(outputs[i].name, "out_patch") == 0) t_out = &outputs[i];
    }

    if (t_mu == nullptr || t_cond == nullptr || t_noise == nullptr || t_out == nullptr) {
        return set_handle_error(h, VOICE_ACCEL_ERR_INVALID,
                                "voice_accel_run: missing required tensor (need mu, prefix_cond, init_noise, out_patch)");
    }
    if (tensor_numel(t_mu->rank, t_mu->dims) != kMuElems ||
        tensor_numel(t_cond->rank, t_cond->dims) != kPatchElems ||
        tensor_numel(t_noise->rank, t_noise->dims) != kPatchElems ||
        tensor_numel(t_out->rank, t_out->dims) != kPatchElems) {
        return set_handle_error(h, VOICE_ACCEL_ERR_INVALID,
                                "voice_accel_run: tensor shape mismatch (expected mu=2048, cond=256, noise=256, out=256)");
    }

    std::lock_guard<std::mutex> lock(h->run_mu);

    std::memcpy(h->mu_buf.data(), t_mu->data, kMuElems * sizeof(float));
    std::memcpy(h->cond_buf.data(), t_cond->data, kPatchElems * sizeof(float));
    std::memcpy(h->x_buf.data(), t_noise->data, kPatchElems * sizeof(float));

    const uint32_t steps = params->steps;
    const bool use_cfg_zero = (params->use_cfg_zero_star != 0u);
    const float cfg_scale = params->cfg_scale;

    // Exact VoxCPM2 Sway time schedule matching crates/voice-models/src/voxcpm15.rs:cfm_sway_t_span
    float t_span[101];
    for (uint32_t k = 0; k <= steps; ++k) {
        const float u = 1.0f - static_cast<float>(k) / static_cast<float>(steps);
        t_span[k] = u + 1.0f * (std::cos(static_cast<float>(kPi * 0.5) * u) - 1.0f + u);
    }
    const uint32_t zero_init_steps = std::max<uint32_t>(
        1u, static_cast<uint32_t>(static_cast<float>(steps + 1u) * 0.04f));

    try {
        Ort::RunOptions run_opts;
        std::string perf_env;
        const char* perf_mode = resolve_perf_mode(params->perf_hint, &perf_env);
        if (perf_mode != nullptr && perf_mode[0] != '\0') {
            run_opts.AddConfigEntry(kOrtRunOptionsConfigQnnPerfMode, perf_mode);
        }

        float t = t_span[0];
        float dt = t_span[0] - t_span[1];

        for (uint32_t step = 1; step <= steps; ++step) {
            if (!(use_cfg_zero && step <= zero_init_steps)) {
                sinusoidal_pos_emb(t, kHiddenDim, 1000.0f, h->sin_t_buf.data());

                h->session->Run(
                    run_opts,
                    kInputNames,
                    h->in_tensors.data(),
                    5,
                    kOutputNames,
                    &h->out_tensor,
                    1);

                const float* pos = h->vel_buf.data();
                const float* neg = h->vel_buf.data() + kPatchElems;

                float st_star = 1.0f;
                if (use_cfg_zero) {
                    double dot = 0.0;
                    double norm2 = 0.0;
                    for (size_t j = 0; j < kPatchElems; ++j) {
                        const double p = static_cast<double>(pos[j]);
                        const double n = static_cast<double>(neg[j]);
                        dot += p * n;
                        norm2 += n * n;
                    }
                    st_star = static_cast<float>(dot / (norm2 + 1e-8));
                }

                for (size_t j = 0; j < kPatchElems; ++j) {
                    const float neg_s = neg[j] * st_star;
                    const float dphi = neg_s + cfg_scale * (pos[j] - neg_s);
                    h->x_buf[j] -= dt * dphi;
                }
            }

            t -= dt;
            if (step < steps) {
                dt = t - t_span[step + 1];
            }
        }

        std::memcpy(t_out->data, h->x_buf.data(), kPatchElems * sizeof(float));
        h->last_error.clear();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error(h, VOICE_ACCEL_ERR_RUNTIME,
                                std::string("voice_accel_run: ") + e.what());
    }
}

VOICE_PLUGIN_EXPORT void voice_accel_close(void* handle) {
    if (handle == nullptr) return;
    auto* h = static_cast<QnnPluginHandle*>(handle);
    delete h;
}

VOICE_PLUGIN_EXPORT const char* voice_accel_last_error(void* handle) {
    if (handle != nullptr) {
        auto* h = static_cast<QnnPluginHandle*>(handle);
        return h->last_error.c_str();
    }
    return g_last_error.c_str();
}

}  // extern "C"
