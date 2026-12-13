// Minimal Bellbird Accelerator Plugin Template (ABI v3, <= 200 lines, C++17).
// Copy this directory to `plugins/voice-plugin-<backend>/` to add a new NPU/GPU backend
// without modifying `crates/voice-contract/` or core `libvoice_engine.so`.
// Diffusion math (Sway/CFG-Zero*/Euler) stays in Rust; plugins run 1 static graph step.
#include "voice_accel_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_PLUGIN_EXPORT
#endif

namespace {

constexpr const char* kBackendId = "template";
constexpr const char* kTargetTag = "template:ref";
constexpr const char* kBackendName = "template-ref";

thread_local std::string g_last_error;

struct TemplateHandle {
    std::string subgraph_id;
    std::string last_error;
};

int32_t fail_global(int32_t code, const std::string& msg) { g_last_error = msg; return code; }
int32_t fail_handle(TemplateHandle* h, int32_t code, const std::string& msg) {
    if (h) h->last_error = msg;
    g_last_error = msg;
    return code;
}
bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}
const VoiceTensorIn* find_in(const VoiceTensorIn* arr, uint32_t n, const char* name) {
    for (uint32_t i = 0; i < n; ++i)
        if (arr[i].name && std::strcmp(arr[i].name, name) == 0) return &arr[i];
    return nullptr;
}
const VoiceTensorOut* find_out(const VoiceTensorOut* arr, uint32_t n, const char* name) {
    for (uint32_t i = 0; i < n; ++i)
        if (arr[i].name && std::strcmp(arr[i].name, name) == 0) return &arr[i];
    return nullptr;
}

}  // namespace

extern "C" {

VOICE_PLUGIN_EXPORT int32_t voice_accel_probe_v3(
    const char* runtime_dir, const char* requested_target_tag, VoiceAccelInfo* out_info
) {
    try {
        if (!runtime_dir || !runtime_dir[0] || !out_info) {
            return fail_global(VOICE_ACCEL_ERR_INVALID, "probe_v3: NULL/empty argument");
        }
        if (requested_target_tag && requested_target_tag[0] &&
            std::strcmp(requested_target_tag, kTargetTag) != 0) {
            return fail_global(VOICE_ACCEL_ERR_UNSUP,
                               std::string("probe_v3: unsupported target_tag ") + requested_target_tag);
        }
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->abi_version = VOICE_ACCEL_ABI_VERSION;
        out_info->max_batch = 1u;
        out_info->flags = VOICE_ACCEL_FLAG_BALANCED;
        std::snprintf(out_info->backend_id, sizeof(out_info->backend_id), "%s", kBackendId);
        std::snprintf(out_info->target_tag, sizeof(out_info->target_tag), "%s", kTargetTag);
        std::snprintf(out_info->backend_name, sizeof(out_info->backend_name), "%s", kBackendName);
        g_last_error.clear();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, "probe_v3: unknown exception");
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_open_v3(
    const char* runtime_dir, const char* cache_dir, const uint8_t model_fp[16],
    const char* subgraph_id, const VoiceAccelOpenConfig* config, void** out_handle
) {
    if (out_handle) *out_handle = nullptr;
    try {
        (void)cache_dir;
        if (!runtime_dir || !runtime_dir[0] || !model_fp || !subgraph_id || !subgraph_id[0] ||
            !config || !out_handle) {
            return fail_global(VOICE_ACCEL_ERR_INVALID, "open_v3: NULL/empty argument");
        }
        if (config->abi_version != VOICE_ACCEL_ABI_VERSION) {
            return fail_global(VOICE_ACCEL_ERR_UNSUP, "open_v3: ABI version mismatch");
        }
        if (config->flags != 0u || config->reserved != 0u || config->initial_perf_hint > VOICE_PERF_ECO) {
            return fail_global(VOICE_ACCEL_ERR_INVALID, "open_v3: invalid config");
        }
        if (::strnlen(config->target_tag, sizeof(config->target_tag)) == sizeof(config->target_tag) ||
            std::strcmp(config->target_tag, kTargetTag) != 0) {
            return fail_global(VOICE_ACCEL_ERR_UNSUP, "open_v3: target_tag mismatch");
        }
        const std::string sg(subgraph_id);
        if (sg != "voxcpm2.locdit.b1" && sg != "voxcpm2.locenc.b1") {
            return fail_global(VOICE_ACCEL_ERR_UNSUP, "open_v3: unsupported subgraph " + sg);
        }
        auto h = std::make_unique<TemplateHandle>();
        h->subgraph_id = sg;
        *out_handle = h.release();
        g_last_error.clear();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, "open_v3: unknown exception");
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_run_v3(
    void* handle, const VoiceAccelRunParams* params,
    const VoiceTensorIn* inputs, uint32_t n_in,
    const VoiceTensorOut* outputs, uint32_t n_out
) {
    try {
        if (!handle || !params || !inputs || !outputs) {
            return fail_global(VOICE_ACCEL_ERR_INVALID, "run_v3: NULL argument");
        }
        auto* h = static_cast<TemplateHandle*>(handle);
        if (params->flags != 0u || params->reserved[0] || params->reserved[1] ||
            params->reserved[2] || params->reserved[3] ||
            params->perf_hint > VOICE_PERF_ECO || params->batch_size != 1u || params->seq_pos != 0u) {
            return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: invalid params");
        }
        if (h->subgraph_id == "voxcpm2.locdit.b1") {
            const auto* x = find_in(inputs, n_in, "x_in");
            const auto* mu = find_in(inputs, n_in, "mu_in");
            const auto* cond = find_in(inputs, n_in, "cond_in");
            const auto* st = find_in(inputs, n_in, "sin_t");
            const auto* sdt = find_in(inputs, n_in, "sin_dt");
            const auto* vel = find_out(outputs, n_out, "vel_out");
            if (!x || !mu || !cond || !st || !sdt || !vel ||
                !x->data || !mu->data || !cond->data || !st->data || !sdt->data || !vel->data ||
                x->rank != 2u || x->dims[0] != 4u || x->dims[1] != 64u ||
                mu->rank != 2u || mu->dims[0] != 2u || mu->dims[1] != 1024u ||
                cond->rank != 2u || cond->dims[0] != 4u || cond->dims[1] != 64u ||
                st->rank != 2u || st->dims[0] != 1u || st->dims[1] != 1024u ||
                sdt->rank != 2u || sdt->dims[0] != 1u || sdt->dims[1] != 1024u ||
                vel->rank != 2u || vel->dims[0] != 8u || vel->dims[1] != 64u) {
                return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: invalid LocDiT B1 tensors");
            }
            if (!all_finite(x->data, 256) || !all_finite(mu->data, 2048) ||
                !all_finite(cond->data, 256) || !all_finite(st->data, 1024) || !all_finite(sdt->data, 1024)) {
                return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: non-finite LocDiT input");
            }
            // Replace this deterministic reference kernel with your NPU/GPU graph call.
            const float bias = 0.01f * (st->data[0] + sdt->data[512]);
            for (size_t i = 0; i < 256; ++i) {
                vel->data[i] = 0.25f * x->data[i] + 0.1f * cond->data[i] + 0.05f * mu->data[i] + bias;
                vel->data[256 + i] = 0.15f * x->data[i] + 0.1f * cond->data[i] + bias;
            }
            return VOICE_ACCEL_OK;
        }
        const auto* pf = find_in(inputs, n_in, "patch_feat");
        const auto* emb = find_out(outputs, n_out, "lm_embed");
        if (!pf || !emb || !pf->data || !emb->data ||
            pf->rank != 3u || pf->dims[0] != 1u || pf->dims[1] != 4u || pf->dims[2] != 64u ||
            emb->rank != 2u || emb->dims[0] != 1u || emb->dims[1] != 2048u) {
            return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: invalid LocEnc B1 tensors");
        }
        if (!all_finite(pf->data, 256)) {
            return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: non-finite LocEnc input");
        }
        for (size_t i = 0; i < 2048; ++i) emb->data[i] = 0.5f * pf->data[i % 256];
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, "run_v3: unknown exception");
    }
}

VOICE_PLUGIN_EXPORT void voice_accel_close_v3(void* handle) {
    delete static_cast<TemplateHandle*>(handle);
}

VOICE_PLUGIN_EXPORT const char* voice_accel_last_error_v3(void* handle) {
    return handle ? static_cast<TemplateHandle*>(handle)->last_error.c_str() : g_last_error.c_str();
}

}  // extern "C"
