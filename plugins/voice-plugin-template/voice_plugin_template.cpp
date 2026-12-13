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

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_PLUGIN_EXPORT
#endif

namespace {

constexpr const char* kBackendId = "template";
constexpr const char* kTargetTag = "template:ref";
constexpr const char* kBackendName = "template-ref";

thread_local char g_last_error[256] = "";

struct TemplateHandle {
    bool is_locdit = false;
    char last_error[256] = "";
};

void copy_err(char dst[256], const char* msg) noexcept {
    std::snprintf(dst, 256, "%s", msg ? msg : "");
}
int32_t fail_global(int32_t code, const char* msg) noexcept {
    copy_err(g_last_error, msg);
    return code;
}
int32_t fail_handle(TemplateHandle* h, int32_t code, const char* msg) noexcept {
    if (h) copy_err(h->last_error, msg);
    copy_err(g_last_error, msg);
    return code;
}
bool all_finite(const float* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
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
            return fail_global(VOICE_ACCEL_ERR_UNSUP, "probe_v3: unsupported target_tag");
        }
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->abi_version = VOICE_ACCEL_ABI_VERSION;
        out_info->max_batch = 1u;
        out_info->flags = VOICE_ACCEL_FLAG_BALANCED;
        std::snprintf(out_info->backend_id, sizeof(out_info->backend_id), "%s", kBackendId);
        std::snprintf(out_info->target_tag, sizeof(out_info->target_tag), "%s", kTargetTag);
        std::snprintf(out_info->backend_name, sizeof(out_info->backend_name), "%s", kBackendName);
        g_last_error[0] = '\0';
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
    try {
        if (out_handle) *out_handle = nullptr;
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
        const bool is_dit = (std::strcmp(subgraph_id, "voxcpm2.locdit.b1") == 0);
        const bool is_enc = (std::strcmp(subgraph_id, "voxcpm2.locenc.b1") == 0);
        if (!is_dit && !is_enc) {
            return fail_global(VOICE_ACCEL_ERR_UNSUP, "open_v3: unsupported subgraph");
        }
        auto h = std::make_unique<TemplateHandle>();
        h->is_locdit = is_dit;
        *out_handle = h.release();
        g_last_error[0] = '\0';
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
        if (h->is_locdit) {
            if (n_in != 5u || n_out != 1u) {
                return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: LocDiT requires exact 5 inputs and 1 output");
            }
            const VoiceTensorIn *x = nullptr, *mu = nullptr, *cond = nullptr, *st = nullptr, *sdt = nullptr;
            for (uint32_t i = 0; i < n_in; ++i) {
                if (!inputs[i].name || !inputs[i].data) return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: NULL input");
                const VoiceTensorIn** slot = nullptr;
                if (std::strcmp(inputs[i].name, "x_in") == 0) slot = &x;
                else if (std::strcmp(inputs[i].name, "mu_in") == 0) slot = &mu;
                else if (std::strcmp(inputs[i].name, "cond_in") == 0) slot = &cond;
                else if (std::strcmp(inputs[i].name, "sin_t") == 0) slot = &st;
                else if (std::strcmp(inputs[i].name, "sin_dt") == 0) slot = &sdt;
                else return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: unknown LocDiT input");
                if (*slot) return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: duplicate LocDiT input");
                *slot = &inputs[i];
            }
            const VoiceTensorOut* vel = &outputs[0];
            if (!vel->name || !vel->data || std::strcmp(vel->name, "vel_out") != 0 ||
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
            const float bias = 0.01f * st->data[0] + 0.01f * sdt->data[512];
            for (size_t i = 0; i < 256; ++i) {
                vel->data[i] = 0.25f * x->data[i] + 0.1f * cond->data[i] + 0.05f * mu->data[i] + bias;
                vel->data[256 + i] = 0.15f * x->data[i] + 0.1f * cond->data[i] + bias;
            }
            if (!all_finite(vel->data, 512)) return fail_handle(h, VOICE_ACCEL_ERR_RUNTIME, "run_v3: non-finite LocDiT output");
            h->last_error[0] = '\0';
            return VOICE_ACCEL_OK;
        }
        if (n_in != 1u || n_out != 1u || !inputs[0].name || !inputs[0].data || !outputs[0].name || !outputs[0].data ||
            std::strcmp(inputs[0].name, "patch_feat") != 0 || std::strcmp(outputs[0].name, "lm_embed") != 0 ||
            inputs[0].rank != 3u || inputs[0].dims[0] != 1u || inputs[0].dims[1] != 4u || inputs[0].dims[2] != 64u ||
            outputs[0].rank != 2u || outputs[0].dims[0] != 1u || outputs[0].dims[1] != 2048u) {
            return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: invalid LocEnc B1 tensors");
        }
        if (!all_finite(inputs[0].data, 256)) return fail_handle(h, VOICE_ACCEL_ERR_INVALID, "run_v3: non-finite LocEnc input");
        for (size_t i = 0; i < 2048; ++i) outputs[0].data[i] = 0.5f * inputs[0].data[i % 256];
        if (!all_finite(outputs[0].data, 2048)) return fail_handle(h, VOICE_ACCEL_ERR_RUNTIME, "run_v3: non-finite LocEnc output");
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return fail_global(VOICE_ACCEL_ERR_RUNTIME, "run_v3: unknown exception");
    }
}

VOICE_PLUGIN_EXPORT void voice_accel_close_v3(void* handle) {
    try { delete static_cast<TemplateHandle*>(handle); } catch (...) {}
}

VOICE_PLUGIN_EXPORT const char* voice_accel_last_error_v3(void* handle) {
    return handle ? static_cast<TemplateHandle*>(handle)->last_error : g_last_error;
}

}  // extern "C"
