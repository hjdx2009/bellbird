# VoxCPM 1.5 Architecture & Exact Inference Math Notes

> Ground-truth reference extracted from `/tmp/voxcpm-ref` (`OpenBMB/VoxCPM`) and verified against `target/models/VoxCPM1.5/{config.json, tokenizer.json, model.safetensors, audiovae.pth}`.
> Intended as the unambiguous implementation specification for `m4_voxcpm_engine` (`crates/voice-models/src/voxcpm15.rs`).

---

## 1. High-Level Parameters (`VoxCPM 1.5`)

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Sample rate | `44,100 Hz` | `audio_vae_config.sample_rate` |
| VAE upsampling rates | `[7, 7, 6, 3, 2]` → `hop_length = chunk_size = 1764` samples/frame | `25.0 Hz` latent frame rate |
| Patch size (`P`) | `4` latent frames / AR step → `patch_len = 4 * 1764 = 7056` samples | `6.25 Hz` AR step rate (160 ms/step) |
| Latent dim (`D`) | `64` | `feat_dim = audio_vae_config.latent_dim = 64` |
| Vocab size | `73,448` (`0..73439` BPE + `73440..73447` special) | `lm_config.vocab_size` |
| Special audio tokens | `audio_start_token = 101`, `audio_end_token = 102` | `VoxCPMModel.__init__` |
| `use_mup` | **`false`** (`scale_emb = 1.0`, residual branch scale = `1.0`) | `lm_config.use_mup` |
| `dit_mean_mode` | **`false`** (`dt_in = 0.0` at inference) | `VoxCPMConfig.dit_mean_mode` |
| FSQ | `latent_dim = 256`, `scale = 9` | `config.json` |
| Default inference | `inference_timesteps = 10`, `cfg_value = 2.0`, `min_len = 2`, `max_len = 2000` (capped by `target_text_len * 6 + 10`) | `VoxCPMModel._generate` |

### Four Identical-Width MiniCPM-4 Transformer Backbones
All four share `H = 1024`, `I = 4096`, `num_heads = 16`, `num_kv_heads = 2`, `head_dim = 64`, `rms_norm_eps = 1e-5`, `rope_theta = 10000`, `use_mup = false`, no Q/K/V/O/MLP biases:

| Module | Weight Prefix in `.qtts` | Layers (`L`) | Attention Mask | KV Cache |
| :--- | :--- | :---: | :--- | :--- |
| Text-Semantic LM (`base_lm`) | `base_lm.layers.*`, `base_lm.norm.weight`, `base_lm.embed_tokens.weight` | **24** | Causal | Yes |
| Residual Acoustic LM (`residual_lm`) | `residual_lm.layers.*`, `residual_lm.norm.weight` | **8** | Causal | Yes |
| Local Patch Encoder (`feat_encoder`) | `feat_encoder.encoder.layers.*`, `feat_encoder.encoder.norm.weight` | **8** | **Bidirectional** (`L = 1 + P = 5`) | No |
| Local Flow DiT (`feat_decoder`) | `feat_decoder.estimator.decoder.layers.*`, `feat_decoder.estimator.decoder.norm.weight` | **8** | **Bidirectional** (`L = 1 + P + P = 9`) | No |

---

## 2. Tokenization (`tokenizer.json` + `mask_multichar_chinese_tokens`)

The full `tokenizer.json` is embedded verbatim in `.qtts` Section 2 (`vocab_count == orig_vocab_size == 73448`, identity remap `0..73448`, `QTTS_FLAG_VOCAB_PRUNED` unset).

1. **Base tokenizer**: SentencePiece-style BPE (`LlamaTokenizerFast`):
   - **Normalizer**: `Prepend("▁")` then `Replace(" ", "▁")` (U+2581).
   - **Pre-tokenizer**: `None`.
   - **Model**: BPE (`73,440` vocab entries `0..73439`, `104,297` merges), `byte_fallback = true` (`<0x00>..<0xFF>` at IDs `1089..1344`), `unk_token = "<unk>"` (ID `0`).
   - **No BOS token during `tokenize()`**: `mask_multichar_chinese_tokens` calls `base_tokenizer.tokenize(text)` (which runs normalizer + BPE with `add_special_tokens=False`, so **`<s>` (ID 1) is NOT prepended**).
2. **`mask_multichar_chinese_tokens` post-pass** (`src/voxcpm/model/utils.py`):
   - Precompute `multichar_tokens = {tok in vocab | len(tok) >= 2 and all('\u4e00' <= c <= '\u9fff' for c in tok)}`.
   - For each `token` produced by base BPE:
     - `clean = token.replace("▁", "")`
     - If `clean in multichar_tokens`: extend output with individual characters `list(clean)` (note: any leading `▁` on that multi-char token is dropped).
     - Else: keep `token` unchanged.
   - Convert tokens to IDs via `vocab[tok]` (fallback `0` for `<unk>`).
3. **Text normalization before tokenization** (`core.py`):
   - `text = re.sub(r"\s+", " ", text.replace("\n", " "))`
4. **Audio start token**:
   - Append `[101]` (`<|audio_start|>`) to the token ID list: `text_token = tokenize(text) + [101]`.

---

## 3. MiniCPM-4 Layer Math (`src/voxcpm/modules/minicpm4/model.py`)

### 3.1 RMSNorm
```text
variance = mean(x_f32^2, dim=-1, keepdim=True)
y = x * rsqrt(variance + eps) * weight       # eps = 1e-5
```

### 3.2 MiniCPMLongRoPE
```text
dim = head_dim = 64
inv_freq[i] = 1.0 / (10000.0 ^ (2*i / 64.0)),  i = 0..31
scale = max_position_embeddings / original_max_position_embeddings  # 32768 / 32768 = 1.0
scaling_factor = sqrt(1 + ln(scale) / ln(original_max_position_embeddings))  # = 1.0
ext_factors = short_factor (32 floats from config.json; identical to long_factor)
freqs[pos, i] = pos * inv_freq[i] / ext_factors[i]
emb[pos] = concat(freqs[pos], freqs[pos])      # length 64 (split-half RoPE)
cos[pos] = cos(emb[pos]) * scaling_factor
sin[pos] = sin(emb[pos]) * scaling_factor
```
Apply to Q (`16` heads) and K (`2` kv heads) in FP32:
```text
rotate_half(x) = concat(-x[32:64], x[0:32])
q_rot = q * cos + rotate_half(q) * sin
k_rot = k * cos + rotate_half(k) * sin
```
- **GQA**: `16 / 2 = 8` query heads per KV head, attention scale `1 / sqrt(64) = 0.125`.
- **MLP (SwiGLU)**: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
- **Residual**: When `use_mup == false` (VoxCPM 1.5), plain `x = residual + sublayer(norm(x))`. If `use_mup == true`, multiply `sublayer` by `scale_depth / sqrt(num_hidden_layers)` and multiply `embed_tokens` by `scale_emb`.

---

## 4. Submodule Math

### 4.1 Local Patch Encoder (`VoxCPMLocEnc`)
Input: `x` of shape `[B, T, P=4, D=64]`.
1. `h = in_proj(x)` (Linear `64 -> 1024`, **with bias**) → `[B, T, 4, 1024]`.
2. Prepend learned CLS token `feat_encoder.special_token` (shape `[1, 1, 1, 1024]`) along patch axis: `seq = [special_token, h_0, h_1, h_2, h_3]` (length `5`).
3. Run 8-layer `feat_encoder.encoder` with **`is_causal = False`** and RoPE positions `[0, 1, 2, 3, 4]`.
4. Take CLS position `0`: `cls_out = outputs[:, 0, :]` (`[B, T, 1024]`).
5. Project to LM space: `feat_embed = enc_to_lm_proj(cls_out)` (Linear `1024 -> 1024`, **with bias**).

### 4.2 Finite Scalar Quantization (`ScalarQuantizationLayer`)
Eval mode (`self.training == False`):
```text
h = tanh(fsq_layer.in_proj(hidden))    # Linear 1024 -> 256, with bias
h = round(h * 9.0) / 9.0               # nearest integer (ties-to-even in PyTorch), scale = 9
y = fsq_layer.out_proj(h)              # Linear 256 -> 1024, with bias
```

### 4.3 Stop Predictor
```text
logits = stop_head(SiLU(stop_proj(lm_hidden)))
# stop_proj: Linear(1024 -> 1024, bias=True)
# stop_head: Linear(1024 -> 2, bias=False)
stop_flag = argmax(logits)             # 1 => stop when step_idx > min_len (strict >)
```

### 4.4 Local Diffusion Transformer (`VoxCPMLocDiT`) & `UnifiedCFM`

**Time Embedding (`SinusoidalPosEmb` + `TimestepEmbedding`)**:
```text
# SinusoidalPosEmb(dim=1024, scale=1000.0):
half_dim = 512
step = ln(10000.0) / (half_dim - 1)    # ln(10000) / 511
freqs[i] = exp(-i * step),  i = 0..511
arg[i] = 1000.0 * t * freqs[i]
emb = concat(sin(arg), cos(arg))       # [1024]

# TimestepEmbedding:
mlp(v) = linear_2(SiLU(linear_1(v)))   # 1024 -> 1024 -> 1024, both with bias
```
> **IMPORTANT**: Even when `dit_mean_mode == false` (`dt = 0.0`), `SinusoidalPosEmb(0.0)` equals `[0..0 (512), 1..1 (512)]`, **NOT** all zeros! Therefore `delta_time_mlp(SinusoidalPosEmb(0.0))` is a non-zero constant vector that **must** be added to `time_mlp(SinusoidalPosEmb(t))` (it can be precomputed once at model load!).

**Estimator Forward `estimator(x, mu, t, cond, dt)`**:
- Inputs: `x: [N, 64, 4]`, `mu: [N, 1024]`, `t: [N]`, `cond: [N, 64, 4]`, `dt: [N]` (`= 0`).
- `x_e = in_proj(x^T)` (`[N, 4, 1024]`, with bias)
- `c_e = cond_proj(cond^T)` (`[N, 4, 1024]`, with bias)
- `t_e = time_mlp(sin_emb(t)) + delta_time_mlp(sin_emb(dt))` (`[N, 1024]`)
- `seq = concat([(mu + t_e).unsqueeze(1), c_e, x_e], dim=1)` → `[N, 9, 1024]`
- Run 8-layer `feat_decoder.estimator.decoder` with **`is_causal = False`** and RoPE positions `[0..8]`.
- Slice `hidden = out[:, 5:9, :]` (`prefix + 1 = 5`).
- Return `out_proj(hidden)^T` (`[N, 64, 4]`, with bias).

**Euler CFG-Zero\* Solver (`UnifiedCFM.forward` / `solve_euler`)**:
- Initial noise: `x = randn([1, 64, 4]) * temperature` (`temperature = 1.0`).
- Sway time schedule (`sway_sampling_coef = 1.0`, `n_timesteps = 10`):
  ```text
  u[k] = 1.0 - k / n_timesteps,   k = 0..n_timesteps
  t_span[k] = u[k] + 1.0 * (cos(pi/2 * u[k]) - 1.0 + u[k])
  ```
  Note `t_span[0] = 1.0`, `t_span[n_timesteps] = 0.0`, monotonically decreasing.
- `zero_init_steps = max(1, int((n_timesteps + 1) * 0.04))` (`= 1` for `n_timesteps = 10`).
- Initialize `t = t_span[0]`, `dt = t_span[0] - t_span[1]`.
- For `step = 1 .. n_timesteps` (inclusive):
  - If `use_cfg_zero_star` and `step <= zero_init_steps`: `dphi_dt = 0` (skips DiT on step 1!).
  - Else run batched `N = 2` (`[cond_branch, uncond_branch]`):
    - `x_in = [x, x]`, `cond_in = [cond, cond]`, `t_in = [t, t]`, `dt_in = [0, 0]`, `mu_in = [mu, zeros(1024)]`.
    - Split output into `pos` (`[64, 4]`) and `neg` (`[64, 4]`).
    - `st_star = dot(pos, neg) / (dot(neg, neg) + 1e-8)` (over all 256 scalars).
    - `dphi_dt = neg * st_star + cfg_value * (pos - neg * st_star)`.
  - Update: `x = x - dt * dphi_dt`, `t = t - dt`.
  - If `step < n_timesteps`: `dt = t - t_span[step + 1]`.
- Returns final `x` (`[64, 4]`), transposed to `[4, 64]` as `pred_feat`.

---

## 5. End-to-End Autoregressive Loop (`VoxCPMModel._inference`)

### Prefill (no audio prompt / default zero-shot mode)
1. `text_token = tokenize(target_text) + [101]` (length `T`).
2. `combined_embed = base_lm.embed_tokens[text_token]` (`[T, 1024]`, since `use_mup = false`).
3. `enc_outputs = base_lm(combined_embed, is_causal=True)` → fills `base_lm` KV cache `[0..T-1]`.
4. `lm_hidden = enc_outputs[T - 1]` (FSQ is **not** applied to text positions).
5. `res_outputs = residual_lm(enc_outputs, is_causal=True)` → fills `residual_lm` KV cache `[0..T-1]`.
6. `residual_hidden = res_outputs[T - 1]`.
7. `prefix_feat_cond = zeros([4, 64])`.

*(If a voice prompt audio of `A` patches is present: append `A` zero tokens to `text_token`, run `feat_encoder` + `enc_to_lm_proj` on the `A` prompt patches, place `feat_embed` at positions `[T..T+A-1]` in `combined_embed`, apply `fsq_layer` only to `[T..T+A-1]`, feed `enc_outputs + feat_mask * feat_embed` to `residual_lm`, and set `prefix_feat_cond = prompt_feat[A - 1]`.)*

### Decode Loop (`i = 0 .. max_len - 1`)
1. `dit_hidden = lm_to_dit_proj(lm_hidden) + res_to_dit_proj(residual_hidden)` (`[1024]`).
2. `pred_feat = feat_decoder(mu=dit_hidden, patch_size=4, cond=prefix_feat_cond^T, n_timesteps=10, cfg_value=2.0)^T` (`[4, 64]`).
3. `curr_embed = enc_to_lm_proj(feat_encoder(pred_feat))` (`[1024]`).
4. Append `pred_feat` to output latent sequence; set `prefix_feat_cond = pred_feat`.
5. *(Streaming)*: Decode last `min(len, 3)` patches via `AudioVAE.decode` and emit the last `patch_len = 7056` PCM samples (`44.1 kHz`).
6. Compute `stop_flag` from **current** `lm_hidden`; if `i > min_len and stop_flag == 1`, `break`.
7. Advance causal LMs at position `pos = prefill_len + i`:
   - `lm_hidden = fsq_layer(base_lm.forward_step(curr_embed, pos))`
   - `residual_hidden = residual_lm.forward_step(lm_hidden + curr_embed, pos)`

---

## 6. AudioVAE Causal Decoder (`44.1 kHz`, `depthwise = True`)

All `encoder.*` tensors (149 tensors) are stripped during `.qtts` packing.
All 38 `decoder.*` conv layers have PyTorch `weight_norm` (`weight_g`, `weight_v`) **pre-folded offline** into standard `.weight` tensors stored in `F16` (`audio_vae.decoder.*`):

```text
# PyTorch weight_norm(module, dim=0) for both Conv1d [C_out, C_in/g, K] and ConvTranspose1d [C_in, C_out, K]:
weight = weight_g * weight_v / sqrt(sum(weight_v^2, dims=(1, 2), keepdim=True))
```

### Layer Stack (`decoder.model.0` .. `decoder.model.8` + `Tanh`)
Input: `z` of shape `[1, 64, T_frames]` (`T_frames = num_patches * 4`).

1. **`model.0`**: `CausalConv1d(64 -> 64, k=7, pad=3, groups=64)` (depthwise) — left-pad `6` zeros, no right pad.
2. **`model.1`**: `CausalConv1d(64 -> 2048, k=1, pad=0, groups=1)` (pointwise).
3. **`model.2 .. model.6`**: 5 `CausalDecoderBlock`s with `(in_ch, out_ch, stride)` = `(2048, 1024, 7)`, `(1024, 512, 7)`, `(512, 256, 6)`, `(256, 128, 3)`, `(128, 64, 2)`:
   - `block.0`: `Snake1d(in_ch)`: `y = x + sin(alpha * x)^2 / (alpha + 1e-9)` (`alpha` shape `[1, C, 1]`, stored `F32`).
   - `block.1`: `CausalTransposeConv1d(in_ch -> out_ch, k=2*s, stride=s)`:
     - Computes **unpadded** `ConvTranspose1d` (`padding=0, output_padding=0`) producing length `L * s + s`.
     - **Right-trims** `trim = ceil(s/2)*2 - (s%2) == s` samples (`out[..., :-s]`), yielding exact length `L * s`!
   - `block.2, block.3, block.4`: 3 `CausalResidualUnit`s with `dilation = 1, 3, 9`:
     - `block.0`: `Snake1d(out_ch)`
     - `block.1`: `CausalConv1d(out_ch -> out_ch, k=7, dilation=d, groups=out_ch)` (depthwise) — left-pad `6 * d` zeros!
     - `block.2`: `Snake1d(out_ch)`
     - `block.3`: `CausalConv1d(out_ch -> out_ch, k=1, groups=1)` (pointwise)
     - Residual add `x + y`.
4. **`model.7`**: `Snake1d(64)`.
5. **`model.8`**: `CausalConv1d(64 -> 1, k=7, pad=3, groups=1)` — left-pad `6` zeros.
6. **`model.9`**: `tanh(x)` → waveform in `[-1, 1]` at `44,100 Hz` (resample to `24,000 Hz` if needed by `voice-contract` 24 kHz stream, or emit raw `44.1 kHz` in CLI).
