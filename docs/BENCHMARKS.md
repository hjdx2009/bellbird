# Bellbird Real-Device Benchmarks (VoxCPM2 2.0B · 48 kHz)

This ledger tracks detailed real-device performance, memory, unplugged power, and blind ASR speech-quality measurements for **VoxCPM2 2.0B (48 kHz)** on Android.

Community contributors are welcome to submit rows for new phones/chipsets via PR using [`scripts/contrib-npu-verify.sh`](../scripts/contrib-npu-verify.sh) and [`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0).

---

## Maintainer Reference Runs (Unplugged Real Phones)

All reference runs below are measured unplugged on battery with **blind SenseVoice-Small ASR** deletion/CER checks (lower RTF is faster; `< 1.0` is faster than real time):

| Device (SoC / Target) | Mode & Profile | Prefill / TTFA | Speed (RTF) | Peak RSS | Unplugged Power & Thermal | Speech Quality (SenseVoice Blind ASR) |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Xiaomi 15** (`SM8750` / `qnn:v79`) | Full-NPU `B=1` (`balanced`, 6-step, KV prefix cache + Slim W4 LM/LocEnc) | Prefill **`112 ms`** · TTFA **`232 ms`** | **`0.625`** (`1.60×` RT) | **`717 MB`** *(NPU `1.22 GB`)* | **`4.41 W`** (`14.36 mAh/min`, `-34%` vs W8 baseline) | **`DEL=0`**, **`0.00%` CER**, **`0.00%` Pinyin SER**, studio-clean 48 kHz |
| **Xiaomi 15** (`SM8750` / `qnn:v79`) | **Legado real-world screen-off soak** (`beta.11`, Full-NPU `B=1`, `1.2×` reading, `56.5 min` + `22.8 min`) | TTFA **`365–413 ms`** (`0` underruns) | `1.20×` (`~89%` NPU duty) | **`~717 MB`** | **`3.59–4.44 W`** (`21.2%/h`, `37.0→42.8°C`, peak `44.1°C`); **idle `0.15 W`** (`0%/h`, `-17.3°C` in 34 min) | 2.3h continuous real reading, zero background leak, zero drift |
| **Xiaomi 15** (`SM8750` / `qnn:v79`) | Full-NPU `B=1` (`sustained`, `1.50×` streaming) | **`0` underruns** (`0.0 ms` stalls) | `1.50×` stream (`CPU -5.4×`) | `1,732 MB` *(W8 baseline)* | Avg `0.42` CPU core | **`DEL=0`**, **`0.00%` CER**, **`0.00%` SER**, 0 clipping / 0 pops |
| **Xiaomi 15** (`SM8750` / `qnn:v79`) | Hybrid `B=4` burst-sleep (4-sentence audiobook batch) | Batch first-chunk | **`0.375`** (`2.67×` RT) | `2,245 MB` | **`2.50 W`** (`-40%`), **`8.27 mAh/min`**, battery cools **`-0.3°C`** | **`DEL=0`**, **`0.00%` CER** |
| **Redmi K60** (`SM8475` / `qnn:v69`) | Hybrid `B=4` `burst` (`W8A16` LocDiT + LocEnc, screen-off Dozing) | Screen-off Doze | **`1.37`** (`3.18×` vs CPU `4.34`) | `2,267 MB` | `balanced`: **`+0.0°C`** battery steady | `110/110` chars **`DEL=0`**, **`0.00%` CER** |

### Physical Trade-Off Notes
- **Full-NPU `B=1` (`v73+` native `W4A16`)** keeps a full 2.0B model inside **`717 MB` Peak RSS** with `232 ms` TTFA — ideal for instant system TTS and Legado sentence-by-sentence reading. In continuous screen-off Legado `1.2×` reading (`~89%` NPU duty), whole-device unplugged power is **`3.59–4.44 W`** (`~21%/h`), dropping immediately to **`0.15 W`** when paused (zero background leak).
- **Hybrid `B=4` burst-sleep** amortizes weights across 4 sentences (via Bellbird's batch AIDL channel) to reach **`2.50 W`** (`-40%` power, cooling during playback) at higher memory (`~2.2 GB`). Ongoing 2-step MeanFlow distillation & `Full-NPU B=4` work targets bringing `B=1` / `B=4` down into the `1.5–2.0 W` range.
- **Hexagon `v69` (`SM8475` / `SM8450`)** lacks native `W4A16` instructions (`native_w4a16 = false` in [`soc_registry.toml`](../crates/voice-hal/soc_registry.toml)); 6-step `W8A16` LocDiT hits the hardware compute floor around `1.37 RTF` (`3.18×` faster than CPU), so breaking `< 1.0 RTF` on `v69` relies on 2-step MeanFlow distillation rather than forcing `W8` LM onto HTP.

---

## Community Device Benchmarks

> Want to add your phone? Run [`scripts/contrib-npu-verify.sh`](../scripts/contrib-npu-verify.sh) (or `voice-cli probe-device` + `Bellbird-Detect.apk` for Level 0 hardware profiles) and open a PR adding a row below!

| Device (ROM / Android) | SoC / Target | Profile | TTFA | RTF | Peak RSS | Blind ASR / Notes | Contributor / PR |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| *(Awaiting first community submission)* | — | — | — | — | — | Submit via PR or [Device Report Issue](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) | — |
