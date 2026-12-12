# 端侧 TTS 吞字与播放审计

使用 Python 3.11+ 和 uv。在仓库根目录执行以下本机检查。

```bash
cd tools/eval-bench
uv sync --locked
uv run pytest
uv run python -m eval_bench.runner tokenizer-diff
uv run python -m eval_bench.runner audit-wavs
```

- 默认读取仓库下的 `target/models/Qwen3-TTS-12Hz-1.7B-CustomVoice/{vocab.json,merges.txt}` 和 `target/models/qwen3_tts_1.7b_customvoice.qtts`。可通过 `tokenizer-diff --hf-dir DIR --qtts PATH` 替换。
- 第一次识别从 [SenseVoice ONNX 仓库](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) 下载固定版本的模型和词表，校验 SHA-256 后缓存在 `target/eval-models/sensevoice/`。已有正确缓存时全程本地运行。音频和原文均留在本机。
- `audit-wavs` 默认使用 [audit.py](eval_bench/audit.py) 的十个回归文件及其参考文本，缺文件会报错。集成测试仅在缺失本地历史 WAV 或 Qwen 资产时跳过相应项。识别器不读取标注。支持 PCM WAV 的 8/16/24/32 位整数、多通道和任意采样率。
- 结果位于仓库 `target/eval-reports/`，同名报告会覆盖。查看 `tokenizer_diff`、`wav_audit`、`logcat_audit`、`ablation_report` 的 Markdown 和 JSON。JSON 保留逐项数据。

## 额外音频与日志

在本目录执行。输入可以是单文件、多个文件或包含 WAV 的目录。文件名可用语料 ID 或 `语料ID_125x.wav`，也可提供同名 `.txt` 原文或显式 JSON 映射。没有参考文本时会报错。

```bash
uv run python -m eval_bench.runner audit-wavs ../../target/m72_autumn_125x.wav
uv run python -m eval_bench.runner audit-wavs /path/to/wavs --manifest /path/to/refs.json --numbers zh
uv run python -m eval_bench.runner audit-logcat --file ../../target/eval-reports/playback.log
```

`refs.json` 按文件名查找。相同 id、group、原文的 1× 文件用作时长和删除增量基线，group 应区分模型、音色、版本、推理路径和采样设置。

```json
{
  "base.wav": {"id":"a", "group":"qwen_m72", "rate":1, "text":"风吹过老屋。"},
  "fast.wav": {"id":"a", "group":"qwen_m72", "rate":1.5, "text":"风吹过老屋。"},
  "example.wav": "窗外的银杏叶又落了一层"
}
```

`--numbers zh` 默认将阿拉伯数字转换为中文，`arabic` 做反向转换，`keep` 保留数字体系。日志支持 epoch 或标准 threadtime 行。若 AudioTrack 行未附包名，可提供同目录 `playback.pids.json`，形如 `{"123":"io.bellbird.tts"}`。

## 本机合成与设备验收

```bash
uv run python -m eval_bench.runner ablation --target host --quick
```

本机默认用 Cargo 锁定依赖，在 `.venv/host-check` 构建 Release 版 voice-cli。可用 `--cli /path/to/voice-cli` 指定已构建版本。需要两个真实模型包，包括 `target/models/voxcpm_1.5.qtts`。x86 标量推理可能非常慢，`--timeout` 是每个合成进程的秒数，默认 1800。host 模式只评估本机模拟时序，不访问设备。

仅在连接并授权测试手机后，在仓库根目录执行 `./scripts/eval-xiaomi15.sh --full`。快跑用 `--quick`。收到提示后依次手动触发 Bellbird 和阅读播放，脚本负责采集，不自动操作应用界面。设备已准备好时也可直接从本目录执行以下命令。

```bash
uv run python -m eval_bench.runner ablation --target adb --adb-cmd 'adb -s SERIAL' --full
uv run python -m eval_bench.runner audit-logcat --live-seconds 90 --adb-cmd 'adb -s SERIAL'
```

命令返回 0 表示所测范围通过，1 表示门禁失败或执行错误，2 表示证据不全或参数错误。快跑和 host 不签发 Release PASS。详见[五层设计与执行手册](../../docs/BENCHMARK_DESIGN.md)。
