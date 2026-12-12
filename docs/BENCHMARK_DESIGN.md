# 端侧 TTS 吞字与实时播放评测设计

要回答三个问题。输入是否到达模型？保存的音频是否缺少音节？播放器是否按时、按预期增益交付这些音节？同一条文本必须能从原文一路追到分词、PCM、Pull 时序和应用播放窗口。

熟诗与固定示例很容易触发听者的语言先验。人和收到参考文本的多模态模型都可能补全听不清的字。只用一段熟悉的诗，也难以覆盖短首句、轻声爆破音、对话切句、外语和裁剪词表。另一方面，WAV 把先后产生的 PCM 紧挨着保存，计算过程中等待下一块的几百毫秒不会写进文件。播放欠载、零增益淡入或过早 flush 都可能只出现在设备端。

## 盲测协议

1. 固定 [32 条语料](../tools/eval-bench/eval_bench/corpus.json)，每类四条。四篇 App 示例逐行取自 `main@504dac6:app/lib/models/voice_models.dart` 的 `curatedPassages`，按 `fullText` 用 LF 连接，不插入标题。其余覆盖极短首句、网文对话、轻声与爆破音、数字混排、生僻文言、杂乱换行及 5–7 句长段。保存原始标点、空白和 CRLF。
2. [识别器](../tools/eval-bench/eval_bench/asr.py) 只接收浮点单声道波形和采样率。用 wave 解 PCM，等权混合多通道，以 NumPy 线性插值到 16 kHz。使用 sherpa-onnx 的 SenseVoice-Small Int8 Encoder/CTC、CPU 4 线程、自动语言、greedy_search，关闭 ITN，不提供原文、热词、外部语言模型、LLM 纠错或参考拼音。保存原始文本、去标签结果、token、时间戳与识别耗时。短中文句的 CPU 预算约 0.1 秒，长段按实测 `asr_ms` 报告，不含加载。
3. 先识别后对齐。CTC 编码器本身学过语言规律，声调折叠、口音、数字读法、多音字、语速和重采样都可影响结果。删除项是可复核的漏音候选，零删除也无法证明每个辅音完好。复核时按时间戳裁出局部音频，随机排序并隐藏原文和版本，独立转写后再揭盲。人工判断另存，保留 ASR 原始报告。
4. 固定同模型、同音色、同文字与采样设置配对。新 CLI 进程逐项独立运行，首次 repack 和系统温度可能改变时序。缺失匹配的 1× 样本时，增量和时长比标为未知。没有音频的样本报错，空识别按全删处理。

## 逐字、音节与时序指标

[metrics.py](../tools/eval-bench/eval_bench/metrics.py) 用 NFKC、大小写折叠与字母数字过滤统一文本。默认将阿拉伯数字读成中文，四位年份及前导零编号按位读，小数保留“点”。可选反向转阿拉伯数字或保持原体系。按句末符、分号和换行确定参考句，保护小数点。这里的 S1 是听者看到的第一句，可能比引擎为批处理合并的第一块短。先对全文做单位代价 Levenshtein，再按参考位置归属各句。等价路径按对角、删、插顺序回溯，重复音节的定位可能不唯一。

|指标|分子和分母或观测单位|
|---|---|
|DEL、del_rate|删除数 D，吞字率 D/N，N 为规范化参考字数。示例 `窗外的银[-杏]叶`。替换用 `[旧→就]`，插入用 `[+啊]`。|
|RAW_CER|字级 (D + S + I)/N。替换 S 与插入 I 单独保留。|
|HEAD_DEL、TAIL_DEL|每句前、后 min(3, 句长) 字中删除数除以对应位置总数。短句首尾可重叠。|
|S1_DEL、S2..N_DEL|首句及后续各句分别汇总 D/N，后续分母为零时记 null。|
|PINYIN_DEL、PINYIN_SER|用 pypinyin 生成无调音节序列，独立对齐并重算 D/N、(D+S+I)/N。“旧信→就信”只产生字替换。记录缺失字、音节、从零开始的参考位置与识别边界。英文保留单个字母，混合语料的 SER 含字母错误，不能用作英语音素率。|
|leading_silence_ms、trailing_silence_ms|首尾低于或等于 −50 dBFS 幅值阈值的时长。全静音时两者均为全长。|
|internal_dropouts|有效首尾之间连续严格全零 **大于 350 ms** 的区间数，保留起点与长度。设计的 180 ms 句间停顿不会单独触发。长停顿需对照句界，低电平淡入可能完全不触发。|
|duration_sec、duration_ratio|原采样数/采样率，及 T(rate) / (T(1×)/rate)。不变速的句间停顿会推高比值。|
|peak_dbfs、clip_count、click_count|混合后 20 log10(最大绝对值)，全零记 null。原始声道中触及 PCM 正负满刻度的样本数。相邻两步反向跳变且幅值都大于 0.5 的孤立脉冲数，仅作排查线索。|
|TTFA、underruns、total_stall_ms|CLI 请求至首 PCM 毫秒数。从首块建立播放时钟，下一块到达晚于已供给时长即记一次欠载并累计缺口。另记最大缺口与整段 RTF。|
|startup_ms、fade_in|AudioTrack start/play 到首条正 gain 日志的间隔，首条增益为零、随后转正记淡入。缺字段留空。该测量不含用户点击到 start，也不等于扬声器实际发声时刻。|

汇总采用微平均，累加计数后相除。历史文件中的相同文字会按实际播放次数计入，不能将重复音频视为独立听者样本。

## 五层因果消融

|层|固定条件与改变项|判读|
|---|---|---|
|1 文本|[官方 Qwen2 字节 BPE](../tools/eval-bench/eval_bench/tokenizer_diff.py) 以 vocab.json 和 merges.txt 排名逐次合并。对照 QTTS0001 区段 2 内的 45K 词表与 pruned_to_orig_ids。原文逐条比较原始 ID，验证 UTF-8 往返，另复刻引擎规范化并检查保字。|单字节率为 DP 单字节 token 数/DP token 总数，含正常 ASCII。另计非 ASCII 字节。ID 分歧只能提示排查词表和切分。|
|2 原速 PCM|两个模型均由 `stream-sim --rate 1 --out …` 保存完整 24 kHz WAV，离线识别只看样本。另用 synth 保存整句对照。|原速已有的删除可沿 AR、Q4、采样、EOS 与文本路径追查。此层无法单独区分各因素。|
|3 倍速|在同一流路径下分别跑 1、1.25、1.50、2.00×。ΔDEL = D(rate) − D(1×)，同时报告字及拼音删除率增量、时长比。|若增量集中在轻声和块尾，优先检查 WSOLA。流首块大小也会随语速改变，快语速还可能增加 ASR 误差，应复听配对片段。|
|4 分块与模型|Qwen3-TTS 1.7B 的逻辑 `--force-single-sentence` 在本仓库实际写作 `synth --mode single`。两条 1× 对照均使用 greedy、seed 42 和相同帧上限，仅一条附加 `--no-chunk`。另对比生产分句流。VoxCPM 1.5 对照生产流与原生 44.1 kHz 整段 synth。|Qwen 两个 greedy 对照用于检查分块。生产流还有自动分句和采样差异。Vox 路径还改变提示复用和采样率。跨模型应比较同文的删除位置。|
|5 实时播放|每个流样本同步记录 9600 B Pull 的 stream-sim 时序。另在没有 CLI 争核的独立窗口采集两个应用的 logcat。|离线完好、模拟欠载提示供给不足。模拟通过但应用出现欠载或零增益淡入时，检查预缓冲、play 顺序、系统混音与停播收尾。|

DP 复刻 Rust 预切分、换行、英文缩写、单数字、Unicode 字母与 64 字节上限，排除控制 token，按“token 数最少，再按原始 ID 和最小”选择，完全同分保留先到路径。引擎分句按硬标点达到 10 字符、软标点达到 42 字符或总长达到 64 字符切分，清洗内部换行并给裸中文行补句号。规范化保字比较只忽略空白、中文逗号和句号，原始字节往返则不忽略任何字符。

## Release Gate

每个模型、模式、速率分别检查以下离线门槛，禁止用其他配置稀释失败。

- **PINYIN_DEL ≤ 0.5%，HEAD_DEL = 0，S1_DEL ≤ 0.5%。**
- **internal_dropouts = 0，clip_count = 0。**
- 全量通过还要求规范化全保字、所有 stream-sim 欠载为 0、两个目标应用都有完整播放窗口、窗口内可见 AudioFlinger 日志，且 **AudioFlinger ACTIVE underrun = 0**。

有任一硬失败输出 FAIL，只有完整真机全量数据才能签发 PASS。快跑、host、缺失或歧义证据即使未找到硬失败仍为 INCOMPLETE。独立 WAV 报告只判离线门槛。独立 logcat 报告只判已观察窗口，缺窗口、窗口未闭合或任一窗口中完全没有 AudioFlinger 证据时为 UNKNOWN。

## 小米 15 执行手册

在仓库根目录准备好 uv、Android platform-tools、已授权手机和两个 `target/models/*.qtts` 包。若 arm64-v8a CLI 缺失或早于内核源码，脚本调用现有 Android 构建脚本，需 NDK 与 Rust Android 工具链。确认安装了 Bellbird、阅读且选择了待测 TTS 引擎，记录 APK 版本、语速、音色、屏幕状态与音频路由。脚本只部署 CLI 与两份校验过的模型，不替换 APK。手机需为模型和 repack 留出约 4 GB 空间。

```bash
./scripts/eval-xiaomi15.sh --full
```

1. [入口脚本](../scripts/eval-xiaomi15.sh) 检查连接和 mWakefulness。看到息屏提示请亮屏，避免 HyperOS Doze 的 1.01 GHz 限频影响结果。多设备或隔离服务可设置 `ADB_CMD='adb -P 5038 -s SERIAL'`。不改系统电源设置。
2. 模型准备和 Layer 1 后出现播放提示。默认全量抓取 90 秒，快跑 45 秒，可用 `LIVE_SECONDS=120` 覆盖。先完整播放 Bellbird《秋风旧信》，再从阅读播放同文并停止。避免其他音频、重叠播放或跨越采集边界。脚本不自动点击应用。应用日志窗口结束后自动执行合成。
3. `--full` 覆盖 32 条，每条 8 个双模型倍速流和 3 个整句对照，共 352 个 WAV。长时间连续运行会升温。先用 `./scripts/eval-xiaomi15.sh --quick` 可抽取八类各一条，八条都跑 Qwen 原速流，“灯又灭了。”补齐双模型四速及整句对照，共 18 个 WAV。快跑约两分钟是热缓存预算，尚无本轮真机计时，首次推包、构建和直播窗口另计。
4. 查阅 `target/eval-reports/ablation_report.md` 与同名 JSON、`logcat_audit.md`、`tokenizer_diff.md`。每个 WAV 旁的 .log 保存 CLI 原始统计。抓取仅保留音频相关标签和目标进程记录，`playback.log` 与 `playback.pids.json` 应成对保存。复测前归档报告以免覆盖。详见[命令和输入格式](../tools/eval-bench/README.md)。

[日志解析器](../tools/eval-bench/eval_bench/android_live_audit.py) 通过进程快照、Start proc 或 AudioTrack 行中的包名定位 `io.bellbird.tts` 与 `io.legado.app.release`。用 PID 和可用的 track 标识关联 start/pause/flush/stop。跨进程 HAL/AudioFlinger 事件只归属唯一匹配窗口，歧义会拦截通过。无 track 的系统日志仍可能混入其他声音。ACTIVE underrun 按行计次，只有带明确毫秒数的事件可求和，未知项存在时保留已知部分和，整段总数值记 null。起播零增益期间的欠载标为疑似提前 play，需要对照首次 PCM 写入证据复核。系统若裁剪日志，不能推断真实零欠载。

## 首轮本机基线（内核 551e197）

**本轮未接触手机，无真机播放门禁结论。** 真实分词结果与本机 HF Transformers 4.57.3 的 Qwen2Tokenizer 逐条核对，32/32 一致。裁剪 ID 和分句规范化也分别与当前 Rust Qwen3Tokenizer、split_balanced_sentences 核对，32/32 一致。

- HF 共 1120 个 token，DP 共 1212 个。17/32 条原始 ID 序列完全相同，139/1212 个 DP token 为单字节（11.47%，其中非 ASCII 72 个）。原始字节往返和规范化保字均为 32/32。例：“了一层”的 HF ID 是 `[99593, 99371]`，DP 是 `[34187, 105466]`。生僻文言组四条均一致，连续省略号和破折号存在按字节回退。
- 十份历史 PCM 共 225.134 秒、882 参考字。字级 D/S/I 为 **0/17/0**，RAW_CER 1.9274%。17 处替换均被无调拼音折叠，包括“纸页→纸叶”“半掩→扮演”“门扉→门飞”。PINYIN_DEL 与 PINYIN_SER 均为 0/882。HEAD 和 TAIL 各 0/198，S1 为 0/136，S2…N 为 0/746。内部全零长断裂和削波均为 0，另有 9 个脉冲候选，未判定为可听爆音。
- `repro_autumn` 原速 19.880 秒，1.25× 为 15.995 秒，时长比 1.006，ΔDEL 为 0。fixed 和 m72 各自缺同版本原速基线。M7 两份长段采用不同参考，按 CLI 的 DEFAULT_AUDIOBOOK_PARAGRAPH（Qwen）与 STRESS_NOVEL_PARAGRAPHS[0]（Vox）分别匹配，不做两者之间的同文比较。
- 阳性对照在内存中裁掉 `m72_autumn_125x.wav` 前 500 ms，重跑盲测得到 `[-窗][-外][-的]银杏叶`。此项验证了明显切头的检出能力，无法推断微小辅音缺失的召回率。
- 额外本机验证只合成“灯又灭了。”的 5 条 1× 路径，全部识别正确。Qwen 的两份 greedy 整句 WAV 逐字节相同。x86 标量 Qwen 和 Vox 的 stream-sim 分别报 1 次（4594.4 ms）与 4 次（18618.1 ms）模拟欠载，体现文件保存与实时交付的差别。此时序仅适用于当次宿主机。
