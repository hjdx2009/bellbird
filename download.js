/**
 * Bellbird Download Guide — Centralized Release Configuration & Interactive UI
 * ============================================================================
 * Zero external dependencies.
 *
 * OFFICIAL THREE-TRACK NAMING CONVENTION:
 *   1. Core App APKs (isolated by hardware vendor to avoid proprietary SDK conflicts):
 *      - Qualcomm Snapdragon : bellbird-<ver>-qcom-arm64.apk   (e.g. bellbird-v0.2.0-qcom-arm64.apk)
 *      - MediaTek (reserved) : bellbird-<ver>-mtk-arm64.apk
 *      - CPU only (reserved) : bellbird-<ver>-cpu-arm64.apk
 *   2. Zero-Code Pure-Data ModelPack APKs (shared across Core updates):
 *      - v79 (SM8750 / SD 8 Elite)         : bellbird-model-v1-sd8elite-v79.apk
 *      - v75 (SM8650 / SM8650Q / SD 8 Gen3): bellbird-model-v1-sd8gen3-v75.apk
 *      - v73 (SM8550 / SD 8 Gen 2)         : bellbird-model-v1-sd8gen2-v73.apk
 *      - v69 (SM8475 / SD 8+ Gen 1)        : bellbird-model-v1-sd8g1-v69.apk
 *   3. Hardware Detector:
 *      - Current: Bellbird-Detect.apk (detect-v0.2.0; future releases align to bellbird-detect-<ver>-arm64.apk)
 *
 * HOW TO SWITCH TO v0.2.0 (qcom Core + model-v1 Split Packages):
 *   1. In `RELEASE_CONFIG.chipMode`, set `v79: "split"` (v75/v73/v69 already use "split").
 *   2. In `RELEASE_CONFIG.packages`, flip `status` from `"upcoming"` to `"available"` and
 *      fill in `downloadUrl`, `sha256`, `sha256Url`, `releaseUrl`, and `size` for `core_qcom`
 *      and whichever `model_v79` / `model_v75` / `model_v73` / `model_v69` packs are published.
 *   3. (Optional) Fill `url` (and optional `noteZh`/`noteEn`) inside any package's `mirrors`
 *      array to activate China cloud-drive mirror buttons automatically.
 *   No HTML edits are required.
 */
const RELEASE_CONFIG = {
  repoUrl: "https://github.com/keanji-x/bellbird",
  releasesUrl: "https://github.com/keanji-x/bellbird/releases",
  deviceReportUrl:
    "https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml",
  supportMapUrl: {
    zh: "https://github.com/keanji-x/bellbird/blob/main/README.zh-CN.md#设备与芯片支持地图",
    en: "https://github.com/keanji-x/bellbird/blob/main/README.md#device--chipset-support-map",
  },

  // Active delivery mode per Qualcomm Hexagon NPU target:
  //   "aio"   -> Highlight current all-in-one APK (v0.1.0-beta.1), preview upcoming v0.2.0-qcom + model-v1.
  //   "split" -> Highlight v0.2.0-qcom Core + chip-specific model-v1 ModelPack.
  chipMode: {
    v79: "split",
    v75: "split",
    v73: "split",
    v69: "split",
  },

  packages: {
    // --- Current live all-in-one Beta (v0.1.0-beta.1) ---
    aio_v79: {
      id: "aio_v79",
      status: "available", // "available" | "upcoming"
      kind: "aio",
      version: "v0.1.0-beta.1",
      fileName: "bellbird-v0.1.0-beta.1-sd8elite-arm64.apk",
      size: "1.59 GiB",
      sha256:
        "0f1beddff61c4544ce3ddb25f045fe595cfafbc95724ac5164771f197ff819cc",
      sha256Url:
        "https://github.com/keanji-x/bellbird/releases/download/v0.1.0-beta.1/SHA256SUMS.txt",
      releaseUrl:
        "https://github.com/keanji-x/bellbird/releases/tag/v0.1.0-beta.1",
      downloadUrl:
        "https://github.com/keanji-x/bellbird/releases/download/v0.1.0-beta.1/bellbird-v0.1.0-beta.1-sd8elite-arm64.apk",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
        {
          id: "123pan",
          labelZh: "123 云盘分流",
          labelEn: "123Pan Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },

    // --- Track 1: Core App APKs (by hardware vendor track) ---
    core_qcom: {
      id: "core_qcom",
      status: "available",
      kind: "core",
      version: "v0.2.0",
      fileName: "bellbird-v0.2.0-qcom-arm64.apk",
      size: "42.3 MiB",
      sha256:
        "eb5d351e836e3de843f58762b1e5b85a6d17f4def8e3252547bea1150bc78281",
      sha256Url:
        "https://github.com/keanji-x/bellbird/releases/download/v0.2.0/SHA256SUMS.txt",
      releaseUrl:
        "https://github.com/keanji-x/bellbird/releases/tag/v0.2.0",
      downloadUrl:
        "https://github.com/keanji-x/bellbird/releases/download/v0.2.0/bellbird-v0.2.0-qcom-arm64.apk",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
        {
          id: "123pan",
          labelZh: "123 云盘分流",
          labelEn: "123Pan Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },

    // Reserved Core track for future MediaTek Dimensity NPU plugin
    core_mtk: {
      id: "core_mtk",
      status: "upcoming",
      kind: "core",
      version: "v0.2.0+",
      fileName: "bellbird-v0.2.0-mtk-arm64.apk",
      size: "TBD",
      sha256: "",
      sha256Url: "",
      releaseUrl: "https://github.com/keanji-x/bellbird/releases",
      downloadUrl: "",
      mirrors: [],
    },

    // Reserved Core track for universal ARM64 CPU-only fallback (KleidiAI)
    core_cpu: {
      id: "core_cpu",
      status: "upcoming",
      kind: "core",
      version: "v0.2.0+",
      fileName: "bellbird-v0.2.0-cpu-arm64.apk",
      size: "~20 MiB",
      sha256: "",
      sha256Url: "",
      releaseUrl: "https://github.com/keanji-x/bellbird/releases",
      downloadUrl: "",
      mirrors: [],
    },

    // --- Track 2: Zero-Code Pure-Data ModelPack APKs (model-v1) ---
    model_v79: {
      id: "model_v79",
      status: "available",
      kind: "model",
      version: "model-v1",
      fileName: "bellbird-model-v1-sd8elite-v79.apk",
      size: "1.57 GiB",
      sha256:
        "cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3",
      sha256Url:
        "https://github.com/keanji-x/bellbird/releases/download/model-v1/SHA256SUMS.txt",
      releaseUrl:
        "https://github.com/keanji-x/bellbird/releases/tag/model-v1",
      downloadUrl:
        "https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
        {
          id: "123pan",
          labelZh: "123 云盘分流",
          labelEn: "123Pan Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },

    model_v75: {
      id: "model_v75",
      status: "available",
      kind: "model",
      version: "model-v1",
      fileName: "bellbird-model-v1-sd8gen3-v75.apk",
      size: "1.50 GiB",
      sha256:
        "20082f9cbea790811405a10cabe871b09c94cfc7078b80d5e5051b24bceb45fb",
      sha256Url:
        "https://github.com/keanji-x/bellbird/releases/download/model-v1/SHA256SUMS.txt",
      releaseUrl:
        "https://github.com/keanji-x/bellbird/releases/tag/model-v1",
      downloadUrl:
        "https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
        {
          id: "123pan",
          labelZh: "123 云盘分流",
          labelEn: "123Pan Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },

    model_v73: {
      id: "model_v73",
      status: "upcoming", // Flip to "available" when model-v1 (v73) ships
      kind: "model",
      version: "model-v1",
      fileName: "bellbird-model-v1-sd8gen2-v73.apk",
      size: "~1.55 GiB",
      sha256: "",
      sha256Url: "",
      releaseUrl: "https://github.com/keanji-x/bellbird/releases",
      downloadUrl: "",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
        {
          id: "123pan",
          labelZh: "123 云盘分流",
          labelEn: "123Pan Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },

    model_v69: {
      id: "model_v69",
      status: "upcoming", // Flip to "available" when model-v1 (v69) ships
      kind: "model",
      version: "model-v1",
      fileName: "bellbird-model-v1-sd8g1-v69.apk",
      size: "~1.55 GiB",
      sha256: "",
      sha256Url: "",
      releaseUrl: "https://github.com/keanji-x/bellbird/releases",
      downloadUrl: "",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
        {
          id: "123pan",
          labelZh: "123 云盘分流",
          labelEn: "123Pan Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },

    // --- Track 3: Hardware Detector Tool ---
    // Note: future releases align filename to `bellbird-detect-<ver>-arm64.apk`.
    detect: {
      id: "detect",
      status: "available",
      kind: "detect",
      version: "detect-v0.2.0",
      fileName: "Bellbird-Detect.apk",
      size: "2.56 MiB",
      sha256:
        "b1ed65286519ec4970940618a0d6dcefb7aec99fbeaa14dae3d51eec1072429d",
      sha256Url:
        "https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk.sha256",
      releaseUrl:
        "https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0",
      downloadUrl:
        "https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk",
      mirrors: [
        {
          id: "quark",
          labelZh: "夸克网盘分流",
          labelEn: "Quark Mirror (CN)",
          url: "",
          noteZh: "",
          noteEn: "",
        },
      ],
    },
  },
};

const CHIP_ORDER = ["v79", "v75", "v73", "v69", "other"];

const CHIP_MODEL_MAP = {
  v79: "model_v79",
  v75: "model_v75",
  v73: "model_v73",
  v69: "model_v69",
};

const CHIP_ALIASES = {
  v79: "v79",
  "qnn:v79": "v79",
  sm8750: "v79",
  sd8elite: "v79",
  "8elite": "v79",
  v75: "v75",
  "qnn:v75": "v75",
  sm8650: "v75",
  sm8650q: "v75",
  sd8gen3: "v75",
  "8gen3": "v75",
  v73: "v73",
  "qnn:v73": "v73",
  sm8550: "v73",
  sd8gen2: "v73",
  "8gen2": "v73",
  v69: "v69",
  "qnn:v69": "v69",
  sm8475: "v69",
  sm8450: "v69",
  sd8g1: "v69",
  sd8plusgen1: "v69",
  "8plusgen1": "v69",
  "8gen1": "v69",
  other: "other",
  unknown: "other",
  detect: "other",
  cpu: "other",
  mtk: "other",
};

const COPY = {
  zh: {
    pageTitle: "Bellbird · 选芯片下载引导",
    metaDescription:
      "Bellbird 安卓离线 AI 朗读引擎下载引导页：按手机芯片快速匹配安装包（v79 / v75 / v73 / v69 / Bellbird-Detect）。",
    navListen: "试听样片",
    navHome: "返回首页",
    navGithub: "GitHub",
    langSwitch: "English",
    langSwitchAria: "Switch to English",
    eyebrow: "Android · ARM64 · 100% 离线 · 零联网权限",
    heroTitle: "选好芯片，三步开始离线听书。",
    heroSubtitle:
      "聚焦 VoxCPM2 2.0B（48 kHz）手机端侧 NPU 加速。选择你的芯片后，页面只高亮当前需要下载的包。",
    deepLinkPrefix: "已根据链接参数自动选中芯片：",
    deepLinkSuffix: "（可随时在下方切换）",
    step1Title: "选择你的手机芯片",
    step1Sub: "Bellbird 按高通 Hexagon NPU 架构匹配，同一芯片不限手机品牌。",
    step2Title: "下载为你匹配的安装包",
    step2Sub:
      "仅高亮当前所选芯片需要的文件：高通全系主程序 + 对应芯片零代码模型包。",
    step3Title: "装好后 1 分钟开始听书",
    step3SubOther: "用 2.6 MB 零权限探测工具确认芯片，或帮社区点亮新机型",
    step3SubReady: "无需电脑、无需联网，直接接入系统朗读",
    faqTitle: "常见问题",
    faqSub: "关于三轨道分包、模型包无桌面图标、系统 TTS 接入与离线隐私",
    chips: {
      v79: {
        index: "01",
        title: "骁龙 8 至尊版",
        code: "SM8750 · qnn:v79",
        devices: "小米 15、一加 13、iQOO 13、真我 GT7 Pro、三星 S25 系列等",
      },
      v75: {
        index: "02",
        title: "骁龙 8 Gen 3 / 平板",
        code: "SM8650 / SM8650Q · qnn:v75",
        devices: "小米 14、一加 12、联想小新 Pad Pro GT（TB710FU）等",
      },
      v73: {
        index: "03",
        title: "骁龙 8 Gen 2",
        code: "SM8550 · qnn:v73",
        devices: "小米 13、一加 11、红米 K60 Pro、三星 S23 系列等",
      },
      v69: {
        index: "04",
        title: "骁龙 8+ / 8 Gen 1",
        code: "SM8475 / SM8450 · qnn:v69",
        devices: "红米 K60（已实机验证）、小米 12S 系列、一加 Ace Pro 等",
      },
      other: {
        index: "05",
        title: "其他芯片 / 不确定",
        code: "天玑 / 麒麟 / Exynos / 7 系等",
        devices: "联发科、三星、Google Tensor、骁龙 7/8s 系或不清楚芯片代号",
      },
    },
    statusLabels: {
      chipAvailableAio: "现已可用 · v0.1.0-beta.1",
      chipAvailableSplit: "现已可用 · v0.2.0 分级包",
      chipUpcomingSplit: "即将上线 · v0.2.0 分级包",
      chipDetect: "先测芯片 · 1 分钟",
      pkgAvailable: "当前可用",
      pkgUpcoming: "即将上线",
      pkgTool: "硬件探测工具",
    },
    kindLabels: {
      aio: "一体包 · 单 APK 即装即用",
      core: "主程序 Core · 高通全系通用",
      model: "芯片模型包 · 零代码纯数据",
      detect: "独立探测工具 · 0 权限",
    },
    groupLabels: {
      recommended: "当前建议下载",
      splitRequired: "需依次安装以下 2 个包（高通主程序 + 对应芯片模型包）",
      upcomingPreview: "即将上线 · v0.2.0-qcom 主程序 + model-v1 模型包预览",
      optionalTool: "不确定型号？可选辅助探测工具",
    },
    notices: {
      v79Aio:
        "骁龙 8 至尊版（SM8750 / v79）现已可一键下载 v0.1.0-beta.1 一体包（小米 15 真机 48 kHz Full-NPU 验证，1.60× 实时 / 232 ms 首包）。后续 v0.2.0 将拆分为高通通用主程序（bellbird-v0.2.0-qcom-arm64.apk）+ v79 纯数据模型包。",
      v79Split:
        "骁龙 8 至尊版（SM8750 / v79）已完成小米 15 真机 48 kHz Full-NPU 验证（1.60× 实时 / 232 ms 首包）：请依次安装 42.3 MiB 高通主程序与 v79 模型包，后续升级主程序无需重下大模型。",
      v75Upcoming:
        "SM8650 / SM8650Q（含联想小新 Pad Pro GT TB710FU）已合入芯片注册表，请先运行 Bellbird-Detect 确认芯片并关注 Releases。",
      v75Split:
        "骁龙 8 Gen 3 / SM8650Q（qnn:v75，含联想小新 Pad Pro GT TB710FU）已发布社区测试模型包（QNN 2.48.0 离线编译）：请依次安装高通主程序与 v75 模型包，欢迎回传真机测试反馈点亮 Verified！",
      v73Upcoming:
        "骁龙 8 Gen 2（SM8550 / qnn:v73）已内置兼容配置，正等待首台真机提交 Detect 报告并编译对应模型包，欢迎先跑 Bellbird-Detect 帮社区点亮！",
      v73Split:
        "骁龙 8 Gen 2（SM8550 / qnn:v73）分级包已就绪：请依次安装高通主程序与 v73 模型包。",
      v69Upcoming:
        "骁龙 8+ Gen 1（SM8475 / qnn:v69）已在红米 K60 完成实机 Hybrid HTP 验证，v69 独立模型包（bellbird-model-v1-sd8g1-v69.apk）即将上架，可先用 Detect 核对机型并关注 Releases。",
      v69Split:
        "骁龙 8+ / 8 Gen 1（SM8475 / qnn:v69）分级包已就绪：请依次安装高通主程序与 v69 模型包。",
      other:
        "不确定芯片型号，或正在使用天玑、麒麟、Exynos、Tensor、骁龙 7/8s 系？先装 2.56 MiB 零权限的 Bellbird-Detect（独立工具、不会覆盖主应用），2 秒看清芯片代号并一键复制硬件报告。未来还将按阵营提供 -mtk-arm64 与 -cpu-arm64 主程序轨道。",
    },
    pkgCopy: {
      aio_v79: {
        title: "Bellbird 主应用一体包（骁龙 8 至尊版）",
        desc: "内置完整 VoxCPM2 2.0B（原生 48 kHz Full-NPU）权重与运行时，单个 APK 安装即可离线听书，无需额外模型包。",
      },
      core_qcom: {
        title: "Bellbird Core · 高通通用主程序",
        desc: "高通骁龙全系（v69–v81）统一主程序（42.3 MiB），仅含高通运行时、极简暗色 UI 与原生系统 TTS 服务，与联发科 / CPU 轨道解耦无 SDK 污染。",
      },
      core_mtk: {
        title: "Bellbird Core · 联发科主程序（预留轨道）",
        desc: "未来面向天玑 NPU 插件的独立主程序轨道，与高通闭源 SDK 严格隔离。",
      },
      core_cpu: {
        title: "Bellbird Core · 通用 CPU 主程序（预留轨道）",
        desc: "面向所有 64 位 ARM64 安卓设备的轻量纯 CPU（Arm KleidiAI）离线朗读轨道。",
      },
      model_v79: {
        title: "Bellbird ModelPack · v79 模型包",
        desc: "专为骁龙 8 至尊版（SM8750 / qnn:v79）离线编译的零代码纯数据模型包，安装后无桌面图标，由高通主程序自动发现。",
      },
      model_v75: {
        title: "Bellbird ModelPack · v75 模型包",
        desc: "专为骁龙 8 Gen 3 / SM8650Q 平板（qnn:v75）离线编译的零代码纯数据模型包，安装后无桌面图标，由高通主程序自动发现。",
      },
      model_v73: {
        title: "Bellbird ModelPack · v73 模型包",
        desc: "专为骁龙 8 Gen 2（SM8550 / qnn:v73）离线编译的零代码纯数据模型包，安装后无桌面图标，由高通主程序自动发现。",
      },
      model_v69: {
        title: "Bellbird ModelPack · v69 模型包",
        desc: "专为骁龙 8+ / 8 Gen 1（SM8475 / SM8450 / qnn:v69）编译的零代码纯数据模型包，安装后无桌面图标，由高通主程序自动发现。",
      },
      detect: {
        title: "Bellbird-Detect 硬件检测工具",
        desc: "2.56 MiB 独立正式签名 APK，0 联网权限、0 敏感权限。打开点击检测，2 秒识别芯片代号与 NPU 就绪状态。",
      },
    },
    metaFile: "文件名",
    metaSize: "体积",
    metaSha: "SHA-256",
    btnDownloadGithub: "GitHub 直链下载",
    btnReleasePage: "发布页与说明",
    btnShaFile: "校验文件",
    btnUpcomingWatch: "即将发布 · 前往 Releases 关注 ↗",
    btnSubmitReport: "提交设备硬件报告 ↗",
    btnSupportMap: "查看芯片支持地图 ↗",
    communityCardTitle: "帮社区点亮你的芯片",
    communityCardDesc:
      "在 Bellbird-Detect 中点「复制报告」并粘贴到 GitHub 设备报告表单，无需电脑与代码即可协助点亮骁龙 8 Gen 2 / 8 Gen 3、天玑及其他跨厂商芯片。",
    guideSteps: {
      v79Aio: [
        {
          title: "安装一体包 APK",
          body: "下载 bellbird-v0.1.0-beta.1-sd8elite-arm64.apk 并安装（1.59 GiB，已内置完整 2.0B 模型与 v79 离线图）。",
        },
        {
          title: "设为系统首选朗读引擎",
          body: "打开 Bellbird，点底部「设为手机朗读引擎」，在安卓文字转语音设置里勾选 Bellbird。",
        },
        {
          title: "回到阅读软件开始听书",
          body: "打开阅读（Legado）、静读天下等支持系统朗读的 App，选择「系统默认语音 / 系统 TTS」点击朗读即可。",
        },
      ],
      split: [
        {
          title: "依次安装高通主程序 + 芯片模型包",
          body: "先装 bellbird-v0.2.0-qcom-arm64.apk，再装对应芯片的 model-v1 模型包（纯数据模型包没有桌面图标属正常现象）。",
        },
        {
          title: "设为系统首选朗读引擎",
          body: "打开 Bellbird 主程序确认已识别模型，点底部「设为手机朗读引擎」并在系统文字转语音中勾选 Bellbird。",
        },
        {
          title: "回到阅读软件开始听书",
          body: "在阅读（Legado）、静读天下等 App 中选择系统 TTS 朗读，息屏后台即可 100% 离线稳播。",
        },
      ],
      chipUpcoming: [
        {
          title: "先用 Detect 确认芯片代号",
          body: "安装 2.56 MiB 的 Bellbird-Detect.apk 运行检测，确认芯片架构标签（v75 / v73 / v69）。",
        },
        {
          title: "待 v0.2.0 上线后安装两个包",
          body: "v0.2.0 发布后回到本页，下载高通主程序（-qcom-arm64.apk）+ 对应芯片模型包（model-v1）即可。",
        },
        {
          title: "提交硬件报告加速点亮（推荐）",
          body: "在 Detect 里点「复制报告」提交至设备适配表单，帮我们确认你机型的 soc_id 与 CDSP 状态。",
        },
      ],
      other: [
        {
          title: "安装并运行 Bellbird-Detect",
          body: "下载 2.56 MiB 的 Bellbird-Detect.apk，打开后点击「运行硬件检测」，约 2 秒生成芯片与 NPU 报告。",
        },
        {
          title: "核对芯片架构标签",
          body: "若报告显示 qnn:v79 / v75 / v73 / v69，直接切回上方对应芯片卡片即可查看专属安装包。",
        },
        {
          title: "一键复制报告点亮机型",
          body: "若为天玑、麒麟、Exynos 或其他芯片，点「复制报告」提交至 GitHub 设备硬件报告表单，零代码协助适配。",
        },
      ],
    },
    faqs: [
      {
        q: "为什么拆成「按阵营分轨主程序 + 芯片模型包」？",
        a: "Bellbird 主程序按硬件阵营分轨（如高通全系统一为 bellbird-<ver>-qcom-arm64.apk，未来预留 -mtk-arm64 与 -cpu-arm64），既避免不同厂商闭源 SDK 互相污染、又把主程序压在约 35 MB；而 2.0B 模型权重与各 NPU 离线图单独打成零代码纯数据 ModelPack（约 1.55 GiB）。以后修 Bug 或加功能只需更新几十 MB 主程序，无需每次重下 1.6 GiB。",
      },
      {
        q: "模型包安装后为什么在手机桌面上找不到图标？",
        a: "这是刻意设计的。ModelPack 是零代码纯数据包 APK，刻意不注册桌面启动器入口，避免在桌面多出一个无用图标。装好后直接打开 Bellbird 主程序，主程序会自动识别并加载模型；如需卸载释放空间，在安卓「设置 → 应用管理」中找到对应模型包卸载即可。",
      },
      {
        q: "如何设为安卓系统 TTS，接入阅读（Legado）等软件？",
        a: "安装并打开 Bellbird，点击底部的「设为手机朗读引擎」（或手动前往：系统设置 → 无障碍 / 更多设置 → 文字转语音输出 → 将首选引擎切换为 Bellbird）。接着打开阅读（Legado）、静读天下、微信读书等支持系统朗读的软件，在朗读设置里选用「系统默认 / 系统 TTS」即可离线听书。",
      },
      {
        q: "Bellbird 需要联网吗？「0 联网权限」是什么意思？",
        a: "全程不需要联网。Bellbird 主应用与 Bellbird-Detect 在 AndroidManifest.xml 中都彻底移除了 INTERNET（网络访问）与 QUERY_ALL_PACKAGES 权限——从安卓系统底层保证 100% 离线、零数据上传、零遥测，你的书籍文本、参考音频与硬件报告只保留在你自己的手机上。",
      },
    ],
    footerBack: "返回试听首页",
    footerReleases: "GitHub Releases",
    footerSupport: "芯片支持地图",
    footerReport: "提交设备报告",
    footerLicense: "Apache-2.0 开源 · 100% 离线端侧语音",
  },

  en: {
    pageTitle: "Bellbird · Chipset Download Guide",
    metaDescription:
      "Pick your Android chipset to download the right Bellbird offline AI TTS package (v79 / v75 / v73 / v69 / Bellbird-Detect).",
    navListen: "Listen",
    navHome: "Home",
    navGithub: "GitHub",
    langSwitch: "简体中文",
    langSwitchAria: "切换到简体中文",
    eyebrow: "Android · ARM64 · 100% Offline · Zero Network Permission",
    heroTitle: "Pick your chipset. Start listening offline.",
    heroSubtitle:
      "On-device NPU acceleration for VoxCPM2 2.0B (48 kHz). Select your phone’s chip to highlight only the file(s) you need.",
    deepLinkPrefix: "Pre-selected from link:",
    deepLinkSuffix: "(switch anytime below)",
    step1Title: "Choose your chipset",
    step1Sub:
      "Bellbird matches by Qualcomm Hexagon NPU architecture, regardless of phone brand.",
    step2Title: "Download your matched package(s)",
    step2Sub:
      "Only the files needed for your selected chipset are highlighted: Qualcomm Core app + matching zero-code ModelPack.",
    step3Title: "Start reading in 1 minute",
    step3SubOther:
      "Verify your chip with the 2.6 MB zero-permission detector or help unlock your device",
    step3SubReady:
      "No PC and no internet required—plugs directly into Android system TTS",
    faqTitle: "FAQ",
    faqSub: "Three-track split packages, system TTS setup, and offline privacy",
    chips: {
      v79: {
        index: "01",
        title: "Snapdragon 8 Elite",
        code: "SM8750 · qnn:v79",
        devices:
          "Xiaomi 15, OnePlus 13, iQOO 13, realme GT7 Pro, Galaxy S25 series…",
      },
      v75: {
        index: "02",
        title: "Snapdragon 8 Gen 3 / Tablet",
        code: "SM8650 / SM8650Q · qnn:v75",
        devices:
          "Xiaomi 14, OnePlus 12, Lenovo Xiaoxin Pad Pro GT (TB710FU)…",
      },
      v73: {
        index: "03",
        title: "Snapdragon 8 Gen 2",
        code: "SM8550 · qnn:v73",
        devices: "Xiaomi 13, OnePlus 11, Redmi K60 Pro, Galaxy S23 series…",
      },
      v69: {
        index: "04",
        title: "Snapdragon 8+ / 8 Gen 1",
        code: "SM8475 / SM8450 · qnn:v69",
        devices:
          "Redmi K60 (real-device verified), Xiaomi 12S series, OnePlus 10T…",
      },
      other: {
        index: "05",
        title: "Other Chipset / Not Sure",
        code: "Dimensity / Exynos / Tensor / 7-series",
        devices:
          "MediaTek, Exynos, Tensor, Snapdragon 7/8s series, or unsure",
      },
    },
    statusLabels: {
      chipAvailableAio: "Available · v0.1.0-beta.1",
      chipAvailableSplit: "Available · v0.2.0 Split",
      chipUpcomingSplit: "Upcoming · v0.2.0 Split",
      chipDetect: "1-min Check · Detect",
      pkgAvailable: "Available Now",
      pkgUpcoming: "Coming Soon",
      pkgTool: "Hardware Detector",
    },
    kindLabels: {
      aio: "All-in-One · Single APK",
      core: "Core App · Unified Qualcomm",
      model: "ModelPack · Zero-Code Data APK",
      detect: "Standalone Tool · 0 Permissions",
    },
    groupLabels: {
      recommended: "Recommended Download",
      splitRequired:
        "Install Both Packages (Qualcomm Core App + Chipset ModelPack)",
      upcomingPreview:
        "Coming Soon · v0.2.0-qcom Core + model-v1 ModelPack Preview",
      optionalTool: "Not sure about your SoC? Optional Quick Check",
    },
    notices: {
      v79Aio:
        "Snapdragon 8 Elite (SM8750 / v79) is ready today with the v0.1.0-beta.1 all-in-one APK (verified on Xiaomi 15 at 48 kHz Full-NPU, 1.60× realtime / 232 ms first chunk). Upcoming v0.2.0 splits into the unified Qualcomm Core (bellbird-v0.2.0-qcom-arm64.apk) + v79 data ModelPack.",
      v79Split:
        "Snapdragon 8 Elite (SM8750 / v79) is verified on Xiaomi 15 (48 kHz Full-NPU, 1.60× realtime / 232 ms first chunk): install the 42.3 MiB Qualcomm Core app plus the v79 ModelPack so future app updates stay tiny.",
      v75Upcoming:
        "SM8650 / SM8650Q (including Lenovo Xiaoxin Pad Pro GT TB710FU) is registered in Bellbird HAL. Run Bellbird-Detect and watch GitHub Releases.",
      v75Split:
        "Snapdragon 8 Gen 3 / SM8650Q (qnn:v75, including Lenovo Xiaoxin Pad Pro GT TB710FU) community-test ModelPack is live (offline-compiled with QNN 2.48.0): install the Qualcomm Core app and the v75 ModelPack, and share your test result to promote it to Verified!",
      v73Upcoming:
        "Snapdragon 8 Gen 2 (SM8550 / qnn:v73) compatibility is built into HAL and awaiting real-device Detect reports ahead of its ModelPack build. Run Bellbird-Detect to help verify your device.",
      v73Split:
        "Snapdragon 8 Gen 2 (SM8550 / qnn:v73) split packages are ready: install the Qualcomm Core app and the v73 ModelPack.",
      v69Upcoming:
        "Snapdragon 8+ Gen 1 (SM8475 / qnn:v69) is real-device verified on Redmi K60 (Hybrid HTP). Its standalone ModelPack (bellbird-model-v1-sd8g1-v69.apk) is coming soon.",
      v69Split:
        "Snapdragon 8+ / 8 Gen 1 (SM8475 / qnn:v69) split packages are ready: install the Qualcomm Core app and the v69 ModelPack.",
      other:
        "Unsure about your chipset, or using Dimensity, Exynos, Tensor, or Snapdragon 7/8s? Install the 2.56 MiB zero-permission Bellbird-Detect (separate from the main app) to inspect your SoC in 2 seconds and copy a hardware report. Dedicated -mtk-arm64 and -cpu-arm64 Core tracks are reserved for future releases.",
    },
    pkgCopy: {
      aio_v79: {
        title: "Bellbird All-in-One APK (Snapdragon 8 Elite)",
        desc: "Bundles the full VoxCPM2 2.0B (native 48 kHz Full-NPU) weights and runtime in one APK. Install and listen offline immediately.",
      },
      core_qcom: {
        title: "Bellbird Core · Unified Qualcomm App",
        desc: "One Core APK (42.3 MiB) for all supported Snapdragon tiers (v69–v81)—dark UI, native Android TTS service, and Qualcomm runtime isolated from other vendor SDKs.",
      },
      core_mtk: {
        title: "Bellbird Core · MediaTek Track (Reserved)",
        desc: "Reserved Core track for future MediaTek Dimensity NPU plugins, strictly isolated from Qualcomm proprietary SDKs.",
      },
      core_cpu: {
        title: "Bellbird Core · Universal CPU Track (Reserved)",
        desc: "Reserved lightweight Arm KleidiAI CPU-only track for all 64-bit ARM64 Android devices.",
      },
      model_v79: {
        title: "Bellbird ModelPack · v79",
        desc: "Zero-code pure-data VoxCPM2 2.0B ModelPack compiled for Snapdragon 8 Elite (SM8750 / qnn:v79). No launcher icon—auto-discovered by the Core app.",
      },
      model_v75: {
        title: "Bellbird ModelPack · v75",
        desc: "Zero-code pure-data VoxCPM2 2.0B ModelPack compiled for Snapdragon 8 Gen 3 / SM8650Q tablets (qnn:v75). No launcher icon—auto-discovered by the Core app.",
      },
      model_v73: {
        title: "Bellbird ModelPack · v73",
        desc: "Zero-code pure-data VoxCPM2 2.0B ModelPack compiled for Snapdragon 8 Gen 2 (SM8550 / qnn:v73). No launcher icon—auto-discovered by the Core app.",
      },
      model_v69: {
        title: "Bellbird ModelPack · v69",
        desc: "Zero-code pure-data VoxCPM2 2.0B ModelPack compiled for Snapdragon 8+ / 8 Gen 1 (SM8475 / SM8450 / qnn:v69). No launcher icon—auto-discovered by the Core app.",
      },
      detect: {
        title: "Bellbird-Detect Hardware Checker",
        desc: "2.56 MiB signed standalone APK with zero network or sensitive permissions. Identifies your SoC and NPU readiness in 2 seconds.",
      },
    },
    metaFile: "File",
    metaSize: "Size",
    metaSha: "SHA-256",
    btnDownloadGithub: "Download from GitHub",
    btnReleasePage: "Release Notes",
    btnShaFile: "Checksum",
    btnUpcomingWatch: "Coming Soon · Watch Releases ↗",
    btnSubmitReport: "Submit Device Report ↗",
    btnSupportMap: "Chipset Support Map ↗",
    communityCardTitle: "Help Unlock Your Chipset",
    communityCardDesc:
      "Tap “Copy Report” inside Bellbird-Detect and paste it into the GitHub Device Report form—no PC or coding needed to help verify Snapdragon 8 Gen 2 / 3, Dimensity, and other chipsets.",
    guideSteps: {
      v79Aio: [
        {
          title: "Install the all-in-one APK",
          body: "Download and install bellbird-v0.1.0-beta.1-sd8elite-arm64.apk (1.59 GiB, includes full 2.0B weights and v79 graphs).",
        },
        {
          title: "Set as preferred system TTS",
          body: "Open Bellbird and tap “Set as system TTS engine” (or go to Android Settings → Text-to-speech output → select Bellbird).",
        },
        {
          title: "Open your reading app",
          body: "In Legado, Moon+ Reader, or any reader supporting Android TTS, choose System TTS and start listening offline.",
        },
      ],
      split: [
        {
          title: "Install Qualcomm Core + ModelPack",
          body: "Install bellbird-v0.2.0-qcom-arm64.apk first, then install your chipset’s model-v1 ModelPack APK (having no launcher icon for the data pack is expected).",
        },
        {
          title: "Set as preferred system TTS",
          body: "Open Bellbird to verify the model is detected, then choose Bellbird as your preferred engine in Android Text-to-speech settings.",
        },
        {
          title: "Open your reading app",
          body: "Select System TTS inside Legado, Moon+ Reader, or any compatible reader for 100% offline screen-off narration.",
        },
      ],
      chipUpcoming: [
        {
          title: "Confirm your SoC with Detect",
          body: "Install the 2.56 MiB Bellbird-Detect.apk and run a 2-second check to confirm your NPU tier (v75 / v73 / v69).",
        },
        {
          title: "Install Core + ModelPack on release",
          body: "Once v0.2.0 ships, return here to grab bellbird-v0.2.0-qcom-arm64.apk and your matching model-v1 ModelPack.",
        },
        {
          title: "Share a device report (recommended)",
          body: "Tap “Copy Report” in Detect and submit it via our Device Report form so we can verify your exact soc_id and CDSP readiness.",
        },
      ],
      other: [
        {
          title: "Install & run Bellbird-Detect",
          body: "Download the 2.56 MiB Bellbird-Detect.apk and tap “Run Hardware Check”—takes ~2 seconds completely offline.",
        },
        {
          title: "Check your NPU target tag",
          body: "If Detect shows qnn:v79 / v75 / v73 / v69, switch to that card in Step 1 above to get your matched packages.",
        },
        {
          title: "Copy report to unlock support",
          body: "For Dimensity, Exynos, Tensor, or other SoCs, tap “Copy Report” and submit it via the GitHub Device Report form.",
        },
      ],
    },
    faqs: [
      {
        q: "Why split into vendor-track Core APKs + chipset ModelPacks?",
        a: "Bellbird separates Core APKs by hardware vendor (e.g. bellbird-<ver>-qcom-arm64.apk for all Qualcomm tiers, with -mtk-arm64 and -cpu-arm64 tracks reserved) to keep proprietary vendor SDKs cleanly isolated and keep the Core APK around ~35 MB. Meanwhile, the 2.0B model weights and NPU offline graphs live in zero-code pure-data ModelPack APKs (~1.55 GiB), so app updates never force a 1.6 GiB re-download.",
      },
      {
        q: "Why does the ModelPack have no launcher icon?",
        a: "By design. The ModelPack is a zero-code pure-data APK with no LAUNCHER activity so it doesn’t clutter your home screen. Open the main Bellbird app and it will automatically locate and load the installed model. To free storage later, uninstall the ModelPack from Android Settings → Apps.",
      },
      {
        q: "How do I set Bellbird as system TTS for Legado or other readers?",
        a: "Open Bellbird and tap “Set as system TTS engine” (or navigate to Android Settings → Accessibility / System → Text-to-speech output → Preferred engine → Bellbird). Then open Legado, Moon+ Reader, or any reader that supports Android system TTS and select System TTS.",
      },
      {
        q: "Does Bellbird need internet access? What does zero INTERNET permission mean?",
        a: "Never. Both the Bellbird app and Bellbird-Detect completely omit android.permission.INTERNET and QUERY_ALL_PACKAGES from AndroidManifest.xml. The OS itself guarantees 100% offline operation with zero telemetry—your books, voice prompts, and hardware reports never leave your phone.",
      },
    ],
    footerBack: "Audio Samples",
    footerReleases: "GitHub Releases",
    footerSupport: "Chipset Support Map",
    footerReport: "Submit Device Report",
    footerLicense: "Apache-2.0 Open Source · 100% On-Device",
  },
};

function resolveLang(searchParams) {
  const param = (searchParams.get("lang") || "").trim().toLowerCase();
  if (param === "en") return "en";
  if (param === "zh" || param === "zh-cn" || param === "zh-hans") return "zh";
  const langs =
    Array.isArray(navigator.languages) && navigator.languages.length
      ? navigator.languages
      : [navigator.language || "zh"];
  return langs.some((l) => String(l).toLowerCase().startsWith("zh"))
    ? "zh"
    : "en";
}

function resolveChip(searchParams) {
  const raw = (searchParams.get("chip") || "").trim().toLowerCase();
  if (raw && Object.prototype.hasOwnProperty.call(CHIP_ALIASES, raw)) {
    return { chip: CHIP_ALIASES[raw], fromParam: true };
  }
  return { chip: "v79", fromParam: false };
}

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "className") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(
      typeof child === "string" ? document.createTextNode(child) : child,
    );
  }
  return node;
}

function makeDownloadIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.9");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function makeChevronIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("class", "faq-chevron");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M5 7.5 10 12.5 15 7.5");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.8");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function shortSha(hash) {
  if (!hash) return "";
  return hash.length > 16 ? hash.slice(0, 8) + "…" + hash.slice(-6) : hash;
}

function isSplitLive(chipId) {
  const modelKey = CHIP_MODEL_MAP[chipId];
  if (!modelKey) return false;
  const core = RELEASE_CONFIG.packages.core_qcom;
  const model = RELEASE_CONFIG.packages[modelKey];
  return (
    RELEASE_CONFIG.chipMode[chipId] === "split" &&
    core.status === "available" &&
    Boolean(core.downloadUrl) &&
    model.status === "available" &&
    Boolean(model.downloadUrl)
  );
}

const initialParams = new URLSearchParams(location.search);
const initialChipState = resolveChip(initialParams);

const state = {
  lang: resolveLang(initialParams),
  chip: initialChipState.chip,
  deepLinked: initialChipState.fromParam,
};

function syncUrl() {
  const next = new URLSearchParams(location.search);
  next.set("lang", state.lang);
  next.set("chip", state.chip);
  const url = `${location.pathname}?${next.toString()}${location.hash}`;
  history.replaceState(null, "", url);
}

function getChipBadge(chipId, t) {
  if (chipId === "other") {
    return { text: t.statusLabels.chipDetect, tone: "tool" };
  }
  if (isSplitLive(chipId)) {
    return { text: t.statusLabels.chipAvailableSplit, tone: "ready" };
  }
  if (
    chipId === "v79" &&
    RELEASE_CONFIG.packages.aio_v79.status === "available" &&
    Boolean(RELEASE_CONFIG.packages.aio_v79.downloadUrl)
  ) {
    return { text: t.statusLabels.chipAvailableAio, tone: "ready" };
  }
  return { text: t.statusLabels.chipUpcomingSplit, tone: "upcoming" };
}

function renderPackageCard(pkgId, options, t) {
  const pkg = RELEASE_CONFIG.packages[pkgId];
  const text = t.pkgCopy[pkgId];
  const isAvailable = pkg.status === "available" && Boolean(pkg.downloadUrl);

  let statusText = t.statusLabels.pkgUpcoming;
  let statusTone = "upcoming";
  if (pkg.kind === "detect") {
    statusText = t.statusLabels.pkgTool;
    statusTone = "tool";
  } else if (isAvailable) {
    statusText = t.statusLabels.pkgAvailable;
    statusTone = "ready";
  }

  const cardClass = [
    "pkg-card",
    options.primary ? "pkg-card--primary" : "",
    options.muted ? "pkg-card--muted" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const metaItems = [
    el(
      "span",
      { className: "pkg-meta-item" },
      `${t.metaFile}: `,
      el("code", { text: pkg.fileName }),
    ),
    el(
      "span",
      { className: "pkg-meta-item" },
      `${t.metaSize}: `,
      el("strong", { text: pkg.size }),
    ),
  ];
  if (pkg.sha256) {
    metaItems.push(
      el(
        "span",
        { className: "pkg-meta-item" },
        `${t.metaSha}: `,
        el("code", { text: shortSha(pkg.sha256), title: pkg.sha256 }),
      ),
    );
  }

  const actions = [];
  if (isAvailable) {
    actions.push(
      el(
        "a",
        {
          className: options.primary ? "btn btn--primary" : "btn btn--secondary",
          href: pkg.downloadUrl,
          target: "_blank",
          rel: "noopener",
        },
        makeDownloadIcon(),
        `${t.btnDownloadGithub} (${pkg.size})`,
      ),
    );

    const activeMirrors = (pkg.mirrors || []).filter((m) => Boolean(m.url));
    for (const mirror of activeMirrors) {
      const label = state.lang === "en" ? mirror.labelEn : mirror.labelZh;
      const note = state.lang === "en" ? mirror.noteEn : mirror.noteZh;
      actions.push(
        el(
          "a",
          {
            className: "btn btn--secondary",
            href: mirror.url,
            target: "_blank",
            rel: "noopener",
          },
          label,
          note
            ? el("span", { className: "mirror-note", text: `(${note})` })
            : null,
        ),
      );
    }

    if (pkg.releaseUrl) {
      actions.push(
        el(
          "a",
          {
            className: "btn btn--ghost",
            href: pkg.releaseUrl,
            target: "_blank",
            rel: "noopener",
          },
          t.btnReleasePage,
        ),
      );
    }
    if (pkg.sha256Url) {
      actions.push(
        el(
          "a",
          {
            className: "btn btn--ghost",
            href: pkg.sha256Url,
            target: "_blank",
            rel: "noopener",
          },
          t.btnShaFile,
        ),
      );
    }
  } else {
    actions.push(
      el(
        "a",
        {
          className: "btn btn--secondary",
          href: pkg.releaseUrl || RELEASE_CONFIG.releasesUrl,
          target: "_blank",
          rel: "noopener",
        },
        t.btnUpcomingWatch,
      ),
    );
  }

  return el(
    "article",
    { className: cardClass },
    el(
      "div",
      { className: "pkg-head" },
      el("span", { className: `badge badge--${statusTone}`, text: statusText }),
      el("span", {
        className: "tag-pill",
        text: `${pkg.version} · ${t.kindLabels[pkg.kind]}`,
      }),
    ),
    el("h3", { className: "pkg-title", text: text.title }),
    el("p", { className: "pkg-desc", text: text.desc }),
    el("div", { className: "pkg-meta" }, ...metaItems),
    el("div", { className: "pkg-actions" }, ...actions),
  );
}

function renderCommunityCard(t) {
  return el(
    "article",
    { className: "pkg-card" },
    el(
      "div",
      { className: "pkg-head" },
      el("span", { className: "badge badge--tool", text: "GitHub Issue" }),
      el("span", {
        className: "tag-pill",
        text: state.lang === "en" ? "No PC Required" : "纯手机 1 分钟",
      }),
    ),
    el("h3", { className: "pkg-title", text: t.communityCardTitle }),
    el("p", { className: "pkg-desc", text: t.communityCardDesc }),
    el(
      "div",
      { className: "pkg-actions" },
      el(
        "a",
        {
          className: "btn btn--secondary",
          href: RELEASE_CONFIG.deviceReportUrl,
          target: "_blank",
          rel: "noopener",
        },
        t.btnSubmitReport,
      ),
      el(
        "a",
        {
          className: "btn btn--ghost",
          href: RELEASE_CONFIG.supportMapUrl[state.lang],
          target: "_blank",
          rel: "noopener",
        },
        t.btnSupportMap,
      ),
    ),
  );
}

function renderPackages(t) {
  const container = document.getElementById("pkg-stage");
  container.replaceChildren();

  if (state.chip === "v79") {
    const splitLive = isSplitLive("v79");
    container.append(
      el("div", {
        className: "dl-notice",
        text: splitLive ? t.notices.v79Split : t.notices.v79Aio,
      }),
    );

    if (splitLive) {
      container.append(
        el(
          "div",
          { className: "pkg-group" },
          el("div", {
            className: "pkg-group-label",
            text: t.groupLabels.splitRequired,
          }),
          el(
            "div",
            { className: "pkg-grid" },
            renderPackageCard("core_qcom", { primary: true }, t),
            renderPackageCard("model_v79", { primary: true }, t),
          ),
        ),
      );
    } else {
      container.append(
        el(
          "div",
          { className: "pkg-group" },
          el("div", {
            className: "pkg-group-label",
            text: t.groupLabels.recommended,
          }),
          el(
            "div",
            { className: "pkg-grid" },
            renderPackageCard("aio_v79", { primary: true }, t),
          ),
        ),
        el(
          "div",
          { className: "pkg-group" },
          el("div", {
            className: "pkg-group-label",
            text: t.groupLabels.upcomingPreview,
          }),
          el(
            "div",
            { className: "pkg-grid" },
            renderPackageCard("core_qcom", { muted: true }, t),
            renderPackageCard("model_v79", { muted: true }, t),
          ),
        ),
      );
    }

    container.append(
      el(
        "div",
        { className: "pkg-group" },
        el("div", {
          className: "pkg-group-label",
          text: t.groupLabels.optionalTool,
        }),
        el(
          "div",
          { className: "pkg-grid" },
          renderPackageCard("detect", { muted: true }, t),
        ),
      ),
    );
    return;
  }

  if (Object.prototype.hasOwnProperty.call(CHIP_MODEL_MAP, state.chip)) {
    const splitLive = isSplitLive(state.chip);
    const modelKey = CHIP_MODEL_MAP[state.chip];
    const noticeKey = splitLive
      ? `${state.chip}Split`
      : `${state.chip}Upcoming`;

    container.append(
      el("div", {
        className: "dl-notice",
        text: t.notices[noticeKey],
      }),
      el(
        "div",
        { className: "pkg-group" },
        el("div", {
          className: "pkg-group-label",
          text: splitLive
            ? t.groupLabels.splitRequired
            : t.groupLabels.upcomingPreview,
        }),
        el(
          "div",
          { className: "pkg-grid" },
          renderPackageCard("core_qcom", { primary: splitLive }, t),
          renderPackageCard(modelKey, { primary: splitLive }, t),
        ),
      ),
      el(
        "div",
        { className: "pkg-group" },
        el("div", {
          className: "pkg-group-label",
          text: splitLive
            ? t.groupLabels.optionalTool
            : t.groupLabels.recommended,
        }),
        el(
          "div",
          { className: "pkg-grid" },
          renderPackageCard("detect", { primary: !splitLive }, t),
          !splitLive ? renderCommunityCard(t) : null,
        ),
      ),
    );
    return;
  }

  // "other"
  const extraLiveCores = ["core_mtk", "core_cpu"].filter((k) => {
    const p = RELEASE_CONFIG.packages[k];
    return p && p.status === "available" && Boolean(p.downloadUrl);
  });

  container.append(
    el("div", {
      className: "dl-notice dl-notice--info",
      text: t.notices.other,
    }),
    el(
      "div",
      { className: "pkg-group" },
      el("div", {
        className: "pkg-group-label",
        text: t.groupLabels.recommended,
      }),
      el(
        "div",
        { className: "pkg-grid" },
        ...extraLiveCores.map((k) => renderPackageCard(k, { primary: true }, t)),
        renderPackageCard("detect", { primary: extraLiveCores.length === 0 }, t),
        renderCommunityCard(t),
      ),
    ),
  );
}

function renderGuideSteps(t) {
  const list = document.getElementById("guide-steps");
  const sub = document.getElementById("step3-sub");
  list.replaceChildren();

  let items;
  if (state.chip === "v79") {
    items = isSplitLive("v79") ? t.guideSteps.split : t.guideSteps.v79Aio;
    sub.textContent = t.step3SubReady;
  } else if (Object.prototype.hasOwnProperty.call(CHIP_MODEL_MAP, state.chip)) {
    const live = isSplitLive(state.chip);
    items = live ? t.guideSteps.split : t.guideSteps.chipUpcoming;
    sub.textContent = live ? t.step3SubReady : t.step3SubOther;
  } else {
    items = t.guideSteps.other;
    sub.textContent = t.step3SubOther;
  }

  items.forEach((item, idx) => {
    list.append(
      el(
        "li",
        { className: "guide-step-card" },
        el("span", { className: "guide-step-idx", text: `STEP 0${idx + 1}` }),
        el("h3", { text: item.title }),
        el("p", { text: item.body }),
      ),
    );
  });
}

function renderFaq(t) {
  const container = document.getElementById("faq-list");
  container.replaceChildren();
  t.faqs.forEach((item, idx) => {
    const details = el(
      "details",
      { className: "faq-item", open: idx === 0 },
      el("summary", null, el("span", { text: item.q }), makeChevronIcon()),
      el("p", { className: "faq-body", text: item.a }),
    );
    container.append(details);
  });
}

function renderChipSelector(t) {
  const grid = document.getElementById("chip-grid");
  grid.replaceChildren();

  CHIP_ORDER.forEach((chipId) => {
    const info = t.chips[chipId];
    const badge = getChipBadge(chipId, t);
    const active = state.chip === chipId;

    const btn = el(
      "button",
      {
        type: "button",
        role: "radio",
        className: "chip-card",
        "aria-checked": active ? "true" : "false",
        "data-chip": chipId,
        onClick: () => selectChip(chipId),
      },
      el(
        "div",
        { className: "chip-top" },
        el("span", { className: "chip-index", text: info.index }),
        el("span", {
          className: `badge badge--${badge.tone}`,
          text: badge.text,
        }),
      ),
      el("h3", { className: "chip-title", text: info.title }),
      el("code", { className: "chip-code", text: info.code }),
      el("p", { className: "chip-devices", text: info.devices }),
    );

    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        e.preventDefault();
        const nextId =
          CHIP_ORDER[(CHIP_ORDER.indexOf(chipId) + 1) % CHIP_ORDER.length];
        selectChip(nextId);
        grid.querySelector(`[data-chip="${nextId}"]`)?.focus();
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        const prevId =
          CHIP_ORDER[
            (CHIP_ORDER.indexOf(chipId) + CHIP_ORDER.length - 1) %
              CHIP_ORDER.length
          ];
        selectChip(prevId);
        grid.querySelector(`[data-chip="${prevId}"]`)?.focus();
      }
    });

    grid.append(btn);
  });
}

function renderAll() {
  const t = COPY[state.lang];
  const isEn = state.lang === "en";
  const homeHref = isEn ? "./index.html?lang=en" : "./index.html";
  const listenHref = isEn
    ? "./index.html?lang=en&track=0#listen"
    : "./index.html?track=0#listen";

  document.documentElement.lang = isEn ? "en" : "zh-CN";
  document.title = t.pageTitle;
  const metaDesc = document.querySelector('meta[name="description"]');
  if (metaDesc) metaDesc.setAttribute("content", t.metaDescription);

  const brandLink = document.getElementById("brand-link");
  brandLink.setAttribute("href", homeHref);
  brandLink.setAttribute("aria-label", `Bellbird · ${t.navHome}`);

  const listenLink = document.getElementById("nav-listen");
  listenLink.setAttribute("href", listenHref);
  listenLink.querySelector(".nav-label").textContent = t.navListen;

  const langBtn = document.getElementById("lang-toggle");
  langBtn.textContent = t.langSwitch;
  langBtn.setAttribute("aria-label", t.langSwitchAria);
  langBtn.setAttribute("lang", isEn ? "zh-CN" : "en");

  document.getElementById("hero-eyebrow").textContent = t.eyebrow;
  document.getElementById("hero-title").textContent = t.heroTitle;
  document.getElementById("hero-subtitle").textContent = t.heroSubtitle;

  const deepBanner = document.getElementById("deeplink-banner");
  if (state.deepLinked) {
    const chipInfo = t.chips[state.chip];
    deepBanner.hidden = false;
    deepBanner.replaceChildren(
      document.createTextNode(t.deepLinkPrefix + " "),
      el("strong", { text: `${chipInfo.title} (${chipInfo.code})` }),
      document.createTextNode(" " + t.deepLinkSuffix),
    );
  } else {
    deepBanner.hidden = true;
  }

  document.getElementById("step1-title").textContent = t.step1Title;
  document.getElementById("step1-sub").textContent = t.step1Sub;
  document.getElementById("step2-title").textContent = t.step2Title;
  document.getElementById("step2-sub").textContent = t.step2Sub;
  document.getElementById("step3-title").textContent = t.step3Title;
  document.getElementById("faq-title").textContent = t.faqTitle;
  document.getElementById("faq-sub").textContent = t.faqSub;

  const footerBack = document.getElementById("footer-back");
  footerBack.setAttribute("href", homeHref);
  footerBack.textContent = t.footerBack;

  const footerReleases = document.getElementById("footer-releases");
  footerReleases.setAttribute("href", RELEASE_CONFIG.releasesUrl);
  footerReleases.textContent = t.footerReleases;

  const footerSupport = document.getElementById("footer-support");
  footerSupport.setAttribute("href", RELEASE_CONFIG.supportMapUrl[state.lang]);
  footerSupport.textContent = t.footerSupport;

  const footerReport = document.getElementById("footer-report");
  footerReport.setAttribute("href", RELEASE_CONFIG.deviceReportUrl);
  footerReport.textContent = t.footerReport;

  document.getElementById("footer-license").textContent = t.footerLicense;

  renderChipSelector(t);
  renderPackages(t);
  renderGuideSteps(t);
  renderFaq(t);
}

function selectChip(chipId) {
  if (!Object.prototype.hasOwnProperty.call(COPY.zh.chips, chipId)) return;
  state.chip = chipId;
  state.deepLinked = false;
  syncUrl();
  renderAll();
}

document.getElementById("lang-toggle").addEventListener("click", () => {
  state.lang = state.lang === "en" ? "zh" : "en";
  syncUrl();
  renderAll();
});

renderAll();
