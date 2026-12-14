/**
 * Bellbird Download Guide — Centralized Release Configuration & Interactive UI
 * ============================================================================
 * Zero external dependencies.
 *
 * HOW TO SWITCH TO v0.2.0 (Universal Core + model-v1 Split Packages):
 *   1. In `RELEASE_CONFIG.chipMode`, set `v79: "split"` (and keep `v75: "split"`).
 *   2. In `RELEASE_CONFIG.packages`, set `status: "available"` and fill in
 *      `downloadUrl`, `sha256`, `sha256Url`, `releaseUrl`, and `size` for
 *      `core_v020`, `model_v79`, and/or `model_v75`.
 *   3. (Optional) Fill in `url` (and optional `noteZh` / `noteEn` such as extraction
 *      codes) inside any package's `mirrors` array to expose China cloud-drive mirrors.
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

  // Active delivery mode per NPU target:
  //   "aio"   -> Highlight current all-in-one APK (v0.1.0-beta.1), preview upcoming v0.2.0 split packs.
  //   "split" -> Highlight v0.2.0 Universal Core + chip-specific model-v1 ModelPack.
  chipMode: {
    v79: "aio",
    v75: "split",
  },

  packages: {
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
      // Optional China cloud-drive mirrors (leave url empty to hide):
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

    core_v020: {
      id: "core_v020",
      status: "upcoming", // Flip to "available" when v0.2.0 Core ships
      kind: "core",
      version: "v0.2.0",
      fileName: "bellbird-v0.2.0-qcom-arm64.apk",
      size: "~45 MiB",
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

    model_v79: {
      id: "model_v79",
      status: "upcoming", // Flip to "available" when model-v1 (v79) ships
      kind: "model",
      version: "model-v1",
      fileName: "bellbird-model-v1-sd8elite-v79.apk",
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

    model_v75: {
      id: "model_v75",
      status: "upcoming", // Flip to "available" when model-v1 (v75) ships
      kind: "model",
      version: "model-v1",
      fileName: "bellbird-model-v1-sd8gen3-v75.apk",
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

    detect: {
      id: "detect",
      status: "available",
      kind: "detect",
      version: "v0.2.0",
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
  v73: "other",
  "qnn:v73": "other",
  sm8550: "other",
  sd8gen2: "other",
  "8gen2": "other",
  v69: "other",
  "qnn:v69": "other",
  sm8475: "other",
  sm8450: "other",
  sd8g1: "other",
  "8g1": "other",
  other: "other",
  unknown: "other",
  detect: "other",
  cpu: "other",
};

const COPY = {
  zh: {
    pageTitle: "Bellbird · 选芯片下载引导",
    metaDescription:
      "Bellbird 安卓离线 AI 朗读引擎下载引导页：按手机芯片快速匹配安装包（SM8750 / SM8650 / Bellbird-Detect）。",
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
    step2Sub: "仅高亮当前所选芯片需要的文件，清楚区分现有一体包、即将上线的分级包与硬件探测工具。",
    step3Title: "装好后 1 分钟开始听书",
    step3SubOther: "用 2.6 MB 零权限探测工具确认芯片，或帮社区点亮新机型",
    step3SubReady: "无需电脑、无需联网，直接接入系统朗读",
    faqTitle: "常见问题",
    faqSub: "关于分级安装、系统 TTS 接入与离线隐私",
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
      other: {
        index: "03",
        title: "其他芯片 / 不确定",
        code: "其他高通 / 天玑 / 麒麟 / Exynos",
        devices: "骁龙 8 Gen 2 / 8+ / 7 系、联发科、或不确定自己手机的芯片代号",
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
      model: "芯片模型包 · 无桌面图标",
      detect: "独立探测工具 · 0 权限",
    },
    groupLabels: {
      recommended: "当前建议下载",
      splitRequired: "需依次安装以下 2 个包（主程序 + 芯片模型包）",
      upcomingPreview: "即将上线 · v0.2.0 分级包架构预览",
      optionalTool: "不确定型号？可选辅助探测工具",
      communityNext: "下一步：点亮你的芯片",
    },
    notices: {
      v79Aio:
        "骁龙 8 至尊版（SM8750 / v79）现已可直接使用 v0.1.0-beta.1 一体包（小米 15 真机 48 kHz Full-NPU 验证，1.60× 实时 / 232 ms 首包）。后续 v0.2.0 将拆分为 35 MB 主程序 + model-v1 模型包，届时在此一键切换。",
      v79Split:
        "骁龙 8 至尊版（SM8750 / v79）已切换至 v0.2.0 分级包：请下载安装通用主程序与 v79 芯片模型包，升级主程序时无需重新下载模型。",
      v75Upcoming:
        "SM8650 / SM8650Q（含联想小新 Pad Pro GT TB710FU）已合入芯片注册表，qnn:v75 离线编译模型包正随 v0.2.0 分级架构上线中。请勿安装面向 v79 的 v0.1.0-beta.1 一体包；可先运行 Bellbird-Detect 确认芯片并关注 GitHub Releases。",
      v75Split:
        "骁龙 8 Gen 3 / SM8650Q（qnn:v75）分级包已就绪：请依次安装通用主程序 Core 与 v75 芯片模型包。",
      other:
        "不确定芯片型号，或正在使用骁龙 8 Gen 2 / 8+ / 天玑 / 麒麟 / Exynos？先装 2.6 MB 零权限的 Bellbird-Detect（不会覆盖主应用），2 秒即可看清芯片代号并一键复制硬件报告。",
    },
    pkgCopy: {
      aio_v79: {
        title: "Bellbird 主应用一体包（骁龙 8 至尊版）",
        desc: "内置完整 VoxCPM2 2.0B（原生 48 kHz Full-NPU）权重与运行时，单个 APK 安装即可离线听书，无需额外模型包。",
      },
      core_v020: {
        title: "Bellbird Core 主程序（高通骁龙全系）",
        desc: "包含极简暗色界面、纯原生系统 TTS 后台服务与高通全代 QNN 运行库。后续修复 Bug 或升级功能只需更新此小包；未来扩展天玑或纯 CPU 时将提供独立阵营包。",
      },
      model_v79: {
        title: "Bellbird ModelPack · v79 模型包",
        desc: "专为骁龙 8 至尊版（SM8750 / qnn:v79）离线编译的 VoxCPM2 2.0B 权重数据包，安装后无桌面图标，由主程序自动识别。",
      },
      model_v75: {
        title: "Bellbird ModelPack · v75 模型包",
        desc: "专为骁龙 8 Gen 3 / SM8650Q 平板（qnn:v75）离线编译的 VoxCPM2 2.0B 权重数据包，安装后无桌面图标，由主程序自动识别。",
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
      "在 Bellbird-Detect 中点「复制报告」并粘贴到 GitHub 设备报告表单，无需电脑与代码即可协助适配更多高通、天玑与跨厂商芯片。所有 64 位安卓机型也将陆续支持离线 CPU 回退。",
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
          title: "依次安装主程序 + 模型包",
          body: "先装约 35 MB 的 Bellbird Core 主程序，再装对应芯片的 ModelPack（模型包没有桌面图标属正常现象）。",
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
      v75Upcoming: [
        {
          title: "先用 Detect 确认芯片代号",
          body: "安装 2.56 MiB 的 Bellbird-Detect.apk 并运行检测，确认设备为 SM8650 / SM8650Q（qnn:v75）。",
        },
        {
          title: "待 v0.2.0 上线后安装两个包",
          body: "v0.2.0 发布后回到本页，直接下载 35 MB 通用主程序 + v75 模型包即可（本页将第一时间亮起直链）。",
        },
        {
          title: "提交新变体报告（可选）",
          body: "如果 Detect 显示的 soc_id 尚未收录，欢迎复制报告提交至设备适配表单，帮我们第一时间补齐。",
        },
      ],
      other: [
        {
          title: "安装并运行 Bellbird-Detect",
          body: "下载 2.56 MiB 的 Bellbird-Detect.apk，打开后点击「运行硬件检测」，约 2 秒生成芯片与 NPU 报告。",
        },
        {
          title: "核对芯片代号",
          body: "若报告显示 SM8750（qnn:v79）或 SM8650 / SM8650Q（qnn:v75），直接切回上方对应芯片卡片即可。",
        },
        {
          title: "一键复制报告点亮机型",
          body: "若为其他芯片，点「复制报告」提交至 GitHub 设备硬件报告表单，零代码协助适配你的机型。",
        },
      ],
    },
    faqs: [
      {
        q: "为什么后续 v0.2.0 要拆成「主程序 + 模型包」？",
        a: "Bellbird 主程序（Core）仅约 35 MB，负责界面、系统 TTS 后台服务与通用运行库；而 2.0B 语音模型及针对不同 NPU 架构（如 v79 / v75）离线编译的权重包约 1.55 GiB。拆包后，日常修复 Bug 或新增功能只需下载几十 MB 主程序，无需每次重下 1.6 GiB；不同芯片也只需下载各自匹配的模型包。",
      },
      {
        q: "模型包安装后为什么在手机桌面上找不到图标？",
        a: "这是刻意设计的。ModelPack 是纯模型数据包 APK，不注册桌面启动器入口，避免在桌面多出一个无用图标。安装完成后直接打开 Bellbird 主程序，主程序会自动识别并加载模型；若日后需要卸载释放空间，在安卓「设置 → 应用管理」中找到对应模型包卸载即可。",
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
      "Pick your Android chipset to download the right Bellbird offline AI TTS package (SM8750 / SM8650 / Bellbird-Detect).",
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
      "Only the files needed for your selected chipset are highlighted—clearly separating the current all-in-one build, upcoming split packages, and Bellbird-Detect.",
    step3Title: "Start reading in 1 minute",
    step3SubOther:
      "Verify your chip with the 2.6 MB zero-permission detector or help unlock your device",
    step3SubReady:
      "No PC and no internet required—plugs directly into Android system TTS",
    faqTitle: "FAQ",
    faqSub: "Split packages, system TTS setup, and offline privacy",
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
      other: {
        index: "03",
        title: "Other Chipset / Not Sure",
        code: "Other Snapdragon / Dimensity / Exynos",
        devices:
          "Snapdragon 8 Gen 2 / 8+ / 7-series, MediaTek, Tensor, or unsure",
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
      core: "Core App · Snapdragon",
      model: "ModelPack · No Launcher Icon",
      detect: "Standalone Tool · 0 Permissions",
    },
    groupLabels: {
      recommended: "Recommended Download",
      splitRequired: "Install Both Packages (Core App + Chipset ModelPack)",
      upcomingPreview: "Coming Soon · v0.2.0 Split Architecture Preview",
      optionalTool: "Not sure about your SoC? Optional Quick Check",
      communityNext: "Next Step: Help Unlock Your Chipset",
    },
    notices: {
      v79Aio:
        "Snapdragon 8 Elite (SM8750 / v79) is ready today with the v0.1.0-beta.1 all-in-one APK (verified on Xiaomi 15 at 48 kHz Full-NPU, 1.60× realtime / 232 ms first chunk). Upcoming v0.2.0 will split into a ~35 MB Core app + model-v1 pack.",
      v79Split:
        "Snapdragon 8 Elite (SM8750 / v79) now uses v0.2.0 split packages: install the universal Core app plus the v79 ModelPack so future app updates stay tiny.",
      v75Upcoming:
        "SM8650 / SM8650Q (including Lenovo Xiaoxin Pad Pro GT TB710FU) is registered in Bellbird HAL. Offline-compiled qnn:v75 graphs are arriving with the v0.2.0 split release—do not install the v79-only v0.1.0-beta.1 APK. Run Bellbird-Detect meanwhile and watch GitHub Releases.",
      v75Split:
        "Snapdragon 8 Gen 3 / SM8650Q (qnn:v75) split packages are ready: install the universal Core app and the v75 ModelPack.",
      other:
        "Unsure about your chipset, or using Snapdragon 8 Gen 2 / 8+, Dimensity, Exynos, or Tensor? Install the 2.6 MB zero-permission Bellbird-Detect (separate from the main app) to inspect your SoC in 2 seconds and copy a hardware report.",
    },
    pkgCopy: {
      aio_v79: {
        title: "Bellbird All-in-One APK (Snapdragon 8 Elite)",
        desc: "Bundles the full VoxCPM2 2.0B (native 48 kHz Full-NPU) weights and runtime in one APK. Install and listen offline immediately.",
      },
      core_v020: {
        title: "Bellbird Core App (Qualcomm Snapdragon)",
        desc: "Minimal dark UI, native Android system TTS service, and shared Qualcomm QNN runtimes. Future bug fixes and UI updates only need this small APK; future MediaTek or CPU builds will ship separately.",
      },
      model_v79: {
        title: "Bellbird ModelPack · v79",
        desc: "Offline-compiled VoxCPM2 2.0B weights for Snapdragon 8 Elite (SM8750 / qnn:v79). No launcher icon—automatically discovered by the Core app.",
      },
      model_v75: {
        title: "Bellbird ModelPack · v75",
        desc: "Offline-compiled VoxCPM2 2.0B weights for Snapdragon 8 Gen 3 / SM8650Q tablets (qnn:v75). No launcher icon—automatically discovered by the Core app.",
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
      "Tap “Copy Report” inside Bellbird-Detect and paste it into the GitHub Device Report form—no PC or coding needed. All 64-bit Android devices will also gain offline CPU fallback.",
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
          title: "Install Core App + ModelPack",
          body: "Install the ~35 MB Bellbird Core APK first, then install the matching ModelPack APK (having no launcher icon for the ModelPack is expected).",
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
      v75Upcoming: [
        {
          title: "Confirm your SoC with Detect",
          body: "Install the 2.56 MiB Bellbird-Detect.apk and run a 2-second check to confirm SM8650 / SM8650Q (qnn:v75).",
        },
        {
          title: "Install Core + v75 Pack on release",
          body: "Once v0.2.0 ships, return here to grab the ~35 MB universal Core APK and the v75 ModelPack with direct links.",
        },
        {
          title: "Share new variants (optional)",
          body: "If Detect reports a new soc_id variant, copy the report into our Device Report form so we can add it right away.",
        },
      ],
      other: [
        {
          title: "Install & run Bellbird-Detect",
          body: "Download the 2.56 MiB Bellbird-Detect.apk and tap “Run Hardware Check”—takes ~2 seconds completely offline.",
        },
        {
          title: "Check your chipset code",
          body: "If Detect shows SM8750 (qnn:v79) or SM8650 / SM8650Q (qnn:v75), switch to that card in Step 1 above.",
        },
        {
          title: "Copy report to unlock support",
          body: "For other chipsets, tap “Copy Report” and submit it via the GitHub Device Report form to help bring NPU support to your device.",
        },
      ],
    },
    faqs: [
      {
        q: "Why split v0.2.0 into a Core App + ModelPack?",
        a: "The Bellbird Core APK is only ~35 MB (UI, native Android TTS service, and shared runtimes), while the 2.0B voice model and NPU-specific offline graphs (v79 / v75) take ~1.55 GiB. Splitting lets you install tiny app updates without re-downloading 1.6 GiB every time, and keeps each chipset download lean.",
      },
      {
        q: "Why does the ModelPack have no launcher icon?",
        a: "By design. The ModelPack is a pure data package APK with no LAUNCHER activity so it doesn’t clutter your home screen. Open the main Bellbird app and it will automatically locate and load the installed model. To free storage later, uninstall the ModelPack from Android Settings → Apps.",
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
  if (chipId === "v79") {
    if (
      RELEASE_CONFIG.chipMode.v79 === "split" &&
      RELEASE_CONFIG.packages.core_v020.status === "available" &&
      RELEASE_CONFIG.packages.model_v79.status === "available"
    ) {
      return { text: t.statusLabels.chipAvailableSplit, tone: "ready" };
    }
    return { text: t.statusLabels.chipAvailableAio, tone: "ready" };
  }
  if (chipId === "v75") {
    if (
      RELEASE_CONFIG.packages.core_v020.status === "available" &&
      RELEASE_CONFIG.packages.model_v75.status === "available"
    ) {
      return { text: t.statusLabels.chipAvailableSplit, tone: "ready" };
    }
    return { text: t.statusLabels.chipUpcomingSplit, tone: "upcoming" };
  }
  return { text: t.statusLabels.chipDetect, tone: "tool" };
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
          note ? el("span", { className: "mirror-note", text: `(${note})` }) : null,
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

  const v79SplitLive =
    RELEASE_CONFIG.chipMode.v79 === "split" &&
    RELEASE_CONFIG.packages.core_v020.status === "available" &&
    RELEASE_CONFIG.packages.model_v79.status === "available";
  const v75SplitLive =
    RELEASE_CONFIG.packages.core_v020.status === "available" &&
    RELEASE_CONFIG.packages.model_v75.status === "available";

  if (state.chip === "v79") {
    container.append(
      el("div", {
        className: "dl-notice",
        text: v79SplitLive ? t.notices.v79Split : t.notices.v79Aio,
      }),
    );

    if (v79SplitLive) {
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
            renderPackageCard("core_v020", { primary: true }, t),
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
            renderPackageCard("core_v020", { muted: true }, t),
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

  if (state.chip === "v75") {
    container.append(
      el("div", {
        className: "dl-notice",
        text: v75SplitLive ? t.notices.v75Split : t.notices.v75Upcoming,
      }),
      el(
        "div",
        { className: "pkg-group" },
        el("div", {
          className: "pkg-group-label",
          text: v75SplitLive
            ? t.groupLabels.splitRequired
            : t.groupLabels.upcomingPreview,
        }),
        el(
          "div",
          { className: "pkg-grid" },
          renderPackageCard("core_v020", { primary: v75SplitLive }, t),
          renderPackageCard("model_v75", { primary: v75SplitLive }, t),
        ),
      ),
      el(
        "div",
        { className: "pkg-group" },
        el("div", {
          className: "pkg-group-label",
          text: v75SplitLive
            ? t.groupLabels.optionalTool
            : t.groupLabels.recommended,
        }),
        el(
          "div",
          { className: "pkg-grid" },
          renderPackageCard("detect", { primary: !v75SplitLive }, t),
          !v75SplitLive ? renderCommunityCard(t) : null,
        ),
      ),
    );
    return;
  }

  // "other"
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
        renderPackageCard("detect", { primary: true }, t),
        renderCommunityCard(t),
      ),
    ),
  );
}

function renderGuideSteps(t) {
  const list = document.getElementById("guide-steps");
  const sub = document.getElementById("step3-sub");
  list.replaceChildren();

  const v79SplitLive =
    RELEASE_CONFIG.chipMode.v79 === "split" &&
    RELEASE_CONFIG.packages.core_v020.status === "available" &&
    RELEASE_CONFIG.packages.model_v79.status === "available";
  const v75SplitLive =
    RELEASE_CONFIG.packages.core_v020.status === "available" &&
    RELEASE_CONFIG.packages.model_v75.status === "available";

  let items;
  if (state.chip === "v79") {
    items = v79SplitLive ? t.guideSteps.split : t.guideSteps.v79Aio;
    sub.textContent = t.step3SubReady;
  } else if (state.chip === "v75") {
    items = v75SplitLive ? t.guideSteps.split : t.guideSteps.v75Upcoming;
    sub.textContent = v75SplitLive ? t.step3SubReady : t.step3SubOther;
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
  const order = ["v79", "v75", "other"];

  order.forEach((chipId) => {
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
        const nextId = order[(order.indexOf(chipId) + 1) % order.length];
        selectChip(nextId);
        grid.querySelector(`[data-chip="${nextId}"]`)?.focus();
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        const prevId =
          order[(order.indexOf(chipId) + order.length - 1) % order.length];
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
