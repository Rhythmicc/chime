# Chime 拼音

<p>
  <strong>简体中文</strong> · <a href="README.en.md">English</a> · <a href="https://tyrchen.github.io/chime/">官网与在线演示</a> · <a href="https://tyrchen.github.io/chime/chime-paper.pdf">技术论文 (PDF)</a> · <a href="https://github.com/tyrchen/chime/releases/latest">下载安装包</a>
</p>

[![Release](https://img.shields.io/github/v/release/tyrchen/chime?label=Release&color=0f4c5c)](https://github.com/tyrchen/chime/releases/latest)
[![Platform](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-111827)](https://tyrchen.github.io/chime/)
[![Network](https://img.shields.io/badge/联网与遥测-0%20Bytes%20(100%25%20离线)-047857)](#隐私与安全设计)
[![Paper](https://img.shields.io/badge/Paper-PDF%20Preprint-be123c)](https://tyrchen.github.io/chime/chime-paper.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Chime** 是一款专为 **macOS 14+（Apple Silicon）** 打造的 **100% 本地离线、零遥测**中文神经拼音与离线双语语音输入法，使用 **Rust**、**全栈零 MLX 原生 Metal 3.1 推理引擎（0 C++ 依赖）** 与 **Swift 6** 原生 `InputMethodKit` 编写。

在 **`v0.46.1`**（**Tensa 0.17.1 原生 Metal 4 / 4.1 NAX 加速 + 通用词级多音字读音约束 + 动态实体词频校准与模糊音长短句重排根治 + 5×5 展开面板与候选胶囊排版打磨**）中：
- **Tensa 0.17.1 原生 Metal 4 / 4.1 NAX 硬件加速（`PR #176`）**：
  - 全栈升级至 `tensa 0.17.1`，在 M4/M5 及 macOS 26 设备上自动启用 Metal 4 / 4.1 NAX 原生张量计算路径，保持向后兼容 M1–M5 / macOS 14.0+。
- **第一性原理词级多音字约束、上下文换行边界与模糊音长短句全面修复（`PR #178`）**：
  - **通用汉语词级多音字读音律（`chime-lexicon::polyphone`）**：单字输入保留全部读音，2–6 字词组严格校验词典真实读音（拦截 `shengji → 乘机`、`huiji → 会计`、`yinxing → 银行`、`moji → 没记`、`zhixie → 值解`），同时放行合法词组（`千乘`、`沉没了`、`会计师`、`浑身解数`）与个人人名。
  - **Route-A 动态实体词频信息熵校准与模糊音长短句修复**：按静态词频校准 `DynamicEntity` 注入（OOV 人名/专词保留全额保护、低频专业词限幅、日常高频词不再在长句中强加 `+4.2 nats` 压死 `BI-12L` 上下文与模糊音，根治 `shengjijieguoruhe → 审计结果如何`、`查看日志的 实时 > 试试`）；同时修复回车换行上下文拼接（`好\n → 好。`）、Ghostty 异步滚动上文、Stage-1/Route-A 模糊音首页保留及禁止规范纯拼音（`shengji`）占用候选位。
- **5×5 展开网格候选净化与 AppKit 排版精修（`PR #178`、`PR #180`）**：
  - 彻底清理 5+ 字长句展开面板里的 Stage-1 尾部拼装噪音（`告诉沃/窝/蜗/卧`），将 `#1` 获胜长句首词提权至 2 号位，并让高频模糊音单字（`什/身/深/神/审`）自然排在生僻字之前；修复展开面板长句折行裁切、行右缘不齐与候选胶囊文字偏上偏移，补齐 Rust UT / mmap FT / 全链路会话 E2E 与 Swift AppKit UI E2E（`REG-283`..`REG-294`）。
- **延续 `v0.46.0`**（**新一代 `BI-12L r2 (e8_l8)` 14B 列表蒸馏 8-bit 键盘底座 + Tier-2 候选长度门控（`min_candidate_chars = 4`）与 `Judge v6 1.7B 8L Q4` 可选二级重排 + 基础模型 `version.json` 版本优先解析**）：
- **新一代 `BI-12L r2 (e8_l8)` 键盘底座（`229.6 MB`，14B Exact-SNLM 列表蒸馏 + 8-bit Transformer 层，`clade:RES-299`）**：
  - 在严格零泄露前提下，采用 `Qwen/Qwen3-14B-Base` 列表蒸馏、Exact Unnormalized SNLM 锚定与 `e8_l8` 8-bit 量化突破 `BI-12L` 的 4-bit 信息密度墙，兼容全部既有侧挂头（`EAGLE-1L` 灰字补全、`SmartPunctHead` 智能标点与 `LoraRouterHead` 领域路由）。
  - 本机 Apple M5 Pro 原生 Metal 3.1 盲测全线超越 `v0.30.0`：`dev_suite`（1,258 条）达 **`95.71% (+0.16 pp)`**，盲测 `test_holdout`（1,010 条）达 **`95.64% (+0.10 pp, Hit@5 98.22% +0.30 pp)`**，盲测 `test_holdout_10k`（10,000 条，同口径 `v0.45.6+` 二进制）达 **`80.45% (+18 题)`**；老用户通过内置更新器将自动后台校验并静默热更新 `chime-base-model-v0.46.0.zip`（`189 MB`）。
- **Tier-2 候选字数门控（`min_candidate_chars = 4`）与 `Judge v6 (1.7B 8L Q4)` 可选二级重排（`PR #171`）**：
  - 在 `Tier2Config` 中新增 `min_candidate_chars`（默认 `4`，兼容旧配置静默反序列化）并统一同步与懒唤醒两处升级判定逻辑，仅对 ≥4 字低置信度短语/整句触发 Tier-2，避免单字/短词误触发；CLI `decode`/`bench` 新增 `--tier2-min-chars` 参数。
  - 搭配可选 `chime-tier2-judge-v6-17b-8l-q4.zip`（`348 MB` 压缩 / `402.7 MB` 解压），盲测 `test_holdout` 仅以 **`10.1%`** 升级率跃升至 **`95.84% (+0.30 pp, MRR 0.9695)`**，同时将 `test_holdout_10k` 误触发由 `26.8%` 压至 `20.9%`（`p50` 提速 `16.6%`）。
- **基础模型 `version.json` 语义版本优先解析（`PR #171`）**：
  - 修复全量 `.pkg`/`.zip` 升级时旧版 `~/Library/Application Support/Chime/neural`（`v0.30.0`）静默遮蔽新版包内 `Contents/Resources/neural`（`v0.46.0`）的问题；当包内 `version.json` 严格更新时自动优先加载并同步迁移，同时保留更新的用户热更与无版本文件的开发者自定义模型。
- **延续 `v0.45.6`**（**浏览器语音输入防卡死 / IMK·AX 重入死锁根治 + 精确词典候选词永不丢失与高频词误抑制自动静默修复**，承接 `v0.45.5` 4,098 项正交全栈 E2E 门禁）：
- **浏览器语音输入防卡死与 IMK/AX 重入死锁根治（`v0.45.6` · `PR #164`）**：
  - **解耦 IMK 同步回调与失焦安全处理**：`ChimeInputController.handle(_:client:)` 的 `.flagsChanged` 语音热键改为异步切出同步 `IMKInputSession` 栈；`deactivateServer(_:)` 严禁同步回写已失活客户端（弱引用绑定 + 失焦文本自动转存剪贴板与 HUD 提示），彻底根治 Chrome/Chromium 主线程 AB-BA 同步 IPC 死锁。
  - **浏览器纯 HUD 实时预览与全链路 `ChimeSafeIMK`**：新增 `ChimeBrowserClientPolicy` 覆盖 Chrome/Chromium/Safari/Arc/Dia/Edge/Brave/Firefox/Zen/Vivaldi/Opera/Orion/Comet——录音期仅在悬浮 HUD 刷新预览、结束时一次干净 `safeInsertText` 上屏（消除带外 7.5 Hz `setMarkedText` 双向 XPC 死锁与网页重排风暴）；`LiveContextExtractor` 对浏览器仅查轻量窗口标题、严禁查询 `kAXValueAttribute` 触发 Blink 全页 AX 树序列化；移除 `@MainActor` 同步 `AXUIElement`；语音 SQLite 落盘与重型后处理移出主线程，并为 `>= 100 ms` 慢 IMK IPC 增加诊断日志。
- **精确词典候选词永不消失与负反馈/误抑制自动静默修复（`v0.45.6` · `PR #165`）**：
  - **Route A 永不丢弃精确词典词**：修复 `merge_route_a_candidates` 中 Top-5 裁剪把未进前 6 神经束的精确词典词（如 `部署`、`部属`）从全部候选页误删的问题，同时将送入 Route A 的 Stage-1 候选扩至 12 项。
  - **负反馈环路消除、高频习惯防误压与自动静默迁移（`cycle_cleanup_v2` + `consolidation v4`）**：`record_negative_feedback` 支持消除三元及最多四跳环路（如 `部署 → 步数 → 部属 → 部署`），单次偶发上下文拒选不再剥夺高频词保护或误训练负偏置，常用词与高频习惯不再被标为 `suppressed = 1`；重启启动时自动静默清理历史环路、负偏置与误抑制词。
- **延续 `v0.45.5` 4,098 项正交全栈 E2E 门禁与 9 项生产缺陷修复（`PR #161` · `clade:VP-56`）**：
  - **Flight-Recorder 驱动 +2,048 项正交 E2E（总计 `4,098` 项全绿）**：沿 4 条全新真实质量轴（高密度词库语言学预言机、跨层接缝一致性、50–200 轮长周期防毒化/静默迁移闭环、真实交互与延迟/多宿主隔离）在全部 16 个全栈域各新增 128 项编号 E2E（60 个 Rust 二进制 `3,840` 项 + Swift `258` 项编号用例、`e2e/regression-matrix.yaml` 扩至 `REG-001`..`REG-274`，零 `#[ignore]`，100% 脱敏）。
  - **IMK 安全性与四表对称降权闭环**：修复 `ChimeVoiceController.chunkTextForIMK` 在 `maxChars <= 0` 下的死循环/越界崩溃；`demote_or_purge_misrecognition` 现同步清理 `user_habits`、`custom_words`、`app_affinity`、`negative_feedback` 与 `user_bigrams` 四表（内存 + SQLite），彻底消除降权后幽灵残留，`demote_candidate_global` 优先以同跨度全拼词作替代提示；`is_safe_confusion_pair` 在写入端同步拦截截断 2 字母小写 ASCII 碎片（如 `fly -> fl`）。
  - **拼音转置、简体滤繁、Metal LoRA 校验与语音 ITN/守卫加固**：修复 `typo.rs` `gn->ng`/`na->an`/`oi->io` 换位元组顺序反转，使高频韵尾笔误真正获得 `0.55` 优惠代价（`motor_typos = 96.00%`）；`TRADITIONAL_CHARS` 补齐 `測/試/統/顯/設/語` 阻止 `測試/系統/顯示/設計/語言` 穿透简体模式；`mount_lora_safetensors` 在挂载期严格校验 7 组投影 `in_dim`/`out_dim` 维度；修复中文数字 ITN 在 `二十五千赫兹` 吞并 SI 词头与 `早上八点十五安排` 误转小数 `8.15`；放行 `entity_guard` 元音压缩辅音骨架合法纠错（`JMLI -> Gemini`）同时保持 `JMLI -> YAML` 严格拦截。
- **延续 `v0.45.4` 输入效率 P0 + P1 全面升级（`PR #159`）**：
  - **单字语素词频重构与 28 字上下文重排**：在 `calibrate_modern_lexicon.py` 收紧构词单字边缘折扣（`-0.95 → -0.35`）并增补书面读音 `其/ji`、`谷/yu`，重构 `core.imedict` 后现代高频单字大幅前移至第 1~2 页（`机/计/记/基/技`、`建/简/检/坚/减/健`、`育/预/域/遇`、`游/友/优/尤`）；单音节与 OOV 上下文批重排窗口扩至 `28` 字。
  - **根治同音词负反馈与混淆表乒乓互殴（含自动静默迁移 `pingpong_cleanup_v1`）**：`record_negative_feedback` 改为双向对称抵消（`同意⇄统一`、`上线⇄上限`、`回复⇄恢复`、`消费⇄小费`、`清晰⇄清洗` 不再互相锁死），高频对等同音词在 Route A 中仅给温和微调而非无视上下文的硬托底，夜间演化禁止将双向互殴提升进混淆表；启动时自动静默清理历史双向脏数据与截断 ASCII 碎片（保留 `眼开 → 颜楷` 等真实专名）。
  - **三四字首帧、前后鼻音模糊音与快打转置调优**：`lattice.rs` 新增句首语气词守卫（`baxingneng` 首帧即出 `把性能`），下调神经前缀树 `fuzzy_extra_cost`（`0.85 → 0.35`）提升 `in/ing`、`en/eng`、`an/ang` 模糊音语义命中，高频韵尾转置（`gn→ng`、`na→an`、`oi→io`）惩罚降至 `0.55`，短词 Route A 合并等待降至 `65 ms`；`benchmarks/dev_suite.tsv` 保持 **`95.55%`** Acc@1（`de_di_de_zai` 提升 `+1.00 pp` 至 `93.00%`）。
  - **语音算式中文标点保真 & 古文/成语短句跳过 Pass 2**：纯数字算式句保留中文标点（`8×44，3×45。`、`0.19×6.28。`），E4 成语与 E5 古文无量词数字（`八百标兵奔北坡。`、`十万火急`）跳过 Pass 2 直接 35 ms 出字。
- **延续 `v0.45.3` 键盘候选质量与语音数字 ITN 体验全面打磨（`PR #157`）**：
  - **黏着/书面多音字单字防护**：在 `chime-phonetics` 新增单一真相源 `is_bound_archaic_polyphone_reading`（覆盖 `给/ji`、`会/kuai`、`的/di`、`说/shui`、`大/dai`、`奇/ji`、`数/shuo`、`度/duo`、`省/xing`、`石/dan`、`秘/bi`、`吓/he`、`埋/man`、`脉/mo`、`差/ci`），在多音节格子、OOV 单字重排与前缀树先验中拦截书面读音劫持日常口语（`wojiyong → 我急用` 不再被劫持成 `我给用`，`wokuailai → 我快来` 不再被劫持成 `我会来`，`woshuile → 我睡了`），同时完整保留 `给予`、`供给`、`自给自足`、`会计`、`的确`、`埋怨` 等合法词典复合词；并阻断单次误上屏习惯从 `custom_words` 绕过门槛复活。
  - **Top-5 质量门槛与黄金漏斗排布（Stage 1 & Stage 2 一致）**：引入 `is_lexically_grounded_cjk` 词典成词判定与概率分差双门槛——第 2~4 个全拼候选只有达标才进入首页，无合适整词时立刻让位给高频多字前缀词与首音节常用单字（`zhongguo → 中国/中/重/种/钟/众`、`shurufa → 输入法/输入/数/书/属/输`、`wojiyong → 我急用/我即用/我/窝/握/卧`），彻底清除首页凑数硬拼（`我急拥`、`中果`、`输入发`、`握喜欢`）与简体模式漏出繁体（`我喜歡`、`中國`）；规范全拼前缀词强制对齐音节边界并设高频门槛，且将次优合理全拼备选穿插在「前 6 个常用单字之后、生僻单字长尾之前」（第 1~2 页即达，不再埋到第 6~12 页）。`benchmarks/dev_suite.tsv`（1,258 条）Acc@1 提升至 **`95.55%`**（`+0.24 pp`）。
  - **古文/熟语无量词中文数字 ITN 守卫（E5）**：在 `chime-rewrite::numeric_itn` 保护无定量前缀且紧贴非量词实词的 2 字整十/百/千/万数词，语音说「八百标兵奔北坡」「八百壮士」「五百罗汉」「三千越甲」「三十而立」「三百回合」「十万大军」保持自然汉字，而带量词/单位或定量前缀的现代定量表达（`八百个标兵 → 800个标兵`、`一千元 → 1000元`、`满三百减五十 → 满300减50`）继续准确转阿拉伯数字。
  - 回归矩阵扩充至 `REG-001`..`REG-146`（`e2e/regression-matrix.yaml`，2,050 项编号 E2E 全通过）。
- **延续 `v0.45.2` 2,048 项正交全栈 E2E 门禁与 28 项深度生产修复（`PR #152`–`#155`）**：
  - 全链路扩充至 **2,048 项编号正交 E2E 用例**（覆盖 16 域 × 128 项：45 个 Rust E2E 二进制 1,920 项 + 128 项 Swift/IMK 编号用例与 `REG-001`..`REG-144` 回归矩阵，零 `#[ignore]`，覆盖特性组合矩阵、全量生命周期持久化闭环、差分代数预言机与故障注入/并发极限压测）。
  - **并发、DoS 与配置安全**：为 `edit_preedit_raw` 增加 `MAX_PREEDIT_RAW_BYTES = 256` 防止超长载荷阻塞 Viterbi；`LiveWorker` 主动关闭增加 `intentional_shutdown` 消除旧 stdout 线程竞态污染新会话；`.imepack.zip` 并发解压目录加原子序号隔离；`chime_set_config_json` 拦截非对象 JSON（如 `[]`）避免静默重置 `config.toml`；修复 `update_config` 内存/磁盘配置漂移与 `fuzzy_penalty` 夹紧。
  - **Metal GPU / 神经 / 声学 / 解码全链路数值与损坏文件加固**：修复 `BI-12L` Q8 MLP 融合路径、`lora_trainer` 维度/非有限参数校验、`heads.rs` 行步幅与 `NaN` 透传；修复 `pinyin_trie` 5 处 UTF-8 字符边界 panic、`voice_rescue` 确定性排序、`mel` STFT 溢出 `NaN` 与单脉冲误放大、`vad` 非有限权重/GRU 污染、解码重排与个人重排 `NaN` 透传以及 SwiftUI `CandidateAppearance` `.infinity` 透传。
  - **语义、词库与隐私脱敏**：修复内存态 `bigram_bonus` CJK 二元组差分不一致与 `.imedict` 内部偏移越界校验；`EntityContextBus` 保留字母数字实体（`"Phase 1"`/`"H100"`）；修复农历「正月十五」「腊月二十三」ITN 误转、含数字短句误吞 `[NOOP]` 及短句 + Mode-K 字形解释误报截断；CLI 词典编译/检查补齐 UTF-16/GB18030 解码；脱敏规则补齐 Stripe/JWT/DB URL/GitHub/Slack/AWS `ASIA` 密钥。
- **延续 `v0.45.1` 1,024 项正交全栈 E2E 测试套件与 9 项生产缺陷修复（`PR #144`–`#150`）**：
  - 全链路扩充至 **1,024 项编号正交 E2E 用例**（覆盖 16 域 × 64 项：30 个 Rust E2E 二进制 960 项 + 64 项 Swift/IMK 编号用例与 `REG-001`..`REG-080` 回归矩阵，`make e2e` 全量 1,061 项仅耗时 `~11.8s`、零 `#[ignore]`）。
  - **并发与 FFI 安全**：为 `ChimeEngineHandle` 引入内部 `Mutex<ChimeEngine>`（含毒锁恢复）并将所有键盘/语音 C-ABI 出口统一纳入 `ffi_guard`，根除多线程 FFI 访问下的 `&mut` 别名 UB 与 `SIGABRT` 堆破坏。
  - **UTF-8 / NaN 数值守恒 / 隐私 / 成语保护加固**：修复 `chime-phonetics` 与 `chime-neural::pinyin_trie` 在非 ASCII 多字节输入上的 UTF-8 字符边界 panic；拦截 `NaN`/`Inf` 透传至解码器 Top-1、TOML 配置 UI 圆角/内边距、个人重排权重及 Metal GPU `lora_scales`；在隐私挖掘脱敏中补齐 PEM 私钥头与 Google API Key 拦截；在 `chime-rewrite::numeric_itn` 中保护「七零八落」「八九不离十」「十有八九」「三六九等」等成语不被误改。
- **延续 `v0.45.0` Tensa 0.12 统一 Metal 3.1 零 `unsafe` 底座与极致瘦身（`PR #140` / `#141`）**：
  - 将通用 Metal 3.1 运行时、FP16 量化/注意力/音频前端算子及独立 `Qwen3` / `Qwen3-ASR` / Multi-LoRA 推理引擎整体上收至 `tyrchen/tensa`（`tensa-core`、`tensa-metal`、`tensa-ops`、`tensa-qwen3`、`tensa-qwen3-asr` `v0.12.1`），`chime-metal` 累计净删 **7,491 行**重复推理与着色器代码并全面启用 `#![forbid(unsafe_code)]`，仅保留 Chime 专属的 BI-12L SNLM、轻量 Head、零依赖 BPE、端侧 Micro-LoRA 与 119 行 `chime_custom.metal`。
  - 启用 `tensa-ops` `infer-f16,metal3-only` 单 tier FP16 精准裁剪，将内嵌 `.metallib` 压缩至 **`529 KB`**（`tensa_ops` `519 KB` + `chime_custom` `10 KB`），保持零 CPU / 零 `libc++` 依赖、主程序仅 `12.86 MiB`（瘦身差分包 `13.9 MB`），15 条黄金语音 A/B 回放 **0 差异**。
- **全栈强类型生命周期闭环与 OOV 人名记忆（`PR #124` / `#132` / `#133`–`#139`）**：
  - 系统拆分 `core`、`lexicon`、`decoder`、`voice`、`ffi`、`metal` 与 Swift 桥接/设置页模块，引入 `EntityScope`、`KeyStrokeBuffer`、`RollingContext`、`ComposingState` 与显式 Trait 边界，补齐 8 维全量生命周期闭环测试。
  - 原生整合 OOV 个人人名记忆的捕获、路由保护、归档与演化闭环（`PR #132`），并修复桩 IMK 宿主下的滚动上文保留（`PR #124`）。
- **延续 `v0.44.0` 中英切换体验与双拼全面打磨（合并社区 `PR #118` 与 `PR #121` 并收口 `#115` / `#116` / `#117`）**：
  - **零权限 Caps Lock 无冲突瞬切中英（`PR #118`）**：单按 `Caps Lock` 即可瞬间切换中英文并通过 IOKit 自动清除硬件大写锁定灯（且通过串行队列与退出还原安全解除系统延迟），按 `Shift + Caps Lock` 保留真正的大写锁定（配合 `⇪ 大写` / `⇪ 小写` 光标浮窗），无需辅助功能或输入监控权限。
  - **可自定义菜单栏英文徽章与 `中 / 英` 浮窗（`PR #118`）**：新增菜单栏英文状态图标开关与 4 种样式（对齐系统的方框 `英`、经典 `En`、方框 `A` 及 1–2 字自定义字符，内置控制符/BiDi 净化与内框等比裁剪），光标状态浮窗统一为 `中 / 英`。
  - **根治双拼模式下模糊音不生效（`#115`）**：在 `chime-phonetics` 新增 `expand_shuangpin_pair_with_fuzzy` 与 `shuangpin_initial_mask_with_fuzzy`，在查音节表**之前**先完成声母/韵母级模糊展开（解决 `f+l → huang`、`s+l → shuang`、`d+b → ding`、`l+f → leng`、`r+d → lai` 等前置非法音节被丢弃的问题），全面覆盖小鹤、自然码与微软双拼。
  - **根治「日期」候选一闪而过并支持全双拼（`#116`）**：异步 Stage-2 重排与 Route A 合并前统一剥离临时日期/时间候选再重新锚定至第 2–4 位，并原生支持双拼解码出的 `日期` / `时间`（`uijm`）/ `星期`（`xkqi`/`xyqi`/`x;qi`）。
  - **从其他输入法切回 Chime 可选自动恢复中文模式（`#117`）**：新增 `reset_to_chinese_on_activate` 可选开关，仅在真实 TIS 输入法切换（如 ABC → Chime）时自动恢复中文态，普通切换窗口不打断当前英文输入。
- **延续 `v0.43.1` macOS 15 升级可靠性、组合键稳健性与第一性原理中文数字 ITN（合并 `PR #114` 并收口 `#111` / `#112`）**：
  - **根治 macOS 15 升级后「键盘输入法列表出现两个 Chime」问题（`#111`）**：将自动更新临时暂存目录迁移出 `~/Library/Input Methods/`（改至 `~/Library/Application Support/Chime/.update-staging/`），在 `postinstall` 中识别 macOS 15 规范的 `com.apple.inputsources.plist`，健康启动时跳过冗余 `TISRegisterInputSource` 并通过 `CFPreferences` 自动去重旧版 `com.apple.HIToolbox.plist` 残留项，同时在重启后自动恢复活跃输入源。
  - **Homebrew Cask 一键安装与升级（`#112`）**：正式维护 `tyrchen/homebrew-tap`，支持 `brew install --cask tyrchen/tap/chime` / `brew upgrade --cask tyrchen/tap/chime` 一键安装、静默升级与干净卸载。
  - **修复“另存为”(`Cmd+Shift+S`) 误切英文模式与模态弹窗候选栏遮挡**：为 `ChimeModifierToggleState` 增加 `wasTargetDown` 与 `chordTainted` 状态追踪，修复先抬 `Cmd` 再抬 `Shift`/`Ctrl` 时误触发单击切换英文的问题，并将候选栏与状态浮层层级提升至 `popUpMenuWindow + 2`，避免被系统保存弹窗压住。
  - **第一性原理统一中文数字确定性 ITN 引擎与全局数字序列守恒律（`chime-rewrite::numeric_itn`）**：以唯一位值词法器（`scan_zh_int_end`）取代 6 套割裂扫描逻辑，以三原语体系确定性覆盖算术/尺寸/等式（`8×14`、`3+5=8`、`100÷4=25`、`满300减50`）、比例（`16:9`）、百分/千分比（`98.8%`、`5‰`）、零下/负数（`-5度`、`±0.5`）、公历月日（`3月8号`）、ASCII/复合 SI 物理量纲（`64GB`、`8厘米`）及保尺度规范多位数（`一千元 → 1000元`、`第三十七个 → 第37个`、`三万五 → 3.5万`、`四零二 → 402`），并在 Pass 2 `Keep` 分支保持等值格式化、在 `numeric_guard` 中强制校验表达式操作数守恒（彻底杜绝 Pass 2 漏转与丢数幻觉）。
- **延续 `v0.43.0` 外观定制、拼音效率与语音双模全面升级（合并社区 PR `#61` / `#108` 并收口 `#56` / `#71` / `#76` / `#87`）**：
  - **候选栏 Liquid Glass / 毛玻璃材质、同心圆角与边距自定义（`PR #61`）**：支持在 **偏好设置 → 排版与外观** 中自由切换系统毛玻璃（Vibrancy）与 macOS 26 原生 Liquid Glass 材质（macOS 14/15 自动优雅降级），精细调节面板圆角（0–24 pt 同心圆角几何自动夹紧）及垂直/水平内边距，实时预览所见即所得。
  - **全拼单字母高频简拼（`#56` / `PR #108`）**：新增可选开关「全拼单字母简拼」，在全拼下输入单个声母（如 `d`、`h`、`m`、`n`）即可直接列出该声母下高频常用字（`的`、`好`、`吗`、`你`），并接入常规个人习惯词频学习，关闭后零残留。
  - **Typeless 风格语音热键双模（`#87`）**：新增 **按住说话（默认）/ 混合双模（轻按免提、长按松手）/ 单击切换** 三种触发方式；轻按语音热键（`< 0.32 s` 无组合键）即可进入免提录音（再按即刻收尾跳过拖尾延迟、按 `Esc` 取消），长按仍维持松手即上屏。
  - **大陆标准异形词规范化（`#76`）**：内置 12 组严格上下文无关规范词对（`部份→部分`、`想像→想象`、`为甚么→为什么`、`像征→象征`、`接著→接着` 等），同时覆盖键盘候选（自动去重保高分）与语音输出（`raw` 模式豁免），并支持在设置页一键编辑 `variants.tsv` 新增、覆盖或禁用单条规则。
  - **个人词库导入全面加固与清晰反馈（`#71`）**：自动识别 UTF-8（含/不含 BOM）、UTF-16LE/BE 与 GB18030/GBK 编码，兼容搜狗/百度拼音在前格式（`'ni'hao 词条`）、空格分隔、大写 `.DICT.YAML`、纯中文词列自动注音以及 `.chimesync` / `.chimesync.gz`（含 macOS 安全作用域授权），在设置页明确反馈导入成功条数或失败原因。
- **延续 `v0.42.0` 高频体验与硬件/宿主兼容加固（10 项高优修复）**：
  - **Apple Notes / DOIT 宿主 IMK 兼容加固与零隐私诊断反馈（`#105`）**：严格按文档真实边界夹紧 `attributedSubstring`、全链路 `ChimeSafeIMK` ObjC 异常隔离、TSM `NSAttributedString` markedText 载荷与 US-QWERTY `keyCode` 兜底，并在菜单栏与偏好设置内置 **「复制诊断信息」** 与 **「反馈问题 (GitHub)」** 入口（零用户输入内容）。
  - **高频人名 / 自定义词典 / 简拼「一闪即消失」根治（`#100`、`#63`、`#31`）**：`consolidated_entities` 静默升级 `v3`，不再误杀常用字组成的 3 字 OOV 人名；为 `dicts/*.imedict` 用户词典打标，并在 Route A 合并中为显式负反馈纠偏、高频习惯词与用户词典词（含 `xjw → 肖军伟` 简拼与小鹤短同音词）提供保底保护。
  - **长语音 / 静音按住 GPU 发热优化与外接蓝牙耳麦恢复（`#101`、`#102`）**：说完话后尾静音期流式预览 0% GPU 休眠、8 秒以上长语音启用 `<= 50%` 占空比冷却（8 秒内短句保持 35 ms 极速跟手）、后台失败预润色不再循环重试；新增 `.AVAudioEngineConfigurationChange` 监听与瞬态重试/750 ms 零帧自恢复看门狗，修复韶音等外接蓝牙 HFP/SCO 耳麦无法语音输入问题。
  - **大屏候选栏与快捷交互升级（`#98`、`#97`、`#106`、`#80`）**：修复设置页候选词字号预设样式错位并将字号上限放宽至 **`48 pt`**（5×5 展开面板自适应屏幕宽度防溢出）；新增 **Control 键（左/右/双侧）切换中英文**；横排单行模式下按 `- / =`、`[ / ]`、`, / .`、`PageDown / PageUp` 自动展开 5×5 候选面板（竖排模式保持竖排翻页）。
- **语音后处理三阶段正交管线纯减法重构（`-2,090` 行）与 `chime replay-gate` 四维门禁（`clade:PM-33`）**：
  - **三阶段正交管线（Stage A / B / C）**：整文件移除 `deliver_hygiene.rs`（`-732` 行 Wave 10/12 毕业脚手架），切除 `edit_tagger.rs`（`-709` 行）、`postprocess.rs` 与 `worker.rs`（`-390` 行）中重叠的启发式补丁与二跳 RPC 桥接层，将离线语音收拢为 **Stage A（声学解码 + 统一缓存 `HotwordBiasTrie`）→ Stage B（Pre-Pass-2 个人混淆 + `Qwen3-1.7B Rewrite-LoRA v16` + 永久 `numeric_guard`/`entity_guard` + 正交确定性实体终态）→ Stage C（统一脚本标点与空格）**。
  - **四维真实历史回归门禁（`chime replay-gate` / `make replay-gate`）**：新增 100 条真实语境基准集 `benchmarks/voice_replay_gate_100.json`，一键验收 100/100 准确率零退步、`0/27 (0.00%)` 零误伤红线、本机真实录音温态延迟 **`P50 108 ms`** / 长语音 **`P95 192 ms`**，以及只读 `user_store.db` 离线挖掘 Precision **`36/36 (100.0%)`**。
- **100% 离线端侧夜间自进化飞轮（`clade:RFC-121` Phase 1 + Phase 2）**：
  - **字段内手动改字增量观察 + 个人混淆图（`PersonalConfusionGraph`）**：键盘在任何输入框内手动修正语音误识别（如 `face one → phase 1`、`哭得 → CUDA`）时自动锚定多跨度 LCS 差值、自动泛化 `<word> <N>` 数字槽位模板（`face <n> → phase <n>`），内置退格截断保护与双层级安全门控（`confirm == 1` 仅软偏置，`confirm >= 2` 才允许 OOV/多词/模板确定性修复），严密保护常规中英文词汇（如 `Hugging Face`、`Face ID`）永不误伤。
  - **端侧个人键盘重排器 + 纯 Metal `BI-12L` Top-4 Micro-LoRA（`< 650 ms`）**：每日空闲（接电源 + 空闲 ≥ 15 分钟 + 温度正常 + 后台 QoS）自动挖掘当日键盘与语音纠错信号，离线训练 `< 50 KB` L2 锚定个人重排器与 `~65 KB` FP16 稀疏顶层 Micro-LoRA；经 **60 条通用金丝雀回归门禁**（`60/60` 全通过）且单调优于旧版后才原子生效，并在 **偏好设置 → 词库与 AI → 夜间自进化** 提供透明日报、一键回滚与重置。
- **语音专名保真体系 & 缓存 `HotwordBiasTrie` 低延迟闭环（`clade:RFC-119`）**：
  - **5,686 词条 `tech-developer.imepack`（`v0.41.0`）+ 每日 `consolidated_entities` 聚合 + `entity_guard` 确定性守卫**：将系统编程、AI 推理、云原生与工具生态词表扩充至 `5,686` 条（自动通过 `releases-manifest.json` 静默更新），结合语音前后文专名保护与大小写保真守卫，阻断 `[CTX]` 干扰词劫持（如 `Haiku` 不再被 `H100` 劫持、`Rust AI` 不被截断）。
  - **FNV-1a 缓存 `HotwordBiasTrie` + Pass-2 前确定性预修**：流式预览与 `fn` 松手终态复用同一份 `< 1 µs` 命中缓存 Trie，并在 Pass 2 之前先行消解已确认个人混淆（消除投机解码回滚），实测松手延迟稳定在短句 `~105 ms`、长段 `~517 ms`。
- **延续 `v0.40.0` `Rewrite-LoRA v16` 通用中文数字 ITN 与全栈零 MLX 标杆**：继续内置 `Rewrite-LoRA v16`（数字 ITN 语义 `93.3%`、双负样本 `0%` 误改）与 `< 0.05 ms` 确定性数值保真守卫、零内存 `BI-12L` 语音同音救援、Pro `1.7B a8e4d4` 8-bit 音频编码器、`11 MB` 零 C++ 主二进制与键盘盲测 `test_holdout` **`95.35%`**（`p50 67.5 ms`，CPU **`-89.7%`**）。

- **在线交互体验与下载中心**：[https://tyrchen.github.io/chime/](https://tyrchen.github.io/chime/)
- **学术论文预印本（PDF）**：[*Chime: High-Accuracy On-Device Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing 12-Layer Distillation, and Sub-500 MB Two-Tier Reranking*](https://tyrchen.github.io/chime/chime-paper.pdf)（Typst 源码位于 [`paper/`](paper/)）
- **最新发布版本（`v0.46.1`）**：[GitHub Releases](https://github.com/tyrchen/chime/releases/latest)

---

## 下载与安装（`v0.46.1`）

系统要求：**macOS 14.0（Sonoma）/ macOS 15（Sequoia）/ macOS 26（Tahoe）及以上**，搭载 **Apple Silicon（`M1` / `M2` / `M3` / `M4` / `M5`）** 的 Mac。

### 通过 Homebrew 一键安装（推荐）

```bash
brew install --cask tyrchen/tap/chime
```

更新与卸载：

```bash
brew upgrade --cask tyrchen/tap/chime
brew uninstall --cask tyrchen/tap/chime
```

### 直接下载安装包

| 发布产物 | 下载直链 | 体积 | 说明 |
| :--- | :--- | ---: | :--- |
| **macOS 全功能安装包（`.pkg`）** | [**`Chime-v0.46.1-macos-arm64.pkg`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.pkg) | `203 MB` | 内置 **Tensa 0.17.1 全栈零 MLX / 零 `unsafe` 原生 Metal 3.1 / Metal 4.1 NAX 引擎（零 C++ 主二进制）** + **`v0.46.1` 通用词级多音字约束 + Route-A 动态实体词频校准 + 模糊音长短句与 5×5 面板精修** + **`v0.46.0` `BI-12L r2 (e8_l8)` 14B 列表蒸馏 8-bit 键盘底座（`229.6 MB`）+ Tier-2 `min_candidate_chars = 4` 长度门控** + 浏览器语音输入防卡死 + 精确词典候选永不消失 + 4,100+ 项正交全栈 E2E 验收 + 端侧夜间自进化飞轮 + 三阶段正交语音管线 + `EAGLE-1L` + 智能标点头 + `78 KB` 流式因果神经 VAD v2（兼容 `M1–M5` / `macOS 14.0+`）；安装至 `~/Library/Input Methods/Chime.app`，此后升级走 **`14.3 MB` 瘦身差分包**，**无需密码/指纹、静默完成且自动同步更新已安装模型与卡带** |
| **便携版应用包（`.zip`）** | [**`Chime-v0.46.1-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.zip) | `203 MB` | 解压后将 `Chime.app` 拖入 `~/Library/Input Methods/` 双击即可自动注册 |
| **瘦身增量应用包（自动更新）** | [**`Chime-app-v0.46.1-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.46.1/Chime-app-v0.46.1-macos-arm64.zip) | `14.3 MB` | 仅包含 App 二进制与资源，供内置更新器静默差分升级使用 |
| **独立键盘基础模型包（`v0.46.0` · `BI-12L r2 e8_l8`）** | [**`chime-base-model-v0.46.0.zip`**](https://github.com/tyrchen/chime/releases/download/v0.46.0/chime-base-model-v0.46.0.zip) | `189 MB` | 14B Exact-SNLM 列表蒸馏 + 8-bit Transformer 层（解压 `229.6 MB`）+ `EAGLE-1L` / `SmartPunct` / `LoraRouter` 侧挂头；老用户自动更新时由内置更新器静默校验同步 |
| **双向语音润色引擎（`v0.28.4`）** | [**`chime-voice-edit-tagger-v0.28.4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.28.4/chime-voice-edit-tagger-v0.28.4.zip) | `74.4 MB` | 6 层双向 `Qwen3-0.6B` 51K 无损词表 4-bit 原生 Metal 3.1 编辑标注引擎，Pass 2 耗时 **`~4.3 ms`**、数学零幻觉/零截断；可在 **偏好设置 → 语音输入** 一键按需安装 |
| **统一润色 & 改写 LoRA（`v0.40.0` · `v16`）** | [**`chime-rewrite-lora-qwen3-1.7b-r16-v16.zip`**](https://github.com/tyrchen/chime/releases/download/v0.40.0/chime-rewrite-lora-qwen3-1.7b-r16-v16.zip) | `15.3 MB` | Rank-16 `v16` 通用中文数字 ITN + 开放域同音/吞音纠错统一语音润色 LoRA，挂载于单一常驻 `Qwen3-1.7B` 改写进程（数字 ITN 语义 `93.3%`、双负样本 `0%` 误改、`KEEP p50 23 ms`） |
| **标准版离线语音包（0.6B · 默认推荐）** | [**`chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip) | `456 MB` | 默认推荐：`Wave 15` 联合编解码 QAT（`a4e8d4-g64`），结合 `v0.38.0` 零额外内存 `BI-12L` 同音贝叶斯救援，双语技术词偏置 + 自动 ITN 与句首重说回退、零静音回声；推荐在 **偏好设置 → 语音输入** 一键安装 |
| **Mac Pro 1.7B 语音包（`v0.38.0` · 8-bit 音频编码器）** | [**`chime-voice-pro-1.7b-a8e4d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.38.0/chime-voice-pro-1.7b-a8e4d4-g64.zip) | `1.12 GB` | Mac 大模型旗舰档：`Qwen3-ASR-1.7B` 8-bit 音频编码器（`a8e4d4-g64`）+ 自动同步 `acoustic_enc_a8e4d4_r24` 声学 LoRA，高保真声调与中英混说精度；在 **偏好设置 → 语音输入** 一键切换 |
| **古诗词曲赋与古文卡带（`v0.41.0`）** | [**`classics-poetry.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.41.0/classics-poetry.imepack.zip) | `15 MB` | `266,816` 古典词条 + `231,593` 条全篇 `Tab` 续写链 + 12L SNLM 锚定 Rank-8 古文 LoRA（`4.14 MB`） |
| **开发者中英双语卡带（`v0.41.0`）** | [**`tech-developer.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.41.0/tech-developer.imepack.zip) | `3.9 MB` | `5,686` 条系统/AI/云原生中英术语 + 精确驼峰大小写 + 语音热词联防 + 12L SNLM 锚定 Rank-8 技术 LoRA（`4.14 MB`） |
| **可选双向 Tier-2（`v0.46.0` · `Judge v6 1.7B 8L Q4`）** | [**`chime-tier2-judge-v6-17b-8l-q4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.46.0/chime-tier2-judge-v6-17b-8l-q4.zip) | `348 MB` | 8 层双向 `Qwen3-1.7B` Q4 交叉重排器（解压 `402.7 MB`），配 `min_candidate_chars = 4` 门控仅对 `10.1%` 低置信度长句升级，盲测 `test_holdout` 达 **`95.84%`**；解压后放到 `~/Library/Application Support/Chime/models/tier2` 或在偏好设置选择目录即可（5 分钟空闲自动卸载） |
| **SHA-256 校验清单** | [**`SHA256SUMS.txt`**](https://github.com/tyrchen/chime/releases/latest/download/SHA256SUMS.txt) | `1 KB` | 安装包、双向润色引擎、双档离线语音包、LoRA、卡带与 Tier-2 完整性哈希校验值 |

> **Apple 官方公证 + 零密码静默升级 + 双档模型自动同步（`v0.26.0`）**：
> - `.pkg` 与 `.zip` 均已通过 **Apple Developer ID 正式签名与 Apple Notary Service 公证装订**；内置零遥测自动更新器（双重校验 `SHA-256` 与 `Developer ID` 证书链，支持随时关闭）。
> - 安装后后续版本更新仅下载 **`16 MB` 瘦身 App 包**，免密静默完成且不中断已打开窗口；若用户已安装基础模型或离线语音模型且 `releases-manifest.json` 发布了新版本，升级后会在后台**自动静默校验并同步更新模型**，无需手工重新下载。

### 挂载 `.imepack` 领域扩展卡带（免重启热加载）

- **偏好设置一键在线安装（推荐）**：点击右上角菜单栏 `[中]` -> **偏好设置…** -> **词库与 AI**，直接点击 **「一键安装」** 或 **「更新」** 即可自动完成下载、`SHA-256` 校验与免重启热挂载（应用升级后已安装的官方卡带也会自动同步到对应 12L SNLM 版本）。
- **本地文件导入**：在偏好设置中点击 **导入词库或 `.imepack`…**，选择本地 `.imepack.zip` 或搜狗 `.scel` / Rime `.dict.yaml`。
- **命令行导入**：
  ```bash
  chime pack install ~/Downloads/classics-poetry.imepack.zip
  chime pack install ~/Downloads/tech-developer.imepack.zip
  chime pack list
  ```
  所有扩展包存放在 `~/Library/Application Support/Chime/packs/` 下，与常驻统一内存的同一份 `139.6 MB` BI-12L 基础模型共享权重，不重复占用内存。

---

## 核心特性

1. **BI-12L `SOUP-50 + SNLM` 蒸馏底座 + 原生 `EAGLE-1L` 灰字联想 & 智能标点（`v0.17.0` 全新突破）**：
   - 将 BI-18L 进一步剪枝为 **12 层**，结合 Born-Again 蒸馏 + `Qwen3-14B-Base` 在线蒸馏权重融合（`SOUP-50`）与 **Self-Normalizing LM Head (`SNLM`) 稀疏候选行收集**（跳过 36K 全词表投影与 `logsumexp`），体积从 `190.3 MB` 缩减至 **`139.6 MB`（`-26.6%`）**、Metal 推理提速 **`~30%`**（逐键 `p50 = 13.1 ms`），单模型盲测反涨 **`+1.48%` 达 `93.76%`**！
   - **零阻塞异步 `EAGLE-1L` 神经灰字 `Tab` 续写（`8.3 MB` 4-bit MLX）+ `SmartPunctHead` 智能标点提示（`1.1 MB` FP16）**：共享同一次 12L 隐状态，以最低优先级在后台预测高置信度后续词组（如 `周末有空的话我们一起 -> ⇥ 出去玩`）或句末/句中标点（如 `你明天下午有空吗 -> ⇥ ？`），内置防复读与“宁缺毋滥”置信度门控，按 `Tab` 一键上屏、继续打字瞬间抢占取消，偏好设置支持独立开关。
   - **`< 500 MB` 超级可选 Tier-2（`481 MB 14B-BI-16L` 4-bit QAT）**：直接从 `Qwen3-14B-Base` 蒸馏并完成 Group-64 4-bit QAT（量化差距仅 `0.0049 nats`），搭配校准默认参数（`margin = 2.2`, `alpha = 0.45`）仅触发 `14.8%` 即可在严格盲测达到 **`94.36%`**（`MRR 0.9543`、`dev_suite 96.26%`、`p50 = 93.4 ms`），且支持 **5 分钟空闲自动卸载**与跨窗口 RAM-only 实体记忆。
2. **原生 Swift 6 极致顺滑交互（v0.14.0 全面打磨）**：
   - **候选栏零跳动**：引入会话级垂直锚点与上下方向锁、紧凑单行等高布局，并在异步神经候选刷新时锁定窗口位置、关闭隐式 `CATransaction` 动画，彻底解决长句输入时候选栏上下乱跳问题。
   - **中英切换零重复浮窗**：使用 `deviceIndependentFlagsMask` 精确去重与 150 ms 防抖冷却，配合 `setMarkedText` 后的光标矩形有效性校验，根治 `Shift` 切换时 `中 / En` 徽章在屏幕两个位置重复闪现的问题；支持鼠标悬停高亮与四边多屏安全夹紧。
   - **清爽零冗余单行栏 + 离线 Emoji / 颜文字联想（v0.14.1 新增）**：紧凑横排候选栏仅保留极简 `⌄` 展开按钮；内置 100% 离线 Unicode Emoji 与颜文字联想（如 `笑哭 -> 😂`、`开心 -> 😄 / ヽ(✿ﾟ▽ﾟ)ノ`、`赞 -> 👍`，输入 `biaoqing` / `yanwenzi` 浏览全部），绝不抢占 `#1` 首选、不污染语言模型上文，偏好设置支持独立开关及「终端/IDE 静默」策略。
   - **全拼、双拼、简拼与四类盲打容错**：支持全拼、首字母简拼（`wsm -> 为什么`）、**小鹤 / 自然码 / 微软双拼**、零膨胀动态模糊音，以及邻键乱序（`shaungpin -> 双拼`）、QWERTY 邻键误触（`shuruga -> 输入法`）、连击重键剔除（`mohuyign -> 模糊音`）与跨音节吞音恢复（`chunuanhuakai -> 春暖花开`）。
3. **对齐主流输入法习惯的中英混输、双模式英文纠错与智能空格**：
   - **免切换同轨混输 + 可配置 `Shift` 内联切换**：既支持免切换同轨解码（`woshiyongmacoshegithub -> 我使用 macOS 和 GitHub`、`bangworeviewzhegepr -> 帮我 review 这个 PR`、大写开头直输英文），也支持左/右 `Shift` 切换内联英文模式（菜单栏实时显示 **`En`**）。
   - **双模式英文拼写自动纠错（退格键 `⌫` 一键撤回）**：零额外内存 `mmap` 二分探测覆盖中文混输与 `En` 直输模式（`reivew -> review`、`kubernets -> Kubernetes`、`definately -> definitely`），终端与驼峰标识符自动豁免。
   - **智能排版与标点**：支持中英文/数字前后自动加空格（默认开启可随时关闭）、`⌃.` 切换全半角标点（自动豁免 `3.14` 与 `12:30`）、自定义 `- / =` / `[ / ]` / `, / .` 翻页与 `; / '` 二三候选快选。
4. **零拷贝 `CHIMED02` 词库、全篇「一路 `Tab`」诗词续写与多 LoRA 卡带**：
   - `core.imedict` 内置 `400,000+` 无损瘦身核心中英词条（`19.7 MB`）与 16 字节有序 FNV-1a 续写哈希表，`< 0.8 ms` `mmap` 冷启动；支持唐诗宋词古文名篇逐句 `Tab` 续写、重首句消歧与防复读。
   - 原生纯 Rust 导入 **搜狗 `.scel`**、**百度 `.bdict`**、**Rime `.dict.yaml`**、**TSV** 与 **macOS 系统文本替换**，配合本地 `SQLite`（`WAL`）实时学习个人词频与退格负反馈。
   - **秩堆叠 Multi-LoRA 旁路 + 律绝对仗单纯形路由**：多个 12L SNLM 锚定 Rank-8 卡带（`4.14 MB`）预拼接为两次矩阵乘，按宿主应用 Bundle ID、文言虚词与五七言对仗韵律平滑调度。

---

## 整体架构与官方评测基准

```text
原始按键流 + 光标前 96 字滑动上下文 + 当前宿主应用 Bundle ID
                       │
                       ├────────────────────────────────────────────────┐
                       ▼                                                ▼
┌─────────────────────────────────────────────┐  ┌─────────────────────────────────────────────┐
│ 快路径 · 零拷贝双轨网格 (< 0.8 ms · 0 阻塞) │  │ 异步精排 · BI-12L SNLM Route A + 副头       │
│  • mmap CHIMED02 核心词图 (19.7 MB) + 卡带  │  │  • BI-12L SOUP-50 SNLM (139.6 MB, 36K 词表) │
│  • 模糊音代数 + 4 类错键容错 + SQLite 习惯  │  │  • 稀疏候选行收集 + 可选 481 MB BI-16L T2   │
│  • 按键瞬间即刻上屏候选，永不卡手           │  │  • EAGLE-1L 灰字 Tab (8.3 MB) + 智能标点    │
└──────────────────────┬──────────────────────┘  │  • 秩堆叠 12L SNLM-LoRA 动态路由            │
                       │                         └──────────────────────┬──────────────────────┘
                       └───────────────────────┬────────────────────────┘
                                               ▼
                        会话锚点锁定 & Swift 6 零跳动原生候选面板
```

### 跨版本端到端准确率演进（5 套官方基准 · 共 22,328 条用例）

> 严格遵守零数据泄露纪律：`test_holdout.tsv`（1,010 条）与 `test_holdout_10k.tsv`（10,000 条）为严格盲测集，全程从未查看单条内容，也未参与任何蒸馏、LoRA 微调或超参搜索。

| 版本与模型配置 | 模型体积 | `contextual_open` (60) | `dev_suite` (1,258) | 盲测 `test_holdout` (1,010) | `dev_suite_10k` (10,000) | 盲测 `test_holdout_10k` (10,000) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.10.0` · 6L `Qwen3-0.6B` Rerank (24K) | `64.2 MB` | — | `86.01%` | `70.89%` | — | — |
| `v0.12.2` · 8L `Qwen3-4B` 蒸馏 Rerank (36K) | `87.8 MB` | — | `89.51%` | `75.84%` | — | `66.45%` |
| `v0.13.0` · 8L `Qwen3-4B` 蒸馏 + Route A | `87.8 MB` | — | `91.49%` | `83.66%` | `77.00%` | `75.31%` |
| `v0.14.0` · 28L `Qwen3-14B` 蒸馏 + 4× 融合 Route A | `256.7 MB` | `93.33%` (`Hit@3 98.3%`) | `93.16%` (`Hit@5 97.9%`) | `90.00%` (`+6.34%`) | `81.34%` (`+4.34%`) | `79.70%` (`+4.39%`) |
| `v0.15.0` · BI-18L `e8_l4` 混合精度 + 贝叶斯双提案 Route A | `190.3 MB` (`-26%`) | `93.33%+` | `93.80%` (`Hit@5 98.4%`) | `90.59%` (`Hit@5 95.5%`) | `81.82%` (`Hit@5 91.5%`) | `80.93%` (`Hit@5 90.6%`) |
| `v0.15.5` · 无损 `RouteABeamCache` + 解码器深挖 + 双拼省韵 | `190.3 MB` | `95.0%+` | `95.31%` (`Hit@5 98.9%`) | `92.28%` (`Hit@5 96.3%`) | — | `81.55%` (`Hit@5 91.1%`) |
| `v0.16.0` · + 可选本地 Two-Tier `Qwen3-4B 4-bit`（门控 18.7%） | `190.3 MB` (+2.27 GB) | `96.7%+` | `95.63%` (`Hit@5 98.9%`) | `94.36%` (`p50 147 ms`) | — | `84.58%` (`Hit@5 91.05%`) |
| `v0.17.0` · BI-12L `SOUP-50 + SNLM` 纯单模型 | `139.6 MB` (`-26.6%`) | `95.0%+` | `95.31%` (`Hit@5 99.1%`) | `93.76%` (`+1.48%`, `p50 91.9 ms`) | — | `82.07%` (`Hit@5 91.25%`, `p50 90.5 ms`) |
| `v0.17.0` · + 可选 `<500 MB` `14B-BI-16L` Tier-2（门控 14.8%） | `139.6 MB` (+481 MB) | `96.7%+` | `96.26%` (`MRR 0.976`) | `94.36%` (`MRR 0.9543`, `p50 93.4 ms`) | — | — |
| **`v0.18.0–v0.22.0` · 动态个人实体 + Route-A 混合简拼 + 混输纠错 + `.chimesync` 跨端同步（纯单模型）** | **`139.6 MB`** | **`95.0%+`** | **`95.31%`** (`MRR 0.9707`) | **`94.06%`** (**`MRR 0.9530`**, `code_switch +5.08%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.18.0–v0.22.0` · + 可选 `<500 MB` `14B-BI-16L` Tier-2（门控 14.5%）** | **`139.6 MB` (+481 MB)** | **`96.7%+`** | **`96.10%`** (`MRR 0.9746`) | **`94.55%`** (`MRR 0.9560`) | — | — |
| **`v0.35.0` · `v0.30.0` BI-12L + 融合权重校准 + Shared Prefix KV + 多音字先验（MLX）** | **`139.6 MB`** | **`95.0%+`** | **`95.47%`** (`MRR 0.9711`) | **`95.54%`** (`p50 88.0 ms`, `polyphone 100%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.36.0–v0.45.6` · Tensa 0.12 全栈零 MLX / 零 `unsafe` 原生 Metal 3.1（`v0.30.0` BI-12L `e8_l4` + 浏览器语音防卡死与精确候选永不丢失 + 4,098 项 Flight-Recorder 正交 E2E + `Rewrite-LoRA v16` · 0 C++ 依赖）** | `139.6 MB` | `95.0%+` | `95.55%` (`Hit@3 98.81%`) | `95.54%` (`p50 67.5 ms`, `-89.7%` CPU) | — | `80.27%` *(同口径 `v0.45.6+`)* |
| **`v0.46.0–v0.46.1` · `BI-12L r2 (e8_l8)` 14B Exact-SNLM 列表蒸馏 8-bit 底座 + Metal 4.1 NAX + 词级多音字与动态实体校准（纯单模型）** | **`229.6 MB`** | **`95.0%+`** | **`95.71%`** (**`+0.16 pp`**, `MRR 0.9718`) | **`95.64%`** (**`Hit@5 98.22%`**, `MRR 0.9685`) | — | **`80.45%`** (**`+18 题`**, `MRR 0.8411`) |
| **`v0.46.0–v0.46.1` · + 可选 `Judge v6 (1.7B 8L Q4)` Tier-2（长度门控 `min_chars=4`, `10.1%` 升级）** | **`229.6 MB` (+402.7 MB)** | **`96.7%+`** | — | **`95.84%`** (**`+0.30 pp`**, `MRR 0.9695`) | — | **`80.27%`** (`p50 64.5 ms`) |

### `v0.46.1` 全栈零 MLX 原生 Metal 3.1 / 4.1 vs `v0.35.0` MLX 实测对比（Apple M5 Pro 本机）

| 评测维度 | `v0.35.0` MLX 基线 | `v0.46.1` 全栈零 MLX 原生 Metal | 改善幅度 |
| :--- | ---: | ---: | :--- |
| **盲测 `test_holdout` (1,010 条, `beam=6`) Acc@1 / Hit@3** | `95.25% / 97.23%` | **`95.35% / 97.43%`** | **`+0.10% / +0.20%`**（`MRR 0.9627 → 0.9640`） |
| **盲测 `test_holdout` 延迟 `p50 / p95 / p99`** | `83.8 / 302.2 / 383.8 ms` | **`67.5 / 226.3 / 264.1 ms`** | **`-19.4% / -25.1% / -31.2%`**（`dev_suite p50 40.7 ms`） |
| **活跃峰值物理内存（`phys_footprint`）** | `486.7 MiB` | **`306.3 MiB`** | **`-180.4 MiB (-37.1%)`** |
| **总 CPU 耗时（user+sys）与退休指令数** | `104.77 s` / `1,317.7B` | **`10.75 s` / `121.9B`** | **`-89.7% (9.75× 降耗)` / `10.81×` 更少指令** |
| **`Chime.app` 主二进制 / 瘦身更新包 / `mlx.metallib`** | `28 MB` / `18.2 MB` / `1.4 MB` | **`11 MB` / `13.2 MB` / `0 B`** | **主二进制 `-61%`、零 `libc++` 依赖、全量构建提速 `~6.7×`** |
| **离线语音（`Pro 1.7B` + 流式 VAD + Pass 2 `SPEC_K=7`）** | VAD `25 ms` · P1 `229 ms` · P2 `173 ms` | **VAD `0.05 ms` · P1 `47–119 ms` · P2 `93–152 ms`** | **VAD `300×+`、语音全链路提速 `2–3×`（100% 数学无损）** |

### 离线双语语音 ASR & Chime Deliver Protocol v1 演进（`v0.19.0 → v0.46.1` · Wave 5 → Tensa 0.17 零 `unsafe` Metal 4.1 底座 + 浏览器零卡死 HUD 语音预览 + 三阶段正交语音管线 + 统一中文数字 ITN 引擎 + 双模免提触发 & 异形词规范 + `Rewrite-LoRA v16`）

| 版本与模型配置（120K 词表 `Qwen3-ASR`） | 模型体积 | `FLEURS` CER ↓ | `ASCEND` 实声混说 ↓ | 技术词有偏置 CER / 召回 | `Deliver-75` (`Act` / `FR` / `Sil`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base · 原始 `Qwen3-ASR-0.6B` PTQ (`a4e8d4`) | `470 MB` | `5.11%` | — | — | — |
| `v0.19.0` · Wave 6 Anti-Echo QAT (`a4e8d4`) | `470 MB` | `4.81%` | — | `4.03%` / `85.3%` | `11.89%` (`74/75` · `1/18` · `0/10`) |
| `v0.19.5` · Wave 7 `Act-4×` QAT (`a4e8d4`) | `470 MB` | `4.65%` | — | `4.50%` / `85.3%` | `8.53%` (`75/75` · `0/18` · `0/10`) |
| `v0.20.0` · Wave 8 TechAudio QAT (`a8e8d4`) | `559 MB` | `4.50%` | — | `2.48%` / `96.0%` | `7.63%` (`75/75` · `0/18` · `0/10`) |
| Wave 9 · 联合编解码 QAT (`a4e8d4` / `a8e8d4`，量化差缩小 `12×`) | `470 / 559 MB` | `4.79% / 4.86%` | — | `1.32%` / **`100%`** | `7.78%` (`75/75` · `0/18` · `0/10`) |
| `v0.21.0` · Wave 10 联合编解码 QAT + Modes H–M2 (`a8e8d4`) | `486 MB` | `4.81%` | — | **`0.85%` / `98.7%`** | `8.48%` (`74/75` · `0/18` · `0/10`) |
| **`v0.22.0` · Wave 15 标准版 `0.6B`（Pro-1.7B 蒸馏 + Joint QAT `a4e8d4`）** | **`460 MB (.zip)`** | **`5.30%`** | **`8.10%`** (`-2.1×`) | `W12-Grad 23/24` | **`5.58%`** (**`75/75`** · **`0/18`** · **`0/10`**) |
| **`v0.22.0` · Mac Pro 旗舰版 `1.7B`（S2 Joint QAT `a4e8d4`）** | **`853 MB (.zip)`** | **`4.71%`** | **`5.79%`** (`-3.0×`) | `W12-Grad 24/24` | **`5.04%`** (**`75/75`** · **`0/18`** · **`0/10`**) |
| **`v0.38.0` · Pro `1.7B a8e4d4`（8-bit 音频编码器 + `acoustic_enc_a8e4d4_r24`）+ 零内存 `BI-12L` 同音救援** | **`1.12 GB (.zip)`** | **`a8` 声调高保真** | **开放域同音修复 `92.5%` (`37/40`)** | **负样本误改 `0.00%` (`0/20`)** | **删字 `0%` · 干净句 `+2–4 ms`** |
| **`v0.39.0` · `Rewrite-LoRA v15`（开放域同音/吞音协议 M3）+ 零内存 `BI-12L` 联合救援** | **`+15.3 MB LoRA`** | **独立 P2 `57.5%` (`+27.5 pp`)** | **联合开放域修复 `95.0%` (`38/40`)** | **负样本误改 `0.00%` (`0/20`)** | **删字 `0` · `KEEP p50 22 ms`** |
| **`v0.40.0` · `Rewrite-LoRA v16`（Neuro-Symbolic 通用中文数字 ITN）+ 确定性数值保真守卫** | **`+15.3 MB LoRA`** | **数字 ITN `90.0%` (`93.3%` 语义)** | **数字负例误改 `0.00%` (`0/24`)** | **同音负例误改 `0.00%` (`0/20`)** | **`KEEP p50 23 ms` · `100%` 算术保真** |
| **`v0.41.0` · 端侧夜间自进化飞轮（个人混淆图 + 个人重排器 + `BI-12L` Micro-LoRA）+ `entity_guard` + 5,686 词 `tech-developer` + 缓存 `HotwordBiasTrie`** | **`+65 KB Micro-LoRA`** | **60 条金丝雀 `60/60`** | **端侧增量增益 `+8.1%`** | **`tech-developer` `5,686` 词** | **短句 `~105 ms` · `< 650 ms` 夜间收敛** |
| **`v0.41.1` · 语音管线纯减法三阶段正交重构（`-2,090` 行）+ `chime replay-gate` 四维门禁** | **`-2,090` 行代码** | **100 条门禁 `100/100`** | **反误伤 `0.00%` (`0/27`)** | **DB 挖掘 `100%` (`36/36`)** | **实声温态 `P50 108 ms` · 长句 `P95 192 ms`** |
| `v0.42.0` · 静音 0% GPU 休眠 + 长语音占空比节流 + 蓝牙 HFP/SCO 自恢复 + IMK 兼容加固 | 0 额外权重 | 100 条门禁 `100/100` | 反误伤 `0.00%` (`0/27`) | 尾静音预览 `0%` GPU | 短句 `<8s` 保持 `35 ms` 节拍 · 长句 `<=50%` 占空比 |
| **`v0.43.0–v0.45.6` · Tensa 0.12 `tensa-qwen3-asr` + 浏览器零卡死 HUD 预览 + Typeless 混合双模 + 异形词规范化 + 统一确定性中文数字 ITN（含古文无量词守卫 E5、SI 词头/钟点保护、算式中文标点保真与短句快通）与数字守恒律** | **0 额外权重** | **100 条门禁 `100/100`** | **反误伤 `0.00%` (`0/27`)** | **1 词法器 + 3 原语 `<0.1 ms`** | **算术/比例/SI/多位数零漏转、古文熟语 35ms 快通** |

- **`v0.22.0` 实测亮点（Apple Silicon Metal 纯 Rust）**：
  - **双档离线语音自由切换（460 MB 标准版 vs 853 MB Mac Pro 旗舰版）**：在「偏好设置 → 语音输入」中支持一键切换两档模型；`Wave 15 0.6B` 经 `Pro 1.7B` 教师知识蒸馏后比 `v0.21` 体积缩小 `90 MB`（`550 → 460 MB`），同时真实人声中英混说（`ASCEND`）CER 从 `17.22%` 暴降 **2.1×** 至 **`8.10%`**、`Deliver-75` 达 **`75/75 (100%)`**、`Deliver CER` 降至 **`5.58%`**；Mac 旗舰 **`Pro 1.7B`** 进一步压至 `FLEURS 4.71%`、`ASCEND 5.79%`、`Deliver CER 5.04%`（`24/24` 毕业测试满分）。
  - **`.chimesync` AirDrop 跨设备个人词库同步**：一键导出/导入本地 `SQLite` 个人习惯、二元组、应用亲和度与负反馈快照，通过 AirDrop 无网离线同步 Mac 词库到 iPhone Chime App，幂等合并、零云端上传。
  - **键盘拼音持续保持 94%+ 盲测标杆**：纯 `139.6 MB` 单模型盲测 **`94.06%`**（`MRR 0.9530`），叠加 `481 MB 14B-BI-16L` Tier-2 达 **`94.55%`**（`MRR 0.9560`），并通过键盘退格改字自动回灌语音个人实体记忆（跨模态闭环学习）。

---

## 训练只属于本机的私有文风 `.imepack` 卡带

你可以用自己过去的 Markdown 博客或笔记，**100% 在本机 Apple Silicon GPU（`mps`）上断网微调**出专属的 12L SNLM 锚定 Rank-8 私有文风卡带（`private_pack: true`），全程零数据出本机：

```bash
# 1. 在本地扫描并清洗历史 Markdown 文章（自动剔除链接、邮箱、API Key、代码块与 Frontmatter）
uv run --python 3.12 --no-project --with jieba --with pypinyin \
  python tools/prepare_pack_corpora.py \
  --personal-posts ~/Notes/essays \
  --private-out /tmp/chime_private_personal

# 2. 直接在本机 Apple Silicon Metal 上基于 BI-12L SNLM 流形训练 4.14 MB Rank-8 LoRA
uv run --python 3.12 --no-project --with torch --with safetensors --with transformers \
  --with datasets --with huggingface_hub --with mlx --with numpy \
  python tools/colab_train_loras.py \
  --q4-model-dir dist/base_neural \
  --vocab dist/base_neural/vocab.json \
  --private-txt /tmp/chime_private_personal/personal_lora_corpus.txt \
  --private-out-lora /tmp/chime_private_personal/personal_lora.safetensors \
  --steps 320

# 3. 打包并安装至 ~/Library/Application Support/Chime/packs/，随后清理临时目录
cargo run --release -p chime-cli -- pack build /tmp/chime_private_personal/personal-style.imepack \
  --id personal-style \
  --name "个人文风私有包" \
  --routing always \
  --lora-scale 0.75 \
  --private \
  --tsv /tmp/chime_private_personal/personal_lexicon.tsv \
  --ngrams /tmp/chime_private_personal/personal_ngrams.tsv \
  --lora /tmp/chime_private_personal/personal_lora.safetensors

cargo run --release -p chime-cli -- pack install /tmp/chime_private_personal/personal-style.imepack
rm -rf /tmp/chime_private_personal
```

---

## 仓库目录结构与从源码构建

| 目录 | 模块职责 |
| :--- | :--- |
| `crates/phonetics` | 汉语拼音音节代数、小鹤/自然码/微软双拼、动态模糊音、四类错键算子与中英混输音系判定 |
| `crates/lexicon` | 零拷贝 `mmap` `CHIMED02` 二进制词典、$O(\log C)$ FNV-1a 诗词续写表、第三方词库导入与 `SQLite`（`WAL`）个人习惯库 |
| `crates/decoder` | 双轨束搜索网格解码器、概率空间分离、上下文诗词续写晋升与防抖冻结窗口 |
| `crates/metal` | **全栈零 MLX 原生 Apple Metal 3.1 运行时**（AOT `.metallib`，统一承载键盘 `BI-12L` / `Multi-LoRA` / `EAGLE-1L` / `SmartPunct`、可选 `Tier-2`、`BidirEditTagger`、`Qwen3-1.7B` 改写与 `Qwen3-ASR` 语音引擎，零 `libc++` 依赖） |
| `crates/neural` | 原生 Metal 3.1 BI-12L `SNLM` `Qwen3` 引擎、Shared Prefix KV 束搜索、`EAGLE-1L` 神经灰字续写头、`SmartPunctHead`、可选 `14B-BI-16L` Tier-2 与秩堆叠多 LoRA |
| `crates/rewrite` | 独立 `--rewrite-worker` 进程，作为唯一常驻 `Qwen3-1.7B-Instruct` 4-bit 宿主统一服务选区语音改写与语音 Pass 2 润色（支持优先级抢占与空闲自动退出） |
| `crates/voice` | 100% 离线 `Qwen3-ASR` 双语语音引擎（`HotwordBiasTrie` 词表偏置、log-prob 置信门控、`BidirEditTagger`、滞回 VAD Min-Cut、终身 Phonetic RAG 与安全护栏模块 `worker_guards`） |
| `crates/core` | 32 槽位 LRU 会话状态机、异步 Route A（`route_a.rs`）与推送唤醒调度器、TOML 可加载调优参数、运行时计数器、跨窗口实体记忆与 `.imepack` v2 卡带管理 |
| `crates/ffi` | 无状态窄 C ABI 接口层，衔接 Rust 核心与 Swift 6 宿主 |
| `apps/cli` | `chime` 命令行工具集（`decode`、`dict-build-base`、`dict-compile`、`pack`、`corpus-export`、`eval` 与全套 `bench` 评测） |
| `macos/` | Swift 6 `@MainActor` 原生 `InputMethodKit` 应用包（`Chime.app`）、会话锚定候选栏、`5×5` 网格、零遥测自动更新器与偏好设置窗口 |
| `tools/` | `BI-12L` / `BI-16L` 蒸馏与 QAT（`train_tier1_bi12l.py`、`train_tier2_bi12l.py`）、`EAGLE-1L` & 智能标点训练、12L SNLM-LoRA 训练（`colab_train_loras.py`）与 MLX 量化工具 |
| `paper/` | Typst 学术论文源码（`chime-paper.typ`、`figures.typ`）、可复现实验结果及 arXiv LaTeX 投稿包（`paper/arxiv/`） |
| `site/` | GitHub Pages 静态落地页、交互式诗词 `Tab` 续写演示、官方基准面板与 `.imepack` 下载中心 |

```bash
# 代码格式检查、严格 Clippy Pedantic 静态分析（零告警）及全套单元/文档测试
make fmt && make lint && make test

# 运行端到端准确率与 Metal GPU 延迟基准评测
make bench-dev
make bench-test

# 从源码编译、签名并安装至 ~/Library/Input Methods/Chime.app
make install-macos

# 构建 .pkg 安装器、.zip 归档、公开 12L .imepack.zip 卡带与 SHA256SUMS.txt
make release-artifacts

# 编译 Typst 学术论文 PDF 与 arXiv pdflatex 源码包
make paper-arxiv
```

---

## 隐私与安全设计

- **彻底零按键联网**：日常输入过程零网络请求、零设备指纹、零遥测 SDK；你的每一次按键、个人高频词与 `.imepack` 权重严格只留在你的 Mac 本地磁盘中。（可选的自动更新检查默认每 24 小时仅只读拉取静态 `releases-manifest.json`，可在偏好设置随时一键关闭。）
- **硬件级安全输入旁路**：每次按键自动检查 macOS `IsSecureEventInputEnabled()`，一旦焦点进入系统密码框、终端 `sudo`/SSH 口令提示或 1Password/钥匙串弹窗，立即原样放行并停止记录上下文。
- **内存安全边界**：全部纯逻辑 Rust Crate（`phonetics`、`decoder`、`neural`、`core`、`cli`）开启 `#![forbid(unsafe_code)]`，仅在只读词典 `mmap` 映射与极薄的 C FFI 边界保留最小受控封装。

---

## 引用（Citation）

如果 Chime 的拼音约束端侧神经解码、流形/柔和 KL 蒸馏或秩堆叠多 LoRA `.imepack` 架构对你的研究或工程有所帮助，欢迎引用：

```bibtex
@article{chen2026chime,
  title   = {Chime: Sub-3ms On-Device Neural Pinyin Input via Manifold-Aligned Distillation and Rank-Stacked Multi-LoRA Cartridges},
  author  = {Chen, Tian},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/tyrchen/chime}
}
```

## 开源许可（License）

本项目采用 `MIT + NO CLAUDE`（`MITNC-1.0`）许可（见 [LICENSE](LICENSE)）。第三方开源词库署名详见 [NOTICE](NOTICE)。
