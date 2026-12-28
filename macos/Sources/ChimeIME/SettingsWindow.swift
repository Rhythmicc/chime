import AppKit
import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// Native macOS SwiftUI Preferences Window controller for Chime IME.
///
/// Uses a full-size content view with a translucent macOS sidebar, quiet single-edge cards,
/// live interactive candidate bar preview, and progressive disclosure for power-user options.
@MainActor
public final class ChimeSettingsWindowController {
    public static let shared = ChimeSettingsWindowController()

    private var window: NSWindow?

    private init() {}

    public func showWindow() {
        if let existing = window {
            existing.makeKeyAndOrderFront(nil)
            existing.makeFirstResponder(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hosting = NSHostingController(rootView: ChimeSettingsView())
        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 840, height: 680),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.title = "Chime 偏好设置"
        win.titleVisibility = .hidden
        win.titlebarAppearsTransparent = true
        win.isMovableByWindowBackground = true
        win.toolbarStyle = .unifiedCompact
        win.contentViewController = hosting
        win.minSize = NSSize(width: 740, height: 580)
        win.setContentSize(NSSize(width: 840, height: 680))
        win.center()
        win.isReleasedWhenClosed = false
        win.makeKeyAndOrderFront(nil)
        win.makeFirstResponder(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.window = win
    }

    /// Clears stray keyboard focus rings when switching custom sidebar tabs.
    func clearWindowFocusRing() {
        window?.makeFirstResponder(nil)
    }

    @discardableResult
    public func presentImportOpenPanel() -> (fileName: String, count: Int64)? {
        let panel = NSOpenPanel()
        panel.title = "导入词库 (.scel / .bdict / .dict.yaml / .tsv / .txt / .chimesync) 或扩展卡带 (.imepack / .zip)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            let count = ChimeEngineBridge.shared.importAsset(url: url)
            return (url.lastPathComponent, count)
        }
        return nil
    }

    /// Creates (if absent) and opens `~/Library/Application Support/Chime/variants.tsv` in the
    /// default text editor so users can add, override, or disable variant normalization rules.
    public func openCustomVariantsTable() -> URL? {
        guard let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime", isDirectory: true)
        else {
            return nil
        }
        try? FileManager.default.createDirectory(at: appSupport, withIntermediateDirectories: true)
        let fileURL = appSupport.appendingPathComponent("variants.tsv")
        if !FileManager.default.fileExists(atPath: fileURL.path) {
            let template = """
            # Chime 自定义异形词规范表（UTF-8，每行一条：非规范词<Tab>规范词）
            # 修改保存后，在偏好设置点击「热重载配置与模型」立即生效。
            # 如需禁用某条内置规则，将词映射到自身即可，例如：
            # 部份\t部份
            # 如需新增个人规范规则，例如：
            # 登陆系统\t登录系统
            """
            try? template.write(to: fileURL, atomically: true, encoding: .utf8)
        }
        NSWorkspace.shared.open(fileURL)
        return fileURL
    }

    public func presentTier2ModelFolderPanel() -> String? {
        let panel = NSOpenPanel()
        panel.title = "选择本地 MLX 4-bit Qwen3-Base 模型目录（含 config.json / vocab.json / merges.txt）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            return url.path
        }
        return nil
    }
}

enum SettingsTab: String, CaseIterable, Identifiable {
    case general = "常规与按键"
    case appearance = "排版与外观"
    case fuzzy = "模糊音"
    case lexicon = "词库与 AI"
    case voice = "语音输入"

    var id: String { rawValue }

    var symbolName: String {
        switch self {
        case .general: return "keyboard"
        case .appearance: return "sparkles.rectangle.stack"
        case .fuzzy: return "waveform"
        case .lexicon: return "cpu"
        case .voice: return "mic"
        }
    }

    var shortCaption: String {
        switch self {
        case .general: return "方案与热键"
        case .appearance: return "主题与材质"
        case .fuzzy: return "声韵母兼容"
        case .lexicon: return "模型与同步"
        case .voice: return "本地听写"
        }
    }
}

struct ChimeSettingsView: View {
    @Environment(\.colorScheme) private var colorScheme
    @State var selectedTab: SettingsTab = .general
    @State var hoveredTab: SettingsTab?
    @State var config: ChimeConfigDTO = ChimeEngineBridge.shared.getConfig() ?? .default
    @State var status: ChimeStatusDTO? = ChimeEngineBridge.shared.getStatus()
    @State var confirmClearHabits = false
    @State var confirmResetEvolution = false
    @State var confirmCleanVoiceOnDisable = false
    @State var confirmRemoveVoiceModel = false
    @State var selectedVoiceTier: VoiceModelTier = VoiceModelManager.shared.installedTier
    @State var syncStatusMessage: String?
    @State var importStatusMessage: String?
    @State var importStatusIsError = false
    @State var memoryReleaseNotice: String?
    @State var evolutionStatus: ChimeEvolutionStatusDTO = ChimeEngineBridge.shared.fetchEvolutionStatus()
    @State var isRunningEvolution = false
    @State var evolutionMessage: String?
    @State var diagnosticsCopied = false
    @State var newConfusionSlip = ""
    @State var newConfusionCanonical = ""
    @State var micStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .audio)
    @State var showProxySettings = false
    @State var showAdvancedAI = false
    @State var showVoiceDebug = false
    @ObservedObject var updater = ChimeUpdateManager.shared
    @ObservedObject var voiceModels = VoiceModelManager.shared
    @ObservedObject var cloudSync = CloudSyncManager.shared
    @ObservedObject var rewriteManager = RewriteManager.shared

    private var activeFuzzyCount: Int {
        let f = config.fuzzy
        return [
            f.z_zh, f.c_ch, f.s_sh,
            f.an_ang, f.en_eng, f.in_ing, f.ian_iang, f.uan_uang,
            f.n_l, f.f_h, f.r_l
        ].filter { $0 }.count
    }

    var body: some View {
        HStack(spacing: 0) {
            sidebarRail
                .frame(width: SettingsMetrics.sidebarWidth)
                .frame(maxHeight: .infinity)
                .background(SettingsSidebarBackdrop())

            Rectangle()
                .fill(colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.08))
                .frame(width: 0.75)

            ScrollView {
                VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
                    switch selectedTab {
                    case .general:
                        generalAndShortcutsTab
                    case .appearance:
                        typographyAndAppearanceTab
                    case .fuzzy:
                        fuzzyPinyinTab
                    case .lexicon:
                        lexiconAndModelTab
                    case .voice:
                        voiceInputTab
                    }
                }
                .frame(maxWidth: SettingsMetrics.contentMaxWidth, alignment: .leading)
                .padding(.horizontal, SettingsMetrics.pagePaddingH)
                .padding(.top, 28)
                .padding(.bottom, 32)
                .frame(maxWidth: .infinity, alignment: .center)
            }
            .id(selectedTab)
            .background(detailCanvasBackground)
        }
        .ignoresSafeArea(.container, edges: .top)
        .frame(minWidth: 740, idealWidth: 840, minHeight: 580, idealHeight: 680)
        .onAppear {
            status = ChimeEngineBridge.shared.getStatus()
            evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
            micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
            voiceModels.refresh()
            updater.ensureManifestLoadedQuietly()
            showProxySettings = !config.network_proxy.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            showAdvancedAI = config.tier2_enabled || config.record_training_samples
            showVoiceDebug = config.voice.debug_mode
            DispatchQueue.main.async {
                ChimeSettingsWindowController.shared.clearWindowFocusRing()
            }
        }
        .onChange(of: config) { _, newValue in
            ChimeEngineBridge.shared.setConfig(newValue)
            status = ChimeEngineBridge.shared.getStatus()
        }
        .alert("确认清空已学习的个人习惯词频？", isPresented: $confirmClearHabits) {
            Button("清空", role: .destructive) {
                ChimeEngineBridge.shared.clearUserHabits()
                status = ChimeEngineBridge.shared.getStatus()
                evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("这将清除本地 SQLite 中记录的个人选词偏好与退格纠偏记录，静态核心词库与扩展模型包不受影响。")
        }
        .alert("确认重置全部个人夜间进化数据？", isPresented: $confirmResetEvolution) {
            Button("重置", role: .destructive) {
                ChimeEngineBridge.shared.resetPersonalization()
                evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                status = ChimeEngineBridge.shared.getStatus()
                evolutionMessage = "已重置个人声学混淆图谱、重排头与个人 Micro-LoRA。"
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("将清空本地个人混淆映射、每日进化简报与 personal-daily.imepack，不影响基础打字习惯与官方模型。")
        }
    }

    private var detailCanvasBackground: Color {
        if colorScheme == .dark {
            return Color(red: 0.114, green: 0.116, blue: 0.125)
        }
        return Color(red: 0.965, green: 0.967, blue: 0.973)
    }

    // MARK: - Sidebar Navigation Rail

    private var sidebarRail: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Clearance for macOS traffic-light window controls + subtle brand lockup.
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(Color.accentColor)
                        .frame(width: 28, height: 28)
                    Text("中")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.white)
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("Chime")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.primary)
                    Text("v\(updater.currentVersion)")
                        .font(.system(size: 11).monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 16)
            .padding(.top, 46)
            .padding(.bottom, 18)

            VStack(spacing: 4) {
                ForEach(SettingsTab.allCases) { tab in
                    sidebarItem(for: tab)
                }
            }
            .padding(.horizontal, 10)

            Spacer(minLength: 16)

            // Quiet local-engine readiness footer.
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill((status?.neural_loaded ?? false) ? Color.green : Color.secondary.opacity(0.6))
                        .frame(width: 6, height: 6)
                    Text((status?.neural_loaded ?? false) ? "BI-12L Metal 就绪" : "统计双轨模式")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.primary.opacity(0.82))
                        .lineLimit(1)
                }
                Text("100% 本地离线推理")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(colorScheme == .dark ? Color.white.opacity(0.04) : Color.black.opacity(0.035))
            )
            .padding(.horizontal, 12)
            .padding(.bottom, 14)
        }
    }

    private func sidebarItem(for tab: SettingsTab) -> some View {
        let isSelected = selectedTab == tab
        let isHovered = hoveredTab == tab

        return Button {
            withAnimation(.snappy(duration: 0.18)) {
                selectedTab = tab
            }
            ChimeSettingsWindowController.shared.clearWindowFocusRing()
        } label: {
            HStack(spacing: 10) {
                Image(systemName: tab.symbolName)
                    .font(.system(size: 13.5, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                    .frame(width: 20, height: 20, alignment: .center)

                Text(tab.rawValue)
                    .font(.system(size: 13, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? Color.primary : Color.primary.opacity(0.82))
                    .lineLimit(1)

                Spacer(minLength: 4)

                sidebarAccessory(for: tab, isSelected: isSelected)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(
                        isSelected
                            ? Color.accentColor.opacity(colorScheme == .dark ? 0.22 : 0.13)
                            : (isHovered
                                ? (colorScheme == .dark ? Color.white.opacity(0.06) : Color.black.opacity(0.045))
                                : Color.clear)
                    )
            )
            .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering in
            hoveredTab = hovering ? tab : (hoveredTab == tab ? nil : hoveredTab)
        }
    }

    @ViewBuilder
    private func sidebarAccessory(for tab: SettingsTab, isSelected: Bool) -> some View {
        switch tab {
        case .general:
            if updater.availableAppUpdate != nil {
                Circle()
                    .fill(Color.orange)
                    .frame(width: 6, height: 6)
            }
        case .fuzzy:
            if activeFuzzyCount > 0 {
                Text("\(activeFuzzyCount)")
                    .font(.system(size: 10.5, weight: .semibold).monospacedDigit())
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1.5)
                    .background(
                        Capsule()
                            .fill(isSelected ? Color.accentColor.opacity(0.14) : Color.secondary.opacity(0.14))
                    )
            }
        case .voice:
            if config.voice.enabled {
                Circle()
                    .fill(voiceModels.installed ? Color.green : Color.orange)
                    .frame(width: 6, height: 6)
            }
        default:
            EmptyView()
        }
    }

    // MARK: - Tab 1: 常规与按键

    private var generalAndShortcutsTab: some View {
        VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
            SettingsPageHeader(
                title: "常规与按键",
                subtitle: "设置拼音方案、中英文切换习惯、翻页热键与更新选项。"
            )

            // 1. Input Scheme Visual Selector
            SettingsSection("输入方案") {
                VStack(alignment: .leading, spacing: 0) {
                    LazyVGrid(
                        columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 4),
                        spacing: 8
                    ) {
                        schemeCard(id: "full", title: "全拼", subtitle: "简拼与纠错")
                        schemeCard(id: "xiaohe", title: "小鹤双拼", subtitle: "经典双拼")
                        schemeCard(id: "ziranma", title: "自然码", subtitle: "自然码双拼")
                        schemeCard(id: "microsoft", title: "微软双拼", subtitle: "微软方案")
                    }
                    .padding(SettingsMetrics.rowPaddingH)

                    SettingsDivider()

                    SettingsToggleRow(
                        "全拼单字母出字",
                        subtitle: "单按 d / w / h 直出常用字；m / n 优先出「吗 / 你」",
                        isOn: $config.single_letter_shortcuts
                    )
                    .help("仅全拼生效。候选按词库字频与你的选择排序；m / n 会优先出「吗 / 你」等常用字，而不是「呣 / 嗯」。")
                }
            }

            // 2. Chinese / English Switching
            SettingsSection("中英文切换") {
                SettingsRow("切换快捷键", subtitle: "在中文与英文输入模式之间快速切换") {
                    Picker("", selection: $config.english_toggle_key) {
                        Text("左 / 右 Shift（推荐）").tag("both_shift")
                        Text("仅左 Shift").tag("left_shift")
                        Text("仅右 Shift").tag("right_shift")
                        Text("左 / 右 Control").tag("both_control")
                        Text("仅左 Control").tag("left_control")
                        Text("仅右 Control").tag("right_control")
                        Text("Caps Lock 大写锁定键").tag("caps_lock")
                        Text("关闭内部快捷键").tag("none")
                    }
                    .labelsHidden()
                    .frame(width: 192)
                }

                if config.english_toggle_key == "caps_lock" {
                    SettingsCallout(
                        icon: "capslock.fill",
                        text: "单按 Caps Lock 瞬切中英文并自动关闭大写锁定；按 Shift + Caps Lock 开启真正的大写锁定。",
                        tone: .accent
                    )
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.bottom, 12)
                }

                SettingsDivider()

                SettingsRow("拼音输入时按 Shift", subtitle: "有未上屏拼音字母时的按键行为") {
                    Picker("", selection: $config.shift_commit_mode) {
                        Text("上屏字母并切英文").tag("commit_and_toggle")
                        Text("仅上屏字母，保持中文").tag("commit_keep_chinese")
                    }
                    .labelsHidden()
                    .frame(width: 192)
                }

                SettingsDivider()

                SettingsToggleRow(
                    "切回 Chime 时恢复中文",
                    subtitle: "从其他输入法切回时自动回到中文模式",
                    isOn: $config.reset_to_chinese_on_activate
                )

                SettingsDivider()

                SettingsToggleRow(
                    "大写开头直输英文",
                    subtitle: "中文模式下直接输入 Hello、MacBook 等英文词",
                    isOn: $config.uppercase_triggers_english
                )

                SettingsDivider()

                SettingsToggleRow(
                    "英文拼写自动纠错",
                    subtitle: "支持中文混输与英文模式，按退格键 ⌫ 一键撤回",
                    isOn: $config.english_auto_correct
                )

                SettingsDivider()

                SettingsToggleRow(
                    "光标旁状态浮窗",
                    subtitle: "切换中英文或标点时在光标旁轻提示「中 / 英」",
                    isOn: $config.show_status_toast
                )

                SettingsDivider()

                SettingsToggleRow(
                    "菜单栏英文状态图标",
                    subtitle: "英文模式下在顶部菜单栏显示独立标识",
                    isOn: $config.show_menu_bar_en_badge
                )

                if config.show_menu_bar_en_badge {
                    VStack(alignment: .leading, spacing: 10) {
                        LazyVGrid(
                            columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 4),
                            spacing: 8
                        ) {
                            menuBarIconCard(id: "boxed_ying", glyph: "英", boxed: true, label: "方框「英」")
                            menuBarIconCard(id: "en_text", glyph: "En", boxed: false, label: "经典 En")
                            menuBarIconCard(id: "boxed_a", glyph: "A", boxed: true, label: "方框「A」")
                            menuBarIconCard(
                                id: "custom",
                                glyph: customIconPreviewGlyph,
                                boxed: true,
                                label: "自定义字符"
                            )
                        }

                        if config.menu_bar_en_icon == "custom" {
                            HStack(spacing: 10) {
                                Text("自定义文字")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(.secondary)
                                TextField("1–2 个字符，如 英 / A / En", text: $config.menu_bar_en_custom_text)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(maxWidth: 200)
                                Spacer()
                            }
                        }
                    }
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.bottom, 14)
                }
            }

            // 3. Paging & Quick Select Hotkeys (with tactile KeycapBadges)
            SettingsSection("翻页与快速选词") {
                LazyVGrid(
                    columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
                    spacing: 10
                ) {
                    hotkeyTile(keys: ["-", "="], title: "减号 / 等号翻页", isOn: $config.minus_equal_paging)
                    hotkeyTile(keys: ["[", "]"], title: "方括号翻页", isOn: $config.bracket_paging)
                    hotkeyTile(keys: [",", "."], title: "逗号 / 句号翻页（多页）", isOn: $config.comma_period_paging)
                    hotkeyTile(keys: [";", "'"], title: "分号 / 单引号选 2、3 词", isOn: $config.semicolon_apostrophe_select)
                }
                .padding(SettingsMetrics.rowPaddingH)
            }

            // 4. Version, Updates & Diagnostics
            SettingsSection("版本与更新", headerTrailing: {
                SettingsStatusPill("零遥测 · Apple 公证", tone: .positive)
            }) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Chime v\(updater.currentVersion)")
                            .font(.system(size: 13.5, weight: .semibold).monospacedDigit())
                        Text(updater.statusMessage.isEmpty ? "SHA-256 校验与签名验证" : updater.statusMessage)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                    Spacer(minLength: 8)
                    if updater.isChecking || updater.isUpdatingApp {
                        ProgressView()
                            .controlSize(.small)
                    }
                    if let upd = updater.availableAppUpdate {
                        Button("升级至 v\(upd.version)") {
                            updater.installAvailableAppUpdate()
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .disabled(updater.isUpdatingApp)
                    } else {
                        Button("检查更新") {
                            updater.checkForUpdatesInteractive(openSettingsWindow: false)
                        }
                        .controlSize(.small)
                        .disabled(updater.isChecking || updater.isUpdatingApp)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                if let frac = updater.downloadFraction, updater.isUpdatingApp {
                    ProgressView(value: frac)
                        .progressViewStyle(.linear)
                        .padding(.horizontal, SettingsMetrics.rowPaddingH)
                        .padding(.bottom, 10)
                }

                SettingsDivider()

                SettingsToggleRow(
                    "自动检查更新",
                    subtitle: "每 24 小时仅只读拉取静态版本号，零设备指纹与按键上传",
                    isOn: $config.auto_check_updates
                )

                SettingsDivider()

                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("诊断与问题反馈")
                            .font(.system(size: 13, weight: .medium))
                        Text(diagnosticsCopied ? "已复制脱敏诊断信息（不含任何输入内容）" : "遇到兼容或识别问题时可一键导出环境摘要")
                            .font(.system(size: 11.5))
                            .foregroundStyle(diagnosticsCopied ? .green : .secondary)
                    }
                    Spacer(minLength: 8)
                    Button("复制诊断信息") {
                        _ = ChimeDiagnostics.shared.copyDiagnosticsToPasteboard()
                        diagnosticsCopied = true
                    }
                    .controlSize(.small)
                    Button("GitHub 反馈") {
                        ChimeDiagnostics.shared.openFeedbackPage()
                    }
                    .controlSize(.small)
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)
            }

            // 5. Progressive Disclosure: Network Proxy
            SettingsAdvancedDisclosure(
                "网络代理（可选）",
                subtitle: "留空默认跟随系统代理，用于版本检查与模型卡带下载",
                badge: config.network_proxy.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : "已配置",
                isExpanded: $showProxySettings
            ) {
                VStack(alignment: .leading, spacing: 8) {
                    TextField(
                        "代理地址",
                        text: $config.network_proxy,
                        prompt: Text("如 http://127.0.0.1:7890 或 socks5://127.0.0.1:1080")
                    )
                    .textFieldStyle(.roundedBorder)

                    if !config.network_proxy.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        && ChimeNetworkProxy.proxyDictionary(from: config.network_proxy) == nil
                    {
                        SettingsCallout(
                            icon: "exclamationmark.triangle.fill",
                            text: "代理格式无效：请填写 http://host:port 或 socks5://host:port。",
                            tone: .warning
                        )
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)
            }
        }
    }

    private var customIconPreviewGlyph: String {
        let trimmed = config.menu_bar_en_custom_text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "英" : String(trimmed.prefix(2))
    }

    private func schemeCard(id: String, title: String, subtitle: String) -> some View {
        let selected = config.scheme == id
        return SettingsOptionCard(isSelected: selected) {
            config.scheme = id
        } content: {
            VStack(alignment: .leading, spacing: 3) {
                HStack {
                    Text(title)
                        .font(.system(size: 13, weight: selected ? .semibold : .medium))
                        .foregroundStyle(.primary)
                    Spacer(minLength: 0)
                    if selected {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 12))
                            .foregroundStyle(Color.accentColor)
                    }
                }
                Text(subtitle)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
        }
    }

    private func menuBarIconCard(id: String, glyph: String, boxed: Bool, label: String) -> some View {
        let selected = config.menu_bar_en_icon == id
        return SettingsOptionCard(isSelected: selected) {
            config.menu_bar_en_icon = id
        } content: {
            VStack(spacing: 6) {
                // Miniature realistic macOS menu-bar icon preview
                Group {
                    if boxed {
                        Text(glyph)
                            .font(.system(size: glyph.count > 1 ? 9.5 : 11, weight: .semibold))
                            .foregroundStyle(.primary)
                            .frame(minWidth: 22, minHeight: 18)
                            .padding(.horizontal, 3)
                            .overlay(
                                RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                                    .strokeBorder(Color.primary.opacity(0.75), lineWidth: 1.2)
                            )
                    } else {
                        Text(glyph)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.primary)
                            .frame(height: 18)
                    }
                }
                Text(label)
                    .font(.system(size: 10.5, weight: selected ? .semibold : .regular))
                    .foregroundStyle(selected ? .primary : .secondary)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 9)
            .padding(.horizontal, 6)
        }
    }

    private func hotkeyTile(keys: [String], title: String, isOn: Binding<Bool>) -> some View {
        HStack(spacing: 10) {
            HStack(spacing: 3) {
                ForEach(keys, id: \.self) { key in
                    SettingsKeycap(key)
                }
            }
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(.primary)
                .lineLimit(1)
            Spacer(minLength: 4)
            Toggle("", isOn: isOn)
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.mini)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: SettingsMetrics.subCardRadius, style: .continuous)
                .fill(colorScheme == .dark ? Color.white.opacity(0.03) : Color.black.opacity(0.02))
        )
        .overlay(
            RoundedRectangle(cornerRadius: SettingsMetrics.subCardRadius, style: .continuous)
                .strokeBorder(colorScheme == .dark ? Color.white.opacity(0.07) : Color.black.opacity(0.06), lineWidth: 0.5)
        )
    }

    // MARK: - Tab 2: 排版与外观

    private var typographyAndAppearanceTab: some View {
        VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
            SettingsPageHeader(
                title: "排版与外观",
                subtitle: "定制候选栏视觉风格、材质形态，以及智能标点与联想规则。"
            )

            // 1. Hero Interactive Preview Stage
            InteractiveCandidatePreviewStage(config: config)

            // 2. Theme Palette & Material / Geometry
            SettingsSection("配色主题与材质") {
                VStack(alignment: .leading, spacing: 0) {
                    LazyVGrid(
                        columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 3),
                        spacing: 8
                    ) {
                        ForEach(CandidateThemePalette.allCases, id: \.rawValue) { palette in
                            themeSwatchCard(palette)
                        }
                    }
                    .padding(SettingsMetrics.rowPaddingH)

                    SettingsDivider()

                    CandidateAppearanceControls(config: $config)
                        .padding(.horizontal, SettingsMetrics.rowPaddingH)
                        .padding(.vertical, SettingsMetrics.rowPaddingV)
                }
            }

            // 3. Layout & Typography Size
            SettingsSection("排布与字号") {
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 10) {
                        layoutSchematicCard(
                            id: "horizontal",
                            title: "横排单行",
                            subtitle: "按 ↓ 或翻页展开 5×5 面板",
                            vertical: false
                        )
                        layoutSchematicCard(
                            id: "vertical",
                            title: "竖排列表",
                            subtitle: "逐行展示，适合长词与双语",
                            vertical: true
                        )
                    }
                    .padding(SettingsMetrics.rowPaddingH)

                    SettingsDivider()

                    SettingsRow("每页候选词数量", subtitle: "控制候选栏单页显示的词条个数") {
                        HStack(spacing: 8) {
                            Text("\(config.page_size) 个")
                                .font(.system(size: 12.5, weight: .medium).monospacedDigit())
                                .foregroundStyle(.primary)
                                .frame(minWidth: 34, alignment: .trailing)
                            Stepper("", value: $config.page_size, in: 3...9)
                                .labelsHidden()
                        }
                    }

                    SettingsDivider()

                    SettingsRow("候选词字号", subtitle: "支持 13–48 pt 连续调节与精细微调") {
                        HStack(spacing: 10) {
                            Slider(
                                value: Binding(
                                    get: { Double(config.candidate_font_size) },
                                    set: { config.candidate_font_size = Int($0.rounded()) }
                                ),
                                in: 13...48,
                                step: 1
                            )
                            .controlSize(.small)
                            .frame(width: 148)

                            Text("\(config.candidate_font_size) pt")
                                .font(.system(size: 12.5, weight: .medium).monospacedDigit())
                                .foregroundStyle(.primary)
                                .frame(minWidth: 38, alignment: .trailing)

                            Stepper("", value: $config.candidate_font_size, in: 13...48)
                                .labelsHidden()
                        }
                    }
                }
            }

            // 4. Smart Typography & Punctuation
            SettingsSection("智能排版与标点") {
                SettingsToggleRow(
                    "中英文与数字自动空格",
                    subtitle: "自动在混排边界插入半角空格，如「我有 100 个」「使用 Rust 开发」",
                    isOn: $config.pangu_spacing
                )
                SettingsDivider()
                SettingsToggleRow(
                    "中文全角标点",
                    subtitle: "自动豁免 3.14 小数点与 12:30 冒号，按 Ctrl+. 快速切换",
                    isOn: $config.chinese_punctuation
                )
                SettingsDivider()
                SettingsToggleRow(
                    "日期与时间快捷展开",
                    subtitle: "输入 rq / sj / xq 在候选栏直出当前时间，绝不抢占首选",
                    isOn: $config.date_time_shortcuts
                )
                SettingsDivider()
                SettingsToggleRow(
                    "异形词自动规范",
                    subtitle: "如 部份 → 部分、想像 → 想象，键盘与语音输入均生效",
                    isOn: $config.normalize_variants
                )
            }

            // 5. Emoji & Kaomoji Suggestions
            SettingsSection("表情与颜文字联想", headerTrailing: {
                SettingsInlineTag("100% 离线 · 不抢首选", tint: .secondary)
            }) {
                SettingsToggleRow(
                    "联想 Emoji 表情",
                    subtitle: "如 笑哭 → 😂、赞 → 👍，输入 biaoqing 浏览常用表情",
                    isOn: $config.emoji_suggestions
                )
                SettingsDivider()
                SettingsToggleRow(
                    "联想颜文字",
                    subtitle: "如 开心 → ヽ(✿ﾟ▽ﾟ)ノ，输入 yanwenzi 浏览全部",
                    isOn: $config.kaomoji_suggestions
                )
                SettingsDivider()
                SettingsToggleRow(
                    "在终端与 IDE 中静默联想",
                    subtitle: "编码时保持纯粹；手动输入 biaoqing / yanwenzi 仍可呼出",
                    isOn: $config.suppress_emoji_in_ide
                )
                .disabled(!config.emoji_suggestions && !config.kaomoji_suggestions)
                .opacity((!config.emoji_suggestions && !config.kaomoji_suggestions) ? 0.5 : 1.0)
            }
        }
    }

    private func themeSwatchCard(_ palette: CandidateThemePalette) -> some View {
        let selected = config.candidate_theme == palette.rawValue
        return SettingsOptionCard(
            isSelected: selected,
            accentColor: Color(nsColor: palette.accentColor)
        ) {
            if palette == .appleNative {
                CandidateAppearance.applyAppleNativePreset(
                    to: &config,
                    glassSupported: CandidateMaterialKind.glass.isGlassSupported
                )
            } else {
                config.candidate_theme = palette.rawValue
            }
        } content: {
            HStack(spacing: 9) {
                ZStack {
                    Circle()
                        .fill(
                            (palette == .system || palette == .appleNative)
                                ? Color(nsColor: .windowBackgroundColor)
                                : Color(nsColor: palette.panelTint)
                        )
                        .frame(width: 24, height: 24)
                        .overlay(
                            Circle()
                                .strokeBorder(Color(nsColor: palette.borderColor), lineWidth: 1)
                        )
                    Circle()
                        .fill(Color(nsColor: palette.accentColor))
                        .frame(width: 10, height: 10)
                }

                VStack(alignment: .leading, spacing: 1.5) {
                    Text(palette.displayName)
                        .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                    Text(palette.subtitle)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
        }
    }

    private func layoutSchematicCard(id: String, title: String, subtitle: String, vertical: Bool) -> some View {
        let selected = config.candidate_layout == id
        return SettingsOptionCard(isSelected: selected) {
            config.candidate_layout = id
        } content: {
            HStack(spacing: 12) {
                // Visual mini schematic
                Group {
                    if vertical {
                        VStack(alignment: .leading, spacing: 3) {
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(Color.accentColor.opacity(selected ? 0.9 : 0.65))
                                .frame(width: 34, height: 6)
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(Color.secondary.opacity(0.28))
                                .frame(width: 28, height: 5)
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(Color.secondary.opacity(0.22))
                                .frame(width: 24, height: 5)
                        }
                        .padding(6)
                    } else {
                        HStack(spacing: 3) {
                            Capsule()
                                .fill(Color.accentColor.opacity(selected ? 0.9 : 0.65))
                                .frame(width: 18, height: 9)
                            Capsule()
                                .fill(Color.secondary.opacity(0.28))
                                .frame(width: 14, height: 7)
                            Capsule()
                                .fill(Color.secondary.opacity(0.22))
                                .frame(width: 12, height: 7)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 10)
                    }
                }
                .frame(width: 62, height: 34)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(colorScheme == .dark ? Color.white.opacity(0.05) : Color.black.opacity(0.04))
                )

                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 13, weight: selected ? .semibold : .medium))
                        .foregroundStyle(.primary)
                    Text(subtitle)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
        }
    }

    // MARK: - Tab 3: 模糊音

    private var fuzzyPinyinTab: some View {
        VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
            SettingsPageHeader(
                title: "模糊音",
                subtitle: "零词库膨胀实时代数展开，按个人发音习惯自由开关。"
            ) {
                HStack(spacing: 8) {
                    SettingsStatusPill(
                        "已开启 \(activeFuzzyCount) / 11",
                        tone: activeFuzzyCount > 0 ? .accent : .neutral
                    )
                    Button("常用预设") {
                        config.fuzzy.z_zh = true
                        config.fuzzy.c_ch = true
                        config.fuzzy.s_sh = true
                        config.fuzzy.an_ang = true
                        config.fuzzy.en_eng = true
                        config.fuzzy.in_ing = true
                        config.fuzzy.ian_iang = true
                        config.fuzzy.uan_uang = true
                    }
                    .controlSize(.small)
                    Button("全部关闭") {
                        config.fuzzy.z_zh = false
                        config.fuzzy.c_ch = false
                        config.fuzzy.s_sh = false
                        config.fuzzy.n_l = false
                        config.fuzzy.f_h = false
                        config.fuzzy.r_l = false
                        config.fuzzy.an_ang = false
                        config.fuzzy.en_eng = false
                        config.fuzzy.in_ing = false
                        config.fuzzy.ian_iang = false
                        config.fuzzy.uan_uang = false
                    }
                    .controlSize(.small)
                    .disabled(activeFuzzyCount == 0)
                }
            }

            SettingsSection("常用拼写兼容") {
                SettingsToggleRow(
                    "ue ↔ ve 兼容",
                    subtitle: "略 lue / lve、虐 nue / nve（默认开启）",
                    isOn: $config.fuzzy.ue_ve
                )
            }

            SettingsSection("平翘舌声母") {
                LazyVGrid(
                    columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 3),
                    spacing: 10
                ) {
                    fuzzyPairCard("z ↔ zh", hint: "平翘舌", isOn: $config.fuzzy.z_zh)
                    fuzzyPairCard("c ↔ ch", hint: "平翘舌", isOn: $config.fuzzy.c_ch)
                    fuzzyPairCard("s ↔ sh", hint: "平翘舌", isOn: $config.fuzzy.s_sh)
                }
                .padding(SettingsMetrics.rowPaddingH)
            }

            SettingsSection("前后鼻音韵母") {
                LazyVGrid(
                    columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 3),
                    spacing: 10
                ) {
                    fuzzyPairCard("an ↔ ang", hint: "前后鼻音", isOn: $config.fuzzy.an_ang)
                    fuzzyPairCard("en ↔ eng", hint: "前后鼻音", isOn: $config.fuzzy.en_eng)
                    fuzzyPairCard("in ↔ ing", hint: "前后鼻音", isOn: $config.fuzzy.in_ing)
                    fuzzyPairCard("ian ↔ iang", hint: "介音鼻韵", isOn: $config.fuzzy.ian_iang)
                    fuzzyPairCard("uan ↔ uang", hint: "介音鼻韵", isOn: $config.fuzzy.uan_uang)
                }
                .padding(SettingsMetrics.rowPaddingH)
            }

            SettingsSection("其他易混声母") {
                LazyVGrid(
                    columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 3),
                    spacing: 10
                ) {
                    fuzzyPairCard("n ↔ l", hint: "鼻边音", isOn: $config.fuzzy.n_l)
                    fuzzyPairCard("f ↔ h", hint: "唇齿 / 舌根", isOn: $config.fuzzy.f_h)
                    fuzzyPairCard("r ↔ l", hint: "卷舌 / 边音", isOn: $config.fuzzy.r_l)
                }
                .padding(SettingsMetrics.rowPaddingH)
            }
        }
    }

    private func fuzzyPairCard(_ pair: String, hint: String, isOn: Binding<Bool>) -> some View {
        SettingsOptionCard(isSelected: isOn.wrappedValue) {
            withAnimation(.easeOut(duration: 0.14)) {
                isOn.wrappedValue.toggle()
            }
        } content: {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(pair)
                        .font(.system(size: 13.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.primary)
                    Text(hint)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 4)
                Image(systemName: isOn.wrappedValue ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(isOn.wrappedValue ? Color.accentColor : Color.secondary.opacity(0.4))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
        }
    }
}

/// Material, panel radius and paddings for the floating candidate bar.
private struct CandidateAppearanceControls: View {
    @Binding var config: ChimeConfigDTO

    private var glassSupported: Bool {
        CandidateMaterialKind.glass.isGlassSupported
    }

    private var usesCompactAppleCapsule: Bool {
        CandidateThemePalette.resolve(config.candidate_theme) == .appleNative
            && config.candidate_layout != "vertical"
    }

    /// 面板圆角的可绘上限：圆弧不能超过面板高度的一半，与宿主同一公式。详见 docs/candidate-corner-geometry.md
    private var panelRadiusCap: Double {
        let cellHeight = CandidateAppearance.cellHeight(
            fontSize: CGFloat(config.candidate_font_size),
            compactAppleCapsule: usesCompactAppleCapsule
        )
        return CandidateAppearance.clampedRadius(
            24,
            height: cellHeight + 2 * CGFloat(config.candidate_padding_v)
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("面板材质")
                        .font(.system(size: 13, weight: .medium))
                    Text(
                        glassSupported
                            ? "液态玻璃的折射与透度跟随系统外观设置，同步作用于所有悬浮面板"
                            : "液态玻璃需 macOS 26 及以上版本，当前系统自动使用毛玻璃"
                    )
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                }
                Spacer(minLength: 8)
                Picker("", selection: $config.candidate_material) {
                    Text("毛玻璃").tag("vibrancy")
                    Text("液态玻璃").tag("glass").disabled(!glassSupported)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(width: 164)
            }

            VStack(spacing: 8) {
                sliderRow("面板圆角", value: $config.candidate_panel_radius, range: 0...panelRadiusCap)
                sliderRow("上下边距", value: $config.candidate_padding_v, range: 0...16)
                sliderRow("左右边距", value: $config.candidate_padding_h, range: 0...24)
            }
            .padding(.top, 2)

            Text("候选格与徽章圆角按同心规则由面板圆角减去上下边距自动派生。")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
        }
        // 字号或边距改变会移动上限；把已存值夹回新上限，滑杆才不显示一个画不出的数。
        .onChange(of: config) { _, _ in
            let cap = panelRadiusCap
            if config.candidate_panel_radius > cap {
                config.candidate_panel_radius = cap
            }
        }
    }

    private func sliderRow(
        _ title: String,
        value: Binding<Double>,
        range: ClosedRange<Double>
    ) -> some View {
        HStack(spacing: 10) {
            Text(title)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: 64, alignment: .leading)
            Slider(value: value, in: range, step: 0.5)
                .controlSize(.small)
            Text(String(format: "%.1f", value.wrappedValue))
                .font(.system(size: 12, weight: .medium).monospacedDigit())
                .foregroundStyle(.primary)
                .frame(width: 34, alignment: .trailing)
        }
    }
}
