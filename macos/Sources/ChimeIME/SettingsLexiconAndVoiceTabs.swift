import AppKit
import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

extension ChimeSettingsView {

    // MARK: - Tab 4: 词库与 AI

    var lexiconAndModelTab: some View {
        VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
            SettingsPageHeader(
                title: "词库与 AI",
                subtitle: "管理端侧神经模型、官方扩展卡带、夜间自进化与多端词库同步。"
            )

            // 1. Glanceable 4-Tile KPI Strip
            if let status {
                LazyVGrid(
                    columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 4),
                    spacing: 10
                ) {
                    SettingsMetricTile(
                        title: "词条总数",
                        value: Self.formatMetricCount(Int(status.word_entries)),
                        icon: "book.closed.fill",
                        tint: .accentColor
                    )
                    SettingsMetricTile(
                        title: "拼音索引",
                        value: Self.formatMetricCount(Int(status.pinyin_keys)),
                        icon: "textformat.abc",
                        tint: .indigo
                    )
                    SettingsMetricTile(
                        title: "个人习惯",
                        value: Self.formatMetricCount(Int(status.learned_habits)),
                        icon: "person.fill.checkmark",
                        tint: .green
                    )
                    SettingsMetricTile(
                        title: "扩展卡带",
                        value: "\(status.installed_packs ?? 0) 个",
                        icon: "puzzlepiece.extension.fill",
                        tint: .orange
                    )
                }
            }

            // 2. Neural Engine & Ghost Tab Suggestions
            SettingsSection("端侧神经引擎与灰字联想") {
                if let status {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("端侧神经解码引擎")
                                .font(.system(size: 13, weight: .medium))
                            Text(
                                status.neural_loaded
                                    ? "Qwen3 BI-12L 原生 Metal 3.1 · v\(updater.installedBaseModelVersion ?? "0.17.1") · 激活 \(status.active_loras ?? 0) 个 LoRA"
                                    : "当前运行在轻量统计双轨解码模式"
                            )
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                        }
                        Spacer(minLength: 8)
                        SettingsStatusPill(
                            status.neural_loaded ? "运行中" : "未挂载",
                            tone: status.neural_loaded ? .positive : .neutral
                        )
                    }
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.vertical, SettingsMetrics.rowPaddingV)

                    if let baseUpd = updater.availableBaseModelUpdate {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 10) {
                                Image(systemName: "arrow.down.circle.fill")
                                    .foregroundStyle(.orange)
                                Text("发现新版基础神经模型 v\(baseUpd.effectiveBaseModelVersion)（独立热更新，无需重装应用）")
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(.primary)
                                Spacer(minLength: 8)
                                if updater.isUpdatingBaseModel {
                                    if updater.downloadFraction == nil {
                                        ProgressView().controlSize(.small)
                                    }
                                } else {
                                    Button("热更新") {
                                        updater.installOrUpdateBaseModel {
                                            self.status = ChimeEngineBridge.shared.getStatus()
                                        }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                }
                            }
                            if updater.isUpdatingBaseModel {
                                if let frac = updater.downloadFraction {
                                    ProgressView(value: frac)
                                        .progressViewStyle(.linear)
                                }
                                if !updater.statusMessage.isEmpty {
                                    Text(updater.statusMessage)
                                        .font(.system(size: 11))
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        .background(
                            RoundedRectangle(cornerRadius: SettingsMetrics.subCardRadius, style: .continuous)
                                .fill(Color.orange.opacity(0.09))
                        )
                        .padding(.horizontal, SettingsMetrics.rowPaddingH)
                        .padding(.bottom, 12)
                    }

                    SettingsDivider()
                }

                SettingsToggleRow(
                    "神经灰字 Tab 续写",
                    subtitle: "上屏后异步预测高置信度后续词组，按 Tab 一键上屏，继续打字自动消失",
                    badge: "EAGLE-1L · 1.5 ms",
                    isOn: $config.neural_ghost_tab
                )

                SettingsDivider()

                SettingsToggleRow(
                    "智能标点 Tab 提示",
                    subtitle: "自动预测句末标点（？ / ！ / 。 / ，），零阻塞毫秒响应",
                    badge: "< 0.2 ms",
                    isOn: $config.smart_punct_ghost
                )
            }

            // 3. Official Expansion Cartridges (.imepack)
            SettingsSection("官方扩展卡带", headerTrailing: {
                SettingsInlineTag("SHA-256 校验 · 热挂载免重启", tint: .secondary)
            }) {
                ForEach(Array(OfficialPackCatalogItem.catalog.enumerated()), id: \.element.id) { idx, item in
                    if idx > 0 {
                        SettingsDivider()
                    }
                    officialPackRow(item)
                }

                if !updater.statusMessage.isEmpty {
                    SettingsDivider()
                    Text(updater.statusMessage)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, SettingsMetrics.rowPaddingH)
                        .padding(.vertical, 10)
                }
            }

            // 4. Nightly Self-Evolution & Personal Acoustic Confusions
            SettingsSection("夜间自进化", headerTrailing: {
                SettingsInlineTag("100% 离线微训练", tint: .secondary)
            }) {
                VStack(alignment: .leading, spacing: 12) {
                    Text("仅在插电、系统空闲 ≥ 15 分钟且机身温度正常时自动运行；每次更新须通过 60 题通用金丝雀零退化门控，全程不联网。")
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                        .lineSpacing(2)

                    if let latest = evolutionStatus.reports.first {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                Text("最近进化 · \(latest.day_key)")
                                    .font(.system(size: 12.5, weight: .semibold).monospacedDigit())
                                Spacer()
                                SettingsStatusPill(
                                    latest.promoted ? "已生效 · \(latest.canary_score)" : "已拦截 · \(latest.canary_score)",
                                    tone: latest.promoted ? .positive : .warning
                                )
                            }
                            ForEach(latest.highlights, id: \.self) { line in
                                Text("• \(line)")
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(.secondary)
                            }
                            if let reason = latest.rejection_reason, !reason.isEmpty {
                                Text("拦截原因：\(reason)")
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(.orange)
                            }
                        }
                        .padding(12)
                        .background(
                            RoundedRectangle(cornerRadius: SettingsMetrics.subCardRadius, style: .continuous)
                                .fill(Color.primary.opacity(0.035))
                        )
                    } else {
                        SettingsCallout(
                            icon: "moon.stars.fill",
                            text: "尚未生成每日进化简报，可点击下方按钮立即离线复盘。",
                            tone: .neutral
                        )
                    }

                    HStack(spacing: 8) {
                        Button(isRunningEvolution ? "复盘微训练中…" : "立即复盘进化") {
                            isRunningEvolution = true
                            evolutionMessage = nil
                            Task { @MainActor in
                                let rep = ChimeEngineBridge.shared.runNightlyEvolution(
                                    force: true,
                                    enableLora: true
                                )
                                evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                                status = ChimeEngineBridge.shared.getStatus()
                                isRunningEvolution = false
                                if let rep {
                                    evolutionMessage = rep.promoted
                                        ? "已完成进化（金丝雀 \(rep.canary_score)，新增混淆 \(rep.confusion_added) 条）。"
                                        : (rep.rejection_reason ?? "影子门控未通过，已保留稳定快照。")
                                }
                            }
                        }
                        .controlSize(.small)
                        .disabled(isRunningEvolution)

                        Button("回滚上一版") {
                            let ok = ChimeEngineBridge.shared.rollbackPersonalization()
                            evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                            status = ChimeEngineBridge.shared.getStatus()
                            evolutionMessage = ok ? "已回滚到上一次进化前的稳定快照。" : "当前没有可回滚的历史快照。"
                        }
                        .controlSize(.small)

                        Spacer()

                        Button("重置个人进化…", role: .destructive) {
                            confirmResetEvolution = true
                        }
                        .controlSize(.small)
                    }

                    if let msg = evolutionMessage {
                        Text(msg)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                // Personal Acoustic Confusion Mapping
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("个人声学混淆纠偏")
                            .font(.system(size: 12.5, weight: .semibold))
                        Spacer()
                        if !evolutionStatus.confusions.isEmpty {
                            Text("\(evolutionStatus.confusions.count) 条 · 确认 ≥ 2 次生效")
                                .font(.system(size: 11).monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }

                    HStack(spacing: 8) {
                        TextField("误识别词（如 哭得 / F C）", text: $newConfusionSlip)
                            .textFieldStyle(.roundedBorder)
                        Image(systemName: "arrow.right")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.secondary)
                        TextField("正确专名（如 CUDA / RFC）", text: $newConfusionCanonical)
                            .textFieldStyle(.roundedBorder)
                        Button("添加") {
                            let slip = newConfusionSlip.trimmingCharacters(in: .whitespacesAndNewlines)
                            let canon = newConfusionCanonical.trimmingCharacters(in: .whitespacesAndNewlines)
                            guard !slip.isEmpty, !canon.isEmpty else { return }
                            _ = ChimeEngineBridge.shared.upsertPersonalConfusion(
                                slip: slip,
                                canonical: canon,
                                confirmCount: 2
                            )
                            newConfusionSlip = ""
                            newConfusionCanonical = ""
                            evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                        }
                        .controlSize(.small)
                        .disabled(
                            newConfusionSlip.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                || newConfusionCanonical.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        )
                    }

                    if !evolutionStatus.confusions.isEmpty {
                        VStack(spacing: 6) {
                            ForEach(evolutionStatus.confusions.prefix(12)) { entry in
                                HStack(spacing: 10) {
                                    Toggle("", isOn: Binding(
                                        get: { entry.enabled },
                                        set: { newVal in
                                            _ = ChimeEngineBridge.shared.setPersonalConfusionEnabled(
                                                slip: entry.slip_norm,
                                                enabled: newVal
                                            )
                                            evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                                        }
                                    ))
                                    .labelsHidden()
                                    .toggleStyle(.switch)
                                    .controlSize(.mini)

                                    Text("\(entry.slip_raw) → \(entry.canonical)")
                                        .font(.system(size: 12, design: .monospaced))
                                        .foregroundStyle(entry.enabled ? .primary : .secondary)
                                    Spacer()
                                    Text("×\(entry.confirm_count)")
                                        .font(.system(size: 11).monospacedDigit())
                                        .foregroundStyle(.secondary)
                                    Button {
                                        _ = ChimeEngineBridge.shared.deletePersonalConfusion(slip: entry.slip_norm)
                                        evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                                    } label: {
                                        Image(systemName: "trash")
                                            .font(.system(size: 11))
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.borderless)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(
                                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                                        .fill(Color.primary.opacity(0.03))
                                )
                            }
                        }
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)
            }

            // 5. Local Lexicon Management & Multi-Device Sync
            SettingsSection("词库导入与多端同步") {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        Button("导入词库或 .imepack…") {
                            if let result = ChimeSettingsWindowController.shared.presentImportOpenPanel() {
                                status = ChimeEngineBridge.shared.getStatus()
                                if result.count > 0 {
                                    importStatusIsError = false
                                    importStatusMessage = "已成功导入「\(result.fileName)」（新增 \(result.count) 条词条/组件），立即生效。"
                                } else if result.count == 0 {
                                    importStatusIsError = true
                                    importStatusMessage = "未能从「\(result.fileName)」解析出词条：支持搜狗 .scel/.txt、百度 .bdict、Rime .dict.yaml、.tsv/.txt、.imedict、.chimesync 与 .imepack。"
                                } else {
                                    importStatusIsError = true
                                    importStatusMessage = "导入「\(result.fileName)」失败：请检查文件格式是否有效或是否具有读取权限。"
                                }
                            }
                        }
                        .controlSize(.small)

                        Button("编辑异形词表…") {
                            if ChimeSettingsWindowController.shared.openCustomVariantsTable() != nil {
                                importStatusIsError = false
                                importStatusMessage = "已打开 variants.tsv，编辑保存后点击「热重载引擎」即可生效。"
                            }
                        }
                        .controlSize(.small)

                        Button("热重载引擎") {
                            ChimeEngineBridge.shared.reloadAssets()
                            if let fresh = ChimeEngineBridge.shared.getConfig() {
                                config = fresh
                            }
                            status = ChimeEngineBridge.shared.getStatus()
                        }
                        .controlSize(.small)

                        Spacer()

                        Button("清空个人习惯…", role: .destructive) {
                            confirmClearHabits = true
                        }
                        .controlSize(.small)
                    }

                    if let importMsg = importStatusMessage {
                        Text(importMsg)
                            .font(.system(size: 11.5))
                            .foregroundStyle(importStatusIsError ? .orange : .secondary)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("离线词库同步包 (.chimesync)")
                                .font(.system(size: 13, weight: .medium))
                            Text("支持通过 AirDrop 在 Mac 与 iPhone 之间无损增量合并")
                                .font(.system(size: 11.5))
                                .foregroundStyle(.secondary)
                        }
                        Spacer(minLength: 8)
                        Button("导出…") {
                            presentUserSyncExportPanel()
                        }
                        .controlSize(.small)
                        Button("导入…") {
                            presentUserSyncImportPanel()
                        }
                        .controlSize(.small)
                    }

                    if let syncMsg = syncStatusMessage {
                        Text(syncMsg)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                SettingsToggleRow(
                    "iCloud 私有词库自动同步",
                    subtitle: cloudSync.statusMessage.isEmpty ? "Mac ↔ iPhone 自动加密同步（默认关闭）" : cloudSync.statusMessage,
                    isOn: $cloudSync.isEnabled
                )

                if cloudSync.isEnabled {
                    HStack {
                        Spacer()
                        Button(cloudSync.isSyncing ? "同步中…" : "立即同步") {
                            Task { await cloudSync.syncNow() }
                        }
                        .controlSize(.small)
                        .disabled(cloudSync.isSyncing)
                    }
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.bottom, 12)
                }
            }

            // 6. Progressive Disclosure: Advanced Two-Tier Reranker & Training Logs
            SettingsAdvancedDisclosure(
                "高级引擎选项",
                subtitle: "Two-Tier 本地高精度重排器与个人 LoRA 训练样本采集",
                badge: config.tier2_enabled ? "Two-Tier 已开启" : nil,
                isExpanded: $showAdvancedAI
            ) {
                SettingsToggleRow(
                    "启用 Two-Tier 本地两阶段重排",
                    subtitle: "仅在低置信度长句时触发精排，空闲 5 分钟自动卸载释放内存",
                    isOn: $config.tier2_enabled
                )

                SettingsDivider()

                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("本地重排模型目录")
                                .font(.system(size: 12.5, weight: .medium))
                            Text(
                                config.tier2_model_dir.isEmpty
                                    ? ((status?.tier2_model_dir?.isEmpty == false)
                                        ? (status?.tier2_model_dir ?? "")
                                        : "默认：~/Library/Application Support/Chime/models/tier2")
                                    : config.tier2_model_dir
                            )
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        }
                        Spacer(minLength: 8)
                        SettingsStatusPill(
                            (status?.tier2_loaded ?? false)
                                ? "已挂载"
                                : (config.tier2_enabled ? "等待目录" : "未启用"),
                            tone: (status?.tier2_loaded ?? false) ? .positive : .neutral
                        )
                    }

                    HStack(spacing: 8) {
                        Button("选择本地模型目录…") {
                            if let chosen = ChimeSettingsWindowController.shared.presentTier2ModelFolderPanel() {
                                config.tier2_model_dir = chosen
                                config.tier2_enabled = true
                            }
                        }
                        .controlSize(.small)
                        if !config.tier2_model_dir.isEmpty {
                            Button("恢复默认目录") {
                                config.tier2_model_dir = ""
                            }
                            .controlSize(.small)
                        }
                        Spacer()
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                SettingsRow("置信度触发阈值 (margin)") {
                    Picker("", selection: $config.tier2_margin_threshold) {
                        Text("保守 (1.5)").tag(1.5)
                        Text("精准 (2.2 · 推荐)").tag(2.2)
                        Text("平衡 (3.0)").tag(3.0)
                        Text("积极 (4.5)").tag(4.5)
                    }
                    .labelsHidden()
                    .frame(width: 170)
                }

                SettingsDivider()

                SettingsRow("语义融合权重 (alpha)") {
                    Picker("", selection: $config.tier2_alpha) {
                        Text("温和 (0.35)").tag(0.35)
                        Text("黄金配比 (0.45 · 推荐)").tag(0.45)
                        Text("均衡 (0.65)").tag(0.65)
                        Text("偏重 Tier-2 (0.85)").tag(0.85)
                    }
                    .labelsHidden()
                    .frame(width: 170)
                }

                Text("推荐使用 14B 蒸馏 BI-16L 4-bit（~481 MB，p50 零额外开销），亦兼容 Qwen3-1.7B / 4B-Base 4-bit。")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.bottom, 12)

                SettingsDivider()

                SettingsToggleRow(
                    "记录本地打字训练样本",
                    subtitle: "仅存于本机 SQLite，供导出 Colab 微调个人 LoRA",
                    isOn: $config.record_training_samples
                )
            }
        }
    }

    private func officialPackRow(_ item: OfficialPackCatalogItem) -> some View {
        let installed = status?.pack_details?.first(where: { $0.id == item.id })
        let remoteVer = updater.latestManifest?.effectivePacksVersion
        let hasPackUpdate: Bool = if let inst = installed, let rVer = remoteVer {
            ChimeUpdateManager.isVersionNewer(rVer, than: inst.version)
        } else {
            false
        }

        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 8) {
                Text(item.title)
                    .font(.system(size: 13, weight: .semibold))
                SettingsInlineTag(item.routingBadge)
                Spacer(minLength: 8)

                if updater.activePackDownloadId == item.id {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text("下载中…")
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                } else if let inst = installed {
                    if hasPackUpdate, let rVer = remoteVer {
                        Button("更新至 v\(rVer)") {
                            updater.installOrUpdateOfficialPack(packId: item.id) {
                                status = ChimeEngineBridge.shared.getStatus()
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                    } else {
                        SettingsStatusPill("已挂载 v\(inst.version)", tone: .positive)
                    }
                    Button("卸载") {
                        _ = ChimeEngineBridge.shared.removePack(id: item.id)
                        status = ChimeEngineBridge.shared.getStatus()
                    }
                    .controlSize(.small)
                } else {
                    Button("安装 (\(item.approxSize))") {
                        updater.installOrUpdateOfficialPack(packId: item.id) {
                            status = ChimeEngineBridge.shared.getStatus()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
            }

            Text(item.summary)
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)
                .lineSpacing(1.5)
        }
        .padding(.horizontal, SettingsMetrics.rowPaddingH)
        .padding(.vertical, SettingsMetrics.rowPaddingV)
    }

    private static func formatMetricCount(_ count: Int) -> String {
        if count >= 10_000 {
            let wan = Double(count) / 10_000.0
            return String(format: "%.1f 万", wan)
        }
        return "\(count)"
    }

    // MARK: - Tab 5: 语音输入

    private var voiceEnabledBinding: Binding<Bool> {
        Binding(
            get: { config.voice.enabled },
            set: { newValue in
                config.voice.enabled = newValue
                voiceModels.refresh()
                if newValue {
                    micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
                } else {
                    ChimeVoiceController.shared.shutdownWorker()
                    if voiceModels.diskUsageBytes > 0 {
                        confirmCleanVoiceOnDisable = true
                    }
                }
            }
        )
    }

    private var micStatusText: String {
        switch micStatus {
        case .authorized: "已允许 Chime 使用麦克风"
        case .notDetermined: "尚未授权（首次按住语音热键时系统将弹出询问）"
        case .denied, .restricted: "已被拒绝，请在系统隐私设置中允许 Chime 访问麦克风"
        @unknown default: "权限状态未知"
        }
    }

    private var micStatusTone: SettingsStatusTone {
        switch micStatus {
        case .authorized: return .positive
        case .notDetermined: return .neutral
        case .denied, .restricted: return .warning
        @unknown default: return .neutral
        }
    }

    var voiceInputTab: some View {
        VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
            SettingsPageHeader(
                title: "语音输入",
                subtitle: "100% 本地 MLX 离线语音转写与选区改写，音频零上传、零落盘。"
            ) {
                SettingsStatusPill(
                    !config.voice.enabled
                        ? "未开启"
                        : (voiceModels.installed ? "离线模型就绪" : "待下载模型"),
                    tone: !config.voice.enabled ? .neutral : (voiceModels.installed ? .positive : .warning)
                )
            }

            // 1. Master Toggle & Quick Download Prompt
            SettingsSection {
                SettingsToggleRow(
                    "启用离线语音输入",
                    subtitle: "原生中英混说、自动标点与数字 ITN，完全在 Apple Silicon 本地运行",
                    badge: "MLX 离线",
                    isOn: voiceEnabledBinding
                )

                if config.voice.enabled && !voiceModels.installed && voiceModels.progressMessage == nil {
                    SettingsDivider()
                    VStack(alignment: .leading, spacing: 10) {
                        SettingsCallout(
                            icon: "arrow.down.circle.fill",
                            text: "尚未下载离线语音模型：安装 \(VoiceModelPack.defaultDisplayName)（\(VoiceModelPack.approxDownloadSizeText)）后即可立即使用。",
                            tone: .warning
                        )
                        HStack(spacing: 8) {
                            Button("立即下载模型（\(VoiceModelPack.approxDownloadSizeText)）") {
                                voiceModels.downloadOfficialPack()
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            Button("从本地目录导入…") {
                                presentVoiceModelImportPanel()
                            }
                            .controlSize(.small)
                            Spacer()
                        }
                    }
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.vertical, SettingsMetrics.rowPaddingV)
                }
            }

            // 2. Hotkey, Trigger Mode & Output Style
            SettingsSection("触发与输出风格") {
                SettingsRow("语音快捷键", subtitle: "按下开始语音输入，密码框自动熔断保护") {
                    Picker("", selection: $config.voice.hotkey) {
                        Text("右 Option ⌥（推荐）").tag("right_option")
                        Text("左 Option ⌥").tag("left_option")
                        Text("任意 Option ⌥").tag("any_option")
                        Text("右 Command ⌘").tag("right_command")
                        Text("右 Control ⌃").tag("right_control")
                        Text("Fn / 🌐").tag("fn")
                    }
                    .labelsHidden()
                    .frame(width: 176)
                }

                if config.voice.hotkey == "fn" {
                    SettingsCallout(
                        icon: "globe",
                        text: "使用 Fn 前，请在「系统设置 › 键盘」中把「按下 🌐 键时」设为「不执行任何操作」，避免与系统听写冲突。",
                        tone: .warning
                    )
                    .padding(.horizontal, SettingsMetrics.rowPaddingH)
                    .padding(.bottom, 12)
                }

                SettingsDivider()

                // Trigger Mode 3 Visual Cards
                VStack(alignment: .leading, spacing: 8) {
                    Text("触发方式")
                        .font(.system(size: 13, weight: .medium))
                    HStack(spacing: 8) {
                        voiceChoiceCard(
                            selected: config.voice.trigger_mode == "hold",
                            title: "按住说话",
                            subtitle: "按住录音，松手即上屏"
                        ) { config.voice.trigger_mode = "hold" }
                        voiceChoiceCard(
                            selected: config.voice.trigger_mode == "hybrid",
                            title: "混合双模",
                            subtitle: "轻按免提，长按松手"
                        ) { config.voice.trigger_mode = "hybrid" }
                        voiceChoiceCard(
                            selected: config.voice.trigger_mode == "toggle",
                            title: "单击切换",
                            subtitle: "轻按开始，再按结束"
                        ) { config.voice.trigger_mode = "toggle" }
                    }

                    Text(voiceTriggerSummary)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineSpacing(1.5)
                        .padding(.top, 2)
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                // Output Style 3 Visual Cards
                VStack(alignment: .leading, spacing: 8) {
                    Text("输出风格")
                        .font(.system(size: 13, weight: .medium))
                    HStack(spacing: 8) {
                        voiceChoiceCard(
                            selected: config.voice.output_style == "raw",
                            title: "原始转写",
                            subtitle: "保留完整口语与语气词"
                        ) { config.voice.output_style = "raw" }
                        voiceChoiceCard(
                            selected: config.voice.output_style == "light_clean",
                            title: "轻度清洗",
                            subtitle: "推荐 · 去语气词与数字 ITN"
                        ) { config.voice.output_style = "light_clean" }
                        voiceChoiceCard(
                            selected: config.voice.output_style == "written_polish",
                            title: "书面润色",
                            subtitle: "更精简 + 语义去口头禅"
                        ) { config.voice.output_style = "written_polish" }
                    }

                    if config.voice.output_style != "raw" {
                        VStack(alignment: .leading, spacing: 4) {
                            TextField(
                                "自定义过滤口头禅",
                                text: $config.voice.custom_fillers,
                                prompt: Text("可选，逗号分隔，如：那个, 就是说, 然后呢")
                            )
                            .textFieldStyle(.roundedBorder)
                            Text("仅在非引号内生效，不会误删直接引用的词句。")
                                .font(.system(size: 11))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.top, 4)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                SettingsToggleRow(
                    "边说边流式出字",
                    subtitle: "录音时在悬浮窗实时预览，松键输出完整标点稿",
                    isOn: $config.voice.live_preview
                )

                SettingsDivider()

                SettingsToggleRow(
                    "个人词库与语境偏置",
                    subtitle: "注入本地常用实体与近期上下文，提升专名识别准确度",
                    isOn: $config.voice.context_biasing
                )

                SettingsDivider()

                SettingsToggleRow(
                    "无焦点时自动复制剪贴板",
                    subtitle: "适合远程桌面、串流或无标准输入框的画布应用",
                    isOn: $config.voice.allow_clipboard_fallback
                )
            }

            // 3. Offline Voice Model Management
            SettingsSection("离线语音模型", headerTrailing: {
                SettingsInlineTag("独立版本化 · 按需下载", tint: .secondary)
            }) {
                VStack(alignment: .leading, spacing: 12) {
                    // Two Visual Tier Cards
                    HStack(spacing: 10) {
                        voiceTierCard(
                            tier: .standard,
                            headline: "标准轻量 0.6B",
                            badge: "约 470 MB",
                            detail: "Qwen3-ASR 0.6B · 轻量极速 · ASCEND 8.29%"
                        )
                        voiceTierCard(
                            tier: .pro,
                            headline: "Voice Pro 1.7B",
                            badge: "约 1.16 GB",
                            detail: "FLEURS 3.76% · 中英混说 6.05%"
                        )
                    }
                    .disabled(voiceModels.progressMessage != nil)
                    .opacity(voiceModels.progressMessage != nil ? 0.65 : 1.0)

                    if let progress = voiceModels.progressMessage {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 8) {
                                if voiceModels.downloadFraction == nil {
                                    ProgressView().controlSize(.small)
                                }
                                Text(progress)
                                    .font(.system(size: 11.5))
                                Spacer()
                                Button("取消下载") {
                                    voiceModels.cancelDownload()
                                }
                                .controlSize(.small)
                            }
                            if let frac = voiceModels.downloadFraction {
                                ProgressView(value: frac)
                                    .progressViewStyle(.linear)
                            }
                        }
                    } else {
                        voiceModelActionRow
                    }

                    if let err = voiceModels.errorMessage {
                        SettingsCallout(icon: "exclamationmark.triangle.fill", text: err, tone: .error)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                if voiceModels.installed && voiceModels.progressMessage == nil {
                    SettingsDivider()
                    voiceEditTaggerRow
                    SettingsDivider()
                    voicePersonalAdapterRow
                }
            }

            // 4. Offline Selection Voice Rewrite (dedicated top-level card)
            SettingsSection("离线选区语音改写", headerTrailing: {
                SettingsInlineTag("Qwen3-Instruct MLX", tint: .secondary)
            }) {
                VStack(alignment: .leading, spacing: 10) {
                    if let pack = rewriteManager.installedPack() {
                        HStack(spacing: 10) {
                            Image(systemName: "sparkles")
                                .foregroundStyle(Color.accentColor)
                            Text("已安装：\(pack.displayName)")
                                .font(.system(size: 13, weight: .medium))
                            Spacer()
                            Button("卸载模型", role: .destructive) {
                                try? rewriteManager.deleteInstalledPack(pack.id)
                            }
                            .controlSize(.small)
                        }
                    } else {
                        HStack(spacing: 10) {
                            Text("导入本地 Qwen3-1.7B / 4B MLX 4-bit 目录即可启用 100% 离线选区改写。")
                                .font(.system(size: 11.5))
                                .foregroundStyle(.secondary)
                            Spacer(minLength: 8)
                            Button("导入模型目录…") {
                                presentRewriteModelImportPanel()
                            }
                            .controlSize(.small)
                        }
                    }

                    if rewriteManager.installedPack() != nil {
                        HStack {
                            Button("替换本地改写模型目录…") {
                                presentRewriteModelImportPanel()
                            }
                            .controlSize(.small)
                            Spacer()
                        }
                    }

                    // Visual keycap workflow guide
                    HStack(spacing: 12) {
                        rewriteShortcutHint(key: "Enter", label: "原子替换")
                        rewriteShortcutHint(key: "Tab", label: "语音追问")
                        rewriteShortcutHint(key: "R", label: "原话直出")
                        rewriteShortcutHint(key: "Esc", label: "取消")
                        Spacer()
                    }
                    .padding(.top, 2)
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)
            }

            // 5. Permissions & Memory Management
            SettingsSection("麦克风权限与内存管理") {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("麦克风访问权限")
                            .font(.system(size: 13, weight: .medium))
                        Text(micStatusText)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 8)
                    SettingsStatusPill(
                        micStatus == .authorized ? "已授权" : (micStatus == .notDetermined ? "未请求" : "未允许"),
                        tone: micStatusTone
                    )
                    if micStatus == .notDetermined {
                        Button("请求权限") {
                            Task {
                                _ = await AVCaptureDevice.requestAccess(for: .audio)
                                micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
                            }
                        }
                        .controlSize(.small)
                    } else if micStatus != .authorized {
                        Button("打开系统设置") {
                            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                        .controlSize(.small)
                    }
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)

                SettingsDivider()

                SettingsRow(
                    "单次最长录音时长",
                    subtitle: "约 \(max(1, config.voice.max_record_secs / 60)) 分钟，长录音自动分段实时上屏"
                ) {
                    HStack(spacing: 8) {
                        Text("\(config.voice.max_record_secs) 秒")
                            .font(.system(size: 12.5, weight: .medium).monospacedDigit())
                            .frame(minWidth: 48, alignment: .trailing)
                        Stepper("", value: $config.voice.max_record_secs, in: 10...1800, step: 30)
                            .labelsHidden()
                    }
                }

                SettingsDivider()

                SettingsToggleRow(
                    "空闲时自动释放模型内存",
                    subtitle: "关闭后模型常驻统一内存，随时按下零冷启动延迟",
                    isOn: $config.voice.auto_unload_idle
                )

                if config.voice.auto_unload_idle {
                    SettingsDivider()
                    SettingsRow("空闲多久后释放") {
                        Picker("", selection: $config.voice.idle_unload_minutes) {
                            Text("2 分钟").tag(UInt64(2))
                            Text("5 分钟（推荐）").tag(UInt64(5))
                            Text("10 分钟").tag(UInt64(10))
                            Text("15 分钟").tag(UInt64(15))
                            Text("30 分钟").tag(UInt64(30))
                            Text("60 分钟").tag(UInt64(60))
                        }
                        .labelsHidden()
                        .frame(width: 140)
                    }
                }

                SettingsDivider()

                HStack(spacing: 10) {
                    Text(memoryReleaseNotice ?? "可随时手动释放已加载的语音与改写模型内存。")
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("立即释放内存") {
                        ChimeVoiceController.shared.releaseLoadedModelsNow()
                        memoryReleaseNotice = "已释放语音与改写模型内存，下次使用时自动重新加载。"
                    }
                    .controlSize(.small)
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)
            }

            // 6. Progressive Disclosure: Voice Debug Mode
            SettingsAdvancedDisclosure(
                "调试与飞行记录",
                subtitle: "本地留存最近 200 条 WAV 与转写全链路日志，用于打分与微调",
                badge: config.voice.debug_mode ? "已开启" : nil,
                isExpanded: $showVoiceDebug
            ) {
                SettingsToggleRow(
                    "Debug 飞行记录模式",
                    subtitle: "仅存于本机诊断目录，日常使用建议保持关闭",
                    isOn: $config.voice.debug_mode
                )
            }
        }
        .alert("已关闭语音输入，是否清理本地语音模型？", isPresented: $confirmCleanVoiceOnDisable) {
            Button("清理模型（释放 \(voiceModels.formattedDiskUsage)）", role: .destructive) {
                voiceModels.removeAllModels()
            }
            Button("保留模型（仅停用）", role: .cancel) {}
        } message: {
            Text("清理将删除 ~/Library/Application Support/Chime/voice-models 下的全部语音模型文件并回收全部空间，之后可随时重新下载。")
        }
        .confirmationDialog("清理本地离线语音模型？", isPresented: $confirmRemoveVoiceModel) {
            Button("彻底清理（释放 \(voiceModels.formattedDiskUsage)）", role: .destructive) {
                voiceModels.removeAllModels()
            }
        } message: {
            Text("仅删除按需下载的语音权重，不影响拼音输入、词库或个人习惯。以后可随时重新下载。")
        }
    }

    private var voiceTriggerSummary: String {
        let hotkey = ChimeVoiceController.hotkeyLabel(config.voice.hotkey)
        switch config.voice.trigger_mode {
        case "hybrid":
            return "轻按 \(hotkey) 免提录音（再按结束），或长按说话松手即上屏，按 Esc 取消。"
        case "toggle":
            return "轻按 \(hotkey) 开始免提录音，再按一次结束并上屏，按 Esc 取消。"
        default:
            return "按住 \(hotkey) 开始说话（按下即预录防吞首字），松开一次性上屏，按 Esc 取消。"
        }
    }

    private func voiceChoiceCard(
        selected: Bool,
        title: String,
        subtitle: String,
        action: @escaping () -> Void
    ) -> some View {
        SettingsOptionCard(isSelected: selected, action: action) {
            VStack(alignment: .leading, spacing: 3) {
                HStack {
                    Text(title)
                        .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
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
                    .lineLimit(2)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
        }
    }

    private func voiceTierCard(
        tier: VoiceModelTier,
        headline: String,
        badge: String,
        detail: String
    ) -> some View {
        let selected = selectedVoiceTier == tier
        return SettingsOptionCard(isSelected: selected) {
            selectedVoiceTier = tier
        } content: {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(headline)
                        .font(.system(size: 13, weight: selected ? .semibold : .medium))
                        .foregroundStyle(.primary)
                    Spacer(minLength: 4)
                    SettingsInlineTag(badge, tint: selected ? .accentColor : .secondary)
                }
                Text(detail)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
        }
    }

    @ViewBuilder
    private var voiceModelActionRow: some View {
        HStack(spacing: 8) {
            if voiceModels.installed {
                let nextVoiceVer = voiceModels.availableUpdateVersion(manifest: updater.latestManifest)
                let tierMatches = voiceModels.installedTier == selectedVoiceTier
                let statusSuffix = (nextVoiceVer == nil && tierMatches) ? " · 最新" : ""
                SettingsStatusPill(
                    "\(voiceModels.installedTier.shortName) v\(voiceModels.installedVersion ?? "0.19.0")\(statusSuffix) · \(voiceModels.formattedDiskUsage)",
                    tone: .positive
                )
                Spacer()
                if !tierMatches {
                    Button("切换并下载 \(selectedVoiceTier.shortName)") {
                        voiceModels.downloadOfficialPack(tier: selectedVoiceTier)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                } else if let nextVoiceVer {
                    Button("热更新 v\(nextVoiceVer)") {
                        voiceModels.downloadOfficialPack(tier: selectedVoiceTier)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
                Button("清理模型…", role: .destructive) {
                    confirmRemoveVoiceModel = true
                }
                .controlSize(.small)
            } else {
                let targetVoiceVer = updater.latestManifest?.effectiveVoiceModelVersion ?? "0.22.0"
                SettingsStatusPill("未安装 · 本地占用 \(voiceModels.formattedDiskUsage)", tone: .neutral)
                Spacer()
                Button("本地导入…") {
                    presentVoiceModelImportPanel()
                }
                .controlSize(.small)
                Button("下载 \(selectedVoiceTier.shortName) v\(targetVoiceVer)") {
                    voiceModels.downloadOfficialPack(tier: selectedVoiceTier)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
            }
        }
    }

    private var voiceEditTaggerRow: some View {
        let nextTaggerVer = voiceModels.availableEditTaggerUpdate(manifest: updater.latestManifest)
        return HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text("双向润色引擎")
                    .font(.system(size: 12.5, weight: .medium))
                Text(
                    voiceModels.editTaggerInstalled
                        ? "已安装 v\(voiceModels.editTaggerVersion ?? "0.25.0") · 4 ms 零幻觉 Pass 2"
                        : "未安装（安装后 Pass 2 提速 30× 且杜绝幻觉截断）"
                )
                .font(.system(size: 11))
                .foregroundStyle(voiceModels.editTaggerInstalled ? .green : .secondary)
            }
            Spacer(minLength: 8)
            if let nextTaggerVer {
                Button(voiceModels.editTaggerInstalled ? "更新 v\(nextTaggerVer)" : "下载（约 70 MB）") {
                    voiceModels.downloadOfficialEditTagger()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
            }
        }
        .padding(.horizontal, SettingsMetrics.rowPaddingH)
        .padding(.vertical, SettingsMetrics.rowPaddingV)
    }

    private var voicePersonalAdapterRow: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text("个人声学 / 方言 LoRA")
                    .font(.system(size: 12.5, weight: .medium))
                if voiceModels.personalAdapterInstalled {
                    let sizeStr = VoiceModelPack.formatByteCount(voiceModels.personalAdapterBytes)
                    Text(
                        voiceModels.personalAdapterEnabled
                            ? "已挂载 99_personal（\(sizeStr)，冻结底座零遗忘）"
                            : "已停用（\(sizeStr)，可随时重新挂载）"
                    )
                    .font(.system(size: 11))
                    .foregroundStyle(voiceModels.personalAdapterEnabled ? .green : .secondary)
                } else if voiceModels.activeExternalAdapterCount > 0 {
                    Text("已挂载 \(voiceModels.activeExternalAdapterCount) 个外部语音适配卡")
                        .font(.system(size: 11))
                        .foregroundStyle(.green)
                } else {
                    Text(
                        voiceModels.localVoiceSampleCount > 0
                            ? "未挂载（本机已沉淀 \(voiceModels.localVoiceSampleCount) 条样本；支持热插拔 adapters/*.safetensors）"
                            : "未挂载（支持热插拔 adapters/*.safetensors）"
                    )
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 8)
            if voiceModels.personalAdapterInstalled {
                Button(voiceModels.personalAdapterEnabled ? "停用" : "启用") {
                    voiceModels.togglePersonalAdapter()
                }
                .controlSize(.small)
                Button("移除", role: .destructive) {
                    voiceModels.removePersonalAdapter()
                }
                .controlSize(.small)
            }
            Button("导入…") {
                voiceModels.importExternalAdapter()
            }
            .controlSize(.small)
            Button("目录") {
                voiceModels.openAdaptersFolder()
            }
            .controlSize(.small)
        }
        .padding(.horizontal, SettingsMetrics.rowPaddingH)
        .padding(.vertical, SettingsMetrics.rowPaddingV)
    }

    private func rewriteShortcutHint(key: String, label: String) -> some View {
        HStack(spacing: 5) {
            SettingsKeycap(key)
            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - File Panels & Sync Helpers

    private func presentRewriteModelImportPanel() {
        let panel = NSOpenPanel()
        panel.title = "选择本地 MLX 4-bit Qwen3-Instruct 改写模型目录（含 config.json / safetensors / tokenizer）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            try? rewriteManager.importPackFromLocalDirectory(url, packId: RewriteManager.availablePacks[0].id)
        }
    }

    private func presentVoiceModelImportPanel() {
        let panel = NSOpenPanel()
        panel.title = "选择本地离线语音模型目录（含 model.safetensors / voice_config.json / vocab.json / merges.txt）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            voiceModels.importFromLocalDirectory(url)
            selectedVoiceTier = voiceModels.installedTier
        }
    }

    private func presentUserSyncExportPanel() {
        guard let data = ChimeEngineBridge.shared.exportUserSyncData() else {
            syncStatusMessage = "导出失败：引擎尚未就绪。"
            return
        }
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd"
        let panel = NSSavePanel()
        panel.title = "导出个人词库同步包（右键可用 AirDrop 发送至 iPhone）"
        panel.nameFieldStringValue = "Chime-Mac-词库-\(formatter.string(from: Date())).chimesync"
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try data.write(to: url, options: .atomic)
                syncStatusMessage = "已导出个人词库（\(String(format: "%.1f KB", Double(data.count) / 1024.0))），可直接 AirDrop 至 iPhone。"
                NSWorkspace.shared.activateFileViewerSelecting([url])
            } catch {
                syncStatusMessage = "导出失败：\(error.localizedDescription)"
            }
        }
    }

    private func presentUserSyncImportPanel() {
        let panel = NSOpenPanel()
        panel.title = "选择 .chimesync 个人词库同步包进行无损增量合并"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            let scoped = url.startAccessingSecurityScopedResource()
            defer {
                if scoped {
                    url.stopAccessingSecurityScopedResource()
                }
            }
            do {
                let rawData = try Data(contentsOf: url)
                let data = Self.decompressIfGzip(rawData) ?? rawData
                if let report = ChimeEngineBridge.shared.importUserSyncData(data) {
                    status = ChimeEngineBridge.shared.getStatus()
                    syncStatusMessage = "同步完成：已合并 \(report.habits_merged) 条个人词、\(report.bigrams_merged) 条连词（当前累计 \(report.total_habits) 条）。"
                } else {
                    syncStatusMessage = "导入失败：文件不是有效的 .chimesync 同步包。"
                }
            } catch {
                syncStatusMessage = "读取同步文件失败：\(error.localizedDescription)"
            }
        }
    }

    private static func decompressIfGzip(_ data: Data) -> Data? {
        guard data.count >= 2, data[data.startIndex] == 0x1F, data[data.index(after: data.startIndex)] == 0x8B else {
            return nil
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/gunzip")
        proc.arguments = ["-c"]
        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            inPipe.fileHandleForWriting.write(data)
            try inPipe.fileHandleForWriting.close()
            let output = outPipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            return proc.terminationStatus == 0 ? output : nil
        } catch {
            return nil
        }
    }
}
