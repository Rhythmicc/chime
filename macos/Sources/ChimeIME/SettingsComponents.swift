import AppKit
import SwiftUI

// MARK: - Design Tokens (4/8 pt Spatial Rhythm)

enum SettingsMetrics {
    static let sidebarWidth: CGFloat = 212
    static let contentMaxWidth: CGFloat = 620
    static let pagePaddingH: CGFloat = 28
    static let pagePaddingV: CGFloat = 24
    static let sectionSpacing: CGFloat = 20
    static let cardRadius: CGFloat = 12
    static let optionRadius: CGFloat = 10
    static let subCardRadius: CGFloat = 8
    static let rowPaddingH: CGFloat = 16
    static let rowPaddingV: CGFloat = 12
}

// MARK: - Native Translucent Sidebar & Canvas Chrome

/// Authentic macOS sidebar translucency (`NSVisualEffectView.Material.sidebar`) so the settings
/// navigation rail blends effortlessly with the desktop wallpaper like System Settings.
struct SettingsSidebarBackdrop: NSViewRepresentable {
    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = .sidebar
        view.blendingMode = .behindWindow
        view.state = .followsWindowActiveState
        return view
    }

    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {}
}

// MARK: - Page Header

struct SettingsPageHeader<Trailing: View>: View {
    let title: String
    let subtitle: String
    @ViewBuilder let trailing: Trailing

    init(
        title: String,
        subtitle: String,
        @ViewBuilder trailing: () -> Trailing
    ) {
        self.title = title
        self.subtitle = subtitle
        self.trailing = trailing()
    }

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(.primary)
                Text(subtitle)
                    .font(.system(size: 12.5))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            trailing
        }
        .padding(.bottom, 4)
    }
}

extension SettingsPageHeader where Trailing == EmptyView {
    init(title: String, subtitle: String) {
        self.init(title: title, subtitle: subtitle) { EmptyView() }
    }
}

// MARK: - Quiet Single-Edge Section Card

/// Calm, single-edge grouped card with `12 pt` continuous corners and hairline border.
/// Follows Apple HIG & Meta Astryx quiet elevation: hairline border only, no heavy stacked shadow.
struct SettingsSection<HeaderTrailing: View, Content: View>: View {
    @Environment(\.colorScheme) private var colorScheme
    let title: String?
    let footer: String?
    @ViewBuilder let headerTrailing: HeaderTrailing
    @ViewBuilder let content: Content

    init(
        _ title: String? = nil,
        footer: String? = nil,
        @ViewBuilder headerTrailing: () -> HeaderTrailing,
        @ViewBuilder content: () -> Content
    ) {
        self.title = title
        self.footer = footer
        self.headerTrailing = headerTrailing()
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let title {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(title)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 8)
                    headerTrailing
                }
                .padding(.horizontal, 4)
            }

            VStack(alignment: .leading, spacing: 0) {
                content
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                    .fill(cardFillColor)
                    .shadow(
                        color: colorScheme == .dark ? .clear : Color.black.opacity(0.028),
                        radius: 3,
                        y: 1
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                    .strokeBorder(cardBorderColor, lineWidth: 0.75)
            )

            if let footer, !footer.isEmpty {
                Text(footer)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .lineSpacing(2)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 4)
            }
        }
    }

    private var cardFillColor: Color {
        if colorScheme == .dark {
            return Color.white.opacity(0.05)
        }
        return Color.white
    }

    private var cardBorderColor: Color {
        if colorScheme == .dark {
            return Color.white.opacity(0.085)
        }
        return Color.black.opacity(0.065)
    }
}

extension SettingsSection where HeaderTrailing == EmptyView {
    init(
        _ title: String? = nil,
        footer: String? = nil,
        @ViewBuilder content: () -> Content
    ) {
        self.init(title, footer: footer, headerTrailing: { EmptyView() }, content: content)
    }
}

/// Subtle inset hairline separating sibling rows inside a `SettingsSection`.
struct SettingsDivider: View {
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Rectangle()
            .fill(colorScheme == .dark ? Color.white.opacity(0.07) : Color.black.opacity(0.06))
            .frame(height: 0.5)
            .padding(.horizontal, SettingsMetrics.rowPaddingH)
    }
}

// MARK: - Scannable Rows (Primary Title + Quiet Subtitle)

struct SettingsToggleRow: View {
    let title: String
    let subtitle: String?
    let badge: String?
    @Binding var isOn: Bool

    init(
        _ title: String,
        subtitle: String? = nil,
        badge: String? = nil,
        isOn: Binding<Bool>
    ) {
        self.title = title
        self.subtitle = subtitle
        self.badge = badge
        self._isOn = isOn
    }

    var body: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(.primary)
                    if let badge, !badge.isEmpty {
                        SettingsInlineTag(badge)
                    }
                }
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                        .lineSpacing(1.5)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 8)
            Toggle("", isOn: $isOn)
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
        }
        .padding(.horizontal, SettingsMetrics.rowPaddingH)
        .padding(.vertical, SettingsMetrics.rowPaddingV)
    }
}

struct SettingsRow<Control: View>: View {
    let title: String
    let subtitle: String?
    @ViewBuilder let control: Control

    init(
        _ title: String,
        subtitle: String? = nil,
        @ViewBuilder control: () -> Control
    ) {
        self.title = title
        self.subtitle = subtitle
        self.control = control()
    }

    var body: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(.primary)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                        .lineSpacing(1.5)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 8)
            control
        }
        .padding(.horizontal, SettingsMetrics.rowPaddingH)
        .padding(.vertical, SettingsMetrics.rowPaddingV)
    }
}

// MARK: - Keycaps, Badges & Callouts

struct SettingsKeycap: View {
    @Environment(\.colorScheme) private var colorScheme
    let label: String

    init(_ label: String) {
        self.label = label
    }

    var body: some View {
        Text(label)
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .foregroundStyle(.primary.opacity(0.88))
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(colorScheme == .dark ? Color.white.opacity(0.09) : Color.black.opacity(0.045))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(
                        colorScheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.12),
                        lineWidth: 0.5
                    )
            )
    }
}

struct SettingsInlineTag: View {
    let text: String
    let tint: Color

    init(_ text: String, tint: Color = .accentColor) {
        self.text = text
        self.tint = tint
    }

    var body: some View {
        Text(text)
            .font(.system(size: 10.5, weight: .medium))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(tint.opacity(0.12)))
    }
}

enum SettingsStatusTone {
    case positive
    case warning
    case accent
    case neutral
    case error

    var color: Color {
        switch self {
        case .positive: return .green
        case .warning: return .orange
        case .accent: return .accentColor
        case .neutral: return .secondary
        case .error: return .red
        }
    }
}

struct SettingsStatusPill: View {
    let text: String
    let tone: SettingsStatusTone

    init(_ text: String, tone: SettingsStatusTone = .neutral) {
        self.text = text
        self.tone = tone
    }

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(tone.color)
                .frame(width: 6, height: 6)
            Text(text)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(tone == .neutral ? .secondary : .primary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(
            Capsule()
                .fill(tone.color.opacity(tone == .neutral ? 0.10 : 0.13))
        )
    }
}

struct SettingsCallout: View {
    let icon: String
    let text: String
    let tone: SettingsStatusTone

    init(icon: String, text: String, tone: SettingsStatusTone = .accent) {
        self.icon = icon
        self.text = text
        self.tone = tone
    }

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(tone.color)
                .padding(.top, 1)
            Text(text)
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)
                .lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: SettingsMetrics.subCardRadius, style: .continuous)
                .fill(tone.color.opacity(tone == .neutral ? 0.06 : 0.085))
        )
        .overlay(
            RoundedRectangle(cornerRadius: SettingsMetrics.subCardRadius, style: .continuous)
                .strokeBorder(tone.color.opacity(0.18), lineWidth: 0.5)
        )
    }
}

// MARK: - KPI Metric Tile

struct SettingsMetricTile: View {
    @Environment(\.colorScheme) private var colorScheme
    let title: String
    let value: String
    let icon: String
    let tint: Color

    init(title: String, value: String, icon: String, tint: Color = .accentColor) {
        self.title = title
        self.value = value
        self.icon = icon
        self.tint = tint
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(tint)
                Text(title)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Text(value)
                .font(.system(size: 18, weight: .semibold).monospacedDigit())
                .foregroundStyle(.primary)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                .fill(colorScheme == .dark ? Color.white.opacity(0.05) : Color.white)
                .shadow(
                    color: colorScheme == .dark ? .clear : Color.black.opacity(0.028),
                    radius: 3,
                    y: 1
                )
        )
        .overlay(
            RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                .strokeBorder(colorScheme == .dark ? Color.white.opacity(0.085) : Color.black.opacity(0.065), lineWidth: 0.75)
        )
    }
}

// MARK: - Selectable Visual Option Card (Zero Focus Ring)

struct SettingsOptionCard<Content: View>: View {
    @Environment(\.colorScheme) private var colorScheme
    @State private var isHovered = false
    let isSelected: Bool
    let accentColor: Color
    let action: () -> Void
    @ViewBuilder let content: Content

    init(
        isSelected: Bool,
        accentColor: Color = .accentColor,
        action: @escaping () -> Void,
        @ViewBuilder content: () -> Content
    ) {
        self.isSelected = isSelected
        self.accentColor = accentColor
        self.action = action
        self.content = content()
    }

    var body: some View {
        Button(action: action) {
            content
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: SettingsMetrics.optionRadius, style: .continuous)
                        .fill(backgroundColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: SettingsMetrics.optionRadius, style: .continuous)
                        .strokeBorder(borderColor, lineWidth: isSelected ? 1.5 : 0.75)
                )
                .contentShape(RoundedRectangle(cornerRadius: SettingsMetrics.optionRadius, style: .continuous))
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                isHovered = hovering
            }
        }
    }

    private var backgroundColor: Color {
        if isSelected {
            return accentColor.opacity(colorScheme == .dark ? 0.16 : 0.075)
        }
        if isHovered {
            return colorScheme == .dark ? Color.white.opacity(0.065) : Color.black.opacity(0.032)
        }
        return colorScheme == .dark ? Color.white.opacity(0.03) : Color.black.opacity(0.018)
    }

    private var borderColor: Color {
        if isSelected {
            return accentColor.opacity(0.88)
        }
        if isHovered {
            return colorScheme == .dark ? Color.white.opacity(0.16) : Color.black.opacity(0.13)
        }
        return colorScheme == .dark ? Color.white.opacity(0.085) : Color.black.opacity(0.07)
    }
}

// MARK: - Progressive Disclosure Card (Advanced Settings)

struct SettingsAdvancedDisclosure<Content: View>: View {
    @Environment(\.colorScheme) private var colorScheme
    let title: String
    let subtitle: String
    let badge: String?
    @Binding var isExpanded: Bool
    @ViewBuilder let content: Content

    init(
        _ title: String,
        subtitle: String,
        badge: String? = nil,
        isExpanded: Binding<Bool>,
        @ViewBuilder content: () -> Content
    ) {
        self.title = title
        self.subtitle = subtitle
        self.badge = badge
        self._isExpanded = isExpanded
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.snappy(duration: 0.22)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(title)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(.primary)
                            if let badge, !badge.isEmpty {
                                SettingsInlineTag(badge)
                            }
                        }
                        Text(subtitle)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 8)
                    Image(systemName: "chevron.right")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                }
                .padding(.horizontal, SettingsMetrics.rowPaddingH)
                .padding(.vertical, SettingsMetrics.rowPaddingV)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .focusEffectDisabled()

            if isExpanded {
                SettingsDivider()
                VStack(alignment: .leading, spacing: 0) {
                    content
                }
                .transition(.opacity)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                .fill(colorScheme == .dark ? Color.white.opacity(0.05) : Color.white)
                .shadow(
                    color: colorScheme == .dark ? .clear : Color.black.opacity(0.028),
                    radius: 3,
                    y: 1
                )
        )
        .overlay(
            RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                .strokeBorder(colorScheme == .dark ? Color.white.opacity(0.085) : Color.black.opacity(0.065), lineWidth: 0.75)
        )
    }
}

// MARK: - Interactive Live Candidate Bar Preview Stage

/// Interactive visual stage for the Appearance pane: lets the user click any candidate to see the
/// flat-blue fluid selection pill glide in real time and preview both Light & Dark appearances.
struct InteractiveCandidatePreviewStage: View {
    let config: ChimeConfigDTO
    @Environment(\.colorScheme) private var systemScheme
    @State private var selectedIndex: Int = 0
    @State private var previewAppearanceMode: Int = 0 // 0 = follow system, 1 = light, 2 = dark
    @Namespace private var pillNamespace

    private let sampleItems = ["清风", "轻风", "清丰", "青峰", "晴风"]

    private var effectiveScheme: ColorScheme {
        switch previewAppearanceMode {
        case 1: return .light
        case 2: return .dark
        default: return systemScheme
        }
    }

    private var stageNSAppearance: NSAppearance {
        NSAppearance(named: effectiveScheme == .dark ? .darkAqua : .aqua) ?? NSApp.effectiveAppearance
    }

    private func resolvedColor(_ nsColor: NSColor) -> Color {
        var resolved = nsColor
        stageNSAppearance.performAsCurrentDrawingAppearance {
            resolved = nsColor.usingColorSpace(.sRGB) ?? nsColor
        }
        return Color(nsColor: resolved)
    }

    var body: some View {
        let palette = CandidateThemePalette.resolve(config.candidate_theme)
        let isVertical = config.candidate_layout == "vertical"
        let isGlass = config.candidate_material == "glass"
        let isAppleCapsule = palette == .appleNative && !isVertical
        let fontSize = CGFloat(min(30, max(13, config.candidate_font_size)))
        let cellHeight = CandidateAppearance.cellHeight(fontSize: fontSize, compactAppleCapsule: isAppleCapsule)
        let corners = CandidateAppearance.cornerStyle(
            panelRadius: CGFloat(config.candidate_panel_radius),
            paddingV: CGFloat(config.candidate_padding_v),
            cellHeight: cellHeight,
            continuous: true
        )
        let visibleCount = min(sampleItems.count, max(3, Int(config.page_size)))
        let shownItems = Array(sampleItems.prefix(visibleCount))
        let clampedSelected = min(selectedIndex, shownItems.count - 1)

        VStack(spacing: 0) {
            // Stage top chrome bar: calm hint + instant Light / Dark / Auto switch
            HStack(spacing: 8) {
                HStack(spacing: 5) {
                    Circle()
                        .fill(Color.accentColor.opacity(0.85))
                        .frame(width: 6, height: 6)
                    Text("实时预览 · 点击候选词体验滑动选中")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(effectiveScheme == .dark ? Color.white.opacity(0.65) : Color.black.opacity(0.55))
                }
                Spacer(minLength: 8)
                HStack(spacing: 2) {
                    stageModeButton(icon: "circle.lefthalf.filled", tag: 0, help: "跟随系统深浅色")
                    stageModeButton(icon: "sun.max.fill", tag: 1, help: "浅色预览")
                    stageModeButton(icon: "moon.fill", tag: 2, help: "深色预览")
                }
                .padding(2)
                .background(
                    Capsule()
                        .fill(effectiveScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.06))
                )
            }
            .padding(.horizontal, 14)
            .padding(.top, 10)

            // Center floating candidate preview over calm atmospheric wallpaper
            VStack(alignment: .leading, spacing: 6) {
                // Subtle composing preedit cue right above the floating bar
                HStack(spacing: 4) {
                    Text("qing'feng")
                        .font(.system(size: 12.5, weight: .regular))
                        .foregroundStyle(effectiveScheme == .dark ? Color.white.opacity(0.82) : Color.black.opacity(0.75))
                        .underline(true, color: Color.accentColor.opacity(0.7))
                    Rectangle()
                        .fill(Color.accentColor)
                        .frame(width: 1.5, height: 13)
                }
                .padding(.leading, 6)

                ScrollView(.horizontal, showsIndicators: false) {
                    candidateBarPreview(
                        items: shownItems,
                        selected: clampedSelected,
                        palette: palette,
                        isVertical: isVertical,
                        isGlass: isGlass,
                        isAppleCapsule: isAppleCapsule,
                        fontSize: fontSize,
                        corners: corners
                    )
                    .padding(.vertical, 6)
                    .padding(.horizontal, 2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 20)
            .padding(.vertical, 18)

            // Quiet technical readout footer
            HStack(spacing: 8) {
                Text(palette.displayName)
                    .font(.system(size: 11, weight: .medium))
                Text("·")
                Text(isGlass ? "液态玻璃" : "毛玻璃")
                    .font(.system(size: 11))
                Text("·")
                Text("\(config.candidate_font_size) pt")
                    .font(.system(size: 11).monospacedDigit())
                Text("·")
                Text(String(format: "R%.0f", corners.panelRadius))
                    .font(.system(size: 11).monospacedDigit())
                Spacer()
                if config.candidate_font_size > 30 {
                    Text("预览字号已按比例缩放")
                        .font(.system(size: 10.5))
                }
            }
            .foregroundStyle(effectiveScheme == .dark ? Color.white.opacity(0.52) : Color.black.opacity(0.45))
            .padding(.horizontal, 14)
            .padding(.bottom, 10)
        }
        .background(stageWallpaper)
        .clipShape(RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: SettingsMetrics.cardRadius, style: .continuous)
                .strokeBorder(
                    effectiveScheme == .dark ? Color.white.opacity(0.11) : Color.black.opacity(0.085),
                    lineWidth: 0.75
                )
        )
    }

    @ViewBuilder
    private var stageWallpaper: some View {
        ZStack {
            if effectiveScheme == .dark {
                LinearGradient(
                    colors: [
                        Color(red: 0.11, green: 0.125, blue: 0.16),
                        Color(red: 0.145, green: 0.14, blue: 0.18),
                        Color(red: 0.105, green: 0.12, blue: 0.145)
                    ],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
                RadialGradient(
                    colors: [Color(red: 0.25, green: 0.45, blue: 0.85).opacity(0.20), .clear],
                    center: .topTrailing,
                    startRadius: 10,
                    endRadius: 240
                )
                RadialGradient(
                    colors: [Color(red: 0.48, green: 0.36, blue: 0.78).opacity(0.14), .clear],
                    center: .bottomLeading,
                    startRadius: 10,
                    endRadius: 220
                )
            } else {
                LinearGradient(
                    colors: [
                        Color(red: 0.935, green: 0.95, blue: 0.98),
                        Color(red: 0.96, green: 0.955, blue: 0.975),
                        Color(red: 0.925, green: 0.945, blue: 0.965)
                    ],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
                RadialGradient(
                    colors: [Color(red: 0.35, green: 0.58, blue: 0.96).opacity(0.16), .clear],
                    center: .topTrailing,
                    startRadius: 10,
                    endRadius: 240
                )
                RadialGradient(
                    colors: [Color(red: 0.70, green: 0.54, blue: 0.88).opacity(0.10), .clear],
                    center: .bottomLeading,
                    startRadius: 10,
                    endRadius: 220
                )
            }
        }
    }

    private func stageModeButton(icon: String, tag: Int, help: String) -> some View {
        let active = previewAppearanceMode == tag
        return Button {
            withAnimation(.easeOut(duration: 0.16)) {
                previewAppearanceMode = tag
            }
        } label: {
            Image(systemName: icon)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(
                    active
                        ? (effectiveScheme == .dark ? Color.white : Color.black)
                        : (effectiveScheme == .dark ? Color.white.opacity(0.55) : Color.black.opacity(0.45))
                )
                .frame(width: 22, height: 18)
                .background(
                    Capsule()
                        .fill(
                            active
                                ? (effectiveScheme == .dark ? Color.white.opacity(0.18) : Color.white.opacity(0.92))
                                : Color.clear
                        )
                )
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .help(help)
    }

    @ViewBuilder
    private func candidateBarPreview(
        items: [String],
        selected: Int,
        palette: CandidateThemePalette,
        isVertical: Bool,
        isGlass: Bool,
        isAppleCapsule: Bool,
        fontSize: CGFloat,
        corners: CornerStyle
    ) -> some View {
        let cellInsetH: CGFloat = isAppleCapsule
            ? max(7.0, round(fontSize * 0.44))
            : max(7.0, round(fontSize * 0.45))
        let cellInsetV: CGFloat = isAppleCapsule ? 3.5 : 4.5
        let itemSpacing: CGFloat = isAppleCapsule ? 4.0 : 6.0
        let panelFill: Color = {
            if palette == .system || palette == .appleNative {
                if isGlass {
                    return effectiveScheme == .dark
                        ? Color.white.opacity(0.14)
                        : Color.white.opacity(0.68)
                }
                return effectiveScheme == .dark
                    ? Color(red: 0.16, green: 0.17, blue: 0.19).opacity(0.90)
                    : Color.white.opacity(0.88)
            }
            return resolvedColor(palette.panelTint)
        }()
        let panelBorder: Color = {
            if isGlass {
                return effectiveScheme == .dark
                    ? Color.white.opacity(0.28)
                    : Color.white.opacity(0.85)
            }
            return resolvedColor(palette.borderColor)
        }()

        let stackContent = Group {
            if isVertical {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(Array(items.enumerated()), id: \.offset) { idx, word in
                        candidateCellButton(
                            idx: idx,
                            word: word,
                            isSelected: idx == selected,
                            palette: palette,
                            isAppleCapsule: false,
                            isVertical: true,
                            fontSize: fontSize,
                            cellInsetH: cellInsetH,
                            cellInsetV: cellInsetV,
                            cellRadius: corners.cellRadius
                        )
                    }
                }
                .frame(minWidth: 168, alignment: .leading)
            } else {
                HStack(spacing: itemSpacing) {
                    ForEach(Array(items.enumerated()), id: \.offset) { idx, word in
                        candidateCellButton(
                            idx: idx,
                            word: word,
                            isSelected: idx == selected,
                            palette: palette,
                            isAppleCapsule: isAppleCapsule,
                            isVertical: false,
                            fontSize: fontSize,
                            cellInsetH: cellInsetH,
                            cellInsetV: cellInsetV,
                            cellRadius: corners.cellRadius
                        )
                    }
                    if isAppleCapsule {
                        Rectangle()
                            .fill(effectiveScheme == .dark ? Color.white.opacity(0.18) : Color.black.opacity(0.12))
                            .frame(width: 0.75, height: max(14, fontSize * 0.95))
                            .padding(.leading, 4)
                        Image(systemName: "chevron.down")
                            .font(.system(size: max(9.5, fontSize * 0.56), weight: .semibold))
                            .foregroundStyle(effectiveScheme == .dark ? Color.white.opacity(0.72) : Color.black.opacity(0.55))
                            .padding(.horizontal, 6)
                    }
                }
            }
        }

        stackContent
            .padding(.horizontal, CGFloat(config.candidate_padding_h))
            .padding(.vertical, CGFloat(config.candidate_padding_v))
            .background(
                RoundedRectangle(
                    cornerRadius: corners.panelRadius,
                    style: isAppleCapsule ? .circular : .continuous
                )
                .fill(panelFill)
            )
            .overlay(
                RoundedRectangle(
                    cornerRadius: corners.panelRadius,
                    style: isAppleCapsule ? .circular : .continuous
                )
                .strokeBorder(panelBorder, lineWidth: isGlass ? 1.0 : 0.75)
            )
            .shadow(
                color: Color.black.opacity(effectiveScheme == .dark ? 0.32 : 0.11),
                radius: isGlass ? 14 : 8,
                y: isGlass ? 6 : 3
            )
    }

    private func candidateCellButton(
        idx: Int,
        word: String,
        isSelected: Bool,
        palette: CandidateThemePalette,
        isAppleCapsule: Bool,
        isVertical: Bool,
        fontSize: CGFloat,
        cellInsetH: CGFloat,
        cellInsetV: CGFloat,
        cellRadius: CGFloat
    ) -> some View {
        let indexText = isAppleCapsule ? "\(idx + 1)" : "\(idx + 1)."
        let indexSize: CGFloat = isAppleCapsule
            ? max(9.5, round(fontSize * 0.65))
            : max(11, round(fontSize * 0.80))

        return Button {
            withAnimation(.spring(response: 0.28, dampingFraction: 0.78)) {
                selectedIndex = idx
            }
        } label: {
            HStack(spacing: isAppleCapsule ? 4 : 3.5) {
                Text(indexText)
                    .font(
                        isAppleCapsule
                            ? .system(size: indexSize, weight: .medium)
                            : .system(size: indexSize, weight: .medium, design: .monospaced)
                    )
                    .foregroundStyle(
                        resolvedColor(isSelected ? palette.selectedIndexText : palette.secondaryText)
                    )
                Text(word)
                    .font(.system(size: fontSize, weight: isSelected ? .medium : .regular))
                    .foregroundStyle(
                        resolvedColor(isSelected ? palette.selectedPrimaryText : palette.primaryText)
                    )
                if isVertical {
                    Spacer(minLength: 16)
                }
            }
            .padding(.horizontal, cellInsetH)
            .padding(.vertical, cellInsetV)
            .background {
                if isSelected {
                    RoundedRectangle(
                        cornerRadius: cellRadius,
                        style: isAppleCapsule ? .circular : .continuous
                    )
                    .fill(resolvedColor(palette.selectedBackground))
                    .overlay(
                        RoundedRectangle(
                            cornerRadius: cellRadius,
                            style: isAppleCapsule ? .circular : .continuous
                        )
                        .strokeBorder(
                            palette == .appleNative ? Color.white.opacity(0.24) : Color.clear,
                            lineWidth: 0.5
                        )
                    )
                    .matchedGeometryEffect(id: "previewSelectionPill", in: pillNamespace)
                } else {
                    RoundedRectangle(
                        cornerRadius: cellRadius,
                        style: isAppleCapsule ? .circular : .continuous
                    )
                    .fill(resolvedColor(palette.normalBackground))
                }
            }
            .contentShape(
                RoundedRectangle(
                    cornerRadius: cellRadius,
                    style: isAppleCapsule ? .circular : .continuous
                )
            )
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
    }
}
