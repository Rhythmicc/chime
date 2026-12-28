import AppKit
import QuartzCore

/// Subtle, low-saturation color palettes for Chime's floating candidate bar and status HUD,
/// each adapting smoothly to both macOS Light Mode and Dark Mode.
public enum CandidateThemePalette: String, CaseIterable, Sendable {
    case system = "system"
    case appleNative = "apple_native"
    case mistBlue = "mist_blue"
    case celadon = "celadon"
    case ricePaper = "rice_paper"
    case sakuraMist = "sakura_mist"
    case inkSlate = "ink_slate"

    public static func resolve(_ raw: String) -> CandidateThemePalette {
        CandidateThemePalette(rawValue: raw) ?? .system
    }

    public var displayName: String {
        switch self {
        case .system: return "跟随系统"
        case .appleNative: return "苹果原生"
        case .mistBlue: return "雾蓝晴空"
        case .celadon: return "淡青玉竹"
        case .ricePaper: return "宣纸暖白"
        case .sakuraMist: return "浅樱烟霞"
        case .inkSlate: return "墨玉素灰"
        }
    }

    public var subtitle: String {
        switch self {
        case .system: return "原生毛玻璃"
        case .appleNative: return "蓝底白字 · 原生"
        case .mistBlue: return "清透浅蓝"
        case .celadon: return "素雅青绿"
        case .ricePaper: return "温润米白"
        case .sakuraMist: return "淡雅烟粉"
        case .inkSlate: return "极简素灰"
        }
    }

    private static func dynamic(light: (CGFloat, CGFloat, CGFloat, CGFloat), dark: (CGFloat, CGFloat, CGFloat, CGFloat)) -> NSColor {
        NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            let c = isDark ? dark : light
            return NSColor(srgbRed: c.0, green: c.1, blue: c.2, alpha: c.3)
        }
    }

    /// Subtle translucent tint drawn over `NSVisualEffectView` (`.clear` for native system look).
    public var panelTint: NSColor {
        switch self {
        case .system, .appleNative:
            return .clear
        case .mistBlue:
            return Self.dynamic(light: (0.945, 0.969, 0.992, 0.84), dark: (0.102, 0.137, 0.184, 0.84))
        case .celadon:
            return Self.dynamic(light: (0.945, 0.973, 0.961, 0.84), dark: (0.102, 0.149, 0.133, 0.84))
        case .ricePaper:
            return Self.dynamic(light: (0.980, 0.965, 0.933, 0.88), dark: (0.153, 0.141, 0.122, 0.86))
        case .sakuraMist:
            return Self.dynamic(light: (0.992, 0.957, 0.965, 0.85), dark: (0.165, 0.118, 0.137, 0.85))
        case .inkSlate:
            return Self.dynamic(light: (0.965, 0.969, 0.973, 0.88), dark: (0.122, 0.125, 0.137, 0.88))
        }
    }

    public var borderColor: NSColor {
        switch self {
        case .system:
            return NSColor.separatorColor.withAlphaComponent(0.35)
        case .appleNative:
            return NSColor.separatorColor.withAlphaComponent(0.22)
        case .mistBlue:
            return Self.dynamic(light: (0.690, 0.800, 0.902, 0.65), dark: (0.310, 0.455, 0.608, 0.50))
        case .celadon:
            return Self.dynamic(light: (0.686, 0.824, 0.761, 0.65), dark: (0.298, 0.486, 0.412, 0.50))
        case .ricePaper:
            return Self.dynamic(light: (0.855, 0.808, 0.725, 0.72), dark: (0.431, 0.376, 0.306, 0.52))
        case .sakuraMist:
            return Self.dynamic(light: (0.906, 0.769, 0.804, 0.65), dark: (0.518, 0.341, 0.396, 0.50))
        case .inkSlate:
            return Self.dynamic(light: (0.800, 0.816, 0.835, 0.70), dark: (0.325, 0.341, 0.369, 0.55))
        }
    }

    public var accentColor: NSColor {
        switch self {
        case .system, .appleNative:
            return NSColor.controlAccentColor
        case .mistBlue:
            return Self.dynamic(light: (0.220, 0.482, 0.745, 1.0), dark: (0.478, 0.725, 0.957, 1.0))
        case .celadon:
            return Self.dynamic(light: (0.208, 0.522, 0.412, 1.0), dark: (0.443, 0.773, 0.655, 1.0))
        case .ricePaper:
            return Self.dynamic(light: (0.635, 0.400, 0.212, 1.0), dark: (0.847, 0.635, 0.435, 1.0))
        case .sakuraMist:
            return Self.dynamic(light: (0.745, 0.376, 0.471, 1.0), dark: (0.910, 0.588, 0.671, 1.0))
        case .inkSlate:
            return Self.dynamic(light: (0.310, 0.341, 0.392, 1.0), dark: (0.678, 0.710, 0.761, 1.0))
        }
    }

    public var selectedBackground: NSColor {
        switch self {
        case .system:
            return NSColor.controlAccentColor.withAlphaComponent(0.20)
        case .appleNative:
            return NSColor.controlAccentColor
        default:
            return accentColor.withAlphaComponent(0.17)
        }
    }

    public var selectedHoverBackground: NSColor {
        switch self {
        case .system:
            return NSColor.controlAccentColor.withAlphaComponent(0.28)
        case .appleNative:
            return NSColor.controlAccentColor.blended(withFraction: 0.12, of: .black) ?? NSColor.controlAccentColor
        default:
            return accentColor.withAlphaComponent(0.25)
        }
    }

    public var normalBackground: NSColor {
        switch self {
        case .system:
            return NSColor.quaternaryLabelColor.withAlphaComponent(0.05)
        case .appleNative:
            return .clear
        default:
            return accentColor.withAlphaComponent(0.04)
        }
    }

    public var normalHoverBackground: NSColor {
        switch self {
        case .system:
            return NSColor.quaternaryLabelColor.withAlphaComponent(0.16)
        case .appleNative:
            return NSColor.labelColor.withAlphaComponent(0.10)
        default:
            return accentColor.withAlphaComponent(0.11)
        }
    }

    public var primaryText: NSColor {
        switch self {
        case .system, .appleNative:
            return NSColor.labelColor
        case .ricePaper:
            return Self.dynamic(light: (0.196, 0.165, 0.133, 1.0), dark: (0.941, 0.914, 0.867, 1.0))
        default:
            return Self.dynamic(light: (0.125, 0.145, 0.173, 1.0), dark: (0.933, 0.945, 0.961, 1.0))
        }
    }

    public var selectedPrimaryText: NSColor {
        switch self {
        case .appleNative:
            return .white
        default:
            return primaryText
        }
    }

    public var selectedIndexText: NSColor {
        switch self {
        case .appleNative:
            return NSColor.white.withAlphaComponent(0.94)
        default:
            return accentColor
        }
    }

    public var secondaryText: NSColor {
        switch self {
        case .system, .appleNative:
            return NSColor.secondaryLabelColor
        default:
            return primaryText.withAlphaComponent(0.62)
        }
    }

    public var tertiaryText: NSColor {
        switch self {
        case .system, .appleNative:
            return NSColor.tertiaryLabelColor
        default:
            return primaryText.withAlphaComponent(0.45)
        }
    }

    /// Strict Apple macOS 26/27 Liquid Glass Pinyin (`SCIM`) chrome tokens:
    /// full-capsule pill, dotless optically centered index digits, zero inter-candidate
    /// dividers, and a single tall hairline divider before the right chevron.
    public var usesAppleNativeChrome: Bool {
        self == .appleNative
    }

    public var indexSeparator: String {
        usesAppleNativeChrome ? " " : ". "
    }

    public var selectedWordWeight: NSFont.Weight {
        usesAppleNativeChrome ? .medium : .semibold
    }

    public var indexFontScale: CGFloat {
        usesAppleNativeChrome ? 0.65 : 0.82
    }

    public func indexBaselineLift(fontSize: CGFloat) -> CGFloat {
        guard usesAppleNativeChrome else { return 0 }
        let idxSize = max(10, round(fontSize * indexFontScale))
        return round((fontSize - idxSize) * 0.36)
    }

    public var indexFontWeight: NSFont.Weight {
        usesAppleNativeChrome ? .regular : .medium
    }

    public var unselectedIndexText: NSColor {
        usesAppleNativeChrome
            ? NSColor.labelColor.withAlphaComponent(0.76)
            : secondaryText
    }

    public var chevronTint: NSColor {
        usesAppleNativeChrome
            ? NSColor.labelColor.withAlphaComponent(0.84)
            : secondaryText
    }

    public var dividerColor: NSColor {
        NSColor.labelColor.withAlphaComponent(0.20)
    }

    public var compactItemSpacing: CGFloat {
        usesAppleNativeChrome ? 2.0 : 6.0
    }

    public var candidateHorizontalInsetScale: CGFloat {
        usesAppleNativeChrome ? 0.52 : 0.45
    }
}

/// Interactive borderless, non-activating 120Hz candidate panel supporting:
/// 1. Compact `1x5` horizontal/vertical candidate bar with `[中/英]` & `[中。/英.]` toggles + `⌄` expand;
/// 2. Doubao-style `5x5` 2D candidate grid (`↓` key) with phrases + single characters;
/// 3. Copilot-style `⇥` contextual ghost completion pill (`一路 Tab` for poetry, idioms & habits).
///
/// Anchoring stability guarantees:
/// - Locks a vertical baseline + above/below orientation for the entire active composition session
///   so per-keystroke `lineHeightRectangle` jitter (1-14pt) NEVER causes vertical jumping or
///   above/below flip-flopping;
/// - Enforces a constant row height across every compact-bar frame regardless of English descenders,
///   typo underlines, `⇥` badges, or `⌄` button presence;
/// - Supports `preservePosition: true` for asynchronous Route A upgrades so background candidate
///   updates never shift the panel even 1px.
@MainActor
public final class CandidatePanel: NSPanel {
    public static let shared = CandidatePanel()

    public var onSelectCandidate: ((Int) -> Void)?
    public var onToggleGrid: (() -> Void)?
    public var onTogglePunctuation: (() -> Void)?
    public var onToggleEnglish: (() -> Void)?

    private let backdrop = PanelBackdrop(appearance: .default)
    private let contentStage = NSView()
    private let selectionPillHost = LiquidSelectionPillHostView()
    private let rootStack = NSStackView()
    private var selectedCellView: NSView?
    private var renderedCells: [(cell: ClickableCandidateView, label: NSTextField, item: ChimeCandidate, displayNumber: Int?)] = []
    private var theme: CandidateThemePalette = .system
    private var chromeAppearance: PanelAppearance = .default
    private var cornerStyle: CornerStyle = .fallback
    /// Cell height from the last render, so `applyAppearance` can re-derive radii without a response.
    private var lastCellHeight: CGFloat = 30
    /// Bleed used for the frame we last set; a material switch mid-session must not shift the anchor.
    private var lastBleedInset: CGFloat = 0

    // Composition-session anchor state (cleared on `hide()`)
    private var sessionAnchorCaret: NSRect?
    private var sessionPlacedAbove: Bool?
    private var lastAnchorScreenFrame: NSRect?

    struct RenderedSnapshot: Equatable {
        let candidateKeys: [String]
        let highlightedIndex: Int
        let pageIndex: Int
        let totalPages: Int
        let gridExpanded: Bool
        let ghostText: String
        let inlineEnglishMode: Bool
        let chinesePunctuation: Bool
        let candidateLayout: String
        let candidateFontSize: Int
        let theme: CandidateThemePalette
    }
    private var lastRenderedSnapshot: RenderedSnapshot?

    /// Returns `true` when the selection pill should glide smoothly (arrow/Tab navigation within
    /// the same visible page/grid) rather than snapping immediately (new keystrokes, page turns,
    /// layout switches, initial appearance, or Reduce Motion accessibility setting).
    static func shouldAnimateSelectionSlide(
        previous: RenderedSnapshot?,
        current: RenderedSnapshot,
        wasVisible: Bool,
        reduceMotion: Bool
    ) -> Bool {
        guard wasVisible, !reduceMotion, let prev = previous else { return false }
        return prev.candidateKeys == current.candidateKeys
            && prev.pageIndex == current.pageIndex
            && prev.gridExpanded == current.gridExpanded
            && prev.candidateLayout == current.candidateLayout
            && prev.candidateFontSize == current.candidateFontSize
            && prev.theme == current.theme
            && prev.highlightedIndex != current.highlightedIndex
    }

    /// Returns `true` when only the highlighted candidate index changed on the already-visible
    /// panel, allowing an in-place 120fps label crossfade + fluid pill glide with zero view teardown.
    static func canUpdateHighlightInPlace(
        previous: RenderedSnapshot?,
        current: RenderedSnapshot,
        wasVisible: Bool,
        cellCount: Int
    ) -> Bool {
        guard wasVisible, let prev = previous, cellCount > 0 else { return false }
        guard prev.highlightedIndex != current.highlightedIndex,
              prev.highlightedIndex >= 0, prev.highlightedIndex < cellCount,
              current.highlightedIndex >= 0, current.highlightedIndex < cellCount
        else { return false }
        return prev.candidateKeys == current.candidateKeys
            && prev.pageIndex == current.pageIndex
            && prev.totalPages == current.totalPages
            && prev.gridExpanded == current.gridExpanded
            && prev.ghostText == current.ghostText
            && prev.inlineEnglishMode == current.inlineEnglishMode
            && prev.chinesePunctuation == current.chinesePunctuation
            && prev.candidateLayout == current.candidateLayout
            && prev.candidateFontSize == current.candidateFontSize
            && prev.theme == current.theme
    }

    /// Returns the currently locked composition caret anchor if the panel is visible.
    public var activeAnchorCaret: NSRect? {
        isVisible ? sessionAnchorCaret : nil
    }

    /// Updates the floating candidate panel's color theme immediately.
    public func applyTheme(id: String) {
        self.theme = CandidateThemePalette.resolve(id)
        self.lastRenderedSnapshot = nil
        refreshChromeColors()
    }

    /// Applies material, corner radii and paddings. Orthogonal to `applyTheme(id:)`: the palette
    /// picks the colors, this picks the chrome, so the two can be set independently.
    public func applyAppearance(_ config: ChimeConfigDTO) {
        let next = CandidateAppearance.make(from: config)
        chromeAppearance = next
        backdrop.update(next)
        rootStack.edgeInsets = backdrop.contentInsets
        self.lastRenderedSnapshot = nil
        recomputeCornerStyle()
        // A material switch changes the bleed, so the frame has to be re-derived from the content.
        relayoutFrame()
    }

    private func refreshChromeColors() {
        backdrop.applyChromeColors(tint: theme.panelTint, border: theme.borderColor)
    }

    /// Cell and badge radii are clamped against real heights, which only the last render knows.
    private func recomputeCornerStyle() {
        cornerStyle = backdrop.resolvedCornerStyle(cellHeight: lastCellHeight)
    }

    /// Re-derives the window frame from the current content, keeping the glass edge where the
    /// anchor math put it: the window grows outward by the bleed, never inward.
    private func relayoutFrame() {
        guard isVisible else { return }
        rootStack.layoutSubtreeIfNeeded()
        let fitting = NSSize(
            width: ceil(rootStack.fittingSize.width),
            height: ceil(rootStack.fittingSize.height)
        )
        let inset = backdrop.bleedInset
        setFrame(
            NSRect(
                x: frame.origin.x - (inset - lastBleedInset),
                y: frame.origin.y - (inset - lastBleedInset),
                width: fitting.width + inset * 2,
                height: fitting.height + inset * 2
            ),
            display: true
        )
        lastBleedInset = inset
        if let selectedCell = selectedCellView {
            self.contentView?.layoutSubtreeIfNeeded()
            let pillRect = selectedCell.convert(selectedCell.bounds, to: contentStage)
            let isFullCapsule = theme.usesAppleNativeChrome
                && lastRenderedSnapshot?.gridExpanded != true
                && lastRenderedSnapshot?.candidateLayout != "vertical"
                && cornerStyle.cellRadius >= floor(lastCellHeight / 2) - 0.5
            selectionPillHost.glide(
                to: pillRect,
                cornerRadius: cornerStyle.cellRadius,
                fullCapsule: isFullCapsule,
                theme: theme,
                appearance: self.effectiveAppearance,
                animated: false,
                reduceMotion: true
            )
        }
        refreshWindowShadow()
    }

    /// Glass carries its own lit edge, so the solid window shadow would read as a fake dark plate.
    private func refreshWindowShadow() {
        hasShadow = backdrop.shouldSuppressWindowShadow ? false : chromeAppearance.shadowEnabled
    }

    private init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 420, height: 40),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        self.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.popUpMenuWindow)) + 2)
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = true
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        contentStage.translatesAutoresizingMaskIntoConstraints = false

        selectionPillHost.translatesAutoresizingMaskIntoConstraints = false
        contentStage.addSubview(selectionPillHost)
        NSLayoutConstraint.activate([
            selectionPillHost.leadingAnchor.constraint(equalTo: contentStage.leadingAnchor),
            selectionPillHost.trailingAnchor.constraint(equalTo: contentStage.trailingAnchor),
            selectionPillHost.topAnchor.constraint(equalTo: contentStage.topAnchor),
            selectionPillHost.bottomAnchor.constraint(equalTo: contentStage.bottomAnchor)
        ])

        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 6
        rootStack.edgeInsets = backdrop.contentInsets
        rootStack.translatesAutoresizingMaskIntoConstraints = false
        contentStage.addSubview(rootStack)
        NSLayoutConstraint.activate([
            rootStack.leadingAnchor.constraint(equalTo: contentStage.leadingAnchor),
            rootStack.trailingAnchor.constraint(equalTo: contentStage.trailingAnchor),
            rootStack.topAnchor.constraint(equalTo: contentStage.topAnchor),
            rootStack.bottomAnchor.constraint(equalTo: contentStage.bottomAnchor)
        ])

        // The backdrop owns the tint overlay and the material view; contentStage layers the
        // sliding selection pill strictly beneath rootStack's transparent candidate cells.
        backdrop.install(contentHost: contentStage)
        // Never touch the container's autoresizing: it must track the window frame or content stops resizing.
        self.contentView = backdrop.container
        refreshChromeColors()
    }

    override public var canBecomeKey: Bool { false }
    override public var canBecomeMain: Bool { false }

    public func update(response: ChimeResponse, caretRect: NSRect, preservePosition: Bool = false) {
        let candidates = response.candidates
        if candidates.isEmpty && response.ghost_text.isEmpty {
            hide()
            return
        }
        // Dismiss any lingering mode-switch HUD pill the moment candidates appear so they never overlap!
        StatusToastPanel.shared.hide()

        let wasVisible = self.isVisible
        let previousFrame = self.frame
        let previousSnapshot = self.lastRenderedSnapshot
        let snapshot = RenderedSnapshot(
            candidateKeys: candidates.map { "\($0.text)\u{001F}\($0.kind)" },
            highlightedIndex: response.highlighted_index,
            pageIndex: response.page_index,
            totalPages: response.total_pages,
            gridExpanded: response.grid_expanded,
            ghostText: response.ghost_text,
            inlineEnglishMode: response.inline_english_mode,
            chinesePunctuation: response.chinese_punctuation,
            candidateLayout: response.candidate_layout,
            candidateFontSize: response.candidate_font_size,
            theme: self.theme
        )
        if wasVisible && preservePosition && snapshot == lastRenderedSnapshot {
            return
        }
        lastRenderedSnapshot = snapshot

        let fontSize = CGFloat(max(13, min(48, response.candidate_font_size)))
        let isCompactAppleCapsule = theme.usesAppleNativeChrome
            && !response.grid_expanded
            && response.candidate_layout != "vertical"
            && !candidates.isEmpty
        let reduceMotion = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion

        // Fast 120fps in-place highlight path: when arrow/Tab keys move selection within the exact
        // same visible page/grid, NEVER tear down views or relayout Auto Layout. Smoothly crossfade
        // only the affected candidate labels while gliding the Liquid Glass droplet underneath!
        if Self.canUpdateHighlightInPlace(
            previous: previousSnapshot,
            current: snapshot,
            wasVisible: wasVisible,
            cellCount: renderedCells.count
        ), let prev = previousSnapshot {
            let oldIdx = prev.highlightedIndex
            let newIdx = snapshot.highlightedIndex
            var affected = Set<Int>([oldIdx, newIdx])
            if response.grid_expanded && (oldIdx / 5) != (newIdx / 5) {
                let oldRowStart = (oldIdx / 5) * 5
                let newRowStart = (newIdx / 5) * 5
                for offset in 0..<5 {
                    if oldRowStart + offset < renderedCells.count { affected.insert(oldRowStart + offset) }
                    if newRowStart + offset < renderedCells.count { affected.insert(newRowStart + offset) }
                }
            }
            let newActiveRow = newIdx / 5
            for idx in affected {
                let entry = renderedCells[idx]
                let isSel = idx == newIdx
                let displayNum: Int? = if response.grid_expanded {
                    (idx / 5 == newActiveRow) ? ((idx % 5) + 1) : nil
                } else {
                    entry.displayNumber
                }
                renderedCells[idx].displayNumber = displayNum
                let baseBg: NSColor = isSel ? .clear : theme.normalBackground
                let hoverBg: NSColor = isSel
                    ? (theme.usesAppleNativeChrome
                        ? NSColor.black.withAlphaComponent(0.10)
                        : theme.selectedHoverBackground.withAlphaComponent(0.35))
                    : theme.normalHoverBackground
                entry.cell.updateColors(normal: baseBg, hover: hoverBg)
                if !reduceMotion {
                    let fade = CATransition()
                    fade.type = .fade
                    fade.duration = 0.14
                    fade.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
                    entry.label.wantsLayer = true
                    entry.label.layer?.add(fade, forKey: "chimeLabelCrossfade")
                }
                entry.label.attributedStringValue = formatCandidate(
                    displayNumber: displayNum,
                    item: entry.item,
                    isSelected: isSel,
                    fontSize: fontSize
                )
            }
            let targetCell = renderedCells[newIdx].cell
            selectedCellView = targetCell
            let pillFrame = targetCell.convert(targetCell.bounds, to: contentStage)
            let isFullCapsule = isCompactAppleCapsule
                && cornerStyle.cellRadius >= floor(lastCellHeight / 2) - 0.5
            selectionPillHost.glide(
                to: pillFrame,
                cornerRadius: cornerStyle.cellRadius,
                fullCapsule: isFullCapsule,
                theme: theme,
                appearance: self.effectiveAppearance,
                animated: !reduceMotion,
                reduceMotion: reduceMotion
            )
            return
        }

        let shouldSlideSelection = Self.shouldAnimateSelectionSlide(
            previous: previousSnapshot,
            current: snapshot,
            wasVisible: wasVisible,
            reduceMotion: reduceMotion
        )

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        refreshChromeColors()
        selectedCellView = nil
        renderedCells.removeAll(keepingCapacity: true)
        rootStack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        let lockedCellHeight = CandidateAppearance.cellHeight(
            fontSize: fontSize,
            compactAppleCapsule: isCompactAppleCapsule
        )
        let activeScreenWidth = Self.screen(for: caretRect.origin)?.visibleFrame.width ?? 1440.0
        lastCellHeight = lockedCellHeight
        recomputeCornerStyle()

        if candidates.isEmpty && !response.ghost_text.isEmpty {
            rootStack.addArrangedSubview(
                buildGhostCompletionPill(ghostText: response.ghost_text, fontSize: fontSize, cellHeight: lockedCellHeight)
            )
        } else if response.grid_expanded {
            buildExpandedGrid(
                response: response,
                fontSize: fontSize,
                cellHeight: lockedCellHeight,
                maxScreenWidth: activeScreenWidth
            )
        } else {
            buildCompactBar(response: response, fontSize: fontSize, cellHeight: lockedCellHeight)
        }

        rootStack.layoutSubtreeIfNeeded()
        let rawFitting = rootStack.fittingSize
        let fitting = NSSize(width: ceil(rawFitting.width), height: ceil(rawFitting.height))

        // All anchor math below stays in *content* rect terms; the bleed is added only at setFrame.
        let bleed = backdrop.bleedInset
        // The previous window frame minus its bleed, so the locked-position path compares like for like.
        let previousContentX = previousFrame.origin.x + lastBleedInset

        let origin: NSPoint
        if preservePosition && wasVisible, let lockedAnchor = sessionAnchorCaret {
            // Async Route A refresh: keep the exact vertical anchor & top-left horizontal origin
            // (only nudge left if the expanded width would clip the right screen edge).
            let screen = Self.screen(for: lockedAnchor.origin)
            let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            let placedAbove = sessionPlacedAbove ?? false
            var x = previousContentX
            if x + fitting.width > visible.maxX - 8.0 {
                x = max(visible.minX + 8.0, visible.maxX - fitting.width - 8.0)
            }
            if x < visible.minX + 8.0 {
                x = visible.minX + 8.0
            }
            let y: CGFloat = if placedAbove {
                min(visible.maxY - fitting.height - 6.0, lockedAnchor.maxY + 6.0)
            } else {
                max(visible.minY + 6.0, lockedAnchor.minY - fitting.height - 6.0)
            }
            origin = NSPoint(x: round(x), y: round(y))
        } else {
            let effectiveAnchor = resolveSessionAnchor(incomingCaret: caretRect, wasVisible: wasVisible)
            let (computedOrigin, placedAbove) = Self.anchoredOrigin(
                size: fitting,
                caretRect: effectiveAnchor,
                lockedPlacedAbove: wasVisible ? sessionPlacedAbove : nil
            )
            sessionAnchorCaret = effectiveAnchor
            sessionPlacedAbove = placedAbove
            lastAnchorScreenFrame = Self.screen(for: effectiveAnchor.origin)?.frame
            origin = computedOrigin
        }

        // Grow outward around the content rect so the glass edge lands where the anchor math put it.
        let targetFrame = NSRect(
            x: origin.x - bleed,
            y: origin.y - bleed,
            width: fitting.width + bleed * 2,
            height: fitting.height + bleed * 2
        )
        refreshWindowShadow()
        if !wasVisible || abs(previousFrame.origin.x - targetFrame.origin.x) > 0.5
            || abs(previousFrame.origin.y - targetFrame.origin.y) > 0.5
            || abs(previousFrame.size.width - targetFrame.size.width) > 0.5
            || abs(previousFrame.size.height - targetFrame.size.height) > 0.5
        {
            self.setFrame(targetFrame, display: true)
        } else {
            self.contentView?.needsDisplay = true
        }
        lastBleedInset = bleed

        // Position the unified sliding selection pill directly behind the active candidate cell.
        self.contentView?.layoutSubtreeIfNeeded()
        var pendingPillFrame: NSRect?
        if let selectedCell = selectedCellView {
            pendingPillFrame = selectedCell.convert(selectedCell.bounds, to: contentStage)
        } else {
            selectionPillHost.hidePill()
        }

        if !wasVisible {
            self.orderFrontRegardless()
        }
        CATransaction.commit()

        if let pillFrame = pendingPillFrame {
            let isFullCapsule = isCompactAppleCapsule
                && cornerStyle.cellRadius >= floor(lockedCellHeight / 2) - 0.5
            selectionPillHost.glide(
                to: pillFrame,
                cornerRadius: cornerStyle.cellRadius,
                fullCapsule: isFullCapsule,
                theme: theme,
                appearance: self.effectiveAppearance,
                animated: shouldSlideSelection,
                reduceMotion: reduceMotion
            )
        }
    }

    public func hide() {
        sessionAnchorCaret = nil
        sessionPlacedAbove = nil
        lastAnchorScreenFrame = nil
        lastRenderedSnapshot = nil
        selectedCellView = nil
        renderedCells.removeAll(keepingCapacity: true)
        selectionPillHost.hidePill()
        if self.isVisible {
            self.orderOut(nil)
        }
    }

    /// Stabilizes the vertical caret anchor across consecutive keystrokes within the same
    /// composition session so 1-14pt client `lineHeightRectangle` jitter never makes the panel hop.
    private func resolveSessionAnchor(incomingCaret: NSRect, wasVisible: Bool) -> NSRect {
        guard wasVisible, let locked = sessionAnchorCaret else {
            return incomingCaret
        }
        let incomingScreenFrame = Self.screen(for: incomingCaret.origin)?.frame
        if let prevScreen = lastAnchorScreenFrame, let newScreen = incomingScreenFrame, prevScreen != newScreen {
            // User moved across monitors: adopt the new monitor's caret.
            sessionPlacedAbove = nil
            return incomingCaret
        }
        let dy = abs(incomingCaret.minY - locked.minY)
        let dx = abs(incomingCaret.minX - locked.minX)
        // True line wrap or focus jump (> 16pt vertically or > 260pt horizontally — including
        // Google Docs moving its hidden composition iframe from browser top-left onto the canvas
        // caret, GitHub #45): re-anchor smoothly and recompute above/below placement.
        if dy > 16.0 || dx > 260.0 {
            sessionPlacedAbove = nil
            return incomingCaret
        }
        // Same composition line: keep locked vertical baseline (`minY` & `height`) rock-steady and
        // keep horizontal anchor left-pinned to the start of the active preedit.
        return locked
    }

    // MARK: - 1. Ghost Completion Pill (`一路 Tab`)

    private func buildGhostCompletionPill(ghostText: String, fontSize: CGFloat, cellHeight: CGFloat) -> NSView {
        let container = ClickableActionView(hoverEnabled: true) { [weak self] in
            self?.onSelectCandidate?(0)
        }
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 8
        row.translatesAutoresizingMaskIntoConstraints = false

        let iconBadge = makeTagBadge(text: "⇥ 联想", accent: true)
        let textLabel = NSTextField(labelWithString: ghostText)
        textLabel.font = NSFont.systemFont(ofSize: fontSize, weight: .medium)
        textLabel.textColor = theme.primaryText

        let hintLabel = NSTextField(labelWithString: "Tab 补全 · Esc 忽略")
        hintLabel.font = NSFont.systemFont(ofSize: 11, weight: .regular)
        hintLabel.textColor = theme.tertiaryText

        row.addArrangedSubview(iconBadge)
        row.addArrangedSubview(textLabel)
        row.addArrangedSubview(hintLabel)

        container.addSubview(row)
        NSLayoutConstraint.activate([
            container.heightAnchor.constraint(equalToConstant: cellHeight),
            row.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: 4),
            row.trailingAnchor.constraint(equalTo: container.trailingAnchor, constant: -4),
            row.centerYAnchor.constraint(equalTo: container.centerYAnchor)
        ])
        return container
    }

    // MARK: - 2. Compact 1x5 Candidate Bar

    private func makeHairlineDivider(vertical: Bool, length: CGFloat) -> NSView {
        let line = NSView()
        line.wantsLayer = true
        line.translatesAutoresizingMaskIntoConstraints = false
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            line.layer?.backgroundColor = theme.dividerColor.cgColor
        }
        if vertical {
            NSLayoutConstraint.activate([
                line.widthAnchor.constraint(equalToConstant: 1.0),
                line.heightAnchor.constraint(equalToConstant: max(10.0, length))
            ])
        } else {
            NSLayoutConstraint.activate([
                line.heightAnchor.constraint(equalToConstant: 1.0)
            ])
        }
        return line
    }

    private func buildCompactBar(response: ChimeResponse, fontSize: CGFloat, cellHeight: CGFloat) {
        let isVertical = response.candidate_layout == "vertical"
        let bar = NSStackView()
        bar.orientation = isVertical ? .vertical : .horizontal
        bar.alignment = isVertical ? .width : .centerY
        bar.spacing = isVertical
            ? (theme.usesAppleNativeChrome ? 2.0 : 4.0)
            : theme.compactItemSpacing

        for (idx, item) in response.candidates.enumerated() {
            let isSelected = idx == response.highlighted_index
            let pill = buildCandidateCell(
                clickIndex: idx,
                displayNumber: idx + 1,
                item: item,
                isSelected: isSelected,
                fontSize: fontSize,
                fixedWidth: nil,
                fixedHeight: cellHeight,
                fullWidth: isVertical
            )
            bar.addArrangedSubview(pill)
        }

        if response.total_pages > 1 {
            if !isVertical && theme.usesAppleNativeChrome {
                let trailingGap = NSView()
                trailingGap.translatesAutoresizingMaskIntoConstraints = false
                trailingGap.widthAnchor.constraint(equalToConstant: 4.0).isActive = true
                bar.addArrangedSubview(trailingGap)
                bar.addArrangedSubview(
                    makeHairlineDivider(vertical: true, length: round(cellHeight * 0.68))
                )
            } else if isVertical && theme.usesAppleNativeChrome {
                bar.addArrangedSubview(makeHairlineDivider(vertical: false, length: 0))
            }

            let controls = NSStackView()
            controls.orientation = .horizontal
            controls.alignment = .centerY
            controls.spacing = 4
            controls.translatesAutoresizingMaskIntoConstraints = false
            controls.heightAnchor.constraint(equalToConstant: isVertical ? max(22.0, cellHeight - 4.0) : cellHeight).isActive = true

            if isVertical {
                let leftSpacer = NSView()
                leftSpacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
                controls.addArrangedSubview(leftSpacer)
            }

            let isFullCapsule = cornerStyle.cellRadius >= floor(cellHeight / 2) - 0.5
            let expandBtn = buildSmallButton(
                title: "⌄",
                tooltip: "按下键 ↓ 展开 5×5 候选面板",
                symbolName: "chevron.down",
                symbolPointSize: theme.usesAppleNativeChrome ? max(11.5, round(fontSize * 0.74)) : 11,
                symbolTint: theme.chevronTint,
                transparentNormal: theme.usesAppleNativeChrome,
                horizontalPadding: theme.usesAppleNativeChrome && !isVertical ? 9.0 : 6.0,
                customCornerRadius: theme.usesAppleNativeChrome && !isVertical ? cornerStyle.cellRadius : nil,
                circularCornerCurve: theme.usesAppleNativeChrome && !isVertical && isFullCapsule,
                fixedHeight: theme.usesAppleNativeChrome && !isVertical ? cellHeight : nil
            ) { [weak self] in
                self?.onToggleGrid?()
            }
            controls.addArrangedSubview(expandBtn)

            if isVertical {
                let rightSpacer = NSView()
                rightSpacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
                controls.addArrangedSubview(rightSpacer)
            }

            bar.addArrangedSubview(controls)
        }
        rootStack.addArrangedSubview(bar)
    }

    // MARK: - 3. Doubao-style 5x5 Expanded Grid

    private func buildExpandedGrid(
        response: ChimeResponse,
        fontSize: CGFloat,
        cellHeight: CGFloat,
        maxScreenWidth: CGFloat
    ) {
        let header = NSStackView()
        header.orientation = .horizontal
        header.alignment = .centerY
        header.spacing = 8

        let preeditLabel = NSTextField(labelWithString: response.preedit_text)
        preeditLabel.font = NSFont.monospacedSystemFont(ofSize: min(24, max(12, fontSize - 3)), weight: .medium)
        preeditLabel.textColor = theme.secondaryText
        header.addArrangedSubview(preeditLabel)

        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        header.addArrangedSubview(spacer)

        if response.total_pages > 1 {
            let pageText = "\(response.page_index + 1)/\(response.total_pages)  (-/= 翻页)"
            let pageBadge = NSTextField(labelWithString: pageText)
            pageBadge.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
            pageBadge.textColor = theme.tertiaryText
            header.addArrangedSubview(pageBadge)
        }

        let modeBtn = buildSmallButton(
            title: response.inline_english_mode ? "英" : "中",
            tooltip: "点击或按 Shift 切换中英文输入模式"
        ) { [weak self] in
            self?.onToggleEnglish?()
        }
        header.addArrangedSubview(modeBtn)

        let punctBtn = buildSmallButton(
            title: response.chinese_punctuation ? "中。" : "英.",
            tooltip: "点击或按 Ctrl+. 切换中英文标点"
        ) { [weak self] in
            self?.onTogglePunctuation?()
        }
        header.addArrangedSubview(punctBtn)

        let collapseBtn = buildSmallButton(
            title: "⌃ 收起",
            tooltip: "按上键 ↑ 或 Esc 收起面板"
        ) { [weak self] in
            self?.onToggleGrid?()
        }
        header.addArrangedSubview(collapseBtn)

        let gridStack = NSStackView()
        gridStack.orientation = .vertical
        gridStack.alignment = .width
        gridStack.spacing = 6
        gridStack.translatesAutoresizingMaskIntoConstraints = false

        gridStack.addArrangedSubview(header)
        header.widthAnchor.constraint(equalTo: gridStack.widthAnchor).isActive = true

        let candidates = response.candidates
        let activeRow = response.highlighted_index / 5
        let totalRows = (candidates.count + 4) / 5
        // Cap per-cell width to the active monitor's visible width so 32–48 pt fonts on laptop
        // or split screens never overflow off-screen (GitHub #97).
        let maxGridInnerWidth = max(480.0, maxScreenWidth - 64.0)
        let maxUniformCellWidth = floor((maxGridInnerWidth - 24.0) / 5.0)
        let gridCellMinWidth = min(max(96.0, ceil(fontSize * 5.2)), maxUniformCellWidth)
        let compactRowMinWidth = min(max(72.0, ceil(fontSize * 3.5)), maxUniformCellWidth)
        let maxLongCellWidth = floor(maxGridInnerWidth * 0.54)
        let horizontalInset = max(7.0, round(fontSize * 0.45))

        for r in 0..<min(5, totalRows) {
            let rowSliceEnd = min(candidates.count, (r + 1) * 5)
            let rowHasLongCell = (r * 5..<rowSliceEnd).contains { idx in
                let num: Int? = (r == activeRow) ? (idx - r * 5 + 1) : nil
                let attr = formatCandidate(
                    displayNumber: num,
                    item: candidates[idx],
                    isSelected: idx == response.highlighted_index,
                    fontSize: fontSize
                )
                return ceil(attr.size().width) + horizontalInset * 2.0 > gridCellMinWidth
            }

            let rowStack = NSStackView()
            rowStack.orientation = .horizontal
            rowStack.alignment = .centerY
            // Uniform short rows (single chars / 2–4 char words) use `.fillEqually` for a crisp
            // 5-column rhythm; rows containing a multi-word sentence (`1. 审计结果出来告诉我`)
            // use `.fill` so the sentence gets its full single-line width without wrapping or
            // vertical clipping while short siblings sit cleanly beside it.
            rowStack.distribution = rowHasLongCell ? .fill : .fillEqually
            rowStack.spacing = 6
            rowStack.translatesAutoresizingMaskIntoConstraints = false

            var firstShortCell: NSView?
            for c in 0..<5 {
                let idx = r * 5 + c
                if idx < candidates.count {
                    let isSelected = idx == response.highlighted_index
                    let numberBadge: Int? = (r == activeRow) ? (c + 1) : nil
                    let isLongItem = rowHasLongCell && (candidates[idx].text.count >= 4)
                    let cell = buildCandidateCell(
                        clickIndex: idx,
                        displayNumber: numberBadge,
                        item: candidates[idx],
                        isSelected: isSelected,
                        fontSize: fontSize,
                        fixedWidth: rowHasLongCell ? compactRowMinWidth : gridCellMinWidth,
                        maxWidth: isLongItem ? maxLongCellWidth : maxUniformCellWidth,
                        fixedHeight: cellHeight,
                        prioritizeFullWidth: isLongItem
                    )
                    rowStack.addArrangedSubview(cell)
                    if rowHasLongCell && !isLongItem {
                        if let anchor = firstShortCell {
                            cell.widthAnchor.constraint(equalTo: anchor.widthAnchor).isActive = true
                        } else {
                            firstShortCell = cell
                        }
                    }
                } else {
                    let empty = NSView()
                    empty.translatesAutoresizingMaskIntoConstraints = false
                    NSLayoutConstraint.activate([
                        empty.widthAnchor.constraint(
                            greaterThanOrEqualToConstant: rowHasLongCell ? compactRowMinWidth : gridCellMinWidth
                        ),
                        empty.heightAnchor.constraint(equalToConstant: cellHeight)
                    ])
                    rowStack.addArrangedSubview(empty)
                    if rowHasLongCell {
                        if let anchor = firstShortCell {
                            empty.widthAnchor.constraint(equalTo: anchor.widthAnchor).isActive = true
                        } else {
                            firstShortCell = empty
                        }
                    }
                }
            }
            gridStack.addArrangedSubview(rowStack)
            rowStack.widthAnchor.constraint(equalTo: gridStack.widthAnchor).isActive = true
        }
        gridStack.widthAnchor.constraint(lessThanOrEqualToConstant: maxGridInnerWidth).isActive = true
        rootStack.addArrangedSubview(gridStack)
    }

    // MARK: - Helpers

    private func buildCandidateCell(
        clickIndex: Int,
        displayNumber: Int?,
        item: ChimeCandidate,
        isSelected: Bool,
        fontSize: CGFloat,
        fixedWidth: CGFloat?,
        maxWidth: CGFloat? = nil,
        fixedHeight: CGFloat,
        prioritizeFullWidth: Bool = false,
        fullWidth: Bool = false
    ) -> NSView {
        // Selected cell leaves its own normal background transparent because `selectionPillView`
        // renders the sliding selection pill directly behind it.
        let baseBg: NSColor = isSelected ? .clear : theme.normalBackground
        let hoverBg: NSColor = isSelected
            ? (theme.usesAppleNativeChrome
                ? NSColor.black.withAlphaComponent(0.10)
                : theme.selectedHoverBackground.withAlphaComponent(0.35))
            : theme.normalHoverBackground
        let container = ClickableCandidateView(
            candidateIndex: clickIndex,
            normalColor: baseBg,
            hoverColor: hoverBg
        ) { [weak self] clickedIdx in
            self?.onSelectCandidate?(clickedIdx)
        }
        let isFullCapsule = theme.usesAppleNativeChrome
            && !fullWidth
            && cornerStyle.cellRadius >= floor(fixedHeight / 2) - 0.5
        container.wantsLayer = true
        cornerStyle.applyCell(to: container.layer, fullCapsule: isFullCapsule)
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            container.layer?.backgroundColor = baseBg.cgColor
        }
        if isSelected {
            selectedCellView = container
        }

        let label = NSTextField(
            labelWithAttributedString: formatCandidate(
                displayNumber: displayNumber,
                item: item,
                isSelected: isSelected,
                fontSize: fontSize
            )
        )
        // Enforce single-line truncation via `maximumNumberOfLines = 1` WITHOUT setting
        // `usesSingleLineMode = true` or `cell?.wraps = false`, which switch AppKit's
        // `NSTextFieldCell` into legacy single-line measurement that inflates bottom descent on
        // mixed Latin+CJK `NSAttributedString` and shifts glyphs upward inside fixed-height pills.
        label.maximumNumberOfLines = 1
        label.lineBreakMode = .byTruncatingTail
        label.cell?.truncatesLastVisibleLine = true
        label.translatesAutoresizingMaskIntoConstraints = false
        if prioritizeFullWidth {
            label.setContentCompressionResistancePriority(.required, for: .horizontal)
            label.setContentHuggingPriority(.defaultHigh, for: .horizontal)
            container.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        } else if fixedWidth != nil {
            container.setContentHuggingPriority(.defaultLow, for: .horizontal)
        }
        container.addSubview(label)
        renderedCells.append((cell: container, label: label, item: item, displayNumber: displayNumber))

        let horizontalInset = max(7.0, round(fontSize * theme.candidateHorizontalInsetScale))
        let trailingConstraint: NSLayoutConstraint = if fullWidth {
            label.trailingAnchor.constraint(lessThanOrEqualTo: container.trailingAnchor, constant: -horizontalInset)
        } else {
            label.trailingAnchor.constraint(equalTo: container.trailingAnchor, constant: -horizontalInset)
        }
        var constraints = [
            container.heightAnchor.constraint(equalToConstant: fixedHeight),
            label.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: horizontalInset),
            trailingConstraint,
            label.centerYAnchor.constraint(equalTo: container.centerYAnchor)
        ]
        if let fixedWidth {
            constraints.append(container.widthAnchor.constraint(greaterThanOrEqualToConstant: fixedWidth))
        } else if fullWidth {
            constraints.append(container.widthAnchor.constraint(greaterThanOrEqualToConstant: max(124.0, ceil(fontSize * 7.5))))
        }
        if let maxWidth {
            constraints.append(container.widthAnchor.constraint(lessThanOrEqualToConstant: maxWidth))
        }
        NSLayoutConstraint.activate(constraints)
        return container
    }

    private func formatCandidate(
        displayNumber: Int?,
        item: ChimeCandidate,
        isSelected: Bool,
        fontSize: CGFloat
    ) -> NSAttributedString {
        let result = NSMutableAttributedString()
        let idxSize = max(10, round(fontSize * theme.indexFontScale))
        if let num = displayNumber {
            var indexAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedDigitSystemFont(ofSize: idxSize, weight: theme.indexFontWeight),
                .foregroundColor: isSelected ? theme.selectedIndexText : theme.unselectedIndexText
            ]
            if theme.usesAppleNativeChrome {
                indexAttrs[.baselineOffset] = theme.indexBaselineLift(fontSize: fontSize)
            }
            result.append(NSAttributedString(string: "\(num)", attributes: indexAttrs))

            var sepAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedDigitSystemFont(ofSize: idxSize, weight: theme.indexFontWeight),
                .foregroundColor: isSelected ? theme.selectedIndexText : theme.unselectedIndexText
            ]
            if theme.usesAppleNativeChrome {
                sepAttrs[.kern] = 1.5
            }
            result.append(NSAttributedString(string: theme.indexSeparator, attributes: sepAttrs))
        }

        var wordAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: fontSize, weight: isSelected ? theme.selectedWordWeight : .regular),
            .foregroundColor: isSelected ? theme.selectedPrimaryText : theme.primaryText
        ]
        if item.kind == "TypoCorrected" {
            wordAttrs[.underlineStyle] = NSUnderlineStyle.patternDot.rawValue | NSUnderlineStyle.single.rawValue
            wordAttrs[.underlineColor] = NSColor.systemOrange
        }
        result.append(NSAttributedString(string: item.text, attributes: wordAttrs))

        if item.kind == "Completion" {
            let tabAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: max(11, round(fontSize * 0.72)), weight: .medium),
                .foregroundColor: isSelected ? theme.selectedIndexText : theme.accentColor
            ]
            result.append(NSAttributedString(string: " ⇥", attributes: tabAttrs))
        }
        return result
    }

    private func makeTagBadge(text: String, accent: Bool) -> NSView {
        let box = NSView()
        box.wantsLayer = true
        cornerStyle.applyBadge(to: box.layer)
        let badgeColor = accent ? theme.accentColor : theme.secondaryText
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            box.layer?.backgroundColor = badgeColor.withAlphaComponent(0.16).cgColor
        }
        box.translatesAutoresizingMaskIntoConstraints = false

        let lbl = NSTextField(labelWithString: text)
        lbl.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        lbl.textColor = badgeColor
        lbl.translatesAutoresizingMaskIntoConstraints = false
        box.addSubview(lbl)
        NSLayoutConstraint.activate([
            lbl.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: 5),
            lbl.trailingAnchor.constraint(equalTo: box.trailingAnchor, constant: -5),
            lbl.topAnchor.constraint(equalTo: box.topAnchor, constant: 2),
            lbl.bottomAnchor.constraint(equalTo: box.bottomAnchor, constant: -2)
        ])
        return box
    }

    /// `symbolName` renders an SF Symbol instead of a title. The `⌄` glyph sits 3.73pt off its em-box
    /// center at 11pt, so a text label can never look centered; `chevron.down` has a tight 12x8 box.
    private func buildSmallButton(
        title: String,
        tooltip: String,
        symbolName: String? = nil,
        symbolPointSize: CGFloat = 11,
        symbolTint: NSColor? = nil,
        transparentNormal: Bool = false,
        horizontalPadding: CGFloat = 6,
        customCornerRadius: CGFloat? = nil,
        circularCornerCurve: Bool = false,
        fixedHeight: CGFloat? = nil,
        action: @escaping () -> Void
    ) -> NSView {
        let normalBg: NSColor = transparentNormal ? .clear : theme.normalHoverBackground
        let hoverBg: NSColor = transparentNormal
            ? theme.normalHoverBackground
            : NSColor.quaternaryLabelColor.withAlphaComponent(0.32)
        let btn = ClickableActionView(
            hoverEnabled: true,
            normalColor: normalBg,
            hoverColor: hoverBg,
            onClick: action
        )
        btn.toolTip = tooltip
        btn.wantsLayer = true
        if let customCornerRadius {
            btn.layer?.cornerRadius = customCornerRadius
            btn.layer?.cornerCurve = circularCornerCurve ? .circular : .continuous
        } else {
            cornerStyle.applyBadge(to: btn.layer)
        }
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            btn.layer?.backgroundColor = normalBg.cgColor
        }

        let font = NSFont.systemFont(ofSize: 11, weight: .medium)
        let content: NSView
        var extraConstraints: [NSLayoutConstraint] = []
        if let symbolName {
            let icon = NSImageView()
            icon.image = NSImage(systemSymbolName: symbolName, accessibilityDescription: title)?
                .withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: symbolPointSize, weight: .medium))
            icon.contentTintColor = symbolTint ?? theme.secondaryText
            // A symbol's intrinsic height is the image, not the font, so borrow a text label's height.
            let probe = NSTextField(labelWithString: title)
            probe.font = font
            // Read the probe as a constant: a constraint to a detached view dangles once ARC frees it.
            extraConstraints.append(
                icon.heightAnchor.constraint(equalToConstant: ceil(max(probe.intrinsicContentSize.height, symbolPointSize + 2)))
            )
            content = icon
        } else {
            let lbl = NSTextField(labelWithString: title)
            lbl.font = font
            lbl.textColor = symbolTint ?? theme.secondaryText
            content = lbl
        }
        content.translatesAutoresizingMaskIntoConstraints = false
        btn.addSubview(content)
        var layoutConstraints = extraConstraints + [
            content.leadingAnchor.constraint(equalTo: btn.leadingAnchor, constant: horizontalPadding),
            content.trailingAnchor.constraint(equalTo: btn.trailingAnchor, constant: -horizontalPadding)
        ]
        if let fixedHeight {
            layoutConstraints.append(btn.heightAnchor.constraint(equalToConstant: fixedHeight))
            layoutConstraints.append(content.centerYAnchor.constraint(equalTo: btn.centerYAnchor))
        } else {
            // Top/bottom (not centerY) give the button its height; a symbol centers itself inside.
            layoutConstraints.append(content.topAnchor.constraint(equalTo: btn.topAnchor, constant: 3))
            layoutConstraints.append(content.bottomAnchor.constraint(equalTo: btn.bottomAnchor, constant: -3))
        }
        NSLayoutConstraint.activate(layoutConstraints)
        return btn
    }

    fileprivate static func screen(for point: NSPoint) -> NSScreen? {
        NSScreen.screens.first(where: { NSMouseInRect(point, $0.frame, false) }) ?? NSScreen.main
    }

    fileprivate static func anchoredOrigin(
        size: NSSize,
        caretRect: NSRect,
        lockedPlacedAbove: Bool?
    ) -> (NSPoint, Bool) {
        let screen = screen(for: caretRect.origin)
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)

        var x = caretRect.minX
        if x + size.width > visible.maxX - 8.0 {
            x = visible.maxX - size.width - 8.0
        }
        if x < visible.minX + 8.0 {
            x = visible.minX + 8.0
        }

        let belowY = caretRect.minY - size.height - 6.0
        let aboveY = caretRect.maxY + 6.0

        let placedAbove: Bool
        if let locked = lockedPlacedAbove {
            // Respect locked orientation unless the panel would physically clip off-screen
            // (e.g. expanding from compact bar to 5x5 grid near the bottom edge).
            if locked {
                placedAbove = (aboveY + size.height <= visible.maxY - 4.0) || (belowY < visible.minY + 4.0)
            } else {
                placedAbove = belowY < visible.minY + 4.0 && (aboveY + size.height <= visible.maxY - 4.0)
            }
        } else {
            placedAbove = belowY < visible.minY + 4.0
        }

        var y = placedAbove ? aboveY : belowY
        if y + size.height > visible.maxY - 4.0 {
            y = visible.maxY - size.height - 4.0
        }
        if y < visible.minY + 4.0 {
            y = visible.minY + 4.0
        }
        return (NSPoint(x: round(x), y: round(y)), placedAbove)
    }

    fileprivate static func clampedOrigin(size: NSSize, caretRect: NSRect) -> NSPoint {
        anchoredOrigin(size: size, caretRect: caretRect, lockedPlacedAbove: nil).0
    }
}

/// Non-activating Sogou/Doubao-style status HUD pill (`中` / `En` / `中。` / `英.`) shown briefly
/// near the caret when switching mode via `Shift` or `Ctrl+.`.
///
/// Guarantees single-instance, zero-jump presentation: if a toast is already visible and a rapid
/// follow-up toggle arrives, it updates in place without jumping to a second screen location.
@MainActor
public final class StatusToastPanel: NSPanel {
    public static let shared = StatusToastPanel()

    private let backdrop = PanelBackdrop(appearance: PanelAppearance(usesHUDMaterial: true))
    private let labelHost = NSView()
    private let label = NSTextField(labelWithString: "中")
    private var labelPadding: [NSLayoutConstraint] = []
    private var dismissTask: Task<Void, Never>?
    private var theme: CandidateThemePalette = .system
    private var chromeAppearance: PanelAppearance = PanelAppearance(usesHUDMaterial: true)

    public func applyTheme(id: String) {
        self.theme = CandidateThemePalette.resolve(id)
        refreshChromeColors()
    }

    /// Follows the candidate panel's material, radius and padding so the pill never drifts into a
    /// different visual language from the bar it belongs to.
    public func applyAppearance(_ config: ChimeConfigDTO) {
        var next = CandidateAppearance.make(from: config)
        next.usesHUDMaterial = true
        chromeAppearance = next
        backdrop.update(next)
        applyLabelPadding()
    }

    private func refreshChromeColors() {
        backdrop.applyChromeColors(tint: theme.panelTint, border: theme.borderColor)
        label.textColor = theme.primaryText
    }

    private func applyLabelPadding() {
        // Order matches construction: [leading, trailing, top, bottom].
        guard labelPadding.count == 4 else { return }
        let hPad = max(chromeAppearance.paddingH, 9)
        let vPad = max(chromeAppearance.paddingV, 5)
        labelPadding[0].constant = hPad
        labelPadding[1].constant = -hPad
        labelPadding[2].constant = vPad
        labelPadding[3].constant = -vPad
    }

    private init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 46, height: 32),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        self.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.popUpMenuWindow)) + 2)
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = true
        self.ignoresMouseEvents = true
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        label.font = NSFont.systemFont(ofSize: 14, weight: .semibold)
        label.textColor = theme.primaryText
        label.alignment = .center
        label.translatesAutoresizingMaskIntoConstraints = false

        labelHost.translatesAutoresizingMaskIntoConstraints = false
        labelHost.addSubview(label)
        labelPadding = [
            label.leadingAnchor.constraint(equalTo: labelHost.leadingAnchor, constant: chromeAppearance.paddingH),
            label.trailingAnchor.constraint(equalTo: labelHost.trailingAnchor, constant: -chromeAppearance.paddingH),
            label.topAnchor.constraint(equalTo: labelHost.topAnchor, constant: chromeAppearance.paddingV),
            label.bottomAnchor.constraint(equalTo: labelHost.bottomAnchor, constant: -chromeAppearance.paddingV)
        ]
        NSLayoutConstraint.activate(labelPadding)

        // The backdrop owns the tint overlay; only the label host is ours.
        backdrop.install(contentHost: labelHost)
        // Never touch the container's autoresizing: it must track the window frame or content stops resizing.
        self.contentView = backdrop.container
        refreshChromeColors()
    }

    override public var canBecomeKey: Bool { false }
    override public var canBecomeMain: Bool { false }

    public func show(badge: String, caretRect: NSRect) {
        dismissTask?.cancel()

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        refreshChromeColors()
        label.stringValue = badge
        labelHost.layoutSubtreeIfNeeded()
        let rawFitting = labelHost.fittingSize
        let fitting = NSSize(width: ceil(rawFitting.width), height: ceil(rawFitting.height))
        let origin = CandidatePanel.clampedOrigin(size: fitting, caretRect: caretRect)
        // Grow outward around the content rect, as `CandidatePanel.update` does, so the pill stays put.
        let bleed = backdrop.bleedInset
        hasShadow = backdrop.shouldSuppressWindowShadow ? false : chromeAppearance.shadowEnabled
        self.alphaValue = 1.0
        self.setFrame(
            NSRect(
                x: origin.x - bleed,
                y: origin.y - bleed,
                width: fitting.width + bleed * 2,
                height: fitting.height + bleed * 2
            ),
            display: true
        )
        self.orderFrontRegardless()
        CATransaction.commit()

        dismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(600))
            guard !Task.isCancelled, let self else { return }
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.14
                self.animator().alphaValue = 0.0
            }, completionHandler: { [weak self] in
                Task { @MainActor [weak self] in
                    guard let self, self.alphaValue < 0.05 else { return }
                    self.orderOut(nil)
                }
            })
        }
    }

    public func hide() {
        dismissTask?.cancel()
        if self.isVisible {
            self.orderOut(nil)
        }
    }
}

@MainActor
private final class ClickableCandidateView: NSView {
    private let candidateIndex: Int
    private var normalColor: NSColor
    private var hoverColor: NSColor
    private let onClick: (Int) -> Void

    init(
        candidateIndex: Int,
        normalColor: NSColor,
        hoverColor: NSColor,
        onClick: @escaping (Int) -> Void
    ) {
        self.candidateIndex = candidateIndex
        self.normalColor = normalColor
        self.hoverColor = hoverColor
        self.onClick = onClick
        super.init(frame: .zero)
        self.translatesAutoresizingMaskIntoConstraints = false
    }

    func updateColors(normal: NSColor, hover: NSColor) {
        self.normalColor = normal
        self.hoverColor = hover
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            self.layer?.backgroundColor = normal.cgColor
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        for area in trackingAreas {
            removeTrackingArea(area)
        }
        addTrackingArea(NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        ))
    }

    override func mouseEntered(with event: NSEvent) {
        layer?.backgroundColor = hoverColor.cgColor
    }

    override func mouseExited(with event: NSEvent) {
        layer?.backgroundColor = normalColor.cgColor
    }

    override func mouseDown(with event: NSEvent) {
        onClick(candidateIndex)
    }
}

@MainActor
private final class ClickableActionView: NSView {
    private let hoverEnabled: Bool
    private let normalColor: NSColor
    private let hoverColor: NSColor
    private let onClick: () -> Void

    init(
        hoverEnabled: Bool = false,
        normalColor: NSColor = NSColor.quaternaryLabelColor.withAlphaComponent(0.18),
        hoverColor: NSColor = NSColor.quaternaryLabelColor.withAlphaComponent(0.32),
        onClick: @escaping () -> Void
    ) {
        self.hoverEnabled = hoverEnabled
        self.normalColor = normalColor
        self.hoverColor = hoverColor
        self.onClick = onClick
        super.init(frame: .zero)
        self.translatesAutoresizingMaskIntoConstraints = false
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        guard hoverEnabled else { return }
        for area in trackingAreas {
            removeTrackingArea(area)
        }
        addTrackingArea(NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        ))
    }

    override func mouseEntered(with event: NSEvent) {
        guard hoverEnabled else { return }
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            layer?.backgroundColor = hoverColor.cgColor
        }
    }

    override func mouseExited(with event: NSEvent) {
        guard hoverEnabled else { return }
        self.effectiveAppearance.performAsCurrentDrawingAppearance {
            layer?.backgroundColor = normalColor.cgColor
        }
    }

    override func mouseDown(with event: NSEvent) {
        onClick()
    }
}

/// Pure-`CALayer` 120Hz Liquid Glass selection droplet host pinned directly beneath `rootStack`.
///
/// Uses a centered (`anchorPoint = (0.5, 0.5)`) shadow-bearing `pillLayer` with a clipped
/// flat-colored `surfaceLayer` so arrow-key navigation glides with organic stretch, lens lift,
/// and mid-flight momentum continuity while keeping pure flat Apple accent blue.
@MainActor
private final class LiquidSelectionPillHostView: NSView {
    private let pillLayer = CALayer()
    private let surfaceLayer = CALayer()
    private var isPillVisible = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.masksToBounds = false

        pillLayer.anchorPoint = CGPoint(x: 0.5, y: 0.5)
        pillLayer.masksToBounds = false
        pillLayer.isHidden = true

        surfaceLayer.anchorPoint = CGPoint(x: 0.5, y: 0.5)
        surfaceLayer.masksToBounds = true

        pillLayer.addSublayer(surfaceLayer)
        layer?.addSublayer(pillLayer)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func hidePill() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        pillLayer.removeAllAnimations()
        surfaceLayer.removeAllAnimations()
        pillLayer.isHidden = true
        isPillVisible = false
        CATransaction.commit()
    }

    func glide(
        to targetFrame: NSRect,
        cornerRadius: CGFloat,
        fullCapsule: Bool,
        theme: CandidateThemePalette,
        appearance: NSAppearance,
        animated: Bool,
        reduceMotion: Bool
    ) {
        let shouldAnimate = animated && !reduceMotion && isPillVisible && !pillLayer.isHidden
        let targetCenter = CGPoint(x: targetFrame.midX, y: targetFrame.midY)
        let targetBounds = CGRect(origin: .zero, size: targetFrame.size)
        let targetSurfaceCenter = CGPoint(x: targetBounds.width * 0.5, y: targetBounds.height * 0.5)

        let fromPillPres = pillLayer.presentation() ?? pillLayer
        let fromPos = fromPillPres.position
        let fromBounds = fromPillPres.bounds
        let fromSurfacePres = surfaceLayer.presentation() ?? surfaceLayer
        let fromSurfacePos = fromSurfacePres.position
        let fromSurfaceBounds = fromSurfacePres.bounds

        let curve: CALayerCornerCurve = fullCapsule ? .circular : .continuous

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        appearance.performAsCurrentDrawingAppearance {
            surfaceLayer.backgroundColor = theme.selectedBackground.cgColor
            if theme.usesAppleNativeChrome {
                surfaceLayer.borderWidth = 0.5
                surfaceLayer.borderColor = NSColor.white.withAlphaComponent(0.24).cgColor
                pillLayer.shadowColor = theme.selectedBackground.cgColor
                pillLayer.shadowOpacity = 0.22
                pillLayer.shadowRadius = 5.0
                pillLayer.shadowOffset = .zero
            } else {
                surfaceLayer.borderWidth = 0
                surfaceLayer.borderColor = nil
                pillLayer.shadowOpacity = 0.0
            }
        }

        surfaceLayer.cornerRadius = cornerRadius
        surfaceLayer.cornerCurve = curve
        pillLayer.cornerRadius = cornerRadius
        pillLayer.cornerCurve = curve

        pillLayer.isHidden = false
        isPillVisible = true
        pillLayer.position = targetCenter
        pillLayer.bounds = targetBounds
        pillLayer.transform = CATransform3DIdentity
        surfaceLayer.position = targetSurfaceCenter
        surfaceLayer.bounds = targetBounds

        if !shouldAnimate {
            pillLayer.removeAllAnimations()
            surfaceLayer.removeAllAnimations()
        }
        CATransaction.commit()

        guard shouldAnimate else { return }

        // 1. Silky fluid position spring (organic deceleration + mid-flight momentum continuity).
        let posSpring = CASpringAnimation(keyPath: "position")
        posSpring.mass = 1.0
        posSpring.stiffness = 260.0
        posSpring.damping = 22.5
        posSpring.initialVelocity = 0.0
        posSpring.fromValue = NSValue(point: fromPos)
        posSpring.toValue = NSValue(point: targetCenter)
        posSpring.duration = posSpring.settlingDuration
        posSpring.fillMode = .backwards
        pillLayer.add(posSpring, forKey: "chimeLiquidPos")

        // 2. Slightly softer bounds spring so pill width flows smoothly into destination word length.
        let boundsSpring = CASpringAnimation(keyPath: "bounds")
        boundsSpring.mass = 1.0
        boundsSpring.stiffness = 235.0
        boundsSpring.damping = 21.0
        boundsSpring.initialVelocity = 0.0
        boundsSpring.fromValue = NSValue(rect: fromBounds)
        boundsSpring.toValue = NSValue(rect: targetBounds)
        boundsSpring.duration = boundsSpring.settlingDuration
        boundsSpring.fillMode = .backwards
        pillLayer.add(boundsSpring, forKey: "chimeLiquidBounds")

        let surfBoundsAnim = CASpringAnimation(keyPath: "bounds")
        surfBoundsAnim.mass = 1.0
        surfBoundsAnim.stiffness = 235.0
        surfBoundsAnim.damping = 21.0
        surfBoundsAnim.fromValue = NSValue(rect: fromSurfaceBounds)
        surfBoundsAnim.toValue = NSValue(rect: targetBounds)
        surfBoundsAnim.duration = surfBoundsAnim.settlingDuration
        surfBoundsAnim.fillMode = .backwards
        surfaceLayer.add(surfBoundsAnim, forKey: "chimeSurfaceBounds")

        let surfPosAnim = CASpringAnimation(keyPath: "position")
        surfPosAnim.mass = 1.0
        surfPosAnim.stiffness = 235.0
        surfPosAnim.damping = 21.0
        surfPosAnim.fromValue = NSValue(point: fromSurfacePos)
        surfPosAnim.toValue = NSValue(point: targetSurfaceCenter)
        surfPosAnim.duration = surfPosAnim.settlingDuration
        surfPosAnim.fillMode = .backwards
        surfaceLayer.add(surfPosAnim, forKey: "chimeSurfacePos")

        // 3. Liquid droplet stretch along the travel axis + subtle optical glass lens lift.
        let dx = targetCenter.x - fromPos.x
        let dy = targetCenter.y - fromPos.y
        let dist = hypot(dx, dy)
        if dist > 4.0 {
            let stretchX: CGFloat
            let liftY: CGFloat
            if abs(dx) >= abs(dy) {
                stretchX = 1.0 + min(0.15, dist / 280.0)
                liftY = 1.035
            } else {
                stretchX = 1.025
                liftY = 1.0 + min(0.13, dist / 240.0)
            }
            let morphAnim = CAKeyframeAnimation(keyPath: "transform")
            morphAnim.values = [
                NSValue(caTransform3D: CATransform3DIdentity),
                NSValue(caTransform3D: CATransform3DMakeScale(stretchX, liftY, 1.0)),
                NSValue(caTransform3D: CATransform3DMakeScale(0.985, 0.992, 1.0)),
                NSValue(caTransform3D: CATransform3DIdentity)
            ]
            morphAnim.keyTimes = [0.0, 0.28, 0.68, 1.0]
            morphAnim.timingFunctions = [
                CAMediaTimingFunction(name: .easeOut),
                CAMediaTimingFunction(name: .easeInEaseOut),
                CAMediaTimingFunction(name: .easeOut)
            ]
            morphAnim.duration = 0.28
            pillLayer.add(morphAnim, forKey: "chimeLiquidMorph")
        }
    }
}
