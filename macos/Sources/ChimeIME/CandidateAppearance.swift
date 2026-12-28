import AppKit

/// Maps the flat `ChimeConfigDTO` fields onto the typed values `PanelBackdrop` consumes.
///
/// Kept out of `CandidatePanel.swift` so the mapping has one home instead of being duplicated
/// across the panel and the mode HUD, which must never drift into different visual languages.
enum CandidateAppearance {
    /// Badge and small-button heights are fixed by the shipped chrome, and the concentric rule
    /// derives the badge radius from how far it sits inside the panel edge.
    static let badgeHeight: CGFloat = 20

    static func make(from config: ChimeConfigDTO) -> PanelAppearance {
        PanelAppearance(
            material: CandidateMaterialKind(rawValue: config.candidate_material) ?? .vibrancy,
            panelRadius: CGFloat(config.candidate_panel_radius),
            paddingV: CGFloat(config.candidate_padding_v),
            paddingH: CGFloat(config.candidate_padding_h)
        )
    }

    /// 高度预算恒为 height/2：1.5287 是沿边肩部，不是高度。详见 docs/candidate-corner-geometry.md
    static func clampedRadius(_ radius: CGFloat, height: CGFloat) -> CGFloat {
        guard height.isFinite else {
            if height == .infinity, radius.isFinite {
                return max(0, radius)
            }
            return 0
        }
        let cap = max(0, floor(height / 2))
        guard radius.isFinite else {
            return radius == .infinity ? cap : 0
        }
        return min(max(0, radius), cap)
    }

    static func cellHeight(fontSize: CGFloat) -> CGFloat {
        ceil(fontSize * 1.48) + 8.0
    }

    /// Sleeker even-height row for Apple's macOS 26/27 Liquid Glass full-capsule horizontal bar
    /// (e.g. 15 pt -> 24 pt, 16 pt -> 26 pt, 20 pt -> 32 pt).
    static func cellHeight(fontSize: CGFloat, compactAppleCapsule: Bool) -> CGFloat {
        guard compactAppleCapsule else { return cellHeight(fontSize: fontSize) }
        let raw = ceil(fontSize * 1.32) + 4.0
        return Int(raw) % 2 == 0 ? raw : raw + 1.0
    }

    /// Applies the Apple Native Liquid Glass capsule chrome preset (`theme`, `material`,
    /// concentric `panel_radius` and `padding_v`/`padding_h`) while preserving the user's
    /// chosen `candidate_font_size`, `page_size`, and `candidate_layout`.
    static func applyAppleNativePreset(to config: inout ChimeConfigDTO, glassSupported: Bool) {
        config.candidate_theme = "apple_native"
        config.candidate_material = glassSupported ? "glass" : "vibrancy"
        if config.candidate_layout == "vertical" {
            config.candidate_padding_v = 4.0
            config.candidate_padding_h = 4.0
            config.candidate_panel_radius = 14.0
        } else {
            config.candidate_padding_v = 3.0
            config.candidate_padding_h = 3.0
            let fontSize = CGFloat(min(48, max(13, config.candidate_font_size)))
            let cellH = cellHeight(fontSize: fontSize, compactAppleCapsule: true)
            config.candidate_panel_radius = Double(clampedRadius(24, height: cellH + 6.0))
        }
    }

    /// 圆角唯一解析入口，宿主与预览共用，内层由夹取后的面板半径派生。详见 docs/candidate-corner-geometry.md
    static func cornerStyle(
        panelRadius: CGFloat,
        paddingV: CGFloat,
        cellHeight: CGFloat,
        continuous: Bool
    ) -> CornerStyle {
        let safePadV = paddingV.isFinite ? paddingV : 0
        let safeCellH = cellHeight.isFinite ? cellHeight : 0
        let resolvedPanel = clampedRadius(panelRadius, height: safeCellH + safePadV * 2)
        let badgeInset = safePadV + (safeCellH - badgeHeight) / 2
        return CornerStyle(
            panelRadius: resolvedPanel,
            cellRadius: clampedRadius(resolvedPanel - safePadV, height: safeCellH),
            badgeRadius: clampedRadius(resolvedPanel - badgeInset, height: badgeHeight),
            continuous: continuous
        )
    }
}

/// 面板与内层的圆角几何；`panelRadius` 是夹取后的值，预览借此与宿主同绘三条弧。
struct CornerStyle {
    let panelRadius: CGFloat
    let cellRadius: CGFloat
    let badgeRadius: CGFloat
    let continuous: Bool

    static let fallback = CornerStyle(panelRadius: 11, cellRadius: 6, badgeRadius: 5, continuous: true)

    func applyCell(to layer: CALayer?, fullCapsule: Bool = false) {
        guard let layer else { return }
        layer.cornerRadius = cellRadius
        layer.cornerCurve = (fullCapsule || !continuous) ? .circular : .continuous
    }

    func applyBadge(to layer: CALayer?) {
        guard let layer else { return }
        layer.cornerRadius = badgeRadius
        layer.cornerCurve = continuous ? .continuous : .circular
    }
}
