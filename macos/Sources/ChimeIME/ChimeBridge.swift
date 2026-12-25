import AppKit
import ApplicationServices
import Carbon
import CChimeFFI
import CoreGraphics
import CoreText
import Foundation
import InputMethodKit
import IOKit.hidsystem
import os

#if DEBUG
private let capsLockLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "caps_lock")
#endif

/// C-ABI wake trampoline called from the background Metal GPU worker thread as soon as an
/// asynchronous Route-A, rerank, or ghost result is pushed (`clade:RFC-64` M4.2).
private func chimeAsyncWakeTrampoline(_: UnsafeMutableRawPointer?) {
    DispatchQueue.main.async {
        MainActor.assumeIsolated {
            ChimeEngineBridge.shared.handleAsyncWakeFromWorker()
        }
    }
}

/// Decoded candidate item returned across the narrow C-ABI boundary.
public struct ChimeCandidate: Decodable, Sendable, Equatable {
    public let text: String
    public let score: Float
    public let kind: String
    public let consumed_bytes: Int
}

/// Verified personal acoustic/spelling confusion mapping (`clade:RFC-121`).
public struct ChimePersonalConfusionDTO: Codable, Sendable, Equatable, Identifiable {
    public var id: String { slip_norm }
    public let slip_norm: String
    public let slip_raw: String
    public let canonical: String
    public let context_tags: String
    public let confirm_count: UInt32
    public let confidence: Float
    public let source: String
    public let last_seen_secs: UInt64
    public let enabled: Bool
}

/// Transparent daily evolution report returned by the `RFC-121` Nightly Personalization Flywheel.
public struct ChimeDailyEvolutionReportDTO: Codable, Sendable, Equatable, Identifiable {
    public var id: UInt64 { created_secs }
    public let day_key: String
    public let created_secs: UInt64
    public let mined_edits: Int
    public let new_entities: Int
    public let confusion_added: Int
    public let confusion_confirmed: Int
    public let llm_reviewed: Bool
    public let llm_discovered_phrases: [String]
    public let reranker_trained: Bool
    public let reranker_pairs: Int
    public let lora_trained: Bool
    public let lora_steps: Int
    public let lora_loss_before: Float
    public let lora_loss_after: Float
    public let canary_passed: Bool
    public let canary_score: String
    public let personal_gain: Float
    public let promoted: Bool
    public let rejection_reason: String?
    public let highlights: [String]
}

/// Snapshot combining recent daily evolution reports and personal confusion entries for Settings.
public struct ChimeEvolutionStatusDTO: Codable, Sendable, Equatable {
    public let reports: [ChimeDailyEvolutionReportDTO]
    public let confusions: [ChimePersonalConfusionDTO]
}

/// Synchronous keystroke response snapshot (< 2ms hot path).
public struct ChimeResponse: Decodable, Sendable, Equatable {
    public let handled: Bool
    public let committed_text: String
    public let preedit_text: String
    public let candidates: [ChimeCandidate]
    public let highlighted_index: Int
    public let page_index: Int
    public let total_pages: Int
    public let inline_english_mode: Bool
    public let chinese_punctuation: Bool
    public let grid_expanded: Bool
    public let ghost_text: String
    public let candidate_layout: String
    public let candidate_font_size: Int
    public let show_status_toast: Bool
    public let replace_prev_chars: Int
    public let toast_override: String
    public let generation_id: UInt64

    enum CodingKeys: String, CodingKey {
        case handled
        case committed_text
        case preedit_text
        case candidates
        case highlighted_index
        case page_index
        case total_pages
        case inline_english_mode
        case chinese_punctuation
        case grid_expanded
        case ghost_text
        case candidate_layout
        case candidate_font_size
        case show_status_toast
        case replace_prev_chars
        case toast_override
        case generation_id
    }

    public init(
        handled: Bool,
        committed_text: String,
        preedit_text: String,
        candidates: [ChimeCandidate],
        highlighted_index: Int,
        page_index: Int,
        total_pages: Int,
        inline_english_mode: Bool,
        chinese_punctuation: Bool,
        grid_expanded: Bool,
        ghost_text: String,
        candidate_layout: String,
        candidate_font_size: Int = 15,
        show_status_toast: Bool = true,
        replace_prev_chars: Int = 0,
        toast_override: String = "",
        generation_id: UInt64
    ) {
        self.handled = handled
        self.committed_text = committed_text
        self.preedit_text = preedit_text
        self.candidates = candidates
        self.highlighted_index = highlighted_index
        self.page_index = page_index
        self.total_pages = total_pages
        self.inline_english_mode = inline_english_mode
        self.chinese_punctuation = chinese_punctuation
        self.grid_expanded = grid_expanded
        self.ghost_text = ghost_text
        self.candidate_layout = candidate_layout
        self.candidate_font_size = candidate_font_size
        self.show_status_toast = show_status_toast
        self.replace_prev_chars = replace_prev_chars
        self.toast_override = toast_override
        self.generation_id = generation_id
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.handled = try c.decode(Bool.self, forKey: .handled)
        self.committed_text = try c.decode(String.self, forKey: .committed_text)
        self.preedit_text = try c.decode(String.self, forKey: .preedit_text)
        self.candidates = try c.decode([ChimeCandidate].self, forKey: .candidates)
        self.highlighted_index = try c.decode(Int.self, forKey: .highlighted_index)
        self.page_index = try c.decode(Int.self, forKey: .page_index)
        self.total_pages = try c.decode(Int.self, forKey: .total_pages)
        self.inline_english_mode = try c.decode(Bool.self, forKey: .inline_english_mode)
        self.chinese_punctuation = try c.decode(Bool.self, forKey: .chinese_punctuation)
        self.grid_expanded = try c.decode(Bool.self, forKey: .grid_expanded)
        self.ghost_text = try c.decode(String.self, forKey: .ghost_text)
        self.candidate_layout = try c.decode(String.self, forKey: .candidate_layout)
        self.candidate_font_size = (try? c.decode(Int.self, forKey: .candidate_font_size)) ?? 15
        self.show_status_toast = (try? c.decode(Bool.self, forKey: .show_status_toast)) ?? true
        self.replace_prev_chars = (try? c.decode(Int.self, forKey: .replace_prev_chars)) ?? 0
        self.toast_override = (try? c.decode(String.self, forKey: .toast_override)) ?? ""
        self.generation_id = try c.decode(UInt64.self, forKey: .generation_id)
    }

    public static let unhandled = ChimeResponse(
        handled: false,
        committed_text: "",
        preedit_text: "",
        candidates: [],
        highlighted_index: 0,
        page_index: 0,
        total_pages: 0,
        inline_english_mode: false,
        chinese_punctuation: true,
        grid_expanded: false,
        ghost_text: "",
        candidate_layout: "horizontal",
        candidate_font_size: 15,
        show_status_toast: true,
        generation_id: 0
    )
}

/// Fuzzy Pinyin configuration mirrored for SwiftUI Settings binding.
public struct ChimeFuzzyDTO: Codable, Sendable, Equatable {
    public var z_zh: Bool
    public var c_ch: Bool
    public var s_sh: Bool
    public var n_l: Bool
    public var f_h: Bool
    public var r_l: Bool
    public var an_ang: Bool
    public var en_eng: Bool
    public var in_ing: Bool
    public var ian_iang: Bool
    public var uan_uang: Bool
    public var ue_ve: Bool
    public var fuzzy_penalty: Float

    public static let `default` = ChimeFuzzyDTO(
        z_zh: false, c_ch: false, s_sh: false, n_l: false, f_h: false, r_l: false,
        an_ang: false, en_eng: false, in_ing: false, ian_iang: false, uan_uang: false,
        ue_ve: true,
        fuzzy_penalty: 0.52
    )

    public init(
        z_zh: Bool, c_ch: Bool, s_sh: Bool, n_l: Bool, f_h: Bool, r_l: Bool,
        an_ang: Bool, en_eng: Bool, in_ing: Bool, ian_iang: Bool, uan_uang: Bool,
        ue_ve: Bool = true,
        fuzzy_penalty: Float = 0.52
    ) {
        self.z_zh = z_zh
        self.c_ch = c_ch
        self.s_sh = s_sh
        self.n_l = n_l
        self.f_h = f_h
        self.r_l = r_l
        self.an_ang = an_ang
        self.en_eng = en_eng
        self.in_ing = in_ing
        self.ian_iang = ian_iang
        self.uan_uang = uan_uang
        self.ue_ve = ue_ve
        self.fuzzy_penalty = fuzzy_penalty
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.z_zh = try c.decodeIfPresent(Bool.self, forKey: .z_zh) ?? false
        self.c_ch = try c.decodeIfPresent(Bool.self, forKey: .c_ch) ?? false
        self.s_sh = try c.decodeIfPresent(Bool.self, forKey: .s_sh) ?? false
        self.n_l = try c.decodeIfPresent(Bool.self, forKey: .n_l) ?? false
        self.f_h = try c.decodeIfPresent(Bool.self, forKey: .f_h) ?? false
        self.r_l = try c.decodeIfPresent(Bool.self, forKey: .r_l) ?? false
        self.an_ang = try c.decodeIfPresent(Bool.self, forKey: .an_ang) ?? false
        self.en_eng = try c.decodeIfPresent(Bool.self, forKey: .en_eng) ?? false
        self.in_ing = try c.decodeIfPresent(Bool.self, forKey: .in_ing) ?? false
        self.ian_iang = try c.decodeIfPresent(Bool.self, forKey: .ian_iang) ?? false
        self.uan_uang = try c.decodeIfPresent(Bool.self, forKey: .uan_uang) ?? false
        self.ue_ve = try c.decodeIfPresent(Bool.self, forKey: .ue_ve) ?? true
        self.fuzzy_penalty = try c.decodeIfPresent(Float.self, forKey: .fuzzy_penalty) ?? 0.52
    }
}

/// Offline MLX hold-to-talk voice dictation settings (`[voice]` in `config.toml`).
public struct ChimeVoiceConfigDTO: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var hotkey: String
    public var trigger_mode: String
    public var live_preview: Bool
    public var context_biasing: Bool
    public var max_record_secs: UInt64
    public var output_style: String
    public var custom_fillers: String
    public var debug_mode: Bool
    public var allow_clipboard_fallback: Bool
    public var auto_unload_idle: Bool
    public var idle_unload_minutes: UInt64

    /// Effective worker idle exit timeout in seconds (`0` = stay resident forever).
    public var effectiveIdleTimeoutSecs: UInt64 {
        guard auto_unload_idle else { return 0 }
        return min(1440, max(1, idle_unload_minutes)) * 60
    }

    public static let `default` = ChimeVoiceConfigDTO(
        enabled: false,
        hotkey: "right_option",
        trigger_mode: "hold",
        live_preview: true,
        context_biasing: true,
        max_record_secs: 600,
        output_style: "light_clean",
        custom_fillers: "",
        debug_mode: false,
        allow_clipboard_fallback: false,
        auto_unload_idle: false,
        idle_unload_minutes: 5
    )

    public init(
        enabled: Bool = false,
        hotkey: String = "right_option",
        trigger_mode: String = "hold",
        live_preview: Bool = true,
        context_biasing: Bool = true,
        max_record_secs: UInt64 = 600,
        output_style: String = "light_clean",
        custom_fillers: String = "",
        debug_mode: Bool = false,
        allow_clipboard_fallback: Bool = false,
        auto_unload_idle: Bool = false,
        idle_unload_minutes: UInt64 = 5
    ) {
        self.enabled = enabled
        self.hotkey = hotkey
        self.trigger_mode = trigger_mode
        self.live_preview = live_preview
        self.context_biasing = context_biasing
        self.max_record_secs = max_record_secs
        self.output_style = output_style
        self.custom_fillers = custom_fillers
        self.debug_mode = debug_mode
        self.allow_clipboard_fallback = allow_clipboard_fallback
        self.auto_unload_idle = auto_unload_idle
        self.idle_unload_minutes = idle_unload_minutes
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Self.default
        self.enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? d.enabled
        self.hotkey = try c.decodeIfPresent(String.self, forKey: .hotkey) ?? d.hotkey
        self.trigger_mode = try c.decodeIfPresent(String.self, forKey: .trigger_mode) ?? d.trigger_mode
        self.live_preview = try c.decodeIfPresent(Bool.self, forKey: .live_preview) ?? d.live_preview
        self.context_biasing = try c.decodeIfPresent(Bool.self, forKey: .context_biasing) ?? d.context_biasing
        self.max_record_secs = try c.decodeIfPresent(UInt64.self, forKey: .max_record_secs) ?? d.max_record_secs
        self.output_style = try c.decodeIfPresent(String.self, forKey: .output_style) ?? d.output_style
        self.custom_fillers = try c.decodeIfPresent(String.self, forKey: .custom_fillers) ?? d.custom_fillers
        self.debug_mode = try c.decodeIfPresent(Bool.self, forKey: .debug_mode) ?? d.debug_mode
        self.allow_clipboard_fallback = try c.decodeIfPresent(Bool.self, forKey: .allow_clipboard_fallback) ?? d.allow_clipboard_fallback
        self.auto_unload_idle = try c.decodeIfPresent(Bool.self, forKey: .auto_unload_idle) ?? d.auto_unload_idle
        self.idle_unload_minutes = try c.decodeIfPresent(UInt64.self, forKey: .idle_unload_minutes) ?? d.idle_unload_minutes
    }
}

/// Full engine configuration mirrored for SwiftUI Settings binding.
public struct ChimeConfigDTO: Codable, Sendable, Equatable {
    public var scheme: String
    public var fuzzy: ChimeFuzzyDTO
    public var pangu_spacing: Bool
    public var chinese_punctuation: Bool
    public var english_toggle_key: String
    public var shift_commit_mode: String
    public var reset_to_chinese_on_activate: Bool
    public var uppercase_triggers_english: Bool
    public var english_auto_correct: Bool
    public var show_status_toast: Bool
    public var show_menu_bar_en_badge: Bool
    public var menu_bar_en_icon: String
    public var menu_bar_en_custom_text: String
    public var minus_equal_paging: Bool
    public var bracket_paging: Bool
    public var comma_period_paging: Bool
    public var semicolon_apostrophe_select: Bool
    public var record_training_samples: Bool
    public var anti_jitter_ms: UInt64
    public var page_size: Int
    public var candidate_font_size: Int
    public var candidate_layout: String
    public var candidate_theme: String
    public var candidate_material: String
    public var candidate_panel_radius: Double
    public var candidate_padding_v: Double
    public var candidate_padding_h: Double
    public var auto_check_updates: Bool
    public var network_proxy: String
    public var date_time_shortcuts: Bool
    public var single_letter_shortcuts: Bool
    public var emoji_suggestions: Bool
    public var kaomoji_suggestions: Bool
    public var suppress_emoji_in_ide: Bool
    public var tier2_enabled: Bool
    public var tier2_model_dir: String
    public var tier2_margin_threshold: Double
    public var tier2_alpha: Double
    public var neural_ghost_tab: Bool
    public var smart_punct_ghost: Bool
    public var normalize_variants: Bool
    public var voice: ChimeVoiceConfigDTO

    public static let `default` = ChimeConfigDTO(
        scheme: "full",
        fuzzy: .default,
        pangu_spacing: true,
        chinese_punctuation: true,
        english_toggle_key: "both_shift",
        shift_commit_mode: "commit_and_toggle",
        reset_to_chinese_on_activate: false,
        uppercase_triggers_english: true,
        english_auto_correct: true,
        show_status_toast: true,
        show_menu_bar_en_badge: true,
        menu_bar_en_icon: "boxed_ying",
        menu_bar_en_custom_text: "英",
        minus_equal_paging: true,
        bracket_paging: false,
        comma_period_paging: false,
        semicolon_apostrophe_select: false,
        record_training_samples: false,
        anti_jitter_ms: 60,
        page_size: 5,
        candidate_font_size: 15,
        candidate_layout: "horizontal",
        candidate_theme: "system",
        candidate_material: "vibrancy",
        candidate_panel_radius: 11.0,
        candidate_padding_v: 7.0,
        candidate_padding_h: 10.0,
        auto_check_updates: true,
        network_proxy: "",
        date_time_shortcuts: true,
        single_letter_shortcuts: false,
        emoji_suggestions: true,
        kaomoji_suggestions: true,
        suppress_emoji_in_ide: false,
        tier2_enabled: false,
        tier2_model_dir: "",
        tier2_margin_threshold: 2.2,
        tier2_alpha: 0.45,
        neural_ghost_tab: true,
        smart_punct_ghost: true,
        normalize_variants: true,
        voice: .default
    )

    public init(
        scheme: String,
        fuzzy: ChimeFuzzyDTO,
        pangu_spacing: Bool,
        chinese_punctuation: Bool,
        english_toggle_key: String,
        shift_commit_mode: String,
        reset_to_chinese_on_activate: Bool = false,
        uppercase_triggers_english: Bool,
        english_auto_correct: Bool,
        show_status_toast: Bool,
        show_menu_bar_en_badge: Bool = true,
        menu_bar_en_icon: String = "boxed_ying",
        menu_bar_en_custom_text: String = "英",
        minus_equal_paging: Bool,
        bracket_paging: Bool,
        comma_period_paging: Bool,
        semicolon_apostrophe_select: Bool,
        record_training_samples: Bool,
        anti_jitter_ms: UInt64,
        page_size: Int,
        candidate_font_size: Int,
        candidate_layout: String,
        candidate_theme: String = "system",
        candidate_material: String = "vibrancy",
        candidate_panel_radius: Double = 11.0,
        candidate_padding_v: Double = 7.0,
        candidate_padding_h: Double = 10.0,
        auto_check_updates: Bool,
        network_proxy: String = "",
        date_time_shortcuts: Bool = true,
        single_letter_shortcuts: Bool = false,
        emoji_suggestions: Bool,
        kaomoji_suggestions: Bool,
        suppress_emoji_in_ide: Bool,
        tier2_enabled: Bool = false,
        tier2_model_dir: String = "",
        tier2_margin_threshold: Double = 2.2,
        tier2_alpha: Double = 0.45,
        neural_ghost_tab: Bool = true,
        smart_punct_ghost: Bool = true,
        normalize_variants: Bool = true,
        voice: ChimeVoiceConfigDTO = .default
    ) {
        self.scheme = scheme
        self.fuzzy = fuzzy
        self.pangu_spacing = pangu_spacing
        self.chinese_punctuation = chinese_punctuation
        self.english_toggle_key = english_toggle_key
        self.shift_commit_mode = shift_commit_mode
        self.reset_to_chinese_on_activate = reset_to_chinese_on_activate
        self.uppercase_triggers_english = uppercase_triggers_english
        self.english_auto_correct = english_auto_correct
        self.show_status_toast = show_status_toast
        self.show_menu_bar_en_badge = show_menu_bar_en_badge
        self.menu_bar_en_icon = menu_bar_en_icon
        self.menu_bar_en_custom_text = menu_bar_en_custom_text
        self.minus_equal_paging = minus_equal_paging
        self.bracket_paging = bracket_paging
        self.comma_period_paging = comma_period_paging
        self.semicolon_apostrophe_select = semicolon_apostrophe_select
        self.record_training_samples = record_training_samples
        self.anti_jitter_ms = anti_jitter_ms
        self.page_size = page_size
        self.candidate_font_size = candidate_font_size
        self.candidate_layout = candidate_layout
        self.candidate_theme = candidate_theme
        self.candidate_material = candidate_material
        self.candidate_panel_radius = candidate_panel_radius
        self.candidate_padding_v = candidate_padding_v
        self.candidate_padding_h = candidate_padding_h
        self.auto_check_updates = auto_check_updates
        self.network_proxy = network_proxy
        self.date_time_shortcuts = date_time_shortcuts
        self.single_letter_shortcuts = single_letter_shortcuts
        self.emoji_suggestions = emoji_suggestions
        self.kaomoji_suggestions = kaomoji_suggestions
        self.suppress_emoji_in_ide = suppress_emoji_in_ide
        self.tier2_enabled = tier2_enabled
        self.tier2_model_dir = tier2_model_dir
        self.tier2_margin_threshold = tier2_margin_threshold
        self.tier2_alpha = tier2_alpha
        self.neural_ghost_tab = neural_ghost_tab
        self.smart_punct_ghost = smart_punct_ghost
        self.normalize_variants = normalize_variants
        self.voice = voice
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.scheme = try c.decodeIfPresent(String.self, forKey: .scheme) ?? "full"
        self.fuzzy = try c.decodeIfPresent(ChimeFuzzyDTO.self, forKey: .fuzzy) ?? .default
        self.pangu_spacing = try c.decodeIfPresent(Bool.self, forKey: .pangu_spacing) ?? true
        self.chinese_punctuation = try c.decodeIfPresent(Bool.self, forKey: .chinese_punctuation) ?? true
        self.english_toggle_key = try c.decodeIfPresent(String.self, forKey: .english_toggle_key) ?? "both_shift"
        self.shift_commit_mode = try c.decodeIfPresent(String.self, forKey: .shift_commit_mode) ?? "commit_and_toggle"
        self.reset_to_chinese_on_activate = try c.decodeIfPresent(Bool.self, forKey: .reset_to_chinese_on_activate) ?? false
        self.uppercase_triggers_english = try c.decodeIfPresent(Bool.self, forKey: .uppercase_triggers_english) ?? true
        self.english_auto_correct = try c.decodeIfPresent(Bool.self, forKey: .english_auto_correct) ?? true
        self.show_status_toast = try c.decodeIfPresent(Bool.self, forKey: .show_status_toast) ?? true
        self.show_menu_bar_en_badge = try c.decodeIfPresent(Bool.self, forKey: .show_menu_bar_en_badge) ?? true
        self.menu_bar_en_icon = try c.decodeIfPresent(String.self, forKey: .menu_bar_en_icon) ?? "boxed_ying"
        self.menu_bar_en_custom_text = try c.decodeIfPresent(String.self, forKey: .menu_bar_en_custom_text) ?? "英"
        self.minus_equal_paging = try c.decodeIfPresent(Bool.self, forKey: .minus_equal_paging) ?? true
        self.bracket_paging = try c.decodeIfPresent(Bool.self, forKey: .bracket_paging) ?? false
        self.comma_period_paging = try c.decodeIfPresent(Bool.self, forKey: .comma_period_paging) ?? false
        self.semicolon_apostrophe_select = try c.decodeIfPresent(Bool.self, forKey: .semicolon_apostrophe_select) ?? false
        self.record_training_samples = try c.decodeIfPresent(Bool.self, forKey: .record_training_samples) ?? false
        self.anti_jitter_ms = try c.decodeIfPresent(UInt64.self, forKey: .anti_jitter_ms) ?? 60
        self.page_size = try c.decodeIfPresent(Int.self, forKey: .page_size) ?? 5
        self.candidate_font_size = try c.decodeIfPresent(Int.self, forKey: .candidate_font_size) ?? 15
        self.candidate_layout = try c.decodeIfPresent(String.self, forKey: .candidate_layout) ?? "horizontal"
        self.candidate_theme = try c.decodeIfPresent(String.self, forKey: .candidate_theme) ?? "system"
        self.candidate_material = try c.decodeIfPresent(String.self, forKey: .candidate_material) ?? "vibrancy"
        self.candidate_panel_radius = try c.decodeIfPresent(Double.self, forKey: .candidate_panel_radius) ?? 11.0
        self.candidate_padding_v = try c.decodeIfPresent(Double.self, forKey: .candidate_padding_v) ?? 7.0
        self.candidate_padding_h = try c.decodeIfPresent(Double.self, forKey: .candidate_padding_h) ?? 10.0
        self.auto_check_updates = try c.decodeIfPresent(Bool.self, forKey: .auto_check_updates) ?? true
        self.network_proxy = try c.decodeIfPresent(String.self, forKey: .network_proxy) ?? ""
        self.date_time_shortcuts = try c.decodeIfPresent(Bool.self, forKey: .date_time_shortcuts) ?? true
        self.single_letter_shortcuts = try c.decodeIfPresent(Bool.self, forKey: .single_letter_shortcuts) ?? false
        self.emoji_suggestions = try c.decodeIfPresent(Bool.self, forKey: .emoji_suggestions) ?? true
        self.kaomoji_suggestions = try c.decodeIfPresent(Bool.self, forKey: .kaomoji_suggestions) ?? true
        self.suppress_emoji_in_ide = try c.decodeIfPresent(Bool.self, forKey: .suppress_emoji_in_ide) ?? false
        self.tier2_enabled = try c.decodeIfPresent(Bool.self, forKey: .tier2_enabled) ?? false
        self.tier2_model_dir = try c.decodeIfPresent(String.self, forKey: .tier2_model_dir) ?? ""
        self.tier2_margin_threshold = try c.decodeIfPresent(Double.self, forKey: .tier2_margin_threshold) ?? 2.2
        self.tier2_alpha = try c.decodeIfPresent(Double.self, forKey: .tier2_alpha) ?? 0.45
        self.neural_ghost_tab = try c.decodeIfPresent(Bool.self, forKey: .neural_ghost_tab) ?? true
        self.smart_punct_ghost = try c.decodeIfPresent(Bool.self, forKey: .smart_punct_ghost) ?? true
        self.normalize_variants = try c.decodeIfPresent(Bool.self, forKey: .normalize_variants) ?? true
        self.voice = try c.decodeIfPresent(ChimeVoiceConfigDTO.self, forKey: .voice) ?? .default
    }
}

/// Summary of a mounted `.imepack` cartridge reported by `chime_get_status_json`.
public struct ChimeInstalledPackDTO: Decodable, Sendable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let version: String
    public let has_lora: Bool
}

/// Live engine diagnostic metrics displayed in SwiftUI Settings.
public struct ChimeStatusDTO: Decodable, Sendable, Equatable {
    public let scheme: String
    public let pinyin_keys: Int
    public let word_entries: Int
    public let learned_habits: Int
    public let neural_loaded: Bool
    public let tier2_loaded: Bool?
    public let tier2_model_dir: String?
    public let installed_packs: Int?
    public let active_loras: Int?
    public let pack_details: [ChimeInstalledPackDTO]?
}

/// Renders a crisp 16×16pt monochrome template menu bar icon (rounded-squircle outline + centered
/// 1–2 character glyph) matching `menu_icon.pdf` for configurable English-mode status display.
public enum ChimeMenuIconRenderer {
    public static func resolvedCustomGlyph(_ raw: String) -> String {
        let filteredScalars = raw.unicodeScalars.filter { scalar in
            if CharacterSet.controlCharacters.contains(scalar)
                || CharacterSet.whitespacesAndNewlines.contains(scalar)
            {
                return false
            }
            let v = scalar.value
            // Reject zero-width / format chars and Unicode BiDi override/isolate controls.
            if (0x200B...0x200F).contains(v)
                || (0x202A...0x202E).contains(v)
                || (0x2060...0x2069).contains(v)
                || v == 0xFEFF
            {
                return false
            }
            return true
        }
        let cleaned = String(String.UnicodeScalarView(filteredScalars))
        guard !cleaned.isEmpty else { return "英" }
        return String(cleaned.prefix(2))
    }

    public static func makeBadgeImage(glyph: String) -> NSImage {
        let label = resolvedCustomGlyph(glyph)
        let size = NSSize(width: 16, height: 16)
        let image = NSImage(size: size, flipped: false) { _ in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            let black = CGColor(srgbRed: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
            ctx.setStrokeColor(black)
            ctx.setFillColor(black)

            let framePath = CGPath(
                roundedRect: CGRect(x: 1.0, y: 1.0, width: 14.0, height: 14.0),
                cornerWidth: 3.5,
                cornerHeight: 3.5,
                transform: nil
            )
            ctx.addPath(framePath)
            ctx.setLineWidth(1.25)
            ctx.strokePath()

            let fontSize: CGFloat = label.count <= 1 ? 9.4 : 7.2
            let font = NSFont(name: "PingFangSC-Semibold", size: fontSize)
                ?? NSFont.systemFont(ofSize: fontSize, weight: .semibold)
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font,
                .foregroundColor: NSColor.black
            ]
            let attrStr = NSAttributedString(string: label, attributes: attrs)
            let line = CTLineCreateWithAttributedString(attrStr)
            let bounds = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
            if bounds.width > 0 && bounds.height > 0 {
                // Clamp glyph rendering cleanly inside the 11.2×11.2 pt interior safe box so
                // wide 2-character CJK labels never overflow the rounded border.
                let maxInterior: CGFloat = 11.2
                let scale = min(1.0, maxInterior / bounds.width, maxInterior / bounds.height)
                let drawnWidth = bounds.width * scale
                let drawnHeight = bounds.height * scale
                let tx = (16.0 - drawnWidth) / 2.0 - bounds.minX * scale
                let ty = (16.0 - drawnHeight) / 2.0 - bounds.minY * scale
                ctx.saveGState()
                ctx.addPath(framePath)
                ctx.clip()
                ctx.translateBy(x: tx, y: ty)
                ctx.scaleBy(x: scale, y: scale)
                ctx.textMatrix = .identity
                ctx.textPosition = .zero
                CTLineDraw(line, ctx)
                ctx.restoreGState()
            }
            return true
        }
        image.isTemplate = true
        return image
    }
}

/// Zero-permission IOKit bridge for reading and clearing the macOS hardware Caps Lock lock state.
public enum ChimeHardwareCapsLock {
    public static func getLockState() -> Bool? {
        let service = IOServiceGetMatchingService(
            kIOMainPortDefault,
            IOServiceMatching(kIOHIDSystemClass)
        )
        guard service != IO_OBJECT_NULL else { return nil }
        defer { IOObjectRelease(service) }

        var connect: io_connect_t = 0
        guard IOServiceOpen(
            service,
            mach_task_self_,
            UInt32(kIOHIDParamConnectType),
            &connect
        ) == KERN_SUCCESS else {
            return nil
        }
        defer { IOServiceClose(connect) }

        var state = false
        guard IOHIDGetModifierLockState(
            connect,
            Int32(kIOHIDCapsLockState),
            &state
        ) == KERN_SUCCESS else {
            return nil
        }
        return state
    }

    @discardableResult
    public static func setLockState(_ enabled: Bool) -> Bool {
        let service = IOServiceGetMatchingService(
            kIOMainPortDefault,
            IOServiceMatching(kIOHIDSystemClass)
        )
        guard service != IO_OBJECT_NULL else { return false }
        defer { IOObjectRelease(service) }

        var connect: io_connect_t = 0
        guard IOServiceOpen(
            service,
            mach_task_self_,
            UInt32(kIOHIDParamConnectType),
            &connect
        ) == KERN_SUCCESS else {
            return false
        }
        defer { IOServiceClose(connect) }

        return IOHIDSetModifierLockState(
            connect,
            Int32(kIOHIDCapsLockState),
            enabled
        ) == KERN_SUCCESS
    }

    private static let hidutilQueue = DispatchQueue(
        label: "app.tyrchen.chime.hidutil",
        qos: .utility
    )

    /// Executes `/usr/bin/hidutil` directly (no shell) with a bounded timeout to prevent hangs.
    private static func runHidutil(
        arguments: [String],
        timeoutSeconds: TimeInterval = 3.0,
        captureOutput: Bool = false
    ) -> String? {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/hidutil")
        proc.arguments = arguments
        let outPipe: Pipe? = captureOutput ? Pipe() : nil
        proc.standardOutput = outPipe ?? FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        let done = DispatchSemaphore(value: 0)
        proc.terminationHandler = { _ in done.signal() }
        do {
            try proc.run()
        } catch {
            return nil
        }
        if done.wait(timeout: .now() + timeoutSeconds) == .timedOut {
            proc.terminate()
            return nil
        }
        guard proc.terminationStatus == 0 else { return nil }
        guard let outPipe else { return "" }
        let data = outPipe.fileHandleForReading.readDataToEndOfFile()
        return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Parses a non-negative integer delay (ms) from `hidutil property --get CapsLockDelayOverride`.
    public static func parseDelayOverrideMs(_ output: String?) -> Int? {
        guard let output, !output.isEmpty else { return nil }
        for line in output.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if let value = Int(trimmed), (0...200).contains(value) {
                return value
            }
        }
        return nil
    }

    /// Reads the current `CapsLockDelayOverride` value (in ms) if available, then applies `0` on a
    /// dedicated serial queue so concurrent config toggles never race.
    public static func enableZeroDelayOverride(
        onSavedPrevious: (@Sendable (Int) -> Void)? = nil
    ) {
        hidutilQueue.async {
            let prev = parseDelayOverrideMs(
                runHidutil(
                    arguments: ["property", "--matching", "keyboard", "--get", "CapsLockDelayOverride"],
                    timeoutSeconds: 2.0,
                    captureOutput: true
                )
            )
            if let prev, prev > 0 {
                onSavedPrevious?(prev)
            }
            _ = runHidutil(
                arguments: ["property", "--matching", "keyboard", "--set", "{\"CapsLockDelayOverride\":0}"],
                timeoutSeconds: 3.0
            )
        }
    }

    /// Restores macOS's HID Caps Lock activation delay (`CapsLockDelayOverride`, in ms) on the
    /// dedicated serial queue (optionally synchronously with a short timeout during app exit).
    public static func setDelayOverrideMs(_ delayMs: Int, synchronous: Bool = false) {
        let clamped = max(0, min(200, delayMs))
        let payload = "{\"CapsLockDelayOverride\":\(clamped)}"
        let work: @Sendable () -> Void = {
            _ = runHidutil(
                arguments: ["property", "--matching", "keyboard", "--set", payload],
                timeoutSeconds: synchronous ? 1.0 : 3.0
            )
        }
        if synchronous {
            hidutilQueue.sync(execute: work)
        } else {
            hidutilQueue.async(execute: work)
        }
    }
}

/// Outcome of processing a Caps Lock (`.flagsChanged`, `keyCode == 0x39`) transition.
public enum ChimeCapsLockAction: Sendable, Equatable {
    case none
    case toggleLanguageAndClearHardwareLock
    case engagedRealCapsLockDirectly
    case disengagedRealCapsLock
}

/// Pure, unit-testable Caps Lock state machine separating bare Caps Lock Chinese/English toggling
/// from intentional real Caps Lock (`Shift + Caps Lock`) with kernel event-timestamp deduplication,
/// hardware lock verification, and zero Accessibility / Input Monitoring permissions.
public struct ChimeCapsLockToggleState: Sendable {
    public static let eventTimestampDedupWindow: TimeInterval = 0.005
    public static let syntheticSuppressionWindow: TimeInterval = 0.25
    public static let toggleCooldown: TimeInterval = 0.20

    public private(set) var isRealCapsLockLatched: Bool = false
    private var syntheticClearExpiresAt: TimeInterval = 0
    private var lastEventTimestamp: TimeInterval = -1
    private var lastEventCapsOn: Bool?
    private var lastToggleUptime: TimeInterval = -1

    public init() {}

    public mutating func syncExternalCapsLockState(capsOn: Bool) {
        isRealCapsLockLatched = capsOn
    }

    public mutating func reset(initialCapsLockOn: Bool = false) {
        isRealCapsLockLatched = initialCapsLockOn
        syntheticClearExpiresAt = 0
        lastEventTimestamp = -1
        lastEventCapsOn = nil
        lastToggleUptime = -1
    }

    public mutating func processFlagsChanged(
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        eventTimestamp: TimeInterval,
        now: TimeInterval,
        hardwareLockState: Bool? = nil
    ) -> ChimeCapsLockAction {
        guard keyCode == 0x39 else { return .none }
        let capsOn = flags.contains(.capsLock)

        // 1. Deduplicate simultaneous IMK + global/local deliveries using the hardware event
        // timestamp so slow IMK IPC stalls never re-process the same physical event.
        if eventTimestamp > 0
            && lastEventTimestamp > 0
            && abs(eventTimestamp - lastEventTimestamp) < Self.eventTimestampDedupWindow
            && lastEventCapsOn == capsOn
        {
            return .none
        }
        lastEventTimestamp = eventTimestamp
        lastEventCapsOn = capsOn

        // 2. Ignore Command/Control/Option chords.
        if flags.contains(.command) || flags.contains(.control) || flags.contains(.option) {
            return .none
        }

        // 3. `Shift + Caps Lock` explicitly engages/disengages real Caps Lock without toggling language.
        if flags.contains(.shift) {
            isRealCapsLockLatched = capsOn
            syntheticClearExpiresAt = 0
            return capsOn ? .engagedRealCapsLockDirectly : .disengagedRealCapsLock
        }

        // 4. Bare Caps Lock `capsOn == false`: exit real Caps Lock cleanly if latched, otherwise
        // ignore synthetic clear echoes and trailing key-up events.
        if !capsOn {
            if isRealCapsLockLatched {
                isRealCapsLockLatched = false
                return .disengagedRealCapsLock
            }
            if now <= syntheticClearExpiresAt {
                return .none
            }
            return .none
        }

        // 5. Bare Caps Lock `capsOn == true`: ignore stale trailing key-up events when hardware
        // lock is already cleared or within the toggle cooldown.
        if let hw = hardwareLockState, !hw {
            return .none
        }
        if lastToggleUptime >= 0 && (now - lastToggleUptime) < Self.toggleCooldown {
            return .none
        }

        isRealCapsLockLatched = false
        lastToggleUptime = now
        syntheticClearExpiresAt = now + Self.syntheticSuppressionWindow
        return .toggleLanguageAndClearHardwareLock
    }
}

/// Pure, unit-testable policy deciding whether switching input sources back to Chime should
/// automatically restore Chinese mode (GitHub #117).
///
/// Only triggers on an actual input-source transition (`other IME -> Chime`), never on normal
/// window/app focus changes while Chime remained the active input source.
public struct ChimeInputSourceActivationPolicy: Sendable {
    public private(set) var wasChimeSelected: Bool

    public init(initiallySelected: Bool = true) {
        self.wasChimeSelected = initiallySelected
    }

    public mutating func shouldResetToChinese(
        isChimeNowSelected: Bool,
        resetEnabled: Bool,
        isInlineEnglish: Bool
    ) -> Bool {
        let switchedBackToChime = !wasChimeSelected && isChimeNowSelected
        wasChimeSelected = isChimeNowSelected
        return switchedBackToChime && resetEnabled && isInlineEnglish
    }
}

/// Pure, unit-testable modifier-tap state machine for toggling inline Chinese/English mode
/// (`both_shift`, `left_shift`, `right_shift`, `both_control`, `left_control`, `right_control`,
/// `caps_lock`, `none`, GitHub #106).
public struct ChimeModifierToggleState: Sendable {
    private var modifierDownUptime: TimeInterval?
    private var modifierDownSide: UInt16?
    private var keyOrMouseDuringModifier: Bool = false
    /// Tracks whether the target modifier (`Shift` / `Control`) was already held on the prior event,
    /// preventing chord release tails (e.g., `Cmd+Shift+S` where `Cmd` lifts before `Shift`) from
    /// arming a spurious fresh tap.
    private var wasTargetDown: Bool = false
    /// Set whenever another modifier (`Cmd` / `Opt` / `Ctrl`) or key/mouse activity taints the
    /// active modifier hold; cleared only after the target modifier is completely released.
    private var chordTainted: Bool = false
    private var lastProcessedFlagsUptime: TimeInterval = 0
    private var lastProcessedFlagsMask: UInt = 0
    private var lastModeToggleUptime: TimeInterval = 0

    public init() {}

    public mutating func noteNonModifierActivity() {
        keyOrMouseDuringModifier = true
        if wasTargetDown {
            chordTainted = true
            modifierDownUptime = nil
            modifierDownSide = nil
        }
    }

    /// Processes a `.flagsChanged` event and returns `true` when a clean toggle tap occurred.
    public mutating func processFlagsChanged(
        toggleRule: String,
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        now: TimeInterval
    ) -> Bool {
        let rawFlags = flags.rawValue
        let cleanMask = flags.intersection(.deviceIndependentFlagsMask).rawValue
        // Deduplicate if both IMKInputController and global monitor deliver the same event
        // (comparing device-independent flags because IMK IPC often strips low device bits).
        if (now - lastProcessedFlagsUptime) < 0.055 && cleanMask == lastProcessedFlagsMask {
            return false
        }
        lastProcessedFlagsUptime = now
        lastProcessedFlagsMask = cleanMask

        if toggleRule == "none" {
            modifierDownUptime = nil
            modifierDownSide = nil
            wasTargetDown = false
            chordTainted = false
            return false
        }

        if toggleRule == "caps_lock" {
            let hasOtherMod = flags.contains(.command) || flags.contains(.control)
                || flags.contains(.option) || flags.contains(.shift)
            if hasOtherMod {
                keyOrMouseDuringModifier = true
                modifierDownUptime = nil
                return false
            }
            guard keyCode == 0x39 else { return false }
            guard (now - lastModeToggleUptime) >= 0.15 else { return false }
            lastModeToggleUptime = now
            return true
        }

        let isControlRule = toggleRule == "both_control"
            || toggleRule == "left_control"
            || toggleRule == "right_control"

        let targetFlag: NSEvent.ModifierFlags = isControlRule ? .control : .shift
        let hasOtherMod: Bool = if isControlRule {
            flags.contains(.command) || flags.contains(.shift) || flags.contains(.option)
        } else {
            flags.contains(.command) || flags.contains(.control) || flags.contains(.option)
        }
        if hasOtherMod {
            chordTainted = true
            keyOrMouseDuringModifier = true
            modifierDownUptime = nil
            modifierDownSide = nil
            wasTargetDown = flags.contains(targetFlag)
            return false
        }

        let leftKeyCode: UInt16 = isControlRule ? 0x3B : 0x38
        let rightKeyCode: UInt16 = isControlRule ? 0x3E : 0x3C
        // NX_DEVICELCTLKEYMASK = 0x0001, NX_DEVICERCTLKEYMASK = 0x2000
        // NX_DEVICELSHIFTKEYMASK = 0x0002, NX_DEVICERSHIFTKEYMASK = 0x0004
        let leftDeviceMask: UInt = isControlRule ? 0x0001 : 0x0002
        let rightDeviceMask: UInt = isControlRule ? 0x2000 : 0x0004
        let leftRule = isControlRule ? "left_control" : "left_shift"
        let rightRule = isControlRule ? "right_control" : "right_shift"

        let isLeftDeviceBit = (rawFlags & leftDeviceMask) != 0
        let isRightDeviceBit = (rawFlags & rightDeviceMask) != 0
        let targetDown = flags.contains(targetFlag)

        if targetDown {
            // If the target modifier was ALREADY held during a chord (e.g. `Cmd+Shift+S` where
            // `Cmd` releases slightly before `Shift`), or if this `.flagsChanged` originated from
            // a non-target key releasing (`keyCode` != target left/right), never arm a fresh tap!
            let isNonTargetKeyEvent = keyCode != 0
                && keyCode != 0xFFFF
                && keyCode != leftKeyCode
                && keyCode != rightKeyCode
            if wasTargetDown || chordTainted || isNonTargetKeyEvent {
                wasTargetDown = true
                chordTainted = true
                modifierDownUptime = nil
                modifierDownSide = nil
                keyOrMouseDuringModifier = true
                return false
            }

            wasTargetDown = true
            let detectedSide: UInt16 = if keyCode == leftKeyCode || isLeftDeviceBit {
                leftKeyCode
            } else if keyCode == rightKeyCode || isRightDeviceBit {
                rightKeyCode
            } else {
                0
            }
            let allowed: Bool = switch toggleRule {
            case leftRule:
                detectedSide == leftKeyCode
            case rightRule:
                detectedSide == rightKeyCode
            default:
                true
            }
            if allowed {
                modifierDownUptime = now
                modifierDownSide = detectedSide
                keyOrMouseDuringModifier = false
            } else {
                modifierDownUptime = nil
                modifierDownSide = nil
                keyOrMouseDuringModifier = true
                chordTainted = true
            }
            return false
        }

        // Target modifier (and all other modifiers) are now released: always clear press-cycle state
        // so a completed shortcut like `Cmd+S` never blocks a subsequent deliberate Shift tap.
        let downTs = modifierDownUptime
        let prevSide = modifierDownSide ?? 0
        let tainted = chordTainted || keyOrMouseDuringModifier
        wasTargetDown = false
        chordTainted = false
        modifierDownUptime = nil
        modifierDownSide = nil
        keyOrMouseDuringModifier = false

        guard let downTs, !tainted else {
            return false
        }

        if keyCode != 0 && keyCode != 0xFFFF && keyCode != leftKeyCode && keyCode != rightKeyCode {
            return false
        }
        if toggleRule == leftRule && keyCode == rightKeyCode && prevSide != leftKeyCode {
            return false
        }
        if toggleRule == rightRule && keyCode == leftKeyCode && prevSide != rightKeyCode {
            return false
        }

        guard (now - downTs) < 0.35 else { return false }
        // Hard 150ms toggle cooldown prevents double-firing across IMK + GlobalMonitor IPC.
        guard (now - lastModeToggleUptime) >= 0.15 else { return false }
        lastModeToggleUptime = now
        return true
    }
}

/// MainActor-isolated coordinator owning the persistent Rust `ChimeEngineHandle` and lightweight
/// per-controller metadata keyed by `ObjectIdentifier`.
@MainActor
public final class ChimeEngineBridge {
    public static let shared = ChimeEngineBridge()

    private struct ControllerSlot {
        var sessionId: UInt64
        var lastCaretRect: NSRect
        var hasObservedCaret: Bool
        var hadMarkedPreedit: Bool
        var inInlineEnglishWord: Bool
        var surroundingSync: ChimeSurroundingSyncState
        weak var lastClientObject: AnyObject?
    }

    private var handle: OpaquePointer?
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()
    private let signposter = OSSignposter(subsystem: "app.tyrchen.chime", category: "IME")
    private var memoryPressureSource: DispatchSourceMemoryPressure?
    private var slots: [ObjectIdentifier: ControllerSlot] = [:]
    private var pollTasks: [ObjectIdentifier: Task<Void, Never>] = [:]
    public var activeControllerKey: ObjectIdentifier?

    // Engine-wide modifier tap & English mode state (shared across windows like Sogou / Doubao)
    private var cachedConfig: ChimeConfigDTO = .default
    private var inlineEnglishModeGlobal: Bool = false
    private var inputSourcePolicy = ChimeInputSourceActivationPolicy(initiallySelected: true)
    private var modifierToggleState = ChimeModifierToggleState()
    private var capsLockToggleState = ChimeCapsLockToggleState()
    private var capsLockClearSweepTask: Task<Void, Never>?
    private var appliedZeroCapsLockDelay: Bool = false
    private var savedCapsLockDelayMs: Int = 75
    private var cachedBadgeImages: [String: NSImage] = [:]
    private var globalEventMonitor: Any?
    private var localEventMonitor: Any?
    private var enStatusItem: NSStatusItem?

    private init() {
        let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime", isDirectory: true)
            .path ?? ""
        let bundleRes = Bundle.main.resourcePath ?? ""

        self.handle = appSupport.withCString { supCStr in
            bundleRes.withCString { resCStr in
                chime_engine_new_with_dirs(supCStr, resCStr)
            }
        }
        if let handle = self.handle {
            chime_register_async_wake_callback(handle, nil, chimeAsyncWakeTrampoline)
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical],
                queue: .main
            )
            source.setEventHandler { [weak self] in
                guard let self, let h = self.handle else { return }
                chime_engine_memory_warning(h)
            }
            source.resume()
            self.memoryPressureSource = source
        }
        if let cfg = self.getConfig() {
            self.cachedConfig = cfg
            ChimeNetworkProxy.setProxyURL(cfg.network_proxy)
            CandidatePanel.shared.applyTheme(id: cfg.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: cfg.candidate_theme)
            CandidatePanel.shared.applyAppearance(cfg)
            StatusToastPanel.shared.applyAppearance(cfg)
        }

        CandidatePanel.shared.onSelectCandidate = { [weak self] pageRelIdx in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.selectCandidateFromPanel(controllerKey: key, index: pageRelIdx)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }

        CandidatePanel.shared.onToggleGrid = { [weak self] in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.toggleGrid(controllerKey: key)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }

        CandidatePanel.shared.onTogglePunctuation = { [weak self] in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.togglePunctuation(controllerKey: key)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
            if resp.show_status_toast {
                let caret = self.liveCaretOrMouseRect(for: key)
                StatusToastPanel.shared.show(
                    badge: resp.chinese_punctuation ? "中。" : "英.",
                    caretRect: caret
                )
            }
        }

        CandidatePanel.shared.onToggleEnglish = { [weak self] in
            guard let self else { return }
            let resp = self.toggleEnglish(controllerKey: self.activeControllerKey)
            if let key = self.activeControllerKey {
                self.applyResponseToStoredClient(controllerKey: key, resp: resp)
            }
            self.presentModeChangeFeedback(resp: resp, controllerKey: self.activeControllerKey)
        }

        capsLockToggleState.syncExternalCapsLockState(
            capsOn: ChimeHardwareCapsLock.getLockState() ?? false
        )
        if cachedConfig.english_toggle_key == "caps_lock" {
            syncCapsLockDelayOverride(enabled: true)
        }
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.appliedZeroCapsLockDelay else { return }
                let restoreMs = self.savedCapsLockDelayMs
                self.appliedZeroCapsLockDelay = false
                ChimeHardwareCapsLock.setDelayOverrideMs(restoreMs, synchronous: true)
            }
        }
        installGlobalModifierMonitor()
    }

    private func syncCapsLockDelayOverride(enabled: Bool) {
        if enabled && !appliedZeroCapsLockDelay {
            appliedZeroCapsLockDelay = true
            ChimeHardwareCapsLock.enableZeroDelayOverride { [weak self] prevMs in
                Task { @MainActor [weak self] in
                    self?.savedCapsLockDelayMs = prevMs
                }
            }
        } else if !enabled && appliedZeroCapsLockDelay {
            appliedZeroCapsLockDelay = false
            ChimeHardwareCapsLock.setDelayOverrideMs(savedCapsLockDelayMs)
        }
    }

    private func installGlobalModifierMonitor() {
        // `.flagsChanged` and mouse clicks require ZERO Accessibility permission on macOS and catch
        // bare modifier taps reliably even in apps/terminals that do not forward idle `flagsChanged`
        // over `IMKInputSession` IPC. Install both global and local monitors so toggles also work
        // while Chime's own Settings window is frontmost.
        globalEventMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .leftMouseDown, .rightMouseDown]) { [weak self] event in
            let type = event.type
            let input = ChimeKeyInput(event)
            Task { @MainActor [weak self] in
                self?.handleMonitoredEvent(
                    type: type,
                    input: input,
                    source: "global",
                    isCandidatePanelClick: false
                )
            }
        }

        localEventMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .leftMouseDown, .rightMouseDown]) { [weak self] event in
            let type = event.type
            let input = ChimeKeyInput(event)
            let isCandidatePanelClick = (type == .leftMouseDown || type == .rightMouseDown)
                && MainActor.assumeIsolated { event.window === CandidatePanel.shared }
            Task { @MainActor [weak self] in
                self?.handleMonitoredEvent(
                    type: type,
                    input: input,
                    source: "local",
                    isCandidatePanelClick: isCandidatePanelClick
                )
            }
            return event
        }

        DistributedNotificationCenter.default().addObserver(
            forName: NSNotification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.handleTISInputSourceChanged()
            }
        }
    }

    private func handleMonitoredEvent(
        type: NSEvent.EventType,
        input: ChimeKeyInput?,
        source: String,
        isCandidatePanelClick: Bool
    ) {
        if type == .leftMouseDown || type == .rightMouseDown {
            ChimeVoiceController.shared.noteMouseDown()
            modifierToggleState.noteNonModifierActivity()
            if !isCandidatePanelClick, let key = activeControllerKey, Self.isChimeSelectedInTIS() {
                if inlineEnglishModeGlobal {
                    reset(controllerKey: key)
                }
                if slots[key]?.surroundingSync.hasLocalContextSinceReset == true {
                    noteSurroundingContextInvalidated(controllerKey: key)
                    syncSurroundingContext(controllerKey: key, leftContext: "")
                }
            }
            return
        }
        guard let input else { return }
        guard Self.isChimeSelectedInTIS() else {
            if input.keyCode == 0x39 {
                capsLockToggleState.syncExternalCapsLockState(capsOn: input.flags.contains(.capsLock))
            }
            syncMenuBarEnBadge()
            return
        }
        ChimeVoiceController.shared.handleFlagsChanged(keyCode: input.keyCode, flags: input.flags)
        if let resp = pollModifierToggle(
            controllerKey: activeControllerKey,
            keyCode: input.keyCode,
            flags: input.flags,
            eventTimestamp: input.timestamp,
            source: source
        ) {
            if let key = activeControllerKey {
                applyResponseToStoredClient(controllerKey: key, resp: resp)
            }
            presentModeChangeFeedback(resp: resp, controllerKey: activeControllerKey)
        }
    }

    private func handleTISInputSourceChanged() {
        let nowSelected = Self.isChimeSelectedInTIS()
        if inputSourcePolicy.shouldResetToChinese(
            isChimeNowSelected: nowSelected,
            resetEnabled: cachedConfig.reset_to_chinese_on_activate,
            isInlineEnglish: inlineEnglishModeGlobal
        ) {
            ensureChineseMode(controllerKey: activeControllerKey)
        }
        syncMenuBarEnBadge()
    }

    private func ensureChineseMode(controllerKey: ObjectIdentifier?) {
        guard inlineEnglishModeGlobal, let handle else { return }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let resp = decodeAndFree(chime_toggle_english(handle, sid))
        inlineEnglishModeGlobal = resp.inline_english_mode
    }

    public nonisolated static func currentTISInputSourceID() -> String? {
        guard let src = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
        else {
            return nil
        }
        return Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
    }

    public nonisolated static func isChimeSelectedInTIS() -> Bool {
        guard let srcId = currentTISInputSourceID() else {
            return false
        }
        return srcId.hasPrefix("app.tyrchen.inputmethod.Chime")
    }

    public nonisolated static func toggleKeyMenuSymbol(_ rule: String) -> String {
        switch rule {
        case "both_shift", "left_shift", "right_shift":
            "⇧"
        case "both_control", "left_control", "right_control":
            "⌃"
        case "caps_lock":
            "⇪"
        case "none":
            ""
        default:
            "⇧"
        }
    }

    public nonisolated static func toggleKeyDisplayName(_ rule: String) -> String {
        switch rule {
        case "both_shift", "left_shift", "right_shift":
            "Shift"
        case "both_control", "left_control", "right_control":
            "Control"
        case "caps_lock":
            "Caps Lock"
        case "none":
            "快捷键"
        default:
            "Shift"
        }
    }

    /// Returns the user's current ASCII-capable keyboard layout identifier (e.g.,
    /// `com.apple.keylayout.ABC` / `com.apple.keylayout.US` / Dvorak), falling back to ABC.
    /// Overriding the IMK client's underlying keyboard layout ensures non-native shortcut systems
    /// (such as Qt/Telegram's `Cmd+W`) always resolve ASCII key equivalents cleanly under Chime.
    public nonisolated static func preferredAsciiKeyboardLayoutID() -> String {
        if let src = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
           let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
        {
            let layoutId = Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
            if !layoutId.isEmpty {
                return layoutId
            }
        }
        return "com.apple.keylayout.ABC"
    }

    public nonisolated static func overrideAsciiKeyboardLayout(for client: Any?) {
        guard let textClient = client as? IMKTextInput else { return }
        ChimeSafeIMK.safeOverrideKeyboard(of: textClient, layoutId: preferredAsciiKeyboardLayoutID())
    }

    private func cachedBadgeImage(glyph: String) -> NSImage {
        let label = ChimeMenuIconRenderer.resolvedCustomGlyph(glyph)
        if let existing = cachedBadgeImages[label] {
            return existing
        }
        let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: label)
        if cachedBadgeImages.count >= 16 {
            cachedBadgeImages.removeAll(keepingCapacity: true)
        }
        cachedBadgeImages[label] = img
        return img
    }

    public func syncMenuBarEnBadge() {
        let shouldShow = cachedConfig.show_menu_bar_en_badge
            && inlineEnglishModeGlobal
            && Self.isChimeSelectedInTIS()

        if shouldShow {
            let tooltip = "Chime 当前处于英文输入模式（按 \(Self.toggleKeyDisplayName(cachedConfig.english_toggle_key)) 或点击切回中文）"
            let item: NSStatusItem
            if let existing = enStatusItem {
                item = existing
            } else {
                let created = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
                enStatusItem = created
                item = created
            }
            if let btn = item.button {
                switch cachedConfig.menu_bar_en_icon {
                case "en_text":
                    item.length = NSStatusItem.variableLength
                    btn.image = nil
                    btn.imagePosition = .noImage
                    btn.title = "En"
                    btn.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold)
                case "boxed_a":
                    item.length = NSStatusItem.squareLength
                    btn.title = ""
                    btn.image = cachedBadgeImage(glyph: "A")
                    btn.imagePosition = .imageOnly
                case "custom":
                    item.length = NSStatusItem.squareLength
                    btn.title = ""
                    btn.image = cachedBadgeImage(glyph: cachedConfig.menu_bar_en_custom_text)
                    btn.imagePosition = .imageOnly
                default:
                    item.length = NSStatusItem.squareLength
                    btn.title = ""
                    btn.image = cachedBadgeImage(glyph: "英")
                    btn.imagePosition = .imageOnly
                }
                btn.toolTip = tooltip
                btn.target = self
                btn.action = #selector(handleEnStatusBadgeClick(_:))
            }
        } else if let item = enStatusItem {
            NSStatusBar.system.removeStatusItem(item)
            enStatusItem = nil
        }
    }

    @objc private func handleEnStatusBadgeClick(_ sender: Any?) {
        let resp = toggleEnglish(controllerKey: activeControllerKey)
        if let key = activeControllerKey {
            applyResponseToStoredClient(controllerKey: key, resp: resp)
        }
        presentModeChangeFeedback(resp: resp, controllerKey: activeControllerKey)
    }

    public func presentModeChangeFeedback(
        resp: ChimeResponse,
        controllerKey: ObjectIdentifier?,
        preferredRect: NSRect? = nil
    ) {
        syncMenuBarEnBadge()
        guard resp.show_status_toast else { return }
        let rect = preferredRect
            ?? CandidatePanel.shared.activeAnchorCaret
            ?? liveCaretOrMouseRect(for: controllerKey)
        StatusToastPanel.shared.show(
            badge: resp.inline_english_mode ? "英" : "中",
            caretRect: rect
        )
    }

    /// Queries a validated screen-space caret rectangle from an `IMKTextInput` client, preferring
    /// the start of the active marked preedit (so multi-line wrapping & Electron editors stay rock
    /// solid) and rejecting degenerate `(0, 0)` or out-of-bounds heights.
    public nonisolated static func queryValidatedCaretRect(from client: IMKTextInput) -> NSRect? {
        let docLen = ChimeSafeIMK.safeDocumentLength(of: client)
        var indices: [Int] = []
        let marked = ChimeSafeIMK.safeMarkedRange(of: client)
        if marked.location != NSNotFound && marked.length > 0 {
            let clamped = docLen.map { min(marked.location, $0) } ?? marked.location
            indices.append(clamped)
        }
        let sel = ChimeSafeIMK.safeSelectedRange(of: client)
        if sel.location != NSNotFound {
            let clamped = docLen.map { min(sel.location, $0) } ?? sel.location
            if !indices.contains(clamped) {
                indices.append(clamped)
            }
        }
        if !indices.contains(0) {
            indices.append(0)
        }

        for idx in indices {
            guard let lineRect = ChimeSafeIMK.safeLineRect(of: client, characterIndex: idx) else {
                continue
            }
            let ok = MainActor.assumeIsolated {
                Self.isPlausibleCaretRect(lineRect)
            }
            if ok {
                return lineRect
            }
        }
        return nil
    }

    private static func isPlausibleCaretRect(_ rect: NSRect) -> Bool {
        guard rect.origin.x.isFinite && rect.origin.y.isFinite
            && rect.size.width.isFinite && rect.size.height.isFinite
        else {
            return false
        }
        if rect.origin.x == 0 && rect.origin.y == 0 {
            return false
        }
        if rect.size.height < 4.0 || rect.size.height > 120.0 {
            return false
        }
        return NSScreen.screens.contains(where: { screen in
            screen.frame.insetBy(dx: -40, dy: -40).contains(rect.origin)
        })
    }

    public func liveCaretOrMouseRect(for controllerKey: ObjectIdentifier?) -> NSRect {
        if let activeAnchor = CandidatePanel.shared.activeAnchorCaret {
            return activeAnchor
        }
        if let key = controllerKey ?? activeControllerKey, let slot = slots[key] {
            if let client = slot.lastClientObject as? IMKTextInput,
               let live = Self.queryValidatedCaretRect(from: client)
            {
                return live
            }
            if slot.hasObservedCaret && Self.isPlausibleCaretRect(slot.lastCaretRect) {
                return slot.lastCaretRect
            }
        }
        let mouse = NSEvent.mouseLocation
        return NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
    }

    public func isInlineEnglish(controllerKey: ObjectIdentifier?) -> Bool {
        inlineEnglishModeGlobal
    }

    /// Last config synchronized with the Rust engine.
    public var currentConfig: ChimeConfigDTO {
        cachedConfig
    }

    /// Snapshot of live client focus/caret signals used to verify that an editable text target
    /// (input box, textarea, editor, or terminal) is actually focused before starting voice dictation.
    public struct EditableVoiceTargetSnapshot: Sendable, Equatable {
        public let clientBundleId: String
        public let frontmostBundleId: String
        public let ownBundleId: String
        public let windowLevel: Int32
        public let normalWindowLevel: Int32
        public let hasLiveCaret: Bool
        public let hasValidRange: Bool
        public let ownFirstResponderEditable: Bool
        public let axBlockedRole: String?

        public init(
            clientBundleId: String,
            frontmostBundleId: String,
            ownBundleId: String,
            windowLevel: Int32,
            normalWindowLevel: Int32,
            hasLiveCaret: Bool,
            hasValidRange: Bool,
            ownFirstResponderEditable: Bool,
            axBlockedRole: String? = nil
        ) {
            self.clientBundleId = clientBundleId
            self.frontmostBundleId = frontmostBundleId
            self.ownBundleId = ownBundleId
            self.windowLevel = windowLevel
            self.normalWindowLevel = normalWindowLevel
            self.hasLiveCaret = hasLiveCaret
            self.hasValidRange = hasValidRange
            self.ownFirstResponderEditable = ownFirstResponderEditable
            self.axBlockedRole = axBlockedRole
        }
    }

    public enum EditableVoiceTargetDecision: Sendable, Equatable {
        case allow
        case block(reason: String)
    }

    private nonisolated static let knownTerminalBundles: Set<String> = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "dev.warp.Warp-Preview",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "com.github.wez.wezterm",
        "co.zeit.hyper",
        "org.tabby",
        "com.raphaelamorim.rio",
    ]

    private static let strictlyNonEditableAxRoles: Set<String> = [
        "AXButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXPopUpButton",
        "AXMenuButton",
        "AXMenuItem",
        "AXSlider",
        "AXImage",
        "AXToolbar",
        "AXTabGroup",
        "AXSplitGroup",
        "AXOutline",
        "AXTable",
        "AXList",
        "AXRow",
        "AXCell",
        "AXScrollBar",
        "AXWindow",
        "AXSheet",
        "AXDrawer",
        "AXStaticText",
        "AXLink",
        "AXHeading",
        "AXIcon",
    ]

    public nonisolated static func isKnownTerminalBundle(_ bundleId: String) -> Bool {
        knownTerminalBundles.contains(bundleId)
    }

    /// Pure decision policy determining whether hold-to-talk voice dictation should activate.
    public nonisolated static func evaluateEditableVoiceTarget(
        _ snap: EditableVoiceTargetSnapshot
    ) -> EditableVoiceTargetDecision {
        if !snap.clientBundleId.isEmpty,
           !snap.frontmostBundleId.isEmpty,
           snap.clientBundleId != snap.frontmostBundleId,
           snap.windowLevel <= snap.normalWindowLevel
        {
            return .block(reason: "background_client:\(snap.clientBundleId)!=front:\(snap.frontmostBundleId)")
        }
        if !snap.ownBundleId.isEmpty,
           snap.clientBundleId == snap.ownBundleId,
           !snap.ownFirstResponderEditable
        {
            return .block(reason: "own_non_editable_window")
        }
        if let role = snap.axBlockedRole {
            return .block(reason: "ax_non_editable:\(role)")
        }
        if !snap.hasLiveCaret && !isKnownTerminalBundle(snap.clientBundleId) {
            return .block(reason: "no_live_caret")
        }
        if !snap.hasValidRange && !isKnownTerminalBundle(snap.clientBundleId) {
            return .block(reason: "no_valid_selection")
        }
        return .allow
    }

    /// Optional zero-prompt Accessibility check: only runs if Accessibility was already granted
    /// elsewhere (never triggers a system permission dialog). Returns a strictly non-editable role
    /// name when the focused native UI control clearly cannot accept text input.
    private static func nonEditableFocusedAxRoleIfTrusted() -> String? {
        guard AXIsProcessTrusted() else { return nil }
        let systemWide = AXUIElementCreateSystemWide()
        // Never allow a slow/frozen frontmost app's AX tree to stall `@MainActor` for 1.5-6.0s
        // during `Fn` hold-to-talk arming (`IMKServer Stall detected`).
        AXUIElementSetMessagingTimeout(systemWide, 0.03)
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            systemWide,
            kAXFocusedUIElementAttribute as CFString,
            &focusedRef
        ) == .success,
            let focusedRef,
            CFGetTypeID(focusedRef) == AXUIElementGetTypeID()
        else {
            return nil
        }
        let element = unsafeDowncast(focusedRef, to: AXUIElement.self)
        AXUIElementSetMessagingTimeout(element, 0.03)
        var editableRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, "AXEditable" as CFString, &editableRef) == .success,
           let editable = editableRef as? Bool,
           editable
        {
            return nil
        }
        var roleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success,
              let role = roleRef as? String
        else {
            return nil
        }
        return strictlyNonEditableAxRoles.contains(role) ? role : nil
    }

    /// Currently focused text client targeted by hold-to-talk voice dictation.
    public func activeTextClient() -> (key: ObjectIdentifier, client: IMKTextInput)? {
        guard let key = activeControllerKey,
              let client = slots[key]?.lastClientObject as? IMKTextInput
        else {
            return nil
        }
        return (key, client)
    }

    /// Validates that the currently active IMK text client represents a live editable input field
    /// (not a stale background app, non-editable webpage body, Finder view, or settings toggle).
    public func editableVoiceClient() -> (
        target: (key: ObjectIdentifier, client: IMKTextInput, caret: NSRect)?,
        blockReason: String?
    ) {
        guard let active = activeTextClient() else {
            return (nil, "no_active_client")
        }
        let client = active.client
        let clientBundle = client.bundleIdentifier() ?? ""
        let frontBundle = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        let ownBundle = Bundle.main.bundleIdentifier ?? ""
        let winLevel = Int32(client.windowLevel())
        let normalLevel = CGWindowLevelForKey(.normalWindow)
        let ownEditable: Bool = if let tv = NSApp.keyWindow?.firstResponder as? NSTextView {
            tv.isEditable
        } else {
            false
        }
        let liveCaret = Self.queryValidatedCaretRect(from: client)
        let sel = client.selectedRange()
        let marked = client.markedRange()
        let hasValidRange = (sel.location != NSNotFound) || (marked.location != NSNotFound)
        let axBlocked = Self.nonEditableFocusedAxRoleIfTrusted()

        let decision = Self.evaluateEditableVoiceTarget(
            EditableVoiceTargetSnapshot(
                clientBundleId: clientBundle,
                frontmostBundleId: frontBundle,
                ownBundleId: ownBundle,
                windowLevel: winLevel,
                normalWindowLevel: normalLevel,
                hasLiveCaret: liveCaret != nil,
                hasValidRange: hasValidRange,
                ownFirstResponderEditable: ownEditable,
                axBlockedRole: axBlocked
            )
        )
        switch decision {
        case .allow:
            if let caret = liveCaret {
                return ((active.key, client, caret), nil)
            }
            if Self.isKnownTerminalBundle(clientBundle) {
                let mouse = NSEvent.mouseLocation
                let fallbackCaret = NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
                return ((active.key, client, fallbackCaret), nil)
            }
            return (nil, "no_live_caret")
        case .block(let reason):
            return (nil, reason)
        }
    }

    /// Discards any in-progress Pinyin preedit before voice dictation takes over marked text.
    public func discardCompositionForVoice(controllerKey: ObjectIdentifier) {
        pollTasks.removeValue(forKey: controllerKey)?.cancel()
        reset(controllerKey: controllerKey)
        if hadMarkedPreedit(for: controllerKey),
           let client = slots[controllerKey]?.lastClientObject as? IMKTextInput
        {
            ChimeSafeIMK.safeSetMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0),
                into: client
            )
        }
        setHadMarkedPreedit(for: controllerKey, value: false)
    }

    /// Ingests sanitized, RAM-only live screen/window/clipboard text into the shared cross-modal
    /// entity bus feeding both Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1).
    @discardableResult
    public func ingestLiveContextText(_ text: String) -> Int {
        guard let handle, !text.isEmpty else { return 0 }
        return text.withCString { cStr in
            Int(chime_ingest_live_context_text(handle, cStr))
        }
    }

    /// Samples frontmost app/window title (strictly async off-main) & newly updated non-concealed
    /// clipboard text into the shared live entity bus (strictly bypassed in secure password fields).
    public func refreshLiveContext(secureInput: Bool = false, force: Bool = false) {
        LiveContextExtractor.shared.sampleAndIngest(secureInput: secureInput, force: force) { [weak self] text in
            self?.ingestLiveContextText(text)
        }
    }

    /// Schedules a coalesced, non-blocking live context sample after IMK `activateServer` so tab
    /// switching in terminals/IDEs never performs re-entrant AX IPC on the main thread.
    public func scheduleLiveContextAfterActivation(secureInput: Bool = false) {
        LiveContextExtractor.shared.scheduleAfterActivation(secureInput: secureInput) { [weak self] text in
            self?.ingestLiveContextText(text)
        }
    }

    /// Binds the resident `BI-12L` Metal actor to `voiceHandle` so `--voice-worker` can run
    /// `< 60 ms` surprisal gating & phonetically-constrained homophone rescue with `0 MB` extra
    /// unified memory (`clade:RFC-99` P0).
    @discardableResult
    public func attachVoiceLmRescuer(to voiceHandle: OpaquePointer?) -> Bool {
        guard let handle, let voiceHandle else { return false }
        return chime_voice_attach_engine(voiceHandle, handle)
    }

    /// Read-only personal entity + focused document surrounding context + recent rolling context
    /// bias prompt for offline `Qwen3-ASR-0.6B`.
    public func voiceBiasPrompt(controllerKey: ObjectIdentifier?, surroundingText: String = "") -> String {
        guard let handle else { return "" }
        refreshLiveContext(secureInput: false, force: true)
        let sid = controllerKey.flatMap { slots[$0]?.sessionId } ?? 0
        let ptr: UnsafeMutablePointer<CChar>? = surroundingText.withCString { ctxC in
            chime_voice_bias_prompt(handle, sid, ctxC)
        }
        guard let ptr else { return "" }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    /// Applies user custom fillers and optional `BI-12L` contextual polishing to a finalized voice
    /// transcript before committing to the client app. When `nativeWritten` is true, legacy
    /// hardcoded filler-pruning heuristics are bypassed.
    public func polishVoiceTranscript(
        controllerKey: ObjectIdentifier?,
        transcript: String,
        nativeWritten: Bool = false
    ) -> String {
        guard let handle, !transcript.isEmpty else { return transcript }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let ptr: UnsafeMutablePointer<CChar>? = transcript.withCString { cStr in
            chime_voice_polish_transcript(handle, sid, cStr, nativeWritten)
        }
        guard let ptr else { return transcript }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    /// Records a finalized voice commit into session rolling context & passive keyboard-retype
    /// correction tracking.
    public func recordVoiceCommit(controllerKey: ObjectIdentifier?, committed: String) {
        guard let handle, !committed.isEmpty else { return }
        let targetKey = controllerKey ?? activeControllerKey
        let sid = targetKey.flatMap { slots[$0]?.sessionId } ?? 0
        committed.withCString { cStr in
            chime_voice_record_commit(handle, sid, cStr)
        }
        if let targetKey {
            noteLocalEmission(controllerKey: targetKey)
        }
    }

    /// Records an explicit voice repair (`[REPLACE]` or Selection-as-Replace) so the changed entity
    /// (`F1 -> Fn`, `机作 -> 基座`) is immediately promoted into personal context-biasing memory.
    public func recordVoiceCorrection(
        controllerKey: ObjectIdentifier?,
        oldText: String,
        newText: String
    ) {
        guard let handle, !oldText.isEmpty else { return }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        oldText.withCString { oldC in
            newText.withCString { newC in
                chime_voice_record_correction(handle, sid, oldC, newC)
            }
        }
    }

    /// Persists a structured flight-recorder voice debug event (`voice_debug_log` +
    /// `input_timeline`) into local SQLite (`user_store.db`).
    public func recordVoiceDebugEvent(
        controllerKey: ObjectIdentifier?,
        payloadJSON: String
    ) {
        guard let handle, !payloadJSON.isEmpty else { return }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        payloadJSON.withCString { cStr in
            chime_voice_record_debug_event(handle, sid, cStr)
        }
    }

    /// Runs local daily proper-noun consolidation (100% offline, < 30 ms; no-op unless >= 24h
    /// elapsed or `force == true`, `clade:RFC-119`).
    @discardableResult
    public func consolidatePersonalEntities(force: Bool = false) -> UInt32 {
        guard let handle else { return 0 }
        return chime_engine_consolidate_entities(handle, force)
    }

    /// Runs the `RFC-121` Nightly Personalization Flywheel (implicit edit mining, personal
    /// confusion graph, keyboard reranker head, pure-Metal BI-12L Micro-LoRA, and 60-case canary
    /// shadow dual-gate) and returns the structured report.
    @discardableResult
    public func runNightlyEvolution(
        force: Bool = false,
        enableLora: Bool = true
    ) -> ChimeDailyEvolutionReportDTO? {
        guard let handle,
              let ptr = chime_engine_run_nightly_evolution_json(handle, force, enableLora)
        else { return nil }
        defer { chime_string_free(ptr) }
        let raw = String(cString: ptr)
        guard let data = raw.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(ChimeDailyEvolutionReportDTO.self, from: data)
    }

    /// Fetches recent daily evolution reports and all persisted personal confusion mappings for
    /// the Settings transparency panel (`clade:RFC-121` §5.3).
    public func fetchEvolutionStatus(reportLimit: UInt32 = 7) -> ChimeEvolutionStatusDTO {
        guard let handle,
              let ptr = chime_engine_evolution_status_json(handle, reportLimit)
        else {
            return ChimeEvolutionStatusDTO(reports: [], confusions: [])
        }
        defer { chime_string_free(ptr) }
        let raw = String(cString: ptr)
        guard let data = raw.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: data)
        else {
            return ChimeEvolutionStatusDTO(reports: [], confusions: [])
        }
        return decoded
    }

    @discardableResult
    public func upsertPersonalConfusion(
        slip: String,
        canonical: String,
        confirmCount: UInt32 = 2
    ) -> Bool {
        guard let handle else { return false }
        return slip.withCString { sPtr in
            canonical.withCString { cPtr in
                chime_engine_upsert_personal_confusion(handle, sPtr, cPtr, confirmCount)
            }
        }
    }

    @discardableResult
    public func setPersonalConfusionEnabled(slip: String, enabled: Bool) -> Bool {
        guard let handle else { return false }
        return slip.withCString { sPtr in
            chime_engine_set_personal_confusion_enabled(handle, sPtr, enabled)
        }
    }

    @discardableResult
    public func deletePersonalConfusion(slip: String) -> Bool {
        guard let handle else { return false }
        return slip.withCString { sPtr in
            chime_engine_delete_personal_confusion(handle, sPtr)
        }
    }

    @discardableResult
    public func rollbackPersonalization() -> Bool {
        guard let handle else { return false }
        return chime_engine_rollback_personalization(handle)
    }

    public func resetPersonalization() {
        guard let handle else { return }
        chime_engine_reset_personalization(handle)
    }

    public func caretRect(for controllerKey: ObjectIdentifier) -> NSRect {
        liveCaretOrMouseRect(for: controllerKey)
    }

    public func hadMarkedPreedit(for controllerKey: ObjectIdentifier) -> Bool {
        slots[controllerKey]?.hadMarkedPreedit ?? false
    }

    public func setHadMarkedPreedit(for controllerKey: ObjectIdentifier, value: Bool) {
        if var slot = slots[controllerKey] {
            slot.hadMarkedPreedit = value
            slots[controllerKey] = slot
        }
    }

    public func ensureSlot(controllerKey: ObjectIdentifier, client: AnyObject?) {
        activeControllerKey = controllerKey
        if var existing = slots[controllerKey] {
            if let client {
                if let prev = existing.lastClientObject, prev !== client {
                    existing.surroundingSync = ChimeSurroundingSyncState()
                    existing.inInlineEnglishWord = false
                }
                existing.lastClientObject = client
            }
            slots[controllerKey] = existing
            return
        }
        let bundleId = (client as? IMKTextInput).map(ChimeSafeIMK.safeBundleIdentifier(of:)) ?? ""
        ChimeDiagnostics.shared.noteActiveClient(bundleId: bundleId)
        activate(controllerKey: controllerKey, appBundleId: bundleId, client: client)
    }

    public func activate(controllerKey: ObjectIdentifier, appBundleId: String, client: AnyObject?) {
        activeControllerKey = controllerKey
        handleTISInputSourceChanged()
        if var existing = slots[controllerKey] {
            existing.surroundingSync = ChimeSurroundingSyncState()
            existing.inInlineEnglishWord = false
            existing.lastClientObject = client
            slots[controllerKey] = existing
            return
        }
        guard let handle else { return }
        let sid = appBundleId.withCString { cStr in
            chime_session_create(handle, cStr)
        }
        let mouse = NSEvent.mouseLocation
        slots[controllerKey] = ControllerSlot(
            sessionId: sid,
            lastCaretRect: NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18),
            hasObservedCaret: false,
            hadMarkedPreedit: false,
            inInlineEnglishWord: false,
            surroundingSync: ChimeSurroundingSyncState(),
            lastClientObject: client
        )
    }

    public func deactivate(controllerKey: ObjectIdentifier) {
        ChimeVoiceController.shared.controllerDeactivated(controllerKey)
        pollTasks.removeValue(forKey: controllerKey)?.cancel()
        if activeControllerKey == controllerKey {
            activeControllerKey = nil
        }
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()
        syncMenuBarEnBadge()
        guard let slot = slots.removeValue(forKey: controllerKey), let handle, slot.sessionId != 0 else {
            return
        }
        chime_session_destroy(handle, slot.sessionId)
    }

    public func reset(controllerKey: ObjectIdentifier) {
        CandidatePanel.shared.hide()
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else { return }
        chime_reset_session(handle, slot.sessionId)
    }

    public func noteKeyActivityDuringShift() {
        modifierToggleState.noteNonModifierActivity()
    }

    public func isMidInlineEnglishWord(controllerKey: ObjectIdentifier) -> Bool {
        slots[controllerKey]?.inInlineEnglishWord ?? false
    }

    public func setInInlineEnglishWord(controllerKey: ObjectIdentifier, value: Bool) {
        if var slot = slots[controllerKey] {
            slot.inInlineEnglishWord = value
            slots[controllerKey] = slot
        }
    }

    public func surroundingSyncState(for controllerKey: ObjectIdentifier) -> ChimeSurroundingSyncState {
        slots[controllerKey]?.surroundingSync ?? ChimeSurroundingSyncState()
    }

    public func setSurroundingSyncState(
        _ state: ChimeSurroundingSyncState,
        for controllerKey: ObjectIdentifier
    ) {
        if var slot = slots[controllerKey] {
            slot.surroundingSync = state
            slots[controllerKey] = slot
        }
    }

    public func noteLocalEmission(controllerKey: ObjectIdentifier) {
        if var slot = slots[controllerKey] {
            slot.surroundingSync.noteLocalEmission()
            slots[controllerKey] = slot
        }
    }

    public func noteSurroundingContextInvalidated(controllerKey: ObjectIdentifier) {
        if var slot = slots[controllerKey] {
            slot.surroundingSync.noteContextInvalidated()
            slots[controllerKey] = slot
        }
    }

    /// Tears down any active composition before passing a `Command` shortcut straight to the host.
    /// Returns `true` only if the caller must also clear marked text on the `IMKTextInput` client;
    /// when idle, performs ZERO IMK client IPC so non-native shortcut dispatchers (e.g. Qt/Telegram
    /// `Cmd+W`) receive the event untouched.
    public func clearActiveCompositionForShortcut(controllerKey: ObjectIdentifier) -> Bool {
        setInInlineEnglishWord(controllerKey: controllerKey, value: false)
        // Pure in-process Rust call (zero IMK IPC): clear stale `left_context` so Cmd+A/V/X/Z
        // never leaks a prior Chinese character into Pangu auto-spacing on the next English key.
        noteSurroundingContextInvalidated(controllerKey: controllerKey)
        syncSurroundingContext(controllerKey: controllerKey, leftContext: "")
        let hadMarked = hadMarkedPreedit(for: controllerKey)
        let panelVisible = CandidatePanel.shared.isVisible
        guard hadMarked || panelVisible else { return false }
        reset(controllerKey: controllerKey)
        if hadMarked {
            setHadMarkedPreedit(for: controllerKey, value: false)
        }
        return hadMarked
    }

    @discardableResult
    public func commitComposition(controllerKey: ObjectIdentifier) -> ChimeResponse? {
        setInInlineEnglishWord(controllerKey: controllerKey, value: false)
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else { return nil }
        let rawPtr = chime_commit_composition(handle, slot.sessionId)
        let resp = decodeAndFree(rawPtr)
        if !resp.committed_text.isEmpty {
            noteLocalEmission(controllerKey: controllerKey)
        }
        if resp.candidates.isEmpty && resp.ghost_text.isEmpty {
            CandidatePanel.shared.hide()
        } else {
            CandidatePanel.shared.update(response: resp, caretRect: slot.lastCaretRect)
        }
        return resp
    }

    public func syncSurroundingContext(
        controllerKey: ObjectIdentifier,
        leftContext: String,
        rightContext: String = ""
    ) {
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else { return }
        leftContext.withCString { leftPtr in
            rightContext.withCString { rightPtr in
                chime_sync_context_ex(handle, slot.sessionId, leftPtr, rightPtr)
            }
        }
        refreshLiveContext(secureInput: false, force: false)
    }

    public func registerClient(controllerKey: ObjectIdentifier, client: AnyObject) {
        if var slot = slots[controllerKey] {
            slot.lastClientObject = client
            slots[controllerKey] = slot
        }
    }

    /// Detects clean modifier taps (`both_shift`, `left_shift`, `right_shift`, `both_control`,
    /// `left_control`, `right_control`, `caps_lock`) across `IMKInputController` and the
    /// global/local `.flagsChanged` monitors, deduplicating dual-delivered events and handling
    /// Carbon IPC events where `keyCode == 0` via NX device modifier flags!
    public func pollModifierToggle(
        controllerKey: ObjectIdentifier?,
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        eventTimestamp: TimeInterval = 0,
        source: String = "unknown"
    ) -> ChimeResponse? {
        guard handle != nil else { return nil }
        if ChimeVoiceController.shared.isActive
            || (cachedConfig.voice.enabled
                && cachedConfig.english_toggle_key == cachedConfig.voice.hotkey)
        {
            modifierToggleState.noteNonModifierActivity()
            return nil
        }
        let now = ProcessInfo.processInfo.systemUptime
        if cachedConfig.english_toggle_key == "caps_lock" {
            // Avoid unnecessary IOKit HID queries on unrelated modifier keys (`Shift`, `Cmd`, etc.).
            guard keyCode == 0x39 else { return nil }
            let hwLock = ChimeHardwareCapsLock.getLockState()
            let action = capsLockToggleState.processFlagsChanged(
                keyCode: keyCode,
                flags: flags,
                eventTimestamp: eventTimestamp,
                now: now,
                hardwareLockState: hwLock
            )
            #if DEBUG
            capsLockLog.debug("caps_lock src=\(source, privacy: .private) capsOn=\(flags.contains(.capsLock), privacy: .private) hwLock=\(String(describing: hwLock), privacy: .private) action=\(String(describing: action), privacy: .private)")
            #endif
            switch action {
            case .none:
                return nil
            case .toggleLanguageAndClearHardwareLock:
                ChimeHardwareCapsLock.setLockState(false)
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = Task { @MainActor [weak self] in
                    for delayMs in [55, 100] {
                        try? await Task.sleep(for: .milliseconds(delayMs))
                        guard !Task.isCancelled, let self else { return }
                        guard self.cachedConfig.english_toggle_key == "caps_lock",
                              !self.capsLockToggleState.isRealCapsLockLatched
                        else {
                            return
                        }
                        if ChimeHardwareCapsLock.getLockState() == true {
                            ChimeHardwareCapsLock.setLockState(false)
                        }
                    }
                }
                return performToggleEnglish(controllerKey: controllerKey)
            case .engagedRealCapsLockDirectly:
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = nil
                if cachedConfig.show_status_toast {
                    let rect = CandidatePanel.shared.activeAnchorCaret
                        ?? liveCaretOrMouseRect(for: controllerKey)
                    StatusToastPanel.shared.show(badge: "⇪ 大写", caretRect: rect)
                }
                return nil
            case .disengagedRealCapsLock:
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = nil
                if cachedConfig.show_status_toast {
                    let rect = CandidatePanel.shared.activeAnchorCaret
                        ?? liveCaretOrMouseRect(for: controllerKey)
                    StatusToastPanel.shared.show(badge: "⇪ 小写", caretRect: rect)
                }
                return nil
            }
        }
        guard modifierToggleState.processFlagsChanged(
            toggleRule: cachedConfig.english_toggle_key,
            keyCode: keyCode,
            flags: flags,
            now: now
        ) else {
            return nil
        }
        return performToggleEnglish(controllerKey: controllerKey)
    }

    private func performToggleEnglish(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let targetKey = controllerKey ?? activeControllerKey
        let sid = targetKey.flatMap { slots[$0]?.sessionId } ?? 0
        let resp = decodeAndFree(chime_toggle_english(handle, sid))
        inlineEnglishModeGlobal = resp.inline_english_mode
        if let targetKey, !resp.committed_text.isEmpty {
            noteLocalEmission(controllerKey: targetKey)
        }
        return resp
    }

    public func toggleEnglish(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        let resp = performToggleEnglish(controllerKey: controllerKey)
        syncMenuBarEnBadge()
        return resp
    }

    public func togglePunctuation(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let rawPtr = chime_toggle_punctuation(handle, sid)
        return decodeAndFree(rawPtr)
    }

    public func togglePanguSpacing(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let rawPtr = chime_toggle_pangu_spacing(handle, sid)
        return decodeAndFree(rawPtr)
    }

    @discardableResult
    public func toggleEnglishAutoCorrect() -> Bool {
        var cfg = getConfig() ?? .default
        cfg.english_auto_correct.toggle()
        _ = setConfig(cfg)
        return cfg.english_auto_correct
    }

    public func toggleGrid(controllerKey: ObjectIdentifier) -> ChimeResponse {
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }
        let rawPtr = chime_toggle_grid(handle, slot.sessionId)
        return decodeAndFree(rawPtr)
    }

    public func processKey(
        controllerKey: ObjectIdentifier,
        asciiChar: UInt8,
        keyCode: UInt16,
        shift: Bool,
        hasCommandOrCtrl: Bool,
        secureInput: Bool
    ) -> ChimeResponse {
        activeControllerKey = controllerKey
        modifierToggleState.noteNonModifierActivity()
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }

        let spState = signposter.beginInterval("processKey")
        let rawPtr = chime_process_key(
            handle,
            slot.sessionId,
            asciiChar,
            keyCode,
            shift,
            hasCommandOrCtrl,
            secureInput
        )
        let resp = decodeAndFree(rawPtr)
        signposter.endInterval("processKey", spState)
        inlineEnglishModeGlobal = resp.inline_english_mode
        syncMenuBarEnBadge()
        if !resp.candidates.isEmpty || (!resp.committed_text.isEmpty && resp.ghost_text.isEmpty) {
            scheduleAsyncRerankPoll(controllerKey: controllerKey, sessionId: slot.sessionId)
        }
        return resp
    }

    public func selectCandidateFromPanel(controllerKey: ObjectIdentifier, index: Int) -> ChimeResponse {
        pollTasks[controllerKey]?.cancel()
        pollTasks[controllerKey] = nil
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }
        let rawPtr = chime_select_candidate(handle, slot.sessionId, index)
        let resp = decodeAndFree(rawPtr)
        if !resp.committed_text.isEmpty {
            noteLocalEmission(controllerKey: controllerKey)
        }
        if !resp.committed_text.isEmpty && resp.ghost_text.isEmpty {
            scheduleAsyncRerankPoll(controllerKey: controllerKey, sessionId: slot.sessionId)
        }
        return resp
    }

    public func updateCandidatePanel(
        controllerKey: ObjectIdentifier,
        response: ChimeResponse,
        observedCaretRect: NSRect?
    ) {
        let spState = signposter.beginInterval("updateCandidatePanel")
        defer { signposter.endInterval("updateCandidatePanel", spState) }
        var caret = NSRect(x: 480, y: 360, width: 1, height: 18)
        if var slot = slots[controllerKey] {
            if let observedCaretRect {
                slot.lastCaretRect = observedCaretRect
                slot.hasObservedCaret = true
                slots[controllerKey] = slot
            }
            caret = slot.lastCaretRect
        }
        CandidatePanel.shared.update(response: response, caretRect: caret)
    }

    public func recordObservedCaretRect(controllerKey: ObjectIdentifier, rect: NSRect?) {
        guard let rect, var slot = slots[controllerKey] else { return }
        slot.lastCaretRect = rect
        slot.hasObservedCaret = true
        slots[controllerKey] = slot
    }

    /// Share the marked-text lifecycle between keyboard and candidate-panel selection.
    func nextMarkUpdate(controllerKey: ObjectIdentifier, resp: ChimeResponse) -> ClientMarkUpdate {
        let update = ClientMarkUpdate(previouslyMarked: hadMarkedPreedit(for: controllerKey),
                                      committed: resp.committed_text, preedit: resp.preedit_text)
        setHadMarkedPreedit(for: controllerKey, value: !resp.preedit_text.isEmpty)
        return update
    }

    public func applyResponseToStoredClient(controllerKey: ObjectIdentifier, resp: ChimeResponse) {
        guard let slot = slots[controllerKey], let client = slot.lastClientObject as? IMKTextInput else {
            return
        }
        if !resp.committed_text.isEmpty {
            ChimeSafeIMK.safeInsertText(
                resp.committed_text,
                replacementRange: NSRange(location: NSNotFound, length: 0),
                into: client
            )
        }
        nextMarkUpdate(controllerKey: controllerKey, resp: resp).apply(to: client)
        if resp.candidates.isEmpty && resp.ghost_text.isEmpty {
            CandidatePanel.shared.hide()
        } else {
            CandidatePanel.shared.update(response: resp, caretRect: slot.lastCaretRect)
        }
    }

    public func getConfig() -> ChimeConfigDTO? {
        guard let handle else { return nil }
        let rawPtr = chime_get_config_json(handle)
        return decodeGenericAndFree(rawPtr, as: ChimeConfigDTO.self)
    }

    @discardableResult
    public func setConfig(_ config: ChimeConfigDTO) -> Bool {
        guard let handle,
              let data = try? encoder.encode(config),
              let jsonStr = String(data: data, encoding: .utf8)
        else {
            return false
        }
        let ok = jsonStr.withCString { cStr in
            chime_set_config_json(handle, cStr)
        }
        if ok {
            cachedConfig = config
            let usesCapsLock = (config.english_toggle_key == "caps_lock")
            syncCapsLockDelayOverride(enabled: usesCapsLock)
            if !usesCapsLock {
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = nil
                capsLockToggleState.reset(
                    initialCapsLockOn: ChimeHardwareCapsLock.getLockState() ?? false
                )
            }
            ChimeNetworkProxy.setProxyURL(config.network_proxy)
            CandidatePanel.shared.applyTheme(id: config.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: config.candidate_theme)
            let idleSecs = config.voice.effectiveIdleTimeoutSecs
            ChimeVoiceController.shared.syncIdleTimeout(idleSecs)
            RewriteManager.shared.syncIdleTimeout(idleSecs)
            CandidatePanel.shared.applyAppearance(config)
            StatusToastPanel.shared.applyAppearance(config)
            syncMenuBarEnBadge()
        }
        return ok
    }

    public func getStatus() -> ChimeStatusDTO? {
        guard let handle else { return nil }
        let rawPtr = chime_get_status_json(handle)
        return decodeGenericAndFree(rawPtr, as: ChimeStatusDTO.self)
    }

    public func importAsset(url: URL) -> Int64 {
        guard let handle else { return -1 }
        let scoped = url.startAccessingSecurityScopedResource()
        defer {
            if scoped {
                url.stopAccessingSecurityScopedResource()
            }
        }
        return url.path.withCString { cStr in
            chime_import_asset(handle, cStr)
        }
    }

    @discardableResult
    public func removePack(id: String) -> Bool {
        guard let handle else { return false }
        return id.withCString { cStr in
            chime_remove_pack(handle, cStr)
        }
    }

    public func reloadAssets() {
        guard let handle else { return }
        chime_reload_assets(handle)
        if let cfg = getConfig() {
            cachedConfig = cfg
            syncCapsLockDelayOverride(enabled: cfg.english_toggle_key == "caps_lock")
            ChimeNetworkProxy.setProxyURL(cfg.network_proxy)
            CandidatePanel.shared.applyTheme(id: cfg.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: cfg.candidate_theme)
            let idleSecs = cfg.voice.effectiveIdleTimeoutSecs
            ChimeVoiceController.shared.syncIdleTimeout(idleSecs)
            RewriteManager.shared.syncIdleTimeout(idleSecs)
            CandidatePanel.shared.applyAppearance(cfg)
            StatusToastPanel.shared.applyAppearance(cfg)
            syncMenuBarEnBadge()
        }
    }

    public func clearUserHabits() {
        guard let handle else { return }
        chime_clear_user_habits(handle)
    }

    public struct UserSyncImportReport: Decodable, Sendable {
        public let habits_merged: Int
        public let bigrams_merged: Int
        public let app_affinity_merged: Int
        public let negative_feedback_merged: Int
        public let total_habits: Int
    }

    public func exportUserSyncData() -> Data? {
        guard let handle, let rawPtr = chime_export_user_sync_json(handle) else { return nil }
        defer { chime_string_free(rawPtr) }
        return String(cString: rawPtr).data(using: .utf8)
    }

    public func importUserSyncData(_ data: Data) -> UserSyncImportReport? {
        guard let handle, let jsonStr = String(data: data, encoding: .utf8) else { return nil }
        let rawPtr: UnsafeMutablePointer<CChar>? = jsonStr.withCString { ptr in
            chime_import_user_sync_json(handle, ptr)
        }
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        guard let respData = String(cString: rawPtr).data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(UserSyncImportReport.self, from: respData)
    }

    /// Immediately drains ready async results when woken by the GPU worker push callback
    /// (`clade:RFC-64` M4.2), eliminating fixed polling jitter on the common path.
    func handleAsyncWakeFromWorker() {
        guard let handle, let key = activeControllerKey, let slot = slots[key], slot.sessionId != 0 else {
            return
        }
        if let rawPtr = chime_poll_async_rerank(handle, slot.sessionId) {
            let updated = decodeAndFree(rawPtr)
            if !updated.candidates.isEmpty || !updated.ghost_text.isEmpty {
                let spState = signposter.beginInterval("asyncPanelUpdate")
                CandidatePanel.shared.update(
                    response: updated,
                    caretRect: slot.lastCaretRect,
                    preservePosition: true
                )
                signposter.endInterval("asyncPanelUpdate", spState)
            }
            if !chime_has_pending_async_work(handle, slot.sessionId) {
                pollTasks[key]?.cancel()
                pollTasks[key] = nil
            }
        }
    }

    private func scheduleAsyncRerankPoll(controllerKey: ObjectIdentifier, sessionId: UInt64) {
        pollTasks[controllerKey]?.cancel()
        pollTasks[controllerKey] = Task { @MainActor [weak self] in
            // Low-frequency fallback safety net behind the GPU worker push-wake callback
            // (`clade:RFC-64` M4.2): catches any rare coalesced wake across Phase-1 & Phase-2.
            for delayMs in [60, 140, 220] {
                try? await Task.sleep(for: .milliseconds(delayMs))
                if Task.isCancelled { return }
                guard let self, let handle = self.handle, let slot = self.slots[controllerKey], slot.sessionId == sessionId else {
                    return
                }
                if let rawPtr = chime_poll_async_rerank(handle, sessionId) {
                    let updated = self.decodeAndFree(rawPtr)
                    if !updated.candidates.isEmpty || !updated.ghost_text.isEmpty {
                        CandidatePanel.shared.update(
                            response: updated,
                            caretRect: slot.lastCaretRect,
                            preservePosition: true
                        )
                    }
                    if !chime_has_pending_async_work(handle, sessionId) {
                        return
                    }
                }
            }
        }
    }

    private func decodeAndFree(_ rawPtr: UnsafeMutablePointer<CChar>?) -> ChimeResponse {
        decodeGenericAndFree(rawPtr, as: ChimeResponse.self) ?? .unhandled
    }

    private func decodeGenericAndFree<T: Decodable>(_ rawPtr: UnsafeMutablePointer<CChar>?, as type: T.Type) -> T? {
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        let jsonStr = String(cString: rawPtr)
        guard let data = jsonStr.data(using: .utf8) else { return nil }
        return try? decoder.decode(type, from: data)
    }
}
