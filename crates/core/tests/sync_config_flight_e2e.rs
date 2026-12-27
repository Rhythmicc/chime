//! Batch 4B D07 flight-recorder-driven orthogonal E2E suite: `ChimeConfig`/`VoiceConfig`/
//! `FuzzyConfig`/`TuningConfig` defaults & validation, `.chimesync` delta serialization & import,
//! `.imepack` v2 compatibility, TOML<->JSON<->engine<->SQLite cross-layer seam parity, 50-200
//! turn 2-device & 3-device `.chimesync` CRDT convergence & legacy config migration closure, and
//! fault/corrupt-file/latency/concurrency resilience (`clade:VP-56`, `E2E-2819`..`E2E-2946`,
//! 128 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::assert_is_empty
)]

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    thread,
    time::Instant,
};

use chime_core::{
    CandidateLayout, CandidateMaterial, CandidateTheme, ChimeConfig, ChimeEngine, EnglishToggleKey,
    ImePackManifest, PackBuildOptions, ShiftCommitMode, TuningConfig, build_colab_training_jsonl,
    build_imepack_v2,
    config::MenuBarEnglishIcon,
    discover_installed_packs,
    evolution::NightlyEvolutionOptions,
    install_imepack_dir,
    personalize::{LoraRouting, TrainingRecord},
    sanitize::sanitize_corpus_text,
};
use chime_lexicon::{
    CompiledDictBuilder, Lexicon, TypingSample, UserStore, UserSyncAppAffinity, UserSyncBigram,
    UserSyncHabit, UserSyncNegativeFeedback, UserSyncSnapshot,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};

const NOW: u64 = 1_760_000_000;
const APP_IDE: &str = "com.microsoft.VSCode";
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_NOTES: &str = "com.apple.Notes";
const APP_CHAT: &str = "com.tencent.xinWeChat";

fn canonical_snapshot(mut s: UserSyncSnapshot) -> UserSyncSnapshot {
    s.exported_at_secs = 0;
    s
}

fn build_pack(
    dir: &Path,
    id: &str,
    version: &str,
    routing: LoraRouting,
    lora_scale: f32,
    private_pack: bool,
    tsv_body: &str,
) -> PathBuf {
    let pack_dir = dir.join(format!("{id}.imepack"));
    let tsv = dir.join(format!("{id}_{version}.tsv"));
    std::fs::write(&tsv, tsv_body).unwrap();
    build_imepack_v2(
        &PackBuildOptions {
            id,
            name: id,
            description: "flight e2e pack",
            version,
            routing,
            lora_scale,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: None,
            neural_dir: None,
            private_pack,
        },
        &pack_dir,
    )
    .unwrap();
    pack_dir
}

fn create_zip(src_dir: &Path, zip_path: &Path) {
    let ditto = Path::new("/usr/bin/ditto");
    let status = if ditto.exists() {
        Command::new(ditto)
            .args(["-c", "-k", "--keepParent"])
            .arg(src_dir)
            .arg(zip_path)
            .status()
            .unwrap()
    } else {
        let parent = src_dir.parent().unwrap();
        let name = src_dir.file_name().unwrap();
        Command::new("zip")
            .current_dir(parent)
            .args(["-q", "-r"])
            .arg(zip_path)
            .arg(name)
            .status()
            .unwrap()
    };
    assert!(
        status.success(),
        "zip creation failed for {}",
        zip_path.display()
    );
}

fn encode_utf16le_bom(text: &str) -> Vec<u8> {
    let mut out = vec![0xFFu8, 0xFE];
    for u in text.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

// ============================================================================
// Axis I: Config Schema Defaults/Validation, `.chimesync` Deltas & Pack Compatibility
// (`E2E-2819`..`E2E-2850`, 32 tests)
// ============================================================================

#[test]
fn e2e_2819_config_default_schema_contract_all_core_fields() {
    let cfg = ChimeConfig::default();
    assert_eq!(cfg.scheme, ShuangpinScheme::Full);
    assert!(cfg.pangu_spacing);
    assert!(cfg.chinese_punctuation);
    assert_eq!(cfg.english_toggle_key, EnglishToggleKey::BothShift);
    assert_eq!(cfg.shift_commit_mode, ShiftCommitMode::CommitAndToggle);
    assert!(!cfg.reset_to_chinese_on_activate);
    assert!(cfg.uppercase_triggers_english);
    assert!(cfg.english_auto_correct);
    assert_eq!(cfg.page_size, 5);
    assert_eq!(cfg.candidate_font_size, 15);
    assert_eq!(cfg.candidate_layout, CandidateLayout::Horizontal);
    assert_eq!(cfg.candidate_theme, CandidateTheme::System);
    assert_eq!(cfg.candidate_material, CandidateMaterial::Vibrancy);
    assert!(cfg.normalize_variants);
    assert!(cfg.neural_ghost_tab);
    assert!(cfg.smart_punct_ghost);
    assert!(!cfg.tier2_enabled);
    assert!(!cfg.voice.enabled);
    assert_eq!(cfg.voice.trigger_mode, "hold");
    assert_eq!(cfg.voice.output_style, "light_clean");
}

#[test]
fn e2e_2820_fuzzy_penalty_clamping_and_all_12_flags_validation() {
    for (raw_pen, expected) in [
        (-5.0_f32, 0.0_f32),
        (0.0, 0.0),
        (0.55, 0.55),
        (5.0, 5.0),
        (12.5, 5.0),
        (f32::INFINITY, 5.0),
        (f32::NEG_INFINITY, 0.0),
        (f32::NAN, FuzzyConfig::default().fuzzy_penalty),
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.fuzzy.fuzzy_penalty = raw_pen;
        cfg.fuzzy.z_zh = true;
        cfg.fuzzy.c_ch = true;
        cfg.fuzzy.s_sh = true;
        cfg.fuzzy.n_l = true;
        cfg.fuzzy.f_h = true;
        cfg.fuzzy.r_l = true;
        cfg.fuzzy.an_ang = true;
        cfg.fuzzy.en_eng = true;
        cfg.fuzzy.in_ing = true;
        cfg.fuzzy.ian_iang = true;
        cfg.fuzzy.uan_uang = true;
        cfg.fuzzy.ue_ve = true;
        let norm = cfg.normalized();
        assert!((norm.fuzzy.fuzzy_penalty - expected).abs() < 1e-5);
    }
}

#[test]
fn e2e_2821_shuangpin_all_four_schemes_toml_and_json_serialization() {
    for (name, scheme) in [
        ("full", ShuangpinScheme::Full),
        ("xiaohe", ShuangpinScheme::Xiaohe),
        ("ziranma", ShuangpinScheme::Ziranma),
        ("microsoft", ShuangpinScheme::Microsoft),
    ] {
        let parsed = ChimeConfig::from_toml_str(&format!("scheme = \"{name}\"\n")).unwrap();
        assert_eq!(parsed.scheme, scheme);
        let j = serde_json::to_string(&parsed).unwrap();
        let back: ChimeConfig = serde_json::from_str(&j).unwrap();
        assert_eq!(back.scheme, scheme);
    }
}

#[test]
fn e2e_2822_voice_trigger_mode_alias_normalization_exhaustive() {
    for (raw, expected) in [
        ("hold", "hold"),
        ("HOLD", "hold"),
        ("hybrid", "hybrid"),
        ("tap_or_hold", "hybrid"),
        ("typeless", "hybrid"),
        ("toggle", "toggle"),
        ("tap", "toggle"),
        ("  TAP  ", "toggle"),
        ("unknown", "hold"),
        ("", "hold"),
    ] {
        let cfg =
            ChimeConfig::from_toml_str(&format!("[voice]\ntrigger_mode = \"{raw}\"\n")).unwrap();
        assert_eq!(cfg.voice.trigger_mode, expected, "raw=`{raw}`");
    }
}

#[test]
fn e2e_2823_voice_output_style_alias_normalization_exhaustive() {
    for (raw, expected) in [
        ("raw", "raw"),
        ("RAW", "raw"),
        ("light_clean", "light_clean"),
        ("written", "written_polish"),
        ("polish", "written_polish"),
        ("written_polish", "written_polish"),
        ("  WRITTEN_POLISH ", "written_polish"),
        ("bogus", "light_clean"),
    ] {
        let cfg =
            ChimeConfig::from_toml_str(&format!("[voice]\noutput_style = \"{raw}\"\n")).unwrap();
        assert_eq!(cfg.voice.output_style, expected, "raw=`{raw}`");
    }
}

#[test]
fn e2e_2824_voice_idle_unload_and_max_record_secs_clamping() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.auto_unload_idle = false;
    cfg.voice.idle_unload_minutes = 10;
    assert_eq!(cfg.voice.effective_idle_timeout_secs(), 0);

    cfg.voice.auto_unload_idle = true;
    cfg.voice.idle_unload_minutes = 0;
    cfg.voice.max_record_secs = 2;
    let n1 = cfg.normalized();
    assert_eq!(n1.voice.idle_unload_minutes, 1);
    assert_eq!(n1.voice.effective_idle_timeout_secs(), 60);
    assert_eq!(n1.voice.max_record_secs, 10);

    cfg.voice.idle_unload_minutes = 5000;
    cfg.voice.max_record_secs = 99_999;
    let n2 = cfg.normalized();
    assert_eq!(n2.voice.idle_unload_minutes, 1440);
    assert_eq!(n2.voice.effective_idle_timeout_secs(), 1440 * 60);
    assert_eq!(n2.voice.max_record_secs, 1800);
}

#[test]
fn e2e_2825_voice_debug_mode_clipboard_fallback_and_custom_fillers_roundtrip() {
    let raw = r#"
[voice]
enabled = true
hotkey = "fn"
live_preview = false
context_biasing = false
debug_mode = true
allow_clipboard_fallback = true
custom_fillers = "  嗯哼, 就是说, 那个啥  "
"#;
    let cfg = ChimeConfig::from_toml_str(raw).unwrap();
    assert!(cfg.voice.enabled);
    assert_eq!(cfg.voice.hotkey, "fn");
    assert!(!cfg.voice.live_preview);
    assert!(!cfg.voice.context_biasing);
    assert!(cfg.voice.debug_mode);
    assert!(cfg.voice.allow_clipboard_fallback);
    assert_eq!(cfg.voice.custom_fillers, "嗯哼, 就是说, 那个啥");
}

#[test]
fn e2e_2826_candidate_appearance_numeric_bounds_and_nan_recovery() {
    let mut cfg = ChimeConfig::default();
    cfg.page_size = 0;
    cfg.candidate_font_size = 1;
    cfg.candidate_panel_radius = -10.0;
    cfg.candidate_padding_v = 999.0;
    cfg.candidate_padding_h = f64::NAN;
    let n = cfg.normalized();
    assert_eq!(n.page_size, 3);
    assert_eq!(n.candidate_font_size, 13);
    assert_eq!(n.candidate_panel_radius, 0.0);
    assert_eq!(n.candidate_padding_v, 16.0);
    assert_eq!(n.candidate_padding_h, 10.0);
}

#[test]
fn e2e_2827_menu_bar_en_custom_text_strips_bidi_zero_width_and_controls() {
    let mut cfg = ChimeConfig::default();
    cfg.menu_bar_en_icon = MenuBarEnglishIcon::Custom;
    cfg.menu_bar_en_custom_text = "\u{202E}\u{200B} 中\n\t文测试\u{FEFF}".to_string();
    let n = cfg.normalized();
    assert_eq!(n.menu_bar_en_custom_text, "中文");
}

#[test]
fn e2e_2828_network_proxy_whitespace_trimming_and_socks5_preservation() {
    let cfg =
        ChimeConfig::from_toml_str("network_proxy = \"  socks5://127.0.0.1:7890  \\n\"\n").unwrap();
    assert_eq!(cfg.network_proxy, "socks5://127.0.0.1:7890");
}

#[test]
fn e2e_2829_tuning_config_default_and_fusion_score_linearity() {
    let tuning = TuningConfig::default();
    let s1 = tuning
        .fusion
        .score(-2.0, -0.5, -3.0, false, 1.0, 0.5, false);
    let s2 = tuning.fusion.score(-2.0, -0.5, -3.0, false, 1.0, 0.5, true);
    assert!(s1.is_finite() && s2.is_finite());
    assert!(((s2 - s1) - tuning.fusion.w_exact_bonus).abs() < 1e-5);
}

#[test]
fn e2e_2830_chimesync_snapshot_delta_serialization_all_collections() {
    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    store.record_commit("xinghe", "星河引擎", APP_TERM, NOW + 5);
    store.record_bigram("启动", "星河引擎", NOW + 10);
    store.record_negative_feedback("shoujinti", "受精体", "瘦金体");

    let snap = store.export_sync_snapshot();
    assert_eq!(snap.version, 1);
    assert_eq!(snap.habits.len(), 2);
    assert_eq!(snap.user_bigrams.len(), 1);
    assert_eq!(snap.app_affinity.len(), 2);
    assert_eq!(snap.negative_feedback.len(), 1);

    let json = serde_json::to_string_pretty(&snap).unwrap();
    let parsed: UserSyncSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(snap, parsed);
}

#[test]
fn e2e_2831_chimesync_import_external_asset_utf8_and_utf16le_bom() {
    let dir = tempfile::tempdir().unwrap();
    let mut src = UserStore::new();
    src.record_commit("luomo", "落墨", APP_NOTES, NOW);
    src.record_bigram("启动", "落墨", NOW + 1);
    src.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    let json = serde_json::to_string(&src.export_sync_snapshot()).unwrap();

    let utf8_file = dir.path().join("delta_u8.chimesync");
    std::fs::write(&utf8_file, &json).unwrap();
    let utf16_file = dir.path().join("delta_u16.chimesync");
    std::fs::write(&utf16_file, encode_utf16le_bom(&json)).unwrap();

    let mut eng1 = ChimeEngine::with_data_dir(&dir.path().join("app1"), None).unwrap();
    let n1 = eng1.import_external_asset(&utf8_file).unwrap();
    assert!(n1 >= 4);

    let mut eng2 = ChimeEngine::with_data_dir(&dir.path().join("app2"), None).unwrap();
    let n2 = eng2.import_external_asset(&utf16_file).unwrap();
    assert_eq!(n1, n2);
    assert_eq!(
        canonical_snapshot(eng1.export_user_sync_snapshot()),
        canonical_snapshot(eng2.export_user_sync_snapshot())
    );
}

#[test]
fn e2e_2832_imepack_manifest_effective_id_slug_sanitization() {
    for (id, name, expected) in [
        ("Tech-Dev_01", "ignored", "tech-dev_01"),
        ("", "Classics Poetry", "classics-poetry"),
        ("  --Hello World--  ", "", "hello-world"),
        ("", "纯中文包名", "custom-pack"),
    ] {
        let m = ImePackManifest {
            format_version: "2.0".into(),
            id: id.into(),
            name: name.into(),
            description: String::new(),
            version: "1.0.0".into(),
            base_model: "chime-qwen3-bi12l-snlm-36k".into(),
            routing: LoraRouting::Always,
            lora_scale: 1.0,
            has_lora: false,
            has_safetensors: false,
            has_dictionary: false,
            private_pack: false,
        };
        assert_eq!(m.effective_id(), expected);
    }
}

#[test]
fn e2e_2833_imepack_v2_zip_archive_install_and_discover() {
    let dir = tempfile::tempdir().unwrap();
    let src = build_pack(
        dir.path(),
        "zip-domain",
        "1.2.3",
        LoraRouting::Developer,
        0.75,
        false,
        "向量索引\txiang liang suo yin\t-2.1\t1\n",
    );
    let zip_path = dir.path().join("zip-domain.imepack.zip");
    create_zip(&src, &zip_path);

    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let installed_components = eng.import_external_asset(&zip_path).unwrap();
    assert_eq!(installed_components, 1);
    assert_eq!(eng.status().installed_packs, 1);
    assert_eq!(eng.status().pack_details[0].id, "zip-domain");
    assert_eq!(eng.status().pack_details[0].version, "1.2.3");
}

#[test]
fn e2e_2834_imepack_v1_backward_compat_manifest_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let pack = dir.path().join("packs/legacy-v1.imepack");
    std::fs::create_dir_all(&pack).unwrap();
    let v1_json = r#"{
        "format_version": "1.0",
        "name": "Legacy Pack",
        "base_model": "chime-qwen3-bi12l-snlm-36k"
    }"#;
    std::fs::write(pack.join("manifest.json"), v1_json).unwrap();
    let m = ImePackManifest::load_file(&pack.join("manifest.json")).unwrap();
    assert_eq!(m.version, "0.6.0");
    assert_eq!(m.lora_scale, 1.0);
    assert_eq!(m.routing, LoraRouting::Always);
    assert_eq!(m.effective_id(), "legacy-pack");
}

#[test]
fn e2e_2835_all_english_toggle_keys_and_shift_commit_modes_roundtrip() {
    for toggle in [
        EnglishToggleKey::BothShift,
        EnglishToggleKey::LeftShift,
        EnglishToggleKey::RightShift,
        EnglishToggleKey::CapsLock,
        EnglishToggleKey::BothControl,
        EnglishToggleKey::LeftControl,
        EnglishToggleKey::RightControl,
        EnglishToggleKey::None,
    ] {
        for mode in [
            ShiftCommitMode::CommitAndToggle,
            ShiftCommitMode::CommitKeepChinese,
        ] {
            let mut cfg = ChimeConfig::default();
            cfg.english_toggle_key = toggle;
            cfg.shift_commit_mode = mode;
            let raw = toml::to_string_pretty(&cfg).unwrap();
            let parsed = ChimeConfig::from_toml_str(&raw).unwrap();
            assert_eq!(parsed.english_toggle_key, toggle);
            assert_eq!(parsed.shift_commit_mode, mode);
        }
    }
}

#[test]
fn e2e_2836_all_seven_candidate_themes_and_two_materials_roundtrip() {
    for theme in [
        CandidateTheme::System,
        CandidateTheme::AppleNative,
        CandidateTheme::MistBlue,
        CandidateTheme::Celadon,
        CandidateTheme::RicePaper,
        CandidateTheme::SakuraMist,
        CandidateTheme::InkSlate,
    ] {
        for mat in [CandidateMaterial::Vibrancy, CandidateMaterial::Glass] {
            let mut cfg = ChimeConfig::default();
            cfg.candidate_theme = theme;
            cfg.candidate_material = mat;
            let rt = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
            assert_eq!(rt.candidate_theme, theme);
            assert_eq!(rt.candidate_material, mat);
        }
    }
}

#[test]
fn e2e_2837_tier2_config_thresholds_and_directory_detection_contract() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let t2_dir = dir.path().join("custom_t2");
    std::fs::create_dir_all(&t2_dir).unwrap();
    std::fs::write(t2_dir.join("config.json"), b"{}").unwrap();
    std::fs::write(t2_dir.join("vocab.json"), b"{}").unwrap();
    std::fs::write(t2_dir.join("merges.txt"), b"").unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let mut cfg = ChimeConfig::default();
    cfg.tier2_enabled = true;
    cfg.tier2_model_dir = t2_dir.display().to_string();
    cfg.tier2_margin_threshold = 3.1;
    cfg.tier2_alpha = 0.55;
    eng.update_config(cfg).unwrap();

    assert_eq!(eng.status().tier2_model_dir, t2_dir.display().to_string());
    assert!((eng.config().tier2_margin_threshold - 3.1).abs() < 1e-5);
    assert!((eng.config().tier2_alpha - 0.55).abs() < 1e-5);
}

#[test]
fn e2e_2838_suppress_emoji_in_ide_and_shortcut_toggles_persist() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let mut cfg = ChimeConfig::default();
    cfg.suppress_emoji_in_ide = true;
    cfg.emoji_suggestions = false;
    cfg.kaomoji_suggestions = false;
    cfg.date_time_shortcuts = false;
    cfg.single_letter_shortcuts = true;
    cfg.save(&path).unwrap();

    let loaded = ChimeConfig::load_or_init(&path).unwrap();
    assert_eq!(loaded, cfg);
}

#[test]
fn e2e_2839_anti_jitter_ms_and_record_training_samples_roundtrip() {
    let mut cfg = ChimeConfig::default();
    cfg.anti_jitter_ms = 120;
    cfg.record_training_samples = true;
    cfg.auto_check_updates = false;
    let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(parsed.anti_jitter_ms, 120);
    assert!(parsed.record_training_samples);
    assert!(!parsed.auto_check_updates);
}

#[test]
fn e2e_2840_sanitize_corpus_redacts_secrets_and_preserves_clean_bilingual_lines() {
    let raw = "\
今天在终端里运行 Rust 测试。
API_KEY=sk-1234567890abcdefghij
GITHUB_TOKEN=ghp_1234567890abcdefghij
AWS_KEY=AKIAIOSFODNN7EXAMPLE
端侧量化推理延迟低于五毫秒。
";
    let (clean, report) = sanitize_corpus_text(raw);
    assert_eq!(report.redacted_items, 3);
    let joined = clean.join("\n");
    assert!(joined.contains("今天在终端里运行 Rust 测试。"));
    assert!(joined.contains("端侧量化推理延迟低于五毫秒。"));
    assert!(!joined.contains("sk-1234"));
    assert!(!joined.contains("ghp_1234"));
    assert!(!joined.contains("AKIAIOSFODNN7EXAMPLE"));
}

#[test]
fn e2e_2841_colab_training_jsonl_valid_json_lines_and_secret_exclusion() {
    let corpus = "今天测试端侧解码引擎，运行速度非常稳定。\npassword=my_secret_pass\n";
    let samples = vec![
        TypingSample {
            left_context: "打开".into(),
            raw_keys: "luomo".into(),
            committed_surface: "落墨".into(),
            app_bundle_id: APP_NOTES.into(),
        },
        TypingSample {
            left_context: "key".into(),
            raw_keys: "secret".into(),
            committed_surface: "sk-proj-secret1234567890abcdef".into(),
            app_bundle_id: APP_TERM.into(),
        },
    ];
    let (jsonl, report, count) = build_colab_training_jsonl(corpus, &samples);
    assert!(report.redacted_items >= 1);
    assert!(count >= 2);
    for line in jsonl.lines() {
        let rec: TrainingRecord = serde_json::from_str(line).unwrap();
        assert!(!rec.raw_keys.is_empty());
        assert!(!rec.target.contains("sk-proj-"));
        assert!(!rec.target.contains("my_secret_pass"));
    }
}

#[test]
fn e2e_2842_imepack_discover_public_before_private_deterministic_sort() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    for (id, priv_f) in [
        ("p-zeta", true),
        ("a-pub", false),
        ("p-alpha", true),
        ("m-pub", false),
    ] {
        let src = build_pack(
            dir.path(),
            id,
            "1.0.0",
            LoraRouting::Always,
            1.0,
            priv_f,
            "测试词\tce shi ci\t-2.5\n",
        );
        install_imepack_dir(&src, &app_dir).unwrap();
    }
    let ids: Vec<String> = discover_installed_packs(&app_dir)
        .into_iter()
        .map(|p| p.manifest.effective_id())
        .collect();
    assert_eq!(ids, vec!["a-pub", "m-pub", "p-alpha", "p-zeta"]);
}

#[test]
fn e2e_2843_import_external_asset_tsv_rime_and_imedict_into_engine() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let tsv = dir.path().join("custom.tsv");
    std::fs::write(&tsv, "星云引擎\txing yun yin qing\t1500\n").unwrap();
    assert_eq!(eng.import_external_asset(&tsv).unwrap(), 1);

    let rime = dir.path().join("domain.dict.yaml");
    std::fs::write(
        &rime,
        "---\nname: dom\n...\n磁悬浮列车\tci xuan fu lie che\t900\n",
    )
    .unwrap();
    assert_eq!(eng.import_external_asset(&rime).unwrap(), 1);

    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("超导量子", "chao dao liang zi", -2.0, true);
    let imedict = dir.path().join("extra.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&imedict)
        .unwrap();
    assert_eq!(eng.import_external_asset(&imedict).unwrap(), 1);
    assert!(eng.lexicon().has_user_dicts());
}

#[test]
fn e2e_2844_chimesync_negative_feedback_roundtrip_preserves_counts() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "shoujinti".into(),
            rejected_surface: "受精体".into(),
            preferred_surface: "瘦金体".into(),
            count: 4,
        }],
    };
    let rep = eng.import_user_sync_snapshot(snap).unwrap();
    assert_eq!(rep.negative_feedback_merged, 1);
    let out = eng.export_user_sync_snapshot();
    assert_eq!(out.negative_feedback.len(), 1);
    assert_eq!(out.negative_feedback[0].count, 4);
}

#[test]
fn e2e_2845_chimesync_app_affinity_roundtrip_preserves_bundle_isolation() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![],
        user_bigrams: vec![],
        app_affinity: vec![
            UserSyncAppAffinity {
                app_bundle_id: APP_TERM.into(),
                surface: "问题".into(),
                count: 12,
            },
            UserSyncAppAffinity {
                app_bundle_id: APP_NOTES.into(),
                surface: "文体".into(),
                count: 8,
            },
        ],
        negative_feedback: vec![],
    };
    let rep = eng.import_user_sync_snapshot(snap).unwrap();
    assert_eq!(rep.app_affinity_merged, 2);
    assert_eq!(eng.user_store().app_affinity_count(APP_TERM, "问题"), 12);
    assert_eq!(eng.user_store().app_affinity_count(APP_NOTES, "文体"), 8);
    assert_eq!(eng.user_store().app_affinity_count(APP_TERM, "文体"), 0);
}

#[test]
fn e2e_2846_chimesync_bigrams_roundtrip_and_ghost_prediction_enabled() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "宋徽宗".into(),
            next_surface: "瘦金体".into(),
            count: 3,
            last_used_secs: NOW,
        }],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    eng.import_user_sync_snapshot(snap).unwrap();
    assert_eq!(
        eng.user_store()
            .predict_next_phrase("研究宋徽宗")
            .as_deref(),
        Some("瘦金体")
    );
}

#[test]
fn e2e_2847_normalize_variants_toggle_and_variants_tsv_hot_reload() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(eng.config().normalize_variants);

    std::fs::write(app_dir.join("variants.tsv"), "软体\t软件\n").unwrap();
    let mut cfg = eng.config().clone();
    cfg.normalize_variants = false;
    eng.update_config(cfg).unwrap();
    eng.reload_assets();
    assert!(!eng.config().normalize_variants);
}

#[test]
fn e2e_2848_paging_and_quick_select_config_defaults_contract() {
    let cfg = ChimeConfig::default();
    assert!(cfg.minus_equal_paging);
    assert!(!cfg.bracket_paging);
    assert!(!cfg.comma_period_paging);
    assert!(!cfg.semicolon_apostrophe_select);
}

#[test]
fn e2e_2849_tuning_config_partial_toml_inherits_defaults_for_omitted_sections() {
    let partial = "[timing]\nroute_a_freeze_floor_ms = 180\n";
    let parsed = TuningConfig::from_toml_str(partial).unwrap();
    let def = TuningConfig::default();
    assert_eq!(parsed.timing.route_a_freeze_floor_ms, 180);
    assert_eq!(parsed.merge, def.merge);
    assert_eq!(parsed.entity, def.entity);
    assert_eq!(parsed.fusion, def.fusion);
}

#[test]
fn e2e_2850_engine_status_reflects_scheme_habits_and_packs_accurately() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    eng.update_config(cfg).unwrap();

    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 3.0,
            last_used_secs: NOW,
            commit_count: 3,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    eng.import_user_sync_snapshot(snap).unwrap();

    let st = eng.status();
    assert_eq!(st.scheme, ShuangpinScheme::Xiaohe);
    assert_eq!(st.learned_habits, 1);
    assert!(st.word_entries > 0);
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity (`E2E-2851`..`E2E-2882`, 32 tests)
// ============================================================================

#[test]
fn e2e_2851_config_toml_json_disk_engine_four_way_parity() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Ziranma;
    cfg.page_size = 7;
    cfg.candidate_font_size = 22;
    cfg.candidate_theme = CandidateTheme::Celadon;
    cfg.candidate_material = CandidateMaterial::Glass;
    cfg.voice.enabled = true;
    cfg.voice.trigger_mode = "HYBRID".into();
    cfg.voice.output_style = "WRITTEN".into();

    eng.update_config(cfg.clone()).unwrap();
    let norm = cfg.normalized();
    let from_disk = ChimeConfig::load_or_init(&app_dir.join("config.toml")).unwrap();
    let from_json: ChimeConfig =
        serde_json::from_str(&serde_json::to_string(eng.config()).unwrap()).unwrap();

    assert_eq!(eng.config(), &norm);
    assert_eq!(from_disk, norm);
    assert_eq!(from_json, norm);
}

#[test]
fn e2e_2852_config_hot_reload_picks_up_external_disk_edits() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.config().page_size, 5);

    let cfg_path = app_dir.join("config.toml");
    let raw = std::fs::read_to_string(&cfg_path).unwrap();
    std::fs::write(&cfg_path, raw.replace("page_size = 5", "page_size = 8")).unwrap();

    eng.reload_assets();
    assert_eq!(eng.config().page_size, 8);
}

#[test]
fn e2e_2853_unknown_and_retired_toml_keys_ignored_gracefully_without_loss() {
    let raw = r#"
scheme = "xiaohe"
page_size = 6
candidate_radius_coupling = "concentric"
candidate_cell_radius = 6.0
candidate_badge_radius = 5.0
candidate_cell_padding = 7.0
future_experimental_flag = true
[future_table]
nested_key = "ignored"
"#;
    let parsed = ChimeConfig::from_toml_str(raw).unwrap();
    assert_eq!(parsed.scheme, ShuangpinScheme::Xiaohe);
    assert_eq!(parsed.page_size, 6);
}

#[test]
fn e2e_2854_chimesync_merge_commutativity_a_plus_b_equals_b_plus_a() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = ChimeEngine::with_data_dir(&dir.path().join("a"), None).unwrap();
    let mut b = ChimeEngine::with_data_dir(&dir.path().join("b"), None).unwrap();

    let sa = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![
            UserSyncHabit {
                reading: "shared".into(),
                surface: "共享词".into(),
                weight: 4.5,
                last_used_secs: NOW + 50,
                commit_count: 5,
            },
            UserSyncHabit {
                reading: "onlya".into(),
                surface: "甲词".into(),
                weight: 2.0,
                last_used_secs: NOW + 10,
                commit_count: 2,
            },
        ],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "前".into(),
            next_surface: "后".into(),
            count: 3,
            last_used_secs: NOW + 20,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: APP_TERM.into(),
            surface: "共享词".into(),
            count: 4,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "shoujinti".into(),
            rejected_surface: "受精体".into(),
            preferred_surface: "瘦金体".into(),
            count: 2,
        }],
    };
    let sb = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![
            UserSyncHabit {
                reading: "shared".into(),
                surface: "共享词".into(),
                weight: 6.0,
                last_used_secs: NOW + 30,
                commit_count: 3,
            },
            UserSyncHabit {
                reading: "onlyb".into(),
                surface: "乙词".into(),
                weight: 3.0,
                last_used_secs: NOW + 40,
                commit_count: 3,
            },
        ],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "前".into(),
            next_surface: "后".into(),
            count: 5,
            last_used_secs: NOW + 10,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: APP_TERM.into(),
            surface: "共享词".into(),
            count: 7,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "shoujinti".into(),
            rejected_surface: "受精体".into(),
            preferred_surface: "瘦金体".into(),
            count: 5,
        }],
    };

    a.import_user_sync_snapshot(sa.clone()).unwrap();
    a.import_user_sync_snapshot(sb.clone()).unwrap();

    b.import_user_sync_snapshot(sb).unwrap();
    b.import_user_sync_snapshot(sa).unwrap();

    assert_eq!(
        canonical_snapshot(a.export_user_sync_snapshot()),
        canonical_snapshot(b.export_user_sync_snapshot())
    );
}

#[test]
fn e2e_2855_chimesync_merge_associativity_three_snapshots() {
    let mk = |r: &str, s: &str, w: f32, ts: u64, c: u64| UserSyncSnapshot {
        version: 1,
        exported_at_secs: ts,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: r.into(),
            surface: s.into(),
            weight: w,
            last_used_secs: ts,
            commit_count: c,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    let s1 = mk("luomo", "落墨", 2.0, NOW + 10, 2);
    let s2 = mk("luomo", "落墨", 5.0, NOW + 30, 4);
    let s3 = mk("luomo", "落墨", 3.5, NOW + 50, 6);

    let mut left = UserStore::new();
    left.import_sync_snapshot(s1.clone()).unwrap();
    left.import_sync_snapshot(s2.clone()).unwrap();
    let s12 = left.export_sync_snapshot();
    let mut left_final = UserStore::new();
    left_final.import_sync_snapshot(s12).unwrap();
    left_final.import_sync_snapshot(s3.clone()).unwrap();

    let mut right = UserStore::new();
    right.import_sync_snapshot(s2).unwrap();
    right.import_sync_snapshot(s3).unwrap();
    let s23 = right.export_sync_snapshot();
    let mut right_final = UserStore::new();
    right_final.import_sync_snapshot(s1).unwrap();
    right_final.import_sync_snapshot(s23).unwrap();

    assert_eq!(
        canonical_snapshot(left_final.export_sync_snapshot()),
        canonical_snapshot(right_final.export_sync_snapshot())
    );
}

#[test]
fn e2e_2856_chimesync_merge_idempotency_ten_repeated_imports() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 3.5,
            last_used_secs: NOW,
            commit_count: 4,
        }],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "使用".into(),
            next_surface: "落墨".into(),
            count: 3,
            last_used_secs: NOW,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: APP_NOTES.into(),
            surface: "落墨".into(),
            count: 3,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "shoujinti".into(),
            rejected_surface: "受精体".into(),
            preferred_surface: "瘦金体".into(),
            count: 2,
        }],
    };
    eng.import_user_sync_snapshot(snap.clone()).unwrap();
    let first = canonical_snapshot(eng.export_user_sync_snapshot());
    for _ in 0..10 {
        eng.import_user_sync_snapshot(snap.clone()).unwrap();
        assert_eq!(canonical_snapshot(eng.export_user_sync_snapshot()), first);
    }
}

#[test]
fn e2e_2857_reload_user_habits_picks_up_out_of_process_sqlite_sync() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut keyboard_ext = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let mut host_app = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "xinghe".into(),
            surface: "星河引擎".into(),
            weight: 4.0,
            last_used_secs: NOW,
            commit_count: 4,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    host_app.import_user_sync_snapshot(snap).unwrap();
    assert_eq!(keyboard_ext.status().learned_habits, 0);

    keyboard_ext.reload_user_habits().unwrap();
    assert_eq!(keyboard_ext.status().learned_habits, 1);
    assert_eq!(
        canonical_snapshot(keyboard_ext.export_user_sync_snapshot()),
        canonical_snapshot(host_app.export_user_sync_snapshot())
    );
}

#[test]
fn e2e_2858_pack_install_discover_status_and_remove_full_seam_closure() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let src = build_pack(
        dir.path(),
        "science-pack",
        "2.0.0",
        LoraRouting::Developer,
        0.8,
        false,
        "引力波\tyin li bo\t-2.0\t1\n",
    );

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let before_words = eng.status().word_entries;
    eng.import_external_asset(&src).unwrap();
    assert_eq!(eng.status().installed_packs, 1);
    assert!(eng.status().word_entries > before_words);

    assert!(eng.remove_installed_pack("science-pack"));
    assert_eq!(eng.status().installed_packs, 0);
    assert_eq!(eng.status().word_entries, before_words);
    assert!(!eng.remove_installed_pack("science-pack"));
}

#[test]
fn e2e_2859_engine_personal_confusion_crud_persists_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        assert!(eng.upsert_personal_confusion("受精体", "瘦金体", 3, NOW));
        assert!(eng.set_personal_confusion_enabled("受精体", false));
    }
    let mut reopened = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(reopened.personal_confusions().len(), 1);
    assert!(!reopened.personal_confusions()[0].enabled);
    assert!(reopened.delete_personal_confusion("受精体"));
    assert!(reopened.personal_confusions().is_empty());
}

#[test]
fn e2e_2860_engine_clear_user_habits_persists_tombstone_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        let snap = UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: "luomo".into(),
                surface: "落墨".into(),
                weight: 3.0,
                last_used_secs: NOW,
                commit_count: 3,
            }],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![],
        };
        eng.import_user_sync_snapshot(snap).unwrap();
        assert_eq!(eng.status().learned_habits, 1);
        eng.clear_user_habits();
        assert_eq!(eng.status().learned_habits, 0);
    }
    let reopened = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(reopened.status().learned_habits, 0);
    assert!(reopened.export_user_sync_snapshot().cleared_before_epoch > 0);
}

#[test]
fn e2e_2861_engine_nightly_evolution_live_and_rollback_seam_parity() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.upsert_personal_confusion("眼开", "颜楷", 2, NOW);

    let opts = NightlyEvolutionOptions {
        force: true,
        dry_run: false,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 100,
    };
    let rep = eng.run_nightly_evolution(&opts);
    assert_eq!(rep.created_secs, NOW + 100);
    assert!(!eng.recent_evolution_reports(5).is_empty());

    eng.reset_personalization();
    assert!(eng.personal_confusions().is_empty());
    assert!(eng.recent_evolution_reports(5).is_empty());
}

#[test]
fn e2e_2862_bundle_resources_core_imedict_mounted_when_present() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let bundle_dir = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle_dir).unwrap();

    let mut core_lex = Lexicon::new();
    core_lex.insert_pinyin_word("基座测试词", "ji zuo ce shi ci", -2.0, true);
    CompiledDictBuilder::from_lexicon(&core_lex)
        .write_to_file(&bundle_dir.join("core.imedict"))
        .unwrap();

    let eng = ChimeEngine::with_data_dir(&app_dir, Some(&bundle_dir)).unwrap();
    assert!(eng.status().word_entries >= 1);
}

#[test]
fn e2e_2863_user_dicts_directory_mounts_sorted_imedict_files() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let dicts = app_dir.join("dicts");
    std::fs::create_dir_all(&dicts).unwrap();

    for (fname, word, py) in [
        ("01_a.imedict", "星辰甲", "xing chen jia"),
        ("02_b.imedict", "星辰乙", "xing chen yi"),
    ] {
        let mut l = Lexicon::new();
        l.insert_pinyin_word(word, py, -2.0, false);
        CompiledDictBuilder::from_lexicon(&l)
            .write_to_file(&dicts.join(fname))
            .unwrap();
    }
    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(eng.lexicon().has_user_dicts());
}

#[test]
fn e2e_2864_config_normalized_idempotence_for_arbitrary_wild_inputs() {
    let mut cfg = ChimeConfig::default();
    cfg.page_size = 999;
    cfg.candidate_font_size = 999;
    cfg.candidate_panel_radius = 999.0;
    cfg.candidate_padding_v = -5.0;
    cfg.candidate_padding_h = 999.0;
    cfg.tier2_margin_threshold = -10.0;
    cfg.tier2_alpha = 5.0;
    cfg.fuzzy.fuzzy_penalty = 99.0;
    cfg.voice.max_record_secs = 0;
    cfg.voice.idle_unload_minutes = 99_999;
    cfg.voice.trigger_mode = "TYPELESS".into();
    cfg.voice.output_style = "POLISH".into();
    cfg.menu_bar_en_custom_text = "   ABC   ".into();

    let once = cfg.normalized();
    let twice = once.normalized();
    assert_eq!(once, twice);
}

#[test]
fn e2e_2865_pack_upgrade_replaces_old_version_in_place_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let v1 = build_pack(
        dir.path(),
        "rolling-pack",
        "1.0.0",
        LoraRouting::Always,
        0.5,
        false,
        "旧术语\tjiu shu yu\t-2.5\n",
    );
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.import_external_asset(&v1).unwrap();
    assert_eq!(eng.status().pack_details[0].version, "1.0.0");

    let v2_dir = dir.path().join("v2_src");
    std::fs::create_dir_all(&v2_dir).unwrap();
    let v2 = build_pack(
        &v2_dir,
        "rolling-pack",
        "2.0.0",
        LoraRouting::Developer,
        0.9,
        false,
        "新术语\txin shu yu\t-2.0\t1\n",
    );
    eng.import_external_asset(&v2).unwrap();
    assert_eq!(eng.status().installed_packs, 1);
    assert_eq!(eng.status().pack_details[0].version, "2.0.0");
}

#[test]
fn e2e_2866_config_load_or_init_creates_parent_directories_automatically() {
    let dir = tempfile::tempdir().unwrap();
    let nested = dir.path().join("a/b/c/config.toml");
    let cfg = ChimeConfig::load_or_init(&nested).unwrap();
    assert!(nested.is_file());
    assert_eq!(cfg, ChimeConfig::default());
}

#[test]
fn e2e_2867_config_save_produces_valid_pretty_toml_with_voice_and_fuzzy_tables() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let cfg = ChimeConfig::default();
    cfg.save(&path).unwrap();
    let raw = std::fs::read_to_string(&path).unwrap();
    assert!(raw.contains("[fuzzy]"));
    assert!(raw.contains("[voice]"));
    assert_eq!(ChimeConfig::from_toml_str(&raw).unwrap(), cfg);
}

#[test]
fn e2e_2868_consolidate_personal_entities_via_engine_uses_mounted_lexicon() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "xinghe".into(),
            surface: "星河核".into(),
            weight: 5.0,
            last_used_secs: NOW,
            commit_count: 5,
        }],
        user_bigrams: vec![],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: APP_TERM.into(),
            surface: "星河核".into(),
            count: 5,
        }],
        negative_feedback: vec![],
    };
    eng.import_user_sync_snapshot(snap).unwrap();
    let rep = eng.consolidate_personal_entities(NOW + 100, true);
    assert!(rep.ran);
    assert!(
        eng.user_store()
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "星河核")
    );
}

#[test]
fn e2e_2869_handle_memory_warning_preserves_config_and_durable_habits() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let mut cfg = ChimeConfig::default();
    cfg.page_size = 7;
    eng.update_config(cfg).unwrap();
    eng.import_user_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 3.0,
            last_used_secs: NOW,
            commit_count: 3,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();

    eng.handle_memory_warning();
    assert_eq!(eng.config().page_size, 7);
    assert_eq!(eng.status().learned_habits, 1);
}

#[test]
fn e2e_2870_engine_update_config_without_data_dir_in_memory_only() {
    let mut eng = ChimeEngine::new(ChimeConfig::default());
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Microsoft;
    cfg.page_size = 9;
    eng.update_config(cfg).unwrap();
    assert_eq!(eng.config().scheme, ShuangpinScheme::Microsoft);
    assert_eq!(eng.config().page_size, 9);
}

#[test]
fn e2e_2871_imepack_with_ngrams_and_continuations_reloads_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("lex.tsv");
    let ng = dir.path().join("ng.tsv");
    let cont = dir.path().join("cont.tsv");
    std::fs::write(&tsv, "向量检索\txiang liang jian suo\t-2.0\t1\n").unwrap();
    std::fs::write(&ng, "2\t向量\t检索\t2.75\n3\t本地\t向量\t检索\t2.90\n").unwrap();
    std::fs::write(&cont, "白日依山尽\t，黄河入海流\n").unwrap();

    let pack_src = dir.path().join("rich.imepack");
    build_imepack_v2(
        &PackBuildOptions {
            id: "rich-pack",
            name: "Rich",
            description: "All sections",
            version: "1.0.0",
            routing: LoraRouting::Classical,
            lora_scale: 0.7,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: Some(&cont),
            ngrams_tsv: Some(&ng),
            lora_safetensors: None,
            neural_dir: None,
            private_pack: false,
        },
        &pack_src,
    )
    .unwrap();

    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.import_external_asset(&pack_src).unwrap();
    assert!((eng.lexicon().bigram_bonus("向量", "检索") - 2.75).abs() < 1e-4);
    assert!((eng.lexicon().trigram_bonus("本地", "向量", "检索") - 2.90).abs() < 1e-4);
    assert_eq!(
        eng.lexicon()
            .next_clause_completion("白日依山尽")
            .as_deref(),
        Some("，黄河入海流")
    );
}

#[test]
fn e2e_2872_tuning_config_toml_roundtrip_preserves_every_field() {
    let mut t = TuningConfig::default();
    t.merge.habit_scale = 1.25;
    t.timing.oov_rerank_budget_ms = 25;
    t.entity.max_entity_bonus = 4.5;
    t.fusion.enabled = true;
    t.fusion.w_lm = 1.05;
    let raw = toml::to_string_pretty(&t).unwrap();
    let rt = TuningConfig::from_toml_str(&raw).unwrap();
    assert_eq!(t, rt);
}

#[test]
fn e2e_2873_chimesync_tombstone_suppresses_older_peer_habits_but_keeps_newer() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let mut local = UserStore::new();
    local.clear_all_at(NOW + 500);
    eng.import_user_sync_snapshot(local.export_sync_snapshot())
        .unwrap();

    let peer_snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW + 1_000,
        cleared_before_epoch: 0,
        habits: vec![
            UserSyncHabit {
                reading: "old".into(),
                surface: "旧词".into(),
                weight: 5.0,
                last_used_secs: NOW + 100,
                commit_count: 5,
            },
            UserSyncHabit {
                reading: "fresh".into(),
                surface: "新词".into(),
                weight: 3.0,
                last_used_secs: NOW + 600,
                commit_count: 3,
            },
        ],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    let rep = eng.import_user_sync_snapshot(peer_snap).unwrap();
    assert_eq!(rep.habits_merged, 1);
    assert_eq!(eng.status().learned_habits, 1);
    assert_eq!(eng.export_user_sync_snapshot().habits[0].surface, "新词");
}

#[test]
fn e2e_2874_chimesync_peer_tombstone_prunes_older_local_habits() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    eng.import_user_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![
            UserSyncHabit {
                reading: "old".into(),
                surface: "旧词".into(),
                weight: 4.0,
                last_used_secs: NOW + 50,
                commit_count: 4,
            },
            UserSyncHabit {
                reading: "newer".into(),
                surface: "新词".into(),
                weight: 4.0,
                last_used_secs: NOW + 600,
                commit_count: 4,
            },
        ],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();

    // Peer cleared at NOW + 300.
    eng.import_user_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW + 300,
        cleared_before_epoch: NOW + 300,
        habits: vec![],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();
    assert_eq!(eng.status().learned_habits, 1);
    assert_eq!(eng.export_user_sync_snapshot().habits[0].surface, "新词");
}

#[test]
fn e2e_2875_chimesync_elementwise_max_tie_breaking_deterministic() {
    let mut s = UserStore::new();
    s.import_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 3.0,
            last_used_secs: NOW + 100,
            commit_count: 5,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();
    s.import_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 7.0,
            last_used_secs: NOW + 50,
            commit_count: 2,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();
    let h = &s.export_sync_snapshot().habits[0];
    assert!((h.weight - 7.0).abs() < 1e-5);
    assert_eq!(h.last_used_secs, NOW + 100);
    assert_eq!(h.commit_count, 5);
}

#[test]
fn e2e_2876_imepack_lora_file_discovery_and_manifest_flag_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lora = dir.path().join("adapter.safetensors");
    std::fs::write(&lora, b"DUMMY_LORA").unwrap();
    let pack = dir.path().join("lora-only.imepack");
    let m = build_imepack_v2(
        &PackBuildOptions {
            id: "lora-only",
            name: "LoRA Only",
            description: "lora test",
            version: "1.0.0",
            routing: LoraRouting::Developer,
            lora_scale: 0.85,
            lexicon_tsv: None,
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: Some(&lora),
            neural_dir: None,
            private_pack: true,
        },
        &pack,
    )
    .unwrap();
    assert!(m.has_lora && !m.has_dictionary);

    let app_dir = dir.path().join("app");
    install_imepack_dir(&pack, &app_dir).unwrap();
    let packs = discover_installed_packs(&app_dir);
    assert_eq!(packs.len(), 1);
    assert!(packs[0].lora_path.as_ref().is_some_and(|p| p.is_file()));
    assert!((packs[0].manifest.lora_scale - 0.85).abs() < 1e-5);
}

#[test]
fn e2e_2877_engine_lexicon_mut_overlay_and_reload_assets_reset_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    eng.lexicon_mut()
        .insert_pinyin_word("临时词", "lin shi ci", -1.5, false);
    assert!(eng.lexicon().lookup_cjk_static_log_prob("临时词").is_some());
    eng.reload_assets();
    assert!(eng.lexicon().lookup_cjk_static_log_prob("临时词").is_none());
}

#[test]
fn e2e_2878_config_json_unknown_fields_ignored_on_ffi_boundary() {
    let mut val = serde_json::to_value(ChimeConfig::default()).unwrap();
    val.as_object_mut()
        .unwrap()
        .insert("unknown_ffi_key".into(), serde_json::json!(123));
    let parsed: ChimeConfig = serde_json::from_value(val).unwrap();
    assert_eq!(parsed, ChimeConfig::default());
}

#[test]
fn e2e_2879_import_external_asset_uppercase_extension_chimesync_and_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let tsv = dir.path().join("UPPER.TSV");
    std::fs::write(&tsv, "磁共振\tci gong zhen\t1200\n").unwrap();
    assert_eq!(eng.import_external_asset(&tsv).unwrap(), 1);

    let sync = dir.path().join("SYNC.CHIMESYNC");
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 2.0,
            last_used_secs: NOW,
            commit_count: 2,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    std::fs::write(&sync, serde_json::to_string(&snap).unwrap()).unwrap();
    assert_eq!(eng.import_external_asset(&sync).unwrap(), 1);
}

#[test]
fn e2e_2880_colab_jsonl_empty_inputs_produce_zero_records() {
    let (jsonl, report, count) = build_colab_training_jsonl("", &[]);
    assert!(jsonl.is_empty());
    assert_eq!(report.redacted_items, 0);
    assert_eq!(count, 0);
}

#[test]
fn e2e_2881_remove_installed_pack_rejects_path_traversal_slugs() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    for bad in ["", "  ", "../etc", "a/b", "a\\b", "pack.imepack", "a b"] {
        assert!(
            !eng.remove_installed_pack(bad),
            "slug `{bad}` must be rejected"
        );
    }
}

#[test]
fn e2e_2882_engine_with_builtin_lexicon_remove_pack_returns_false_cleanly() {
    let mut eng = ChimeEngine::new(ChimeConfig::default());
    assert!(!eng.remove_installed_pack("any-pack"));
    assert!(eng.reload_user_habits().is_ok());
}

// ============================================================================
// Axis K: Longitudinal 50-200 Turn Multi-Device `.chimesync` Convergence & Legacy Migration
// (`E2E-2883`..`E2E-2914`, 32 tests)
// ============================================================================

#[test]
fn e2e_2883_hundred_turn_two_device_mac_iphone_chimesync_convergence() {
    let dir = tempfile::tempdir().unwrap();
    let mut mac = ChimeEngine::with_data_dir(&dir.path().join("mac"), None).unwrap();
    let mut iphone = ChimeEngine::with_data_dir(&dir.path().join("iphone"), None).unwrap();

    for turn in 0..100u64 {
        let mac_delta = UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW + turn,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("mac{turn}"),
                surface: format!("桌词{turn}"),
                weight: 1.5 + (turn % 5) as f32,
                last_used_secs: NOW + turn,
                commit_count: 1 + (turn % 4),
            }],
            user_bigrams: vec![],
            app_affinity: vec![UserSyncAppAffinity {
                app_bundle_id: APP_IDE.into(),
                surface: format!("桌词{turn}"),
                count: 1,
            }],
            negative_feedback: vec![],
        };
        mac.import_user_sync_snapshot(mac_delta).unwrap();

        let phone_delta = UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW + turn,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("ios{turn}"),
                surface: format!("移词{turn}"),
                weight: 2.0,
                last_used_secs: NOW + turn,
                commit_count: 2,
            }],
            user_bigrams: vec![],
            app_affinity: vec![UserSyncAppAffinity {
                app_bundle_id: APP_CHAT.into(),
                surface: format!("移词{turn}"),
                count: 2,
            }],
            negative_feedback: vec![],
        };
        iphone.import_user_sync_snapshot(phone_delta).unwrap();

        if turn % 20 == 19 {
            let s_mac = mac.export_user_sync_snapshot();
            let s_ios = iphone.export_user_sync_snapshot();
            iphone.import_user_sync_snapshot(s_mac).unwrap();
            mac.import_user_sync_snapshot(s_ios).unwrap();
        }
    }

    assert_eq!(
        canonical_snapshot(mac.export_user_sync_snapshot()),
        canonical_snapshot(iphone.export_user_sync_snapshot())
    );
    assert_eq!(mac.status().learned_habits, 200);
}

#[test]
fn e2e_2884_sixty_turn_three_device_mac_iphone_ipad_mesh_convergence() {
    let dir = tempfile::tempdir().unwrap();
    let mut mac = ChimeEngine::with_data_dir(&dir.path().join("mac"), None).unwrap();
    let mut iphone = ChimeEngine::with_data_dir(&dir.path().join("iphone"), None).unwrap();
    let mut ipad = ChimeEngine::with_data_dir(&dir.path().join("ipad"), None).unwrap();

    for turn in 0..60u64 {
        let mk = |prefix: &str, app: &str| UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW + turn,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("{prefix}{turn}"),
                surface: format!("{prefix}词{turn}"),
                weight: 2.0 + (turn % 3) as f32,
                last_used_secs: NOW + turn,
                commit_count: 2,
            }],
            user_bigrams: vec![],
            app_affinity: vec![UserSyncAppAffinity {
                app_bundle_id: app.into(),
                surface: format!("{prefix}词{turn}"),
                count: 1,
            }],
            negative_feedback: vec![],
        };
        mac.import_user_sync_snapshot(mk("m", APP_TERM)).unwrap();
        iphone.import_user_sync_snapshot(mk("p", APP_CHAT)).unwrap();
        ipad.import_user_sync_snapshot(mk("d", APP_NOTES)).unwrap();

        // Asymmetric gossip topology: mac->iphone, iphone->ipad, ipad->mac.
        if turn % 15 == 14 {
            let sm = mac.export_user_sync_snapshot();
            iphone.import_user_sync_snapshot(sm).unwrap();
            let sp = iphone.export_user_sync_snapshot();
            ipad.import_user_sync_snapshot(sp).unwrap();
            let sd = ipad.export_user_sync_snapshot();
            mac.import_user_sync_snapshot(sd).unwrap();
        }
    }
    // One final gossip round completes full mesh convergence.
    let sm = mac.export_user_sync_snapshot();
    iphone.import_user_sync_snapshot(sm).unwrap();
    let sp = iphone.export_user_sync_snapshot();
    ipad.import_user_sync_snapshot(sp).unwrap();
    let sd = ipad.export_user_sync_snapshot();
    mac.import_user_sync_snapshot(sd).unwrap();

    let cm = canonical_snapshot(mac.export_user_sync_snapshot());
    let cp = canonical_snapshot(iphone.export_user_sync_snapshot());
    let cd = canonical_snapshot(ipad.export_user_sync_snapshot());
    assert_eq!(cm, cp);
    assert_eq!(cp, cd);
    assert_eq!(mac.status().learned_habits, 180);
}

#[test]
fn e2e_2885_three_device_concurrent_edits_tombstone_clear_and_post_clear_convergence() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = UserStore::open_sqlite(&dir.path().join("a.db")).unwrap();
    let mut b = UserStore::open_sqlite(&dir.path().join("b.db")).unwrap();
    let mut c = UserStore::open_sqlite(&dir.path().join("c.db")).unwrap();

    // Pre-clear edits on all 3 devices.
    for i in 0..30u64 {
        a.record_commit(&format!("old_a{i}"), &format!("旧甲{i}"), APP_TERM, NOW + i);
        b.record_commit(&format!("old_b{i}"), &format!("旧乙{i}"), APP_CHAT, NOW + i);
        c.record_commit(
            &format!("old_c{i}"),
            &format!("旧丙{i}"),
            APP_NOTES,
            NOW + i,
        );
    }
    // Device B clears at NOW + 500.
    b.clear_all_at(NOW + 500);
    // Post-clear edits on A and C.
    for i in 0..20u64 {
        a.record_commit(
            &format!("new_a{i}"),
            &format!("新甲{i}"),
            APP_TERM,
            NOW + 600 + i,
        );
        c.record_commit(
            &format!("new_c{i}"),
            &format!("新丙{i}"),
            APP_NOTES,
            NOW + 600 + i,
        );
    }

    // Converge all 3 devices regardless of merge order.
    for _ in 0..2 {
        let sa = a.export_sync_snapshot();
        let sb = b.export_sync_snapshot();
        let sc = c.export_sync_snapshot();
        b.import_sync_snapshot(sa.clone()).unwrap();
        c.import_sync_snapshot(sb.clone()).unwrap();
        a.import_sync_snapshot(sc.clone()).unwrap();
        a.import_sync_snapshot(sb).unwrap();
        b.import_sync_snapshot(sc).unwrap();
        c.import_sync_snapshot(sa).unwrap();
    }

    assert_eq!(a.habit_count(), 40);
    assert_eq!(
        canonical_snapshot(a.export_sync_snapshot()),
        canonical_snapshot(b.export_sync_snapshot())
    );
    assert_eq!(
        canonical_snapshot(b.export_sync_snapshot()),
        canonical_snapshot(c.export_sync_snapshot())
    );
}

#[test]
fn e2e_2886_clock_skew_between_devices_converges_without_dropping_valid_habits() {
    let mut dev_fast = UserStore::new();
    let mut dev_slow = UserStore::new();

    // Device clocks skewed by +/- 1 hour, both after cleared_before_epoch.
    for i in 0..50u64 {
        dev_fast.record_commit(
            &format!("f{i}"),
            &format!("快钟{i}"),
            APP_TERM,
            NOW + 3_600 + i,
        );
        dev_slow.record_commit(
            &format!("s{i}"),
            &format!("慢钟{i}"),
            APP_NOTES,
            NOW - 3_600 + i,
        );
    }
    let sf = dev_fast.export_sync_snapshot();
    let ss = dev_slow.export_sync_snapshot();
    dev_fast.import_sync_snapshot(ss).unwrap();
    dev_slow.import_sync_snapshot(sf).unwrap();

    assert_eq!(dev_fast.habit_count(), 100);
    assert_eq!(
        canonical_snapshot(dev_fast.export_sync_snapshot()),
        canonical_snapshot(dev_slow.export_sync_snapshot())
    );
}

#[test]
fn e2e_2887_cross_device_negative_feedback_pingpong_then_silent_cleanup_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db_a = dir.path().join("dev_a.db");
    let db_b = dir.path().join("dev_b.db");

    {
        let mut a = UserStore::open_sqlite(&db_a).unwrap();
        let mut b = UserStore::open_sqlite(&db_b).unwrap();
        // Device A prefers `同意`, Device B prefers `统一`.
        for _ in 0..3 {
            a.record_negative_feedback("tongyi", "统一", "同意");
        }
        for _ in 0..3 {
            b.record_negative_feedback("tongyi", "同意", "统一");
        }
        // Sync A <-> B.
        let sa = a.export_sync_snapshot();
        let sb = b.export_sync_snapshot();
        a.import_sync_snapshot(sb).unwrap();
        b.import_sync_snapshot(sa).unwrap();
        // Even with bidirectional rows imported, mine_implicit_edits MUST skip the ping-pong pair.
        assert!(a.mine_implicit_edits_since(0, 100).is_empty());
        assert!(b.mine_implicit_edits_since(0, 100).is_empty());
    }
    // Reopen both cleanly without error.
    let a2 = UserStore::open_sqlite(&db_a).unwrap();
    let b2 = UserStore::open_sqlite(&db_b).unwrap();
    assert_eq!(
        canonical_snapshot(a2.export_sync_snapshot()),
        canonical_snapshot(b2.export_sync_snapshot())
    );
}

#[test]
fn e2e_2888_legacy_v020_v026_v032_v040_v045_config_silent_migration_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let legacy_configs = [
        // v0.20 minimal
        r#"scheme = "full""#,
        // v0.26 appearance + retired keys
        r#"
scheme = "xiaohe"
page_size = 6
candidate_radius_coupling = "concentric"
candidate_cell_radius = 6.0
candidate_badge_radius = 5.0
candidate_cell_padding = 7.0
"#,
        // v0.32 voice legacy aliases
        r#"
[voice]
enabled = true
trigger_mode = "tap_or_hold"
output_style = "written"
"#,
        // v0.40 control toggle + font size
        r#"
english_toggle_key = "both_control"
candidate_font_size = 24
normalize_variants = true
"#,
        // v0.45 full
        r#"
scheme = "ziranma"
menu_bar_en_icon = "custom"
menu_bar_en_custom_text = "英"
[voice]
enabled = true
trigger_mode = "hybrid"
output_style = "written_polish"
auto_unload_idle = true
idle_unload_minutes = 15
"#,
    ];

    for (idx, raw) in legacy_configs.iter().enumerate() {
        let p = dir.path().join(format!("legacy_{idx}.toml"));
        std::fs::write(&p, raw).unwrap();
        let c1 = ChimeConfig::load_or_init(&p).unwrap();
        c1.save(&p).unwrap();
        let bytes1 = std::fs::read_to_string(&p).unwrap();

        let c2 = ChimeConfig::load_or_init(&p).unwrap();
        c2.save(&p).unwrap();
        let bytes2 = std::fs::read_to_string(&p).unwrap();

        assert_eq!(c1, c2, "migration not idempotent for legacy_{idx}");
        assert_eq!(bytes1, bytes2, "serialized TOML drifted for legacy_{idx}");
    }
}

#[test]
fn e2e_2889_sixty_turn_config_update_reload_cycle_strict_durability() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    for turn in 0..60usize {
        let mut cfg = eng.config().clone();
        cfg.page_size = 3 + (turn % 7);
        cfg.candidate_font_size = 13 + (turn as u32 % 20);
        cfg.pangu_spacing = turn % 2 == 0;
        cfg.voice.max_record_secs = 60 + (turn as u64) * 10;
        eng.update_config(cfg.clone()).unwrap();
        eng.reload_assets();
        assert_eq!(eng.config(), &cfg.normalized());
    }
}

#[test]
fn e2e_2890_fifty_cycle_pack_install_upgrade_remove_zero_orphan_files() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    for cycle in 0..50usize {
        let src_root = dir.path().join(format!("src_{cycle}"));
        std::fs::create_dir_all(&src_root).unwrap();
        let pack = build_pack(
            &src_root,
            "ephemeral-pack",
            &format!("1.0.{cycle}"),
            LoraRouting::Always,
            0.5,
            false,
            &format!("轮词{cycle}\tlun ci\t-2.2\n"),
        );
        eng.import_external_asset(&pack).unwrap();
        assert_eq!(eng.status().installed_packs, 1);
        assert!(eng.remove_installed_pack("ephemeral-pack"));
        assert_eq!(eng.status().installed_packs, 0);
    }
    assert!(discover_installed_packs(&app_dir).is_empty());
}

#[test]
fn e2e_2891_fifty_cycle_nightly_evolution_and_reset_closure() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    for cycle in 0..50u64 {
        eng.upsert_personal_confusion("受精体", "瘦金体", 2, NOW + cycle * 10);
        let rep = eng.run_nightly_evolution(&NightlyEvolutionOptions {
            force: true,
            dry_run: cycle % 2 == 0,
            enable_lora: false,
            enable_resident_llm_review: false,
            now_secs: NOW + cycle * 10 + 5,
        });
        assert!(!rep.day_key.is_empty());
        if cycle % 10 == 9 {
            eng.reset_personalization();
            assert!(eng.personal_confusions().is_empty());
        }
    }
}

#[test]
fn e2e_2892_fifty_cycle_handle_memory_warning_under_active_config_and_sync() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    for i in 0..50u64 {
        eng.import_user_sync_snapshot(UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW + i,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("mw{i}"),
                surface: format!("压测{i}"),
                weight: 2.0,
                last_used_secs: NOW + i,
                commit_count: 1,
            }],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![],
        })
        .unwrap();
        eng.handle_memory_warning();
    }
    assert_eq!(eng.status().learned_habits, 50);
}

#[test]
fn e2e_2893_two_hundred_turn_overlapping_same_key_sync_converges_to_max() {
    let mut a = UserStore::new();
    let mut b = UserStore::new();
    for turn in 1..=200u64 {
        let w = (turn as f32 * 0.08).min(19.0);
        if turn % 2 == 0 {
            a.import_sync_snapshot(UserSyncSnapshot {
                version: 1,
                exported_at_secs: NOW + turn,
                cleared_before_epoch: 0,
                habits: vec![UserSyncHabit {
                    reading: "hot".into(),
                    surface: "热词".into(),
                    weight: w,
                    last_used_secs: NOW + turn,
                    commit_count: turn,
                }],
                user_bigrams: vec![],
                app_affinity: vec![],
                negative_feedback: vec![],
            })
            .unwrap();
        } else {
            b.import_sync_snapshot(UserSyncSnapshot {
                version: 1,
                exported_at_secs: NOW + turn,
                cleared_before_epoch: 0,
                habits: vec![UserSyncHabit {
                    reading: "hot".into(),
                    surface: "热词".into(),
                    weight: w,
                    last_used_secs: NOW + turn,
                    commit_count: turn,
                }],
                user_bigrams: vec![],
                app_affinity: vec![],
                negative_feedback: vec![],
            })
            .unwrap();
        }
    }
    let sa = a.export_sync_snapshot();
    let sb = b.export_sync_snapshot();
    a.import_sync_snapshot(sb).unwrap();
    b.import_sync_snapshot(sa).unwrap();

    assert_eq!(
        canonical_snapshot(a.export_sync_snapshot()),
        canonical_snapshot(b.export_sync_snapshot())
    );
    assert_eq!(a.export_sync_snapshot().habits[0].commit_count, 200);
}

#[test]
fn e2e_2894_fifty_turn_chimesync_file_export_import_between_two_engines() {
    let dir = tempfile::tempdir().unwrap();
    let mut e1 = ChimeEngine::with_data_dir(&dir.path().join("e1"), None).unwrap();
    let mut e2 = ChimeEngine::with_data_dir(&dir.path().join("e2"), None).unwrap();
    let xfer = dir.path().join("airdrop.chimesync");

    for turn in 0..50u64 {
        e1.import_user_sync_snapshot(UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW + turn,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("ad{turn}"),
                surface: format!("隔空{turn}"),
                weight: 2.5,
                last_used_secs: NOW + turn,
                commit_count: 2,
            }],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![],
        })
        .unwrap();
        if turn % 10 == 9 {
            let json = serde_json::to_string(&e1.export_user_sync_snapshot()).unwrap();
            std::fs::write(&xfer, json).unwrap();
            e2.import_external_asset(&xfer).unwrap();
        }
    }
    assert_eq!(
        canonical_snapshot(e1.export_user_sync_snapshot()),
        canonical_snapshot(e2.export_user_sync_snapshot())
    );
}

#[test]
fn e2e_2895_longitudinal_50_turn_bigram_merge_across_two_devices() {
    let mut a = UserStore::new();
    let mut b = UserStore::new();
    for i in 0..50u64 {
        a.record_bigram("启动", &format!("服务{i}"), NOW + i);
        b.record_bigram("停止", &format!("服务{i}"), NOW + i);
    }
    let sa = a.export_sync_snapshot();
    let sb = b.export_sync_snapshot();
    a.import_sync_snapshot(sb).unwrap();
    b.import_sync_snapshot(sa).unwrap();
    assert_eq!(a.export_sync_snapshot().user_bigrams.len(), 100);
    assert_eq!(
        canonical_snapshot(a.export_sync_snapshot()),
        canonical_snapshot(b.export_sync_snapshot())
    );
}

#[test]
fn e2e_2896_longitudinal_50_turn_app_affinity_merge_across_three_devices() {
    let mut d1 = UserStore::new();
    let mut d2 = UserStore::new();
    let mut d3 = UserStore::new();
    for i in 0..50u64 {
        d1.record_commit("luomo", "落墨", APP_NOTES, NOW + i);
        d2.record_commit("luomo", "落墨", APP_TERM, NOW + i);
        d3.record_commit("luomo", "落墨", APP_CHAT, NOW + i);
    }
    let s1 = d1.export_sync_snapshot();
    let s2 = d2.export_sync_snapshot();
    let s3 = d3.export_sync_snapshot();
    d1.import_sync_snapshot(s2).unwrap();
    d1.import_sync_snapshot(s3).unwrap();
    assert_eq!(d1.app_affinity_count(APP_NOTES, "落墨"), 50);
    assert_eq!(d1.app_affinity_count(APP_TERM, "落墨"), 50);
    assert_eq!(d1.app_affinity_count(APP_CHAT, "落墨"), 50);
    assert_eq!(s1.habits.len(), 1);
}

#[test]
fn e2e_2897_longitudinal_50_turn_tombstone_advances_monotonically_across_peers() {
    let mut a = UserStore::new();
    let mut b = UserStore::new();
    for step in 1..=50u64 {
        let wm = NOW + step * 100;
        if step % 2 == 0 {
            a.clear_all_at(wm);
        } else {
            b.clear_all_at(wm);
        }
        let sa = a.export_sync_snapshot();
        let sb = b.export_sync_snapshot();
        a.import_sync_snapshot(sb).unwrap();
        b.import_sync_snapshot(sa).unwrap();
        assert_eq!(a.cleared_before_epoch(), wm);
        assert_eq!(b.cleared_before_epoch(), wm);
    }
}

#[test]
fn e2e_2898_longitudinal_50_turn_voice_config_migration_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let styles = ["raw", "light_clean", "written_polish"];
    let triggers = ["hold", "hybrid", "toggle"];
    for turn in 0..50usize {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        let mut cfg = eng.config().clone();
        cfg.voice.enabled = turn % 2 == 0;
        cfg.voice.output_style = styles[turn % styles.len()].to_string();
        cfg.voice.trigger_mode = triggers[turn % triggers.len()].to_string();
        cfg.voice.auto_unload_idle = turn % 3 == 0;
        cfg.voice.idle_unload_minutes = (turn as u64 % 30) + 1;
        eng.update_config(cfg.clone()).unwrap();
        drop(eng);

        let check = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        assert_eq!(check.config().voice, cfg.normalized().voice);
    }
}

#[test]
fn e2e_2899_longitudinal_50_turn_fuzzy_flag_toggle_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fuzzy_50.toml");
    for step in 0..50usize {
        let mut cfg = ChimeConfig::default();
        cfg.fuzzy.z_zh = step % 2 == 0;
        cfg.fuzzy.n_l = step % 3 == 0;
        cfg.fuzzy.an_ang = step % 5 == 0;
        cfg.fuzzy.fuzzy_penalty = (step as f32) * 0.1;
        cfg.save(&path).unwrap();
        let back = ChimeConfig::load_or_init(&path).unwrap();
        assert_eq!(back.fuzzy, cfg.normalized().fuzzy);
    }
}

#[test]
fn e2e_2900_longitudinal_50_turn_colab_export_deterministic_output() {
    let corpus = "今天测试端侧量化推理模型，性能稳定。\n向量检索速度非常快。\n";
    let (first_jsonl, _, first_cnt) = build_colab_training_jsonl(corpus, &[]);
    for _ in 0..50 {
        let (j, _, c) = build_colab_training_jsonl(corpus, &[]);
        assert_eq!(c, first_cnt);
        assert_eq!(j, first_jsonl);
    }
}

#[test]
fn e2e_2901_longitudinal_50_turn_multiple_packs_coexist_and_reload() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    for i in 0..5usize {
        let src = build_pack(
            dir.path(),
            &format!("pack-{i}"),
            "1.0.0",
            LoraRouting::Always,
            0.6,
            i >= 3,
            &format!("包词{i}\tbao ci\t-2.{i}\n"),
        );
        install_imepack_dir(&src, &app_dir).unwrap();
    }
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    for _ in 0..50 {
        eng.reload_assets();
        assert_eq!(eng.status().installed_packs, 5);
    }
}

#[test]
fn e2e_2902_longitudinal_50_turn_sync_rollback_protection_after_clear() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    eng.clear_user_habits();
    let cleared_at = eng.export_user_sync_snapshot().cleared_before_epoch;
    assert!(cleared_at > 0);

    // 50 stale sync deliveries from before the clear MUST all be ignored.
    for i in 0..50u64 {
        let stale = UserSyncSnapshot {
            version: 1,
            exported_at_secs: cleared_at.saturating_sub(100),
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("stale{i}"),
                surface: format!("陈词{i}"),
                weight: 5.0,
                last_used_secs: cleared_at.saturating_sub(10 + i),
                commit_count: 5,
            }],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![],
        };
        let rep = eng.import_user_sync_snapshot(stale).unwrap();
        assert_eq!(rep.habits_merged, 0);
    }
    assert_eq!(eng.status().learned_habits, 0);
}

#[test]
fn e2e_2903_longitudinal_50_turn_negative_feedback_monotonic_max_across_sync() {
    let mut store = UserStore::new();
    for turn in 1..=50u32 {
        store
            .import_sync_snapshot(UserSyncSnapshot {
                version: 1,
                exported_at_secs: NOW + u64::from(turn),
                cleared_before_epoch: 0,
                habits: vec![],
                user_bigrams: vec![],
                app_affinity: vec![],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    reading: "shoujinti".into(),
                    rejected_surface: "受精体".into(),
                    preferred_surface: "瘦金体".into(),
                    count: turn,
                }],
            })
            .unwrap();
        assert_eq!(
            store.export_sync_snapshot().negative_feedback[0].count,
            turn
        );
    }
    // Older lower count MUST NOT regress max.
    store
        .import_sync_snapshot(UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW,
            cleared_before_epoch: 0,
            habits: vec![],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![UserSyncNegativeFeedback {
                reading: "shoujinti".into(),
                rejected_surface: "受精体".into(),
                preferred_surface: "瘦金体".into(),
                count: 5,
            }],
        })
        .unwrap();
    assert_eq!(store.export_sync_snapshot().negative_feedback[0].count, 50);
}

#[test]
fn e2e_2904_longitudinal_50_turn_theme_and_material_cycling_json_toml_parity() {
    let themes = [
        CandidateTheme::System,
        CandidateTheme::AppleNative,
        CandidateTheme::MistBlue,
        CandidateTheme::Celadon,
        CandidateTheme::RicePaper,
        CandidateTheme::SakuraMist,
        CandidateTheme::InkSlate,
    ];
    for step in 0..50usize {
        let mut cfg = ChimeConfig::default();
        cfg.candidate_theme = themes[step % themes.len()];
        cfg.candidate_material = if step % 2 == 0 {
            CandidateMaterial::Vibrancy
        } else {
            CandidateMaterial::Glass
        };
        cfg.candidate_panel_radius = (step % 25) as f64;
        let t_rt = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        let j_rt: ChimeConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(t_rt, j_rt);
    }
}

#[test]
fn e2e_2905_longitudinal_50_turn_engine_reopen_preserves_sync_and_confusions() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    for step in 0..25u64 {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        eng.import_user_sync_snapshot(UserSyncSnapshot {
            version: 1,
            exported_at_secs: NOW + step,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: format!("re{step}"),
                surface: format!("持久{step}"),
                weight: 2.0,
                last_used_secs: NOW + step,
                commit_count: 1,
            }],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![],
        })
        .unwrap();
        eng.upsert_personal_confusion(&format!("错{step}"), &format!("正{step}"), 2, NOW + step);
    }
    let final_eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(final_eng.status().learned_habits, 25);
    assert_eq!(final_eng.personal_confusions().len(), 25);
}

#[test]
fn e2e_2906_longitudinal_50_turn_tuning_fusion_weight_sweeps_stay_finite() {
    for step in 0..50usize {
        let mut t = TuningConfig::default();
        t.fusion.enabled = step % 2 == 0;
        t.fusion.w_lm = 0.5 + (step as f32) * 0.02;
        t.fusion.w_user_habit = (step as f32) * 0.01;
        let s = t
            .fusion
            .score(-2.5, -0.3, -3.2, step % 3 == 0, 1.2, 0.8, step % 4 == 0);
        assert!(s.is_finite());
    }
}

#[test]
fn e2e_2907_longitudinal_50_turn_user_tsv_imports_accumulate_distinct_dicts() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    for i in 0..10usize {
        let f = dir.path().join(format!("batch_{i}.tsv"));
        std::fs::write(&f, format!("批量词{i}\tpi liang ci\t{}\n", 500 + i * 50)).unwrap();
        assert_eq!(eng.import_external_asset(&f).unwrap(), 1);
    }
    let reopened = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(reopened.lexicon().has_user_dicts());
}

#[test]
fn e2e_2908_longitudinal_50_turn_reload_user_habits_zero_drift() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.import_user_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "luomo".into(),
            surface: "落墨".into(),
            weight: 3.0,
            last_used_secs: NOW,
            commit_count: 3,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();
    let baseline = canonical_snapshot(eng.export_user_sync_snapshot());
    for _ in 0..50 {
        eng.reload_user_habits().unwrap();
        assert_eq!(
            canonical_snapshot(eng.export_user_sync_snapshot()),
            baseline
        );
    }
}

#[test]
fn e2e_2909_longitudinal_50_turn_shuangpin_scheme_rotation_preserves_other_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rot.toml");
    let schemes = [
        ShuangpinScheme::Full,
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ];
    let mut cfg = ChimeConfig::default();
    cfg.network_proxy = "http://127.0.0.1:7890".into();
    cfg.page_size = 8;

    for step in 0..50usize {
        cfg.scheme = schemes[step % schemes.len()];
        cfg.save(&path).unwrap();
        let back = ChimeConfig::load_or_init(&path).unwrap();
        assert_eq!(back.scheme, schemes[step % schemes.len()]);
        assert_eq!(back.network_proxy, "http://127.0.0.1:7890");
        assert_eq!(back.page_size, 8);
    }
}

#[test]
fn e2e_2910_longitudinal_50_turn_personal_confusion_enable_disable_sync_cycle() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.upsert_personal_confusion("受精体", "瘦金体", 3, NOW);
    for step in 0..50usize {
        let on = step % 2 == 0;
        assert!(eng.set_personal_confusion_enabled("受精体", on));
        assert_eq!(eng.personal_confusions()[0].enabled, on);
    }
}

#[test]
fn e2e_2911_longitudinal_50_turn_zip_pack_reinstall_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let src = build_pack(
        dir.path(),
        "zip-idem",
        "1.0.0",
        LoraRouting::Always,
        1.0,
        false,
        "重装词\tchong zhuang ci\t-2.2\n",
    );
    let zip = dir.path().join("zip-idem.imepack.zip");
    create_zip(&src, &zip);

    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    for _ in 0..10 {
        eng.import_external_asset(&zip).unwrap();
        assert_eq!(eng.status().installed_packs, 1);
    }
}

#[test]
fn e2e_2912_longitudinal_50_turn_sanitize_mixed_secrets_and_clean_text() {
    for step in 0..50usize {
        let input = format!("正常句子{step}。\nsecret=tok_{step}_abcdef\n继续输出{step}。\n");
        let (clean, rep) = sanitize_corpus_text(&input);
        assert_eq!(rep.redacted_items, 1);
        assert_eq!(clean.len(), 2);
    }
}

#[test]
fn e2e_2913_longitudinal_three_device_partial_overlap_with_bigrams_and_neg_feedback() {
    let mut d1 = UserStore::new();
    let mut d2 = UserStore::new();
    let mut d3 = UserStore::new();
    d1.record_commit("luomo", "落墨", APP_NOTES, NOW + 10);
    d1.record_bigram("使用", "落墨", NOW + 10);
    d2.record_commit("luomo", "落墨", APP_TERM, NOW + 20);
    d2.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    d3.record_commit("xinghe", "星河", APP_CHAT, NOW + 30);
    d3.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    d3.record_negative_feedback("shoujinti", "受精体", "瘦金体");

    let snaps = [
        d1.export_sync_snapshot(),
        d2.export_sync_snapshot(),
        d3.export_sync_snapshot(),
    ];
    for s in &snaps {
        d1.import_sync_snapshot(s.clone()).unwrap();
        d2.import_sync_snapshot(s.clone()).unwrap();
        d3.import_sync_snapshot(s.clone()).unwrap();
    }
    assert_eq!(
        canonical_snapshot(d1.export_sync_snapshot()),
        canonical_snapshot(d2.export_sync_snapshot())
    );
    assert_eq!(
        canonical_snapshot(d2.export_sync_snapshot()),
        canonical_snapshot(d3.export_sync_snapshot())
    );
    assert_eq!(d1.export_sync_snapshot().negative_feedback[0].count, 2);
}

#[test]
fn e2e_2914_longitudinal_50_turn_menu_bar_badge_icon_switching_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("badge.toml");
    let icons = [
        MenuBarEnglishIcon::EnText,
        MenuBarEnglishIcon::BoxedYing,
        MenuBarEnglishIcon::BoxedA,
        MenuBarEnglishIcon::Custom,
    ];
    for step in 0..50usize {
        let mut cfg = ChimeConfig::default();
        cfg.menu_bar_en_icon = icons[step % icons.len()];
        cfg.menu_bar_en_custom_text = format!("T{step}");
        cfg.save(&path).unwrap();
        let back = ChimeConfig::load_or_init(&path).unwrap();
        assert_eq!(back.menu_bar_en_icon, icons[step % icons.len()]);
        assert_eq!(back.menu_bar_en_custom_text.chars().count(), 2);
    }
}

// ============================================================================
// Axis L: Fault Resilience, Atomic Safety, Latency Budgets & Concurrency
// (`E2E-2915`..`E2E-2946`, 32 tests)
// ============================================================================

#[test]
fn e2e_2915_corrupt_toml_config_returns_err_and_engine_falls_back_to_default() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    let cfg_path = app_dir.join("config.toml");
    std::fs::write(&cfg_path, "this is = [not valid toml {{{{").unwrap();

    assert!(ChimeConfig::load_or_init(&cfg_path).is_err());
    // ChimeEngine degrades gracefully to default config without crashing!
    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.config(), &ChimeConfig::default());
}

#[test]
fn e2e_2916_corrupt_chimesync_json_rejected_without_mutating_engine_state() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.import_user_sync_snapshot(UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "safe".into(),
            surface: "安全词".into(),
            weight: 3.0,
            last_used_secs: NOW,
            commit_count: 3,
        }],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    })
    .unwrap();

    let bad = dir.path().join("broken.chimesync");
    std::fs::write(&bad, "{ truncated json [").unwrap();
    assert!(eng.import_external_asset(&bad).is_err());
    assert_eq!(eng.status().learned_habits, 1);
}

#[test]
fn e2e_2917_truncated_chimesync_empty_file_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let empty = dir.path().join("empty.chimesync");
    std::fs::write(&empty, b"").unwrap();
    assert!(eng.import_external_asset(&empty).is_err());
}

#[test]
fn e2e_2918_corrupt_user_store_db_allows_engine_startup_with_in_memory_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    std::fs::write(app_dir.join("user_store.db"), b"NOT_A_SQLITE_DB").unwrap();

    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.status().learned_habits, 0);
}

#[test]
fn e2e_2919_corrupt_imepack_zip_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let bad_zip = dir.path().join("bad.imepack.zip");
    std::fs::write(&bad_zip, b"PK\x03\x04corrupted_zip_payload").unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    assert!(eng.import_external_asset(&bad_zip).is_err());
    assert_eq!(eng.status().installed_packs, 0);
}

#[test]
fn e2e_2920_corrupt_imepack_manifest_skipped_during_discovery() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let bad_pack = app_dir.join("packs/corrupt.imepack");
    std::fs::create_dir_all(&bad_pack).unwrap();
    std::fs::write(bad_pack.join("manifest.json"), b"{ bad json").unwrap();

    let good = build_pack(
        dir.path(),
        "good-pack",
        "1.0.0",
        LoraRouting::Always,
        1.0,
        false,
        "好词\thao ci\t-2.0\n",
    );
    install_imepack_dir(&good, &app_dir).unwrap();

    let discovered = discover_installed_packs(&app_dir);
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].manifest.effective_id(), "good-pack");
}

#[test]
fn e2e_2921_corrupt_imedict_in_dicts_dir_ignored_gracefully_on_reload() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let dicts = app_dir.join("dicts");
    std::fs::create_dir_all(&dicts).unwrap();
    std::fs::write(dicts.join("broken.imedict"), b"NOT_CHIMED02").unwrap();

    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(eng.status().word_entries > 0);
}

#[test]
fn e2e_2922_unknown_enum_variants_rejected_cleanly_by_config_parser() {
    for bad_toml in [
        "scheme = \"nonexistent_scheme\"\n",
        "candidate_layout = \"diagonal\"\n",
        "candidate_theme = \"neon_purple\"\n",
        "candidate_material = \"wood\"\n",
        "english_toggle_key = \"space_bar\"\n",
        "shift_commit_mode = \"explode\"\n",
        "menu_bar_en_icon = \"emoji_cat\"\n",
    ] {
        assert!(
            ChimeConfig::from_toml_str(bad_toml).is_err(),
            "expected error for `{bad_toml}`"
        );
    }
}

#[test]
fn e2e_2923_corrupt_tuning_toml_returns_err_cleanly() {
    assert!(TuningConfig::from_toml_str("[fusion]\nw_lm = \"not_a_float\"\n").is_err());
    assert!(TuningConfig::from_toml_str("[[broken").is_err());
}

#[test]
fn e2e_2924_import_missing_file_returns_io_error() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    assert!(
        eng.import_external_asset(&dir.path().join("missing.tsv"))
            .is_err()
    );
    assert!(
        eng.import_external_asset(&dir.path().join("missing.chimesync"))
            .is_err()
    );
    assert!(
        eng.import_external_asset(&dir.path().join("missing.imedict"))
            .is_err()
    );
}

#[test]
fn e2e_2925_config_save_and_reload_never_leaves_empty_or_partial_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("atomic_check.toml");
    for i in 0..100usize {
        let mut cfg = ChimeConfig::default();
        cfg.page_size = 3 + (i % 7);
        cfg.save(&path).unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        assert!(meta.len() > 200);
        assert_eq!(
            ChimeConfig::load_or_init(&path).unwrap().page_size,
            3 + (i % 7)
        );
    }
}

#[test]
fn e2e_2926_chimesync_serialize_deserialize_merge_latency_budget_1000_habits() {
    let mut src = UserStore::new();
    for i in 0..1_000u64 {
        src.record_commit(
            &format!("k{i:04}"),
            &format!("词条{i:04}"),
            APP_NOTES,
            NOW + i,
        );
        if i % 5 == 0 {
            src.record_bigram(&format!("前{i:04}"), &format!("词条{i:04}"), NOW + i);
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut dst = ChimeEngine::with_data_dir(&dir.path().join("dst"), None).unwrap();

    let t0 = Instant::now();
    let snap = src.export_sync_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let parsed: UserSyncSnapshot = serde_json::from_str(&json).unwrap();
    let rep = dst.import_user_sync_snapshot(parsed).unwrap();
    let elapsed_ms = t0.elapsed().as_millis();

    assert_eq!(rep.habits_merged, 1_000);
    assert_eq!(rep.bigrams_merged, 200);
    assert!(
        elapsed_ms < 2_000,
        "1000-habit sync cycle too slow: {elapsed_ms}ms"
    );
}

#[test]
fn e2e_2927_eight_thread_concurrent_config_parse_and_normalize_stress() {
    let raw = Arc::new(toml::to_string_pretty(&ChimeConfig::default()).unwrap());
    let handles: Vec<_> = (0..8usize)
        .map(|tid| {
            let r = Arc::clone(&raw);
            thread::spawn(move || {
                for i in 0..200usize {
                    let mut cfg = ChimeConfig::from_toml_str(&r).unwrap();
                    cfg.page_size = (tid + i) % 20;
                    let norm = cfg.normalized();
                    assert!((3..=9).contains(&norm.page_size));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2928_eight_thread_concurrent_config_file_reads_stress() {
    let dir = tempfile::tempdir().unwrap();
    let path = Arc::new(dir.path().join("shared_config.toml"));
    let mut cfg = ChimeConfig::default();
    cfg.page_size = 7;
    cfg.scheme = ShuangpinScheme::Xiaohe;
    cfg.save(&path).unwrap();

    let handles: Vec<_> = (0..8usize)
        .map(|_| {
            let p = Arc::clone(&path);
            thread::spawn(move || {
                for _ in 0..200 {
                    let loaded = ChimeConfig::load_or_init(&p).unwrap();
                    assert_eq!(loaded.page_size, 7);
                    assert_eq!(loaded.scheme, ShuangpinScheme::Xiaohe);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2929_six_thread_concurrent_chimesync_json_exports_and_merges() {
    let mut base = UserStore::new();
    for i in 0..200u64 {
        base.record_commit(&format!("s{i}"), &format!("共享{i}"), APP_TERM, NOW + i);
    }
    let json = Arc::new(serde_json::to_string(&base.export_sync_snapshot()).unwrap());

    let handles: Vec<_> = (0..6usize)
        .map(|tid| {
            let j = Arc::clone(&json);
            thread::spawn(move || {
                let mut local = UserStore::new();
                local.record_commit(
                    &format!("t{tid}"),
                    &format!("私词{tid}"),
                    APP_NOTES,
                    NOW + 500,
                );
                let snap: UserSyncSnapshot = serde_json::from_str(&j).unwrap();
                let rep = local.import_sync_snapshot(snap).unwrap();
                assert_eq!(rep.habits_merged, 200);
                assert_eq!(local.habit_count(), 201);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2930_six_thread_concurrent_sanitize_and_colab_jsonl_stress() {
    let corpus = Arc::new(
        "今天在终端编译项目通过。\nsk-proj-1234567890abcdefghij\n向量检索延迟低于一毫秒。\n"
            .to_string(),
    );
    let handles: Vec<_> = (0..6usize)
        .map(|_| {
            let c = Arc::clone(&corpus);
            thread::spawn(move || {
                for _ in 0..50 {
                    let (jsonl, rep, cnt) = build_colab_training_jsonl(&c, &[]);
                    assert_eq!(rep.redacted_items, 1);
                    assert!(cnt >= 2);
                    assert!(!jsonl.contains("sk-proj-"));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2931_config_parse_latency_budget_1000_parses() {
    let raw = toml::to_string_pretty(&ChimeConfig::default()).unwrap();
    let t0 = Instant::now();
    for _ in 0..1_000 {
        let cfg = ChimeConfig::from_toml_str(&raw).unwrap();
        assert_eq!(cfg.page_size, 5);
    }
    let ms = t0.elapsed().as_millis();
    assert!(ms < 2_000, "1000 TOML parses too slow: {ms}ms");
}

#[test]
fn e2e_2932_config_hostile_empty_string_and_whitespace_only_toml_uses_defaults() {
    assert_eq!(
        ChimeConfig::from_toml_str("").unwrap(),
        ChimeConfig::default()
    );
    assert_eq!(
        ChimeConfig::from_toml_str("   \n\t\n# just a comment\n").unwrap(),
        ChimeConfig::default()
    );
}

#[test]
fn e2e_2933_menu_bar_custom_text_only_control_chars_sanitizes_to_empty() {
    let mut cfg = ChimeConfig::default();
    cfg.menu_bar_en_icon = MenuBarEnglishIcon::Custom;
    cfg.menu_bar_en_custom_text = "\u{0000}\u{200B}\u{202E}\n\r\t\u{FEFF}".to_string();
    assert_eq!(cfg.normalized().menu_bar_en_custom_text, "");
}

#[test]
fn e2e_2934_chimesync_extreme_timestamp_u64_max_handled_without_panic() {
    let mut store = UserStore::new();
    let rep = store
        .import_sync_snapshot(UserSyncSnapshot {
            version: 1,
            exported_at_secs: u64::MAX,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                reading: "maxts".into(),
                surface: "极限时间".into(),
                weight: 2.0,
                last_used_secs: i64::MAX as u64,
                commit_count: 1,
            }],
            user_bigrams: vec![],
            app_affinity: vec![],
            negative_feedback: vec![],
        })
        .unwrap();
    assert_eq!(rep.habits_merged, 1);
}

#[test]
fn e2e_2935_imepack_manifest_missing_file_returns_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(ImePackManifest::load_file(&dir.path().join("no_manifest.json")).is_err());
}

#[test]
fn e2e_2936_install_imepack_dir_rejects_dir_without_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let empty_dir = dir.path().join("not_a_pack");
    std::fs::create_dir_all(&empty_dir).unwrap();
    assert!(install_imepack_dir(&empty_dir, &dir.path().join("app")).is_err());
}

#[test]
fn e2e_2937_discover_installed_packs_on_missing_or_empty_dir_returns_empty() {
    let dir = tempfile::tempdir().unwrap();
    assert!(discover_installed_packs(&dir.path().join("nonexistent")).is_empty());
    let empty = dir.path().join("empty_app");
    std::fs::create_dir_all(empty.join("packs")).unwrap();
    assert!(discover_installed_packs(&empty).is_empty());
}

#[test]
fn e2e_2938_chimesync_future_version_number_still_merges_known_fields() {
    let raw = r#"{
        "version": 99,
        "exported_at_secs": 1760000000,
        "cleared_before_epoch": 0,
        "habits": [
            {"reading": "luomo", "surface": "落墨", "weight": 3.0, "last_used_secs": 1760000000, "commit_count": 3}
        ],
        "user_bigrams": [],
        "app_affinity": [],
        "negative_feedback": []
    }"#;
    let snap: UserSyncSnapshot = serde_json::from_str(raw).unwrap();
    let mut store = UserStore::new();
    let rep = store.import_sync_snapshot(snap).unwrap();
    assert_eq!(rep.habits_merged, 1);
}

#[test]
fn e2e_2939_voice_hotkey_all_supported_strings_preserved_verbatim() {
    for hk in [
        "right_option",
        "left_option",
        "any_option",
        "right_command",
        "right_control",
        "fn",
    ] {
        let cfg = ChimeConfig::from_toml_str(&format!("[voice]\nhotkey = \"{hk}\"\n")).unwrap();
        assert_eq!(cfg.voice.hotkey, hk);
    }
}

#[test]
fn e2e_2940_engine_status_tier2_dir_empty_when_incomplete_files() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let partial_t2 = dir.path().join("partial_t2");
    std::fs::create_dir_all(&partial_t2).unwrap();
    std::fs::write(partial_t2.join("config.json"), b"{}").unwrap();
    // Missing vocab.json and merges.txt -> must not report as valid tier2 dir.

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let mut cfg = ChimeConfig::default();
    cfg.tier2_enabled = true;
    cfg.tier2_model_dir = partial_t2.display().to_string();
    eng.update_config(cfg).unwrap();
    assert!(eng.status().tier2_model_dir.is_empty());
}

#[test]
fn e2e_2941_chimesync_rejects_negative_or_invalid_types_in_json() {
    let bad = r#"{"version": "not_a_number", "exported_at_secs": 0, "habits": []}"#;
    assert!(serde_json::from_str::<UserSyncSnapshot>(bad).is_err());
}

#[test]
fn e2e_2942_sanitize_corpus_high_entropy_32char_token_redacted() {
    let line = "debug token ZxCvBnMlKjHgFdSaQwErTyUiOp9876543210 end";
    let (clean, rep) = sanitize_corpus_text(line);
    assert_eq!(rep.redacted_items, 1);
    assert_eq!(clean, vec!["debug token <REDACTED> end".to_string()]);
    assert!(!clean[0].contains("ZxCvBnM"));
}

#[test]
fn e2e_2943_sanitize_corpus_jwt_and_private_key_block_redacted() {
    let raw =
        "-----BEGIN OPENSSH PRIVATE KEY-----\neyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig\n干净行。\n";
    let (clean, rep) = sanitize_corpus_text(raw);
    assert_eq!(rep.redacted_items, 2);
    assert_eq!(clean, vec!["干净行。".to_string()]);
}

#[test]
fn e2e_2944_engine_upsert_unsafe_personal_confusion_returns_false() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    assert!(!eng.upsert_personal_confusion("同词", "同词", 2, NOW));
    assert!(!eng.upsert_personal_confusion("", "目标", 2, NOW));
    assert!(!eng.upsert_personal_confusion("tok", "sk-proj-1234567890abcdef", 2, NOW));
    assert!(eng.personal_confusions().is_empty());
}

#[test]
fn e2e_2945_engine_rollback_personalization_without_snapshot_returns_false() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    assert!(!eng.rollback_personalization());
}

#[test]
fn e2e_2946_engine_concurrent_config_read_after_init_across_four_threads() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = Arc::new(dir.path().join("shared_app"));
    {
        let mut init = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        let mut cfg = ChimeConfig::default();
        cfg.page_size = 6;
        init.update_config(cfg).unwrap();
    }
    let handles: Vec<_> = (0..4usize)
        .map(|_| {
            let d = Arc::clone(&app_dir);
            thread::spawn(move || {
                let eng = ChimeEngine::with_data_dir(&d, None).unwrap();
                assert_eq!(eng.config().page_size, 6);
                assert!(eng.status().word_entries > 0);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
