//! Batch 4B D06 flight-recorder-driven orthogonal E2E suite: flight-recorder telemetry schemas,
//! symmetric homophone ping-pong neutralization (`同意⇄统一`, `上线⇄上限`, `回复⇄恢复`,
//! `消费⇄小费`, `清晰⇄清洗`, `问题⇄文体`), single-commit accident protection, SQLite<->RAM<->
//! evolution cross-layer seam & rollback symmetry, 50-200 turn longitudinal anti-poisoning &
//! `pingpong_cleanup_v1` silent migration closure, and corruption/latency/WAL concurrency
//! resilience (`clade:VP-56`, `E2E-2691`..`E2E-2818`, 128 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{collections::HashMap, os::unix::fs::PermissionsExt, sync::Arc, thread, time::Instant};

use chime_lexicon::{
    CROSS_MODAL_WINDOW_MS, DailyEvolutionReport, ENTITY_CONSOLIDATION_VERSION, HabitMemoryPort,
    Lexicon, PERSONALIZATION_SCHEMA_VERSION, PersonalConfusionEntry, PersonalRerankerWeights,
    RERANKER_FEATURE_DIM, RerankerTrainingPair, TimelineEventRecord, TypingSample, UserStore,
    UserSyncSnapshot, acoustic_plausibility, compute_surface_features,
    contains_sensitive_or_noise_pattern, decompose_word_numeral_phrase,
    evaluate_personal_reranker_pairs, extract_in_field_manual_edits, extract_minimal_diff_span,
    is_safe_confusion_pair, is_template_confusion_slip, mine_implicit_edits,
    normalize_confusion_slip, parse_numeral_slot_token, synthesize_numeral_slot_template,
    train_personal_reranker,
};
use rusqlite::Connection;

const NOW: u64 = 1_760_000_000;
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_CHAT: &str = "com.tencent.xinWeChat";
const APP_NOTES: &str = "com.apple.Notes";
const APP_BROWSER: &str = "com.google.Chrome";

fn make_daily_report(
    day_key: &str,
    ts: u64,
    canary_passed: bool,
    promoted: bool,
    gain: f32,
) -> DailyEvolutionReport {
    DailyEvolutionReport {
        day_key: day_key.to_string(),
        created_secs: ts,
        mined_edits: 5,
        new_entities: 2,
        confusion_added: 2,
        confusion_confirmed: 1,
        llm_reviewed: false,
        llm_discovered_phrases: vec!["瘦金体".to_string()],
        failure_breakdown: HashMap::from([("homophone_selection".to_string(), 2)]),
        reranker_trained: true,
        reranker_pairs: 12,
        lora_trained: false,
        lora_steps: 0,
        lora_loss_before: 0.0,
        lora_loss_after: 0.0,
        canary_passed,
        canary_score: if canary_passed {
            "60/60".to_string()
        } else {
            "55/60".to_string()
        },
        personal_gain: gain,
        promoted,
        rejection_reason: if promoted {
            None
        } else {
            Some("canary regression".to_string())
        },
        highlights: vec!["flight_e2e".to_string()],
    }
}

fn canonical_sync(mut s: UserSyncSnapshot) -> UserSyncSnapshot {
    s.exported_at_secs = 0;
    s
}

// ============================================================================
// Axis I: Flight-Recorder Telemetry Schemas, Ping-Pong Neutralization & Single-Commit Guards
// (`E2E-2691`..`E2E-2722`, 32 tests)
// ============================================================================

#[test]
fn e2e_2691_flight_recorder_voice_debug_log_schema_all_16_columns_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("voice_debug.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    let row_id = store.record_voice_debug_event(
        NOW * 1000,
        APP_TERM,
        "key_release",
        2450,
        112,
        85,
        "用受精体写一个注释",
        "瘦金体,Chime",
        "前面上下文",
        "[APPEND] 用瘦金体写一个注释。",
        "用瘦金体写一个注释。",
        false,
        "/tmp/utt_01.wav",
        "0.45.4",
        "wave10-q4",
        "vad->p1->rag->p2->deliver",
    );
    assert!(row_id >= 1);

    let conn = Connection::open(&db).unwrap();
    let (app_ver, model_ver, trace, final_text): (String, String, String, String) = conn
        .query_row(
            "SELECT app_version, model_version, stage_trace, final_text FROM voice_debug_log \
             WHERE id = ?1",
            [row_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!(app_ver, "0.45.4");
    assert_eq!(model_ver, "wave10-q4");
    assert_eq!(trace, "vad->p1->rag->p2->deliver");
    assert_eq!(final_text, "用瘦金体写一个注释。");
}

#[test]
fn e2e_2692_flight_recorder_input_timeline_all_five_modalities_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("timeline.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    let base_ms = NOW * 1000;
    for (idx, (modality, text, old, new)) in [
        ("keyboard", "测试键盘提交", "", ""),
        ("voice", "测试语音输出", "", ""),
        ("keyboard_repair", "瘦金体", "受精体", "瘦金体"),
        ("voice_repair", "颜楷书法", "眼开", "颜楷"),
        ("user_manual_edit", "", "face one", "phase 1"),
    ]
    .into_iter()
    .enumerate()
    {
        store.record_timeline_event(
            base_ms + (idx as u64) * 500,
            modality,
            APP_NOTES,
            text,
            old,
            new,
            i64::try_from(idx).unwrap(),
        );
    }

    let events = store.timeline_events_since(0, 100);
    assert_eq!(events.len(), 5);
    assert_eq!(events[0].modality, "keyboard");
    assert_eq!(events[2].diff_old, "受精体");
    assert_eq!(events[2].diff_new, "瘦金体");
    assert_eq!(events[4].modality, "user_manual_edit");
    assert_eq!(events[4].diff_new, "phase 1");
}

#[test]
fn e2e_2693_flight_recorder_typing_samples_write_and_readonly_export() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("samples.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    for i in 0..5u64 {
        store.record_typing_sample(
            &TypingSample {
                left_context: format!("上下文{i}"),
                raw_keys: format!("ceshi{i}"),
                committed_surface: format!("测试{i}"),
                app_bundle_id: APP_TERM.to_string(),
            },
            NOW + i * 10,
        );
    }

    let exported = store.export_typing_samples().unwrap();
    let ro = UserStore::export_typing_samples_readonly(&db).unwrap();
    assert_eq!(exported.len(), 5);
    assert_eq!(ro.len(), 5);
    assert_eq!(ro[0].0.committed_surface, "测试0");
    assert_eq!(ro[4].1, NOW + 40);
}

#[test]
fn e2e_2694_pingpong_symmetric_cancellation_tongyi_pair() {
    let mut store = UserStore::new();
    store.record_negative_feedback("tongyi", "统一", "同意");
    store.record_negative_feedback("tongyi", "统一", "同意");
    assert_eq!(
        store
            .candidate_authority("tongyi", "同意", NOW)
            .neg_pref_count,
        2
    );

    // Opposite feedback decrements rather than inserting a contradictory reverse row.
    store.record_negative_feedback("tongyi", "同意", "统一");
    assert_eq!(
        store
            .candidate_authority("tongyi", "同意", NOW)
            .neg_pref_count,
        1
    );
    assert_eq!(
        store
            .candidate_authority("tongyi", "统一", NOW)
            .neg_pref_count,
        0
    );

    // Second opposite feedback cancels down to zero cleanly.
    store.record_negative_feedback("tongyi", "同意", "统一");
    assert!(store.negative_feedback_entries().is_empty());
    assert_eq!(store.score_boost("tongyi", "同意", APP_CHAT, NOW), 0.0);
    assert_eq!(store.score_boost("tongyi", "统一", APP_CHAT, NOW), 0.0);
}

#[test]
fn e2e_2695_pingpong_symmetric_cancellation_shangxian_pair_persisted() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("shangxian.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        for _ in 0..3 {
            store.record_negative_feedback("shangxian", "上限", "上线");
        }
        for _ in 0..3 {
            store.record_negative_feedback("shangxian", "上线", "上限");
        }
        assert!(store.negative_feedback_entries().is_empty());
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.negative_feedback_entries().is_empty());
    assert_eq!(
        reopened
            .candidate_authority("shangxian", "上线", NOW)
            .neg_pref_count,
        0
    );
    assert_eq!(
        reopened
            .candidate_authority("shangxian", "上限", NOW)
            .neg_pref_count,
        0
    );
}

#[test]
fn e2e_2696_pingpong_symmetric_cancellation_huifu_pair_direction_flip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("huifu.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_negative_feedback("huifu", "恢复", "回复");
    // Cancel to 0.
    store.record_negative_feedback("huifu", "回复", "恢复");
    assert!(store.negative_feedback_entries().is_empty());
    // Cross zero to flip cleanly to `恢复` preferred.
    store.record_negative_feedback("huifu", "回复", "恢复");
    assert_eq!(
        store
            .candidate_authority("huifu", "恢复", NOW)
            .neg_pref_count,
        1
    );
    assert_eq!(
        store
            .candidate_authority("huifu", "回复", NOW)
            .neg_rej_count,
        1
    );
    assert_eq!(store.negative_feedback_entries().len(), 1);
}

#[test]
fn e2e_2697_pingpong_symmetric_cancellation_xiaofei_pair() {
    let mut store = UserStore::new();
    store.record_negative_feedback("xiaofei", "小费", "消费");
    store.record_negative_feedback("xiaofei", "小费", "消费");
    store.record_negative_feedback("xiaofei", "消费", "小费");
    assert_eq!(
        store
            .candidate_authority("xiaofei", "消费", NOW)
            .neg_pref_count,
        1
    );
    assert_eq!(store.negative_feedback_entries().len(), 1);
}

#[test]
fn e2e_2698_pingpong_symmetric_cancellation_qingxi_pair() {
    let mut store = UserStore::new();
    for _ in 0..4 {
        store.record_negative_feedback("qingxi", "清洗", "清晰");
    }
    for _ in 0..4 {
        store.record_negative_feedback("qingxi", "清晰", "清洗");
    }
    assert!(store.negative_feedback_entries().is_empty());
}

#[test]
fn e2e_2699_pingpong_symmetric_cancellation_wenti_pair() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("wenti.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.record_negative_feedback("wenti", "问题", "文体");
        store.record_negative_feedback("wenti", "问题", "文体");
        store.record_negative_feedback("wenti", "文体", "问题");
        assert_eq!(
            store
                .candidate_authority("wenti", "文体", NOW)
                .neg_pref_count,
            1
        );
        store.record_negative_feedback("wenti", "文体", "问题");
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.negative_feedback_entries().is_empty());
}

#[test]
fn e2e_2700_mine_implicit_edits_skips_all_six_bidirectional_pingpong_pairs() {
    let negs = vec![
        ("tongyi".into(), "统一".into(), "同意".into(), 3),
        ("tongyi".into(), "同意".into(), "统一".into(), 2),
        ("shangxian".into(), "上限".into(), "上线".into(), 4),
        ("shangxian".into(), "上线".into(), "上限".into(), 3),
        ("huifu".into(), "恢复".into(), "回复".into(), 2),
        ("huifu".into(), "回复".into(), "恢复".into(), 2),
        ("xiaofei".into(), "小费".into(), "消费".into(), 3),
        ("xiaofei".into(), "消费".into(), "小费".into(), 1),
        ("qingxi".into(), "清洗".into(), "清晰".into(), 2),
        ("qingxi".into(), "清晰".into(), "清洗".into(), 2),
        ("wenti".into(), "问题".into(), "文体".into(), 5),
        ("wenti".into(), "文体".into(), "问题".into(), 4),
        // Unidirectional real acoustic/homophone error MUST still be mined.
        ("shoujinti".into(), "受精体".into(), "瘦金体".into(), 3),
    ];
    let mined = mine_implicit_edits(&[], &negs);
    assert_eq!(
        mined.len(),
        1,
        "expected only unidirectional pair: {mined:?}"
    );
    assert_eq!(mined[0].slip, "受精体");
    assert_eq!(mined[0].canonical, "瘦金体");
}

#[test]
fn e2e_2701_single_commit_accident_revert_leaves_zero_habit_trie_or_affinity_shards() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("single_revert.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.record_commit("guochengzhong", "过成中", APP_CHAT, NOW);
        assert_eq!(store.habit_count(), 1);
        assert_eq!(store.app_affinity_count(APP_CHAT, "过成中"), 1);
        assert!(!store.lookup_custom_phrases("guochengzhong").is_empty());

        store.revert_commit_for_app("guochengzhong", "过成中", APP_CHAT);
        assert_eq!(store.habit_count(), 0);
        assert_eq!(store.app_affinity_count(APP_CHAT, "过成中"), 0);
        assert!(store.lookup_custom_phrases("guochengzhong").is_empty());
        assert_eq!(
            store.score_boost("guochengzhong", "过成中", APP_CHAT, NOW + 1),
            0.0
        );
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 0);
    assert_eq!(reopened.app_affinity_count(APP_CHAT, "过成中"), 0);
    assert!(reopened.lookup_custom_phrases("guochengzhong").is_empty());
}

#[test]
fn e2e_2702_single_commit_vs_multi_commit_entity_promotion_gate() {
    let mut store = UserStore::new();
    // 1-commit accident for ASCII token (no repair, single app) -> MUST NOT consolidate.
    store.record_commit("typox", "TypoxAcc", APP_TERM, NOW);
    // Genuine multi-commit + multi-app personal term -> MUST consolidate.
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    store.record_commit("luomo", "落墨", APP_CHAT, NOW + 10);
    store.record_commit("luomo", "落墨", APP_TERM, NOW + 20);

    let rep = store.consolidate_entities_at(NOW + 100, true);
    assert!(rep.ran);
    let active: Vec<&str> = store
        .consolidated_entities()
        .iter()
        .map(|e| e.canonical.as_str())
        .collect();
    assert!(!active.contains(&"TypoxAcc"));
    assert!(active.contains(&"落墨"));
}

#[test]
fn e2e_2703_delete_within_15s_cross_modal_window_boundary_classification() {
    let base_ms: i64 = (NOW * 1000).cast_signed();
    // Exactly inside CROSS_MODAL_WINDOW_MS -> mined.
    let inside = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: base_ms,
            modality: "voice".into(),
            app_bundle_id: APP_TERM.into(),
            text: "哭得".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 1,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: base_ms + CROSS_MODAL_WINDOW_MS - 100,
            modality: "keyboard".into(),
            app_bundle_id: APP_TERM.into(),
            text: "CUDA".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
    ];
    let mined_in = mine_implicit_edits(&inside, &[]);
    assert!(
        mined_in
            .iter()
            .any(|m| m.slip == "哭得" && m.canonical == "CUDA")
    );

    // Outside CROSS_MODAL_WINDOW_MS -> MUST NOT mine.
    let outside = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: base_ms,
            modality: "voice".into(),
            app_bundle_id: APP_TERM.into(),
            text: "哭得".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 1,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: base_ms + CROSS_MODAL_WINDOW_MS + 5_000,
            modality: "keyboard".into(),
            app_bundle_id: APP_TERM.into(),
            text: "CUDA".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
    ];
    let mined_out = mine_implicit_edits(&outside, &[]);
    assert!(
        mined_out.is_empty(),
        "event outside window mined: {mined_out:?}"
    );
}

#[test]
fn e2e_2704_single_char_negative_feedback_strictly_ignored_for_common_homophones() {
    let mut store = UserStore::new();
    for (r, a, b) in [
        ("de", "的", "地"),
        ("shi", "是", "时"),
        ("bu", "不", "步"),
        ("ta", "他", "她"),
        ("xie", "写", "些"),
    ] {
        store.record_negative_feedback(r, a, b);
    }
    assert!(store.negative_feedback_entries().is_empty());
}

#[test]
fn e2e_2705_demote_or_purge_misrecognition_threshold_three_vs_four() {
    let mut store = UserStore::new();
    for i in 0..3u64 {
        store.record_commit("mistake", "错词甲", APP_NOTES, NOW + i);
    }
    for i in 0..4u64 {
        store.record_commit("solid", "高频词乙", APP_NOTES, NOW + i);
    }
    store.demote_or_purge_misrecognition("mistake", "错词甲");
    store.demote_or_purge_misrecognition("solid", "高频词乙");
    assert_eq!(
        store
            .candidate_authority("mistake", "错词甲", NOW + 10)
            .commit_count,
        0
    );
    assert_eq!(
        store
            .candidate_authority("solid", "高频词乙", NOW + 10)
            .commit_count,
        3
    );
}

#[test]
fn e2e_2706_scene_memory_cross_app_negative_feedback_dampening_ratio() {
    let mut store = UserStore::new();
    for i in 0..6u64 {
        store.record_commit("wenti", "问题", APP_TERM, NOW + i);
    }
    for _ in 0..3 {
        store.record_negative_feedback("wenti", "问题", "文体");
    }
    let term_pref = store.score_boost("wenti", "文体", APP_TERM, NOW + 10);
    let browser_pref = store.score_boost("wenti", "文体", APP_BROWSER, NOW + 10);
    // In Ghostty, 0.25x scene dampening applies relative to Chrome.
    assert!((term_pref - browser_pref * 0.25).abs() < 1e-4);
}

#[test]
fn e2e_2707_negative_feedback_penalty_bounded_never_banishes_rejected_word() {
    let mut store = UserStore::new();
    for _ in 0..20 {
        store.record_negative_feedback("zhuliu", "主流", "驻留");
    }
    let rej_boost = store.score_boost("zhuliu", "主流", APP_NOTES, NOW);
    // Bounded to >= -2.15 so rejected word stays accessible on candidate bar.
    assert!((-2.16..0.0).contains(&rej_boost), "rej_boost={rej_boost}");
}

#[test]
fn e2e_2708_active_personal_entities_filters_particles_short_readings_and_ascii() {
    let mut store = UserStore::new();
    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    store.record_commit("wodeshu", "我的书", APP_NOTES, NOW); // particle `的`
    store.record_commit("chime", "Chime", APP_TERM, NOW); // ASCII
    store.record_commit("ni", "你", APP_CHAT, NOW); // 1-char

    let entities = store.active_personal_entities(NOW + 10, 10);
    assert_eq!(entities.len(), 1);
    assert_eq!(entities[0].1, "瘦金体");
}

#[test]
fn e2e_2709_matching_personal_entities_substring_filter_precision() {
    let mut store = UserStore::new();
    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    store.record_commit("xiangliangku", "向量库", APP_TERM, NOW);

    let m1 = store.matching_personal_entities("xieyigeshj", NOW + 5, 10);
    assert!(m1.is_empty());
    let m2 = store.matching_personal_entities("yongshoujintixie", NOW + 5, 10);
    assert_eq!(m2.len(), 1);
    assert_eq!(m2[0].1, "瘦金体");
    assert!(
        store
            .matching_personal_entities("abc", NOW + 5, 10)
            .is_empty()
    );
}

#[test]
fn e2e_2710_active_voice_bias_vs_lifetime_personal_entities_decay_contrast() {
    let mut store = UserStore::new();
    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    store.record_commit("chimeime", "ChimeIME", APP_TERM, NOW);

    let far_future = NOW + 365 * 86_400; // 1 year later -> decayed below 0.15
    assert!(store.active_voice_bias_entities(far_future, 10).is_empty());

    // Lifetime recall preserves historical entities with zero decay cutoff!
    let lifetime = store.all_lifetime_personal_entities(10);
    let names: Vec<&str> = lifetime.iter().map(|(s, _)| s.as_str()).collect();
    assert!(names.contains(&"瘦金体"));
    assert!(names.contains(&"ChimeIME"));
}

#[test]
fn e2e_2711_is_developer_app_classifier_exhaustive_coverage() {
    for dev in [
        "com.microsoft.VSCode",
        "com.mitchellh.ghostty",
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.apple.dt.Xcode",
        "com.jetbrains.intellij",
        "com.todesktop.cursor",
        "dev.zed.Zed",
        "dev.warp.Warp-Stable",
        "org.alacritty",
        "net.kovidgoyal.kitty",
    ] {
        assert!(
            UserStore::is_developer_app(dev),
            "`{dev}` should be dev app"
        );
    }
    for non_dev in [APP_CHAT, APP_NOTES, APP_BROWSER, "com.apple.mail", ""] {
        assert!(
            !UserStore::is_developer_app(non_dev),
            "`{non_dev}` should not be dev app"
        );
    }
}

#[test]
fn e2e_2712_extract_minimal_diff_span_cjk_and_bilingual_repairs() {
    let (o1, n1, _) = extract_minimal_diff_span("我喜欢受精体书法", "我喜欢瘦金体书法").unwrap();
    assert_eq!(o1, "受精");
    assert_eq!(n1, "瘦金");

    let (o1b, n1b, _) = extract_minimal_diff_span("我喜欢眼开书法", "我喜欢颜楷书法").unwrap();
    assert_eq!(o1b, "眼开");
    assert_eq!(n1b, "颜楷");

    let (o2, n2, _) = extract_minimal_diff_span("run face one now", "run phase 1 now").unwrap();
    assert!(o2.contains("face"));
    assert!(n2.contains("phase"));

    assert_eq!(extract_minimal_diff_span("完全一致", "完全一致"), None);
}

#[test]
fn e2e_2713_extract_in_field_manual_edits_multi_pair_extraction() {
    let pairs =
        extract_in_field_manual_edits("我们讨论了受精体和眼开风格", "我们讨论了瘦金体和颜楷风格");
    assert!(!pairs.is_empty());
    let joined: String = pairs.iter().map(|(_, n)| n.as_str()).collect();
    assert!(joined.contains("瘦金体") || joined.contains("颜楷"));
}

#[test]
fn e2e_2714_acoustic_plausibility_homophones_beat_unrelated_words() {
    let same_py = acoustic_plausibility("受精体", "瘦金体");
    let unrelated = acoustic_plausibility("苹果手机", "宇宙飞船");
    assert!(
        same_py > unrelated,
        "same_py={same_py} unrelated={unrelated}"
    );
    assert!(same_py >= 0.5);
}

#[test]
fn e2e_2715_sensitive_or_noise_pattern_blocks_tokens_emails_urls_and_digits() {
    for bad in [
        "sk-proj-1234567890abcdef",
        "ghp_abcdef12345678901234",
        "user@example.com",
        "https://internal.example.org/token",
        "13800138000",
    ] {
        assert!(
            contains_sensitive_or_noise_pattern(bad),
            "`{bad}` should be flagged sensitive/noise"
        );
    }
    for clean in ["瘦金体", "向量检索", "Kubernetes", "颜楷"] {
        assert!(
            !contains_sensitive_or_noise_pattern(clean),
            "`{clean}` should be clean"
        );
    }
}

#[test]
fn e2e_2716_is_safe_confusion_pair_blocks_identity_secrets_and_truncated_ascii() {
    assert!(is_safe_confusion_pair("受精体", "瘦金体"));
    assert!(is_safe_confusion_pair("F C", "RFC"));
    assert!(!is_safe_confusion_pair("相同词", "相同词"));
    assert!(!is_safe_confusion_pair("", "瘦金体"));
    assert!(!is_safe_confusion_pair("瘦金体", ""));
    assert!(!is_safe_confusion_pair("token", "sk-proj-1234567890abcdef"));
}

#[test]
fn e2e_2717_personal_confusion_upsert_increment_retarget_enable_delete() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("conf_crud.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    assert!(store.upsert_personal_confusion("受精体", "瘦金体", APP_NOTES, "manual", NOW, 1));
    assert!(!store.upsert_personal_confusion("受精体", "瘦金体", APP_CHAT, "manual", NOW + 10, 2));
    assert_eq!(store.personal_confusions()[0].confirm_count, 3);
    assert!(
        store.personal_confusions()[0]
            .context_tags
            .contains(APP_NOTES)
    );
    assert!(
        store.personal_confusions()[0]
            .context_tags
            .contains(APP_CHAT)
    );

    assert!(store.set_personal_confusion_enabled("受精体", false));
    assert!(store.active_personal_confusions().is_empty());
    assert!(store.set_personal_confusion_enabled("受精体", true));
    assert_eq!(store.active_personal_confusions().len(), 1);

    // Retarget resets confirm_count to new delta.
    assert!(!store.upsert_personal_confusion("受精体", "瘦金书", APP_NOTES, "manual", NOW + 20, 1));
    assert_eq!(store.personal_confusions()[0].canonical, "瘦金书");
    assert_eq!(store.personal_confusions()[0].confirm_count, 1);

    assert!(store.delete_personal_confusion("受精体"));
    assert!(store.personal_confusions().is_empty());
}

#[test]
fn e2e_2718_user_bigram_ordering_by_count_then_recency_and_prediction() {
    let mut store = UserStore::new();
    store.record_bigram("使用", "量子", NOW);
    store.record_bigram("使用", "量子", NOW + 1);
    store.record_bigram("使用", "向量", NOW + 2);
    store.record_bigram("使用", "向量", NOW + 3);
    store.record_bigram("使用", "向量", NOW + 4);

    assert_eq!(
        store.predict_next_phrase("我们经常使用").as_deref(),
        Some("向量")
    );
    assert!(store.bigram_boost("使用", "向量") > store.bigram_boost("使用", "量子"));
}

#[test]
fn e2e_2719_numeral_slot_template_cjk_and_english_end_to_end() {
    let (ts, tc) = synthesize_numeral_slot_template("Face三", "Phase 3").unwrap();
    assert!(is_template_confusion_slip(&ts));
    assert_eq!(ts, "face <n>");
    assert_eq!(tc, "Phase <n>");
    assert_eq!(parse_numeral_slot_token("十二").as_deref(), Some("12"));
    assert_eq!(
        decompose_word_numeral_phrase("Stage4"),
        Some(("Stage".to_string(), "4".to_string()))
    );
}

#[test]
fn e2e_2720_normalize_confusion_slip_whitespace_case_and_punctuation() {
    assert_eq!(normalize_confusion_slip("  F   C  "), "f c");
    assert_eq!(normalize_confusion_slip("Get  Up"), "get up");
    assert_eq!(normalize_confusion_slip(" 受精体 "), "受精体");
}

#[test]
fn e2e_2721_build_reranker_training_pairs_combines_neg_feedback_and_typing_samples() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rr_pairs.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_negative_feedback("zhuliu", "主流", "驻留");
    store.record_negative_feedback("zhuliu", "主流", "驻留");
    store.record_typing_sample(
        &TypingSample {
            left_context: "开启".into(),
            raw_keys: "chime".into(),
            committed_surface: "Chime".into(),
            app_bundle_id: APP_TERM.into(),
        },
        NOW,
    );
    let pairs = store.build_reranker_training_pairs(50);
    assert_eq!(pairs.len(), 2);
    assert!(
        pairs
            .iter()
            .any(|p| p.chosen_surface == "驻留" && p.rejected_surface == "主流")
    );
    assert!(
        pairs
            .iter()
            .any(|p| p.chosen_surface == "Chime" && p.rejected_surface.is_empty())
    );
}

#[test]
fn e2e_2722_direct_repair_eligibility_requires_confirm_ge_2_and_oov_or_multitoken() {
    let mk = |slip: &str, cnt: u32, enabled: bool| PersonalConfusionEntry {
        slip_norm: slip.into(),
        slip_raw: slip.into(),
        canonical: "Target".into(),
        context_tags: String::new(),
        confirm_count: cnt,
        confidence: 0.9,
        source: "manual".into(),
        last_seen_secs: NOW,
        enabled,
    };
    assert!(!mk("受精体", 1, true).is_direct_repair_eligible(false));
    assert!(mk("受精体", 2, true).is_direct_repair_eligible(false));
    assert!(!mk("受精体", 5, false).is_direct_repair_eligible(false));
    assert!(!mk("问题", 5, true).is_direct_repair_eligible(true));
    assert!(mk("face one", 2, true).is_direct_repair_eligible(true));
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity (`E2E-2723`..`E2E-2754`, 32 tests)
// ============================================================================

#[test]
fn e2e_2723_sqlite_ram_full_table_parity_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("parity.db");
    let snap_before;
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("luomo", "落墨", APP_NOTES, NOW);
        s.record_commit("luomo", "落墨", APP_CHAT, NOW + 5);
        s.record_bigram("使用", "落墨", NOW + 10);
        s.record_bigram("使用", "落墨", NOW + 15);
        s.record_negative_feedback("shoujinti", "受精体", "瘦金体");
        s.upsert_personal_confusion("受精体", "瘦金体", APP_NOTES, "manual", NOW + 20, 2);
        snap_before = canonical_sync(s.export_sync_snapshot());
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    let snap_after = canonical_sync(reopened.export_sync_snapshot());
    assert_eq!(snap_before, snap_after);
    assert_eq!(reopened.personal_confusions().len(), 1);
    assert_eq!(reopened.personal_confusions()[0].canonical, "瘦金体");
}

#[test]
fn e2e_2724_with_batch_transaction_parity_against_individual_writes() {
    let dir = tempfile::tempdir().unwrap();
    let db_single = dir.path().join("single.db");
    let db_batch = dir.path().join("batch.db");

    let mut s1 = UserStore::open_sqlite(&db_single).unwrap();
    s1.record_commit("luomo", "落墨", APP_NOTES, NOW);
    s1.record_bigram("启动", "落墨", NOW + 1);
    s1.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    s1.record_timeline_event(NOW * 1000, "keyboard", APP_NOTES, "落墨", "", "", 0);

    let mut s2 = UserStore::open_sqlite(&db_batch).unwrap();
    s2.with_batch_transaction(|st| {
        st.record_commit("luomo", "落墨", APP_NOTES, NOW);
        st.record_bigram("启动", "落墨", NOW + 1);
        st.record_negative_feedback("shoujinti", "受精体", "瘦金体");
        st.record_timeline_event(NOW * 1000, "keyboard", APP_NOTES, "落墨", "", "", 0);
    });

    assert_eq!(
        canonical_sync(s1.export_sync_snapshot()),
        canonical_sync(s2.export_sync_snapshot())
    );
    assert_eq!(
        s1.timeline_events_since(0, 10).len(),
        s2.timeline_events_since(0, 10).len()
    );
}

#[test]
fn e2e_2725_revert_commit_multi_table_undo_symmetry_partial_and_full() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("undo_sym.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for i in 0..3u64 {
        store.record_commit("luomo", "落墨", APP_NOTES, NOW + i);
    }
    assert_eq!(
        store
            .candidate_authority("luomo", "落墨", NOW + 5)
            .commit_count,
        3
    );
    assert_eq!(store.app_affinity_count(APP_NOTES, "落墨"), 3);

    // Partial revert 3 -> 2 -> 1 -> 0
    store.revert_commit_for_app("luomo", "落墨", APP_NOTES);
    assert_eq!(
        store
            .candidate_authority("luomo", "落墨", NOW + 5)
            .commit_count,
        2
    );
    assert_eq!(store.app_affinity_count(APP_NOTES, "落墨"), 2);

    store.revert_commit_for_app("luomo", "落墨", APP_NOTES);
    assert_eq!(
        store
            .candidate_authority("luomo", "落墨", NOW + 5)
            .commit_count,
        1
    );
    assert_eq!(store.app_affinity_count(APP_NOTES, "落墨"), 1);

    store.revert_commit_for_app("luomo", "落墨", APP_NOTES);
    assert_eq!(store.habit_count(), 0);
    assert_eq!(store.app_affinity_count(APP_NOTES, "落墨"), 0);
    assert!(store.lookup_custom_phrases("luomo").is_empty());

    // Reopen must also have 0 rows in both tables.
    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 0);
    assert_eq!(reopened.app_affinity_count(APP_NOTES, "落墨"), 0);
}

#[test]
fn e2e_2726_reload_from_db_picks_up_cross_process_sqlite_updates() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("shared_group.db");
    let mut reader = UserStore::open_sqlite(&db).unwrap();
    let mut writer = UserStore::open_sqlite(&db).unwrap();

    writer.record_commit("xinghe", "星河引擎", APP_TERM, NOW);
    writer.record_negative_feedback("zhuliu", "主流", "驻留");
    writer.upsert_personal_confusion("眼开", "颜楷", APP_NOTES, "manual", NOW, 2);

    assert_eq!(reader.habit_count(), 0);
    reader.reload_from_db().unwrap();
    assert_eq!(reader.habit_count(), 1);
    assert_eq!(reader.lookup_custom_phrases("xinghe")[0].0, "星河引擎");
    assert_eq!(
        reader
            .candidate_authority("zhuliu", "驻留", NOW)
            .neg_pref_count,
        1
    );
    assert_eq!(reader.personal_confusions().len(), 1);
}

#[test]
fn e2e_2727_habit_memory_port_in_memory_vs_sqlite_exact_parity() {
    fn run_sequence<H: HabitMemoryPort>(h: &mut H) -> (f32, u32, u64, u32) {
        h.record_commit("luomo", "落墨", APP_NOTES, NOW);
        h.record_commit("luomo", "落墨", APP_NOTES, NOW + 10);
        h.record_negative_feedback("luomo", "落寞", "落墨");
        let boost = h.score_boost("luomo", "落墨", APP_NOTES, NOW + 20);
        let aff = h.app_affinity_count(APP_NOTES, "落墨");
        let auth = h.candidate_authority("luomo", "落墨", NOW + 20);
        (boost, aff, auth.commit_count, auth.neg_pref_count)
    }

    let dir = tempfile::tempdir().unwrap();
    let mut mem = UserStore::new();
    let mut sql = UserStore::open_sqlite(&dir.path().join("port.db")).unwrap();

    let r_mem = run_sequence(&mut mem);
    let r_sql = run_sequence(&mut sql);
    assert!((r_mem.0 - r_sql.0).abs() < 1e-5);
    assert_eq!(r_mem.1, r_sql.1);
    assert_eq!(r_mem.2, r_sql.2);
    assert_eq!(r_mem.3, r_sql.3);
}

#[test]
fn e2e_2728_reranker_train_save_reopen_score_delta_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reranker_seam.db");
    let pairs = vec![
        RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.5,
        },
        RerankerTrainingPair {
            reading: "luomo".into(),
            app_bundle_id: APP_NOTES.into(),
            chosen_surface: "落墨".into(),
            rejected_surface: "落寞".into(),
            weight: 2.0,
        },
    ];
    let trained = train_personal_reranker(&pairs, NOW);
    let feats = compute_surface_features("驻留", false, true, false, true, false, false, false);
    let delta_before = trained.score_candidate_delta("zhuliu", APP_TERM, "驻留", feats);
    let rej_before = trained.score_candidate_delta("zhuliu", APP_TERM, "主流", feats);
    assert!(delta_before > rej_before);

    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.save_personal_reranker(trained, NOW + 5);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    let delta_after = reopened
        .personal_reranker()
        .score_candidate_delta("zhuliu", APP_TERM, "驻留", feats);
    let rej_after = reopened
        .personal_reranker()
        .score_candidate_delta("zhuliu", APP_TERM, "主流", feats);
    assert!((delta_before - delta_after).abs() < 1e-6);
    assert!((rej_before - rej_after).abs() < 1e-6);
}

#[test]
fn e2e_2729_snapshot_and_rollback_symmetry_across_confusions_and_reranker() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("snap_rb.db");
    let w_v1 = train_personal_reranker(
        &[RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.0,
        }],
        NOW,
    );
    let w_v2 = train_personal_reranker(
        &[RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "主流".into(),
            rejected_surface: "驻留".into(),
            weight: 3.0,
        }],
        NOW + 100,
    );

    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.upsert_personal_confusion("眼开", "颜楷", APP_NOTES, "manual", NOW, 2);
    store.save_personal_reranker(w_v1.clone(), NOW);
    store.snapshot_personalization_before_promotion(NOW + 10);

    // Promote bad v2 state.
    store.upsert_personal_confusion("错滑", "错词", APP_NOTES, "mined", NOW + 20, 2);
    store.save_personal_reranker(w_v2, NOW + 20);
    assert_eq!(store.personal_confusions().len(), 2);

    // Roll back and reopen to verify disk + RAM symmetry.
    assert!(store.rollback_personalization_snapshot());
    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.personal_confusions().len(), 1);
    assert_eq!(reopened.personal_confusions()[0].canonical, "颜楷");
    assert_eq!(reopened.personal_reranker().train_pairs, w_v1.train_pairs);
}

#[test]
fn e2e_2730_reset_personalization_preserves_habits_and_wipes_evolution_tables() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reset_pers.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    store.upsert_personal_confusion("眼开", "颜楷", APP_NOTES, "manual", NOW, 2);
    store.record_daily_evolution_report(&make_daily_report("2026-12-26", NOW, true, true, 0.2));

    store.reset_personalization();
    drop(store);

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 1);
    assert!(reopened.personal_confusions().is_empty());
    assert!(reopened.recent_evolution_reports(10).is_empty());
    assert_eq!(reopened.last_evolution_secs(), 0);
}

#[test]
fn e2e_2731_clear_all_at_wipes_all_tables_and_advances_tombstone_watermark() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("clear_all.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.record_commit("luomo", "落墨", APP_NOTES, NOW);
        store.record_bigram("使用", "落墨", NOW);
        store.record_negative_feedback("shoujinti", "受精体", "瘦金体");
        store.upsert_personal_confusion("受精体", "瘦金体", APP_NOTES, "manual", NOW, 2);
        let _ = store.consolidate_entities_at(NOW + 10, true);
        store.clear_all_at(NOW + 500);
        assert_eq!(store.cleared_before_epoch(), NOW + 500);
        assert_eq!(store.habit_count(), 0);
        assert!(store.consolidated_entities().is_empty());
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.cleared_before_epoch(), NOW + 500);
    assert_eq!(reopened.habit_count(), 0);
    assert!(reopened.negative_feedback_entries().is_empty());
    assert!(reopened.personal_confusions().is_empty());
}

#[test]
fn e2e_2732_consolidation_with_lexicon_seam_separates_in_dict_vs_oov_entities() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("计算", "ji suan", -2.1, false);
    lex.insert_pinyin_word("问题", "wen ti", -1.9, false);

    let mut store = UserStore::new();
    for i in 0..4u64 {
        store.record_commit("jisuan", "计算", APP_TERM, NOW + i);
        store.record_commit("wenti", "问题", APP_TERM, NOW + i);
        store.record_commit("xinghe", "星河核", APP_TERM, NOW + i);
    }
    let _ = store.consolidate_entities_with_lexicon(Some(&lex), NOW + 50, true);
    let names: Vec<&str> = store
        .consolidated_entities()
        .iter()
        .map(|e| e.canonical.as_str())
        .collect();
    assert!(names.contains(&"星河核"));
    assert!(!names.contains(&"计算"));
    assert!(!names.contains(&"问题"));
}

#[test]
fn e2e_2733_mine_implicit_edits_since_sqlite_seam_matches_direct_mining() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mine_seam.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    let base_ms = NOW * 1000;
    store.record_timeline_event(base_ms, "voice", APP_TERM, "哭得", "", "", 1);
    store.record_timeline_event(base_ms + 3_000, "keyboard", APP_TERM, "CUDA", "", "", 0);
    store.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    store.record_negative_feedback("shoujinti", "受精体", "瘦金体");

    let via_store = store.mine_implicit_edits_since(0, 100);
    let events = store.timeline_events_since(0, 100);
    let negs = store.negative_feedback_entries();
    let direct = mine_implicit_edits(&events, &negs);
    assert_eq!(via_store.len(), direct.len());
    assert!(via_store.iter().any(|m| m.canonical == "CUDA"));
    assert!(via_store.iter().any(|m| m.canonical == "瘦金体"));
}

#[test]
fn e2e_2734_sync_import_rolls_back_cleanly_and_preserves_ram_disk_parity() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sync_parity.db");
    let mut a = UserStore::open_sqlite(&db).unwrap();
    a.record_commit("luomo", "落墨", APP_NOTES, NOW);

    let mut b = UserStore::new();
    b.record_commit("xinghe", "星河", APP_TERM, NOW + 10);
    b.record_bigram("启动", "星河", NOW + 10);
    b.record_negative_feedback("shoujinti", "受精体", "瘦金体");

    let snap_b = b.export_sync_snapshot();
    let rep = a.import_sync_snapshot(snap_b).unwrap();
    assert_eq!(rep.habits_merged, 1);
    assert_eq!(rep.bigrams_merged, 1);
    assert_eq!(rep.negative_feedback_merged, 1);

    let in_ram = canonical_sync(a.export_sync_snapshot());
    drop(a);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(in_ram, canonical_sync(reopened.export_sync_snapshot()));
}

#[test]
fn e2e_2735_candidate_authority_reflects_consolidated_entity_flag_seam() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("auth_cons.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..3u64 {
        store.record_commit("luomo", "落墨", APP_NOTES, NOW + i);
        store.record_commit("luomo", "落墨", APP_TERM, NOW + 10 + i);
    }
    let _ = store.consolidate_entities_at(NOW + 50, true);
    let auth = store.candidate_authority("luomo", "落墨", NOW + 60);
    assert!(auth.is_consolidated);
    assert!(auth.is_custom_phrase);
    assert_eq!(auth.commit_count, 6);
}

#[test]
fn e2e_2736_suppressed_entity_blocks_repromotion_after_voice_repair() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("suppress_seam.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_timeline_event(
        NOW * 1000,
        "voice_repair",
        APP_NOTES,
        "使用瘦金体",
        "受精体",
        "瘦金体",
        1,
    );
    let _ = store.consolidate_entities_at(NOW + 20, true);
    assert!(store.is_suppressed_entity("受精体"));
    assert!(!store.is_suppressed_entity("瘦金体"));
    drop(store);

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.is_suppressed_entity("受精体"));
}

#[test]
fn e2e_2737_negative_feedback_pingpong_cancellation_synced_to_sqlite_row_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("neg_sql_del.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_negative_feedback("tongyi", "统一", "同意");
    store.record_negative_feedback("tongyi", "同意", "统一");

    let conn = Connection::open(&db).unwrap();
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM negative_feedback", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        count, 0,
        "canceled ping-pong row must be deleted from SQLite"
    );
}

#[test]
fn e2e_2738_negative_feedback_partial_cancellation_updates_sqlite_count() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("neg_sql_upd.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for _ in 0..4 {
        store.record_negative_feedback("shangxian", "上限", "上线");
    }
    store.record_negative_feedback("shangxian", "上线", "上限");

    let conn = Connection::open(&db).unwrap();
    let cnt: u32 = conn
        .query_row(
            "SELECT count FROM negative_feedback WHERE reading = 'shangxian' AND \
             preferred_surface = '上线'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(cnt, 3);
}

#[test]
fn e2e_2739_custom_phrase_cedar_trie_rebuilt_cleanly_after_watermark_prune() {
    let mut store = UserStore::new();
    store.record_commit("oldterm", "旧词", APP_NOTES, NOW);
    store.record_commit("newterm", "新词", APP_NOTES, NOW + 200);

    let mut peer = UserStore::new();
    peer.clear_all_at(NOW + 100);
    store
        .import_sync_snapshot(peer.export_sync_snapshot())
        .unwrap();

    assert!(store.lookup_custom_phrases("oldterm").is_empty());
    assert_eq!(store.lookup_custom_phrases("newterm")[0].0, "新词");
}

#[test]
fn e2e_2740_personal_reranker_empty_weights_zero_delta_invariant() {
    let w = PersonalRerankerWeights::default();
    assert!(w.is_empty());
    let f = compute_surface_features("瘦金体", false, true, false, true, false, false, false);
    assert_eq!(f.len(), RERANKER_FEATURE_DIM);
    assert_eq!(
        w.score_candidate_delta("shoujinti", APP_NOTES, "瘦金体", f),
        0.0
    );
}

#[test]
fn e2e_2741_personal_reranker_evaluation_accuracy_100_percent_on_clean_pairs() {
    let pairs = vec![
        RerankerTrainingPair {
            reading: "shoujinti".into(),
            app_bundle_id: APP_NOTES.into(),
            chosen_surface: "瘦金体".into(),
            rejected_surface: "受精体".into(),
            weight: 3.0,
        },
        RerankerTrainingPair {
            reading: "yankai".into(),
            app_bundle_id: APP_NOTES.into(),
            chosen_surface: "颜楷".into(),
            rejected_surface: "眼开".into(),
            weight: 2.5,
        },
        RerankerTrainingPair {
            reading: "luomo".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "落墨".into(),
            rejected_surface: "落寞".into(),
            weight: 2.0,
        },
    ];
    let w = train_personal_reranker(&pairs, NOW);
    let (wins, total) = evaluate_personal_reranker_pairs(&w, &pairs);
    assert_eq!((wins, total), (3, 3));
}

#[test]
fn e2e_2742_daily_evolution_reports_descending_order_and_limit_clamp() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("evo_reports.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for day in 1..=10u64 {
        let rep = make_daily_report(
            &format!("2026-12-{day:02}"),
            NOW + day * 86_400,
            day % 3 != 0,
            day % 3 != 0,
            0.05 * day as f32,
        );
        store.record_daily_evolution_report(&rep);
    }
    let recent = store.recent_evolution_reports(4);
    assert_eq!(recent.len(), 4);
    assert_eq!(recent[0].day_key, "2026-12-10");
    assert_eq!(recent[3].day_key, "2026-12-07");
    assert_eq!(store.last_evolution_secs(), NOW + 10 * 86_400);
}

#[test]
fn e2e_2743_sync_export_deterministic_sorted_order_across_insert_permutations() {
    let mut s1 = UserStore::new();
    s1.record_commit("bbb", "乙词", APP_NOTES, NOW);
    s1.record_commit("aaa", "甲词", APP_TERM, NOW);
    s1.record_bigram("甲词", "乙词", NOW);
    s1.record_bigram("乙词", "丙词", NOW);

    let mut s2 = UserStore::new();
    s2.record_commit("aaa", "甲词", APP_TERM, NOW);
    s2.record_commit("bbb", "乙词", APP_NOTES, NOW);
    s2.record_bigram("乙词", "丙词", NOW);
    s2.record_bigram("甲词", "乙词", NOW);

    assert_eq!(
        canonical_sync(s1.export_sync_snapshot()),
        canonical_sync(s2.export_sync_snapshot())
    );
}

#[test]
fn e2e_2744_revert_commit_for_nonexistent_entry_is_noop() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("noop_rev.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    store.revert_commit_for_app("missing", "不存在", APP_NOTES);
    store.revert_commit_for_app("", "", "");
    assert_eq!(store.habit_count(), 1);
}

#[test]
fn e2e_2745_bigram_persistence_and_predict_next_phrase_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("bigram_reopen.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_bigram("宋徽宗", "瘦金体", NOW);
        s.record_bigram("宋徽宗", "瘦金体", NOW + 10);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        reopened.predict_next_phrase("研究宋徽宗！").as_deref(),
        Some("瘦金体")
    );
    assert!(reopened.bigram_boost("宋徽宗", "瘦金体") > 1.5);
}

#[test]
fn e2e_2746_voice_debug_log_and_timeline_foreign_key_correlation() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("corr.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    let vid = store.record_voice_debug_event(
        NOW * 1000,
        APP_TERM,
        "key_release",
        1500,
        90,
        60,
        "眼开书法",
        "颜楷",
        "",
        "[APPEND] 眼开书法",
        "眼开书法",
        false,
        "",
        "0.45.4",
        "wave10",
        "p1->p2",
    );
    store.record_timeline_event(
        NOW * 1000 + 2_000,
        "voice_repair",
        APP_TERM,
        "颜楷书法",
        "眼开",
        "颜楷",
        vid,
    );
    let evs = store.timeline_events_since(0, 10);
    assert_eq!(evs[0].voice_log_id, vid);
}

#[test]
fn e2e_2747_user_store_decay_monotonicity_across_time_horizons() {
    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    let w0 = store
        .candidate_authority("luomo", "落墨", NOW)
        .decayed_weight;
    let w7 = store
        .candidate_authority("luomo", "落墨", NOW + 7 * 86_400)
        .decayed_weight;
    let w30 = store
        .candidate_authority("luomo", "落墨", NOW + 30 * 86_400)
        .decayed_weight;
    assert!(w0 > w7 && w7 > w30 && w30 > 0.0);
}

#[test]
fn e2e_2748_sync_snapshot_json_roundtrip_preserves_all_four_collections() {
    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    store.record_bigram("启动", "落墨", NOW + 1);
    store.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    let snap = store.export_sync_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let parsed: UserSyncSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(snap, parsed);
}

#[test]
fn e2e_2749_personal_confusion_template_synthesized_from_manual_edit_timeline() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("tpl_seam.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    store.record_timeline_event(
        NOW * 1000,
        "user_manual_edit",
        APP_TERM,
        "",
        "face two",
        "phase 2",
        1,
    );
    let mined = store.mine_implicit_edits_since(0, 50);
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "face two" && m.canonical == "phase 2")
    );
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "face <n>" && m.canonical == "phase <n>")
    );
}

#[test]
fn e2e_2750_consolidated_entities_persisted_and_boost_ram_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("cons_boost.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..4u64 {
            s.record_commit("xinghe", "星河引擎", APP_TERM, NOW + i);
            s.record_commit("xinghe", "星河引擎", APP_NOTES, NOW + 10 + i);
        }
        let _ = s.consolidate_entities_at(NOW + 50, true);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(
        reopened
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "星河引擎")
    );
    assert!(reopened.score_boost("xinghe", "星河引擎", APP_TERM, NOW + 60) > 0.0);
}

#[test]
fn e2e_2751_app_affinity_isolated_per_bundle_id() {
    let mut store = UserStore::new();
    for i in 0..5u64 {
        store.record_commit("xinghe", "星河", APP_TERM, NOW + i);
    }
    assert_eq!(store.app_affinity_count(APP_TERM, "星河"), 5);
    assert_eq!(store.app_affinity_count(APP_CHAT, "星河"), 0);
    assert!(
        store.score_boost("xinghe", "星河", APP_TERM, NOW + 10)
            > store.score_boost("xinghe", "星河", APP_CHAT, NOW + 10)
    );
}

#[test]
fn e2e_2752_user_store_debug_fmt_non_empty_and_no_panic() {
    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    let dbg = format!("{store:?}");
    assert!(dbg.contains("UserStore"));
    assert!(dbg.contains("habits_len: 1"));
}

#[test]
fn e2e_2753_empty_reading_or_surface_guards_across_all_write_apis() {
    let mut store = UserStore::new();
    store.record_commit("", "落墨", APP_NOTES, NOW);
    store.record_commit("luomo", "", APP_NOTES, NOW);
    store.record_negative_feedback("", "错", "对");
    store.record_negative_feedback("luomo", "落墨", "落墨");
    store.record_bigram("", "落墨", NOW);
    store.record_bigram("落墨", "", NOW);
    assert_eq!(store.habit_count(), 0);
    assert!(store.negative_feedback_entries().is_empty());
    assert_eq!(store.bigram_boost("", "落墨"), 0.0);
}

#[test]
fn e2e_2754_in_memory_store_rollback_returns_false_cleanly() {
    let mut store = UserStore::new();
    store.snapshot_personalization_before_promotion(NOW);
    assert!(!store.rollback_personalization_snapshot());
}

// ============================================================================
// Axis K: Longitudinal 50-200 Turn Anti-Poisoning, Evolution Canary & Silent Migration Closure
// (`E2E-2755`..`E2E-2786`, 32 tests)
// ============================================================================

#[test]
fn e2e_2755_hundred_turn_single_commit_mistake_revert_never_resurrects() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("long_revert_100.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for turn in 0..100u64 {
        let reading = format!("mistake{turn}");
        let bad = format!("误触词{turn}");
        store.record_commit(&reading, &bad, APP_CHAT, NOW + turn * 5);
        store.revert_commit_for_app(&reading, &bad, APP_CHAT);
    }
    assert_eq!(store.habit_count(), 0);
    drop(store);

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 0);
    for turn in 0..100u64 {
        assert_eq!(
            reopened.app_affinity_count(APP_CHAT, &format!("误触词{turn}")),
            0
        );
    }
}

#[test]
fn e2e_2756_two_hundred_turn_bidirectional_pingpong_stays_zero_net_poison() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("pingpong_200.db");
    let pairs = [
        ("tongyi", "同意", "统一"),
        ("shangxian", "上线", "上限"),
        ("huifu", "回复", "恢复"),
        ("xiaofei", "消费", "小费"),
        ("qingxi", "清晰", "清洗"),
        ("wenti", "问题", "文体"),
    ];
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        for turn in 0..200usize {
            let (r, a, b) = pairs[turn % pairs.len()];
            // Record forward then reverse on every turn -> net 0 after every pair of ops.
            store.record_negative_feedback(r, a, b);
            store.record_negative_feedback(r, b, a);
        }
        assert!(store.negative_feedback_entries().is_empty());
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.negative_feedback_entries().is_empty());
    for (r, a, b) in pairs {
        assert_eq!(reopened.score_boost(r, a, APP_NOTES, NOW + 1000), 0.0);
        assert_eq!(reopened.score_boost(r, b, APP_NOTES, NOW + 1000), 0.0);
    }
}

#[test]
fn e2e_2757_legacy_db_pingpong_cleanup_v1_silent_migration_and_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let legacy_db = dir.path().join("legacy_pingpong.db");
    {
        let conn = Connection::open(&legacy_db).unwrap();
        conn.execute_batch(
            "CREATE TABLE negative_feedback (
                 reading TEXT NOT NULL,
                 rejected_surface TEXT NOT NULL,
                 preferred_surface TEXT NOT NULL,
                 count INTEGER NOT NULL DEFAULT 1,
                 PRIMARY KEY (reading, rejected_surface, preferred_surface)
             );
             CREATE TABLE personal_confusion_map (
                 slip_norm TEXT PRIMARY KEY,
                 slip_raw TEXT NOT NULL,
                 canonical TEXT NOT NULL,
                 context_tags TEXT NOT NULL DEFAULT '',
                 confirm_count INTEGER NOT NULL DEFAULT 1,
                 confidence REAL NOT NULL DEFAULT 0.6,
                 source TEXT NOT NULL DEFAULT 'implicit_edit',
                 last_seen_secs INTEGER NOT NULL DEFAULT 0,
                 enabled INTEGER NOT NULL DEFAULT 1
             );
             INSERT INTO negative_feedback VALUES ('tongyi', '统一', '同意', 5);
             INSERT INTO negative_feedback VALUES ('tongyi', '同意', '统一', 3);
             INSERT INTO negative_feedback VALUES ('shangxian', '上限', '上线', 4);
             INSERT INTO negative_feedback VALUES ('shangxian', '上线', '上限', 4);
             INSERT INTO negative_feedback VALUES ('huifu', '恢复', '回复', 2);
             INSERT INTO negative_feedback VALUES ('huifu', '回复', '恢复', 5);
             INSERT INTO negative_feedback VALUES ('shoujinti', '受精体', '瘦金体', 6);
             INSERT INTO personal_confusion_map VALUES ('问题', '问题', '文体', '', 7, 0.99, \
             'negative_feedback', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('文体', '文体', '问题', '', 4, 0.99, \
             'negative_feedback', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('fly', 'fly', 'fl', '', 8, 0.99, \
             'user_manual_edit', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('眼开', '眼开', '颜楷', '', 7, 0.99, \
             'negative_feedback', 100, 1);",
        )
        .unwrap();
    }

    // First open triggers silent `pingpong_cleanup_v1`.
    let m1 = UserStore::open_sqlite(&legacy_db).unwrap();
    assert_eq!(
        m1.candidate_authority("tongyi", "同意", NOW).neg_pref_count,
        2
    );
    assert_eq!(
        m1.candidate_authority("tongyi", "统一", NOW).neg_pref_count,
        0
    );
    assert_eq!(
        m1.candidate_authority("shangxian", "上线", NOW)
            .neg_pref_count,
        0
    );
    assert_eq!(
        m1.candidate_authority("shangxian", "上限", NOW)
            .neg_pref_count,
        0
    );
    assert_eq!(
        m1.candidate_authority("huifu", "恢复", NOW).neg_pref_count,
        3
    );
    assert_eq!(
        m1.candidate_authority("shoujinti", "瘦金体", NOW)
            .neg_pref_count,
        6
    );

    let slips: Vec<&str> = m1
        .personal_confusions()
        .iter()
        .map(|c| c.slip_norm.as_str())
        .collect();
    assert!(!slips.contains(&"问题"));
    assert!(!slips.contains(&"文体"));
    assert!(!slips.contains(&"fly"));
    assert!(slips.contains(&"眼开"));
    assert!(slips.contains(&"受精体"));
    drop(m1);

    // Second open MUST be idempotent (`pingpong_cleanup_v1 == '1'` already stamped).
    let m2 = UserStore::open_sqlite(&legacy_db).unwrap();
    assert_eq!(
        m2.candidate_authority("tongyi", "同意", NOW).neg_pref_count,
        2
    );
    assert_eq!(
        m2.candidate_authority("huifu", "恢复", NOW).neg_pref_count,
        3
    );
    assert_eq!(
        m2.candidate_authority("shoujinti", "瘦金体", NOW)
            .neg_pref_count,
        6
    );
}

#[test]
fn e2e_2758_legacy_voice_debug_log_without_provenance_columns_silent_alter() {
    let dir = tempfile::tempdir().unwrap();
    let legacy_db = dir.path().join("legacy_vdl.db");
    {
        let conn = Connection::open(&legacy_db).unwrap();
        conn.execute_batch(
            "CREATE TABLE voice_debug_log (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 created_ms INTEGER NOT NULL,
                 app_bundle_id TEXT NOT NULL,
                 stop_reason TEXT NOT NULL,
                 audio_ms INTEGER NOT NULL,
                 pass1_ms INTEGER NOT NULL,
                 pass2_ms INTEGER NOT NULL,
                 pass1_draft TEXT NOT NULL,
                 rag_terms TEXT NOT NULL,
                 prev_commit TEXT NOT NULL,
                 pass2_raw TEXT NOT NULL,
                 final_text TEXT NOT NULL,
                 noop_guarded INTEGER NOT NULL DEFAULT 0,
                 wav_path TEXT NOT NULL DEFAULT ''
             );
             INSERT INTO voice_debug_log (created_ms, app_bundle_id, stop_reason, audio_ms, \
             pass1_ms, pass2_ms, pass1_draft, rag_terms, prev_commit, pass2_raw, final_text)
             VALUES (1000, 'com.apple.Notes', 'key_release', 800, 50, 40, '旧日志', '', '', \
             '[APPEND] 旧日志', '旧日志');",
        )
        .unwrap();
    }

    let store = UserStore::open_sqlite(&legacy_db).unwrap();
    let new_id = store.record_voice_debug_event(
        NOW * 1000,
        APP_NOTES,
        "key_release",
        900,
        60,
        45,
        "新日志",
        "",
        "",
        "[APPEND] 新日志",
        "新日志",
        false,
        "",
        "0.45.4",
        "wave10",
        "p1->p2",
    );
    assert!(new_id >= 2);
}

#[test]
fn e2e_2759_legacy_v1_consolidation_schema_auto_migrates_to_current_version() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("legacy_v1_cons.db");
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE user_habits (
                 reading TEXT NOT NULL, surface TEXT NOT NULL, weight REAL NOT NULL,
                 last_used_secs INTEGER NOT NULL, commit_count INTEGER NOT NULL DEFAULT 1,
                 PRIMARY KEY (reading, surface)
             );
             CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO sync_meta VALUES ('entity_consolidation_version', '1');
             INSERT INTO user_habits VALUES ('luomo', '落墨', 5.0, 1760000000, 5);",
        )
        .unwrap();
    }

    let mut store = UserStore::open_sqlite(&db).unwrap();
    assert!(
        store
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "落墨")
    );
    // Lexicon-aware consolidation upgrades schema version from v1 to current
    // ENTITY_CONSOLIDATION_VERSION.
    let lex = Lexicon::with_builtin_seed();
    let rep = store.consolidate_entities_with_lexicon(Some(&lex), NOW + 50, false);
    assert!(rep.ran);
    let conn = Connection::open(&db).unwrap();
    let ver: String = conn
        .query_row(
            "SELECT value FROM sync_meta WHERE key = 'entity_consolidation_version'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(ver.parse::<u32>().unwrap(), ENTITY_CONSOLIDATION_VERSION);
}

#[test]
fn e2e_2760_legacy_v1_personalization_schema_preserves_manual_and_remines_auto() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("legacy_v1_pers.db");
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE personal_confusion_map (
                 slip_norm TEXT PRIMARY KEY, slip_raw TEXT NOT NULL, canonical TEXT NOT NULL,
                 context_tags TEXT NOT NULL DEFAULT '', confirm_count INTEGER NOT NULL DEFAULT 1,
                 confidence REAL NOT NULL DEFAULT 0.6, source TEXT NOT NULL DEFAULT \
             'implicit_edit',
                 last_seen_secs INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1
             );
             CREATE TABLE negative_feedback (
                 reading TEXT NOT NULL, rejected_surface TEXT NOT NULL,
                 preferred_surface TEXT NOT NULL, count INTEGER NOT NULL,
                 PRIMARY KEY (reading, rejected_surface, preferred_surface)
             );
             CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO sync_meta VALUES ('personalization_schema_version', '1');
             INSERT INTO personal_confusion_map VALUES ('f c', 'F C', 'RFC', '', 3, 0.95, \
             'manual', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('旧自动', '旧自动', '旧目标', '', 2, 0.8, \
             'implicit_edit', 100, 1);
             INSERT INTO negative_feedback VALUES ('shoujinti', '受精体', '瘦金体', 3);",
        )
        .unwrap();
    }

    let store = UserStore::open_sqlite(&db).unwrap();
    let slips: Vec<&str> = store
        .personal_confusions()
        .iter()
        .map(|c| c.slip_norm.as_str())
        .collect();
    assert!(
        slips.contains(&"f c"),
        "manual entry must survive schema upgrade"
    );
    if PERSONALIZATION_SCHEMA_VERSION > 1 {
        assert!(!slips.contains(&"旧自动"));
        assert!(slips.contains(&"受精体"));
    }
}

#[test]
fn e2e_2761_sixty_turn_oov_entity_promotion_consolidate_canary_rollback_relearn() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("evo_lifecycle.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    // 1. 60-turn typing of genuine OOV entities across apps.
    for turn in 0..60u64 {
        let app = if turn % 2 == 0 { APP_TERM } else { APP_NOTES };
        store.record_commit("xinghe", "星河引擎", app, NOW + turn * 60);
        if turn % 3 == 0 {
            store.record_commit("luomo", "落墨", app, NOW + turn * 60 + 5);
        }
    }
    let rep = store.consolidate_entities_at(NOW + 4_000, true);
    assert!(rep.ran);
    assert!(
        store
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "星河引擎")
    );

    // 2. Promote passing canary gen 1.
    store.upsert_personal_confusion("受精体", "瘦金体", APP_NOTES, "manual", NOW + 4_100, 2);
    store.record_daily_evolution_report(&make_daily_report(
        "2026-12-25",
        NOW + 4_100,
        true,
        true,
        0.18,
    ));
    store.snapshot_personalization_before_promotion(NOW + 4_200);

    // 3. Simulate regressive gen 2 -> canary fails -> rollback!
    store.upsert_personal_confusion("噪词", "错词", APP_NOTES, "mined", NOW + 4_300, 2);
    store.record_daily_evolution_report(&make_daily_report(
        "2026-12-26",
        NOW + 4_300,
        false,
        false,
        -0.08,
    ));
    assert!(store.rollback_personalization_snapshot());
    assert_eq!(store.personal_confusions().len(), 1);
    assert_eq!(store.personal_confusions()[0].canonical, "瘦金体");

    // 4. Re-learn a valid new pair after rollback.
    store.upsert_personal_confusion("眼开", "颜楷", APP_NOTES, "manual", NOW + 4_500, 2);
    assert_eq!(store.personal_confusions().len(), 2);
}

#[test]
fn e2e_2762_fifty_turn_voice_to_keyboard_correction_feeds_confusion_map() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("voice_to_kb.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    let base_ms = NOW * 1000;

    for turn in 0..50u64 {
        let t = base_ms + turn * 60_000;
        let vid = store.record_voice_debug_event(
            t,
            APP_TERM,
            "key_release",
            1200,
            80,
            50,
            "哭得",
            "",
            "",
            "[APPEND] 哭得",
            "哭得",
            false,
            "",
            "0.45.4",
            "wave10",
            "p1->p2",
        );
        store.record_timeline_event(t, "voice", APP_TERM, "哭得", "", "", vid);
        store.record_timeline_event(t + 3_000, "keyboard", APP_TERM, "CUDA", "", "", 0);
    }

    let mined = store.mine_implicit_edits_since(0, 500);
    let cuda_hits: Vec<_> = mined.iter().filter(|m| m.canonical == "CUDA").collect();
    assert!(!cuda_hits.is_empty());
    for hit in cuda_hits {
        store.upsert_personal_confusion(
            &hit.slip,
            &hit.canonical,
            &hit.app_bundle_id,
            &hit.source,
            NOW + 5000,
            hit.confirm_weight,
        );
    }
    let entry = store
        .personal_confusions()
        .iter()
        .find(|e| e.canonical == "CUDA")
        .unwrap();
    assert!(entry.confirm_count >= 2);
    assert!(entry.is_direct_repair_eligible(false));
}

#[test]
fn e2e_2763_hundred_turn_unverified_voice_hallucinations_never_poison_consolidated() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("voice_halluc_100.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for turn in 0..100u64 {
        store.record_timeline_event(
            (NOW + turn * 10) * 1000,
            "voice",
            APP_TERM,
            "HallucinatedTokenXYZ",
            "",
            "",
            (turn + 1).cast_signed(),
        );
    }
    let _ = store.consolidate_entities_at(NOW + 2_000, true);
    assert!(
        !store
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical.contains("Hallucinated"))
    );
}

#[test]
fn e2e_2764_eighty_turn_mixed_genuine_commits_and_accidental_reverts() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mixed_80.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for turn in 0..80u64 {
        if turn % 4 == 0 {
            // Genuine commit to `星河引擎`.
            store.record_commit("xinghe", "星河引擎", APP_TERM, NOW + turn * 5);
        } else {
            // Accidental commit immediately reverted.
            store.record_commit("xinghe", "星和引情", APP_TERM, NOW + turn * 5);
            store.revert_commit_for_app("xinghe", "星和引情", APP_TERM);
        }
    }
    assert_eq!(store.habit_count(), 1);
    assert_eq!(
        store
            .candidate_authority("xinghe", "星河引擎", NOW + 500)
            .commit_count,
        20
    );
    assert_eq!(
        store
            .candidate_authority("xinghe", "星和引情", NOW + 500)
            .commit_count,
        0
    );
}

#[test]
fn e2e_2765_sixty_turn_bigram_learning_and_recency_shift() {
    let mut store = UserStore::new();
    for i in 0..30u64 {
        store.record_bigram("启动", "旧引擎", NOW + i);
    }
    assert_eq!(
        store.predict_next_phrase("准备启动").as_deref(),
        Some("旧引擎")
    );

    for i in 0..35u64 {
        store.record_bigram("启动", "新引擎", NOW + 100 + i);
    }
    assert_eq!(
        store.predict_next_phrase("准备启动").as_deref(),
        Some("新引擎")
    );
}

#[test]
fn e2e_2766_fifty_cycle_snapshot_promote_rollback_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rb_50.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.upsert_personal_confusion("眼开", "颜楷", APP_NOTES, "manual", NOW, 2);

    for cycle in 0..50u64 {
        store.snapshot_personalization_before_promotion(NOW + cycle * 10);
        store.upsert_personal_confusion(
            &format!("噪词{cycle}"),
            &format!("错标{cycle}"),
            APP_NOTES,
            "mined",
            NOW + cycle * 10 + 1,
            2,
        );
        assert!(store.rollback_personalization_snapshot());
        assert_eq!(store.personal_confusions().len(), 1);
        assert_eq!(store.personal_confusions()[0].canonical, "颜楷");
    }
}

#[test]
fn e2e_2767_hundred_turn_cross_app_scene_isolation_divergence() {
    let mut store = UserStore::new();
    for turn in 0..50u64 {
        store.record_commit("wenti", "问题", APP_TERM, NOW + turn * 2);
        store.record_commit("wenti", "文体", APP_BROWSER, NOW + turn * 2 + 1);
    }
    // Strong affinity for `问题` in terminal and `文体` in browser.
    assert!(
        store.score_boost("wenti", "问题", APP_TERM, NOW + 200)
            > store.score_boost("wenti", "文体", APP_TERM, NOW + 200)
    );
    assert!(
        store.score_boost("wenti", "文体", APP_BROWSER, NOW + 200)
            > store.score_boost("wenti", "问题", APP_BROWSER, NOW + 200)
    );
}

#[test]
fn e2e_2768_fifty_turn_clear_and_relearn_with_tombstone_monotonicity() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("tombstone_50.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for cycle in 0..50u64 {
        let base_t = NOW + cycle * 1_000;
        store.record_commit("luomo", "落墨", APP_NOTES, base_t);
        store.clear_all_at(base_t + 500);
        assert_eq!(store.habit_count(), 0);
        assert_eq!(store.cleared_before_epoch(), base_t + 500);
    }
    // Stale snapshot from cycle 0 MUST NOT resurrect anything.
    let mut stale = UserStore::new();
    stale.record_commit("luomo", "落墨", APP_NOTES, NOW + 10);
    let rep = store
        .import_sync_snapshot(stale.export_sync_snapshot())
        .unwrap();
    assert_eq!(rep.habits_merged, 0);
    assert_eq!(store.habit_count(), 0);
}

#[test]
fn e2e_2769_sixty_turn_reranker_retraining_weights_stay_bounded_and_finite() {
    let mut pairs = Vec::new();
    for i in 0..60usize {
        pairs.push(RerankerTrainingPair {
            reading: format!("read{}", i % 10),
            app_bundle_id: if i % 2 == 0 { APP_TERM } else { APP_NOTES }.into(),
            chosen_surface: format!("优选{}", i % 10),
            rejected_surface: format!("劣选{}", i % 10),
            weight: 1.5,
        });
    }
    let w = train_personal_reranker(&pairs, NOW);
    assert!(
        w.feature_weights
            .iter()
            .all(|v| v.is_finite() && v.abs() < 20.0)
    );
    assert!(
        w.app_surface_bias
            .values()
            .all(|v| v.is_finite() && v.abs() < 20.0)
    );
    let (wins, total) = evaluate_personal_reranker_pairs(&w, &pairs);
    assert_eq!(total, 60);
    assert_eq!(wins, 60);
}

#[test]
fn e2e_2770_multi_day_consolidation_interval_skips_when_fresh_and_runs_when_overdue() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("cons_interval.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..3u64 {
        store.record_commit("luomo", "落墨", APP_NOTES, NOW + i);
    }
    let r1 = store.consolidate_entities_at(NOW + 100, true);
    assert!(r1.ran);
    // 10 minutes later with force=false -> skipped.
    let r2 = store.consolidate_entities_at(NOW + 700, false);
    assert!(!r2.ran);
    // 25 hours later with force=false -> runs automatically.
    let r3 = store.consolidate_entities_at(NOW + 90_100, false);
    assert!(r3.ran);
}

#[test]
fn e2e_2771_longitudinal_50_day_evolution_report_history_capped_query() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("evo_50days.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for d in 1..=50u64 {
        store.record_daily_evolution_report(&make_daily_report(
            &format!("day-{d:03}"),
            NOW + d * 86_400,
            true,
            true,
            0.1,
        ));
    }
    let top10 = store.recent_evolution_reports(10);
    assert_eq!(top10.len(), 10);
    assert_eq!(top10[0].day_key, "day-050");
    assert_eq!(top10[9].day_key, "day-041");
}

#[test]
fn e2e_2772_longitudinal_pingpong_with_asymmetric_drift_settles_to_true_margin() {
    let mut store = UserStore::new();
    // 35 votes for A, 28 votes for B -> net 7 in favor of A, zero reverse rows.
    for i in 0..63usize {
        if i % 9 < 5 {
            store.record_negative_feedback("tongyi", "统一", "同意");
        } else {
            store.record_negative_feedback("tongyi", "同意", "统一");
        }
    }
    let entries = store.negative_feedback_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].2, "同意");
    assert_eq!(entries[0].3, 7);
}

#[test]
fn e2e_2773_pingpong_cleanup_v1_preserves_non_truncated_ascii_confusions() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("legacy_ascii_keep.db");
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE personal_confusion_map (
                 slip_norm TEXT PRIMARY KEY, slip_raw TEXT NOT NULL, canonical TEXT NOT NULL,
                 context_tags TEXT NOT NULL DEFAULT '', confirm_count INTEGER NOT NULL DEFAULT 1,
                 confidence REAL NOT NULL DEFAULT 0.6, source TEXT NOT NULL DEFAULT \
             'user_manual_edit',
                 last_seen_secs INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1
             );
             INSERT INTO personal_confusion_map VALUES ('fly', 'fly', 'fl', '', 5, 0.9, \
             'user_manual_edit', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('pitoc', 'pitoc', 'PyTorch', '', 5, 0.95, \
             'user_manual_edit', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('f c', 'F C', 'RFC', '', 4, 0.95, \
             'manual', 100, 1);",
        )
        .unwrap();
    }
    let store = UserStore::open_sqlite(&db).unwrap();
    let slips: Vec<&str> = store
        .personal_confusions()
        .iter()
        .map(|c| c.slip_norm.as_str())
        .collect();
    assert!(!slips.contains(&"fly"));
    assert!(slips.contains(&"pitoc"));
    assert!(slips.contains(&"f c"));
}

#[test]
fn e2e_2774_longitudinal_100_turn_habit_decay_and_reinforcement_stability() {
    let mut store = UserStore::new();
    for day in 0..100u64 {
        let ts = NOW + day * 86_400;
        store.record_commit("luomo", "落墨", APP_NOTES, ts);
        let auth = store.candidate_authority("luomo", "落墨", ts);
        assert!(auth.decayed_weight.is_finite());
        // Geometric series sum_k exp(-0.0495 * k) converges below ~21.0.
        assert!(
            auth.decayed_weight < 25.0,
            "weight diverged: {}",
            auth.decayed_weight
        );
    }
    assert_eq!(
        store
            .candidate_authority("luomo", "落墨", NOW + 99 * 86_400)
            .commit_count,
        100
    );
}

#[test]
fn e2e_2775_longitudinal_50_turn_multi_surface_custom_phrase_ranking_reorders() {
    let mut store = UserStore::new();
    for i in 0..10u64 {
        store.record_commit("shishi", "事实", APP_NOTES, NOW + i);
    }
    assert_eq!(store.lookup_custom_phrases("shishi")[0].0, "事实");
    for i in 0..40u64 {
        store.record_commit("shishi", "试试", APP_NOTES, NOW + 100 + i);
    }
    assert_eq!(store.lookup_custom_phrases("shishi")[0].0, "试试");
}

#[test]
fn e2e_2776_longitudinal_demote_or_purge_drains_high_count_habit_to_zero() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("drain_demote.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..6u64 {
        store.record_commit("badterm", "坏词", APP_NOTES, NOW + i);
    }
    // 6 -> 5 -> 4 -> 3 -> purged!
    for _ in 0..4 {
        store.demote_or_purge_misrecognition("badterm", "坏词");
    }
    assert_eq!(
        store
            .candidate_authority("badterm", "坏词", NOW + 20)
            .commit_count,
        0
    );
    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 0);
}

#[test]
fn e2e_2777_longitudinal_50_turn_keyboard_corroborates_mixed_case_over_lowercase() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("case_corrob.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..25u64 {
        store.record_commit("pytorch", "pytorch", APP_TERM, NOW + i);
        store.record_timeline_event(
            (NOW + 100 + i) * 1000,
            "keyboard",
            APP_TERM,
            "PyTorch",
            "",
            "",
            0,
        );
    }
    let _ = store.consolidate_entities_at(NOW + 500, true);
    let names: Vec<&str> = store
        .consolidated_entities()
        .iter()
        .map(|e| e.canonical.as_str())
        .collect();
    assert!(
        names.contains(&"PyTorch"),
        "expected canonical PyTorch in {names:?}"
    );
}

#[test]
fn e2e_2778_voice_debug_log_auto_prune_keeps_bounded_window() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("vdl_prune.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    // Insert 2,176 rows (multiple of 128) inside one batch transaction so prune fires fast.
    store.with_batch_transaction(|s| {
        for i in 0..2_176u64 {
            let _ = s.record_voice_debug_event(
                NOW * 1000 + i,
                APP_TERM,
                "key_release",
                500,
                20,
                15,
                "草稿",
                "",
                "",
                "[APPEND] 草稿",
                "草稿",
                false,
                "",
                "0.45.4",
                "wave10",
                "p1->p2",
            );
        }
    });
    let conn = Connection::open(&db).unwrap();
    let cnt: i64 = conn
        .query_row("SELECT COUNT(*) FROM voice_debug_log", [], |r| r.get(0))
        .unwrap();
    assert!(
        cnt <= 2_000,
        "voice_debug_log should prune to <=2000, got {cnt}"
    );
}

#[test]
fn e2e_2779_fifty_turn_sync_idempotency_between_two_persistent_stores() {
    let dir = tempfile::tempdir().unwrap();
    let mut mac = UserStore::open_sqlite(&dir.path().join("mac.db")).unwrap();
    let mut phone = UserStore::open_sqlite(&dir.path().join("phone.db")).unwrap();

    for turn in 0..50u64 {
        mac.record_commit(
            &format!("m{turn}"),
            &format!("端词{turn}"),
            APP_TERM,
            NOW + turn,
        );
        phone.record_commit(
            &format!("p{turn}"),
            &format!("机词{turn}"),
            APP_CHAT,
            NOW + turn,
        );
        if turn % 10 == 9 {
            let s_m = mac.export_sync_snapshot();
            let s_p = phone.export_sync_snapshot();
            phone.import_sync_snapshot(s_m).unwrap();
            mac.import_sync_snapshot(s_p).unwrap();
        }
    }
    assert_eq!(
        canonical_sync(mac.export_sync_snapshot()),
        canonical_sync(phone.export_sync_snapshot())
    );
    assert_eq!(mac.habit_count(), 100);
}

#[test]
fn e2e_2780_fifty_turn_timeline_since_cursor_pagination_completeness() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("cursor.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    let base_ms = NOW * 1000;
    store.with_batch_transaction(|s| {
        for i in 0..100u64 {
            s.record_timeline_event(
                base_ms + i * 1_000,
                "keyboard",
                APP_NOTES,
                &format!("词{i}"),
                "",
                "",
                0,
            );
        }
    });
    let first_half = store.timeline_events_since(base_ms.cast_signed(), 50);
    assert_eq!(first_half.len(), 50);
    let next_cursor = first_half.last().unwrap().created_ms + 1;
    let second_half = store.timeline_events_since(next_cursor, 100);
    assert_eq!(second_half.len(), 50);
}

#[test]
fn e2e_2781_longitudinal_personal_confusion_confidence_saturates_at_0_99() {
    let mut store = UserStore::new();
    for step in 0..50u64 {
        store.upsert_personal_confusion("受精体", "瘦金体", APP_NOTES, "manual", NOW + step, 1);
    }
    let e = &store.personal_confusions()[0];
    assert_eq!(e.confirm_count, 50);
    assert!((e.confidence - 0.99).abs() < 1e-5);
}

#[test]
fn e2e_2782_longitudinal_toggle_disable_enable_survives_reopen_50_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("toggle_50.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.upsert_personal_confusion("眼开", "颜楷", APP_NOTES, "manual", NOW, 2);

    for step in 0..50usize {
        let target = step % 2 == 1;
        assert!(store.set_personal_confusion_enabled("眼开", target));
        assert_eq!(store.personal_confusions()[0].enabled, target);
    }
    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.personal_confusions()[0].enabled);
}

#[test]
fn e2e_2783_longitudinal_multiple_confusions_sorted_by_confirm_count_desc() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sort_conf.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for (idx, (slip, canon, cnt)) in [
        ("受精体", "瘦金体", 2),
        ("眼开", "颜楷", 7),
        ("哭得", "CUDA", 4),
        ("f c", "RFC", 10),
    ]
    .into_iter()
    .enumerate()
    {
        store.upsert_personal_confusion(slip, canon, APP_TERM, "manual", NOW + idx as u64, cnt);
    }
    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    let counts: Vec<u32> = reopened
        .personal_confusions()
        .iter()
        .map(|c| c.confirm_count)
        .collect();
    assert_eq!(counts, vec![10, 7, 4, 2]);
}

#[test]
fn e2e_2784_longitudinal_50_turn_manual_edit_numeral_slot_generalization() {
    let base_ms = (NOW * 1000).cast_signed();
    let mut events = Vec::new();
    for n in 1..=12i64 {
        events.push(TimelineEventRecord {
            id: n,
            created_ms: base_ms + n * 10_000,
            modality: "user_manual_edit".into(),
            app_bundle_id: APP_TERM.into(),
            text: String::new(),
            diff_old: format!("face {n}"),
            diff_new: format!("phase {n}"),
            voice_log_id: n,
        });
    }
    let mined = mine_implicit_edits(&events, &[]);
    let tpl_count = mined
        .iter()
        .filter(|m| m.slip == "face <n>" && m.canonical == "phase <n>")
        .count();
    assert!(tpl_count >= 1);
}

#[test]
fn e2e_2785_longitudinal_reranker_overwrite_keeps_latest_prev_snapshot_only() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rr_prev.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for g in 1..=5usize {
        let pairs: Vec<RerankerTrainingPair> = (0..g)
            .map(|i| RerankerTrainingPair {
                reading: format!("r{i}"),
                app_bundle_id: APP_TERM.into(),
                chosen_surface: format!("好词{i}"),
                rejected_surface: format!("坏词{i}"),
                weight: 2.0,
            })
            .collect();
        let w = train_personal_reranker(&pairs, NOW + g as u64);
        store.save_personal_reranker(w, NOW + g as u64);
    }
    assert_eq!(store.personal_reranker().train_pairs, 5);
    assert!(store.rollback_personalization_snapshot());
    assert_eq!(store.personal_reranker().train_pairs, 4);
}

#[test]
fn e2e_2786_longitudinal_50_turn_reload_from_db_preserves_all_state() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reload_50.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    for turn in 0..50u64 {
        store.record_commit(
            &format!("k{turn}"),
            &format!("词{turn}"),
            APP_NOTES,
            NOW + turn,
        );
        if turn % 10 == 9 {
            store.reload_from_db().unwrap();
            assert_eq!(store.habit_count(), (turn + 1) as usize);
        }
    }
}

// ============================================================================
// Axis L: Ergonomics, Latency Budgets & Concurrency/Fault Resilience
// (`E2E-2787`..`E2E-2818`, 32 tests)
// ============================================================================

#[test]
fn e2e_2787_corrupt_non_sqlite_db_file_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("corrupt.db");
    std::fs::write(&bad_db, b"definitely not a valid sqlite database file!!!").unwrap();
    assert!(UserStore::open_sqlite(&bad_db).is_err());
}

#[test]
fn e2e_2788_truncated_sqlite_header_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("trunc.db");
    std::fs::write(&bad_db, b"SQLite format 3\0").unwrap();
    assert!(UserStore::open_sqlite(&bad_db).is_err());
}

#[test]
fn e2e_2789_directory_as_db_path_returns_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(UserStore::open_sqlite(dir.path()).is_err());
}

#[test]
fn e2e_2790_readonly_db_file_readonly_export_succeeds_without_modifying() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("ro.db");
    {
        let store = UserStore::open_sqlite(&db).unwrap();
        store.record_typing_sample(
            &TypingSample {
                left_context: "打开".into(),
                raw_keys: "chime".into(),
                committed_surface: "Chime".into(),
                app_bundle_id: APP_TERM.into(),
            },
            NOW,
        );
        store.trim_memory();
    }
    let mut perms = std::fs::metadata(&db).unwrap().permissions();
    perms.set_mode(0o444);
    std::fs::set_permissions(&db, perms).unwrap();

    let rows = UserStore::export_typing_samples_readonly(&db).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0.committed_surface, "Chime");

    // Restore permissions so tempdir cleans up reliably.
    let mut rw = std::fs::metadata(&db).unwrap().permissions();
    rw.set_mode(0o644);
    std::fs::set_permissions(&db, rw).unwrap();
}

#[test]
fn e2e_2791_wal_checkpoint_and_trim_memory_preserve_full_integrity() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("wal_trim.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.with_batch_transaction(|s| {
            for i in 0..500u64 {
                s.record_commit(&format!("w{i}"), &format!("词{i}"), APP_NOTES, NOW + i);
            }
        });
        store.trim_memory();
        // Verify PRAGMA integrity_check == ok.
        let conn = Connection::open(&db).unwrap();
        let integrity: String = conn
            .query_row("PRAGMA integrity_check;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(integrity, "ok");
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 500);
}

#[test]
fn e2e_2792_five_thousand_historical_commits_query_and_boost_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("scale_5k.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.with_batch_transaction(|s| {
        for i in 0..5_000u64 {
            s.record_commit(
                &format!("key{i:04}"),
                &format!("词条{i:04}"),
                if i % 2 == 0 { APP_TERM } else { APP_NOTES },
                NOW + i,
            );
        }
    });
    assert_eq!(store.habit_count(), 5_000);

    let t0 = Instant::now();
    for i in 0..1_000u64 {
        let key = format!("key{:04}", (i * 5) % 5_000);
        let surf = format!("词条{:04}", (i * 5) % 5_000);
        assert!(store.score_boost(&key, &surf, APP_TERM, NOW + 6_000) > 0.0);
    }
    let boost_ms = t0.elapsed().as_millis();
    assert!(
        boost_ms < 250,
        "1000 score_boost over 5k commits too slow: {boost_ms}ms"
    );

    let t1 = Instant::now();
    let ents = store.active_personal_entities(NOW + 6_000, 32);
    let ent_ms = t1.elapsed().as_millis();
    assert!(ents.len() <= 32);
    assert!(
        ent_ms < 200,
        "active_personal_entities over 5k commits too slow: {ent_ms}ms"
    );
}

#[test]
fn e2e_2793_five_thousand_commits_reopen_warm_cache_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reopen_5k.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.with_batch_transaction(|s| {
            for i in 0..5_000u64 {
                s.record_commit(&format!("k{i}"), &format!("字词{i}"), APP_NOTES, NOW + i);
            }
        });
    }
    let t0 = Instant::now();
    let reopened = UserStore::open_sqlite(&db).unwrap();
    let open_ms = t0.elapsed().as_millis();
    assert_eq!(reopened.habit_count(), 5_000);
    assert!(open_ms < 2_000, "reopen 5k commits too slow: {open_ms}ms");
}

#[test]
fn e2e_2794_five_thousand_commits_consolidation_latency_budget() {
    let mut store = UserStore::new();
    for i in 0..5_000u64 {
        store.record_commit(&format!("p{i}"), &format!("实体{i}"), APP_NOTES, NOW + i);
    }
    let t0 = Instant::now();
    let rep = store.consolidate_entities_at(NOW + 10_000, true);
    let ms = t0.elapsed().as_millis();
    assert!(rep.ran);
    assert!(ms < 1_000, "consolidation over 5k commits too slow: {ms}ms");
}

#[test]
fn e2e_2795_six_thread_concurrent_sqlite_wal_readers_and_writer_stress() {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(dir.path().join("wal_mt.db"));
    {
        let mut init = UserStore::open_sqlite(&db).unwrap();
        init.record_commit("seed", "初始词", APP_NOTES, NOW);
    }

    let db_w = Arc::clone(&db);
    let writer = thread::spawn(move || {
        let mut s = UserStore::open_sqlite(&db_w).unwrap();
        for i in 0..80u64 {
            s.record_commit(&format!("wt{i}"), &format!("写词{i}"), APP_TERM, NOW + i);
            s.record_typing_sample(
                &TypingSample {
                    left_context: "ctx".into(),
                    raw_keys: format!("wt{i}"),
                    committed_surface: format!("写词{i}"),
                    app_bundle_id: APP_TERM.into(),
                },
                NOW + i,
            );
        }
    });

    let readers: Vec<_> = (0..5usize)
        .map(|_| {
            let db_r = Arc::clone(&db);
            thread::spawn(move || {
                for _ in 0..25 {
                    let _ = UserStore::export_typing_samples_readonly(&db_r);
                }
            })
        })
        .collect();

    writer.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }

    let final_s = UserStore::open_sqlite(&db).unwrap();
    assert!(final_s.habit_count() >= 81);
}

#[test]
fn e2e_2796_eight_thread_concurrent_shared_arc_user_store_reads() {
    let mut store = UserStore::new();
    for i in 0..300u64 {
        store.record_commit(&format!("rd{i}"), &format!("读词{i}"), APP_TERM, NOW + i);
        store.record_bigram(&format!("前{i}"), &format!("读词{i}"), NOW + i);
    }
    store.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    let shared = Arc::new(std::sync::Mutex::new(store));

    let handles: Vec<_> = (0..8usize)
        .map(|tid| {
            let s = Arc::clone(&shared);
            thread::spawn(move || {
                for iter in 0..200usize {
                    let idx = (tid * 37 + iter) % 300;
                    let guard = s.lock().unwrap();
                    assert!(
                        guard.score_boost(
                            &format!("rd{idx}"),
                            &format!("读词{idx}"),
                            APP_TERM,
                            NOW + 500
                        ) > 0.0
                    );
                    assert!(!guard.lookup_custom_phrases(&format!("rd{idx}")).is_empty());
                    assert_eq!(
                        guard
                            .candidate_authority("shoujinti", "瘦金体", NOW + 500)
                            .neg_pref_count,
                        1
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2797_hostile_sync_snapshot_nan_inf_empty_and_extreme_weights_clamped() {
    let mut store = UserStore::new();
    let hostile = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![
            chime_lexicon::UserSyncHabit {
                reading: "nan_w".into(),
                surface: "无效".into(),
                weight: f32::NAN,
                last_used_secs: NOW,
                commit_count: 1,
            },
            chime_lexicon::UserSyncHabit {
                reading: "inf_w".into(),
                surface: "无穷".into(),
                weight: f32::INFINITY,
                last_used_secs: NOW,
                commit_count: 1,
            },
            chime_lexicon::UserSyncHabit {
                reading: "huge_w".into(),
                surface: "超大权重".into(),
                weight: 9999.0,
                last_used_secs: NOW,
                commit_count: 0,
            },
            chime_lexicon::UserSyncHabit {
                reading: String::new(),
                surface: "空读音".into(),
                weight: 2.0,
                last_used_secs: NOW,
                commit_count: 1,
            },
        ],
        user_bigrams: vec![],
        app_affinity: vec![],
        negative_feedback: vec![],
    };
    let rep = store.import_sync_snapshot(hostile).unwrap();
    // Only `huge_w` is valid and clamped to 20.0 with commit_count >= 1.
    assert_eq!(rep.habits_merged, 1);
    let auth = store.candidate_authority("huge_w", "超大权重", NOW);
    assert!((auth.decayed_weight - 20.0).abs() < 1e-4);
    assert_eq!(auth.commit_count, 1);
}

#[test]
fn e2e_2798_sql_injection_strings_safely_parameterized_in_all_tables() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sqli.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    let payload = "'; DROP TABLE user_habits; --";
    store.record_commit("sqli", payload, payload, NOW);
    store.record_bigram(payload, "安全词", NOW);
    store.record_negative_feedback("sqli", "旧词", payload);
    store.record_timeline_event(NOW * 1000, "keyboard", payload, payload, "", "", 0);
    drop(store);

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 1);
    assert_eq!(reopened.lookup_custom_phrases("sqli")[0].0, payload);
}

#[test]
fn e2e_2799_overlong_bigram_prev_over_16_chars_rejected_cleanly() {
    let mut store = UserStore::new();
    store.record_bigram(
        "这是一段超过十六个汉字的很长很长很长的上下文前缀",
        "后续词",
        NOW,
    );
    assert_eq!(
        store.bigram_boost("这是一段超过十六个汉字的很长很长很长的上下文前缀", "后续词"),
        0.0
    );
}

#[test]
fn e2e_2800_sync_import_skips_zero_count_bigrams_affinity_and_neg_feedback() {
    let mut store = UserStore::new();
    let snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![],
        user_bigrams: vec![chime_lexicon::UserSyncBigram {
            prev_surface: "前".into(),
            next_surface: "后".into(),
            count: 0,
            last_used_secs: NOW,
        }],
        app_affinity: vec![chime_lexicon::UserSyncAppAffinity {
            app_bundle_id: APP_TERM.into(),
            surface: "词".into(),
            count: 0,
        }],
        negative_feedback: vec![chime_lexicon::UserSyncNegativeFeedback {
            reading: "r".into(),
            rejected_surface: "甲甲".into(),
            preferred_surface: "乙乙".into(),
            count: 0,
        }],
    };
    let rep = store.import_sync_snapshot(snap).unwrap();
    assert_eq!(rep.bigrams_merged, 0);
    assert_eq!(rep.app_affinity_merged, 0);
    assert_eq!(rep.negative_feedback_merged, 0);
}

#[test]
fn e2e_2801_export_typing_samples_on_in_memory_store_returns_empty_ok() {
    let store = UserStore::new();
    assert!(store.export_typing_samples().unwrap().is_empty());
}

#[test]
fn e2e_2802_export_typing_samples_readonly_missing_file_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(UserStore::export_typing_samples_readonly(&dir.path().join("missing.db")).is_err());
}

#[test]
fn e2e_2803_personal_reranker_empty_training_pairs_returns_empty_weights() {
    let w = train_personal_reranker(&[], NOW);
    assert!(w.is_empty());
    assert_eq!(evaluate_personal_reranker_pairs(&w, &[]), (0, 0));
}

#[test]
fn e2e_2804_personal_reranker_extreme_weights_still_finite_no_nan() {
    let pairs = vec![RerankerTrainingPair {
        reading: "zhuliu".into(),
        app_bundle_id: APP_TERM.into(),
        chosen_surface: "驻留".into(),
        rejected_surface: "主流".into(),
        weight: 1_000.0,
    }];
    let w = train_personal_reranker(&pairs, NOW);
    assert!(w.feature_weights.iter().all(|v| v.is_finite()));
    assert!(w.app_surface_bias.values().all(|v| v.is_finite()));
}

#[test]
fn e2e_2805_timeline_query_limit_bounds_clamped_safely() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("tl_bounds.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    store.record_timeline_event(NOW * 1000, "keyboard", APP_NOTES, "词", "", "", 0);
    // Limit 0 clamps to 1; huge limit clamps to 20_000.
    assert_eq!(store.timeline_events_since(0, 0).len(), 1);
    assert_eq!(store.timeline_events_since(0, usize::MAX).len(), 1);
}

#[test]
fn e2e_2806_recent_evolution_reports_limit_bounds_clamped_safely() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rep_bounds.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    store.record_daily_evolution_report(&make_daily_report("2026-12-26", NOW, true, true, 0.1));
    assert_eq!(store.recent_evolution_reports(0).len(), 1);
    assert_eq!(store.recent_evolution_reports(10_000).len(), 1);
}

#[test]
fn e2e_2807_predict_next_phrase_whitespace_and_punctuation_only_returns_none() {
    let mut store = UserStore::new();
    store.record_bigram("宋徽宗", "瘦金体", NOW);
    store.record_bigram("宋徽宗", "瘦金体", NOW + 1);
    assert_eq!(store.predict_next_phrase(""), None);
    assert_eq!(store.predict_next_phrase("   ，，。！？  "), None);
}

#[test]
fn e2e_2808_active_personal_entities_zero_limit_returns_empty() {
    let mut store = UserStore::new();
    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    assert!(store.active_personal_entities(NOW, 0).is_empty());
    assert!(store.active_voice_bias_entities(NOW, 0).is_empty());
    assert!(store.all_lifetime_personal_entities(0).is_empty());
}

#[test]
fn e2e_2809_voice_debug_event_on_in_memory_store_returns_zero_cleanly() {
    let store = UserStore::new();
    let id = store.record_voice_debug_event(
        NOW * 1000,
        APP_TERM,
        "key_release",
        500,
        20,
        10,
        "草稿",
        "",
        "",
        "[APPEND] 草稿",
        "草稿",
        false,
        "",
        "0.45.4",
        "wave10",
        "",
    );
    assert_eq!(id, 0);
}

#[test]
fn e2e_2810_clock_skew_future_last_used_saturates_decay_safely() {
    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW + 86_400 * 30);
    // Querying at an earlier timestamp must saturate elapsed to 0 (no exp(+inf)).
    let auth = store.candidate_authority("luomo", "落墨", NOW);
    assert!(auth.decayed_weight.is_finite());
    assert!((auth.decayed_weight - 1.0).abs() < 1e-5);
}

#[test]
fn e2e_2811_unicode_emoji_and_combining_marks_in_surfaces_persist_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("unicode_edge.db");
    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.record_commit("cafe", "café🚀", APP_CHAT, NOW);
        store.record_bigram("喝", "café🚀", NOW);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.lookup_custom_phrases("cafe")[0].0, "café🚀");
    assert!(reopened.bigram_boost("喝", "café🚀") > 0.0);
}

#[test]
fn e2e_2812_delete_and_toggle_nonexistent_confusion_returns_false() {
    let mut store = UserStore::new();
    assert!(!store.set_personal_confusion_enabled("不存在", false));
    assert!(!store.delete_personal_confusion("不存在"));
}

#[test]
fn e2e_2813_extract_minimal_diff_span_handles_empty_and_disjoint_strings() {
    assert_eq!(extract_minimal_diff_span("", ""), None);
    let diff = extract_minimal_diff_span("abc", "xyz").map(|(o, n, _)| (o, n));
    assert_eq!(diff, Some(("abc".to_string(), "xyz".to_string())));
}

#[test]
fn e2e_2814_numeral_slot_parser_rejects_overflow_and_unicode_garbage() {
    for bad in ["99999", "1000", "🚀", "\0", "一万", "负一"] {
        assert_eq!(parse_numeral_slot_token(bad), None);
    }
}

#[test]
fn e2e_2815_mine_implicit_edits_handles_empty_and_malformed_timeline_rows() {
    let events = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: 0,
            modality: "unknown_modality".into(),
            app_bundle_id: String::new(),
            text: String::new(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: -100,
            modality: "user_manual_edit".into(),
            app_bundle_id: APP_TERM.into(),
            text: String::new(),
            diff_old: "sk-proj-secret1234567890".into(),
            diff_new: "sk-proj-other1234567890".into(),
            voice_log_id: 0,
        },
    ];
    assert!(mine_implicit_edits(&events, &[]).is_empty());
}

#[test]
fn e2e_2816_sync_export_latency_budget_with_5000_habits() {
    let mut store = UserStore::new();
    for i in 0..5_000u64 {
        store.record_commit(
            &format!("sy{i:04}"),
            &format!("同步词{i:04}"),
            APP_NOTES,
            NOW + i,
        );
    }
    let t0 = Instant::now();
    let snap = store.export_sync_snapshot();
    let ms = t0.elapsed().as_millis();
    assert_eq!(snap.habits.len(), 5_000);
    assert!(ms < 500, "sync export 5k habits too slow: {ms}ms");
}

#[test]
fn e2e_2817_voice_bias_entities_scored_deterministic_tie_break() {
    let mut store = UserStore::new();
    store.record_commit("a", "乙词", APP_NOTES, NOW);
    store.record_commit("b", "甲词", APP_NOTES, NOW);
    let scored = store.active_voice_bias_entities_scored(NOW, 10);
    assert_eq!(scored.len(), 2);
    // Equal weight tie-breaks lexicographically by surface.
    assert_eq!(scored[0].0, "乙词");
}

#[test]
fn e2e_2818_multiple_sequential_open_close_cycles_preserve_wal_durability() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reopen_cycles.db");
    for step in 0..30u64 {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit(
            &format!("cy{step}"),
            &format!("周期词{step}"),
            APP_NOTES,
            NOW + step,
        );
        if step % 5 == 0 {
            s.trim_memory();
        }
    }
    let final_s = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(final_s.habit_count(), 30);
}

// =========================================================================
// PR #165 1+3 Regression E2E: Multi-Hop Negative Feedback Cycle Neutralization,
// Habit Suppression Guards & Silent Migration v4/v2 (E2E-4103..E2E-4106)
// =========================================================================

#[test]
fn e2e_4103_exact_repro_three_cycle_and_four_cycle_neutralize_across_sqlite_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("cycles_e2e.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        // 3-cycle: `部署 -> 步数 -> 部属 -> 部署`.
        s.record_negative_feedback("bushu", "部署", "步数");
        s.record_negative_feedback("bushu", "步数", "部属");
        s.record_negative_feedback("bushu", "部属", "部署");

        // 4-cycle: `甲词 -> 乙词 -> 丙词 -> 丁词 -> 甲词`.
        s.record_negative_feedback("c4", "甲词", "乙词");
        s.record_negative_feedback("c4", "乙词", "丙词");
        s.record_negative_feedback("c4", "丙词", "丁词");
        s.record_negative_feedback("c4", "丁词", "甲词");

        // Acyclic 2-hop chain (`凯模 -> 楷模 -> 开模`) must stay intact.
        s.record_negative_feedback("kaimo", "楷模", "开模");
        s.record_negative_feedback("kaimo", "凯模", "楷模");
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    let entries = reopened.negative_feedback_entries();
    assert!(
        entries.iter().all(|(r, _, _, _)| r != "bushu"),
        "3-cycle on `bushu` must stay neutralized across reopen: {entries:?}"
    );
    assert!(
        entries.iter().all(|(r, _, _, _)| r != "c4"),
        "4-cycle on `c4` must stay neutralized across reopen: {entries:?}"
    );
    let kaimo_cnt = entries.iter().filter(|(r, _, _, _)| r == "kaimo").count();
    assert_eq!(kaimo_cnt, 2, "acyclic chain `kaimo` must remain intact");
}

#[test]
fn e2e_4104_sibling_common_words_and_established_habits_never_suppressed_while_slips_are() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("suppression_siblings.db");
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("问题", "wen ti", -3.1, false);
    lex.insert_pinyin_word("使用", "shi yong", -3.0, false);
    lex.insert_pinyin_word("部署", "bu shu", -3.99, false);
    lex.insert_pinyin_word("步数", "bu shu", -6.02, false);

    let mut s = UserStore::open_sqlite(&db).unwrap();
    for i in 0..30u64 {
        s.record_commit("wenti", "问题", APP_TERM, NOW + i);
        s.record_commit("shiyong", "使用", APP_TERM, NOW + i);
        s.record_commit("bushu", "部署", APP_TERM, NOW + i);
    }
    s.record_negative_feedback("wenti", "问题", "文体");
    s.record_negative_feedback("shiyong", "使用", "试用");
    s.record_negative_feedback("bushu", "部署", "步数");

    // Genuine ASR/typo slips must still be suppressed.
    s.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    s.record_negative_feedback("chenxujun", "陈旭军", "程序君");
    s.record_negative_feedback("chimeime", "BadIme", "ChimeIME");

    let _ = s.consolidate_entities_with_lexicon(Some(&lex), NOW + 100, true);
    assert!(!s.is_suppressed_entity("问题"));
    assert!(!s.is_suppressed_entity("使用"));
    assert!(!s.is_suppressed_entity("部署"));
    assert!(s.is_suppressed_entity("受精体"));
    assert!(s.is_suppressed_entity("陈旭军"));
    assert!(s.is_suppressed_entity("BadIme"));
}

#[test]
fn e2e_4105_boundary_overwhelming_rejections_still_suppress_low_habit_term_and_emit_reranker_pair()
{
    let mut s = UserStore::new();
    s.record_commit("shoujinti", "受精体", APP_NOTES, NOW);
    s.record_negative_feedback("shoujinti", "受精体", "瘦金体");
    s.record_negative_feedback("shoujinti", "受精体", "瘦金体");

    let pairs = s.build_reranker_training_pairs(100);
    assert!(
        pairs.iter().any(|p| p.reading == "shoujinti"
            && p.rejected_surface == "受精体"
            && p.chosen_surface == "瘦金体"),
        "low-habit slip with 2 rejections must still emit a contrastive reranker pair"
    );
    let _ = s.consolidate_entities_at(NOW + 10, true);
    assert!(s.is_suppressed_entity("受精体"));
}

#[test]
fn e2e_4106_cross_layer_silent_v4_and_cycle_cleanup_v2_migration_idempotent_across_5_reopens() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("legacy_v3_idempotent.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..30u64 {
            s.record_commit("bushu", "部署", APP_TERM, NOW + i);
            s.record_commit("wenti", "问题", APP_TERM, NOW + i);
        }
        let mut rr = chime_lexicon::PersonalRerankerWeights {
            version: 1,
            updated_secs: NOW + 50,
            train_pairs: 200,
            ..Default::default()
        };
        rr.reading_surface_bias.insert("bushu\t部署".into(), -0.54);
        rr.reading_surface_bias.insert("bushu\t步数".into(), 0.61);
        rr.reading_surface_bias
            .insert("shoujinti\t受精体".into(), -0.45);
        s.save_personal_reranker(rr, NOW + 50);
    }
    // Inject legacy v3 state: 3-cycle, falsely suppressed habits, and genuine slip.
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "DELETE FROM sync_meta WHERE key IN ('cycle_cleanup_v2', 'consolidation_schema_ver');
             INSERT OR REPLACE INTO negative_feedback VALUES ('bushu', '部署', '步数', 1);
             INSERT OR REPLACE INTO negative_feedback VALUES ('bushu', '步数', '部属', 1);
             INSERT OR REPLACE INTO negative_feedback VALUES ('bushu', '部属', '部署', 1);
             INSERT OR REPLACE INTO negative_feedback VALUES ('shoujinti', '受精体', '瘦金体', 2);
             INSERT OR REPLACE INTO consolidated_entities
               (canonical, entity_kind, reading, confidence, evidence_count, session_count,
                source_mask, last_seen_secs, updated_secs, suppressed)
               VALUES ('部署', 'cjk', 'bushu', 0.0, 1, 1, 4, 1798315050, 1798315050, 1);
             INSERT OR REPLACE INTO consolidated_entities
               (canonical, entity_kind, reading, confidence, evidence_count, session_count,
                source_mask, last_seen_secs, updated_secs, suppressed)
               VALUES ('问题', 'cjk', 'wenti', 0.0, 1, 1, 4, 1798315050, 1798315050, 1);",
        )
        .unwrap();
    }

    for _ in 0..5 {
        let reopened = UserStore::open_sqlite(&db).unwrap();
        assert!(
            reopened
                .negative_feedback_entries()
                .iter()
                .all(|(r, _, _, _)| r != "bushu")
        );
        assert!(!reopened.is_suppressed_entity("部署"));
        assert!(!reopened.is_suppressed_entity("问题"));
        assert!(reopened.is_suppressed_entity("受精体"));
        assert!(
            !reopened
                .personal_reranker()
                .reading_surface_bias
                .contains_key("bushu\t部署")
        );
        // Legitimate positive bias & low-habit negative bias must stay untouched!
        assert!(
            reopened
                .personal_reranker()
                .reading_surface_bias
                .get("bushu\t步数")
                .is_some_and(|&v| v > 0.5)
        );
        assert!(
            reopened
                .personal_reranker()
                .reading_surface_bias
                .get("shoujinti\t受精体")
                .is_some_and(|&v| v < -0.3)
        );
    }
}
