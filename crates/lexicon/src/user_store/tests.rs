use super::*;

#[test]
fn test_should_persist_habits_and_negative_feedback_in_sqlite_wal() {
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let db_path = dir.path().join("user_store.db");

    {
        let mut store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        store.record_commit("wsm", "为什么呢", "com.tencent.xinWeChat", 1_000);
        store.record_negative_feedback("shishi", "事实", "试试");
        store.record_negative_feedback("shishi", "事实", "试试");
    }

    let reloaded = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
    assert_eq!(reloaded.habit_count(), 1);
    assert_eq!(reloaded.lookup_custom_phrases("wsm")[0].0, "为什么呢");

    let preferred_boost = reloaded.score_boost("shishi", "试试", "com.tencent.xinWeChat", 1_050);
    let rejected_boost = reloaded.score_boost("shishi", "事实", "com.tencent.xinWeChat", 1_050);
    assert!(preferred_boost - rejected_boost > 3.0);
}

#[test]
fn test_should_export_and_idempotently_merge_user_sync_snapshot() {
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let mac_db = dir.path().join("mac.db");
    let ios_db = dir.path().join("ios.db");

    let snapshot = {
        let mut mac = UserStore::open_sqlite(&mac_db).unwrap_or_else(|_| std::process::abort());
        mac.record_commit("shoujinti", "瘦金体", "com.tencent.xinWeChat", 2_000);
        mac.record_bigram("宋徽宗", "瘦金体", 2_000);
        mac.record_negative_feedback("yuankai", "圆凯", "颜楷");
        mac.export_sync_snapshot()
    };
    assert_eq!(snapshot.version, 1);
    assert_eq!(snapshot.habits.len(), 1);
    assert_eq!(snapshot.user_bigrams.len(), 1);
    assert_eq!(snapshot.negative_feedback.len(), 1);

    let mut ios = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
    ios.record_commit("lanling", "兰亭行楷", "ios.keyboard", 1_500);

    let report1 = ios
        .import_sync_snapshot(snapshot.clone())
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(report1.habits_merged, 1);
    assert_eq!(report1.bigrams_merged, 1);
    assert_eq!(report1.total_habits, 2);

    // Idempotent re-import must not inflate counts or duplicate rows.
    let report2 = ios
        .import_sync_snapshot(snapshot)
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(report2.total_habits, 2);

    // Second handle simulating live keyboard extension picks up synced habits via
    // reload_from_db.
    let mut live_kbd = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
    live_kbd
        .reload_from_db()
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(live_kbd.habit_count(), 2);
    assert_eq!(live_kbd.lookup_custom_phrases("shoujinti")[0].0, "瘦金体");
}

#[test]
fn test_should_suppress_cleared_habits_and_bigrams_across_sync() {
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let mac_db = dir.path().join("mac_tombstone.db");
    let ios_db = dir.path().join("ios_tombstone.db");

    // 1. Both devices start with old habits/bigrams from t = 1_000.
    let mut mac = UserStore::open_sqlite(&mac_db).unwrap_or_else(|_| std::process::abort());
    mac.record_commit("jiuci", "旧词", "com.apple.Notes", 1_000);
    mac.record_bigram("昨天", "旧词", 1_000);
    let stale_mac_snapshot = mac.export_sync_snapshot();

    let mut ios = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
    ios.record_commit("jiuci", "旧词", "ios.keyboard", 1_000);
    ios.record_bigram("昨天", "旧词", 1_000);
    ios.record_commit("xinci", "新词", "ios.keyboard", 3_000);
    ios.record_bigram("明天", "新词", 3_000);

    // 2. Mac clears all habits at t = 2_000, then learns a post-clear habit at t = 2_500.
    mac.clear_all_at(2_000);
    assert_eq!(mac.cleared_before_epoch(), 2_000);
    assert_eq!(mac.habit_count(), 0);
    mac.record_commit("houxu", "后续词", "com.apple.Notes", 2_500);
    let cleared_mac_snapshot = mac.export_sync_snapshot();
    assert_eq!(cleared_mac_snapshot.cleared_before_epoch, 2_000);

    // 3. Re-importing stale snapshot into Mac must NOT resurrect pre-clear items.
    let stale_res = mac
        .import_sync_snapshot(stale_mac_snapshot.clone())
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(stale_res.habits_merged, 0);
    assert_eq!(stale_res.bigrams_merged, 0);
    assert_eq!(mac.habit_count(), 1);
    assert_eq!(mac.lookup_custom_phrases("jiuci"), []);
    assert_eq!(mac.bigram_boost("昨天", "旧词"), 0.0);

    // 4. iPhone imports Mac's post-clear snapshot: local items < 2_000 are pruned, items >= 2_000
    //    survive, and Mac's new item at 2_500 merges cleanly.
    let ios_res = ios
        .import_sync_snapshot(cleared_mac_snapshot)
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(ios_res.habits_merged, 1);
    assert_eq!(ios.cleared_before_epoch(), 2_000);
    assert_eq!(ios.habit_count(), 2);
    assert_eq!(ios.lookup_custom_phrases("jiuci"), []);
    assert_eq!(ios.lookup_custom_phrases("xinci")[0].0, "新词");
    assert_eq!(ios.lookup_custom_phrases("houxu")[0].0, "后续词");
    assert_eq!(ios.bigram_boost("昨天", "旧词"), 0.0);
    assert!(ios.bigram_boost("明天", "新词") > 0.0);

    // 5. Reopening SQLite preserves `cleared_before_epoch` and pruned rows durably.
    drop(ios);
    let mut reopened_ios =
        UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
    assert_eq!(reopened_ios.cleared_before_epoch(), 2_000);
    assert_eq!(reopened_ios.habit_count(), 2);
    let after_reopen = reopened_ios
        .import_sync_snapshot(stale_mac_snapshot)
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(after_reopen.habits_merged, 0);
    assert_eq!(after_reopen.bigrams_merged, 0);
    assert_eq!(reopened_ios.lookup_custom_phrases("jiuci"), []);
}

#[test]
fn test_should_deserialize_v1_sync_payload_without_cleared_before_epoch() {
    use serde::{
        Deserialize as _,
        de::{
            DeserializeSeed, MapAccess,
            value::{Error as DeError, MapAccessDeserializer},
        },
    };

    struct LegacyV1Map {
        step: u8,
    }

    impl<'de> MapAccess<'de> for LegacyV1Map {
        type Error = DeError;

        fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
        where
            K: DeserializeSeed<'de>,
        {
            let key = match self.step {
                0 => "version",
                1 => "exported_at_secs",
                _ => return Ok(None),
            };
            self.step += 1;
            seed.deserialize(serde::de::value::StrDeserializer::new(key))
                .map(Some)
        }

        fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
        where
            V: DeserializeSeed<'de>,
        {
            match self.step {
                1 => seed.deserialize(serde::de::value::U32Deserializer::new(1)),
                2 => seed.deserialize(serde::de::value::U64Deserializer::new(1_700_000_000)),
                _ => Err(serde::de::Error::custom("unexpected step")),
            }
        }
    }

    let mut snapshot =
        UserSyncSnapshot::deserialize(MapAccessDeserializer::new(LegacyV1Map { step: 0 }))
            .unwrap_or_else(|_| std::process::abort());
    assert_eq!(snapshot.version, 1);
    assert_eq!(snapshot.exported_at_secs, 1_700_000_000);
    assert_eq!(snapshot.cleared_before_epoch, 0);
    assert_eq!(snapshot.habits.len(), 0);

    snapshot.habits.push(UserSyncHabit {
        reading: "chime".to_string(),
        surface: "清鸣".to_string(),
        weight: 2.5,
        last_used_secs: 1_699_999_900,
        commit_count: 3,
    });

    let mut store = UserStore::new();
    let report = store
        .import_sync_snapshot(snapshot)
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(report.habits_merged, 1);
    assert_eq!(store.lookup_custom_phrases("chime")[0].0, "清鸣");

    // `clear_all()` stamps a non-zero current epoch watermark.
    store.clear_all();
    assert!(store.cleared_before_epoch() > 0);
    assert_eq!(store.habit_count(), 0);
}

#[test]
fn rfc119_daily_consolidation_auto_migrates_filters_noise_and_blocks_self_poisoning() {
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let db_path = dir.path().join("legacy_user_store.db");

    // 1. Seed a legacy SQLite DB (without `consolidated_entities`) containing real habits, terminal
    //    noise, an unverified ASR hallucination (`Rapel`), keyboard repairs, and negative feedback.
    {
        let conn = Connection::open(&db_path).unwrap_or_else(|_| std::process::abort());
        conn.execute_batch(
            "CREATE TABLE user_habits (
                 reading TEXT NOT NULL, surface TEXT NOT NULL, weight REAL NOT NULL,
                 last_used_secs INTEGER NOT NULL, commit_count INTEGER NOT NULL DEFAULT 1,
                 PRIMARY KEY (reading, surface)
             );
             CREATE TABLE negative_feedback (
                 reading TEXT NOT NULL, rejected_surface TEXT NOT NULL,
                 preferred_surface TEXT NOT NULL, count INTEGER NOT NULL,
                 PRIMARY KEY (reading, rejected_surface, preferred_surface)
             );
             CREATE TABLE app_affinity (
                 app_bundle_id TEXT NOT NULL, surface TEXT NOT NULL, count INTEGER NOT NULL,
                 PRIMARY KEY (app_bundle_id, surface)
             );
             CREATE TABLE user_bigrams (
                 prev_surface TEXT NOT NULL, next_surface TEXT NOT NULL,
                 count INTEGER NOT NULL DEFAULT 1, last_used_secs INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (prev_surface, next_surface)
             );
             CREATE TABLE typing_samples (
                 id INTEGER PRIMARY KEY AUTOINCREMENT, left_context TEXT NOT NULL,
                 raw_keys TEXT NOT NULL, committed_surface TEXT NOT NULL,
                 app_bundle_id TEXT NOT NULL, created_secs INTEGER NOT NULL
             );
             CREATE TABLE voice_debug_log (
                 id INTEGER PRIMARY KEY AUTOINCREMENT, created_ms INTEGER NOT NULL,
                 app_bundle_id TEXT NOT NULL, stop_reason TEXT NOT NULL, audio_ms INTEGER NOT NULL,
                 pass1_ms INTEGER NOT NULL, pass2_ms INTEGER NOT NULL, pass1_draft TEXT NOT NULL,
                 rag_terms TEXT NOT NULL, prev_commit TEXT NOT NULL, pass2_raw TEXT NOT NULL,
                 final_text TEXT NOT NULL, noop_guarded INTEGER NOT NULL DEFAULT 0,
                 wav_path TEXT NOT NULL DEFAULT ''
             );
             CREATE TABLE input_timeline (
                 id INTEGER PRIMARY KEY AUTOINCREMENT, created_ms INTEGER NOT NULL,
                 modality TEXT NOT NULL, app_bundle_id TEXT NOT NULL, text TEXT NOT NULL,
                 diff_old TEXT NOT NULL DEFAULT '', diff_new TEXT NOT NULL DEFAULT '',
                 voice_log_id INTEGER NOT NULL DEFAULT 0
             );
             CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO user_habits VALUES ('mailflow', 'mailflow', 2.0, 1700000000, 2);
             INSERT INTO user_habits VALUES ('mailflow', 'Mailflow', 4.0, 1700000100, 4);
             INSERT INTO user_habits VALUES ('rapel', 'Rapel', 1.0, 1700000000, 1);
             INSERT INTO user_habits VALUES ('ttys', 'ttys017', 3.0, 1700000000, 3);
             INSERT INTO user_habits VALUES ('hash', 'e2cfe1790', 3.0, 1700000000, 3);
             INSERT INTO user_habits VALUES ('shiyao', '是要', 5.0, 1700000000, 5);
             INSERT INTO negative_feedback VALUES ('shoujinti', '受精体', '瘦金体', 3);
             INSERT INTO app_affinity VALUES ('com.mitchellh.ghostty', 'Mailflow', 3);
             INSERT INTO app_affinity VALUES ('com.google.Chrome', 'Mailflow', 2);
             INSERT INTO input_timeline (created_ms, modality, app_bundle_id, text, diff_old, \
             diff_new)
             VALUES
               (1700000200000, 'keyboard_repair', 'com.apple.Notes', '程序君', '陈旭军', '程序君'),
               (1700000300000, 'keyboard', 'com.mitchellh.ghostty', 'testing PyTorch and AceMusic \
             today', '', ''),
               (1700000400000, 'voice', 'com.mitchellh.ghostty', 'BogusAsrHallucination should \
             never enter', '', '');",
        )
        .unwrap_or_else(|_| std::process::abort());
    }

    // 2. Opening the legacy DB triggers automatic silent migration + consolidation.
    let store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
    let top: Vec<String> = store
        .top_consolidated_entities(50)
        .into_iter()
        .map(|(s, _)| s)
        .collect();

    // Verified canonical entities promoted (with canonical casing `Mailflow` beating
    // `mailflow`).
    for expected in ["Mailflow", "瘦金体", "程序君", "PyTorch", "AceMusic"] {
        assert!(
            top.iter().any(|t| t == expected),
            "expected verified entity `{expected}` in {top:?}"
        );
    }
    // Noise, stopwords, legacy unverified ASR OOV (`Rapel`), and raw `voice` hallucinations
    // blocked.
    for bad in [
        "mailflow",
        "Rapel",
        "ttys017",
        "e2cfe1790",
        "是要",
        "受精体",
        "陈旭军",
        "BogusAsrHallucination",
    ] {
        assert!(
            !top.iter().any(|t| t == bad),
            "unexpected noise/suppressed term `{bad}` in {top:?}"
        );
    }
    // Explicitly corrected-away slips are marked suppressed.
    assert!(store.is_suppressed_entity("受精体"));
    assert!(store.is_suppressed_entity("陈旭军"));
    // Keyboard custom phrase index automatically gets high-confidence CJK personal entities.
    assert!(
        store
            .lookup_custom_phrases("chengxujun")
            .iter()
            .any(|(s, _)| s == "程序君")
    );
}

#[test]
fn rfc121_silent_migration_confusion_crud_and_snapshot_rollback() {
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let db_path = dir.path().join("rfc121_store.db");

    // Seed a legacy DB with a cross-modal voice -> keyboard correction (`哭得 -> CUDA`).
    {
        let legacy = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        legacy.record_timeline_event(
            1_700_000_000_000,
            "voice",
            "com.mitchellh.ghostty",
            "哭得。",
            "",
            "",
            99,
        );
        legacy.record_timeline_event(
            1_700_000_005_000,
            "keyboard",
            "com.mitchellh.ghostty",
            "CUDA",
            "",
            "",
            0,
        );
        // Simulate pre-RFC-121 DB by resetting schema version key.
        if let Some(conn) = &legacy.conn {
            let _ = conn.execute(
                "DELETE FROM sync_meta WHERE key = 'personalization_schema_version'",
                [],
            );
            let _ = conn.execute("DELETE FROM personal_confusion_map", []);
        }
    }

    // Re-opening automatically runs silent migration & populates `personal_confusion_map`.
    let mut store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
    assert!(
        store
            .personal_confusions()
            .iter()
            .any(|e| e.slip_norm == "哭得" && e.canonical == "CUDA"),
        "confusions={:?}",
        store.personal_confusions()
    );

    // Snapshot -> add another mapping -> rollback restores previous state cleanly.
    store.snapshot_personalization_before_promotion(1_700_000_000);
    assert!(store.upsert_personal_confusion(
        "F C",
        "RFC",
        "com.mitchellh.ghostty",
        "manual",
        1_700_000_001,
        2,
    ));
    assert!(
        store
            .active_personal_confusions()
            .iter()
            .any(|e| e.slip_norm == "f c" && e.confirm_count == 2)
    );
    assert!(store.set_personal_confusion_enabled("F C", false));
    assert!(
        !store
            .active_personal_confusions()
            .iter()
            .any(|e| e.slip_norm == "f c")
    );
    assert!(store.rollback_personalization_snapshot());
    assert!(
        !store
            .personal_confusions()
            .iter()
            .any(|e| e.slip_norm == "f c")
    );
    assert!(store.delete_personal_confusion("哭得"));
    assert!(store.personal_confusions().is_empty());
}

#[test]
fn issue100_consolidate_preserves_common_char_oov_personal_names() {
    let mut lex = crate::Lexicon::with_builtin_seed();
    // Make individual characters of `张聚夫` and `王晓峰` ultra-frequent (`>= -5.45`)
    // while the 3-char personal names themselves are OOV in the base lexicon.
    for (surf, py) in [
        ("张", "zhang"),
        ("聚", "ju"),
        ("夫", "fu"),
        ("王", "wang"),
        ("晓", "xiao"),
        ("峰", "feng"),
        ("可", "ke"),
        ("以", "yi"),
    ] {
        lex.insert_pinyin_word(surf, py, -3.5, false);
    }
    // Everyday 2-char word already in core lexicon should still be filtered.
    lex.insert_pinyin_word("可以", "ke yi", -2.5, false);

    let mut store = UserStore::new();
    let now = 1_700_100_000;
    // Repeated commits of common-char OOV personal name `王晓峰` (no repair_hits).
    for i in 0..5 {
        store.record_commit("whxnfg", "王晓峰", "com.tencent.xinWeChat", now + i);
    }
    // Negative-feedback + habit for `张聚夫`.
    for i in 0..4 {
        store.record_commit("vhjufu", "张聚夫", "com.tencent.xinWeChat", now + i);
    }
    store.record_negative_feedback("vhjufu", "长居府", "张聚夫");
    // Everyday prose word should remain filtered out.
    for i in 0..10 {
        store.record_commit("keyi", "可以", "com.apple.Notes", now + i);
    }

    let rep = store.consolidate_entities_with_lexicon(Some(&lex), now + 100, true);
    assert!(rep.ran);
    let names: Vec<&str> = store
        .consolidated_entities()
        .iter()
        .map(|e| e.canonical.as_str())
        .collect();
    assert!(
        names.contains(&"张聚夫"),
        "negative-feedback OOV name must survive consolidation: {names:?}"
    );
    assert!(
        names.contains(&"王晓峰"),
        "repeated-habit OOV name must survive consolidation: {names:?}"
    );
    assert!(
        !names.contains(&"可以"),
        "everyday high-freq prose word must still be filtered: {names:?}"
    );
}

#[test]
fn habit_memory_port_enforces_full_lifecycle_closure() {
    use crate::HabitMemoryPort;

    fn exercise_port<H: HabitMemoryPort>(port: &mut H) {
        port.record_commit("luomo", "落墨", "com.example.Notes", 10_000);
        assert_eq!(port.app_affinity_count("com.example.Notes", "落墨"), 1);
        assert!(
            port.lookup_custom_phrases("luomo")
                .iter()
                .any(|(s, _)| s == "落墨")
        );
        let auth = port.candidate_authority("luomo", "落墨", 10_005);
        assert_eq!(auth.commit_count, 1);
        assert!(auth.is_custom_phrase);
        assert!(port.score_boost("luomo", "落墨", "com.example.Notes", 10_005) > 1.5);

        // Symmetric revert must leave zero habit, custom phrase, or app-affinity ghost state.
        port.revert_commit_for_app("luomo", "落墨", "com.example.Notes");
        assert_eq!(port.app_affinity_count("com.example.Notes", "落墨"), 0);
        assert!(port.lookup_custom_phrases("luomo").is_empty());
        assert_eq!(
            port.candidate_authority("luomo", "落墨", 10_005)
                .commit_count,
            0
        );

        // Counter-example: reverting an unrelated or non-existent entry must be a safe no-op.
        port.record_commit("luomo", "落墨", "com.example.Notes", 10_010);
        port.revert_commit_for_app("luomo", "无关词", "com.example.Notes");
        assert_eq!(port.app_affinity_count("com.example.Notes", "落墨"), 1);
    }

    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let db_path = dir.path().join("port_lifecycle.db");
    {
        let mut store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        exercise_port(&mut store);
        // Clean up the remaining commit and verify persistence across reopen.
        store.revert_commit_for_app("luomo", "落墨", "com.example.Notes");
    }
    let reopened = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
    assert_eq!(reopened.app_affinity_count("com.example.Notes", "落墨"), 0);
    assert!(reopened.lookup_custom_phrases("luomo").is_empty());
    assert_eq!(reopened.habit_count(), 0);
}

#[test]
fn pingpong_negative_feedback_cancels_symmetrically_and_migrates_legacy_db() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("pingpong.db");

    // 1. Live symmetric cancellation on `record_negative_feedback`.
    {
        let mut store = UserStore::open_sqlite(&db_path).unwrap();
        store.record_negative_feedback("tongyi", "同意", "统一");
        store.record_negative_feedback("tongyi", "同意", "统一");
        assert_eq!(
            store
                .candidate_authority("tongyi", "统一", 10_000)
                .neg_pref_count,
            2
        );
        // Choosing `同意` over `统一` cancels 1 count instead of inserting a ping-pong reverse row.
        store.record_negative_feedback("tongyi", "统一", "同意");
        let auth_tongyi = store.candidate_authority("tongyi", "统一", 10_000);
        let auth_agree = store.candidate_authority("tongyi", "同意", 10_000);
        assert_eq!(auth_tongyi.neg_pref_count, 1);
        assert_eq!(auth_tongyi.neg_rej_count, 0);
        assert_eq!(auth_agree.neg_pref_count, 0);
        // Second reverse choice neutralizes both completely.
        store.record_negative_feedback("tongyi", "统一", "同意");
        assert_eq!(
            store
                .candidate_authority("tongyi", "统一", 10_000)
                .neg_pref_count,
            0
        );
    }

    // 2. Automatic silent migration (`pingpong_cleanup_v1`) cleans historical ping-pong rows and
    //    truncated ASCII fragments on reopen.
    let legacy_db = dir.path().join("legacy_pingpong.db");
    {
        let conn = rusqlite::Connection::open(&legacy_db).unwrap();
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
             INSERT INTO negative_feedback VALUES ('shangxian', '上限', '上线', 4);
             INSERT INTO negative_feedback VALUES ('shangxian', '上线', '上限', 3);
             INSERT INTO negative_feedback VALUES ('qingxi', '清洗', '清晰', 2);
             INSERT INTO negative_feedback VALUES ('qingxi', '清晰', '清洗', 2);
             INSERT INTO personal_confusion_map VALUES ('问题', '问题', '文体', '', 7, 0.99, \
             'negative_feedback', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('文体', '文体', '问题', '', 3, 0.99, \
             'negative_feedback', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('fly', 'fly', 'fl', '', 8, 0.99, \
             'user_manual_edit', 100, 1);
             INSERT INTO personal_confusion_map VALUES ('眼开', '眼开', '颜楷', '', 7, 0.99, \
             'negative_feedback', 100, 1);",
        )
        .unwrap();
    }
    let migrated = UserStore::open_sqlite(&legacy_db).unwrap();
    // `shangxian` 4 vs 3 -> net 1 in favor of `上线`, 0 for `上限`.
    assert_eq!(
        migrated
            .candidate_authority("shangxian", "上线", 10_000)
            .neg_pref_count,
        1
    );
    assert_eq!(
        migrated
            .candidate_authority("shangxian", "上限", 10_000)
            .neg_pref_count,
        0
    );
    // `qingxi` 2 vs 2 -> completely neutralized!
    assert_eq!(
        migrated
            .candidate_authority("qingxi", "清晰", 10_000)
            .neg_pref_count,
        0
    );
    assert_eq!(
        migrated
            .candidate_authority("qingxi", "清洗", 10_000)
            .neg_pref_count,
        0
    );
    // Mutual opposite `问题 ⇄ 文体` and truncated `fly -> fl` purged; genuine `眼开 -> 颜楷` kept!
    let slips: Vec<&str> = migrated
        .personal_confusions()
        .iter()
        .map(|c| c.slip_norm.as_str())
        .collect();
    assert!(!slips.contains(&"问题"));
    assert!(!slips.contains(&"文体"));
    assert!(!slips.contains(&"fly"));
    assert!(slips.contains(&"眼开"));
}

#[test]
fn three_cycle_negative_feedback_neutralizes_and_established_habits_never_get_suppressed() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("cycle_hygiene.db");

    // 1. Live 3-cycle neutralization (`部署 -> 步数 -> 部属 -> 部署`), while non-cycle chain stays.
    {
        let mut store = UserStore::open_sqlite(&db_path).unwrap();
        for i in 0..30 {
            store.record_commit("bushu", "部署", "com.mitchellh.ghostty", 10_000 + i);
        }
        for i in 0..5 {
            store.record_commit("bushu", "步数", "com.mitchellh.ghostty", 10_050 + i);
        }
        store.record_negative_feedback("bushu", "部署", "步数");
        // Single contextual rejection against a 30-commit habit must NOT poison reranker pairs
        // or mark `部署` suppressed during consolidation!
        let pairs = store.build_reranker_training_pairs(100);
        assert!(
            !pairs
                .iter()
                .any(|p| p.reading == "bushu" && p.rejected_surface == "部署"),
            "1 contextual pick of `步数` must not emit a hard negative pair against 30-commit \
             `部署`"
        );
        let _ = store.consolidate_entities_at(10_200, true);
        assert!(
            !store.is_suppressed_entity("部署"),
            "established 30-commit habit `部署` must never be marked suppressed"
        );

        // Complete a 3-cycle: `部署 -> 步数`, `步数 -> 部属`, `部属 -> 部署`.
        store.record_negative_feedback("bushu", "步数", "部属");
        store.record_negative_feedback("bushu", "部属", "部署");
        assert!(
            store
                .negative_feedback_entries()
                .iter()
                .all(|(r, _, _, _)| r != "bushu"),
            "3-cycle on `bushu` must neutralize cleanly"
        );

        // Non-cycle chain `凯模 -> 楷模 -> 开模` must remain intact.
        store.record_negative_feedback("kaimo", "楷模", "开模");
        store.record_negative_feedback("kaimo", "凯模", "楷模");
        let kaimo_rows: Vec<_> = store
            .negative_feedback_entries()
            .into_iter()
            .filter(|(r, _, _, _)| r == "kaimo")
            .collect();
        assert_eq!(kaimo_rows.len(), 2);
    }

    // 2. Automatic silent migration (`cycle_cleanup_v2` + consolidation v4) heals a legacy DB
    //    containing a 3-cycle, a falsely suppressed high-frequency habit, and poisoned negative
    //    `reading_surface_bias` in `reranker_active`.
    let legacy_db = dir.path().join("legacy_cycle_poisoned.db");
    {
        let mut store = UserStore::open_sqlite(&legacy_db).unwrap();
        for i in 0..30 {
            store.record_commit("bushu", "部署", "com.mitchellh.ghostty", 20_000 + i);
        }
        let mut poisoned_rr = crate::PersonalRerankerWeights {
            version: 1,
            updated_secs: 20_100,
            train_pairs: 100,
            ..Default::default()
        };
        poisoned_rr
            .reading_surface_bias
            .insert("bushu\t部署".to_string(), -0.54);
        poisoned_rr
            .reading_surface_bias
            .insert("bushu\t步数".to_string(), 0.61);
        store.save_personal_reranker(poisoned_rr, 20_100);
    }
    {
        let conn = rusqlite::Connection::open(&legacy_db).unwrap();
        conn.execute_batch(
            "DELETE FROM sync_meta WHERE key IN ('cycle_cleanup_v2', 'consolidation_schema_ver');
             INSERT OR REPLACE INTO negative_feedback VALUES ('bushu', '部署', '步数', 1);
             INSERT OR REPLACE INTO negative_feedback VALUES ('bushu', '步数', '部属', 1);
             INSERT OR REPLACE INTO negative_feedback VALUES ('bushu', '部属', '部署', 1);
             INSERT OR REPLACE INTO consolidated_entities
               (canonical, entity_kind, reading, confidence, evidence_count, session_count,
                source_mask, last_seen_secs, updated_secs, suppressed)
               VALUES ('部署', 'cjk', 'bushu', 0.0, 1, 1, 4, 20100, 20100, 1);",
        )
        .unwrap();
    }

    let healed = UserStore::open_sqlite(&legacy_db).unwrap();
    assert!(
        healed
            .negative_feedback_entries()
            .iter()
            .all(|(r, _, _, _)| r != "bushu"),
        "migration must clear legacy 3-cycle on `bushu`"
    );
    assert!(
        !healed
            .personal_reranker()
            .reading_surface_bias
            .contains_key("bushu\t部署"),
        "migration must scrub poisoned negative reranker bias on 30-commit `部署`"
    );
    assert!(
        !healed.is_suppressed_entity("部署"),
        "consolidation v4 migration must un-suppress 30-commit `部署`"
    );
}

#[test]
fn test_derived_initialism_index_lifecycle_and_sqlite_reload() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("abbrev.db");
    let now = 1_750_000_000_u64;

    {
        let mut store = UserStore::open_sqlite(&db).unwrap();
        store.record_commit("liyida", "李易达", "com.apple.Notes", now);
        store.record_commit("zhangxiaosan", "张小三", "com.apple.Notes", now + 1);
        store.record_commit("changan", "长安", "com.apple.Notes", now + 2);
        store.record_commit("li'yi'da", "李艺达", "com.apple.Notes", now + 3);

        // Exact phonetic initialism derivation & retroflex head indexing.
        let lyd = store.lookup_custom_abbrevs("lyd");
        assert!(
            lyd.iter().any(|(r, s, _)| r == "liyida" && s == "李易达"),
            "expected `liyida -> 李易达` under `lyd`, got {lyd:?}"
        );
        assert!(
            lyd.iter().any(|(r, s, _)| r == "li'yi'da" && s == "李艺达"),
            "apostrophe-separated reading must also derive `lyd`, got {lyd:?}"
        );
        assert!(
            store
                .lookup_custom_abbrevs("zxs")
                .iter()
                .any(|(_, s, _)| s == "张小三")
        );
        assert!(
            store
                .lookup_custom_abbrevs("zhxs")
                .iter()
                .any(|(_, s, _)| s == "张小三")
        );
        // Character-reading disambiguation: `changan` + `长安` -> `chang'an` -> `cha` (not `cg`).
        assert!(
            store
                .lookup_custom_abbrevs("cha")
                .iter()
                .any(|(_, s, _)| s == "长安")
        );
        assert!(
            !store
                .lookup_custom_abbrevs("cg")
                .iter()
                .any(|(_, s, _)| s == "长安")
        );

        // `candidate_authority` resolves source habit authority via derived initialism.
        let auth = store.candidate_authority("lyd", "李易达", now + 60);
        assert!(auth.is_derived_abbrev);
        assert!(!auth.is_custom_phrase);
        assert_eq!(auth.commit_count, 1);
        assert!(auth.decayed_weight >= 0.95);

        // Symmetric revert purges the derived initialism cleanly.
        store.revert_commit_for_app("li'yi'da", "李艺达", "com.apple.Notes");
        assert!(
            !store
                .lookup_custom_abbrevs("lyd")
                .iter()
                .any(|(_, s, _)| s == "李艺达")
        );
    }

    // Reopening SQLite rebuilds `custom_abbrevs` from persisted `user_habits` with zero schema
    // changes, and `clear_all` wipes it completely.
    let mut reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(
        reopened
            .lookup_custom_abbrevs("lyd")
            .iter()
            .any(|(_, s, _)| s == "李易达")
    );
    reopened.clear_all();
    assert!(reopened.lookup_custom_abbrevs("lyd").is_empty());
    assert!(reopened.lookup_custom_abbrevs("zxs").is_empty());
}
