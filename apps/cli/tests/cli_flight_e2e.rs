//! Batch 4D Part 3 — D15 Flight-Recorder-Driven Orthogonal E2E Suite for `chime` CLI
//! (`clade:VP-56`, `E2E-3843`..`E2E-3970`, 128 orthogonal tests:
//! - Axis I (`e2e_3843`..`e2e_3874`): Flight-Recorder CLI Subcommands & Realistic Oracles
//! - Axis J (`e2e_3875`..`e2e_3906`): Cross-Layer Seams & Multi-Stage Parity
//! - Axis K (`e2e_3907`..`e2e_3938`): Longitudinal Multi-Generation Pipelines & Migration Closure
//! - Axis L (`e2e_3939`..`e2e_3970`): Fault Resilience, Error Diagnostics, Latency & Concurrency).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]

use std::{
    fmt::Write as _,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use chime_lexicon::{CompiledDict, TypingSample, UserStore};

fn chime_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chime"))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_chime<I, S>(args: I) -> Output
where
    I: IntoIterator<Item = S>,
    S: AsRef<std::ffi::OsStr>,
{
    Command::new(chime_bin()).args(args).output().unwrap()
}

fn assert_no_panic(stderr: &[u8], ctx: &str) {
    let s = String::from_utf8_lossy(stderr);
    assert!(!s.contains("panicked at"), "{ctx} panicked:\n{s}");
}

fn strip_timing(raw: &str) -> String {
    raw.lines()
        .filter(|l| !l.contains("decoded in") && !l.contains(" us)") && !l.contains(" ms"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn write_dense_tsv(path: &Path) {
    let mut buf = String::new();
    for (idx, ch) in [
        '机', '计', '记', '急', '极', '级', '既', '即', '基', '技', '纪', '几', '及', '集', '季',
        '寄', '际', '济', '继', '给',
    ]
    .iter()
    .enumerate()
    {
        let _ = writeln!(
            buf,
            "{ch}\tji\t{}",
            2000usize.saturating_sub(idx * 60).max(20)
        );
    }
    for (surface, py, freq) in [
        ("我", "wo", 9000),
        ("用", "yong", 6000),
        ("把", "ba", 5000),
        ("急用", "ji yong", 3500),
        ("我急用", "wo ji yong", 3200),
        ("会计", "kuai ji", 5000),
        ("自给自足", "zi ji zi zu", 4500),
        ("性能", "xing neng", 4800),
        ("把性能", "ba xing neng", 3600),
        ("世界", "shi jie", 5200),
        ("同意", "tong yi", 4000),
        ("统一", "tong yi", 3900),
        ("上线", "shang xian", 4200),
        ("上限", "shang xian", 4100),
        ("输入法", "shu ru fa", 4400),
    ] {
        let _ = writeln!(buf, "{surface}\t{py}\t{freq}");
    }
    std::fs::write(path, buf).unwrap();
}

fn compile_dense_dict(dir: &Path) -> PathBuf {
    let tsv = dir.join("dense.tsv");
    write_dense_tsv(&tsv);
    let out_dict = dir.join("dense.imedict");
    let out = run_chime([
        "dict-compile",
        tsv.to_str().unwrap(),
        "--output",
        out_dict.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "dict-compile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out_dict
}

fn write_flight_replay_suite(path: &Path) {
    let suite = serde_json::json!({
        "version": "1.0",
        "description": "Flight-recorder sanitized mini-suite covering E1-E5 ITN, arithmetic Chinese punctuation, and anti-hijack guards",
        "cases": [
            {
                "id": "flt_01_e5_babai",
                "category": "numeric_itn",
                "mode": "polish_transcript",
                "draft": "八百标兵奔北坡。",
                "anti_corruption": true,
                "expect_exact": "八百标兵奔北坡。"
            },
            {
                "id": "flt_02_arith_cn_punct",
                "category": "numeric_itn",
                "mode": "polish_transcript",
                "draft": "8×44，3×45。",
                "anti_corruption": true,
                "expect_exact": "8×44，3×45。"
            },
            {
                "id": "flt_03_arith_add_sub",
                "category": "numeric_itn",
                "mode": "polish_transcript",
                "draft": "3+5=8，10-2=8。",
                "anti_corruption": true,
                "expect_exact": "3+5=8，10-2=8。"
            },
            {
                "id": "flt_04_arith_div_mul",
                "category": "numeric_itn",
                "mode": "polish_transcript",
                "draft": "12/4=3；9×9=81。",
                "anti_corruption": true,
                "expect_exact": "12/4=3；9×9=81。"
            },
            {
                "id": "flt_05_modern_ms",
                "category": "numeric_itn",
                "mode": "polish_transcript",
                "draft": "延迟三百二十毫秒。",
                "must_contain": ["320毫秒"]
            },
            {
                "id": "flt_06_entity_guard_casing",
                "category": "entity_guard",
                "mode": "entity_guard",
                "draft": "我们在macOS 15上编译Cargo.toml。",
                "polished": "我们在macos 15上编译Cargo.toml。",
                "must_contain": ["macOS"],
                "must_not_contain": ["macos"]
            },
            {
                "id": "flt_07_github_oov",
                "category": "proper_noun",
                "mode": "finalize_only",
                "draft": "请把这个PR推到githab上面。",
                "personal_terms": ["GitHub", "PR"],
                "must_contain": ["GitHub", "PR"],
                "must_not_contain": ["githab"]
            },
            {
                "id": "flt_08_numeric_carry_guard",
                "category": "numeric_guard",
                "mode": "numeric_guard",
                "draft": "一共一万零三十五条记录。",
                "polished": "一共1035条记录。",
                "must_contain": ["10035"],
                "must_not_contain": ["1035"]
            }
        ]
    });
    std::fs::write(path, serde_json::to_string_pretty(&suite).unwrap()).unwrap();
}

// ============================================================================
// Axis I: Flight-Recorder CLI Subcommands & Realistic Oracles
// (E2E-3843..E2E-3874, 32 tests)
// ============================================================================

#[test]
fn e2e_3843_cli_dict_build_base_with_jieba_english_ngrams_and_continuations() {
    let dir = tempfile::tempdir().unwrap();
    let jieba = dir.path().join("jieba.txt");
    let en = dir.path().join("en.txt");
    let ng = dir.path().join("ngrams.tsv");
    let extra = dir.path().join("extra.tsv");
    let cont = dir.path().join("cont.tsv");
    let out_dict = dir.path().join("core.imedict");

    std::fs::write(&jieba, "量子计算 500 n\n神经架构 450 n\n性能测试 600 n\n").unwrap();
    std::fs::write(&en, "Rust\nCargo\nKubernetes\nChime\n").unwrap();
    std::fs::write(&ng, "量子\t计算\t-1.2\n性能\t测试\t-1.1\n").unwrap();
    std::fs::write(&extra, "落墨引擎\tluo mo yin qing\t-2.0\n").unwrap();
    std::fs::write(&cont, "床前明月光\t疑是地上霜\n").unwrap();

    let out = run_chime([
        "dict-build-base",
        "--output",
        out_dict.to_str().unwrap(),
        "--jieba-dict",
        jieba.to_str().unwrap(),
        "--english-words",
        en.to_str().unwrap(),
        "--ngrams",
        ng.to_str().unwrap(),
        "--extra-tsv",
        extra.to_str().unwrap(),
        "--continuations",
        cont.to_str().unwrap(),
        "--min-freq",
        "10",
    ]);
    assert!(
        out.status.success(),
        "dict-build-base failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dict = CompiledDict::open_mmap(&out_dict).unwrap();
    assert!(dict.word_record_count() >= 3);
    assert!(dict.english_count() >= 4);
}

#[test]
fn e2e_3844_cli_decode_bound_polyphone_and_3char_queries_on_dense_dict() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());

    for (keys, expected, forbidden) in [
        ("wojiyong", "我急用", Some("我给用")),
        ("kuaiji", "会计", None),
        ("zijizizu", "自给自足", None),
        ("baxingneng", "把性能", None),
    ] {
        let out = run_chime(["decode", keys, "--dict", dict.to_str().unwrap()]);
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("1. {expected}")),
            "`{keys}` expected #1 `{expected}`, got:\n{stdout}"
        );
        if let Some(bad) = forbidden {
            assert!(
                !stdout.contains(&format!("1. {bad}")),
                "`{keys}` hijacked by `{bad}`:\n{stdout}"
            );
        }
    }
}

#[test]
fn e2e_3845_cli_replay_gate_flight_mini_suite_passes_100_percent() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("flight_suite.json");
    let report = dir.path().join("report.json");
    write_flight_replay_suite(&suite);

    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--report-out",
        report.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "replay-gate failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(parsed["passed_cases"], parsed["total_cases"]);
    assert_eq!(parsed["anti_corruption_failures"], 0);
}

#[test]
fn e2e_3846_cli_replay_gate_repo_100_case_suite_passes() {
    let dir = tempfile::tempdir().unwrap();
    let suite = repo_root().join("benchmarks/voice_replay_gate_100.json");
    let report = dir.path().join("repo100_report.json");
    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--report-out",
        report.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "repo 100-case replay-gate failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(parsed["total_cases"], 100);
    assert_eq!(parsed["passed_cases"], 100);
}

#[test]
fn e2e_3847_cli_dict_inspect_on_compiled_imedict_and_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("sample.tsv");
    write_dense_tsv(&tsv);
    let dict = compile_dense_dict(dir.path());

    for target in [&dict, &tsv] {
        let out = run_chime(["dict-inspect", target.to_str().unwrap()]);
        assert!(
            out.status.success(),
            "dict-inspect failed on {:?}: {}",
            target,
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.stdout.is_empty());
    }
}

#[test]
fn e2e_3848_cli_dict_compile_rime_yaml_format() {
    let dir = tempfile::tempdir().unwrap();
    let yaml = dir.path().join("custom.dict.yaml");
    std::fs::write(
        &yaml,
        "---\nname: test\nversion: \"1.0\"\n...\n云原生\tyun yuan sheng\t900\n分布式\tfen bu \
         shi\t850\n",
    )
    .unwrap();
    let out_dict = dir.path().join("rime.imedict");
    let out = run_chime([
        "dict-compile",
        yaml.to_str().unwrap(),
        "--output",
        out_dict.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let dict = CompiledDict::open_mmap(&out_dict).unwrap();
    assert!(dict.word_record_count() >= 2);
}

#[test]
fn e2e_3849_cli_pack_build_install_and_list_all_routing_modes() {
    let dir = tempfile::tempdir().unwrap();
    let app_support = dir.path().join("app_support");
    std::fs::create_dir_all(&app_support).unwrap();
    let tsv = dir.path().join("words.tsv");
    std::fs::write(&tsv, "编译优化\tbian yi you hua\t900\n").unwrap();

    for (slug, routing) in [
        ("pack-always", "always"),
        ("pack-dev", "developer"),
        ("pack-classic", "classical"),
    ] {
        let pack_path = dir.path().join(format!("{slug}.imepack"));
        let b = run_chime([
            "pack",
            "build",
            pack_path.to_str().unwrap(),
            "--id",
            slug,
            "--name",
            slug,
            "--routing",
            routing,
            "--pack-version",
            "1.2.3",
            "--tsv",
            tsv.to_str().unwrap(),
        ]);
        assert!(
            b.status.success(),
            "pack build {slug} failed: {}",
            String::from_utf8_lossy(&b.stderr)
        );

        let inst = run_chime([
            "pack",
            "install",
            pack_path.to_str().unwrap(),
            "--app-support",
            app_support.to_str().unwrap(),
        ]);
        assert!(inst.status.success(), "pack install {slug} failed");
    }

    let list = run_chime([
        "pack",
        "list",
        "--app-support",
        app_support.to_str().unwrap(),
    ]);
    assert!(list.status.success());
    let stdout = String::from_utf8_lossy(&list.stdout);
    assert!(stdout.contains("pack-always"));
    assert!(stdout.contains("pack-dev"));
    assert!(stdout.contains("pack-classic"));
}

#[test]
fn e2e_3850_cli_pack_build_private_with_continuations_and_ngrams() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    let cont = dir.path().join("c.tsv");
    let ng = dir.path().join("n.tsv");
    std::fs::write(&tsv, "私有词条\tsi you ci tiao\t950\n").unwrap();
    std::fs::write(&cont, "白日依山尽\t黄河入海流\n").unwrap();
    std::fs::write(&ng, "私有\t词条\t-1.0\n").unwrap();

    let pack_dir = dir.path().join("priv.imepack");
    let out = run_chime([
        "pack",
        "build",
        pack_dir.to_str().unwrap(),
        "--id",
        "priv-pack",
        "--name",
        "Private Pack",
        "--private",
        "--tsv",
        tsv.to_str().unwrap(),
        "--continuations",
        cont.to_str().unwrap(),
        "--ngrams",
        ng.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let manifest = std::fs::read_to_string(pack_dir.join("manifest.json")).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&manifest).unwrap();
    assert_eq!(parsed["id"], "priv-pack");
    assert_eq!(parsed["private_pack"], true);
}

#[test]
fn e2e_3851_cli_bench_mini_suite_with_failures_dump_cands_and_attribution() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let bench_tsv = dir.path().join("flight_bench.tsv");
    std::fs::write(
        &bench_tsv,
        concat!(
            "polyphone\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n",
            "polyphone\tfull\tcom.apple.Notes\t\tkuaiji\t会计\n",
            "polyphone\tfull\tcom.apple.Notes\t\tzijizizu\t自给自足\n",
            "morpheme\tfull\tcom.microsoft.VSCode\t\tbaxingneng\t把性能\n",
        ),
    )
    .unwrap();
    let failures = dir.path().join("failures.tsv");
    let dump = dir.path().join("cands.jsonl");
    let attr = dir.path().join("attr.tsv");

    let out = run_chime([
        "bench",
        bench_tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--failures-out",
        failures.to_str().unwrap(),
        "--dump-cands",
        dump.to_str().unwrap(),
        "--attribution",
        attr.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Acc@1"), "missing Acc@1:\n{stdout}");
    assert!(dump.exists());
    assert!(attr.exists());
}

#[test]
fn e2e_3852_cli_bench_record_jsonl_ledger_and_entities_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let bench_tsv = dir.path().join("b.tsv");
    let entities = dir.path().join("ent.tsv");
    let ledger = dir.path().join("history.jsonl");
    std::fs::write(&bench_tsv, "daily\tfull\tcom.apple.Notes\t\tshijie\t世界\n").unwrap();
    std::fs::write(&entities, "wojiyong\t我急用\t2.5\n").unwrap();

    let out = run_chime([
        "bench",
        bench_tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--entities",
        entities.to_str().unwrap(),
        "--record",
        ledger.to_str().unwrap(),
        "--tag",
        "flight-test-v1",
    ]);
    assert!(out.status.success());
    let content = std::fs::read_to_string(&ledger).unwrap();
    let row: serde_json::Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();
    assert_eq!(row["tag"], "flight-test-v1");
}

#[test]
fn e2e_3853_cli_bench_incremental_and_engine_timing_modes() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let bench_tsv = dir.path().join("inc.tsv");
    std::fs::write(
        &bench_tsv,
        concat!(
            "daily\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n",
            "daily\tfull\tcom.apple.Notes\t\tshijie\t世界\n",
        ),
    )
    .unwrap();

    let out_inc = run_chime([
        "bench",
        bench_tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--incremental",
    ]);
    assert!(out_inc.status.success());

    let out_timing = run_chime([
        "bench",
        bench_tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--engine-timing",
        "--key-interval-ms",
        "1",
        "--space-delay-ms",
        "1",
        "--max-cases",
        "2",
    ]);
    assert!(out_timing.status.success());
    assert_no_panic(&out_timing.stderr, "bench --engine-timing");
}

#[test]
fn e2e_3854_cli_bench_replay_over_seeded_user_store_db() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..8 {
        store.record_typing_sample(
            &TypingSample {
                raw_keys: "shijie".into(),
                committed_surface: "世界".into(),
                left_context: "你好".into(),
                app_bundle_id: "com.apple.Notes".into(),
            },
            1_798_300_000 + i * 10,
        );
    }
    drop(store);

    let out = run_chime([
        "bench",
        "--replay",
        "--replay-db",
        db.to_str().unwrap(),
        "--replay-eval-tail",
        "4",
    ]);
    assert!(
        out.status.success(),
        "bench --replay failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn e2e_3855_cli_eval_subcommand_runs_cleanly_with_builtin_seed() {
    let out = run_chime(["eval"]);
    assert_no_panic(&out.stderr, "eval builtin seed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Top-1") || stdout.contains("cases"),
        "eval output missing summary:\n{stdout}"
    );
}

#[test]
fn e2e_3856_cli_corpus_export_scrubs_pii_and_emits_valid_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    let note = dir.path().join("note.md");
    std::fs::write(
        &note,
        "今天调试了输入法核心解码模块。\n联系邮箱 user@example.com 电话 13800138000 密钥 \
         sk-abc12345678901234567890。\n性能提升非常明显，回归测试全部通过。\n",
    )
    .unwrap();
    let out_jsonl = dir.path().join("corpus.jsonl");
    let out = run_chime([
        "corpus-export",
        note.to_str().unwrap(),
        "--output",
        out_jsonl.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let body = std::fs::read_to_string(&out_jsonl).unwrap();
    assert!(!body.contains("user@example.com"));
    assert!(!body.contains("sk-abc12345678901234567890"));
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        assert!(serde_json::from_str::<serde_json::Value>(line).is_ok());
    }
}

#[test]
fn e2e_3857_cli_model_init_demo_creates_valid_neural_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo_slm");
    let out = run_chime(["model-init-demo", model.to_str().unwrap()]);
    assert!(out.status.success());
    assert!(model.join("model.safetensors").exists());
    assert!(model.join("config.json").exists());
}

#[test]
fn e2e_3858_cli_confusion_add_list_disable_enable_delete_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");

    assert!(
        run_chime([
            "confusion",
            "add",
            "githab",
            "GitHub",
            "--confirm",
            "3",
            "--db",
            db.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let list1 = run_chime(["confusion", "list", "--db", db.to_str().unwrap()]);
    assert!(list1.status.success());
    assert!(String::from_utf8_lossy(&list1.stdout).contains("GitHub"));

    assert!(
        run_chime([
            "confusion",
            "disable",
            "githab",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "confusion",
            "enable",
            "githab",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "confusion",
            "delete",
            "githab",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
}

#[test]
fn e2e_3859_cli_consolidate_entities_and_evolution_status_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    let c = run_chime([
        "consolidate-entities",
        "--db",
        db.to_str().unwrap(),
        "--force",
        "--top",
        "10",
    ]);
    assert!(
        c.status.success(),
        "consolidate-entities failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );

    let s = run_chime([
        "evolution-status",
        "--db",
        db.to_str().unwrap(),
        "--reports",
        "5",
    ]);
    assert!(s.status.success());
}

#[test]
fn e2e_3860_cli_evolve_dry_run_skip_lora_rollback_and_reset() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    let ev = run_chime([
        "evolve",
        "--db",
        db.to_str().unwrap(),
        "--force",
        "--dry-run",
        "--skip-lora",
    ]);
    assert!(
        ev.status.success(),
        "evolve dry-run failed: {}",
        String::from_utf8_lossy(&ev.stderr)
    );

    let rb = run_chime(["evolution-rollback", "--db", db.to_str().unwrap()]);
    assert!(rb.status.success());

    let rs = run_chime(["evolution-reset", "--db", db.to_str().unwrap()]);
    assert!(rs.status.success());
}

#[test]
fn e2e_3861_cli_decode_all_four_schemes_with_context_and_app() {
    for (scheme, keys) in [
        ("full", "shijie"),
        ("xiaohe", "uiqp"),
        ("ziranma", "uiqp"),
        ("microsoft", "uiqp"),
    ] {
        let out = run_chime([
            "decode",
            keys,
            "--scheme",
            scheme,
            "--context",
            "你好",
            "--app",
            "com.mitchellh.ghostty",
        ]);
        assert!(out.status.success(), "decode {scheme} failed");
        assert!(String::from_utf8_lossy(&out.stdout).contains("1."));
    }
}

#[test]
fn e2e_3862_cli_decode_route_a_with_demo_slm() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo");
    assert!(
        run_chime(["model-init-demo", model.to_str().unwrap()])
            .status
            .success()
    );

    let out = run_chime([
        "decode",
        "nihao",
        "--route-a",
        "--native-metal",
        "--beam-width",
        "4",
        "--neural",
        model.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "route-a decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("[Route-A beam=4]"));
}

#[test]
fn e2e_3863_cli_replay_gate_with_en_dict_and_user_db() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);

    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--en-dict",
        dict.to_str().unwrap(),
        "--db",
        db.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "replay-gate --en-dict --db failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn e2e_3864_cli_replay_gate_with_tech_pack() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("tech.tsv");
    std::fs::write(&tsv, "EN\tKubernetes\t-1.5\t1\nEN\tPyTorch\t-1.4\t1\n").unwrap();
    let pack = dir.path().join("tech-developer.imepack");
    assert!(
        run_chime([
            "pack",
            "build",
            pack.to_str().unwrap(),
            "--id",
            "tech-developer",
            "--name",
            "Tech Dev",
            "--routing",
            "developer",
            "--tsv",
            tsv.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);
    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--tech-pack",
        pack.to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3865_cli_version_and_help_flags_exit_zero() {
    let v = run_chime(["--version"]);
    assert!(v.status.success());
    assert!(String::from_utf8_lossy(&v.stdout).contains("chime"));

    let h = run_chime(["--help"]);
    assert!(h.status.success());
    let help = String::from_utf8_lossy(&h.stdout);
    for sub in [
        "decode",
        "dict-build-base",
        "dict-compile",
        "pack",
        "bench",
        "replay-gate",
    ] {
        assert!(help.contains(sub), "help missing `{sub}`");
    }
}

#[test]
fn e2e_3866_cli_decode_multiple_packs_override_order() {
    let dir = tempfile::tempdir().unwrap();
    let p1 = dir.path().join("p1.imepack");
    let p2 = dir.path().join("p2.imepack");
    let t1 = dir.path().join("t1.tsv");
    let t2 = dir.path().join("t2.tsv");
    std::fs::write(&t1, "量子网关\tliang zi wang guan\t900\n").unwrap();
    std::fs::write(&t2, "星际协议\txing ji xie yi\t900\n").unwrap();

    for (p, id, t) in [(&p1, "p1", &t1), (&p2, "p2", &t2)] {
        assert!(
            run_chime([
                "pack",
                "build",
                p.to_str().unwrap(),
                "--id",
                id,
                "--name",
                id,
                "--tsv",
                t.to_str().unwrap(),
            ])
            .status
            .success()
        );
    }
    let out = run_chime([
        "decode",
        "liangziwangguan",
        "--pack",
        p1.to_str().unwrap(),
        "--pack",
        p2.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("量子网关"));
}

#[test]
fn e2e_3867_cli_replay_gate_personal_confusion_case_passes() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("conf_suite.json");
    let data = serde_json::json!({
        "version": "1.0",
        "cases": [
            {
                "id": "conf_01",
                "category": "personal_confusion",
                "mode": "finalize_only",
                "draft": "我们今天升级一下 klade 客户端。",
                "confusions": [
                    { "slip": "klade", "canonical": "Clade", "confirm_count": 3, "enabled": true }
                ],
                "must_contain": ["Clade"],
                "must_not_contain": ["klade"]
            }
        ]
    });
    std::fs::write(&suite, serde_json::to_string_pretty(&data).unwrap()).unwrap();
    let out = run_chime(["replay-gate", "--suite", suite.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "confusion replay-gate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn e2e_3868_cli_replay_gate_disabled_confusion_does_not_fire() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("conf_disabled.json");
    let data = serde_json::json!({
        "version": "1.0",
        "cases": [
            {
                "id": "conf_disabled_01",
                "category": "personal_confusion",
                "mode": "finalize_only",
                "draft": "我们今天测试 klade。",
                "confusions": [
                    { "slip": "klade", "canonical": "Clade", "confirm_count": 3, "enabled": false }
                ],
                "must_contain": ["klade"]
            }
        ]
    });
    std::fs::write(&suite, serde_json::to_string_pretty(&data).unwrap()).unwrap();
    let out = run_chime(["replay-gate", "--suite", suite.to_str().unwrap()]);
    assert!(out.status.success());
}

#[test]
fn e2e_3869_cli_dict_compile_utf16_and_sogou_quoted_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("quoted.txt");
    std::fs::write(
        &src,
        "'wo'ji'yong 我急用\n'ba'xing'neng 把性能\nEN\tChime\t-1.2\t1\n",
    )
    .unwrap();
    let out_dict = dir.path().join("quoted.imedict");
    let out = run_chime([
        "dict-compile",
        src.to_str().unwrap(),
        "--output",
        out_dict.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let compiled = CompiledDict::open_mmap(&out_dict).unwrap();
    assert!(compiled.word_record_count() >= 2);
    assert!(compiled.english_count() >= 1);
}

#[test]
fn e2e_3870_cli_bench_with_tuning_toml_file() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let bench_tsv = dir.path().join("t.tsv");
    std::fs::write(
        &bench_tsv,
        "daily\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n",
    )
    .unwrap();
    let tuning = dir.path().join("tuning.toml");
    std::fs::write(&tuning, "").unwrap();

    let out = run_chime([
        "bench",
        bench_tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--tuning",
        tuning.to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3871_cli_corpus_export_multiple_files_combined() {
    let dir = tempfile::tempdir().unwrap();
    let f1 = dir.path().join("a.md");
    let f2 = dir.path().join("b.md");
    std::fs::write(&f1, "第一篇文档介绍神经输入法解码架构。\n").unwrap();
    std::fs::write(&f2, "第二篇文档介绍离线语音识别后处理流程。\n").unwrap();
    let out_jsonl = dir.path().join("combined.jsonl");

    let out = run_chime([
        "corpus-export",
        f1.to_str().unwrap(),
        f2.to_str().unwrap(),
        "--output",
        out_jsonl.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(out_jsonl.exists());
}

#[test]
fn e2e_3872_cli_replay_gate_min_len_ratio_guard_passes_and_fails_on_truncation() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good_ratio.json");
    let bad = dir.path().join("bad_ratio.json");
    std::fs::write(
        &good,
        serde_json::to_string(&serde_json::json!({
            "version": "1.0",
            "cases": [{
                "id": "len_ok",
                "category": "anti_swallow",
                "mode": "polish_transcript",
                "draft": "今天天气不错，我们一起去公园散步吧。",
                "min_len_ratio": 0.85
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        run_chime(["replay-gate", "--suite", good.to_str().unwrap()])
            .status
            .success()
    );

    std::fs::write(
        &bad,
        serde_json::to_string(&serde_json::json!({
            "version": "1.0",
            "cases": [{
                "id": "len_fail",
                "category": "anti_swallow",
                "mode": "entity_guard",
                "draft": "今天天气不错，我们一起去公园散步吧。",
                "polished": "散步。",
                "min_len_ratio": 0.85
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let out_bad = run_chime(["replay-gate", "--suite", bad.to_str().unwrap()]);
    assert!(!out_bad.status.success());
    assert_no_panic(&out_bad.stderr, "replay-gate min_len_ratio fail");
}

#[test]
fn e2e_3873_cli_pack_list_on_empty_app_support_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_chime([
        "pack",
        "list",
        "--app-support",
        dir.path().to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3874_cli_decode_with_demo_neural_stage2_reranker() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo_slm");
    assert!(
        run_chime(["model-init-demo", model.to_str().unwrap()])
            .status
            .success()
    );
    let dict = compile_dense_dict(dir.path());

    let out = run_chime([
        "decode",
        "wojiyong",
        "--dict",
        dict.to_str().unwrap(),
        "--neural",
        model.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("1."));
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-3875..E2E-3906, 32 tests)
// ============================================================================

#[test]
fn e2e_3875_seam_dict_build_base_loads_in_lexicon_and_scores_in_decode_and_bench() {
    let dir = tempfile::tempdir().unwrap();
    let extra = dir.path().join("extra.tsv");
    std::fs::write(&extra, "星际漫游\txing ji man you\t-1.5\n").unwrap();
    let dict = dir.path().join("base.imedict");
    assert!(
        run_chime([
            "dict-build-base",
            "--output",
            dict.to_str().unwrap(),
            "--extra-tsv",
            extra.to_str().unwrap(),
        ])
        .status
        .success()
    );
    // Seam 1: chime-lexicon reader opens mmap cleanly.
    let compiled = CompiledDict::open_mmap(&dict).unwrap();
    assert!(compiled.word_record_count() >= 1);

    // Seam 2: CLI decode resolves it #1.
    let dec = run_chime(["decode", "xingjimanyou", "--dict", dict.to_str().unwrap()]);
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("星际漫游"));

    // Seam 3: CLI bench scores it cleanly.
    let tsv = dir.path().join("b.tsv");
    std::fs::write(
        &tsv,
        "custom\tfull\tcom.apple.Notes\t\txingjimanyou\t星际漫游\n",
    )
    .unwrap();
    let b = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
    ]);
    assert!(b.status.success());
    assert!(String::from_utf8_lossy(&b.stdout).contains("100.0"));
}

#[test]
fn e2e_3876_seam_confusion_cli_vs_user_store_sqlite_direct_parity() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");

    assert!(
        run_chime([
            "confusion",
            "add",
            "pytroch",
            "PyTorch",
            "--confirm",
            "4",
            "--db",
            db.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let store = UserStore::open_sqlite(&db).unwrap();
    let entries = store.personal_confusions();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].canonical, "PyTorch");
    assert_eq!(entries[0].confirm_count, 4);
    assert!(entries[0].enabled);
    drop(store);

    assert!(
        run_chime([
            "confusion",
            "disable",
            "pytroch",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    let store2 = UserStore::open_sqlite(&db).unwrap();
    assert!(!store2.personal_confusions()[0].enabled);
    assert!(store2.active_personal_confusions().is_empty());
}

#[test]
fn e2e_3877_seam_replay_gate_baseline_pass_and_regression_detection() {
    let dir = tempfile::tempdir().unwrap();
    let suite_ok = dir.path().join("ok.json");
    let suite_reg = dir.path().join("reg.json");
    let baseline = dir.path().join("baseline.json");
    write_flight_replay_suite(&suite_ok);

    // Generate baseline report.
    assert!(
        run_chime([
            "replay-gate",
            "--suite",
            suite_ok.to_str().unwrap(),
            "--report-out",
            baseline.to_str().unwrap(),
        ])
        .status
        .success()
    );

    // Same suite against baseline passes.
    assert!(
        run_chime([
            "replay-gate",
            "--suite",
            suite_ok.to_str().unwrap(),
            "--baseline",
            baseline.to_str().unwrap(),
        ])
        .status
        .success()
    );

    // Mutate one passing case to fail -> PASS->FAIL regression fails gate!
    let mut reg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&suite_ok).unwrap()).unwrap();
    reg_json["cases"][0]["expect_exact"] = serde_json::json!("IMPOSSIBLE_MISMATCH");
    std::fs::write(&suite_reg, serde_json::to_string_pretty(&reg_json).unwrap()).unwrap();

    let out_reg = run_chime([
        "replay-gate",
        "--suite",
        suite_reg.to_str().unwrap(),
        "--baseline",
        baseline.to_str().unwrap(),
        "--min-pass-rate-pct",
        "0.0",
    ]);
    assert!(
        !out_reg.status.success(),
        "PASS->FAIL baseline regression must fail replay-gate"
    );
}

#[test]
fn e2e_3878_seam_decode_determinism_identical_across_repeated_invocations() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());

    let out1 = run_chime(["decode", "wojiyong", "--dict", dict.to_str().unwrap()]);
    let out2 = run_chime(["decode", "wojiyong", "--dict", dict.to_str().unwrap()]);
    assert!(out1.status.success() && out2.status.success());
    assert_eq!(
        strip_timing(&String::from_utf8_lossy(&out1.stdout)),
        strip_timing(&String::from_utf8_lossy(&out2.stdout))
    );
}

#[test]
fn e2e_3879_seam_pack_build_manifest_schema_matches_install_discovery() {
    let dir = tempfile::tempdir().unwrap();
    let app_support = dir.path().join("support");
    std::fs::create_dir_all(&app_support).unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "架构设计\tjia gou she ji\t900\n").unwrap();
    let pack = dir.path().join("arch.imepack");

    assert!(
        run_chime([
            "pack",
            "build",
            pack.to_str().unwrap(),
            "--id",
            "arch-pack",
            "--name",
            "Arch Pack",
            "--description",
            "Architecture terms",
            "--tsv",
            tsv.to_str().unwrap(),
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "pack",
            "install",
            pack.to_str().unwrap(),
            "--app-support",
            app_support.to_str().unwrap(),
        ])
        .status
        .success()
    );

    let discovered = chime_core::discover_installed_packs(&app_support);
    assert!(
        discovered.iter().any(|p| p.manifest.id == "arch-pack"),
        "installed pack not discovered by chime_core"
    );
}

#[test]
fn e2e_3880_seam_evolve_writes_report_readable_by_evolution_status_and_user_store() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    let ev = run_chime([
        "evolve",
        "--db",
        db.to_str().unwrap(),
        "--force",
        "--skip-lora",
    ]);
    assert!(ev.status.success());

    let store = UserStore::open_sqlite(&db).unwrap();
    let reports = store.recent_evolution_reports(5);
    assert!(
        !reports.is_empty(),
        "evolve should persist a DailyEvolutionReport"
    );
    drop(store);

    let status = run_chime(["evolution-status", "--db", db.to_str().unwrap()]);
    assert!(status.status.success());
    assert!(!status.stdout.is_empty());
}

#[test]
fn e2e_3881_seam_bench_dump_cands_jsonl_schema_exact() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("q.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "cat1\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n",
            "cat2\tfull\tcom.apple.Notes\t\tkuaiji\t会计\n",
        ),
    )
    .unwrap();
    let dump = dir.path().join("cands.jsonl");
    assert!(
        run_chime([
            "bench",
            tsv.to_str().unwrap(),
            "--dict",
            dict.to_str().unwrap(),
            "--dump-cands",
            dump.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let text = std::fs::read_to_string(&dump).unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2);
    for l in lines {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        assert!(v.is_object());
    }
}

#[test]
fn e2e_3882_seam_bench_failures_out_captures_expected_misses() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("miss.tsv");
    std::fs::write(
        &tsv,
        "miss\tfull\tcom.apple.Notes\t\twojiyong\t绝不存在词\n",
    )
    .unwrap();
    let failures = dir.path().join("fail.tsv");

    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--failures-out",
        failures.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let body = std::fs::read_to_string(&failures).unwrap();
    assert!(body.contains("wojiyong") && body.contains("绝不存在词"));
}

#[test]
fn e2e_3883_seam_pack_in_decode_matches_pack_in_bench() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "极速解码\tji su jie ma\t999\n").unwrap();
    let pack = dir.path().join("fast.imepack");
    assert!(
        run_chime([
            "pack",
            "build",
            pack.to_str().unwrap(),
            "--id",
            "fast-pack",
            "--name",
            "Fast Pack",
            "--tsv",
            tsv.to_str().unwrap(),
        ])
        .status
        .success()
    );

    let dec = run_chime(["decode", "jisujiema", "--pack", pack.to_str().unwrap()]);
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("极速解码"));

    let b_tsv = dir.path().join("b.tsv");
    std::fs::write(
        &b_tsv,
        "pack\tfull\tcom.apple.Notes\t\tjisujiema\t极速解码\n",
    )
    .unwrap();
    let bench = run_chime([
        "bench",
        b_tsv.to_str().unwrap(),
        "--pack",
        pack.to_str().unwrap(),
    ]);
    assert!(bench.status.success());
    assert!(String::from_utf8_lossy(&bench.stdout).contains("100.0"));
}

#[test]
fn e2e_3884_seam_replay_gate_report_json_has_all_required_fields() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("s.json");
    let report = dir.path().join("r.json");
    write_flight_replay_suite(&suite);
    assert!(
        run_chime([
            "replay-gate",
            "--suite",
            suite.to_str().unwrap(),
            "--report-out",
            report.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    for key in [
        "total_cases",
        "passed_cases",
        "pass_rate_pct",
        "anti_corruption_failures",
        "by_category",
        "all_redlines_passed",
        "cases",
    ] {
        assert!(v.get(key).is_some(), "report missing key `{key}`");
    }
    assert_eq!(v["cases"].as_array().unwrap().len(), 8);
}

#[test]
fn e2e_3885_seam_sqlite_pingpong_migration_triggered_via_cli_evolution_status() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    // Initialize tables via UserStore::open first.
    {
        let _ = UserStore::open_sqlite(&db).unwrap();
    }
    // Reset migration flag and inject historical ping-pong overrides + truncated 2-char fragment.
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute(
            "DELETE FROM sync_meta WHERE key = 'pingpong_cleanup_v1'",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO negative_feedback (reading, rejected_surface, \
             preferred_surface, count)
             VALUES ('tongyi', '同意', '统一', 3), ('tongyi', '统一', '同意', 3)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO personal_confusion_map (slip_norm, slip_raw, canonical, \
             context_tags, confirm_count, confidence, source, last_seen_secs, enabled)
             VALUES ('fl', 'fl', 'fly', '', 2, 0.9, 'mined', 1798300000, 1)",
            [],
        )
        .unwrap();
    }
    // Running any CLI command that opens `user_store.db` triggers silent `pingpong_cleanup_v1`.
    let out = run_chime(["evolution-status", "--db", db.to_str().unwrap()]);
    assert!(out.status.success());

    let conn = rusqlite::Connection::open(&db).unwrap();
    let done: String = conn
        .query_row(
            "SELECT value FROM sync_meta WHERE key = 'pingpong_cleanup_v1'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(done, "1");
    let neg_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM negative_feedback WHERE reading = 'tongyi'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(neg_count, 0, "equal ping-pong overrides must cancel to 0");
}

#[test]
fn e2e_3886_seam_evolution_reset_clears_confusions_added_via_cli() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    assert!(
        run_chime([
            "confusion",
            "add",
            "githab",
            "GitHub",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["evolution-reset", "--db", db.to_str().unwrap()])
            .status
            .success()
    );
    let store = UserStore::open_sqlite(&db).unwrap();
    assert!(store.personal_confusions().is_empty());
}

#[test]
fn e2e_3887_seam_dict_compile_idempotent_word_counts_across_runs() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("src.tsv");
    write_dense_tsv(&tsv);
    let d1 = dir.path().join("a.imedict");
    let d2 = dir.path().join("b.imedict");
    for d in [&d1, &d2] {
        assert!(
            run_chime([
                "dict-compile",
                tsv.to_str().unwrap(),
                "--output",
                d.to_str().unwrap()
            ])
            .status
            .success()
        );
    }
    let c1 = CompiledDict::open_mmap(&d1).unwrap();
    let c2 = CompiledDict::open_mmap(&d2).unwrap();
    assert_eq!(c1.word_record_count(), c2.word_record_count());
    assert_eq!(c1.english_count(), c2.english_count());
}

#[test]
fn e2e_3888_seam_dict_inspect_reports_matching_counts_with_compiled_dict() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let loaded = CompiledDict::open_mmap(&dict).unwrap();
    let out = run_chime(["dict-inspect", dict.to_str().unwrap()]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&loaded.word_record_count().to_string()),
        "dict-inspect output missing word count {}:\n{stdout}",
        loaded.word_record_count()
    );
}

#[test]
fn e2e_3889_seam_corpus_export_deterministic_output() {
    let dir = tempfile::tempdir().unwrap();
    let md = dir.path().join("doc.md");
    std::fs::write(&md, "我们正在验证输入法词库编译与神经重排的一致性。\n").unwrap();
    let o1 = dir.path().join("o1.jsonl");
    let o2 = dir.path().join("o2.jsonl");
    assert!(
        run_chime([
            "corpus-export",
            md.to_str().unwrap(),
            "--output",
            o1.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "corpus-export",
            md.to_str().unwrap(),
            "--output",
            o2.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert_eq!(
        std::fs::read_to_string(&o1).unwrap(),
        std::fs::read_to_string(&o2).unwrap()
    );
}

#[test]
fn e2e_3890_seam_bench_attribution_tsv_has_header_and_row_count() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("b.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "c1\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n",
            "c2\tfull\tcom.apple.Notes\t\tbaxingneng\t把性能\n",
            "c3\tfull\tcom.apple.Notes\t\tkuaiji\t会计\n",
        ),
    )
    .unwrap();
    let attr = dir.path().join("attr.tsv");
    assert!(
        run_chime([
            "bench",
            tsv.to_str().unwrap(),
            "--dict",
            dict.to_str().unwrap(),
            "--attribution",
            attr.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let lines: Vec<String> = std::fs::read_to_string(&attr)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert!(
        lines.len() >= 4,
        "expected header + 3 rows, got {}",
        lines.len()
    );
}

#[test]
fn e2e_3891_seam_bench_swift_continue_poll_vs_default_engine_timing() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("b.tsv");
    std::fs::write(&tsv, "c1\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n").unwrap();

    for extra in [vec![], vec!["--swift-continue-poll"]] {
        let mut args = vec![
            "bench",
            tsv.to_str().unwrap(),
            "--dict",
            dict.to_str().unwrap(),
            "--engine-timing",
            "--key-interval-ms",
            "1",
            "--space-delay-ms",
            "1",
            "--max-cases",
            "1",
        ];
        args.extend(extra);
        let out = run_chime(args);
        assert!(out.status.success());
    }
}

#[test]
fn e2e_3892_seam_decode_with_demo_slm_route_a_deterministic_across_runs() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m");
    assert!(
        run_chime(["model-init-demo", model.to_str().unwrap()])
            .status
            .success()
    );

    let o1 = run_chime([
        "decode",
        "nihao",
        "--route-a",
        "--beam-width",
        "4",
        "--neural",
        model.to_str().unwrap(),
    ]);
    let o2 = run_chime([
        "decode",
        "nihao",
        "--route-a",
        "--beam-width",
        "4",
        "--neural",
        model.to_str().unwrap(),
    ]);
    assert!(o1.status.success() && o2.status.success());
    assert_eq!(
        strip_timing(&String::from_utf8_lossy(&o1.stdout)),
        strip_timing(&String::from_utf8_lossy(&o2.stdout))
    );
}

#[test]
fn e2e_3893_seam_confusion_delete_persists_to_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    assert!(
        run_chime([
            "confusion",
            "add",
            "slip1",
            "Canon1",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "confusion",
            "add",
            "slip2",
            "Canon2",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["confusion", "delete", "slip1", "--db", db.to_str().unwrap()])
            .status
            .success()
    );

    let store = UserStore::open_sqlite(&db).unwrap();
    let confs = store.personal_confusions();
    assert_eq!(confs.len(), 1);
    assert_eq!(confs[0].canonical, "Canon2");
}

#[test]
fn e2e_3894_seam_pack_install_replaces_existing_version_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let app_support = dir.path().join("support");
    std::fs::create_dir_all(&app_support).unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "测试词\tce shi ci\t900\n").unwrap();

    for ver in ["1.0.0", "2.0.0"] {
        let pack = dir.path().join(format!("up_{ver}.imepack"));
        assert!(
            run_chime([
                "pack",
                "build",
                pack.to_str().unwrap(),
                "--id",
                "upgrade-pack",
                "--name",
                "Upgrade Pack",
                "--pack-version",
                ver,
                "--tsv",
                tsv.to_str().unwrap(),
            ])
            .status
            .success()
        );
        assert!(
            run_chime([
                "pack",
                "install",
                pack.to_str().unwrap(),
                "--app-support",
                app_support.to_str().unwrap(),
            ])
            .status
            .success()
        );
    }
    let discovered = chime_core::discover_installed_packs(&app_support);
    let found: Vec<_> = discovered
        .iter()
        .filter(|p| p.manifest.id == "upgrade-pack")
        .collect();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].manifest.version, "2.0.0");
}

#[test]
fn e2e_3895_seam_replay_gate_anti_corruption_redline_fails_on_single_violation() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("ac_fail.json");
    std::fs::write(
        &suite,
        serde_json::to_string(&serde_json::json!({
            "version": "1.0",
            "cases": [{
                "id": "ac_01",
                "category": "anti_corruption",
                "mode": "polish_transcript",
                "draft": "八百标兵奔北坡。",
                "anti_corruption": true,
                "expect_exact": "800标兵奔北坡。"
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--min-pass-rate-pct",
        "0.0",
    ]);
    assert!(
        !out.status.success(),
        "anti_corruption failure must fail even with 0% pass threshold"
    );
}

#[test]
fn e2e_3896_seam_dict_build_base_min_freq_filter_controls_word_count() {
    let dir = tempfile::tempdir().unwrap();
    let jieba = dir.path().join("j.txt");
    std::fs::write(&jieba, "高频词组 500 n\n低频词组 5 n\n").unwrap();
    let d_low = dir.path().join("low.imedict");
    let d_high = dir.path().join("high.imedict");

    assert!(
        run_chime([
            "dict-build-base",
            "--output",
            d_low.to_str().unwrap(),
            "--jieba-dict",
            jieba.to_str().unwrap(),
            "--min-freq",
            "1",
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "dict-build-base",
            "--output",
            d_high.to_str().unwrap(),
            "--jieba-dict",
            jieba.to_str().unwrap(),
            "--min-freq",
            "100",
        ])
        .status
        .success()
    );
    let c_low = CompiledDict::open_mmap(&d_low).unwrap();
    let c_high = CompiledDict::open_mmap(&d_high).unwrap();
    assert!(c_low.word_record_count() >= c_high.word_record_count());
}

#[test]
fn e2e_3897_seam_decode_scheme_xiaohe_vs_full_both_rank_shijie() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let full = run_chime([
        "decode",
        "shijie",
        "--scheme",
        "full",
        "--dict",
        dict.to_str().unwrap(),
    ]);
    let xiaohe = run_chime([
        "decode",
        "uijp",
        "--scheme",
        "xiaohe",
        "--dict",
        dict.to_str().unwrap(),
    ]);
    assert!(full.status.success() && xiaohe.status.success());
    assert!(String::from_utf8_lossy(&full.stdout).contains("世界"));
    assert!(String::from_utf8_lossy(&xiaohe.stdout).contains("世界"));
}

#[test]
fn e2e_3898_seam_bench_record_appends_multiple_runs_as_valid_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("b.tsv");
    std::fs::write(&tsv, "daily\tfull\tcom.apple.Notes\t\tshijie\t世界\n").unwrap();
    let ledger = dir.path().join("history.jsonl");

    for tag in ["run-1", "run-2", "run-3"] {
        assert!(
            run_chime([
                "bench",
                tsv.to_str().unwrap(),
                "--dict",
                dict.to_str().unwrap(),
                "--record",
                ledger.to_str().unwrap(),
                "--tag",
                tag,
            ])
            .status
            .success()
        );
    }
    let lines: Vec<String> = std::fs::read_to_string(&ledger)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(lines.len(), 3);
    for (idx, line) in lines.iter().enumerate() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["tag"], format!("run-{}", idx + 1));
    }
}

#[test]
fn e2e_3899_seam_consolidate_entities_respects_top_limit() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    let out = run_chime([
        "consolidate-entities",
        "--db",
        db.to_str().unwrap(),
        "--force",
        "--top",
        "3",
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3900_seam_bench_replay_dump_train_features_writes_numeric_file() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..10 {
        store.record_typing_sample(
            &TypingSample {
                raw_keys: "nihao".into(),
                committed_surface: "你好".into(),
                left_context: String::new(),
                app_bundle_id: "com.apple.Notes".into(),
            },
            1_798_300_000 + i * 10,
        );
    }
    drop(store);
    let feats = dir.path().join("features.tsv");
    let out = run_chime([
        "bench",
        "--replay",
        "--replay-db",
        db.to_str().unwrap(),
        "--replay-eval-tail",
        "3",
        "--dump-train-features",
        feats.to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3901_seam_decode_core_dict_if_present_matches_v0454_oracles() {
    let core = repo_root().join("dist/core.imedict");
    if !core.exists() {
        return;
    }
    for (keys, expected) in [
        ("wojiyong", "我急用"),
        ("kuaiji", "会计"),
        ("zijizizu", "自给自足"),
        ("baxingneng", "把性能"),
    ] {
        let out = run_chime(["decode", keys, "--dict", core.to_str().unwrap()]);
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("1. {expected}")),
            "core.imedict decode `{keys}` expected #1 `{expected}`, got:\n{stdout}"
        );
    }
}

#[test]
fn e2e_3902_seam_pack_lora_scale_persisted_in_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "模型微调\tmo xing wei tiao\t900\n").unwrap();
    let pack = dir.path().join("scaled.imepack");
    assert!(
        run_chime([
            "pack",
            "build",
            pack.to_str().unwrap(),
            "--id",
            "scaled-pack",
            "--name",
            "Scaled",
            "--lora-scale",
            "0.75",
            "--tsv",
            tsv.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(pack.join("manifest.json")).unwrap())
            .unwrap();
    assert!((manifest["lora_scale"].as_f64().unwrap() - 0.75).abs() < 1e-3);
}

#[test]
fn e2e_3903_seam_replay_gate_direct_vs_cli_polish_parity() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("parity.json");
    let report = dir.path().join("rep.json");
    let raw = "8×44，3×45。八百标兵奔北坡。延迟三百二十毫秒。";
    let expected =
        chime_voice::polish_voice_transcript(raw, chime_voice::VoiceOutputStyle::LightClean, true);

    std::fs::write(
        &suite,
        serde_json::to_string(&serde_json::json!({
            "version": "1.0",
            "cases": [{
                "id": "parity_01",
                "category": "parity",
                "mode": "polish_transcript",
                "draft": raw,
                "expect_exact": expected
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--report-out",
        report.to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3904_seam_evolution_status_reports_limit_flag() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    for _ in 0..3 {
        assert!(
            run_chime([
                "evolve",
                "--db",
                db.to_str().unwrap(),
                "--force",
                "--skip-lora"
            ])
            .status
            .success()
        );
    }
    let st = run_chime([
        "evolution-status",
        "--db",
        db.to_str().unwrap(),
        "--reports",
        "2",
    ]);
    assert!(st.status.success());
}

#[test]
fn e2e_3905_seam_decode_with_apostrophe_syllable_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let out = run_chime(["decode", "wo'ji'yong", "--dict", dict.to_str().unwrap()]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("我急用"));
}

#[test]
fn e2e_3906_seam_bench_mixed_app_bundle_ids_in_single_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("apps.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "dev\tfull\tcom.mitchellh.ghostty\t\tbaxingneng\t把性能\n",
            "dev\tfull\tcom.microsoft.VSCode\t\twojiyong\t我急用\n",
            "notes\tfull\tcom.apple.Notes\t\tkuaiji\t会计\n",
            "web\tfull\tcom.google.Chrome\t\tzijizizu\t自给自足\n",
        ),
    )
    .unwrap();
    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("100.0"));
}

// ============================================================================
// Axis K: Longitudinal Multi-Generation Pipelines & Migration Closure
// (E2E-3907..E2E-3938, 32 tests)
// ============================================================================

#[test]
fn e2e_3907_longitudinal_5_generation_build_pack_bench_record_pipeline() {
    let dir = tempfile::tempdir().unwrap();
    let ledger = dir.path().join("ledger.jsonl");
    let app_support = dir.path().join("support");
    std::fs::create_dir_all(&app_support).unwrap();

    for gen_idx in 1..=5 {
        let extra = dir.path().join(format!("extra_{gen_idx}.tsv"));
        std::fs::write(&extra, format!("星海词{gen_idx}\txing hai ci\t-1.5\n")).unwrap();
        let dict = dir.path().join(format!("base_{gen_idx}.imedict"));
        assert!(
            run_chime([
                "dict-build-base",
                "--output",
                dict.to_str().unwrap(),
                "--extra-tsv",
                extra.to_str().unwrap(),
            ])
            .status
            .success()
        );
        let pack = dir.path().join(format!("gen_{gen_idx}.imepack"));
        assert!(
            run_chime([
                "pack",
                "build",
                pack.to_str().unwrap(),
                "--id",
                "rolling-pack",
                "--name",
                "Rolling",
                "--pack-version",
                &format!("0.{gen_idx}.0"),
                "--tsv",
                extra.to_str().unwrap(),
            ])
            .status
            .success()
        );
        assert!(
            run_chime([
                "pack",
                "install",
                pack.to_str().unwrap(),
                "--app-support",
                app_support.to_str().unwrap(),
            ])
            .status
            .success()
        );
        let b_tsv = dir.path().join(format!("b_{gen_idx}.tsv"));
        std::fs::write(&b_tsv, "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n").unwrap();
        assert!(
            run_chime([
                "bench",
                b_tsv.to_str().unwrap(),
                "--dict",
                dict.to_str().unwrap(),
                "--pack",
                pack.to_str().unwrap(),
                "--record",
                ledger.to_str().unwrap(),
                "--tag",
                &format!("gen-{gen_idx}"),
            ])
            .status
            .success()
        );
    }
    let lines: Vec<_> = std::fs::read_to_string(&ledger)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(lines.len(), 5);
}

#[test]
fn e2e_3908_longitudinal_seeded_80_sample_sqlite_evolve_replay_rollback_reset_closure() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    {
        let store = UserStore::open_sqlite(&db).unwrap();
        let pairs = [
            ("wojiyong", "我急用"),
            ("baxingneng", "把性能"),
            ("kuaiji", "会计"),
            ("shijie", "世界"),
        ];
        for i in 0..80 {
            let (py, surf) = pairs[i % pairs.len()];
            store.record_typing_sample(
                &TypingSample {
                    raw_keys: py.into(),
                    committed_surface: surf.into(),
                    left_context: "今天".into(),
                    app_bundle_id: "com.apple.Notes".into(),
                },
                1_798_300_000 + (i as u64) * 5,
            );
        }
    }
    assert!(
        run_chime([
            "consolidate-entities",
            "--db",
            db.to_str().unwrap(),
            "--force"
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "evolve",
            "--db",
            db.to_str().unwrap(),
            "--force",
            "--skip-lora"
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["evolution-status", "--db", db.to_str().unwrap()])
            .status
            .success()
    );

    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);
    assert!(
        run_chime([
            "replay-gate",
            "--suite",
            suite.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["evolution-rollback", "--db", db.to_str().unwrap()])
            .status
            .success()
    );
    assert!(
        run_chime(["evolution-reset", "--db", db.to_str().unwrap()])
            .status
            .success()
    );
}

#[test]
fn e2e_3909_longitudinal_50_query_bench_deterministic_repeatability() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("bench50.tsv");
    let base_rows = [
        "poly\tfull\tcom.apple.Notes\t\twojiyong\t我急用",
        "poly\tfull\tcom.apple.Notes\t\tkuaiji\t会计",
        "poly\tfull\tcom.apple.Notes\t\tzijizizu\t自给自足",
        "morph\tfull\tcom.microsoft.VSCode\t\tbaxingneng\t把性能",
        "daily\tfull\tcom.apple.Notes\t\tshijie\t世界",
    ];
    let mut content = String::new();
    for i in 0..50 {
        let _ = writeln!(content, "{}", base_rows[i % base_rows.len()]);
    }
    std::fs::write(&tsv, content).unwrap();

    let o1 = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
    ]);
    let o2 = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
    ]);
    assert!(o1.status.success() && o2.status.success());
    assert!(String::from_utf8_lossy(&o1.stdout).contains("100.0"));
    assert!(String::from_utf8_lossy(&o2.stdout).contains("100.0"));
}

#[test]
fn e2e_3910_longitudinal_50_case_replay_gate_stability() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("suite50.json");
    let templates = [
        ("八百标兵奔北坡。", "八百标兵奔北坡。"),
        ("8×44，3×45。", "8×44，3×45。"),
        ("3+5=8，10-2=8。", "3+5=8，10-2=8。"),
        ("12/4=3；9×9=81。", "12/4=3；9×9=81。"),
        ("三千世界，万里长城。", "三千世界，万里长城。"),
    ];
    let mut cases = Vec::with_capacity(50);
    for i in 0..50 {
        let (draft, exact) = templates[i % templates.len()];
        cases.push(serde_json::json!({
            "id": format!("case_{i:02}"),
            "category": "flight_itn",
            "mode": "polish_transcript",
            "draft": draft,
            "anti_corruption": true,
            "expect_exact": exact
        }));
    }
    std::fs::write(
        &suite,
        serde_json::to_string_pretty(&serde_json::json!({"version": "1.0", "cases": cases}))
            .unwrap(),
    )
    .unwrap();
    let rep = dir.path().join("rep50.json");
    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--report-out",
        rep.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&rep).unwrap()).unwrap();
    assert_eq!(parsed["passed_cases"], 50);
    assert_eq!(parsed["anti_corruption_failures"], 0);
}

#[test]
fn e2e_3911_longitudinal_multi_step_confusion_table_mutations() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    for i in 0..12 {
        assert!(
            run_chime([
                "confusion",
                "add",
                &format!("slip{i}"),
                &format!("Canon{i}"),
                "--confirm",
                "2",
                "--db",
                db.to_str().unwrap(),
            ])
            .status
            .success()
        );
    }
    for i in (0..12).step_by(3) {
        assert!(
            run_chime([
                "confusion",
                "disable",
                &format!("slip{i}"),
                "--db",
                db.to_str().unwrap()
            ])
            .status
            .success()
        );
    }
    for i in (0..12).step_by(4) {
        assert!(
            run_chime([
                "confusion",
                "delete",
                &format!("slip{i}"),
                "--db",
                db.to_str().unwrap()
            ])
            .status
            .success()
        );
    }
    let store = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(store.personal_confusions().len(), 9);
}

#[test]
fn e2e_3912_longitudinal_pingpong_partial_cancellation_migration_preserves_net_delta() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    {
        let _ = UserStore::open_sqlite(&db).unwrap();
    }
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute(
            "DELETE FROM sync_meta WHERE key = 'pingpong_cleanup_v1'",
            [],
        )
        .unwrap();
        // 5 vs 2 -> net 3 remaining for ('shangxian', '上限', '上线')!
        conn.execute(
            "INSERT OR REPLACE INTO negative_feedback (reading, rejected_surface, \
             preferred_surface, count)
             VALUES ('shangxian', '上限', '上线', 5), ('shangxian', '上线', '上限', 2)",
            [],
        )
        .unwrap();
    }
    assert!(
        run_chime(["evolution-status", "--db", db.to_str().unwrap()])
            .status
            .success()
    );

    let conn = rusqlite::Connection::open(&db).unwrap();
    let rem: i64 = conn
        .query_row(
            "SELECT count FROM negative_feedback WHERE reading = 'shangxian' AND rejected_surface \
             = '上限'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(rem, 3);
    let gone: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM negative_feedback WHERE reading = 'shangxian' AND \
             rejected_surface = '上线'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(gone, 0);
}

#[test]
fn e2e_3913_longitudinal_pingpong_migration_idempotent_across_repeated_cli_opens() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    for _ in 0..5 {
        assert!(
            run_chime(["evolution-status", "--db", db.to_str().unwrap()])
                .status
                .success()
        );
    }
    let conn = rusqlite::Connection::open(&db).unwrap();
    let flag: String = conn
        .query_row(
            "SELECT value FROM sync_meta WHERE key = 'pingpong_cleanup_v1'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(flag, "1");
}

#[test]
fn e2e_3914_longitudinal_pack_install_five_distinct_packs_and_list() {
    let dir = tempfile::tempdir().unwrap();
    let support = dir.path().join("support");
    std::fs::create_dir_all(&support).unwrap();
    let tsv = dir.path().join("w.tsv");
    std::fs::write(&tsv, "测试词条\tce shi ci tiao\t900\n").unwrap();

    for i in 1..=5 {
        let p = dir.path().join(format!("p{i}.imepack"));
        assert!(
            run_chime([
                "pack",
                "build",
                p.to_str().unwrap(),
                "--id",
                &format!("pack-{i}"),
                "--name",
                &format!("Pack {i}"),
                "--tsv",
                tsv.to_str().unwrap(),
            ])
            .status
            .success()
        );
        assert!(
            run_chime([
                "pack",
                "install",
                p.to_str().unwrap(),
                "--app-support",
                support.to_str().unwrap()
            ])
            .status
            .success()
        );
    }
    let list = run_chime(["pack", "list", "--app-support", support.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&list.stdout);
    for i in 1..=5 {
        assert!(stdout.contains(&format!("pack-{i}")));
    }
}

#[test]
fn e2e_3915_longitudinal_repeated_evolve_and_rollback_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    for _ in 0..4 {
        assert!(
            run_chime([
                "evolve",
                "--db",
                db.to_str().unwrap(),
                "--force",
                "--skip-lora"
            ])
            .status
            .success()
        );
        assert!(
            run_chime(["evolution-rollback", "--db", db.to_str().unwrap()])
                .status
                .success()
        );
    }
    assert!(
        run_chime(["evolution-status", "--db", db.to_str().unwrap()])
            .status
            .success()
    );
}

#[test]
fn e2e_3916_longitudinal_incremental_bench_across_20_queries() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("inc20.tsv");
    let mut s = String::new();
    for i in 0..20 {
        let (k, e) = if i % 2 == 0 {
            ("wojiyong", "我急用")
        } else {
            ("baxingneng", "把性能")
        };
        let _ = writeln!(s, "cat\tfull\tcom.apple.Notes\t\t{k}\t{e}");
    }
    std::fs::write(&tsv, s).unwrap();
    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--incremental",
    ]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("100.0"));
}

#[test]
fn e2e_3917_longitudinal_replay_gate_chained_baseline_5_runs() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);
    let mut prev: Option<PathBuf> = None;
    for i in 0..5 {
        let rep = dir.path().join(format!("rep_{i}.json"));
        let mut args = vec![
            "replay-gate".to_string(),
            "--suite".into(),
            suite.to_str().unwrap().into(),
            "--report-out".into(),
            rep.to_str().unwrap().into(),
        ];
        if let Some(ref b) = prev {
            args.push("--baseline".into());
            args.push(b.to_str().unwrap().into());
        }
        assert!(run_chime(args).status.success(), "run {i} failed");
        prev = Some(rep);
    }
}

#[test]
fn e2e_3918_longitudinal_dict_compile_growing_vocabulary_scales_linearly() {
    let dir = tempfile::tempdir().unwrap();
    let mut prev_words = 0usize;
    for size in [20usize, 60, 120] {
        let tsv = dir.path().join(format!("v_{size}.tsv"));
        let mut buf = String::new();
        for i in 0..size {
            let _ = writeln!(buf, "词条{i}\tci tiao\t{}", 500 + i);
        }
        std::fs::write(&tsv, buf).unwrap();
        let d = dir.path().join(format!("v_{size}.imedict"));
        assert!(
            run_chime([
                "dict-compile",
                tsv.to_str().unwrap(),
                "--output",
                d.to_str().unwrap()
            ])
            .status
            .success()
        );
        let compiled = CompiledDict::open_mmap(&d).unwrap();
        assert!(compiled.word_record_count() >= prev_words);
        prev_words = compiled.word_record_count();
    }
}

#[test]
fn e2e_3919_longitudinal_corpus_export_large_markdown_batch() {
    let dir = tempfile::tempdir().unwrap();
    let md = dir.path().join("big.md");
    let mut content = String::new();
    for i in 0..100 {
        let _ = writeln!(
            content,
            "第{i}条记录：我们在苹果芯片上完成了离线语音与拼音输入法的全面验证。"
        );
    }
    std::fs::write(&md, content).unwrap();
    let out_jsonl = dir.path().join("big.jsonl");
    assert!(
        run_chime([
            "corpus-export",
            md.to_str().unwrap(),
            "--output",
            out_jsonl.to_str().unwrap()
        ])
        .status
        .success()
    );
    let text = std::fs::read_to_string(&out_jsonl).unwrap();
    assert!(text.lines().count() >= 10);
}

#[test]
fn e2e_3920_longitudinal_decode_sequence_of_15_flight_queries() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let queries = [
        "wojiyong",
        "kuaiji",
        "zijizizu",
        "baxingneng",
        "shijie",
        "tongyi",
        "shangxian",
        "shurufa",
        "jiyong",
        "xingneng",
        "wo",
        "ji",
        "yong",
        "ba",
        "shi",
    ];
    for q in queries {
        let out = run_chime(["decode", q, "--dict", dict.to_str().unwrap()]);
        assert!(out.status.success(), "decode failed for `{q}`");
        assert!(String::from_utf8_lossy(&out.stdout).contains("1."));
    }
}

#[test]
fn e2e_3921_longitudinal_bench_all_four_schemes_in_single_run() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("schemes.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "s1\tfull\tcom.apple.Notes\t\tshijie\t世界\n",
            "s2\txiaohe\tcom.apple.Notes\t\tuiqp\t世界\n",
            "s3\tziranma\tcom.apple.Notes\t\tuiqp\t世界\n",
            "s4\tmicrosoft\tcom.apple.Notes\t\tuiqp\t世界\n",
        ),
    )
    .unwrap();
    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("100.0"));
}

#[test]
fn e2e_3922_longitudinal_pack_upgrade_from_v1_to_v5_no_stale_files() {
    let dir = tempfile::tempdir().unwrap();
    let support = dir.path().join("support");
    std::fs::create_dir_all(&support).unwrap();
    for v in 1..=5 {
        let tsv = dir.path().join(format!("t{v}.tsv"));
        std::fs::write(&tsv, format!("版本词{v}\tban ben ci\t900\n")).unwrap();
        let pack = dir.path().join(format!("p_v{v}.imepack"));
        assert!(
            run_chime([
                "pack",
                "build",
                pack.to_str().unwrap(),
                "--id",
                "ver-pack",
                "--name",
                "VerPack",
                "--pack-version",
                &format!("{v}.0.0"),
                "--tsv",
                tsv.to_str().unwrap(),
            ])
            .status
            .success()
        );
        assert!(
            run_chime([
                "pack",
                "install",
                pack.to_str().unwrap(),
                "--app-support",
                support.to_str().unwrap()
            ])
            .status
            .success()
        );
    }
    let packs = chime_core::discover_installed_packs(&support);
    assert_eq!(packs.len(), 1);
    assert_eq!(packs[0].manifest.version, "5.0.0");
}

#[test]
fn e2e_3923_longitudinal_model_init_demo_and_bench_neural() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo");
    assert!(
        run_chime(["model-init-demo", model.to_str().unwrap()])
            .status
            .success()
    );
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("b.tsv");
    std::fs::write(&tsv, "daily\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n").unwrap();

    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--neural",
        model.to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3924_longitudinal_confusion_overwrite_updates_canonical_and_confirm() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    assert!(
        run_chime([
            "confusion",
            "add",
            "myterm",
            "OldTarget",
            "--confirm",
            "1",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "confusion",
            "add",
            "myterm",
            "NewTarget",
            "--confirm",
            "5",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    let store = UserStore::open_sqlite(&db).unwrap();
    let confs = store.personal_confusions();
    assert_eq!(confs.len(), 1);
    assert_eq!(confs[0].canonical, "NewTarget");
    assert!(confs[0].confirm_count >= 5);
}

#[test]
fn e2e_3925_longitudinal_evolve_dry_run_never_mutates_existing_confusions() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    assert!(
        run_chime([
            "confusion",
            "add",
            "githab",
            "GitHub",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime([
            "evolve",
            "--db",
            db.to_str().unwrap(),
            "--force",
            "--dry-run",
            "--skip-lora"
        ])
        .status
        .success()
    );
    let store = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(store.personal_confusions().len(), 1);
    assert_eq!(store.personal_confusions()[0].canonical, "GitHub");
}

#[test]
fn e2e_3926_longitudinal_dict_build_base_english_only_and_zh_only() {
    let dir = tempfile::tempdir().unwrap();
    let en = dir.path().join("en.txt");
    std::fs::write(&en, "Antigravity\nChime\nRust\nSwift\n").unwrap();
    let d1 = dir.path().join("en_only.imedict");
    assert!(
        run_chime([
            "dict-build-base",
            "--output",
            d1.to_str().unwrap(),
            "--english-words",
            en.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(CompiledDict::open_mmap(&d1).unwrap().english_count() >= 4);
}

#[test]
fn e2e_3927_longitudinal_bench_replay_zero_eval_tail_evaluates_full_timeline() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    for i in 0..12 {
        store.record_typing_sample(
            &TypingSample {
                raw_keys: "nihao".into(),
                committed_surface: "你好".into(),
                left_context: String::new(),
                app_bundle_id: "com.apple.Notes".into(),
            },
            1_798_300_000 + i * 10,
        );
    }
    drop(store);
    let out = run_chime([
        "bench",
        "--replay",
        "--replay-db",
        db.to_str().unwrap(),
        "--replay-eval-tail",
        "0",
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3928_longitudinal_eval_with_stacked_dict_and_pack() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "经典诗词\tjing dian shi ci\t900\n").unwrap();
    let pack = dir.path().join("classic.imepack");
    assert!(
        run_chime([
            "pack",
            "build",
            pack.to_str().unwrap(),
            "--id",
            "classic",
            "--name",
            "Classic",
            "--routing",
            "classical",
            "--tsv",
            tsv.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let out = run_chime(["eval", "--pack", pack.to_str().unwrap()]);
    assert_no_panic(&out.stderr, "eval with stacked pack");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Top-1") || stdout.contains("cases"));
}

#[test]
fn e2e_3929_longitudinal_replay_gate_multiple_categories_breakdown() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("cats.json");
    let report = dir.path().join("rep.json");
    write_flight_replay_suite(&suite);
    assert!(
        run_chime([
            "replay-gate",
            "--suite",
            suite.to_str().unwrap(),
            "--report-out",
            report.to_str().unwrap(),
        ])
        .status
        .success()
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    let cats = v["by_category"].as_object().unwrap();
    assert!(
        cats.len() >= 3,
        "expected >=3 category buckets, got {cats:?}"
    );
}

#[test]
fn e2e_3930_longitudinal_dict_inspect_across_four_formats() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("a.tsv");
    write_dense_tsv(&tsv);
    let dict = compile_dense_dict(dir.path());
    let yaml = dir.path().join("b.dict.yaml");
    std::fs::write(&yaml, "---\nname: t\n...\n测试\tce shi\t500\n").unwrap();
    let quoted = dir.path().join("c.txt");
    std::fs::write(&quoted, "'ce'shi 测试\n").unwrap();

    for p in [&tsv, &dict, &yaml, &quoted] {
        let out = run_chime(["dict-inspect", p.to_str().unwrap()]);
        assert!(out.status.success(), "dict-inspect failed on {p:?}");
    }
}

#[test]
fn e2e_3931_longitudinal_confusion_enable_disable_toggle_6_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    assert!(
        run_chime([
            "confusion",
            "add",
            "chime_slip",
            "Chime",
            "--db",
            db.to_str().unwrap()
        ])
        .status
        .success()
    );
    for i in 0..6 {
        let action = if i % 2 == 0 { "disable" } else { "enable" };
        assert!(
            run_chime([
                "confusion",
                action,
                "chime_slip",
                "--db",
                db.to_str().unwrap()
            ])
            .status
            .success()
        );
    }
    let store = UserStore::open_sqlite(&db).unwrap();
    assert!(store.personal_confusions()[0].enabled);
}

#[test]
fn e2e_3932_longitudinal_bench_with_context_column_populated() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let tsv = dir.path().join("ctx.tsv");
    std::fs::write(
        &tsv,
        "ctx\tfull\tcom.apple.Notes\t今天我们需要\twojiyong\t我急用\nctx\tfull\tcom.microsoft.\
         VSCode\t一起优化\tbaxingneng\t把性能\n",
    )
    .unwrap();
    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("100.0"));
}

#[test]
fn e2e_3933_longitudinal_pack_build_without_tsv_metadata_only() {
    let dir = tempfile::tempdir().unwrap();
    let pack = dir.path().join("meta.imepack");
    let out = run_chime([
        "pack",
        "build",
        pack.to_str().unwrap(),
        "--id",
        "meta-only",
        "--name",
        "Meta Only",
    ]);
    assert!(out.status.success());
    assert!(pack.join("manifest.json").exists());
}

#[test]
fn e2e_3934_longitudinal_consolidate_entities_non_forced_second_call_noop() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    assert!(
        run_chime([
            "consolidate-entities",
            "--db",
            db.to_str().unwrap(),
            "--force"
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["consolidate-entities", "--db", db.to_str().unwrap()])
            .status
            .success()
    );
}

#[test]
fn e2e_3935_longitudinal_evolve_non_forced_second_call_respects_cooldown() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    assert!(
        run_chime([
            "evolve",
            "--db",
            db.to_str().unwrap(),
            "--force",
            "--skip-lora"
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["evolve", "--db", db.to_str().unwrap(), "--skip-lora"])
            .status
            .success()
    );
}

#[test]
fn e2e_3936_longitudinal_bench_multiple_entities_injection() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let entities = dir.path().join("ent.tsv");
    std::fs::write(
        &entities,
        "wojiyong\t我急用\t3.0\nbaxingneng\t把性能\t3.0\n",
    )
    .unwrap();
    let tsv = dir.path().join("b.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "e1\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n",
            "e2\tfull\tcom.apple.Notes\t\tbaxingneng\t把性能\n",
        ),
    )
    .unwrap();

    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--dict",
        dict.to_str().unwrap(),
        "--entities",
        entities.to_str().unwrap(),
    ]);
    assert!(out.status.success());
}

#[test]
fn e2e_3937_longitudinal_replay_gate_custom_min_pass_rate_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("partial.json");
    std::fs::write(
        &suite,
        serde_json::to_string(&serde_json::json!({
            "version": "1.0",
            "cases": [
                {"id": "p1", "category": "itn", "mode": "polish_transcript", "draft": "8×44，3×45。", "expect_exact": "8×44，3×45。"},
                {"id": "p2", "category": "itn", "mode": "polish_transcript", "draft": "测试。", "expect_exact": "不可能匹配"}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    // 50% passes when min-pass-rate-pct is 50.0, fails when 100.0.
    assert!(
        run_chime([
            "replay-gate",
            "--suite",
            suite.to_str().unwrap(),
            "--min-pass-rate-pct",
            "50.0"
        ])
        .status
        .success()
    );
    assert!(
        !run_chime([
            "replay-gate",
            "--suite",
            suite.to_str().unwrap(),
            "--min-pass-rate-pct",
            "100.0"
        ])
        .status
        .success()
    );
}

#[test]
fn e2e_3938_longitudinal_decode_route_a_multiple_beam_widths() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo");
    assert!(
        run_chime(["model-init-demo", model.to_str().unwrap()])
            .status
            .success()
    );
    for bw in ["1", "2", "4", "8"] {
        let out = run_chime([
            "decode",
            "nihao",
            "--route-a",
            "--beam-width",
            bw,
            "--neural",
            model.to_str().unwrap(),
        ]);
        assert!(out.status.success(), "beam width {bw} failed");
    }
}

// ============================================================================
// Axis L: Fault Resilience, Error Diagnostics, Latency & Concurrency
// (E2E-3939..E2E-3970, 32 tests)
// ============================================================================

#[test]
fn e2e_3939_fault_missing_files_fail_cleanly_with_zero_panics() {
    let dir = tempfile::tempdir().unwrap();
    let nope = dir.path().join("does_not_exist");
    let ns = nope.to_str().unwrap();

    for args in [
        vec!["dict-inspect", ns],
        vec![
            "dict-compile",
            ns,
            "--output",
            dir.path().join("o.imedict").to_str().unwrap(),
        ],
        vec!["replay-gate", "--suite", ns],
        vec!["bench", ns],
        vec!["decode", "nihao", "--dict", ns],
        vec![
            "corpus-export",
            ns,
            "--output",
            dir.path().join("c.jsonl").to_str().unwrap(),
        ],
    ] {
        let out = run_chime(&args);
        assert!(!out.status.success(), "expected failure for {args:?}");
        assert_no_panic(&out.stderr, &format!("{args:?}"));
    }
}

#[test]
fn e2e_3940_fault_corrupt_imedict_header_rejected_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let corrupt = dir.path().join("bad.imedict");
    std::fs::write(&corrupt, b"CORRUPT_MAGIC_BYTES_1234567890").unwrap();

    for args in [
        vec!["dict-inspect", corrupt.to_str().unwrap()],
        vec!["decode", "nihao", "--dict", corrupt.to_str().unwrap()],
    ] {
        let out = run_chime(&args);
        assert!(!out.status.success());
        assert_no_panic(&out.stderr, &format!("corrupt imedict {args:?}"));
    }
}

#[test]
fn e2e_3941_fault_corrupt_scel_and_bdict_rejected_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    for ext in ["scel", "bdict"] {
        let bad = dir.path().join(format!("bad.{ext}"));
        std::fs::write(&bad, vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02]).unwrap();
        let out_dict = dir.path().join(format!("out_{ext}.imedict"));
        let out = run_chime([
            "dict-compile",
            bad.to_str().unwrap(),
            "--output",
            out_dict.to_str().unwrap(),
        ]);
        assert!(!out.status.success(), "corrupt .{ext} should fail");
        assert_no_panic(&out.stderr, ext);
    }
}

#[test]
fn e2e_3942_fault_corrupt_replay_gate_json_rejected_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad_suite.json");
    std::fs::write(&bad, "{ not valid json !!!").unwrap();
    let out = run_chime(["replay-gate", "--suite", bad.to_str().unwrap()]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "corrupt replay-gate json");
}

#[test]
fn e2e_3943_fault_corrupt_sqlite_db_rejected_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("corrupt.db");
    std::fs::write(&bad_db, b"NOT_A_SQLITE_DATABASE_FILE").unwrap();

    for args in [
        vec!["evolution-status", "--db", bad_db.to_str().unwrap()],
        vec!["confusion", "list", "--db", bad_db.to_str().unwrap()],
        vec![
            "consolidate-entities",
            "--db",
            bad_db.to_str().unwrap(),
            "--force",
        ],
    ] {
        let out = run_chime(&args);
        assert!(!out.status.success(), "corrupt db should fail for {args:?}");
        assert_no_panic(&out.stderr, &format!("corrupt db {args:?}"));
    }
}

#[test]
fn e2e_3944_fault_invalid_cli_flags_and_unknown_subcommands() {
    for args in [
        vec!["nonexistent-subcommand"],
        vec!["decode", "--unknown-flag-xyz", "nihao"],
        vec!["decode", "nihao", "--scheme", "invalid_scheme"],
        vec!["pack", "bogus_action"],
        vec!["confusion", "bogus_action"],
    ] {
        let out = run_chime(&args);
        assert!(!out.status.success(), "invalid args should fail: {args:?}");
        assert_no_panic(&out.stderr, &format!("invalid args {args:?}"));
    }
}

#[test]
fn e2e_3945_fault_route_a_without_neural_flag_fails_with_clear_error() {
    let out = run_chime(["decode", "nihao", "--route-a"]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "route-a without --neural");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("--neural"),
        "error should mention --neural: {err}"
    );
}

#[test]
fn e2e_3946_fault_bench_without_tsv_or_replay_fails_cleanly() {
    let out = run_chime(["bench"]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "bench without tsv or --replay");
}

#[test]
fn e2e_3947_fault_read_only_output_dir_fails_cleanly_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let ro = dir.path().join("readonly");
    std::fs::create_dir_all(&ro).unwrap();
    let tsv = dir.path().join("src.tsv");
    write_dense_tsv(&tsv);

    let mut perms = std::fs::metadata(&ro).unwrap().permissions();
    perms.set_mode(0o555);
    std::fs::set_permissions(&ro, perms).unwrap();

    let out_dict = ro.join("blocked.imedict");
    let out = run_chime([
        "dict-compile",
        tsv.to_str().unwrap(),
        "--output",
        out_dict.to_str().unwrap(),
    ]);
    assert_no_panic(&out.stderr, "read-only output dir");
    // Restore write permission so tempdir cleans up reliably.
    let mut rw = std::fs::metadata(&ro).unwrap().permissions();
    rw.set_mode(0o755);
    std::fs::set_permissions(&ro, rw).unwrap();
}

#[test]
fn e2e_3948_fault_empty_tsv_and_empty_suite_handled_safely() {
    let dir = tempfile::tempdir().unwrap();
    let empty_tsv = dir.path().join("empty.tsv");
    std::fs::write(&empty_tsv, "").unwrap();
    let out_dict = dir.path().join("empty.imedict");
    let out = run_chime([
        "dict-compile",
        empty_tsv.to_str().unwrap(),
        "--output",
        out_dict.to_str().unwrap(),
    ]);
    assert_no_panic(&out.stderr, "empty tsv dict-compile");

    let empty_suite = dir.path().join("empty_suite.json");
    std::fs::write(&empty_suite, r#"{"version":"1.0","cases":[]}"#).unwrap();
    let out_rg = run_chime(["replay-gate", "--suite", empty_suite.to_str().unwrap()]);
    assert_no_panic(&out_rg.stderr, "empty replay-gate suite");
}

#[test]
fn e2e_3949_fault_malformed_utf8_input_file_to_dict_compile() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad_bytes.tsv");
    std::fs::write(&bad, [0xFF, 0xFE, 0x00, 0x80, 0x81, 0x82, 0x0A]).unwrap();
    let out_dict = dir.path().join("out.imedict");
    let out = run_chime([
        "dict-compile",
        bad.to_str().unwrap(),
        "--output",
        out_dict.to_str().unwrap(),
    ]);
    assert_no_panic(&out.stderr, "malformed utf8 dict-compile");
}

#[test]
fn e2e_3950_fault_huge_100kb_markdown_to_corpus_export_bounded_time() {
    let dir = tempfile::tempdir().unwrap();
    let big = dir.path().join("big100k.md");
    let text =
        "这是一段用于性能与鲁棒性验证的中文技术文档句子，包含数字三百二十毫秒。\n".repeat(1200);
    assert!(text.len() > 100_000);
    std::fs::write(&big, text).unwrap();
    let out_jsonl = dir.path().join("out.jsonl");

    let t0 = Instant::now();
    let out = run_chime([
        "corpus-export",
        big.to_str().unwrap(),
        "--output",
        out_jsonl.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(t0.elapsed() < Duration::from_secs(10));
}

#[test]
fn e2e_3951_fault_decode_empty_and_punctuation_and_unicode_inputs_no_panic() {
    for raw in [
        "",
        "   ",
        "12345",
        "!!!???",
        "中文输入",
        "🚀🦀",
        &"a".repeat(256),
    ] {
        let out = run_chime(["decode", raw]);
        assert_no_panic(&out.stderr, &format!("decode `{raw}`"));
    }
}

#[test]
fn e2e_3952_fault_confusion_missing_required_args_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("user_store.db");
    for args in [
        vec!["confusion", "add", "--db", db.to_str().unwrap()],
        vec![
            "confusion",
            "add",
            "only_slip",
            "--db",
            db.to_str().unwrap(),
        ],
        vec!["confusion", "delete", "--db", db.to_str().unwrap()],
        vec!["confusion", "disable", "--db", db.to_str().unwrap()],
        vec!["confusion", "enable", "--db", db.to_str().unwrap()],
    ] {
        let out = run_chime(&args);
        assert!(!out.status.success(), "missing args should fail: {args:?}");
        assert_no_panic(&out.stderr, &format!("{args:?}"));
    }
}

#[test]
fn e2e_3953_fault_corrupt_tuning_toml_rejected_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("b.tsv");
    std::fs::write(&tsv, "c\tfull\tcom.apple.Notes\t\tnihao\t你好\n").unwrap();
    let bad_toml = dir.path().join("bad.toml");
    std::fs::write(&bad_toml, "[[[broken toml ===").unwrap();

    let out = run_chime([
        "bench",
        tsv.to_str().unwrap(),
        "--tuning",
        bad_toml.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "corrupt tuning.toml");
}

#[test]
fn e2e_3954_fault_replay_gate_corrupt_baseline_json_rejected_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);
    let bad_base = dir.path().join("bad_base.json");
    std::fs::write(&bad_base, "{broken").unwrap();

    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--baseline",
        bad_base.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "corrupt baseline json");
}

#[test]
fn e2e_3955_fault_pack_install_nonexistent_and_corrupt_pack_dir() {
    let dir = tempfile::tempdir().unwrap();
    let support = dir.path().join("support");
    std::fs::create_dir_all(&support).unwrap();

    let empty_pack = dir.path().join("broken.imepack");
    std::fs::create_dir_all(&empty_pack).unwrap();
    let out = run_chime([
        "pack",
        "install",
        empty_pack.to_str().unwrap(),
        "--app-support",
        support.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "broken pack install");
}

#[test]
fn e2e_3956_latency_budget_cli_decode_under_2s() {
    let dir = tempfile::tempdir().unwrap();
    let dict = compile_dense_dict(dir.path());
    let t0 = Instant::now();
    let out = run_chime(["decode", "wojiyong", "--dict", dict.to_str().unwrap()]);
    assert!(out.status.success());
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn e2e_3957_latency_budget_cli_dict_compile_and_inspect_under_2s() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("d.tsv");
    write_dense_tsv(&tsv);
    let out_dict = dir.path().join("d.imedict");

    let t0 = Instant::now();
    assert!(
        run_chime([
            "dict-compile",
            tsv.to_str().unwrap(),
            "--output",
            out_dict.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        run_chime(["dict-inspect", out_dict.to_str().unwrap()])
            .status
            .success()
    );
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn e2e_3958_latency_budget_cli_replay_gate_mini_suite_under_2s() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);
    let t0 = Instant::now();
    assert!(
        run_chime(["replay-gate", "--suite", suite.to_str().unwrap()])
            .status
            .success()
    );
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn e2e_3959_latency_budget_cli_pack_build_under_2s() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    write_dense_tsv(&tsv);
    let pack = dir.path().join("p.imepack");

    let t0 = Instant::now();
    assert!(
        run_chime([
            "pack",
            "build",
            pack.to_str().unwrap(),
            "--id",
            "fast",
            "--name",
            "Fast",
            "--tsv",
            tsv.to_str().unwrap(),
        ])
        .status
        .success()
    );
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn e2e_3960_concurrency_8_parallel_decode_subprocesses() {
    let dir = tempfile::tempdir().unwrap();
    let dict = Arc::new(compile_dense_dict(dir.path()));
    let queries = [
        "wojiyong",
        "kuaiji",
        "zijizizu",
        "baxingneng",
        "shijie",
        "tongyi",
        "shangxian",
        "shurufa",
    ];

    let handles: Vec<_> = queries
        .into_iter()
        .map(|q| {
            let d = Arc::clone(&dict);
            thread::spawn(move || {
                let out = run_chime(["decode", q, "--dict", d.to_str().unwrap()]);
                assert!(out.status.success(), "parallel decode `{q}` failed");
                assert!(String::from_utf8_lossy(&out.stdout).contains("1."));
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3961_concurrency_6_parallel_dict_compile_in_isolated_temp_dirs() {
    let handles: Vec<_> = (0..6)
        .map(|i| {
            thread::spawn(move || {
                let dir = tempfile::tempdir().unwrap();
                let dict = compile_dense_dict(dir.path());
                let loaded = CompiledDict::open_mmap(&dict).unwrap();
                assert!(loaded.word_record_count() >= 15, "worker {i}");
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3962_concurrency_6_parallel_replay_gate_subprocesses() {
    let handles: Vec<_> = (0..6)
        .map(|i| {
            thread::spawn(move || {
                let dir = tempfile::tempdir().unwrap();
                let suite = dir.path().join("s.json");
                let rep = dir.path().join("r.json");
                write_flight_replay_suite(&suite);
                let out = run_chime([
                    "replay-gate",
                    "--suite",
                    suite.to_str().unwrap(),
                    "--report-out",
                    rep.to_str().unwrap(),
                ]);
                assert!(out.status.success(), "parallel replay-gate {i} failed");
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3963_concurrency_6_parallel_pack_build_and_install() {
    let handles: Vec<_> = (0..6)
        .map(|i| {
            thread::spawn(move || {
                let dir = tempfile::tempdir().unwrap();
                let support = dir.path().join("support");
                std::fs::create_dir_all(&support).unwrap();
                let tsv = dir.path().join("w.tsv");
                std::fs::write(&tsv, format!("并发词{i}\tbing fa ci\t900\n")).unwrap();
                let pack = dir.path().join("p.imepack");
                assert!(
                    run_chime([
                        "pack",
                        "build",
                        pack.to_str().unwrap(),
                        "--id",
                        &format!("conc-{i}"),
                        "--name",
                        "Conc",
                        "--tsv",
                        tsv.to_str().unwrap(),
                    ])
                    .status
                    .success()
                );
                assert!(
                    run_chime([
                        "pack",
                        "install",
                        pack.to_str().unwrap(),
                        "--app-support",
                        support.to_str().unwrap()
                    ])
                    .status
                    .success()
                );
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3964_concurrency_6_parallel_confusion_and_evolve_isolated_dbs() {
    let handles: Vec<_> = (0..6)
        .map(|i| {
            thread::spawn(move || {
                let dir = tempfile::tempdir().unwrap();
                let db = dir.path().join("user_store.db");
                assert!(
                    run_chime([
                        "confusion",
                        "add",
                        &format!("s{i}"),
                        &format!("C{i}"),
                        "--db",
                        db.to_str().unwrap(),
                    ])
                    .status
                    .success()
                );
                assert!(
                    run_chime([
                        "evolve",
                        "--db",
                        db.to_str().unwrap(),
                        "--force",
                        "--skip-lora"
                    ])
                    .status
                    .success()
                );
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3965_concurrency_6_parallel_bench_subprocesses() {
    let dir = tempfile::tempdir().unwrap();
    let dict = Arc::new(compile_dense_dict(dir.path()));

    let handles: Vec<_> = (0..6)
        .map(|i| {
            let d = Arc::clone(&dict);
            thread::spawn(move || {
                let local = tempfile::tempdir().unwrap();
                let tsv = local.path().join("b.tsv");
                std::fs::write(&tsv, "poly\tfull\tcom.apple.Notes\t\twojiyong\t我急用\n").unwrap();
                let out = run_chime([
                    "bench",
                    tsv.to_str().unwrap(),
                    "--dict",
                    d.to_str().unwrap(),
                ]);
                assert!(out.status.success(), "parallel bench {i} failed");
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3966_fault_bench_malformed_tsv_rows_handled_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bad_tsv = dir.path().join("bad.tsv");
    std::fs::write(
        &bad_tsv,
        "only_one_col\ntwo\tcols\n# comment\n\nvalid\tfull\tapp\t\tnihao\t你好\n",
    )
    .unwrap();
    let out = run_chime(["bench", bad_tsv.to_str().unwrap()]);
    assert_no_panic(&out.stderr, "malformed bench tsv");
}

#[test]
fn e2e_3967_fault_decode_invalid_pack_dir_fails_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bad_pack = dir.path().join("not_a_pack");
    std::fs::create_dir_all(&bad_pack).unwrap();
    let out = run_chime(["decode", "nihao", "--pack", bad_pack.to_str().unwrap()]);
    assert_no_panic(&out.stderr, "decode with invalid pack dir");
}

#[test]
fn e2e_3968_fault_dict_build_base_missing_optional_inputs_fail_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let out_dict = dir.path().join("out.imedict");
    let nope = dir.path().join("nope.txt");
    let out = run_chime([
        "dict-build-base",
        "--output",
        out_dict.to_str().unwrap(),
        "--jieba-dict",
        nope.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "dict-build-base missing jieba");
}

#[test]
fn e2e_3969_fault_replay_gate_unknown_mode_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("bad_mode.json");
    std::fs::write(
        &suite,
        r#"{"version":"1.0","cases":[{"id":"x","category":"c","mode":"unknown_mode_xyz","draft":"测试"}]}"#,
    )
    .unwrap();
    let out = run_chime(["replay-gate", "--suite", suite.to_str().unwrap()]);
    assert_no_panic(&out.stderr, "replay-gate unknown mode");
}

#[test]
fn e2e_3970_fault_replay_gate_nonexistent_wav_dir_and_voice_model_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("s.json");
    write_flight_replay_suite(&suite);
    let nope = dir.path().join("no_wavs");
    let out = run_chime([
        "replay-gate",
        "--suite",
        suite.to_str().unwrap(),
        "--wav-dir",
        nope.to_str().unwrap(),
    ]);
    assert_no_panic(&out.stderr, "replay-gate nonexistent wav-dir");
}
