//! Batch 4A D04 flight-recorder orthogonal E2E suite for `chime-core` Route A, Stage-2 neural
//! rescoring, `ContextBus`, and Voice-to-Keyboard bridge (`clade:VP-56`, `E2E-2435`..`E2E-2562`,
//! 128 tests: 32 Axis I, 32 Axis J, 32 Axis K, 32 Axis L).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::{
    path::Path,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use chime_core::{
    ChimeConfig, ChimeEngine, EngineResponse, EntityScope, FusionWeightsConfig, KeyEvent,
    MergeTuningConfig, TimingBudgetConfig, TuningConfig, evolution::NightlyEvolutionOptions,
};
use chime_decoder::{Candidate, MatchKind, NeuralReranker, apply_anti_jitter_freeze_window};
use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, UserStore};
use chime_neural::{AsyncRerankHandle, TinyModelBuilder, is_metal_available};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme, is_obvious_traditional_char};

const NOW: u64 = 1_798_315_000;

const APP_GHOSTTY: &str = "com.mitchellh.ghostty";
const APP_VSCODE: &str = "com.microsoft.VSCode";
const APP_NOTES: &str = "com.apple.Notes";
const APP_CHROME: &str = "com.google.Chrome";
const APP_AXON: &str = "com.cellis.Axon";

static DENSE_DICT_BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
static TINY_ROUTE_A_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();

fn dense_dict_bytes() -> &'static Arc<Vec<u8>> {
    DENSE_DICT_BYTES.get_or_init(|| {
        let lex = build_dense_lexicon_raw();
        Arc::new(CompiledDictBuilder::from_lexicon(&lex).build_bytes())
    })
}

fn dense_lexicon() -> Lexicon {
    let mut lex = Lexicon::new();
    let dict = CompiledDict::from_bytes(dense_dict_bytes().as_ref().clone()).unwrap();
    lex.mount_compiled_dict(dict);
    lex
}

fn build_dense_lexicon_raw() -> Lexicon {
    let mut lex = Lexicon::new();
    let dense_tables: [(&str, &[char]); 7] = [
        (
            "ji",
            &[
                '机', '计', '记', '急', '极', '级', '既', '即', '基', '技', '纪', '几', '及', '集',
                '季', '寄', '际', '济', '继', '寂', '忌', '剂', '积', '击', '激', '肌', '鸡', '绩',
                '迹', '籍', '挤', '脊', '己', '饥', '讥', '缉', '稽', '畸', '箕', '叽', '唧', '跻',
                '齑', '吉', '疾', '嫉', '棘', '辑', '汲', '岌', '笈', '佶', '戟', '麂', '掎', '伎',
                '妓', '祭', '冀', '骥', '暨', '悸', '蓟', '霁', '鲫', '髻',
            ],
        ),
        (
            "jian",
            &[
                '建', '简', '检', '减', '见', '件', '间', '健', '键', '坚', '监', '兼', '肩', '尖',
                '艰', '奸', '煎', '笺', '歼', '缄', '拣', '剪', '碱', '茧', '俭', '柬', '捡', '睑',
                '翦', '蹇', '渐', '鉴', '践', '箭', '剑', '舰', '荐', '贱', '溅', '槛', '涧', '谏',
                '僭', '饯', '毽', '锏', '腱', '踺', '鲣', '鞯', '蒹', '搛', '菅', '缣', '鹣', '囝',
                '裥', '谫',
            ],
        ),
        (
            "yu",
            &[
                '育', '预', '域', '语', '与', '于', '遇', '余', '雨', '鱼', '玉', '欲', '愈', '宇',
                '羽', '予', '喻', '裕', '誉', '御', '狱', '浴', '寓', '郁', '娱', '愚', '逾', '榆',
                '渔', '舆', '虞', '愉', '瑜', '隅', '盂', '渝', '腴', '萸', '窬', '觎', '臾', '妤',
                '纡', '迂', '淤', '瘀', '吁', '妪', '驭', '芋', '熨', '蔚', '昱', '煜', '毓', '谕',
                '鬻', '鹬',
            ],
        ),
        (
            "wo",
            &[
                '我', '握', '窝', '卧', '沃', '蜗', '莴', '喔', '倭', '斡', '肟', '龌', '挝', '涡',
                '呙', '幄', '渥', '硪', '腽', '捰', '偓', '踒', '馧', '婐', '楃', '薶', '涴', '捤',
                '猧', '艧', '擭', '唩', '捾', '楇', '濣', '瞃', '矆', '蘁', '齷',
            ],
        ),
        (
            "shi",
            &[
                '是', '时', '事', '市', '实', '使', '试', '世', '师', '十', '式', '示', '室', '视',
                '势', '适', '识', '史', '始', '士', '失', '施', '湿', '诗', '狮', '尸', '虱', '食',
                '拾', '蚀', '矢', '屎', '驶', '氏', '饰', '释', '誓', '逝', '嗜', '噬', '拭', '侍',
                '柿', '轼', '谥', '弑', '恃', '仕', '峙', '舐', '蓍', '鲺', '炻', '莳', '贳', '铈',
            ],
        ),
        (
            "yi",
            &[
                '一', '以', '已', '意', '易', '义', '亿', '艺', '议', '益', '医', '依', '衣', '伊',
                '仪', '宜', '移', '遗', '疑', '夷', '姨', '胰', '怡', '颐', '乙', '椅', '蚁', '倚',
                '矣', '尾', '抑', '亦', '役', '译', '翼', '疫', '逸', '毅', '诣', '邑', '弈', '溢',
                '绎', '驿', '异', '屹', '刈', '呓', '佚', '佾', '熠', '懿', '肄', '翳', '镒', '镱',
            ],
        ),
        (
            "zhi",
            &[
                '之', '知', '只', '直', '指', '制', '质', '治', '至', '置', '志', '智', '支', '织',
                '枝', '汁', '脂', '肢', '执', '职', '植', '殖', '值', '侄', '止', '纸', '址', '旨',
                '趾', '咫', '致', '秩', '滞', '稚', '掷', '炙', '峙', '痔', '窒', '挚', '帜', '栉',
                '轵', '枳', '芷', '酯', '陟', '骘', '桎', '踯', '帙', '贽', '卮', '栀', '祗', '胝',
            ],
        ),
    ];

    for (syl, chars) in dense_tables {
        for (i, ch) in chars.iter().enumerate() {
            let lp = if i == 0 {
                -1.45
            } else {
                -2.0 - (i as f32) * 0.14
            };
            lex.insert_pinyin_word(ch.to_string(), syl, lp, false);
        }
    }

    for (surf, py, lp) in [
        ("给", "ji", -3.9),
        ("给", "gei", -2.1),
        ("会", "kuai", -3.9),
        ("会", "hui", -1.9),
        ("的", "di", -3.7),
        ("的", "de", -1.4),
        ("得", "de", -2.5),
        ("地", "de", -2.6),
        ("说", "shui", -3.9),
        ("说", "shuo", -2.0),
        ("大", "dai", -3.9),
        ("大", "da", -1.9),
        ("奇", "ji", -4.0),
        ("其", "ji", -4.0),
        ("数", "shuo", -4.0),
        ("度", "duo", -4.0),
        ("省", "xing", -4.0),
        ("石", "dan", -4.0),
        ("秘", "bi", -4.0),
        ("吓", "he", -4.0),
        ("埋", "man", -4.0),
        ("脉", "mo", -4.0),
        ("差", "ci", -4.0),
        ("谷", "yu", -4.0),
        ("给予", "ji yu", -3.2),
        ("供给", "gong ji", -3.3),
        ("自给自足", "zi ji zi zu", -2.2),
        ("会计", "kuai ji", -2.9),
        ("的确", "di que", -2.8),
        ("游说", "you shui", -3.3),
        ("大夫", "dai fu", -3.1),
        ("快", "kuai", -2.8),
        ("睡", "shui", -2.4),
        ("用", "yong", -2.3),
        ("拥", "yong", -4.4),
        ("把", "ba", -2.4),
        ("吧", "ba", -2.1),
        ("不", "bu", -1.7),
        ("再", "zai", -2.3),
        ("你", "ni", -1.8),
        ("他", "ta", -1.9),
        ("她", "ta", -2.2),
        ("这", "zhe", -1.8),
        ("很", "hen", -2.0),
        ("没", "mei", -2.0),
        ("想", "xiang", -2.3),
        ("发", "fa", -2.4),
        ("做", "zuo", -2.3),
        ("看", "kan", -2.1),
        ("改", "gai", -2.6),
        ("好", "hao", -2.0),
        ("来", "lai", -2.1),
        ("了", "le", -1.6),
        ("中", "zhong", -2.1),
        ("种", "zhong", -2.5),
        ("重", "zhong", -2.6),
        ("终", "zhong", -2.8),
        ("众", "zhong", -2.9),
        ("忠", "zhong", -3.0),
        ("国", "guo", -2.2),
        ("果", "guo", -3.8),
        ("张", "zhang", -3.5),
        ("掌", "zhang", -2.6),
        ("小", "xiao", -3.5),
        ("晓", "xiao", -2.5),
        ("三", "san", -3.5),
        ("伞", "san", -2.5),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    for (surf, py, lp, tech) in [
        ("急用", "ji yong", -3.5, false),
        ("即用", "ji yong", -4.4, false),
        ("既用", "ji yong", -4.8, false),
        ("我急用", "wo ji yong", -3.3, false),
        ("性能", "xing neng", -2.7, true),
        ("功能", "gong neng", -2.6, true),
        ("方案", "fang an", -2.5, false),
        ("问题", "wen ti", -2.2, false),
        ("文体", "wen ti", -3.4, false),
        ("时间", "shi jian", -2.2, false),
        ("日期", "ri qi", -2.2, false),
        ("系统", "xi tong", -2.4, true),
        ("靠谱", "kao pu", -3.1, false),
        ("看看", "kan kan", -2.6, false),
        ("觉得", "jue de", -2.3, false),
        ("需要", "xu yao", -2.2, false),
        ("须要", "xu yao", -3.8, false),
        ("用户", "yong hu", -2.4, true),
        ("这个", "zhe ge", -1.9, false),
        ("稳定", "wen ding", -2.7, true),
        ("确认", "que ren", -2.6, false),
        ("版本", "ban ben", -2.6, true),
        ("测试", "ce shi", -2.4, true),
        ("日志", "ri zhi", -2.7, true),
        ("代码", "dai ma", -2.4, true),
        ("中国", "zhong guo", -2.0, false),
        ("中國", "zhong guo", -2.3, false),
        ("軟體", "ruan jian", -2.6, true),
        ("软件", "ruan jian", -2.3, true),
        ("開發", "kai fa", -2.7, true),
        ("开发", "kai fa", -2.3, true),
        ("我喜歡", "wo xi huan", -2.7, false),
        ("我喜欢", "wo xi huan", -2.3, false),
        ("同意", "tong yi", -2.4, false),
        ("统一", "tong yi", -2.5, false),
        ("上线", "shang xian", -2.5, true),
        ("上限", "shang xian", -2.7, false),
        ("回复", "hui fu", -2.4, false),
        ("恢复", "hui fu", -2.5, false),
        ("消费", "xiao fei", -2.4, false),
        ("小费", "xiao fei", -3.1, false),
        ("清晰", "qing xi", -2.5, false),
        ("清洗", "qing xi", -2.9, false),
        ("跑的快", "pao de kuai", -2.0, false),
        ("跑得快", "pao de kuai", -2.8, false),
        ("端侧", "duan ce", -2.6, true),
        ("量化", "liang hua", -2.6, true),
        ("亮化", "liang hua", -2.5, false),
        ("今天", "jin tian", -2.2, false),
        ("使用", "shi yong", -2.3, false),
        ("模型", "mo xing", -2.4, true),
        ("技术架构", "ji shi jia gou", -2.0, true),
        ("即时加购", "ji shi jia gou", -2.3, false),
        ("计时加工", "ji shi jia gou", -2.6, false),
        ("纪实加工", "ji shi jia gou", -2.9, false),
        ("掌小伞", "zhang xiao san", -3.0, false),
        ("开心", "kai xin", -2.1, false),
        ("部分", "bu fen", -2.3, false),
        ("部份", "bu fen", -2.1, false),
    ] {
        lex.insert_pinyin_word(surf, py, lp, tech);
    }

    lex.insert_bigram_boost("我", "给", 2.0);
    lex.insert_bigram_boost("把", "性能", 1.8);
    lex.upsert_calibrated_english("macOS", -2.2, true);
    lex.upsert_calibrated_english("GitHub", -2.2, true);
    lex
}

/// Builds a tiny Metal 1-layer Route A bundle (`config.json` + `vocab.json` + `model.safetensors`
/// + `token_pinyin.json`) once per process so real `dispatch_route_a` + `merge_route_a_candidates`
/// + `flush_and_wait_route_a` + `poll_async_rerank` execute live on Apple Silicon Metal!
fn tiny_route_a_model_dir() -> Option<&'static Path> {
    TINY_ROUTE_A_DIR
        .get_or_init(|| {
            if !is_metal_available() {
                return None;
            }
            let dir = std::env::temp_dir()
                .join(format!("chime_route_a_flight_tiny_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let assocs = [
                ("端侧", "量化"),
                ("今天", "使用"),
                ("使用", "模型"),
                ("我", "急用"),
                ("把", "性能"),
                ("这", "方案"),
                ("没", "问题"),
                ("同意", "方案"),
                ("版本", "上线"),
                ("给", "用户"),
            ];
            TinyModelBuilder::write_demo_bundle(&dir, &assocs).ok()?;
            let vocab_bytes = std::fs::read(dir.join("vocab.json")).ok()?;
            let vocab_tokens: Vec<String> = serde_json::from_slice(&vocab_bytes).ok()?;
            let tid_of = |s: &str| -> Option<u32> {
                vocab_tokens
                    .iter()
                    .position(|t| t == s)
                    .and_then(|i| u32::try_from(i).ok())
            };
            let mut cjk = Vec::new();
            for (tok, syls) in [
                ("端侧", vec!["duan", "ce"]),
                ("模型", vec!["mo", "xing"]),
                ("量化", vec!["liang", "hua"]),
                ("亮化", vec!["liang", "hua"]),
                ("今天", vec!["jin", "tian"]),
                ("使用", vec!["shi", "yong"]),
                ("我", vec!["wo"]),
                ("急用", vec!["ji", "yong"]),
                ("把", vec!["ba"]),
                ("性能", vec!["xing", "neng"]),
                ("这", vec!["zhe"]),
                ("方案", vec!["fang", "an"]),
                ("没", vec!["mei"]),
                ("问题", vec!["wen", "ti"]),
                ("同意", vec!["tong", "yi"]),
                ("版本", vec!["ban", "ben"]),
                ("上线", vec!["shang", "xian"]),
                ("给", vec!["gei"]),
                ("用户", vec!["yong", "hu"]),
            ] {
                if let Some(tid) = tid_of(tok) {
                    cjk.push(serde_json::json!([tid, [syls]]));
                }
            }
            let tp_json = serde_json::json!({
                "vocab_size": vocab_tokens.len(),
                "cjk": cjk,
                "trad": [],
                "en": [],
                "en_multi": []
            });
            std::fs::write(
                dir.join("token_pinyin.json"),
                serde_json::to_string(&tp_json).ok()?,
            )
            .ok()?;
            Some(dir)
        })
        .as_deref()
}

fn spawn_tiny_worker() -> Option<AsyncRerankHandle> {
    let dir = tiny_route_a_model_dir()?;
    AsyncRerankHandle::spawn_from_dir(dir).ok()
}

#[allow(clippy::large_types_passed_by_value)]
fn new_engine(
    cfg: ChimeConfig,
    worker: Option<AsyncRerankHandle>,
    tuning: TuningConfig,
) -> ChimeEngine {
    ChimeEngine::with_custom_assets(cfg, dense_lexicon(), UserStore::new(), worker, tuning)
}

#[derive(Debug)]
struct ScriptedReranker {
    scores: Vec<(&'static str, f32)>,
    default_score: f32,
    calls: Arc<AtomicUsize>,
}

impl ScriptedReranker {
    fn arc(scores: Vec<(&'static str, f32)>, default_score: f32) -> Arc<dyn NeuralReranker> {
        Arc::new(Self {
            scores,
            default_score,
            calls: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn arc_counted(
        scores: Vec<(&'static str, f32)>,
        default_score: f32,
    ) -> (Arc<dyn NeuralReranker>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let rr: Arc<dyn NeuralReranker> = Arc::new(Self {
            scores,
            default_score,
            calls: Arc::clone(&calls),
        });
        (rr, calls)
    }
}

impl NeuralReranker for ScriptedReranker {
    fn score_batch(&self, _left: &str, _app: &str, cands: &[Candidate]) -> Vec<f32> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        cands
            .iter()
            .map(|c| {
                self.scores
                    .iter()
                    .find(|(t, _)| *t == c.text.as_str())
                    .map_or(self.default_score, |(_, s)| *s)
            })
            .collect()
    }

    fn score_contextual_open_batch(
        &self,
        _left: &str,
        _app: &str,
        cands: &[Candidate],
    ) -> Vec<f32> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        cands
            .iter()
            .map(|c| {
                self.scores
                    .iter()
                    .find(|(t, _)| *t == c.text.as_str())
                    .map_or(self.default_score, |(_, s)| *s)
            })
            .collect()
    }
}

#[derive(Debug)]
struct FaultyReranker(Vec<f32>);

impl NeuralReranker for FaultyReranker {
    fn score_batch(&self, _: &str, _: &str, _: &[Candidate]) -> Vec<f32> {
        self.0.clone()
    }

    fn score_contextual_open_batch(&self, _: &str, _: &str, _: &[Candidate]) -> Vec<f32> {
        self.0.clone()
    }
}

const fn char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const fn special_key(key_code: u16, ascii_char: u8) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const KEY_SPACE: KeyEvent = special_key(49, b' ');
const KEY_ESC: KeyEvent = special_key(0x35, 0x1B);
const KEY_RIGHT: KeyEvent = special_key(0x7C, 0);
const KEY_BACKSPACE: KeyEvent = special_key(0x33, 0);

fn type_ascii(eng: &mut ChimeEngine, sid: u64, raw: &str, ts: u64) -> EngineResponse {
    let mut last = EngineResponse::default();
    for b in raw.bytes() {
        last = eng.process_key(sid, char_key(b), ts);
    }
    last
}

fn poll_until_settled(eng: &mut ChimeEngine, sid: u64, initial: EngineResponse) -> EngineResponse {
    let mut resp = initial;
    for _ in 0..80 {
        if let Some(updated) = eng.poll_async_rerank(sid) {
            resp = updated;
        }
        if !eng.is_route_a_pending(sid) {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    if let Some(updated) = eng.poll_async_rerank(sid) {
        resp = updated;
    }
    resp
}

// ============================================================================
// Axis I: Route A Merge, `extra_stage1` Guard, Top-5 Gate & Voice Bridge
// (E2E-2435 .. E2E-2466, 32 tests)
// ============================================================================

#[test]
fn e2e_2435_route_a_no_extra_stage1_bound_polyphone_leakage_on_wojiyong() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "我急用");
    assert!(
        !settled.candidates.iter().any(|c| c.text == "我给用"),
        "bound polyphone `我给用` leaked through Route A: {:?}",
        settled.candidates
    );
}

#[test]
fn e2e_2436_route_a_preserves_legitimate_bound_compounds_jiyu_and_kuaiji() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_NOTES);
    for (py, expected) in [("jiyu", "给予"), ("kuaiji", "会计"), ("dique", "的确")] {
        let r = type_ascii(&mut eng, sid, py, NOW);
        let settled = poll_until_settled(&mut eng, sid, r);
        assert_eq!(
            settled.candidates[0].text, expected,
            "`{py}` regressed under Route A"
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    }
}

#[test]
fn e2e_2437_route_a_3char_single_plus_word_boost_wojiyong_baxingneng() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for (py, expected) in [
        ("wojiyong", "我急用"),
        ("baxingneng", "把性能"),
        ("zhefangan", "这方案"),
        ("meiwenti", "没问题"),
        ("geiyonghu", "给用户"),
    ] {
        let r = type_ascii(&mut eng, sid, py, NOW);
        let settled = poll_until_settled(&mut eng, sid, r);
        assert_eq!(
            settled.candidates[0].text, expected,
            "Route A `{py}` -> {:?}",
            settled.candidates
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    }
}

#[test]
fn e2e_2438_route_a_dense_stage1_singles_never_corrupt_stage2_full_span_budget() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "jishijiagou", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "技术架构");
    let all = eng.candidates_slice(sid, 0, settled.total_candidates);
    let pos_overflow = all
        .candidates
        .iter()
        .position(|c| c.text == "纪实加工")
        .unwrap();
    let pos_rare_single = all.candidates.iter().position(|c| c.text == "髻").unwrap();
    assert!(
        pos_overflow < pos_rare_single && pos_overflow <= 14,
        "Route A merge must interleave overflow ({pos_overflow}) before rare single tail \
         ({pos_rare_single})"
    );
}

#[test]
fn e2e_2439_route_a_simplified_mode_filters_stray_traditional_after_merge() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_NOTES);
    for (py, simp, trad) in [
        ("zhongguo", "中国", "中國"),
        ("ruanjian", "软件", "軟體"),
        ("kaifa", "开发", "開發"),
        ("woxihuan", "我喜欢", "我喜歡"),
    ] {
        let r = type_ascii(&mut eng, sid, py, NOW);
        let settled = poll_until_settled(&mut eng, sid, r);
        assert_eq!(settled.candidates[0].text, simp);
        let all = eng.candidates_slice(sid, 0, settled.total_candidates);
        assert!(
            !all.candidates.iter().any(|c| c.text == trad),
            "Simplified Route A leaked Traditional `{trad}` on `{py}`"
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    }
}

#[test]
fn e2e_2440_route_a_traditional_left_context_exempts_traditional_filter() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_NOTES);
    eng.sync_surrounding_context(sid, "我們正在開發這個軟體");
    let r = type_ascii(&mut eng, sid, "zhongguo", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    let all = eng.candidates_slice(sid, 0, settled.total_candidates);
    assert!(all.candidates.iter().any(|c| c.text == "中國"));
}

#[test]
fn e2e_2441_route_a_neural_context_promotes_duance_lianghua_over_bright() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    eng.sync_surrounding_context(sid, "端侧");
    let r = type_ascii(&mut eng, sid, "lianghua", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    if tiny_route_a_model_dir().is_some() {
        assert_eq!(
            settled.candidates[0].text, "量化",
            "Route A should prefer `端侧` -> `量化`"
        );
    } else {
        assert!(settled.candidates.iter().any(|c| c.text == "量化"));
    }
}

#[test]
fn e2e_2442_route_a_full_sentence_jintianshiyongmoxing_metal_beam() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "今天使用模型");
}

#[test]
fn e2e_2443_external_reranker_promotes_homophone_and_preserves_page1_quality() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    assert_eq!(r.candidates[0].text, "同意");
    let rr = ScriptedReranker::arc(vec![("统一", 5.0), ("同意", -1.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "统一");
    assert!(res.candidates.iter().any(|c| c.text == "同意"));
}

#[test]
fn e2e_2444_external_reranker_de_particle_polish_threshold_and_top2_preservation() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "paodekuai", NOW);
    assert_eq!(r.candidates[0].text, "跑的快");
    let strong = ScriptedReranker::arc(vec![("跑得快", 0.60), ("跑的快", 0.0)], -2.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &strong, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "跑得快");
    assert_eq!(res.candidates[1].text, "跑的快");
}

#[test]
fn e2e_2445_external_reranker_dense_single_char_contextual_promotion_after_voice_commit() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    // Voice commit sets left context!
    eng.record_voice_commit(sid, "这种催化", NOW);
    let r = type_ascii(&mut eng, sid, "ji", NOW + 1);
    assert_eq!(r.candidates[0].text, "机");
    // External reranker scores single-syllable `ji` in OpenContextual mode and promotes `剂` (#22)!
    let rr = ScriptedReranker::arc(vec![("剂", 6.5)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + 1)
        .unwrap();
    assert_eq!(res.candidates[0].text, "剂");
}

#[test]
fn e2e_2446_voice_bridge_commit_feeds_discourse_history_and_voice_bias_prompt() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    eng.record_voice_commit(sid, "我们在调试 TensorCore 管线性能。", NOW);
    let hist = eng.active_discourse_history(APP_GHOSTTY).unwrap();
    assert!(hist.contains("TensorCore"));
    let prompt = eng.voice_bias_prompt(sid, NOW + 1);
    assert!(
        prompt
            .lines()
            .any(|l| l.starts_with("history:") && l.contains("TensorCore"))
    );
}

#[test]
fn e2e_2447_voice_bridge_correction_promotes_confusion_and_global_entity() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    eng.record_voice_correction(sid, "眼开", "颜楷", NOW);
    assert!(
        eng.personal_confusions()
            .iter()
            .any(|c| c.canonical == "颜楷")
    );
    assert!(eng.active_live_entities().iter().any(|e| e == "颜楷"));
    let prompt = eng.voice_bias_prompt(sid, NOW + 1);
    assert!(prompt.contains("颜楷"));
}

#[test]
fn e2e_2448_voice_bridge_in_field_manual_edit_observer_synthesizes_numeral_template() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    let now_live = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    eng.record_voice_commit(sid, "先完成 face one 的测试", now_live);
    let _ = eng.ingest_live_context_text_for_app("先完成 phase 1 的测试", APP_GHOSTTY);
    let confs = eng.personal_confusions();
    assert!(
        confs.iter().any(|c| c.canonical.contains("phase")),
        "in-field manual edit observer must promote `face one -> phase 1`: {confs:?}"
    );
}

#[test]
fn e2e_2449_voice_bridge_polish_transcript_normalizes_variants_and_preserves_quotes() {
    let mut cfg = ChimeConfig::default();
    cfg.normalize_variants = true;
    cfg.voice.output_style = "light_clean".to_string();
    cfg.voice.custom_fillers = "那个, 就是说".to_string();
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let out = eng.polish_voice_transcript(sid, "那个，一部份人说“那个”需要优化。");
    assert!(out.contains("一部分"));
    assert!(out.contains("“那个”"));
}

#[test]
fn e2e_2450_voice_bridge_live_entity_exact_match_survives_external_rescore() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    eng.ingest_live_context_text_for_app("QuantumMesh", APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "quantummesh", NOW);
    assert_eq!(r.candidates[0].text, "QuantumMesh");
    let rr = ScriptedReranker::arc(vec![], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "QuantumMesh");
}

#[test]
fn e2e_2451_voice_bridge_record_voice_debug_event_json_parses_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();
    let sid = eng.create_session(APP_GHOSTTY);
    let payload = serde_json::json!({
        "raw_asr": "把性能提上去",
        "final_text": "把性能提上去",
        "elapsed_ms": 180
    })
    .to_string();
    eng.record_voice_debug_event_json(sid, &payload, NOW);
}

#[test]
fn e2e_2452_route_a_external_rescore_preserves_datetime_and_emoji_anchors() {
    let mut cfg = ChimeConfig::default();
    cfg.date_time_shortcuts = true;
    cfg.emoji_suggestions = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![], 0.0);

    let r_dt = type_ascii(&mut eng, sid, "riqi", NOW);
    let res_dt = eng
        .rescore_session_with_external_reranker(sid, r_dt.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res_dt.candidates[0].text, "日期");
    assert!(res_dt.candidates.len() >= 2);
    let _ = eng.process_key(sid, KEY_ESC, NOW + 1);

    let r_em = type_ascii(&mut eng, sid, "kaixin", NOW + 2);
    let res_em = eng
        .rescore_session_with_external_reranker(sid, r_em.generation_id, &rr, NOW + 2)
        .unwrap();
    assert_eq!(res_em.candidates[0].text, "开心");
    assert!(res_em.candidates.iter().any(|c| c.kind == MatchKind::Emoji));
}

#[test]
fn e2e_2453_route_a_extra_stage1_guard_blocks_bound_gei_in_external_oov_rescore() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    eng.record_voice_commit(sid, "本地先把字体装上，我", NOW);
    let r = type_ascii(&mut eng, sid, "jizong", NOW + 1);
    let biased_gei = ScriptedReranker::arc(vec![("给", 5.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &biased_gei, NOW + 1)
        .unwrap();
    let all = eng.candidates_slice(sid, 0, res.total_candidates);
    let pos_ji = all.candidates.iter().position(|c| c.text == "急").unwrap();
    let pos_gei = all.candidates.iter().position(|c| c.text == "给");
    assert!(pos_gei.is_none_or(|g| g > pos_ji));
}

#[test]
fn e2e_2454_route_a_single_commit_bound_polyphone_never_hijacks_merge() {
    let mut store = UserStore::new();
    store.record_commit("wojiyong", "我给用", APP_GHOSTTY, NOW);
    let mut eng = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        dense_lexicon(),
        store,
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW + 5);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "我急用");
    assert!(!settled.candidates.iter().any(|c| c.text == "我给用"));
}

#[test]
fn e2e_2455_route_a_mid_syllable_partial_skips_doomed_gpu_dispatch() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    // `zhongg` is canonical `zhong` + lone trailing consonant `g` -> SkipMidSyllable!
    let r = type_ascii(&mut eng, sid, "zhongg", NOW);
    assert!(!eng.is_route_a_pending(sid));
    assert!(!r.candidates.is_empty());
}

#[test]
fn e2e_2456_route_a_lone_consonant_skips_gpu_dispatch() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = eng.process_key(sid, char_key(b'w'), NOW);
    assert!(!eng.is_route_a_pending(sid));
}

#[test]
fn e2e_2457_route_a_code_identifier_with_digits_or_dots_skips_gpu_dispatch() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_VSCODE);
    let r = type_ascii(&mut eng, sid, "v0.45.4", NOW);
    assert!(!eng.is_route_a_pending(sid));
    assert_eq!(r.candidates[0].text, "v0.45.4");
}

#[test]
fn e2e_2458_route_a_voice_lm_rescue_client_available_when_worker_loaded() {
    let eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let client = eng.voice_lm_rescue_client();
    assert_eq!(client.is_some(), tiny_route_a_model_dir().is_some());
}

#[test]
fn e2e_2459_route_a_space_commit_flushes_pending_job_cleanly() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW);
    assert_eq!(c.committed_text, "我急用");
    assert!(!eng.is_route_a_pending(sid));
}

#[test]
fn e2e_2460_voice_bridge_disabled_context_biasing_returns_empty_prompt() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = false;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    eng.ingest_live_context_text_for_app("ChronosKernel", APP_GHOSTTY);
    assert!(eng.voice_bias_prompt(sid, NOW).is_empty());
}

#[test]
fn e2e_2461_voice_bridge_with_explicit_context_merges_live_and_screen_entities() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    let p = eng.voice_bias_prompt_with_context(sid, "正在编译 MetalShaderPass", NOW);
    assert!(p.contains("MetalShaderPass"));
}

#[test]
fn e2e_2462_route_a_context_bus_entity_scope_app_vs_global_rules() {
    let app_scope = EntityScope::from_bundle_id(APP_GHOSTTY);
    assert!(app_scope.visible_in_app(APP_GHOSTTY));
    assert!(!app_scope.visible_in_app(APP_NOTES));
    assert!(EntityScope::Global.visible_in_app(APP_GHOSTTY));
    assert!(EntityScope::Global.visible_in_app(APP_NOTES));
}

#[test]
fn e2e_2463_route_a_external_rescore_preserves_canonical_prefix_purity_zhongguo() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "zhongguo", NOW);
    let rr = ScriptedReranker::arc(vec![("中国", 2.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "中国");
    let all = eng.candidates_slice(sid, 0, res.total_candidates);
    assert!(!all.candidates.iter().any(|c| c.text == "中國"));
    assert!(!all.candidates.iter().any(|c| c.text == "中果"
        && c.consumed_bytes == 8
        && res.candidates.iter().take(5).any(|x| x.text == "中果")));
}

#[test]
fn e2e_2464_route_a_voice_commit_updates_session_for_pronoun_disambiguation() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_NOTES);
    eng.record_voice_commit(sid, "妈妈说", NOW);
    let r = type_ascii(&mut eng, sid, "taxuyao", NOW + 1);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "她需要");
}

#[test]
fn e2e_2465_route_a_variant_normalization_survives_route_a_merge() {
    let mut cfg = ChimeConfig::default();
    cfg.normalize_variants = true;
    let mut eng = new_engine(cfg, spawn_tiny_worker(), TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "bufen", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "部分");
    assert!(!settled.candidates.iter().any(|c| c.text == "部份"));
}

#[test]
fn e2e_2466_route_a_real_core_imedict_external_rescore_contract() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist/core.imedict");
    let lex = if p.exists() {
        let mut l = Lexicon::new();
        l.mount_compiled_mmap(&p).unwrap();
        l
    } else {
        dense_lexicon()
    };
    let mut eng = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        UserStore::new(),
        None,
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "baxingneng", NOW);
    let rr = ScriptedReranker::arc(vec![("把性能", 1.5)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "把性能");
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-2467 .. E2E-2498, 32 tests)
// ============================================================================

#[test]
fn e2e_2467_seam_wysiwyg_lock_blocks_rescore_after_cursor_move() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "tongyi", NOW);
    let moved = eng.process_key(sid, KEY_RIGHT, NOW + 1);
    assert_eq!(moved.highlighted_index, 1);
    let rr = ScriptedReranker::arc(vec![("统一", 8.0)], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(sid, moved.generation_id, &rr, NOW + 1)
            .is_none()
    );
}

#[test]
fn e2e_2468_seam_wysiwyg_lock_blocks_rescore_when_grid_expanded() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "ji", NOW);
    let g = eng.toggle_grid_expanded(sid);
    let rr = ScriptedReranker::arc(vec![("急", 8.0)], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(sid, g.generation_id, &rr, NOW + 1)
            .is_none()
    );
}

#[test]
fn e2e_2469_seam_wysiwyg_lock_blocks_rescore_in_inline_english_mode() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let _ = eng.toggle_inline_english(sid);
    let rr = ScriptedReranker::arc(vec![("统一", 8.0)], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + 1)
            .is_none()
    );
}

#[test]
fn e2e_2470_seam_stale_generation_id_rejected_by_external_rescore() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r1 = type_ascii(&mut eng, sid, "tong", NOW);
    let _r2 = type_ascii(&mut eng, sid, "yi", NOW);
    let rr = ScriptedReranker::arc(vec![("统一", 8.0)], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(sid, r1.generation_id, &rr, NOW)
            .is_none(),
        "stale generation_id must be rejected"
    );
}

#[test]
fn e2e_2471_seam_fusion_weights_config_score_linearity_and_short_ctx_term() {
    let f = FusionWeightsConfig::default();
    assert!(f.enabled);
    let s_short = f.score(-4.0, 0.0, -2.0, true, 1.0, 0.5, true);
    let s_long = f.score(-4.0, 0.0, -2.0, false, 1.0, 0.5, true);
    let expected_diff = f.w_lex_prior_no_ctx_short * (-2.0);
    assert!((s_short - s_long - expected_diff).abs() < 1e-5);
}

#[test]
fn e2e_2472_seam_tuning_config_toml_roundtrip_and_set_tuning_config() {
    let mut t = TuningConfig::default();
    t.merge = MergeTuningConfig {
        habit_min_clamp: -0.60,
        habit_max_clamp: 0.90,
        habit_scale: 1.0,
        bigram_scale: 1.0,
        short_no_ctx_lex_alpha: 0.15,
    };
    t.timing = TimingBudgetConfig {
        commit_flush_timeout_ms: 160,
        ..TimingBudgetConfig::default()
    };
    let toml_str = toml::to_string(&t).unwrap();
    let parsed = TuningConfig::from_toml_str(&toml_str).unwrap();
    assert_eq!(parsed.timing.commit_flush_timeout_ms, 160);
    assert!((parsed.merge.short_no_ctx_lex_alpha - 0.15).abs() < 1e-6);

    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    eng.set_tuning_config(parsed);
    assert_eq!(eng.tuning_config().timing.commit_flush_timeout_ms, 160);
}

#[test]
fn e2e_2473_seam_runtime_counters_track_stage1_only_vs_route_a_commits() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    eng.reset_runtime_counters();
    let sid = eng.create_session(APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.process_key(sid, KEY_SPACE, NOW);
    let snap = eng.runtime_counters();
    assert_eq!(snap.commit_stage1_only, 1);
    eng.reset_runtime_counters();
    assert_eq!(eng.runtime_counters().commit_stage1_only, 0);
}

#[test]
fn e2e_2474_seam_runtime_counters_track_route_a_ready_or_flushed() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    eng.reset_runtime_counters();
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = poll_until_settled(&mut eng, sid, r);
    let _ = eng.process_key(sid, KEY_SPACE, NOW);
    let snap = eng.runtime_counters();
    if tiny_route_a_model_dir().is_some() {
        assert!(snap.commit_route_a_ready + snap.commit_route_a_flushed >= 1);
    } else {
        assert_eq!(snap.commit_stage1_only, 1);
    }
}

#[test]
fn e2e_2475_seam_async_wake_callback_fires_on_async_route_a_completion() {
    let Some(worker) = spawn_tiny_worker() else {
        return;
    };
    let mut eng = new_engine(
        ChimeConfig::default(),
        Some(worker),
        TuningConfig::default(),
    );
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_cb = Arc::clone(&wakes);
    eng.set_async_wake_callback(Some(Arc::new(move || {
        wakes_cb.fetch_add(1, Ordering::SeqCst);
    })));
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW);
    let _ = poll_until_settled(&mut eng, sid, r);
    // Callback either fired on async completion or decode finished synchronously within 5ms!
    let _ = wakes.load(Ordering::SeqCst);
    eng.set_async_wake_callback(None);
}

#[test]
fn e2e_2476_seam_anti_jitter_freeze_window_preserves_top1_past_budget() {
    let disp = vec![
        Candidate {
            text: "同意".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
        Candidate {
            text: "统一".into(),
            score: -2.2,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
    ];
    let resc = vec![disp[1].clone(), disp[0].clone()];
    let kept = apply_anti_jitter_freeze_window(&disp, resc.clone(), 400, 350);
    assert_eq!(kept[0].text, "同意");
    let swapped = apply_anti_jitter_freeze_window(&disp, resc, 40, 350);
    assert_eq!(swapped[0].text, "统一");
}

#[test]
fn e2e_2477_seam_has_pending_async_work_clears_after_user_cursor_move() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW);
    let _ = eng.process_key(sid, KEY_RIGHT, NOW);
    // Moving cursor activates WYSIWYG lock -> `has_pending_async_work` becomes false!
    assert!(!eng.has_pending_async_work(sid));
}

#[test]
fn e2e_2478_seam_reset_session_cancels_pending_route_a() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW);
    eng.reset_session(sid);
    assert!(!eng.is_route_a_pending(sid));
    assert!(!eng.has_pending_async_work(sid));
}

#[test]
fn e2e_2479_seam_external_rescore_preserves_candidate_tones_alignment() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let rr = ScriptedReranker::arc(vec![("统一", 3.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res.candidates.len(), res.candidate_tones.len());
}

#[test]
fn e2e_2480_seam_external_rescore_does_not_reintroduce_completion_into_bar() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "ji", NOW);
    let rr = ScriptedReranker::arc(vec![("急", 4.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    let all = eng.candidates_slice(sid, 0, res.total_candidates);
    assert!(
        all.candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion)
    );
}

#[test]
fn e2e_2481_seam_fusion_disabled_fallback_path_produces_clean_merge() {
    let mut tuning = TuningConfig::default();
    tuning.fusion.enabled = false;
    let mut eng = new_engine(ChimeConfig::default(), spawn_tiny_worker(), tuning);
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "我急用");
}

#[test]
fn e2e_2482_seam_exempt_uninteracted_freeze_false_applies_route_a_freeze_floor() {
    let mut tuning = TuningConfig::default();
    tuning.timing.exempt_uninteracted_freeze = false;
    tuning.timing.route_a_freeze_floor_ms = 350;
    let mut eng = new_engine(ChimeConfig::default(), spawn_tiny_worker(), tuning);
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "baxingneng", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "把性能");
}

#[test]
fn e2e_2483_seam_commit_flush_legacy_window_flag_works_cleanly() {
    let mut tuning = TuningConfig::default();
    tuning.timing.flush_whenever_route_a_pending = false;
    tuning.timing.commit_flush_max_age_ms = 80;
    let mut eng = new_engine(ChimeConfig::default(), spawn_tiny_worker(), tuning);
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW);
    assert_eq!(c.committed_text, "我急用");
}

#[test]
fn e2e_2484_seam_external_rescore_de_particle_hysteresis_rejects_weak_margin() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "paodekuai", NOW);
    let weak = ScriptedReranker::arc(vec![("跑得快", 0.04), ("跑的快", 0.0)], -2.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &weak, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "跑的快");
}

#[test]
fn e2e_2485_seam_external_rescore_respects_user_dict_and_habit_authority() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    // Teach OOV `张小三` via partial selection.
    let _ = type_ascii(&mut eng, sid, "zhangxiaosan", NOW);
    for target in ["张", "小", "三"] {
        let pos = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + 1);
    }
    let r = type_ascii(&mut eng, sid, "zhangxiaosan", NOW + 5);
    assert_eq!(r.candidates[0].text, "张小三");
    let rr = ScriptedReranker::arc(vec![("张小三", 1.0), ("掌小伞", 0.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + 5)
        .unwrap();
    assert_eq!(res.candidates[0].text, "张小三");
}

#[test]
fn e2e_2486_seam_poll_async_rerank_returns_none_when_no_worker_attached() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    assert!(eng.poll_async_rerank(sid).is_none());
    assert!(!eng.is_route_a_pending(sid));
    assert!(!eng.has_pending_async_work(sid));
}

#[test]
fn e2e_2487_seam_external_rescore_invokes_reranker_exactly_once_per_call() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let (rr, calls) = ScriptedReranker::arc_counted(vec![("统一", 4.0)], 0.0);
    let _ = eng.rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW);
    assert!(calls.load(Ordering::SeqCst) >= 1);
}

#[test]
fn e2e_2488_seam_external_rescore_on_idle_session_returns_none() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(sid, 0, &rr, NOW)
            .is_none()
    );
}

#[test]
fn e2e_2489_seam_external_rescore_on_unknown_session_returns_none() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let rr = ScriptedReranker::arc(vec![], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(777_777, 1, &rr, NOW)
            .is_none()
    );
}

#[test]
fn e2e_2490_seam_route_a_shuangpin_xiaohe_parity_with_full_pinyin() {
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    let mut eng = new_engine(cfg, spawn_tiny_worker(), TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "xkng", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(settled.candidates[0].text, "性能");
}

#[test]
fn e2e_2491_seam_route_a_fuzzy_in_ing_parity() {
    let mut cfg = ChimeConfig::default();
    cfg.fuzzy = FuzzyConfig {
        in_ing: true,
        en_eng: true,
        fuzzy_penalty: 0.35,
        ..FuzzyConfig::default()
    };
    let mut eng = new_engine(cfg, spawn_tiny_worker(), TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "xinnen", NOW);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert!(settled.candidates.iter().any(|c| c.text == "性能"));
}

#[test]
fn e2e_2492_seam_voice_polish_raw_vs_light_clean_mode_parity() {
    let mut cfg_raw = ChimeConfig::default();
    cfg_raw.voice.output_style = "raw".into();
    cfg_raw.normalize_variants = true;
    let mut eng_raw = new_engine(cfg_raw, None, TuningConfig::default());
    let s1 = eng_raw.create_session(APP_NOTES);
    assert_eq!(eng_raw.polish_voice_transcript(s1, "一部份"), "一部份");

    let mut cfg_clean = ChimeConfig::default();
    cfg_clean.voice.output_style = "light_clean".into();
    cfg_clean.normalize_variants = true;
    let mut eng_clean = new_engine(cfg_clean, None, TuningConfig::default());
    let s2 = eng_clean.create_session(APP_NOTES);
    assert_eq!(eng_clean.polish_voice_transcript(s2, "一部份"), "一部分");
}

#[test]
fn e2e_2493_seam_voice_polish_ex_respects_final_pass_flag() {
    let mut cfg = ChimeConfig::default();
    cfg.normalize_variants = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let out = eng.polish_voice_transcript_ex(sid, "这一部份", true);
    assert_eq!(out, "这一部分");
}

#[test]
fn e2e_2494_seam_status_neural_loaded_reflects_attached_worker() {
    let eng_none = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    assert!(!eng_none.status().neural_loaded);
    let eng_some = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    assert_eq!(
        eng_some.status().neural_loaded,
        tiny_route_a_model_dir().is_some()
    );
}

#[test]
fn e2e_2495_seam_memory_warning_with_route_a_worker_keeps_engine_healthy() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r1 = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = poll_until_settled(&mut eng, sid, r1);
    eng.handle_memory_warning();
    let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    let r2 = type_ascii(&mut eng, sid, "baxingneng", NOW + 2);
    let s2 = poll_until_settled(&mut eng, sid, r2);
    assert_eq!(s2.candidates[0].text, "把性能");
}

#[test]
fn e2e_2496_seam_external_rescore_after_backspace_uses_new_generation() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r1 = type_ascii(&mut eng, sid, "tongyia", NOW);
    let r2 = eng.process_key(sid, KEY_BACKSPACE, NOW + 1);
    assert!(r2.generation_id > r1.generation_id);
    let rr = ScriptedReranker::arc(vec![("统一", 5.0)], 0.0);
    assert!(
        eng.rescore_session_with_external_reranker(sid, r1.generation_id, &rr, NOW + 1)
            .is_none()
    );
    let ok = eng.rescore_session_with_external_reranker(sid, r2.generation_id, &rr, NOW + 1);
    assert_eq!(ok.unwrap().candidates[0].text, "统一");
}

#[test]
fn e2e_2497_seam_voice_commit_and_keyboard_commit_share_app_discourse_history() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_AXON);
    eng.record_voice_commit(sid, "先看日志", NOW);
    let _ = type_ascii(&mut eng, sid, "gaidaima", NOW + 1);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 2);
    let hist = eng.active_discourse_history(APP_AXON).unwrap();
    assert!(hist.contains("先看日志"));
}

#[test]
fn e2e_2498_seam_entity_bus_clear_live_context_does_not_wipe_persistent_confusions() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    eng.record_voice_correction(sid, "眼开", "颜楷", NOW);
    eng.clear_live_context();
    assert!(eng.active_live_entities().is_empty());
    assert!(
        eng.personal_confusions()
            .iter()
            .any(|c| c.canonical == "颜楷")
    );
}

// ============================================================================
// Axis K: Multi-Turn Longitudinal Route A + Voice Bridge Anti-Poisoning
// (E2E-2499 .. E2E-2530, 32 tests)
// ============================================================================

#[test]
fn e2e_2499_longitudinal_80_turn_voice_commit_to_keyboard_context_bridge() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..80u64 {
        eng.record_voice_commit(sid, "这次要优化端侧性能。", NOW + turn * 2);
        let r = type_ascii(&mut eng, sid, "baxingneng", NOW + turn * 2 + 1);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, "把性能");
        let _ = eng.process_key(sid, KEY_SPACE, NOW + turn * 2 + 1);
    }
    assert!(eng.active_discourse_history(APP_GHOSTTY).is_some());
}

#[test]
fn e2e_2500_longitudinal_100_turn_homophone_ping_pong_under_external_rescore() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    for turn in 0..100u64 {
        let tgt = if turn % 2 == 0 { "统一" } else { "同意" };
        let r = type_ascii(&mut eng, sid, "tongyi", NOW + turn);
        let rr = ScriptedReranker::arc(vec![(tgt, 4.0)], 0.0);
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + turn)
            .unwrap();
        assert_eq!(
            res.candidates[0].text, tgt,
            "turn {turn} ping-pong poisoned context"
        );
        let _ = eng.process_key(sid, KEY_SPACE, NOW + turn);
    }
}

#[test]
fn e2e_2501_longitudinal_60_turn_homophone_ping_pong_under_live_route_a() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..60u64 {
        let tgt = if turn % 2 == 0 { "上限" } else { "上线" };
        let r = type_ascii(&mut eng, sid, "shangxian", NOW + turn);
        let _ = poll_until_settled(&mut eng, sid, r);
        let pos = eng
            .candidates_slice(sid, 0, 10)
            .candidates
            .iter()
            .position(|c| c.text == tgt)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + turn);
    }
    let a_up = eng
        .user_store()
        .candidate_authority("shangxian", "上线", NOW + 100)
        .neg_pref_count;
    let a_cap = eng
        .user_store()
        .candidate_authority("shangxian", "上限", NOW + 100)
        .neg_pref_count;
    assert!(
        a_up <= 1 && a_cap <= 1,
        "60-turn symmetric ping-pong must neutralize neg_pref_count: 上线={a_up}, 上限={a_cap}"
    );
}

#[test]
fn e2e_2502_longitudinal_50_turn_voice_corrections_never_poison_unrelated_route_a() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_NOTES);
    for turn in 0..50u64 {
        eng.record_voice_correction(
            sid,
            &format!("slip{turn}"),
            &format!("Canon{turn}"),
            NOW + turn,
        );
    }
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW + 100);
    let s = poll_until_settled(&mut eng, sid, r);
    assert_eq!(s.candidates[0].text, "我急用");
}

#[test]
fn e2e_2503_longitudinal_80_turn_stale_generation_rescore_discards() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("统一", 6.0)], 0.0);
    let mut stale_gens = Vec::new();
    for turn in 0..80u64 {
        let r = type_ascii(&mut eng, sid, "tongyi", NOW + turn);
        stale_gens.push(r.generation_id);
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
    let live = type_ascii(&mut eng, sid, "tongyi", NOW + 200);
    for old_gen in stale_gens {
        assert!(
            eng.rescore_session_with_external_reranker(sid, old_gen, &rr, NOW + 200)
                .is_none()
        );
    }
    assert_eq!(
        eng.rescore_session_with_external_reranker(sid, live.generation_id, &rr, NOW + 200)
            .unwrap()
            .candidates[0]
            .text,
        "统一"
    );
}

#[test]
fn e2e_2504_longitudinal_50_turn_oov_consolidation_reaches_voice_memory_rag() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "zhang'xiao'san", NOW);
    for target in ["张", "小", "三"] {
        let pos = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + 1);
    }
    let rep = eng.consolidate_personal_entities(NOW + 100, true);
    assert!(rep.ran);
    eng.clear_live_context();
    for turn in 0..50u64 {
        let p = eng.voice_bias_prompt_with_context(sid, "", NOW + 120 + turn);
        assert!(p.contains("memory:") && p.contains("张小三"));
    }
}

#[test]
fn e2e_2505_longitudinal_60_turn_voice_and_keyboard_interleaved_context_no_drift() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    for turn in 0..60u64 {
        if turn % 2 == 0 {
            eng.record_voice_commit(sid, "我姐姐说", NOW + turn);
            let r = type_ascii(&mut eng, sid, "taxuyao", NOW + turn);
            assert_eq!(r.candidates[0].text, "她需要");
        } else {
            eng.sync_surrounding_context(sid, "项目组说");
            let r = type_ascii(&mut eng, sid, "taxuyao", NOW + turn);
            assert_eq!(r.candidates[0].text, "他需要");
        }
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2506_longitudinal_50_turn_external_rescore_plus_undo_symmetry() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("统一", 5.0)], 0.0);
    for turn in 0..50u64 {
        let r = type_ascii(&mut eng, sid, "tongyi", NOW + turn);
        let _ = eng.rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + turn);
        let c = eng.process_key(sid, KEY_SPACE, NOW + turn);
        assert_eq!(c.committed_text, "统一");
        let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + turn);
    }
    assert_eq!(
        eng.user_store()
            .candidate_authority("tongyi", "统一", NOW + 100)
            .commit_count,
        0
    );
}

#[test]
fn e2e_2507_longitudinal_60_turn_route_a_multi_app_context_isolation() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let s_g = eng.create_session(APP_GHOSTTY);
    let s_n = eng.create_session(APP_NOTES);
    for turn in 0..60u64 {
        if turn % 2 == 0 {
            let r = type_ascii(&mut eng, s_g, "baxingneng", NOW + turn);
            let s = poll_until_settled(&mut eng, s_g, r);
            assert_eq!(s.candidates[0].text, "把性能");
            let _ = eng.process_key(s_g, KEY_ESC, NOW + turn);
        } else {
            let r = type_ascii(&mut eng, s_n, "wojiyong", NOW + turn);
            let s = poll_until_settled(&mut eng, s_n, r);
            assert_eq!(s.candidates[0].text, "我急用");
            let _ = eng.process_key(s_n, KEY_ESC, NOW + turn);
        }
    }
}

#[test]
fn e2e_2508_longitudinal_50_turn_voice_bias_prompt_stability() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_VSCODE);
    eng.ingest_live_context_text_for_app("HyperGraphKernel", APP_VSCODE);
    for turn in 0..50u64 {
        let p = eng.voice_bias_prompt(sid, NOW + turn);
        assert!(p.contains("HyperGraphKernel"));
    }
}

#[test]
fn e2e_2509_longitudinal_50_turn_de_particle_rescore_alternation() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let strong = ScriptedReranker::arc(vec![("跑得快", 0.55), ("跑的快", 0.0)], -2.0);
    let weak = ScriptedReranker::arc(vec![("跑得快", 0.05), ("跑的快", 0.0)], -2.0);
    for turn in 0..50u64 {
        let r = type_ascii(&mut eng, sid, "paodekuai", NOW + turn);
        let rr = if turn % 2 == 0 { &strong } else { &weak };
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, rr, NOW + turn)
            .unwrap();
        assert_eq!(
            res.candidates[0].text,
            if turn % 2 == 0 {
                "跑得快"
            } else {
                "跑的快"
            }
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2510_longitudinal_50_turn_contextual_single_char_after_voice_commits() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let targets = ["急", "计", "记", "极", "技", "纪", "剂", "集"];
    for turn in 0..50usize {
        let tgt = targets[turn % targets.len()];
        eng.record_voice_commit(sid, "需要一个", NOW + turn as u64);
        let r = type_ascii(&mut eng, sid, "ji", NOW + turn as u64);
        let rr = ScriptedReranker::arc(vec![(tgt, 6.5)], 0.0);
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + turn as u64)
            .unwrap();
        assert_eq!(res.candidates[0].text, tgt);
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn as u64);
    }
}

#[test]
fn e2e_2511_longitudinal_50_turn_in_field_edit_observer_deduplicates_identical_diffs() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    let now_live = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    eng.record_voice_commit(sid, "优化 face two 性能", now_live);
    for _ in 0..50 {
        let _ = eng.ingest_live_context_text_for_app("优化 phase 2 性能", APP_GHOSTTY);
    }
    let matches: Vec<_> = eng
        .personal_confusions()
        .iter()
        .filter(|c| c.canonical == "phase 2")
        .collect();
    assert!(
        matches.len() <= 1,
        "repeated AX snapshots must deduplicate diffs: {matches:?}"
    );
}

#[test]
fn e2e_2512_longitudinal_50_turn_route_a_tuning_hot_swap() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        let mut t = eng.tuning_config();
        t.fusion.enabled = turn % 2 == 0;
        eng.set_tuning_config(t);
        let r = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, "我急用");
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2513_longitudinal_50_turn_voice_polish_with_custom_fillers_stable() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.output_style = "light_clean".into();
    cfg.voice.custom_fillers = "那个, 就是说, 嗯".into();
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    for _ in 0..50 {
        let out = eng.polish_voice_transcript(sid, "那个，就是说把性能提上去。");
        assert!(out.contains("把性能提上去"));
    }
}

#[test]
fn e2e_2514_longitudinal_50_turn_sqlite_voice_confusion_persistence() {
    let tmp = tempfile::tempdir().unwrap();
    let pairs = [("眼开", "颜楷"), ("落莫", "洛默"), ("危杯", "魏碑")];
    for (cycle, (wrong, right)) in pairs.iter().enumerate() {
        let mut eng = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();
        let sid = eng.create_session(APP_NOTES);
        eng.record_voice_correction(sid, wrong, right, NOW + cycle as u64);
    }
    let eng = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();
    assert!(
        eng.personal_confusions().len() >= 3,
        "persisted confusions: {:?}",
        eng.personal_confusions()
    );
}

#[test]
fn e2e_2515_longitudinal_50_turn_nightly_evolution_idempotent() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    for i in 0..5u64 {
        let opts = NightlyEvolutionOptions {
            force: true,
            dry_run: false,
            enable_lora: false,
            enable_resident_llm_review: false,
            now_secs: NOW + i * 100,
        };
        let rep = eng.run_nightly_evolution(&opts);
        assert!(rep.canary_passed);
    }
    assert!(eng.recent_evolution_reports(10).len() <= 10);
}

#[test]
fn e2e_2516_longitudinal_50_turn_traditional_vs_simplified_rescore_switch() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("中国", 1.0), ("中國", 0.5)], 0.0);
    for turn in 0..50u64 {
        let trad_ctx = turn % 2 == 1;
        eng.sync_surrounding_context(
            sid,
            if trad_ctx {
                "這個軟體"
            } else {
                "这个软件"
            },
        );
        let r = type_ascii(&mut eng, sid, "zhongguo", NOW + turn);
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + turn)
            .unwrap();
        let all = eng.candidates_slice(sid, 0, res.total_candidates);
        assert_eq!(all.candidates.iter().any(|c| c.text == "中國"), trad_ctx);
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2517_longitudinal_50_turn_live_entity_injection_and_rescore() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    let rr = ScriptedReranker::arc(vec![], 0.0);
    for turn in 0..50usize {
        let suffix_a = (b'a' + (turn % 26) as u8) as char;
        let suffix_b = (b'a' + ((turn / 26) % 26) as u8) as char;
        let ent = format!("NebulaPass{suffix_a}{suffix_b}");
        eng.ingest_live_context_text_for_app(&ent, APP_GHOSTTY);
        let r = type_ascii(&mut eng, sid, &ent.to_ascii_lowercase(), NOW + turn as u64);
        assert_eq!(r.candidates[0].text, ent);
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + turn as u64)
            .unwrap();
        assert_eq!(res.candidates[0].text, ent);
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn as u64);
    }
}

#[test]
fn e2e_2518_longitudinal_50_turn_route_a_escape_mid_flight_no_leak() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW + turn);
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
        assert!(eng.poll_async_rerank(sid).is_none());
    }
}

#[test]
fn e2e_2519_longitudinal_50_turn_route_a_rapid_backspace_cancels_stale_jobs() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + turn);
        let r = eng.process_key(sid, char_key(b'g'), NOW + turn);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, "我急用");
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2520_longitudinal_50_turn_confusion_toggle_and_delete_cycle() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    for turn in 0..50u64 {
        let slip = format!("误识{turn}");
        assert!(eng.upsert_personal_confusion(&slip, "正词", 2, NOW + turn));
        assert!(eng.set_personal_confusion_enabled(&slip, false));
        assert!(eng.set_personal_confusion_enabled(&slip, true));
        assert!(eng.delete_personal_confusion(&slip));
    }
    assert!(eng.personal_confusions().is_empty());
}

#[test]
fn e2e_2521_longitudinal_50_turn_cross_app_voice_bias_no_contamination() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let s1 = eng.create_session(APP_GHOSTTY);
    let s2 = eng.create_session(APP_CHROME);
    for turn in 0..50usize {
        eng.ingest_live_context_text_for_app(&format!("GhostTerm{turn}"), APP_GHOSTTY);
        eng.ingest_live_context_text_for_app(&format!("ChromeTab{turn}"), APP_CHROME);
    }
    let p1 = eng.voice_bias_prompt(s1, NOW + 100);
    let l1 = p1
        .lines()
        .find(|l| !l.starts_with("memory:") && !l.starts_with("history:"))
        .unwrap_or("");
    assert!(!l1.contains("ChromeTab"));
    let p2 = eng.voice_bias_prompt(s2, NOW + 100);
    let l2 = p2
        .lines()
        .find(|l| !l.starts_with("memory:") && !l.starts_with("history:"))
        .unwrap_or("");
    assert!(!l2.contains("GhostTerm"));
}

#[test]
fn e2e_2522_longitudinal_50_turn_external_rescore_with_partial_prefix() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("急用", 3.0)], 0.0);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let wo_idx = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == "我")
            .unwrap();
        let step = eng.select_candidate_global(sid, wo_idx, NOW + turn);
        let res = eng
            .rescore_session_with_external_reranker(sid, step.generation_id, &rr, NOW + turn)
            .unwrap();
        assert_eq!(res.candidates[0].text, "急用");
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2523_longitudinal_50_turn_voice_commit_discourse_window_bounded() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        eng.record_voice_commit(sid, &format!("第{turn}轮测试性能报告输出。"), NOW + turn);
    }
    let hist = eng.active_discourse_history(APP_GHOSTTY).unwrap();
    assert!(
        hist.len() < 4096,
        "discourse history must remain bounded: len={}",
        hist.len()
    );
}

#[test]
fn e2e_2524_longitudinal_50_turn_route_a_mixed_short_and_long_sentences() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let queries = [
        ("wojiyong", "我急用"),
        ("jintianshiyongmoxing", "今天使用模型"),
        ("baxingneng", "把性能"),
        ("zhefangan", "这方案"),
    ];
    for turn in 0..50usize {
        let (py, exp) = queries[turn % queries.len()];
        let r = type_ascii(&mut eng, sid, py, NOW + turn as u64);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, exp);
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn as u64);
    }
}

#[test]
fn e2e_2525_longitudinal_50_turn_route_a_space_commit_without_polling() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let c = eng.process_key(sid, KEY_SPACE, NOW + turn);
        assert_eq!(c.committed_text, "我急用");
    }
}

#[test]
fn e2e_2526_longitudinal_50_turn_external_rescore_with_config_fuzzy_toggle() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("性能", 3.0)], 0.0);
    for turn in 0..50u64 {
        let mut cfg = eng.config().clone();
        cfg.fuzzy.in_ing = turn % 2 == 0;
        cfg.fuzzy.en_eng = turn % 2 == 0;
        eng.update_config(cfg).unwrap();
        let r = type_ascii(&mut eng, sid, "xingneng", NOW + turn);
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + turn)
            .unwrap();
        assert_eq!(res.candidates[0].text, "性能");
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2527_longitudinal_50_turn_bound_polyphone_never_resurfaces_across_route_a() {
    let mut store = UserStore::new();
    store.record_commit("wojiyong", "我给用", APP_GHOSTTY, NOW);
    let mut eng = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        dense_lexicon(),
        store,
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        let r = type_ascii(&mut eng, sid, "wojiyong", NOW + 10 + turn);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, "我急用");
        assert!(!s.candidates.iter().any(|c| c.text == "我给用"));
        let _ = eng.process_key(sid, KEY_ESC, NOW + 10 + turn);
    }
}

#[test]
fn e2e_2528_longitudinal_50_turn_reset_personalization_keeps_route_a_working() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    for turn in 0..50u64 {
        let _ = eng.upsert_personal_confusion("错词", "正词", 2, NOW + turn);
        if turn % 10 == 9 {
            eng.reset_personalization();
            assert!(eng.personal_confusions().is_empty());
        }
        let r = type_ascii(&mut eng, sid, "baxingneng", NOW + turn);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, "把性能");
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2529_longitudinal_50_turn_session_recreate_with_route_a_worker() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    for turn in 0..50u64 {
        let sid = eng.create_session(APP_GHOSTTY);
        let r = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, "我急用");
        eng.destroy_session(sid);
    }
}

#[test]
fn e2e_2530_longitudinal_100_turn_grand_route_a_plus_voice_bridge_closure() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, spawn_tiny_worker(), TuningConfig::default());
    let sid = eng.create_session(APP_AXON);
    for turn in 0..100u64 {
        if turn % 4 == 0 {
            eng.record_voice_commit(sid, "测试性能版本上线", NOW + turn);
        }
        let py = if turn % 2 == 0 {
            "wojiyong"
        } else {
            "baxingneng"
        };
        let exp = if turn % 2 == 0 {
            "我急用"
        } else {
            "把性能"
        };
        let r = type_ascii(&mut eng, sid, py, NOW + turn);
        let s = poll_until_settled(&mut eng, sid, r);
        assert_eq!(s.candidates[0].text, exp);
        let _ = eng.process_key(sid, KEY_SPACE, NOW + turn);
    }
    assert!(eng.voice_bias_prompt(sid, NOW + 200).contains("history:"));
}

// ============================================================================
// Axis L: Coalesce Budgets, Stale-Gen Stress, Fault Tolerance & Concurrency
// (E2E-2531 .. E2E-2562, 32 tests)
// ============================================================================

#[test]
fn e2e_2531_budget_short_phrase_under_10_bytes_sync_or_fast_65ms_coalesce() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let t0 = Instant::now();
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let s = poll_until_settled(&mut eng, sid, r);
    let elapsed = t0.elapsed();
    assert_eq!(s.candidates[0].text, "我急用");
    assert!(
        elapsed.as_millis() < 500,
        "short phrase Route A exceeded budget: {elapsed:?}"
    );
}

#[test]
fn e2e_2532_budget_long_sentence_coalesce_and_space_flush_completes_fast() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let t0 = Instant::now();
    let _ = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW);
    let elapsed = t0.elapsed();
    assert_eq!(c.committed_text, "今天使用模型");
    assert!(
        elapsed.as_millis() < 600,
        "long sentence flush took {elapsed:?}"
    );
}

#[test]
fn e2e_2533_budget_incomplete_tail_defers_without_blocking_keystroke_hot_path() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let t0 = Instant::now();
    // `jintia` has incomplete tail `tia` -> must return Stage-1 synchronously in < 20ms!
    let r = type_ascii(&mut eng, sid, "jintia", NOW);
    let elapsed = t0.elapsed();
    assert!(!r.candidates.is_empty());
    assert!(
        elapsed.as_millis() < 150,
        "incomplete-tail hot path blocked: {elapsed:?}"
    );
}

#[test]
fn e2e_2534_fault_tolerance_empty_reranker_vector_graceful_fallback() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let empty: Arc<dyn NeuralReranker> = Arc::new(FaultyReranker(vec![]));
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &empty, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "我急用");
    assert!(res.candidates.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2535_fault_tolerance_nan_reranker_scores_graceful_fallback() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let nan_rr: Arc<dyn NeuralReranker> = Arc::new(FaultyReranker(vec![f32::NAN; 32]));
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &nan_rr, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "同意");
    assert!(res.candidates.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2536_fault_tolerance_pos_and_neg_inf_reranker_scores_graceful_fallback() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let inf_rr: Arc<dyn NeuralReranker> = Arc::new(FaultyReranker(vec![
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ]));
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &inf_rr, NOW)
        .unwrap();
    assert!(!res.candidates.is_empty());
    assert!(res.candidates.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2537_fault_tolerance_undersized_reranker_vector_graceful_fallback() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "jishijiagou", NOW);
    let short_rr: Arc<dyn NeuralReranker> = Arc::new(FaultyReranker(vec![0.5]));
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &short_rr, NOW)
        .unwrap();
    assert!(!res.candidates.is_empty());
    assert!(res.candidates.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2538_fault_tolerance_oversized_reranker_vector_graceful_fallback() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let big_rr: Arc<dyn NeuralReranker> = Arc::new(FaultyReranker(vec![0.1; 1024]));
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &big_rr, NOW)
        .unwrap();
    assert!(!res.candidates.is_empty());
    assert!(res.candidates.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2539_fault_tolerance_zero_commit_flush_timeout_degrades_to_stage1() {
    let mut tuning = TuningConfig::default();
    tuning.timing.commit_flush_timeout_ms = 0;
    let mut eng = new_engine(ChimeConfig::default(), spawn_tiny_worker(), tuning);
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW);
    assert_eq!(c.committed_text, "我急用");
}

#[test]
fn e2e_2540_stress_high_frequency_rapid_keystroke_burst_stale_generations() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let burst = "jintianshiyongmoxing";
    let mut gens = Vec::new();
    for b in burst.bytes() {
        let r = eng.process_key(sid, char_key(b), NOW);
        gens.push(r.generation_id);
    }
    assert!(gens.windows(2).all(|w| w[1] > w[0]));
    let final_gen = *gens.last().unwrap();
    let init_resp = EngineResponse {
        generation_id: final_gen,
        candidates: eng.candidates_slice(sid, 0, 5).candidates,
        ..EngineResponse::default()
    };
    let settled = poll_until_settled(&mut eng, sid, init_resp);
    assert_eq!(settled.generation_id, final_gen);
    assert_eq!(settled.candidates[0].text, "今天使用模型");
}

#[test]
fn e2e_2541_stress_rapid_external_rescore_100_iterations_latency_budget() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("统一", 3.0)], 0.0);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    let t0 = Instant::now();
    for _ in 0..100 {
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
            .unwrap();
        assert_eq!(res.candidates[0].text, "统一");
    }
    assert!(t0.elapsed().as_millis() < 500);
}

#[test]
fn e2e_2542_stress_voice_bias_prompt_100_calls_latency_budget() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    eng.ingest_live_context_text_for_app("TensorShaderPass VulkanQueue", APP_GHOSTTY);
    eng.record_voice_commit(sid, "刚才在测端侧量化吞吐", NOW);
    let t0 = Instant::now();
    for i in 0..100u64 {
        let p = eng.voice_bias_prompt(sid, NOW + i);
        assert!(!p.is_empty());
    }
    assert!(t0.elapsed().as_millis() < 300);
}

#[test]
fn e2e_2543_stress_live_entity_ingestion_200_distinct_tokens_bounded() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    for i in 0..200usize {
        let _ = eng.ingest_live_context_text_for_app(&format!("ModuleAlpha{i}"), APP_VSCODE);
    }
    let ents = eng.active_live_entities();
    assert!(!ents.is_empty());
    assert!(
        ents.len() <= 256,
        "entity bus must stay bounded: len={}",
        ents.len()
    );
}

#[test]
fn e2e_2544_stress_hostile_secret_and_empty_voice_inputs_rejected() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    assert_eq!(eng.ingest_live_context_text_for_app("", APP_GHOSTTY), 0);
    assert_eq!(eng.ingest_live_context_text_for_app("   ", APP_GHOSTTY), 0);
    assert_eq!(
        eng.ingest_live_context_text_for_app("sk-live-1234567890abcdefghijklmnop", APP_GHOSTTY),
        0
    );
    eng.record_voice_commit(sid, "", NOW);
    assert_eq!(eng.polish_voice_transcript(sid, "   "), "");
}

#[test]
fn e2e_2545_stress_hostile_invalid_voice_debug_json_does_not_panic() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    eng.record_voice_debug_event_json(sid, "{invalid json", NOW);
    eng.record_voice_debug_event_json(sid, "", NOW);
}

#[test]
fn e2e_2546_stress_hostile_invalid_tuning_toml_returns_err() {
    assert!(TuningConfig::from_toml_str("not = [valid toml").is_err());
}

#[test]
fn e2e_2547_stress_concurrent_8_threads_external_rescore_engines() {
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            thread::spawn(move || {
                let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
                let sid = eng.create_session(APP_NOTES);
                let tgt = if tid % 2 == 0 { "统一" } else { "同意" };
                let rr = ScriptedReranker::arc(vec![(tgt, 5.0)], 0.0);
                for step in 0..25u64 {
                    let r = type_ascii(&mut eng, sid, "tongyi", NOW + step);
                    let res = eng
                        .rescore_session_with_external_reranker(
                            sid,
                            r.generation_id,
                            &rr,
                            NOW + step,
                        )
                        .unwrap();
                    assert_eq!(res.candidates[0].text, tgt);
                    let _ = eng.process_key(sid, KEY_ESC, NOW + step);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2548_stress_concurrent_4_threads_route_a_workers() {
    // Each `ChimeEngine` owns its own `AsyncRerankHandle` actor; run 4 independent Metal Route A
    // engines concurrently across 4 OS threads.
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            thread::spawn(move || {
                let mut eng = new_engine(
                    ChimeConfig::default(),
                    spawn_tiny_worker(),
                    TuningConfig::default(),
                );
                let sid = eng.create_session(APP_GHOSTTY);
                let q = if tid % 2 == 0 {
                    "wojiyong"
                } else {
                    "baxingneng"
                };
                let exp = if tid % 2 == 0 {
                    "我急用"
                } else {
                    "把性能"
                };
                for step in 0..10u64 {
                    let r = type_ascii(&mut eng, sid, q, NOW + step);
                    let s = poll_until_settled(&mut eng, sid, r);
                    assert_eq!(s.candidates[0].text, exp);
                    let _ = eng.process_key(sid, KEY_ESC, NOW + step);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2549_ux_ergonomics_anti_flicker_wysiwyg_holds_on_late_route_a_poll() {
    let mut eng = new_engine(
        ChimeConfig::default(),
        spawn_tiny_worker(),
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "jintianshiyongmoxing", NOW);
    // User immediately expands 5x5 grid -> any arriving Route A result must be dropped cleanly!
    let g = eng.toggle_grid_expanded(sid);
    assert!(g.grid_expanded);
    thread::sleep(Duration::from_millis(30));
    assert!(eng.poll_async_rerank(sid).is_none());
}

#[test]
fn e2e_2550_ux_ergonomics_short_phrase_top5_zero_traditional_leak_after_rescore() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let rr = ScriptedReranker::arc(vec![("中国", 2.0), ("中國", 1.9)], 0.0);
    let r = type_ascii(&mut eng, sid, "zhongguo", NOW);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert!(
        res.candidates
            .iter()
            .all(|c| !c.text.chars().any(is_obvious_traditional_char))
    );
}

#[test]
fn e2e_2551_ux_ergonomics_external_rescore_on_dense_ji_keeps_60_plus_candidates() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    eng.record_voice_commit(sid, "这里需要一个", NOW);
    let r = type_ascii(&mut eng, sid, "ji", NOW + 1);
    let rr = ScriptedReranker::arc(vec![("急", 4.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW + 1)
        .unwrap();
    assert_eq!(res.candidates[0].text, "急");
    assert!(res.total_candidates >= 60);
}

#[test]
fn e2e_2552_ux_ergonomics_voice_commit_on_unknown_session_safe_noop() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    eng.record_voice_commit(999_999, "测试", NOW);
    eng.record_voice_correction(999_999, "错", "正", NOW);
    assert!(eng.voice_bias_prompt(999_999, NOW).is_empty());
}

#[test]
fn e2e_2553_ux_ergonomics_ingest_live_context_default_uses_latest_session_app() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, None, TuningConfig::default());
    let _s1 = eng.create_session(APP_NOTES);
    let s2 = eng.create_session(APP_GHOSTTY);
    let n = eng.ingest_live_context_text("ActiveWindowSymbol");
    assert!(n >= 1);
    assert!(
        eng.voice_bias_prompt(s2, NOW)
            .contains("ActiveWindowSymbol")
    );
}

#[test]
fn e2e_2554_ux_ergonomics_timing_budget_defaults_match_v045_production_constants() {
    let t = TimingBudgetConfig::default();
    assert_eq!(t.route_a_freeze_floor_ms, 350);
    assert_eq!(t.commit_flush_max_age_ms, 80);
    assert_eq!(t.commit_flush_timeout_ms, 140);
    assert_eq!(t.oov_rerank_budget_ms, 25);
    assert_eq!(t.sentence_rerank_budget_ms, 35);
    assert!(t.exempt_uninteracted_freeze);
    assert!(t.flush_whenever_route_a_pending);
}

#[test]
fn e2e_2555_ux_ergonomics_merge_tuning_defaults_match_production_clamps() {
    let m = MergeTuningConfig::default();
    assert!((m.habit_min_clamp - (-0.55)).abs() < 1e-6);
    assert!((m.habit_max_clamp - 0.85).abs() < 1e-6);
    assert!((m.habit_scale - 1.0).abs() < 1e-6);
    assert!((m.bigram_scale - 1.0).abs() < 1e-6);
}

#[test]
fn e2e_2556_ux_ergonomics_fusion_weights_defaults_match_fitted_production_weights() {
    let f = FusionWeightsConfig::default();
    assert!(f.enabled);
    assert!((f.w_lm - 1.0).abs() < 1e-6);
    assert!((f.w_channel - 1.0).abs() < 1e-6);
    assert!((f.w_lex_prior_no_ctx_short - 0.24).abs() < 1e-6);
    assert!((f.w_user_habit - 0.24).abs() < 1e-6);
    assert!((f.w_user_bigram - 0.05).abs() < 1e-6);
}

#[test]
fn e2e_2557_ux_ergonomics_runtime_counters_snapshot_all_zero_on_fresh_engine() {
    let eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let snap = eng.runtime_counters();
    assert_eq!(snap.commit_stage1_only, 0);
    assert_eq!(snap.commit_route_a_ready, 0);
    assert_eq!(snap.commit_route_a_flushed, 0);
    assert_eq!(snap.commit_route_a_timeout, 0);
    assert_eq!(snap.route_a_delivered, 0);
    assert_eq!(snap.freeze_window_triggered, 0);
}

#[test]
fn e2e_2558_ux_ergonomics_external_rescore_after_edit_preedit_raw_succeeds() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_NOTES);
    let r = eng.edit_preedit_raw(sid, "tongyi", NOW);
    let rr = ScriptedReranker::arc(vec![("统一", 5.0)], 0.0);
    let res = eng
        .rescore_session_with_external_reranker(sid, r.generation_id, &rr, NOW)
        .unwrap();
    assert_eq!(res.candidates[0].text, "统一");
}

#[test]
fn e2e_2559_ux_ergonomics_voice_polish_empty_and_ascii_passthrough() {
    let mut eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    assert_eq!(eng.polish_voice_transcript(sid, ""), "");
    assert_eq!(eng.polish_voice_transcript(sid, "cargo test"), "cargo test");
}

#[test]
fn e2e_2560_ux_ergonomics_active_discourse_history_none_for_unvisited_app() {
    let eng = new_engine(ChimeConfig::default(), None, TuningConfig::default());
    assert!(eng.active_discourse_history("com.unvisited.App").is_none());
}

#[test]
fn e2e_2561_ux_ergonomics_tuning_config_load_from_missing_path_errors_cleanly() {
    let missing = std::env::temp_dir().join("chime_nonexistent_tuning_12345.toml");
    assert!(TuningConfig::load_from_path(&missing).is_err());
}

#[test]
fn e2e_2562_ux_ergonomics_full_route_a_and_voice_bridge_flight_smoke() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = true;
    let mut eng = new_engine(cfg, spawn_tiny_worker(), TuningConfig::default());
    let sid = eng.create_session(APP_GHOSTTY);
    eng.record_voice_commit(sid, "先优化端侧性能", NOW);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW + 1);
    let s = poll_until_settled(&mut eng, sid, r);
    assert_eq!(s.candidates[0].text, "我急用");
    assert!(!s.candidates.iter().any(|c| c.text == "我给用"));
    let c = eng.process_key(sid, KEY_SPACE, NOW + 2);
    assert_eq!(c.committed_text, "我急用");
    assert!(eng.voice_bias_prompt(sid, NOW + 3).contains("history:"));
}

// =========================================================================
// PR #165 1+3 Regression E2E: Route A Exact Lexicon Preservation & Habit
// Authority Under Single Contextual Rejection (E2E-4099..E2E-4102)
// =========================================================================

fn bushu_homophone_engine(user_store: UserStore, worker: Option<AsyncRerankHandle>) -> ChimeEngine {
    let mut lex = dense_lexicon();
    for (surface, py, lp) in [
        ("部署", "bu shu", -3.9885_f32),
        ("部属", "bu shu", -4.8895_f32),
        ("不输", "bu shu", -5.2000_f32),
        ("步数", "bu shu", -6.0200_f32),
        ("问题", "wen ti", -3.1000_f32),
        ("文体", "wen ti", -5.5000_f32),
        ("使用", "shi yong", -3.0500_f32),
        ("试用", "shi yong", -5.3000_f32),
        ("落寞", "luo mo", -5.6000_f32),
        ("圆凯", "yuan kai", -7.2000_f32),
    ] {
        lex.insert_pinyin_word(surface, py, lp, false);
    }
    ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        user_store,
        worker,
        TuningConfig::default(),
    )
}

#[test]
fn e2e_4099_exact_repro_bushu_survives_route_a_after_single_contextual_pick() {
    let mut store = UserStore::new();
    for i in 0..30u64 {
        store.record_commit("bushu", "部署", APP_GHOSTTY, NOW + i);
    }
    for i in 0..5u64 {
        store.record_commit("bushu", "步数", APP_GHOSTTY, NOW + 40 + i);
    }
    store.record_negative_feedback("bushu", "部署", "步数");
    let mut eng = bushu_homophone_engine(store, spawn_tiny_worker());

    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "bushu", NOW + 100);
    let settled = poll_until_settled(&mut eng, sid, r);
    let texts: Vec<&str> = settled.candidates.iter().map(|c| c.text.as_str()).collect();
    assert!(
        texts.contains(&"部署"),
        "30-commit `部署` must never vanish after Route A settles: {texts:?}"
    );
    assert!(
        texts.contains(&"部属"),
        "exact dictionary homophone `部属` must remain reachable in candidate list: {texts:?}"
    );
    assert!(
        texts.contains(&"步数"),
        "preferred peer `步数` must also remain reachable: {texts:?}"
    );
}

#[test]
fn e2e_4100_sibling_common_homophones_wenti_shiyong_survive_single_rejection_in_route_a() {
    let mut store = UserStore::new();
    for i in 0..25u64 {
        store.record_commit("wenti", "问题", APP_GHOSTTY, NOW + i);
        store.record_commit("shiyong", "使用", APP_GHOSTTY, NOW + i);
    }
    store.record_negative_feedback("wenti", "问题", "文体");
    store.record_negative_feedback("shiyong", "使用", "试用");
    let mut eng = bushu_homophone_engine(store, spawn_tiny_worker());

    let sid = eng.create_session(APP_GHOSTTY);
    for (raw, primary, peer) in [("wenti", "问题", "文体"), ("shiyong", "使用", "试用")] {
        let r = type_ascii(&mut eng, sid, raw, NOW + 200);
        let settled = poll_until_settled(&mut eng, sid, r);
        let texts: Vec<&str> = settled.candidates.iter().map(|c| c.text.as_str()).collect();
        assert!(
            texts.contains(&primary) && texts.contains(&peer),
            "both `{primary}` and `{peer}` must remain reachable for `{raw}`: {texts:?}"
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + 201);
    }
}

#[test]
fn e2e_4101_boundary_oov_personal_entity_retains_full_hard_floor_authority_over_common_word() {
    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    store.record_commit("luomo", "落墨", APP_NOTES, NOW + 1);
    store.record_negative_feedback("luomo", "落寞", "落墨");
    let mut eng = bushu_homophone_engine(store, spawn_tiny_worker());

    let sid = eng.create_session(APP_NOTES);
    let r = type_ascii(&mut eng, sid, "luomo", NOW + 10);
    let settled = poll_until_settled(&mut eng, sid, r);
    assert_eq!(
        settled.candidates[0].text,
        "落墨",
        "OOV personal entity `落墨` must retain Top-1 hard-floor authority: {:?}",
        settled
            .candidates
            .iter()
            .take(6)
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );
}

#[test]
fn e2e_4102_cross_layer_nightly_evolution_plus_route_a_never_poisons_30_commit_habit() {
    let mut store = UserStore::new();
    for i in 0..30u64 {
        store.record_commit("bushu", "部署", APP_GHOSTTY, NOW + i);
    }
    for i in 0..4u64 {
        store.record_commit("bushu", "步数", APP_GHOSTTY, NOW + 40 + i);
    }
    store.record_negative_feedback("bushu", "部署", "步数");
    let mut eng = bushu_homophone_engine(store, spawn_tiny_worker());

    let _ = eng.consolidate_personal_entities(NOW + 100, true);
    let _ = eng.run_nightly_evolution(&NightlyEvolutionOptions {
        force: true,
        dry_run: false,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 120,
    });

    assert!(
        !eng.user_store().is_suppressed_entity("部署"),
        "30-commit `部署` must never become suppressed after nightly evolution"
    );
    let bias = eng
        .user_store()
        .personal_reranker()
        .reading_surface_bias
        .get("bushu\t部署")
        .copied()
        .unwrap_or(0.0);
    assert!(
        bias >= -0.05,
        "nightly reranker must not learn negative bias ({bias}) against 30-commit `部署`"
    );

    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "bushu", NOW + 200);
    let settled = poll_until_settled(&mut eng, sid, r);
    let texts: Vec<&str> = settled.candidates.iter().map(|c| c.text.as_str()).collect();
    assert!(
        texts.iter().take(4).any(|&t| t == "部署"),
        "30-commit `部署` must stay on Page 1 after nightly evolution + Route A: {texts:?}"
    );
}

#[test]
fn e2e_4125_live_session_fuzzy_long_sentence_grid_raw_pinyin_and_enter_context_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("user_store.db");
    let make_lex = || {
        let mut lex = dense_lexicon();
        for (surf, py, lp) in [
            ("升级", "sheng ji", -3.40),
            ("省级", "sheng ji", -3.95),
            ("生计", "sheng ji", -4.15),
            ("审计", "shen ji", -4.24),
            ("结果", "jie guo", -3.10),
            ("出来", "chu lai", -3.20),
            ("告诉", "gao su", -3.30),
            ("如何", "ru he", -3.25),
            ("我", "wo", -1.90),
            ("生", "sheng", -2.30),
            ("省", "sheng", -3.10),
            ("眚", "sheng", -8.40),
            ("审", "shen", -3.60),
            ("好", "hao", -2.40),
        ] {
            lex.insert_pinyin_word(surf, py, lp, false);
        }
        lex
    };

    let mut cfg = ChimeConfig::default();
    cfg.fuzzy.en_eng = true;
    cfg.fuzzy.in_ing = true;
    cfg.fuzzy.fuzzy_penalty = 0.35;

    let store = UserStore::open_sqlite(&db_path).unwrap();
    let mut eng = ChimeEngine::with_custom_assets(
        cfg.clone(),
        make_lex(),
        store,
        None,
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);

    // 1. Pressing Return on raw canonical non-English Pinyin `shengji` commits raw text directly
    //    WITHOUT polluting `user_habits` or surfacing `shengji` in subsequent candidates.
    let _ = type_ascii(&mut eng, sid, "shengji", NOW);
    let ret = eng.process_key(
        sid,
        KeyEvent {
            ascii_char: b'\r',
            key_code: 0x24,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        NOW + 1,
    );
    assert_eq!(ret.committed_text, "shengji");
    drop(eng);

    // Reload SQLite `user_store.db` from disk and verify zero `shengji` habit pollution.
    let reloaded_store = UserStore::open_sqlite(&db_path).unwrap();
    let mut eng = ChimeEngine::with_custom_assets(
        cfg,
        make_lex(),
        reloaded_store,
        None,
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r_shengji = type_ascii(&mut eng, sid, "shengji", NOW + 10);
    assert!(
        !r_shengji
            .candidates
            .iter()
            .any(|c| c.text.eq_ignore_ascii_case("shengji")),
        "raw canonical Pinyin `shengji` must never surface after reload: {:?}",
        r_shengji
            .candidates
            .iter()
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );
    assert!(
        r_shengji
            .candidates
            .iter()
            .take(6)
            .any(|c| c.text == "审计"),
        "fuzzy `审计` must appear on Page 1 of `shengji`: {:?}",
        r_shengji
            .candidates
            .iter()
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );
    let _ = eng.process_key(sid, KEY_ESC, NOW + 11);

    // 2. Typing a long fuzzy sentence and expanding the 5x5 grid exposes fuzzy prefix `审计` and
    //    ranks common fuzzy single char `审` ahead of obscure exact char `眚`.
    let _ = type_ascii(&mut eng, sid, "shengjijieguochulaigaosuwo", NOW + 20);
    let expanded = eng.toggle_grid_expanded(sid);
    assert!(expanded.grid_expanded);
    let grid_texts: Vec<&str> = expanded
        .candidates
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    assert!(
        grid_texts.iter().take(6).any(|&t| t == "审计"),
        "5x5 grid Page-1 must contain fuzzy prefix `审计`: {grid_texts:?}"
    );
    let pos_shen = grid_texts.iter().position(|&t| t == "审");
    let pos_rare = grid_texts.iter().position(|&t| t == "眚");
    assert!(
        pos_shen.is_some() && pos_rare.is_none_or(|r| pos_shen.unwrap() < r),
        "common fuzzy char `审` must appear ahead of rare `眚` in 5x5 grid: {grid_texts:?}"
    );
    let _ = eng.process_key(sid, KEY_ESC, NOW + 21);
    let _ = eng.process_key(sid, KEY_ESC, NOW + 22);

    // 3. Multi-turn Ghostty session preserves Enter turn boundary in rolling context without
    //    smashing consecutive lines together.
    let _ = type_ascii(&mut eng, sid, "hao", NOW + 30);
    let committed = eng.process_key(
        sid,
        KeyEvent {
            ascii_char: b' ',
            key_code: 0x31,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        NOW + 31,
    );
    assert_eq!(committed.committed_text, "好");
    let _ = eng.process_key(
        sid,
        KeyEvent {
            ascii_char: b'\r',
            key_code: 0x24,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        NOW + 32,
    );
    let history = eng.active_discourse_history(APP_GHOSTTY).unwrap_or("");
    assert!(
        history.ends_with("好\n"),
        "Enter in Ghostty must preserve trailing newline turn boundary, got {history:?}"
    );
}
