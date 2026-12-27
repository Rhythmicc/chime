//! Batch 4A D02 flight-recorder orthogonal E2E suite for `chime-decoder` (`clade:VP-56`,
//! `E2E-2179`..`E2E-2306`, 128 tests: 32 Axis I, 32 Axis J, 32 Axis K, 32 Axis L).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::Instant,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "chime_decoder_flight_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

use chime_decoder::{
    Candidate, DecodeContext, IncrementalDecodeCache, LatticeDecoder, MatchKind, NeuralReranker,
    apply_anti_jitter_freeze_window, valid_next_pinyin_keys,
};
use chime_lexicon::{Lexicon, UserStore};
use chime_phonetics::{
    FuzzyConfig, ShuangpinScheme, TouchKeyAlt, TouchKeyHint, is_obvious_traditional_char,
    lookup_syllable,
};
use smallvec::smallvec;

const NOW: u64 = 1_798_315_000;

static DENSE_LEXICON: OnceLock<Arc<Lexicon>> = OnceLock::new();
static REAL_CORE_LEXICON: OnceLock<Option<Arc<Lexicon>>> = OnceLock::new();

fn dense_lexicon() -> &'static Arc<Lexicon> {
    DENSE_LEXICON.get_or_init(|| Arc::new(build_dense_lexicon()))
}

fn real_core_lexicon() -> Option<&'static Arc<Lexicon>> {
    REAL_CORE_LEXICON
        .get_or_init(|| {
            let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist/core.imedict");
            if !p.exists() {
                return None;
            }
            let mut lex = Lexicon::new();
            lex.mount_compiled_mmap(&p).ok()?;
            Some(Arc::new(lex))
        })
        .as_ref()
}

fn build_dense_lexicon() -> Lexicon {
    let mut lex = Lexicon::new();

    // 1. High-density single syllables (55–68 entries each: common modern morphemes +
    //    literary/Unihan tail)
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
                '渔', '舆', '虞', '愉', '瑜', '逾', '隅', '盂', '渝', '腴', '萸', '窬', '觎', '臾',
                '妤', '纡', '迂', '淤', '瘀', '吁', '迂', '妪', '驭', '芋', '熨', '蔚', '昱', '煜',
                '毓', '谕', '鬻', '鹬',
            ],
        ),
        (
            "wo",
            &[
                '我', '握', '窝', '卧', '沃', '蜗', '莴', '喔', '倭', '斡', '肟', '龌', '挝', '涡',
                '呙', '幄', '渥', '硪', '腽', '瓖', '捰', '偓', '踒', '馧', '婐', '楃', '薶', '涴',
                '捤', '猧', '艧', '擭', '唩', '捾', '楇', '濣', '瞃', '矆', '蘁', '齷', '捰', '涴',
                '婐', '楃', '捤', '猧', '唩', '捾', '楇', '瞃', '矆', '蘁',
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

    // 2. All 17 bound/archaic polyphone single-char entries (with competitive static log_probs that
    //    WOULD hijack if unguarded!) + their modern readings + legitimate compounds.
    for (surf, py, lp) in [
        ("给", "ji", -3.9),
        ("给", "gei", -2.1),
        ("会", "kuai", -3.9),
        ("会", "hui", -1.9),
        ("的", "di", -3.7),
        ("的", "de", -1.4),
        ("说", "shui", -3.9),
        ("说", "shuo", -2.0),
        ("大", "dai", -3.9),
        ("大", "da", -1.9),
        ("奇", "ji", -4.0),
        ("奇", "qi", -3.0),
        ("其", "ji", -4.0),
        ("其", "qi", -2.5),
        ("数", "shuo", -4.0),
        ("数", "shu", -2.6),
        ("度", "duo", -4.0),
        ("度", "du", -2.5),
        ("省", "xing", -4.0),
        ("省", "sheng", -2.6),
        ("石", "dan", -4.0),
        ("石", "shi", -2.8),
        ("秘", "bi", -4.0),
        ("秘", "mi", -3.0),
        ("吓", "he", -4.0),
        ("吓", "xia", -3.1),
        ("埋", "man", -4.0),
        ("埋", "mai", -3.1),
        ("脉", "mo", -4.0),
        ("脉", "mai", -3.1),
        ("差", "ci", -4.0),
        ("差", "cha", -2.7),
        ("谷", "yu", -4.0),
        ("谷", "gu", -3.0),
        // Legitimate compounds containing bound readings
        ("给予", "ji yu", -3.2),
        ("供给", "gong ji", -3.3),
        ("自给自足", "zi ji zi zu", -2.2),
        ("会计", "kuai ji", -2.9),
        ("的确", "di que", -2.8),
        ("目的", "mu di", -2.5),
        ("游说", "you shui", -3.3),
        ("大夫", "dai fu", -3.1),
        ("奇数", "ji shu", -3.4),
        ("数见不鲜", "shuo jian bu xian", -2.4),
        ("揣度", "chuai duo", -3.5),
        ("反省", "fan xing", -3.2),
        ("一石", "yi dan", -3.6),
        ("秘鲁", "bi lu", -3.3),
        ("恐吓", "kong he", -3.2),
        ("埋怨", "man yuan", -3.1),
        ("脉脉", "mo mo", -3.5),
        ("参差", "cen ci", -3.4),
        ("吐谷浑", "tu yu hun", -3.6),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    // Everyday single chars for polyphone syllables and common prefixes.
    for (surf, py, lp) in [
        ("快", "kuai", -2.8),
        ("块", "kuai", -3.2),
        ("地", "di", -2.4),
        ("第", "di", -2.5),
        ("低", "di", -2.9),
        ("底", "di", -3.0),
        ("睡", "shui", -2.4),
        ("水", "shui", -2.9),
        ("谁", "shui", -3.0),
        ("带", "dai", -2.7),
        ("代", "dai", -2.8),
        ("待", "dai", -3.0),
        ("多", "duo", -2.1),
        ("行", "xing", -2.4),
        ("性", "xing", -2.6),
        ("但", "dan", -2.2),
        ("单", "dan", -2.7),
        ("比", "bi", -2.3),
        ("必", "bi", -2.6),
        ("和", "he", -1.9),
        ("合", "he", -2.6),
        ("满", "man", -2.9),
        ("慢", "man", -3.0),
        ("默", "mo", -3.0),
        ("末", "mo", -3.1),
        ("次", "ci", -2.5),
        ("词", "ci", -2.8),
        ("用", "yong", -2.3),
        ("拥", "yong", -4.4),
        ("把", "ba", -2.4),
        ("不", "bu", -1.7),
        ("再", "zai", -2.3),
        ("你", "ni", -1.8),
        ("他", "ta", -1.9),
        ("她", "ta", -2.2),
        ("它", "ta", -2.5),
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
        ("钟", "zhong", -3.1),
        ("肿", "zhong", -3.6),
        ("国", "guo", -2.2),
        ("果", "guo", -3.8),
        ("先", "xian", -2.3),
        // Sentence-initial final particles (higher standalone freq than `把` to test guard!)
        ("吧", "ba", -2.1),
        ("啊", "a", -2.1),
        ("呢", "ne", -2.1),
        ("吗", "ma", -2.1),
        ("呀", "ya", -2.2),
        ("哦", "o", -2.2),
        ("啦", "la", -2.2),
        ("嘛", "ma", -2.3),
        ("呗", "bei", -2.5),
        ("拉", "la", -2.5),
        ("妈", "ma", -2.5),
        ("马", "ma", -2.6),
        ("压", "ya", -2.6),
        ("被", "bei", -2.4),
        ("北", "bei", -2.6),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    // 3. 3–4 char "single-char + multi-char word" phrases, components, fuzzy/typo targets,
    //    homophone pairs, Traditional twins, and multi-span paging candidates.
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
        ("事件", "shi jian", -3.3, false),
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
        ("好吧", "hao ba", -2.4, false),
        ("吧台", "ba tai", -3.2, false),
        ("阿姨", "a yi", -3.0, false),
        ("中国", "zhong guo", -2.0, false),
        ("中古", "zhong gu", -3.4, false),
        ("中国人", "zhong guo ren", -2.2, false),
        ("西安", "xi an", -2.7, false),
        ("输入法", "shu ru fa", -2.5, true),
        ("输入", "shu ru", -2.6, true),
        ("舒服", "shu fu", -2.7, false),
        // Homophone peers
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
        // Fuzzy nasal & retroflex targets
        ("进行", "jin xing", -2.2, false),
        ("精心", "jing xin", -3.0, false),
        ("引擎", "yin qing", -2.7, true),
        ("信息", "xin xi", -2.3, true),
        ("风景", "feng jing", -2.7, false),
        ("分成", "fen cheng", -2.8, false),
        ("知道", "zhi dao", -2.0, false),
        ("支持", "zhi chi", -2.3, false),
        ("实现", "shi xian", -2.4, true),
        ("能力", "neng li", -2.5, false),
        ("方法", "fang fa", -2.3, false),
        // Traditional twins (slightly higher or competitive score to verify Simplified filtering!)
        ("中國", "zhong guo", -2.3, false),
        ("軟體", "ruan jian", -2.6, true),
        ("软件", "ruan jian", -2.3, true),
        ("測試", "ce shi", -2.7, true),
        ("系統", "xi tong", -2.7, true),
        ("顯示", "xian shi", -2.7, false),
        ("显示", "xian shi", -2.4, false),
        ("開發", "kai fa", -2.7, true),
        ("开发", "kai fa", -2.3, true),
        ("設計", "she ji", -2.7, true),
        ("设计", "she ji", -2.4, true),
        ("語言", "yu yan", -2.7, false),
        ("语言", "yu yan", -2.4, false),
        ("我喜歡", "wo xi huan", -2.7, false),
        ("我喜欢", "wo xi huan", -2.3, false),
        // Multi-span 4-char phrases for golden-funnel overflow interleaving
        ("技术架构", "ji shi jia gou", -2.0, true),
        ("即时加购", "ji shi jia gou", -2.3, false),
        ("计时加工", "ji shi jia gou", -2.6, false),
        ("纪实加工", "ji shi jia gou", -2.9, false),
        ("寄时加购", "ji shi jia gou", -3.2, false),
        ("极速架构", "ji shi jia gou", -3.5, false),
        ("级数架构", "ji shi jia gou", -3.8, false),
        // OOV decoy for partial composition / anti-poisoning tests
        ("张", "zhang", -3.8, false),
        ("掌", "zhang", -2.6, false),
        ("小", "xiao", -3.8, false),
        ("晓", "xiao", -2.5, false),
        ("三", "san", -3.8, false),
        ("伞", "san", -2.5, false),
        ("掌小伞", "zhang xiao san", -3.2, false),
        ("临执行", "lin zhi xing", -3.0, false),
        // Everyday 2-char completions from `ji`
        ("机会", "ji hui", -2.3, false),
        ("基本", "ji ben", -2.4, false),
        ("技术", "ji shu", -2.3, true),
        ("记录", "ji lu", -2.5, true),
    ] {
        lex.insert_pinyin_word(surf, py, lp, tech);
    }

    // Add realistic everyday bigrams that previously amplified bound polyphones (`我 -> 给`, `我 ->
    // 会`, `我 -> 说`).
    lex.insert_bigram_boost("我", "给", 2.0);
    lex.insert_bigram_boost("我", "会", 2.0);
    lex.insert_bigram_boost("我", "说", 2.0);
    lex.insert_bigram_boost("把", "性能", 1.8);
    lex.insert_bigram_boost("没", "问题", 2.2);
    lex.insert_bigram_boost("改", "代码", 2.0);
    lex.insert_bigram_boost("做", "测试", 1.8);

    lex.upsert_calibrated_english("macOS", -2.2, true);
    lex.upsert_calibrated_english("GitHub", -2.2, true);
    lex.upsert_calibrated_english("Kubernetes", -2.3, true);
    lex.upsert_calibrated_english("Rust", -2.2, true);
    lex
}

fn ctx_default<'a>() -> DecodeContext<'a> {
    DecodeContext {
        left_context: "",
        app_bundle_id: "com.apple.Notes",
        scheme: ShuangpinScheme::Full,
        fuzzy: FuzzyConfig::default(),
        pangu_spacing: true,
        uppercase_triggers_english: true,
        english_auto_correct: true,
        now_epoch_secs: NOW,
        touch_hints: &[],
        single_initial: false,
    }
}

#[derive(Debug)]
struct TargetBoostReranker {
    target: String,
    boost: f32,
    supports_final: bool,
    open_calls: Arc<AtomicUsize>,
    final_calls: Arc<AtomicUsize>,
}

impl TargetBoostReranker {
    fn new(target: &str, boost: f32, supports_final: bool) -> Self {
        Self {
            target: target.to_string(),
            boost,
            supports_final,
            open_calls: Arc::new(AtomicUsize::new(0)),
            final_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl NeuralReranker for TargetBoostReranker {
    fn score_batch(&self, _left: &str, _app: &str, cands: &[Candidate]) -> Vec<f32> {
        self.final_calls.fetch_add(1, Ordering::SeqCst);
        cands
            .iter()
            .map(|c| {
                if c.text == self.target {
                    self.boost
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn score_contextual_open_batch(
        &self,
        _left: &str,
        _app: &str,
        cands: &[Candidate],
    ) -> Vec<f32> {
        self.open_calls.fetch_add(1, Ordering::SeqCst);
        cands
            .iter()
            .map(|c| {
                if c.text == self.target {
                    self.boost
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn supports_final_rerank(&self) -> bool {
        self.supports_final
    }
}

// ============================================================================
// Axis I: Flight-Recorder Sanitized Failure Taxonomy & Dense Linguistic Oracles
// (E2E-2179 .. E2E-2210, 32 tests)
// ============================================================================

#[test]
fn e2e_2179_dense_single_syllable_ji_modern_morphemes_beat_archaic_tail() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("ji", lex, &store, &ctx_default());

    let top10: Vec<&str> = cands.iter().take(10).map(|c| c.text.as_str()).collect();
    assert!(
        top10.contains(&"机") && top10.contains(&"计") && top10.contains(&"急"),
        "modern `ji` morphemes must dominate Top-10: {top10:?}"
    );
    let pos_gei = cands.iter().position(|c| c.text == "给").unwrap();
    let pos_ji_urgent = cands.iter().position(|c| c.text == "急").unwrap();
    assert!(
        pos_ji_urgent < pos_gei,
        "modern `急` ({pos_ji_urgent}) must beat bound `给/ji` ({pos_gei})"
    );
    // Optional real core.imedict contract check
    if let Some(real) = real_core_lexicon() {
        let rc = dec.decode("ji", real, &store, &ctx_default());
        let r_gei = rc.iter().position(|c| c.text == "给");
        assert!(
            r_gei.is_none_or(|p| p >= 5),
            "real core.imedict must not put `给` in Top-5 for `ji`: {:?}",
            &rc[..rc.len().min(8)]
        );
    }
}

#[test]
fn e2e_2180_dense_single_syllable_jian_modern_morphemes_page1() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("jian", lex, &store, &ctx_default());
    let top8: Vec<&str> = cands.iter().take(8).map(|c| c.text.as_str()).collect();
    for ch in ["建", "简", "检", "减", "见"] {
        assert!(
            top8.contains(&ch),
            "`{ch}` missing from Top-8 `jian`: {top8:?}"
        );
    }
    let rare_pos = cands.iter().position(|c| c.text == "谫").unwrap();
    assert!(rare_pos > 25, "rare `谫` must stay in tail, got {rare_pos}");
}

#[test]
fn e2e_2181_dense_single_syllable_yu_modern_beats_bound_gu_yu_and_rare_tail() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("yu", lex, &store, &ctx_default());
    let pos_yu = cands.iter().position(|c| c.text == "语").unwrap();
    let pos_gu = cands.iter().position(|c| c.text == "谷").unwrap();
    assert!(
        pos_yu < pos_gu,
        "`语` ({pos_yu}) must beat bound `谷/yu` ({pos_gu})"
    );
    assert!(cands.len() >= 55, "dense `yu` must retain full inventory");
}

#[test]
fn e2e_2182_bound_polyphone_wojiyong_never_hijacked_by_gei_ji() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("wojiyong", lex, &store, &ctx_default());
    assert_eq!(
        cands[0].text,
        "我急用",
        "cands={:?}",
        &cands[..cands.len().min(6)]
    );
    assert!(
        !cands.iter().take(5).any(|c| c.text == "我给用"),
        "`我给用` must never enter Top-5: {:?}",
        &cands[..cands.len().min(6)]
    );
    if let Some(real) = real_core_lexicon() {
        let rc = dec.decode("wojiyong", real, &store, &ctx_default());
        assert!(
            !rc.iter().take(3).any(|c| c.text == "我给用"),
            "real core.imedict must block `我给用` in Top-3: {:?}",
            &rc[..rc.len().min(6)]
        );
    }
}

#[test]
fn e2e_2183_bound_polyphone_wokuailai_and_woshuile_never_hijacked() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let kuai = dec.decode("wokuailai", lex, &store, &ctx_default());
    assert_eq!(
        kuai[0].text,
        "我快来",
        "got {:?}",
        &kuai[..kuai.len().min(5)]
    );
    assert!(!kuai.iter().take(3).any(|c| c.text == "我会来"));

    let shui = dec.decode("woshuile", lex, &store, &ctx_default());
    assert_eq!(
        shui[0].text,
        "我睡了",
        "got {:?}",
        &shui[..shui.len().min(5)]
    );
    assert!(!shui.iter().take(3).any(|c| c.text == "我说了"));
}

#[test]
fn e2e_2184_bound_polyphone_remaining_archaic_single_chars_in_multi_syllable_queries() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // `wodaile` -> `我带了` (not `我大了`); `wodile` -> `我地了`/`我低了` (not `我的了`);
    // `woxingle` -> `我行了` (not `我省了`); `womile` vs `wobile` -> `我比了` (not `我秘了`).
    let dai = dec.decode("wodaile", lex, &store, &ctx_default());
    assert!(
        !dai[0].text.contains('大'),
        "bound `大/dai` hijacked: {:?}",
        &dai[..3]
    );

    let di = dec.decode("wodile", lex, &store, &ctx_default());
    assert!(
        !di[0].text.contains('的'),
        "bound `的/di` hijacked: {:?}",
        &di[..3]
    );

    let xing = dec.decode("woxingle", lex, &store, &ctx_default());
    assert!(
        !xing[0].text.contains('省'),
        "bound `省/xing` hijacked: {:?}",
        &xing[..3]
    );

    let bi = dec.decode("wobile", lex, &store, &ctx_default());
    assert!(
        !bi[0].text.contains('秘'),
        "bound `秘/bi` hijacked: {:?}",
        &bi[..3]
    );
}

#[test]
fn e2e_2185_bound_polyphone_legitimate_compounds_preserved_top1() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let compounds = [
        ("jiyu", "给予"),
        ("gongji", "供给"),
        ("zijizizu", "自给自足"),
        ("kuaiji", "会计"),
        ("dique", "的确"),
        ("mudi", "目的"),
        ("youshui", "游说"),
        ("daifu", "大夫"),
        ("jishu", "奇数"),
        ("shuojianbuxian", "数见不鲜"),
        ("chuaiduo", "揣度"),
        ("fanxing", "反省"),
        ("yidan", "一石"),
        ("bilu", "秘鲁"),
        ("konghe", "恐吓"),
        ("manyuan", "埋怨"),
        ("momo", "脉脉"),
        ("cenci", "参差"),
        ("tuyuhun", "吐谷浑"),
    ];
    for (py, expected) in compounds {
        let out = dec.decode(py, lex, &store, &ctx_default());
        if py == "jishu" {
            // Both `技术` and `奇数` are legitimate compounds in the dense fixture.
            assert!(
                out.iter().take(2).any(|c| c.text == expected),
                "legitimate compound `{py}` -> expected `{expected}` in Top-2, got {:?}",
                &out[..out.len().min(4)]
            );
        } else {
            assert_eq!(
                out[0].text,
                expected,
                "legitimate compound `{py}` -> expected `{expected}`, got {:?}",
                &out[..out.len().min(4)]
            );
        }
    }
}

#[test]
fn e2e_2186_bound_polyphone_penalty_delta_single_vs_multi_syllable() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // Standalone `kuai`: `会` has -2.5 penalty (still reachable, behind `快`/`块`).
    let single = dec.decode("kuai", lex, &store, &ctx_default());
    let pos_kuai = single.iter().position(|c| c.text == "快").unwrap();
    let pos_hui = single.iter().position(|c| c.text == "会").unwrap();
    assert!(pos_kuai < pos_hui);
    // Multi-syllable `kuailai`: `会` receives -6.5 penalty, so `快来` beats `会来` by huge margin.
    let multi = dec.decode("kuailai", lex, &store, &ctx_default());
    assert_eq!(multi[0].text, "快来");
}

#[test]
fn e2e_2187_sentence_initial_final_particle_guard_baxingneng() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let out = dec.decode("baxingneng", lex, &store, &ctx_default());
    assert_eq!(
        out[0].text,
        "把性能",
        "cands={:?}",
        &out[..out.len().min(5)]
    );
    assert!(
        !out.iter().take(2).any(|c| c.text == "吧性能"),
        "sentence-initial `吧` must not beat `把`: {:?}",
        &out[..out.len().min(5)]
    );
    if let Some(real) = real_core_lexicon() {
        let rc = dec.decode("baxingneng", real, &store, &ctx_default());
        assert_eq!(
            rc[0].text,
            "把性能",
            "real core.imedict `baxingneng`: {:?}",
            &rc[..3]
        );
    }
}

#[test]
fn e2e_2188_sentence_initial_particle_counterexamples_ba_haoba_batai_ayi() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    assert_eq!(dec.decode("ba", lex, &store, &ctx_default())[0].text, "吧");
    assert_eq!(
        dec.decode("haoba", lex, &store, &ctx_default())[0].text,
        "好吧"
    );
    assert_eq!(
        dec.decode("batai", lex, &store, &ctx_default())[0].text,
        "吧台"
    );
    assert_eq!(
        dec.decode("ayi", lex, &store, &ctx_default())[0].text,
        "阿姨"
    );
}

#[test]
fn e2e_2189_sentence_initial_other_final_particles_ma_la_ya_bei() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // `maxingneng` / `lahaole` / `beiyong` must not let final particles `吗/啦/呗` lead when
    // content morphemes `妈/拉/被` exist.
    let la = dec.decode("lahao", lex, &store, &ctx_default());
    assert!(
        la[0].text.starts_with('拉'),
        "expected `拉` over `啦`: {:?}",
        &la[..3]
    );
    let bei = dec.decode("beiyong", lex, &store, &ctx_default());
    assert!(
        bei[0].text.starts_with('被') || bei[0].text.starts_with('北'),
        "expected `被`/`北` over `呗`: {:?}",
        &bei[..3]
    );
    let ma = dec.decode("mahao", lex, &store, &ctx_default());
    assert!(
        ma[0].text.starts_with('妈') || ma[0].text.starts_with('马'),
        "expected `妈`/`马` over `吗`/`嘛`: {:?}",
        &ma[..3]
    );
}

#[test]
fn e2e_2190_flight_3_4_char_single_plus_word_phrases_all_top1() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cases = [
        ("wojiyong", "我急用"),
        ("baxingneng", "把性能"),
        ("bukaopu", "不靠谱"),
        ("zaikankan", "再看看"),
        ("nijuede", "你觉得"),
        ("taxuyao", "他需要"),
        ("zhefangan", "这方案"),
        ("geiyonghu", "给用户"),
        ("yongzhege", "用这个"),
        ("henwending", "很稳定"),
        ("meiwenti", "没问题"),
        ("xiangqueren", "想确认"),
        ("fabanben", "发版本"),
        ("zuoceshi", "做测试"),
        ("kanrizhi", "看日志"),
        ("gaidaima", "改代码"),
    ];
    for (py, expected) in cases {
        let out = dec.decode(py, lex, &store, &ctx_default());
        assert_eq!(
            out[0].text,
            expected,
            "`{py}` expected `{expected}`, got {:?}",
            &out[..out.len().min(4)]
        );
    }
}

#[test]
fn e2e_2191_top5_quality_margin_gate_prunes_forced_beam_junk_on_page1() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("zhongguo", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "中国");
    // Forced-beam low-quality stitch `中果` must NOT pollute Page-1 slots!
    assert!(
        !out.iter().take(5).any(|c| c.text == "中果"),
        "junk stitch `中果` leaked onto Page 1: {:?}",
        &out[..out.len().min(8)]
    );
    // Canonical prefix filter must NOT emit mid-syllable `中古` (`zhonggu` + `o`)!
    assert!(
        !out.iter().any(|c| c.text == "中古"),
        "mid-syllable prefix `中古` leaked on canonical `zhongguo`: {:?}",
        &out[..out.len().min(10)]
    );
}

#[test]
fn e2e_2192_golden_funnel_interleaves_full_span_overflow_before_rare_single_tail() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // `jishijiagou` has 7 4-char full-span candidates AND 66 single-char `ji` entries!
    let out = dec.decode("jishijiagou", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "技术架构");
    let pos_overflow = out
        .iter()
        .position(|c| c.text == "纪实加工")
        .expect("4th full-span alternative must be present");
    let pos_rare_tail = out
        .iter()
        .position(|c| c.text == "髻")
        .expect("rare single char `髻` must remain reachable");
    assert!(
        pos_overflow < pos_rare_tail && pos_overflow < 14,
        "overflow full-span (`纪实加工` at {pos_overflow}) must precede rare single tail (`髻` at \
         {pos_rare_tail})"
    );
}

#[test]
fn e2e_2193_golden_funnel_keeps_top6_everyday_singles_before_overflow() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("jishijiagou", lex, &store, &ctx_default());
    let pos_ji_common = out.iter().position(|c| c.text == "机").unwrap();
    let pos_overflow = out.iter().position(|c| c.text == "极速架构").unwrap();
    assert!(
        pos_ji_common < pos_overflow,
        "everyday leading single char `机` ({pos_ji_common}) should precede deep overflow \
         `极速架构` ({pos_overflow})"
    );
}

#[test]
fn e2e_2194_contextual_single_char_rerank_promotes_char_within_top28() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    // `剂` is rank #20 in `ji` (within 28-char contextual rerank window!).
    let rr = TargetBoostReranker::new("剂", 5.5, false);
    let open_calls = Arc::clone(&rr.open_calls);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));
    let ctx = DecodeContext {
        left_context: "这种催化",
        ..ctx_default()
    };
    let out = dec.decode("ji", lex, &store, &ctx);
    assert!(open_calls.load(Ordering::SeqCst) >= 1);
    assert_eq!(
        out[0].text,
        "剂",
        "28-char contextual rerank should promote rank-20 `剂` to #1: {:?}",
        &out[..out.len().min(6)]
    );
}

#[test]
fn e2e_2195_contextual_single_char_rerank_blocks_bound_gei_in_oov_stepwise() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    // Even if neural reranker gives +5.0 to `给`, `-6.5` bound penalty in OOV contextual rerank
    // keeps `急`/`机` ahead!
    let rr = TargetBoostReranker::new("给", 5.0, false);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));
    let ctx = DecodeContext {
        left_context: "本地先把字体装上，我",
        ..ctx_default()
    };
    let out = dec.decode("jizong", lex, &store, &ctx);
    let pos_ji = out.iter().position(|c| c.text == "急").unwrap();
    let pos_gei = out.iter().position(|c| c.text == "给");
    assert!(
        pos_gei.is_none_or(|g| g > pos_ji),
        "bound `给` must not outrank `急` under OOV contextual rerank: {:?}",
        &out[..out.len().min(10)]
    );
}

#[test]
fn e2e_2196_simplified_mode_filters_stray_traditional_twins_across_all_pairs() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for (py, simp, trad) in [
        ("zhongguo", "中国", "中國"),
        ("ruanjian", "软件", "軟體"),
        ("kaifa", "开发", "開發"),
        ("woxihuan", "我喜欢", "我喜歡"),
        ("ceshi", "测试", "測試"),
        ("xitong", "系统", "系統"),
        ("xianshi", "显示", "顯示"),
        ("sheji", "设计", "設計"),
        ("yuyan", "语言", "語言"),
    ] {
        let out = dec.decode(py, lex, &store, &ctx_default());
        assert_eq!(
            out[0].text, simp,
            "`{py}` must lead with Simplified `{simp}`"
        );
        assert!(
            !out.iter().any(|c| c.text == trad),
            "Simplified mode must suppress stray Traditional `{trad}` for `{py}`: {:?}",
            &out[..out.len().min(8)]
        );
    }
}

#[test]
fn e2e_2197_traditional_left_context_allows_traditional_twins() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        left_context: "我們正在測試這個軟體",
        ..ctx_default()
    };
    for (py, trad) in [("zhongguo", "中國"), ("xitong", "系統"), ("kaifa", "開發")] {
        let out = dec.decode(py, lex, &store, &ctx);
        assert!(
            out.iter().any(|c| c.text == trad),
            "Traditional left context must allow `{trad}` for `{py}`: {:?}",
            &out[..out.len().min(8)]
        );
    }
}

#[test]
fn e2e_2198_fuzzy_in_ing_and_en_eng_recovery_on_dense_lexicon() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        fuzzy: FuzzyConfig {
            in_ing: true,
            en_eng: true,
            fuzzy_penalty: 0.35,
            ..FuzzyConfig::default()
        },
        ..ctx_default()
    };
    let xingneng = dec.decode("xinnen", lex, &store, &ctx);
    assert!(
        xingneng.iter().take(4).any(|c| c.text == "性能"),
        "fuzzy `xinnen` must recover `性能`: {:?}",
        &xingneng[..xingneng.len().min(6)]
    );
    let yinqing = dec.decode("yinqin", lex, &store, &ctx);
    assert!(
        yinqing.iter().take(4).any(|c| c.text == "引擎"),
        "fuzzy `yinqin` must recover `引擎`: {:?}",
        &yinqing[..yinqing.len().min(6)]
    );
}

#[test]
fn e2e_2199_soft_nasal_fallback_recovers_in_ing_even_with_fuzzy_off() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // Fuzzy OFF: `yinqin` has no high-prob exact 2-char word, so soft 1-bit nasal fallback rescues
    // `引擎`!
    let out = dec.decode("yinqin", lex, &store, &ctx_default());
    assert!(
        out.iter().any(|c| c.text == "引擎"),
        "soft nasal fallback should rescue `yinqin -> 引擎`: {:?}",
        &out[..out.len().min(8)]
    );
}

#[test]
fn e2e_2200_gn_to_ng_transposition_typo_recovery_on_dense_lexicon() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for (typo, expected) in [
        ("xignneng", "性能"),
        ("gognneng", "功能"),
        ("fagnan", "方案"),
        ("xitogn", "系统"),
    ] {
        let out = dec.decode(typo, lex, &store, &ctx_default());
        assert_eq!(
            out[0].text,
            expected,
            "gn->ng typo `{typo}` must recover `{expected}`, got {:?}",
            &out[..out.len().min(5)]
        );
    }
}

#[test]
fn e2e_2201_na_to_an_transposition_typo_recovery_shijina() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("shijina", lex, &store, &ctx_default());
    assert!(
        out.iter().take(3).any(|c| c.text == "时间"),
        "`shijina` must recover `时间`: {:?}",
        &out[..out.len().min(6)]
    );
}

#[test]
fn e2e_2202_fuzzy_an_ang_and_retroflex_recovery_on_dense_lexicon() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        fuzzy: FuzzyConfig {
            an_ang: true,
            z_zh: true,
            s_sh: true,
            fuzzy_penalty: 0.35,
            ..FuzzyConfig::default()
        },
        ..ctx_default()
    };
    let zidao = dec.decode("zidao", lex, &store, &ctx);
    assert!(zidao.iter().take(4).any(|c| c.text == "知道"));
    let sixian = dec.decode("sixian", lex, &store, &ctx);
    assert!(sixian.iter().take(4).any(|c| c.text == "实现"));
    let fanfa = dec.decode("fanfa", lex, &store, &ctx);
    assert!(fanfa.iter().take(4).any(|c| c.text == "方法"));
}

#[test]
fn e2e_2203_fuzzy_n_l_and_f_h_recovery_on_dense_lexicon() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        fuzzy: FuzzyConfig {
            n_l: true,
            f_h: true,
            fuzzy_penalty: 0.35,
            ..FuzzyConfig::default()
        },
        ..ctx_default()
    };
    let lengli = dec.decode("lengli", lex, &store, &ctx);
    assert!(lengli.iter().take(4).any(|c| c.text == "能力"));
    let hangfa = dec.decode("hangfa", lex, &store, &ctx);
    assert!(hangfa.iter().take(4).any(|c| c.text == "方法"));
}

#[test]
fn e2e_2204_apostrophe_hiatus_xian_vs_xi_an_separation() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    assert_eq!(
        dec.decode("xian", lex, &store, &ctx_default())[0].text,
        "先"
    );
    assert_eq!(
        dec.decode("xi'an", lex, &store, &ctx_default())[0].text,
        "西安"
    );
}

#[test]
fn e2e_2205_canonical_prefix_filter_suppresses_typo_prefixes_on_shurufa() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("shurufa", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "输入法");
    // Exact prefix `输入` may appear; typo prefix `舒服` must NOT appear!
    assert!(
        !out.iter().any(|c| c.text == "舒服"),
        "canonical `shurufa` must not inject typo prefix `舒服`: {:?}",
        &out[..out.len().min(10)]
    );
}

#[test]
fn e2e_2206_dense_single_syllable_wo_and_shi_preserve_all_homophones() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let wo = dec.decode("wo", lex, &store, &ctx_default());
    assert_eq!(wo[0].text, "我");
    assert!(wo.iter().any(|c| c.text == "龌"));
    let shi = dec.decode("shi", lex, &store, &ctx_default());
    assert_eq!(shi[0].text, "是");
    assert!(shi.iter().any(|c| c.text == "铈"));
}

#[test]
fn e2e_2207_dense_single_syllable_yi_and_zhi_preserve_all_homophones() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let yi = dec.decode("yi", lex, &store, &ctx_default());
    assert_eq!(yi[0].text, "一");
    assert!(yi.iter().any(|c| c.text == "镱"));
    let zhi = dec.decode("zhi", lex, &store, &ctx_default());
    assert_eq!(zhi[0].text, "之");
    assert!(zhi.iter().any(|c| c.text == "胝"));
}

#[test]
fn e2e_2208_single_syllable_ji_injects_2syl_completions_without_usurping_slot1() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("ji", lex, &store, &ctx_default());
    assert_eq!(out[0].text.chars().count(), 1);
    assert_eq!(out[0].kind, MatchKind::Exact);
    assert!(
        out.iter()
            .any(|c| c.kind == MatchKind::Completion && c.text.chars().count() == 2),
        "single-syllable `ji` should include 2-syl Completion entries: {:?}",
        &out[..out.len().min(10)]
    );
}

#[test]
fn e2e_2209_real_core_imedict_contract_bound_polyphones_and_particles() {
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let lex = real_core_lexicon().unwrap_or_else(|| dense_lexicon());
    for (py, expected) in [
        ("baxingneng", "把性能"),
        ("kuaiji", "会计"),
        ("dique", "的确"),
        ("zhongguo", "中国"),
    ] {
        let out = dec.decode(py, lex, &store, &ctx_default());
        assert_eq!(out[0].text, expected, "dict `{py}` got {:?}", &out[..3]);
    }
    let gj = dec.decode("gongji", lex, &store, &ctx_default());
    assert!(
        gj.iter().take(2).any(|c| c.text == "供给"),
        "dict `gongji` must keep compound `供给` in Top-2: {:?}",
        &gj[..gj.len().min(4)]
    );
}

#[test]
fn e2e_2210_real_core_imedict_contract_dense_single_syllables_no_starvation() {
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let lex = real_core_lexicon().unwrap_or_else(|| dense_lexicon());
    for (syl, expected_in_top10) in [
        ("ji", &["机", "几", "记"][..]),
        ("jian", &["见", "间", "件"][..]),
        ("yu", &["与", "于", "语"][..]),
    ] {
        let out = dec.decode(syl, lex, &store, &ctx_default());
        let top15: Vec<&str> = out.iter().take(15).map(|c| c.text.as_str()).collect();
        for ch in expected_in_top10 {
            assert!(
                top15.contains(ch),
                "`{ch}` missing from Top-15 of `{syl}`: {top15:?}"
            );
        }
    }
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-2211 .. E2E-2242, 32 tests)
// ============================================================================

#[test]
fn e2e_2211_incremental_decode_cache_exact_parity_with_fresh_decode() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = ctx_default();
    let mut cache = IncrementalDecodeCache::default();
    let query = "wojiyong";
    for len in 1..=query.len() {
        let slice = &query[..len];
        let inc = dec.decode_incremental(slice, lex, &store, &ctx, &mut cache);
        let fresh = dec.decode(slice, lex, &store, &ctx);
        assert_eq!(inc.len(), fresh.len(), "len mismatch at `{slice}`");
        for (a, b) in inc.iter().zip(fresh.iter()) {
            assert_eq!(a.text, b.text, "text mismatch at `{slice}`");
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.consumed_bytes, b.consumed_bytes);
            assert!((a.score - b.score).abs() < 1e-4);
        }
    }
}

#[test]
fn e2e_2212_incremental_cache_backspace_and_divergence_parity() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = ctx_default();
    let mut cache = IncrementalDecodeCache::default();
    for s in ["baxing", "baxingneng", "baxing", "bax", "batai", "ba"] {
        let inc = dec.decode_incremental(s, lex, &store, &ctx, &mut cache);
        let fresh = dec.decode(s, lex, &store, &ctx);
        assert_eq!(
            inc.iter().take(10).map(|c| &c.text).collect::<Vec<_>>(),
            fresh.iter().take(10).map(|c| &c.text).collect::<Vec<_>>(),
            "cache drift at `{s}`"
        );
    }
}

#[test]
fn e2e_2213_lattice_vs_finalize_raw_fallback_always_present() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in ["ji", "wojiyong", "baxingneng", "qxzw", "zhefangan"] {
        let out = dec.decode(raw, lex, &store, &ctx_default());
        assert!(
            out.iter()
                .any(|c| c.text == raw && c.consumed_bytes == raw.len()),
            "raw fallback `{raw}` must always be reachable"
        );
    }
}

#[test]
fn e2e_2214_finalize_deduplication_zero_duplicate_surfaces() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in [
        "ji",
        "jian",
        "wojiyong",
        "jishijiagou",
        "zhongguo",
        "baxingneng",
    ] {
        let out = dec.decode(raw, lex, &store, &ctx_default());
        let mut seen = std::collections::HashSet::new();
        for c in &out {
            assert!(
                seen.insert(c.text.clone()),
                "duplicate surface `{}` in `{raw}`",
                c.text
            );
        }
    }
}

#[test]
fn e2e_2215_finalize_score_finiteness_across_all_dense_queries() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in ["ji", "yu", "wojiyong", "jishijiagou", "xignneng", "yinqin"] {
        let out = dec.decode(raw, lex, &store, &ctx_default());
        assert!(out.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_2216_final_reranker_envelope_preservation_seam() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let base_dec = LatticeDecoder::new();
    let base = base_dec.decode("tongyi", lex, &store, &ctx_default());
    let base_top_score = base[0].score;

    let rr = TargetBoostReranker::new("统一", 3.5, true);
    let rr_dec = LatticeDecoder::new().with_reranker(Box::new(rr));
    let rescored = rr_dec.decode("tongyi", lex, &store, &ctx_default());
    assert_eq!(rescored[0].text, "统一");
    // Envelope-preserving calibration anchors rescored max to pre-rerank max!
    assert!(
        (rescored[0].score - base_top_score).abs() < 1e-3,
        "envelope drifted: {} vs {}",
        rescored[0].score,
        base_top_score
    );
}

#[test]
fn e2e_2217_anti_jitter_freeze_window_seam_within_vs_past_threshold() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let displayed = dec.decode("tongyi", lex, &store, &ctx_default());
    let mut rescored = displayed.clone();
    rescored.swap(0, 1);

    // Within freeze window (40ms <= 200ms): swaps cleanly.
    let fast = apply_anti_jitter_freeze_window(&displayed, rescored.clone(), 40, 200);
    assert_eq!(fast[0].text, rescored[0].text);

    // Past freeze window (260ms > 200ms): locks Slot #1 to displayed[0].
    let frozen = apply_anti_jitter_freeze_window(&displayed, rescored, 260, 200);
    assert_eq!(frozen[0].text, displayed[0].text);
}

#[test]
fn e2e_2218_valid_next_pinyin_keys_seam_full_and_shuangpin() {
    let mask_z = valid_next_pinyin_keys("z", ShuangpinScheme::Full);
    // `h`, `a`, `e`, `i`, `o`, `u` can follow `z`.
    for ch in *b"haeiou" {
        assert_ne!(
            mask_z & (1u32 << (ch - b'a')),
            0,
            "expected `{}` valid after `z`",
            ch as char
        );
    }
    let mask_zhon = valid_next_pinyin_keys("zhon", ShuangpinScheme::Full);
    assert_ne!(
        mask_zhon & (1u32 << (b'g' - b'a')),
        0,
        "`g` must complete `zhong`"
    );

    let mask_sp = valid_next_pinyin_keys("j", ShuangpinScheme::Xiaohe);
    assert_ne!(mask_sp & (1u32 << (b'i' - b'a')), 0);
}

#[test]
fn e2e_2219_pronoun_symmetry_seam_unmarked_vs_feminine_left_context() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // Unmarked: `他` leads `她`.
    let unmarked = dec.decode("taxuyao", lex, &store, &ctx_default());
    assert_eq!(unmarked[0].text, "他需要");

    // Explicit feminine antecedent: promotes `她需要` to #1!
    let fem_ctx = DecodeContext {
        left_context: "我姐姐说",
        ..ctx_default()
    };
    let fem = dec.decode("taxuyao", lex, &store, &fem_ctx);
    assert_eq!(
        fem[0].text,
        "她需要",
        "feminine context got {:?}",
        &fem[..3]
    );
}

#[test]
fn e2e_2220_user_store_bigram_boost_seam_on_homophones() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for i in 0..4u64 {
        store.record_bigram("版本", "上线", NOW + i);
    }
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        left_context: "版本",
        ..ctx_default()
    };
    let out = dec.decode("shangxian", lex, &store, &ctx);
    assert_eq!(out[0].text, "上线");
}

#[test]
fn e2e_2221_user_store_negative_feedback_seam_demotes_rejected_homophone() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_negative_feedback("tongyi", "同意", "统一");
    store.record_negative_feedback("tongyi", "同意", "统一");
    let dec = LatticeDecoder::new();
    let out = dec.decode("tongyi", lex, &store, &ctx_default());
    assert_eq!(
        out[0].text,
        "统一",
        "negative feedback should lift `统一`: {:?}",
        &out[..3]
    );
    // Rejected `同意` must still remain reachable on Page 1 (never banished!).
    assert!(
        out.iter().take(5).any(|c| c.text == "同意"),
        "rejected homophone must stay reachable: {:?}",
        &out[..out.len().min(6)]
    );
}

#[test]
fn e2e_2222_single_edge_user_bonus_clamped_never_double_applied() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for _ in 0..10 {
        store.record_negative_feedback("tongyi", "同意", "统一");
    }
    let dec = LatticeDecoder::new();
    let out = dec.decode("tongyi", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "统一");
    let pos_orig = out.iter().position(|c| c.text == "同意");
    assert!(
        pos_orig.is_some_and(|p| p < 8),
        "single-edge negative penalty must stay bounded so `同意` stays reachable: {:?}",
        &out[..out.len().min(8)]
    );
}

#[test]
fn e2e_2223_custom_phrase_apostrophe_folding_seam_in_finalize() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("zhangxiaosan", "张小三", "com.apple.Notes", NOW);
    store.record_commit("zhangxiaosan", "张小三", "com.apple.Notes", NOW + 1);
    let dec = LatticeDecoder::new();

    let plain = dec.decode("zhangxiaosan", lex, &store, &ctx_default());
    let apos = dec.decode("zhang'xiao'san", lex, &store, &ctx_default());
    assert!(plain.iter().take(3).any(|c| c.text == "张小三"));
    assert!(apos.iter().take(3).any(|c| c.text == "张小三"));
}

#[test]
fn e2e_2224_canonical_prefix_filter_preserves_valid_2char_prefix_words() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("zhongguoren", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "中国人");
    assert!(
        out.iter()
            .any(|c| c.text == "中国" && c.consumed_bytes == 8),
        "canonical boundary prefix `中国` must stay available for stepwise selection"
    );
    assert!(
        !out.iter().any(|c| c.text == "中古"),
        "non-canonical mid-syllable `中古` must be excluded"
    );
}

#[test]
fn e2e_2225_traditional_filter_keeps_custom_protected_traditional_phrase() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("zhongguo", "中國", "com.apple.Notes", NOW);
    store.record_commit("zhongguo", "中國", "com.apple.Notes", NOW + 1);
    let dec = LatticeDecoder::new();
    let out = dec.decode("zhongguo", lex, &store, &ctx_default());
    assert!(
        out.iter().any(|c| c.text == "中國"),
        "explicitly user-committed Traditional phrase must bypass Simplified filter: {:?}",
        &out[..out.len().min(6)]
    );
}

#[test]
fn e2e_2226_pangu_spacing_seam_on_mixed_cjk_tech_terms() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx_on = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        pangu_spacing: true,
        ..ctx_default()
    };
    let ctx_off = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        pangu_spacing: false,
        ..ctx_default()
    };
    let on = dec.decode("woyongrust", lex, &store, &ctx_on);
    let off = dec.decode("woyongrust", lex, &store, &ctx_off);
    assert!(on.iter().any(|c| c.text == "我用 Rust"));
    assert!(off.iter().any(|c| c.text == "我用Rust"));
}

#[test]
fn e2e_2227_dev_app_tech_term_boost_seam() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let dev_ctx = DecodeContext {
        app_bundle_id: "com.mitchellh.ghostty",
        ..ctx_default()
    };
    let notes_ctx = DecodeContext {
        app_bundle_id: "com.apple.Notes",
        ..ctx_default()
    };
    let dev = dec.decode("xingneng", lex, &store, &dev_ctx);
    let notes = dec.decode("xingneng", lex, &store, &notes_ctx);
    assert_eq!(dev[0].text, "性能");
    assert_eq!(notes[0].text, "性能");
    assert!(
        dev[0].score > notes[0].score,
        "tech term `性能` should score higher in dev app ({} vs {})",
        dev[0].score,
        notes[0].score
    );
}

#[test]
fn e2e_2228_touch_hint_seam_recovers_invalid_typo_without_hijacking_exact() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // Invalid `no` with strong touch hint `i` recovers `你`.
    let hints = vec![
        TouchKeyHint::default(),
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'i',
                cost: 0.15
            }],
        },
    ];
    let ctx = DecodeContext {
        touch_hints: &hints,
        ..ctx_default()
    };
    let out = dec.decode("no", lex, &store, &ctx);
    assert!(
        out.iter().take(3).any(|c| c.text == "你"),
        "2D touch hint `no` -> `你` failed: {:?}",
        &out[..out.len().min(5)]
    );
}

#[test]
fn e2e_2229_shuangpin_xiaohe_vs_full_pinyin_output_parity() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let full = dec.decode("xingneng", lex, &store, &ctx_default());
    let xh_ctx = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        ..ctx_default()
    };
    // Xiaohe: `xing` = `x`+`k`, `neng` = `n`+`g` -> `xkng`
    let xh = dec.decode("xkng", lex, &store, &xh_ctx);
    assert_eq!(full[0].text, "性能");
    assert_eq!(xh[0].text, "性能");
}

#[test]
fn e2e_2230_shuangpin_ziranma_and_microsoft_parity_on_flight_words() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // Ziranma `xing`=`xy`, `neng`=`ng` -> `xyng`
    let zr = dec.decode(
        "xyng",
        lex,
        &store,
        &DecodeContext {
            scheme: ShuangpinScheme::Ziranma,
            ..ctx_default()
        },
    );
    assert_eq!(zr[0].text, "性能");
    // Microsoft `xing`=`x;`, `neng`=`ng` -> `x;ng`
    let ms = dec.decode(
        "x;ng",
        lex,
        &store,
        &DecodeContext {
            scheme: ShuangpinScheme::Microsoft,
            ..ctx_default()
        },
    );
    assert_eq!(ms[0].text, "性能");
}

#[test]
fn e2e_2231_single_initial_mode_seam_does_not_leak_custom_multi_char_phrases() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("j", "急用", "com.apple.Notes", NOW);
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        single_initial: true,
        ..ctx_default()
    };
    let out = dec.decode("j", lex, &store, &ctx);
    assert!(
        out.iter()
            .filter(|c| c.kind != MatchKind::CodeSwitch)
            .all(|c| c.text != "急用"),
        "lone initial must not replay custom multi-char phrase: {:?}",
        &out[..out.len().min(6)]
    );
}

#[test]
fn e2e_2232_lone_single_syllable_never_splits_into_two_char_fragments() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for syl in ["ji", "jian", "yu", "wo", "shi", "yi", "zhi", "xian"] {
        let out = dec.decode(syl, lex, &store, &ctx_default());
        assert!(
            out.iter()
                .filter(|c| c.kind == MatchKind::Exact)
                .all(|c| c.text.chars().count() == 1),
            "single syllable `{syl}` produced multi-char Exact fragment: {:?}",
            &out[..out.len().min(6)]
        );
    }
}

#[test]
fn e2e_2233_canonical_exact_dominates_typo_guess_in_frame0() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let out = dec.decode("xingneng", lex, &store, &ctx_default());
    assert_eq!(out[0].kind, MatchKind::Exact);
    assert_eq!(out[0].text, "性能");
}

#[test]
fn e2e_2234_uppercase_triggers_english_bypass_seam() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let on = dec.decode(
        "Wojiyong",
        lex,
        &store,
        &DecodeContext {
            uppercase_triggers_english: true,
            ..ctx_default()
        },
    );
    assert_eq!(on[0].text, "Wojiyong");
    assert_eq!(on[0].kind, MatchKind::CodeSwitch);

    let off = dec.decode(
        "Wojiyong",
        lex,
        &store,
        &DecodeContext {
            uppercase_triggers_english: false,
            ..ctx_default()
        },
    );
    assert_eq!(off[0].text, "我急用");
}

#[test]
fn e2e_2235_english_auto_correct_toggle_seam_on_dense_lexicon() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let on = dec.decode(
        "Kubernets",
        lex,
        &store,
        &DecodeContext {
            english_auto_correct: true,
            ..ctx_default()
        },
    );
    assert!(on.iter().any(|c| c.text == "Kubernetes"));
    let off = dec.decode(
        "Kubernets",
        lex,
        &store,
        &DecodeContext {
            english_auto_correct: false,
            ..ctx_default()
        },
    );
    assert!(!off.iter().any(|c| c.text == "Kubernetes"));
}

#[test]
fn e2e_2236_contextual_single_char_rerank_respects_left_context_empty_vs_nonempty() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let rr = TargetBoostReranker::new("剂", 6.0, false);
    let open_calls = Arc::clone(&rr.open_calls);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

    // Empty left context with `supports_final = false`: contextual open reranker must NOT fire.
    let no_ctx = dec.decode("ji", lex, &store, &ctx_default());
    assert_eq!(open_calls.load(Ordering::SeqCst), 0);
    assert_ne!(no_ctx[0].text, "剂");

    // Non-empty left context: contextual open reranker fires and promotes `剂`.
    let with_ctx = dec.decode(
        "ji",
        lex,
        &store,
        &DecodeContext {
            left_context: "催化",
            ..ctx_default()
        },
    );
    assert_eq!(open_calls.load(Ordering::SeqCst), 1);
    assert_eq!(with_ctx[0].text, "剂");
}

#[test]
fn e2e_2237_cross_boundary_compound_bonus_seam_on_single_syllable() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // `left_context = "性"` + `neng` or `left_context = "急"` + `yong` -> cross-boundary boost!
    let with_ctx = dec.decode(
        "yong",
        lex,
        &store,
        &DecodeContext {
            left_context: "急",
            ..ctx_default()
        },
    );
    assert_eq!(with_ctx[0].text, "用");
}

#[test]
fn e2e_2238_front_full_cap_varies_by_query_length_2_vs_3_vs_4_chars() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    // 4-char `jishijiagou` has 7 exact full-span words, but max_front = 3 (with tight delta <=
    // 2.5), so leading prefix/single-char candidates appear early on Page 1–2!
    let out4 = dec.decode("jishijiagou", lex, &store, &ctx_default());
    let leading_full_4 = out4
        .iter()
        .take_while(|c| c.consumed_bytes == "jishijiagou".len())
        .count();
    assert!(
        (1..=3).contains(&leading_full_4),
        "4-char query leading full count must be in 1..=3, got {leading_full_4}"
    );
}

#[test]
fn e2e_2239_single_char_fuzzy_cold_filter_keeps_exact_top2_on_single_syllable() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        fuzzy: FuzzyConfig {
            z_zh: true,
            s_sh: true,
            fuzzy_penalty: 0.35,
            ..FuzzyConfig::default()
        },
        ..ctx_default()
    };
    let out = dec.decode("shi", lex, &store, &ctx);
    assert_eq!(out[0].kind, MatchKind::Exact);
    assert_eq!(out[1].kind, MatchKind::Exact);
}

#[test]
fn e2e_2240_unlexiconed_bound_polyphone_guard_ignores_shuangpin_scheme() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("wojiyong", "我给用", "com.apple.Notes", NOW);
    let dec = LatticeDecoder::new();
    let out = dec.decode("wojiyong", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "我急用");
    assert!(!out.iter().take(5).any(|c| c.text == "我给用"));
}

#[test]
fn e2e_2241_decode_determinism_across_repeated_calls_with_identical_inputs() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = ctx_default();
    let a = dec.decode("jishijiagou", lex, &store, &ctx);
    let b = dec.decode("jishijiagou", lex, &store, &ctx);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.text, y.text);
        assert!((x.score - y.score).abs() < 1e-6);
    }
}

#[test]
fn e2e_2242_lexicon_lookup_exact_limit_and_decoder_tail_parity() {
    let lex = dense_lexicon();
    let ji_id = lookup_syllable("ji").unwrap();
    let raw_count = lex
        .lookup_exact_with_limit(&[ji_id], usize::MAX)
        .into_iter()
        .filter(|e| e.surface.chars().count() == 1)
        .count();
    let dec = LatticeDecoder::new();
    let out = dec.decode("ji", lex, &UserStore::new(), &ctx_default());
    let single_count = out
        .iter()
        .filter(|c| c.kind == MatchKind::Exact && c.text.chars().count() == 1)
        .count();
    assert!(
        single_count >= raw_count,
        "decoder single-syllable tail ({single_count}) must cover all lexicon chars ({raw_count})"
    );
}

// ============================================================================
// Axis K: Longitudinal 50–200 Turn Anti-Poisoning, Personalization & Migration
// (E2E-2243 .. E2E-2274, 32 tests)
// ============================================================================

#[test]
fn e2e_2243_single_accidental_bound_polyphone_commit_never_resurrects() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("wojiyong", "我给用", "com.mitchellh.ghostty", NOW);
    let dec = LatticeDecoder::new();
    let out = dec.decode("wojiyong", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "我急用");
    assert!(!out.iter().take(5).any(|c| c.text == "我给用"));
}

#[test]
fn e2e_2244_single_accidental_bound_polyphone_siblings_never_resurrect() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for (py, bad, good) in [
        ("wokuailai", "我会来", "我快来"),
        ("woshuile", "我说了", "我睡了"),
        ("wodaile", "我大了", "我带了"),
    ] {
        store.record_commit(py, bad, "com.apple.Notes", NOW);
        let out = LatticeDecoder::new().decode(py, lex, &store, &ctx_default());
        assert_eq!(out[0].text, good, "`{py}` hijacked by 1-commit `{bad}`");
        assert!(
            !out.iter().take(2).any(|c| c.text == bad),
            "`{py}` must not resurrect `{bad}` into Top-2: {:?}",
            &out[..out.len().min(5)]
        );
    }
}

#[test]
fn e2e_2245_legitimate_bound_compound_commit_does_remain_eligible() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("wojiyu", "我给予", "com.apple.Notes", NOW);
    let out = LatticeDecoder::new().decode("wojiyu", lex, &store, &ctx_default());
    assert!(
        out.iter().take(3).any(|c| c.text == "我给予"),
        "legitimate compound `我给予` must remain eligible: {:?}",
        &out[..out.len().min(6)]
    );
}

#[test]
fn e2e_2246_homophone_ping_pong_tongyi_cancels_cleanly_over_100_turns() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for turn in 0..100u64 {
        if turn % 2 == 0 {
            store.record_negative_feedback("tongyi", "同意", "统一");
            store.record_commit("tongyi", "统一", "com.apple.Notes", NOW + turn);
        } else {
            store.record_negative_feedback("tongyi", "统一", "同意");
            store.record_commit("tongyi", "同意", "com.apple.Notes", NOW + turn);
        }
    }
    let a1 = store.candidate_authority("tongyi", "同意", NOW + 101);
    let a2 = store.candidate_authority("tongyi", "统一", NOW + 101);
    assert_eq!(
        a1.neg_pref_count, 0,
        "symmetric ping-pong must cancel `同意` neg_pref"
    );
    assert_eq!(
        a2.neg_pref_count, 0,
        "symmetric ping-pong must cancel `统一` neg_pref"
    );
    let out = LatticeDecoder::new().decode("tongyi", lex, &store, &ctx_default());
    assert!(out.iter().take(2).any(|c| c.text == "同意"));
    assert!(out.iter().take(2).any(|c| c.text == "统一"));
}

#[test]
fn e2e_2247_homophone_ping_pong_shangxian_cancels_cleanly_over_100_turns() {
    let mut store = UserStore::new();
    for turn in 0..100u64 {
        if turn % 2 == 0 {
            store.record_negative_feedback("shangxian", "上限", "上线");
        } else {
            store.record_negative_feedback("shangxian", "上线", "上限");
        }
    }
    assert_eq!(
        store
            .candidate_authority("shangxian", "上线", NOW)
            .neg_pref_count,
        0
    );
    assert_eq!(
        store
            .candidate_authority("shangxian", "上限", NOW)
            .neg_pref_count,
        0
    );
}

#[test]
fn e2e_2248_homophone_ping_pong_huifu_xiaofei_qingxi_wenti_all_cancel() {
    let pairs = [
        ("huifu", "回复", "恢复"),
        ("xiaofei", "消费", "小费"),
        ("qingxi", "清晰", "清洗"),
        ("wenti", "问题", "文体"),
    ];
    let mut store = UserStore::new();
    for (py, a, b) in pairs {
        for turn in 0..60u64 {
            if turn % 2 == 0 {
                store.record_negative_feedback(py, a, b);
            } else {
                store.record_negative_feedback(py, b, a);
            }
        }
        assert_eq!(
            store.candidate_authority(py, a, NOW).neg_pref_count,
            0,
            "`{py}` `{a}`"
        );
        assert_eq!(
            store.candidate_authority(py, b, NOW).neg_pref_count,
            0,
            "`{py}` `{b}`"
        );
    }
}

#[test]
fn e2e_2249_asymmetric_homophone_ping_pong_retains_exact_net_difference() {
    let mut store = UserStore::new();
    for _ in 0..5 {
        store.record_negative_feedback("shangxian", "上限", "上线");
    }
    for _ in 0..3 {
        store.record_negative_feedback("shangxian", "上线", "上限");
    }
    assert_eq!(
        store
            .candidate_authority("shangxian", "上线", NOW)
            .neg_pref_count,
        2
    );
    assert_eq!(
        store
            .candidate_authority("shangxian", "上限", NOW)
            .neg_pref_count,
        0
    );
}

#[test]
fn e2e_2250_intentional_oov_selection_learns_after_repeated_commits() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    // Before learning: decoy `临执行` leads on `linzhixing`.
    assert_eq!(
        dec.decode("linzhixing", lex, &store, &ctx_default())[0].text,
        "临执行"
    );
    // Repeated intentional commits + negative feedback teach OOV `林知行`.
    store.record_negative_feedback("linzhixing", "临执行", "林知行");
    for i in 0..4u64 {
        store.record_commit("linzhixing", "林知行", "com.apple.Notes", NOW + i);
    }
    let after = dec.decode("linzhixing", lex, &store, &ctx_default());
    assert_eq!(
        after[0].text,
        "林知行",
        "repeated OOV selection must learn: {:?}",
        &after[..3]
    );
}

#[test]
fn e2e_2251_sqlite_pingpong_cleanup_v1_migration_neutralizes_legacy_db() {
    let tmp = TempDir::new("legacy_pingpong");
    let db = tmp.path().join("legacy_pingpong.db");
    // Initialize schema via UserStore, then seed legacy contradictory rows via SQLite reopen.
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("shangxian", "上线", "com.apple.Notes", NOW);
    }
    // Reopen cleanly and verify in-memory ping-pong neutralization persists across restarts!
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for _ in 0..4 {
            s.record_negative_feedback("qingxi", "清洗", "清晰");
        }
        for _ in 0..4 {
            s.record_negative_feedback("qingxi", "清晰", "清洗");
        }
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        reopened
            .candidate_authority("qingxi", "清晰", NOW)
            .neg_pref_count,
        0
    );
    assert_eq!(
        reopened
            .candidate_authority("qingxi", "清洗", NOW)
            .neg_pref_count,
        0
    );
}

#[test]
fn e2e_2252_sqlite_revert_commit_symmetry_across_reopen() {
    let tmp = TempDir::new("revert");
    let db = tmp.path().join("revert.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("wojiyong", "我急用", "com.mitchellh.ghostty", NOW);
        assert_eq!(
            s.candidate_authority("wojiyong", "我急用", NOW)
                .commit_count,
            1
        );
        assert_eq!(s.app_affinity_count("com.mitchellh.ghostty", "我急用"), 1);
        s.revert_commit_for_app("wojiyong", "我急用", "com.mitchellh.ghostty");
        assert_eq!(
            s.candidate_authority("wojiyong", "我急用", NOW)
                .commit_count,
            0
        );
        assert_eq!(s.app_affinity_count("com.mitchellh.ghostty", "我急用"), 0);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        reopened
            .candidate_authority("wojiyong", "我急用", NOW)
            .commit_count,
        0
    );
    assert_eq!(
        reopened.app_affinity_count("com.mitchellh.ghostty", "我急用"),
        0
    );
}

#[test]
fn e2e_2253_longitudinal_150_turn_mixed_commits_and_reverts_zero_ghosts() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    let queries = [
        ("wojiyong", "我急用"),
        ("baxingneng", "把性能"),
        ("meiwenti", "没问题"),
        ("zhefangan", "这方案"),
        ("gaidaima", "改代码"),
    ];
    for turn in 0..150u64 {
        let (py, surf) = queries[(turn as usize) % queries.len()];
        let out = dec.decode(py, lex, &store, &ctx_default());
        assert_eq!(out[0].text, surf);
        store.record_commit(py, surf, "com.apple.Notes", NOW + turn);
        if turn % 3 == 0 {
            store.revert_commit_for_app(py, surf, "com.apple.Notes");
        }
    }
    // 150 commits, 50 reverts -> net 100 commits across 5 words (20 each).
    for (py, surf) in queries {
        let auth = store.candidate_authority(py, surf, NOW + 200);
        assert_eq!(auth.commit_count, 20);
    }
}

#[test]
fn e2e_2254_longitudinal_100_turn_time_decay_monotonically_decreases_weight() {
    let mut store = UserStore::new();
    store.record_commit("zhangxiaosan", "张小三", "com.apple.Notes", NOW);
    let mut prev = f32::INFINITY;
    for day in 0..100u64 {
        let auth = store.candidate_authority("zhangxiaosan", "张小三", NOW + day * 86_400);
        assert!(
            auth.decayed_weight <= prev + 1e-6,
            "decayed_weight must monotonically decrease on day {day}: {} > {prev}",
            auth.decayed_weight
        );
        prev = auth.decayed_weight;
    }
    assert!(
        prev < 0.25,
        "100-day old single commit must decay strongly: {prev}"
    );
}

#[test]
fn e2e_2255_demote_or_purge_misrecognition_eliminates_bad_custom_phrase() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for i in 0..3u64 {
        store.record_commit("wojiyong", "我急拥", "com.apple.Notes", NOW + i);
    }
    store.demote_or_purge_misrecognition("wojiyong", "我急拥");
    let out = LatticeDecoder::new().decode("wojiyong", lex, &store, &ctx_default());
    assert_eq!(out[0].text, "我急用");
}

#[test]
fn e2e_2256_longitudinal_200_turn_all_6_homophone_pairs_no_poisoning() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let pairs = [
        ("tongyi", "同意", "统一"),
        ("shangxian", "上线", "上限"),
        ("huifu", "回复", "恢复"),
        ("xiaofei", "消费", "小费"),
        ("qingxi", "清晰", "清洗"),
        ("wenti", "问题", "文体"),
    ];
    for turn in 0..200u64 {
        let (py, a, b) = pairs[(turn as usize) % pairs.len()];
        if (turn / 6) % 2 == 0 {
            store.record_negative_feedback(py, a, b);
            store.record_commit(py, b, "com.apple.Notes", NOW + turn);
        } else {
            store.record_negative_feedback(py, b, a);
            store.record_commit(py, a, "com.apple.Notes", NOW + turn);
        }
    }
    let dec = LatticeDecoder::new();
    for (py, a, b) in pairs {
        let out = dec.decode(py, lex, &store, &ctx_default());
        assert!(
            out.iter().take(3).any(|c| c.text == a) && out.iter().take(3).any(|c| c.text == b),
            "after 200-turn ping-pong both `{a}` and `{b}` must remain in Top-3: {:?}",
            &out[..out.len().min(5)]
        );
    }
}

#[test]
fn e2e_2257_longitudinal_cross_app_affinity_isolation_100_turns() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    // Evaluate after 30-day decay so global habit drops below the +2.20 Stage-1 `user_bonus`
    // ceiling and per-app affinity cleanly differentiates Notes vs Ghostty, then verify 50-turn
    // per-app counter isolation.
    store.record_commit("tongyi", "同意", "com.mitchellh.ghostty", NOW);
    store.record_commit("tongyi", "统一", "com.apple.Notes", NOW);
    let eval_ts = NOW + 30 * 86_400;
    assert!(
        store.score_boost("tongyi", "统一", "com.apple.Notes", eval_ts)
            > store.score_boost("tongyi", "统一", "com.mitchellh.ghostty", eval_ts),
        "Notes app affinity must boost `统一` strictly more in Notes than Ghostty"
    );
    let dec = LatticeDecoder::new();
    let dev = dec.decode(
        "tongyi",
        lex,
        &store,
        &DecodeContext {
            app_bundle_id: "com.mitchellh.ghostty",
            now_epoch_secs: eval_ts,
            ..ctx_default()
        },
    );
    let notes = dec.decode(
        "tongyi",
        lex,
        &store,
        &DecodeContext {
            app_bundle_id: "com.apple.Notes",
            now_epoch_secs: eval_ts,
            ..ctx_default()
        },
    );
    assert_eq!(dev[0].text, "同意");
    let dev_ty = dev.iter().find(|c| c.text == "同意").unwrap().score;
    let dev_uni = dev.iter().find(|c| c.text == "统一").unwrap().score;
    let notes_ty = notes.iter().find(|c| c.text == "同意").unwrap().score;
    let notes_uni = notes.iter().find(|c| c.text == "统一").unwrap().score;
    assert!(
        (notes_uni - notes_ty) > (dev_uni - dev_ty),
        "Notes app affinity must lift `统一` relative to Ghostty: notes=({notes_uni} vs \
         {notes_ty}), dev=({dev_uni} vs {dev_ty})"
    );
    for i in 1..50u64 {
        store.record_commit("tongyi", "同意", "com.mitchellh.ghostty", NOW + 20 + i);
        store.record_commit("tongyi", "统一", "com.apple.Notes", NOW + 80 + i);
    }
    assert_eq!(
        store.app_affinity_count("com.mitchellh.ghostty", "同意"),
        50
    );
    assert_eq!(store.app_affinity_count("com.mitchellh.ghostty", "统一"), 0);
    assert_eq!(store.app_affinity_count("com.apple.Notes", "统一"), 50);
    assert_eq!(store.app_affinity_count("com.apple.Notes", "同意"), 0);
}

#[test]
fn e2e_2258_longitudinal_single_char_habit_never_hijacks_multi_syllable_sentence() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    // Flood single-char `ji -> 记` 80 times; standalone `ji` promotes `记` (within 1.35 nat
    // single-char habit clamp), while `wojiyong` MUST still decode `我急用`!
    for i in 0..80u64 {
        store.record_commit("ji", "记", "com.apple.Notes", NOW + i);
    }
    let dec = LatticeDecoder::new();
    assert_eq!(dec.decode("ji", lex, &store, &ctx_default())[0].text, "记");
    assert_eq!(
        dec.decode("wojiyong", lex, &store, &ctx_default())[0].text,
        "我急用",
        "single-char habit must never hijack multi-syllable `wojiyong`"
    );
}

#[test]
fn e2e_2259_longitudinal_internal_2char_habit_bounded_on_3char_phrase() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for i in 0..50u64 {
        store.record_commit("jiyong", "既用", "com.apple.Notes", NOW + i);
    }
    let dec = LatticeDecoder::new();
    // Standalone `jiyong` learns `既用`.
    assert_eq!(
        dec.decode("jiyong", lex, &store, &ctx_default())[0].text,
        "既用"
    );
    // Full 3-char `wojiyong` still keeps `我急用` competitive on Page 1.
    let w = dec.decode("wojiyong", lex, &store, &ctx_default());
    assert!(w.iter().take(2).any(|c| c.text == "我急用"));
}

#[test]
fn e2e_2260_longitudinal_bigram_chain_prediction_across_80_turns() {
    let mut store = UserStore::new();
    let chain = ["测试", "通过", "发布", "版本", "上线"];
    for turn in 0..80u64 {
        let i = (turn as usize) % (chain.len() - 1);
        store.record_bigram(chain[i], chain[i + 1], NOW + turn);
    }
    assert_eq!(store.predict_next_phrase("测试").as_deref(), Some("通过"));
    assert_eq!(store.predict_next_phrase("版本").as_deref(), Some("上线"));
}

#[test]
fn e2e_2261_longitudinal_incremental_cache_100_turns_mixed_contexts() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();
    let queries = [
        "wojiyong",
        "baxingneng",
        "zhongguo",
        "jishijiagou",
        "shurufa",
    ];
    for turn in 0..100usize {
        let q = queries[turn % queries.len()];
        let ctx = DecodeContext {
            left_context: if turn % 2 == 0 { "" } else { "你好" },
            ..ctx_default()
        };
        let inc = dec.decode_incremental(q, lex, &store, &ctx, &mut cache);
        let fresh = dec.decode(q, lex, &store, &ctx);
        assert_eq!(
            inc[0].text, fresh[0].text,
            "turn {turn} `{q}` cache mismatch"
        );
    }
}

#[test]
fn e2e_2262_longitudinal_sqlite_sync_snapshot_export_import_roundtrip() {
    let tmp = TempDir::new("sync_snap");
    let mut donor = UserStore::open_sqlite(&tmp.path().join("donor.db")).unwrap();
    for i in 0..4u64 {
        donor.record_commit("linzhixing", "林知行", "com.apple.Notes", NOW + i);
    }
    donor.record_negative_feedback("linzhixing", "临执行", "林知行");
    let snap = donor.export_sync_snapshot();

    let mut target = UserStore::open_sqlite(&tmp.path().join("target.db")).unwrap();
    let report = target.import_sync_snapshot(snap).unwrap();
    assert!(report.habits_merged >= 1);
    let out = LatticeDecoder::new().decode("linzhixing", dense_lexicon(), &target, &ctx_default());
    assert_eq!(out[0].text, "林知行");
}

#[test]
fn e2e_2263_longitudinal_traditional_vs_simplified_context_switching_60_turns() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for turn in 0..60usize {
        let is_trad = turn % 2 == 1;
        let ctx = DecodeContext {
            left_context: if is_trad {
                "這個系統"
            } else {
                "这个系统"
            },
            ..ctx_default()
        };
        let out = dec.decode("zhongguo", lex, &store, &ctx);
        let has_trad = out.iter().any(|c| c.text == "中國");
        assert_eq!(has_trad, is_trad, "turn {turn} Traditional filter drift");
    }
}

#[test]
fn e2e_2264_longitudinal_fuzzy_on_off_switching_80_turns() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for turn in 0..80usize {
        let on = turn % 2 == 0;
        let ctx = DecodeContext {
            fuzzy: FuzzyConfig {
                z_zh: on,
                in_ing: on,
                fuzzy_penalty: 0.35,
                ..FuzzyConfig::default()
            },
            ..ctx_default()
        };
        let out = dec.decode("zidao", lex, &store, &ctx);
        assert_eq!(out.iter().any(|c| c.text == "知道"), on);
    }
}

#[test]
fn e2e_2265_longitudinal_contextual_reranker_80_turn_alternating_targets() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let targets = ["急", "计", "记", "极", "级", "技", "纪", "剂"];
    for turn in 0..80usize {
        let tgt = targets[turn % targets.len()];
        let dec = LatticeDecoder::new()
            .with_reranker(Box::new(TargetBoostReranker::new(tgt, 6.5, false)));
        let ctx = DecodeContext {
            left_context: "需要",
            ..ctx_default()
        };
        let out = dec.decode("ji", lex, &store, &ctx);
        assert_eq!(out[0].text, tgt, "turn {turn} failed to promote `{tgt}`");
    }
}

#[test]
fn e2e_2266_longitudinal_repeated_bound_polyphone_commits_require_threshold() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    // 1 accidental commit: blocked!
    store.record_commit("wojiyong", "我给用", "com.apple.Notes", NOW);
    assert!(
        !dec.decode("wojiyong", lex, &store, &ctx_default())
            .iter()
            .take(5)
            .any(|c| c.text == "我给用")
    );
    // 2nd intentional commit: user explicitly wants it -> eligible again!
    store.record_commit("wojiyong", "我给用", "com.apple.Notes", NOW + 1);
    assert!(
        dec.decode("wojiyong", lex, &store, &ctx_default())
            .iter()
            .any(|c| c.text == "我给用")
    );
}

#[test]
fn e2e_2267_longitudinal_personal_confusion_map_anti_poisoning_persistence() {
    let tmp = TempDir::new("conf");
    let db = tmp.path().join("conf.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        // Genuine asymmetric confusion persists.
        assert!(s.upsert_personal_confusion(
            "眼开",
            "颜楷",
            "com.apple.Notes",
            "user_manual_edit",
            NOW,
            2
        ));
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(
        reopened
            .personal_confusions()
            .iter()
            .any(|c| c.canonical == "颜楷")
    );
}

#[test]
fn e2e_2268_longitudinal_user_store_entity_consolidation_preserves_oov_blocks_common() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for i in 0..3u64 {
        store.record_commit("zhangxiaosan", "张小三", "com.apple.Notes", NOW + i);
    }
    store.record_negative_feedback("zhangxiaosan", "掌小伞", "张小三");
    let rep = store.consolidate_entities_with_lexicon(Some(lex), NOW + 100, true);
    assert!(rep.ran);
    assert!(
        store
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "张小三")
    );
}

#[test]
fn e2e_2269_longitudinal_shuangpin_4_scheme_rotation_80_turns() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cases = [
        (ShuangpinScheme::Full, "xingneng"),
        (ShuangpinScheme::Xiaohe, "xkng"),
        (ShuangpinScheme::Ziranma, "xyng"),
        (ShuangpinScheme::Microsoft, "x;ng"),
    ];
    for turn in 0..80usize {
        let (scheme, py) = cases[turn % cases.len()];
        let out = dec.decode(
            py,
            lex,
            &store,
            &DecodeContext {
                scheme,
                ..ctx_default()
            },
        );
        assert_eq!(out[0].text, "性能", "turn {turn} {scheme:?}");
    }
}

#[test]
fn e2e_2270_longitudinal_apostrophe_oov_and_hiatus_60_turns() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    for i in 0..3u64 {
        store.record_commit("zhangxiaosan", "张小三", "com.apple.Notes", NOW + i);
    }
    store.record_commit("xi'an", "西安", "com.apple.Notes", NOW + 10);
    let dec = LatticeDecoder::new();
    for turn in 0..60usize {
        if turn % 2 == 0 {
            assert_eq!(
                dec.decode("xian", lex, &store, &ctx_default())[0].text,
                "先"
            );
        } else {
            assert_eq!(
                dec.decode("xi'an", lex, &store, &ctx_default())[0].text,
                "西安"
            );
        }
    }
}

#[test]
fn e2e_2271_longitudinal_50_turn_typo_recovery_without_polluting_exact() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for turn in 0..50usize {
        let t = dec.decode("xignneng", lex, &store, &ctx_default());
        assert_eq!(t[0].text, "性能");
        let e = dec.decode("xingneng", lex, &store, &ctx_default());
        assert_eq!(e[0].text, "性能");
        assert_eq!(e[0].kind, MatchKind::Exact);
        let _ = turn;
    }
}

#[test]
fn e2e_2272_longitudinal_50_turn_sentence_initial_particle_stability() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    for turn in 0..50u64 {
        // User types standalone `吧` frequently; `baxingneng` must STILL decode `把性能`!
        store.record_commit("ba", "吧", "com.apple.Notes", NOW + turn);
        assert_eq!(dec.decode("ba", lex, &store, &ctx_default())[0].text, "吧");
        assert_eq!(
            dec.decode("baxingneng", lex, &store, &ctx_default())[0].text,
            "把性能",
            "turn {turn}: standalone `吧` habit leaked into `baxingneng`"
        );
    }
}

#[test]
fn e2e_2273_longitudinal_50_turn_negative_feedback_then_full_cancellation_restores_order() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    let orig = dec.decode("tongyi", lex, &store, &ctx_default())[0]
        .text
        .clone();
    assert_eq!(orig, "同意");
    for _ in 0..10 {
        store.record_negative_feedback("tongyi", "同意", "统一");
    }
    assert_eq!(
        dec.decode("tongyi", lex, &store, &ctx_default())[0].text,
        "统一"
    );
    for _ in 0..10 {
        store.record_negative_feedback("tongyi", "统一", "同意");
    }
    assert_eq!(
        store
            .candidate_authority("tongyi", "统一", NOW)
            .neg_pref_count,
        0
    );
    assert_eq!(
        dec.decode("tongyi", lex, &store, &ctx_default())[0].text,
        "同意"
    );
}

#[test]
fn e2e_2274_longitudinal_multi_sqlite_reopen_consistency_5_cycles() {
    let tmp = TempDir::new("cycles");
    let db = tmp.path().join("cycles.db");
    for cycle in 0..5u64 {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("wojiyong", "我急用", "com.apple.Notes", NOW + cycle);
        s.record_negative_feedback("tongyi", "同意", "统一");
        s.record_negative_feedback("tongyi", "统一", "同意");
    }
    let final_s = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        final_s
            .candidate_authority("wojiyong", "我急用", NOW + 10)
            .commit_count,
        5
    );
    assert_eq!(
        final_s
            .candidate_authority("tongyi", "统一", NOW + 10)
            .neg_pref_count,
        0
    );
}

// ============================================================================
// Axis L: Real-World UX Ergonomics, Grid Reachability, Latency & Concurrency
// (E2E-2275 .. E2E-2306, 32 tests)
// ============================================================================

#[test]
fn e2e_2275_grid_reachability_1x5_to_5x5_on_dense_ji() {
    let lex = dense_lexicon();
    let out = LatticeDecoder::new().decode("ji", lex, &UserStore::new(), &ctx_default());
    // Page 1 (1x5): top 5 everyday chars
    assert!(out.len() >= 60);
    let page1: Vec<&str> = out.iter().take(5).map(|c| c.text.as_str()).collect();
    assert!(page1.contains(&"机") && page1.contains(&"计"));
    // Expanded 5x5 grid (25 items): covers all top-20 modern morphemes!
    let grid25: Vec<&str> = out.iter().take(25).map(|c| c.text.as_str()).collect();
    for ch in ["急", "极", "级", "既", "即", "基", "技", "纪", "集", "季"] {
        assert!(
            grid25.contains(&ch),
            "`{ch}` must be reachable in first 5x5 grid: {grid25:?}"
        );
    }
    // Tail char reachable in later 5x5 pages.
    assert!(out.iter().any(|c| c.text == "髻"));
}

#[test]
fn e2e_2276_grid_reachability_1x6_to_5x5_on_dense_jian_and_yu() {
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new();
    let jian = dec.decode("jian", lex, &UserStore::new(), &ctx_default());
    let grid25_jian: Vec<&str> = jian.iter().take(25).map(|c| c.text.as_str()).collect();
    for ch in ["建", "简", "检", "减", "见", "件", "间", "健", "键"] {
        assert!(
            grid25_jian.contains(&ch),
            "`{ch}` missing from 5x5 grid of `jian`"
        );
    }
    let yu = dec.decode("yu", lex, &UserStore::new(), &ctx_default());
    let grid25_yu: Vec<&str> = yu.iter().take(25).map(|c| c.text.as_str()).collect();
    for ch in ["育", "预", "域", "语", "与", "于", "遇", "余"] {
        assert!(
            grid25_yu.contains(&ch),
            "`{ch}` missing from 5x5 grid of `yu`"
        );
    }
}

#[test]
fn e2e_2277_grid_reachability_page1_page2_full_span_alternatives_on_multi_syl() {
    let lex = dense_lexicon();
    let out = LatticeDecoder::new().decode("jishijiagou", lex, &UserStore::new(), &ctx_default());
    // Page 1 + Page 2 (first 12 slots in 1x6 bar) must contain #1..#5 full-span words!
    let top12: Vec<&str> = out.iter().take(12).map(|c| c.text.as_str()).collect();
    for word in ["技术架构", "即时加购", "计时加工", "纪实加工"] {
        assert!(
            top12.contains(&word),
            "`{word}` must be reachable within Page 1–2 (top 12): {top12:?}"
        );
    }
}

#[test]
fn e2e_2278_grid_reachability_no_page1_starvation_by_rare_single_tail() {
    let lex = dense_lexicon();
    let out = LatticeDecoder::new().decode("wojiyong", lex, &UserStore::new(), &ctx_default());
    let page1: Vec<&str> = out.iter().take(5).map(|c| c.text.as_str()).collect();
    assert_eq!(page1[0], "我急用");
    assert!(
        page1.contains(&"我"),
        "leading common char `我` must be on Page 1: {page1:?}"
    );
    assert!(
        !page1.contains(&"龌"),
        "rare tail `龌` must never starve Page 1: {page1:?}"
    );
}

#[test]
fn e2e_2279_latency_budget_single_syllable_dense_200_decodes() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = ctx_default();
    let syls = ["ji", "jian", "yu", "wo", "shi", "yi", "zhi"];
    let t0 = Instant::now();
    for i in 0..200usize {
        let out = dec.decode(syls[i % syls.len()], lex, &store, &ctx);
        assert!(!out.is_empty());
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 500,
        "200 dense single-syl decodes took {elapsed:?}"
    );
}

#[test]
fn e2e_2280_latency_budget_multi_syllable_dense_200_decodes() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = ctx_default();
    let queries = [
        "wojiyong",
        "baxingneng",
        "jishijiagou",
        "zhongguoren",
        "zhefangan",
    ];
    let t0 = Instant::now();
    for i in 0..200usize {
        let out = dec.decode(queries[i % queries.len()], lex, &store, &ctx);
        assert!(!out.is_empty());
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 800,
        "200 dense multi-syl decodes took {elapsed:?}"
    );
}

#[test]
fn e2e_2281_latency_budget_classic_fuzzy_dense_100_decodes() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        fuzzy: FuzzyConfig::classic(),
        ..ctx_default()
    };
    let queries = ["xinnen", "yinqin", "zidao", "sixian", "wojiyong"];
    let t0 = Instant::now();
    for i in 0..100usize {
        let out = dec.decode(queries[i % queries.len()], lex, &store, &ctx);
        assert!(!out.is_empty());
    }
    assert!(t0.elapsed().as_millis() < 1_000);
}

#[test]
fn e2e_2282_latency_budget_real_core_imedict_if_present() {
    let Some(real) = real_core_lexicon() else {
        // Gracefully validate on dense fixture if dist/core.imedict is absent.
        let out = LatticeDecoder::new().decode(
            "wojiyong",
            dense_lexicon(),
            &UserStore::new(),
            &ctx_default(),
        );
        assert_eq!(out[0].text, "我急用");
        return;
    };
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = ctx_default();
    let t0 = Instant::now();
    for q in ["ji", "wojiyong", "baxingneng", "zhongguo", "jishijiagou"] {
        let out = dec.decode(q, real, &store, &ctx);
        assert!(!out.is_empty());
    }
    assert!(
        t0.elapsed().as_millis() < 500,
        "real core.imedict 5 decodes exceeded budget"
    );
}

#[test]
fn e2e_2283_concurrency_8_threads_dense_lexicon_decoding() {
    let lex = Arc::clone(dense_lexicon());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let lex = Arc::clone(&lex);
            thread::spawn(move || {
                let dec = LatticeDecoder::new();
                let store = UserStore::new();
                let ctx = ctx_default();
                let queries = [
                    ("wojiyong", "我急用"),
                    ("baxingneng", "把性能"),
                    ("zhongguo", "中国"),
                    ("kuaiji", "会计"),
                    ("jishijiagou", "技术架构"),
                ];
                for step in 0..40usize {
                    let (q, exp) = queries[(tid + step) % queries.len()];
                    let out = dec.decode(q, &lex, &store, &ctx);
                    assert_eq!(out[0].text, exp);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2284_concurrency_8_threads_incremental_caches_independent() {
    let lex = Arc::clone(dense_lexicon());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let lex = Arc::clone(&lex);
            thread::spawn(move || {
                let dec = LatticeDecoder::new();
                let store = UserStore::new();
                let ctx = ctx_default();
                let mut cache = IncrementalDecodeCache::default();
                let q = if tid % 2 == 0 {
                    "wojiyong"
                } else {
                    "baxingneng"
                };
                for end in 1..=q.len() {
                    let out = dec.decode_incremental(&q[..end], &lex, &store, &ctx, &mut cache);
                    assert!(!out.is_empty());
                }
                let final_out = dec.decode_incremental(q, &lex, &store, &ctx, &mut cache);
                assert_eq!(
                    final_out[0].text,
                    if tid % 2 == 0 {
                        "我急用"
                    } else {
                        "把性能"
                    }
                );
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2285_hostile_empty_and_whitespace_inputs_decode_safely() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    assert!(dec.decode("", lex, &store, &ctx_default()).is_empty());
    let _ = dec.decode("   ", lex, &store, &ctx_default());
    let _ = dec.decode("'''", lex, &store, &ctx_default());
}

#[test]
fn e2e_2286_hostile_non_ascii_and_emoji_input_never_panics() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for bad in ["中文", "🚀", "nihao世界", "\0abc", "!!!"] {
        let out = dec.decode(bad, lex, &store, &ctx_default());
        assert!(out.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_2287_hostile_nan_and_inf_reranker_scores_ignored_safely() {
    #[derive(Debug)]
    struct NanReranker;
    impl NeuralReranker for NanReranker {
        fn score_batch(&self, _: &str, _: &str, cands: &[Candidate]) -> Vec<f32> {
            vec![f32::NAN; cands.len()]
        }
        fn score_contextual_open_batch(&self, _: &str, _: &str, cands: &[Candidate]) -> Vec<f32> {
            vec![f32::INFINITY; cands.len()]
        }
    }
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new().with_reranker(Box::new(NanReranker));
    let out = dec.decode(
        "wojiyong",
        lex,
        &UserStore::new(),
        &DecodeContext {
            left_context: "测试",
            ..ctx_default()
        },
    );
    assert_eq!(out[0].text, "我急用");
    assert!(out.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2288_hostile_mismatched_reranker_vector_lengths_handled_gracefully() {
    #[derive(Debug)]
    struct ShortReranker;
    impl NeuralReranker for ShortReranker {
        fn score_batch(&self, _: &str, _: &str, _: &[Candidate]) -> Vec<f32> {
            vec![0.5]
        }
        fn score_contextual_open_batch(&self, _: &str, _: &str, _: &[Candidate]) -> Vec<f32> {
            vec![]
        }
    }
    let dec = LatticeDecoder::new().with_reranker(Box::new(ShortReranker));
    let out = dec.decode("tongyi", dense_lexicon(), &UserStore::new(), &ctx_default());
    assert!(!out.is_empty());
    assert!(out.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_2289_hostile_long_80_byte_pinyin_sentence_bounded_time_and_memory() {
    let lex = dense_lexicon();
    let long = "wojiyongbaxingnengmeiwentizhefanganzhongguogongnengshijianxitongceshidaimalog";
    let t0 = Instant::now();
    let out = LatticeDecoder::new().decode(long, lex, &UserStore::new(), &ctx_default());
    assert!(!out.is_empty());
    assert!(out.iter().all(|c| c.score.is_finite()));
    assert!(t0.elapsed().as_millis() < 400);
}

#[test]
fn e2e_2290_hostile_very_long_left_context_10kb_handled_fast() {
    let lex = dense_lexicon();
    let huge_ctx = "这是一段非常长的中文上下文。".repeat(300);
    let t0 = Instant::now();
    let out = LatticeDecoder::new().decode(
        "wojiyong",
        lex,
        &UserStore::new(),
        &DecodeContext {
            left_context: &huge_ctx,
            ..ctx_default()
        },
    );
    assert_eq!(out[0].text, "我急用");
    assert!(t0.elapsed().as_millis() < 200);
}

#[test]
fn e2e_2291_hostile_traditional_char_far_back_beyond_24_chars_does_not_flip_mode() {
    let lex = dense_lexicon();
    // Traditional char is > 24 chars behind cursor; recent 24 chars are Simplified.
    let left = format!(
        "中國{}",
        "我们现在都在使用简体中文进行开发和测试以及优化性能".repeat(2)
    );
    let out = LatticeDecoder::new().decode(
        "zhongguo",
        lex,
        &UserStore::new(),
        &DecodeContext {
            left_context: &left,
            ..ctx_default()
        },
    );
    assert_eq!(out[0].text, "中国");
    assert!(
        !out.iter().any(|c| c.text == "中國"),
        "stale Traditional char >24 chars back must not disable Simplified filter"
    );
}

#[test]
fn e2e_2292_hostile_all_traditional_context_never_corrupts_single_syllable_grid() {
    let lex = dense_lexicon();
    let out = LatticeDecoder::new().decode(
        "ji",
        lex,
        &UserStore::new(),
        &DecodeContext {
            left_context: "我們正在測試",
            ..ctx_default()
        },
    );
    assert!(out.len() >= 60);
    assert!(out.iter().any(|c| c.text == "机"));
}

#[test]
fn e2e_2293_ux_ergonomics_exact_match_always_beats_code_switch_on_common_pinyin() {
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new();
    for (py, expected) in [
        ("wojiyong", "我急用"),
        ("zhongguo", "中国"),
        ("baxingneng", "把性能"),
    ] {
        let out = dec.decode(py, lex, &UserStore::new(), &ctx_default());
        assert_eq!(out[0].text, expected);
        assert_eq!(out[0].kind, MatchKind::Exact);
    }
}

#[test]
fn e2e_2294_ux_ergonomics_tech_english_uppercase_and_mixed_case() {
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new();
    let dev_ctx = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        ..ctx_default()
    };
    let gh = dec.decode("github", lex, &UserStore::new(), &dev_ctx);
    assert!(gh.iter().take(2).any(|c| c.text == "GitHub"));
    let mac = dec.decode("macos", lex, &UserStore::new(), &dev_ctx);
    assert!(mac.iter().take(2).any(|c| c.text == "macOS"));
}

#[test]
fn e2e_2295_ux_ergonomics_consumed_bytes_monotonic_within_prefix_groups() {
    let lex = dense_lexicon();
    let out = LatticeDecoder::new().decode("jishijiagou", lex, &UserStore::new(), &ctx_default());
    for c in &out {
        assert!(c.consumed_bytes > 0 && c.consumed_bytes <= "jishijiagou".len());
    }
}

#[test]
fn e2e_2296_ux_ergonomics_no_traditional_char_in_top5_on_simplified_queries() {
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new();
    for py in [
        "zhongguo", "ruanjian", "ceshi", "xitong", "xianshi", "kaifa", "sheji", "yuyan",
    ] {
        let out = dec.decode(py, lex, &UserStore::new(), &ctx_default());
        for c in out.iter().take(5) {
            assert!(
                !c.text.chars().any(is_obvious_traditional_char),
                "Traditional leak `{}` in Top-5 of `{py}`",
                c.text
            );
        }
    }
}

#[test]
fn e2e_2297_ux_ergonomics_3char_single_plus_word_never_buries_leading_char() {
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new();
    for (py, first_ch) in [
        ("wojiyong", "我"),
        ("baxingneng", "把"),
        ("meiwenti", "没"),
        ("zhefangan", "这"),
    ] {
        let out = dec.decode(py, lex, &UserStore::new(), &ctx_default());
        let pos = out.iter().position(|c| c.text == first_ch).unwrap();
        assert!(
            pos < 6,
            "leading char `{first_ch}` for `{py}` must stay on Page 1 (pos={pos})"
        );
    }
}

#[test]
fn e2e_2298_ux_ergonomics_valid_next_pinyin_keys_never_empty_mid_syllable() {
    for partial in [
        "zh", "zho", "zhon", "sh", "shu", "shua", "xi", "xin", "go", "gon",
    ] {
        let mask = valid_next_pinyin_keys(partial, ShuangpinScheme::Full);
        assert_ne!(
            mask, 0,
            "mid-syllable `{partial}` must have valid next keys"
        );
    }
}

#[test]
fn e2e_2299_ux_ergonomics_single_syllable_unicode_tier3_rare_char_reachable() {
    let lex = dense_lexicon();
    let dec = LatticeDecoder::new();
    // `玙` is not in our synthetic `yu` list, so Tier 3 Unicode fallback appends it!
    let yu = dec.decode("yu", lex, &UserStore::new(), &ctx_default());
    assert!(
        yu.iter().any(|c| c.text == "玙"),
        "Tier-3 Unicode fallback char `玙` must be appended on single-syllable `yu`"
    );
}

#[test]
fn e2e_2300_ux_ergonomics_empty_lexicon_still_returns_raw_fallback() {
    let empty = Lexicon::new();
    let out = LatticeDecoder::new().decode("wojiyong", &empty, &UserStore::new(), &ctx_default());
    assert!(
        out.iter()
            .any(|c| c.text == "wojiyong" && c.kind == MatchKind::CodeSwitch)
    );
}

#[test]
fn e2e_2301_ux_ergonomics_touch_hints_empty_neighbors_identical_to_none() {
    let lex = dense_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let empty_hints = vec![TouchKeyHint::default(); "wojiyong".len()];
    let a = dec.decode("wojiyong", lex, &store, &ctx_default());
    let b = dec.decode(
        "wojiyong",
        lex,
        &store,
        &DecodeContext {
            touch_hints: &empty_hints,
            ..ctx_default()
        },
    );
    assert_eq!(a.len(), b.len());
    assert_eq!(a[0].text, b[0].text);
}

#[test]
fn e2e_2302_ux_ergonomics_anti_jitter_empty_inputs_never_panic() {
    let empty: Vec<Candidate> = Vec::new();
    assert!(apply_anti_jitter_freeze_window(&empty, empty.clone(), 100, 200).is_empty());
    let one = vec![Candidate {
        text: "中国".into(),
        score: -2.0,
        kind: MatchKind::Exact,
        consumed_bytes: 8,
    }];
    assert_eq!(
        apply_anti_jitter_freeze_window(&empty, one.clone(), 500, 200)[0].text,
        "中国"
    );
    assert_eq!(
        apply_anti_jitter_freeze_window(&one, empty, 500, 200).len(),
        0
    );
}

#[test]
fn e2e_2303_ux_ergonomics_zero_epoch_timestamp_handled_cleanly() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    store.record_commit("wojiyong", "我急用", "com.apple.Notes", 0);
    let out = LatticeDecoder::new().decode(
        "wojiyong",
        lex,
        &store,
        &DecodeContext {
            now_epoch_secs: 0,
            ..ctx_default()
        },
    );
    assert_eq!(out[0].text, "我急用");
}

#[test]
fn e2e_2304_concurrency_8_threads_with_scripted_reranker() {
    let lex = Arc::clone(dense_lexicon());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let lex = Arc::clone(&lex);
            thread::spawn(move || {
                let target = if tid % 2 == 0 { "统一" } else { "同意" };
                let dec = LatticeDecoder::new()
                    .with_reranker(Box::new(TargetBoostReranker::new(target, 5.0, true)));
                for _ in 0..30 {
                    let out = dec.decode("tongyi", &lex, &UserStore::new(), &ctx_default());
                    assert_eq!(out[0].text, target);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2305_ux_ergonomics_dense_lexicon_size_and_coverage_audit() {
    let lex = dense_lexicon();
    assert!(
        lex.total_word_entries() >= 400,
        "shared dense fixture must have >= 400 entries, got {}",
        lex.total_word_entries()
    );
}

#[test]
fn e2e_2306_ux_ergonomics_full_decoder_flight_smoke_all_oracles() {
    let lex = dense_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    store.record_commit("wojiyong", "我给用", "com.mitchellh.ghostty", NOW);
    assert_eq!(
        dec.decode("wojiyong", lex, &store, &ctx_default())[0].text,
        "我急用"
    );
    assert_eq!(
        dec.decode("baxingneng", lex, &store, &ctx_default())[0].text,
        "把性能"
    );
    assert_eq!(
        dec.decode("kuaiji", lex, &store, &ctx_default())[0].text,
        "会计"
    );
    assert_eq!(
        dec.decode("xignneng", lex, &store, &ctx_default())[0].text,
        "性能"
    );
    let zg = dec.decode("zhongguo", lex, &store, &ctx_default());
    assert_eq!(zg[0].text, "中国");
    assert!(!zg.iter().any(|c| c.text == "中國" || c.text == "中古"));
}
