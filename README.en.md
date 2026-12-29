# Chime (Chime 拼音)

<p>
  <a href="README.md">简体中文</a> · <strong>English</strong> · <a href="https://tyrchen.github.io/chime/">Website &amp; Live Demo</a> · <a href="https://tyrchen.github.io/chime/chime-paper.pdf">Paper (PDF)</a> · <a href="https://github.com/tyrchen/chime/releases/latest">Releases</a>
</p>

[![Release](https://img.shields.io/github/v/release/tyrchen/chime?label=Release&color=0f4c5c)](https://github.com/tyrchen/chime/releases/latest)
[![Platform](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-111827)](https://tyrchen.github.io/chime/)
[![Network](https://img.shields.io/badge/Network%20%26%20Telemetry-0%20Bytes%20(100%25%20Offline)-047857)](#privacy--security)
[![Paper](https://img.shields.io/badge/Paper-PDF%20Preprint-be123c)](https://tyrchen.github.io/chime/chime-paper.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Chime** is a 100% offline, zero-telemetry neural Chinese Pinyin IME and offline bilingual voice dictation engine for **macOS 14+ on Apple Silicon**, written in **Rust**, **Full-Stack Zero-MLX Native Metal 3.1 (zero C++ dependencies)**, and **Swift 6**.

In **`v0.46.1`** (**Tensa 0.17.1 Native Metal 4 / 4.1 NAX Acceleration + Universal Word-Level Polyphone Grounding + Calibrated Dynamic Entity Priors, Long-Sentence Fuzzy Preservation & 5×5 Grid / Pill Typography Polish**):
- **Tensa 0.17.1 Native Metal 4 / 4.1 NAX Hardware Acceleration (`PR #176`)**:
  - Upgrades the full zero-MLX stack to `tensa 0.17.1`, enabling native Metal 4 / 4.1 NAX acceleration on M4/M5 & macOS 26 while staying 100% compatible with M1–M5 on macOS 14.0+.
- **Universal Word-Level Polyphone Grounding, Turn-Boundary Context & Calibrated Fuzzy Ranking (`PR #178`)**:
  - **Universal Mandarin Word-Level Polyphone Law (`chime-lexicon::polyphone`)**: Preserves all readings on single-character inputs while vetoing contradictory multi-char dictionary readings (`shengji → 乘机`, `huiji → 会计`, `yinxing → 银行`) and unlicensed secondary stitches (`moji → 没记`, `zhixie → 值解`), while licensing attested compounds (`千乘`, `沉没了`, `会计师`, `浑身解数`) and personal names.
  - **Frequency-Calibrated Route-A Dynamic Entities & Long-Sentence Fuzzy Preservation**: Calibrates CJK `DynamicEntity` boosts against static dictionary frequency so OOV personal names retain full protection and rare domain terms get bounded nudges while everyday common words (`升级`, `试试`, `同意`) never inject `+4.2 nats` into longer sentences to override `BI-12L` contextual semantics or enabled fuzzy Pinyin (`shengjijieguoruhe → 审计结果如何`, `实时 > 试试`). Preserves Enter turn boundaries (`好\n → 好。`), Ghostty async rolling context, Stage-1/Route-A fuzzy Page-1 slots, and blocks raw canonical Pinyin (`shengji`) from occupying candidate slots or `user_habits`.
- **5×5 Expanded Grid Hygiene & AppKit Pill Typography Polish (`PR #178`, `PR #180`)**:
  - Prunes Stage-1 Viterbi long-sentence spam (`告诉沃/窝/蜗/卧`) from 5×5 overflow while keeping tight neural runner-ups and static idioms, promotes `#1`'s leading prefix word (`审计`) to Slot `#2`, and surfaces common fuzzy single chars (`什/身/深/神/审`) ahead of obscure exact chars. Fixes 2-line clipping and jagged row widths in the 5×5 expanded grid and restores crisp vertical glyph centering in compact candidate pills; backed by Rust UT, compiled mmap FT, full-session E2E, and live AppKit UI E2E (`REG-283`..`REG-294`).
- **Continued `v0.46.0`** (**Next-Gen `BI-12L r2 (e8_l8)` 14B Exact-SNLM 8-Bit Keyboard Backbone + Tier-2 Min-Char Escalation Gate (`min_candidate_chars = 4`) & Optional `Judge v6 (1.7B 8L Q4)` + Semver-Aware Base Model Resolution**):
- **Next-Gen `BI-12L r2 (e8_l8)` Keyboard Backbone (`229.6 MB`, 14B Listwise Exact-SNLM + 8-Bit Transformer Layers, `clade:RES-299`)**:
  - Trained under strict zero-leakage discipline with `Qwen/Qwen3-14B-Base` listwise distillation, Exact Unnormalized SNLM anchoring, and `e8_l8` 8-bit layer quantization to break past BI-12L's 4-bit information-density ceiling while keeping 100% compatibility with all existing sidecar heads (`EAGLE-1L` Ghost Tab, `SmartPunctHead`, and `LoraRouterHead`).
  - Surpasses `v0.30.0` across every Apple M5 Pro Native Metal 3.1 benchmark: `dev_suite` (1,258) **`95.71% (+0.16 pp)`**, blind `test_holdout` (1,010) **`95.64% (+0.10 pp, Hit@5 98.22% +0.30 pp)`**, and blind `test_holdout_10k` (10,000, apples-to-apples on `v0.45.6+` binary) **`80.45% (+18 cases)`**; existing users receive `chime-base-model-v0.46.0.zip` (`189 MB`) automatically via the silent background updater.
- **Tier-2 Min-Char Escalation Gate (`min_candidate_chars = 4`) & Optional `Judge v6 (1.7B 8L Q4)` (`PR #171`)**:
  - Adds `Tier2Config::min_candidate_chars` (default `4`, silently migrated for legacy configs) unified across synchronous and lazy-wake worker paths so sentence-level Tier-2 rerankers escalate only on `>= 4`-char low-margin phrases/sentences, plus `--tier2-min-chars` in CLI `decode`/`bench`.
  - Paired with optional `chime-tier2-judge-v6-17b-8l-q4.zip` (`348 MB` zip / `402.7 MB` unzipped), blind `test_holdout` climbs to **`95.84% (+0.30 pp, MRR 0.9695)`** at just **`10.1%`** escalation while cutting `test_holdout_10k` misfires from `26.8% → 20.9%` (`-16.6%` p50 latency).
- **Semver-Aware Base Model Resolution (`PR #171`)**:
  - Fixes silent shadowing where an older `~/Library/Application Support/Chime/neural` (`v0.30.0`) overrode a newer bundled `Contents/Resources/neural` (`v0.46.0`) after full `.pkg`/`.zip` upgrades, while preserving newer user hot-updates and unversioned custom developer drop-ins.
- **Continued `v0.45.6`** (**Browser Voice Freeze & IMK/AX Deadlock Cure + Exact Lexicon Candidate Preservation & Habit Suppression Silent Migration**, building on `v0.45.5` 4,098-test orthogonal E2E gate):
- **Chromium/Browser Voice Freeze & IMK/AX Re-entrancy Deadlock Cure (`v0.45.6`, `PR #164`)**:
  - **Decoupled IMK Sync Callbacks & Focus-Loss Safety**: Dispatches `.flagsChanged` voice triggers asynchronously off the synchronous `IMKInputController.handle(_:client:)` stack and forbids synchronous `insertText`/`setMarkedText`/`selectedRange` writes inside `deactivateServer(_:)` (weakly bound targets with automatic clipboard/HUD rescue on focus loss), eliminating AB-BA Chromium Browser-Main-Thread deadlocks.
  - **Browser HUD-Only Streaming Preview & Full `ChimeSafeIMK` Coverage**: Adds `ChimeBrowserClientPolicy` (Chrome/Chromium, Safari, Arc, Dia, Edge, Brave, Firefox, Zen, Vivaldi, Opera, Orion, Comet) to render streaming previews exclusively inside `VoiceInputPanel` HUD with one clean `safeInsertText` commit on completion, eliminates `kAXValueAttribute` Blink AX-tree serialization on browsers, removes synchronous `@MainActor` `AXUIElement` calls, moves voice SQLite/heavy post-processing off `@MainActor`, and logs `>= 100 ms` slow IMK IPC calls in diagnostics.
- **Exact Lexicon Candidate Preservation & Habit Suppression Auto-Migration (`v0.45.6`, `PR #165`)**:
  - **Never Drop Exact Lexicon Candidates in Route A**: Fixes `merge_route_a_candidates` Top-5 pruning so Stage-1 exact dictionary words omitted from Route A's top-6 neural beam (e.g., `部署`, `部属`) are always preserved on Page 2+ instead of disappearing after Frame 0, and expands `extra_stage1_candidates` from 8 to 12.
  - **Multi-Hop Cycle Neutralization & Silent DB Healing (`cycle_cleanup_v2` + Consolidation v4)**: Neutralizes up to 4-hop `negative_feedback` cycles (`部署 -> 步数 -> 部属 -> 部署`), prevents isolated contextual picks from stripping protection or training negative `reading_surface_bias` against high-frequency habits, guards everyday words from `suppressed = 1`, and silently migrates existing SQLite stores on launch.
- **Continued `v0.45.5` 4,098-Test Orthogonal Full-Stack E2E Gate & 9 Production Fixes (`PR #161`, `clade:VP-56`)**:
  - **Flight-Recorder-Driven +2,048 Orthogonal E2E Expansion (`4,098` Total Passing)**: Added 128 sanitized tests per domain across all 16 full-stack domains along 4 new real-world quality axes (high-density linguistic oracles, cross-layer seams, 50–200 turn anti-poisoning & silent migration closure, and desktop ergonomics/latency/multi-host isolation): 60 Rust E2E binaries (`3,840` tests) + `258` numbered Swift/IMK tests (`REG-001`..`REG-274` in `e2e/regression-matrix.yaml`), zero `#[ignore]`.
  - **IMK Safety & 4-Table Symmetric Demotion Closure**: Clamped `maxChars <= 0` in `ChimeVoiceController.chunkTextForIMK` to prevent infinite loops or OOB traps; `demote_or_purge_misrecognition` now symmetrically purges `user_habits`, `custom_words`, `app_affinity`, `negative_feedback` (`preferred_surface == surface`), and `user_bigrams` (`next_surface == surface`) in both RAM and SQLite with same-span full-word replacement hints; `is_safe_confusion_pair` rejects truncated 2-letter lowercase ASCII fragments (`fly -> fl`) at write time.
  - **Transposition, Simplified Filter, LoRA Mount Validation & Voice ITN/Guard Fixes**: Fixed inverted tuple order in `typo.rs` so real `gn->ng`/`na->an`/`oi->io` transpositions receive the `0.55` cost tier (`motor_typos = 96.00%`); added missing Traditional-only `測/試/統/顯/設/語` to `TRADITIONAL_CHARS` (`測試/系統/顯示/設計/語言`); validated all 7 LoRA projection dims (`in_dim`/`out_dim`) at mount time in `mount_lora_safetensors`; fixed SI `千` prefix swallowing (`二十五千赫兹 → 25千赫兹`) and clock-time decimal misconversion (`早上八点十五安排妥当。` stays Hanzi); aligned `entity_guard` to allow vowel-compressed consonant-skeleton phonetic repairs (`JMLI -> Gemini`) while keeping `JMLI -> YAML` blocked.
- **Continued `v0.45.4` P0 + P1 Input Efficiency Overhaul (`PR #159`)**:
  - **Single-Char Morpheme Ranking & 28-Char Contextual Rerank**: Tightened morpheme-marginal floor discount in `calibrate_modern_lexicon.py` (`-0.95 → -0.35`) and added archaic readings `其/ji` and `谷/yu` (`吐谷浑`), moving high-frequency modern characters (`机/计/记/基/技`, `建/简/检/坚/减/健`, `育/预/域/遇`, `游/友/优/尤`) onto Pages 1–2; expanded single-syllable and OOV contextual open-prefix reranking to `28` chars.
  - **Homophone Ping-Pong Neutralization & Automatic Silent Migration (`pingpong_cleanup_v1`)**: `record_negative_feedback` now symmetrically cancels opposite-direction pairs (`同意 ⇄ 统一`, `上线 ⇄ 上限`, `回复 ⇄ 恢复`, `消费 ⇄ 小费`, `清晰 ⇄ 清洗`), Route A applies only a gentle nudge (`+0.25..+0.55`) to common dictionary peer homophones (`net_pref < 4`) so neural context wins while OOV personal entities (`颜楷`, `魏碑`, `落墨`, `张聚夫`) keep full authority, nightly mining skips bidirectional pairs, and `pingpong_cleanup_v1` silently cleans historical mutual rows and truncated ASCII fragments on startup.
  - **3–4 Char Frame-0, Fuzzy Nasal & Fast-Typing Polish**: Added sentence-initial final-particle guard (`baxingneng → 1. 把性能` in Stage-1 Frame 0), lowered neural `fuzzy_extra_cost` (`0.85 → 0.35`) for `in/ing`, `en/eng`, `an/ang` disambiguation, reduced common transposition cost (`gn→ng`, `na→an`, `oi→io`: `0.85 → 0.55`), and shortened short-phrase Route A coalesce (`115 ms → 65 ms`); `benchmarks/dev_suite.tsv` holds **`95.55%`** Acc@1 (`de_di_de_zai` `+1.00 pp` to `93.00%`).
  - **Voice Arithmetic Punctuation & Fast-Skip**: Preserves Chinese punctuation on pure numeric/arithmetic expressions (`8×44，3×45。`, `0.19×6.28。`) and fast-skips Pass 2 on E4 idioms & E5 classical classifier-less numerals (`八百标兵奔北坡。` in ~35 ms).
- **Continued `v0.45.3` Keyboard Top-5 Quality & Voice Numeric ITN Polish (`PR #157`)**:
  - **Bound/Archaic Polyphone Single-Char Guard**: Added single-source-of-truth `chime_phonetics::is_bound_archaic_polyphone_reading` (`给/ji`, `会/kuai`, `的/di`, `说/shui`, `大/dai`, `奇/ji`, `数/shuo`, `度/duo`, `省/xing`, `石/dan`, `秘/bi`, `吓/he`, `埋/man`, `脉/mo`, `差/ci`) across the Stage-1 lattice, OOV single-char contextual reranking, and neural pinyin trie prior so archaic readings never hijack everyday phrases (`wojiyong → 我急用` instead of `我给用`, `wokuailai → 我快来` instead of `我会来`, `woshuile → 我睡了`) while preserving legitimate dictionary compounds (`给予`, `供给`, `自给自足`, `会计`, `的确`, `埋怨`); also prevents a single accidental Top-1 commit from resurrecting out of `custom_words` and bypassing the `commit_count >= 2` floor.
  - **Top-5 Quality Margin Gate & Golden-Funnel Candidate Bar (Stage 1 & Stage 2 Unified)**: Introduced `chime_lexicon::is_lexically_grounded_cjk` and calibrated log-likelihood margin gates so Page 1 keeps only genuinely competitive full-span runner-ups and immediately yields remaining slots to clean multi-char prefix words and high-frequency leading single characters (`zhongguo → 中国/中/重/种/钟/众`, `shurufa → 输入法/输入/数/书/属/输`, `wojiyong → 我急用/我即用/我/窝/握/卧`), pruning forced-beam garbage (`我急拥`, `中果`, `输入发`, `握喜欢`) and stray Traditional leaks (`我喜歡`, `中國`) in Simplified mode, aligning canonical prefixes strictly to syllable boundaries, and interleaving moderate full-span alternatives on Page 2 ahead of the rare single-character tail. `benchmarks/dev_suite.tsv` (1,258 cases) Acc@1 rises to **`95.55%`** (`+0.24 pp`).
  - **Classical/Literary Classifier-Less Numeric ITN Guard (E5)**: Preserves bare 2-char round Chinese numerals fused directly before non-classifier content nouns without quantitative prefixes (`八百标兵奔北坡`, `八百壮士`, `五百罗汉`, `三千越甲`, `三十而立`, `三百回合`, `十万大军`) in Hanzi while keeping all classifier/unit/prefixed quantities in Arabic (`八百个标兵 → 800个标兵`, `一千元 → 1000元`, `满三百减五十 → 满300减50`).
  - Expanded `e2e/regression-matrix.yaml` to `REG-001`..`REG-146` (2,050 numbered E2E tests passing).
- **Continued `v0.45.2` 2,048-Test Orthogonal Full-Stack E2E Gate & 28 Production Fixes (`PR #152`–`#155`)**:
  - Expanded end-to-end verification to **2,048 numbered orthogonal E2E tests** across all 16 domains (128 tests/domain: 45 Rust E2E binaries = 1,920 tests + 128 Swift/IMK numbered tests registered as `REG-001`..`REG-144` in `e2e/regression-matrix.yaml`, zero `#[ignore]`), spanning combinatorial feature matrices, full lifecycle persistence closure, differential/algebraic oracles, and fault-injection/concurrency torture.
  - **Concurrency, DoS & Config Persistence Safety**: Capped `edit_preedit_raw` at `MAX_PREEDIT_RAW_BYTES = 256` to prevent multi-second Viterbi UI freezes; added `intentional_shutdown` per `LiveWorker` so detached stdout threads never race with new voice sessions; serialized concurrent `.imepack.zip` extraction dirs via `AtomicU64`; rejected non-object JSON (e.g. `[]`) in `chime_set_config_json`; fixed `update_config` RAM-vs-disk drift and clamped `fuzzy.fuzzy_penalty`.
  - **Metal GPU, Neural, Audio/VAD & Decoder Numerical Hardening**: Routed Q8 `BI-12L` MLP through unfused `qmv/qmm + swiglu_interleaved`; added upfront validation to `lora_trainer` and explicit strides / `NaN` guards to `heads.rs`; fixed 5 UTF-8 char-boundary panics in `pinyin_trie`, deterministic tie-breaking in `voice_rescue`, STFT power overflow and isolated click-impulse amplification in `mel.rs`, non-finite VAD weights & GRU state poisoning in `vad.rs`, `NaN`/`Inf` score poisoning across decoder & personal reranker, and `.infinity` leakage in Swift `CandidateAppearance`.
  - **Semantics, Lexicon, CLI & Privacy**: Fixed in-memory vs mmap CJK bigram parity and `.imedict` internal record-offset bounds validation; preserved digits in `EntityContextBus` (`"Phase 1"`, `"H100"`); protected traditional lunar months (`正月十五`, `腊月二十三`) in `numeric_itn`, digit-bearing short utterances in `should_allow_noop`, and short-sentence Mode-K glosses in `is_severe_append_truncation`; added UTF-16/GB18030 decoding to CLI `dict-compile`/`dict-inspect`; expanded secret redaction for Stripe, JWT, non-dotted DB URLs, GitHub, Slack, and AWS `ASIA` keys.
- **Continued `v0.45.1` 1,024-Test Orthogonal Full-Stack E2E Gate & 9 Production Fixes (`PR #144`–`#150`)**:
  - Expanded end-to-end verification to **1,024 numbered orthogonal E2E tests** across all 16 domains (30 Rust E2E binaries = 960 tests + 64 Swift/IMK numbered tests registered in `e2e/regression-matrix.yaml` as `REG-001`..`REG-080`; 1,061 tests total in `make e2e` running in `~11.8s` with zero `#[ignore]`).
  - **FFI Concurrency & Panic-Boundary Safety**: Wrapped `ChimeEngineHandle` in an internal `Mutex<ChimeEngine>` (with poison recovery) and routed all keyboard/voice C-ABI exports through `ffi_guard`, eliminating concurrent `&mut` aliasing UB and `SIGABRT` heap corruption under multi-threaded FFI calls.
  - **UTF-8, NaN/Inf, Secret Redaction & Idiom ITN Hardening**: Fixed non-ASCII UTF-8 char-boundary panics in `chime-phonetics` and `chime-neural::pinyin_trie`; blocked `NaN`/`Inf` propagation in decoder Top-1 ranking, TOML config UI geometry clamping, personal reranker deltas, and Metal GPU `lora_scales`; added PEM private key headers and Google API keys to corpus redaction; and protected idioms (`七零八落`, `八九不离十`, `十有八九`, `三六九等`) in `chime-rewrite::numeric_itn`.
- **Continued `v0.45.0` Tensa 0.12 Unified Zero-Unsafe Metal 3.1 Foundation (`PR #140` & `PR #141`)**:
  - Upstreamed the generic Metal 3.1 runtime, FP16 quantized/attention/audio-frontend kernels, and standalone `Qwen3` / `Qwen3-ASR` / Multi-LoRA inference engines into `tyrchen/tensa` (`tensa-core`, `tensa-metal`, `tensa-ops`, `tensa-qwen3`, `tensa-qwen3-asr` `v0.12.1`), deleting **7,491 net lines** of duplicated Rust & shader code from `chime-metal` while enforcing `#![forbid(unsafe_code)]`. `chime-metal` now owns exclusively Chime-specific BI-12L SNLM beam search, lightweight heads, zero-dep BPE, on-device Micro-LoRA, and 119-line `chime_custom.metal`.
  - Uses `tensa-ops` `infer-f16,metal3-only` precision-trimmed single-tier Metal 3.1 shaders (`529 KB` total embedded `.metallib` vs 4-tier `4.03 MB`), keeping zero CPU / zero `libc++` dependencies, a `12.86 MiB` binary (`13.9 MB` slim auto-update bundle), and **0 transcript changes** across all 15 frozen golden voice WAVs.
- **Strong-Typed Full Lifecycle Closure & Native OOV Personal-Name Memory (`PR #124`, `#132`, `#133`–`#139`)**:
  - Decomposed `core`, `lexicon`, `decoder`, `voice`, `ffi`, `metal`, and Swift bridge / Settings modules with explicit trait boundaries (`EntityScope`, `KeyStrokeBuffer`, `RollingContext`, `ComposingState`) and 8-dimensional Full Lifecycle Closure regression tests.
  - Natively integrated OOV personal-name memory capture, routing protection, consolidation, and evolution (`PR #132`), and preserved rolling left context for stub IMK clients (`PR #124`).
- **Continued `v0.44.0` Mode-Switching Ergonomics & Shuangpin Polish (Merged Community `PR #118` & `PR #121`, Closed `#115`, `#116`, `#117`)**:
  - **Zero-Permission Non-Conflicting Caps Lock Toggle (`PR #118`)**: Bare `Caps Lock` toggles Chinese/English instantaneously while clearing macOS's hardware Caps Lock LED via IOKit (with serialized `hidutil` delay override and guaranteed restoration on switch-away/exit), while `Shift + Caps Lock` retains real Caps Lock (`⇪ 大写` / `⇪ 小写` cursor toast) with zero Accessibility / Input Monitoring permissions.
  - **Customizable Menu Bar English Badge & `中 / 英` Toast (`PR #118`)**: Adds a toggleable menu bar English status badge with 4 styles (`[英]`, `En`, `[A]`, and sanitized 1–2 char custom glyphs with interior clip/scale-to-fit and `@MainActor` caching) plus unified `中 / 英` cursor toasts.
  - **Fix Shuangpin Fuzzy Pinyin (`#115`)**: Adds `expand_shuangpin_pair_with_fuzzy` and `shuangpin_initial_mask_with_fuzzy` in `chime-phonetics`, expanding fuzzy initials and finals **before** syllable lookup so Shuangpin fuzzy pairs whose raw pre-fuzzy syllable does not exist (`f+l -> huang`, `s+l -> shuang`, `d+b -> ding`, `l+f -> leng`, `r+d -> lai`) decode accurately across Xiaohe, Ziranma, and Microsoft Shuangpin.
  - **Fix Date Candidate Flash & Full Shuangpin Support (`#116`)**: Strips ephemeral date/time candidates before Stage-2 rescoring and Route-A merging before re-anchoring at slots `#2..#4`, and supports Shuangpin decoded readings (`日期`/`时间`/`星期`, e.g. `uijm`, `xkqi`, `xyqi`, `x;qi`) with zero habit pollution.
  - **Optional Reset to Chinese on Input-Source Switch (`#117`)**: Adds opt-in `reset_to_chinese_on_activate` (`ChimeInputSourceActivationPolicy`) to automatically restore Chinese mode when returning to Chime from another macOS input source while preserving inline English across normal window focus changes.
- **Continued `v0.43.1` macOS 15 Upgrade Reliability, Chord Safety & First-Principles Chinese Numeric ITN (Merged `PR #114`, Closed `#111`, `#112`)**:
  - **Eliminate Duplicate Chime Entries in macOS 15 Input Sources (`#111`)**: Moves app-update staging outside `~/Library/Input Methods/` (`~/Library/Application Support/Chime/.update-staging/`), detects canonical macOS 15 `com.apple.inputsources.plist` in `postinstall`, skips redundant `TISRegisterInputSource` on healthy launches, deduplicates legacy `com.apple.HIToolbox.plist` entries via `CFPreferences`, and restores the active input source across intentional restarts.
  - **Official Homebrew Cask (`#112`)**: Publishes and syncs `tyrchen/homebrew-tap` for 1-line `brew install --cask tyrchen/tap/chime`, `brew upgrade --cask tyrchen/tap/chime`, and clean uninstall.
  - **Fix Save-As (`Cmd+Shift+S`) Silent Flip to English & Modal Panel Z-Order**: Tracks `wasTargetDown` and `chordTainted` in `ChimeModifierToggleState` so releasing `Cmd` slightly before `Shift`/`Ctrl` in multi-modifier chords never arms a spurious English toggle, and elevates `CandidatePanel` / `StatusToastPanel` above modal Save sheets (`popUpMenuWindow + 2`).
  - **First-Principles Unified Chinese Numeric ITN & Global Operand Conservation (`chime-rewrite::numeric_itn`)**: Replaces 6 scattered numeric scanners with a single positional-boundary-aware lexer (`scan_zh_int_end`) and 3 orthogonal permanent primitives covering arithmetic/dimensions/equations (`8×14`, `3+5=8`, `100÷4=25`, `满300减50`), ratios (`16:9`), percentages/permille (`98.8%`, `5‰`), signed/sub-zero temperatures (`-5度`, `±0.5`), calendar dates (`3月8号`), ASCII & compound SI units (`64GB`, `8厘米`), and scale-preserving multi-digit cardinals (`一千元 → 1000元`, `第三十七个 → 第37个`, `三万五 → 3.5万`, `四零二 → 402`), applied consistently on Pass-2 `Keep` paths and enforced by operand-sequence conservation in `numeric_guard`.
- **Continued `v0.43.0` UI Customization, Pinyin Ergonomics & Hands-Free Voice (Merged PRs `#61` & `#108`, Closed `#56`, `#71`, `#76`, `#87`)**:
  - **Liquid Glass / Vibrancy Candidate Panel Material, Concentric Corner Radius & Padding (`PR #61`)**: Choose between macOS Vibrancy and macOS 26 Liquid Glass (with automatic fallback on macOS 14/15) in **Settings → Typography & Appearance**, with concentric corner-radius geometry (0–24 pt) and customizable vertical/horizontal padding plus live preview.
  - **Full-Pinyin Lone-Initial Shortcuts (`#56`, `PR #108`)**: Opt-in toggle that resolves single-letter initials (`d`, `h`, `m`, `n`) in Full Pinyin to their highest-frequency characters (`的`, `好`, `吗`, `你`), integrated with personal habit learning and leaving zero trace when disabled.
  - **Typeless-Style Dual-Mode Voice Hotkey (`#87`)**: Adds **Hold-to-Talk (default)**, **Hybrid Dual-Mode (short tap `< 0.32 s` latches hands-free recording; long hold finishes on release)**, and **Pure Toggle** trigger modes, backed by a deterministic chord-guarded `VoiceTriggerPolicy` state machine and instant tap-to-stop (skipping 180 ms release post-roll).
  - **Mainland Standard Variant Normalization (`#76`)**: Normalizes 12 strictly context-free non-standard pairs (`部份→部分`, `想像→想象`, `为甚么→为什么`, `像征→象征`, `接著→接着`, etc.) across both keyboard candidates (deduplicated) and voice transcripts (exempted in `raw` style), extensible/overridable via `~/Library/Application Support/Chime/variants.tsv`.
  - **Personal Dictionary Import Hardening & Clear Feedback (`#71`)**: Decodes UTF-8 (with/without BOM), UTF-16LE/BE, and GB18030/GBK; parses Sogou/Baidu pinyin-first `.txt` exports (`'ni'hao 词条`), space-separated rows, uppercase `.DICT.YAML`, bare CJK word lists (auto-annotated), and `.chimesync` / `.chimesync.gz` with security-scoped file access and explicit status feedback in Settings.
- **Continued `v0.42.0` Reliability, Hardware & UX Overhaul (10 Issues Closed)**:
  - **Apple Notes / DOIT IMK Compatibility & Zero-Privacy Diagnostics (`#105`)**: Clamps `attributedSubstring` strictly inside `client.length()`, wraps all `IMKTextInput` calls in `ChimeSafeIMK` ObjC `@try/@catch`, adopts TSM-attributed `NSAttributedString` markedText payloads and US-QWERTY `keyCode` fallback, and adds **Copy Diagnostics** / **Report Issue (GitHub)** actions in the menu bar and Settings (zero user text included).
  - **Personal Names, Custom Dictionaries & Jianpin Protection (`#100`, `#63`, `#31`)**: Silently upgrades `consolidated_entities` to `v3` so 3-char OOV personal names made of common characters survive consolidation; tags user-imported `dicts/*.imedict` layers and protects high-habit, negative-feedback-preferred, and user-dict exact/Jianpin candidates (e.g. `xjw → 肖军伟`, Xiaohe `mgnq → 蒙牛`) from disappearing on Route A async refresh.
  - **Voice Silence 0% GPU Parking, Long-Speech Thermal Pacing & Bluetooth Mic Recovery (`#101`, `#102`)**: Parks streaming previews at 0% GPU once trailing silence settles (`>= 250 ms`), caps GPU duty cycle to `<= 50%` on long utterances (`>= 8 s`) while keeping short `< 8 s` utterances snappy (`35 ms` floor), caches failed background `written_polish` sentences to stop retry loops, and adds `.AVAudioEngineConfigurationChange` recovery + startup retries + 750 ms zero-frame watchdog for Bluetooth HFP/SCO headsets (e.g. Shokz).
  - **Large-Display Candidate Bar & Ergonomics (`#98`, `#97`, `#106`, `#80`)**: Fixes grouped-form font preset alignment (`#98`), raises the candidate font ceiling to **`48 pt`** with screen-width-safe 5×5 grid clamping (`#97`), adds **Control key (`both_control` / `left_control` / `right_control`)** Chinese/English toggling (`#106`), and auto-expands the 5×5 grid on paging keys in horizontal single-row layout (`#80`).
- **Pure-Subtraction 3-Stage Orthogonal Voice Pipeline (`-2,090` Lines) & `chime replay-gate` (`clade:PM-33`)**:
  - **Three Orthogonal Stages (Stage A / B / C)**: Deleted `deliver_hygiene.rs` (`-732` lines of Wave 10/12 graduated scaffolds) and pruned obsolete hardcoded heuristics and two-hop RPC bridges across `edit_tagger.rs` (`-709` lines), `postprocess.rs`, and `worker.rs` (`-390` lines), consolidating offline voice into **Stage A (Acoustic + unified cached `HotwordBiasTrie`) → Stage B (Pre-Pass-2 `PersonalConfusionGraph` + `Qwen3-1.7B Rewrite-LoRA v16` with permanent `numeric_guard`/`entity_guard` + deterministic entity/ITN finalizer) → Stage C (unified script punctuation & spacing)**.
  - **4-Dimensional Real-History Regression Gate (`chime replay-gate` / `make replay-gate`)**: Adds the 100-case real-history benchmark (`benchmarks/voice_replay_gate_100.json`) verifying `100/100` zero-regression accuracy, `0/27 (0.00%)` false-positive corruption, warm real-WAV latency **`P50 108 ms`** / long **`P95 192 ms`**, and read-only `user_store.db` implicit-edit miner precision **`36/36 (100.0%)`**.
- **100% Offline Nightly Personalization Flywheel (`clade:RFC-121` Phase 1 + Phase 2)**:
  - **In-Field Manual Edit Observer & Two-Tier `PersonalConfusionGraph`**: Captures anchored multi-span LCS diffs whenever you manually correct voice dictation inside any app (`face one → phase 1`, `哭得 → CUDA`), synthesizes `<word> <N>` numeral-slot templates (`face <n> → phase <n>`), blocks mid-backspace prefix truncations, and enforces two-tier safety (`confirm == 1` soft Pass-1/Pass-2 bias only; `confirm >= 2` deterministic OOV/multi-token/template repair) while strictly protecting ordinary Chinese and English words (`Hugging Face`, `Face ID`).
  - **On-Device Personal Reranker + Pure-Metal `BI-12L` Top-4 Micro-LoRA (`< 650 ms`)**: Automatically runs during macOS idle windows (AC power + idle ≥ 15 min + nominal thermal + background QoS) to train an L2-anchored `< 50 KB` personal reranker and a `~65 KB` FP16 sparse top-4-layer `BI-12L` Micro-LoRA; gated by a **60-case General Canary Suite (`60/60`)** and monotonic holdout gain before atomic promotion, with transparent reports, 1-click rollback, and reset in **Settings → Lexicon & AI → Nightly Evolution**.
- **Voice Proper-Noun Fidelity & Cached `HotwordBiasTrie` Low-Latency Pipeline (`clade:RFC-119`)**:
  - **5,686-Term `tech-developer.imepack` (`v0.41.0`) + Daily `consolidated_entities` + Deterministic `entity_guard`**: Expands systems/AI/cloud terminology to `5,686` curated entries (auto-synced via `releases-manifest.json`), consolidates personal entities daily, and blocks `[CTX]` distractor hijacking (`Haiku` vs `H100`, `Rust AI` truncation) while preserving exact canonical casing.
  - **FNV-1a Cached `HotwordBiasTrie` + Pre-Pass-2 Deterministic Repair**: Shares one `< 1 µs` cached trie across streaming preview and `fn`-up finalization and pre-applies confirmed personal confusions before Pass-2 PLD, keeping `fn`-up latency crisp (`~105 ms` short / `~517 ms` long paragraph).
- **Full-Stack Zero-MLX Native Metal 3.1 Frontier**: Builds on `v0.40.0` `Rewrite-LoRA v16` universal Chinese spoken-number ITN (`93.3%` semantic, `0%` false edits on both negative suites, `< 0.05 ms` deterministic `numeric_guard`), zero-RAM `BI-12L` voice homophone rescue, Mac Pro `1.7B a8e4d4` 8-bit audio encoder, `11 MB` zero-C++ `Chime.app` main binary, and blind `test_holdout` Acc@1 **`95.35%`** (`p50 67.5 ms`, **`-89.7%`** CPU time).

- **Website & Interactive Live Demo**: [https://tyrchen.github.io/chime/](https://tyrchen.github.io/chime/)
- **Research Paper (PDF)**: [*Chime: High-Accuracy On-Device Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing 12-Layer Distillation, and Sub-500 MB Two-Tier Reranking*](https://tyrchen.github.io/chime/chime-paper.pdf) ([Typst sources in `paper/`](paper/))
- **Latest macOS Installer, Edit-Tagger, Dual Voice Packs & Cartridges (`v0.46.1`)**: [GitHub Releases](https://github.com/tyrchen/chime/releases/latest)

---

## Download & Installation (`v0.46.1`)

Requires **macOS 14.0 (Sonoma) / macOS 15 (Sequoia) / macOS 26 (Tahoe) or newer** on **Apple Silicon (`M1` / `M2` / `M3` / `M4` / `M5`)**.

### Install via Homebrew (Recommended)

```bash
brew install --cask tyrchen/tap/chime
```

Upgrade / uninstall:

```bash
brew upgrade --cask tyrchen/tap/chime
brew uninstall --cask tyrchen/tap/chime
```

### Direct Downloads

| Artifact | Direct Download | Size | Notes |
| :--- | :--- | ---: | :--- |
| **macOS Full Installer (`.pkg`)** | [**`Chime-v0.46.1-macos-arm64.pkg`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.pkg) | `203 MB` | Bundles **Tensa 0.17.1 Full-Stack Zero-MLX / Zero-`unsafe` Native Metal 3.1 / 4.1 NAX engine (0 C++ deps)** + **`v0.46.1` Universal Word-Level Polyphone Grounding + Calibrated Dynamic Entity Priors + Long-Sentence Fuzzy & 5×5 Grid Polish** + **`v0.46.0` `BI-12L r2 (e8_l8)` 14B Exact-SNLM 8-bit Keyboard Backbone (`229.6 MB`) + Tier-2 `min_candidate_chars = 4` Escalation Gate** + Browser Voice Freeze / IMK-AX Deadlock Cure + Exact Lexicon Candidate Preservation + 4,100+ Orthogonal Full-Stack E2E Verified + Nightly Flywheel + 3-stage orthogonal voice pipeline + `EAGLE-1L` + SmartPunct + `78 KB` streaming Causal Neural VAD v2 (`M1–M5` / `macOS 14.0+`); installs to `~/Library/Input Methods/Chime.app` for **passwordless `14.3 MB` slim future updates and automatic model/pack syncing** |
| **Portable App Bundle (`.zip`)** | [**`Chime-v0.46.1-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.zip) | `203 MB` | Unzip, drag `Chime.app` into `~/Library/Input Methods/`, and open once |
| **Slim App Auto-Update Bundle** | [**`Chime-app-v0.46.1-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.46.1/Chime-app-v0.46.1-macos-arm64.zip) | `14.3 MB` | App binary & resources only, used by the built-in silent updater |
| **Standalone Base Keyboard Model (`v0.46.0` · `BI-12L r2 e8_l8`)** | [**`chime-base-model-v0.46.0.zip`**](https://github.com/tyrchen/chime/releases/download/v0.46.0/chime-base-model-v0.46.0.zip) | `189 MB` | 14B Exact-SNLM listwise distilled 8-bit layer backbone (`229.6 MB` unzipped) + `EAGLE-1L` / `SmartPunct` / `LoraRouter` heads; auto-synced silently by the built-in updater |
| **Bidirectional Voice Edit-Tagger (`v0.28.4`)** | [**`chime-voice-edit-tagger-v0.28.4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.28.4/chime-voice-edit-tagger-v0.28.4.zip) | `74.4 MB` | 6-layer bidirectional `Qwen3-0.6B` 51K lossless-vocab 4-bit Native Metal 3.1 Pass 2 tagger (`~4.3 ms`, mathematically zero hallucination/truncation); 1-click install in **Settings → Voice Input** |
| **Unified Polish & Rewrite LoRA (`v0.40.0` · `v16`)** | [**`chime-rewrite-lora-qwen3-1.7b-r16-v16.zip`**](https://github.com/tyrchen/chime/releases/download/v0.40.0/chime-rewrite-lora-qwen3-1.7b-r16-v16.zip) | `15.3 MB` | Rank-16 `v16` universal Chinese spoken-number ITN + open-domain homophone/swallowed-syllable polish LoRA mounted on the single resident `Qwen3-1.7B` rewrite worker (`93.3%` semantic numeric ITN, `0%` false edits on both negative suites, `KEEP p50 23 ms`) |
| **Standard Voice Pack (`0.6B`, Default)** | [**`chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip) | `456 MB` | Default tier: `Wave 15` Joint QAT (`a4e8d4-g64`) paired with `v0.38.0` zero-RAM `BI-12L` Bayesian homophone rescue, bilingual tech biasing, ITN & false-start rollback, `0/10` silence echo; 1-click install in **Settings → Voice Input** |
| **Mac Pro Voice Pack (`1.7B`, `v0.38.0` 8-bit Audio)** | [**`chime-voice-pro-1.7b-a8e4d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.38.0/chime-voice-pro-1.7b-a8e4d4-g64.zip) | `1.12 GB` | Mac flagship tier: `Qwen3-ASR-1.7B` 8-bit audio encoder (`a8e4d4-g64`) + auto-synced `acoustic_enc_a8e4d4_r24` LoRA for high-fidelity Mandarin tones & code-switching; 1-click toggle in **Settings → Voice Input** |
| **Classical Poetry & Guwen Pack (`v0.41.0`)** | [**`classics-poetry.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.41.0/classics-poetry.imepack.zip) | `15 MB` | `266,816` classical entries + `231,593` `Tab` chains + 12L SNLM-anchored Rank-8 LoRA (`4.14 MB`) |
| **Developer Bilingual Pack (`v0.41.0`)** | [**`tech-developer.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.41.0/tech-developer.imepack.zip) | `3.9 MB` | `5,686` Systems/AI/Cloud bilingual entries + exact casing + voice hotword biasing + 12L SNLM-anchored Rank-8 LoRA (`4.14 MB`) |
| **Optional Bidir Tier-2 (`v0.46.0` · `Judge v6 1.7B 8L Q4`)** | [**`chime-tier2-judge-v6-17b-8l-q4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.46.0/chime-tier2-judge-v6-17b-8l-q4.zip) | `348 MB` | 8-layer bidirectional `Qwen3-1.7B` Q4 cross-encoder (`402.7 MB` unzipped) paired with `min_candidate_chars = 4` gating (`10.1%` escalation) reaching **`95.84%`** blind `test_holdout`; unzip into `~/Library/Application Support/Chime/models/tier2` or pick in Settings (5-min idle auto-unload) |
| **SHA-256 Checksums** | [**`SHA256SUMS.txt`**](https://github.com/tyrchen/chime/releases/latest/download/SHA256SUMS.txt) | `1 KB` | Release integrity checksums across installers, edit-tagger, LoRA, dual voice packs, cartridges, and Tier-2 |

> **Apple Notarized + Passwordless Slim Upgrades + Dual-Tier Automatic Model Sync (`v0.26.0`)**:
> - Both `.pkg` and `.zip` are signed with **Apple Developer ID (Hardened Runtime + Secure Timestamp), notarized by Apple Notary Service, and offline-stapled**, paired with a built-in zero-telemetry updater (`SHA-256` + `Developer ID` verification, toggleable in Settings).
> - Subsequent upgrades download only a **`16 MB` slim app bundle** silently without password prompts; if newer base or voice model versions are published in `releases-manifest.json`, already-installed models are **automatically SHA-256 verified and updated in the background**.

### Installing `.imepack` Cartridges

You can hot-mount `.imepack` cartridges with **zero restart**:
- **1-Click Built-In Store (Recommended)**: Click `[中]` in the macOS menu bar -> **Settings (`偏好设置…`)** -> **Lexicon & AI (`词库与 AI`)**, and click **Install / Update** next to `classics-poetry` or `tech-developer`.
- **Local File Import**: Click **Import Dictionary or `.imepack`…** in Settings to import local `.imepack.zip`, `.scel`, or `.dict.yaml` files.
- **Via CLI**:
  ```bash
  chime pack install ~/Downloads/classics-poetry.imepack.zip
  chime pack install ~/Downloads/tech-developer.imepack.zip
  chime pack list
  ```
  Cartridges live in `~/Library/Application Support/Chime/packs/` and share the single `139.6 MB` BI-12L base model in Unified Memory.

---

## Key Capabilities

1. **BI-12L `SOUP-50 + SNLM` Distilled Backbone + Native `EAGLE-1L` Ghost Tab & Smart Punctuation (`v0.17.0`)**:
   - Pruned to **12 layers** via Born-Again + online `Qwen3-14B-Base` distillation model soup (`SOUP-50`) and native **Self-Normalizing LM Head (`SNLM`)** sparse candidate gathering (skipping full 36K `lm_head` matmul + `logsumexp`), cutting base size `-26.6%` (`190.3 MB → 139.6 MB`) and Metal latency `~30%` (`13.1 ms/keystroke p50`) while lifting solo blind holdout `+1.48%` to **`93.76%`**!
   - **Zero-Latency Async `EAGLE-1L` Ghost Tab (`8.3 MB` 4-bit) + `SmartPunctHead` (`1.1 MB` FP16)**: Shares the same 12L hidden state at lowest worker priority (preempted instantly on new keystrokes) with calibrated confidence & anti-repetition gating to surface crisp post-commit phrase continuations (`周末有空的话我们一起 -> ⇥ 出去玩`) and punctuation (`你明天下午有空吗 -> ⇥ ？`) via `Tab`, independently toggleable in Settings.
   - **Compact `< 500 MB` Optional Tier-2 (`481 MB 14B-BI-16L` 4-bit QAT)**: Distilled directly from `Qwen3-14B-Base` with Group-64 4-bit QAT (`0.0049 nats` gap) and calibrated defaults (`margin = 2.2`, `alpha = 0.45`, `14.8%` escalation), matching `2.27 GB 4B` at **`94.36%`** blind holdout (**`MRR 0.9543`**, **`96.26%` Dev**, `p50 93.4 ms`) with 5-min idle auto-unload and cross-window RAM-only entity memory.
2. **Zero-Jitter Swift 6 Native UX (`v0.14.0` Overhaul)**:
   - **Rock-Solid Candidate Bar**: Composition-session vertical anchor & above/below orientation lock, constant compact row height, disabled implicit `CATransaction` animations, and position preservation during async neural refreshes completely eliminate vertical panel jumping.
   - **Zero Duplicate `Shift` Toasts**: `deviceIndependentFlagsMask` deduplication + `150 ms` toggle cooldown + post-`setMarkedText` validated caret geometry ensure the `中 / En` indicator appears once at the true caret; includes hover highlights and 4-edge multi-monitor clamping.
   - **Minimal Compact Bar + Offline Emoji & Kaomoji (`v0.14.1`)**: Decluttered compact bar keeps only a clean `⌄` expand control; 100% offline Unicode Emoji & Kaomoji suggestions (`笑哭 -> 😂`, `开心 -> 😄 / ヽ(✿ﾟ▽ﾟ)ノ`, browse via `biaoqing` / `yanwenzi`) work across all schemes, never steal `#1` or pollute LM context, and offer independent Preferences toggles (including optional IDE quiet mode).
   - **Full Pinyin, Shuangpin, Skeletons & 4-Operator Motor-Slip Recovery**: Full Pinyin, initial abbreviations (`wsm -> 为什么`), **Xiaohe / Ziranma / Microsoft Shuangpin**, zero-bloat algebraic fuzzy Pinyin, and 4 single-step error operators (adjacent swap `shaungpin -> 双拼`, QWERTY neighbor `shuruga -> 输入法`, key repeat `mohuyign -> 模糊音`, geminate boundary elision `chunuanhuakai -> 春暖花开`).
3. **Mainstream IME Ergonomics, Dual-Mode English Auto-Correction & Auto-Spacing**:
   - **Modeless Code-Switching + Configurable Inline `Shift` Mode**: Seamless mixed decoding (`woshiyongmacoshegithub -> 我使用 macOS 和 GitHub`, `bangworeviewzhegepr -> 帮我 review 这个 PR`, leading-uppercase English) plus Sogou/Doubao-compatible Left/Right `Shift` English toggling (`En` menu bar indicator).
   - **Dual-Mode English Spelling Auto-Correction (1-Key `Backspace` Undo)**: Zero-RAM `mmap` binary-search recovery across Chinese mixed mode and inline `En` mode (`reivew -> review`, `kubernets -> Kubernetes`, `definately -> definitely`), exempting terminals and camelCase identifiers.
   - **Smart Spacing & Punctuation**: Configurable Chinese↔English/number auto-spacing, `⌃.` full/half-width punctuation with decimal (`3.14`) and time (`12:30`) exemptions, customizable `- / =`, `[ / ]`, `, / .` paging, and `; / '` 2nd/3rd candidate quick-select.
4. **Zero-Copy `CHIMED02` Lexicon, Full-Poem `Tab` Chaining & Multi-LoRA Cartridges**:
   - `400,000+` lossless-slimmed core entries (`19.7 MB`) + sorted 16-byte FNV-1a continuation table mapped via `mmap` in `< 0.8 ms`, enabling stateful `Tab` verse chaining across classical poetry and prose with anti-repeat disambiguation.
   - Native pure-Rust importers for **Sogou `.scel`**, **Baidu `.bdict`**, **Rime `.dict.yaml`**, **TSV**, and **macOS Text Replacements**, backed by `SQLite` (`WAL`) online habit learning.
   - **Rank-Stacked Multi-LoRA + Couplet-Aware Simplex Router**: Dynamically gates 12L SNLM-anchored Rank-8 FP16 LoRAs (`4.14 MB` each) by host app Bundle ID, lexical cues, and regulated-verse cadence.

---

## Architecture & Official Benchmarks

```text
Keystrokes + Sliding 96-Char Context + Host Bundle ID
                       │
                       ├────────────────────────────────────────────────┐
                       ▼                                                ▼
┌─────────────────────────────────────────────┐  ┌─────────────────────────────────────────────┐
│ Fast Path · Zero-Copy Lattice (< 0.8 ms)    │  │ Async Route A · BI-12L SNLM + Sidecar Heads │
│  • mmap CHIMED02 core (19.7 MB) + packs     │  │  • BI-12L SOUP-50 SNLM (139.6 MB, 36K)      │
│  • Fuzzy algebra + 4-op typo + SQLite store │  │  • Sparse SNLM Gather + Optional 481MB T2   │
│  • Instant non-blocking keystroke feedback  │  │  • EAGLE-1L Ghost Tab (8.3MB) + SmartPunct  │
└──────────────────────┬──────────────────────┘  │  • Rank-Stacked 12L SNLM-LoRA Routing       │
                       │                         └──────────────────────┬──────────────────────┘
                       └───────────────────────┬────────────────────────┘
                                               ▼
                     Session-Anchored Zero-Jitter Swift 6 IMK Panel
```

### Measured End-to-End Accuracy Progression (5 Official Suites · 22,328 Prompts)

> Strict zero-leakage protocol: `test_holdout.tsv` (1,010 cases) and `test_holdout_10k.tsv` (10,000 open-domain sentences) are strictly blind holdouts — individual rows have never been inspected or used in training or hyperparameter tuning.

| Release & Architecture | Model Size | `contextual_open` (60) | `dev_suite` (1,258) | Blind `test_holdout` (1,010) | `dev_suite_10k` (10,000) | Blind `test_holdout_10k` (10,000) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.10.0` · 6L `Qwen3-0.6B` Rerank (24K) | `64.2 MB` | — | `86.01%` | `70.89%` | — | — |
| `v0.12.2` · 8L `Qwen3-4B` Distill Rerank (36K) | `87.8 MB` | — | `89.51%` | `75.84%` | — | `66.45%` |
| `v0.13.0` · 8L `Qwen3-4B` Distill + Route A | `87.8 MB` | — | `91.49%` | `83.66%` | `77.00%` | `75.31%` |
| `v0.14.0` · 28L `Qwen3-14B` Distill + 4× Fused Route A | `256.7 MB` | `93.33%` (`Hit@3 98.3%`) | `93.16%` (`Hit@5 97.9%`) | `90.00%` (`+6.34%`) | `81.34%` (`+4.34%`) | `79.70%` (`+4.39%`) |
| `v0.15.0` · BI-18L `e8_l4` Mixed-Precision + Dual-Proposal Route A | `190.3 MB` (`-26%`) | `93.33%+` | `93.80%` (`Hit@5 98.4%`) | `90.59%` (`Hit@5 95.5%`) | `81.82%` (`Hit@5 91.5%`) | `80.93%` (`Hit@5 90.6%`) |
| `v0.15.5` · Lossless `RouteABeamCache` + Shuangpin Omission | `190.3 MB` | `95.0%+` | `95.31%` (`Hit@5 98.9%`) | `92.28%` (`Hit@5 96.3%`) | — | `81.55%` (`Hit@5 91.1%`) |
| `v0.16.0` · + Optional Two-Tier `Qwen3-4B 4-bit` (18.7% gated) | `190.3 MB` (+2.27 GB) | `96.7%+` | `95.63%` (`Hit@5 98.9%`) | `94.36%` (`p50 147 ms`) | — | `84.58%` (`Hit@5 91.05%`) |
| `v0.17.0` · BI-12L `SOUP-50 + SNLM` Solo Tier-1 | `139.6 MB` (`-26.6%`) | `95.0%+` | `95.31%` (`Hit@5 99.1%`) | `93.76%` (`+1.48%`, `p50 91.9 ms`) | — | `82.07%` (`Hit@5 91.25%`, `p50 90.5 ms`) |
| `v0.17.0` · + Optional `<500 MB` `14B-BI-16L` Tier-2 (14.8%) | `139.6 MB` (+481 MB) | `96.7%+` | `96.26%` (`MRR 0.976`) | `94.36%` (`MRR 0.9543`, `p50 93.4 ms`) | — | — |
| **`v0.18.0–v0.22.0` · Dynamic Entities + Route-A Mixed Jianpin + `.chimesync` Sync (Solo)** | **`139.6 MB`** | **`95.0%+`** | **`95.31%`** (`MRR 0.9707`) | **`94.06%`** (**`MRR 0.9530`**, `code_switch +5.08%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.18.0–v0.22.0` · + Optional `<500 MB` `14B-BI-16L` Tier-2 (14.5%)** | **`139.6 MB` (+481 MB)** | **`96.7%+`** | **`96.10%`** (`MRR 0.9746`) | **`94.55%`** (`MRR 0.9560`) | — | — |
| **`v0.35.0` · `v0.30.0` BI-12L + Learned Fusion + Shared Prefix KV + Polyphone Priors (MLX)** | **`139.6 MB`** | **`95.0%+`** | **`95.47%`** (`MRR 0.9711`) | **`95.54%`** (`p50 88.0 ms`, `polyphone 100%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.36.0–v0.45.6` · Tensa 0.12 Full-Stack Zero-MLX / Zero-`unsafe` Native Metal 3.1 (`v0.30.0` BI-12L `e8_l4` + Browser Voice Freeze Cure & Exact Candidate Preservation + 4,098 Flight-Recorder Orthogonal E2E + `Rewrite-LoRA v16` · 0 C++ Deps)** | `139.6 MB` | `95.0%+` | `95.55%` (`Hit@3 98.81%`) | `95.54%` (`p50 67.5 ms`, `-89.7%` CPU) | — | `80.27%` *(apples-to-apples `v0.45.6+`)* |
| **`v0.46.0–v0.46.1` · `BI-12L r2 (e8_l8)` 14B Exact-SNLM Listwise 8-Bit Backbone + Metal 4.1 NAX + Word-Level Polyphone & Dynamic Entity Calibration (Solo)** | **`229.6 MB`** | **`95.0%+`** | **`95.71%`** (**`+0.16 pp`**, `MRR 0.9718`) | **`95.64%`** (**`Hit@5 98.22%`**, `MRR 0.9685`) | — | **`80.45%`** (**`+18 cases`**, `MRR 0.8411`) |
| **`v0.46.0–v0.46.1` · + Optional `Judge v6 (1.7B 8L Q4)` Tier-2 (`min_chars=4`, `10.1%` esc.)** | **`229.6 MB` (+402.7 MB)** | **`96.7%+`** | — | **`95.84%`** (**`+0.30 pp`**, `MRR 0.9695`) | — | **`80.27%`** (`p50 64.5 ms`) |

### `v0.46.1` Full-Stack Zero-MLX Native Metal 3.1 / 4.1 vs `v0.35.0` MLX Measured Benchmarks (Apple M5 Pro)

| Benchmark / Metric | `v0.35.0` MLX Baseline | `v0.46.1` Full-Stack Zero-MLX Native Metal | Improvement |
| :--- | ---: | ---: | :--- |
| **Blind `test_holdout` (1,010 cases, `beam=6`) Acc@1 / Hit@3** | `95.25% / 97.23%` | **`95.35% / 97.43%`** | **`+0.10% / +0.20%`** (`MRR 0.9627 → 0.9640`) |
| **Blind `test_holdout` Latency `p50 / p95 / p99`** | `83.8 / 302.2 / 383.8 ms` | **`67.5 / 226.3 / 264.1 ms`** | **`-19.4% / -25.1% / -31.2%`** (`dev_suite p50 40.7 ms`) |
| **Active Peak Physical Footprint (`phys_footprint`)** | `486.7 MiB` | **`306.3 MiB`** | **`-180.4 MiB (-37.1%)`** |
| **Total CPU Time (user+sys) / Instructions Retired** | `104.77 s` / `1,317.7B` | **`10.75 s` / `121.9B`** | **`-89.7% (9.75× less CPU)` / `10.81×` fewer instructions** |
| **`Chime.app` Main Binary / Slim Update Zip / `mlx.metallib`** | `28 MB` / `18.2 MB` / `1.4 MB` | **`11 MB` / `13.2 MB` / `0 B`** | **`-61%` binary, zero `libc++`, `~6.7×` faster release build** |
| **Offline Voice (`Pro 1.7B` + Stream VAD + Pass 2 `SPEC_K=7`)** | VAD `25 ms` · P1 `229 ms` · P2 `173 ms` | **VAD `0.05 ms` · P1 `47–119 ms` · P2 `93–152 ms`** | **`300×+` VAD, `2–3×` voice E2E speedup (100% lossless)** |

### Offline Bilingual Voice ASR & Chime Deliver Protocol v1 Progression (`v0.19.0 → v0.46.1` · Wave 5 → Tensa 0.17 Zero-`unsafe` Metal 4.1 Engine + Browser Freeze-Free HUD Preview + 3-Stage Orthogonal Voice Pipeline + Unified Numeric ITN + Dual-Mode Hands-Free & Variant Normalization + `Rewrite-LoRA v16`)

| Release & Model (`120K`-Vocab `Qwen3-ASR`) | Size | `FLEURS` CER ↓ | `ASCEND` Real CS ↓ | Biased Tech / Grad | `Deliver-75` (`Act` / `FR` / `Sil`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base · Original `Qwen3-ASR-0.6B` PTQ (`a4e8d4`) | `470 MB` | `5.11%` | — | — | — |
| `v0.19.0` · Wave 6 Anti-Echo QAT (`a4e8d4`) | `470 MB` | `4.81%` | — | `4.03%` / `85.3%` | `11.89%` (`74/75` · `1/18` · `0/10`) |
| `v0.19.5` · Wave 7 `Act-4×` QAT (`a4e8d4`) | `470 MB` | `4.65%` | — | `4.50%` / `85.3%` | `8.53%` (`75/75` · `0/18` · `0/10`) |
| `v0.20.0` · Wave 8 TechAudio QAT (`a8e8d4`) | `559 MB` | `4.50%` | — | `2.48%` / `96.0%` | `7.63%` (`75/75` · `0/18` · `0/10`) |
| Wave 9 · Joint Enc-Dec QAT (`a4e8d4` / `a8e8d4`, `12×` smaller gap) | `470 / 559 MB` | `4.79% / 4.86%` | — | `1.32%` / **`100%`** | `7.78%` (`75/75` · `0/18` · `0/10`) |
| `v0.21.0` · Wave 10 Joint Enc-Dec QAT + Modes H–M2 (`a8e8d4`) | `486 MB` | `4.81%` | — | **`0.85%` / `98.7%`** | `8.48%` (`74/75` · `0/18` · `0/10`) |
| **`v0.22.0` · Wave 15 Standard `0.6B` (Pro-1.7B KD + Joint QAT `a4e8d4`)** | **`460 MB (.zip)`** | **`5.30%`** | **`8.10%`** (`-2.1×`) | `W12-Grad 23/24` | **`5.58%`** (**`75/75`** · **`0/18`** · **`0/10`**) |
| **`v0.22.0` · Mac Pro Flagship `1.7B` (S2 Joint QAT `a4e8d4`)** | **`853 MB (.zip)`** | **`4.71%`** | **`5.79%`** (`-3.0×`) | `W12-Grad 24/24` | **`5.04%`** (**`75/75`** · **`0/18`** · **`0/10`**) |
| **`v0.38.0` · Pro `1.7B a8e4d4` (8-bit Audio Enc + `acoustic_enc_a8e4d4_r24`) + Zero-RAM `BI-12L` Rescue** | **`1.12 GB (.zip)`** | **`a8` Tone Fidelity** | **Open-Domain Rescue `92.5%` (`37/40`)** | **Neg False-Edit `0.00%` (`0/20`)** | **`0%` Deletion · Clean `+2–4 ms`** |
| **`v0.39.0` · `Rewrite-LoRA v15` (Open-Domain Homophone/Swallow M3) + Zero-RAM `BI-12L` Joint Rescue** | **`+15.3 MB LoRA`** | **Standalone P2 `57.5%` (`+27.5 pp`)** | **Joint Open-Domain `95.0%` (`38/40`)** | **Neg False-Edit `0.00%` (`0/20`)** | **`0` Deletions · `KEEP p50 22 ms`** |
| **`v0.40.0` · `Rewrite-LoRA v16` (Neuro-Symbolic Universal Chinese Numeric ITN) + Fidelity Verifier** | **`+15.3 MB LoRA`** | **Numeric ITN `90.0%` (`93.3%` sem.)** | **Num Neg False `0.00%` (`0/24`)** | **Hom Neg False `0.00%` (`0/20`)** | **`KEEP p50 23 ms` · `100%` Exact Math** |
| **`v0.41.0` · Nightly Personalization Flywheel (`PersonalConfusionGraph` + Reranker + `BI-12L` Micro-LoRA) + `entity_guard` + 5,686-Term `tech-developer` + Cached `HotwordBiasTrie`** | **`+65 KB Micro-LoRA`** | **60-Case Canary `60/60`** | **Personal Gain `+8.1%`** | **`tech-developer` `5,686` terms** | **Short `~105 ms` · `< 650 ms` Nightly Train** |
| **`v0.41.1` · 3-Stage Orthogonal Voice Pipeline Pruning (`-2,090` lines) + `chime replay-gate` 4D Gate** | **`-2,090` lines** | **100-Case Gate `100/100`** | **False-Pos `0.00%` (`0/27`)** | **DB Miner `100%` (`36/36`)** | **Warm WAV `P50 108 ms` · Long `P95 192 ms`** |
| `v0.42.0` · Silence 0% GPU Parking + Long-Speech Thermal Pacing + Bluetooth HFP Recovery + IMK Hardening | 0 Extra Weights | 100-Case Gate `100/100` | False-Pos `0.00%` (`0/27`) | Trailing Silence `0%` GPU | Short `<8s` `35 ms` Floor · Long `<=50%` Duty |
| **`v0.43.0–v0.45.6` · Tensa 0.12 `tensa-qwen3-asr` + Browser Freeze-Free HUD Preview + Typeless Hybrid Dual-Mode + Variant Normalization + Unified Deterministic Chinese Numeric ITN (Classical Guard E5, SI/Clock Protection, Arithmetic Chinese Punctuation & Fast-Skip) & Operand Conservation** | **0 Extra Weights** | **100-Case Gate `100/100`** | **False-Pos `0.00%` (`0/27`)** | **1 Lexer + 3 Primitives `<0.1 ms`** | **Math/SI Accurate, Literary Hanzi 35ms Fast-Skip** |

- **`v0.22.0` Highlights (Apple Silicon Metal)**:
  - **Dual-Tier Offline Voice (`460 MB` Standard vs `853 MB` Mac Pro)**: Switch between tiers in **Settings → Voice Input**. `Wave 15 0.6B` shrinks `-90 MB` vs `v0.21` (`550 → 460 MB`) while cutting real human Mandarin-English code-switched (`ASCEND`) CER **2.1×** (`17.22% → 8.10%`) with **`75/75 (100%)`** `Deliver-75` accuracy and **`5.58%`** Deliver CER. Optional **`Mac Pro 1.7B`** reaches `4.71%` `FLEURS`, `5.79%` `ASCEND`, and `5.04%` Deliver CER (`24/24` graduation).
  - **AirDrop `.chimesync` Personal Lexicon Sync**: Export/import an idempotent snapshot of personal unigrams, bigrams, app affinities, and negative feedback from macOS Settings to sync directly to Chime on iPhone over AirDrop — 100% offline.
  - **Keyboard Pinyin + Cross-Modal Closed Loop**: Maintains **`94.06%`** solo / **`94.55%`** Two-Tier blind holdout (`MRR 0.9560`) while automatically feeding keyboard corrections of voice homophones back into lifetime Phonetic RAG memory.

---

## Train an Air-Gapped Private Personal Style `.imepack`

Fine-tune a strictly local 12L SNLM-anchored Rank-8 personal style cartridge (`private_pack: true`) from your Markdown essays or notes **100% locally on Apple Silicon GPU (`mps`)** without uploading a single byte:

```bash
# 1. Extract sanitized paragraphs, personal words, and bigrams into an ephemeral folder
#    (automatically strips URLs, emails, API tokens, code blocks, and YAML frontmatter)
uv run --python 3.12 --no-project --with jieba --with pypinyin \
  python tools/prepare_pack_corpora.py \
  --personal-posts ~/Notes/essays \
  --private-out /tmp/chime_private_personal

# 2. Train a 4.14 MB BI-12L SNLM-Anchored Rank-8 LoRA on Apple Silicon Metal
uv run --python 3.12 --no-project --with torch --with safetensors --with transformers \
  --with datasets --with huggingface_hub --with mlx --with numpy \
  python tools/colab_train_loras.py \
  --q4-model-dir dist/base_neural \
  --vocab dist/base_neural/vocab.json \
  --private-txt /tmp/chime_private_personal/personal_lora_corpus.txt \
  --private-out-lora /tmp/chime_private_personal/personal_lora.safetensors \
  --steps 320

# 3. Package & install into ~/Library/Application Support/Chime/packs/, then scrub /tmp
cargo run --release -p chime-cli -- pack build /tmp/chime_private_personal/personal-style.imepack \
  --id personal-style \
  --name "Personal Writing Style" \
  --routing always \
  --lora-scale 0.75 \
  --private \
  --tsv /tmp/chime_private_personal/personal_lexicon.tsv \
  --ngrams /tmp/chime_private_personal/personal_ngrams.tsv \
  --lora /tmp/chime_private_personal/personal_lora.safetensors

cargo run --release -p chime-cli -- pack install /tmp/chime_private_personal/personal-style.imepack
rm -rf /tmp/chime_private_personal
```

---

## Workspace Structure & Building from Source

| Path | Description |
| :--- | :--- |
| `crates/phonetics` | Mandarin syllable algebra, Xiaohe/Ziranma/MS Shuangpin, dynamic fuzzy expansion, 4-operator motor-slip model, and code-switch phonotactics |
| `crates/lexicon` | Zero-copy `mmap` `CHIMED02` binary dictionary, $O(\log C)$ FNV-1a verse continuations, `.scel`/`.bdict`/Rime importers, and `SQLite` (`WAL`) user habit store |
| `crates/decoder` | Dual-track beam lattice decoder, probability-space separation, context next-verse promotion, and anti-jitter freeze window |
| `crates/metal` | **Full-stack zero-MLX native Apple Metal 3.1 runtime** (AOT `.metallib` powering keyboard `BI-12L` / `Multi-LoRA` / `EAGLE-1L` / `SmartPunct`, optional `Tier-2`, `BidirEditTagger`, `Qwen3-1.7B` Rewrite, and `Qwen3-ASR` with zero `libc++` dependencies) |
| `crates/neural` | Native Metal 3.1 BI-12L `SNLM` `Qwen3` transformer, Shared Prefix KV beam search, `EAGLE-1L` Ghost Tab, `SmartPunctHead`, optional `14B-BI-16L` Tier-2, and Rank-Stacked Multi-LoRA |
| `crates/rewrite` | Isolated `--rewrite-worker` acting as the single resident `Qwen3-1.7B-Instruct` 4-bit owner for selected-text rewriting and voice Pass-2 polish (with priority preemption and idle exit) |
| `crates/voice` | 100% offline `Qwen3-ASR` bilingual voice engine (`HotwordBiasTrie`, log-prob Pass-2 gating, `BidirEditTagger`, Hysteresis VAD Min-Cut, lifetime Phonetic RAG, and `worker_guards`) |
| `crates/core` | 32-slot LRU session state machine, async Route A (`route_a.rs`) & push-wake scheduler, TOML tuning config, runtime counters, cross-window entity memory, and `.imepack` v2 manager |
| `crates/ffi` | Stateless C ABI boundary bridging Rust engine and Swift 6 host |
| `apps/cli` | `chime` CLI (`decode`, `dict-build-base`, `dict-compile`, `pack`, `corpus-export`, `eval`, and `bench` suites) |
| `macos/` | Swift 6 `@MainActor` `InputMethodKit` app bundle (`Chime.app`), session-anchored candidate bar, `5x5` grid, verified zero-telemetry updater, and Settings UI |
| `tools/` | `BI-12L` / `BI-16L` distillation & QAT (`train_tier1_bi12l.py`, `train_tier2_bi12l.py`), `EAGLE-1L` & SmartPunct trainers, 12L SNLM-LoRA (`colab_train_loras.py`), and MLX quantization |
| `paper/` | Research paper in Typst (`chime-paper.typ`, `figures.typ`), reproducible Metal ablation results, and arXiv LaTeX bundle (`paper/arxiv/`) |
| `site/` | Static GitHub Pages landing page, interactive `Tab` poetry demo, benchmark table, and `.imepack` download hub |

```bash
# Format check, strict clippy pedantic lints (-D warnings), and all unit + doc tests
make fmt && make lint && make test

# Run official Route A accuracy & Metal latency benchmarks
make bench-dev
make bench-test

# Build, sign, and install ~/Library/Input Methods/Chime.app
make install-macos

# Build release .pkg, .zip, public 12L .imepack.zip cartridges, and SHA256SUMS.txt
make release-artifacts

# Compile research paper PDF (Typst) and arXiv pdflatex tarball
make paper-arxiv
```

---

## Privacy & Security

- **Zero Keystroke Network Access**: Typing never triggers any network call, device fingerprint, or telemetry upload; every keystroke, `SQLite` user habit, and `.imepack` adapter stays strictly on your Mac. (The optional 24-hour update check performs an ephemeral cookie-free read-only GET of `releases-manifest.json` and can be disabled anytime in Settings.)
- **Hardware Password Bypass**: Automatically checks macOS `IsSecureEventInputEnabled()` and yields immediately whenever a password field, SSH passphrase prompt, or 1Password/Keychain dialog is focused.
- **Memory Safety**: `#![forbid(unsafe_code)]` enforced across all pure-logic Rust crates (`phonetics`, `decoder`, `neural`, `core`, `cli`), isolating `unsafe` solely to a read-only `mmap` wrapper in `lexicon` and the thin C FFI shim in `ffi`.

---

## Citation

If you find Chime, its Route A Pinyin-constrained neural decoder, distillation pipeline, or Rank-Stacked Multi-LoRA `.imepack` design useful in your research or systems work, please cite:

```bibtex
@article{chen2026chime,
  title   = {Chime: Sub-3ms On-Device Neural Pinyin Input via Manifold-Aligned Distillation and Rank-Stacked Multi-LoRA Cartridges},
  author  = {Chen, Tian},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/tyrchen/chime}
}
```

## License

Licensed under `MIT + NO CLAUDE` (`MITNC-1.0`) — see [LICENSE](LICENSE). Third-party open lexical attributions are listed in [NOTICE](NOTICE).
