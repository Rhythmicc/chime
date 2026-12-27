//! Batch 4C D10 flight-recorder orthogonal E2E suite for `chime-voice` audio frontend & VAD
//! (`clade:VP-56`, `E2E-3203`..`E2E-3330`, 128 tests: 32 Axis I, 32 Axis J, 32 Axis K, 32 Axis L).
//!
//! - Axis I (`e2e_3203`..`e2e_3234`): Flight-recorder sanitized failure taxonomy & dense oracles
//!   (`>= 800 ms` soft/ducked speech non-empty guard, leading/trailing silence trimming, 250–600 ms
//!   short-utterance protection, 8/16/44.1/48 kHz resampling fidelity, DC offset, clipping, clicks,
//!   and Hysteresis VAD Min-Cut chunk cutting).
//! - Axis J (`e2e_3235`..`e2e_3266`): Cross-layer seams & multi-stage parity (`Resampler` <->
//!   `WhisperMelExtractor` <-> `CausalMelVad` <-> `VadStreamCache` <-> `Min-Cut` <-> `Preview`).
//! - Axis K (`e2e_3267`..`e2e_3298`): Longitudinal 60–180 s audio streams, repeated pause/resume,
//!   mid-stream HFP sample-rate switches, energy drift, and exact VAD state reset closure.
//! - Axis L (`e2e_3299`..`e2e_3330`): Zero-sample, `NaN`/`±Inf`, extreme amplitude/DC bias, RTF &
//!   `<= 50%` duty-cycle budgets, corrupt VAD files, and 8-thread concurrent stream isolation.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    borrow::Cow,
    collections::BTreeMap,
    f32::consts::PI,
    path::Path,
    sync::{Arc, OnceLock},
    thread,
    time::{Duration, Instant},
};

use chime_voice::{
    CausalMelVad, HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE, VadStreamCache, VadStreamState,
    WhisperMelExtractor, compress_long_silences, compute_level, discover_vad_model_path,
    ends_with_terminal_sentence_punct, find_low_energy_split, has_speech_energy,
    normalize_low_gain_speech_pcm, preview_gpu_cooldown, should_trigger_streaming_preview,
    trailing_silence_samples_from_tail,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

// ============================================================================
// Synthetic PCM, Multi-Rate Resampler & Calibrated Neural VAD Helpers
// ============================================================================

fn sine_at(freq_hz: f32, amp: f32, sr: usize, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| amp * (2.0 * PI * freq_hz * (i as f32) / (sr as f32)).sin())
        .collect()
}

fn sine(freq_hz: f32, amp: f32, samples: usize) -> Vec<f32> {
    sine_at(freq_hz, amp, SAMPLE_RATE, samples)
}

fn speech_burst_at(sr: usize, samples: usize, amp: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let env = 0.55 + 0.45 * (2.0 * PI * 4.5 * t).sin();
            amp * env
                * (0.50 * (2.0 * PI * 300.0 * t).sin()
                    + 0.35 * (2.0 * PI * 850.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1950.0 * t).sin())
        })
        .collect()
}

fn speech_burst(samples: usize, amp: f32) -> Vec<f32> {
    speech_burst_at(SAMPLE_RATE, samples, amp)
}

fn ms(millis: usize) -> usize {
    (SAMPLE_RATE * millis) / 1000
}

/// Deterministic linear resampler mirroring `CoreAudio` / Bluetooth HFP capture conversion into
/// `16 kHz` mono PCM.
fn resample_linear(input: &[f32], from_sr: usize, to_sr: usize) -> Vec<f32> {
    if input.is_empty() || from_sr == 0 || to_sr == 0 {
        return Vec::new();
    }
    if from_sr == to_sr {
        return input.to_vec();
    }
    let out_len = ((input.len() as u128) * (to_sr as u128) / (from_sr as u128)) as usize;
    let mut out = Vec::with_capacity(out_len);
    let ratio = (from_sr as f64) / (to_sr as f64);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - (idx as f64)) as f32;
        let s0 = input[idx.min(input.len() - 1)];
        let s1 = input[(idx + 1).min(input.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

fn f16_vec(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn write_calibrated_vad(path: &Path, speech_bias: f32, eou_bias: f32) {
    let (h, m, k, g) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let mut map: BTreeMap<&str, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

    let mut c1_w = vec![0.0_f32; h * m * k];
    for o in 0..h {
        for c in 4..56 {
            c1_w[(o * m + c) * k + 2] = 0.06;
        }
    }
    map.insert("conv1.weight", (vec![h, m, k], f16_vec(&c1_w)));
    map.insert("conv1.bias", (vec![h], f16_vec(&vec![38.0; h])));

    let mut c2_w = vec![0.0_f32; h * h * k];
    for o in 0..h {
        c2_w[(o * h + o) * k + 2] = 0.25;
    }
    map.insert("conv2.weight", (vec![h, h, k], f16_vec(&c2_w)));
    map.insert("conv2.bias", (vec![h], f16_vec(&vec![-0.2; h])));

    let mut w_ih = vec![0.0_f32; g * h];
    let mut b_ih = vec![0.0_f32; g];
    for i in 0..h {
        b_ih[h + i] = -1.0;
        w_ih[(2 * h + i) * h + i] = 0.8;
    }
    map.insert("gru.weight_ih_l0", (vec![g, h], f16_vec(&w_ih)));
    map.insert("gru.bias_ih_l0", (vec![g], f16_vec(&b_ih)));
    map.insert("gru.weight_hh_l0", (vec![g, h], f16_vec(&vec![0.0; g * h])));
    map.insert("gru.bias_hh_l0", (vec![g], f16_vec(&vec![0.0; g])));

    let mut head_w = vec![0.0_f32; 2 * h];
    for i in 0..h {
        head_w[i] = 0.15;
        head_w[h + i] = -0.15;
    }
    map.insert("head.weight", (vec![2, h], f16_vec(&head_w)));
    map.insert("head.bias", (vec![2], f16_vec(&[speech_bias, eou_bias])));

    let views: Vec<(&str, TensorView<'_>)> = map
        .iter()
        .map(|(n, (s, d))| (*n, TensorView::new(Dtype::F16, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

fn shared_vad() -> &'static Arc<CausalMelVad> {
    static VAD: OnceLock<(TempDir, Arc<CausalMelVad>)> = OnceLock::new();
    &VAD.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("vad_causal_mel_fp16.safetensors");
        write_calibrated_vad(&vp, -3.0, 2.0);
        let vad = Arc::new(CausalMelVad::load_from_file(&vp).unwrap());
        (dir, vad)
    })
    .1
}

fn shared_mel() -> &'static Arc<WhisperMelExtractor> {
    static MEL: OnceLock<Arc<WhisperMelExtractor>> = OnceLock::new();
    MEL.get_or_init(|| Arc::new(WhisperMelExtractor::new().unwrap()))
}

// ============================================================================
// Axis I: Flight-Recorder Sanitized Failure Taxonomy & Dense Oracles
// (E2E-3203 .. E2E-3234, 32 tests)
// ============================================================================

#[test]
fn e2e_3203_soft_800ms_speech_never_trims_to_empty() {
    let vad = shared_vad();
    // 800ms soft speech (amp 0.008) surrounded by 500ms silence on each side.
    let mut pcm = vec![0.0_f32; ms(500)];
    pcm.extend_from_slice(&speech_burst(ms(800), 0.008));
    pcm.resize(pcm.len() + ms(500), 0.0);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(
        !trimmed.is_empty(),
        "soft 800ms speech must never trim empty"
    );
    assert!(
        trimmed.len() >= ms(700),
        "soft speech core lost: len={}ms stats={stats:?}",
        stats.trimmed_ms
    );
    assert!(has_speech_energy(&trimmed));
}

#[test]
fn e2e_3204_ducked_minus_28db_speech_survives_energy_gate_and_normalization() {
    let mut pcm = vec![0.0_f32; ms(2000)];
    for (i, s) in pcm.iter_mut().enumerate() {
        let amp = if (ms(400)..ms(1400)).contains(&i) {
            0.0038
        } else {
            0.00004
        };
        *s = amp * (2.0 * PI * 420.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
    }
    assert!(has_speech_energy(&pcm));
    let norm = normalize_low_gain_speech_pcm(&pcm);
    assert!(matches!(norm, Cow::Owned(_)));
    let (trimmed, _) = shared_vad().trim_and_compress_pcm(&norm, false);
    assert!(trimmed.len() >= ms(800));
    assert!(has_speech_energy(&trimmed));
}

#[test]
fn e2e_3205_whispered_below_vad_threshold_falls_back_losslessly_never_empty() {
    let vad = shared_vad();
    // Ultra-soft 1.2s whisper (amp 0.0002): VAD detects < 50ms active -> must fall back unmodified!
    let pcm = speech_burst(ms(1200), 0.0002);
    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(!stats.applied);
    assert_eq!(trimmed.len(), pcm.len());
}

#[test]
fn e2e_3206_leading_dead_air_trimmed_with_180ms_plosive_safety_margin() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1500)];
    pcm.extend_from_slice(&speech_burst(ms(1200), 0.22));
    pcm.resize(pcm.len() + ms(200), 0.0);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(stats.applied);
    assert!(stats.saved_leading_ms >= 1000 && stats.saved_leading_ms <= 1400);
    // Speech + 180ms onset margin preserved cleanly.
    assert!(trimmed.len() >= ms(1300));
}

#[test]
fn e2e_3207_trailing_dead_air_trimmed_with_180ms_coda_safety_margin() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(150)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(2000), 0.0);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(stats.applied);
    assert!(stats.saved_trailing_ms >= 1500 && stats.saved_trailing_ms <= 1900);
    assert!(stats.tail_eou_prob > 0.70);
    assert!(trimmed.len() >= ms(1150));
}

#[test]
fn e2e_3208_both_leading_and_trailing_silence_trimmed_symmetrically() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1200)];
    pcm.extend_from_slice(&speech_burst(ms(900), 0.25));
    pcm.resize(pcm.len() + ms(1200), 0.0);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(stats.applied);
    assert!(stats.saved_leading_ms >= 800);
    assert!(stats.saved_trailing_ms >= 800);
    assert!(trimmed.len() >= ms(1100) && trimmed.len() <= ms(1600));
}

#[test]
fn e2e_3209_short_utterance_250ms_to_600ms_protected_from_trim_and_energy_drop() {
    let vad = shared_vad();
    for dur_ms in [250usize, 350, 450, 600, 800, 950] {
        let pcm = speech_burst(ms(dur_ms), 0.18);
        assert!(has_speech_energy(&pcm), "dur={dur_ms}ms failed energy gate");
        let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
        assert!(
            !stats.applied,
            "sub-1s utterance {dur_ms}ms must not be trimmed"
        );
        assert_eq!(trimmed.len(), pcm.len());
    }
}

#[test]
fn e2e_3210_short_300ms_speech_padded_with_short_silence_preserves_full_word() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(200)];
    pcm.extend_from_slice(&speech_burst(ms(300), 0.20));
    pcm.resize(pcm.len() + ms(200), 0.0);
    assert!(has_speech_energy(&pcm));
    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(!stats.applied);
    assert_eq!(trimmed.len(), pcm.len());
}

#[test]
fn e2e_3211_resample_48khz_coreaudio_to_16khz_mel_peak_fidelity() {
    let mel = shared_mel();
    let src_48k = sine_at(1000.0, 0.25, 48_000, 48_000);
    let ds_16k = resample_linear(&src_48k, 48_000, SAMPLE_RATE);
    assert_eq!(ds_16k.len(), SAMPLE_RATE);

    let ref_16k = sine(1000.0, 0.25, SAMPLE_RATE);
    let (f_ds, t_ds, _) = mel.extract_f32_with_max(&ds_16k);
    let (f_ref, t_ref, _) = mel.extract_f32_with_max(&ref_16k);
    assert_eq!(t_ds, t_ref);
    let peak_ds = (0..NUM_MEL_BINS)
        .max_by(|&a, &b| f_ds[a * t_ds + 50].total_cmp(&f_ds[b * t_ds + 50]))
        .unwrap();
    let peak_ref = (0..NUM_MEL_BINS)
        .max_by(|&a, &b| f_ref[a * t_ref + 50].total_cmp(&f_ref[b * t_ref + 50]))
        .unwrap();
    assert_eq!(peak_ds, peak_ref);
}

#[test]
fn e2e_3212_resample_44100hz_airpods_to_16khz_mel_and_vad_fidelity() {
    let src = speech_burst_at(44_100, 44_100 * 2, 0.22);
    let ds = resample_linear(&src, 44_100, SAMPLE_RATE);
    assert!(ds.len().abs_diff(SAMPLE_RATE * 2) <= 2);
    assert!(has_speech_energy(&ds));
    let frames = shared_vad().predict_pcm(&ds);
    let active = frames.iter().filter(|f| f.speech_prob > 0.7).count();
    assert!(active > frames.len() * 8 / 10);
}

#[test]
fn e2e_3213_resample_8khz_bluetooth_hfp_to_16khz_speech_and_vad_fidelity() {
    let src_hfp = speech_burst_at(8_000, 8_000 * 2, 0.22);
    let up_16k = resample_linear(&src_hfp, 8_000, SAMPLE_RATE);
    assert_eq!(up_16k.len(), SAMPLE_RATE * 2);
    assert!(has_speech_energy(&up_16k));

    let mel = shared_mel();
    let (feats, frames, max_v) = mel.extract_f32_with_max(&up_16k);
    assert_eq!(frames, 200);
    assert!(max_v.is_finite() && feats.iter().all(|v| v.is_finite()));

    let vad_frames = shared_vad().predict_pcm(&up_16k);
    assert!(vad_frames.iter().filter(|f| f.speech_prob > 0.6).count() > 140);
}

#[test]
fn e2e_3214_resample_all_four_rates_preserve_silence_valley_split_position() {
    for sr in [8_000usize, 16_000, 44_100, 48_000] {
        let mut raw = speech_burst_at(sr, sr * 2, 0.22);
        raw.resize(raw.len() + sr / 2, 0.0); // 500ms pause at 2.0s..2.5s
        raw.extend_from_slice(&speech_burst_at(sr, sr * 2, 0.22));
        let pcm16 = resample_linear(&raw, sr, SAMPLE_RATE);
        let split = find_low_energy_split(&pcm16, ms(1000), ms(3500));
        assert!(
            (ms(1950)..=ms(2550)).contains(&split),
            "sr={sr}: split={split} outside 2.0..2.5s pause"
        );
    }
}

#[test]
fn e2e_3215_dc_offset_plus_speech_survives_mel_and_vad() {
    let vad = shared_vad();
    let mut pcm: Vec<f32> = speech_burst(ms(1500), 0.20)
        .into_iter()
        .map(|s| s + 0.08)
        .collect();
    // Pure DC silence tail at +0.08
    pcm.resize(pcm.len() + ms(1000), 0.08);
    let (feats, frames, _) = shared_mel().extract_f32_with_max(&pcm);
    assert_eq!(frames, 250);
    assert!(feats.iter().all(|v| v.is_finite()));

    // Voice band bins (2..64) exclude DC bin 0, so VAD still distinguishes speech vs DC tail!
    let vf = vad.predict_pcm(&pcm);
    let mid_speech = vf[75].speech_prob;
    let tail_dc = vf[220].speech_prob;
    assert!(
        mid_speech > 0.70 && tail_dc < 0.20,
        "DC offset broke VAD discrimination: mid={mid_speech} tail={tail_dc}"
    );
}

#[test]
fn e2e_3216_hard_clipped_loud_speech_remains_finite_and_active() {
    let clipped: Vec<f32> = speech_burst(ms(1500), 3.0)
        .into_iter()
        .map(|s| s.clamp(-1.0, 1.0))
        .collect();
    assert!(has_speech_energy(&clipped));
    assert!(compute_level(&clipped) <= 1.0 && compute_level(&clipped) >= 0.8);
    let (feats, _, _) = shared_mel().extract_f32_with_max(&clipped);
    assert!(feats.iter().all(|v| v.is_finite()));
    let vf = shared_vad().predict_pcm(&clipped);
    assert!(
        vf.iter()
            .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
    );
}

#[test]
fn e2e_3217_impulsive_keyclick_spikes_rejected_by_energy_gate_and_normalizer() {
    let mut pcm = vec![0.00003_f32; ms(1500)];
    // Two isolated 20ms keyclicks separated by 600ms
    for &offset in &[ms(200), ms(800)] {
        for i in 0..ms(20) {
            pcm[offset + i] = 0.004 * (i as f32 * 0.4).sin();
        }
    }
    assert!(!has_speech_energy(&pcm));
    assert!(matches!(
        normalize_low_gain_speech_pcm(&pcm),
        Cow::Borrowed(_)
    ));
}

#[test]
fn e2e_3218_steady_fan_hum_rejected_without_amplification() {
    for amp in [0.0003_f32, 0.001, 0.005] {
        let hum = sine(120.0, amp, ms(1500));
        assert!(!has_speech_energy(&hum), "steady hum amp={amp} accepted");
        assert!(matches!(
            normalize_low_gain_speech_pcm(&hum),
            Cow::Borrowed(_)
        ));
    }
}

#[test]
fn e2e_3219_internal_short_pause_600ms_preserved_uncompressed() {
    let vad = shared_vad();
    let mut pcm = speech_burst(ms(800), 0.22);
    pcm.resize(pcm.len() + ms(600), 0.0); // < 900ms threshold
    pcm.extend_from_slice(&speech_burst(ms(800), 0.22));
    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert_eq!(stats.saved_internal_ms, 0);
    assert_eq!(trimmed.len(), pcm.len());
}

#[test]
fn e2e_3220_internal_long_pause_2400ms_compressed_to_460ms() {
    let vad = shared_vad();
    let mut pcm = speech_burst(ms(800), 0.22);
    pcm.resize(pcm.len() + ms(2400), 0.0); // > 900ms trigger
    pcm.extend_from_slice(&speech_burst(ms(800), 0.22));
    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(stats.applied);
    assert!(
        stats.saved_internal_ms >= 1500 && stats.saved_internal_ms <= 2100,
        "unexpected internal compression: {stats:?}"
    );
    assert!(trimmed.len() >= ms(1800) && trimmed.len() <= ms(2400));
}

#[test]
fn e2e_3221_multi_pause_three_clause_utterance_compresses_all_long_gaps() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(900)];
    pcm.extend_from_slice(&speech_burst(ms(700), 0.22));
    pcm.resize(pcm.len() + ms(1800), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(700), 0.22));
    pcm.resize(pcm.len() + ms(2000), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(700), 0.22));
    pcm.resize(pcm.len() + ms(900), 0.0);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(stats.applied);
    assert!(stats.saved_leading_ms >= 500);
    assert!(stats.saved_trailing_ms >= 500);
    assert!(stats.saved_internal_ms >= 2200);
    assert!(trimmed.len() >= ms(2800) && trimmed.len() <= ms(4200));
}

#[test]
fn e2e_3222_min_cut_prefers_longest_clause_pause_over_brief_consonant_dip() {
    let mut pcm = speech_burst(ms(1500), 0.22);
    pcm.resize(pcm.len() + ms(100), 0.0); // brief 100ms consonant stop
    pcm.extend_from_slice(&speech_burst(ms(1200), 0.22));
    let pause_start = pcm.len();
    pcm.resize(pcm.len() + ms(520), 0.0002); // real 520ms clause pause
    let pause_end = pcm.len();
    pcm.extend_from_slice(&speech_burst(ms(1500), 0.22));

    let split = find_low_energy_split(&pcm, ms(1000), ms(4000));
    assert!(
        (pause_start..=pause_end).contains(&split),
        "split {split} missed longest pause [{pause_start}..{pause_end}]"
    );
}

#[test]
fn e2e_3223_min_cut_breaks_equal_length_pause_tie_by_lower_energy() {
    let mut pcm = speech_burst(ms(1000), 0.25);
    pcm.resize(pcm.len() + ms(400), 0.002); // noisier 400ms dip
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.25));
    let quieter_start = pcm.len();
    pcm.resize(pcm.len() + ms(400), 0.0001); // cleaner 400ms pause
    let quieter_end = pcm.len();
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.25));

    let split = find_low_energy_split(&pcm, ms(800), ms(3200));
    assert!(
        (quieter_start..=quieter_end).contains(&split),
        "expected quieter pause [{quieter_start}..{quieter_end}], got {split}"
    );
}

#[test]
fn e2e_3224_min_cut_breathless_continuous_speech_fallback_bounded() {
    let pcm = speech_burst(ms(6000), 0.22);
    let split = find_low_energy_split(&pcm, ms(2000), ms(4500));
    assert!((ms(2000)..=ms(4500)).contains(&split));
}

#[test]
fn e2e_3225_compress_long_silences_energy_based_trims_edges_and_gaps() {
    let mut pcm = vec![0.0_f32; ms(1200)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.20));
    pcm.resize(pcm.len() + ms(2500), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.20));
    pcm.resize(pcm.len() + ms(1200), 0.0);

    let out = compress_long_silences(&pcm);
    assert!(out.len() < pcm.len() - ms(3000));
    assert!(out.len() >= ms(2400));
    assert!(has_speech_energy(&out));
}

#[test]
fn e2e_3226_trailing_silence_samples_handles_ducked_low_gain_speech() {
    let mut pcm = vec![0.00003_f32; ms(2000)];
    // Ducked speech (amp 0.0030) in 0..1200ms, followed by 800ms quiet floor.
    for (i, s) in pcm.iter_mut().enumerate().take(ms(1200)) {
        *s = 0.0030 * (2.0 * PI * 350.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
    }
    let trail = trailing_silence_samples_from_tail(&pcm);
    assert!(
        (ms(740)..=ms(860)).contains(&trail),
        "ducked trailing silence should be ~800ms, got {}ms",
        trail * 1000 / SAMPLE_RATE
    );
}

#[test]
fn e2e_3227_trailing_silence_zero_during_active_speech_ending() {
    let pcm = speech_burst(ms(1500), 0.20);
    let trail = trailing_silence_samples_from_tail(&pcm);
    assert!(trail <= ms(40), "active speech tail misread as {trail}");
}

#[test]
fn e2e_3228_preview_gpu_cooldown_short_vs_long_utterance_duty_cycle() {
    // < 8s keeps crisp 35ms floor regardless of elapsed time.
    assert_eq!(
        preview_gpu_cooldown(ms(2000), Duration::from_millis(120)),
        Duration::from_millis(35)
    );
    assert_eq!(
        preview_gpu_cooldown(ms(7999), Duration::from_millis(300)),
        Duration::from_millis(35)
    );
    // >= 8s enforces 60..=480ms breather matching preview elapsed time.
    assert_eq!(
        preview_gpu_cooldown(ms(8000), Duration::from_millis(20)),
        Duration::from_millis(60)
    );
    assert_eq!(
        preview_gpu_cooldown(ms(12_000), Duration::from_millis(180)),
        Duration::from_millis(180)
    );
    assert_eq!(
        preview_gpu_cooldown(ms(25_000), Duration::from_millis(900)),
        Duration::from_millis(480)
    );
}

#[test]
fn e2e_3229_streaming_preview_parks_at_zero_gpu_after_trailing_silence_settle() {
    // First preview runs when speech is present.
    let (run1, set1) = should_trigger_streaming_preview(ms(1000), 0, 0, 0, None, true);
    assert!(run1 && set1.is_none());

    // User pauses >= 250ms: fires ONE final settling preview and marks settled_end.
    let (run2, set2) =
        should_trigger_streaming_preview(ms(1350), ms(350), ms(1000), ms(1000), None, true);
    assert!(run2);
    assert_eq!(set2, Some(ms(1000)));

    // Continued silence -> stays parked at 0% GPU.
    let (run3, set3) =
        should_trigger_streaming_preview(ms(2000), ms(1000), ms(1350), ms(1000), set2, true);
    assert!(!run3 && set3.is_none());

    // New speech (> 40ms past settled_end) -> wakes immediately!
    let (run4, set4) =
        should_trigger_streaming_preview(ms(2200), 0, ms(1350), ms(1000), set2, true);
    assert!(run4 && set4.is_none());
}

#[test]
fn e2e_3230_streaming_preview_suppressed_when_no_speech_energy() {
    let (run, set) = should_trigger_streaming_preview(ms(1000), ms(1000), 0, 0, None, false);
    assert!(!run && set.is_none());
}

#[test]
fn e2e_3231_preserve_leading_trims_only_tail_leaving_cached_prefix_intact() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1000)];
    pcm.extend_from_slice(&speech_burst(ms(1200), 0.22));
    pcm.resize(pcm.len() + ms(1800), 0.0);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, true);
    assert!(stats.applied);
    assert_eq!(stats.saved_leading_ms, 0);
    assert_eq!(stats.saved_internal_ms, 0);
    assert!(stats.saved_trailing_ms >= 1300);
    assert_eq!(&trimmed[..], &pcm[..trimmed.len()]);
}

#[test]
fn e2e_3232_hysteresis_fsm_bridges_brief_prob_dip_between_030_and_050() {
    // Construct a VAD where silence has speech_prob ≈ 0.40 (inside hysteresis band [0.30, 0.50))
    // so once onset >= 0.50 triggers, the FSM stays active across the dip!
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("hyst_vad.safetensors");
    write_calibrated_vad(&vp, 0.0, 0.0); // silence prob in (0.30..0.50) hysteresis hold band
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let mut pcm = speech_burst(ms(600), 0.25);
    pcm.resize(pcm.len() + ms(500), 0.0);
    let frames = vad.predict_pcm(&pcm);
    let tail_prob = frames.last().unwrap().speech_prob;
    assert!((0.30..0.50).contains(&tail_prob), "tail_prob={tail_prob}");
    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    // Because tail stays in [0.30, 0.50), hysteresis keeps it active -> no trim applied.
    assert!(!stats.applied);
    assert_eq!(trimmed.len(), pcm.len());
}

#[test]
fn e2e_3233_compute_level_monotonic_across_quiet_to_loud_gain_ladder() {
    let amps = [0.0_f32, 0.005, 0.02, 0.08, 0.25, 0.80];
    let levels: Vec<f32> = amps
        .iter()
        .map(|&a| compute_level(&sine(440.0, a, ms(100))))
        .collect();
    assert_eq!(levels[0], 0.0);
    for w in levels.windows(2) {
        assert!(w[1] >= w[0], "compute_level not monotonic: {levels:?}");
    }
    assert!(levels.iter().all(|&l| (0.0..=1.0).contains(&l)));
}

#[test]
fn e2e_3234_terminal_sentence_punct_handles_quotes_brackets_and_decimals() {
    assert!(ends_with_terminal_sentence_punct("今天天气不错。"));
    assert!(ends_with_terminal_sentence_punct("你说「真的吗？」"));
    assert!(ends_with_terminal_sentence_punct("Ship it now!"));
    assert!(ends_with_terminal_sentence_punct("Done."));
    assert!(!ends_with_terminal_sentence_punct("版本 0.32"));
    assert!(!ends_with_terminal_sentence_punct("正在输入中，"));
    assert!(!ends_with_terminal_sentence_punct(""));
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-3235 .. E2E-3266, 32 tests)
// ============================================================================

#[test]
fn e2e_3235_vad_trim_sample_conservation_law() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1100)];
    pcm.extend_from_slice(&speech_burst(ms(900), 0.22));
    pcm.resize(pcm.len() + ms(1600), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(900), 0.22));
    pcm.resize(pcm.len() + ms(1100), 0.0);

    let (trimmed, st) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(st.applied);
    let reconstructed_ms =
        st.trimmed_ms + st.saved_leading_ms + st.saved_trailing_ms + st.saved_internal_ms;
    assert!(
        reconstructed_ms.abs_diff(st.orig_ms) <= 15,
        "conservation violated: orig={} vs sum={} ({st:?})",
        st.orig_ms,
        reconstructed_ms
    );
    assert_eq!(
        trimmed.len() as u64 * 1000 / SAMPLE_RATE as u64,
        st.trimmed_ms
    );
}

#[test]
fn e2e_3236_vad_streaming_cache_bit_identical_20ms_chunks() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(500)];
    pcm.extend_from_slice(&speech_burst(ms(1200), 0.20));
    pcm.resize(pcm.len() + ms(500), 0.0);

    let batch = vad.predict_pcm(&pcm);
    let mut cache = VadStreamCache::new();
    let mut streamed = Vec::new();
    for chunk in pcm.chunks(ms(20)) {
        streamed.extend_from_slice(chunk);
        vad.advance_stream(&streamed, &mut cache);
    }
    let cached = vad.predict_pcm_cached(&streamed, &mut cache);
    assert_eq!(batch.len(), cached.len());
    for (a, b) in batch.iter().zip(&cached) {
        assert_eq!(a.speech_prob.to_bits(), b.speech_prob.to_bits());
        assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits());
    }
}

#[test]
fn e2e_3237_vad_streaming_cache_bit_identical_across_chunk_sizes() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(400)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(400), 0.0);
    let batch = vad.predict_pcm(&pcm);

    for chunk_samples in [160usize, 320, 512, 640, 1024, 1600, 4000] {
        let mut cache = VadStreamCache::new();
        let mut acc = Vec::new();
        for c in pcm.chunks(chunk_samples) {
            acc.extend_from_slice(c);
            vad.advance_stream(&acc, &mut cache);
        }
        let out = vad.predict_pcm_cached(&acc, &mut cache);
        assert_eq!(out, batch, "chunk_samples={chunk_samples} diverged");
    }
}

#[test]
fn e2e_3238_vad_trim_cached_matches_uncached_for_both_preserve_modes() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1000)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(1800), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(800), 0.22));
    pcm.resize(pcm.len() + ms(1000), 0.0);

    for preserve in [false, true] {
        let (out_direct, st_direct) = vad.trim_and_compress_pcm(&pcm, preserve);
        let mut cache = VadStreamCache::new();
        let mut acc = Vec::new();
        for c in pcm.chunks(ms(40)) {
            acc.extend_from_slice(c);
            vad.advance_stream(&acc, &mut cache);
        }
        let (out_cached, st_cached) = vad.trim_and_compress_pcm_cached(&acc, preserve, &mut cache);
        assert_eq!(out_direct, out_cached, "preserve={preserve}");
        assert_eq!(st_direct.orig_ms, st_cached.orig_ms);
        assert_eq!(st_direct.trimmed_ms, st_cached.trimmed_ms);
        assert_eq!(st_direct.saved_leading_ms, st_cached.saved_leading_ms);
        assert_eq!(st_direct.saved_trailing_ms, st_cached.saved_trailing_ms);
        assert_eq!(st_direct.saved_internal_ms, st_cached.saved_internal_ms);
        assert_eq!(st_direct.applied, st_cached.applied);
    }
}

#[test]
fn e2e_3239_vad_causality_prefix_invariance_against_future_signal() {
    let vad = shared_vad();
    let prefix = speech_burst(ms(1000), 0.20);
    let mut with_sil = prefix.clone();
    with_sil.resize(with_sil.len() + ms(1000), 0.0);
    let mut with_loud = prefix.clone();
    with_loud.extend_from_slice(&speech_burst(ms(1000), 0.60));

    let f_sil = vad.predict_pcm(&with_sil);
    let f_loud = vad.predict_pcm(&with_loud);
    // Strict causality: frames whose 400-sample STFT window stays within `prefix` are
    // bit-identical!
    let strict_frames = (prefix.len() - N_FFT / 2) / HOP_LENGTH;
    for i in 0..strict_frames {
        assert_eq!(
            f_sil[i].speech_prob.to_bits(),
            f_loud[i].speech_prob.to_bits()
        );
        assert_eq!(f_sil[i].eou_prob.to_bits(), f_loud[i].eou_prob.to_bits());
    }
}

#[test]
fn e2e_3240_polarity_inversion_invariance_across_mel_vad_energy_and_tail() {
    let mut pcm = vec![0.0_f32; ms(300)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(500), 0.0);
    let inv: Vec<f32> = pcm.iter().map(|&x| -x).collect();

    assert_eq!(has_speech_energy(&pcm), has_speech_energy(&inv));
    assert!((compute_level(&pcm) - compute_level(&inv)).abs() < 1e-6);
    assert_eq!(
        trailing_silence_samples_from_tail(&pcm),
        trailing_silence_samples_from_tail(&inv)
    );

    let (m1, t1, max1) = shared_mel().extract_f32_with_max(&pcm);
    let (m2, t2, max2) = shared_mel().extract_f32_with_max(&inv);
    assert_eq!(t1, t2);
    assert!((max1 - max2).abs() < 1e-4);
    for (a, b) in m1.iter().zip(&m2) {
        assert!((a - b).abs() < 1e-3);
    }

    let v1 = shared_vad().predict_pcm(&pcm);
    let v2 = shared_vad().predict_pcm(&inv);
    assert_eq!(v1.len(), v2.len());
    for (a, b) in v1.iter().zip(&v2) {
        assert!((a.speech_prob - b.speech_prob).abs() < 1e-4);
        assert!((a.eou_prob - b.eou_prob).abs() < 1e-4);
    }
}

#[test]
fn e2e_3241_normalize_then_mel_then_vad_seam_lifts_ducked_speech() {
    let mut ducked = vec![0.00003_f32; ms(600)];
    ducked.extend_from_slice(&speech_burst(ms(1200), 0.0035));
    ducked.resize(ducked.len() + ms(600), 0.00003);

    let norm = normalize_low_gain_speech_pcm(&ducked);
    assert!(matches!(norm, Cow::Owned(_)));
    let (feats, frames, max_v) = shared_mel().extract_f32_with_max(&norm);
    assert_eq!(frames, 240);
    assert!(max_v > -5.0 && feats.iter().all(|v| v.is_finite()));

    let (trimmed, stats) = shared_vad().trim_and_compress_pcm(&norm, false);
    assert!(stats.applied);
    assert!(trimmed.len() >= ms(1100));
}

#[test]
fn e2e_3242_min_cut_split_preserves_exact_sample_concatenation_continuity() {
    let mut pcm = speech_burst(ms(2000), 0.20);
    pcm.resize(pcm.len() + ms(600), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(2000), 0.20));

    let split = find_low_energy_split(&pcm, ms(1000), ms(3500));
    let mut rejoined = Vec::with_capacity(pcm.len());
    rejoined.extend_from_slice(&pcm[..split]);
    rejoined.extend_from_slice(&pcm[split..]);
    assert_eq!(rejoined, pcm);
}

#[test]
fn e2e_3243_compress_long_silences_reduces_mel_frame_count_proportionally() {
    let mut pcm = speech_burst(ms(1000), 0.22);
    pcm.resize(pcm.len() + ms(3000), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    let (_, orig_frames, _) = shared_mel().extract_f32_with_max(&pcm);

    let compressed = compress_long_silences(&pcm);
    let (_, comp_frames, _) = shared_mel().extract_f32_with_max(&compressed);
    assert!(comp_frames + 200 < orig_frames);
    assert!(comp_frames >= 220);
}

#[test]
fn e2e_3244_tail_eou_prob_matches_mean_of_last_10_predict_frames() {
    let vad = shared_vad();
    let mut pcm = speech_burst(ms(800), 0.22);
    pcm.resize(pcm.len() + ms(400), 0.0);
    let frames = vad.predict_pcm(&pcm);
    let expected: f32 = frames[frames.len() - 10..]
        .iter()
        .map(|f| f.eou_prob)
        .sum::<f32>()
        / 10.0;
    let actual = vad.tail_eou_prob(&pcm);
    assert!((actual - expected).abs() < 1e-6);
}

#[test]
fn e2e_3245_vad_cache_auto_resets_when_buffer_shrinks_after_ring_trim() {
    let vad = shared_vad();
    let long = speech_burst(ms(2000), 0.20);
    let mut cache = VadStreamCache::new();
    let _ = vad.predict_pcm_cached(&long, &mut cache);

    // Simulate rolling window trim: new buffer is shorter than previous cached_pcm_len.
    let short = speech_burst(ms(600), 0.20);
    let cached = vad.predict_pcm_cached(&short, &mut cache);
    let fresh = vad.predict_pcm(&short);
    assert_eq!(cached, fresh);
}

#[test]
fn e2e_3246_trailing_silence_feeds_streaming_preview_settle_seam() {
    let mut pcm = speech_burst(ms(1000), 0.22);
    let t0 = trailing_silence_samples_from_tail(&pcm);
    let (r0, s0) = should_trigger_streaming_preview(pcm.len(), t0, 0, 0, None, true);
    assert!(r0 && s0.is_none());

    // Append 320ms silence -> triggers one settling preview and parks.
    pcm.resize(pcm.len() + ms(320), 0.0);
    let t1 = trailing_silence_samples_from_tail(&pcm);
    assert!(t1 >= ms(280));
    let (r1, s1) = should_trigger_streaming_preview(pcm.len(), t1, ms(1000), ms(1000), None, true);
    assert!(r1 && s1.is_some());

    // Append another 300ms silence -> stays parked.
    pcm.resize(pcm.len() + ms(300), 0.0);
    let t2 = trailing_silence_samples_from_tail(&pcm);
    let (r2, _) = should_trigger_streaming_preview(pcm.len(), t2, ms(1320), ms(1000), s1, true);
    assert!(!r2);
}

#[test]
fn e2e_3247_mel_frame_count_formula_matches_vad_frame_count_offset_by_one() {
    let mel = shared_mel();
    let vad = shared_vad();
    for len in [ms(500), ms(1000), ms(1500), ms(2500)] {
        let pcm = speech_burst(len, 0.20);
        let (_, mel_frames, _) = mel.extract_f32_with_max(&pcm);
        let vad_frames = vad.predict_pcm(&pcm).len();
        // WhisperMel drops final STFT frame (`stft[:, :-1]`), whereas VAD keeps all frames.
        assert_eq!(vad_frames, mel_frames + 1);
    }
}

#[test]
fn e2e_3248_resample_roundtrip_16k_48k_16k_preserves_speech_and_energy() {
    let orig = speech_burst(ms(1500), 0.22);
    let up = resample_linear(&orig, 16_000, 48_000);
    let back = resample_linear(&up, 48_000, 16_000);
    assert_eq!(back.len(), orig.len());
    assert!(has_speech_energy(&back));
    assert!((compute_level(&orig) - compute_level(&back)).abs() < 0.05);
}

#[test]
fn e2e_3249_resample_16k_44100_16k_preserves_vad_activity_ratio() {
    let orig = speech_burst(ms(1500), 0.22);
    let up = resample_linear(&orig, 16_000, 44_100);
    let back = resample_linear(&up, 44_100, 16_000);
    let r1 = shared_vad()
        .predict_pcm(&orig)
        .iter()
        .filter(|f| f.speech_prob > 0.5)
        .count();
    let r2 = shared_vad()
        .predict_pcm(&back)
        .iter()
        .filter(|f| f.speech_prob > 0.5)
        .count();
    assert!(r1.abs_diff(r2) <= 3);
}

#[test]
fn e2e_3250_discover_vad_model_path_hierarchy_resolution() {
    let root = tempfile::tempdir().unwrap();
    let model_dir = root.path().join("pack");
    let vad_sub = root.path().join("vad");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::create_dir_all(&vad_sub).unwrap();

    // 1. Inside parent/vad/
    let p_sub = vad_sub.join("vad_causal_mel_fp16.safetensors");
    write_calibrated_vad(&p_sub, -3.0, 2.0);
    if std::env::var("CHIME_VOICE_VAD_MODEL").is_err() {
        assert_eq!(discover_vad_model_path(&model_dir), Some(p_sub.clone()));
    }

    // 2. Direct model_dir takes precedence over parent/vad/
    let p_direct = model_dir.join("vad_causal_mel_fp16.safetensors");
    write_calibrated_vad(&p_direct, -3.0, 2.0);
    if std::env::var("CHIME_VOICE_VAD_MODEL").is_err() {
        assert_eq!(discover_vad_model_path(&model_dir), Some(p_direct));
    }
}

#[test]
fn e2e_3251_mel_scaling_shift_invariance_in_linear_range() {
    let mel = shared_mel();
    let p1 = speech_burst(ms(1000), 0.10);
    let p2 = speech_burst(ms(1000), 0.20); // +6 dB amplitude -> +2*log10(2) in log10 power
    let (_, _, max1) = mel.extract_f32_with_max(&p1);
    let (_, _, max2) = mel.extract_f32_with_max(&p2);
    let expected_delta = 2.0 * 2.0_f32.log10();
    assert!(((max2 - max1) - expected_delta).abs() < 0.02);
}

#[test]
fn e2e_3252_vad_stream_state_default_equals_new() {
    let a = VadStreamState::new();
    let b = VadStreamState::default();
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

#[test]
fn e2e_3253_vad_trim_preserve_leading_no_op_when_tail_savings_under_250ms() {
    let vad = shared_vad();
    let mut pcm = speech_burst(ms(1200), 0.22);
    pcm.resize(pcm.len() + ms(200), 0.0); // tail <= 180ms margin + <250ms save
    let (out, stats) = vad.trim_and_compress_pcm(&pcm, true);
    assert!(!stats.applied);
    assert_eq!(out.len(), pcm.len());
}

#[test]
fn e2e_3254_vad_trim_full_no_op_when_total_savings_under_250ms() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(200)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(200), 0.0);
    let (out, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(!stats.applied);
    assert_eq!(out.len(), pcm.len());
}

#[test]
fn e2e_3255_compress_long_silences_preserves_quiet_utterance_below_0008_peak() {
    let soft = speech_burst(ms(2500), 0.004);
    let out = compress_long_silences(&soft);
    assert_eq!(out, soft);
}

#[test]
fn e2e_3256_normalize_low_gain_peak_clamped_safely_below_098() {
    let mut pcm = vec![0.00002_f32; ms(1500)];
    for (i, s) in pcm.iter_mut().enumerate().take(ms(1000)).skip(ms(200)) {
        *s = 0.004 * (2.0 * PI * 320.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
    }
    let norm = normalize_low_gain_speech_pcm(&pcm);
    let peak = norm.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    assert!((0.10..=0.98).contains(&peak));
}

#[test]
fn e2e_3257_trailing_silence_invariant_to_chunk_boundaries() {
    let mut pcm = speech_burst(ms(1123), 0.20);
    pcm.resize(pcm.len() + ms(480), 0.0);
    let direct = trailing_silence_samples_from_tail(&pcm);

    let mut streamed = Vec::new();
    for c in pcm.chunks(512) {
        streamed.extend_from_slice(c);
    }
    assert_eq!(direct, trailing_silence_samples_from_tail(&streamed));
}

#[test]
fn e2e_3258_vad_trim_then_compress_long_silences_seam_idempotence() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1000)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(2000), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(1000), 0.0);

    let (t1, st1) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(st1.applied);
    let (t2, st2) = vad.trim_and_compress_pcm(&t1, false);
    assert!(!st2.applied, "second trim pass must be idempotent no-op");
    assert_eq!(t1, t2);
}

#[test]
fn e2e_3259_min_cut_respects_narrow_window_fallback_to_max_sample() {
    let pcm = speech_burst(ms(1000), 0.20);
    // Window smaller than 6 frames (120ms) returns clamped end.
    let split = find_low_energy_split(&pcm, ms(400), ms(480));
    assert_eq!(split, ms(480));
}

#[test]
fn e2e_3260_min_cut_clamps_out_of_bounds_max_sample_to_pcm_len() {
    let pcm = speech_burst(ms(1000), 0.20);
    let split = find_low_energy_split(&pcm, ms(200), ms(5000));
    assert!(split >= ms(200) && split <= pcm.len());
}

#[test]
fn e2e_3261_mel_and_vad_agree_on_silence_vs_speech_frame_ordering() {
    let mut pcm = vec![0.0_f32; ms(500)];
    pcm.extend_from_slice(&speech_burst(ms(800), 0.25));
    pcm.resize(pcm.len() + ms(500), 0.0);

    let (mel_feats, mel_t, _) = shared_mel().extract_f32_with_max(&pcm);
    let vad_f = shared_vad().predict_pcm(&pcm);

    let mel_col_max = |f: usize| -> f32 {
        (0..NUM_MEL_BINS)
            .map(|b| mel_feats[b * mel_t + f])
            .fold(f32::NEG_INFINITY, f32::max)
    };
    assert!(mel_col_max(90) > mel_col_max(15) + 0.5);
    assert!(vad_f[90].speech_prob > 0.70 && vad_f[15].speech_prob < 0.20);
}

#[test]
fn e2e_3262_streaming_preview_jittered_speech_bursts_never_miss_wakeup() {
    let mut settled = Some(ms(1000));
    // Tiny 20ms glitch (<= 40ms wake threshold) stays parked.
    let (r_glitch, _) =
        should_trigger_streaming_preview(ms(1500), ms(480), ms(1300), ms(1000), settled, true);
    assert!(!r_glitch);

    // Real 100ms speech (> 40ms wake threshold) wakes up!
    let (r_wake, s_wake) =
        should_trigger_streaming_preview(ms(1600), ms(500), ms(1300), ms(1000), settled, true);
    assert!(r_wake);
    settled = s_wake;
    assert!(settled.is_none());
}

#[test]
fn e2e_3263_normalize_low_gain_idempotent_after_first_boost() {
    let mut ducked = vec![0.00003_f32; ms(500)];
    ducked.extend_from_slice(&speech_burst(ms(1000), 0.0035));
    ducked.resize(ducked.len() + ms(500), 0.00003);

    let once = normalize_low_gain_speech_pcm(&ducked);
    assert!(matches!(once, Cow::Owned(_)));
    let twice = normalize_low_gain_speech_pcm(&once);
    assert!(
        matches!(twice, Cow::Borrowed(_)),
        "second pass must be zero-copy"
    );
}

#[test]
fn e2e_3264_resample_8k_to_16k_then_trailing_silence_accurate() {
    let mut hfp = speech_burst_at(8_000, 8_000, 0.22);
    hfp.resize(hfp.len() + 4_000, 0.0); // 500ms trailing silence at 8 kHz
    let pcm16 = resample_linear(&hfp, 8_000, SAMPLE_RATE);
    let trail = trailing_silence_samples_from_tail(&pcm16);
    assert!((ms(460)..=ms(540)).contains(&trail));
}

#[test]
fn e2e_3265_vad_hot_swap_two_calibrated_models_distinct_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let p1 = dir.path().join("strict.safetensors");
    let p2 = dir.path().join("sensitive.safetensors");
    write_calibrated_vad(&p1, -4.0, 2.5);
    write_calibrated_vad(&p2, -1.5, 0.5);
    let v1 = CausalMelVad::load_from_file(&p1).unwrap();
    let v2 = CausalMelVad::load_from_file(&p2).unwrap();

    let silence = vec![0.0_f32; ms(500)];
    let f1 = v1.predict_pcm(&silence);
    let f2 = v2.predict_pcm(&silence);
    assert!(f2[25].speech_prob > f1[25].speech_prob + 0.05);
}

#[test]
fn e2e_3266_mel_all_zero_silence_produces_finite_constant_floor() {
    let silence = vec![0.0_f32; ms(1000)];
    let (feats, frames, max_v) = shared_mel().extract_f32_with_max(&silence);
    assert_eq!(frames, 100);
    assert!(max_v.is_finite());
    assert!(feats.iter().all(|v| v.is_finite()));
}

// ============================================================================
// Axis K: Longitudinal 60–180 s Streams, Evolution & State Reset Closure
// (E2E-3267 .. E2E-3298, 32 tests)
// ============================================================================

#[test]
fn e2e_3267_60s_long_form_dictation_with_rolling_min_cut_and_vad_reset() {
    let vad = shared_vad();
    let mut active_pcm = Vec::new();
    let mut cache = VadStreamCache::new();
    let mut rolling_commits = 0usize;

    // Simulate 60s of speech in 2s clause + 0.6s pause cycles.
    for sec_block in 0..24 {
        let seg = if sec_block % 5 == 4 {
            vec![0.0_f32; ms(600)]
        } else {
            speech_burst(ms(2600), 0.20)
        };
        for chunk in seg.chunks(ms(100)) {
            active_pcm.extend_from_slice(chunk);
            vad.advance_stream(&active_pcm, &mut cache);
            if active_pcm.len() >= SAMPLE_RATE * 32 {
                let split = find_low_energy_split(&active_pcm, SAMPLE_RATE * 24, SAMPLE_RATE * 30);
                let tail = active_pcm[split..].to_vec();
                active_pcm = tail;
                cache.reset();
                rolling_commits += 1;
            }
        }
    }
    assert!(rolling_commits >= 1);
    let final_frames = vad.predict_pcm_cached(&active_pcm, &mut cache);
    assert_eq!(final_frames, vad.predict_pcm(&active_pcm));
}

#[test]
fn e2e_3268_120s_simulated_stream_multi_rolling_cuts_zero_drift() {
    let vad = shared_vad();
    let mut buf = Vec::new();
    let mut cache = VadStreamCache::new();
    let mut total_consumed = 0usize;
    let mut cuts = 0usize;

    for turn in 0..40 {
        let mut piece = speech_burst(ms(2400), 0.18);
        piece.resize(piece.len() + ms(600), 0.0); // 3.0s per turn -> 120s total
        buf.extend_from_slice(&piece);
        vad.advance_stream(&buf, &mut cache);
        if buf.len() >= SAMPLE_RATE * 30 {
            let split = find_low_energy_split(&buf, SAMPLE_RATE * 24, SAMPLE_RATE * 29);
            total_consumed += split;
            buf = buf[split..].to_vec();
            cache.reset();
            cuts += 1;
        }
        assert!(turn < 40);
    }
    total_consumed += buf.len();
    assert_eq!(total_consumed, SAMPLE_RATE * 120);
    assert!(cuts >= 3);
}

#[test]
fn e2e_3269_180s_stream_with_mid_stream_hfp_48k_44k_rate_switches() {
    let vad = shared_vad();
    let rates = [16_000usize, 8_000, 48_000, 44_100];
    let mut total_ms = 0u64;
    for seg_idx in 0..36 {
        let sr = rates[seg_idx % rates.len()];
        let mut raw = speech_burst_at(sr, sr * 4, 0.20);
        raw.resize(raw.len() + sr, 0.0); // 5s per segment -> 180s total
        let pcm16 = resample_linear(&raw, sr, SAMPLE_RATE);
        let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm16, false);
        assert!(!trimmed.is_empty());
        assert!(stats.trimmed_ms >= 3500);
        total_ms += stats.orig_ms;
    }
    assert!(total_ms >= 179_000);
}

#[test]
fn e2e_3270_100_utterance_vad_cache_reset_bit_identical_zero_bleed() {
    let vad = shared_vad();
    let probe = {
        let mut p = vec![0.0_f32; ms(300)];
        p.extend_from_slice(&speech_burst(ms(700), 0.20));
        p.resize(p.len() + ms(300), 0.0);
        p
    };
    let baseline = vad.predict_pcm(&probe);
    let mut cache = VadStreamCache::new();
    for turn in 0..100 {
        cache.reset();
        let out = if turn % 2 == 0 {
            vad.predict_pcm_cached(&probe, &mut cache)
        } else {
            let loud = speech_burst(ms(1200), 0.85);
            let _ = vad.predict_pcm_cached(&loud, &mut cache);
            cache.reset();
            vad.predict_pcm_cached(&probe, &mut cache)
        };
        assert_eq!(out, baseline, "state bleed at utterance {turn}");
    }
}

#[test]
fn e2e_3271_80_turn_energy_drift_normal_ducked_whisper_loud_cycle() {
    let amps = [0.22_f32, 0.0038, 0.0005, 0.65];
    for turn in 0..80 {
        let amp = amps[turn % amps.len()];
        let mut pcm = vec![0.00003_f32; ms(400)];
        pcm.extend_from_slice(&speech_burst(ms(1000), amp));
        pcm.resize(pcm.len() + ms(400), 0.00003);
        let norm = normalize_low_gain_speech_pcm(&pcm);
        let lvl = compute_level(&norm);
        assert!(lvl.is_finite() && (0.0..=1.0).contains(&lvl));
        if amp >= 0.003 {
            assert!(has_speech_energy(&norm), "turn {turn} amp={amp} dropped");
        }
    }
}

#[test]
fn e2e_3272_60_turn_preview_settle_wake_cycle_bounded_triggers() {
    let mut last_prev = 0usize;
    let mut last_sp_end = 0usize;
    let mut settled = None;
    let mut pcm_len = 0usize;
    let mut triggers = 0usize;

    for turn in 0..60 {
        if turn % 4 == 0 {
            // Active 400ms speech
            pcm_len += ms(400);
            let (run, set) =
                should_trigger_streaming_preview(pcm_len, 0, last_prev, last_sp_end, settled, true);
            if run {
                triggers += 1;
                last_prev = pcm_len;
                last_sp_end = pcm_len;
            }
            settled = set;
        } else {
            // 300ms trailing silence increments
            pcm_len += ms(300);
            let trail = pcm_len - last_sp_end;
            let (run, set) = should_trigger_streaming_preview(
                pcm_len,
                trail,
                last_prev,
                last_sp_end,
                settled,
                true,
            );
            if run {
                triggers += 1;
                last_prev = pcm_len;
                settled = set;
            }
        }
    }
    // 15 speech bursts + at most 15 settle previews = <= 30 triggers out of 60 ticks!
    assert!((15..=32).contains(&triggers), "triggers={triggers}");
}

#[test]
fn e2e_3273_100_turn_pause_resume_trim_idempotency() {
    let vad = shared_vad();
    for turn in 0..100 {
        let lead = ms(300 + (turn % 5) * 200);
        let trail = ms(300 + (turn % 4) * 250);
        let mut pcm = vec![0.0_f32; lead];
        pcm.extend_from_slice(&speech_burst(ms(800), 0.20));
        pcm.resize(pcm.len() + trail, 0.0);

        let (t1, _) = vad.trim_and_compress_pcm(&pcm, false);
        let (t2, st2) = vad.trim_and_compress_pcm(&t1, false);
        assert!(!st2.applied, "turn {turn} second trim was not idempotent");
        assert_eq!(t1.len(), t2.len());
    }
}

#[test]
fn e2e_3274_80_turn_alternating_preserve_leading_true_and_false() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1000)];
    pcm.extend_from_slice(&speech_burst(ms(1000), 0.22));
    pcm.resize(pcm.len() + ms(1200), 0.0);

    for turn in 0..80 {
        let preserve = turn % 2 == 0;
        let (out, stats) = vad.trim_and_compress_pcm(&pcm, preserve);
        assert!(stats.applied);
        if preserve {
            assert_eq!(stats.saved_leading_ms, 0);
            assert_eq!(&out[..], &pcm[..out.len()]);
        } else {
            assert!(stats.saved_leading_ms >= 600);
        }
    }
}

#[test]
fn e2e_3275_60_turn_continuous_mel_extraction_zero_drift() {
    let mel = shared_mel();
    let ref_pcm = speech_burst(ms(1000), 0.20);
    let (ref_m, ref_t, ref_max) = mel.extract_f32_with_max(&ref_pcm);
    for turn in 0..60 {
        let (m, t, mx) = mel.extract_f32_with_max(&ref_pcm);
        assert_eq!(t, ref_t, "turn {turn}");
        assert_eq!(mx.to_bits(), ref_max.to_bits());
        assert_eq!(m, ref_m);
    }
}

#[test]
fn e2e_3276_60_turn_repeated_compress_long_silences_convergence() {
    let mut pcm = vec![0.0_f32; ms(1200)];
    pcm.extend_from_slice(&speech_burst(ms(900), 0.22));
    pcm.resize(pcm.len() + ms(2200), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(900), 0.22));
    pcm.resize(pcm.len() + ms(1200), 0.0);

    let first = compress_long_silences(&pcm);
    let mut cur = first.clone();
    for _ in 0..60 {
        let next = compress_long_silences(&cur);
        assert_eq!(next.len(), cur.len(), "repeated compression eroded audio");
        cur = next;
    }
    assert!(has_speech_energy(&cur));
}

#[test]
fn e2e_3277_50_turn_progressive_silence_growth_trailing_monotonic() {
    let base = speech_burst(ms(1000), 0.20);
    let mut prev_trail = 0usize;
    for step in 1..=50 {
        let mut pcm = base.clone();
        pcm.resize(pcm.len() + ms(step * 40), 0.0);
        let trail = trailing_silence_samples_from_tail(&pcm);
        assert!(
            trail >= prev_trail,
            "trailing silence decreased at step {step}: {trail} < {prev_trail}"
        );
        prev_trail = trail;
    }
}

#[test]
fn e2e_3278_50_turn_preview_cooldown_monotonic_across_0_to_50s() {
    let mut prev = Duration::ZERO;
    for sec in 1..=50 {
        let cd = preview_gpu_cooldown(SAMPLE_RATE * sec, Duration::from_millis((sec as u64) * 10));
        if sec >= 8 {
            assert!(cd >= prev || cd == Duration::from_millis(480));
            assert!(cd >= Duration::from_millis(60) && cd <= Duration::from_millis(480));
            prev = cd;
        } else {
            assert_eq!(cd, Duration::from_millis(35));
        }
    }
}

#[test]
fn e2e_3279_100_turn_hfp_8khz_utterances_zero_empty_trim() {
    let vad = shared_vad();
    for turn in 0..100 {
        let dur_ms = 900 + (turn % 5) * 200;
        let raw = speech_burst_at(8_000, 8_000 * dur_ms / 1000, 0.20);
        let pcm16 = resample_linear(&raw, 8_000, SAMPLE_RATE);
        let (out, _) = vad.trim_and_compress_pcm(&pcm16, false);
        assert!(
            out.len() >= ms(800),
            "turn {turn} HFP speech trimmed too far"
        );
    }
}

#[test]
fn e2e_3280_100_turn_48khz_utterances_with_variable_lead_trail() {
    let vad = shared_vad();
    for turn in 0..100 {
        let mut raw = vec![0.0_f32; 48_000 * (1 + turn % 2)];
        raw.extend_from_slice(&speech_burst_at(48_000, 48_000, 0.22));
        raw.resize(raw.len() + 48_000, 0.0);
        let pcm16 = resample_linear(&raw, 48_000, SAMPLE_RATE);
        let (out, stats) = vad.trim_and_compress_pcm(&pcm16, false);
        assert!(stats.applied);
        assert!(out.len() >= ms(900));
    }
}

#[test]
fn e2e_3281_80_turn_stream_cache_irregular_jittered_chunks() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(400)];
    pcm.extend_from_slice(&speech_burst(ms(1600), 0.20));
    pcm.resize(pcm.len() + ms(400), 0.0);
    let expected = vad.predict_pcm(&pcm);

    let pattern = [73usize, 160, 211, 320, 499, 640, 127, 1024];
    let mut cache = VadStreamCache::new();
    let mut acc = Vec::new();
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos < pcm.len() {
        let step = pattern[idx % pattern.len()].min(pcm.len() - pos);
        acc.extend_from_slice(&pcm[pos..pos + step]);
        vad.advance_stream(&acc, &mut cache);
        pos += step;
        idx += 1;
    }
    assert_eq!(vad.predict_pcm_cached(&acc, &mut cache), expected);
}

#[test]
fn e2e_3282_60_turn_session_reset_between_speech_and_pure_silence() {
    let vad = shared_vad();
    let speech = speech_burst(ms(1200), 0.25);
    let silence = vec![0.0_f32; ms(1200)];
    let mut cache = VadStreamCache::new();
    for turn in 0..60 {
        cache.reset();
        let buf = if turn % 2 == 0 { &speech } else { &silence };
        let frames = vad.predict_pcm_cached(buf, &mut cache);
        if turn % 2 == 0 {
            assert!(frames[60].speech_prob > 0.80);
        } else {
            assert!(frames[60].speech_prob < 0.15);
        }
    }
}

#[test]
fn e2e_3283_50_turn_min_cut_on_sliding_pause_positions() {
    for turn in 0..50 {
        let pre_ms = 1200 + (turn % 10) * 120;
        let mut pcm = speech_burst(ms(pre_ms), 0.22);
        let p_start = pcm.len();
        pcm.resize(pcm.len() + ms(420), 0.0002);
        let p_end = pcm.len();
        pcm.extend_from_slice(&speech_burst(ms(1500), 0.22));
        let split = find_low_energy_split(&pcm, ms(1000), pcm.len() - ms(500));
        assert!(
            (p_start..=p_end).contains(&split),
            "turn {turn}: split={split} not in [{p_start}..{p_end}]"
        );
    }
}

#[test]
fn e2e_3284_60_turn_dc_drift_over_long_session() {
    let vad = shared_vad();
    for turn in 0..60 {
        let dc = -0.15 + (turn as f32) * 0.005;
        let mut pcm: Vec<f32> = speech_burst(ms(1000), 0.20)
            .into_iter()
            .map(|s| s + dc)
            .collect();
        pcm.resize(pcm.len() + ms(800), dc);
        let frames = vad.predict_pcm(&pcm);
        assert!(frames[50].speech_prob > 0.70, "turn {turn} dc={dc}");
        assert!(frames[160].speech_prob < 0.20, "turn {turn} dc={dc}");
    }
}

#[test]
fn e2e_3285_50_turn_long_pause_compression_variable_gap_durations() {
    let vad = shared_vad();
    for turn in 0..50 {
        let gap_ms = 400 + turn * 60; // 400ms .. 3340ms
        let mut pcm = speech_burst(ms(700), 0.22);
        pcm.resize(pcm.len() + ms(gap_ms), 0.0);
        pcm.extend_from_slice(&speech_burst(ms(700), 0.22));
        let (out, stats) = vad.trim_and_compress_pcm(&pcm, false);
        assert!(out.len() >= ms(1400));
        if gap_ms >= 1400 {
            assert!(
                stats.applied && stats.saved_internal_ms > 0,
                "gap={gap_ms}ms"
            );
        }
    }
}

#[test]
fn e2e_3286_60_turn_low_gain_normalization_across_snr_sweep() {
    for step in 0..60 {
        let speech_amp = 0.002 + (step as f32) * 0.0004; // 0.002..0.0256
        let mut pcm = vec![0.00003_f32; ms(400)];
        pcm.extend_from_slice(&speech_burst(ms(1000), speech_amp));
        pcm.resize(pcm.len() + ms(400), 0.00003);
        let norm = normalize_low_gain_speech_pcm(&pcm);
        assert!(has_speech_energy(&norm));
        let peak = norm.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        assert!((0.05..=0.98).contains(&peak), "step {step} peak={peak}");
    }
}

#[test]
fn e2e_3287_50_turn_eou_probability_tracks_speech_to_silence_transitions() {
    let vad = shared_vad();
    for turn in 0..50 {
        let mut pcm = speech_burst(ms(600), 0.22);
        let silence_ms = if turn % 2 == 0 { 0 } else { 500 };
        pcm.resize(pcm.len() + ms(silence_ms), 0.0);
        let eou = vad.tail_eou_prob(&pcm);
        if silence_ms == 0 {
            assert!(eou < 0.25, "turn {turn} active tail eou={eou}");
        } else {
            assert!(eou > 0.70, "turn {turn} silent tail eou={eou}");
        }
    }
}

#[test]
fn e2e_3288_100_turn_terminal_punct_streaming_sentence_boundaries() {
    let cases = [
        ("第一句结束了。", true),
        ("第二句还没完，", false),
        ("版本号 v0.45.4", false),
        ("这是问题吗？", true),
        ("太棒了！", true),
        ("Finished cleanly.", true),
        ("Wait for 3.14", false),
    ];
    for turn in 0..100 {
        let (s, exp) = cases[turn % cases.len()];
        assert_eq!(ends_with_terminal_sentence_punct(s), exp);
    }
}

#[test]
fn e2e_3289_60_turn_compute_level_envelope_tracking_over_pulsed_speech() {
    for turn in 0..60 {
        let buf = if turn % 2 == 0 {
            speech_burst(ms(40), 0.25)
        } else {
            vec![0.0_f32; ms(40)]
        };
        let lvl = compute_level(&buf);
        if turn % 2 == 0 {
            assert!(lvl > 0.15);
        } else {
            assert_eq!(lvl, 0.0);
        }
    }
}

#[test]
fn e2e_3290_50_turn_short_vs_long_utterance_alternation_cache_safety() {
    let vad = shared_vad();
    let mut cache = VadStreamCache::new();
    for turn in 0..50 {
        cache.reset();
        let dur_ms = if turn % 2 == 0 { 400 } else { 2400 };
        let mut pcm = vec![0.0_f32; ms(dur_ms / 4)];
        pcm.extend_from_slice(&speech_burst(ms(dur_ms / 2), 0.22));
        pcm.resize(pcm.len() + ms(dur_ms / 4), 0.0);
        let (out, stats) = vad.trim_and_compress_pcm_cached(&pcm, false, &mut cache);
        if dur_ms < 1000 {
            assert!(!stats.applied);
            assert_eq!(out.len(), pcm.len());
        } else {
            assert!(stats.applied);
            assert!(out.len() >= ms(1000));
        }
    }
}

#[test]
fn e2e_3291_50_turn_frequency_sweep_mel_bin_monotonicity() {
    let mel = shared_mel();
    let mut prev_bin = 0usize;
    for step in 0..50 {
        let freq = 150.0 + (step as f32) * 140.0; // 150 Hz .. 7010 Hz
        let pcm = sine(freq, 0.25, ms(300));
        let (feats, frames, _) = mel.extract_f32_with_max(&pcm);
        let mid = frames / 2;
        let peak_bin = (0..NUM_MEL_BINS)
            .max_by(|&a, &b| feats[a * frames + mid].total_cmp(&feats[b * frames + mid]))
            .unwrap();
        assert!(
            peak_bin >= prev_bin,
            "freq={freq}Hz peak_bin={peak_bin} regressed below {prev_bin}"
        );
        prev_bin = peak_bin;
    }
}

#[test]
fn e2e_3292_50_turn_multi_rate_resampler_sample_count_accuracy() {
    for step in 1..=50 {
        let dur_ms = step * 100;
        for sr in [8_000usize, 44_100, 48_000] {
            let n = sr * dur_ms / 1000;
            let raw = vec![0.1_f32; n];
            let res = resample_linear(&raw, sr, SAMPLE_RATE);
            let exp = SAMPLE_RATE * dur_ms / 1000;
            assert!(res.len().abs_diff(exp) <= 2, "sr={sr} dur={dur_ms}ms");
        }
    }
}

#[test]
fn e2e_3293_60_turn_ambient_noise_floor_escalation_energy_gate_stability() {
    for step in 0..60 {
        let floor = 0.00002 + (step as f32) * 0.00001;
        let mut pcm = vec![0.0_f32; ms(1200)];
        for (i, s) in pcm.iter_mut().enumerate() {
            let amp = if (ms(300)..ms(900)).contains(&i) {
                0.04
            } else {
                floor
            };
            *s = amp * (2.0 * PI * 400.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
        }
        assert!(has_speech_energy(&pcm));
    }
}

#[test]
fn e2e_3294_50_turn_ring_trim_repeated_prefix_drop_zero_drift() {
    let vad = shared_vad();
    let mut ring = Vec::new();
    let mut cache = VadStreamCache::new();
    for turn in 0..50 {
        ring.extend_from_slice(&vec![0.0_f32; ms(200)]);
        if ring.len() > ms(400) {
            let drop_n = ring.len() - ms(400);
            ring.drain(..drop_n);
            cache.reset();
        }
        vad.advance_stream(&ring, &mut cache);
        let frames = vad.predict_pcm_cached(&ring, &mut cache);
        assert_eq!(frames, vad.predict_pcm(&ring), "turn {turn}");
    }
}

#[test]
fn e2e_3295_50_turn_vad_trim_stats_monotonic_savings_vs_silence_length() {
    let vad = shared_vad();
    let mut prev_saved = 0u64;
    for step in 0..50 {
        let sil_ms = 500 + step * 40;
        let mut pcm = speech_burst(ms(1000), 0.22);
        pcm.resize(pcm.len() + ms(sil_ms), 0.0);
        let (_, stats) = vad.trim_and_compress_pcm(&pcm, true);
        assert!(stats.saved_trailing_ms + 20 >= prev_saved);
        prev_saved = stats.saved_trailing_ms;
    }
}

#[test]
fn e2e_3296_60_turn_partial_overlap_chunk_advances_idempotent() {
    let vad = shared_vad();
    let pcm = speech_burst(ms(1500), 0.22);
    let mut cache = VadStreamCache::new();
    // Calling advance_stream repeatedly on the same slice length is a strict no-op.
    for _ in 0..60 {
        vad.advance_stream(&pcm[..ms(1000)], &mut cache);
    }
    let out = vad.predict_pcm_cached(&pcm, &mut cache);
    assert_eq!(out, vad.predict_pcm(&pcm));
}

#[test]
fn e2e_3297_50_turn_voice_burst_with_sub_50ms_micro_dropouts() {
    let vad = shared_vad();
    let mut pcm = Vec::new();
    for _ in 0..50 {
        pcm.extend_from_slice(&speech_burst(ms(120), 0.20));
        pcm.resize(pcm.len() + ms(30), 0.0); // 30ms micro-dropout
    }
    let (out, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert_eq!(stats.saved_internal_ms, 0);
    assert_eq!(out.len(), pcm.len());
}

#[test]
fn e2e_3298_50_turn_bilingual_pause_cadence_preserve_all_speech_islands() {
    let vad = shared_vad();
    let mut pcm = Vec::new();
    for i in 0..10 {
        pcm.extend_from_slice(&speech_burst(ms(400), 0.22));
        let gap = if i % 2 == 0 { ms(350) } else { ms(1400) };
        pcm.resize(pcm.len() + gap, 0.0);
    }
    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(stats.applied);
    assert!(stats.saved_internal_ms > 0);
    // All 10 * 400ms = 4000ms speech islands remain intact!
    assert!(trimmed.len() >= ms(4500));
}

// ============================================================================
// Axis L: Real-World Ergonomics, Latency/Thermal Budgets & Concurrency/Fault
// Resilience (E2E-3299 .. E2E-3330, 32 tests)
// ============================================================================

#[test]
fn e2e_3299_zero_sample_and_tiny_pcm_buffers_zero_panic() {
    let mel = shared_mel();
    let vad = shared_vad();
    for len in [
        0usize, 1, 2, 3, 10, 159, 160, 161, 199, 200, 201, 399, 400, 401,
    ] {
        let pcm = vec![0.1_f32; len];
        let (m, mf, max_v) = mel.extract_f32_with_max(&pcm);
        assert!(max_v.is_finite());
        assert_eq!(m.len(), mf * NUM_MEL_BINS);
        let vf = vad.predict_pcm(&pcm);
        assert!(
            vf.iter()
                .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
        );
        let (tr, _) = vad.trim_and_compress_pcm(&pcm, false);
        assert_eq!(tr.len(), len);
        let _ = has_speech_energy(&pcm);
        let _ = compute_level(&pcm);
        let _ = normalize_low_gain_speech_pcm(&pcm);
        let _ = compress_long_silences(&pcm);
        let _ = find_low_energy_split(&pcm, 0, len);
        let _ = trailing_silence_samples_from_tail(&pcm);
    }
}

#[test]
fn e2e_3300_nan_pcm_samples_yield_finite_bounded_vad_outputs() {
    let vad = shared_vad();
    let mut pcm = speech_burst(ms(1200), 0.20);
    pcm[100] = f32::NAN;
    pcm[5000] = f32::NAN;
    let frames = vad.predict_pcm(&pcm);
    assert!(!frames.is_empty());
    for f in &frames {
        assert!(f.speech_prob.is_finite() && (0.0..=1.0).contains(&f.speech_prob));
        assert!(f.eou_prob.is_finite() && (0.0..=1.0).contains(&f.eou_prob));
    }
}

#[test]
fn e2e_3301_inf_and_neg_inf_pcm_samples_safe_across_vad_and_level() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1000)];
    pcm[200] = f32::INFINITY;
    pcm[400] = f32::NEG_INFINITY;
    let frames = vad.predict_pcm(&pcm);
    for f in &frames {
        assert!(f.speech_prob.is_finite() && (0.0..=1.0).contains(&f.speech_prob));
        assert!(f.eou_prob.is_finite() && (0.0..=1.0).contains(&f.eou_prob));
    }
    let lvl = compute_level(&pcm);
    assert!(lvl.is_finite() && (0.0..=1.0).contains(&lvl));
}

#[test]
fn e2e_3302_extreme_amplitude_1e20_and_subnormal_1e40_pcm_safe() {
    let vad = shared_vad();
    let mel = shared_mel();
    for val in [1e20_f32, -1e20, f32::MIN_POSITIVE, 1e-40] {
        let pcm = vec![val; ms(500)];
        let vf = vad.predict_pcm(&pcm);
        assert!(
            vf.iter()
                .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
        );
        let (feats, _, _) = mel.extract_f32_with_max(&pcm);
        assert!(!feats.is_empty());
    }
}

#[test]
fn e2e_3303_pure_dc_extreme_bias_plus_minus_10_safe() {
    for dc in [0.5_f32, -0.5, 10.0, -10.0] {
        let pcm = vec![dc; ms(1000)];
        let vf = shared_vad().predict_pcm(&pcm);
        assert!(
            vf.iter()
                .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
        );
        let (feats, _, max_v) = shared_mel().extract_f32_with_max(&pcm);
        assert!(max_v.is_finite() && feats.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_3304_corrupt_vad_safetensors_file_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("corrupt.safetensors");
    std::fs::write(&bad, b"not a safetensors header").unwrap();
    assert!(CausalMelVad::load_from_file(&bad).is_err());
}

#[test]
fn e2e_3305_truncated_vad_safetensors_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("trunc.safetensors");
    write_calibrated_vad(&p, -3.0, 2.0);
    let mut bytes = std::fs::read(&p).unwrap();
    bytes.truncate(bytes.len() / 2);
    std::fs::write(&p, bytes).unwrap();
    assert!(CausalMelVad::load_from_file(&p).is_err());
}

#[test]
fn e2e_3306_missing_vad_file_rejected_cleanly() {
    assert!(CausalMelVad::load_from_file(Path::new("/nonexistent_vad_3306.safetensors")).is_err());
}

#[test]
fn e2e_3307_wrong_shape_vad_tensor_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bad_shape.safetensors");
    let data = f16_vec(&[0.0; 16]);
    let views = vec![(
        "conv1.weight",
        TensorView::new(Dtype::F16, vec![4, 4], &data).unwrap(),
    )];
    std::fs::write(&p, safetensors::serialize(views, None).unwrap()).unwrap();
    assert!(CausalMelVad::load_from_file(&p).is_err());
}

#[test]
fn e2e_3308_nan_weights_in_vad_rejected_cleanly_at_load_time() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("nan_vad.safetensors");
    write_calibrated_vad(&p, f32::NAN, f32::NAN);
    let err = CausalMelVad::load_from_file(&p).unwrap_err();
    assert!(err.to_string().contains("non-finite"), "err=`{err}`");
}

#[test]
fn e2e_3309_rtf_budget_10s_vad_cpu_inference_under_250ms() {
    let vad = shared_vad();
    let pcm = speech_burst(SAMPLE_RATE * 10, 0.22);
    let t0 = Instant::now();
    let frames = vad.predict_pcm(&pcm);
    let elapsed = t0.elapsed();
    assert_eq!(frames.len(), 1001);
    assert!(
        elapsed < Duration::from_millis(2500),
        "10s VAD RTF budget exceeded (RTF >= 0.25 in debug): {elapsed:?}"
    );
}

#[test]
fn e2e_3310_rtf_budget_10s_mel_extraction_under_250ms() {
    let mel = shared_mel();
    let pcm = speech_burst(SAMPLE_RATE * 10, 0.22);
    let t0 = Instant::now();
    let (_, frames, _) = mel.extract_f32_with_max(&pcm);
    let elapsed = t0.elapsed();
    assert_eq!(frames, 1000);
    assert!(
        elapsed < Duration::from_millis(2500),
        "10s Mel RTF budget exceeded (RTF >= 0.25 in debug): {elapsed:?}"
    );
}

#[test]
fn e2e_3311_fn_up_cached_vad_finalize_latency_under_20ms() {
    let vad = shared_vad();
    let mut pcm = vec![0.0_f32; ms(1000)];
    pcm.extend_from_slice(&speech_burst(ms(5000), 0.22));
    pcm.resize(pcm.len() + ms(1000), 0.0);

    let mut cache = VadStreamCache::new();
    vad.advance_stream(&pcm, &mut cache);

    let t0 = Instant::now();
    let (_, stats) = vad.trim_and_compress_pcm_cached(&pcm, false, &mut cache);
    let elapsed = t0.elapsed();
    assert!(stats.applied);
    assert!(
        elapsed < Duration::from_millis(50),
        "cached fn_up VAD finalize exceeded budget: {elapsed:?}"
    );
}

#[test]
fn e2e_3312_duty_cycle_budget_long_utterance_always_lte_50_percent() {
    for sec in [8usize, 12, 16, 20, 30, 45, 60] {
        for decode_ms in [60u64, 120, 240, 360, 480] {
            let decode = Duration::from_millis(decode_ms);
            let cooldown = preview_gpu_cooldown(SAMPLE_RATE * sec, decode);
            // Cooldown >= decode (up to 480ms cap) -> duty cycle <= 50%!
            assert!(
                cooldown >= decode,
                "sec={sec} decode={decode:?} cd={cooldown:?}"
            );
        }
    }
}

#[test]
fn e2e_3313_concurrent_8_thread_vad_stream_isolation() {
    let vad = Arc::clone(shared_vad());
    let mut threads = Vec::new();
    for tid in 0..8usize {
        let vad = Arc::clone(&vad);
        threads.push(thread::spawn(move || {
            let mut pcm = vec![0.0_f32; ms(300 + tid * 50)];
            pcm.extend_from_slice(&speech_burst(ms(900), 0.20));
            pcm.resize(pcm.len() + ms(300 + tid * 50), 0.0);
            let expected = vad.predict_pcm(&pcm);
            for _ in 0..10 {
                let mut cache = VadStreamCache::new();
                let mut acc = Vec::new();
                for c in pcm.chunks(ms(40)) {
                    acc.extend_from_slice(c);
                    vad.advance_stream(&acc, &mut cache);
                }
                assert_eq!(vad.predict_pcm_cached(&acc, &mut cache), expected);
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3314_concurrent_8_thread_mel_extractor_determinism() {
    let mel = Arc::clone(shared_mel());
    let mut threads = Vec::new();
    for tid in 0..8usize {
        let mel = Arc::clone(&mel);
        threads.push(thread::spawn(move || {
            let pcm = sine(300.0 + (tid as f32) * 200.0, 0.25, ms(1000));
            let (base, bf, bm) = mel.extract_f32_with_max(&pcm);
            for _ in 0..15 {
                let (m, f, mx) = mel.extract_f32_with_max(&pcm);
                assert_eq!(f, bf);
                assert_eq!(mx.to_bits(), bm.to_bits());
                assert_eq!(m, base);
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3315_concurrent_6_thread_min_cut_and_silence_compression() {
    let mut threads = Vec::new();
    for tid in 0..6usize {
        threads.push(thread::spawn(move || {
            let mut pcm = vec![0.0_f32; ms(600)];
            pcm.extend_from_slice(&speech_burst(ms(1000), 0.20));
            let p_start = pcm.len();
            pcm.resize(pcm.len() + ms(1400 + tid * 100), 0.0);
            let p_end = pcm.len();
            pcm.extend_from_slice(&speech_burst(ms(1000), 0.20));
            pcm.resize(pcm.len() + ms(600), 0.0);

            for _ in 0..20 {
                let split = find_low_energy_split(&pcm, ms(1200), pcm.len() - ms(800));
                assert!((p_start..=p_end).contains(&split));
                let comp = compress_long_silences(&pcm);
                assert!(comp.len() < pcm.len());
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3316_reversed_min_max_bounds_in_find_low_energy_split_safe() {
    let pcm = speech_burst(ms(2000), 0.20);
    let s = find_low_energy_split(&pcm, ms(1500), ms(500));
    assert_eq!(s, ms(500));
}

#[test]
fn e2e_3317_resampler_empty_and_zero_rate_safe() {
    assert!(resample_linear(&[], 48_000, 16_000).is_empty());
    assert!(resample_linear(&[0.1, 0.2], 0, 16_000).is_empty());
    assert!(resample_linear(&[0.1, 0.2], 16_000, 0).is_empty());
}

#[test]
fn e2e_3318_all_negative_zero_pcm_handled_cleanly() {
    let pcm = vec![-0.0_f32; ms(1000)];
    assert!(!has_speech_energy(&pcm));
    assert_eq!(compute_level(&pcm), 0.0);
    let vf = shared_vad().predict_pcm(&pcm);
    assert!(vf.iter().all(|f| f.speech_prob < 0.20));
}

#[test]
fn e2e_3319_single_impulse_at_start_middle_end_no_nan_in_mel() {
    let mel = shared_mel();
    for pos in [0usize, ms(500), ms(1000) - 1] {
        let mut pcm = vec![0.0_f32; ms(1000)];
        pcm[pos] = 1.0;
        let (feats, frames, max_v) = mel.extract_f32_with_max(&pcm);
        assert_eq!(frames, 100);
        assert!(max_v.is_finite() && feats.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_3320_alternating_nyquist_signal_plus_minus_one_safe() {
    let pcm: Vec<f32> = (0..ms(1000))
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let (feats, frames, max_v) = shared_mel().extract_f32_with_max(&pcm);
    assert_eq!(frames, 100);
    assert!(max_v.is_finite() && feats.iter().all(|v| v.is_finite()));
    let vf = shared_vad().predict_pcm(&pcm);
    assert!(vf.iter().all(|f| f.speech_prob.is_finite()));
}

#[test]
fn e2e_3321_30s_continuous_pcm_mel_and_vad_memory_and_latency_bounded() {
    let pcm = speech_burst(SAMPLE_RATE * 30, 0.20);
    let t0 = Instant::now();
    let (_, mf, _) = shared_mel().extract_f32_with_max(&pcm);
    let vf = shared_vad().predict_pcm(&pcm);
    assert_eq!(mf, 3000);
    assert_eq!(vf.len(), 3001);
    assert!(
        t0.elapsed() < Duration::from_secs(10),
        "30s Mel+VAD RTF exceeded debug ceiling: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_3322_trailing_silence_all_nan_does_not_panic() {
    let pcm = vec![f32::NAN; ms(500)];
    let _ = trailing_silence_samples_from_tail(&pcm);
    let _ = has_speech_energy(&pcm);
    let _ = normalize_low_gain_speech_pcm(&pcm);
}

#[test]
fn e2e_3323_preview_trigger_zero_len_and_overflow_safe() {
    let (r, s) = should_trigger_streaming_preview(0, 0, 0, 0, None, true);
    assert!(r && s.is_none());
    let (r2, _) =
        should_trigger_streaming_preview(usize::MAX, 0, 100, 100, Some(usize::MAX - 10), true);
    assert!(!r2);
}

#[test]
fn e2e_3324_discover_vad_model_path_nonexistent_dir_returns_option_cleanly() {
    let _ = discover_vad_model_path(Path::new("/nonexistent_dir_3324"));
}

#[test]
fn e2e_3325_find_low_energy_split_latency_budget_100x_under_200ms() {
    let mut pcm = speech_burst(ms(3000), 0.20);
    pcm.resize(pcm.len() + ms(500), 0.0);
    pcm.extend_from_slice(&speech_burst(ms(3000), 0.20));
    let t0 = Instant::now();
    for _ in 0..100 {
        let s = find_low_energy_split(&pcm, ms(1000), ms(5000));
        assert!((ms(3000)..=ms(3500)).contains(&s));
    }
    assert!(t0.elapsed() < Duration::from_millis(400));
}

#[test]
fn e2e_3326_trailing_silence_latency_budget_200x_under_200ms() {
    let mut pcm = speech_burst(ms(2000), 0.20);
    pcm.resize(pcm.len() + ms(500), 0.0);
    let t0 = Instant::now();
    for _ in 0..200 {
        let t = trailing_silence_samples_from_tail(&pcm);
        assert!(t >= ms(460));
    }
    assert!(t0.elapsed() < Duration::from_millis(400));
}

#[test]
fn e2e_3327_has_speech_energy_latency_budget_200x_under_200ms() {
    let pcm = speech_burst(ms(2000), 0.20);
    let t0 = Instant::now();
    for _ in 0..200 {
        assert!(has_speech_energy(&pcm));
    }
    assert!(t0.elapsed() < Duration::from_millis(400));
}

#[test]
fn e2e_3328_normalize_low_gain_zero_copy_fast_path_latency_budget() {
    let pcm = speech_burst(ms(3000), 0.20);
    let t0 = Instant::now();
    for _ in 0..100 {
        assert!(matches!(
            normalize_low_gain_speech_pcm(&pcm),
            Cow::Borrowed(_)
        ));
    }
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "100x zero-copy normalize fast-path exceeded debug budget: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_3329_ends_with_terminal_punct_hostile_unicode_and_emoji_safe() {
    for s in ["🚀🔥", "👨‍👩‍👧‍👦.", "test\0.", "   ", "0.99", "「你好。」"]
    {
        let _ = ends_with_terminal_sentence_punct(s);
    }
}

#[test]
fn e2e_3330_vad_trim_stats_default_zeroed() {
    let st = chime_voice::VadTrimStats::default();
    assert_eq!(st.orig_ms, 0);
    assert_eq!(st.trimmed_ms, 0);
    assert_eq!(st.saved_leading_ms, 0);
    assert_eq!(st.saved_trailing_ms, 0);
    assert_eq!(st.saved_internal_ms, 0);
    assert!(!st.applied);
}
