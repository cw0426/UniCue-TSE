# UniCue-TSE: Unified Multimodal Target Speaker Extraction Across Audio, Spatial, and Neural Cues

[![GitHub Pages Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2563eb?style=for-the-badge)](https://cw0426.github.io/UniCue-TSE/)
[![Modalities](https://img.shields.io/badge/Cues-Audio%20%7C%20Spatial%20%7C%20Neural-7c3aed?style=for-the-badge)](#architecture)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ea580c?style=for-the-badge)](https://pytorch.org/)

**UniCue-TSE** is a unified, reproducible multimodal Target Speaker Extraction (TSE) benchmark, training suite, and interactive web demo built upon the survey *"Multimodal Target Speaker Extraction: Towards Unified Speaker Cues Across Modalities"* (Qian et al., 2026).

It integrates three complementary cue modalities — **Audio Enrollment (Part 1, 王淳)**, **Spatial Localization (Part 2, 夏易娴)**, and **Neural EEG Attention (Part 3, 吴纯晔)** — together with **two cross-modal cascades** (`Spatial → Generative` and `Neural → Self-Enrolled Audio`).

---

## Architecture & Paper-to-Code Mapping

| Track | Modality Cue | Covered Papers | Implementation & Weights | Datasets |
|---|---|---|---|---|
| **Track A** | **Audio Enrollment** | WeSep BSRNN, USEF-TSE (TASLP 2025), LauraTSE (ASRU 2025), USEF-Laura-TSE (arXiv:2601.06006) | Pretrained weights unified in [`audio_tse/run_audio_tse.py`](audio_tse/run_audio_tse.py) | Libri2Mix Clean (100), Libri2Mix Noisy (100), REAL-T Meetings (24) |
| **Track B** | **Spatial Direction + Voiceprint** | L-SpEx (ICASSP 2022) + Differentiable Souden MVDR + Spatial→Generative Cascade | Frozen WeSpeaker + WeSep prior combined with trainable physics-informed SRP-PHAT Localizer & 2-stage MVDR ([`spatial_tse/`](spatial_tse/)) | 4-Mic Reverberant MC-Libri2Mix (2,400 train / 200 val / 300 stratified test) |
| **Track C** | **Neural EEG Attention** | AADNet (Pearson Correlation CNN) + LSR (Ridge) + Causal 2-State HMM Tracking + Self-Enrollment | Strict 4-Fold Cross-Trial Siamese AADNet + HMM filter + Neural→USEF-Laura closed loop ([`neural_aad/`](neural_aad/)) | KU Leuven (KUL) 64-ch EEG Dataset (`S1–S4`, 209 min synchronized EEG + dual-talker stimuli) |

---

## Experimental Results

### 1. Track A — Audio Cues: Discriminative vs. Generative vs. D+G Synergy

Evaluated under a unified protocol (`SI-SDR`, `PESQ`, `ESTOI`, `DNSMOS OVRL`, WeSpeaker `Spk Sim`, Target `Confusion Rate`, Whisper-base `dWER`):

#### Libri2Mix Clean (`n = 100`, 50 Same-Gender + 50 Cross-Gender)
| System | Paradigm | SI-SDR (dB) ↑ | PESQ ↑ | ESTOI ↑ | DNSMOS OVRL ↑ | Spk Sim ↑ | dWER ↓ | Confusion ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mixture | Input | 0.23 | 1.16 | 0.543 | 2.513 | 0.449 | 74.4% | 57.0% |
| WeSep BSRNN | Emb · Disc. | 13.24 | 2.65 | 0.829 | 3.100 | 0.631 | 14.2% | 8.0% |
| **USEF-TSE** | Emb-Free · Disc. | **20.19** | **3.40** | **0.938** | 3.159 | **0.675** | **6.0%** | 1.0% |
| **LauraTSE** | Codec LM · Gen. | —* | 2.45 | 0.837 | **3.309** | 0.617 | 13.3% | **0.0%** |
| **USEF-Laura-TSE** | Synergy · D+G | —* | 2.85 | 0.851 | 3.280 | 0.625 | 7.0% | 1.0% |

#### Libri2Mix Noisy (`n = 100`, 50 Same-Gender + 50 Cross-Gender)
| System | Paradigm | SI-SDR (dB) ↑ | PESQ ↑ | ESTOI ↑ | DNSMOS OVRL ↑ | Spk Sim ↑ | dWER ↓ | Confusion ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mixture | Input | -1.65 | 1.08 | 0.408 | 1.582 | 0.388 | 82.5% | 51.0% |
| WeSep BSRNN | Emb · Disc. | 4.39 | 1.39 | 0.568 | 2.367 | 0.503 | 47.1% | 13.0% |
| **USEF-TSE** | Emb-Free · Disc. | **9.72** | **1.90** | **0.747** | 2.785 | **0.581** | **19.1%** | **5.0%** |
| LauraTSE | Codec LM · Gen. | —* | 1.47 | 0.571 | 2.772 | 0.517 | 56.0% | 6.0% |
| **USEF-Laura-TSE** | Synergy · D+G | —* | 1.78 | 0.628 | **2.951** | 0.520 | 26.5% | 6.0% |

*\*Codec-based generative models resynthesize waveform phase via FunCodec, making sample-aligned SI-SDR non-informative; evaluate perceptual quality, intelligibility, and identity via DNSMOS, PESQ, dWER, and Spk Sim (Survey Table IV).*

> **Key Takeaways**: (1) Discriminative `USEF-TSE` achieves the strongest fidelity (`20.19 dB` Clean / `9.72 dB` Noisy) and lowest `dWER` (`6.0%` / `19.1%`). (2) Pure generative `LauraTSE` achieves top perceptual quality (`DNSMOS 3.309`) but suffers content drift (`dWER 13.3%` Clean, `56.0%` Noisy). (3) **D+G Synergy (`USEF-Laura-TSE`) cuts `LauraTSE`'s dWER in half** (`13.3% → 7.0%` Clean, `56.0% → 26.5%` Noisy) while achieving the highest noisy `DNSMOS (2.951)`. (4) On real-world **REAL-T** meetings (`n = 24`), all LibriSpeech-trained models exhibit substantial domain shift (`DNSMOS 1.30–1.77`, `WER > 100%`), highlighting the simulated-to-real gap discussed in Survey Sec. VII-A.

---

### 2. Track B — Spatial Cues: 4-Mic L-SpEx & Spatial→Generative Cascade

Trained on simulated 4-microphone reverberant **MC-Libri2Mix** (`4 cm` ULA, `RT60 ∈ [0.16, 0.42]s`, `181` azimuth classes `0°..180°`) by combining frozen pretrained `WeSpeaker` & `WeSep` speaker priors with a trainable **Target Speaker Localizer** (Target-Masked SRP-PHAT + 1D-Conv DoA refiner + `DF_angle` + `DF_beam`) and differentiable **2-Stage Souden MVDR**:

#### Stratified Evaluation on 300 Unseen Test Trials
| Subset | `n` | Monaural Prior (ch0) | Mask-MVDR (Baseline) | **L-SpEx (Ours)** | L-SpEx DoA MAE ↓ | DoA Acc@5° ↑ | DoA Acc@10° ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 300 | 7.52 dB | 7.46 dB | **8.11 dB** (+0.65) | **7.29°** | **86.0%** | **87.7%** |
| **Angle ≥ 45°** | 150 | 8.30 dB | 8.69 dB | **9.35 dB** (+0.66) | 9.91° | 88.7% | 89.3% |
| **Angle < 45° (Hard)** | 150 | 6.74 dB | 6.24 dB | **6.87 dB** (+0.63) | 4.67° | 83.3% | 86.0% |
| **Same Gender (Hard)** | 150 | 4.35 dB | 4.81 dB | **5.39 dB** (+0.58) | 11.88° | 76.7% | 79.3% |
| **Cross Gender** | 150 | 10.68 dB | 10.11 dB | **10.83 dB** (+0.72) | **2.70°** | **95.3%** | **96.0%** |

#### Cross-Modal Cascade ①: Spatial (`L-SpEx`) → Discriminative/Generative Backend (`n = 60`)
- Cascading `L-SpEx` into `USEF-TSE` boosts `PESQ` (`1.95 → 2.42`), `DNSMOS` (`2.104 → 2.451`), and cuts `dWER` (`34.2% → 25.3%`) and target confusion (`20.0% → 13.3%`).
- Cascading `L-SpEx` into `USEF-Laura-TSE` further boosts perceptual quality to **`DNSMOS OVRL = 2.690`** (`BAK = 3.530`, cleanest background across all 7 tested pipelines).

---

### 3. Track C — Neural Cues: KUL 64-ch EEG AADNet + Causal HMM + Self-Enrollment

Evaluated under **strict 4-Fold Cross-Trial** validation (zero trial leakage; symmetric Siamese Pearson correlation scoring eliminates left/right ear & eye-gaze memorization bias):

#### Cross-Trial AAD Accuracy Across Decision Window Lengths (`S1–S4` Mean)
| Method | 1s | 2s | 5s | 10s | 20s | 40s |
|---|---:|---:|---:|---:|---:|---:|
| LSR (Ridge Backward TRF) | 55.57% | 57.56% | 61.62% | 65.26% | 71.55% | 77.43% |
| **AADNet (Siamese Pearson Corr)** | 54.69% | **57.95%** | **62.02%** | **66.80%** | **72.37%** | **79.86%** *(S2: 90.28%)* |

#### Causal HMM Temporal Post-Processing & Attention-Switch Tracking
- **1s Raw → HMM Steady-State**: `54.69% → 66.93%` (**+12.24%**)
- **2s Raw → HMM Steady-State**: `57.95% → 74.65%` (**+16.70%**)
- **Mean Attention-Switch Detection Delay**: **`11.62 s`** (best unseen switch demo `S1 Fold 0`: `56.25% → 75.83%`, switch detected in `10 s`)
- **Cross-Modal Cascade ② (`Neural → Self-Enrollment → USEF-Laura-TSE`)**: On real KUL Dutch dual-talker mixtures (`in SI-SDR ≈ 0 dB`), HMM-locked self-enrollment drives `USEF-TSE` to **`+19.10 dB` / `+15.77 dB` SI-SDR** and `USEF-Laura-TSE` to **`DNSMOS 3.335 / 3.389`**.

---

## Repository Structure

```text
UniCue-TSE/
├── configs/
│   └── paths.yaml                      # Dataset & pretrained checkpoint paths
├── audio_tse/
│   ├── prepare_lists.py                # Balanced Libri2Mix & REAL-T manifest builder
│   └── run_audio_tse.py                # Unified runner for WeSep / USEF-TSE / LauraTSE / USEF-Laura
├── spatial_tse/
│   ├── simulate_mc_libri2mix.py        # 4-mic ULA reverberant MC-Libri2Mix simulator (pyroomacoustics)
│   ├── extract_spk_embs.py             # Frozen WeSpeaker embedding extraction
│   ├── extract_wesep_priors.py         # Pretrained WeSep monaural prior extraction
│   ├── model_lspex.py                  # Physics-informed L-SpEx (SRP-PHAT + 2-Stage MVDR) & Mask-MVDR
│   ├── train_lspex.py                  # Training & 300-trial stratified evaluation
│   └── cascade_spatial_to_audio.py     # Spatial -> USEF-Laura-TSE cascade
├── neural_aad/
│   ├── preprocess_kul.py               # KUL 64-ch EEG (CAR, 1-31 Hz, 64 Hz) + power-law speech envelopes
│   ├── model_aadnet.py                 # Symmetric Siamese AADNet (72xT EEG + 9xT Audio Pearson Corr)
│   ├── train_aadnet_hmm.py             # 4-Fold Cross-Trial LSR + AADNet + Causal HMM switch tracking
│   └── cascade_neural_to_audio.py      # Brain-to-Audio self-enrollment closed loop
├── evaluation/
│   └── eval_metrics.py                 # Unified SI-SDR / PESQ / ESTOI / DNSMOS / SpkSim / Confusion / dWER
├── checkpoints/                        # Lightweight trained checkpoints (<13 MB total)
│   ├── lspex_best.pt                   # Trained 4-mic L-SpEx (6.9 MB)
│   ├── mask_mvdr_best.pt               # Trained 4-mic Mask-MVDR baseline (4.7 MB)
│   └── aadnet_S{1..4}.pt               # Trained KUL Cross-Trial AADNet weights (325 KB each)
├── scripts/
│   └── export_demo_bundle.py           # Exports metrics JSON + 78 MP3 audio demos to docs/assets/
├── docs/                               # Static GitHub Pages interactive demo site (5.7 MB)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── assets/
├── requirements.txt
└── README.md
```

---

## Deploying the Interactive Demo on GitHub Pages

The `docs/` folder is a **100% self-contained static web application** (no backend server required):

1. Push this repository to GitHub:
   ```bash
   git remote add origin https://github.com/cw0426/UniCue-TSE.git
   git push -u origin main
   ```
2. Open your GitHub repository → **Settings** → **Pages** → **Build and deployment**:
   - **Source**: `Deploy from a branch`
   - **Branch**: `main` / folder **`/docs`** → click **Save**.
3. Your live interactive demo will be published within ~1 minute at:
   `https://cw0426.github.io/UniCue-TSE/`

To preview locally on any machine:
```bash
cd docs && python3 -m http.server 8080
# Open http://localhost:8080
```
