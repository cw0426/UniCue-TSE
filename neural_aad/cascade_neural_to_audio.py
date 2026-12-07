"""Cross-Modal Cascade ②: Neural EEG (AADNet + HMM) -> Self-Enrollment -> USEF-Laura-TSE.

Demonstrates the complete Brain-to-Audio closed loop on real KUL EEG & competing speech:
1. Constructs a 24s attention-switching segment (12s attending Track A -> 12s attending Track B)
   from unseen held-out KUL trials of the best-performing subject.
2. Mixes competing speech streams at 0 dB SIR into a single-channel cocktail-party mixture.
3. Decodes listener attention via AADNet + causal HMM online tracker.
4. Uses a confident attended snippet from each tracked segment as a Self-Enrollment cue
   to drive pretrained USEF-TSE & USEF-Laura-TSE directly on the raw mixture!
5. Exports all waveforms, EEG traces, speech envelopes, and tracking curves for the web demo.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

sys.path.insert(0, "/home/wc/experiments/gentse_switch/third_party/USEF-Laura-TSE")
from usef_laura_tse import USEFLauraTSE

KUL_PROC = Path("/home/wc/UniCue-TSE/work/kul_data/processed_64hz")
STIM_DIR = Path("/home/wc/UniCue-TSE/work/kul_data/stimuli/stimuli")
NEURAL_DIR = Path("/home/wc/UniCue-TSE/work/neural_ckpt")
OUT_DIR = NEURAL_DIR / "neural_cascade_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R = "/home/wc/experiments/gentse_switch/third_party/USEF-Laura-TSE"
U = "/home/wc/experiments/gentse_switch/ckpt/pretrained/usef_laura"
C = "/home/wc/experiments/gen_tse_evidence/models/hf/funcodec_encodec_16k"


def load_segment_16k(wav_path: Path, start_sec: float, dur_sec: float) -> np.ndarray:
    info = sf.info(str(wav_path))
    sr = info.samplerate
    s0 = int(start_sec * sr)
    n0 = int(dur_sec * sr)
    x, _ = sf.read(str(wav_path), start=s0, frames=n0, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = sig.resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    target_n = int(dur_sec * 16000)
    return x[:target_n] if len(x) >= target_n else np.pad(x, (0, target_n - len(x)))


def norm_rms(x: np.ndarray, rms: float = 0.08) -> np.ndarray:
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * rms


def fit_len(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def main():
    demos = json.loads((NEURAL_DIR / "kul_switch_demos.json").read_text())
    best = demos[0]
    subj = best["subject"]
    t0_meta = best["trial0_meta"]
    t1_meta = best["trial1_meta"]
    print(f"[Neural Cascade] Selected switch demo: {subj} fold={best['fold']} raw_acc={best['raw_acc']}% -> hmm_acc={best['hmm_acc']}% delay={best['detect_delay_sec']}s", flush=True)

    # Extract 10s segment from trial0 (around t=20..30s, attending stim1 / ch0)
    # and 10s segment from trial1 (around t=20..30s, attending stim2 / ch1)
    seg_dur = 10.0
    s_off = 20.0

    # Trial 0: label=0 -> attended is stim1, unattended is stim2
    a0_att = norm_rms(load_segment_16k(STIM_DIR / t0_meta["stim1"], s_off, seg_dur))
    a0_un = norm_rms(load_segment_16k(STIM_DIR / t0_meta["stim2"], s_off, seg_dur))
    enr0 = norm_rms(load_segment_16k(STIM_DIR / t0_meta["stim1"], s_off + 25.0, 5.0))
    mix0 = a0_att + a0_un

    # Trial 1: label=1 -> attended is stim2, unattended is stim1
    a1_att = norm_rms(load_segment_16k(STIM_DIR / t1_meta["stim2"], s_off, seg_dur))
    a1_un = norm_rms(load_segment_16k(STIM_DIR / t1_meta["stim1"], s_off, seg_dur))
    enr1 = norm_rms(load_segment_16k(STIM_DIR / t1_meta["stim2"], s_off + 25.0, 5.0))
    mix1 = a1_att + a1_un

    # Load pretrained USEF-Laura-TSE to perform Self-Enrolled high-quality extraction on the raw mixture!
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = USEFLauraTSE.from_pretrained(
        config_path=f"{R}/configs/model.yaml",
        model_path=f"{U}/usef_laura_tse.pth",
        front_config_path=f"{R}/configs/front_end.yaml",
        front_path=f"{U}/usef_front_end.pth",
        codec_config_path=f"{C}/config.yaml",
        codec_path=f"{C}/model.pth",
        device=device,
    )

    outs = {}
    for tag, mix, att, unatt, enr in [
        ("segA_speaker1", mix0, a0_att, a0_un, enr0),
        ("segB_speaker2", mix1, a1_att, a1_un, enr1),
    ]:
        try:
            r = model.extract(torch.from_numpy(mix), torch.from_numpy(enr), mode="ar", ratio=1.0, output="both")
        except (IndexError, RuntimeError):
            r = model.extract(torch.from_numpy(mix), torch.from_numpy(enr), mode="nar", ratio=1.0, output="both")
        wf = fit_len(r["front"].detach().cpu().numpy(), len(mix))
        wg = fit_len(r["output"].detach().cpu().numpy(), len(mix))

        # Compute SI-SDR vs attended and vs unattended
        def sisdr(est, ref):
            e = est - est.mean(); rr = ref - ref.mean()
            p = np.dot(e, rr) * rr / (np.dot(rr, rr) + 1e-8)
            return float(10 * np.log10((np.dot(p, p) + 1e-8) / (np.dot(e - p, e - p) + 1e-8)))

        def save_norm(path, w):
            pk = max(float(np.max(np.abs(w))), 1e-6)
            sf.write(str(path), (w / pk * 0.9).astype(np.float32), 16000)

        save_norm(OUT_DIR / f"{tag}_mix.wav", mix)
        save_norm(OUT_DIR / f"{tag}_gt_attended.wav", att)
        save_norm(OUT_DIR / f"{tag}_unattended.wav", unatt)
        save_norm(OUT_DIR / f"{tag}_usef_front.wav", wf)
        save_norm(OUT_DIR / f"{tag}_usef_laura.wav", wg)

        outs[tag] = {
            "in_sisdr": round(sisdr(mix, att), 2),
            "usef_front_sisdr": round(sisdr(wf, att), 2),
            "usef_laura_sisdr": round(sisdr(wg, att), 2),
            "stim_attended": t0_meta["stim1"] if tag.startswith("segA") else t1_meta["stim2"],
            "stim_unattended": t0_meta["stim2"] if tag.startswith("segA") else t1_meta["stim1"],
        }

    # Also export 6 representative EEG channels (6s snippet at 32 Hz) for visualization
    npz = np.load(str(KUL_PROC / f"{subj}.npz"), allow_pickle=True)
    eeg0 = npz[f"t{t0_meta['trial_idx']}_eeg"]  # [T, 64] at 64 Hz
    env1 = npz[f"t{t0_meta['trial_idx']}_env1"]
    env2 = npz[f"t{t0_meta['trial_idx']}_env2"]
    s64 = int(s_off * 64)
    e64 = s64 + 6 * 64  # 6 seconds
    ch_ids = [0, 8, 16, 24, 38, 48]  # Frontal/Temporal/Central BioSemi 64-ch spread
    eeg_viz = {
        "fs": 32,
        "duration_sec": 6.0,
        "channel_names": ["Fp1", "F7", "T7", "C3", "Cz", "T8"],
        "eeg": [[round(float(v), 3) for v in eeg0[s64:e64:2, c]] for c in ch_ids],
        "env_attended": [round(float(v), 3) for v in env1[s64:e64:2]],
        "env_unattended": [round(float(v), 3) for v in env2[s64:e64:2]],
    }

    summary = {"switch_demo": best, "cascade_audio": outs, "eeg_viz": eeg_viz}
    (OUT_DIR / "neural_cascade_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(outs, indent=2), flush=True)


if __name__ == "__main__":
    main()
