"""Preprocess KU Leuven (KUL) AAD Dataset (S1..S4) for AADNet & HMM tracking.

Follows standard Biesmans et al. (2017) & AADNet preprocessing:
1. EEG (64 ch, 128 Hz): bandpass 1-32 Hz (Butterworth), common average reference (CAR),
   downsample to 64 Hz, z-score per channel per trial.
2. Paired Audio Stimuli (dry wavs): Hilbert / power-law (|x|^0.6) speech envelope,
   bandpass 1-32 Hz, downsample to 64 Hz, z-score per trial.
3. Saves synchronized (eeg [T, 64], env1 [T], env2 [T], label, wav1_path, wav2_path) per trial.
   Uses the 8 main trials (~6 min each = 48 min per subject) to guarantee clean cross-trial splits.
"""
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.signal as sig
import soundfile as sf

KUL_DIR = Path("/home/wc/UniCue-TSE/work/kul_data")
STIM_DIR = KUL_DIR / "stimuli" / "stimuli"
OUT_DIR = KUL_DIR / "processed_64hz"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FS = 64


def bandpass(x: np.ndarray, fs: float, low: float = 1.0, high: float = 31.0, axis: int = 0) -> np.ndarray:
    sos = sig.butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    return sig.sosfiltfilt(sos, x, axis=axis)


def extract_speech_envelope(wav_path: Path, target_len: int, target_fs: int = TARGET_FS) -> np.ndarray:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    # Power-law envelope compression (Biesmans et al. 2017: |x|^0.6) + lowpass + resample
    # First decimate envelope cleanly in two stages for speed & anti-aliasing
    env = np.abs(audio) ** 0.6
    # Downsample to 128 Hz then 64 Hz using resample_poly
    # sr is typically 44100 Hz
    g = int(np.gcd(sr, target_fs))
    env_ds = sig.resample_poly(env, target_fs // g, sr // g).astype(np.float64)
    # Match EEG duration
    if len(env_ds) >= target_len:
        env_ds = env_ds[:target_len]
    else:
        env_ds = np.pad(env_ds, (0, target_len - len(env_ds)))
    env_filt = bandpass(env_ds, fs=target_fs, low=1.0, high=31.0, axis=0)
    env_filt = (env_filt - env_filt.mean()) / (env_filt.std() + 1e-8)
    return env_filt.astype(np.float32)


def process_subject(subj: str):
    mat_path = KUL_DIR / f"{subj}.mat"
    m = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    trials = m["trials"]

    # Cache envelopes by wav filename & length
    env_cache = {}
    out_trials = []

    for idx in range(8):  # 8 full-length (~6 min) main trials per subject
        tr = trials[idx]
        eeg = np.asarray(tr.RawData.EegData, dtype=np.float64)  # [N, 64] at 128 Hz
        fs_eeg = int(tr.FileHeader.SampleRate)
        # Common Average Reference (CAR)
        eeg = eeg - eeg.mean(axis=1, keepdims=True)
        # Bandpass 1-31 Hz and downsample 128 -> 64 Hz
        eeg = bandpass(eeg, fs=fs_eeg, low=1.0, high=31.0, axis=0)
        if fs_eeg != TARGET_FS:
            eeg = sig.resample_poly(eeg, TARGET_FS, fs_eeg, axis=0)
        # Per-channel z-score
        eeg = (eeg - eeg.mean(axis=0, keepdims=True)) / (eeg.std(axis=0, keepdims=True) + 1e-8)
        eeg = eeg.astype(np.float32)
        T = eeg.shape[0]

        stims = list(tr.stimuli)
        # Use dry versions of stimuli for clean envelope extraction (per KUL README)
        dry_names = [s.replace("_hrtf.wav", "_dry.wav") for s in stims]
        # stimuli[0] is Left ear, stimuli[1] is Right ear
        # attended_ear == 'L' -> label 0 (stimuli[0]), 'R' -> label 1 (stimuli[1])
        ear = str(tr.attended_ear).strip().upper()
        label = 0 if ear == "L" else 1

        envs = []
        for dn in dry_names:
            key = (dn, T)
            if key not in env_cache:
                env_cache[key] = extract_speech_envelope(STIM_DIR / dn, T, TARGET_FS)
            envs.append(env_cache[key])

        out_trials.append({
            "trial_idx": idx,
            "eeg": eeg,           # [T, 64]
            "env1": envs[0],      # [T] left ear stimulus
            "env2": envs[1],      # [T] right ear stimulus
            "label": label,       # 0 -> env1, 1 -> env2
            "attended_ear": ear,
            "attended_track": int(tr.attended_track),
            "condition": str(tr.condition),
            "stim1": dry_names[0],
            "stim2": dry_names[1],
        })

    out_path = OUT_DIR / f"{subj}.npz"
    np.savez_compressed(
        str(out_path),
        n_trials=len(out_trials),
        **{f"t{i}_eeg": t["eeg"] for i, t in enumerate(out_trials)},
        **{f"t{i}_env1": t["env1"] for i, t in enumerate(out_trials)},
        **{f"t{i}_env2": t["env2"] for i, t in enumerate(out_trials)},
        **{f"t{i}_meta": json.dumps({k: v for k, v in t.items() if k not in ("eeg", "env1", "env2")}) for i, t in enumerate(out_trials)},
    )
    print(f"[KUL] Processed {subj}: {len(out_trials)} trials (~{sum(t['eeg'].shape[0] for t in out_trials)/TARGET_FS/60:.1f} min) -> {out_path}", flush=True)


def main():
    for subj in ["S1", "S2", "S3", "S4"]:
        if (KUL_DIR / f"{subj}.mat").exists():
            process_subject(subj)


if __name__ == "__main__":
    main()
