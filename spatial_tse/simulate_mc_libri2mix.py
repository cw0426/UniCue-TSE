"""Simulate 4-channel reverberant MC-Libri2Mix for L-SpEx training & evaluation.

Matches L-SpEx (Ge et al., ICASSP 2022) setup:
- 4-microphone uniform linear array (4 cm spacing)
- 181 DoA classes (0..180 deg azimuth in the array front half-plane)
- Stratified test evaluation: Overall, Small Angle (<45 deg), Same Gender
"""
import csv
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/home/wc/UniCue-TSE/work/pydeps")
import numpy as np
import pyroomacoustics as pra
import soundfile as sf

LIBRI2MIX = Path("/home/wc/experiments/glimpse_restore/data/librimix_out/Libri2Mix/wav16k/min")
SPEAKERS_TXT = Path("/home/wc/experiments/glimpse_restore/data/LibriSpeech360/LibriSpeech/SPEAKERS.TXT")
OUT_ROOT = Path("/home/wc/UniCue-TSE/work/mc_libri2mix")

SR = 16000
MIC_SPACING = 0.04  # 4 cm ULA
N_MICS = 4


def load_genders():
    g = {}
    with open(SPEAKERS_TXT) as f:
        for line in f:
            if line.startswith(";") or "|" not in line:
                continue
            p = [x.strip() for x in line.split("|")]
            if len(p) >= 2:
                g[p[0]] = p[1]
    return g


def index_speaker_utts(split_dir: Path):
    """Map speaker_id -> list of clean wav paths from s1 and s2."""
    spk_utts = {}
    pairs = []
    s1_dir = split_dir / "s1"
    s2_dir = split_dir / "s2"
    for p1 in sorted(s1_dir.glob("*.wav")):
        stem = p1.stem
        p2 = s2_dir / f"{stem}.wav"
        if not p2.exists():
            continue
        u1, u2 = stem.split("_")
        spk1, spk2 = u1.split("-")[0], u2.split("-")[0]
        spk_utts.setdefault(spk1, []).append((u1, str(p1)))
        spk_utts.setdefault(spk2, []).append((u2, str(p2)))
        pairs.append((stem, spk1, spk2, str(p1), str(p2)))
    return pairs, spk_utts


def simulate_one(task):
    idx, split, stem, tgt_path, int_path, enr_path, spk_t, spk_i, same_g, theta_t, theta_i, seed, max_sec = task
    rng = np.random.default_rng(seed)

    s_t, sr1 = sf.read(tgt_path, dtype="float32")
    s_i, sr2 = sf.read(int_path, dtype="float32")
    if s_t.ndim > 1: s_t = s_t[:, 0]
    if s_i.ndim > 1: s_i = s_i[:, 0]

    L = min(len(s_t), len(s_i))
    if max_sec > 0:
        max_len = int(max_sec * SR)
        if L > max_len:
            start = int(rng.integers(0, L - max_len)) if split == "train" else 0
            s_t = s_t[start : start + max_len]
            s_i = s_i[start : start + max_len]
            L = max_len
        else:
            s_t = s_t[:L]
            s_i = s_i[:L]
    else:
        s_t = s_t[:L]
        s_i = s_i[:L]

    # Normalize relative SIR in [-3, +3] dB
    sir_db = float(rng.uniform(-3.0, 3.0))
    rms_t = float(np.sqrt(np.mean(s_t ** 2) + 1e-8))
    rms_i = float(np.sqrt(np.mean(s_i ** 2) + 1e-8))
    s_t = s_t / rms_t * 0.1
    s_i = s_i / rms_i * 0.1 * (10.0 ** (-sir_db / 20.0))

    # Random shoebox room
    room_x = float(rng.uniform(5.5, 8.0))
    room_y = float(rng.uniform(5.0, 7.5))
    room_z = float(rng.uniform(2.8, 3.5))
    rt60 = float(rng.uniform(0.16, 0.42))
    e_abs, max_order = pra.inverse_sabine(rt60, [room_x, room_y, room_z])
    max_order = min(max_order, 6)

    cx = room_x / 2.0 + float(rng.uniform(-0.3, 0.3))
    cy = float(rng.uniform(1.0, 1.5))
    cz = 1.4

    # 4-mic linear array along x-axis
    offsets = (np.arange(N_MICS) - (N_MICS - 1) / 2.0) * MIC_SPACING
    mic_locs = np.vstack([cx + offsets, np.full(N_MICS, cy), np.full(N_MICS, cz)])

    def polar_to_pos(theta_deg, r):
        rad = math.radians(theta_deg)
        x = np.clip(cx + r * math.cos(rad), 0.5, room_x - 0.5)
        y = np.clip(cy + r * math.sin(rad), 0.5, room_y - 0.5)
        return [float(x), float(y), 1.5]

    r_t = float(rng.uniform(1.2, 2.2))
    r_i = float(rng.uniform(1.2, 2.2))
    pos_t = polar_to_pos(theta_t, r_t)
    pos_i = polar_to_pos(theta_i, r_i)

    # Recompute exact azimuths after clipping
    theta_t_exact = int(round(math.degrees(math.atan2(pos_t[1] - cy, pos_t[0] - cx))))
    theta_i_exact = int(round(math.degrees(math.atan2(pos_i[1] - cy, pos_i[0] - cx))))
    theta_t_exact = int(np.clip(theta_t_exact, 0, 180))
    theta_i_exact = int(np.clip(theta_i_exact, 0, 180))

    # Simulate target and interferer separately to get exact reverberant target image
    room_t = pra.ShoeBox([room_x, room_y, room_z], fs=SR, materials=pra.Material(e_abs), max_order=max_order)
    room_t.add_microphone_array(mic_locs)
    room_t.add_source(pos_t, signal=s_t)
    room_t.simulate()
    y_t = room_t.mic_array.signals[:, :L].astype(np.float32)

    room_i = pra.ShoeBox([room_x, room_y, room_z], fs=SR, materials=pra.Material(e_abs), max_order=max_order)
    room_i.add_microphone_array(mic_locs)
    room_i.add_source(pos_i, signal=s_i)
    room_i.simulate()
    y_i = room_i.mic_array.signals[:, :L].astype(np.float32)

    # Mild sensor/ambient noise (25-35 dB SNR) for realistic MVDR conditioning
    snr_db = float(rng.uniform(25.0, 35.0))
    mix = y_t + y_i
    sig_pow = float(np.mean(mix ** 2) + 1e-10)
    noise_std = math.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
    noise = rng.normal(0.0, noise_std, size=mix.shape).astype(np.float32)
    mix = mix + noise

    # Peak normalize mix and target together
    peak = max(float(np.max(np.abs(mix))), 1e-6)
    scale = 0.85 / peak
    mix = mix * scale
    tgt_ref = y_t[0] * scale
    int_ref = y_i[0] * scale

    uid = f"{split}_{idx:05d}_{stem}"
    split_out = OUT_ROOT / split
    mix_path = split_out / "mix" / f"{uid}.wav"
    tgt_out = split_out / "tgt" / f"{uid}.wav"
    int_out = split_out / "int" / f"{uid}.wav"
    sf.write(str(mix_path), mix.T, SR, subtype="PCM_16")
    sf.write(str(tgt_out), tgt_ref, SR, subtype="PCM_16")
    if split == "test":
        sf.write(str(int_out), int_ref, SR, subtype="PCM_16")

    return {
        "uid": uid,
        "split": split,
        "mix": str(mix_path),
        "target": str(tgt_out),
        "interferer": str(int_out) if split == "test" else "",
        "enroll": enr_path,
        "spk_target": spk_t,
        "spk_interferer": spk_i,
        "same_gender": int(same_g),
        "theta_target": theta_t_exact,
        "theta_interferer": theta_i_exact,
        "angle_diff": abs(theta_t_exact - theta_i_exact),
        "rt60": round(rt60, 3),
        "sir_db": round(sir_db, 2),
        "room_x": round(room_x, 2),
        "room_y": round(room_y, 2),
        "pos_target": json.dumps([round(v, 2) for v in pos_t[:2]]),
        "pos_interferer": json.dumps([round(v, 2) for v in pos_i[:2]]),
        "array_center": json.dumps([round(cx, 2), round(cy, 2)]),
    }


def build_split(split_name, libri_split, n_samples, max_sec, seed, stratify_test=False):
    genders = load_genders()
    pairs, spk_utts = index_speaker_utts(LIBRI2MIX / libri_split)
    rng = random.Random(seed)
    rng.shuffle(pairs)

    out_dir = OUT_ROOT / split_name
    (out_dir / "mix").mkdir(parents=True, exist_ok=True)
    (out_dir / "tgt").mkdir(parents=True, exist_ok=True)
    if split_name == "test":
        (out_dir / "int").mkdir(parents=True, exist_ok=True)

    tasks = []
    same_cnt = 0
    cross_cnt = 0
    for stem, spk1, spk2, p1, p2 in pairs:
        if len(tasks) >= n_samples:
            break
        u1, u2 = stem.split("_")
        # Pick enrollment for spk1 (different utterance!)
        cands = [p for (u, p) in spk_utts.get(spk1, []) if u != u1]
        if not cands:
            continue
        enr_path = rng.choice(cands)
        g1, g2 = genders.get(spk1, "?"), genders.get(spk2, "?")
        same_g = (g1 == g2 and g1 in ("M", "F"))
        if stratify_test:
            half = n_samples // 2
            if same_g and same_cnt >= half:
                continue
            if (not same_g) and cross_cnt >= (n_samples - half):
                continue
        if same_g:
            same_cnt += 1
        else:
            cross_cnt += 1

        idx = len(tasks)
        if stratify_test and (idx % 2 == 0):
            # Force small angle (<45 deg, 15..42 deg)
            diff = rng.randint(15, 42)
            t1 = rng.randint(15, 165 - diff)
            t2 = t1 + diff
            if rng.random() < 0.5:
                t1, t2 = t2, t1
        elif stratify_test:
            # Force large angle (45..130 deg)
            diff = rng.randint(48, 120)
            t1 = rng.randint(10, 170 - diff)
            t2 = t1 + diff
            if rng.random() < 0.5:
                t1, t2 = t2, t1
        else:
            while True:
                t1 = rng.randint(10, 170)
                t2 = rng.randint(10, 170)
                if abs(t1 - t2) >= 15:
                    break

        tasks.append((idx, split_name, stem, p1, p2, enr_path, spk1, spk2, same_g, t1, t2, seed * 10000 + idx, max_sec))

    print(f"[{split_name}] Simulating {len(tasks)} 4-mic mixtures with 12 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(simulate_one, tasks, chunksize=16))

    meta_csv = OUT_ROOT / f"{split_name}.csv"
    with open(meta_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_small = sum(1 for r in rows if r["angle_diff"] < 45)
    n_sg = sum(1 for r in rows if r["same_gender"] == 1)
    print(f"[{split_name}] Done! {len(rows)} samples (angle<45: {n_small}, same_gender: {n_sg}) -> {meta_csv}", flush=True)


if __name__ == "__main__":
    build_split("train", "train-100", n_samples=2400, max_sec=4.0, seed=101, stratify_test=False)
    build_split("val", "dev", n_samples=200, max_sec=4.0, seed=202, stratify_test=False)
    build_split("test", "test", n_samples=300, max_sec=6.0, seed=303, stratify_test=True)
