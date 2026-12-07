"""Prepare balanced Libri2Mix Clean/Noisy and REAL-T evaluation manifests for UniCue-TSE."""
import csv
import os
import random
from pathlib import Path

ROOT = Path("/home/wc/UniCue-TSE")
WORK = ROOT / "work" / "audio_out"
WORK.mkdir(parents=True, exist_ok=True)

SPEAKERS_TXT = Path("/home/wc/experiments/glimpse_restore/data/LibriSpeech360/LibriSpeech/SPEAKERS.TXT")
LIBRI2MIX_TEST = Path("/home/wc/experiments/glimpse_restore/data/librimix_out/Libri2Mix/wav16k/min/test")
REALT_DEV = Path("/home/wc/datasets/shared/ue/realt/REAL-T/REAL-T-dev")


def load_genders():
    genders = {}
    with open(SPEAKERS_TXT) as f:
        for line in f:
            if line.startswith(";") or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                genders[parts[0]] = parts[1]
    return genders


def build_libri2mix_subset(src_csv, out_csv, split_name, n_trials=100, seed=42):
    genders = load_genders()
    rows = []
    with open(src_csv) as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            pair, target_slot = tid.split("__")
            u1, u2 = pair.split("_")
            spk1, spk2 = u1.split("-")[0], u2.split("-")[0]
            g1, g2 = genders.get(spk1, "?"), genders.get(spk2, "?")
            same_gender = (g1 == g2 and g1 in ("M", "F"))
            tgt_path = str(LIBRI2MIX_TEST / target_slot / f"{pair}.wav")
            int_slot = "s2" if target_slot == "s1" else "s1"
            int_path = str(LIBRI2MIX_TEST / int_slot / f"{pair}.wav")
            if os.path.exists(r["mix"]) and os.path.exists(r["enroll"]) and os.path.exists(tgt_path):
                rows.append({
                    "trial_id": tid,
                    "split": split_name,
                    "mix": r["mix"],
                    "enroll": r["enroll"],
                    "target": tgt_path,
                    "interferer": int_path,
                    "spk1": spk1,
                    "spk2": spk2,
                    "target_slot": target_slot,
                    "same_gender": int(same_gender),
                    "genders": f"{g1}-{g2}",
                    "transcript": "",
                })
    rng = random.Random(seed)
    same = [r for r in rows if r["same_gender"] == 1]
    cross = [r for r in rows if r["same_gender"] == 0]
    rng.shuffle(same)
    rng.shuffle(cross)
    half = n_trials // 2
    selected = same[:half] + cross[: n_trials - half]
    rng.shuffle(selected)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        w.writeheader()
        w.writerows(selected)
    print(f"[{split_name}] wrote {len(selected)} trials (same_gender={sum(r['same_gender'] for r in selected)}) -> {out_csv}")


def build_realt_subset(out_csv, n_trials=24, seed=42):
    dev_dir = REALT_DEV / "DEV"
    selected = []
    rng = random.Random(seed)
    for meta_name in ["AMI_meta.csv", "DipCo_meta.csv", "CHiME6_meta.csv"]:
        meta_path = dev_dir / meta_name
        if not meta_path.exists():
            continue
        cands = []
        seen_mix = set()
        with open(meta_path) as f:
            for r in csv.DictReader(f):
                dur = float(r.get("mixture_duration", 99))
                enr_dur = float(r.get("enrolment_speakers_duration", 0))
                if not (6.0 <= dur <= 16.0 and 3.0 <= enr_dur <= 12.0):
                    continue
                m_utt = r["mixture_utterance"]
                e_utt = r["enrolment_speakers_utterance"]
                if m_utt in seen_mix:
                    continue
                m_path = REALT_DEV / "mixtures" / f"{m_utt}.wav"
                e_path = REALT_DEV / "enrolment_speakers" / f"{e_utt}.wav"
                if m_path.exists() and e_path.exists():
                    seen_mix.add(m_utt)
                    cands.append({
                        "trial_id": f"{r['source']}__{m_utt}__{r['speaker']}",
                        "split": "realt_dev",
                        "mix": str(m_path),
                        "enroll": str(e_path),
                        "target": "",
                        "interferer": "",
                        "spk1": r["speaker"],
                        "spk2": r["source"],
                        "target_slot": r["source"],
                        "same_gender": -1,
                        "genders": r.get("gender", "?"),
                        "transcript": r.get("ground_truth_transcript", ""),
                    })
        rng.shuffle(cands)
        selected.extend(cands[: n_trials // 3])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        w.writeheader()
        w.writerows(selected)
    print(f"[realt_dev] wrote {len(selected)} official paired trials -> {out_csv}")


if __name__ == "__main__":
    build_libri2mix_subset(
        "/home/wc/experiments/gentse_switch/data/lists/test_clean.csv",
        WORK / "libri2mix_clean_100.csv",
        "libri2mix_clean",
        n_trials=100,
    )
    build_libri2mix_subset(
        "/home/wc/experiments/gentse_switch/data/lists/test_noisy.csv",
        WORK / "libri2mix_noisy_100.csv",
        "libri2mix_noisy",
        n_trials=100,
    )
    build_realt_subset(WORK / "realt_dev_24.csv", n_trials=24)
