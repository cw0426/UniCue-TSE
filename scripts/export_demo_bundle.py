"""Export real experimental metrics, curated audio samples (MP3), DoA heatmaps,
and EEG/HMM trajectories into docs/assets/ for the static GitHub Pages demo.
"""
import csv
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/wc/UniCue-TSE")
WORK = ROOT / "work"
DOCS_AUDIO = ROOT / "docs" / "assets" / "audio"
DOCS_DATA = ROOT / "docs" / "assets" / "data"
DOCS_AUDIO.mkdir(parents=True, exist_ok=True)
DOCS_DATA.mkdir(parents=True, exist_ok=True)


def wav_to_mp3(src_wav: Path, dst_mp3: Path, max_sec: float = 12.0):
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
        "-i", str(src_wav),
        "-ac", "1", "-ar", "16000", "-t", str(max_sec),
        "-b:a", "96k", str(dst_mp3),
    ]
    subprocess.run(cmd, check=True)
    return str(dst_mp3.relative_to(ROOT / "docs"))


def export_audio_track():
    ev_dir = WORK / "eval_results" / "audio"
    audio_out = WORK / "audio_out"
    splits = [
        ("libri2mix_clean_100", "Libri2Mix Clean"),
        ("libri2mix_noisy_100", "Libri2Mix Noisy"),
        ("realt_dev_24", "REAL-T Meeting"),
    ]
    systems = ["MIXTURE", "wesep_bsrnn", "usef_tse", "lauratse", "usef_laura_tse"]

    tables = {}
    records_by_split = {}
    for sp, label in splits:
        tables[sp] = {"label": label, "systems": {}}
        records_by_split[sp] = {}
        for sys_name in systems:
            p = ev_dir / f"{sp}_{sys_name}.json"
            if p.exists():
                d = json.loads(p.read_text())
                tables[sp]["systems"][sys_name] = d["summary"]
                records_by_split[sp][sys_name] = {r["id"]: r for r in d["records"]}

    # Select 6 curated audio demos (2 clean, 2 noisy, 2 REAL-T)
    demos = []
    for sp, label in splits:
        with open(audio_out / f"{sp}.csv") as f:
            rows = list(csv.DictReader(f))
        recs_ul = records_by_split[sp].get("usef_laura_tse", {})
        recs_u = records_by_split[sp].get("usef_tse", {})
        recs_l = records_by_split[sp].get("lauratse", {})
        recs_w = records_by_split[sp].get("wesep_bsrnn", {})
        recs_m = records_by_split[sp].get("MIXTURE", {})

        def score_row(r):
            tid = r["trial_id"]
            if tid not in recs_ul or tid not in recs_l or tid not in recs_w:
                return -999.0
            ul = recs_ul[tid]
            u = recs_u[tid]
            # Prefer high speaker similarity & high DNSMOS & clear improvement over mixture
            s = (ul.get("dnsmos_ovrl") or 2.5) + 2.0 * (ul.get("spk_sim") or 0.0)
            if ul.get("si_sdri") is not None:
                s += 0.1 * (u.get("si_sdri") or 0.0)
            if ul.get("confused") == 1 or u.get("confused") == 1:
                s -= 5.0
            return s

        if sp.startswith("libri2mix"):
            cross = sorted([r for r in rows if int(r["same_gender"]) == 0], key=score_row, reverse=True)
            same = sorted([r for r in rows if int(r["same_gender"]) == 1], key=score_row, reverse=True)
            chosen = [(cross[0], "Cross-Gender"), (same[0], "Same-Gender")]
        else:
            # Pick 1 AMI + 1 DipCo
            ami = sorted([r for r in rows if r["trial_id"].startswith("AMI")], key=score_row, reverse=True)
            dip = sorted([r for r in rows if r["trial_id"].startswith("DipCo")], key=score_row, reverse=True)
            chosen = []
            if ami: chosen.append((ami[0], "AMI Real Meeting"))
            if dip: chosen.append((dip[0], "DipCo Dinner Party"))

        for idx, (r, tag) in enumerate(chosen):
            tid = r["trial_id"]
            sub_dir = DOCS_AUDIO / "audio_tse" / f"{sp}_{idx}"
            files = {
                "mix": wav_to_mp3(Path(r["mix"]), sub_dir / "mix.mp3"),
                "enroll": wav_to_mp3(Path(r["enroll"]), sub_dir / "enroll.mp3", max_sec=8.0),
            }
            if r.get("target") and Path(r["target"]).exists():
                files["target"] = wav_to_mp3(Path(r["target"]), sub_dir / "target.mp3")
            for sname in ["wesep_bsrnn", "usef_tse", "lauratse", "usef_laura_tse"]:
                wpath = audio_out / "preds" / sp / sname / f"{tid}.wav"
                if wpath.exists():
                    files[sname] = wav_to_mp3(wpath, sub_dir / f"{sname}.mp3")

            per_sys_metrics = {
                s: records_by_split[sp].get(s, {}).get(tid, {})
                for s in systems
            }
            demos.append({
                "id": f"{sp}_{idx}",
                "trial_id": tid,
                "split": sp,
                "split_label": label,
                "tag": tag,
                "genders": r.get("genders", ""),
                "transcript": r.get("transcript", ""),
                "files": files,
                "metrics": per_sys_metrics,
            })

    return {"tables": tables, "demos": demos}


def export_spatial_track():
    sp_dir = WORK / "spatial_ckpt"
    mc_dir = WORK / "mc_libri2mix"
    ev_dir = WORK / "eval_results" / "spatial"

    lspex_meta = json.loads((sp_dir / "lspex" / "metrics.json").read_text())
    mvdr_meta = json.loads((sp_dir / "mask_mvdr" / "metrics.json").read_text())
    lspex_recs = {r["uid"]: r for r in json.loads((sp_dir / "lspex" / "test_records.json").read_text())}
    mvdr_recs = {r["uid"]: r for r in json.loads((sp_dir / "mask_mvdr" / "test_records.json").read_text())}

    # Cascade evaluation summary if available
    cascade_summary = {}
    for name in ["MIXTURE", "mask_mvdr", "lspex", "ch0_usef_front", "ch0_usef_laura", "lspex_usef_front", "lspex_usef_laura"]:
        p = ev_dir / f"mc60_{name}.json"
        if p.exists():
            cascade_summary[name] = json.loads(p.read_text())["summary"]

    # Pick 4 representative spatial cases from the first 60 test trials (which also have cascade outputs!)
    with open(mc_dir / "test.csv") as f:
        test_rows = list(csv.DictReader(f))[:60]

    def pick_best(cond_fn):
        cands = []
        for r in test_rows:
            uid = r["uid"]
            if uid not in lspex_recs or uid not in mvdr_recs:
                continue
            if not cond_fn(r):
                continue
            lr, mr = lspex_recs[uid], mvdr_recs[uid]
            # Prefer accurate DoA + clear SI-SDR gain of L-SpEx over Mask-MVDR
            score = (lr["si_sdr"] - mr["si_sdr"]) + 0.3 * lr["si_sdr"] - 0.1 * lr.get("doa_err", 10)
            cands.append((score, r, lr, mr))
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0] if cands else None

    buckets = [
        ("Large Angle (>=45 deg) · Cross-Gender", lambda r: int(r["angle_diff"]) >= 45 and int(r["same_gender"]) == 0),
        ("Small Angle (<45 deg) · Cross-Gender", lambda r: int(r["angle_diff"]) < 45 and int(r["same_gender"]) == 0),
        ("Large Angle (>=45 deg) · Same-Gender", lambda r: int(r["angle_diff"]) >= 45 and int(r["same_gender"]) == 1),
        ("Small Angle (<45 deg) · Same-Gender", lambda r: int(r["angle_diff"]) < 45 and int(r["same_gender"]) == 1),
    ]

    demos = []
    for idx, (label, fn) in enumerate(buckets):
        picked = pick_best(fn)
        if not picked:
            continue
        _, r, lr, mr = picked
        uid = r["uid"]
        sub_dir = DOCS_AUDIO / "spatial_tse" / f"case_{idx}"
        files = {
            "mix": wav_to_mp3(Path(r["mix"]), sub_dir / "mix_ch0.mp3"),
            "enroll": wav_to_mp3(Path(r["enroll"]), sub_dir / "enroll.mp3", max_sec=8.0),
            "target": wav_to_mp3(Path(r["target"]), sub_dir / "target.mp3"),
            "mask_mvdr": wav_to_mp3(sp_dir / "mask_mvdr" / "test_wavs" / f"{uid}.wav", sub_dir / "mask_mvdr.mp3"),
            "lspex": wav_to_mp3(sp_dir / "lspex" / "test_wavs" / f"{uid}.wav", sub_dir / "lspex.mp3"),
        }
        casc_p = sp_dir / "cascade_usef_laura" / "lspex_usef_laura" / f"{uid}.wav"
        if casc_p.exists():
            files["lspex_usef_laura"] = wav_to_mp3(casc_p, sub_dir / "lspex_usef_laura.mp3")
        casc_f = sp_dir / "cascade_usef_laura" / "lspex_usef_front" / f"{uid}.wav"
        if casc_f.exists():
            files["lspex_usef_front"] = wav_to_mp3(casc_f, sub_dir / "lspex_usef_front.mp3")

        doa_probs_path = sp_dir / "lspex" / "test_wavs" / f"{uid}_doa_probs.npy"
        doa_probs = [round(float(v), 5) for v in np.load(str(doa_probs_path))] if doa_probs_path.exists() else []

        demos.append({
            "id": f"spatial_{idx}",
            "uid": uid,
            "label": label,
            "theta_target": int(r["theta_target"]),
            "theta_interferer": int(r["theta_interferer"]),
            "theta_pred": int(lr.get("theta_pred", r["theta_target"])),
            "doa_err": int(lr.get("doa_err", 0)),
            "angle_diff": int(r["angle_diff"]),
            "same_gender": int(r["same_gender"]),
            "rt60": float(r["rt60"]),
            "room_x": float(r["room_x"]),
            "room_y": float(r["room_y"]),
            "array_center": json.loads(r["array_center"]),
            "pos_target": json.loads(r["pos_target"]),
            "pos_interferer": json.loads(r["pos_interferer"]),
            "in_sisdr": mr["in_sisdr"],
            "mask_mvdr_sisdr": mr["si_sdr"],
            "lspex_sisdr": lr["si_sdr"],
            "doa_probs": doa_probs,
            "files": files,
        })

    return {
        "mask_mvdr": mvdr_meta["test_summary"],
        "lspex": lspex_meta["test_summary"],
        "lspex_history": lspex_meta["history"],
        "mvdr_history": mvdr_meta["history"],
        "cascade_60": cascade_summary,
        "demos": demos,
    }


def export_neural_track():
    nd = WORK / "neural_ckpt"
    aad_metrics = json.loads((nd / "kul_aad_metrics.json").read_text())
    casc_dir = nd / "neural_cascade_demo"
    casc_sum = json.loads((casc_dir / "neural_cascade_summary.json").read_text())

    files = {}
    for seg in ["segA_speaker1", "segB_speaker2"]:
        sub = DOCS_AUDIO / "neural_aad" / seg
        files[seg] = {
            "mix": wav_to_mp3(casc_dir / f"{seg}_mix.wav", sub / "mix.mp3"),
            "gt_attended": wav_to_mp3(casc_dir / f"{seg}_gt_attended.wav", sub / "gt_attended.mp3"),
            "unattended": wav_to_mp3(casc_dir / f"{seg}_unattended.wav", sub / "unattended.mp3"),
            "usef_front": wav_to_mp3(casc_dir / f"{seg}_usef_front.wav", sub / "usef_front.mp3"),
            "usef_laura": wav_to_mp3(casc_dir / f"{seg}_usef_laura.wav", sub / "usef_laura.mp3"),
        }

    return {
        "metrics": aad_metrics,
        "switch_demo": casc_sum["switch_demo"],
        "eeg_viz": casc_sum["eeg_viz"],
        "cascade_audio": casc_sum["cascade_audio"],
        "files": files,
    }


def main():
    bundle = {
        "audio": export_audio_track(),
        "spatial": export_spatial_track(),
        "neural": export_neural_track(),
    }
    out_json = DOCS_DATA / "demo_bundle.json"
    out_json.write_text(json.dumps(bundle, indent=2))
    print(f"[EXPORT] Wrote {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
