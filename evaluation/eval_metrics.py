"""Unified TSE Evaluation Suite (Survey Sec. VI compliant).

Computes:
  - Signal Reconstruction: SI-SDR, SI-SDRi
  - Perceptual Quality & Intelligibility: PESQ (wb), ESTOI, DNSMOS (SIG, BAK, OVRL)
  - Target-Speaker Correctness: WeSpeaker Cosine Similarity & Target Confusion Rate
  - Downstream ASR Intelligibility: dWER / WER (Whisper-base)
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, "/home/wc/datasets/shared/ue/realt/challenge/wesep_real_tse")
from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn

DNS_DIR = "/home/wc/experiments/gentse_switch/ckpt/reuse/DNSMOS"


def load_16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 16000:
        import scipy.signal as sig
        x = sig.resample_poly(x, 16000, sr).astype(np.float32)
    return x


def sisdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    n = min(len(est), len(ref))
    est = est[:n] - est[:n].mean()
    ref = ref[:n] - ref[:n].mean()
    dot = float(np.dot(est, ref))
    proj = dot * ref / (float(np.dot(ref, ref)) + eps)
    noise = est - proj
    return 10.0 * math.log10((float(np.dot(proj, proj)) + eps) / (float(np.dot(noise, noise)) + eps))


def norm_text(s: str) -> list:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    return [w for w in s.split() if w]


def word_error_rate(ref_words: list, hyp_words: list) -> float:
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m] / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred_dir", required=True, help="Directory of <trial_id>.wav, or 'MIXTURE' for raw mix")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--id_col", default="trial_id")
    ap.add_argument("--run_asr", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from wesep.utils.dnsmos import DNSMOS_local
    dns = DNSMOS_local(f"{DNS_DIR}/sig_bak_ovr.onnx", f"{DNS_DIR}/model_v8.onnx")

    import wespeakerruntime as wespeaker
    spk_model = wespeaker.Speaker(lang="en")

    whisper_model = None
    if args.run_asr:
        import whisper
        whisper_model = whisper.load_model("base.en", device=args.device)

    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))

    enr_cache = {}
    int_cache = {}
    ref_asr_cache = {}

    def get_spk_emb(wav_path: str):
        if wav_path not in enr_cache:
            e = np.asarray(spk_model.extract_embedding(wav_path), dtype=np.float32).reshape(-1)
            enr_cache[wav_path] = e / (np.linalg.norm(e) + 1e-8)
        return enr_cache[wav_path]

    def get_asr(wav_path: str):
        if wav_path not in ref_asr_cache:
            res = whisper_model.transcribe(wav_path, language="en", fp16=True)
            ref_asr_cache[wav_path] = norm_text(res.get("text", ""))
        return ref_asr_cache[wav_path]

    records = []
    for i, r in enumerate(rows):
        tid = r[args.id_col]
        mix_path = r["mix"]
        enr_path = r["enroll"]
        tgt_path = r.get("target", "")
        int_path = r.get("interferer", "")

        est_path = mix_path if args.pred_dir == "MIXTURE" else str(Path(args.pred_dir) / f"{tid}.wav")
        if not os.path.exists(est_path):
            continue

        est = load_16k(est_path)
        mix = load_16k(mix_path)
        rec = {"id": tid}

        # Reference-based metrics
        if tgt_path and os.path.exists(tgt_path):
            tgt = load_16k(tgt_path)
            n = min(len(est), len(tgt), len(mix))
            est_n, tgt_n, mix_n = est[:n], tgt[:n], mix[:n]
            rec["si_sdr"] = round(sisdr(est_n, tgt_n), 3)
            rec["si_sdri"] = round(rec["si_sdr"] - sisdr(mix_n, tgt_n), 3)
            try:
                rec["pesq"] = round(float(pesq_fn(16000, tgt_n, est_n, "wb")), 3)
            except Exception:
                rec["pesq"] = None
            try:
                rec["estoi"] = round(float(stoi_fn(tgt_n, est_n, 16000, extended=True)), 4)
            except Exception:
                rec["estoi"] = None

        # DNSMOS
        peak = max(float(np.max(np.abs(est))), 1e-8)
        if peak > 1e-4 and len(est) >= 16000:
            try:
                d = dns(est * (0.9 / peak), 16000, False)
                rec["dnsmos_sig"] = round(float(d["SIG"]), 3)
                rec["dnsmos_bak"] = round(float(d["BAK"]), 3)
                rec["dnsmos_ovrl"] = round(float(d["OVRL"]), 3)
            except Exception:
                pass

        # Speaker similarity & confusion
        try:
            e_est = np.asarray(spk_model.extract_embedding(est_path), dtype=np.float32).reshape(-1)
            e_est = e_est / (np.linalg.norm(e_est) + 1e-8)
            e_enr = get_spk_emb(enr_path)
            sim_t = float(np.dot(e_est, e_enr))
            rec["spk_sim"] = round(sim_t, 4)
            if int_path and os.path.exists(int_path):
                e_int = get_spk_emb(int_path)
                sim_i = float(np.dot(e_est, e_int))
                rec["int_sim"] = round(sim_i, 4)
                rec["confused"] = int(sim_i > sim_t)
        except Exception:
            pass

        # ASR dWER / WER
        if whisper_model is not None:
            try:
                hyp = norm_text(whisper_model.transcribe(est_path, language="en", fp16=True).get("text", ""))
                if r.get("transcript"):
                    ref_w = norm_text(r["transcript"])
                elif tgt_path and os.path.exists(tgt_path):
                    ref_w = get_asr(tgt_path)
                else:
                    ref_w = None
                if ref_w is not None:
                    rec["dwer"] = round(word_error_rate(ref_w, hyp), 4)
            except Exception:
                pass

        records.append(rec)

    def mean_key(k):
        vals = [r[k] for r in records if k in r and r[k] is not None and not math.isnan(r[k])]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "n": len(records),
        "si_sdr": mean_key("si_sdr"),
        "si_sdri": mean_key("si_sdri"),
        "pesq": mean_key("pesq"),
        "estoi": mean_key("estoi"),
        "dnsmos_sig": mean_key("dnsmos_sig"),
        "dnsmos_bak": mean_key("dnsmos_bak"),
        "dnsmos_ovrl": mean_key("dnsmos_ovrl"),
        "spk_sim": mean_key("spk_sim"),
        "confusion_rate": mean_key("confused"),
        "dwer": mean_key("dwer"),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(f"[EVAL] {args.pred_dir} -> {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
