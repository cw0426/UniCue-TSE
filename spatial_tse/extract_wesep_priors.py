"""Precompute frozen pretrained WeSep BSRNN monaural speaker-conditioned prior on ch0 of MC-Libri2Mix.
This combines pretrained audio-cue TSE weights with our trainable 4-mic L-SpEx spatial localizer & MVDR!
"""
import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/home/wc/datasets/shared/ue/realt/challenge/wesep_real_tse")
import wesep

MC_DIR = Path("/home/wc/UniCue-TSE/work/mc_libri2mix")
WESEP_CKPT = "/home/wc/datasets/shared/ue/realt/challenge/pretrained/spk_emb_100"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    model = wesep.load_model_local(WESEP_CKPT)
    model.set_device(args.device)
    model.set_output_norm(False)

    out_dir = MC_DIR / args.split / "wesep_prior"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(MC_DIR / f"{args.split}.csv") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    for i, r in enumerate(rows):
        out_p = out_dir / f"{r['uid']}.wav"
        if out_p.exists():
            continue
        mix, _ = sf.read(r["mix"], dtype="float32")
        ch0 = mix[:, 0] if mix.ndim > 1 else mix
        enr, _ = sf.read(r["enroll"], dtype="float32")
        if enr.ndim > 1: enr = enr[:, 0]
        if len(enr) > 8 * 16000: enr = enr[: 8 * 16000]
        with torch.no_grad():
            y = model.extract_speech_from_pcm(
                torch.from_numpy(ch0)[None], 16000,
                torch.from_numpy(enr)[None], 16000,
            )[0].cpu().numpy()
        y = y[: len(ch0)] if len(y) >= len(ch0) else np.pad(y, (0, len(ch0) - len(y)))
        pk = max(float(np.max(np.abs(y))), 1e-6)
        if pk > 0.95:
            y = y * (0.9 / pk)
        sf.write(str(out_p), y.astype(np.float32), 16000, subtype="PCM_16")
        if (i + 1) % 300 == 0 or (i + 1) == len(rows):
            print(f"[WeSep-Prior {args.split}] {i+1}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
