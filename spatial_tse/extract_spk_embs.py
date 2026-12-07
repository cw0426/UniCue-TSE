"""Precompute frozen WeSpeaker embeddings for all enrollment utterances in MC-Libri2Mix."""
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import wespeakerruntime as wespeaker

OUT_ROOT = Path("/home/wc/UniCue-TSE/work/mc_libri2mix")


def main():
    speaker = wespeaker.Speaker(lang="en")
    enr_paths = set()
    for sp in ["train", "val", "test"]:
        csv_path = OUT_ROOT / f"{sp}.csv"
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                enr_paths.add(r["enroll"])

    enr_paths = sorted(enr_paths)
    print(f"[WeSpeaker] Extracting frozen embeddings for {len(enr_paths)} unique enrollments...", flush=True)
    embs = {}
    for i, p in enumerate(enr_paths):
        emb = speaker.extract_embedding(p)
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        embs[p] = emb
        if (i + 1) % 500 == 0 or (i + 1) == len(enr_paths):
            print(f"  {i+1}/{len(enr_paths)} done (dim={emb.shape[0]})", flush=True)

    out_pt = OUT_ROOT / "enroll_embs.pt"
    torch.save(embs, str(out_pt))
    print(f"[WeSpeaker] Saved -> {out_pt}")


if __name__ == "__main__":
    main()
