"""Cross-Modal Cascade ①: Spatial (L-SpEx) -> Discriminative/Generative (USEF-TSE / USEF-Laura-TSE).

Takes L-SpEx 4-mic spatial extraction outputs on MC-Libri2Mix test trials and refines them
with pretrained USEF-Laura-TSE (front-end & generative back-end) to demonstrate
spatial interference suppression + generative perceptual restoration.
"""
import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/home/wc/experiments/gentse_switch/third_party/USEF-Laura-TSE")
from usef_laura_tse import USEFLauraTSE

R = "/home/wc/experiments/gentse_switch/third_party/USEF-Laura-TSE"
U = "/home/wc/experiments/gentse_switch/ckpt/pretrained/usef_laura"
C = "/home/wc/experiments/gen_tse_evidence/models/hf/funcodec_encodec_16k"


def load_16k(p: str) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    return x


def fit_len(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_csv", default="/home/wc/UniCue-TSE/work/mc_libri2mix/test.csv")
    ap.add_argument("--lspex_wav_dir", default="/home/wc/UniCue-TSE/work/spatial_ckpt/lspex/test_wavs")
    ap.add_argument("--out_dir", default="/home/wc/UniCue-TSE/work/spatial_ckpt/cascade_usef_laura")
    ap.add_argument("--max_trials", type=int, default=60)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    model = USEFLauraTSE.from_pretrained(
        config_path=f"{R}/configs/model.yaml",
        model_path=f"{U}/usef_laura_tse.pth",
        front_config_path=f"{R}/configs/front_end.yaml",
        front_path=f"{U}/usef_front_end.pth",
        codec_config_path=f"{C}/config.yaml",
        codec_path=f"{C}/model.pth",
        device=args.device,
    )

    with open(args.test_csv) as f:
        rows = list(csv.DictReader(f))[: args.max_trials]

    out_root = Path(args.out_dir)
    (out_root / "lspex_usef_front").mkdir(parents=True, exist_ok=True)
    (out_root / "lspex_usef_laura").mkdir(parents=True, exist_ok=True)
    # Also run direct ch0 (no spatial L-SpEx) -> USEF-Laura for fair ablation!
    (out_root / "ch0_usef_front").mkdir(parents=True, exist_ok=True)
    (out_root / "ch0_usef_laura").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for i, r in enumerate(rows):
        uid = r["uid"]
        enr = load_16k(r["enroll"])[: 10 * 16000]
        lspex_wav = load_16k(str(Path(args.lspex_wav_dir) / f"{uid}.wav"))
        ch0_wav = load_16k(r["mix"])

        for prefix, inp in [("lspex", lspex_wav), ("ch0", ch0_wav)]:
            try:
                res = model.extract(torch.from_numpy(inp), torch.from_numpy(enr), mode="ar", ratio=1.0, output="both")
            except (IndexError, RuntimeError):
                res = model.extract(torch.from_numpy(inp), torch.from_numpy(enr), mode="nar", ratio=1.0, output="both")
            wf = fit_len(res["front"].detach().cpu().numpy(), len(inp))
            wg = fit_len(res["output"].detach().cpu().numpy(), len(inp))
            pkf = max(float(np.max(np.abs(wf))), 1e-6); sf.write(str(out_root / f"{prefix}_usef_front" / f"{uid}.wav"), (wf * (0.9/pkf) if pkf > 0.9 else wf).astype(np.float32), 16000)
            pkg = max(float(np.max(np.abs(wg))), 1e-6); sf.write(str(out_root / f"{prefix}_usef_laura" / f"{uid}.wav"), (wg * (0.9/pkg) if pkg > 0.9 else wg).astype(np.float32), 16000)

        if (i + 1) % 15 == 0 or (i + 1) == len(rows):
            print(f"[Spatial->Gen Cascade] {i+1}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
