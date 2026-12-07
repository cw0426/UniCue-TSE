"""Unified Audio-Cue TSE Inference Runner.

Supports four representative audio-conditioned TSE systems:
  - wesep_bsrnn : Embedding-based Discriminative TSE (WeSep BSRNN + ECAPA-TDNN)
  - lauratse    : Autoregressive Codec LM Generative TSE (LauraTSE + FunCodec)
  - usef_laura  : Embedding-free Discriminative (USEF-TSE front-end) + Generative Synergy (USEF-Laura-TSE)
"""
import argparse
import csv
import logging
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


PATHS = {
    "wesep_repo": "/home/wc/datasets/shared/ue/realt/challenge/wesep_real_tse",
    "wesep_ckpt": "/home/wc/datasets/shared/ue/realt/challenge/pretrained/spk_emb_100",
    "lauratse_repo": "/home/wc/experiments/gen_tse_evidence/models/repos/lauraTSE_code",
    "lauratse_ckpt": "/home/wc/experiments/gen_tse_evidence/models/hf/LauraTSE",
    "funcodec_ckpt": "/home/wc/experiments/gen_tse_evidence/models/hf/funcodec_encodec_16k",
    "usef_laura_repo": "/home/wc/experiments/gentse_switch/third_party/USEF-Laura-TSE",
    "usef_laura_ckpt": "/home/wc/experiments/gentse_switch/ckpt/pretrained/usef_laura",
}


def load_wav16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 16000:
        import scipy.signal as sig
        x = sig.resample_poly(x, 16000, sr).astype(np.float32)
    return x


def fit_len(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) > n:
        return y[:n]
    if len(y) < n:
        return np.pad(y, (0, n - len(y)))
    return y


class WeSepRunner:
    def __init__(self, device: str):
        sys.path.insert(0, PATHS["wesep_repo"])
        import wesep
        self.model = wesep.load_model_local(PATHS["wesep_ckpt"])
        self.model.set_device(device)
        self.model.set_output_norm(False)

    @torch.no_grad()
    def infer(self, mix: np.ndarray, enroll: np.ndarray):
        y = self.model.extract_speech_from_pcm(
            torch.from_numpy(mix)[None], 16000,
            torch.from_numpy(enroll)[None], 16000,
        )
        return {"wesep_bsrnn": fit_len(y[0].cpu().numpy(), len(mix))}


class LauraTSERunner:
    def __init__(self, device: str, sampling: int = 25):
        sys.path.insert(0, PATHS["lauratse_repo"] + "/src")
        from utils.utils import AttrDict, update_args
        from bin.tse_inference import TSExtraction

        L, C = PATHS["lauratse_ckpt"], PATHS["funcodec_ckpt"]
        a = Namespace(
            config=f"{L}/laura_tse_librispeech_dm_e_100_config.yaml",
            model_ckpt=f"{L}/laura_tse_librispeech_dm_e_100.pth",
            codec_model_file=f"{C}/model.pth",
            codec_config_file=f"{C}/config.yaml",
            sampling=sampling,
            beam_size=1,
            infer="offline",
            hop_ds=2,
        )
        a.init_param = [f"{a.codec_model_file}:quantizer.rq.model:quantizer_codebook"]
        update_args(a, a.config)
        a = AttrDict(**vars(a))
        logging.getLogger().setLevel(logging.WARNING)
        self.tse = TSExtraction(a, a.model_ckpt, device, logging.getLogger())
        self.device = device

    @torch.no_grad()
    def infer(self, mix: np.ndarray, enroll: np.ndarray):
        tse, mod, dev = self.tse, self.tse.model, self.device
        m = torch.from_numpy(mix)[None].to(dev)
        e = torch.from_numpy(enroll)[None].to(dev)
        mm, _ = tse.mel_spec.mel(m, torch.tensor([m.size(1)], dtype=torch.long))
        rm, _ = tse.mel_spec.mel(e, torch.tensor([e.size(1)], dtype=torch.long))
        mm, rm = mm.to(dev), rm.to(dev)
        mix_h, _ = mod.encode(mm, torch.tensor([mm.size(1)], dtype=torch.long, device=dev))
        aux_h, _ = mod.encode(rm, torch.tensor([rm.size(1)], dtype=torch.long, device=dev))
        sep = mod.lm_embedding(torch.tensor([[mod.sep]], dtype=torch.int64, device=dev))
        txt = torch.cat([aux_h, sep, mix_h], dim=1)
        tl = torch.tensor([txt.size(1)], dtype=torch.long, device=dev)
        codec = mod.decode_codec(
            txt, tl, max_length=30 * 25, sampling=tse.sampling, beam_size=tse.beam_size, continual=None
        )
        if codec.dim() < 3 or codec.shape[1] == 0:
            y = np.zeros(len(mix), dtype=np.float32)
        else:
            y = mod.syn_audio(codec, txt, tl, tse.codec_model, continual_length=None).squeeze().float().cpu().numpy()
        return {"lauratse": fit_len(y, len(mix))}


class USEFLauraRunner:
    def __init__(self, device: str, mode: str = "ar"):
        sys.path.insert(0, PATHS["usef_laura_repo"])
        from usef_laura_tse import USEFLauraTSE

        R, U, C = PATHS["usef_laura_repo"], PATHS["usef_laura_ckpt"], PATHS["funcodec_ckpt"]
        self.mode = mode
        self.model = USEFLauraTSE.from_pretrained(
            config_path=f"{R}/configs/model.yaml",
            model_path=f"{U}/usef_laura_tse.pth",
            front_config_path=f"{R}/configs/front_end.yaml",
            front_path=f"{U}/usef_front_end.pth",
            codec_config_path=f"{C}/config.yaml",
            codec_path=f"{C}/model.pth",
            device=device,
        )

    @torch.no_grad()
    def infer(self, mix: np.ndarray, enroll: np.ndarray):
        try:
            r = self.model.extract(
                torch.from_numpy(mix),
                torch.from_numpy(enroll),
                mode=self.mode,
                ratio=1.0,
                output="both",
            )
        except (IndexError, RuntimeError):
            r = self.model.extract(
                torch.from_numpy(mix),
                torch.from_numpy(enroll),
                mode="nar",
                ratio=1.0,
                output="both",
            )
        return {
            "usef_tse": fit_len(r["front"].detach().cpu().numpy(), len(mix)),
            "usef_laura_tse": fit_len(r["output"].detach().cpu().numpy(), len(mix)),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["wesep", "lauratse", "usef_laura"], required=True)
    ap.add_argument("--list", required=True, help="CSV with trial_id,mix,enroll")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_trials", type=int, default=0)
    args = ap.parse_args()

    if args.system == "wesep":
        runner = WeSepRunner(args.device)
    elif args.system == "lauratse":
        runner = LauraTSERunner(args.device)
    else:
        runner = USEFLauraRunner(args.device, mode="ar")

    with open(args.list) as f:
        rows = list(csv.DictReader(f))
    if args.max_trials > 0:
        rows = rows[: args.max_trials]

    out_root = Path(args.outdir)
    t0 = time.time()
    for i, r in enumerate(rows):
        tid = r["trial_id"]
        mix = load_wav16k(r["mix"])
        enr = load_wav16k(r["enroll"])
        # Limit enrollment to 10s for speed & stability
        if len(enr) > 10 * 16000:
            enr = enr[: 10 * 16000]
        preds = runner.infer(mix, enr)
        for name, wav in preds.items():
            d = out_root / name
            d.mkdir(parents=True, exist_ok=True)
            pk = max(float(np.max(np.abs(wav))), 1e-6); wav_s = wav * (0.9 / pk) if pk > 0.9 else wav; sf.write(str(d / f"{tid}.wav"), wav_s.astype(np.float32), 16000)
        if (i + 1) % 20 == 0 or (i + 1) == len(rows):
            elapsed = time.time() - t0
            print(f"[{args.system}] {i+1}/{len(rows)} done ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
