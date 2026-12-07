"""Train & Evaluate Weight-Combined L-SpEx and Mask-MVDR baseline on 4-channel MC-Libri2Mix."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader

from model_lspex import LSpExModel, si_sdr_loss, gaussian_doa_loss


class MCLibri2MixDataset(Dataset):
    def __init__(self, data_dir: Path, split: str, embs_dict: dict, max_len: int = 64000, is_train: bool = True):
        with open(data_dir / f"{split}.csv") as f:
            self.rows = list(csv.DictReader(f))
        self.prior_dir = data_dir / split / "wesep_prior"
        self.embs = embs_dict
        self.max_len = max_len
        self.is_train = is_train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        mix, _ = sf.read(r["mix"], dtype="float32")
        tgt, _ = sf.read(r["target"], dtype="float32")
        prior, _ = sf.read(str(self.prior_dir / f"{r['uid']}.wav"), dtype="float32")
        mix = mix.T  # [4, L]
        L = min(mix.shape[1], len(tgt), len(prior))
        mix, tgt, prior = mix[:, :L], tgt[:L], prior[:L]
        if self.max_len > 0:
            if L >= self.max_len:
                start = np.random.randint(0, L - self.max_len + 1) if self.is_train else 0
                mix = mix[:, start : start + self.max_len]
                tgt = tgt[start : start + self.max_len]
                prior = prior[start : start + self.max_len]
            else:
                pad = self.max_len - L
                mix = np.pad(mix, ((0, 0), (0, pad)))
                tgt = np.pad(tgt, (0, pad))
                prior = np.pad(prior, (0, pad))
        emb = self.embs[r["enroll"]].astype(np.float32)
        return {
            "uid": r["uid"],
            "mix": torch.from_numpy(mix.copy()),
            "prior": torch.from_numpy(prior.copy()),
            "target": torch.from_numpy(tgt.copy()),
            "spk_emb": torch.from_numpy(emb.copy()),
            "theta": torch.tensor(int(r["theta_target"]), dtype=torch.long),
            "angle_diff": int(r["angle_diff"]),
            "same_gender": int(r["same_gender"]),
        }


def compute_sisdr_np(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = float(np.dot(est, ref)) * ref / (float(np.dot(ref, ref)) + eps)
    noise = est - proj
    return 10.0 * math.log10((float(np.dot(proj, proj)) + eps) / (float(np.dot(noise, noise)) + eps))


@torch.no_grad()
def evaluate(model, loader, device, save_wav_dir: Path = None):
    model.eval()
    records = []
    if save_wav_dir is not None:
        save_wav_dir.mkdir(parents=True, exist_ok=True)
    for batch in loader:
        mix = batch["mix"].to(device)
        prior = batch["prior"].to(device)
        tgt = batch["target"].to(device)
        emb = batch["spk_emb"].to(device)
        theta = batch["theta"].to(device)

        out = model(mix, prior, emb)
        wav = out["wav"].cpu().numpy()
        ref = tgt.cpu().numpy()
        mix0 = mix[:, 0].cpu().numpy()
        pr_np = prior.cpu().numpy()
        doa_logits = out["doa_logits"]

        for i in range(len(wav)):
            sdr = compute_sisdr_np(wav[i], ref[i])
            sdr_in = compute_sisdr_np(mix0[i], ref[i])
            sdr_prior = compute_sisdr_np(pr_np[i], ref[i])
            rec = {
                "uid": batch["uid"][i],
                "si_sdr": round(sdr, 3),
                "si_sdri": round(sdr - sdr_in, 3),
                "in_sisdr": round(sdr_in, 3),
                "prior_sisdr": round(sdr_prior, 3),
                "theta_gt": int(theta[i].item()),
                "angle_diff": int(batch["angle_diff"][i].item()),
                "same_gender": int(batch["same_gender"][i].item()),
            }
            if doa_logits is not None:
                probs = torch.softmax(doa_logits[i], dim=-1).cpu().numpy()
                pred_deg = int(np.argmax(probs))
                rec["theta_pred"] = pred_deg
                rec["doa_err"] = abs(pred_deg - rec["theta_gt"])
                if save_wav_dir is not None:
                    np.save(str(save_wav_dir / f"{rec['uid']}_doa_probs.npy"), probs.astype(np.float32))
            if save_wav_dir is not None:
                w = wav[i]
                pk = max(float(np.max(np.abs(w))), 1e-6)
                if pk > 0.9:
                    w = w * (0.9 / pk)
                sf.write(str(save_wav_dir / f"{rec['uid']}.wav"), w.astype(np.float32), 16000)
            records.append(rec)

    def agg(sub):
        if not sub:
            return {}
        res = {
            "n": len(sub),
            "si_sdr": round(float(np.mean([r["si_sdr"] for r in sub])), 3),
            "si_sdri": round(float(np.mean([r["si_sdri"] for r in sub])), 3),
            "in_sisdr": round(float(np.mean([r["in_sisdr"] for r in sub])), 3),
            "prior_sisdr": round(float(np.mean([r["prior_sisdr"] for r in sub])), 3),
        }
        if "doa_err" in sub[0]:
            errs = [r["doa_err"] for r in sub]
            res["doa_mae"] = round(float(np.mean(errs)), 2)
            res["doa_acc_5deg"] = round(float(np.mean([e <= 5 for e in errs])) * 100.0, 2)
            res["doa_acc_10deg"] = round(float(np.mean([e <= 10 for e in errs])) * 100.0, 2)
        return res

    summary = {
        "overall": agg(records),
        "angle_lt_45": agg([r for r in records if r["angle_diff"] < 45]),
        "angle_ge_45": agg([r for r in records if r["angle_diff"] >= 45]),
        "same_gender": agg([r for r in records if r["same_gender"] == 1]),
        "cross_gender": agg([r for r in records if r["same_gender"] == 0]),
    }
    return summary, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/home/wc/UniCue-TSE/work/mc_libri2mix")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_type", choices=["lspex", "mask_mvdr"], required=True)
    ap.add_argument("--phase_sign", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embs = torch.load(str(data_dir / "enroll_embs.pt"), weights_only=False)
    spk_dim = next(iter(embs.values())).shape[0]

    train_ds = MCLibri2MixDataset(data_dir, "train", embs, max_len=64000, is_train=True)
    val_ds = MCLibri2MixDataset(data_dir, "val", embs, max_len=64000, is_train=False)
    test_ds = MCLibri2MixDataset(data_dir, "test", embs, max_len=0, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)

    model = LSpExModel(
        spk_dim=spk_dim,
        use_localizer=(args.model_type == "lspex"),
        phase_sign=args.phase_sign,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.model_type}] Params: {n_params:.2f} M | phase_sign={args.phase_sign}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_val = -1e9
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_sdr, n_steps = 0.0, 0
        for batch in train_loader:
            mix = batch["mix"].to(device)
            prior = batch["prior"].to(device)
            tgt = batch["target"].to(device)
            emb = batch["spk_emb"].to(device)
            theta = batch["theta"].to(device)

            opt.zero_grad(set_to_none=True)
            out = model(mix, prior, emb)
            l_final = si_sdr_loss(out["wav"], tgt)
            l_mvdr2 = si_sdr_loss(out["wav_mvdr2"], tgt)
            loss = l_final + 0.3 * l_mvdr2

            if out["doa_logits"] is not None:
                l_s1 = si_sdr_loss(out["wav_stage1"], tgt)
                l_doa = gaussian_doa_loss(out["doa_logits"], theta, sigma=3.0)
                loss = loss + 0.3 * l_s1 + 0.5 * l_doa

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            tr_sdr += float(-l_final.item())
            n_steps += 1

        sched.step()
        val_summary, _ = evaluate(model, val_loader, device)
        val_sdr = val_summary["overall"]["si_sdr"]
        doa_str = f" | val_DoA_MAE={val_summary['overall']['doa_mae']:.1f}deg (Acc@10={val_summary['overall']['doa_acc_10deg']:.1f}%)" if "doa_mae" in val_summary["overall"] else ""
        print(
            f"[{args.model_type}] Ep {ep:02d}/{args.epochs} ({time.time()-t0:.0f}s) "
            f"train={tr_sdr/max(n_steps,1):.2f} dB | val={val_sdr:.2f} dB (prior={val_summary['overall']['prior_sisdr']:.2f}){doa_str}",
            flush=True,
        )
        history.append({"epoch": ep, "train_sisdr": round(tr_sdr / max(n_steps, 1), 3), "val": val_summary["overall"]})

        if val_sdr > best_val:
            best_val = val_sdr
            torch.save({"model": model.state_dict(), "args": vars(args), "val": val_summary}, str(out_dir / "best.pt"))

    ckpt = torch.load(str(out_dir / "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_summary, test_records = evaluate(model, test_loader, device, save_wav_dir=out_dir / "test_wavs")
    print(f"\n=== [{args.model_type}] TEST SUMMARY (300 trials) ===", flush=True)
    print(json.dumps(test_summary, indent=2), flush=True)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"model_type": args.model_type, "n_params_m": round(n_params, 2), "history": history, "test_summary": test_summary}, f, indent=2)
    with open(out_dir / "test_records.json", "w") as f:
        json.dump(test_records, f, indent=2)


if __name__ == "__main__":
    main()
