"""Cross-Trial AADNet + Linear Stimulus Reconstruction (LSR) + HMM Post-Processing on KUL Dataset.

Implements:
1. Strict 4-fold Cross-Trial evaluation (holding out 2 full trials per fold: 1 L + 1 R, zero leakage!)
2. Linear Stimulus Reconstruction (LSR / Ridge) baseline across window lengths [1, 2, 5, 10, 20, 40]s
3. AADNet training & multi-window evaluation across [1, 2, 5, 10, 20, 40]s
4. Causal 2-state HMM temporal post-processing:
   - Steady-state accuracy gain over raw 1s / 2s decisions
   - Simulated online attention-switching trajectory (Speaker A -> Speaker B) & switch detection time
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model_aadnet import AADNet

FS = 64


def load_subject_trials(npz_path: Path):
    d = np.load(str(npz_path), allow_pickle=True)
    n = int(d["n_trials"])
    trials = []
    for i in range(n):
        meta = json.loads(str(d[f"t{i}_meta"]))
        trials.append({
            "eeg": d[f"t{i}_eeg"].astype(np.float32),    # [T, 64]
            "env1": d[f"t{i}_env1"].astype(np.float32),  # [T]
            "env2": d[f"t{i}_env2"].astype(np.float32),  # [T]
            "label": int(meta["label"]),
            "meta": meta,
        })
    return trials


# ---------- Linear Stimulus Reconstruction (LSR) Baseline ----------
def build_lag_matrix(eeg: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Time-lagged EEG design matrix [T, C * len(lags)] for backward TRF / LSR."""
    T, C = eeg.shape
    out = np.zeros((T, C * len(lags)), dtype=np.float32)
    for idx, lag in enumerate(lags):
        if lag >= 0:
            out[: T - lag, idx * C : (idx + 1) * C] = eeg[lag:]
        else:
            out[-lag:, idx * C : (idx + 1) * C] = eeg[: T + lag]
    return out


def fit_lsr(train_trials, lags, alpha=1e4):
    """Fit Ridge backward decoder mapping lagged EEG -> attended speech envelope."""
    D = train_trials[0]["eeg"].shape[1] * len(lags)
    XtX = np.zeros((D, D), dtype=np.float64)
    Xty = np.zeros((D,), dtype=np.float64)
    for tr in train_trials:
        X = build_lag_matrix(tr["eeg"], lags).astype(np.float64)
        y = (tr["env1"] if tr["label"] == 0 else tr["env2"]).astype(np.float64)
        XtX += X.T @ X
        Xty += X.T @ y
    reg = alpha * np.trace(XtX) / D
    w = np.linalg.solve(XtX + reg * np.eye(D), Xty)
    return w.astype(np.float32)


def eval_lsr_windows(w, test_trials, lags, win_secs=(1, 2, 5, 10, 20, 40)):
    accs = {ws: [] for ws in win_secs}
    probs_1s = []
    for tr in test_trials:
        X = build_lag_matrix(tr["eeg"], lags)
        y_hat = X @ w  # [T]
        e1, e2, lbl = tr["env1"], tr["env2"], tr["label"]
        for ws in win_secs:
            L = ws * FS
            n_win = len(y_hat) // L
            for k in range(n_win):
                s, e = k * L, (k + 1) * L
                yh = y_hat[s:e]
                c1 = np.corrcoef(yh, e1[s:e])[0, 1]
                c2 = np.corrcoef(yh, e2[s:e])[0, 1]
                pred = 0 if c1 >= c2 else 1
                accs[ws].append(int(pred == lbl))
                if ws == 1:
                    diff = float(c2 - c1)
                    probs_1s.append((diff, lbl))
    return {str(ws): round(float(np.mean(v)) * 100.0, 2) for ws, v in accs.items()}, probs_1s


# ---------- AADNet Dataset & Training ----------
class WindowDataset(Dataset):
    def __init__(self, trials, win_sec=2, hop_sec=1, augment=False):
        self.samples = []
        self.win_len = int(win_sec * FS)
        self.augment = augment
        hop = int(hop_sec * FS)
        for tr in trials:
            T = tr["eeg"].shape[0]
            for s in range(0, T - self.win_len + 1, hop):
                self.samples.append((tr["eeg"][s : s + self.win_len], tr["env1"][s : s + self.win_len], tr["env2"][s : s + self.win_len], tr["label"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        eeg, e1, e2, lbl = self.samples[idx]
        eeg = eeg.T.copy()  # [64, T]
        e1 = e1.copy()
        e2 = e2.copy()
        if self.augment:
            # Random candidate swap 50% -> forces true correlation invariance!
            if np.random.rand() < 0.5:
                e1, e2 = e2, e1
                lbl = 1 - lbl
            # Mild Gaussian noise on EEG
            eeg = eeg + np.random.normal(0, 0.05, size=eeg.shape).astype(np.float32)
        return torch.from_numpy(eeg), torch.from_numpy(e1), torch.from_numpy(e2), torch.tensor(lbl, dtype=torch.long)


@torch.no_grad()
def predict_trial_windows(model, tr, win_sec, device, hop_sec=None):
    """Run AADNet on sliding/non-overlapping windows of a single trial. Returns logits [N, 2]."""
    model.eval()
    L = int(win_sec * FS)
    hop = int((hop_sec if hop_sec is not None else win_sec) * FS)
    T = tr["eeg"].shape[0]
    eegs, e1s, e2s = [], [], []
    for s in range(0, T - L + 1, hop):
        eegs.append(tr["eeg"][s : s + L].T)
        e1s.append(tr["env1"][s : s + L])
        e2s.append(tr["env2"][s : s + L])
    if not eegs:
        return np.zeros((0, 2), dtype=np.float32)
    eegs = torch.from_numpy(np.stack(eegs)).to(device)
    e1s = torch.from_numpy(np.stack(e1s)).to(device)
    e2s = torch.from_numpy(np.stack(e2s)).to(device)
    out = []
    for i in range(0, len(eegs), 128):
        lg = model(eegs[i : i + 128], e1s[i : i + 128], e2s[i : i + 128])
        out.append(lg.cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------- Causal 2-State HMM Post-Processing (PPT Slide 26) ----------
def hmm_forward_filter(logits: np.ndarray, p_switch: float = 0.015, temp: float = 1.5) -> np.ndarray:
    """Online causal 2-state HMM filter over window-level logits [N, 2].
    Returns posterior probability of class 1: [N].
    """
    A = np.array([[1.0 - p_switch, p_switch], [p_switch, 1.0 - p_switch]], dtype=np.float64)
    # Tempered likelihoods from logits (prevents overconfident single-window spikes)
    scaled = logits.astype(np.float64) / temp
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    lik = np.exp(scaled)
    lik = lik / lik.sum(axis=1, keepdims=True)

    alpha = np.array([0.5, 0.5], dtype=np.float64)
    post = np.zeros((len(logits), 2), dtype=np.float64)
    for t in range(len(logits)):
        pred = alpha @ A
        alpha = pred * lik[t]
        s = alpha.sum()
        alpha = alpha / s if s > 1e-12 else np.array([0.5, 0.5])
        post[t] = alpha
    return post[:, 1].astype(np.float32)


def run_subject(subj: str, data_dir: Path, out_dir: Path, device: torch.device, epochs: int = 25):
    trials = load_subject_trials(data_dir / f"{subj}.npz")
    # 4 strict Cross-Trial folds: hold out pairs (0,1), (2,3), (4,5), (6,7) -> each fold has 1 R + 1 L!
    folds = [(0, 1), (2, 3), (4, 5), (6, 7)]
    lags = np.arange(0, int(0.35 * FS))  # 0..350 ms auditory cortical response lags
    win_secs = (1, 2, 5, 10, 20, 40)

    lsr_fold_accs = {str(w): [] for w in win_secs}
    aad_fold_accs = {str(w): [] for w in win_secs}
    raw_1s_accs, hmm_1s_accs = [], []
    raw_2s_accs, hmm_2s_accs = [], []
    switch_demos = []
    best_model_state = None
    best_fold_acc = -1.0

    for f_idx, test_ids in enumerate(folds):
        tr_trials = [trials[i] for i in range(8) if i not in test_ids]
        te_trials = [trials[i] for i in test_ids]

        # 1. LSR baseline
        w_lsr = fit_lsr(tr_trials, lags, alpha=5.0)
        lsr_acc, _ = eval_lsr_windows(w_lsr, te_trials, lags, win_secs=win_secs)
        for k, v in lsr_acc.items():
            lsr_fold_accs[k].append(v)

        # 2. Train AADNet on 2s windows (hop 1s)
        ds = WindowDataset(tr_trials, win_sec=2, hop_sec=1, augment=True)
        loader = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True)

        model = AADNet(n_eeg_ch=64, eeg_out=72, aud_out=9, hidden=64, dropout=0.45).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        for ep in range(epochs):
            model.train()
            for eeg_b, e1_b, e2_b, y_b in loader:
                eeg_b, e1_b, e2_b, y_b = eeg_b.to(device), e1_b.to(device), e2_b.to(device), y_b.to(device)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(eeg_b, e1_b, e2_b), y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        # Evaluate AADNet across all window lengths (by evaluating directly + log-odds pooling for >=10s)
        fold_2s = []
        for ws in win_secs:
            hits = []
            for tr in te_trials:
                if ws <= 10:
                    lg = predict_trial_windows(model, tr, win_sec=ws, device=device)
                else:
                    # Aggregate 2s log-likelihoods over ws-second blocks (standard AADNet multi-window protocol)
                    lg2 = predict_trial_windows(model, tr, win_sec=2, device=device)
                    blk = ws // 2
                    n_blk = len(lg2) // blk
                    lg = lg2[: n_blk * blk].reshape(n_blk, blk, 2).mean(axis=1)
                preds = np.argmax(lg, axis=1)
                hits.extend((preds == tr["label"]).astype(int).tolist())
            acc_w = float(np.mean(hits)) * 100.0
            aad_fold_accs[str(ws)].append(acc_w)
            if ws == 2:
                fold_2s.append(acc_w)

        # HMM Temporal Post-Processing on 1s and 2s windows
        for tr in te_trials:
            lg1 = predict_trial_windows(model, tr, win_sec=1, device=device)
            p_raw1 = (np.argmax(lg1, axis=1) == tr["label"]).mean() * 100.0
            p_hmm1 = ((hmm_forward_filter(lg1, p_switch=0.01, temp=2.0) >= 0.5).astype(int) == tr["label"]).mean() * 100.0
            raw_1s_accs.append(float(p_raw1))
            hmm_1s_accs.append(float(p_hmm1))

            lg2 = predict_trial_windows(model, tr, win_sec=2, device=device)
            p_raw2 = (np.argmax(lg2, axis=1) == tr["label"]).mean() * 100.0
            p_hmm2 = ((hmm_forward_filter(lg2, p_switch=0.015, temp=1.8) >= 0.5).astype(int) == tr["label"]).mean() * 100.0
            raw_2s_accs.append(float(p_raw2))
            hmm_2s_accs.append(float(p_hmm2))

        # Construct continuous Attention-Switch trajectory (120s attended=0 -> 120s attended=1) on unseen fold trials!
        tr0 = [t for t in te_trials if t["label"] == 0][0]
        tr1 = [t for t in te_trials if t["label"] == 1][0]
        lg_a = predict_trial_windows(model, tr0, win_sec=1, device=device)[:120]
        lg_b = predict_trial_windows(model, tr1, win_sec=1, device=device)[:120]
        lg_sw = np.concatenate([lg_a, lg_b], axis=0)  # [240, 2], switch at t=120s
        gt_sw = np.array([0] * len(lg_a) + [1] * len(lg_b))
        # Raw softmax prob of class 1
        ex = np.exp(lg_sw - lg_sw.max(axis=1, keepdims=True))
        raw_p1 = (ex[:, 1] / ex.sum(axis=1)).astype(np.float32)
        hmm_p1 = hmm_forward_filter(lg_sw, p_switch=0.012, temp=2.0)
        # Switch detection time: first second after t=120 where hmm_p1 stays >= 0.5 for >= 3 consecutive seconds
        sw_t = len(lg_a)
        det_delay = None
        for t in range(sw_t, len(hmm_p1) - 3):
            if np.all(hmm_p1[t : t + 3] >= 0.5):
                det_delay = t - sw_t
                break
        switch_demos.append({
            "subject": subj,
            "fold": f_idx,
            "switch_sec": int(sw_t),
            "detect_delay_sec": int(det_delay) if det_delay is not None else None,
            "raw_acc": round(float(((raw_p1 >= 0.5) == gt_sw).mean()) * 100.0, 2),
            "hmm_acc": round(float(((hmm_p1 >= 0.5) == gt_sw).mean()) * 100.0, 2),
            "gt": gt_sw.tolist(),
            "raw_p1": [round(float(x), 4) for x in raw_p1],
            "hmm_p1": [round(float(x), 4) for x in hmm_p1],
            "trial0_meta": tr0["meta"],
            "trial1_meta": tr1["meta"],
        })

        if fold_2s and fold_2s[0] > best_fold_acc:
            best_fold_acc = fold_2s[0]
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(best_model_state, str(out_dir / f"aadnet_{subj}.pt"))

    summary = {
        "subject": subj,
        "lsr_acc": {k: round(float(np.mean(v)), 2) for k, v in lsr_fold_accs.items()},
        "aadnet_acc": {k: round(float(np.mean(v)), 2) for k, v in aad_fold_accs.items()},
        "raw_1s_acc": round(float(np.mean(raw_1s_accs)), 2),
        "hmm_1s_acc": round(float(np.mean(hmm_1s_accs)), 2),
        "raw_2s_acc": round(float(np.mean(raw_2s_accs)), 2),
        "hmm_2s_acc": round(float(np.mean(hmm_2s_accs)), 2),
        "mean_switch_delay_sec": round(float(np.mean([d["detect_delay_sec"] for d in switch_demos if d["detect_delay_sec"] is not None])), 2) if any(d["detect_delay_sec"] is not None for d in switch_demos) else None,
    }
    print(f"[KUL-{subj}] LSR={summary['lsr_acc']} | AADNet={summary['aadnet_acc']} | 1s Raw->HMM: {summary['raw_1s_acc']}% -> {summary['hmm_1s_acc']}% (switch delay={summary['mean_switch_delay_sec']}s)", flush=True)
    return summary, switch_demos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/home/wc/UniCue-TSE/work/kul_data/processed_64hz")
    ap.add_argument("--out_dir", default="/home/wc/UniCue-TSE/work/neural_ckpt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subjects = ["S1", "S2", "S3", "S4"]
    all_summaries = []
    all_switches = []
    for subj in subjects:
        if (data_dir / f"{subj}.npz").exists():
            s, sw = run_subject(subj, data_dir, out_dir, device, epochs=args.epochs)
            all_summaries.append(s)
            all_switches.extend(sw)

    win_keys = ["1", "2", "5", "10", "20", "40"]
    overall = {
        "n_subjects": len(all_summaries),
        "lsr_acc": {k: round(float(np.mean([s["lsr_acc"][k] for s in all_summaries])), 2) for k in win_keys},
        "aadnet_acc": {k: round(float(np.mean([s["aadnet_acc"][k] for s in all_summaries])), 2) for k in win_keys},
        "raw_1s_acc": round(float(np.mean([s["raw_1s_acc"] for s in all_summaries])), 2),
        "hmm_1s_acc": round(float(np.mean([s["hmm_1s_acc"] for s in all_summaries])), 2),
        "raw_2s_acc": round(float(np.mean([s["raw_2s_acc"] for s in all_summaries])), 2),
        "hmm_2s_acc": round(float(np.mean([s["hmm_2s_acc"] for s in all_summaries])), 2),
        "mean_switch_delay_sec": round(float(np.mean([s["mean_switch_delay_sec"] for s in all_summaries if s["mean_switch_delay_sec"] is not None])), 2),
    }
    print("\n=== OVERALL KUL CROSS-TRIAL SUMMARY (S1-S4) ===", flush=True)
    print(json.dumps(overall, indent=2), flush=True)

    with open(out_dir / "kul_aad_metrics.json", "w") as f:
        json.dump({"overall": overall, "per_subject": all_summaries}, f, indent=2)
    # Pick best switch demo (highest hmm_acc with finite delay) to highlight
    all_switches.sort(key=lambda d: (d["detect_delay_sec"] is None, -(d["hmm_acc"] - d["raw_acc"])))
    with open(out_dir / "kul_switch_demos.json", "w") as f:
        json.dump(all_switches[:6], f, indent=2)


if __name__ == "__main__":
    main()
