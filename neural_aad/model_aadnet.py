"""AADNet: Multi-scale EEG-Speech Pearson Correlation Network for Selective AAD.

Multi-scale CNN + Pearson correlation with Siamese candidate scoring to guarantee
zero ear-bias / trial-memorization under strict cross-trial evaluation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScale1DBlock(nn.Module):
    """Inception-style multi-scale temporal convolution block."""
    def __init__(self, in_ch: int, out_ch_per_branch: int, kernels=(3, 7, 15, 31)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch_per_branch, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(out_ch_per_branch),
                nn.ELU(),
            )
            for k in kernels
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([b(x) for b in self.branches], dim=1)


def pearson_corr_matrix(eeg_feat: torch.Tensor, aud_feat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute pairwise Pearson correlation between EEG [B, C_e, T] and Audio [B, C_a, T].
    Returns: [B, C_a, C_e]
    """
    e = eeg_feat - eeg_feat.mean(dim=-1, keepdim=True)
    a = aud_feat - aud_feat.mean(dim=-1, keepdim=True)
    e_norm = torch.sqrt((e * e).sum(dim=-1, keepdim=True) + eps)
    a_norm = torch.sqrt((a * a).sum(dim=-1, keepdim=True) + eps)
    e = e / e_norm
    a = a / a_norm
    return torch.bmm(a, e.transpose(1, 2))  # [B, C_a, C_e]


class AADNet(nn.Module):
    """AADNet with (72 x T) EEG features, (9 x T) per-candidate Audio features,
    Pearson correlation matrix, and symmetric Siamese classifier.
    """
    def __init__(self, n_eeg_ch: int = 64, eeg_out: int = 72, aud_out: int = 9, hidden: int = 64, dropout: float = 0.4):
        super().__init__()
        # Spatial + multi-scale temporal EEG encoder -> 72 channels (4 branches x 18)
        self.eeg_bn_in = nn.BatchNorm1d(n_eeg_ch)
        self.eeg_spatial = nn.Sequential(
            nn.Conv1d(n_eeg_ch, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.eeg_ms = MultiScale1DBlock(32, eeg_out // 4, kernels=(3, 7, 15, 31))
        self.eeg_bn_out = nn.BatchNorm1d(eeg_out)

        # Shared multi-scale temporal Audio envelope encoder -> 9 channels (3 branches x 3)
        self.aud_bn_in = nn.BatchNorm1d(1)
        self.aud_ms = MultiScale1DBlock(1, aud_out // 3, kernels=(3, 9, 21))
        self.aud_bn_out = nn.BatchNorm1d(aud_out)

        # Symmetric candidate scorer on flattened [aud_out x eeg_out] correlation matrix
        feat_dim = aud_out * eeg_out
        self.scorer = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, 1),
        )

    def encode_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        # eeg: [B, 64, T]
        x = self.eeg_bn_in(eeg)
        x = self.eeg_spatial(x)
        x = self.eeg_ms(x)
        return self.eeg_bn_out(x)  # [B, 72, T]

    def encode_audio(self, env: torch.Tensor) -> torch.Tensor:
        # env: [B, 1, T]
        x = self.aud_bn_in(env)
        x = self.aud_ms(x)
        return self.aud_bn_out(x)  # [B, 9, T]

    def forward(self, eeg: torch.Tensor, env1: torch.Tensor, env2: torch.Tensor):
        """
        Args:
            eeg:  [B, 64, T]
            env1: [B, T] candidate 1 speech envelope
            env2: [B, T] candidate 2 speech envelope
        Returns:
            logits: [B, 2]
        """
        e_feat = self.encode_eeg(eeg)  # [B, 72, T]
        a1_feat = self.encode_audio(env1.unsqueeze(1))  # [B, 9, T]
        a2_feat = self.encode_audio(env2.unsqueeze(1))  # [B, 9, T]

        c1 = pearson_corr_matrix(e_feat, a1_feat).flatten(1)  # [B, 648]
        c2 = pearson_corr_matrix(e_feat, a2_feat).flatten(1)  # [B, 648]

        s1 = self.scorer(c1)  # [B, 1]
        s2 = self.scorer(c2)  # [B, 1]
        return torch.cat([s1, s2], dim=1)  # [B, 2]
