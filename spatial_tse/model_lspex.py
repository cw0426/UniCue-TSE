"""L-SpEx (Weight-Combined Pretrained-Prior + Trainable 4-Mic Localizer & 2-Stage MVDR).

Follows Ge et al. (ICASSP 2022) with pretrained speaker-conditioned prior integration:
1. Pretrained monaural speaker-conditioned prior (WeSep BSRNN) + frozen WeSpeaker embedding
2. Target Speaker Localizer (L-SpEx only):
   - Stage-1 speaker-conditioned mask estimator -> differentiable Stage-1 MVDR (DF_beam)
   - Target-masked 181-class SRP-PHAT spatial spectrum + 1D-Conv DoA refiner -> DF_angle
3. Stage-2 Spatial-Spectral Mask Estimator + differentiable Stage-2 MVDR + CRM refinement -> iSTFT
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MIC_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def souden_mvdr(Y: torch.Tensor, mask_tgt: torch.Tensor, mask_int: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Differentiable Souden MVDR beamformer in STFT domain."""
    B, M, F_bins, T = Y.shape
    Y_ftm = Y.permute(0, 2, 3, 1).to(torch.complex64)
    mt = mask_tgt.clamp(1e-4, 1.0).unsqueeze(-1)
    mi = mask_int.clamp(1e-4, 1.0).unsqueeze(-1)

    mt_norm = mt.sum(dim=2, keepdim=True) + 1e-6
    mi_norm = mi.sum(dim=2, keepdim=True) + 1e-6
    phi_s = torch.einsum("bftm,bftn->bfmn", Y_ftm * mt, Y_ftm.conj()) / mt_norm
    phi_n = torch.einsum("bftm,bftn->bfmn", Y_ftm * mi, Y_ftm.conj()) / mi_norm

    eye = torch.eye(M, dtype=torch.complex64, device=Y.device).view(1, 1, M, M)
    tr_n = torch.diagonal(phi_n, dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
    phi_n_reg = phi_n + (eps * tr_n + 1e-6) * eye

    X = torch.linalg.solve(phi_n_reg, phi_s)
    tr_X = torch.diagonal(X, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
    w = X[:, :, :, 0] / (tr_X + 1e-6)
    return torch.einsum("bfm,bftm->bft", w.conj(), Y_ftm)


class FiLMConvBlock(nn.Module):
    def __init__(self, ch: int, spk_dim: int, dil_t: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=(3, 3), padding=(1, dil_t), dilation=(1, dil_t))
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=(3, 3), padding=(1, dil_t), dilation=(1, dil_t))
        self.norm2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout2d(dropout)
        self.film = nn.Linear(spk_dim, ch * 2)

    def forward(self, x: torch.Tensor, spk: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        gamma, beta = self.film(spk).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gamma[:, :, None, None])) + 0.5 * torch.tanh(beta[:, :, None, None])
        h = self.drop(F.silu(self.norm2(self.conv2(h))))
        return x + h


class TFBackbone(nn.Module):
    def __init__(self, in_ch: int, spk_dim: int, hidden_ch: int = 32, n_freq: int = 257, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            FiLMConvBlock(hidden_ch, spk_dim, dil_t=1, dropout=dropout),
            FiLMConvBlock(hidden_ch, spk_dim, dil_t=2, dropout=dropout),
            FiLMConvBlock(hidden_ch, spk_dim, dil_t=4, dropout=dropout),
        ])
        self.f_down = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=(5, 1), stride=(4, 1), padding=(2, 0)),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=(5, 1), stride=(4, 1), padding=(2, 0)),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
        )
        f_small = math.ceil(math.ceil(n_freq / 4) / 4)
        self.gru_dim = hidden_ch * f_small
        self.gru_in = nn.Linear(self.gru_dim, 192)
        self.gru = nn.GRU(192, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.gru_out = nn.Linear(192, self.gru_dim)
        self.f_small = f_small
        self.hidden_ch = hidden_ch

    def forward(self, x: torch.Tensor, spk: torch.Tensor):
        B, _, F_bins, T = x.shape
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, spk)
        hd = self.f_down(h)
        hd_seq = hd.permute(0, 3, 1, 2).reshape(B, T, -1)
        g_in = F.silu(self.gru_in(hd_seq))
        g_out, _ = self.gru(g_in)
        g_proj = self.gru_out(g_out).reshape(B, T, self.hidden_ch, self.f_small).permute(0, 2, 3, 1)
        g_up = F.interpolate(g_proj, size=(F_bins, T), mode="bilinear", align_corners=False)
        return h + g_up


class LSpExModel(nn.Module):
    def __init__(
        self,
        spk_dim: int = 256,
        n_fft: int = 512,
        hop_length: int = 128,
        mic_spacing: float = 0.04,
        sr: int = 16000,
        use_localizer: bool = True,
        phase_sign: float = 1.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freq = n_fft // 2 + 1
        self.use_localizer = use_localizer
        self.register_buffer("window", torch.hann_window(n_fft))

        freqs = torch.linspace(0, sr / 2.0, self.n_freq)  # [F]
        angles = torch.arange(0, 181, dtype=torch.float32) * math.pi / 180.0  # [181]
        d_pairs = torch.tensor([(m2 - m1) * mic_spacing for (m1, m2) in MIC_PAIRS], dtype=torch.float32)
        tau = phase_sign * d_pairs[:, None] * torch.cos(angles)[None, :] / 343.0  # [6, 181]
        expected_ipd = 2.0 * math.pi * tau[:, :, None] * freqs[None, None, :]  # [6, 181, F]
        self.register_buffer("cos_exp_ipd", torch.cos(expected_ipd))  # [6, 181, F]
        self.register_buffer("sin_exp_ipd", torch.sin(expected_ipd))  # [6, 181, F]

        # Base features: log_mag_ch0 (1) + IPD (12) + prior_mask (1) + prior_logmag (1) = 15
        base_in_ch = 1 + 2 * len(MIC_PAIRS) + 2

        if use_localizer:
            self.loc_backbone = TFBackbone(base_in_ch, spk_dim, hidden_ch=24, n_freq=self.n_freq, dropout=0.15)
            self.loc_mask_head = nn.Conv2d(24, 2, kernel_size=1)
            # Physics-informed 1D-Conv DoA refiner over Target-Masked SRP-PHAT [B, 2, 181] (tgt SRP + int SRP)
            self.doa_refiner = nn.Sequential(
                nn.Conv1d(2, 32, kernel_size=7, padding=3),
                nn.SiLU(),
                nn.Conv1d(32, 32, kernel_size=5, padding=2),
                nn.SiLU(),
                nn.Conv1d(32, 1, kernel_size=3, padding=1),
            )
            self.srp_scale = nn.Parameter(torch.tensor(8.0))
            stage2_in_ch = base_in_ch + 3  # + DF_angle (1) + DF_beam_logmag (1) + DF_beam_ratio (1)
        else:
            stage2_in_ch = base_in_ch

        self.sep_backbone = TFBackbone(stage2_in_ch, spk_dim, hidden_ch=32, n_freq=self.n_freq, dropout=0.15)
        self.sep_head = nn.Conv2d(32, 4, kernel_size=1)  # m_t2, m_i2, crm_r, crm_i

    def _stft_4ch(self, x: torch.Tensor) -> torch.Tensor:
        B, M, L = x.shape
        Y = torch.stft(
            x.reshape(B * M, L), n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, return_complex=True,
        )
        return Y.reshape(B, M, Y.shape[-2], Y.shape[-1])

    def _stft_1ch(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, return_complex=True,
        )

    def _istft(self, S: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(
            S, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, length=length,
        )

    def _norm_logmag(self, mag: torch.Tensor) -> torch.Tensor:
        lm = torch.log(mag + 1e-6).unsqueeze(1)
        return (lm - lm.mean(dim=(2, 3), keepdim=True)) / (lm.std(dim=(2, 3), keepdim=True) + 1e-5)

    def _compute_masked_srp(self, cos_ipd: torch.Tensor, sin_ipd: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Physics-informed Target-Masked SRP-PHAT spectrum over 181 angles.
        Args:
            cos_ipd, sin_ipd: [B, 6, F, T]
            mask: [B, F, T] in (0, 1)
        Returns:
            srp: [B, 181]
        """
        # Time-pooled mask-weighted phasor per (pair, freq)
        w = mask.unsqueeze(1)  # [B, 1, F, T]
        denom = w.sum(dim=-1, keepdim=False) + 1e-5  # [B, 1, F]
        c_bar = (cos_ipd * w).sum(dim=-1) / denom  # [B, 6, F]
        s_bar = (sin_ipd * w).sum(dim=-1) / denom  # [B, 6, F]
        # Exclude DC/very low & very high noisy bins: use 300 Hz .. 4000 Hz (bins 10..128)
        f0, f1 = 10, 129
        srp = (
            torch.einsum("bpf,paf->ba", c_bar[:, :, f0:f1], self.cos_exp_ipd[:, :, f0:f1])
            + torch.einsum("bpf,paf->ba", s_bar[:, :, f0:f1], self.sin_exp_ipd[:, :, f0:f1])
        ) / (6.0 * (f1 - f0))
        return srp  # [B, 181]

    def _compute_df_angle(self, cos_ipd: torch.Tensor, sin_ipd: torch.Tensor, doa_probs: torch.Tensor) -> torch.Tensor:
        cos_psi = torch.einsum("ba,paf->bpf", doa_probs, self.cos_exp_ipd)  # [B, 6, F]
        sin_psi = torch.einsum("ba,paf->bpf", doa_probs, self.sin_exp_ipd)  # [B, 6, F]
        df = (cos_ipd * cos_psi.unsqueeze(-1) + sin_ipd * sin_psi.unsqueeze(-1)).mean(dim=1)
        return df.unsqueeze(1)  # [B, 1, F, T]

    def forward(self, mix: torch.Tensor, prior_wav: torch.Tensor, spk_emb: torch.Tensor):
        L = mix.shape[-1]
        Y = self._stft_4ch(mix)           # [B, 4, F, T]
        P = self._stft_1ch(prior_wav)     # [B, F, T]

        mag0 = Y[:, 0].abs()
        mag_p = P.abs()
        mag_res = (Y[:, 0] - P).abs()
        m_prior = (mag_p / (mag_p + mag_res + 1e-5)).clamp(0.0, 1.0)  # [B, F, T]

        log_mag0 = self._norm_logmag(mag0)
        log_magp = self._norm_logmag(mag_p)

        ang = torch.angle(Y)
        cos_list, sin_list, ipd_feats = [], [], []
        for m1, m2 in MIC_PAIRS:
            dphi = ang[:, m2] - ang[:, m1]
            c, s = torch.cos(dphi), torch.sin(dphi)
            cos_list.append(c); sin_list.append(s)
            ipd_feats.extend([c, s])
        cos_ipd = torch.stack(cos_list, dim=1)  # [B, 6, F, T]
        sin_ipd = torch.stack(sin_list, dim=1)  # [B, 6, F, T]
        ipd_feat = torch.stack(ipd_feats, dim=1)  # [B, 12, F, T]

        base_feat = torch.cat([log_mag0, ipd_feat, m_prior.unsqueeze(1), log_magp], dim=1)  # [B, 15, F, T]

        doa_logits = None
        wav_stage1 = None

        if self.use_localizer:
            loc_tf = self.loc_backbone(base_feat, spk_emb)
            loc_delta = self.loc_mask_head(loc_tf)
            # Residual around m_prior for fast, speaker-generalizable Stage-1 mask
            prior_logit = torch.logit(m_prior.clamp(1e-3, 1.0 - 1e-3))
            m_t1 = torch.sigmoid(prior_logit + loc_delta[:, 0])
            m_i1 = torch.sigmoid(-prior_logit + loc_delta[:, 1])

            # Stage-1 MVDR -> DF_beam
            S_mvdr1 = souden_mvdr(Y, m_t1, m_i1)
            wav_stage1 = self._istft(S_mvdr1, L)
            beam_mag = S_mvdr1.abs()
            df_beam_log = self._norm_logmag(beam_mag)
            df_beam_ratio = (beam_mag / (mag0 + 1e-4)).clamp(0.0, 2.0).unsqueeze(1)

            # Target-masked SRP-PHAT (tgt & int) -> learned 1D-Conv DoA Localizer
            srp_t = self._compute_masked_srp(cos_ipd, sin_ipd, m_t1)  # [B, 181]
            srp_i = self._compute_masked_srp(cos_ipd, sin_ipd, m_i1)  # [B, 181]
            srp_in = torch.stack([srp_t, srp_i], dim=1)               # [B, 2, 181]
            doa_logits = self.srp_scale * srp_t + self.doa_refiner(srp_in).squeeze(1)  # [B, 181]

            doa_probs = F.softmax(doa_logits, dim=-1)
            df_angle = self._compute_df_angle(cos_ipd, sin_ipd, doa_probs)
            stage2_in = torch.cat([base_feat, df_angle, df_beam_log, df_beam_ratio], dim=1)
        else:
            stage2_in = base_feat

        sep_tf = self.sep_backbone(stage2_in, spk_emb)
        out_heads = self.sep_head(sep_tf)
        prior_logit = torch.logit(m_prior.clamp(1e-3, 1.0 - 1e-3))
        m_t2 = torch.sigmoid(prior_logit + out_heads[:, 0])
        m_i2 = torch.sigmoid(-prior_logit + out_heads[:, 1])

        S_mvdr2 = souden_mvdr(Y, m_t2, m_i2)
        crm_r = 1.0 + 0.6 * torch.tanh(out_heads[:, 2])
        crm_i = 0.6 * torch.tanh(out_heads[:, 3])
        S_final = S_mvdr2 * torch.complex(crm_r, crm_i)
        wav_final = self._istft(S_final, L)

        return {
            "wav": wav_final,
            "wav_mvdr2": self._istft(S_mvdr2, L),
            "wav_stage1": wav_stage1,
            "doa_logits": doa_logits,
        }


def si_sdr_loss(est: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    est = est - est.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    dot = (est * target).sum(dim=-1, keepdim=True)
    proj = dot * target / ((target ** 2).sum(dim=-1, keepdim=True) + eps)
    noise = est - proj
    ratio = (proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + eps)
    return -10.0 * torch.log10(ratio + eps).mean()


def gaussian_doa_loss(logits: torch.Tensor, target_deg: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    grid = torch.arange(181, device=logits.device, dtype=torch.float32).unsqueeze(0)
    soft_t = torch.exp(-0.5 * ((grid - target_deg.float().unsqueeze(1)) / sigma) ** 2)
    soft_t = soft_t / soft_t.sum(dim=-1, keepdim=True)
    return -(soft_t * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
