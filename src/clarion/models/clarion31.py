"""Standalone inference implementation of Clarion Upscale 1 (`Clarion31Stereo`)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clarion.models.base import BaseAudioModel

SR = 44100


class RMSNorm1d(nn.Module):
    """RMSNorm over channel dim=1 for ``(N, C, L)`` tensors."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps)
        out = (x.float() * rms).to(x.dtype)
        return out * self.weight.view(1, -1, 1)


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE to ``(M, H, L, D)`` using ``(L, D)`` cos/sin tables."""
    seq_len = x.shape[2]
    c = cos[:seq_len].view(1, 1, seq_len, -1).to(dtype=x.dtype)
    s = sin[:seq_len].view(1, 1, seq_len, -1).to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    x_rot = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    return x * c + x_rot * s


class Roformer(nn.Module):
    """Band-axis rotary multi-head attention + double-SiLU SwiGLU MLP."""

    def __init__(self, dim: int = 256, num_heads: int = 8, max_len: int = 100):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        pos = torch.arange(max_len, dtype=torch.float32)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(pos, inv_freq)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        self.register_buffer("cos_freq", emb.cos())
        self.register_buffer("sin_freq", emb.sin())

        self.input_norm = RMSNorm1d(dim)
        self.weight = nn.Conv1d(dim, dim * 3, 1, bias=False)
        self.output = nn.Conv1d(dim, dim, 1, bias=False)
        self.MLP = nn.Sequential(
            RMSNorm1d(dim),
            nn.Conv1d(dim, dim * 8, 1, bias=False),
            nn.SiLU(),
        )
        self.MLP_output = nn.Conv1d(dim * 4, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m, c, seq_len = x.shape
        normed = self.input_norm(x)
        qkv = self.weight(normed)
        qkv = qkv.transpose(1, 2).reshape(m, seq_len, self.num_heads, self.head_dim * 3).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = apply_rope_interleaved(q, self.cos_freq, self.sin_freq)
        k = apply_rope_interleaved(k, self.cos_freq, self.sin_freq)

        ctx = F.scaled_dot_product_attention(q, k, v)
        ctx = ctx.transpose(1, 2).reshape(m, seq_len, c).transpose(1, 2)
        out = self.output(ctx) + x

        mlp = self.MLP(out)
        gate, z = mlp.chunk(2, dim=1)
        gated = F.silu(gate) * z
        return out + self.MLP_output(gated)


class ConvActNorm1d(nn.Module):
    """7-tap depthwise-separable temporal ConvNeXt residual block."""

    def __init__(self, dim: int = 256, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim),
            RMSNorm1d(dim),
            nn.Conv1d(dim, dim * 4, 1),
            nn.SiLU(),
            nn.Conv1d(dim * 4, dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


class SeqNet(nn.Module):
    def __init__(self, dim: int = 256, num_blocks: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([ConvActNorm1d(dim) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class BSNet(nn.Module):
    """Dual-axis Band-Split block (Roformer across bands + 3x ConvNeXt across time)."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.band_net = Roformer(dim)
        self.seq_net = SeqNet(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, nband, c, t = x.shape
        band_in = x.permute(0, 3, 2, 1).reshape(b * t, c, nband)
        band_out = self.band_net(band_in).reshape(b, t, c, nband).permute(0, 3, 2, 1)

        seq_in = band_out.reshape(b * nband, c, t)
        seq_out = self.seq_net(seq_in).reshape(b, nband, c, t)
        return seq_out


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


def _deterministic_stft_gaussian(
    shape: tuple[int, int, int],
    *,
    frame_offset: int,
    stream_id: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Globally indexed unit-variance independent complex Gaussian STFT noise.

    Keyed by ``(seed, abs_frame, bin, stream_id)`` via exact unsigned 64-bit SplitMix64
    and Box-Muller transform so overlapping chunks and native Rust share bit-identical noise.
    """
    b, n_freq, n_frames = shape
    frames = np.arange(frame_offset, frame_offset + n_frames, dtype=np.uint64)[None, None, :]
    bins = np.arange(n_freq, dtype=np.uint64)[None, :, None]
    if isinstance(seed, (list, tuple)):
        if len(seed) != b:
            raise ValueError(f"Per-item seed list length {len(seed)} != batch size {b}")
        batch_ids = np.zeros((b, 1, 1), dtype=np.uint64)
        seed_arr = np.asarray([int(s) & 0xFFFFFFFFFFFFFFFF for s in seed], dtype=np.uint64)[:, None, None]
    else:
        batch_ids = np.arange(b, dtype=np.uint64)[:, None, None]
        seed_arr = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)

    with np.errstate(over="ignore"):
        key = (
            (batch_ids * np.uint64(0x9E3779B97F4A7C15))
            ^ (bins * np.uint64(0xBF58476D1CE4E5B9))
            ^ (frames * np.uint64(0x94D049BB133111EB))
            ^ (np.uint64(stream_id & 0xFFFFFFFFFFFFFFFF) * np.uint64(0x517CC1B727220A95))
            ^ (seed_arr * np.uint64(0x2545F4914F6CDD1D))
        )

        def _u01(k: np.ndarray, salt: int) -> np.ndarray:
            x = k ^ np.uint64(salt)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x = x ^ (x >> np.uint64(31))
            u = ((x >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / float(1 << 53))
            return np.clip(u, 1e-12, 1.0 - 1e-12)

        u1 = _u01(key, 0x13579BDF2468ACE1)
        u2 = _u01(key, 0x2468ACE113579BDF)
        r = np.sqrt(-2.0 * np.log(u1))
        theta = (2.0 * math.pi) * u2
        re = torch.from_numpy((r * np.cos(theta)).astype(np.float32)).to(device=device)
        im = torch.from_numpy((r * np.sin(theta)).astype(np.float32)).to(device=device)
    return re, im


class EquivSideBranch(nn.Module):
    """Bias-free strictly odd cross-band Side branch + parameter-free even tonal Side guard."""

    XCORR_BANDS: tuple[tuple[int, int], ...] = (
        (6, 20),
        (20, 40),
        (40, 80),
        (80, 120),
        (120, 149),
        (149, 240),
        (240, 321),
    )
    HF_LO_BIN: int = 160
    HF_HI_BIN: int = 321

    def __init__(self, enc_dim: int = 442, hidden: int = 64):
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.hidden = int(hidden)
        self.n_hf_bins = self.HF_HI_BIN - self.HF_LO_BIN
        in_odd = self.enc_dim * 2 + len(self.XCORR_BANDS) * 2
        in_even = self.enc_dim * 2

        self.ws = nn.Conv1d(in_odd, self.hidden, kernel_size=1, bias=False)
        self.wm = nn.Conv1d(in_even, self.hidden, kernel_size=1, bias=True)
        self.wout = nn.Conv1d(self.hidden, self.n_hf_bins * 2, kernel_size=1, bias=False)

    @staticmethod
    def _avg1d_rep(t: torch.Tensor, k: int) -> torch.Tensor:
        pad = k // 2
        return F.avg_pool1d(F.pad(t, (pad, pad), mode="replicate"), kernel_size=k, stride=1)

    @classmethod
    def compute_tonal_side_gain(cls, spec_m: torch.Tensor, spec_s: torch.Tensor) -> torch.Tensor:
        m_pow = spec_m.real.float().square() + spec_m.imag.float().square()
        s_pow = spec_s.real.float().square() + spec_s.imag.float().square()
        v = m_pow[:, 6:120, :]
        ton = (v[:, :-2, :] + v[:, 1:-1, :] + v[:, 2:, :]).amax(dim=1, keepdim=True) / (
            v.sum(dim=1, keepdim=True) + 1e-6
        )
        smooth = cls._avg1d_rep(ton, 7)
        strength = ((smooth - 0.50) / 0.32).clamp(0.0, 1.0)
        high = m_pow[:, 40:140, :].sum(dim=1, keepdim=True)
        attack = ((high / (cls._avg1d_rep(high, 13) + 1e-6) - 1.6) / 1.2).clamp(0.0, 1.0)
        attack = F.max_pool1d(attack, kernel_size=3, stride=1, padding=1)
        tot = m_pow + s_pow
        top = cls._avg1d_rep(tot[:, 166:240, :].sum(dim=1, keepdim=True), 9)
        bottom = cls._avg1d_rep(tot[:, 40:140, :].sum(dim=1, keepdim=True), 9)
        ratio = 10.0 * torch.log10(top.clamp_min(1e-12) / bottom.clamp_min(1e-8))
        support = ((ratio + 38.0) / 9.0).clamp(0.0, 1.0)
        return 1.0 - 0.5 * cls._avg1d_rep(strength * (1.0 - attack), 5) * support

    def forward(
        self,
        spec_m: torch.Tensor,
        spec_s: torch.Tensor,
        tonal_guard_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_re, m_im = spec_m.real.float(), spec_m.imag.float()
        s_re, s_im = spec_s.real.float(), spec_s.imag.float()

        rms = torch.sqrt(
            (m_re.pow(2) + m_im.pow(2) + s_re.pow(2) + s_im.pow(2)).mean(dim=(1, 2), keepdim=True) + 1e-8
        )
        m_norm = torch.cat([m_re, m_im], dim=1) / rms
        s_norm = torch.cat([s_re, s_im], dim=1) / rms

        xc_feats = []
        for f0, f1 in self.XCORR_BANDS:
            mr, mi = m_re[:, f0:f1, :], m_im[:, f0:f1, :]
            sr_, si_ = s_re[:, f0:f1, :], s_im[:, f0:f1, :]
            m_pow = (mr.pow(2) + mi.pow(2)).sum(dim=1, keepdim=True) + 1e-6
            re_c = (sr_ * mr + si_ * mi).sum(dim=1, keepdim=True) / m_pow
            im_c = (si_ * mr - sr_ * mi).sum(dim=1, keepdim=True) / m_pow
            xc_feats.append(torch.tanh(re_c))
            xc_feats.append(torch.tanh(im_c))

        s_in = torch.cat([s_norm, *xc_feats], dim=1)
        w_dtype = self.ws.weight.dtype
        h_odd = torch.tanh(self.ws(s_in.to(w_dtype)))
        g_even = torch.sigmoid(self.wm(m_norm.to(w_dtype)))
        out_hf = self.wout(h_odd * g_even).float() * rms
        if tonal_guard_mask is not None:
            m_apply = tonal_guard_mask.to(dtype=out_hf.dtype).view(-1, 1, 1)
            if bool((m_apply > 0.0).any().item()):
                t_gain = self.compute_tonal_side_gain(spec_m, spec_s).to(dtype=out_hf.dtype)
                eff_gain = 1.0 + m_apply * (t_gain - 1.0)
                out_hf = out_hf * eff_gain

        b, _, t = out_hf.shape
        ds_re = out_hf.new_zeros((b, self.enc_dim, t))
        ds_im = out_hf.new_zeros((b, self.enc_dim, t))
        ds_re[:, self.HF_LO_BIN : self.HF_HI_BIN, :] = out_hf[:, : self.n_hf_bins, :]
        ds_im[:, self.HF_LO_BIN : self.HF_HI_BIN, :] = out_hf[:, self.n_hf_bins :, :]
        return ds_re, ds_im, out_hf


class Clarion31Stereo(nn.Module):
    """Clarion Upscale 1 (`Clarion31Stereo`, 24.88M trainable params, 44.1 kHz stereo)."""

    def __init__(
        self,
        sr: int = SR,
        win: int = 20,
        feature_dim: int = 256,
        layer: int = 8,
        nband: int = 80,
        use_equiv_side_branch: bool = True,
        equiv_side_hidden: int = 64,
        use_tonal_side_guard: bool = True,
    ):
        super().__init__()
        self.sr = int(sr)
        self.win = int(sr * win // 1000)
        self.stride = self.win // 2
        self.enc_dim = self.win // 2 + 1
        self.feature_dim = int(feature_dim)
        self.layer = int(layer)
        self.nband = int(nband)
        self.use_equiv_side_branch = bool(use_equiv_side_branch)
        self.equiv_side_hidden = int(equiv_side_hidden)
        self.use_tonal_side_guard = bool(use_tonal_side_guard)

        small_bw = self.enc_dim // nband
        self.band_widths = [small_bw] * (nband - 1) + [self.enc_dim - small_bw * (nband - 1)]

        def _make_bn_list() -> nn.ModuleList:
            return nn.ModuleList(
                [
                    nn.Sequential(
                        RMSNorm1d(bw * 2 + 1),
                        nn.Conv1d(bw * 2 + 1, feature_dim, 1),
                    )
                    for bw in self.band_widths
                ]
            )

        def _make_out_list() -> nn.ModuleList:
            return nn.ModuleList(
                [
                    nn.Sequential(
                        RMSNorm1d(feature_dim),
                        nn.Conv1d(feature_dim, bw * 4, 1),
                    )
                    for bw in self.band_widths
                ]
            )

        self.BN_mid = _make_bn_list()
        self.BN_side = _make_bn_list()
        self.BN_zt_mid = _make_bn_list()
        self.BN_zt_side = _make_bn_list()

        self.time_embed = SinusoidalTimeEmbed(feature_dim)
        self.time_mod = nn.ModuleList([nn.Linear(feature_dim, feature_dim * 2) for _ in range(layer)])
        self.net = nn.ModuleList([BSNet(feature_dim) for _ in range(layer)])

        self.output_mid = _make_out_list()
        self.output_mid_res = _make_out_list()
        self.output_side = _make_out_list()

        self.equiv_side_branch: EquivSideBranch | None = (
            EquivSideBranch(enc_dim=self.enc_dim, hidden=self.equiv_side_hidden)
            if self.use_equiv_side_branch
            else None
        )

        self.gate_norm = RMSNorm1d(feature_dim)
        self.gate_proj = nn.Conv1d(feature_dim, 3, 1)
        self.register_buffer("gate_ramp", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("hann_window", torch.hann_window(self.win), persistent=False)

        freqs = torch.linspace(0.0, sr / 2.0, self.enc_dim)
        keep_ramp = torch.clamp((freqs - 1500.0) / (3500.0 - 1500.0), 0.0, 1.0)
        keep_curve = 1.0 - 0.85 * (0.5 - 0.5 * torch.cos(math.pi * keep_ramp))

        noise_ramp = torch.clamp((freqs - 1400.0) / (3200.0 - 1400.0), 0.0, 1.0)
        pink_tilt = torch.pow(torch.clamp(freqs / 3200.0, min=1.0), -0.42)
        sigma_curve = (0.010 + 0.990 * (0.5 - 0.5 * torch.cos(math.pi * noise_ramp))) * pink_tilt

        self.register_buffer("keep_curve", keep_curve.view(1, self.enc_dim, 1), persistent=False)
        self.register_buffer("sigma_curve", sigma_curve.view(1, self.enc_dim, 1), persistent=False)

        interp = torch.zeros(self.enc_dim, self.nband, dtype=torch.float32)
        centers = []
        f0 = 0
        for bw in self.band_widths:
            centers.append(f0 + 0.5 * (bw - 1))
            f0 += bw
        small_bins = (self.nband - 1) * small_bw
        for f_idx in range(self.enc_dim):
            if f_idx >= small_bins:
                interp[f_idx, self.nband - 1] = 1.0
            elif f_idx <= centers[0]:
                interp[f_idx, 0] = 1.0
            elif f_idx >= centers[self.nband - 2]:
                t_w = (f_idx - centers[self.nband - 2]) / max(small_bins - centers[self.nband - 2], 1e-6)
                t_w = min(max(t_w, 0.0), 1.0)
                interp[f_idx, self.nband - 2] = 1.0 - t_w
                interp[f_idx, self.nband - 1] = t_w
            else:
                bi = int((f_idx - centers[0]) // small_bw)
                bi = min(max(bi, 0), self.nband - 3)
                c0, c1 = centers[bi], centers[bi + 1]
                t_w = (f_idx - c0) / max(c1 - c0, 1e-6)
                interp[f_idx, bi] = 1.0 - t_w
                interp[f_idx, bi + 1] = t_w
        self.register_buffer("band_to_bin_interp", interp, persistent=False)

    def _encode_bands(
        self,
        spec_re: torch.Tensor,
        spec_im: torch.Tensor,
        bn_list: nn.ModuleList,
        *,
        exact_c1_norm: bool,
    ) -> torch.Tensor:
        b, _, t_frames = spec_re.shape
        small_n = self.nband - 1
        small_bw = self.band_widths[0]
        small_bins = small_n * small_bw
        eps = torch.finfo(torch.float32).eps if exact_c1_norm else 1e-6

        r_s = spec_re[:, :small_bins, :].reshape(b, small_n, small_bw, t_frames)
        i_s = spec_im[:, :small_bins, :].reshape(b, small_n, small_bw, t_frames)
        p_s = torch.sqrt(torch.sum(r_s * r_s + i_s * i_s, dim=2, keepdim=True) + eps)
        log_ps = torch.log(p_s) if exact_c1_norm else torch.clamp(torch.log(p_s), min=-12.0, max=6.0)
        sub_s = torch.cat([r_s / p_s, i_s / p_s, log_ps], dim=2)

        bn_norm_w = torch.stack([bn_list[i][0].weight for i in range(small_n)], dim=0)
        bn_conv_w = torch.stack([bn_list[i][1].weight.squeeze(-1) for i in range(small_n)], dim=0)
        bn_conv_b = torch.stack([bn_list[i][1].bias for i in range(small_n)], dim=0)

        rms_s = torch.rsqrt(sub_s.float().pow(2).mean(dim=2, keepdim=True) + 1e-5)
        norm_s = (sub_s.float() * rms_s).to(bn_conv_w.dtype) * bn_norm_w.view(1, small_n, -1, 1)
        feat_s = torch.einsum("knm,bkmt->bknt", bn_conv_w, norm_s) + bn_conv_b.view(1, small_n, -1, 1)

        r_l = spec_re[:, small_bins:, :]
        i_l = spec_im[:, small_bins:, :]
        p_l = torch.sqrt(torch.sum(r_l * r_l + i_l * i_l, dim=1, keepdim=True) + eps)
        log_pl = torch.log(p_l) if exact_c1_norm else torch.clamp(torch.log(p_l), min=-12.0, max=6.0)
        sub_l = torch.cat([r_l / p_l, i_l / p_l, log_pl], dim=1).to(bn_conv_w.dtype)
        feat_l = bn_list[small_n](sub_l).unsqueeze(1)
        return torch.cat([feat_s, feat_l], dim=1)

    def _decode_bands(
        self,
        feat: torch.Tensor,
        out_list: nn.ModuleList,
        t_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = feat.shape[0]
        small_n = self.nband - 1
        small_bw = self.band_widths[0]
        small_bins = small_n * small_bw

        feat_out_s = feat[:, :small_n]
        out_norm_w = torch.stack([out_list[i][0].weight for i in range(small_n)], dim=0)
        out_conv_w = torch.stack([out_list[i][1].weight.squeeze(-1) for i in range(small_n)], dim=0)
        out_conv_b = torch.stack([out_list[i][1].bias for i in range(small_n)], dim=0)

        o_rms = torch.rsqrt(feat_out_s.float().pow(2).mean(dim=2, keepdim=True) + 1e-5)
        o_norm = (feat_out_s.float() * o_rms).to(out_conv_w.dtype) * out_norm_w.view(1, small_n, -1, 1)
        o_proj = torch.einsum("knm,bkmt->bknt", out_conv_w, o_norm) + out_conv_b.view(1, small_n, -1, 1)
        o_glu = F.glu(o_proj, dim=2)
        o_re_s = o_glu[:, :, :small_bw, :].reshape(b, small_bins, t_frames)
        o_im_s = o_glu[:, :, small_bw:, :].reshape(b, small_bins, t_frames)

        o_l = F.glu(out_list[small_n](feat[:, small_n].to(out_conv_w.dtype)), dim=1)
        last_bw = self.band_widths[small_n]
        est_re = torch.cat([o_re_s, o_l[:, :last_bw, :]], dim=1).float()
        est_im = torch.cat([o_im_s, o_l[:, last_bw:, :]], dim=1).float()
        return est_re, est_im

    def _decode_gates(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, c, t = feat.shape
        h = self.gate_norm(feat.reshape(b * k, c, t).to(self.gate_proj.weight.dtype))
        raw = self.gate_proj(h).float().view(b, k, 3, t)

        if t >= 3:
            r_flat = raw.reshape(b * k * 3, 1, t)
            ker = raw.new_tensor([[[0.25, 0.50, 0.25]]])
            raw = F.conv1d(F.pad(r_flat, (1, 1), mode="replicate"), ker).view(b, k, 3, t)

        interp = self.band_to_bin_interp.to(device=raw.device, dtype=torch.float32)
        bins_all = torch.einsum("fk,bkct->bfct", interp, raw)

        ramp = self.gate_ramp.float()
        alpha_m = ramp * torch.sigmoid(bins_all[:, :, 0, :])
        alpha_s = ramp * torch.sigmoid(bins_all[:, :, 1, :])
        g_s = 1.0 + 0.5 * torch.tanh(bins_all[:, :, 2, :])
        return alpha_m, alpha_s, g_s

    @staticmethod
    def _ensure_stereo(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if x.dim() == 2:
            return x.unsqueeze(1).repeat(1, 2, 1), True
        if x.shape[1] == 1:
            return x.repeat(1, 2, 1), True
        return x, False

    @staticmethod
    def apply_output_lr_protection(pred_lr: torch.Tensor, in_lr: torch.Tensor, sr: int = SR) -> torch.Tensor:
        in_f = in_lr.float()
        pred_f = pred_lr.float()
        b, _, n = in_f.shape
        delta = pred_f - in_f

        win_len = max(16, int(round(0.100 * sr)))
        hop_len = max(8, int(round(0.010 * sr)))
        look_hops = 2

        n_hops = max(1, (n + hop_len - 1) // hop_len + 1)
        needed_len = (n_hops - 1) * hop_len + win_len
        pad_l = win_len // 2
        pad_r = max(0, needed_len - n - pad_l)
        sq = F.pad(in_f.pow(2), (pad_l, pad_r), mode="replicate")
        pow_blk = F.avg_pool1d(sq, kernel_size=win_len, stride=hop_len)
        m_len = pow_blk.shape[-1]
        if m_len > 2:
            pow_la = F.max_pool1d(
                F.pad(pow_blk, (0, look_hops), mode="replicate"),
                kernel_size=look_hops + 1,
                stride=1,
            )
        else:
            pow_la = pow_blk

        rms_ch = torch.sqrt(pow_la + 1e-18)
        rms_max = torch.maximum(rms_ch[:, 0:1, :], rms_ch[:, 1:2, :]).clamp(min=1e-9)
        rel_db = 20.0 * torch.log10((rms_ch + 1e-12) / rms_max)
        abs_db = 20.0 * torch.log10(rms_ch + 1e-12)

        act_rel = torch.clamp((rel_db - (-85.0)) / 20.0, 0.0, 1.0)
        act_abs = torch.clamp((abs_db - (-95.0)) / 20.0, 0.0, 1.0)
        act = act_rel * act_abs

        if m_len > 1:
            act_open = F.max_pool1d(F.pad(act, (1, 1), mode="replicate"), kernel_size=3, stride=1)
            ker_rel = act.new_tensor([[[0.10, 0.20, 0.40, 0.20, 0.10]]])
            act_sm = F.conv1d(
                F.pad(act_open.reshape(b * 2, 1, m_len), (2, 2), mode="replicate"),
                ker_rel,
            ).view(b, 2, m_len)
            act = torch.maximum(act, act_sm).clamp(0.0, 1.0)

        pos = torch.arange(n, device=in_f.device, dtype=torch.float32) / float(hop_len)
        idx0 = pos.floor().long().clamp(max=m_len - 1)
        idx1 = (idx0 + 1).clamp(max=m_len - 1)
        frac = (pos - idx0.float()).view(1, 1, n)
        act_smp = act[:, :, idx0] * (1.0 - frac) + act[:, :, idx1] * frac
        out = torch.where(act_smp >= 1.0, pred_f, in_f + act_smp * delta)

        ch_peak = in_f.abs().amax(dim=-1, keepdim=True)
        out = torch.where(ch_peak == 0.0, torch.zeros_like(out), out)

        is_exact_mono = ((in_f[:, 0] - in_f[:, 1]).abs().amax(dim=-1) == 0.0).view(b, 1, 1)
        out_mono = 0.5 * (out[:, 0:1] + out[:, 1:2]).repeat(1, 2, 1)
        out = torch.where(is_exact_mono, out_mono, out)
        return out

    def make_bridge_z0(
        self,
        x_deg: torch.Tensor,
        noise_scale: float = 0.30,
        *,
        frame_offset: int | None = None,
        seed: int = 0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        x_st, was_mono = self._ensure_stereo(x_deg)
        b, _, nsample = x_st.shape
        pad_short = max(0, self.win - nsample + 2)
        if pad_short > 0:
            x_st = F.pad(x_st, (0, pad_short), mode="constant", value=0.0)
        n_work = x_st.shape[-1]
        mid = 0.5 * (x_st[:, 0] + x_st[:, 1]).float()
        side = 0.5 * (x_st[:, 0] - x_st[:, 1]).float()
        win = self.hann_window.to(mid.device)

        spec_m = torch.stft(
            mid, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, return_complex=True
        )
        spec_s = torch.stft(
            side, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, return_complex=True
        )

        def _smooth_env(sp: torch.Tensor) -> torch.Tensor:
            mag = torch.sqrt(sp[:, 4:70, :].real.pow(2) + sp[:, 4:70, :].imag.pow(2) + 1e-10)
            env = mag.mean(dim=1, keepdim=True)
            if env.shape[-1] >= 15:
                env = F.avg_pool1d(F.pad(env, (7, 7), mode="replicate"), kernel_size=15, stride=1)
            return torch.maximum(env, env.mean(dim=-1, keepdim=True) * 0.10)

        env_m = _smooth_env(spec_m).clamp(min=1e-4, max=20.0)
        side_ratio = (side.pow(2).mean(dim=-1) / (mid.pow(2).mean(dim=-1) + 1e-8)).sqrt()
        stereo_gate = torch.clamp((side_ratio - 0.002) / 0.015, 0.0, 1.0).view(b, 1, 1)
        env_s = torch.maximum(_smooth_env(spec_s), env_m * 0.20).clamp(min=1e-5, max=20.0) * stereo_gate

        keep = self.keep_curve.to(mid.device)
        sig_m = self.sigma_curve.to(mid.device) * env_m * noise_scale
        sig_s = self.sigma_curve.to(mid.device) * env_s * noise_scale

        if frame_offset is not None:
            em_re, em_im = _deterministic_stft_gaussian(
                spec_m.shape, frame_offset=frame_offset, stream_id=0, seed=seed, device=mid.device
            )
            es_re, es_im = _deterministic_stft_gaussian(
                spec_s.shape, frame_offset=frame_offset, stream_id=1, seed=seed, device=mid.device
            )
        else:
            em_re = torch.randn(spec_m.real.shape, dtype=spec_m.real.dtype, device=mid.device, generator=generator)
            em_im = torch.randn(spec_m.imag.shape, dtype=spec_m.imag.dtype, device=mid.device, generator=generator)
            es_re = torch.randn(spec_s.real.shape, dtype=spec_s.real.dtype, device=mid.device, generator=generator)
            es_im = torch.randn(spec_s.imag.shape, dtype=spec_s.imag.dtype, device=mid.device, generator=generator)

        z0_m_spec = torch.complex(spec_m.real * keep + em_re * sig_m, spec_m.imag * keep + em_im * sig_m)
        z0_s_spec = torch.complex(spec_s.real * keep + es_re * sig_s, spec_s.imag * keep + es_im * sig_s)

        z0_m = torch.istft(
            z0_m_spec, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, length=n_work
        )[..., :nsample]
        z0_s = torch.istft(
            z0_s_spec, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, length=n_work
        )[..., :nsample]
        z0_st = torch.stack([z0_m + z0_s, z0_m - z0_s], dim=1)
        if was_mono:
            return z0_m.unsqueeze(1) if x_deg.dim() == 3 else z0_m
        return z0_st

    def forward(
        self,
        z_t: torch.Tensor,
        x_cond: torch.Tensor,
        t: torch.Tensor,
        *,
        x_skip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xc_st, was_mono = self._ensure_stereo(x_cond)
        xs_st, _ = self._ensure_stereo(x_skip if x_skip is not None else x_cond)
        z_st, _ = self._ensure_stereo(z_t)
        b, _, nsample = xc_st.shape
        pad_short = max(0, self.win - nsample + 2)
        if pad_short > 0:
            xc_st = F.pad(xc_st, (0, pad_short), mode="constant", value=0.0)
            xs_st_w = F.pad(xs_st, (0, pad_short), mode="constant", value=0.0)
            z_st = F.pad(z_st, (0, pad_short), mode="constant", value=0.0)
        else:
            xs_st_w = xs_st
        n_work = xc_st.shape[-1]
        win = self.hann_window.to(xc_st.device)

        cond_m = 0.5 * (xc_st[:, 0] + xc_st[:, 1]).float()
        cond_s = 0.5 * (xc_st[:, 0] - xc_st[:, 1]).float()
        skip_m = 0.5 * (xs_st_w[:, 0] + xs_st_w[:, 1]).float()
        skip_s = 0.5 * (xs_st_w[:, 0] - xs_st_w[:, 1]).float()
        zt_m = 0.5 * (z_st[:, 0] + z_st[:, 1]).float()
        zt_s = 0.5 * (z_st[:, 0] - z_st[:, 1]).float()

        side_rms = skip_s.pow(2).mean(dim=-1).sqrt()
        mid_rms = skip_m.pow(2).mean(dim=-1).sqrt() + 1e-8
        q_s = torch.clamp(((side_rms / mid_rms) - 0.002) / 0.015, 0.0, 1.0)

        spec_cm = torch.stft(
            cond_m, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, return_complex=True
        )
        spec_cs = torch.stft(
            cond_s, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, return_complex=True
        )
        if x_skip is None:
            spec_sm, spec_ss = spec_cm, spec_cs
        else:
            spec_sm = torch.stft(
                skip_m,
                self.win,
                hop_length=self.stride,
                win_length=self.win,
                window=win,
                center=True,
                return_complex=True,
            )
            spec_ss = torch.stft(
                skip_s,
                self.win,
                hop_length=self.stride,
                win_length=self.win,
                window=win,
                center=True,
                return_complex=True,
            )
        spec_zm = torch.stft(
            zt_m, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, return_complex=True
        )
        spec_zs = torch.stft(
            zt_s, self.win, hop_length=self.stride, win_length=self.win, window=win, center=True, return_complex=True
        )

        qs_feat = q_s.view(b, 1, 1, 1)
        feat_deg = (
            self._encode_bands(spec_cm.real, spec_cm.imag, self.BN_mid, exact_c1_norm=True)
            + self._encode_bands(spec_cs.real, spec_cs.imag, self.BN_side, exact_c1_norm=False)
            * qs_feat.to(self.BN_side[0][1].weight.dtype)
        )
        feat_zt = (
            self._encode_bands(spec_zm.real, spec_zm.imag, self.BN_zt_mid, exact_c1_norm=True)
            + self._encode_bands(spec_zs.real, spec_zs.imag, self.BN_zt_side, exact_c1_norm=False)
            * qs_feat.to(self.BN_zt_side[0][1].weight.dtype)
        )
        feat = feat_deg + feat_zt

        t_emb = self.time_embed(t)
        for layer_idx, bsnet in enumerate(self.net):
            mod = self.time_mod[layer_idx](t_emb).view(b, 1, self.feature_dim * 2, 1)
            scale, shift = mod.chunk(2, dim=2)
            feat = feat * (1.0 + scale.to(feat.dtype)) + shift.to(feat.dtype)
            feat = bsnet(feat)

        t_frames = spec_cm.shape[-1]
        cm_re, cm_im = self._decode_bands(feat, self.output_mid, t_frames)
        drm_re, drm_im = self._decode_bands(feat, self.output_mid_res, t_frames)
        drs_re, drs_im = self._decode_bands(feat, self.output_side, t_frames)
        if self.equiv_side_branch is not None:
            tg_mask = (t.float().reshape(-1) >= 0.45) if self.use_tonal_side_guard else None
            eq_re, eq_im, _ = self.equiv_side_branch(spec_cm, spec_cs, tonal_guard_mask=tg_mask)
            drs_re = drs_re + eq_re
            drs_im = drs_im + eq_im
        alpha_m, alpha_s, g_s = self._decode_gates(feat)

        md_re, md_im = spec_sm.real.float(), spec_sm.imag.float()
        sd_re, sd_im = spec_ss.real.float(), spec_ss.imag.float()

        om_re = md_re + (1.0 - alpha_m) * (cm_re + drm_re - md_re)
        om_im = md_im + (1.0 - alpha_m) * (cm_im + drm_im - md_im)

        qs_spec = q_s.view(b, 1, 1)
        os_re = sd_re + qs_spec * (1.0 - alpha_s) * ((g_s - 1.0) * sd_re + drs_re)
        os_im = sd_im + qs_spec * (1.0 - alpha_s) * ((g_s - 1.0) * sd_im + drs_im)

        out_m = torch.istft(
            torch.complex(om_re, om_im),
            self.win,
            hop_length=self.stride,
            win_length=self.win,
            window=win,
            center=True,
            length=n_work,
        )[..., :nsample]
        out_s = torch.istft(
            torch.complex(os_re, os_im),
            self.win,
            hop_length=self.stride,
            win_length=self.win,
            window=win,
            center=True,
            length=n_work,
        )[..., :nsample]

        out_pre_gate = torch.stack([out_m + out_s, out_m - out_s], dim=1)
        out_gated = self.apply_output_lr_protection(out_pre_gate, xs_st, sr=self.sr)
        if was_mono:
            mg = out_gated[:, 0]
            return mg.unsqueeze(1) if x_cond.dim() == 3 else mg
        return out_gated

    @torch.inference_mode()
    def sample(
        self,
        x_deg: torch.Tensor,
        steps: int = 2,
        noise_scale: float = 0.30,
        *,
        frame_offset: int | None = None,
        seed: int = 0,
        generator: torch.Generator | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        b = x_deg.shape[0]
        dev = x_deg.device
        z = self.make_bridge_z0(
            x_deg, noise_scale=noise_scale, frame_offset=frame_offset, seed=seed, generator=generator
        )
        dt = 1.0 / float(steps)
        x1_pred = z
        use_cuda_amp = dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
        for i in range(steps):
            t_cur = i * dt
            t_vec = torch.full((b,), t_cur, device=dev, dtype=torch.float32)
            if use_cuda_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    pred = self.forward(z, x_deg, t_vec)
            else:
                pred = self.forward(z, x_deg, t_vec)
            x1_pred = torch.clamp(pred, -1.2, 1.2)
            if i < steps - 1:
                alpha = dt / max(1.0 - t_cur, 1e-4)
                z = (1.0 - alpha) * z + alpha * x1_pred
        return torch.clamp(x1_pred, -1.0, 1.0)


@torch.inference_mode()
def enhance_clarion31_stereo(
    model: Clarion31Stereo,
    wav: np.ndarray,
    device: str | torch.device = "cpu",
    steps: int = 2,
    noise_scale: float = 0.30,
    interior_sec: float = 3.0,
    context_sec: float = 0.25,
    fade_ms: float = 20.0,
    seed: int = 0,
    amp_dtype: torch.dtype | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Run chunked inference with overlapping context."""
    model.eval()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    n_total = len(arr)

    hop = model.stride
    interior_n = max(hop, int(round(interior_sec * model.sr / hop)) * hop)
    context_n = max(0, int(round(context_sec * model.sr / hop)) * hop)
    fade_n = max(0, int(round((fade_ms / 1000.0) * model.sr)))
    fade_n = min(fade_n, interior_n // 4)

    if n_total <= interior_n + 2 * context_n:
        x = torch.from_numpy(arr.T.copy()).unsqueeze(0).to(device)
        y = model.sample(
            x,
            steps=steps,
            noise_scale=noise_scale,
            frame_offset=0,
            seed=seed,
            amp_dtype=amp_dtype,
        )
        out = np.clip(y[0].T.cpu().numpy(), -1.0, 1.0).astype(np.float32)
        if on_progress is not None:
            on_progress(1, 1)
        return out

    out_acc = np.zeros((n_total, 2), dtype=np.float64)
    w_acc = np.zeros((n_total, 1), dtype=np.float64)
    step_n = max(hop, interior_n - fade_n)

    # Precompute chunk schedule so progress callbacks report exact totals
    starts: list[int] = []
    pos = 0
    while pos < n_total:
        starts.append(pos)
        if min(n_total, pos + interior_n) >= n_total:
            break
        pos += step_n
    total_chunks = len(starts)

    for chunk_idx, keep_start in enumerate(starts):
        keep_end = min(n_total, keep_start + interior_n)
        win_start = max(0, keep_start - context_n)
        win_start = (win_start // hop) * hop
        win_end = min(n_total, keep_end + context_n)

        chunk = arr[win_start:win_end]
        x = torch.from_numpy(chunk.T.copy()).unsqueeze(0).to(device)
        y = model.sample(
            x,
            steps=steps,
            noise_scale=noise_scale,
            frame_offset=win_start // hop,
            seed=seed,
            amp_dtype=amp_dtype,
        )
        y_np = y[0].T.cpu().numpy().astype(np.float64)

        rel_s = keep_start - win_start
        rel_e = keep_end - win_start
        seg = y_np[rel_s:rel_e]
        seg_len = len(seg)

        w = np.ones((seg_len, 1), dtype=np.float64)
        if keep_start > 0 and fade_n > 0:
            fl = min(fade_n, seg_len)
            w[:fl, 0] *= np.linspace(0.0, 1.0, fl, endpoint=False)
        if keep_end < n_total and fade_n > 0:
            fl = min(fade_n, seg_len)
            w[-fl:, 0] *= np.linspace(1.0, 0.0, fl, endpoint=False)

        out_acc[keep_start:keep_end] += seg * w
        w_acc[keep_start:keep_end] += w
        if on_progress is not None:
            on_progress(chunk_idx + 1, total_chunks)

    out = (out_acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
    if np.max(np.abs(arr[:, 0])) == 0.0:
        out[:, 0] = 0.0
    if np.max(np.abs(arr[:, 1])) == 0.0:
        out[:, 1] = 0.0
    if np.max(np.abs(arr[:, 0] - arr[:, 1])) == 0.0:
        m = 0.5 * (out[:, 0] + out[:, 1])
        out[:, 0], out[:, 1] = m, m
    return np.clip(out, -1.0, 1.0)


class Clarion31RuntimeAdapter(BaseAudioModel):
    """Runtime adapter wrapping a loaded ``Clarion31Stereo`` module."""

    def __init__(
        self,
        module: Clarion31Stereo,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.module = module.eval()
        self._device = device
        self._dtype = dtype
        self.sample_rate = module.sr
        self.channels = 2
        self.hop_length = module.stride

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.module.parameters())

    def enhance_stereo_44k(
        self,
        wav_stereo: np.ndarray,
        *,
        steps: int,
        noise_scale: float,
        chunk_sec: float,
        context_sec: float,
        fade_ms: float,
        seed: int,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        amp_dtype = self._dtype if (self._device.type == "cuda" and self._dtype != torch.float32) else None
        return enhance_clarion31_stereo(
            self.module,
            wav_stereo,
            device=self._device,
            steps=steps,
            noise_scale=noise_scale,
            interior_sec=chunk_sec,
            context_sec=context_sec,
            fade_ms=fade_ms,
            seed=seed,
            amp_dtype=amp_dtype,
            on_progress=on_progress,
        )
