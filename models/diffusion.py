"""EDM-style diffusion model adapted from ClimateDiffuse (Karras et al. 2022).

The score network is a U-Net conditioned on y_hat via channel concatenation.
It predicts the *full field* y (not the residual).

Reference: https://github.com/robbiewatt1/ClimateDiffuse
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import silu

from .base_model import BaseDownscalingModel

# ═════════════════════════════════════════════════════════════════════════════
# Low-level building blocks (from EDM / ClimateDiffuse Network.py)
# ═════════════════════════════════════════════════════════════════════════════


def _weight_init(shape, mode, fan_in, fan_out):
    if mode == "xavier_uniform":
        return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == "xavier_normal":
        return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == "kaiming_uniform":
        return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == "kaiming_normal":
        return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f"Invalid init mode '{mode}'")


class _Linear(nn.Module):
    def __init__(self, in_f, out_f, bias=True,
                 init_mode="kaiming_normal", init_weight=1, init_bias=0):
        super().__init__()
        kw = dict(mode=init_mode, fan_in=in_f, fan_out=out_f)
        self.weight = nn.Parameter(_weight_init([out_f, in_f], **kw) * init_weight)
        self.bias = (nn.Parameter(_weight_init([out_f], **kw) * init_bias)
                     if bias else None)

    def forward(self, x):
        x = x @ self.weight.to(x.dtype).t()
        if self.bias is not None:
            x = x.add_(self.bias.to(x.dtype))
        return x


class _Conv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, bias=True, up=False, down=False,
                 resample_filter=None, fused_resample=False,
                 init_mode="kaiming_normal", init_weight=1, init_bias=0):
        assert not (up and down)
        super().__init__()
        if resample_filter is None:
            resample_filter = [1, 1]
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.up, self.down, self.fused_resample = up, down, fused_resample
        kw = dict(mode=init_mode,
                  fan_in=in_ch * kernel * kernel,
                  fan_out=out_ch * kernel * kernel)
        self.weight = (nn.Parameter(_weight_init(
            [out_ch, in_ch, kernel, kernel], **kw) * init_weight)
            if kernel else None)
        self.bias = (nn.Parameter(_weight_init([out_ch], **kw) * init_bias)
                     if kernel and bias else None)
        f = torch.as_tensor(resample_filter, dtype=torch.float32)
        f = f.ger(f).unsqueeze(0).unsqueeze(1) / f.sum().square()
        self.register_buffer("resample_filter", f if up or down else None)

    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = self.resample_filter.to(x.dtype) if self.resample_filter is not None else None
        w_pad = w.shape[-1] // 2 if w is not None else 0
        f_pad = (f.shape[-1] - 1) // 2 if f is not None else 0

        if self.fused_resample and self.up and w is not None:
            x = torch.nn.functional.conv_transpose2d(
                x, f.mul(4).tile([self.in_channels, 1, 1, 1]),
                groups=self.in_channels, stride=2, padding=max(f_pad - w_pad, 0))
            x = torch.nn.functional.conv2d(x, w, padding=max(w_pad - f_pad, 0))
        elif self.fused_resample and self.down and w is not None:
            x = torch.nn.functional.conv2d(x, w, padding=w_pad + f_pad)
            x = torch.nn.functional.conv2d(
                x, f.tile([self.out_channels, 1, 1, 1]),
                groups=self.out_channels, stride=2)
        else:
            if self.up:
                x = torch.nn.functional.conv_transpose2d(
                    x, f.mul(4).tile([self.in_channels, 1, 1, 1]),
                    groups=self.in_channels, stride=2, padding=f_pad)
            if self.down:
                x = torch.nn.functional.conv2d(
                    x, f.tile([self.in_channels, 1, 1, 1]),
                    groups=self.in_channels, stride=2, padding=f_pad)
            if w is not None:
                x = torch.nn.functional.conv2d(x, w, padding=w_pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1))
        return x


class _GroupNorm(nn.Module):
    def __init__(self, num_channels, num_groups=32, min_ch_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_ch_per_group)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        return torch.nn.functional.group_norm(
            x, self.num_groups, self.weight.to(x.dtype),
            self.bias.to(x.dtype), self.eps)


class _AttentionOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k):
        w = torch.einsum(
            "ncq,nck->nqk",
            q.to(torch.float32),
            (k / np.sqrt(k.shape[1])).to(torch.float32),
        ).softmax(dim=2).to(q.dtype)
        ctx.save_for_backward(q, k, w)
        return w

    @staticmethod
    def backward(ctx, dw):
        q, k, w = ctx.saved_tensors
        db = torch._softmax_backward_data(
            grad_output=dw.to(torch.float32),
            output=w.to(torch.float32), dim=2,
            input_dtype=torch.float32)
        dq = (torch.einsum("nck,nqk->ncq", k.float(), db).to(q.dtype)
              / np.sqrt(k.shape[1]))
        dk = (torch.einsum("ncq,nqk->nck", q.float(), db).to(k.dtype)
              / np.sqrt(k.shape[1]))
        return dq, dk


class _UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch, up=False, down=False,
                 attention=False, num_heads=None, ch_per_head=64,
                 dropout=0, skip_scale=1, eps=1e-5,
                 resample_filter=None, resample_proj=False,
                 adaptive_scale=True,
                 init=None, init_zero=None, init_attn=None):
        super().__init__()
        if resample_filter is None:
            resample_filter = [1, 1]
        if init is None:
            init = {}
        if init_zero is None:
            init_zero = dict(init_weight=0)
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.num_heads = (0 if not attention else
                          num_heads if num_heads is not None else
                          out_ch // ch_per_head)
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale

        self.norm0 = _GroupNorm(in_ch, eps=eps)
        self.conv0 = _Conv2d(in_ch, out_ch, 3, up=up, down=down,
                             resample_filter=resample_filter, **init)
        self.affine = _Linear(emb_ch, out_ch * (2 if adaptive_scale else 1), **init)
        self.norm1 = _GroupNorm(out_ch, eps=eps)
        self.conv1 = _Conv2d(out_ch, out_ch, 3, **init_zero)

        self.skip = None
        if out_ch != in_ch or up or down:
            k = 1 if resample_proj or out_ch != in_ch else 0
            self.skip = _Conv2d(in_ch, out_ch, k, up=up, down=down,
                                resample_filter=resample_filter, **init)

        if self.num_heads:
            self.norm2 = _GroupNorm(out_ch, eps=eps)
            self.qkv = _Conv2d(out_ch, out_ch * 3, 1,
                               **(init_attn if init_attn is not None else init))
            self.proj = _Conv2d(out_ch, out_ch, 1, **init_zero)

    def forward(self, x, emb):
        orig = x
        x = self.conv0(silu(self.norm0(x)))
        params = self.affine(emb).unsqueeze(2).unsqueeze(3).to(x.dtype)
        if self.adaptive_scale:
            scale, shift = params.chunk(2, dim=1)
            x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        else:
            x = silu(self.norm1(x.add_(params)))
        x = self.conv1(
            torch.nn.functional.dropout(x, p=self.dropout, training=self.training))
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = (
                self.qkv(self.norm2(x))
                .reshape(x.shape[0] * self.num_heads,
                         x.shape[1] // self.num_heads, 3, -1)
                .unbind(2)
            )
            w = _AttentionOp.apply(q, k)
            a = torch.einsum("nqk,nck->ncq", w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale
        return x


class _PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(0, self.num_channels // 2,
                             dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


# ═════════════════════════════════════════════════════════════════════════════
# Score-network U-Net (EDM backbone)
# ═════════════════════════════════════════════════════════════════════════════

class ScoreUNet(nn.Module):
    """U-Net score network from EDM / ClimateDiffuse."""

    def __init__(self,
                 img_resolution=(512, 512),
                 in_channels=2,
                 out_channels=1,
                 model_channels=128,
                 channel_mult=None,
                 channel_mult_emb=4,
                 num_blocks=2,
                 attn_resolutions=None,
                 dropout=0.10):
        super().__init__()
        if channel_mult is None:
            channel_mult = [1, 2, 3, 4]
        if attn_resolutions is None:
            attn_resolutions = [32, 16, 8]

        emb_channels = model_channels * channel_mult_emb
        init = dict(init_mode="kaiming_uniform",
                    init_weight=np.sqrt(1 / 3), init_bias=np.sqrt(1 / 3))
        init_zero = dict(init_mode="kaiming_uniform", init_weight=0, init_bias=0)
        bkw = dict(emb_ch=emb_channels, ch_per_head=64,
                   dropout=dropout, init=init, init_zero=init_zero)

        self.map_noise = _PositionalEmbedding(model_channels)
        self.map_layer0 = _Linear(model_channels, emb_channels, **init)
        self.map_layer1 = _Linear(emb_channels, emb_channels, **init)

        if not isinstance(img_resolution, (list, tuple)):
            img_resolution = (img_resolution, img_resolution)

        self.enc = nn.ModuleDict()
        cout = in_channels
        for level, mult in enumerate(channel_mult):
            resx = img_resolution[0] >> level
            resy = img_resolution[1] >> level
            if level == 0:
                self.enc[f"{resx}x{resy}_conv"] = _Conv2d(
                    cout, model_channels * mult, 3, **init)
                cout = model_channels * mult
            else:
                self.enc[f"{resx}x{resy}_down"] = _UNetBlock(
                    cout, cout, down=True, **bkw)
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                self.enc[f"{resx}x{resy}_block{idx}"] = _UNetBlock(
                    cin, cout, attention=(resx in attn_resolutions), **bkw)

        skips = [blk.out_channels for blk in self.enc.values()]

        self.dec = nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            resx = img_resolution[0] >> level
            resy = img_resolution[1] >> level
            if level == len(channel_mult) - 1:
                self.dec[f"{resx}x{resy}_in0"] = _UNetBlock(
                    cout, cout, attention=True, **bkw)
                self.dec[f"{resx}x{resy}_in1"] = _UNetBlock(cout, cout, **bkw)
            else:
                self.dec[f"{resx}x{resy}_up"] = _UNetBlock(
                    cout, cout, up=True, **bkw)
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                self.dec[f"{resx}x{resy}_block{idx}"] = _UNetBlock(
                    cin, cout, attention=(resx in attn_resolutions), **bkw)

        self.out_norm = _GroupNorm(cout)
        self.out_conv = _Conv2d(cout, out_channels, 3, **init_zero)

    def forward(self, x, noise_labels):
        emb = self.map_noise(noise_labels)
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        skips = []
        for block in self.enc.values():
            x = block(x, emb) if isinstance(block, _UNetBlock) else block(x)
            skips.append(x)

        for block in self.dec.values():
            if x.shape[1] != block.in_channels:
                x = torch.cat([x, skips.pop()], dim=1)
            x = block(x, emb)

        return self.out_conv(silu(self.out_norm(x)))


# ═════════════════════════════════════════════════════════════════════════════
# EDM Preconditioning wrapper
# ═════════════════════════════════════════════════════════════════════════════

class EDMPrecond(nn.Module):
    """Karras et al. 2022 preconditioning wrapper around the score U-Net.

    Conditioning on y_hat is via channel concatenation to the noisy input.
    """

    def __init__(self, *, img_resolution=(512, 512),
                 cond_channels=1, out_channels=1,
                 sigma_min=0.002, sigma_max=80.0, sigma_data=1.0,
                 **unet_kwargs):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        in_channels = out_channels + cond_channels
        self.model = ScoreUNet(
            img_resolution=img_resolution,
            in_channels=in_channels,
            out_channels=out_channels,
            **unet_kwargs)

    def forward(self, x_noisy, sigma, y_hat):
        """Run the preconditioned denoiser.

        Args:
            x_noisy: (B, C_out, H, W)  noisy sample
            sigma:   (B,) or (B,1,1,1)  noise level
            y_hat:   (B, C_cond, H, W) conditioning image
        """
        sigma = sigma.reshape(-1, 1, 1, 1)
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out  = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in   = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        net_input = torch.cat([c_in * x_noisy, y_hat], dim=1)
        F_x = self.model(net_input, noise_labels=c_noise.flatten())
        D_x = c_skip * x_noisy + c_out * F_x
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


# ═════════════════════════════════════════════════════════════════════════════
# EDM Loss
# ═════════════════════════════════════════════════════════════════════════════

class EDMLoss:
    """Weighted denoising score-matching loss (Karras 2022)."""

    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net: EDMPrecond, y: torch.Tensor,
                 y_hat: torch.Tensor) -> torch.Tensor:
        rnd = torch.randn([y.shape[0], 1, 1, 1], device=y.device)
        sigma = (rnd * self.P_std + self.P_mean).exp()
        weight = ((sigma ** 2 + self.sigma_data ** 2)
                  / (sigma * self.sigma_data) ** 2)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma.squeeze(), y_hat)
        return (weight * (D_yn - y) ** 2).mean()


# ═════════════════════════════════════════════════════════════════════════════
# Public model class
# ═════════════════════════════════════════════════════════════════════════════

class DiffusionModel(BaseDownscalingModel):
    has_own_training_step = False

    def __init__(self, config: dict) -> None:
        super().__init__()
        mc = config["model"]

        self.sigma_min  = mc.get("sigma_min", 0.002)
        self.sigma_max  = mc.get("sigma_max", 80.0)
        self.sigma_data = mc.get("sigma_data", 1.0)
        self.rho        = mc.get("rho", 7)
        self.n_steps    = mc.get("n_sampling_steps", 50)
        self.n_eval     = mc.get("n_eval_samples", 1)

        self.net = EDMPrecond(
            img_resolution=mc.get("img_resolution", (512, 512)),
            cond_channels=mc.get("cond_channels", 1),
            out_channels=mc.get("out_channels", 1),
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            sigma_data=self.sigma_data,
            model_channels=mc.get("model_channels", 128),
            channel_mult=mc.get("channel_mult", [1, 2, 3, 4]),
            num_blocks=mc.get("num_blocks", 2),
            attn_resolutions=mc.get("attn_resolutions", [32, 16, 8]),
            dropout=mc.get("dropout", 0.10),
        )
        self.loss_fn = EDMLoss(sigma_data=self.sigma_data)

    # ── BaseDownscalingModel interface ────────────────────────────────────

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Training forward: returns the scalar EDM loss."""
        return self.loss_fn(self.net, batch["y"], batch["y_hat"])

    def compute_loss(
        self, batch: dict[str, torch.Tensor], pred: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {"total": pred, "edm": pred}

    def get_prediction(
        self, batch: dict[str, torch.Tensor], n_samples: int | None = None,
        return_separate: bool = False,
    ) -> torch.Tensor:
        """Deterministic 2nd-order Heun sampler (EDM Algorithm 1)."""
        if n_samples is None:
            n_samples = self.n_eval

        y_hat = batch["y_hat"]
        B, C, H, W = y_hat.shape
        device = y_hat.device

        preds = []
        for _ in range(n_samples):
            # Standard normal noise, scaled once by t_steps[0] (== sigma_max)
            x = torch.randn(B, 1, H, W, device=device, dtype=torch.float64)

            steps = torch.arange(self.n_steps, dtype=torch.float64, device=device)
            t_steps = (
                self.sigma_max ** (1 / self.rho)
                + steps / (self.n_steps - 1)
                * (self.sigma_min ** (1 / self.rho) - self.sigma_max ** (1 / self.rho))
            ) ** self.rho
            t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

            x = x * t_steps[0]
            for i, (t_cur, t_next) in enumerate(
                zip(t_steps[:-1], t_steps[1:])
            ):
                x_cur = x
                denoised = self.net(
                    x_cur.float(), t_cur.float().expand(B), y_hat
                ).to(torch.float64)
                d_cur = (x_cur - denoised) / t_cur
                x_next = x_cur + (t_next - t_cur) * d_cur

                if i < self.n_steps - 1 and t_next > 0:
                    denoised2 = self.net(
                        x_next.float(), t_next.float().expand(B), y_hat
                    ).to(torch.float64)
                    d_prime = (x_next - denoised2) / t_next
                    x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

                x = x_next
            preds.append(x.float())

        stacked = torch.stack(preds)  # (K, B, 1, H, W)
        if return_separate:
            return stacked
        return stacked.mean(dim=0)
