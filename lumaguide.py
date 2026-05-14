"""
LumaGuide — zero-training PQ-domain VAE-grounded W₁ guidance for HDR image
generation with Flux.1.

Single self-contained script. Three ways to specify the target HDR luminance
distribution:

    1. --target regressor                      (caption → text2hist regressor)
    2. --target reference --reference IMG.hdr  (PQ histogram of a reference)
    3. --target manual --manual_hist H.npy     (32-bin float32 array, sums to 1)

Usage:
    python lumaguide.py \\
        --prompt "A neon-lit Tokyo street at midnight, glowing storefronts" \\
        --output_hdr out.hdr \\
        --target regressor --regressor_ckpt regressor.pt

    python lumaguide.py --prompt "<text>" --output_hdr out.hdr \\
        --target reference --reference path/to/ref.hdr

    python lumaguide.py --prompt "<text>" --output_hdr out.hdr \\
        --target manual --manual_hist target.npy

Outputs: linear-cd/m² .hdr + diagnostic EV-ladder PNGs (EV ∈ {-4, 0, +4}).

Author: anonymous (NeurIPS submission). Released under the MIT license.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ── PQ encoding (SMPTE ST.2084) ──────────────────────────────────────────────

PQ_M1, PQ_M2 = 0.1593017578125, 78.84375
PQ_C1, PQ_C2, PQ_C3 = 0.8359375, 18.8515625, 18.6875625


def pq_eotf(v: np.ndarray) -> np.ndarray:
    """PQ code [0,1] → linear cd/m² [0, 10000]."""
    v = np.clip(v, 0.0, 1.0).astype(np.float64)
    vp = np.power(v, 1.0 / PQ_M2)
    return (np.power(np.maximum(vp - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * vp),
                     1.0 / PQ_M1) * 10000.0).astype(np.float32)


def pq_inverse_eotf(nits: np.ndarray) -> np.ndarray:
    """Linear cd/m² → PQ code [0, 1]."""
    y = np.clip(nits.astype(np.float64) / 10000.0, 0.0, 1.0)
    yp = np.power(y, PQ_M1)
    return np.power((PQ_C1 + PQ_C2 * yp) / (1.0 + PQ_C3 * yp),
                    PQ_M2).astype(np.float32)


def bt2020_luminance(rgb: torch.Tensor | np.ndarray):
    """Y = 0.2627 R + 0.6780 G + 0.0593 B (BT.2020 NCL)."""
    if isinstance(rgb, np.ndarray):
        return 0.2627 * rgb[..., 0] + 0.6780 * rgb[..., 1] + 0.0593 * rgb[..., 2]
    if rgb.shape[-1] == 3:
        return 0.2627 * rgb[..., 0] + 0.6780 * rgb[..., 1] + 0.0593 * rgb[..., 2]
    if rgb.shape[-3] == 3:
        return 0.2627 * rgb[..., 0, :, :] + 0.6780 * rgb[..., 1, :, :] + 0.0593 * rgb[..., 2, :, :]
    raise ValueError(f"expected 3-channel RGB, got {tuple(rgb.shape)}")


# ── ACES Filmic + sRGB γ (for diagnostic EV ladder) ──────────────────────────

def _aces_filmic(x: np.ndarray) -> np.ndarray:
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    x = np.maximum(x, 0.0)
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _srgb_gamma(x: np.ndarray) -> np.ndarray:
    a = 0.055
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, 12.92 * x,
                    (1.0 + a) * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - a
                    ).astype(np.float32)


def tonemap_pq_to_srgb(x_pq: np.ndarray, ev: float = 0.0,
                        ref_white_nits: float = 100.0) -> np.ndarray:
    """PQ-coded RGB → ACES Filmic → sRGB γ → uint8 (H, W, 3)."""
    nits = pq_eotf(x_pq)
    scene = (nits / ref_white_nits) * (2.0 ** float(ev))
    sdr = _srgb_gamma(_aces_filmic(scene))
    return (np.clip(sdr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ── HDR file I/O ─────────────────────────────────────────────────────────────

def read_hdr_to_pq(path: str | Path) -> np.ndarray:
    """Load .hdr / .exr in linear cd/m² → PQ code [0,1] (H, W, 3) float32.

    Uses cv2 for .hdr (RGBE-aware) and pyexr for .exr; both preserve the full
    float32 dynamic range. The default imageio plugin silently 8-bit-clamps
    HDR float32 reads — DO NOT USE IT for HDR.
    """
    p = str(path)
    ext = p.lower().rsplit(".", 1)[-1]
    if ext == "exr":
        import pyexr
        nits = pyexr.read(p).astype(np.float32)
    else:
        import cv2
        bgr = cv2.imread(p, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        if bgr is None:
            raise IOError(f"failed to read HDR file: {p}")
        nits = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    if nits.ndim == 2:
        nits = np.stack([nits] * 3, axis=-1)
    if nits.shape[-1] > 3:
        nits = nits[..., :3]
    return pq_inverse_eotf(np.clip(nits, 0.0, None))


def write_hdr(path: str | Path, x_pq: np.ndarray) -> None:
    """Write linear cd/m² .hdr from PQ-coded RGB (H, W, 3)."""
    import imageio
    imageio.imwrite(str(path), pq_eotf(x_pq).astype(np.float32))


# ── soft histogram + W₁ ──────────────────────────────────────────────────────

def soft_histogram(values, n_bins: int = 32, sigma: float | None = None):
    """Differentiable Gaussian-binned histogram over [0,1]."""
    bw = 1.0 / n_bins
    if sigma is None:
        sigma = bw / 2.0
    centers = torch.linspace(bw / 2.0, 1.0 - bw / 2.0, n_bins,
                             device=values.device, dtype=values.dtype)
    v = values.flatten().unsqueeze(-1)
    c = centers.unsqueeze(0)
    H = torch.exp(-0.5 * ((v - c) / sigma) ** 2).sum(dim=0)
    return H / (H.sum() + 1e-12)


def soft_histogram_np(values: np.ndarray, n_bins: int = 32) -> np.ndarray:
    """NumPy version, for computing reference-image targets offline."""
    bw = 1.0 / n_bins
    sigma = bw / 2.0
    centers = (np.arange(n_bins) + 0.5) / n_bins
    v = values.flatten()[:, None]
    c = centers[None, :]
    H = np.exp(-0.5 * ((v - c) / sigma) ** 2).sum(axis=0)
    return (H / max(H.sum(), 1e-12)).astype(np.float32)


def w1_uniform(h_p: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
    """1-D Wasserstein-1: Σ |CDF_p − CDF_q|."""
    return (torch.cumsum(h_p, 0) - torch.cumsum(h_q, 0)).abs().sum()


# ── text2hist regressor (small MLP, frozen at inference) ─────────────────────

CLIP_TEXT_ID = "openai/clip-vit-large-patch14"


class HistRegressor(nn.Module):
    """CLIP text embedding (768-d) → n_bins softmaxed histogram.

    Architecture: in_dim → hidden → hidden → n_bins (two GELU activations).
    `hidden` is a single int — both hidden layers use the same width.
    """

    def __init__(self, in_dim: int = 768, n_bins: int = 32, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_bins),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.net(x), dim=-1)


# ── Target sources ───────────────────────────────────────────────────────────

def target_from_regressor(prompt: str, ckpt_path: str,
                           n_bins: int = 32) -> np.ndarray:
    """Caption → n_bins PQ-luminance histogram via the supplied regressor.

    Always runs CPU-only: the CLIP text encoder + 4-layer MLP take ~200 ms
    on CPU, and keeping them off the GPU avoids competing for memory with
    Flux during the subsequent VAE-backward guidance step (which already
    peaks near 35 GB at 512² on a 40 GB card).
    """
    from transformers import CLIPTextModel, CLIPTokenizer
    state = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    cfg = state["config"]
    if cfg["n_bins"] != n_bins:
        raise SystemExit(f"regressor n_bins={cfg['n_bins']} but you asked {n_bins}")
    model = HistRegressor(
        in_dim=cfg["in_dim"], n_bins=cfg["n_bins"],
        hidden=int(cfg.get("hidden", 256)),
    ).eval()
    model.load_state_dict(state["model_state"])
    tok = CLIPTokenizer.from_pretrained(CLIP_TEXT_ID)
    enc = CLIPTextModel.from_pretrained(CLIP_TEXT_ID).eval()
    with torch.no_grad():
        ids = tok([prompt], padding=True, truncation=True,
                  max_length=77, return_tensors="pt")
        emb = enc(**ids).pooler_output.float()
        return model(emb).numpy()[0].astype(np.float32)


def target_from_reference(reference_path: str, n_bins: int = 32) -> np.ndarray:
    """Compute the PQ-luminance histogram of an existing HDR image."""
    pq_rgb = read_hdr_to_pq(reference_path)
    Y = bt2020_luminance(pq_rgb).astype(np.float32)
    return soft_histogram_np(Y, n_bins=n_bins)


def target_from_manual(manual_path: str, n_bins: int = 32) -> np.ndarray:
    """Load a hand-specified 32-bin float32 .npy that sums to 1."""
    H = np.load(manual_path).astype(np.float32)
    if H.shape != (n_bins,):
        raise SystemExit(f"manual hist shape {H.shape} != ({n_bins},)")
    s = float(H.sum())
    if abs(s - 1.0) > 0.05:
        print(f"  [warn] manual hist sums to {s:.3f}, normalising to 1")
    return (H / max(s, 1e-12)).astype(np.float32)


# ── Flux sampling with VAE-grounded W₁ guidance ──────────────────────────────

def compute_guidance_grad(pipe, z_t: torch.Tensor, sigma_t: float,
                           v_base: torch.Tensor, height: int, width: int,
                           target_hist: torch.Tensor, n_bins: int):
    """Backprop W₁(soft_hist(BT2020(VAE(ẑ_0))), target) through the VAE."""
    z = z_t.detach().clone().requires_grad_(True)
    z0_hat = z - sigma_t * v_base.detach()
    z0_unp = pipe._unpack_latents(z0_hat, height, width, pipe.vae_scale_factor)
    z0_for_vae = (z0_unp / pipe.vae.config.scaling_factor
                  + pipe.vae.config.shift_factor).to(dtype=pipe.vae.dtype)
    x_hat = pipe.vae.decode(z0_for_vae, return_dict=False)[0]
    x_hat = ((x_hat + 1.0) / 2.0).clamp(0.0, 1.0)         # interpret as PQ
    Y = bt2020_luminance(x_hat.float())
    h_out = soft_histogram(Y, n_bins=n_bins)
    energy = w1_uniform(h_out, target_hist)
    return torch.autograd.grad(energy, z)[0], float(energy.detach())


def sample_with_guidance(pipe, prompt: str, target_hist: np.ndarray,
                          height: int = 512, width: int = 512,
                          n_steps: int = 28, cfg_scale: float = 3.5,
                          s0: float = 2000.0, seed: int = 42,
                          schedule: str = "const",
                          device: str = "cuda:0") -> np.ndarray:
    """Run Flux denoising with PQ-domain W₁ guidance. Returns (H, W, 3) PQ-coded."""
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift

    n_bins = int(target_hist.shape[0])
    target_t = torch.tensor(target_hist, device=device, dtype=torch.float32)
    assert torch.isclose(target_t.sum(), torch.tensor(1.0), atol=1e-3), \
        "target histogram must sum to 1"

    # Schedule (constant default; trivial integral_norm=1 since ∫1 dt = 1)
    if schedule == "const":
        sched_fn = lambda t: 1.0
    elif schedule == "late_quad":      # peak at t=0 (clean end of denoising)
        # integral of (1-t)² over [0,1] is 1/3, so divide by 1/3 to normalise
        sched_fn = lambda t: 3.0 * (1.0 - float(t)) ** 2
    elif schedule == "sin":
        # ∫sin(πt) dt over [0,1] = 2/π ≈ 0.6366
        sched_fn = lambda t: math.sin(math.pi * float(t)) * (math.pi / 2.0)
    else:
        raise SystemExit(f"unknown schedule {schedule!r}")

    # Encode prompt
    prompt_embeds, pooled, text_ids = pipe.encode_prompt(
        prompt=prompt, prompt_2=prompt, device=device,
        num_images_per_prompt=1, max_sequence_length=512,
    )

    # Initial latent + scheduler setup
    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_image_ids = pipe.prepare_latents(
        batch_size=1, num_channels_latents=num_channels_latents,
        height=height, width=width,
        dtype=prompt_embeds.dtype, device=device,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    pipe.scheduler.set_timesteps(num_inference_steps=n_steps, device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    guidance_emb = torch.tensor([cfg_scale], device=device,
                                dtype=prompt_embeds.dtype).expand(latents.shape[0])

    for i, t in enumerate(timesteps):
        sigma_now = float(sigmas[i])

        with torch.no_grad():
            v_base = pipe.transformer(
                hidden_states=latents,
                timestep=t.expand(latents.shape[0]).to(latents.dtype) / 1000.0,
                guidance=guidance_emb,
                pooled_projections=pooled,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids, img_ids=latent_image_ids,
                return_dict=False,
            )[0]

        if s0 > 0:
            grad_z, energy = compute_guidance_grad(
                pipe, latents, sigma_now, v_base,
                height=height, width=width,
                target_hist=target_t, n_bins=n_bins,
            )
            v_guided = v_base + (s0 * sched_fn(sigma_now)) * grad_z.to(v_base.dtype)
        else:
            v_guided = v_base
            energy = float("nan")

        latents = pipe.scheduler.step(v_guided, t, latents, return_dict=False)[0]
        if (i + 1) % 5 == 0 or i == len(timesteps) - 1:
            print(f"  step {i+1:>3}/{n_steps}  σ={sigma_now:.3f}  "
                  f"W₁={energy:.4f}", flush=True)

    # Final decode
    with torch.no_grad():
        z0 = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
        z0 = z0 / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
        x = pipe.vae.decode(z0.to(dtype=pipe.vae.dtype), return_dict=False)[0]
        x = ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    return x[0].permute(1, 2, 0).float().cpu().numpy()


# ── output helpers ───────────────────────────────────────────────────────────

def save_ev_ladder(out_dir: Path, x_pq: np.ndarray,
                    evs=(-4.0, 0.0, 4.0), ref_white: float = 100.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ev in evs:
        png = tonemap_pq_to_srgb(x_pq, ev=ev, ref_white_nits=ref_white)
        Image.fromarray(png, "RGB").save(out_dir / f"ev{ev:+.0f}.png")

# ── CLI entry point ──────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="LumaGuide HDR image generation.")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--output_hdr", required=True,
                    help="Output .hdr path (linear cd/m²).")
    ap.add_argument("--target", choices=["regressor", "reference", "manual"],
                    required=True, help="How to obtain the 32-bin target histogram.")
    ap.add_argument("--regressor_ckpt", default="regressor.pt",
                    help="(target=regressor) text2hist checkpoint path.")
    ap.add_argument("--reference", default=None,
                    help="(target=reference) path to reference HDR image (.hdr/.exr).")
    ap.add_argument("--manual_hist", default=None,
                    help="(target=manual) path to 32-element float32 .npy that sums to 1.")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width",  type=int, default=512)
    ap.add_argument("--s0", type=float, default=2000.0,
                    help="W₁ guidance scale (paper default 2000 for Flux).")
    ap.add_argument("--n_steps", type=int, default=28)
    ap.add_argument("--cfg_scale", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--schedule", choices=["const", "late_quad", "sin"], default="const")
    ap.add_argument("--n_bins", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model_id", default="black-forest-labs/FLUX.1-dev")
    args = ap.parse_args()

    if args.target == "regressor" and not Path(args.regressor_ckpt).exists():
        raise SystemExit(f"--regressor_ckpt {args.regressor_ckpt} does not exist")
    if args.target == "reference" and not args.reference:
        raise SystemExit("--target reference requires --reference IMG.hdr")
    if args.target == "manual" and not args.manual_hist:
        raise SystemExit("--target manual requires --manual_hist H.npy")

    # Step 1: target histogram
    print(f"[lumaguide] target = {args.target}")
    if args.target == "regressor":
        target = target_from_regressor(args.prompt, args.regressor_ckpt,
                                        n_bins=args.n_bins)
    elif args.target == "reference":
        target = target_from_reference(args.reference, n_bins=args.n_bins)
    else:
        target = target_from_manual(args.manual_hist, n_bins=args.n_bins)
    cdf = np.cumsum(target)
    centers = (np.arange(args.n_bins) + 0.5) / args.n_bins
    p50 = float(np.interp(0.50, cdf, centers))
    p99 = float(np.interp(0.99, cdf, centers))
    print(f"[lumaguide] target P50_pq={p50:.3f} ({pq_eotf(np.array([p50]))[0]:.1f} cd/m²),  "
          f"P99_pq={p99:.3f} ({pq_eotf(np.array([p99]))[0]:.1f} cd/m²)")

    # Step 2: load Flux + sample
    print(f"[lumaguide] loading {args.model_id} (bf16)…", flush=True)
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16
                                         ).to(args.device)
    pipe.set_progress_bar_config(disable=True)
    # Critical for fitting on 40 GB A100s: gradient checkpointing + tiling
    # on the VAE. The W₁ guidance backward pass through pipe.vae.decode
    # otherwise peaks ≈ 38 GB at 512² and ≈ 60 GB at 1024². With these
    # two enabled we lose ~10% wall-clock @ 512 but stay under the cap.
    try:
        pipe.vae.enable_gradient_checkpointing()
    except Exception as e:
        print(f"[lumaguide] VAE gradient_checkpointing unavailable: {e}", flush=True)
    try:
        pipe.vae.enable_tiling()
    except Exception as e:
        print(f"[lumaguide] VAE tiling unavailable: {e}", flush=True)

    print(f"[lumaguide] sampling {args.height}×{args.width}, s0={args.s0}, "
          f"n_steps={args.n_steps}, schedule={args.schedule}…", flush=True)
    x_pq = sample_with_guidance(
        pipe=pipe, prompt=args.prompt, target_hist=target,
        height=args.height, width=args.width,
        n_steps=args.n_steps, cfg_scale=args.cfg_scale,
        s0=args.s0, seed=args.seed, schedule=args.schedule,
        device=args.device,
    )

    # Step 3: outputs
    out_path = Path(args.output_hdr)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_hdr(out_path, x_pq)

    # Diagnostic stats
    Y_pq = bt2020_luminance(x_pq)
    Y_nits = pq_eotf(Y_pq)
    print(f"[lumaguide] output stats:")
    print(f"  pq_p50  = {np.percentile(Y_pq, 50):.3f}    "
          f"pq_p99  = {np.percentile(Y_pq, 99):.3f}    "
          f"pq_max  = {Y_pq.max():.3f}")
    print(f"  nits_p50 = {np.percentile(Y_nits, 50):.1f}   "
          f"nits_p99 = {np.percentile(Y_nits, 99):.1f}   "
          f"nits_max = {Y_nits.max():.1f}")

    # EV ladder for visual inspection
    save_ev_ladder(out_dir, x_pq)


if __name__ == "__main__":
    main()
