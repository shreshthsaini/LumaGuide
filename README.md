<div align="center">

# LumaGuide: Distribution Shaping for Training-Free HDR Generation in Diffusion Models

<p align="center">
  <a href="./LumaGuide.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red?style=flat-square&labelColor=444444" alt="Paper PDF"></a>
  <a href="#"><img src="https://img.shields.io/badge/Paper-arXiv%20(soon)-b31b1b?style=flat-square&labelColor=444444" alt="arXiv coming soon"></a>
  <a href="https://shreshthsaini.github.io/LumaGuide/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square&labelColor=444444" alt="Project Page"></a>
  <a href="#"><img src="https://img.shields.io/badge/Notebook-Colab%20(soon)-F9AB00?style=flat-square&labelColor=444444" alt="Colab coming soon"></a>
</p>

✨ **Under Review at NeurIPS 2026** ✨


**[Bowen Chen](#)<sup>1</sup> ·
[Shreshth Saini](https://shreshthsaini.github.io/)<sup>1</sup> ·
[Balu Adsumilli](#)<sup>2</sup> ·
[Alan C. Bovik](#)<sup>1</sup>**

<sup>1</sup> The University of Texas at Austin &nbsp;&nbsp; <sup>2</sup> Google

</div>

LumaGuide is a **training-free** framework for distribution shaping in pretrained diffusion models. Instead of touching weights, we steer the sampling trajectory to match a target feature distribution via differentiable, energy-based guidance — and instantiate it for HDR generation by shaping luminance in perceptually uniform PQ space.

🚀 **Training-free:** no fine-tuning, no LoRAs, no auxiliary decoders — plug into the sampler  
🎯 **Distribution-level control:** soft PQ-luminance histogram + Wasserstein-1 guidance preserves semantics while reshaping global statistics  
🧩 **Backbone-agnostic:** drop-in across Flux.1, SD3, SDXL — and CogVideoX for video  
🎬 **Zero-shot HDR video:** Temporal Luminance Coherence (TLC) extends the objective to videos without retraining  
🧪 **Flexible targets:** data-driven presets, reference images, or text-driven predictors  

<p align="center">
  <img src="static/images/teaser.jpg" alt="LumaGuide teaser" width="92%">
</p>

## 🔥 News

- **[2026/05/13]** Project page is live: https://shreshthsaini.github.io/LumaGuide/.
- **[2026/05/13]** Paper submitted to NeurIPS 2026.
- **Coming soon** — code, pretrained targets, and a Colab demo. Track progress in the [Roadmap](#-roadmap) below.

> ⚠️ **Code release status:** This repository currently hosts the project page and the paper PDF. The sections below describe the **intended** code layout and CLI — they are previewed here so reviewers and early readers can see what is coming. Commands marked with `# (coming soon)` will not run yet.

## 📋 Roadmap

The release is staged. Items will be checked off as PRs land.

### Code
- [ ] Reference PyTorch implementation (`src/lumaguide/`)
- [ ] Soft differentiable histogram + Wasserstein-1 distance module
- [ ] PQ-space luminance utilities (forward + inverse PQ, OETF/EOTF helpers)
- [ ] Sampler hooks for Flux.1, SD3, SDXL
- [ ] CogVideoX integration with Temporal Luminance Coherence (TLC)
- [ ] Hydra/YAML configs to reproduce all paper results
- [ ] `requirements.txt` / `pyproject.toml` with pinned dependencies
- [ ] `LICENSE` (planned: MIT)

### Demo
- [ ] Minimal `demo.py` — text prompt → HDR image with LumaGuide
- [ ] `notebooks/quickstart.ipynb` walkthrough
- [ ] Colab notebook (free-tier GPU defaults)
- [ ] Hugging Face Space (Gradio)

### Pretrained assets
- [ ] Target HDR luminance histograms (per dataset & scene category)
- [ ] Reference-image conditioning examples
- [ ] Subjective-study stimuli + JOD scores (subject to data licensing)

### Evaluation
- [ ] Scripts for Q-quality, Q-alignment, DR<sub>stops</sub>, JOD
- [ ] Reproduction scripts for Tables 1–3
- [ ] Baseline configs (LEDiff, BracketDiffusion, X2HDR)

### Docs & polish
- [ ] arXiv preprint + canonical citation
- [ ] `docs/method.md` — soft-histogram gradient derivation
- [ ] `CONTRIBUTING.md`
- [ ] Project page: video reel, author profile links

## ⚙️ Environment Setup *(coming soon)*

LumaGuide will be installable with either **Conda** or **uv**. The intended setup mirrors common HDR/diffusion pipelines and targets **PyTorch 2.4+ (CUDA 12.4)**.

### Option 1: Conda

```bash
# (coming soon)
conda create --name lumaguide python=3.10 -y
conda activate lumaguide
pip install -r requirements.txt
```

### Option 2: uv

```bash
# (coming soon)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate
```

## 🧱 Pretrained Backbones

LumaGuide is **training-free** — it requires only a frozen diffusion backbone. The reference implementation will support:

- **Flux.1** — primary backbone in the paper
- **Stable Diffusion 3 (SD3)**
- **SDXL**
- **CogVideoX** — for HDR video generation with TLC

Backbone weights should be downloaded from their official sources and placed under `pretrain/` (full instructions will ship with the code release).

## 📍 Minimal Usage *(API preview)*

The release will expose a small, sampler-level API. The snippet below is a **preview** of the intended interface; it does not run yet.

```python
# (coming soon)
from lumaguide import build_pipeline, load_target_histogram

# Load a frozen diffusion backbone wrapped with LumaGuide hooks
pipe = build_pipeline(backbone="flux.1-dev", device="cuda")

# Target HDR luminance distribution (preset / reference image / text predictor)
target = load_target_histogram(preset="hdr_outdoor")

# Generate with distribution-shaping guidance
image = pipe(
    prompt="a sunset over the ocean, golden highlights, deep shadows",
    target_distribution=target,
    guidance_scale=7.5,          # text CFG
    lumaguide_scale=3.0,         # distribution-shaping strength
    lumaguide_schedule="cosine", # ramp guidance over timesteps
    num_inference_steps=50,
)
image.save("hdr_sunset.png")
```

For HDR video with Temporal Luminance Coherence:

```python
# (coming soon)
from lumaguide import build_video_pipeline

video_pipe = build_video_pipeline(backbone="cogvideox", device="cuda")
video = video_pipe(
    prompt="city traffic at night, glowing streetlights",
    target_distribution=target,
    lumaguide_scale=3.0,
    tlc_scale=1.0,               # Temporal Luminance Coherence
    num_frames=49,
)
```

## 🚀 HDR Image Generation *(preview)*

Reproduce Table 1 (image-level HDR baselines) once the code lands:

```bash
# (coming soon)
python eval_hdr_image.py \
    --backbone flux.1-dev \
    --target hdr_outdoor \
    --lumaguide-scale 3.0 \
    --prompts data/prompts/eval.txt \
    --out runs/lumaguide_flux
```

#### Key arguments (planned)

- `--backbone`: `flux.1-dev`, `sd3`, `sdxl`
- `--target`: histogram preset or path to a reference image
- `--lumaguide-scale`: guidance strength
- `--lumaguide-schedule`: `constant`, `cosine`, `linear`
- `--num-bins`: number of histogram bins (default: 64)
- `--feature-space`: `pq` (default) or `linear`

## 🎬 HDR Video Generation *(preview)*

Reproduce the video reel with Temporal Luminance Coherence:

```bash
# (coming soon)
python eval_hdr_video.py \
    --backbone cogvideox \
    --target hdr_outdoor \
    --lumaguide-scale 3.0 \
    --tlc-scale 1.0 \
    --num-frames 49 \
    --prompts data/prompts/video.txt \
    --out runs/lumaguide_video
```

## 💡 Why LumaGuide Works

LumaGuide rests on two observations about how distribution constraints interact with diffusion sampling.

**(i) Diffusion priors already encode rich semantics; HDR is a *distributional* mismatch.** Pretrained image/video diffusion models reproduce the *statistical biases* of their training data — mostly 8-bit, SDR content. They can generate plausible scenes but cannot reach the dynamic range of real HDR captures. LumaGuide leaves the semantic prior untouched and only constrains *global luminance statistics*, so the model is free to handle structure and content.

<p align="center">
  <img src="static/images/method.png" alt="Method overview" width="90%">
</p>

**(ii) A permutation-invariant target lets the prior do the spatial work.** At every denoising step we compute a *soft, differentiable* PQ-luminance histogram of the Tweedie estimate, take its Wasserstein-1 distance to a target histogram, and back-propagate through the VAE decoder to obtain an additive guidance term on the velocity (or score). Because the histogram is permutation-invariant, LumaGuide only constrains *which* luminances appear and in what proportions — not *where* — which is exactly the part the diffusion prior is bad at.

<p align="center">
  <img src="static/images/compare.jpg" alt="Per-pixel PQ comparison" width="92%">
</p>

The same objective extends to **video** by adding a Temporal Luminance Coherence (TLC) term that penalizes highlight flicker between frames, yielding zero-shot HDR video without retraining the backbone.

## 📊 Results

LumaGuide reshapes generated PQ-luminance distributions toward HDR targets while preserving semantics across Flux.1, SD3, SDXL, and CogVideoX. See the [project page](https://shreshthsaini.github.io/LumaGuide/) and Tables 1–3 in the paper for full quantitative results, including subjective JOD scores against HDR baselines.

## Citation

If you find LumaGuide useful, please cite:

```bibtex
@article{chen2026lumaguide,
  title   = {LumaGuide: Distribution Shaping for Training-Free HDR Generation in Diffusion Models},
  author  = {Chen, Bowen and Saini, Shreshth and Adsumilli, Balu and Bovik, Alan C.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

This work was conducted at the Laboratory for Image and Video Engineering ([LIVE](https://live.ece.utexas.edu/)), The University of Texas at Austin, with support from Google. We thank the authors of the following projects whose ideas and code inform our pipelines:

- [Flux.1](https://github.com/black-forest-labs/flux)
- [Stable Diffusion 3](https://github.com/Stability-AI/sd3-ref) / [SDXL](https://github.com/Stability-AI/generative-models)
- [CogVideoX](https://github.com/THUDM/CogVideo)
- [Diffusers](https://github.com/huggingface/diffusers)

## Contact

For questions about the paper or code-release timeline, please open an issue or reach out to the authors directly.
