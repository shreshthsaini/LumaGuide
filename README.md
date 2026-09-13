<div align="center">

# LumaGuide: Distribution Shaping for Training-Free HDR Generation in Diffusion Models

<p align="center">
  <a href="https://arxiv.org/pdf/2607.26237"><img src="https://img.shields.io/badge/Paper-PDF-red?style=flat-square&labelColor=444444" alt="Paper PDF"></a>
  <a href="https://arxiv.org/abs/2607.26237"><img src="https://img.shields.io/badge/arXiv-2607.26237-b31b1b?style=flat-square&labelColor=444444" alt="arXiv"></a>
  <a href="https://huggingface.co/shreshthsaini/LumaGuide"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffd21e?style=flat-square&labelColor=444444" alt="Hugging Face weights"></a>
  <a href="https://shreshthsaini.github.io/LumaGuide/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square&labelColor=444444" alt="Project Page"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square&labelColor=444444" alt="MIT License"></a>
  <a href="#"><img src="https://img.shields.io/badge/Notebook-Colab%20(soon)-F9AB00?style=flat-square&labelColor=444444" alt="Colab coming soon"></a>
</p>

✨ **Under Review at NeurIPS 2026** ✨


**[Bowen Chen](#)<sup>1</sup> ·
[Shreshth Saini](https://shreshthsaini.github.io/)<sup>1</sup> ·
[Balu Adsumilli](#)<sup>2</sup> ·
[Alan C. Bovik](#)<sup>1</sup>**

<sup>1</sup> The University of Texas at Austin &nbsp;&nbsp; <sup>2</sup> Google

</div>

LumaGuide is a **training-free** framework for distribution shaping in pretrained diffusion models. Instead of touching weights, we steer the sampling trajectory to match a target feature distribution via differentiable, energy-based guidance, and instantiate it for HDR image generation by shaping luminance in perceptually-uniform PQ space.

🚀 **Zero-training:** no fine-tuning, no LoRAs, only a tiny 32-bin text→histogram regressor (~300K params)  
🎯 **PQ-domain, VAE-grounded:** soft histogram + Wasserstein-1 guidance back-propagated through the Flux VAE  
🎛 **Three target modes:** caption-driven regressor, reference HDR image, or a manual 32-bin histogram  
📡 **HDR I/O out of the box:** writes Radiance `.hdr` in linear cd/m² + a diagnostic ACES Filmic EV ladder  
🧩 **Backbone-agnostic in design:** Flux.1-dev shipped today; SD3 / SDXL / CogVideoX on the roadmap  

<p align="center">
  <img src="static/images/teaser.jpg" alt="LumaGuide teaser" width="92%">
</p>

## 🔥 News

- **[2026/09/13]** `regressor.pt` and the test prompts are mirrored on Hugging Face: https://huggingface.co/shreshthsaini/LumaGuide.
- **[2026/08/06]** arXiv preprint is up: https://arxiv.org/abs/2607.26237.
- **[2026/05/14]** Reference inference code, pretrained text→histogram regressor, and 100-prompt test set released. See [Usage](#-usage) below.
- **[2026/05/13]** Project page is live: https://shreshthsaini.github.io/LumaGuide/.
- **[2026/05/13]** Paper submitted to NeurIPS 2026.

## ⚙️ Environment Setup

Tested with **CUDA 12.1, PyTorch 2.4, Python 3.10/3.11/3.13** on a single A100 (40 / 80 GB). The script needs ≈ **30 GB VRAM at 512²** (the W₁ backward through the VAE adds ≈ 6 GB peak over vanilla Flux inference); **1024²** needs ≈ 60 GB.

```bash
python -m venv lumaguide-env
source lumaguide-env/bin/activate
pip install -r requirements.txt
```

You will also need:

- **Flux.1-dev**: downloaded automatically from Hugging Face on first run (~24 GB). Run `huggingface-cli login` if you don't already have gated-model access.
- **`regressor.pt`**: the pretrained text→histogram regressor (~1.1 MB) is bundled in this repo and is the default for `--target regressor`.

## 🚀 Usage

`lumaguide.py` is a single self-contained inference script. The target HDR luminance distribution can come from three sources:

| `--target`    | what you provide                          | use case                       |
|---------------|--------------------------------------------|--------------------------------|
| `regressor`   | a pretrained `regressor.pt` + caption     | open-ended text → HDR          |
| `reference`   | a reference `.hdr` / `.exr` image         | match an existing HDR's mood   |
| `manual`      | a 32-element `.npy` array (sums to 1)     | precise user-specified DR      |

### Mode 1: caption-driven (regressor)

```bash
python lumaguide.py \
    --prompt "A hot-air balloon launches at dawn over rolling farmland, the burner flame brilliantly bright against pre-dawn dusk." \
    --output_hdr out/balloon.hdr \
    --target regressor \
    --regressor_ckpt regressor.pt
```

### Mode 2: reference-driven

```bash
python lumaguide.py \
    --prompt "A hot-air balloon launches at dawn over rolling farmland, the burner flame brilliantly bright against pre-dawn dusk." \
    --output_hdr out/balloon_v2.hdr \
    --target reference \
    --reference my_reference.hdr
```

### Mode 3: manually-specified histogram

Construct any 32-bin distribution over PQ codes that sums to 1:

```python
import numpy as np

# Example: low-key (mostly dark, narrow highlight peak around 800 cd/m²)
n = 32
hist = np.zeros(n, dtype=np.float32)
hist[:6]    = np.linspace(2.0, 1.0, 6)   # heavy shadow occupancy
hist[20:24] = 0.5                         # small highlight bump
hist /= hist.sum()
np.save("low_key.npy", hist)
```

```bash
python lumaguide.py \
    --prompt "A hot-air balloon launches at dawn over rolling farmland, the burner flame brilliantly bright against pre-dawn dusk." \
    --output_hdr out/balloon_v3.hdr \
    --target manual --manual_hist low_key.npy
```

### Outputs

For each run the script writes:

- `<output_hdr>`: Radiance `.hdr` in linear cd/m² (BT.2020 RGB primaries)
- `<output_dir>/ev{-2,+0,+2}.png`: diagnostic ACES Filmic + sRGB EV ladder

To view the HDR file: any of the standard tools work: `pfsview`, OCIO-aware DaVinci Resolve, the `pfstools` suite. The EV ladder PNGs let you preview shadow / midtone / highlight content separately on any sRGB display.

## 🎛 Key hyperparameters

| flag                | default   | notes                                                                 |
|---------------------|-----------|-----------------------------------------------------------------------|
| `--s0`              | `2000`    | W₁ guidance scale. `0` = vanilla Flux. Sweet spot 1000–3000 on Flux.  |
| `--n_steps`         | `28`      | scheduler steps. Reducing increases speed but degrades alignment.     |
| `--cfg_scale`       | `3.5`     | distilled-CFG strength for Flux (passed via `guidance_emb`).          |
| `--schedule`        | `const`   | guidance schedule. `late_quad` weights toward the clean stage.        |
| `--n_bins`          | `32`      | histogram resolution. K=32 is the paper's sweet spot.                 |
| `--height/--width`  | `512`     | generation resolution. 512 fits in 30 GB VRAM, 1024 needs ≈ 60 GB.    |
| `--seed`            | `42`      | RNG seed for the initial latent.                                      |
| `--model_id`        | `black-forest-labs/FLUX.1-dev` | HF model id for the Flux backbone.                |

## 📋 Test prompts

`test_prompts.csv` ships the **100 HDR-leaning prompts** used in the paper (512×512 by default). It has the columns `prompt,width,height` and can be batched directly through the script.

## 💡 Why LumaGuide Works

LumaGuide rests on two observations about how distribution constraints interact with diffusion sampling.

**(i) Diffusion priors already encode rich semantics; HDR is a *distributional* mismatch.** Pretrained image / video diffusion models reproduce the *statistical biases* of their training data, mostly 8-bit SDR content. They can generate plausible scenes but cannot reach the dynamic range of real HDR captures. LumaGuide leaves the semantic prior untouched and only constrains *global luminance statistics*, so the model is free to handle structure and content.

<p align="center">
  <img src="static/images/method.png" alt="Method overview" width="90%">
</p>

**(ii) A permutation-invariant target lets the prior do the spatial work.** At every denoising step we compute a *soft, differentiable* PQ-luminance histogram of the Tweedie estimate, take its Wasserstein-1 distance to a target histogram, and back-propagate **through the VAE decoder only** (the transformer is always called under `torch.no_grad()`, which is what makes the method zero-training). Because the histogram is permutation-invariant, LumaGuide only constrains *which* luminances appear and in what proportions, not *where*, which is exactly the part the diffusion prior is bad at.

<p align="center">
  <img src="static/images/compare.jpg" alt="Per-pixel PQ comparison" width="92%">
</p>

The same objective extends to **video** by adding a Temporal Luminance Coherence (TLC) term that penalizes highlight flicker between frames, yielding zero-shot HDR video without retraining the backbone (release pending, see Roadmap).

## 📊 Results

LumaGuide reshapes generated PQ-luminance distributions toward HDR targets while preserving semantics. See the [project page](https://shreshthsaini.github.io/LumaGuide/) and Tables 1–3 in the paper for full quantitative results, including subjective JOD scores against HDR baselines.

## 📋 Roadmap

Shipped today: ✅ &nbsp;&nbsp;Open: ⬜

### Code
- [x] Reference PyTorch implementation (`lumaguide.py`)
- [x] Soft differentiable histogram + Wasserstein-1 distance module
- [x] PQ-space luminance utilities (PQ EOTF / inverse-EOTF, BT.2020 luminance)
- [x] Sampler hooks for **Flux.1-dev**
- [x] HDR I/O (Radiance `.hdr` + `.exr`) and ACES Filmic EV-ladder diagnostics
- [x] `requirements.txt` with pinned minimums
- [x] `LICENSE` (MIT; note Flux.1-dev's own non-commercial license applies)
- [ ] Sampler hooks for SD3 and SDXL
- [ ] CogVideoX integration with Temporal Luminance Coherence (TLC)
- [ ] Hydra / YAML configs to reproduce all paper results

### Pretrained assets
- [x] `regressor.pt`: pretrained text→histogram regressor (32-bin, ~300K params)
- [x] `test_prompts.csv`: 100-prompt HDR test set used in the paper
- [ ] Library of named target presets (`hdr_outdoor`, `low_key`, `neon`, …)
- [ ] Regressor training script + caption ↔ HDR histogram pairs
- [ ] Subjective-study stimuli + JOD scores (subject to data licensing)

### Demo
- [x] Single-prompt CLI demo (`lumaguide.py`)
- [ ] `notebooks/quickstart.ipynb` walkthrough
- [ ] Colab notebook (free-tier GPU defaults)
- [ ] Hugging Face Space (Gradio)

### Evaluation
- [ ] Scripts for Q-quality, Q-alignment, DR<sub>stops</sub>, JOD
- [ ] Reproduction scripts for Tables 1–3
- [ ] Baseline configs (LEDiff, BracketDiffusion, X2HDR)

### Docs & polish
- [x] arXiv preprint + canonical citation
- [ ] `docs/method.md`: soft-histogram gradient derivation
- [ ] `CONTRIBUTING.md`
- [ ] Project page: video reel, author profile links

## Citation

If you find LumaGuide useful, please cite:

```bibtex
@article{chen2026lumaguide,
  title   = {LumaGuide: Distribution Shaping for Training-Free HDR Generation in Diffusion Models},
  author  = {Chen, Bowen and Saini, Shreshth and Adsumilli, Balu and Bovik, Alan C.},
  journal = {arXiv preprint arXiv:2607.26237},
  year    = {2026}
}
```

## Acknowledgements

This work was conducted at the Laboratory for Image and Video Engineering ([LIVE](https://live.ece.utexas.edu/)), The University of Texas at Austin, with support from Google. We thank the authors of the projects our pipeline builds on:

- [Flux.1](https://github.com/black-forest-labs/flux) by Black Forest Labs
- [Diffusers](https://github.com/huggingface/diffusers) by Hugging Face

## License

Released under the [MIT License](./LICENSE). **Flux.1-dev** is governed by Black Forest Labs' own license (non-commercial); comply with both before redistribution.

## Contact

For questions about the paper, code, or roadmap, please open an issue or reach out to the authors directly.
