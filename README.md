<div align="center">

# LumaGuide: Distribution Shaping for Training-Free HDR Generation in Diffusion Models

[Bowen Chen](#)<sup>1</sup>, &nbsp; [Shreshth Saini](https://shreshthsaini.github.io/)<sup>1</sup>, &nbsp; [Balu Adsumilli](#)<sup>2</sup>, &nbsp; [Alan C. Bovik](#)<sup>1</sup>

<sup>1</sup>The University of Texas at Austin &nbsp;&nbsp;&nbsp; <sup>2</sup>Google

**Under review at NeurIPS 2026**

[Project Page](https://shreshthsaini.github.io/LumaGuide/) &nbsp;·&nbsp;
[Paper (PDF)](./LumaGuide.pdf) &nbsp;·&nbsp;
ArXiv (coming soon) &nbsp;·&nbsp;
[BibTeX](#citation)

<img src="static/images/teaser.jpg" alt="LumaGuide teaser" width="90%"/>

</div>

---

## Overview

LumaGuide is a **training-free** framework for distribution shaping in pretrained diffusion models. Instead of modifying model parameters, it steers the sampling trajectory to match a target feature distribution via differentiable, energy-based guidance.

We instantiate the framework for **HDR generation** by controlling luminance distributions in perceptually uniform PQ space. At every denoising step, LumaGuide computes a differentiable soft histogram of the predicted clean image, minimizes a Wasserstein-1 distance to a target histogram, and back-propagates the gradient through the VAE decoder to shape the sampling velocity. Because the histogram is permutation-invariant, the diffusion prior is free to handle semantics and spatial structure — LumaGuide only constrains the global luminance statistics.

The same objective extends to **video diffusion** (CogVideoX) with a Temporal Luminance Coherence (TLC) term that suppresses highlight flicker across frames.

<div align="center">
  <img src="static/images/method.png" alt="Method overview" width="85%"/>
</div>

## Highlights

- **Training-free.** Plug-in guidance at sampling time; no fine-tuning, no weight updates.
- **Backbone-agnostic.** Drop-in across Flux.1, SD3, SDXL, and CogVideoX.
- **Perceptual feature space.** Soft PQ-luminance histograms + W<sub>1</sub> distance outperform linear-domain and ℓ<sub>2</sub>/KL variants.
- **Flexible targets.** Data-driven presets, reference images, or text-driven predictors.
- **Video extension.** Temporal Luminance Coherence (TLC) for zero-shot HDR video synthesis.

## Repository layout

```
LumaGuide/
├── index.html             # Project page (served via GitHub Pages)
├── static/                # Page assets (teaser, method, results figures)
├── LumaGuide.pdf          # Paper preprint
└── README.md
```

The code release will live in a `src/` (or similarly named) directory — see the TODO list below.

## TODO — repository roadmap

The project page is live. Code, demos, and benchmarks will be added as the paper progresses through review.

### Code release
- [ ] Reference PyTorch implementation of distribution-shaping guidance (`src/lumaguide/`)
- [ ] Soft differentiable histogram + W<sub>1</sub> distance module
- [ ] PQ-space luminance utilities
- [ ] Sampler hooks for Flux.1, SD3, SDXL
- [ ] CogVideoX integration with Temporal Luminance Coherence (TLC)
- [ ] Configuration files (Hydra/YAML) for paper results
- [ ] `requirements.txt` / `environment.yml` and pinned dependency versions
- [ ] `LICENSE` (planned: MIT or Apache-2.0)

### Demo
- [ ] Minimal `demo.py` — single prompt → HDR image with LumaGuide
- [ ] Jupyter notebook walkthrough (`notebooks/quickstart.ipynb`)
- [ ] Hugging Face Spaces / Gradio demo
- [ ] Pre-built Colab notebook with free-tier GPU defaults

### Pretrained assets / data
- [ ] Released target HDR histogram presets (per dataset, per scene category)
- [ ] Reference-image conditioning examples
- [ ] Subjective-study stimuli and JOD scores (release subject to IRB / data licensing)

### Evaluation
- [ ] Evaluation scripts for Q-quality, Q-alignment, DR<sub>stops</sub>, and JOD
- [ ] Scripts to reproduce Tables 1–3 from the paper
- [ ] Baseline configs (LEDiff, BracketDiffusion, X2HDR)

### Docs & polish
- [ ] arXiv submission + link
- [ ] `docs/method.md` with derivation of the soft-histogram gradient
- [ ] `CONTRIBUTING.md`
- [ ] Project page: replace placeholder author links, add video reel

## Local preview of the project page

```bash
git clone https://github.com/shreshthsaini/LumaGuide.git
cd LumaGuide
python3 -m http.server 8000
# open http://localhost:8000
```

## Citation

If you find LumaGuide useful, please consider citing:

```bibtex
@article{chen2026lumaguide,
  title   = {LumaGuide: Distribution Shaping for Training-Free HDR Generation in Diffusion Models},
  author  = {Chen, Bowen and Saini, Shreshth and Adsumilli, Balu and Bovik, Alan C.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

This work was conducted at the Laboratory for Image and Video Engineering ([LIVE](https://live.ece.utexas.edu/)), The University of Texas at Austin, with support from Google.

## Contact

For questions about the paper or code release timeline, please open an issue or reach out to the authors.
