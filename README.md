# LumaGuide — project page

Single-file static site for https://shreshthsaini.github.io/LumaGuide.

## Files
- `index.html` — the page (Tailwind via CDN, no build step required).
- `static/images/` — page imagery (resized from `LumaGuide-arxiv/figs/`).
- `LumaGuide.pdf` — the rendered preprint (served from the page's "PDF" button).

## Local preview
```
cd LumaGuide-site
python3 -m http.server 8000
# open http://localhost:8000
```

## Deploying to GitHub Pages
1. Create a repo at `github.com/shreshthsaini/LumaGuide` (the repo name must
   match what comes after `shreshthsaini.github.io/` in the URL).
2. Push the contents of this folder to the `main` branch.
3. In repo Settings → Pages, set:
   - **Source:** Deploy from a branch
   - **Branch:** `main` / `/ (root)`
4. The page becomes live at `https://shreshthsaini.github.io/LumaGuide/`.

## TODOs before going live
Search `TODO` in `index.html` and fill in:
- arXiv URL (the `arXiv` pill currently points to `#`).
- Optional: confirm the GitHub `Code` link target (currently
  `https://github.com/shreshthsaini/LumaGuide`).
- BibTeX entry — update the `journal`/`year` if the paper lands somewhere
  other than a 2026 arXiv preprint.

## Optimization tips
- Tailwind is loaded via the play-CDN script; great for prototyping. For
  production, run a static Tailwind build to drop ~50 KB and remove the
  unused-class warning in the console. Not required for GitHub Pages.
- Figures were resized to <= ~1600 px wide and JPEG-compressed where it didn't
  hurt quality. The largest is the method diagram (~1 MB) — re-export as JPEG
  from drawio if you want to drop further.
