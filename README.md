# M2026C

Companion repository containing benchmark scripts, numerical datasets, figure-generation routines, and LaTeX manuscript sources for:

> **Fast and Exact Atomistic Cage Free-Energy Integration for van der Waals--Platteeuw Theory**  
> Masakazu Matsumoto (Research Institute for Interdisciplinary Science, Okayama University)

All core algorithms are implemented in the open-source Python library **`vdwp`** (`vdwp.cage` subpackage):
- Repository: https://github.com/vitroid/vdwp
- PyPI: `pip install "vdwp[cage]"`

## Repository Layout

- `scripts/`: Reproducible benchmark experiments and figure script:
  - `bench_field_ablation.py` (Exp A: Ewald $\alpha$-invariance and smooth effective-distance B-spline ablation)
  - `bench_single_ablation.py` (Exp B: two-stage single-occupancy evaluation & 6D stratified Sobol QMC ablation)
  - `bench_proton_disorder.py` (Exp C: $M=16$ proton-disordered cage ensemble variance)
  - `bench_h2_multi.py` (Multiple-occupancy 4-method benchmark for $\mathrm{H_2}$ and $\mathrm{CH_4}$ in CS-II)
  - `bench_h2_isotherm_sh.py` (Exp D: multi-temperature reweighting, CS-II $\mathrm{H_2}$ isotherms, and sH $5^{12}6^8$ $n=1\dots 6$ ladder)
  - `bench_fft_density.py` (Exp E: exact 3D FFT 2-body marginal spatial probability densities)
  - `plot_figures.py` (Generates all 6 publication figures in `figures/`)
- `data/`: Saved JSON / NPZ numerical results from all experiments.
- `figures/`: Vector PDF and 300-DPI PNG figures (`fig1`–`fig6`).
- `manuscript/`: LaTeX sources (`M2026C.tex` in English, `M2026C-ja.tex` in Japanese), BibTeX references (`references.bib`), and compiled PDFs (`M2026C.pdf`, `M2026C-ja.pdf`).

## Reproducing Benchmarks and Figures

```bash
make sync       # Create environment with uv (outside Dropbox)
make bench-all  # Run Exp A through Exp E
make figs       # Regenerate Figures 1-6
make pdf        # Compile English preprint manuscript/M2026C.pdf via pdfLaTeX + BibTeX
make pdf-ja     # Compile Japanese manuscript/M2026C-ja.pdf via LuaLaTeX + BibTeX
```

## License

MIT License (see `LICENSE`).
