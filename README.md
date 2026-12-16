# M2026C

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:fc2d0ce927dea5610b9c4bccc38ad083e002f915/)](https://archive.softwareheritage.org/swh:1:rel:fc2d0ce927dea5610b9c4bccc38ad083e002f915;origin=https://github.com/vitroid/M2026C;visit=swh:1:snp:eab43a5e88803759c4660591ee67e6dad8724f07)
[![vdwp SWH](https://archive.softwareheritage.org/badge/swh:1:rel:0b70dec659d6202a7ef1cd7beb98f306a201bf87/)](https://archive.softwareheritage.org/swh:1:rel:0b70dec659d6202a7ef1cd7beb98f306a201bf87;origin=https://github.com/vitroid/vdwp;visit=swh:1:snp:2f8698ccb1af9ee1f022a68a439737e370f79b50)

**Agent-Native Research Artifact** containing benchmark scripts, numerical datasets, figure-generation routines, automated claim-verification tests, and synchronized English/Japanese LaTeX manuscripts for:

> **Fast and Accurate Atomistic Cage Free-Energy Integration for van der Waals--Platteeuw Theory**  
> Masakazu Matsumoto (Research Institute for Interdisciplinary Science, Okayama University)  
> Preprint: https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013782/v2

## Permanent Software Heritage Archive (ISO/IEC 18670 SWHID)

- **`M2026C` (`v3.0` release)**: [`swh:1:rel:fc2d0ce927dea5610b9c4bccc38ad083e002f915`](https://archive.softwareheritage.org/swh:1:rel:fc2d0ce927dea5610b9c4bccc38ad083e002f915;origin=https://github.com/vitroid/M2026C;visit=swh:1:snp:eab43a5e88803759c4660591ee67e6dad8724f07) (commit `swh:1:rev:93933170ecad8139d6329ea62469e80a271b3e13`)
- **Pinned companion library `vdwp` (`v0.3.1` / tag `M2026C-v3`)**: [`swh:1:rel:0b70dec659d6202a7ef1cd7beb98f306a201bf87`](https://archive.softwareheritage.org/swh:1:rel:0b70dec659d6202a7ef1cd7beb98f306a201bf87;origin=https://github.com/vitroid/vdwp;visit=swh:1:snp:2f8698ccb1af9ee1f022a68a439737e370f79b50) (commit `swh:1:rev:9f327ee13380dd23ae397d626cfb1e5ae2371f66`)

All core algorithms are implemented in the open-source Python library **`vdwp`** (`vdwp.cage` subpackage):
- Repository: https://github.com/vitroid/vdwp
- Pinned release for revised manuscript (`v3.0`): `v0.3.1` / annotated git tag `M2026C-v3` (`9f327ee13380dd23ae397d626cfb1e5ae2371f66`)
- Legacy initial preprint (`M2026C.tex`): `v0.3.0` / annotated git tag `M2026C` (`a949e0a5371cc88492113823cdc55a70552641ff`)
- Install pinned revision: `pip install "vdwp[cage] @ git+https://github.com/vitroid/vdwp.git@M2026C-v3"` (or `pip install "vdwp[cage]>=0.3.1"`)

## Agent-Native Research Artifact Structure

Start at [`AGENTS.md`](AGENTS.md) for the **Source-of-Truth Hierarchy** and extension hooks:

- `AGENTS.md`: AI-agent entry point, authority hierarchy, verification commands, and fork/extension hooks.
- `claims.yaml`: Machine-readable assumptions (`A1`--`A5`), model provenance, quantitative claims (`C1`--`C6`), and explicit `non_claims` (`NC1`--`NC4`).
- `EXPLORATION.md`: Negative knowledge, dead ends, numerical pitfalls, fragile regimes, and internal peer-review / drift audit log.
- `tests/test_claims.py`: Automated `unittest` suite verifying `claims.yaml`, `CITATION.cff`, numerical invariants across `data/*.json` (plus live `vdwp.cage` checks), and code-vs-LaTeX synchronization across both English and Japanese manuscripts.
- `CITATION.cff`: CFF 1.2.0 citation metadata (pointing to the ChemRxiv preprint and Software Heritage SWHIDs).
- `.github/ISSUE_TEMPLATE/peer-review.yml`: Structured open peer-review form for human and AI reviewers.

## Repository Layout

- `scripts/`: Reproducible benchmark experiments and figure script:
  - `bench_field_ablation.py` (Exp A: Ewald $\alpha$-invariance, smooth effective-distance B-spline ablation, and corner-mask ablation)
  - `bench_single_ablation.py` (Exp B Stage I: direct + Ewald vs. 3D-field potential evaluation timing)
  - `bench_sampling_and_interp_ablations.py` (Exp A/B extensions: fair $2\times 2$ stratified Sobol ablation, $R=32$ unbiasedness check, high-energy $20\text{--}500\,\mathrm{kJ/mol}$ interpolation residuals, and Ewald $10^{-8}/10^{-6}/10^{-5}$ baseline sensitivity)
  - `bench_proton_disorder.py` (Exp C: $M=16$ proton-disordered cage ensemble variance in CS-II and TS-I)
  - `bench_h2_multi.py` (Exp D: multiple-occupancy 4-method benchmark for $\mathrm{H_2}$ and $\mathrm{CH_4}$ in CS-II)
  - `bench_independent_validation.py` (Exp D/F: analytical 3D harmonic + LJ validation, non-circular Parseval $n=3$ 3D FFT reference, and CS-I $\mathrm{CH_4}$ atomistic vs. all-shell LJD comparison)
  - `bench_h2_isotherm_sh.py` (Exp E: multi-temperature reweighting, CS-II $\mathrm{H_2}$ isotherms with NIST Leachman 2009 EOS and $n_{\max}=5$, and polyhedral sH $5^{12}6^8$ $n=1\dots 6$ ladder)
  - `bench_fft_density.py` (Exp F: noise-free 3D FFT 2-body marginal spatial probability densities)
  - `bench_physical_sensitivity.py` (Exp F: $\pm 1\%$ lattice scaling, $n_{\max}=5$, Leachman vs. Peng--Robinson EOS, 2nd-order Feynman--Hibbs quantum corrections, Ewald supercell finite size, and sH convex-hull vs. sphere / SIS convergence)
  - `plot_figures.py` (Generates all 6 publication figures in `figures/`)
- `data/`: Saved JSON / NPZ numerical datasets and NIST Leachman (2009) normal-$\mathrm{H_2}$ fugacity tables.
- `figures/`: Vector PDF and 300-DPI PNG figures (`fig1`--`fig6`).
- `manuscript/`: Canonical v3 LaTeX sources (`M2026C-v3.tex` in English, `M2026C-ja-v3.tex` in Japanese), BibTeX references (`references.bib`), compiled PDFs (`M2026C-v3.pdf`, `M2026C-ja-v3.pdf`), plus archived v1 initial-preprint sources (`M2026C.tex`, `M2026C-ja.tex`).
- `tests/`: Automated scientific-claim and manuscript-synchronization test suite (`tests/test_claims.py`).

## Verification and Reproduction

```bash
make sync       # Create virtual environment with uv (outside synced folders)
make test       # Run automated claim-verification and EN/JA manuscript-sync tests (< 15 s)
make bench-all  # Run all benchmark experiments (Exp A through Exp F)
make figs       # Regenerate Figures 1--6
make pdf-all    # Compile English (M2026C-v3.pdf) and Japanese (M2026C-ja-v3.pdf) manuscripts
```

## Licensing

Dual-licensed (see [`LICENSE`](LICENSE)):
- **MIT License** for code, scripts, tests, and structured metadata (`scripts/**`, `tests/**`, `claims.yaml`, `CITATION.cff`, `Makefile`, `pyproject.toml`, `.github/**`).
- **CC BY 4.0** for manuscripts, figures, datasets, and prose documentation (`manuscript/**`, `figures/**`, `data/**`, `*.md`).
