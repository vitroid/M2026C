# AGENTS.md — AI-Agent Entry Point for M2026C

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Fast and Accurate Atomistic Cage Free-Energy Integration for van der Waals--Platteeuw Theory* (2026).  
> Preprint: https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013782/v2

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic & automated assertions**: benchmark scripts in `scripts/`, saved JSON/NPZ outputs in `data/`, automated claim & manuscript-sync tests in `tests/test_claims.py`, and the pinned companion library `vdwp` (`vdwp.cage` v0.3.1, GitHub `https://github.com/vitroid/vdwp`, annotated tag `M2026C-v3`, commit `9f327ee`).
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`--`A5`, model provenance, quantitative claims `C1`--`C6`, explicit non-claims `NC1`--`NC4`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical pitfalls, parameter-space limits, internal adversarial peer-review log, and code-vs-LaTeX drift fixes).
4. **Human-readable manuscript renderings**: `manuscript/M2026C-v3.tex` (English canonical v3), `manuscript/M2026C-ja-v3.tex` (Japanese synchronized v3), and their compiled PDFs `manuscript/M2026C-v3.pdf`, `manuscript/M2026C-ja-v3.pdf`. (Legacy initial-preprint sources `manuscript/M2026C.tex` and `manuscript/M2026C-ja.tex` are retained for historical traceability only and correspond to `vdwp` v0.3.0 / tag `M2026C`.)

If any discrepancy is detected between a manuscript and the code/`data/`/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

- Python `>= 3.11` with `numpy`, `scipy`, `matplotlib`, and `vdwp[cage]>=0.3.1` (exact pinned revision: `pip install "vdwp[cage] @ git+https://github.com/vitroid/vdwp.git@M2026C-v3"`).
- Note: `Makefile` sets `UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026C` to keep virtual environments out of synced folders.
- The fast claim-verification suite `tests/test_claims.py` runs in `< 15 s` using standard library + `numpy`/`scipy` + `vdwp.cage` (and gracefully falls back to dataset + manuscript sync checks if `vdwp.cage` is not installed in the active interpreter, though full live numerical verification requires `vdwp[cage]>=0.3.1`).

```bash
# 1. Verify all scientific claims, parameter tables, live solver checks, and EN/JA manuscript sync
python -m unittest discover -s tests -v

# 2. Reproduce all benchmarks (Exp A--F), figures (Figs. 1--6), and EN/JA PDFs
make sync
make bench-all
make figs
make pdf-all
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: Classical rigid-host, rigid-guest vdWP model Hamiltonian (`A1`); exact guest-independent 3D host-field factorization valid for arbitrary combining rules, benchmarked with Lorentz--Berthelot + TIP4P/Ice + 3D Ewald (`A2`); polyhedral wall convex-hull single-cage domain (`A3`); separated-pilot two-stage stratified 6D Sobol QMC with zero selection bias (`A4`); monatomic multiple-occupancy solvers (`A5`).
- **Parameter / data provenance**: Force-field parameters are literature models (`TIP4P/Ice`, `Michels H2`, `TraPPE CH4`, `MT2022 CH4`, `EPM2 CO2`, `5-site THF`) plus hybrid `CH3Br_OPLS` (OPLS charges/LJ combined via LB in benchmarks for cross-guest consistency); high-pressure normal-$\mathrm{H_2}$ fugacities are pre-tabulated from the NIST Leachman (2009) fundamental EOS in `data/h2_leachman2009_fugacity.json`.
- **Explicit non-claims (do NOT over-extrapolate)**:
  - `NC1`: Numerical accuracy is relative to the rigid-host classical vdWP Hamiltonian, not experimental flexible/quantum hydrates.
  - `NC2`: For a single uncharged LJ guest at $h = 0.10\,\text{\AA}$ and $\le 10^6$ configs, field build does not beat direct pair summation end-to-end ($0.6\text{--}1.0\times$).
  - `NC3`: Single-histogram $T_0 = 600\,\mathrm{K}$ IS-Histo ($n=4$ at $100\,\mathrm{K}$) and default $\Delta w_{\mathrm{act}} = 25\,\mathrm{kJ/mol}$ ($T > 350\,\mathrm{K}$) have documented temperature validity limits.
  - `NC4`: SIS replicate SE is unreliable when $\mathrm{ESS} < 1\%$, and current multiple-occupancy solvers are monatomic-only.

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Polyatomic / nonspherical multiple occupancy**: Embed 6D rigid-body field lookups from `vdwp.cage.field` inside the vectorized SIS + MCMC moves in `vdwp.cage.multi_occupancy` to model doubly occupied $\mathrm{CO_2}$, $\mathrm{N_2}$, or mixed $\mathrm{CH_4 + C_2H_6}$ cavities.
2. **Flexible-host & quantum-corrected vdWP phase diagrams**: Couple density-parameterized 3D fields (thermal expansion / guest-induced swelling) and grid-Laplacian 2nd-order Feynman--Hibbs quantum potentials (prototyped in `scripts/bench_physical_sensitivity.py`) directly into `vdwp` phase-equilibrium solvers.
3. **Multi-temperature MBAR / mixture-proposal histograms for cryogenic high loading**: Combine $T_0 = 250\,\mathrm{K}$ and $T_0 = 600\,\mathrm{K}$ proposals in IS-Histo to eliminate the $100\,\mathrm{K}, n=4$ tail-undersampling bias.
4. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
