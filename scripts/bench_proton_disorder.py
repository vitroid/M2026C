"""Exp C: Proton-disorder ensemble convergence across M = 1..16 distinct cages.

Quantifies cage-to-cage configurational free-energy variance (proton disorder) vs.
within-cage QMC statistical error for:
  - Nonpolar spherical/linear: CH4_MT2022, Br2_LJ
  - Quadrupolar / sigma-hole:  CO2_EPM2, Br2_EP
  - Strongly dipolar rigid:    CH3Br_OPLS, THF_CJ
on TIP4P/Ice CS-II 16-hedra (5^12 6^4, M=16 cages) and TS-I 15-hedra (5^12 6^3, M=16 cages).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vdwp.cage import (
    CH4_MT2022,
    build_cage_potential_field,
    build_rigid_molecule,
    combine_cage_histograms,
    extract_cage_environment,
    generate_tip4pice_lattice,
    integrate_cage,
    make_br2_lj,
    make_br2_sigma_hole,
    make_ch3br_opls,
    make_co2_epm2,
)

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "exp_c_proton_disorder.json"


def make_thf_cj():
    return build_rigid_molecule(
        name="THF_CJ",
        sites=[
            ("O", (0.00000, -1.19625, 0.0), 15.99490, 3.06763104, 0.75312002, -0.50),
            ("Ca1", (1.16284, -0.39705, 0.0), 14.02574, 3.98331002, 0.47789215, +0.25),
            ("Cb1", (0.76453, 1.07915, 0.0), 14.02574, 3.98331002, 0.47789215, 0.00),
            ("Cb2", (-0.76453, 1.07915, 0.0), 14.02574, 3.98331002, 0.47789215, 0.00),
            ("Ca2", (-1.16284, -0.39705, 0.0), 14.02574, 3.98331002, 0.47789215, +0.25),
        ],
        symmetry_number=2,
    )


def run_ensemble(structure: str, cage_type: int, n_cages: int, molecules: list, T_ref: float = 273.15) -> dict:
    t0 = time.perf_counter()
    # Collect n_cages independent proton-disordered cage environments across seeds if needed
    envs = []
    seed_cur = 42
    while len(envs) < n_cages:
        lat = generate_tip4pice_lattice(structure, seed=seed_cur)
        for ci in lat.cage_indices(cage_type):
            envs.append(extract_cage_environment(lat, ci))
            if len(envs) >= n_cages:
                break
        seed_cur += 1

    # h = 0.15 AA yields ~1e-3 kJ/mol interpolation accuracy (Exp A), ~100x smaller than proton disorder
    fields = [build_cage_potential_field(env, spacing_aa=0.15, ewald_alpha=0.36) for env in envs]
    t_fields = time.perf_counter() - t0
    print(f"[{structure} {cage_type}-hed] Built {n_cages} fields (h=0.15 AA) in {t_fields:.1f}s")

    mol_results = {}
    for mol in molecules:
        t_m0 = time.perf_counter()
        histos = []
        per_cage_f = []
        per_cage_se = []
        for k, fld in enumerate(fields):
            h = integrate_cage(fld, mol, target_stage2_samples=262_144, seed=1000 + k)
            f_val, se_val = h.free_energy(T_ref)
            histos.append(h)
            per_cage_f.append(f_val)
            per_cage_se.append(se_val)

        f_arr = np.array(per_cage_f, dtype=np.float64)
        se_arr = np.array(per_cage_se, dtype=np.float64)
        running = []
        for m in [1, 2, 4, 8, 16]:
            if m <= n_cages:
                h_comb = combine_cage_histograms(histos[:m])
                f_ens, se_ens = h_comb.free_energy(T_ref)
                running.append(
                    {
                        "M": m,
                        "f_ens_kj": f_ens,
                        "se_ens_kj": se_ens,
                        "arith_mean_kj": float(np.mean(f_arr[:m])),
                        "cage_std_kj": float(np.std(f_arr[:m], ddof=1)) if m > 1 else 0.0,
                    }
                )

        t_m = time.perf_counter() - t_m0
        mol_results[mol.name] = {
            "elapsed_s": t_m,
            "per_cage_f_kj": per_cage_f,
            "per_cage_qmc_se_kj": per_cage_se,
            "cage_std_kj": float(np.std(f_arr, ddof=1)),
            "cage_range_kj": float(np.max(f_arr) - np.min(f_arr)),
            "mean_qmc_se_kj": float(np.mean(se_arr)),
            "running_M": running,
        }
        print(
            f"  {mol.name:11s} ({t_m:5.1f}s): f_ens(M={n_cages})={running[-1]['f_ens_kj']:8.3f} +/- {running[-1]['se_ens_kj']:.3f} | "
            f"cage_std={mol_results[mol.name]['cage_std_kj']:.4f}, range={mol_results[mol.name]['cage_range_kj']:.4f}, "
            f"mean_QMC_SE={mol_results[mol.name]['mean_qmc_se_kj']:.4f} kJ/mol"
        )

    return {
        "structure": structure,
        "cage_type": cage_type,
        "n_cages": n_cages,
        "spacing_aa": 0.15,
        "field_build_total_s": t_fields,
        "molecules": mol_results,
    }


def main() -> None:
    T_REF = 273.15
    molecules = [
        CH4_MT2022,
        make_br2_lj(),
        make_co2_epm2(),
        make_br2_sigma_hole(),
        make_ch3br_opls(),
        make_thf_cj(),
    ]
    results = {
        "T_ref_K": T_REF,
        "CS2_16": run_ensemble("CS2", 16, 16, molecules, T_REF),
        "TS1_15": run_ensemble("TS1", 15, 16, molecules, T_REF),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Exp C results to {OUT_JSON}")


if __name__ == "__main__":
    main()
