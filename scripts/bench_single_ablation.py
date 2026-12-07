"""Exp B (Revised): Fair 2-stage single-occupancy ablation on identical potential & Python stack.

Completely self-contained and reproducible without any external/unpublished C++ baseline:
  Stage I  (Potential evaluation speedup):
    Exact direct pair-sum + 3D periodic Ewald (`evaluate_molecule_exact`, vectorized NumPy)
    vs. precomputed 3D potential field + smooth-transformed tricubic B-spline
    (`evaluate_molecule_batch`) on the exact same configurations and water lattice.
    Also reports break-even configuration count against field build time.
  Stage II (6D integration sampling speedup on the same 3D field):
    Naive uniform 6D Monte Carlo inside the single-cage ball
    vs. unstratified randomized Sobol QMC
    vs. proposed 2-stage adaptive stratified randomized Sobol QMC (`integrate_cage`),
    measuring standard error SE [kJ/mol] vs. sample count & wall-clock runtime across
    both a roomy cage (CS-II 16-hedron) and a tighter asymmetric cage (TS-I 15-hedron).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from vdwp import physconst as pc
from vdwp.cage import (
    CH4_MT2022,
    build_cage_potential_field,
    build_rigid_molecule,
    extract_cage_environment,
    generate_tip4pice_lattice,
    integrate_cage,
    make_br2_lj,
    make_ch3br_opls,
    make_co2_epm2,
    place_molecule_batch,
)

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "exp_b_fair_ablation.json"
AA3_TO_M3 = 1e-30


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


def uniform_6d_mc(
    field,
    mol,
    n_samples_per_rep: int,
    n_replicates: int = 8,
    temperature: float = 273.15,
    seed: int = 2026,
    batch_size: int = 65536,
) -> dict:
    """Baseline: uniform 6D Monte Carlo inside single-cage COM ball using the same 3D field."""
    t0 = time.perf_counter()
    r_samp = field.half_width_aa - mol.max_site_radius_aa - 0.02
    vol_ball_m3 = (4.0 / 3.0) * math.pi * (r_samp**3) * AA3_TO_M3
    rot_dim = 0 if mol.shape == "monatomic" else (2 if mol.shape == "linear" else 3)
    beta = 1.0 / (pc.NkB * temperature)

    log_z_reps = np.full(n_replicates, -np.inf, dtype=np.float64)
    for r in range(n_replicates):
        rng = np.random.default_rng(seed + r * 9973)
        terms_max = -np.inf
        sum_exp = 0.0
        for start in range(0, n_samples_per_rep, batch_size):
            m = min(batch_size, n_samples_per_rep - start)
            u_r = rng.random(m)
            u_c = 2.0 * rng.random(m) - 1.0
            u_p = 2.0 * math.pi * rng.random(m)
            rad = r_samp * np.cbrt(u_r)
            st = np.sqrt(np.maximum(1.0 - u_c * u_c, 0.0))
            com = np.stack([rad * st * np.cos(u_p), rad * st * np.sin(u_p), rad * u_c], axis=1)
            u_rot = rng.random((m, rot_dim)) if rot_dim > 0 else None
            sc = place_molecule_batch(com, u_rot, mol)
            e = field.evaluate_molecule_batch(sc, mol, order=3)
            fin = np.isfinite(e)
            if not np.any(fin):
                continue
            vals = -beta * e[fin]
            b_max = float(np.max(vals))
            if b_max > terms_max:
                sum_exp = sum_exp * math.exp(terms_max - b_max) if np.isfinite(terms_max) else 0.0
                terms_max = b_max
            sum_exp += float(np.sum(np.exp(vals - terms_max)))
        if np.isfinite(terms_max) and sum_exp > 0.0:
            log_z_reps[r] = math.log(vol_ball_m3) - math.log(n_samples_per_rep) + terms_max + math.log(sum_exp)

    elapsed = time.perf_counter() - t0
    valid = np.isfinite(log_z_reps)
    if not np.any(valid):
        return {"f_kj": float("inf"), "se_kj": float("nan"), "elapsed_s": elapsed, "n_total": n_replicates * n_samples_per_rep}
    lz = log_z_reps[valid]
    lz_max = float(np.max(lz))
    f_mean = -(lz_max + math.log(float(np.mean(np.exp(lz - lz_max))))) / beta
    f_reps = -lz / beta
    se = float(np.std(f_reps, ddof=1) / math.sqrt(f_reps.size)) if f_reps.size > 1 else 0.0
    return {
        "f_kj": f_mean,
        "se_kj": se,
        "elapsed_s": elapsed,
        "n_total": n_replicates * n_samples_per_rep,
    }


def unstratified_sobol_qmc(
    field,
    mol,
    pow2_per_rep: int,
    n_replicates: int = 8,
    temperature: float = 273.15,
    seed: int = 2026,
    batch_size: int = 65536,
) -> dict:
    """Intermediate ablation: randomized Sobol QMC on the bounding cube (no 2-stage stratification)."""
    t0 = time.perf_counter()
    r_samp = field.half_width_aa - mol.max_site_radius_aa - 0.02
    vol_cube_m3 = ((2.0 * r_samp) ** 3) * AA3_TO_M3
    rot_dim = 0 if mol.shape == "monatomic" else (2 if mol.shape == "linear" else 3)
    dim = 3 + rot_dim
    n_per_rep = 1 << pow2_per_rep
    beta = 1.0 / (pc.NkB * temperature)

    log_z_reps = np.full(n_replicates, -np.inf, dtype=np.float64)
    for r in range(n_replicates):
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed + r * 9973)
        u_all = sampler.random_base2(m=pow2_per_rep)
        terms_max = -np.inf
        sum_exp = 0.0
        for start in range(0, n_per_rep, batch_size):
            end = min(start + batch_size, n_per_rep)
            u_ch = u_all[start:end]
            com = (2.0 * u_ch[:, :3] - 1.0) * r_samp
            in_ball = np.sum(com * com, axis=1) <= (r_samp * r_samp)
            if not np.any(in_ball):
                continue
            com_in = com[in_ball]
            u_rot = u_ch[in_ball, 3:] if rot_dim > 0 else None
            sc = place_molecule_batch(com_in, u_rot, mol)
            e = field.evaluate_molecule_batch(sc, mol, order=3)
            fin = np.isfinite(e)
            if not np.any(fin):
                continue
            vals = -beta * e[fin]
            b_max = float(np.max(vals))
            if b_max > terms_max:
                sum_exp = sum_exp * math.exp(terms_max - b_max) if np.isfinite(terms_max) else 0.0
                terms_max = b_max
            sum_exp += float(np.sum(np.exp(vals - terms_max)))
        if np.isfinite(terms_max) and sum_exp > 0.0:
            log_z_reps[r] = math.log(vol_cube_m3) - math.log(n_per_rep) + terms_max + math.log(sum_exp)

    elapsed = time.perf_counter() - t0
    valid = np.isfinite(log_z_reps)
    if not np.any(valid):
        return {"f_kj": float("inf"), "se_kj": float("nan"), "elapsed_s": elapsed, "n_total": n_replicates * n_per_rep}
    lz = log_z_reps[valid]
    lz_max = float(np.max(lz))
    f_mean = -(lz_max + math.log(float(np.mean(np.exp(lz - lz_max))))) / beta
    f_reps = -lz / beta
    se = float(np.std(f_reps, ddof=1) / math.sqrt(f_reps.size)) if f_reps.size > 1 else 0.0
    return {
        "f_kj": f_mean,
        "se_kj": se,
        "elapsed_s": elapsed,
        "n_total": n_replicates * n_per_rep,
    }


def main() -> None:
    T_REF = 273.15
    results: dict = {"T_ref_K": T_REF}

    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    ts1 = generate_tip4pice_lattice("TS1", seed=1)
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    env15 = extract_cage_environment(ts1, ts1.cage_indices(15)[0])

    tb0 = time.perf_counter()
    fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)
    t_build16 = time.perf_counter() - tb0

    tb1 = time.perf_counter()
    fld15 = build_cage_potential_field(env15, spacing_aa=0.10, ewald_alpha=0.36)
    t_build15 = time.perf_counter() - tb1

    results["field_build"] = {
        "CS2_16_h010_s": t_build16,
        "CS2_16_n_grid": fld16.n_grid,
        "CS2_16_n_o_images": int(fld16._o_images.shape[0]),
        "CS2_16_n_q_images": int(fld16._q_pos_images.shape[0]),
        "CS2_16_n_kvecs": int(fld16._k_vecs.shape[0]),
        "TS1_15_h010_s": t_build15,
        "TS1_15_n_grid": fld15.n_grid,
    }
    print(
        f"Field CS2_16 (h=0.10, {fld16.n_grid}^3): build={t_build16:.2f}s "
        f"(O_img={fld16._o_images.shape[0]}, Q_img={fld16._q_pos_images.shape[0]}, k_vecs={fld16._k_vecs.shape[0]})"
    )
    print(f"Field TS1_15 (h=0.10, {fld15.n_grid}^3): build={t_build15:.2f}s")

    # === Stage I: Exact direct+Ewald vs 3D field tricubic B-spline ===
    print("\n=== [Stage I] Potential Evaluation Speedup (Exact Direct+Ewald vs 3D Field B-Spline) ===")
    molecules = [CH4_MT2022, make_br2_lj(), make_co2_epm2(), make_ch3br_opls(), make_thf_cj()]
    rng = np.random.default_rng(2026)
    stage1_rows = []
    for mol in molecules:
        r_max = min(1.5, fld16.half_width_aa - mol.max_site_radius_aa - 0.1)
        rot_dim = 0 if mol.shape == "monatomic" else (2 if mol.shape == "linear" else 3)

        n_exact = 500 if mol.has_charges else 2000
        n_spline = 65536

        com_e = rng.uniform(-r_max / math.sqrt(3), r_max / math.sqrt(3), size=(n_exact, 3))
        rot_e = rng.random((n_exact, rot_dim)) if rot_dim > 0 else None
        sc_e = place_molecule_batch(com_e, rot_e, mol)

        com_s = rng.uniform(-r_max / math.sqrt(3), r_max / math.sqrt(3), size=(n_spline, 3))
        rot_s = rng.random((n_spline, rot_dim)) if rot_dim > 0 else None
        sc_s = place_molecule_batch(com_s, rot_s, mol)

        # Warm-up
        _ = fld16.evaluate_molecule_batch(sc_s[:128], mol, order=3)
        _ = fld16.evaluate_molecule_exact(sc_e[:32], mol)

        te0 = time.perf_counter()
        _ = fld16.evaluate_molecule_exact(sc_e, mol)
        te = time.perf_counter() - te0

        ts0 = time.perf_counter()
        for _rep in range(3):
            _ = fld16.evaluate_molecule_batch(sc_s, mol, order=3)
        ts = (time.perf_counter() - ts0) / 3.0

        us_exact = (te / n_exact) * 1e6
        us_spline = (ts / n_spline) * 1e6
        speedup = us_exact / us_spline
        breakeven_cfgs = t_build16 / ((us_exact - us_spline) * 1e-6)
        t_1m_exact_s = us_exact  # 1e6 configs * us * 1e-6 = us seconds
        t_1m_spline_s = us_spline

        row = {
            "molecule": mol.name,
            "shape": mol.shape,
            "n_sites": mol.n_sites,
            "has_charges": mol.has_charges,
            "us_per_cfg_exact": us_exact,
            "us_per_cfg_spline": us_spline,
            "eval_speedup": speedup,
            "breakeven_configs": breakeven_cfgs,
            "t_1M_exact_s": t_1m_exact_s,
            "t_1M_spline_s": t_1m_spline_s,
        }
        stage1_rows.append(row)
        print(
            f"  {mol.name:11s} (q={str(mol.has_charges):5s}, sites={mol.n_sites}): "
            f"Exact={us_exact:7.1f} us/cfg | Spline={us_spline:5.2f} us/cfg | "
            f"Speedup={speedup:6.0f}x | Break-even={breakeven_cfgs:8.0f} cfgs "
            f"(1M cfgs: {t_1m_exact_s:6.1f}s -> {t_1m_spline_s:4.2f}s)"
        )
    results["stage1_eval_speedup"] = stage1_rows

    # === Stage II: Sampling efficiency on the SAME 3D field ===
    # Compare Uniform 6D MC vs Unstratified Sobol QMC vs Proposed 2-Stage Stratified Sobol QMC
    print("\n=== [Stage II] 6D Sampling Efficiency on Same 3D Field (TS-I 15-hed THF & CH3Br, CS-II 16-hed THF) ===")
    stage2_cases = [
        ("TS1_15_THF", fld15, make_thf_cj()),
        ("TS1_15_CH3Br", fld15, make_ch3br_opls()),
        ("CS2_16_THF", fld16, make_thf_cj()),
    ]
    stage2_out = {}
    for case_name, fld, mol in stage2_cases:
        print(f"\n  --- Case: {case_name} ---")
        mc_rows = []
        qmc_rows = []
        strat_rows = []
        for pow2 in [13, 15, 17, 19]:  # per replicate (x8 reps -> 65k, 262k, 1.05M, 4.19M total)
            n_per_rep = 1 << pow2
            n_tot = 8 * n_per_rep
            r_mc = uniform_6d_mc(fld, mol, n_per_rep, n_replicates=8, temperature=T_REF, seed=2026)
            r_qmc = unstratified_sobol_qmc(fld, mol, pow2, n_replicates=8, temperature=T_REF, seed=2026)
            # For stratified QMC, match total target samples roughly via target_stage2_samples
            h_st = integrate_cage(
                fld,
                mol,
                n_replicates=8,
                target_stage2_samples=n_tot,
                max_stage2_pow2=14,
                seed=2026,
            )
            f_st, se_st = h_st.free_energy(T_REF)
            r_st = {
                "f_kj": f_st,
                "se_kj": se_st,
                "elapsed_s": h_st.elapsed_s,
                "n_total": h_st.n_total_samples,
                "n_active_voxels": h_st.n_active_voxels,
                "n_total_voxels": h_st.n_total_voxels,
            }
            mc_rows.append(r_mc)
            qmc_rows.append(r_qmc)
            strat_rows.append(r_st)
            print(
                f"    N~{n_tot:7d}: "
                f"Unif-MC SE={r_mc['se_kj']:.4f} ({r_mc['elapsed_s']:5.2f}s) | "
                f"Sobol-QMC SE={r_qmc['se_kj']:.4f} ({r_qmc['elapsed_s']:5.2f}s) | "
                f"Strat-QMC SE={r_st['se_kj']:.4f} ({r_st['elapsed_s']:5.2f}s, N={r_st['n_total']}, act={r_st['n_active_voxels']}/{r_st['n_total_voxels']})"
            )
        stage2_out[case_name] = {
            "uniform_mc": mc_rows,
            "unstratified_sobol": qmc_rows,
            "stratified_sobol": strat_rows,
        }
    results["stage2_sampling_ablation"] = stage2_out

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved fair Exp B ablation results to {OUT_JSON}")


if __name__ == "__main__":
    main()
