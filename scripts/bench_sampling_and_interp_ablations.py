"""Comprehensive ablation benchmarks addressing sampling, high-energy interpolation, and Ewald baselines.

Produces data/bench_sampling_and_interp_ablations.json covering:
  1. Fair 2x2 Stage-II sampling ablation (Unstratified vs Stratified x PRNG vs Sobol QMC)
     on the identical single-cage cavity domain (with direct ball mapping for unstratified Sobol
     and full pilot-cost accounting for two-stage methods), plus R=32 SE reliability check.
  2. High-energy interpolation accuracy (w in [20, 100] and [100, 500] kJ/mol in TS-I 15-hed,
     plus repulsive CS-I 5^12 cage validation for Br2 and THF against direct+Ewald).
  3. Ewald baseline sensitivity (k_tol = 1e-8, 1e-6, 1e-5 with tuned alpha) and end-to-end
     wall-clock speedups including field-build overhead at h = 0.10 and 0.15 AA.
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
    make_br2_sigma_hole,
    make_ch3br_opls,
    make_co2_epm2,
    place_molecule_batch,
)

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "bench_sampling_and_interp_ablations.json"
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


def unstratified_ball_sample(
    field,
    mol,
    pow2_per_rep: int,
    *,
    use_sobol: bool,
    n_replicates: int = 8,
    temperature: float = 273.15,
    seed: int = 2026,
    batch_size: int = 65536,
) -> dict:
    """Unstratified sampling directly inside the single-cage ball (PRNG or scrambled Sobol)."""
    t0 = time.perf_counter()
    r_samp = field.half_width_aa - mol.max_site_radius_aa - 0.02
    vol_ball_m3 = (4.0 / 3.0) * math.pi * (r_samp**3) * AA3_TO_M3
    rot_dim = 0 if mol.shape == "monatomic" else (2 if mol.shape == "linear" else 3)
    dim = 3 + rot_dim
    n_per_rep = 1 << pow2_per_rep
    beta = 1.0 / (pc.NkB * temperature)

    log_z_reps = np.full(n_replicates, -np.inf, dtype=np.float64)
    for r in range(n_replicates):
        if use_sobol:
            sampler = qmc.Sobol(d=dim, scramble=True, seed=seed + r * 9973)
            u_all = sampler.random_base2(m=pow2_per_rep)
        else:
            rng = np.random.default_rng(seed + r * 9973 + 31)

        terms_max = -np.inf
        sum_exp = 0.0
        for start in range(0, n_per_rep, batch_size):
            end = min(start + batch_size, n_per_rep)
            m = end - start
            u_ch = u_all[start:end] if use_sobol else rng.random((m, dim))
            # Volume-preserving spherical map: u0 -> r^3, u1 -> cos(theta), u2 -> phi
            rad = r_samp * np.cbrt(u_ch[:, 0])
            cos_t = 2.0 * u_ch[:, 1] - 1.0
            sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
            phi = 2.0 * math.pi * u_ch[:, 2]
            com = np.stack([rad * sin_t * np.cos(phi), rad * sin_t * np.sin(phi), rad * cos_t], axis=1)
            u_rot = u_ch[:, 3:] if rot_dim > 0 else None
            sc = place_molecule_batch(com, u_rot, mol)
            e = field.evaluate_molecule_batch(sc, mol, order=3)
            e = np.where(field.is_inside_cavity(com), e, np.inf)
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
            log_z_reps[r] = math.log(vol_ball_m3) - math.log(n_per_rep) + terms_max + math.log(sum_exp)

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
        "f_reps": f_reps.tolist(),
    }


def run_2x2_sampling_ablation(fld15, fld16) -> dict:
    T_REF = 273.15
    cases = [
        ("TS1_15_THF", fld15, make_thf_cj()),
        ("TS1_15_CH3Br", fld15, make_ch3br_opls()),
        ("CS2_16_THF", fld16, make_thf_cj()),
    ]
    out = {}
    for cname, fld, mol in cases:
        print(f"\n--- 2x2 Sampling Ablation: {cname} ---")
        rows = {"unstrat_prng": [], "unstrat_sobol": [], "strat_prng": [], "strat_sobol": []}
        for pow2 in [13, 15, 17, 19]:  # x8 reps -> 65k, 262k, 1.05M, 4.19M
            n_tot = 8 * (1 << pow2)
            r_up = unstratified_ball_sample(fld, mol, pow2, use_sobol=False, n_replicates=8, temperature=T_REF, seed=2026)
            r_us = unstratified_ball_sample(fld, mol, pow2, use_sobol=True, n_replicates=8, temperature=T_REF, seed=2026)

            h_sp = integrate_cage(fld, mol, n_replicates=8, target_stage2_samples=n_tot, max_stage2_pow2=14, use_sobol=False, seed=2026)
            f_sp, se_sp = h_sp.free_energy(T_REF)
            r_sp = {
                "f_kj": f_sp, "se_kj": se_sp, "elapsed_s": h_sp.elapsed_s,
                "n_total": h_sp.n_total_samples, "n_active_voxels": h_sp.n_active_voxels, "n_total_voxels": h_sp.n_total_voxels,
            }

            h_ss = integrate_cage(fld, mol, n_replicates=8, target_stage2_samples=n_tot, max_stage2_pow2=14, use_sobol=True, seed=2026)
            f_ss, se_ss = h_ss.free_energy(T_REF)
            r_ss = {
                "f_kj": f_ss, "se_kj": se_ss, "elapsed_s": h_ss.elapsed_s,
                "n_total": h_ss.n_total_samples, "n_active_voxels": h_ss.n_active_voxels, "n_total_voxels": h_ss.n_total_voxels,
            }

            # Strip per-replicate arrays to keep JSON concise
            r_up_s = {k: v for k, v in r_up.items() if k != "f_reps"}
            r_us_s = {k: v for k, v in r_us.items() if k != "f_reps"}
            rows["unstrat_prng"].append(r_up_s)
            rows["unstrat_sobol"].append(r_us_s)
            rows["strat_prng"].append(r_sp)
            rows["strat_sobol"].append(r_ss)
            print(
                f"  N~{n_tot:7d}: "
                f"Unst-PRNG={r_up_s['se_kj']:.4f}({r_up_s['elapsed_s']:.2f}s) | "
                f"Unst-Sobol={r_us_s['se_kj']:.4f}({r_us_s['elapsed_s']:.2f}s) | "
                f"Strat-PRNG={r_sp['se_kj']:.4f}({r_sp['elapsed_s']:.2f}s, N={r_sp['n_total']}) | "
                f"Strat-Sobol={r_ss['se_kj']:.4f}({r_ss['elapsed_s']:.2f}s, N={r_ss['n_total']})"
            )
        out[cname] = rows

    # R=32 SE reliability & zero-selection-bias check on TS1_15_THF
    print("\n--- R=32 Replicate SE & Unbiasedness Check (TS1_15_THF) ---")
    thf = make_thf_cj()
    h32 = integrate_cage(fld15, thf, n_replicates=32, target_stage2_samples=4_194_304, max_stage2_pow2=13, use_sobol=True, seed=3030)
    f32, se32 = h32.free_energy(T_REF)
    # Split 32 replicates into 4 independent groups of 8 to inspect SE stability
    beta = 1.0 / (pc.NkB * T_REF)
    centers = h32.bin_centers_kj
    rep_f = []
    for r in range(32):
        w = h32.replicate_weights_m3[r]
        pos = w > 0
        t = np.log(w[pos]) - beta * centers[pos]
        tm = float(np.max(t))
        lz = tm + math.log(float(np.sum(np.exp(t - tm))))
        rep_f.append(-lz / beta)
    rep_f_arr = np.array(rep_f)
    group8_f = []
    group8_se = []
    for g in range(4):
        sub = rep_f_arr[g * 8 : (g + 1) * 8]
        group8_f.append(float(np.mean(sub)))
        group8_se.append(float(np.std(sub, ddof=1) / math.sqrt(8)))

    # Also evaluate high-T (500 K) accuracy vs unstratified R=32 reference to check temperature validity
    f32_500, se32_500 = h32.free_energy(500.0)
    u32_500 = unstratified_ball_sample(fld15, thf, 17, use_sobol=False, n_replicates=32, temperature=500.0, seed=4040)
    u32_273 = unstratified_ball_sample(fld15, thf, 17, use_sobol=False, n_replicates=32, temperature=273.15, seed=4041)

    r32_check = {
        "T273_strat_R32": {"f_kj": f32, "se_kj": se32, "n_total": h32.n_total_samples, "elapsed_s": h32.elapsed_s},
        "T273_unstrat_R32": {"f_kj": u32_273["f_kj"], "se_kj": u32_273["se_kj"], "n_total": u32_273["n_total"]},
        "T273_group8_f": group8_f,
        "T273_group8_se": group8_se,
        "T273_empirical_sd_of_8rep_mean": float(np.std(group8_f, ddof=1)),
        "T500_strat_R32": {"f_kj": f32_500, "se_kj": se32_500},
        "T500_unstrat_R32": {"f_kj": u32_500["f_kj"], "se_kj": u32_500["se_kj"]},
    }
    print(f"  273.15 K: Strat(R=32)={f32:.4f}+/-{se32:.4f} vs Unstrat(R=32)={u32_273['f_kj']:.4f}+/-{u32_273['se_kj']:.4f}")
    print(f"  500.00 K: Strat(R=32)={f32_500:.4f}+/-{se32_500:.4f} vs Unstrat(R=32)={u32_500['f_kj']:.4f}+/-{u32_500['se_kj']:.4f}")
    print(f"  R=8 group SEs: {[round(x, 4) for x in group8_se]} (emp SD of 8-rep mean: {r32_check['T273_empirical_sd_of_8rep_mean']:.4f})")
    return {"cases": out, "r32_reliability": r32_check}


def run_high_energy_interpolation_check(env15) -> dict:
    """Validate smooth-transform tricubic B-spline at high repulsive energies (w in [20, 500] kJ/mol)
    and inside sterically repulsive CS-I 5^12 cages (Br2, THF)."""
    print("\n--- High-Energy Interpolation Check (TS-I 15-hed & CS-I 5^12) ---")
    fld15_010 = build_cage_potential_field(env15, spacing_aa=0.10, ewald_alpha=0.36)
    rng = np.random.default_rng(202699)
    mols = [CH4_MT2022, make_br2_lj(), make_co2_epm2(), make_ch3br_opls(), make_thf_cj()]
    high_e_rows = []
    for mol in mols:
        r_max = min(2.4, fld15_010.half_width_aa - mol.max_site_radius_aa - 0.10)
        n_cfg = 2000
        u_r = rng.random(n_cfg)
        u_c = 2.0 * rng.random(n_cfg) - 1.0
        u_p = 2.0 * np.pi * rng.random(n_cfg)
        rad = r_max * np.cbrt(u_r)
        st = np.sqrt(np.maximum(1.0 - u_c * u_c, 0.0))
        com = np.stack([rad * st * np.cos(u_p), rad * st * np.sin(u_p), rad * u_c], axis=1)
        u_rot = None if mol.shape == "monatomic" else rng.random((n_cfg, 2 if mol.shape == "linear" else 3))
        sc = place_molecule_batch(com, u_rot, mol)
        e_ex = fld15_010.evaluate_molecule_exact(sc, mol)
        e_sp = fld15_010.evaluate_molecule_batch(sc, mol, order=3)

        bands = {}
        for bname, lo, hi in [("lt20", -1e9, 20.0), ("20_100", 20.0, 100.0), ("100_500", 100.0, 500.0)]:
            m = np.isfinite(e_ex) & np.isfinite(e_sp) & (e_ex >= lo) & (e_ex < hi)
            if int(np.sum(m)) > 0:
                diff = e_sp[m] - e_ex[m]
                rms = float(np.sqrt(np.mean(diff**2)))
                mx = float(np.max(np.abs(diff)))
                rel_rms = float(np.sqrt(np.mean((diff / np.maximum(np.abs(e_ex[m]), 1.0)) ** 2)))
                bands[bname] = {"n": int(np.sum(m)), "rms_kj": rms, "max_kj": mx, "rel_rms": rel_rms}
            else:
                bands[bname] = {"n": 0}
        high_e_rows.append({"molecule": mol.name, "bands": bands})
        print(f"  TS1-15 {mol.name:10s}: " + " | ".join(
            f"{k}: N={v['n']}, RMS={v.get('rms_kj', float('nan')):.2e} (rel={v.get('rel_rms', float('nan')):.2e})"
            for k, v in bands.items() if v["n"] > 0
        ))

    # Tight repulsive CS-I 5^12 cage check for Br2 and THF
    cs1 = generate_tip4pice_lattice("CS1", seed=1)
    env12 = extract_cage_environment(cs1, cs1.cage_indices(12)[0])
    fld12 = build_cage_potential_field(env12, spacing_aa=0.10, ewald_alpha=0.36)
    tight_rows = []
    for mol in [make_br2_lj(), make_thf_cj()]:
        r_max = fld12.half_width_aa - mol.max_site_radius_aa - 0.05
        n_cfg = 2000
        rad = r_max * np.cbrt(rng.random(n_cfg))
        u_c = 2.0 * rng.random(n_cfg) - 1.0
        u_p = 2.0 * np.pi * rng.random(n_cfg)
        st = np.sqrt(np.maximum(1.0 - u_c * u_c, 0.0))
        com = np.stack([rad * st * np.cos(u_p), rad * st * np.sin(u_p), rad * u_c], axis=1)
        u_rot = rng.random((n_cfg, 2 if mol.shape == "linear" else 3))
        sc = place_molecule_batch(com, u_rot, mol)
        e_sp = fld12.evaluate_molecule_batch(sc, mol, order=3)
        # Focus on the lowest-energy thermally relevant pocket [w_min, w_min + 40 kJ/mol]
        w_min = float(np.min(e_sp[np.isfinite(e_sp)]))
        sel = np.isfinite(e_sp) & (e_sp <= w_min + 40.0)
        sc_sel = sc[sel][:200]
        e_sp_sel = e_sp[sel][:200]
        e_ex_sel = fld12.evaluate_molecule_exact(sc_sel, mol)
        diff = e_sp_sel - e_ex_sel
        rms = float(np.sqrt(np.mean(diff**2)))
        mx = float(np.max(np.abs(diff)))
        rel_rms = float(np.sqrt(np.mean((diff / np.maximum(np.abs(e_ex_sel), 1.0)) ** 2)))
        # Compute f_cfg via integrate_cage
        h_rep = integrate_cage(fld12, mol, target_stage2_samples=524_288, seed=2026)
        f_rep, se_rep = h_rep.free_energy(273.15)
        tight_rows.append({
            "molecule": mol.name,
            "w_min_kj": float(np.min(e_ex_sel)),
            "n_eval": int(sc_sel.shape[0]),
            "rms_kj": rms,
            "max_kj": mx,
            "rel_rms": rel_rms,
            "f_cfg_273K_kj": f_rep,
            "se_kj": se_rep,
        })
        print(
            f"  CS1-12 {mol.name:10s}: w_min={np.min(e_ex_sel):.1f} kJ/mol, N={sc_sel.shape[0]}, "
            f"RMS={rms:.3e} kJ/mol (max={mx:.3e}, rel={rel_rms:.2e}), f_cfg={f_rep:.2f}+/-{se_rep:.2f}"
        )
    return {"ts1_15_energy_bands": high_e_rows, "cs1_12_repulsive_cages": tight_rows}


def run_ewald_baseline_sensitivity(env16) -> dict:
    """Compare 3D-field B-spline vs direct+Ewald across strict (1e-8), standard (1e-6), and coarse (1e-5) Ewald tolerances."""
    print("\n--- Ewald Baseline Sensitivity & End-to-End Speedup (CS-II 16-hed) ---")
    configs = [
        ("strict_1e-8", 0.36, 1e-8, 4.4),
        ("standard_1e-6", 0.30, 1e-6, 3.6),
        ("coarse_1e-5", 0.25, 1e-5, 3.2),
    ]
    thf = make_thf_cj()
    ch3br = make_ch3br_opls()
    co2 = make_co2_epm2()
    rng = np.random.default_rng(777)

    # Measure h=0.10 and h=0.15 field build times
    tb10 = time.perf_counter()
    fld10 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)
    t_build10 = time.perf_counter() - tb10

    tb15 = time.perf_counter()
    fld15 = build_cage_potential_field(env16, spacing_aa=0.15, ewald_alpha=0.36)
    t_build15 = time.perf_counter() - tb15

    # Reference exact energies with strict Ewald for accuracy check
    r_max = 1.5
    sc_ref_map = {}
    e_ref_map = {}
    for mol in [co2, ch3br, thf]:
        rot_dim = 2 if mol.shape == "linear" else 3
        com = rng.uniform(-r_max / math.sqrt(3), r_max / math.sqrt(3), size=(500, 3))
        rot = rng.random((500, rot_dim))
        sc = place_molecule_batch(com, rot, mol)
        sc_ref_map[mol.name] = sc
        e_ref_map[mol.name] = fld10.evaluate_molecule_exact(sc, mol)

    rows = []
    for label, alpha, k_tol, erfc_arg in configs:
        fld_tmp = build_cage_potential_field(
            env16, spacing_aa=0.25, ewald_alpha=alpha, ewald_k_tol=k_tol, ewald_real_erfc_arg=erfc_arg
        )
        n_q = int(fld_tmp._q_pos_images.shape[0])
        n_k = int(fld_tmp._k_vecs.shape[0])
        mol_rows = {}
        for mol in [co2, ch3br, thf]:
            sc = sc_ref_map[mol.name]
            # Warmup
            _ = fld_tmp.evaluate_molecule_exact(sc[:32], mol)
            te0 = time.perf_counter()
            e_dir = fld_tmp.evaluate_molecule_exact(sc, mol)
            te = time.perf_counter() - te0
            us_dir = (te / sc.shape[0]) * 1e6
            # Spline timing on 65536 configs
            rot_dim = 2 if mol.shape == "linear" else 3
            sc_big = place_molecule_batch(
                rng.uniform(-0.8, 0.8, size=(65536, 3)), rng.random((65536, rot_dim)), mol
            )
            _ = fld10.evaluate_molecule_batch(sc_big[:128], mol, order=3)
            ts0 = time.perf_counter()
            _ = fld10.evaluate_molecule_batch(sc_big, mol, order=3)
            us_sp = ((time.perf_counter() - ts0) / 65536) * 1e6

            # Relative electrostatic error vs strict Ewald (excluding constant offset)
            diff = e_dir - e_ref_map[mol.name]
            rms_vs_strict = float(np.sqrt(np.mean((diff - np.mean(diff)) ** 2)))
            t_1m_dir = us_dir  # seconds for 1e6 configs
            t_1m_sp = us_sp
            mol_rows[mol.name] = {
                "us_direct": us_dir,
                "us_spline": us_sp,
                "eval_speedup": us_dir / us_sp,
                "rms_vs_strict_kj": rms_vs_strict,
                "end_to_end_1guest_1M_h010_speedup": t_1m_dir / (t_build10 + t_1m_sp),
                "end_to_end_1guest_1M_h015_speedup": t_1m_dir / (t_build15 + t_1m_sp),
                "end_to_end_10guests_1M_h010_speedup": (10 * t_1m_dir) / (t_build10 + 10 * t_1m_sp),
            }
        rows.append({"label": label, "alpha": alpha, "k_tol": k_tol, "erfc_arg": erfc_arg, "n_q_images": n_q, "n_kvecs": n_k, "molecules": mol_rows})
        print(
            f"  {label:14s} (alpha={alpha:.2f}, N_q={n_q:4d}, N_k={n_k:5d}): "
            f"THF direct={mol_rows['THF_CJ']['us_direct']:6.1f} us, "
            f"eval_speedup={mol_rows['THF_CJ']['eval_speedup']:5.0f}x, "
            f"E2E(1g,h0.10)={mol_rows['THF_CJ']['end_to_end_1guest_1M_h010_speedup']:4.1f}x, "
            f"E2E(1g,h0.15)={mol_rows['THF_CJ']['end_to_end_1guest_1M_h015_speedup']:5.1f}x, "
            f"RMS_vs_strict={mol_rows['THF_CJ']['rms_vs_strict_kj']:.2e}"
        )
    return {"t_build_h010_s": t_build10, "t_build_h015_s": t_build15, "ewald_configs": rows}


def main() -> None:
    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    ts1 = generate_tip4pice_lattice("TS1", seed=1)
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    env15 = extract_cage_environment(ts1, ts1.cage_indices(15)[0])

    fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)
    fld15 = build_cage_potential_field(env15, spacing_aa=0.10, ewald_alpha=0.36)

    results = {
        "sampling_2x2": run_2x2_sampling_ablation(fld15, fld16),
        "high_energy_interp": run_high_energy_interpolation_check(env15),
        "ewald_sensitivity": run_ewald_baseline_sensitivity(env16),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved ablation results to {OUT_JSON}")


if __name__ == "__main__":
    main()
