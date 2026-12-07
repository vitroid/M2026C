"""Publication-grade accuracy vs runtime benchmark for H2 multiple occupancy (n=2,3,4).

Compares four methods on TIP4P/Ice CS-II 16-hedron (5^12 6^4) and 12-hedron (5^12):
  1. Naive uniform MC inside the single-cage cavity ball (using precomputed 3D field)
  2. Exact 3D FFT convolution (n=2, grid-spacing convergence h = 0.20..0.08 AA)
  3. Tempered 1-body Boltzmann Importance Sampling -> temperature-independent histogram g_n(W)
  4. 1-body-guided Sequential Importance Sampling + vectorized field MCMC (SIS, n=1..4)
Plus multi-temperature reweighting validation (T = 100..300 K) from a single g_n(W).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from vdwp import physconst as pc
from vdwp.cage import (
    H2_MICHELS,
    CagePotentialField,
    build_cage_potential_field,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
    multi_occupancy_histogram,
    multi_occupancy_sis,
)
from vdwp.cage.multi_occupancy import AA3_TO_M3, _cage_cavity_radius, _lj_pair_energy

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "bench_h2_multi_results.json"


def naive_uniform_mc(
    field: CagePotentialField,
    n_guests: int,
    temperature: float,
    n_samples_per_rep: int,
    n_replicates: int = 8,
    seed: int = 2026,
) -> dict:
    """Baseline: naive uniform sampling inside the single-cage sphere B(0, R_cav)."""
    t0 = time.perf_counter()
    r_cav = _cage_cavity_radius(field)
    vol_ball_m3 = (4.0 / 3.0) * math.pi * (r_cav**3) * AA3_TO_M3
    beta = 1.0 / (pc.NkB * temperature)
    sig = float(H2_MICHELS.sigma_aa[0])
    eps = float(H2_MICHELS.epsilon_kj[0])
    pairs = [(i, j) for i in range(n_guests) for j in range(i + 1, n_guests)]
    log_sym = math.lgamma(n_guests + 1)

    log_z_reps = np.full(n_replicates, -np.inf, dtype=np.float64)
    total_acc = 0
    for r in range(n_replicates):
        rng = np.random.default_rng(seed + r * 5557)
        u_r = rng.random((n_samples_per_rep, n_guests))
        u_cos = 2.0 * rng.random((n_samples_per_rep, n_guests)) - 1.0
        u_phi = 2.0 * math.pi * rng.random((n_samples_per_rep, n_guests))
        rad = r_cav * np.cbrt(u_r)
        sin_t = np.sqrt(np.maximum(1.0 - u_cos * u_cos, 0.0))
        pos = np.stack(
            [rad * sin_t * np.cos(u_phi), rad * sin_t * np.sin(u_phi), rad * u_cos], axis=2
        )

        w1 = np.zeros(n_samples_per_rep, dtype=np.float64)
        for i in range(n_guests):
            w1 += field.evaluate_molecule_batch(pos[:, i : i + 1, :], H2_MICHELS, order=3)

        u_gg = np.zeros(n_samples_per_rep, dtype=np.float64)
        for i, j in pairs:
            diff = pos[:, i, :] - pos[:, j, :]
            u_gg += _lj_pair_energy(np.sum(diff * diff, axis=1), sig, eps)

        w_tot = w1 + u_gg
        valid = np.isfinite(w_tot)
        total_acc += int(np.sum(valid))
        if np.any(valid):
            terms = -beta * w_tot[valid]
            t_max = float(np.max(terms))
            log_sum = t_max + math.log(float(np.sum(np.exp(terms - t_max))))
            log_z_reps[r] = (
                n_guests * math.log(vol_ball_m3)
                - log_sym
                - math.log(n_samples_per_rep)
                + log_sum
            )

    elapsed = time.perf_counter() - t0
    valid_r = np.isfinite(log_z_reps)
    if not np.any(valid_r):
        return {
            "f_kj": float("inf"),
            "se_kj": float("nan"),
            "elapsed_s": elapsed,
            "acc_frac": 0.0,
            "n_total": n_replicates * n_samples_per_rep,
        }
    lz = log_z_reps[valid_r]
    lz_max = float(np.max(lz))
    f_mean = -(lz_max + math.log(float(np.mean(np.exp(lz - lz_max))))) / beta
    f_reps = -lz / beta
    se = float(np.std(f_reps, ddof=1) / math.sqrt(f_reps.size)) if f_reps.size > 1 else 0.0
    return {
        "f_kj": f_mean,
        "se_kj": se,
        "elapsed_s": elapsed,
        "acc_frac": total_acc / (n_replicates * n_samples_per_rep),
        "n_total": n_replicates * n_samples_per_rep,
    }


def main() -> None:
    T_REF = 250.0
    results: dict = {"T_ref_K": T_REF}

    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    env12 = extract_cage_environment(cs2, cs2.cage_indices(12)[0])

    fft_sweep = []
    field16_std = None
    for h in [0.20, 0.15, 0.10, 0.08]:
        tb0 = time.perf_counter()
        fld = build_cage_potential_field(env16, spacing_aa=h, ewald_alpha=0.36)
        t_build = time.perf_counter() - tb0
        r_fft = double_occupancy_fft(fld, H2_MICHELS, T_REF)
        fft_sweep.append(
            {
                "h_aa": h,
                "n_grid": fld.n_grid,
                "build_s": t_build,
                "fft_s": r_fft.elapsed_s,
                "f1_kj": r_fft.f1_a_kj,
                "f2_kj": r_fft.f2_kj,
                "mean_w2_kj": r_fft.mean_energy_kj,
            }
        )
        if abs(h - 0.10) < 1e-9:
            field16_std = fld
    results["fft_sweep_16hed"] = fft_sweep
    assert field16_std is not None

    field12_std = build_cage_potential_field(env12, spacing_aa=0.10, ewald_alpha=0.36)
    r12_fft = double_occupancy_fft(field12_std, H2_MICHELS, T_REF)
    results["fft_12hed_n2"] = {
        "fft_s": r12_fft.elapsed_s,
        "f1_kj": r12_fft.f1_a_kj,
        "f2_kj": r12_fft.f2_kj,
    }

    f2_ref = double_occupancy_fft(field16_std, H2_MICHELS, T_REF).f2_kj
    h3_ref = multi_occupancy_histogram(
        field16_std, H2_MICHELS, n_guests=3, n_samples_per_rep=524288, n_replicates=8, seed=9001
    )
    f3_ref_is, se3_ref_is = h3_ref.free_energy(T_REF)
    h4_ref = multi_occupancy_histogram(
        field16_std, H2_MICHELS, n_guests=4, n_samples_per_rep=524288, n_replicates=8, seed=9002
    )
    f4_ref_is, se4_ref_is = h4_ref.free_energy(T_REF)
    sis_ref = multi_occupancy_sis(
        field16_std, H2_MICHELS, T_REF, n_max=4, n_particles=32768, n_replicates=8, mcmc_steps=8, seed=9003
    )
    w3_is, w3_sis = 1.0 / (se3_ref_is**2), 1.0 / (sis_ref.se_kj[3] ** 2)
    f3_ref = (w3_is * f3_ref_is + w3_sis * sis_ref.f_kj[3]) / (w3_is + w3_sis)
    w4_is, w4_sis = 1.0 / (se4_ref_is**2), 1.0 / (sis_ref.se_kj[4] ** 2)
    f4_ref = (w4_is * f4_ref_is + w4_sis * sis_ref.f_kj[4]) / (w4_is + w4_sis)
    refs = {2: f2_ref, 3: f3_ref, 4: f4_ref}
    results["references_16hed"] = {
        "n2_fft": f2_ref,
        "n3_is": [f3_ref_is, se3_ref_is],
        "n3_sis": [sis_ref.f_kj[3], sis_ref.se_kj[3]],
        "n3_pooled": f3_ref,
        "n4_is": [f4_ref_is, se4_ref_is],
        "n4_sis": [sis_ref.f_kj[4], sis_ref.se_kj[4]],
        "n4_pooled": f4_ref,
    }

    naive_rows = []
    for n in [2, 3, 4]:
        for m_rep in [16384, 65536, 262144]:
            res = naive_uniform_mc(field16_std, n, T_REF, m_rep, n_replicates=8, seed=100 + n)
            naive_rows.append({"n": n, "m_per_rep": m_rep, **res, "err_kj": res["f_kj"] - refs[n]})
    results["naive_mc_16hed"] = naive_rows

    is_rows = []
    saved_histos = {}
    for n in [2, 3, 4]:
        for m_rep in [4096, 16384, 65536, 262144]:
            h = multi_occupancy_histogram(
                field16_std, H2_MICHELS, n_guests=n, n_samples_per_rep=m_rep, n_replicates=8, seed=200 + n
            )
            fn, sen = h.free_energy(T_REF)
            is_rows.append(
                {
                    "n": n,
                    "m_per_rep": m_rep,
                    "n_total": h.n_total_samples,
                    "f_kj": fn,
                    "se_kj": sen,
                    "err_kj": fn - refs[n],
                    "acc_frac": h.acceptance_fraction,
                    "elapsed_s": h.elapsed_s,
                }
            )
            if m_rep == 262144:
                saved_histos[n] = h
    results["is_histo_16hed"] = is_rows

    sis_rows = []
    for n_part in [1024, 4096, 16384]:
        r_sis = multi_occupancy_sis(
            field16_std, H2_MICHELS, T_REF, n_max=4, n_particles=n_part, n_replicates=8, mcmc_steps=6, seed=300
        )
        for n in [2, 3, 4]:
            sis_rows.append(
                {
                    "n": n,
                    "n_particles_per_rep": n_part,
                    "n_total_particles": 8 * n_part,
                    "f_kj": r_sis.f_kj[n],
                    "se_kj": r_sis.se_kj[n],
                    "err_kj": r_sis.f_kj[n] - refs[n],
                    "ess_frac": r_sis.ess_fraction[n],
                    "elapsed_s_ladder": r_sis.elapsed_s,
                }
            )
    results["sis_16hed"] = sis_rows

    r12_naive = naive_uniform_mc(field12_std, 2, T_REF, 262144, n_replicates=8, seed=401)
    h12_is = multi_occupancy_histogram(
        field12_std, H2_MICHELS, n_guests=2, n_samples_per_rep=262144, n_replicates=8, seed=402
    )
    f12_is, se12_is = h12_is.free_energy(T_REF)
    r12_sis = multi_occupancy_sis(
        field12_std, H2_MICHELS, T_REF, n_max=2, n_particles=16384, n_replicates=8, seed=403
    )
    results["tight_12hed_n2"] = {
        "fft": {"f2_kj": r12_fft.f2_kj, "elapsed_s": r12_fft.elapsed_s},
        "naive": r12_naive,
        "is_histo": {"f2_kj": f12_is, "se_kj": se12_is, "elapsed_s": h12_is.elapsed_s},
        "sis": {
            "f2_kj": r12_sis.f_kj[2],
            "se_kj": r12_sis.se_kj[2],
            "ess_frac": r12_sis.ess_fraction[2],
            "elapsed_s": r12_sis.elapsed_s,
        },
    }

    temp_rows = []
    for T in [100.0, 150.0, 200.0, 250.0, 300.0]:
        r_fft_T = double_occupancy_fft(field16_std, H2_MICHELS, T)
        t_eval0 = time.perf_counter()
        f2_rw, se2_rw = saved_histos[2].free_energy(T)
        f3_rw, se3_rw = saved_histos[3].free_energy(T)
        f4_rw, se4_rw = saved_histos[4].free_energy(T)
        t_eval_ms = (time.perf_counter() - t_eval0) * 1e3
        r_sis_T = multi_occupancy_sis(
            field16_std, H2_MICHELS, T, n_max=4, n_particles=8192, n_replicates=4, seed=500 + int(T)
        )
        temp_rows.append(
            {
                "T_K": T,
                "eval_3histos_ms": t_eval_ms,
                "n2_fft": r_fft_T.f2_kj,
                "n2_histo": [f2_rw, se2_rw],
                "n3_sis": [r_sis_T.f_kj[3], r_sis_T.se_kj[3]],
                "n3_histo": [f3_rw, se3_rw],
                "n4_sis": [r_sis_T.f_kj[4], r_sis_T.se_kj[4]],
                "n4_histo": [f4_rw, se4_rw],
            }
        )
    results["temp_reweighting"] = temp_rows

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved full benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
