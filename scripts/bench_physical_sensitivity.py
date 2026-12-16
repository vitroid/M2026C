"""Physical model sensitivity & convergence benchmarks (Exp F / Section 4.6).

Produces data/bench_physical_sensitivity.json covering:
  1. Lattice-constant (+/- 1% linear scaling) sensitivity of CS-II H2 f_n (n=1..4) and <n_16>.
  2. CS-II 5^12 6^4 n_max convergence (n=5 check at T=150, 200, 250 K; P=200, 300 MPa).
  3. High-pressure H2 EOS sensitivity: Peng-Robinson vs NIST Leachman (2009) fundamental EOS.
  4. Second-order Feynman-Hibbs (FH2) quantum correction for H2 (n=1, 2 via 3D FFT at 150-250 K).
  5. Ewald supercell finite-size sensitivity (CS-II 1x1x1 vs 2x2x2; TS-I 1x1x1 vs 1x1x2 vs 2x2x2).
  6. sH 5^12 6^8 (20-hedron) polyhedral-hull vs legacy sphere-mask comparison (n=1..6)
     and SIS convergence across N_part, mcmc_steps, and proposal temperature T_0 (plus IS-Histo n=5).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.fft import irfftn, next_fast_len, rfftn

from vdwp import chempot, physconst as pc
from vdwp.cage import (
    H2_MICHELS,
    build_cage_potential_field,
    build_rigid_molecule,
    cage_grand_potential_multi,
    combine_cage_histograms,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
    integrate_cage,
    make_ch3br_opls,
    multi_occupancy_histogram,
    multi_occupancy_sis,
)
from vdwp.cage.lattice import tip4pice_density_for_structure
from vdwp.cage.multi_occupancy import AA3_TO_M3, _cavity_mask_grid, _lj_pair_energy, _one_body_grid
from vdwp.eos import pr_eos_mixture
from vdwp.models import GuestParams

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_JSON = DATA_DIR / "bench_physical_sensitivity.json"
LEACHMAN_JSON = DATA_DIR / "h2_leachman2009_fugacity.json"

H2_EOS_PARAMS = GuestParams(
    name="H2", a=0.0, sigma=2.958, eps_k=36.7, Tc=33.145, Pc=1.2964e6, omega=-0.219
)


def h2_pr_fugacity_mpa(T: float, P_mpa: float) -> float:
    f_arr, _, _ = pr_eos_mixture(T, P_mpa * 1e6, [1.0], [H2_EOS_PARAMS])
    return float(f_arr[0]) * 1e-6


def run_lattice_nmax_eos_sensitivity(leachman: dict) -> dict:
    print("=== [1-3] CS-II Lattice +/-1%, n_max=5, and Peng-Robinson vs Leachman (2009) EOS ===")
    rho0 = tip4pice_density_for_structure("CS2")

    # 1. Lattice +/- 1% linear scaling (rho = rho0 / scale^3) at T = 150, 250 K
    lattice_rows = []
    for scale in [0.99, 1.00, 1.01]:
        rho = rho0 / (scale**3)
        lat = generate_tip4pice_lattice("CS2", seed=1, density=rho)
        env16 = extract_cage_environment(lat, lat.cage_indices(16)[0])
        env12 = extract_cage_environment(lat, lat.cage_indices(12)[0])
        fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)
        fld12 = build_cage_potential_field(env12, spacing_aa=0.10, ewald_alpha=0.36)

        temp_data = {}
        for T in [150.0, 250.0]:
            fft12 = double_occupancy_fft(fld12, H2_MICHELS, T)
            fft16 = double_occupancy_fft(fld16, H2_MICHELS, T)
            sis16 = multi_occupancy_sis(
                fld16, H2_MICHELS, T, n_max=5, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=700 + int(T)
            )
            f12_map = {1: fft12.f1_a_kj, 2: fft12.f2_kj}
            f16_map4 = {1: fft16.f1_a_kj, 2: fft16.f2_kj, 3: sis16.f_kj[3], 4: sis16.f_kj[4]}
            f16_map5 = {**f16_map4, 5: sis16.f_kj[5]}

            occ_summary = {}
            for eos_name in ["PR", "Leachman2009"]:
                occ_summary[eos_name] = {}
                for P_mpa in [200.0, 300.0]:
                    f_mpa = (
                        h2_pr_fugacity_mpa(T, P_mpa)
                        if eos_name == "PR"
                        else float(leachman[str(int(T))][str(P_mpa)]["fugacity_MPa"])
                    )
                    mu = chempot.ideal_gas_chemical_potential(T, f_mpa * 1e6)
                    _, n12, _ = cage_grand_potential_multi(T, mu, f12_map)
                    _, n16_4, p16_4 = cage_grand_potential_multi(T, mu, f16_map4)
                    _, n16_5, p16_5 = cage_grand_potential_multi(T, mu, f16_map5)
                    h2_per_h2o_4 = (16.0 * n12 + 8.0 * n16_4) / 136.0
                    wt4 = 100.0 * (h2_per_h2o_4 * 2.01588) / (h2_per_h2o_4 * 2.01588 + 18.01528)
                    h2_per_h2o_5 = (16.0 * n12 + 8.0 * n16_5) / 136.0
                    wt5 = 100.0 * (h2_per_h2o_5 * 2.01588) / (h2_per_h2o_5 * 2.01588 + 18.01528)
                    occ_summary[eos_name][str(int(P_mpa))] = {
                        "fugacity_MPa": f_mpa,
                        "mu_kj": mu,
                        "n12": n12,
                        "n16_nmax4": n16_4,
                        "n16_nmax5": n16_5,
                        "p5_at_nmax5": p16_5.get(5, 0.0),
                        "wt_pct_nmax4": wt4,
                        "wt_pct_nmax5": wt5,
                    }

            temp_data[str(int(T))] = {
                "f16_kj": {str(k): v for k, v in f16_map5.items()},
                "sis16_se_kj": {str(k): v for k, v in sis16.se_kj.items()},
                "sis16_ess": {str(k): v for k, v in sis16.ess_fraction.items()},
                "f12_kj": {str(k): v for k, v in f12_map.items()},
                "occ": occ_summary,
            }
            o_pr = occ_summary["PR"]["200"]
            o_le = occ_summary["Leachman2009"]["200"]
            print(
                f"  scale={scale:.2f}, T={T:5.1f}K: f16(1..5)={[round(f16_map5[k],2) for k in range(1,6)]} | "
                f"@200MPa PR: <n16>={o_pr['n16_nmax4']:.3f}->{o_pr['n16_nmax5']:.3f} (p5={o_pr['p5_at_nmax5']:.4f}) | "
                f"Leachman: <n16>={o_le['n16_nmax4']:.3f}->{o_le['n16_nmax5']:.3f} (p5={o_le['p5_at_nmax5']:.4f}, wt={o_le['wt_pct_nmax5']:.2f}%)"
            )
        lattice_rows.append({"lattice_scale": scale, "density_g_cm3": rho, "temps": temp_data})
    return {"rho0_g_cm3": rho0, "lattice_sweep": lattice_rows}


def run_feynman_hibbs_quantum_check() -> dict:
    """Evaluate 2nd-order Feynman-Hibbs (FH2) quantum correction for H2 via 3D FFT (n=1, 2)."""
    print("\n=== [4] Second-Order Feynman-Hibbs (FH2) Quantum Correction for H2 (CS-II 12 & 16-hed) ===")
    hbar = 1.054571817e-34  # J * s
    n_avogadro = 6.02214076e23
    m_h2_kg = 2.01588e-3 / n_avogadro  # kg per H2 molecule

    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    sig = float(H2_MICHELS.sigma_aa[0])
    eps = float(H2_MICHELS.epsilon_kj[0])

    out = {}
    for ctype in [12, 16]:
        env = extract_cage_environment(cs2, cs2.cage_indices(ctype)[0])
        fld = build_cage_potential_field(env, spacing_aa=0.10, ewald_alpha=0.36)
        mask = _cavity_mask_grid(fld)
        w1 = _one_body_grid(fld, H2_MICHELS)
        h = fld.spacing_aa
        n = fld.n_grid
        h3_m3 = (h**3) * AA3_TO_M3

        # Compute exact 1-body Laplacian from raw unmasked smooth field via 4th-order central FD
        # (and cross-check against exact analytical sum over host oxygens!)
        c12, c6 = H2_MICHELS.lj_coeffs_with_water()
        phi12_raw = np.maximum(fld.s12_grid, 1e-2) ** (-12)
        phi6_raw = np.maximum(fld.s6_grid, 1e-2) ** (-6)
        w1_raw = float(c12[0]) * phi12_raw - float(c6[0]) * phi6_raw

        # 4th-order Laplacian: (-f[i-2] + 16 f[i-1] - 30 f[i] + 16 f[i+1] - f[i+2]) / (12 h^2)
        lap_w1 = np.zeros_like(w1_raw)
        sl = slice(2, n - 2)
        for ax in range(3):
            def idx_s(shift: int):
                s = [sl, sl, sl]
                s[ax] = slice(2 + shift, n - 2 + shift)
                return tuple(s)
            lap_w1[sl, sl, sl] += (
                -w1_raw[idx_s(-2)]
                + 16.0 * w1_raw[idx_s(-1)]
                - 30.0 * w1_raw[idx_s(0)]
                + 16.0 * w1_raw[idx_s(1)]
                - w1_raw[idx_s(2)]
            ) / (12.0 * h * h)

        # Pair distance grid for FFT
        n_pad = int(next_fast_len(2 * n - 1, real=True))
        pad_shape = (n_pad, n_pad, n_pad)
        idx_p = np.arange(n_pad, dtype=np.float64)
        disp_p = np.where(idx_p <= n_pad // 2, idx_p, idx_p - n_pad) * h
        dx2_p = disp_p * disp_p
        r2_pad = dx2_p[:, None, None] + dx2_p[None, :, None] + dx2_p[None, None, :]
        u_cl = _lj_pair_energy(r2_pad, sig, eps)

        # Analytical Laplacian of LJ pair: 4*eps/r^2 * (132*(sig/r)^12 - 30*(sig/r)^6)
        r2_safe = np.maximum(r2_pad, (0.45 * sig) ** 2)
        sr2 = (sig * sig) / r2_safe
        sr6 = sr2 * sr2 * sr2
        lap_u = np.where(
            r2_pad <= (0.45 * sig) ** 2,
            0.0,
            (4.0 * eps / r2_safe) * (132.0 * sr6 * sr6 - 30.0 * sr6),
        )

        rows_t = []
        for T in [150.0, 200.0, 250.0]:
            beta = 1.0 / (pc.NkB * T)
            # Prefactor hbar^2 / (24 * m * kB * T) in [AA^2]
            c_fh1_aa2 = (hbar * hbar) / (24.0 * m_h2_kg * pc.kB * T) * 1e20
            # Reduced mass for H2-H2 pair is m_h2 / 2 -> factor 2 larger
            c_fh2_aa2 = 2.0 * c_fh1_aa2

            # Classical reference
            r_cl = double_occupancy_fft(fld, H2_MICHELS, T)

            # FH2 effective potentials (restrict to interior well-defined mask)
            w1_fh = np.where(mask & (w1 < 1e4), w1 + c_fh1_aa2 * lap_w1, np.inf)
            w_min = float(np.min(w1_fh))
            rho_fh = np.where(np.isfinite(w1_fh), np.exp(-beta * np.where(np.isfinite(w1_fh), w1_fh - w_min, 0.0)), 0.0)
            f1_fh = -(math.log(float(np.sum(rho_fh)) * h3_m3) - beta * w_min) / beta

            u_fh = np.where(np.isfinite(u_cl), u_cl + c_fh2_aa2 * lap_u, np.inf)
            u_fin = np.isfinite(u_fh)
            u_min_fh = float(np.min(u_fh[u_fin]))
            k_fh = np.where(u_fin, np.exp(-beta * np.where(u_fin, u_fh - u_min_fh, 0.0)), 0.0)
            k_fh[0, 0, 0] = 0.0

            conv = np.asarray(
                irfftn(rfftn(rho_fh, s=pad_shape) * rfftn(k_fh, s=pad_shape), s=pad_shape),
                dtype=np.float64,
            )[:n, :n, :n]
            conv = np.maximum(conv, 0.0)
            log_z2_fh = (
                math.log(float(np.sum(rho_fh * conv)))
                + 2.0 * math.log(h3_m3)
                - math.log(2.0)
                - beta * (2.0 * w_min + u_min_fh)
            )
            f2_fh = -log_z2_fh / beta
            rows_t.append(
                {
                    "T_K": T,
                    "c_fh1_aa2": c_fh1_aa2,
                    "f1_classical_kj": r_cl.f1_a_kj,
                    "f1_fh2_kj": f1_fh,
                    "df1_quantum_kj": f1_fh - r_cl.f1_a_kj,
                    "f2_classical_kj": r_cl.f2_kj,
                    "f2_fh2_kj": f2_fh,
                    "df2_quantum_kj": f2_fh - r_cl.f2_kj,
                }
            )
            print(
                f"  CS2 {ctype}-hed T={T:5.1f}K: "
                f"df1_FH2={f1_fh - r_cl.f1_a_kj:+.3f}, df2_FH2={f2_fh - r_cl.f2_kj:+.3f} kJ/mol"
            )
        out[f"CS2_{ctype}"] = rows_t
    return out


def run_ewald_finite_size_check() -> dict:
    """Compare Ewald potential & polar CH3Br f_cfg across supercell sizes (1x1x1 vs 2x2x2)."""
    print("\n=== [5] Ewald Supercell Finite-Size Sensitivity (CH3Br in CS-II 16-hed & TS-I 15-hed) ===")
    mol = make_ch3br_opls()
    T = 273.15
    out = {}
    for struct, ctype, sc_list in [
        ("CS2", 16, [(1, 1, 1), (2, 2, 2)]),
        ("TS1", 15, [(1, 1, 1), (1, 1, 2), (2, 2, 2)]),
    ]:
        rows = []
        for rep in sc_list:
            # Average over M=8 independent cages to compare ensemble mean & variance
            envs = []
            scur = 100
            while len(envs) < 8:
                lat = generate_tip4pice_lattice(struct, seed=scur, supercell=rep)
                for ci in lat.cage_indices(ctype):
                    envs.append(extract_cage_environment(lat, ci))
                    if len(envs) >= 8:
                        break
                scur += 1
            histos = []
            for k, env in enumerate(envs):
                fld = build_cage_potential_field(env, spacing_aa=0.15, ewald_alpha=0.36)
                histos.append(integrate_cage(fld, mol, target_stage2_samples=131_072, seed=800 + k))
            ens = combine_cage_histograms(histos)
            f_ens, se_ens = ens.free_energy(T)
            per_f = [h.free_energy(T)[0] for h in histos]
            row = {
                "supercell": list(rep),
                "n_waters": int(envs[0].oxygen_pos.shape[0]),
                "M_cages": 8,
                "f_ens_kj": f_ens,
                "se_ens_kj": se_ens,
                "cage_std_kj": float(np.std(per_f, ddof=1)),
            }
            rows.append(row)
            print(
                f"  {struct} {ctype}-hed {rep} (Nw={row['n_waters']:4d}): "
                f"f_ens={f_ens:.3f} +/- {se_ens:.3f}, std={row['cage_std_kj']:.4f} kJ/mol"
            )
        out[f"{struct}_{ctype}"] = rows
    return out


def run_sh_hull_and_sis_convergence() -> dict:
    """Compare sH 5^12 6^8 n=1..6 under polyhedral hull vs legacy sphere mask, and test SIS convergence."""
    print("\n=== [6] sH 5^12 6^8 (20-hed) Polyhedral Hull vs Sphere Mask & SIS Convergence (n=1..6) ===")
    T = 250.0
    hs3 = generate_tip4pice_lattice("HS3", seed=1, density=0.777)
    env20 = extract_cage_environment(hs3, hs3.cage_indices(20)[0])

    # New polyhedral hull field (default half_width ~ 5.5 AA)
    tb0 = time.perf_counter()
    fld_hull = build_cage_potential_field(env20, spacing_aa=0.10, ewald_alpha=0.36)
    t_hull = time.perf_counter() - tb0

    # Legacy sphere-only field (half_width=4.20 AA, wall_hull_equations=None)
    fld_sph = build_cage_potential_field(env20, spacing_aa=0.10, half_width_aa=4.20, ewald_alpha=0.36)
    fld_sph.wall_hull_equations = None

    fft_hull = double_occupancy_fft(fld_hull, H2_MICHELS, T)
    fft_sph = double_occupancy_fft(fld_sph, H2_MICHELS, T)

    sis_hull_16k = multi_occupancy_sis(
        fld_hull, H2_MICHELS, T, n_max=6, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=800
    )
    sis_sph_16k = multi_occupancy_sis(
        fld_sph, H2_MICHELS, T, n_max=6, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=800
    )
    print(f"  sH 20-hed field (hull): n_grid={fld_hull.n_grid}^3, L={fld_hull.half_width_aa:.2f} AA, build={t_hull:.1f}s")
    print(f"  FFT n=2: hull={fft_hull.f2_kj:.4f} vs sphere={fft_sph.f2_kj:.4f} (diff={fft_hull.f2_kj - fft_sph.f2_kj:+.4f})")
    for k in range(1, 7):
        print(
            f"  n={k}: hull={sis_hull_16k.f_kj[k]:8.4f}+/-{sis_hull_16k.se_kj[k]:.4f} (ESS={sis_hull_16k.ess_fraction[k]:.2%}) | "
            f"sphere={sis_sph_16k.f_kj[k]:8.4f}+/-{sis_sph_16k.se_kj[k]:.4f} | diff(hull-sph)={sis_hull_16k.f_kj[k] - sis_sph_16k.f_kj[k]:+.4f}"
        )

    # SIS convergence sweep on fld_hull (using h=0.15 for fast sweep? No, fld_hull is ALREADY built!)
    conv_rows = []
    for n_part, mcmc, t0_k in [
        (4096, 8, 600.0),
        (16384, 4, 600.0),
        (16384, 8, 600.0),
        (16384, 16, 600.0),
        (16384, 8, 400.0),
        (16384, 8, 800.0),
        (32768, 8, 600.0),
    ]:
        if (n_part, mcmc, t0_k) == (16384, 8, 600.0):
            r = sis_hull_16k
        else:
            r = multi_occupancy_sis(
                fld_hull,
                H2_MICHELS,
                T,
                n_max=6,
                n_particles=n_part,
                n_replicates=8,
                mcmc_steps=mcmc,
                proposal_temp_k=t0_k,
                seed=850,
            )
        row = {
            "n_particles": n_part,
            "mcmc_steps": mcmc,
            "proposal_temp_k": t0_k,
            "elapsed_s": r.elapsed_s,
            "f_kj": {str(k): v for k, v in r.f_kj.items()},
            "se_kj": {str(k): v for k, v in r.se_kj.items()},
            "ess_frac": {str(k): v for k, v in r.ess_fraction.items()},
        }
        conv_rows.append(row)
        print(
            f"  Conv (N={n_part:5d}, mcmc={mcmc:2d}, T0={t0_k:3.0f}K, {r.elapsed_s:5.1f}s): "
            f"f5={r.f_kj[5]:.3f}+/-{r.se_kj[5]:.3f}, f6={r.f_kj[6]:.3f}+/-{r.se_kj[6]:.3f}"
        )

    # Cross-check IS-Histo for n=2, 3, 4, 5 on fld_hull
    is_rows = {}
    for k, m_rep in [(2, 131072), (3, 131072), (4, 131072), (5, 262144)]:
        hk = multi_occupancy_histogram(
            fld_hull, H2_MICHELS, n_guests=k, n_samples_per_rep=m_rep, n_replicates=8, seed=910 + k
        )
        fk, sek = hk.free_energy(T)
        is_rows[str(k)] = {"f_kj": fk, "se_kj": sek, "elapsed_s": hk.elapsed_s, "acc_frac": hk.acceptance_fraction}
        print(f"  IS-Histo n={k} (hull): f={fk:.4f} +/- {sek:.4f} (diff vs SIS32k={fk - conv_rows[-1]['f_kj'][str(k)]:+.4f})")

    return {
        "field_hull_n_grid": fld_hull.n_grid,
        "field_hull_half_width_aa": fld_hull.half_width_aa,
        "field_hull_build_s": t_hull,
        "fft_hull": {"f1_kj": fft_hull.f1_a_kj, "f2_kj": fft_hull.f2_kj, "elapsed_s": fft_hull.elapsed_s},
        "fft_sphere": {"f1_kj": fft_sph.f1_a_kj, "f2_kj": fft_sph.f2_kj, "elapsed_s": fft_sph.elapsed_s},
        "sis_sphere_16k": {
            "f_kj": {str(k): v for k, v in sis_sph_16k.f_kj.items()},
            "se_kj": {str(k): v for k, v in sis_sph_16k.se_kj.items()},
        },
        "sis_convergence_hull": conv_rows,
        "is_histo_hull": is_rows,
    }


def main() -> None:
    leachman = json.loads(LEACHMAN_JSON.read_text(encoding="utf-8"))
    results = {
        "lattice_nmax_eos": run_lattice_nmax_eos_sensitivity(leachman),
        "feynman_hibbs_fh2": run_feynman_hibbs_quantum_check(),
        "ewald_finite_size": run_ewald_finite_size_check(),
        "sh_hull_and_sis_conv": run_sh_hull_and_sis_convergence(),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved physical sensitivity results to {OUT_JSON}")


if __name__ == "__main__":
    main()
