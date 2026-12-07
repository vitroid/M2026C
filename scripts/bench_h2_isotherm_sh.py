"""Exp D: H2 hydrate pressure-occupancy isotherms (CS-II) and sH (HS3) 5^12 6^8 n=1..6 ladder.

Uses precomputed 3D potential fields and the three multi-occupancy solvers (3D FFT,
IS-Histo, SIS) together with Peng-Robinson real-gas H2 fugacity and
`cage_grand_potential_multi` to compute:
  1. CS-II 5^12 (n=1..2) and 5^12 6^4 (n=1..4) occupancy isotherms <n>(P, T)
     for T = 150, 200, 250 K and P = 1..300 MPa (plus overall H2 wt%).
  2. Structure H (GenIce2 HS3) large 5^12 6^8 (20-hedron, 36 wall waters)
     multi-occupancy ladder n = 1..6 at T = 250 K via 3D FFT (n=2),
     IS-Histo (n=2..4), and SIS (n=1..6).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from vdwp import chempot
from vdwp import physconst as pc
from vdwp.cage import (
    H2_MICHELS,
    CageEnvironment,
    build_cage_potential_field,
    cage_grand_potential_multi,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
    multi_occupancy_histogram,
    multi_occupancy_sis,
)
from vdwp.cage.lattice import _wrap_centered, tip4pice_body_sites
from vdwp.eos import pr_eos_mixture
from vdwp.models import GuestParams

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "exp_d_h2_isotherm_sh.json"

# NIST critical constants for normal H2
H2_EOS_PARAMS = GuestParams(
    name="H2",
    a=0.0,
    sigma=2.958,
    eps_k=36.7,
    Tc=33.145,
    Pc=1.2964e6,
    omega=-0.219,
)


def h2_fugacity_pa(T: float, P_pa: float) -> float:
    f_arr, _, _ = pr_eos_mixture(T, P_pa, [1.0], [H2_EOS_PARAMS])
    return float(f_arr[0])


def build_hs3_20hedron_env(seed: int = 1, density_g_cm3: float = 0.777) -> tuple[CageEnvironment, dict]:
    """Generate sH (GenIce2 HS3) TIP4P/Ice supercell and extract a 5^12 6^8 (20-hedron) cage."""
    from genice2.genice import GenIce
    from genice2.plugin import Format, Lattice, Molecule

    np.random.seed(seed)
    lat = Lattice("HS3")
    ice = GenIce(lat, density=density_g_cm3, reshape=np.diag((2, 2, 2)))
    raw = ice.generate_ice(Format("raw", stage=[1, 5]), water=Molecule("tip4p"))

    cell_aa = np.asarray(raw["repcell"], dtype=np.float64) * 10.0
    com_aa = np.asarray(raw["reppositions"], dtype=np.float64) @ cell_aa
    rotmats = np.asarray(raw["rotmatrices"], dtype=np.float64)

    body_sites, body_q = tip4pice_body_sites()
    all_sites = com_aa[:, None, :] + np.einsum("si,nij->nsj", body_sites, rotmats)
    oxygen_pos = all_sites[:, 0, :].copy()
    charge_pos = all_sites[:, 1:, :].reshape(-1, 3).copy()
    charge_val = np.tile(body_q[1:], len(com_aa))

    cagetypes = [str(ct) for ct in raw["repcagetype"]]
    cage_centers = np.asarray(raw["repcagepos"], dtype=np.float64) @ cell_aa
    idx20 = [i for i, ct in enumerate(cagetypes) if ct == "20"][0]

    center = cage_centers[idx20]
    o_raw = oxygen_pos - center
    o_shifted = _wrap_centered(o_raw, cell_aa)
    mol_shift = o_shifted - o_raw
    q_shifted = (charge_pos.reshape(len(com_aa), 3, 3) - center + mol_shift[:, None, :]).reshape(-1, 3)

    dists = np.sort(np.linalg.norm(o_shifted, axis=1))
    wall36 = dists[:36]
    env = CageEnvironment(
        structure="HS1",  # placeholder Literal tag for sH (HS3)
        cage_type=20,
        cage_index=idx20,
        seed=seed,
        cell=cell_aa,
        oxygen_pos=o_shifted,
        charge_pos=q_shifted,
        charge_val=charge_val,
        wall_radius_aa=float(np.mean(wall36)),
        min_wall_radius_aa=float(wall36[0]),
    )
    meta = {
        "n_waters": int(len(com_aa)),
        "density_g_cm3": density_g_cm3,
        "wall36_min_aa": float(wall36[0]),
        "wall36_mean_aa": float(np.mean(wall36)),
        "wall36_max_aa": float(wall36[-1]),
        "next_shell_aa": float(dists[36]),
    }
    return env, meta


def main() -> None:
    results: dict = {}

    # === Part 1: CS-II H2 pressure-occupancy isotherms ===
    print("=== [1] CS-II H2 Occupancy Isotherms (T = 150, 200, 250 K; P = 1..300 MPa) ===")
    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    env12 = extract_cage_environment(cs2, cs2.cage_indices(12)[0])
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    fld12 = build_cage_potential_field(env12, spacing_aa=0.10, ewald_alpha=0.36)
    fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)

    # Precompute temperature-independent histograms for n=3, 4 in 16-hedron?
    # Better: use exact FFT for n=1,2 and high-precision SIS at each T (150, 200, 250 K)
    # so even T=150 K n=4 has zero proposal-temperature tail bias!
    pressures_mpa = [1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 130.0, 160.0, 200.0, 250.0, 300.0]
    temps = [150.0, 200.0, 250.0]

    cs2_isotherms = {}
    for T in temps:
        fft12 = double_occupancy_fft(fld12, H2_MICHELS, T)
        fft16 = double_occupancy_fft(fld16, H2_MICHELS, T)
        sis16 = multi_occupancy_sis(
            fld16, H2_MICHELS, T, n_max=4, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=700 + int(T)
        )
        f12_map = {1: fft12.f1_a_kj, 2: fft12.f2_kj}
        f16_map = {1: fft16.f1_a_kj, 2: fft16.f2_kj, 3: sis16.f_kj[3], 4: sis16.f_kj[4]}

        rows = []
        for P_mpa in pressures_mpa:
            f_pa = h2_fugacity_pa(T, P_mpa * 1e6)
            mu_kj = chempot.ideal_gas_chemical_potential(T, f_pa)
            om12, n12, p12 = cage_grand_potential_multi(T, mu_kj, f12_map)
            om16, n16, p16 = cage_grand_potential_multi(T, mu_kj, f16_map)
            # CS-II unit cell: 136 H2O, 16 small (5^12), 8 large (5^12 6^4)
            h2_per_h2o = (16.0 * n12 + 8.0 * n16) / 136.0
            mass_h2 = h2_per_h2o * 2.01588
            wt_pct = 100.0 * mass_h2 / (mass_h2 + 18.01528)
            rows.append(
                {
                    "P_MPa": P_mpa,
                    "fugacity_MPa": f_pa * 1e-6,
                    "mu_kj": mu_kj,
                    "n_mean_12": n12,
                    "n_mean_16": n16,
                    "omega_12_kj": om12,
                    "omega_16_kj": om16,
                    "p12": {str(k): v for k, v in p12.items()},
                    "p16": {str(k): v for k, v in p16.items()},
                    "h2_per_h2o": h2_per_h2o,
                    "h2_wt_pct": wt_pct,
                }
            )
        cs2_isotherms[f"{int(T)}K"] = {
            "T_K": T,
            "f12_kj": {str(k): v for k, v in f12_map.items()},
            "f16_kj": {str(k): v for k, v in f16_map.items()},
            "sis16_se_kj": {str(k): v for k, v in sis16.se_kj.items()},
            "points": rows,
        }
        p200 = [r for r in rows if abs(r["P_MPa"] - 200.0) < 1e-6][0]
        print(
            f"  T={T:5.1f} K: f16=[{f16_map[1]:.2f}, {f16_map[2]:.2f}, {f16_map[3]:.2f}, {f16_map[4]:.2f}] | "
            f"@200 MPa: <n12>={p200['n_mean_12']:.2f}, <n16>={p200['n_mean_16']:.2f}, wt%={p200['h2_wt_pct']:.2f}%"
        )
    results["cs2_isotherms"] = cs2_isotherms

    # === Part 2: sH (HS3) 5^12 6^8 20-hedron H2 ladder n = 1..6 (T = 250 K) ===
    print("\n=== [2] sH (HS3) 5^12 6^8 (20-hedron) H2 Multi-Occupancy Ladder (n = 1..6, T = 250 K) ===")
    env20, meta20 = build_hs3_20hedron_env(seed=1, density_g_cm3=0.777)
    print(f"  sH 20-hedron wall distances (36 waters): {meta20}")

    tb0 = time.perf_counter()
    # Note: 20-hedron is oblate/prolate; min_wall_radius ~ 4.4-4.7 AA, so default half_width covers cavity well
    fld20 = build_cage_potential_field(env20, spacing_aa=0.10, ewald_alpha=0.36)
    t_build20 = time.perf_counter() - tb0
    print(f"  Built sH 20-hedron field: n_grid={fld20.n_grid}^3, half_width={fld20.half_width_aa:.2f} AA in {t_build20:.2f}s")

    T_SH = 250.0
    fft20 = double_occupancy_fft(fld20, H2_MICHELS, T_SH)
    print(f"  sH 20-hed FFT (n=2): f1={fft20.f1_a_kj:.4f}, f2={fft20.f2_kj:.4f} kJ/mol ({fft20.elapsed_s*1e3:.1f} ms)")

    sis20 = multi_occupancy_sis(
        fld20, H2_MICHELS, T_SH, n_max=6, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=800
    )
    print(f"  sH 20-hed SIS (n=1..6, 16k x 8 reps, total {sis20.elapsed_s:.2f}s):")
    for k in range(1, 7):
        print(
            f"    n={k}: f={sis20.f_kj[k]:8.4f} +/- {sis20.se_kj[k]:.4f} kJ/mol | "
            f"df={sis20.delta_f_kj[k]:7.4f} | ESS={sis20.ess_fraction[k]:.2%}"
        )

    is20_check = {}
    for k in [2, 3, 4]:
        hk = multi_occupancy_histogram(
            fld20, H2_MICHELS, n_guests=k, n_samples_per_rep=131072, n_replicates=8, seed=810 + k
        )
        fk, sek = hk.free_energy(T_SH)
        is20_check[str(k)] = {"f_kj": fk, "se_kj": sek, "elapsed_s": hk.elapsed_s, "acc_frac": hk.acceptance_fraction}
        print(f"  sH 20-hed IS-Histo (n={k}): f={fk:8.4f} +/- {sek:.4f} kJ/mol (diff vs SIS={fk - sis20.f_kj[k]:+.4f}, t={hk.elapsed_s:.2f}s)")

    # sH 20-hedron occupancy isotherm at 250 K
    f20_map = {1: fft20.f1_a_kj, 2: fft20.f2_kj, 3: sis20.f_kj[3], 4: sis20.f_kj[4], 5: sis20.f_kj[5], 6: sis20.f_kj[6]}
    sh_isotherm_250 = []
    for P_mpa in pressures_mpa:
        f_pa = h2_fugacity_pa(T_SH, P_mpa * 1e6)
        mu_kj = chempot.ideal_gas_chemical_potential(T_SH, f_pa)
        om20, n20, p20 = cage_grand_potential_multi(T_SH, mu_kj, f20_map)
        sh_isotherm_250.append(
            {
                "P_MPa": P_mpa,
                "n_mean_20": n20,
                "omega_20_kj": om20,
                "p20": {str(k): v for k, v in p20.items()},
            }
        )

    results["sh_20hedron"] = {
        "meta": meta20,
        "field_n_grid": fld20.n_grid,
        "field_half_width_aa": fld20.half_width_aa,
        "field_build_s": t_build20,
        "T_K": T_SH,
        "fft": {"f1_kj": fft20.f1_a_kj, "f2_kj": fft20.f2_kj, "elapsed_s": fft20.elapsed_s},
        "sis_n1_to_6": {
            "f_kj": {str(k): v for k, v in sis20.f_kj.items()},
            "se_kj": {str(k): v for k, v in sis20.se_kj.items()},
            "delta_f_kj": {str(k): v for k, v in sis20.delta_f_kj.items()},
            "ess_frac": {str(k): v for k, v in sis20.ess_fraction.items()},
            "elapsed_s": sis20.elapsed_s,
        },
        "is_histo_check": is20_check,
        "isotherm_250K": sh_isotherm_250,
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Exp D results to {OUT_JSON}")


if __name__ == "__main__":
    main()
