"""Exp A: Ablation benchmarks for 3D potential-field decomposition.

Evaluates:
  1. Direct tricubic B-spline interpolation of (Phi_12, Phi_6) vs.
     smooth effective-distance transform (s_12 = Phi_12^(-1/12), s_6 = Phi_6^(-1/6))
     across grid spacings h = 0.20, 0.15, 0.10 AA for 5 representative molecules.
  2. Systematic bias from cubic-grid corner spillover into neighboring cages when
     the strict single-cage inscribed-sphere mask |r| <= R_cav is omitted vs. enforced.
  3. Ewald splitting-parameter (alpha) invariance check across the full 3D grid.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from vdwp import physconst as pc
from vdwp.cage import (
    CH4_MT2022,
    H2_MICHELS,
    build_cage_potential_field,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
    make_br2_lj,
    make_br2_sigma_hole,
    make_ch3br_opls,
    make_co2_epm2,
    place_molecule_batch,
)
from vdwp.cage.multi_occupancy import AA3_TO_M3, _cage_cavity_radius, _lj_pair_energy
from scipy.fft import irfftn, next_fast_len, rfftn

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "exp_a_ablation.json"


def eval_direct_phi_spline(
    field,
    site_coords: np.ndarray,
    mol,
    phi12_spline: np.ndarray,
    phi6_spline: np.ndarray,
) -> np.ndarray:
    """Evaluate energy using direct tricubic B-spline on raw Phi_12 and Phi_6 (no transform)."""
    n_cfg = site_coords.shape[0]
    inv_h = 1.0 / field.spacing_aa
    idx = (site_coords + field.half_width_aa) * inv_h
    in_bounds = np.all((idx >= 0.0) & (idx <= (field.n_grid - 1)), axis=(1, 2))
    energies = np.full(n_cfg, np.inf, dtype=np.float64)
    if not np.any(in_bounds):
        return energies

    idx_ok = idx[in_bounds]
    m_ok = idx_ok.shape[0]
    e_ok = np.zeros(m_ok, dtype=np.float64)

    lj_idx = mol.lj_site_indices
    if lj_idx.size > 0:
        c12, c6 = mol.lorentz_berthelot_with_water()
        pts_lj = idx_ok[:, lj_idx, :].reshape(-1, 3).T
        p12 = np.asarray(
            map_coordinates(phi12_spline, pts_lj, order=3, mode="nearest", prefilter=False),
            dtype=np.float64,
        ).reshape(m_ok, lj_idx.size)
        p6 = np.asarray(
            map_coordinates(phi6_spline, pts_lj, order=3, mode="nearest", prefilter=False),
            dtype=np.float64,
        ).reshape(m_ok, lj_idx.size)
        e_ok += p12 @ c12[lj_idx] - p6 @ c6[lj_idx]

    q_idx = mol.charge_site_indices
    if q_idx.size > 0:
        pts_q = idx_ok[:, q_idx, :].reshape(-1, 3).T
        phi_el = np.asarray(
            map_coordinates(field.elec_spline, pts_q, order=3, mode="nearest", prefilter=False),
            dtype=np.float64,
        ).reshape(m_ok, q_idx.size)
        e_ok += phi_el @ mol.charge_e[q_idx]

    energies[in_bounds] = e_ok
    return energies


def double_occupancy_fft_unmasked(field, guest, temperature: float) -> tuple[float, float]:
    """Compute grid f1 and FFT f2 WITHOUT the inscribed-sphere mask (cube corners included)."""
    c12, c6 = guest.lorentz_berthelot_with_water()
    phi12 = np.maximum(field.s12_grid, 1e-2) ** (-12)
    phi6 = np.maximum(field.s6_grid, 1e-2) ** (-6)
    w1 = float(c12[0]) * phi12 - float(c6[0]) * phi6

    beta = 1.0 / (pc.NkB * temperature)
    n = field.n_grid
    h = field.spacing_aa
    h3_m3 = (h**3) * AA3_TO_M3

    w_min = float(np.min(w1))
    rho = np.exp(-beta * (w1 - w_min))
    f1 = -(math.log(float(np.sum(rho)) * h3_m3) - beta * w_min) / beta

    sig = float(guest.sigma_aa[0])
    eps = float(guest.epsilon_kj[0])
    n_pad = int(next_fast_len(2 * n - 1, real=True))
    pad_shape = (n_pad, n_pad, n_pad)
    idx = np.arange(n_pad, dtype=np.float64)
    disp = np.where(idx <= n_pad // 2, idx, idx - n_pad) * h
    dx2 = disp * disp
    r2_pad = dx2[:, None, None] + dx2[None, :, None] + dx2[None, None, :]
    u_min = -eps
    u_pad = _lj_pair_energy(r2_pad, sig, eps)
    u_fin = np.isfinite(u_pad)
    k_boltz = np.where(u_fin, np.exp(-beta * np.where(u_fin, u_pad - u_min, 0.0)), 0.0)
    k_boltz[0, 0, 0] = 0.0

    conv = np.asarray(
        irfftn(rfftn(rho, s=pad_shape) * rfftn(k_boltz, s=pad_shape), s=pad_shape),
        dtype=np.float64,
    )[:n, :n, :n]
    conv = np.maximum(conv, 0.0)
    i_shift = float(np.sum(rho * conv))
    log_z2 = (
        math.log(i_shift)
        + 2.0 * math.log(h3_m3)
        - math.log(2.0)
        - beta * (2.0 * w_min + u_min)
    )
    f2 = -log_z2 / beta
    return f1, f2


def main() -> None:
    results: dict = {}

    # --- 1. Build TS-I 15-hedron fields across h = 0.20, 0.15, 0.10 AA ---
    ts1 = generate_tip4pice_lattice("TS1", seed=1)
    env15 = extract_cage_environment(ts1, ts1.cage_indices(15)[0])

    # Ewald alpha invariance check
    f_a1 = build_cage_potential_field(env15, spacing_aa=0.20, ewald_alpha=0.32)
    f_a2 = build_cage_potential_field(env15, spacing_aa=0.20, ewald_alpha=0.40)
    diff_el = f_a1.elec_grid - f_a2.elec_grid
    diff_centered = diff_el - np.mean(diff_el)
    results["ewald_alpha_invariance"] = {
        "alpha1": 0.32,
        "alpha2": 0.40,
        "std_kj_mol_e": float(np.std(diff_centered)),
        "max_kj_mol_e": float(np.max(np.abs(diff_centered))),
    }
    print(
        f"[Ewald alpha invariance] std={results['ewald_alpha_invariance']['std_kj_mol_e']:.3e}, "
        f"max={results['ewald_alpha_invariance']['max_kj_mol_e']:.3e} kJ/(mol*e)"
    )

    molecules = [
        CH4_MT2022,
        make_br2_lj(),
        make_br2_sigma_hole(),
        make_co2_epm2(),
        make_ch3br_opls(),
    ]

    # Pre-generate common test configurations per molecule (500 configs each, well inside cage)
    rng = np.random.default_rng(202601)
    ref_field = build_cage_potential_field(env15, spacing_aa=0.10, ewald_alpha=0.36)
    test_configs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mol in molecules:
        r_max = min(1.8, ref_field.half_width_aa - mol.max_site_radius_aa - 0.15)
        n_cfg = 600
        # Uniform in ball B(0, r_max)
        u_r = rng.random(n_cfg)
        u_c = 2.0 * rng.random(n_cfg) - 1.0
        u_p = 2.0 * np.pi * rng.random(n_cfg)
        rad = r_max * np.cbrt(u_r)
        st = np.sqrt(np.maximum(1.0 - u_c * u_c, 0.0))
        com = np.stack([rad * st * np.cos(u_p), rad * st * np.sin(u_p), rad * u_c], axis=1)
        u_rot = (
            None
            if mol.shape == "monatomic"
            else rng.random((n_cfg, 2 if mol.shape == "linear" else 3))
        )
        sc = place_molecule_batch(com, u_rot, mol)
        e_exact = ref_field.evaluate_molecule_exact(sc, mol)
        test_configs[mol.name] = (sc, e_exact)

    ablation_rows = []
    scatter_data: dict[str, dict] = {}
    for h in [0.20, 0.15, 0.10]:
        tb0 = time.perf_counter()
        fld = ref_field if abs(h - 0.10) < 1e-9 else build_cage_potential_field(env15, spacing_aa=h, ewald_alpha=0.36)
        t_build = time.perf_counter() - tb0

        # Raw Phi_12 and Phi_6 grids -> direct tricubic B-spline without smooth transform
        raw_phi12 = np.maximum(fld.s12_grid, 1e-2) ** (-12)
        raw_phi6 = np.maximum(fld.s6_grid, 1e-2) ** (-6)
        raw_phi12_sp = spline_filter(raw_phi12, order=3, mode="nearest")
        raw_phi6_sp = spline_filter(raw_phi6, order=3, mode="nearest")

        print(f"\n--- Grid spacing h = {h:.2f} AA (n={fld.n_grid}^3, build={t_build:.2f}s) ---")
        for mol in molecules:
            sc, e_exact = test_configs[mol.name]
            e_smooth = fld.evaluate_molecule_batch(sc, mol, order=3)
            e_linear = fld.evaluate_molecule_batch(sc, mol, order=1)
            e_direct = eval_direct_phi_spline(fld, sc, mol, raw_phi12_sp, raw_phi6_sp)

            mask = np.isfinite(e_exact) & (e_exact < 20.0) & np.isfinite(e_smooth) & np.isfinite(e_direct)
            err_smooth = e_smooth[mask] - e_exact[mask]
            err_linear = e_linear[mask] - e_exact[mask]
            err_direct = e_direct[mask] - e_exact[mask]

            row = {
                "h_aa": h,
                "n_grid": fld.n_grid,
                "molecule": mol.name,
                "n_eval": int(np.sum(mask)),
                "smooth_cubic_rms_kj": float(np.sqrt(np.mean(err_smooth**2))),
                "smooth_cubic_max_kj": float(np.max(np.abs(err_smooth))),
                "smooth_linear_rms_kj": float(np.sqrt(np.mean(err_linear**2))),
                "smooth_linear_max_kj": float(np.max(np.abs(err_linear))),
                "direct_cubic_rms_kj": float(np.sqrt(np.mean(err_direct**2))),
                "direct_cubic_max_kj": float(np.max(np.abs(err_direct))),
            }
            ablation_rows.append(row)
            print(
                f"  {mol.name:10s} (N={row['n_eval']:3d}): "
                f"Smooth-Cubic RMS={row['smooth_cubic_rms_kj']:.2e} (max={row['smooth_cubic_max_kj']:.2e}) | "
                f"Direct-Cubic RMS={row['direct_cubic_rms_kj']:.2e} (max={row['direct_cubic_max_kj']:.2e}) | "
                f"Smooth-Lin RMS={row['smooth_linear_rms_kj']:.2e}"
            )
            if abs(h - 0.10) < 1e-9:
                scatter_data[mol.name] = {
                    "e_exact": e_exact[mask].tolist(),
                    "err_smooth_cubic": err_smooth.tolist(),
                    "err_direct_cubic": err_direct.tolist(),
                }

    results["interpolation_ablation"] = ablation_rows
    results["scatter_h010"] = scatter_data

    # --- 2. Corner-spillover bias ablation (inscribed-sphere mask vs unmasked cube) ---
    print("\n--- Inscribed-Sphere Mask Ablation (CS-II 12-hedron & 16-hedron, T=250 K) ---")
    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    mask_rows = []
    for cage_type in [12, 16]:
        env = extract_cage_environment(cs2, cs2.cage_indices(cage_type)[0])
        # Build field with slightly wider box L = min_wall - 0.35 or default to inspect spillover
        for label, hw in [("default", None), ("wide_cube", round((env.min_wall_radius_aa - 0.25) / 0.10) * 0.10)]:
            fld = build_cage_potential_field(env, spacing_aa=0.10, half_width_aa=hw, ewald_alpha=0.36)
            r_cav = _cage_cavity_radius(fld)
            corner_r = math.sqrt(3.0) * fld.half_width_aa
            for guest in [H2_MICHELS, CH4_MT2022]:
                r_masked = double_occupancy_fft(fld, guest, 250.0)
                f1_unm, f2_unm = double_occupancy_fft_unmasked(fld, guest, 250.0)
                row = {
                    "cage_type": cage_type,
                    "box_mode": label,
                    "half_width_aa": fld.half_width_aa,
                    "corner_r_aa": corner_r,
                    "r_cav_aa": r_cav,
                    "min_wall_r_aa": fld.min_wall_radius_aa,
                    "guest": guest.name,
                    "f1_masked_kj": r_masked.f1_a_kj,
                    "f1_unmasked_kj": f1_unm,
                    "delta_f1_kj": f1_unm - r_masked.f1_a_kj,
                    "f2_masked_kj": r_masked.f2_kj,
                    "f2_unmasked_kj": f2_unm,
                    "delta_f2_kj": f2_unm - r_masked.f2_kj,
                }
                mask_rows.append(row)
                print(
                    f"  CS2 {cage_type}-hed [{label:9s}, L={fld.half_width_aa:.2f}, sqrt3*L={corner_r:.2f}, R_cav={r_cav:.2f}] "
                    f"{guest.name:10s}: df1={row['delta_f1_kj']:+.4f}, df2={row['delta_f2_kj']:+.4f} kJ/mol"
                )
    results["corner_mask_ablation"] = mask_rows

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Exp A results to {OUT_JSON}")


if __name__ == "__main__":
    main()
