"""Exp E: Exact 2-body marginal spatial probability densities from 3D FFT convolution.

Computes and saves 2D equatorial (z=0) and radial probability profiles in TIP4P/Ice
CS-II 16-hedron (5^12 6^4, h = 0.10 AA, T = 250 K) for:
  1. Single-occupancy H2 (1-body Boltzmann density)
  2. Pure double-occupancy H2 + H2 (2-body marginal density from 3D FFT)
  3. Heterogeneous double-occupancy CH4 + H2 (both CH4 and H2 2-body marginals via
     swapping guest_a / guest_b, also verifying symmetry f2(A,B) == f2(B,A) to 1e-12)
  4. Tight pure double-occupancy CH4 + CH4 (for tight-cage contrast & summary table)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vdwp import physconst as pc
from vdwp.cage import (
    CH4_TRAPPE,
    H2_MICHELS,
    build_cage_potential_field,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
)
from vdwp.cage.multi_occupancy import _one_body_grid

OUT_NPZ = Path(__file__).resolve().parents[1] / "data" / "exp_e_fft_densities.npz"
OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "exp_e_fft_densities_summary.json"


def radial_profile(prob_grid: np.ndarray, axis: np.ndarray, r_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute radial probability distribution P(r) dr = sum_{r in bin} prob_grid / dr [AA^-1]."""
    a2 = axis * axis
    r = np.sqrt(a2[:, None, None] + a2[None, :, None] + a2[None, None, :])
    hist, _ = np.histogram(r.ravel(), bins=r_edges, weights=prob_grid.ravel())
    dr = np.diff(r_edges)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    return r_centers, hist / dr


def main() -> None:
    T_REF = 250.0
    beta = 1.0 / (pc.NkB * T_REF)

    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)
    axis = fld16.axis_coords
    h = fld16.spacing_aa
    mid = fld16.n_grid // 2

    # 1-body density for H2 and CH4
    w1_h2 = _one_body_grid(fld16, H2_MICHELS)
    w1_h2_min = float(np.min(w1_h2))
    p1_h2 = np.where(np.isfinite(w1_h2), np.exp(-beta * np.where(np.isfinite(w1_h2), w1_h2 - w1_h2_min, 0.0)), 0.0)
    p1_h2 /= float(np.sum(p1_h2))

    w1_ch4 = _one_body_grid(fld16, CH4_TRAPPE)
    w1_ch4_min = float(np.min(w1_ch4))
    p1_ch4 = np.where(np.isfinite(w1_ch4), np.exp(-beta * np.where(np.isfinite(w1_ch4), w1_ch4 - w1_ch4_min, 0.0)), 0.0)
    p1_ch4 /= float(np.sum(p1_ch4))

    # 2-body FFT results
    r_h2_h2 = double_occupancy_fft(fld16, H2_MICHELS, T_REF)
    r_ch4_h2 = double_occupancy_fft(fld16, CH4_TRAPPE, T_REF, guest_b=H2_MICHELS)
    r_h2_ch4 = double_occupancy_fft(fld16, H2_MICHELS, T_REF, guest_b=CH4_TRAPPE)
    r_ch4_ch4 = double_occupancy_fft(fld16, CH4_TRAPPE, T_REF)

    sym_diff = abs(r_ch4_h2.f2_kj - r_h2_ch4.f2_kj)
    print(f"H2+H2     : f2={r_h2_h2.f2_kj:.5f} kJ/mol, <W2>={r_h2_h2.mean_energy_kj:.4f}, t={r_h2_h2.elapsed_s*1e3:.1f} ms")
    print(f"CH4+H2    : f2={r_ch4_h2.f2_kj:.5f} kJ/mol, <W2>={r_ch4_h2.mean_energy_kj:.4f}, t={r_ch4_h2.elapsed_s*1e3:.1f} ms")
    print(f"H2+CH4    : f2={r_h2_ch4.f2_kj:.5f} kJ/mol (A<->B symmetry diff={sym_diff:.2e})")
    print(f"CH4+CH4   : f2={r_ch4_ch4.f2_kj:.5f} kJ/mol, <W2>={r_ch4_ch4.mean_energy_kj:.4f}, t={r_ch4_ch4.elapsed_s*1e3:.1f} ms")

    # Convert probability per voxel -> volumetric probability density [AA^-3] for 2D slices
    dV = h**3
    r_edges = np.linspace(0.0, 3.6, 73)
    rc, rad_h2_1 = radial_profile(p1_h2, axis, r_edges)
    _, rad_h2_2 = radial_profile(r_h2_h2.marginal_density_b, axis, r_edges)
    _, rad_ch4_1 = radial_profile(p1_ch4, axis, r_edges)
    _, rad_ch4_mix = radial_profile(r_h2_ch4.marginal_density_b, axis, r_edges)
    _, rad_h2_mix = radial_profile(r_ch4_h2.marginal_density_b, axis, r_edges)
    _, rad_ch4_2 = radial_profile(r_ch4_ch4.marginal_density_b, axis, r_edges)

    # Mean radii <r>
    a2 = axis * axis
    r_grid = np.sqrt(a2[:, None, None] + a2[None, :, None] + a2[None, None, :])

    def mean_r(p: np.ndarray) -> float:
        return float(np.sum(p * r_grid))

    summary = {
        "T_K": T_REF,
        "h_aa": h,
        "n_grid": fld16.n_grid,
        "wall_radius_aa": fld16.wall_radius_aa,
        "H2_single": {"f1_kj": r_h2_h2.f1_a_kj, "mean_r_aa": mean_r(p1_h2)},
        "H2_H2": {
            "f2_kj": r_h2_h2.f2_kj,
            "mean_w2_kj": r_h2_h2.mean_energy_kj,
            "elapsed_ms": r_h2_h2.elapsed_s * 1e3,
            "mean_r_aa": mean_r(r_h2_h2.marginal_density_b),
        },
        "CH4_single": {"f1_kj": r_ch4_h2.f1_a_kj, "mean_r_aa": mean_r(p1_ch4)},
        "CH4_H2": {
            "f2_kj": r_ch4_h2.f2_kj,
            "ab_symmetry_diff_kj": sym_diff,
            "mean_w2_kj": r_ch4_h2.mean_energy_kj,
            "elapsed_ms": r_ch4_h2.elapsed_s * 1e3,
            "mean_r_ch4_aa": mean_r(r_h2_ch4.marginal_density_b),
            "mean_r_h2_aa": mean_r(r_ch4_h2.marginal_density_b),
        },
        "CH4_CH4": {
            "f2_kj": r_ch4_ch4.f2_kj,
            "mean_w2_kj": r_ch4_ch4.mean_energy_kj,
            "elapsed_ms": r_ch4_ch4.elapsed_s * 1e3,
            "mean_r_aa": mean_r(r_ch4_ch4.marginal_density_b),
        },
    }
    print("Mean radii [AA]:", {k: v for k, v in summary.items() if isinstance(v, dict)})

    np.savez_compressed(
        OUT_NPZ,
        axis=axis,
        r_centers=rc,
        # 2D z=0 slices [AA^-3]
        slice_z_h2_1=p1_h2[:, :, mid] / dV,
        slice_z_h2_2=r_h2_h2.marginal_density_b[:, :, mid] / dV,
        slice_z_ch4_1=p1_ch4[:, :, mid] / dV,
        slice_z_ch4_mix=r_h2_ch4.marginal_density_b[:, :, mid] / dV,
        slice_z_h2_mix=r_ch4_h2.marginal_density_b[:, :, mid] / dV,
        slice_z_ch4_2=r_ch4_ch4.marginal_density_b[:, :, mid] / dV,
        # Projected xy densities (integrated over z) [AA^-2] — smoother view of 3D shells
        proj_xy_h2_1=np.sum(p1_h2, axis=2) / (h * h),
        proj_xy_h2_2=np.sum(r_h2_h2.marginal_density_b, axis=2) / (h * h),
        proj_xy_ch4_mix=np.sum(r_h2_ch4.marginal_density_b, axis=2) / (h * h),
        proj_xy_h2_mix=np.sum(r_ch4_h2.marginal_density_b, axis=2) / (h * h),
        # Radial distributions P(r) [AA^-1]
        rad_h2_1=rad_h2_1,
        rad_h2_2=rad_h2_2,
        rad_ch4_1=rad_ch4_1,
        rad_ch4_mix=rad_ch4_mix,
        rad_h2_mix=rad_h2_mix,
        rad_ch4_2=rad_ch4_2,
        # Wall oxygen projections for geometric reference
        wall_oxygens=env16.oxygen_pos[np.argsort(np.linalg.norm(env16.oxygen_pos, axis=1))[:28]],
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Exp E densities to {OUT_NPZ} and {OUT_JSON}")


if __name__ == "__main__":
    main()
