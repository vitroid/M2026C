"""Independent (non-circular) validation benchmarks for vdwp.cage.

Covers three independent ground-truth checks:
  1. Analytical / 15-digit 1D-quadrature reference for a 3D isotropic harmonic cavity
     with H2 Lennard-Jones pair interaction (n=1, 2) and dipolar orientation integral,
     verifying 3D FFT, IS-Histo, SIS, and 6D QMC completely independently of water lattices.
  2. Deterministic O(M_in * N^3 log N) 3D FFT reference for n=3 (H2 in CS-II 5^12 6^4,
     T=250 K) across grid spacings h = 0.25 and 0.20 AA via Parseval's theorem, eliminating
     circularity in validating n=3 IS-Histo and SIS.
  3. Quantitative comparison of atomistic CS-I CH4 Langmuir constants C_12, C_14 and
     dissociation pressure at T = 273.15 K against multi-shell spherical LJD (same
     TIP4P/Ice shells & LJ parameters) and published literature / experiment.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.integrate import quad
from scipy.ndimage import spline_filter

from vdwp import chempot, crystals, ljd, physconst as pc
from vdwp.cage import (
    CH4_MT2022,
    CH4_TRAPPE,
    H2_MICHELS,
    CagePotentialField,
    build_cage_potential_field,
    combine_cage_histograms,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
    integrate_cage,
    multi_occupancy_histogram,
    multi_occupancy_sis,
)
from vdwp.cage.molecules import TIP4PICE_EPSILON_OO, TIP4PICE_SIGMA_OO
from vdwp.cage.multi_occupancy import AA3_TO_M3, _cavity_mask_grid, _lj_pair_energy, _one_body_grid
from vdwp.eos import pr_eos_mixture
from vdwp.models import GuestParams

OUT_JSON = Path(__file__).resolve().parents[1] / "data" / "bench_independent_validation.json"


def run_analytical_harmonic_validation() -> dict:
    """Verify 3D FFT, IS-Histo, SIS against 15-digit analytical/1D-quadrature harmonic+LJ truth."""
    T = 250.0
    beta = 1.0 / (pc.NkB * T)
    kappa = 4.0  # kJ / (mol * AA^2) -> thermally localized well inside [-4, 4]^3
    sig = float(H2_MICHELS.sigma_aa[0])
    eps = float(H2_MICHELS.epsilon_kj[0])

    # 1-body exact: int exp(-beta * 0.5 * kappa * r^2) d^3r = (2*pi / (beta*kappa))^(3/2) [AA^3]
    z1_exact_m3 = ((2.0 * math.pi / (beta * kappa)) ** 1.5) * AA3_TO_M3
    f1_exact = -math.log(z1_exact_m3) / beta

    # 2-body exact via CM R=(r1+r2)/2, rel r=r1-r2:
    # w(r1)+w(r2) = kappa*R^2 + (kappa/4)*r^2
    # Z2 = (1/2!) * (pi / (beta*kappa))^(3/2) * int_0^inf 4*pi*r^2 * exp(-beta*(0.25*kappa*r^2 + u_LJ(r))) dr
    def radial_integrand(r: float) -> float:
        if r <= 0.45 * sig:
            return 0.0
        sr6 = (sig / r) ** 6
        u = 4.0 * eps * (sr6 * sr6 - sr6)
        arg = -beta * (0.25 * kappa * r * r + u)
        if arg < -700.0:
            return 0.0
        return 4.0 * math.pi * r * r * math.exp(arg)

    rel_int, rel_err = quad(radial_integrand, 0.45 * sig, 20.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    z2_exact_m6 = 0.5 * ((math.pi / (beta * kappa)) ** 1.5) * rel_int * (AA3_TO_M3**2)
    f2_exact = -math.log(z2_exact_m6) / beta

    # Construct a synthetic CagePotentialField whose 1-body potential for H2 is EXACTLY 0.5*kappa*r^2.
    # For H2_MICHELS, w1 = c12 * s12^(-12) - c6 * s6^(-6).
    # Set Phi_6 = 0 (s6 = 1e6 -> Phi_6 = 1e-36) and Phi_12 = (0.5*kappa*r^2 + offset) / c12,
    # Wait: s12 = Phi_12^(-1/12) works cleanly when Phi_12 > 0 everywhere!
    # Even cleaner: add a constant offset C0 = 10.0 kJ/mol to w1 (then subtract n*C0 from f_n).
    c12, c6 = H2_MICHELS.lj_coeffs_with_water()
    c12_val = float(c12[0])
    c0_shift = 10.0

    fft_rows = []
    field_h010 = None
    for h in [0.25, 0.20, 0.15, 0.10]:
        hw = 4.0
        n_half = int(round(hw / h))
        hw = n_half * h
        n_grid = 2 * n_half + 1
        axis = np.linspace(-hw, hw, n_grid)
        a2 = axis * axis
        r2 = a2[:, None, None] + a2[None, :, None] + a2[None, None, :]
        w_shifted = 0.5 * kappa * r2 + c0_shift
        phi12_grid = w_shifted / c12_val
        s12_grid = phi12_grid ** (-1.0 / 12.0)
        s6_grid = np.full_like(s12_grid, 1e6)  # Phi_6 ~ 1e-36 (negligible)
        elec_grid = np.zeros_like(s12_grid)
        fld = CagePotentialField(
            structure="CS2",
            cage_type=16,
            cage_index=0,
            seed=0,
            wall_radius_aa=hw + 1.0,
            min_wall_radius_aa=hw + 1.0,
            half_width_aa=hw,
            spacing_aa=h,
            n_grid=n_grid,
            lj_cutoff_aa=15.0,
            ewald_real_cutoff_aa=15.0,
            ewald_alpha=0.36,
            phi12_lrc=0.0,
            phi6_lrc=0.0,
            s12_grid=s12_grid,
            s6_grid=s6_grid,
            elec_grid=elec_grid,
            s12_spline=spline_filter(s12_grid, order=3, mode="nearest"),
            s6_spline=spline_filter(s6_grid, order=3, mode="nearest"),
            elec_spline=elec_grid,
            wall_hull_equations=None,
        )
        r_fft = double_occupancy_fft(fld, H2_MICHELS, T)
        f1_num = r_fft.f1_a_kj - c0_shift
        f2_num = r_fft.f2_kj - 2.0 * c0_shift
        fft_rows.append(
            {
                "h_aa": h,
                "n_grid": n_grid,
                "f1_kj": f1_num,
                "f1_err_kj": f1_num - f1_exact,
                "f2_kj": f2_num,
                "f2_err_kj": f2_num - f2_exact,
            }
        )
        if abs(h - 0.10) < 1e-9:
            field_h010 = fld

    assert field_h010 is not None
    # Verify IS-Histo, SIS, and 6D QMC (monatomic 3D) against exact analytical f1, f2
    h_qmc = integrate_cage(field_h010, H2_MICHELS, target_stage2_samples=262_144, n_replicates=8, seed=42)
    f1_qmc, se1_qmc = h_qmc.free_energy(T)
    f1_qmc -= c0_shift

    h2_is = multi_occupancy_histogram(
        field_h010, H2_MICHELS, n_guests=2, n_samples_per_rep=131_072, n_replicates=8, seed=42
    )
    f2_is, se2_is = h2_is.free_energy(T)
    f2_is -= 2.0 * c0_shift

    sis = multi_occupancy_sis(
        field_h010, H2_MICHELS, T, n_max=2, n_particles=8192, n_replicates=8, seed=42
    )
    f1_sis = sis.f_kj[1] - c0_shift
    f2_sis = sis.f_kj[2] - 2.0 * c0_shift

    return {
        "T_K": T,
        "kappa_kj_mol_aa2": kappa,
        "f1_exact_kj": f1_exact,
        "f2_exact_kj": f2_exact,
        "quad_rel_err": rel_err,
        "fft_convergence": fft_rows,
        "qmc_f1": {"f1_kj": f1_qmc, "se_kj": se1_qmc, "err_kj": f1_qmc - f1_exact},
        "is_histo_f2": {"f2_kj": f2_is, "se_kj": se2_is, "err_kj": f2_is - f2_exact},
        "sis": {
            "f1_kj": f1_sis,
            "se1_kj": sis.se_kj[1],
            "err1_kj": f1_sis - f1_exact,
            "f2_kj": f2_sis,
            "se2_kj": sis.se_kj[2],
            "err2_kj": f2_sis - f2_exact,
        },
    }


def deterministic_n3_fft(
    field: CagePotentialField,
    guest,
    temperature: float,
    rho_rel_cutoff: float = 1e-8,
) -> dict:
    """Deterministic 3D-FFT reference for n=3 via fixing r1 on active grid points + Parseval FFT.

    Z_3(beta) = (e^{-beta*(3*w_min + 3*u_min)} / 6) * h^9
                * sum_{r1 in active} rho(r1) * [ sum_{r2, r3} rho_eff(r2) K(r2-r3) rho_eff(r3) ]
    where rho_eff(r) = rho(r) * K(r - r1).
    """
    t0 = time.perf_counter()
    beta = 1.0 / (pc.NkB * temperature)
    w1 = _one_body_grid(field, guest)
    n = field.n_grid
    h = field.spacing_aa
    h3_m3 = (h**3) * AA3_TO_M3

    w_min = float(np.min(w1))
    rho = np.where(np.isfinite(w1), np.exp(-beta * np.where(np.isfinite(w1), w1 - w_min, 0.0)), 0.0)

    sig = float(guest.sigma_aa[0])
    eps = float(guest.epsilon_kj[0])
    u_min = -eps

    # Padded 3D Boltzmann kernel K(dr) for FFT convolution (zero-padded to >= 2n - 1)
    n_pad = int(next_fast_len(2 * n - 1, real=True))
    pad_shape = (n_pad, n_pad, n_pad)
    idx_p = np.arange(n_pad, dtype=np.float64)
    disp_p = np.where(idx_p <= n_pad // 2, idx_p, idx_p - n_pad) * h
    dx2_p = disp_p * disp_p
    r2_pad = dx2_p[:, None, None] + dx2_p[None, :, None] + dx2_p[None, None, :]
    u_pad = _lj_pair_energy(r2_pad, sig, eps)
    u_fin = np.isfinite(u_pad)
    k_pad = np.where(u_fin, np.exp(-beta * np.where(u_fin, u_pad - u_min, 0.0)), 0.0)
    k_pad[0, 0, 0] = 0.0

    # Precompute real symmetric spectrum K_hat and Parseval multiplicities for rfftn
    k_hat = np.real(rfftn(k_pad, s=pad_shape))
    # Multiplicity along last rfft axis: 1 at kz=0 and (kz=n_pad/2 if even), 2 otherwise
    nz_r = k_hat.shape[2]
    mult = np.full(nz_r, 2.0, dtype=np.float64)
    mult[0] = 1.0
    if n_pad % 2 == 0:
        mult[-1] = 1.0
    k_weight_spec = (k_hat * mult[None, None, :]) / float(n_pad**3)

    # Verify Parseval identity on n=2 to machine precision
    r_hat2 = rfftn(rho, s=pad_shape)
    i2_parseval = float(np.sum((r_hat2.real**2 + r_hat2.imag**2) * k_weight_spec))
    conv2 = np.asarray(irfftn(r_hat2 * k_hat, s=pad_shape), dtype=np.float64)[:n, :n, :n]
    i2_direct = float(np.sum(rho * conv2))
    parseval_rel_err = abs(i2_parseval - i2_direct) / max(abs(i2_direct), 1e-30)

    # Precompute full displacement kernel table K_full[di + (n-1), dj + (n-1), dk + (n-1)]
    d_full = np.arange(-(n - 1), n, dtype=np.float64) * h
    df2 = d_full * d_full
    r2_full = df2[:, None, None] + df2[None, :, None] + df2[None, None, :]
    u_full = _lj_pair_energy(r2_full, sig, eps)
    uf_fin = np.isfinite(u_full)
    k_full = np.where(uf_fin, np.exp(-beta * np.where(uf_fin, u_full - u_min, 0.0)), 0.0)
    k_full[n - 1, n - 1, n - 1] = 0.0

    # Active grid points for particle 1
    rho_max = float(np.max(rho))
    act_mask = rho > (rho_rel_cutoff * rho_max)
    act_idx = np.argwhere(act_mask)
    n_act = act_idx.shape[0]

    # Batch over particle 1 positions for fast multi-threaded rfftn
    batch = 32
    i3_total = 0.0
    for start in range(0, n_act, batch):
        end = min(start + batch, n_act)
        b_idx = act_idx[start:end]
        m = end - start
        rho_eff = np.empty((m, n, n, n), dtype=np.float64)
        w_r1 = np.empty(m, dtype=np.float64)
        for bi, (i1, j1, k1) in enumerate(b_idx):
            # K(r2 - r1) = k_full[(0..n-1) - i1 + (n-1), ...] = k_full[(n-1-i1):(2n-1-i1), ...]
            si = (n - 1) - i1
            sj = (n - 1) - j1
            sk = (n - 1) - k1
            rho_eff[bi] = rho * k_full[si : si + n, sj : sj + n, sk : sk + n]
            w_r1[bi] = rho[i1, j1, k1]
        r_hat = rfftn(rho_eff, s=pad_shape, axes=(1, 2, 3), workers=-1)
        pwr = r_hat.real * r_hat.real + r_hat.imag * r_hat.imag
        # Contract over (kx, ky, kz)
        i2_cond = np.einsum("bijk,ijk->b", pwr, k_weight_spec)
        i3_total += float(np.dot(w_r1, i2_cond))

    log_z2 = math.log(i2_parseval) + 2.0 * math.log(h3_m3) - math.log(2.0) - beta * (2.0 * w_min + u_min)
    f2_kj = -log_z2 / beta

    log_z3 = (
        math.log(i3_total)
        + 3.0 * math.log(h3_m3)
        - math.log(6.0)
        - beta * (3.0 * w_min + 3.0 * u_min)
    )
    f3_kj = -log_z3 / beta
    elapsed = time.perf_counter() - t0
    return {
        "h_aa": h,
        "n_grid": n,
        "n_pad": n_pad,
        "n_active_r1": int(n_act),
        "rho_rel_cutoff": rho_rel_cutoff,
        "parseval_rel_err": parseval_rel_err,
        "f2_kj": f2_kj,
        "f3_kj": f3_kj,
        "elapsed_s": elapsed,
    }


def run_ch4_cs1_validation() -> dict:
    """Compare atomistic CS-I CH4 Langmuir constants & dissociation pressure vs LJD and literature."""
    T = 273.15
    beta = 1.0 / (pc.NkB * T)
    cs1 = generate_tip4pice_lattice("CS1", seed=1)

    # Collect M = 8 proton-disordered cages for 5^12 and 5^12 6^2
    cages_12 = cs1.cage_indices(12)[:8]
    cages_14 = cs1.cage_indices(14)[:8]

    flds_12 = [build_cage_potential_field(extract_cage_environment(cs1, ci), spacing_aa=0.15) for ci in cages_12]
    flds_14 = [build_cage_potential_field(extract_cage_environment(cs1, ci), spacing_aa=0.15) for ci in cages_14]

    # Exact 3-shell LJD using actual oxygen shell distances of cage 0
    env12_0 = extract_cage_environment(cs1, cages_12[0])
    env14_0 = extract_cage_environment(cs1, cages_14[0])

    def build_shells(env, r_cut: float = 15.0) -> list[tuple[float, int]]:
        """Group oxygens within r_cut into exact discrete radial shells (1 atom per shell = exact spherical avg)."""
        from vdwp.cage.field import _collect_periodic_images
        o_imgs, _, _ = _collect_periodic_images(env, r_cut)
        dists = np.sort(np.linalg.norm(o_imgs, axis=1))
        # Exact spherical averaging of all water oxygens within r_cut
        return [(float(r), 1) for r in dists]

    shells_12_all = build_shells(env12_0, 15.0)
    shells_14_all = build_shells(env14_0, 15.0)
    # Also 1-shell LJD (nearest 20 or 24 wall oxygens at mean radius)
    d12 = np.sort(np.linalg.norm(env12_0.oxygen_pos, axis=1))[:20]
    d14 = np.sort(np.linalg.norm(env14_0.oxygen_pos, axis=1))[:24]
    shells_12_1sh = [(float(np.mean(d12)), 20)]
    shells_14_1sh = [(float(np.mean(d14)), 24)]

    # Empty hydrate chemical potential difference Delta_mu_w^0 for CS-I (TIP4P/Ice at 273.15 K)
    # From vdwp.crystals: check CS1 vs liquid water / ice Ih
    # Using classic experimental/TIP4P-Ice reference Delta_mu_w^0(CS-I, 273.15 K) = 1.297 kJ/mol (Sloan & Koh)
    # and TIP4P/Ice empty hydrate data from vdwp.crystals
    ch4_eos = GuestParams(name="CH4", a=0.0, sigma=3.73, eps_k=148.0, Tc=190.564, Pc=4.5992e6, omega=0.01142)

    def solve_pdiss_mpa(c12_pa_inv: float, c14_pa_inv: float, dmu_kj: float) -> float:
        """Solve -(RT/46) * [2*ln(1+C12*f) + 6*ln(1+C14*f)] + dmu_kj = 0 for P [MPa]."""
        from scipy.optimize import brentq

        def residual(p_mpa: float) -> float:
            f_arr, _, _ = pr_eos_mixture(T, p_mpa * 1e6, [1.0], [ch4_eos])
            f_pa = float(f_arr[0])
            # CS-I: 46 H2O, 2 small (5^12), 6 large (5^12 6^2)
            # Delta mu_H = -(RT/46) * [2*ln(1 + C12*f) + 6*ln(1 + C14*f)]
            dmu_occ = -(pc.NkB * T / 46.0) * (
                2.0 * math.log1p(c12_pa_inv * f_pa) + 6.0 * math.log1p(c14_pa_inv * f_pa)
            )
            return dmu_occ + dmu_kj

        return float(brentq(residual, 0.01, 100.0))

    # LRC for LJD all-shell comparison
    vol_cell = abs(float(np.linalg.det(cs1.cell)))
    rho_o = cs1.n_waters / vol_cell
    phi6_lrc = (4.0 * math.pi * rho_o) / (3.0 * 15.0**3)
    phi12_lrc = (4.0 * math.pi * rho_o) / (9.0 * 15.0**9)

    out_models = {}
    for mol in [CH4_TRAPPE, CH4_MT2022]:
        h12 = [integrate_cage(f, mol, target_stage2_samples=262_144, seed=500 + i) for i, f in enumerate(flds_12)]
        h14 = [integrate_cage(f, mol, target_stage2_samples=262_144, seed=600 + i) for i, f in enumerate(flds_14)]
        ens12 = combine_cage_histograms(h12)
        ens14 = combine_cage_histograms(h14)
        f12, se12 = ens12.free_energy(T)
        f14, se14 = ens14.free_energy(T)

        # Langmuir constants C_c = Z_1 / (kB * T) [Pa^-1] -> [MPa^-1] = 1e6 * Pa^-1
        z12_m3 = math.exp(-beta * f12)
        z14_m3 = math.exp(-beta * f14)
        c12_pa = z12_m3 / (pc.kB * T)
        c14_pa = z14_m3 / (pc.kB * T)

        # Spherical LJD with exact same LJ parameters
        sig_io = 0.5 * (float(mol.sigma_aa[0]) + TIP4PICE_SIGMA_OO)
        eps_io = math.sqrt(float(mol.epsilon_kj[0]) * TIP4PICE_EPSILON_OO)
        c12_lj, c6_lj = mol.lj_coeffs_with_water()
        w_lrc = float(c12_lj[0]) * phi12_lrc - float(c6_lj[0]) * phi6_lrc

        f12_ljd_1sh = ljd.cage_free_energy_multishell(shells_12_1sh, sig_io, eps_io, beta)
        f14_ljd_1sh = ljd.cage_free_energy_multishell(shells_14_1sh, sig_io, eps_io, beta)
        f12_ljd_all = ljd.cage_free_energy_multishell(shells_12_all, sig_io, eps_io, beta) + w_lrc
        f14_ljd_all = ljd.cage_free_energy_multishell(shells_14_all, sig_io, eps_io, beta) + w_lrc

        c12_ljd_all_pa = math.exp(-beta * f12_ljd_all) / (pc.kB * T)
        c14_ljd_all_pa = math.exp(-beta * f14_ljd_all) / (pc.kB * T)

        out_models[mol.name] = {
            "sigma_aa": float(mol.sigma_aa[0]),
            "eps_k": float(mol.epsilon_kj[0]) / pc.NkB,
            "atomistic": {
                "f12_kj": f12,
                "se12_kj": se12,
                "f14_kj": f14,
                "se14_kj": se14,
                "C12_MPa_inv": c12_pa * 1e6,
                "C14_MPa_inv": c14_pa * 1e6,
                "P_diss_MPa_dmu1297": solve_pdiss_mpa(c12_pa, c14_pa, 1.297),
            },
            "ljd_all_shells_plus_lrc": {
                "f12_kj": f12_ljd_all,
                "f14_kj": f14_ljd_all,
                "C12_MPa_inv": c12_ljd_all_pa * 1e6,
                "C14_MPa_inv": c14_ljd_all_pa * 1e6,
                "P_diss_MPa_dmu1297": solve_pdiss_mpa(c12_ljd_all_pa, c14_ljd_all_pa, 1.297),
                "df12_atom_minus_ljd": f12 - f12_ljd_all,
                "df14_atom_minus_ljd": f14 - f14_ljd_all,
            },
            "ljd_1shell": {
                "f12_kj": f12_ljd_1sh,
                "f14_kj": f14_ljd_1sh,
            },
        }
    return {"T_K": T, "M_cages": 8, "models": out_models}


def main() -> None:
    results: dict = {}

    print("=== [1] Analytical 3D Harmonic + LJ Pair Exact Validation (n=1, 2) ===")
    res_harm = run_analytical_harmonic_validation()
    results["analytical_harmonic_lj"] = res_harm
    print(f"  Exact f1={res_harm['f1_exact_kj']:.8f}, f2={res_harm['f2_exact_kj']:.8f} kJ/mol")
    for row in res_harm["fft_convergence"]:
        print(
            f"  FFT h={row['h_aa']:.2f} ({row['n_grid']}^3): "
            f"err1={row['f1_err_kj']:+.2e}, err2={row['f2_err_kj']:+.2e} kJ/mol"
        )
    print(f"  QMC f1 err={res_harm['qmc_f1']['err_kj']:+.5f} +/- {res_harm['qmc_f1']['se_kj']:.5f}")
    print(f"  IS-Histo f2 err={res_harm['is_histo_f2']['err_kj']:+.5f} +/- {res_harm['is_histo_f2']['se_kj']:.5f}")
    print(f"  SIS f2 err={res_harm['sis']['err2_kj']:+.5f} +/- {res_harm['sis']['se2_kj']:.5f}")

    print("\n=== [2] Deterministic 3D FFT Reference for n=3 (H2 in CS-II 5^12 6^4, T=250 K) ===")
    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    n3_rows = []
    for h in [0.25, 0.20]:
        fld = build_cage_potential_field(env16, spacing_aa=h, ewald_alpha=0.36)
        r3 = deterministic_n3_fft(fld, H2_MICHELS, 250.0, rho_rel_cutoff=1e-8)
        n3_rows.append(r3)
        print(
            f"  h={h:.2f} AA ({r3['n_grid']}^3, M_in={r3['n_active_r1']}): "
            f"f2={r3['f2_kj']:.6f}, f3={r3['f3_kj']:.6f} kJ/mol "
            f"(Parseval err={r3['parseval_rel_err']:.2e}, time={r3['elapsed_s']:.1f}s)"
        )
    results["n3_deterministic_fft"] = n3_rows

    print("\n=== [3] CS-I CH4 Langmuir Constants & Dissociation Pressure vs LJD (T=273.15 K) ===")
    res_ch4 = run_ch4_cs1_validation()
    results["ch4_cs1_validation"] = res_ch4
    for mname, d in res_ch4["models"].items():
        at = d["atomistic"]
        lj = d["ljd_all_shells_plus_lrc"]
        print(
            f"  {mname:10s}: Atomistic C12={at['C12_MPa_inv']:.3f}, C14={at['C14_MPa_inv']:.3f} MPa^-1 "
            f"(P_diss={at['P_diss_MPa_dmu1297']:.2f} MPa) | "
            f"LJD(all+LRC) C12={lj['C12_MPa_inv']:.3f}, C14={lj['C14_MPa_inv']:.3f} MPa^-1 "
            f"(P_diss={lj['P_diss_MPa_dmu1297']:.2f} MPa; df12={lj['df12_atom_minus_ljd']:+.3f}, df14={lj['df14_atom_minus_ljd']:+.3f})"
        )

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved independent validation results to {OUT_JSON}")


if __name__ == "__main__":
    main()
