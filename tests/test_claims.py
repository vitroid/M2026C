"""Automated verification suite for M2026C scientific claims and manuscript sync.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import unittest

try:
    import yaml
except ImportError:
    yaml = None

try:
    import numpy as np
    import scipy.integrate as sp_integrate
    import vdwp
    from vdwp import physconst as pc
    from vdwp.cage import (
        CH4_MT2022,
        CH4_TRAPPE,
        H2_MICHELS,
        CagePotentialField,
        double_occupancy_fft,
        make_br2_lj,
        make_ch3br_opls,
        make_co2_epm2,
    )
    from vdwp.cage.lattice import TIP4PICE_D_OM, TIP4PICE_Q_H, TIP4PICE_Q_M
    from vdwp.cage.molecules import TIP4PICE_EPSILON_OO, TIP4PICE_SIGMA_OO

    HAS_VDWP_CAGE = True
except ImportError:
    HAS_VDWP_CAGE = False


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MANUSCRIPT_FILES = [
    REPO_ROOT / "manuscript" / "M2026C-v3.tex",
    REPO_ROOT / "manuscript" / "M2026C-ja-v3.tex",
]


def _load_json(filename: str) -> dict:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


class TestM2026CClaims(unittest.TestCase):
    """Verify machine-readable specifications, EN/JA manuscript sync, and Claims C1--C6."""

    def test_00_metadata_and_manuscript_sync(self):
        """Ensure UTF-8 Agent-Native files parse cleanly and EN/JA manuscripts stay synchronized."""
        required_files = [
            "AGENTS.md",
            "claims.yaml",
            "EXPLORATION.md",
            "CITATION.cff",
            "LICENSE",
            "README.md",
            ".github/ISSUE_TEMPLATE/peer-review.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
        ]
        for rel in required_files:
            fpath = REPO_ROOT / rel
            self.assertTrue(fpath.exists(), f"Missing required Agent-Native file: {rel}")
            raw = fpath.read_text(encoding="utf-8")
            self.assertTrue(raw.strip(), f"Required file is empty: {rel}")
            self.assertNotRegex(raw, r"\{\{[A-Z0-9_]+\}\}", f"Unfilled template placeholder in {rel}")

        if yaml is not None:
            for yname in ("claims.yaml", "CITATION.cff"):
                parsed = yaml.safe_load((REPO_ROOT / yname).read_text(encoding="utf-8"))
                self.assertIsInstance(parsed, dict, f"{yname} did not parse as a YAML mapping")
            claims_doc = yaml.safe_load((REPO_ROOT / "claims.yaml").read_text(encoding="utf-8"))
            self.assertEqual([c["id"] for c in claims_doc["claims"]], ["C1", "C2", "C3", "C4", "C5", "C6"])
            self.assertGreaterEqual(len(claims_doc["assumptions"]), 5)
            self.assertGreaterEqual(len(claims_doc["non_claims"]), 4)

        # Ensure README and canonical manuscripts never regress to the old v1 "Exact" title
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Fast and Accurate Atomistic Cage Free-Energy Integration", readme)
        self.assertNotIn("Fast and Exact", readme)

        # Cross-language Appendix A force-field & global parameter sync checks
        sync_tokens = [
            "3.1668",   # TIP4P/Ice sigma_OO
            "0.88211",  # TIP4P/Ice eps_OO
            "0.5897",   # TIP4P/Ice q_H
            "0.1577",   # TIP4P/Ice d_OM
            "2.958",    # H2 Michels sigma
            "36.7",     # H2 Michels eps/kB
            "3.730",    # CH4 TraPPE sigma
            "3.758",    # CH4 MT2022 sigma
            "0.6512",   # CO2 EPM2 q_C
            "1.939",    # CH3Br r_CBr
            "3.0676",   # THF sigma_O
            "3.9833",   # THF sigma_C
            "0.36",     # Ewald alpha
            "M2026C-v3",
            "swh:1:rel:fc2d0ce927dea5610b9c4bccc38ad083e002f915",
            "swh:1:rel:0b70dec659d6202a7ef1cd7beb98f306a201bf87",
        ]
        for tex_path in MANUSCRIPT_FILES:
            self.assertTrue(tex_path.exists(), f"Missing manuscript: {tex_path}")
            tex = tex_path.read_text(encoding="utf-8")
            self.assertNotIn("Fast and Exact", tex, f"Legacy v1 title found in {tex_path.name}")
            self.assertNotIn(
                "active cells inside the inscribed sphere",
                tex,
                f"Legacy inscribed-sphere wording found in {tex_path.name}",
            )
            for tok in sync_tokens:
                self.assertIn(tok, tex, f"Parameter token {tok!r} missing from {tex_path.name}")

    def test_C1_field_accuracy_and_masks(self):
        """Claim C1: Ewald alpha-invariance, O(h^4) effective-distance B-spline, and single-cage masks."""
        exp_a = _load_json("exp_a_ablation.json")
        ew = exp_a["ewald_alpha_invariance"]
        self.assertAlmostEqual(ew["std_kj_mol_e"], 5.17e-7, delta=1.0e-8)
        self.assertAlmostEqual(ew["max_kj_mol_e"], 2.24e-6, delta=2.0e-8)

        # Verify h=0.10 AA smooth cubic RMS errors and raw cubic spline blowup
        h010 = {
            r["molecule"]: r
            for r in exp_a["interpolation_ablation"]
            if math.isclose(r["h_aa"], 0.10, abs_tol=1e-9)
        }
        self.assertAlmostEqual(h010["CH4_MT2022"]["smooth_cubic_rms_kj"], 1.167e-4, delta=5.0e-6)
        self.assertAlmostEqual(h010["Br2_LJ"]["smooth_cubic_rms_kj"], 1.911e-4, delta=5.0e-6)
        self.assertAlmostEqual(h010["CO2_EPM2"]["smooth_cubic_rms_kj"], 2.016e-4, delta=5.0e-6)
        self.assertAlmostEqual(h010["CH3Br_OPLS"]["smooth_cubic_rms_kj"], 3.457e-4, delta=5.0e-6)
        self.assertGreater(h010["CO2_EPM2"]["direct_cubic_rms_kj"], 1.0e4)
        self.assertGreater(h010["CH3Br_OPLS"]["direct_cubic_rms_kj"], 2.0e4)

        # Verify high-energy relative RMS <= 2.3e-5 in [100, 500] kJ/mol
        abl = _load_json("bench_sampling_and_interp_ablations.json")
        for row in abl["high_energy_interp"]["ts1_15_energy_bands"]:
            self.assertLessEqual(row["bands"]["100_500"]["rel_rms"], 2.35e-5)

        # Verify unmasked corner spillover (-40.46 kJ/mol for CH4+CH4 in CS-II 16-hed)
        cs2_ch4 = [
            r
            for r in exp_a["corner_mask_ablation"]
            if r["cage_type"] == 16 and r["box_mode"] == "default" and r["guest"] == "CH4_MT2022"
        ][0]
        self.assertAlmostEqual(cs2_ch4["delta_f2_kj"], -40.456, delta=0.02)

        # Verify inscribed sphere truncation bias (+0.138 kJ/mol at n=5 in sH 5^12 6^8)
        sens = _load_json("bench_physical_sensitivity.json")["sh_hull_and_sis_conv"]
        f5_hull = [
            r for r in sens["sis_convergence_hull"]
            if r["n_particles"] == 16384 and r["mcmc_steps"] == 8 and r["proposal_temp_k"] == 600.0
        ][0]["f_kj"]["5"]
        f5_sphere = sens["sis_sphere_16k"]["f_kj"]["5"]
        self.assertAlmostEqual(f5_sphere - f5_hull, 0.138, delta=0.005)

        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("40.46", tex)
            self.assertIn("0.138", tex)

    def test_C2_speedup_and_stratified_qmc(self):
        """Claim C2: Polar evaluation speedups (181--432x), 2x2 ablation, and R=32 unbiasedness."""
        exp_b = _load_json("exp_b_fair_ablation.json")
        s1 = {r["molecule"]: r for r in exp_b["stage1_eval_speedup"]}
        self.assertAlmostEqual(s1["CO2_EPM2"]["eval_speedup"], 347.5, delta=1.0)
        self.assertAlmostEqual(s1["CH3Br_OPLS"]["eval_speedup"], 338.7, delta=1.0)
        self.assertAlmostEqual(s1["THF_CJ"]["eval_speedup"], 370.8, delta=1.0)
        # Single-guest nonpolar break-even > 1e6 at h=0.10 AA (Non-Claim NC2)
        self.assertGreater(s1["CH4_MT2022"]["breakeven_configs"], 1.0e6)

        abl = _load_json("bench_sampling_and_interp_ablations.json")
        ew_cfg = {c["label"]: c["molecules"]["THF_CJ"] for c in abl["ewald_sensitivity"]["ewald_configs"]}
        self.assertAlmostEqual(ew_cfg["coarse_1e-5"]["eval_speedup"], 181.2, delta=1.0)
        self.assertAlmostEqual(ew_cfg["strict_1e-8"]["eval_speedup"], 431.8, delta=1.0)
        self.assertAlmostEqual(ew_cfg["coarse_1e-5"]["end_to_end_1guest_1M_h010_speedup"], 26.2, delta=0.5)
        self.assertAlmostEqual(ew_cfg["strict_1e-8"]["end_to_end_1guest_1M_h015_speedup"], 138.7, delta=0.5)

        # 2x2 sampling ablation on CS-II THF & TS-I CH3Br
        cases = abl["sampling_2x2"]["cases"]
        cs2_thf_sp = cases["CS2_16_THF"]["strat_prng"][-1]["se_kj"]
        cs2_thf_ss = cases["CS2_16_THF"]["strat_sobol"][-1]["se_kj"]
        self.assertAlmostEqual(cs2_thf_ss, 0.00207, delta=2.0e-4)
        self.assertGreater(cs2_thf_sp / cs2_thf_ss, 2.8)

        ts1_ch3br_sp = cases["TS1_15_CH3Br"]["strat_prng"][-1]["se_kj"]
        ts1_ch3br_ss = cases["TS1_15_CH3Br"]["strat_sobol"][-1]["se_kj"]
        self.assertAlmostEqual(ts1_ch3br_ss, 0.00192, delta=2.0e-4)
        self.assertGreater(ts1_ch3br_sp / ts1_ch3br_ss, 4.3)

        # R=32 unbiasedness check on TS-I THF
        r32 = abl["sampling_2x2"]["r32_reliability"]
        diff_273 = abs(r32["T273_strat_R32"]["f_kj"] - r32["T273_unstrat_R32"]["f_kj"])
        comb_se_273 = math.hypot(r32["T273_strat_R32"]["se_kj"], r32["T273_unstrat_R32"]["se_kj"])
        self.assertLess(diff_273 / comb_se_273, 0.1)

    def test_C3_proton_disorder_ensemble(self):
        """Claim C3: Proton-disorder variance, exact annealed vs quenched means, and Table 4 sync."""
        exp_c = _load_json("exp_c_proton_disorder.json")
        self.assertAlmostEqual(exp_c["CS2_16"]["field_build_total_s"], 84.40, delta=0.2)
        self.assertAlmostEqual(exp_c["TS1_15"]["field_build_total_s"], 50.71, delta=0.2)

        ts1_thf = exp_c["TS1_15"]["molecules"]["THF_CJ"]
        self.assertAlmostEqual(ts1_thf["cage_std_kj"], 0.5180, delta=5.0e-4)
        self.assertAlmostEqual(ts1_thf["cage_range_kj"], 1.898, delta=2.0e-3)
        ann = ts1_thf["running_M"][-1]["f_ens_kj"]
        quench = ts1_thf["running_M"][-1]["arith_mean_kj"]
        self.assertAlmostEqual(ann, 126.268, delta=1.0e-3)
        self.assertAlmostEqual(quench, 126.322, delta=1.0e-3)
        self.assertAlmostEqual(quench - ann, 0.0544, delta=1.0e-3)

        # Ensure manuscripts carry the exact sample quenched values (not the approximate 126.327)
        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("126.322", tex, f"Exact TS-I THF quenched mean missing in {tex_path.name}")
            self.assertIn("121.085", tex, f"Exact TS-I CH3Br quenched mean missing in {tex_path.name}")
            self.assertIn("124.813", tex, f"Exact TS-I Br2 quenched mean missing in {tex_path.name}")
            self.assertNotIn("126.327", tex, f"Stale cumulant-approximated quenched mean in {tex_path.name}")

    def test_C4_independent_and_multi_occupancy_validation(self):
        """Claim C4: Analytical harmonic+LJ benchmark, 3D FFT spectral convergence, and Parseval n=3."""
        indep = _load_json("bench_independent_validation.json")
        harm = indep["analytical_harmonic_lj"]
        self.assertAlmostEqual(harm["f1_exact_kj"], 139.896291, delta=1.0e-5)
        self.assertAlmostEqual(harm["f2_exact_kj"], 286.560532, delta=1.0e-5)
        for row in harm["fft_convergence"]:
            self.assertLess(abs(row["f1_err_kj"]), 3.0e-6)
            self.assertLess(abs(row["f2_err_kj"]), 1.0e-4)
        self.assertLess(abs(harm["qmc_f1"]["err_kj"]) / harm["qmc_f1"]["se_kj"], 1.0)
        self.assertLess(abs(harm["is_histo_f2"]["err_kj"]) / harm["is_histo_f2"]["se_kj"], 1.0)
        self.assertLess(abs(harm["sis"]["err2_kj"]) / harm["sis"]["se2_kj"], 1.0)

        # Non-circular Parseval n=3 deterministic FFT reference
        n3_h020 = [r for r in indep["n3_deterministic_fft"] if math.isclose(r["h_aa"], 0.20)][0]
        self.assertLess(n3_h020["parseval_rel_err"], 1.0e-14)
        self.assertAlmostEqual(n3_h020["f3_kj"], 407.19014, delta=1.0e-4)

        # Spectral convergence of n=2 3D FFT & IS-Histo n=3 agreement with Parseval FFT
        multi = _load_json("bench_h2_multi_results.json")
        sweep = {round(r["h_aa"], 2): r for r in multi["fft_sweep_16hed"]}
        self.assertLess(abs(sweep[0.20]["f2_kj"] - sweep[0.08]["f2_kj"]), 2.0e-5)
        self.assertLess(abs(sweep[0.15]["f2_kj"] - sweep[0.08]["f2_kj"]), 1.0e-6)
        self.assertAlmostEqual(sweep[0.20]["fft_s"] * 1000.0, 19.4, delta=0.5)

        is_n3 = [r for r in multi["is_histo_16hed"] if r["n"] == 3 and r["m_per_rep"] == 262144][0]
        self.assertLess(abs(is_n3["f_kj"] - n3_h020["f3_kj"]) / is_n3["se_kj"], 1.0)

    def test_C5_reweighting_isotherms_and_sh_ladder(self):
        """Claim C5: Multi-T reweighting, Leachman EOS CS-II isotherms, and sH 18D n=1..6 ladder."""
        sens = _load_json("bench_physical_sensitivity.json")
        base_100 = [r for r in sens["lattice_nmax_eos"]["lattice_sweep"] if math.isclose(r["lattice_scale"], 1.0)][0]
        occ_250 = base_100["temps"]["250"]["occ"]["Leachman2009"]["200"]
        occ_150 = base_100["temps"]["150"]["occ"]["Leachman2009"]["200"]
        self.assertAlmostEqual(occ_250["n16_nmax5"], 2.5895, delta=0.005)
        self.assertAlmostEqual(occ_150["n16_nmax5"], 3.5116, delta=0.005)
        self.assertAlmostEqual(occ_150["p5_at_nmax5"], 0.00135, delta=2.0e-4)

        exp_d = _load_json("exp_d_h2_isotherm_sh.json")
        sh = exp_d["sh_20hedron"]
        self.assertAlmostEqual(sh["fft"]["f2_kj"], 262.84795, delta=1.0e-4)
        self.assertAlmostEqual(sh["sis_n1_to_6"]["f_kj"]["6"], 818.195, delta=0.05)
        self.assertGreater(sh["sis_n1_to_6"]["ess_frac"]["6"], 0.01)

        # Verify SIS vs IS-Histo n=5 agreement on polyhedral sH hull
        sh_sens = sens["sh_hull_and_sis_conv"]
        f5_is = sh_sens["is_histo_hull"]["5"]
        f5_sis_16k = [
            r for r in sh_sens["sis_convergence_hull"]
            if r["n_particles"] == 16384 and r["mcmc_steps"] == 8 and r["proposal_temp_k"] == 600.0
        ][0]
        diff_5 = abs(f5_sis_16k["f_kj"]["5"] - f5_is["f_kj"])
        se_5 = math.hypot(f5_sis_16k["se_kj"]["5"], f5_is["se_kj"])
        self.assertLess(diff_5 / se_5, 1.5)

    def test_C6_densities_ljd_and_physical_sensitivities(self):
        """Claim C6: 2-body FFT densities, oblate LJD error, lattice scaling, and FH2 quantum shifts."""
        dens = _load_json("exp_e_fft_densities_summary.json")
        self.assertAlmostEqual(dens["H2_single"]["mean_r_aa"], 1.4555, delta=1.0e-3)
        self.assertAlmostEqual(dens["H2_H2"]["mean_r_aa"], 1.6834, delta=1.0e-3)
        self.assertAlmostEqual(dens["CH4_H2"]["mean_r_ch4_aa"], 1.3025, delta=1.0e-3)
        self.assertAlmostEqual(dens["CH4_H2"]["mean_r_h2_aa"], 2.0358, delta=1.0e-3)
        self.assertAlmostEqual(dens["CH4_H2"]["ab_symmetry_diff_kj"], 0.0, delta=1.0e-12)

        indep = _load_json("bench_independent_validation.json")["ch4_cs1_validation"]["models"]
        trappe = indep["CH4_TraPPE"]
        self.assertAlmostEqual(trappe["ljd_all_shells_plus_lrc"]["df14_atom_minus_ljd"], -0.4960, delta=2.0e-3)
        self.assertAlmostEqual(trappe["atomistic"]["C14_MPa_inv"], 6.361, delta=0.01)
        self.assertAlmostEqual(trappe["ljd_all_shells_plus_lrc"]["C14_MPa_inv"], 5.113, delta=0.01)

        fh = _load_json("bench_physical_sensitivity.json")["feynman_hibbs_fh2"]
        cs2_12 = {int(r["T_K"]): r for r in fh["CS2_12"]}
        self.assertAlmostEqual(cs2_12[150]["df2_quantum_kj"], 4.031, delta=0.01)
        self.assertAlmostEqual(cs2_12[250]["df2_quantum_kj"], 2.765, delta=0.01)

    @unittest.skipUnless(HAS_VDWP_CAGE, "vdwp.cage not installed in active interpreter")
    def test_01_live_vdwp_parameters_and_analytical_fft(self):
        """Live code check: verify vdwp.cage force-field constants and analytical 3D FFT (< 1 s)."""
        self.assertAlmostEqual(TIP4PICE_SIGMA_OO, 3.1668, places=4)
        self.assertAlmostEqual(TIP4PICE_EPSILON_OO, 0.88211, places=5)
        self.assertAlmostEqual(TIP4PICE_Q_H, 0.5897, places=4)
        self.assertAlmostEqual(TIP4PICE_Q_M, -1.1794, places=4)
        self.assertAlmostEqual(TIP4PICE_D_OM, 0.1577, places=4)

        self.assertAlmostEqual(float(H2_MICHELS.sigma_aa[0]), 2.958, places=3)
        self.assertAlmostEqual(float(CH4_TRAPPE.sigma_aa[0]), 3.730, places=3)
        self.assertAlmostEqual(float(CH4_MT2022.sigma_aa[0]), 3.758, places=3)
        self.assertEqual(make_br2_lj().n_sites, 2)
        self.assertEqual(make_co2_epm2().n_sites, 3)
        self.assertEqual(make_ch3br_opls().n_sites, 5)
        # Verify v0.3.1 general combining rule support
        self.assertTrue(hasattr(H2_MICHELS, "combining_rule"))

        # Live analytical 3D harmonic + Michels H2 LJ 2-body FFT check on a 33^3 grid
        T = 250.0
        beta = 1.0 / (pc.NkB * T)
        kappa = 4.0
        sig_h2 = float(H2_MICHELS.sigma_aa[0])
        eps_h2 = float(H2_MICHELS.epsilon_kj[0])

        def u_lj(r: float) -> float:
            sr6 = (sig_h2 / r) ** 6
            return 4.0 * eps_h2 * (sr6 * sr6 - sr6)

        z1_exact = (2.0 * math.pi / (beta * kappa)) ** 1.5 * 1e-30
        f1_exact = -(1.0 / beta) * math.log(z1_exact)
        val, _ = sp_integrate.quad(
            lambda r: 4.0 * math.pi * r * r * math.exp(-beta * (0.25 * kappa * r * r + u_lj(r))),
            1.2,
            10.0,
            epsabs=1e-13,
            epsrel=1e-12,
        )
        z2_exact = 0.5 * ((math.pi / (beta * kappa)) ** 1.5) * val * 1e-60
        f2_exact = -(1.0 / beta) * math.log(z2_exact)

        c12_h2, _ = H2_MICHELS.lj_coeffs_with_water()
        c12 = float(c12_h2[0])
        c0_shift = 10.0
        h = 0.25
        hw = 4.0
        n_grid = int(round(2.0 * hw / h)) + 1
        axis = np.linspace(-hw, hw, n_grid)
        a2 = axis * axis
        r2 = a2[:, None, None] + a2[None, :, None] + a2[None, None, :]
        phi12 = (0.5 * kappa * r2 + c0_shift) / c12
        s12 = phi12 ** (-1.0 / 12.0)
        s6 = np.full_like(s12, 1e6)
        phi_elec = np.zeros_like(s12)

        from scipy.ndimage import spline_filter

        field = CagePotentialField(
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
            s12_grid=s12,
            s6_grid=s6,
            elec_grid=phi_elec,
            s12_spline=spline_filter(s12, order=3, mode="nearest"),
            s6_spline=spline_filter(s6, order=3, mode="nearest"),
            elec_spline=phi_elec,
            wall_hull_equations=None,
        )
        res = double_occupancy_fft(field, H2_MICHELS, T)
        self.assertAlmostEqual(res.f1_a_kj - c0_shift, f1_exact, delta=1.0e-4)
        self.assertAlmostEqual(res.f2_kj - 2.0 * c0_shift, f2_exact, delta=1.0e-3)


if __name__ == "__main__":
    unittest.main()
