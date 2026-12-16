"""Generate publication-quality figures (Figs. 1-6) for M2026C technical paper.

Reads benchmark data from ../data/*.json and ../data/exp_e_fft_densities.npz,
writing vector PDF + 300-DPI PNG figures into ../figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGS = ROOT / "figures"

# Publication typography and colorblind-safe Okabe-Ito palette
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.6,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#777777"


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def make_fig1_architecture() -> None:
    """Fig. 1: Conceptual architecture of the vdwp.cage unified framework."""
    fig, ax = plt.subplots(figsize=(11.6, 4.7))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.65)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h - 0.50,
            body,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#222222",
            linespacing=1.38,
        )

    def arrow(x1, y1, x2, y2, color=C_DARK):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color=color,
            linewidth=1.4,
            connectionstyle="arc3,rad=0.0",
        )
        ax.add_patch(arr)

    # Stage 0
    box(
        0.15,
        1.30,
        2.15,
        2.00,
        "1. Periodic Lattice",
        "GenIce2 (TIP4P/Ice)\nCS-I / CS-II / TS-I / sH\nDepolarized proton\ndisorder (M cages)\nOrigin at cage center",
        "#EEF4FA",
        C_BLUE,
        C_BLUE,
    )

    # Stage 1
    box(
        2.68,
        0.75,
        2.82,
        3.10,
        "2. Guest-Independent 3D Fields",
        "Precomputed ONCE per cage\n(saved as .npz, reused for all guests)\n\n"
        r"$s_{12}(\mathbf{r}) = \Phi_{12}^{-1/12},\;\; s_6(\mathbf{r}) = \Phi_6^{-1/6}$"
        "\nTricubic B-spline (RMS $10^{-4}$ kJ/mol)\n"
        r"3D periodic Ewald $\Phi_{\mathrm{elec}}$ (BLAS GEMM)"
        "\n+ Continuum LRC\n"
        r"+ Polyhedral wall convex-hull mask",
        "#FFF6E5",
        C_ORANGE,
        "#A36200",
    )

    # Stage 2A (Single occupancy)
    box(
        5.90,
        2.45,
        2.82,
        2.05,
        "3A. Single Occupancy (6D QMC)",
        "Rigid multi-site / polar guests\n"
        "$SO(3)$ / $S^2$ uniform orientation\n"
        "Randomized Sobol QMC (R=8)\n"
        "2-stage stratification (zero bias)\n"
        "Unbiased $g_1(w)$ + replicate SE",
        "#EBF7F2",
        C_GREEN,
        "#006B4E",
    )

    # Stage 2B (Multiple occupancy)
    box(
        5.90,
        0.18,
        2.82,
        2.05,
        "3B. Multiple Occupancy ($n \\geq 2$)",
        r"• $n=2$ ($A{+}A, A{+}B$): 3D FFT (noise-free)"
        "\n   $O(N^3\\log N)$, spectral convergence\n"
        r"• $n \geq 2$ (multi-$T$): 1-body IS-Histo $g_n(W)$"
        "\n   continuous jitter + spline\n"
        r"• High $n$: Field-guided SIS + MCMC",
        "#FBEFF4",
        C_PURPLE,
        "#8F3A68",
    )

    # Stage 3 (Output)
    box(
        9.10,
        0.85,
        2.35,
        2.90,
        "4. Instant vdWP Output",
        "1D Laplace transform\n(< 1 ms per temperature)\n\n"
        r"$f_n^{\mathrm{cfg}}(T),\; \langle W_n\rangle(T),\; C_v(T)$"
        "\n\n"
        r"$\Xi_c = 1 + \sum_n e^{\beta(n\mu - f_n)}$"
        "\n\n2-body marginal density\n3D phase diagrams &\nPCA screening",
        "#F4F4F4",
        C_DARK,
        C_DARK,
    )

    arrow(2.36, 2.30, 2.62, 2.30, C_BLUE)
    arrow(5.56, 2.95, 5.84, 3.45, C_GREEN)
    arrow(5.56, 1.65, 5.84, 1.20, C_PURPLE)
    arrow(8.78, 3.45, 9.04, 2.85, C_DARK)
    arrow(8.78, 1.20, 9.04, 1.75, C_DARK)

    save_fig(fig, "fig1_architecture")


def make_fig2_field_ablation() -> None:
    """Fig. 2: Interpolation transform ablation and residuals at h = 0.10 AA (Exp A)."""
    d = json.loads((DATA / "exp_a_ablation.json").read_text(encoding="utf-8"))
    rows = d["interpolation_ablation"]
    scatter = d["scatter_h010"]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))

    # (a) RMS error vs grid spacing h: color/marker = molecule, linestyle = method
    ax = axes[0]
    hs = [0.20, 0.15, 0.10]
    mol_specs = [
        ("CH4_MT2022", r"$\mathrm{CH_4}$", C_BLUE, "o"),
        ("CO2_EPM2", r"$\mathrm{CO_2}$", C_VERM, "s"),
        ("CH3Br_OPLS", r"$\mathrm{CH_3Br}$", C_GREEN, "^"),
    ]
    for mol, disp, col, mk in mol_specs:
        sub = {r["h_aa"]: r for r in rows if r["molecule"] == mol}
        y_sc = [sub[h]["smooth_cubic_rms_kj"] for h in hs]
        y_sl = [sub[h]["smooth_linear_rms_kj"] for h in hs]
        y_dc = [sub[h]["direct_cubic_rms_kj"] for h in hs]
        ax.plot(hs, y_sc, f"-{mk}", color=col, lw=1.7, ms=5.2)
        ax.plot(hs, y_sl, f"--{mk}", color=col, lw=1.2, ms=4.5, mfc="white", alpha=0.85)
        ax.plot(hs, y_dc, f":{mk}", color=col, lw=1.3, ms=4.8, alpha=0.8)

    # O(h^4) reference slope
    h_ref = np.array([0.10, 0.20])
    ax.plot(h_ref, 9.0e-5 * (h_ref / 0.10) ** 4, "k-.", lw=1.0, alpha=0.65)

    # Explicit 2-part legend: line style = method, color/marker = molecule (every line accounted for)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=C_DARK, ls=":", lw=1.4, label="Direct Cubic (no transform)"),
        Line2D([], [], color=C_DARK, ls="--", lw=1.3, label=r"Smooth Linear ($O(h^2)$)"),
        Line2D([], [], color=C_DARK, ls="-", lw=1.7, label=r"Smooth Cubic (proposed)"),
        Line2D([], [], color="k", ls="-.", lw=1.0, alpha=0.65, label=r"$\propto h^4$ guide"),
        Line2D([], [], color=C_BLUE, marker="o", ls="-", ms=5, label=r"$\mathrm{CH_4}$"),
        Line2D([], [], color=C_VERM, marker="s", ls="-", ms=5, label=r"$\mathrm{CO_2}$"),
        Line2D([], [], color=C_GREEN, marker="^", ls="-", ms=5, label=r"$\mathrm{CH_3Br}$"),
    ]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(hs)
    ax.set_xticklabels(["0.20", "0.15", "0.10"])
    ax.invert_xaxis()
    ax.set_xlabel(r"Grid spacing $h$ [$\mathrm{\AA}$]")
    ax.set_ylabel("RMS energy error [kJ/mol]")
    ax.set_title("(a) Transform & Order Ablation")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(handles=handles, fontsize=7.2, loc="center left", frameon=True, framealpha=0.92, ncol=1)

    # (b) Per-configuration absolute error at h = 0.10 AA for all 4 molecules
    ax = axes[1]
    mol_order = [
        ("CH4_MT2022", r"$\mathrm{CH_4}$", C_BLUE, "o"),
        ("CO2_EPM2", r"$\mathrm{CO_2}$", C_SKY, "v"),
        ("Br2_LJ", r"$\mathrm{Br_2}$", C_ORANGE, "s"),
        ("CH3Br_OPLS", r"$\mathrm{CH_3Br}$", C_GREEN, "^"),
    ]
    for key, lbl, col, mk in mol_order:
        ex = np.array(scatter[key]["e_exact"])
        er = np.abs(np.array(scatter[key]["err_smooth_cubic"]))
        ax.scatter(ex, np.maximum(er, 1e-7), s=11, alpha=0.55, color=col, marker=mk, label=lbl, edgecolors="none")
    ax.axhline(1e-3, color=C_DARK, ls="--", lw=1.0, alpha=0.7)
    ax.text(-35, 1.35e-3, "0.001 kJ/mol", fontsize=8.0, color=C_DARK)
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 2e-2)
    ax.set_xlabel(r"Exact interaction energy $w_{\mathrm{exact}}$ [kJ/mol]")
    ax.set_ylabel(r"$|w_{\mathrm{spline}} - w_{\mathrm{exact}}|$ [kJ/mol]")
    ax.set_title(r"(b) Smooth Cubic Residuals ($h = 0.10\,\mathrm{\AA}$)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig2_field_ablation")


def make_fig3_single_and_proton_disorder() -> None:
    """Fig. 3: Fair 2-stage single-occupancy ablation (Exp B) & proton disorder (Exp C)."""
    db = json.loads((DATA / "exp_b_fair_ablation.json").read_text(encoding="utf-8"))
    dc = json.loads((DATA / "exp_c_proton_disorder.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.85))

    # (a) Stage I: Exact Direct+Ewald vs 3D Field B-spline evaluation time [us/config]
    ax = axes[0]
    s1 = {r["molecule"]: r for r in db["stage1_eval_speedup"]}
    order1 = [
        ("CH4_MT2022", r"$\mathrm{CH_4}$" + "\n" + r"(1, $q=0$)"),
        ("Br2_LJ", r"$\mathrm{Br_2}$" + "\n" + r"(2, $q=0$)"),
        ("CO2_EPM2", r"$\mathrm{CO_2}$" + "\n" + r"(3, $q\neq 0$)"),
        ("CH3Br_OPLS", r"$\mathrm{CH_3Br}$" + "\n" + r"(5, $q\neq 0$)"),
        ("THF_CJ", "THF\n" + r"(5, $q\neq 0$)"),
    ]
    t_ex = [s1[k]["us_per_cfg_exact"] for k, _ in order1]
    t_sp = [s1[k]["us_per_cfg_spline"] for k, _ in order1]
    spd = [s1[k]["eval_speedup"] for k, _ in order1]
    x = np.arange(len(order1))
    w = 0.36
    ax.bar(x - w / 2, t_ex, width=w, color=C_GRAY, alpha=0.88, label="Exact Direct + Ewald")
    ax.bar(x + w / 2, t_sp, width=w, color=C_BLUE, label="3D Field + B-spline")
    for i, (te, sp) in enumerate(zip(t_ex, spd)):
        ax.text(i, te * 1.25, f"{sp:.0f}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_VERM)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 5000.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order1], fontsize=8.0)
    ax.set_ylabel(r"Evaluation time [$\mu$s / config]")
    ax.set_title("(a) Stage I: Potential Evaluation Speedup")
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.35)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)

    # (b) Stage II: Fair 2x2 Sampling Ablation on the SAME 3D field (TS-I 15-hed & CS-II 16-hed THF)
    ax = axes[1]
    ds2 = json.loads((DATA / "bench_sampling_and_interp_ablations.json").read_text(encoding="utf-8"))
    s2 = ds2["sampling_2x2"]["cases"]
    for case_key, col, mk in [
        ("TS1_15_THF", C_VERM, "o"),
        ("CS2_16_THF", C_BLUE, "s"),
    ]:
        c = s2[case_key]
        ax.plot(
            [r["elapsed_s"] for r in c["unstrat_prng"]],
            [r["se_kj"] for r in c["unstrat_prng"]],
            f":{mk}",
            color=col,
            alpha=0.55,
            ms=4.5,
        )
        ax.plot(
            [r["elapsed_s"] for r in c["unstrat_sobol"]],
            [r["se_kj"] for r in c["unstrat_sobol"]],
            f"-.{mk}",
            color=col,
            mfc="white",
            alpha=0.80,
            ms=4.6,
        )
        # Deduplicate clamped max_stage2_pow2 points for stratified methods
        for mkey, ls_str, lw_val, mfc_val in [
            ("strat_prng", "--", 1.35, "white"),
            ("strat_sobol", "-", 1.85, col),
        ]:
            sx, sy = [], []
            seen_n = set()
            for r in c[mkey]:
                if r["n_total"] not in seen_n:
                    seen_n.add(r["n_total"])
                    sx.append(r["elapsed_s"])
                    sy.append(r["se_kj"])
            ax.plot(sx, sy, f"{ls_str}{mk}", color=col, lw=lw_val, ms=5.2, mfc=mfc_val)

    from matplotlib.lines import Line2D

    handles_s2 = [
        Line2D([], [], color=C_DARK, ls=":", lw=1.3, label="Unstrat. PRNG"),
        Line2D([], [], color=C_DARK, ls="-.", marker="o", mfc="white", ms=4.2, lw=1.2, label="Unstrat. Sobol"),
        Line2D([], [], color=C_DARK, ls="--", marker="o", mfc="white", ms=4.4, lw=1.35, label="Strat. PRNG"),
        Line2D([], [], color=C_DARK, ls="-", lw=1.85, label="Strat. Sobol (proposed)"),
        Line2D([], [], color=C_VERM, ls="-", marker="o", ms=4.6, label=r"TS-I $5^{12}6^3$ THF"),
        Line2D([], [], color=C_BLUE, ls="-", marker="s", ms=4.6, label=r"CS-II $5^{12}6^4$ THF"),
    ]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wall-clock runtime [s] (same 3D field)")
    ax.set_ylabel(r"Standard error $\mathrm{SE}(f_1)$ [kJ/mol]")
    ax.set_title(r"(b) Stage II: $2\times 2$ Sampling Ablation")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(handles=handles_s2, fontsize=6.6, loc="lower left", frameon=True, framealpha=0.92, ncol=1)

    # (c) Proton-disorder cage-to-cage std vs within-cage QMC SE (CS2_16 & TS1_15)
    ax = axes[2]
    mol_keys = ["CH4_MT2022", "Br2_LJ", "CO2_EPM2", "CH3Br_OPLS", "THF_CJ"]
    mol_disp = [r"$\mathrm{CH_4}$", r"$\mathrm{Br_2}$", r"$\mathrm{CO_2}$", r"$\mathrm{CH_3Br}$", "THF"]
    std_cs2 = [dc["CS2_16"]["molecules"][m]["cage_std_kj"] for m in mol_keys]
    std_ts1 = [dc["TS1_15"]["molecules"][m]["cage_std_kj"] for m in mol_keys]
    qmc_se = [dc["CS2_16"]["molecules"][m]["mean_qmc_se_kj"] for m in mol_keys]

    x2 = np.arange(len(mol_keys))
    w2 = 0.27
    ax.bar(x2 - w2, std_cs2, width=w2, color=C_BLUE, label=r"$\sigma_{\mathrm{cage}}$ (CS-II $5^{12}6^4$)")
    ax.bar(x2, std_ts1, width=w2, color=C_ORANGE, label=r"$\sigma_{\mathrm{cage}}$ (TS-I $5^{12}6^3$)")
    ax.bar(x2 + w2, qmc_se, width=w2, color=C_GREEN, label=r"Within-cage QMC SE")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 5.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(mol_disp, fontsize=8.3)
    ax.set_ylabel("Free-energy uncertainty [kJ/mol]")
    ax.set_title("(c) Proton-Disorder Variance ($M=16$)")
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.35)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig3_single_and_proton_disorder")


def make_fig4_multi_occupancy_benchmark() -> None:
    """Fig. 4: 3D FFT spectral convergence and multi-occupancy Pareto benchmark."""
    d = json.loads((DATA / "bench_h2_multi_results.json").read_text(encoding="utf-8"))
    de = json.loads((DATA / "exp_e_fft_densities_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # (a) 3D FFT spectral convergence with grid spacing h
    ax = axes[0]
    sw = d["fft_sweep_16hed"]
    f2_exact = sw[-1]["f2_kj"]  # h = 0.08 AA reference
    hs = [r["h_aa"] for r in sw[:-1]]
    errs = [max(abs(r["f2_kj"] - f2_exact), 1e-8) for r in sw[:-1]]
    t_ms = [r["fft_s"] * 1e3 for r in sw]
    hs_all = [r["h_aa"] for r in sw]

    ax.plot(hs, errs, "-o", color=C_BLUE, label=r"$|f_2(h) - f_2(0.08)|$")
    ax.set_yscale("log")
    ax.set_ylim(5e-9, 1e-3)
    ax.invert_xaxis()
    ax.set_xlabel(r"Grid spacing $h$ [$\mathrm{\AA}$]")
    ax.set_ylabel("3D FFT error [kJ/mol]", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.grid(True, which="both", ls=":", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(hs_all, t_ms, "--s", color=C_VERM, label="FFT runtime [ms]")
    ax2.set_ylabel("3D FFT runtime [ms]", color=C_VERM)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax.set_title(r"(a) 3D FFT Spectral Convergence ($n=2$)")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.6, loc="lower left", frameon=True)

    # (b) Pareto front: error vs runtime for n = 2, 3, 4 (non-circular deterministic FFT refs for n=2, 3)
    d_ind = json.loads((DATA / "bench_independent_validation.json").read_text(encoding="utf-8"))
    f3_fft_ref = d_ind["n3_deterministic_fft"][-1]["f3_kj"]  # h = 0.20 AA deterministic 3D FFT
    refs_plot = {
        2: d["references_16hed"]["n2_fft"],
        3: f3_fft_ref,
        4: d["references_16hed"]["n4_pooled"],
    }
    ax = axes[1]
    styles = {2: ("o", C_BLUE), 3: ("s", C_ORANGE), 4: ("^", C_VERM)}
    for n in [2, 3, 4]:
        mk, col = styles[n]
        ref_n = refs_plot[n]
        sub_nv = [r for r in d["naive_mc_16hed"] if r["n"] == n]
        ax.plot(
            [r["elapsed_s"] for r in sub_nv],
            [abs(r["f_kj"] - ref_n) for r in sub_nv],
            f":{mk}",
            color=col,
            alpha=0.6,
            ms=4.8,
        )
        sub_is = [r for r in d["is_histo_16hed"] if r["n"] == n]
        ax.plot(
            [r["elapsed_s"] for r in sub_is],
            [abs(r["f_kj"] - ref_n) for r in sub_is],
            f"-{mk}",
            color=col,
            ms=5.3,
        )
        sub_si = [r for r in d["sis_16hed"] if r["n"] == n]
        ax.plot(
            [r["elapsed_s_ladder"] for r in sub_si],
            [abs(r["f_kj"] - ref_n) for r in sub_si],
            f"--{mk}",
            color=col,
            ms=5.3,
            mfc="white",
        )
    # 3D FFT point (h=0.20)
    fft_t = sw[0]["fft_s"]
    fft_e = abs(sw[0]["f2_kj"] - f2_exact)
    ax.scatter([fft_t], [fft_e], s=95, marker="*", color=C_BLUE, zorder=10)
    ax.annotate(
        "3D FFT (19 ms,\n$1.5\\times 10^{-5}$ kJ/mol)",
        xy=(fft_t, fft_e),
        xytext=(0.015, 2.8e-4),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
        fontsize=7.2,
        color=C_BLUE,
        fontweight="bold",
    )

    from matplotlib.lines import Line2D

    handles_b = [
        Line2D([], [], color=C_DARK, ls=":", lw=1.4, label="Naive MC"),
        Line2D([], [], color=C_DARK, ls="-", lw=1.6, label="IS-Histo"),
        Line2D([], [], color=C_DARK, ls="--", marker="o", mfc="white", ms=4.5, lw=1.4, label="SIS ladder"),
        Line2D([], [], color=C_BLUE, ls="none", marker="*", ms=8, label="3D FFT ($n=2$)"),
        Line2D([], [], color=C_BLUE, ls="-", marker="o", ms=4.5, label="$n=2$"),
        Line2D([], [], color=C_ORANGE, ls="-", marker="s", ms=4.5, label="$n=3$"),
        Line2D([], [], color=C_VERM, ls="-", marker="^", ms=4.5, label="$n=4$"),
    ]

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.012, 8.0)
    ax.set_ylim(5e-6, 55.0)
    ax.set_xlabel("Wall-clock runtime [s]")
    ax.set_ylabel(r"$|f_n - f_n^{\mathrm{ref}}|$ [kJ/mol]")
    ax.set_title("(b) Accuracy vs. Runtime (CS-II 16-hed)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(handles=handles_b, fontsize=6.6, loc="lower right", frameon=True, framealpha=0.92, ncol=2, columnspacing=0.8)

    # (c) Tight-cage n=2 contrast: CS-II 12-hedron (H2+H2)
    ax = axes[2]
    t12 = d["tight_12hed_n2"]
    f12_ref = t12["fft"]["f2_kj"]
    methods = ["3D FFT\n(noise-free)", "IS-Histo\n(2.1M)", "Naive MC\n(2.1M)", "SIS\n(16k x 8)"]
    errs12 = [
        1e-5,  # exact on h=0.10 grid (visual floor)
        abs(t12["is_histo"]["f2_kj"] - f12_ref),
        abs(t12["naive"]["f_kj"] - f12_ref),
        abs(t12["sis"]["f2_kj"] - f12_ref),
    ]
    ses12 = [0.0, t12["is_histo"]["se_kj"], t12["naive"]["se_kj"], t12["sis"]["se_kj"]]
    times12 = [
        t12["fft"]["elapsed_s"] * 1e3,
        t12["is_histo"]["elapsed_s"] * 1e3,
        t12["naive"]["elapsed_s"] * 1e3,
        t12["sis"]["elapsed_s"] * 1e3,
    ]
    colors12 = [C_BLUE, C_GREEN, C_GRAY, C_PURPLE]
    x3 = np.arange(len(methods))
    bars = ax.bar(x3, errs12, color=colors12, width=0.55)
    yerr_lo = [min(se, er * 0.85) for er, se in zip(errs12[1:], ses12[1:])]
    yerr_hi = ses12[1:]
    ax.errorbar(x3[1:], errs12[1:], yerr=[yerr_lo, yerr_hi], fmt="none", ecolor=C_DARK, capsize=3, lw=1.1)
    for idx_b, (bar, tm, er, se) in enumerate(zip(bars, times12, errs12, ses12)):
        lbl = f"{tm:.0f} ms" if tm < 1000 else f"{tm/1000:.2f} s"
        y_top = (er + se) * 1.30 if idx_b > 0 else 4.2e-5
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_top,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.text(0, 1.4e-5, "grid ref.", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_BLUE)
    ax.set_yscale("log")
    ax.set_ylim(5e-6, 3.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(methods, fontsize=8.0)
    ax.set_ylabel(r"$|f_2 - f_2^{\mathrm{FFT}}|$ [kJ/mol]")
    ax.set_title(r"(c) Tight Double Occupancy ($5^{12}$, $\mathrm{H_2+H_2}$)")
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "fig4_multi_occupancy_benchmark")


def make_fig5_temp_and_isotherms() -> None:
    """Fig. 5: Multi-T histogram reweighting, CS-II H2 isotherms, and sH n=1..6 ladder."""
    d_m = json.loads((DATA / "bench_h2_multi_results.json").read_text(encoding="utf-8"))
    d_d = json.loads((DATA / "exp_d_h2_isotherm_sh.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # (a) Multi-temperature reweighting from single g_n(W) (T0 = 600 K)
    ax = axes[0]
    tr = d_m["temp_reweighting"]
    Ts = [r["T_K"] for r in tr]
    d2 = [r["n2_histo"][0] - r["n2_fft"] for r in tr]
    e2 = [r["n2_histo"][1] for r in tr]
    d3 = [r["n3_histo"][0] - r["n3_sis"][0] for r in tr]
    e3 = [np.hypot(r["n3_histo"][1], r["n3_sis"][1]) for r in tr]
    d4 = [r["n4_histo"][0] - r["n4_sis"][0] for r in tr]
    e4 = [np.hypot(r["n4_histo"][1], r["n4_sis"][1]) for r in tr]

    ax.axhline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.errorbar(Ts, d2, yerr=e2, fmt="-o", color=C_BLUE, capsize=3, label=r"$n=2$ (vs. FFT)")
    ax.errorbar(Ts, d3, yerr=e3, fmt="-s", color=C_ORANGE, capsize=3, label=r"$n=3$ (vs. SIS)")
    ax.errorbar(Ts, d4, yerr=e4, fmt="-^", color=C_VERM, capsize=3, label=r"$n=4$ (vs. SIS)")
    ax.annotate(
        "Tail undersampling\n($T \\ll T_0 = 600$ K)",
        xy=(100, d4[0]),
        xytext=(135, 0.52),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
        fontsize=7.6,
        color=C_VERM,
    )
    ax.set_xlabel("Temperature $T$ [K]")
    ax.set_ylabel(r"$f_n^{\mathrm{histo}}(T) - f_n^{\mathrm{ref}}(T)$ [kJ/mol]")
    ax.set_title("(a) Single-$g_n(W)$ Reweighting (0.58 ms/$T$)")
    ax.set_ylim(-0.25, 0.95)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # (b) CS-II H2 pressure-occupancy isotherms (Leachman 2009 EOS solid/dashed + PR dotted)
    ax = axes[1]
    for T_key, col, ls in [("150K", C_BLUE, "-"), ("200K", C_GREEN, "--"), ("250K", C_VERM, "-.")]:
        pts = d_d["cs2_isotherms"][T_key]["points"]
        ps = [p["P_MPa"] for p in pts]
        n16 = [p["n_mean_16"] for p in pts]
        n12 = [p["n_mean_12"] for p in pts]
        ax.plot(ps, n16, ls, color=col, lw=1.8, label=rf"$5^{{12}}6^4$, {T_key}")
        ax.plot(ps, n12, ls, color=col, lw=1.1, alpha=0.7)
        if T_key in ("150K", "250K") and "n_mean_16_pr" in pts[0]:
            n16_pr = [p["n_mean_16_pr"] for p in pts]
            ax.plot(ps, n16_pr, ":", color=col, lw=1.0, alpha=0.65)
    ax.text(65, 3.88, r"Large ($5^{12}6^4$; dotted: PR EOS)", fontsize=7.5, color=C_DARK, fontweight="bold")
    ax.text(195, 1.15, r"Small ($5^{12}$)", fontsize=8.0, color=C_DARK, fontweight="bold")
    ax.set_xlabel("Pressure $P$ [MPa]")
    ax.set_ylabel(r"Mean cage occupancy $\langle n \rangle$")
    ax.set_title(r"(b) CS-II $\mathrm{H_2}$ Isotherms (Leachman EOS)")
    ax.set_xlim(0, 305)
    ax.set_ylim(0, 4.15)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=7.4, loc="center right", frameon=True)

    # (c) sH (HS3) 20-hedron (5^12 6^8) n=1..6 incremental free energy (polyhedral hull) vs CS-II
    ax = axes[2]
    sh = d_d["sh_20hedron"]
    ns = list(range(1, 7))
    df_sh = [sh["sis_n1_to_6"]["delta_f_kj"][str(k)] for k in ns]
    se_sh = [sh["sis_n1_to_6"]["se_kj"][str(k)] for k in ns]
    f16_250 = d_d["cs2_isotherms"]["250K"]["f16_kj"]
    ns16 = [1, 2, 3, 4, 5] if "5" in f16_250 else [1, 2, 3, 4]
    df_16 = [f16_250["1"]] + [f16_250[str(k)] - f16_250[str(k - 1)] for k in ns16[1:]]

    ax.errorbar(ns, df_sh, yerr=se_sh, fmt="-o", color=C_PURPLE, capsize=3, label=r"sH $5^{12}6^8$ (hull, $n=1\dots 6$)")
    ax.plot(ns16, df_16, "--s", color=C_BLUE, label=rf"CS-II $5^{{12}}6^4$ ($n=1\dots {ns16[-1]}$)")
    p200_mu = [p["mu_kj"] for p in d_d["cs2_isotherms"]["250K"]["points"] if abs(p["P_MPa"] - 200.0) < 1e-6][0]
    ax.axhline(p200_mu, color=C_GRAY, ls=":", lw=1.2)
    ax.text(1.1, p200_mu + 0.6, r"$\mu_{\mathrm{H_2}}$ (250 K, 200 MPa)", fontsize=7.5, color=C_GRAY)

    ax.set_xticks(ns)
    ax.set_xlabel("Occupancy number $n$")
    ax.set_ylabel(r"Incremental $\Delta f_n = f_n - f_{n-1}$ [kJ/mol]")
    ax.set_title(r"(c) High-Filling Ladder: sH $5^{12}6^8$ vs. CS-II")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_temp_and_isotherms")


def make_fig6_fft_2body_densities() -> None:
    """Fig. 6: Exact 2-body marginal spatial probability densities from 3D FFT (Exp E)."""
    z = np.load(DATA / "exp_e_fft_densities.npz")
    axis = z["axis"]
    rc = z["r_centers"]
    wall_o = z["wall_oxygens"]
    ext = [axis[0], axis[-1], axis[0], axis[-1]]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.35))

    panels = [
        (axes[0], z["proj_xy_h2_1"], r"(a) $\mathrm{H_2}$ Single ($n=1$)", "Blues"),
        (axes[1], z["proj_xy_h2_2"], r"(b) $\mathrm{H_2 + H_2}$ ($n=2$)", "Blues"),
        (axes[2], z["proj_xy_h2_mix"], r"(c) $\mathrm{CH_4 + H_2}$ (Core/Shell)", "Oranges"),
    ]
    for idx, (ax, img, title, cmap) in enumerate(panels):
        im = ax.imshow(img.T, origin="lower", extent=ext, cmap=cmap, interpolation="bilinear")
        if idx == 2:
            # Overlay CH4 core density contours on top of H2 outer shell
            ch4_img = z["proj_xy_ch4_mix"].T
            levels = np.linspace(0.2 * ch4_img.max(), 0.9 * ch4_img.max(), 4)
            ax.contour(axis, axis, ch4_img, levels=levels, colors=C_BLUE, linewidths=1.2)
            ax.text(-2.65, -2.65, "Blue contour: $\\mathrm{CH_4}$\nShading: $\\mathrm{H_2}$", fontsize=7.2, color=C_DARK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_xlim(-2.8, 2.8)
        ax.set_ylim(-2.8, 2.8)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$ [$\mathrm{\AA}$]")
        if idx == 0:
            ax.set_ylabel(r"$y$ [$\mathrm{\AA}$]")
        ax.set_title(title, fontsize=9.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7.2)

    # (d) Radial probability distributions P(r)
    ax = axes[3]
    ax.plot(rc, z["rad_h2_1"], "--", color=C_SKY, lw=1.6, label=r"$\mathrm{H_2}$ ($n=1$)")
    ax.plot(rc, z["rad_h2_2"], "-", color=C_BLUE, lw=1.9, label=r"$\mathrm{H_2}$ in $\mathrm{H_2{+}H_2}$")
    ax.plot(rc, z["rad_ch4_1"], "--", color=C_GREEN, lw=1.5, label=r"$\mathrm{CH_4}$ ($n=1$)")
    ax.plot(rc, z["rad_ch4_mix"], "-", color=C_PURPLE, lw=1.7, label=r"$\mathrm{CH_4}$ in $\mathrm{CH_4{+}H_2}$")
    ax.plot(rc, z["rad_h2_mix"], "-", color=C_VERM, lw=1.9, label=r"$\mathrm{H_2}$ in $\mathrm{CH_4{+}H_2}$")
    ax.set_xlabel(r"Distance from cage center $r$ [$\mathrm{\AA}$]")
    ax.set_ylabel(r"Radial probability $P(r)$ [$\mathrm{\AA}^{-1}$]")
    ax.set_title("(d) Radial Profiles $P(r)$")
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(0.0, 3.75)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=6.9, loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig6_fft_2body_densities")


def main() -> None:
    make_fig1_architecture()
    make_fig2_field_ablation()
    make_fig3_single_and_proton_disorder()
    make_fig4_multi_occupancy_benchmark()
    make_fig5_temp_and_isotherms()
    make_fig6_fft_2body_densities()
    print("All 6 figures generated successfully.")


if __name__ == "__main__":
    main()
