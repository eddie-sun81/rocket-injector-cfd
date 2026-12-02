"""Publication-quality figures (300 DPI) built only from results/ outputs.

Run:  .venv/bin/python -m src.plots
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle

from . import hydraulic_sizing as hs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
DPI = 300

C_DBL, C_PIN = "#0072B2", "#D55E00"          # Okabe-Ito blue / vermillion
C_REAM, C_MACH, C_DMLS = "#009E73", "#0072B2", "#CC3311"
GREY = "#4d4d4d"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "savefig.dpi": DPI, "figure.dpi": 100,
})


def _load():
    summ = json.loads((RESULTS / "summary_metrics.json").read_text())
    pr = pd.read_csv(RESULTS / "pressure_sweep.csv")
    rr = pd.read_csv(RESULTS / "reynolds_sweep_doublet.csv")
    return summ, pr, rr


def _save(fig, name):
    FIGS.mkdir(exist_ok=True)
    path = FIGS / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


# --------------------------------------------------------------------- Fig 1 ---
def fig1(summ, pr):
    dbl = hs.size_doublet()
    pin = hs.size_pintle()
    dp = np.linspace(30, 100, 71)
    a_d = hs.analytical_sweep(dbl, "doublet", dp)
    a_p = hs.analytical_sweep(pin, "pintle", dp)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"wspace": 0.22})

    ax.plot(dp, a_d["mdot_single_phase"], "--", color=C_DBL, lw=1.6, label="Doublet: analytical, single-phase")
    ax.plot(dp, a_p["mdot_single_phase"], "--", color=C_PIN, lw=1.6, label="Pintle: analytical, single-phase")
    ax.plot(dp, a_d["mdot_cavitation_limited"], "-", color="k", lw=2.0,
            label="Both: analytical, Nurick cavitation-limited")
    for el, col, mk, lab in (("doublet", C_DBL, "s", "Doublet"), ("pintle", C_PIN, "^", "Pintle")):
        d = pr[(pr.element == el) & (pr.finish == "machined")].sort_values("dp_psi")
        ax.plot(d.dp_psi, d.mdot_solver, mk + "-", color=col, ms=8, mfc="white", mew=2, lw=0.8,
                label=f"{lab}: 2D solver (Ra 1.6 µm, single-phase)")
    ax.axhline(hs.MDOT_TARGET, color=GREY, ls=":", lw=1)
    ax.plot([60], [hs.MDOT_TARGET], marker="*", ms=17, color="gold", mec="k", zorder=5)
    ax.annotate("design point\n0.25 kg/s @ 60 psi", xy=(60, 0.25), xytext=(66, 0.185),
                arrowprops=dict(arrowstyle="->", color=GREY), fontsize=9, ha="left")
    ax.set_xlabel("Injector pressure drop ΔP (psi)")
    ax.set_ylabel("Water mass flow rate (kg/s)")
    ax.set_title("(a) Hydraulic characteristic")
    ax.set_xlim(28, 102)
    ax.set_ylim(0.15, 0.42)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)

    k_amb = np.array([hs.cavitation_number(p * hs.PSI) for p in dp])
    k_bp = np.array([hs.cavitation_number(p * hs.PSI, hs.P_ATM + 30 * hs.PSI) for p in dp])
    ki_d, ki_p = dbl.k_onset, pin.k_onset
    bx.axhspan(1.0, ki_d, color="#CC3311", alpha=0.13, lw=0)
    bx.plot(dp, k_amb, "-", color="k", lw=2.2, label="K, discharge to ambient (cold-flow stand)")
    bx.plot(dp, k_bp, "--", color=GREY, lw=1.8, label="K, with 30 psig receiver back-pressure")
    bx.axhline(ki_d, color=C_DBL, ls=":", lw=1.8, label=f"Nurick onset K$_i$ doublet = {ki_d:.2f}")
    bx.axhline(ki_p, color=C_PIN, ls="-.", lw=1.4, label=f"Nurick onset K$_i$ pintle = {ki_p:.2f}")
    bx.axhline(1.0, color="#7a0000", lw=1.0)
    bx.text(99.5, 1.012, "K = 1 (flashing limit)", ha="right", va="bottom", fontsize=8, color="#7a0000")
    bx.text(31, 1.13, "Cavitation-onset danger zone\n(K < K$_i$: Cd = Cc√K, flow chokes)", ha="left", va="center",
            fontsize=9.5, color="#8b1a00", fontweight="bold")
    bx.plot([60], [hs.cavitation_number(60 * hs.PSI)], marker="*", ms=17, color="gold", mec="k", zorder=5)
    bx.annotate("design 60 psi\nK = %.2f" % hs.cavitation_number(60 * hs.PSI), xy=(60, hs.cavitation_number(60 * hs.PSI)),
                xytext=(74, 1.36), arrowprops=dict(arrowstyle="->", color=GREY), fontsize=9)
    bx.set_xlabel("Injector pressure drop ΔP (psi)")
    bx.set_ylabel("Cavitation number K = (p$_{up}$ − p$_v$)/ΔP")
    bx.set_title("(b) Cavitation number and Nurick onset boundary")
    bx.set_xlim(28, 102)
    bx.set_ylim(0.95, 2.7)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    fig.suptitle("Cold-flow injector hydraulics: impinging doublet vs. coaxial pintle (water, 20 °C)", y=1.0, fontsize=13, fontweight="bold")
    _save(fig, "01_hydraulic_curves_cavitation.png")


# --------------------------------------------------------------------- Fig 2 ---
def _panel_field(fig, axs, kind, F, summ):
    xc, rc, xf, rf = F["xc"], F["rc"], F["xf"], F["rf"]
    u, v, p, psi, fluid = F["u"], F["v"], F["p"], F["psi"], F["fluid"]
    x_up, r_in, r_out, L = float(F["x_up"]), float(F["r_in"]), float(F["r_out"]), float(F["length"])
    u_o, dp_pa, ref = float(F["u_o"]), float(F["dp_Pa"]), float(F["ref_length_m"])
    mag = np.sqrt(u ** 2 + v ** 2) * u_o
    p_psi = p * hs.RHO_W * u_o ** 2 / hs.PSI
    mag = np.ma.masked_where(~fluid, mag)
    p_psi = np.ma.masked_where(~fluid, p_psi)
    x_mm = (xf - x_up) * ref * 1e3
    r_mm = rf * ref * 1e3
    xcm = (xc - x_up) * ref * 1e3
    rcm = rc * ref * 1e3
    psi_tot = psi[-1, -1] if kind == "doublet" else psi[-1, -1]
    # total flux level = psi at the outer orifice wall
    j_wall = int(np.argmin(np.abs(rf - r_out)))
    psi_wall = float(psi[int(round((x_up + L * 0.5) / (xf[1] - xf[0]))), j_wall])
    levels = np.linspace(0, psi_wall, 9)[1:-1]
    xlim = (-2.0 * ref * 1e3, L * ref * 1e3)
    rlo = 0.0 if kind == "doublet" else max(rf[0], (r_in - 2.6)) * ref * 1e3
    rhi = (r_out + 2.6) * ref * 1e3 if kind == "pintle" else 3.6 * ref * 1e3
    for ax, field, cmap, lab in ((axs[0], mag, "turbo", "|V|  (m/s)"), (axs[1], p_psi, "RdYlBu_r", "static gauge p  (psi)")):
        pc = ax.pcolormesh(xcm, rcm, field.T, cmap=cmap, shading="auto", rasterized=True)
        cs = ax.contour(x_mm, r_mm, psi.T, levels=levels, colors="k", linewidths=0.55, alpha=0.75)
        ax.contour(x_mm, r_mm, psi.T, levels=[psi_wall * 0.9995], colors="white", linewidths=1.8, linestyles="-")
        ax.contour(x_mm, r_mm, psi.T, levels=[psi_wall * 0.9995], colors="k", linewidths=0.6, linestyles="--")
        ax.set_facecolor("#c9c9c9")
        # solid walls
        ax.add_patch(Rectangle((0, r_out * ref * 1e3), L * ref * 1e3, 40, color="#8c8c8c", zorder=3))
        if kind == "pintle":
            ax.add_patch(Rectangle((0, -5), L * ref * 1e3, (r_in * ref * 1e3 + 5), color="#8c8c8c", zorder=3))
        ax.set_xlim(*xlim)
        ax.set_ylim(rlo, rhi)
        ax.set_aspect("equal")
        ax.set_xlabel("axial position from contraction plane x (mm)")
        ax.set_ylabel("radius r (mm)")
        ax.grid(False)
        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.22, fraction=0.06, shrink=0.9)
        cb.set_label(lab)
    return xlim, (rlo, rhi), x_mm, ref, psi_wall


def fig2(summ):
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.18)
    meta = {}
    for col, kind in enumerate(("doublet", "pintle")):
        F = dict(np.load(RESULTS / f"flowfield_{kind}.npz"))
        axs = [fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])]
        xlim, rlim, x_mm, ref, psi_wall = _panel_field(fig, axs, kind, F, summ)
        e = summ["solver"]["per_element"][kind]["machined"]
        ttl = "Doublet orifice (Ø%.2f mm, L/D = 4)" % (2 * ref * 1e3) if kind == "doublet" else \
            "Pintle annulus (gap %.2f mm, L/D$_h$ = 4)" % (ref * 1e3)
        axs[0].set_title(f"{ttl}\nvelocity magnitude + streamlines", fontsize=10.5)
        axs[1].set_title(f"static pressure + streamlines  (ΔP = 60 psi, Cd = {e['cd_60psi']:.3f})", fontsize=10.5)
        # vena contracta marker + bubble annotation
        xvc = e["x_vc_over_ref_60psi"] * ref * 1e3
        r_out_mm = float(F["r_out"]) * ref * 1e3
        for ax in axs:
            ax.plot([xvc], [r_out_mm - 0.12 * ref * 1e3], marker="o", ms=7, mfc="none", mec="white", mew=2, zorder=6)
            ax.plot([xvc], [r_out_mm - 0.12 * ref * 1e3], marker="o", ms=7, mfc="none", mec="k", mew=0.8, zorder=6)
        y_txt = (r_out_mm + 0.9 * ref * 1e3) if kind == "doublet" else (r_out_mm + 1.2 * ref * 1e3)
        axs[0].annotate("vena contracta + separation bubble\n(white dashed = dividing streamline)",
                        xy=(xvc, r_out_mm - 0.12 * ref * 1e3), xytext=(xlim[1] * 0.97, y_txt),
                        ha="right", va="bottom", fontsize=8.2, color="white", zorder=7,
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.4),
                        bbox=dict(boxstyle="round,pad=0.25", fc="#3a3a3a", ec="none", alpha=0.9))
        pmin = e["cp_min_wall_60psi"] * 0.5 * hs.RHO_W * (e["cd_60psi"] * math.sqrt(2 * 60 * hs.PSI / hs.RHO_W)) ** 2 / hs.PSI
        axs[1].annotate(f"low-pressure vena contracta\np$_{{min,wall}}$ = {pmin:.1f} psi (gauge)",
                        xy=(xvc, r_out_mm - 0.12 * ref * 1e3), xytext=(xlim[1] * 0.97, y_txt),
                        ha="right", va="bottom", fontsize=8.2, color="white", zorder=7,
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.4),
                        bbox=dict(boxstyle="round,pad=0.25", fc="#3a3a3a", ec="none", alpha=0.9))
        axs[0].text(xlim[0] + 0.1, rlim_top(axs[0]) - 0.1 * ref * 1e3, "manifold plenum  →", va="top", ha="left", fontsize=8,
                    color="k", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=7)
        if kind == "doublet":
            axs[0].text(xlim[0] + 0.05, 0.1 * ref * 1e3, "axis of symmetry", va="bottom", ha="left", fontsize=7.5, color="k",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=7)
        else:
            axs[0].text(float(F["length"]) * ref * 1e3 * 0.5, float(F["r_in"]) * ref * 1e3 - 0.9 * ref * 1e3, "pintle post (solid)", ha="center", va="top",
                        fontsize=8, color="white", zorder=7)
        meta[kind] = e
    fig.suptitle("2D axisymmetric internal flowfield through the sudden-contraction orifice (design point, 60 psi, machined wall)",
                 y=0.97, fontsize=13, fontweight="bold")
    _save(fig, "02_orifice_flowfield_contours.png")


def rlim_top(ax):
    return ax.get_ylim()[1]


# --------------------------------------------------------------------- Fig 3 ---
def fig3(summ, pr, rr):
    d = summ["design"]["doublet"]
    area_mm2 = d["area_total"] * 1e6
    fin = [("reamed", C_REAM, "o", "Reamed  (Ra 0.8 µm)"), ("machined", C_MACH, "s", "CNC-machined  (Ra 1.6 µm)"),
           ("dmls", C_DMLS, "D", "As-printed DMLS  (Ra 15 µm)")]
    fig, axs = plt.subplots(1, 3, figsize=(17.5, 5.8), gridspec_kw={"wspace": 0.28, "width_ratios": [1, 1, 0.8]})
    re60 = float(pr[(pr.element == "doublet") & (pr.dp_psi == 60) & (pr.finish == "machined")].re_d.iloc[0])
    re30 = float(pr[(pr.element == "doublet") & (pr.dp_psi == 30) & (pr.finish == "dmls")].re_d.iloc[0])
    re100 = float(pr[(pr.element == "doublet") & (pr.dp_psi == 100) & (pr.finish == "reamed")].re_d.iloc[0])
    for k, (ax, quant) in enumerate(zip(axs[:2], ("cd", "cda"))):
        ax.axvspan(re30, re100, color="#bbbbbb", alpha=0.3, lw=0)
        ax.text(math.sqrt(re30 * re100), 0.0, "", ha="center")
        for f, col, mk, lab in fin:
            s = rr[rr.finish == f].sort_values("re_d")
            y = s.cd_solver if quant == "cd" else s.cd_solver * area_mm2
            ya = s.cd_analytic_rough if quant == "cd" else s.cd_analytic_rough * area_mm2
            ax.plot(s.re_d, ya, "--", color=col, lw=1.0, alpha=0.9)
            ax.plot(s.re_d, y, mk + "-", color=col, ms=6.5, lw=1.8, label=lab)
        ax.set_xscale("log")
        ax.set_xlim(8e3, 2.2e5)
        ax.set_xlabel("Orifice Reynolds number Re$_d$")
        ax.axvline(re60, color=GREY, ls=":", lw=1)
        if quant == "cd":
            ax.set_ylabel("Discharge coefficient C$_d$")
            ax.set_ylim(0.715, 0.800)
            ax.set_title("(a) C$_d$ vs Reynolds number")
        else:
            ax.set_ylabel("Effective flow area C$_d$A  (mm², 4 orifices)")
            ax.set_ylim(0.715 * area_mm2, 0.800 * area_mm2)
            ax.set_title("(b) Effective area C$_d$A vs Reynolds number")
        ax.text(re60 * 0.985, ax.get_ylim()[0] + 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "60 psi", ha="right", va="bottom",
                fontsize=8, color=GREY, rotation=90)
        ax.text(math.sqrt(re30 * re100), ax.get_ylim()[0] + 0.97 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "30–100 psi band",
                ha="center", va="top", fontsize=8, color=GREY)
        # penalty annotations at design Re
        at = {f: rr.loc[(rr.finish == f) & (np.isclose(rr.re_d, rr[rr.finish == f].re_d.iloc[(rr[rr.finish == f].re_d - re60).abs().argmin()]))].iloc[0]
              for f, *_ in fin}
        vals = {f: (at[f].cd_solver if quant == "cd" else at[f].cd_solver * area_mm2) for f in at}
        e = summ["solver"]["per_element"]["doublet"]
        sc = (1 if quant == "cd" else area_mm2)
        ax.annotate("reference", xy=(re60, vals["reamed"]), xytext=(1.09e5, vals["reamed"] + 0.010 * sc),
                    fontsize=8.5, color=C_REAM, arrowprops=dict(arrowstyle="-", color=C_REAM, lw=0.8), va="bottom")
        ax.annotate("%.1f%% C$_d$" % -e["machined"]["cd_penalty_vs_reamed_60psi_pct"], xy=(re60, vals["machined"]),
                    xytext=(1.09e5, vals["machined"] - 0.008 * sc), fontsize=9, color=C_MACH, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=C_MACH, lw=0.8), va="top")
        ax.annotate("%.1f%% C$_d$" % -e["dmls"]["cd_penalty_vs_reamed_60psi_pct"], xy=(re60, vals["dmls"]),
                    xytext=(1.09e5, vals["dmls"] - 0.008 * sc), fontsize=9.5, color=C_DMLS, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=C_DMLS, lw=0.8), va="top")
        if quant == "cda":
            dd = vals["dmls"] - vals["reamed"]
            ax.text(1.09e5, vals["dmls"] - 0.017 * sc, "(ΔC$_d$A = %+.2f mm²)" % dd, fontsize=8, color=C_DMLS, va="top")
        if quant == "cd":
            ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.5, title="solid: 2D solver   dashed: analytical", title_fontsize=8)
    # panel c: penalty bars at design point incl. DMLS Ra band
    ax = axs[2]
    band = summ["solver"]["dmls_ra_band_analytical_penalty"]
    groups = [("doublet", "Doublet"), ("pintle", "Pintle")]
    x = np.arange(2)
    w = 0.34
    for i, (f, col, _, lab) in enumerate(fin[1:]):
        vals = [summ["solver"]["per_element"][e][f]["cd_penalty_vs_reamed_60psi_pct"] for e, _ in groups]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, color=col, alpha=0.9, label=lab.split("  ")[0] + " " + lab.split("  ")[1])
        for xb, v in zip(x + (i - 0.5) * w, vals):
            top = v + (1.9 if (f == "dmls") else 0.0)
            ax.text(xb, top + 0.25, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=col)
    for j, (e, _) in enumerate(groups):
        lo, hi = band[e]["ra_12.0um_penalty_pct"], band[e]["ra_18.0um_penalty_pct"]
        mid = summ["solver"]["per_element"][e]["dmls"]["cd_penalty_vs_reamed_60psi_pct"]
        mid_a = band[e]["ra_15.0um_penalty_pct"]
        ax.errorbar([j + 0.5 * w], [mid], yerr=[[mid_a - lo], [hi - mid_a]], color="k", capsize=4, lw=1.2, zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylabel("C$_d$ penalty vs. reamed (%)")
    ax.set_ylim(0, 11)
    ax.set_title("(c) Penalty at 60 psi (bars: 2D solver)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_xlabel("error bars: DMLS Ra 12–18 µm (analytical roughness model)", fontsize=8, color=GREY)
    fig.suptitle("Surface-roughness penalty: wall roughness (Colebrook–White) vs discharge coefficient and effective area", y=1.0, fontsize=13, fontweight="bold")
    _save(fig, "03_surface_roughness_cd_penalty.png")


# --------------------------------------------------------------------- Fig 4 ---
def _dim(ax, p0, p1, text, off=(0, 0), fs=8, color="k", ha="center", va="center"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", color=color, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, fontsize=fs, color=color, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95), zorder=10)


def _manifold(ax, kind, des, struct):
    ri, ro = struct["manifold_bore_mm"] / 2, struct["manifold_bore_mm"] / 2 + struct["manifold_wall_mm"]
    fl_r, fl_t, pl_t = 35.0, 10.0, 10.0
    h_tube = 48.0
    brass, alum, steel = "#d9b24c", "#b9c3cc", "#9aa5ae"
    plate_col = brass if kind == "doublet" else alum
    for s in (-1, 1):
        # tube wall + flange (6061-T6)
        pts = [(s * ri, h_tube), (s * ro, h_tube), (s * ro, fl_t), (s * fl_r, fl_t), (s * fl_r, 0), (s * ri, 0)]
        ax.add_patch(Polygon(pts, closed=True, fc=alum, ec="k", lw=1.0, zorder=2))
    # fluid in the manifold
    ax.add_patch(Rectangle((-ri, 0), 2 * ri, h_tube, fc="#cfe8ff", ec="none", zorder=1))
    ax.text(0, h_tube * 0.62, "water\nmanifold\n(MEOP 100 psi)", ha="center", va="center", fontsize=8.5, color="#154a7a", zorder=5)
    ax.annotate("", xy=(0, h_tube * 0.33), xytext=(0, h_tube * 0.43), arrowprops=dict(arrowstyle="-|>", color="#154a7a", lw=1.5), zorder=5)
    # interchangeable plate
    ax.add_patch(Rectangle((-fl_r, -pl_t), 2 * fl_r, pl_t, fc=plate_col, ec="k", lw=1.0, zorder=2))
    # O-ring groove & ring in flange face
    g = struct_oring()
    for s in (-1, 1):
        x0 = s * g["r_in"] if s > 0 else -g["r_out"]
        ax.add_patch(Rectangle((x0, 0), g["w"], g["d"], fc="white", ec="k", lw=0.7, zorder=3))
        cx = s * (g["r_in"] + g["w"] / 2)
        ax.add_patch(Ellipse((cx, g["d"] / 2), min(g["w"] * 0.92, 4.47), g["d"], fc="#222222", ec="k", zorder=4))
    for s in (-1, 1):  # bolts
        ax.plot([s * 31.5, s * 31.5], [-pl_t - 3, fl_t + 3], color="k", lw=0.8, ls=(0, (6, 3)), zorder=6)
        ax.add_patch(Rectangle((s * 31.5 - 1.8, fl_t + 3), 3.6, 1.8, fc="#555", ec="k", lw=0.6, zorder=6))
    if kind == "doublet":
        d = des["d_orifice"] * 1e3
        L = des["land_length"] * 1e3
        th = math.radians(des["impingement_full_angle_deg"] / 2)
        ximp = des["impingement_dist_over_d"] * d
        r_exit = ximp * math.sin(th)
        y_exit = -pl_t
        dy = L * math.cos(th)
        dx = L * math.sin(th)
        for s in (-1, 1):
            e = np.array([s * r_exit, y_exit])
            a = np.array([s * (r_exit + dx), y_exit + dy])
            n = np.array([math.cos(th) * s, math.sin(th)]) * d / 2   # normal to the tilted axis
            poly = [a + n, e + n, e - n, a - n]
            ax.add_patch(Polygon(poly, closed=True, fc="#cfe8ff", ec="k", lw=0.7, zorder=4))
            cb = [(a + n)[0], (a + n)[1]], [(a - n)[0], (a - n)[1]]
            ax.add_patch(Polygon([(s * (r_exit + dx) - s * 2.0, y_exit + dy), (s * (r_exit + dx) + s * 2.0, y_exit + dy),
                                  (s * (r_exit + dx) + s * 2.0, 0), (s * (r_exit + dx) - s * 2.0, 0)], closed=True, fc="#cfe8ff", ec="k", lw=0.7, zorder=4))
            ax.plot([e[0], 0], [e[1], y_exit - ximp * math.cos(th)], color="#0072B2", lw=2.2, zorder=5)
        yimp = y_exit - ximp * math.cos(th)
        ax.plot([0], [yimp], "o", color="#0072B2", ms=5, zorder=6)
        xs = np.linspace(-9, 9, 5)
        for xx in xs[[0, 1, 3, 4]]:
            ax.plot([0, xx], [yimp, yimp - 10], color="#0072B2", lw=0.9, alpha=0.7, zorder=5)
        _dim(ax, (-fl_r - 4, 0), (-fl_r - 4, -pl_t), f"plate t = {pl_t:.0f} mm\nbrass C360", off=(-2, 0), ha="right", fs=7.5)
        ax.text(12.0, -pl_t - 3.0, f"Ø{d:.2f} mm × {L:.1f} mm land\n(L/D = {des['l_over_d']:.0f}, 2θ = {des['impingement_full_angle_deg']:.0f}°)",
                fontsize=7.5, ha="left", va="top", zorder=10, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.95))
        ax.text(0, yimp - 12.5, f"impingement point, {des['impingement_dist_over_d']:.0f}d = {ximp:.1f} mm", ha="center", va="top", fontsize=7.5)
        ax.set_title("(a) Like-on-like doublet plate (2 pairs, 4 orifices)", fontsize=10)
    else:
        rp, g_ = des["r_post"] * 1e3, des["gap"] * 1e3
        L = des["land_length"] * 1e3
        for s in (-1, 1):
            ax.add_patch(Rectangle((s * rp - (0 if s > 0 else 0), -pl_t), 0, 0))
        # gap = white channel through plate between rp and rp+g
        for s in (-1, 1):
            xa, xb = (rp, rp + g_) if s > 0 else (-rp - g_, -rp)
            ax.add_patch(Rectangle((xa, -pl_t), xb - xa, pl_t, fc="#cfe8ff", ec="k", lw=0.5, zorder=4))
            ax.add_patch(Rectangle((xa - 1.3 * (1 if s > 0 else -1) * 0, 0), 0, 0))
        # post carries a 3 mm air bore
        ax.add_patch(Rectangle((-1.5, -pl_t), 3.0, pl_t, fc="#e8f6e8", ec="k", lw=0.7, zorder=4))
        ax.annotate("air bore Ø3 mm", xy=(0, -pl_t * 0.4), xytext=(-fl_r + 2, -pl_t - 9), fontsize=7.5, ha="left", va="top", color="#1a5e1a",
                    arrowprops=dict(arrowstyle="->", lw=0.8, color="#1a5e1a"), zorder=10)
        ax.annotate(f"water annulus gap {g_:.3f} mm\n(post r = {rp:.1f} mm, L/D$_h$ = {des['l_over_dh']:.0f})", xy=(rp + g_ / 2, -pl_t / 2),
                    xytext=(rp + 8, -pl_t - 7), fontsize=7.5, ha="left", va="top", zorder=10,
                    arrowprops=dict(arrowstyle="->", lw=0.8), bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.95))
        for s in (-1, 1):
            ax.annotate("", xy=(s * (rp + g_ / 2 + 3.5), -pl_t - 9), xytext=(s * (rp + g_ / 2), -pl_t),
                        arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.6), zorder=6)
        ax.annotate("", xy=(0, -pl_t - 12), xytext=(0, -pl_t), arrowprops=dict(arrowstyle="-|>", color="#2a8a2a", lw=1.6), zorder=6)
        _dim(ax, (-fl_r - 4, 0), (-fl_r - 4, -pl_t), f"plate t = {pl_t:.0f} mm\nAl 6061-T6", off=(-2, 0), ha="right", fs=7.5)
        ax.set_title("(b) Coaxial pintle plate (water annulus + centre air)", fontsize=10)
    # shared annotations
    _dim(ax, (-ri, h_tube + 3), (ri, h_tube + 3), f"bore Ø{2 * ri:.0f} mm", fs=7.5)
    _dim(ax, (ri, h_tube - 8), (ro, h_tube - 8), f"{struct['manifold_wall_mm']:.0f} mm wall", off=(9, 0), fs=7.5)
    ax.annotate("Parker AS568-224\nface-seal gland", xy=(g["r_in"] + g["w"] / 2, g["d"] / 2), xytext=(fl_r + 4, 18), fontsize=7.5, ha="left",
                arrowprops=dict(arrowstyle="->", lw=0.8), bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.95), zorder=10)
    ax.set_xlim(-fl_r - 24, fl_r + 40)
    ax.set_ylim(-48, h_tube + 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([0, 0], [-47, h_tube + 8], color="gray", lw=0.7, ls="-.", zorder=0)


def struct_oring():
    g = hs.ORingGland()
    return {"r_in": 0.5 * g.id_ring * 1e3, "w": g.width_nom * 1e3, "d": g.depth_nom * 1e3,
            "r_out": (0.5 * g.id_ring + g.width_nom) * 1e3, "cs": g.cs_nom * 1e3}


def fig4(summ):
    des = summ["design"]
    st, og = des["structure"], des["oring"]
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], width_ratios=[1, 1, 0.95], hspace=0.0, wspace=0.08)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    _manifold(a1, "doublet", des["doublet"], st)
    _manifold(a2, "pintle", des["pintle"], st)
    # gland detail
    a3 = fig.add_subplot(gs[1, 0])
    g = struct_oring()
    w, d, cs = g["w"], g["d"], g["cs"]
    a3.add_patch(Rectangle((-w / 2 - 4, d), w + 8, 3.0, fc="#b9c3cc", ec="k", lw=1))          # flange above
    a3.add_patch(Rectangle((-w / 2, 0), w, d, fc="white", ec="none"))
    a3.add_patch(Rectangle((-w / 2 - 4, -3), w + 8, 3.0, fc="#d9b24c", ec="k", lw=1))          # plate below
    a3.plot([-w / 2, -w / 2, w / 2, w / 2], [d, 0, 0, d], color="k", lw=1.0)
    a3.add_patch(Circle((0, d / 2), cs / 2, fc="none", ec="#888", ls="--", lw=1))
    ew = cs ** 2 / d
    a3.add_patch(Ellipse((0, d / 2), ew, d, fc="#2a2a2a", ec="k", zorder=4))
    a3.text(0, d / 2, "O-ring", color="white", fontsize=8, ha="center", va="center", zorder=5)
    _dim(a3, (w / 2 + 1.0, 0), (w / 2 + 1.0, d), f"depth {og['gland_depth_in']:.3f} in\n({d:.2f} mm)", off=(0.4, 0), fs=7.8, ha="left")
    _dim(a3, (-w / 2, -1.0), (w / 2, -1.0), f"width {og['gland_width_in']:.3f} in ({w:.2f} mm)", off=(0, -0.75), fs=7.8, va="top")
    a3.annotate(f"CS {og['cross_section_in']:.3f} in (dashed, free)", xy=(-cs / 2 * 0.7, d / 2 + cs / 2 * 0.7), xytext=(-w / 2 - 3.8, d + 6.0), fontsize=7.8,
                arrowprops=dict(arrowstyle="->", lw=0.8, connectionstyle="arc3,rad=0.2"), ha="left", zorder=10)
    a3.text(3.2, d + 1.5, "flange", ha="center", va="center", fontsize=8)
    a3.text(0, -1.5, "", ha="center")
    a3.text(-w / 2 - 3.8, -4.4, "", fontsize=8)
    a3.set_xlim(-w / 2 - 5, w / 2 + 11)
    a3.set_ylim(-5.2, d + 7.5)
    a3.set_aspect("equal")
    a3.axis("off")
    a3.set_title("(c) Face-seal gland detail (proof-pressure squeeze)", fontsize=10)
    # table
    a4 = fig.add_subplot(gs[1, 1:])
    a4.axis("off")
    rows = [
        ["Manifold (6061-T6)", f"bore Ø{st['manifold_bore_mm']:.0f} mm, wall {st['manifold_wall_mm']:.0f} mm", f"Sy {st['yield_strength_MPa']:.0f} MPa", ""],
        ["MEOP / proof (1.5×)", f"{st['MEOP_psi']:.0f} psi / {st['proof_pressure_psi']:.0f} psi", "", ""],
        ["Hoop stress @ proof (Lamé)", f"{st['hoop_stress_proof_MPa']:.2f} MPa", "SF (yield)", f"{st['sf_hoop_yield_at_proof']:.1f}"],
        ["Axial stress @ proof", f"{st['axial_stress_proof_MPa']:.2f} MPa", "SF (yield)", f"{st['sf_axial_yield_at_proof']:.1f}"],
        ["Plate bending @ proof (brass)", f"{st['plate_bending_stress_proof_MPa']:.2f} MPa", "SF (yield)", f"{st['sf_plate_brass_yield_at_proof']:.1f}"],
        ["O-ring squeeze (nom / min–max)", f"{og['squeeze_nominal_pct']:.1f} % / {og['squeeze_min_pct']:.1f}–{og['squeeze_max_pct']:.1f} %", "limit", "15–25 %"],
        ["Gland fill (nom / max)", f"{og['fill_nominal_pct']:.1f} % / {og['fill_max_pct']:.1f} %", "limit", "< 85 %"],
        ["Minimum structural SF", f"{st['min_safety_factor']:.1f}", "requirement", "> 4.0"],
    ]
    tb = a4.table(cellText=rows, colLabels=["Check", "Value", "Criterion", "Result"], cellLoc="left", loc="center",
                  colWidths=[0.34, 0.34, 0.14, 0.14])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.75)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor("#1f3b57")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif r == len(rows):
            cell.set_facecolor("#e3f3e3")
            cell.get_text().set_fontweight("bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f6f8")
    a4.set_title("(d) Structural and sealing margin summary (all values from results/summary_metrics.json)", fontsize=10)
    fig.suptitle("Interchangeable-plate injector architecture, face seal and pressure-containment margins", y=0.93, fontsize=13, fontweight="bold")
    _save(fig, "04_injector_architecture_sealing.png")


def main():
    summ, pr, rr = _load()
    fig1(summ, pr)
    fig2(summ)
    fig3(summ, pr, rr)
    fig4(summ)


if __name__ == "__main__":
    main()
