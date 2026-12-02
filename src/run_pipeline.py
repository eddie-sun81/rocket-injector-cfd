"""End-to-end pipeline:  sizing -> 2D solver sweeps -> results/ -> CFD export -> figures.

Run:  .venv/bin/python -m src.run_pipeline
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import hydraulic_sizing as hs
from .cfd_export import export_all
from .orifice_flow_solver import Geometry, OrificeSolver, ks_over_d_from_ra

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

DP_SWEEP_PSI = [30.0, 45.0, 60.0, 80.0, 100.0]
RE_EXTENSION = [1.0e4, 2.0e4, 1.0e5, 1.6e5]          # doublet-only wide-Re sweep (Fig. 3)
FINISHES = {"reamed": 0.8, "machined": 1.6, "dmls": 15.0}   # Ra [um]; DMLS band 12-18 um
DESIGN_FINISH = "machined"
THETA = 0.2
GRID = {"doublet": 28, "pintle": 24}


def _chain(spec: dict) -> dict:
    """Run one (element, finish) chain of solver cases with warm starts."""
    kind, finish, ra = spec["kind"], spec["finish"], spec["ra"]
    d_h, lod, area = spec["d_hyd"], spec["l_over_d"], spec["area"]
    ks_d = ks_over_d_from_ra(ra, d_h)
    geom = Geometry.doublet(GRID[kind], lod) if kind == "doublet" else Geometry.pintle(spec["r_post"] / spec["gap"], GRID[kind], lod)
    solver = OrificeSolver(geom, theta=THETA)
    rows, fields = [], None

    def run(re_d, series, dp_psi=float("nan"), keep=False):
        r = solver.solve(re_d, ks_d, keep_fields=keep)
        rows.append({"element": kind, "finish": finish, "ra_um": ra, "series": series, "dp_psi": dp_psi,
                     "re_d": re_d, "ks_over_d": ks_d, "f_wall": r.f_wall, "cd_solver": r.cd, "cc_solver": r.cc,
                     "cp_min_wall": r.cp_min_wall, "pressure_recovery": r.pressure_recovery, "x_vc_over_ref": r.x_vc,
                     "mass_imbalance": r.mass_imbalance, "steps": r.steps, "converged": r.converged,
                     "cd_analytic_rough": hs.cd_with_roughness(re_d, lod, ks_d),
                     "cd_analytic_smooth": hs.cd_noncavitating(re_d, lod)})
        return r

    for dp_psi in DP_SWEEP_PSI:
        dp = dp_psi * hs.PSI
        cd = hs.cd_with_roughness(5e4, lod, ks_d)
        r = None
        for it in range(3):                                   # fixed-point: Re <-> Cd
            re_d = hs.RHO_W * cd * math.sqrt(2 * dp / hs.RHO_W) * d_h / hs.MU_W
            keep = finish == DESIGN_FINISH and dp_psi == 60.0
            if it > 0:
                rows.pop()
            r = run(re_d, "pressure", dp_psi, keep)
            if abs(r.cd - cd) / cd < 0.005:
                break
            cd = r.cd
        if keep and r.fields is not None:
            fields = dict(r.fields)
            fields.update({"cd": r.cd, "dp_Pa": dp, "u_o": r.cd * math.sqrt(2 * dp / hs.RHO_W), "re_d": re_d,
                           "ref_length_m": d_h / 2.0})
    if kind == "doublet":
        for re_d in RE_EXTENSION:
            run(re_d, "re_sweep")
    return {"rows": rows, "fields": fields}


def _grid_task(spec: dict) -> dict:
    kind, n = spec["kind"], spec["n"]
    d_h, lod = spec["d_hyd"], spec["l_over_d"]
    geom = Geometry.doublet(n, lod) if kind == "doublet" else Geometry.pintle(spec["r_post"] / spec["gap"], n, lod)
    ks_d = ks_over_d_from_ra(FINISHES["reamed"], d_h)
    s = OrificeSolver(geom, theta=THETA)
    r = s.solve(spec["re_d"], ks_d)
    return {"kind": kind, "n": n, "cd": r.cd, "cc": r.cc, "steps": r.steps, "converged": r.converged}


def main() -> None:
    t0 = time.time()
    RESULTS.mkdir(exist_ok=True)
    design = hs.full_design()
    dbl, pin = design["doublet"], design["pintle"]

    specs = []
    for kind in ("doublet", "pintle"):
        d = dbl if kind == "doublet" else pin
        for finish, ra in FINISHES.items():
            specs.append({"kind": kind, "finish": finish, "ra": ra,
                          "d_hyd": d["d_orifice"] if kind == "doublet" else d["d_hyd"],
                          "l_over_d": d["l_over_d"] if kind == "doublet" else d["l_over_dh"],
                          "area": d["area_total"], "r_post": pin["r_post"], "gap": pin["gap"]})
    grid_specs = []
    for kind, ns in (("doublet", (20, 28, 40)), ("pintle", (16, 24, 32))):
        d = dbl if kind == "doublet" else pin
        re_d = d["re_d"] if kind == "doublet" else d["re_dh"]
        for n in ns:
            grid_specs.append({"kind": kind, "n": n, "re_d": re_d, "l_over_d": d["l_over_d"] if kind == "doublet" else d["l_over_dh"],
                               "d_hyd": d["d_orifice"] if kind == "doublet" else d["d_hyd"], "r_post": pin["r_post"], "gap": pin["gap"]})

    workers = max(1, min(os.cpu_count() or 1, 8))
    print(f"[pipeline] {len(specs)} solver chains + {len(grid_specs)} grid-study cases on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        f1 = [ex.submit(_chain, s) for s in specs]
        f2 = [ex.submit(_grid_task, s) for s in grid_specs]
        chains = [f.result() for f in f1]
        grids = [f.result() for f in f2]
    print(f"[pipeline] solver done in {time.time() - t0:.1f} s", flush=True)

    rows = [r for c in chains for r in c["rows"]]
    df = pd.DataFrame(rows)
    for c in chains:
        if c["fields"] is not None:
            f = c["fields"]
            kind = "doublet" if f["r_in"] == 0.0 else "pintle"
            np.savez_compressed(RESULTS / f"flowfield_{kind}.npz", **{k: np.asarray(v) for k, v in f.items()})

    # ---- merge analytical columns on the pressure series ----
    areas = {"doublet": dbl["area_total"], "pintle": pin["area_total"]}
    dp_arr = np.array(DP_SWEEP_PSI)
    ana = {"doublet": hs.analytical_sweep(hs.size_doublet(), "doublet", dp_arr),
           "pintle": hs.analytical_sweep(hs.size_pintle(), "pintle", dp_arr)}
    pr = df[df.series == "pressure"].copy()
    for col in ("mdot_single_phase", "mdot_cavitation_limited", "K", "K_onset", "cavitating", "cd_eff"):
        pr[col + "_analytic"] = [ana[e][col][DP_SWEEP_PSI.index(dp)] for e, dp in zip(pr.element, pr.dp_psi)]
    pr["mdot_solver"] = [cd * areas[e] * math.sqrt(2 * hs.RHO_W * dp * hs.PSI) for e, cd, dp in zip(pr.element, pr.cd_solver, pr.dp_psi)]
    # solver-based cavitation inception: p_min,abs = p_atm + Cp_min Cd^2 dP = p_vapour
    pr["dp_onset_solver_psi"] = (hs.P_ATM - hs.P_VAP) / (-pr.cp_min_wall * pr.cd_solver ** 2) / hs.PSI

    def penalty(frame, keys):
        ref = frame[frame.finish == "reamed"].set_index(keys)["cd_solver"]
        idx = frame.set_index(keys).index
        return (100.0 * (1.0 - frame["cd_solver"].values / ref.reindex(idx).values))

    pr["cd_penalty_vs_reamed_pct"] = penalty(pr, ["element", "dp_psi"])
    pr = pr.sort_values(["element", "finish", "dp_psi"]).reset_index(drop=True)
    pr.to_csv(RESULTS / "pressure_sweep.csv", index=False, float_format="%.6g")

    rs = df[df.series == "re_sweep"].copy()
    rr = pd.concat([df[(df.series == "pressure") & (df.element == "doublet")], rs]).sort_values(["finish", "re_d"]).copy()
    ref = rr[rr.finish == "reamed"].set_index("re_d")["cd_solver"]
    rr["cd_penalty_vs_reamed_pct"] = 100.0 * (1.0 - rr["cd_solver"].values / ref.reindex(rr["re_d"]).values)
    rr["cda_mm2"] = rr["cd_solver"] * (math.pi / 4) * (dbl["d_orifice"] * 1e3) ** 2
    rr.to_csv(RESULTS / "reynolds_sweep_doublet.csv", index=False, float_format="%.6g")

    # ---- summary metrics ----
    def at60(e, fin):
        return pr[(pr.element == e) & (pr.finish == fin) & (pr.dp_psi == 60.0)].iloc[0]

    solver_sum = {}
    for e in ("doublet", "pintle"):
        solver_sum[e] = {}
        for fin in FINISHES:
            r = at60(e, fin)
            sub = pr[(pr.element == e) & (pr.finish == fin)]
            solver_sum[e][fin] = {
                "ra_um": FINISHES[fin], "ks_over_d": float(r.ks_over_d), "re_d_60psi": float(r.re_d),
                "cd_60psi": float(r.cd_solver), "cc_60psi": float(r.cc_solver),
                "cp_min_wall_60psi": float(r.cp_min_wall), "pressure_recovery_60psi": float(r.pressure_recovery),
                "x_vc_over_ref_60psi": float(r.x_vc_over_ref),
                "mdot_60psi_single_phase_kg_s": float(r.mdot_solver),
                "cd_penalty_vs_reamed_60psi_pct": float(r.cd_penalty_vs_reamed_pct),
                "cd_penalty_vs_reamed_min_pct": float(sub.cd_penalty_vs_reamed_pct.min()),
                "cd_penalty_vs_reamed_max_pct": float(sub.cd_penalty_vs_reamed_pct.max()),
                "cd_analytic_rough_60psi": float(r.cd_analytic_rough),
                "cd_solver_vs_analytic_pct": float(100 * (r.cd_solver / r.cd_analytic_rough - 1)),
                "dp_onset_solver_psi": float(r.dp_onset_solver_psi),
            }
    # DMLS Ra band (12-18 um) from the validated analytical roughness model
    band = {}
    for e, d_h, lod in (("doublet", dbl["d_orifice"], dbl["l_over_d"]), ("pintle", pin["d_hyd"], pin["l_over_dh"])):
        re60 = float(at60(e, "dmls").re_d)
        cd_ream = hs.cd_with_roughness(re60, lod, ks_over_d_from_ra(0.8, d_h))
        band[e] = {f"ra_{ra}um_penalty_pct": float(100 * (1 - hs.cd_with_roughness(re60, lod, ks_over_d_from_ra(ra, d_h)) / cd_ream))
                   for ra in (12.0, 15.0, 18.0)}

    grid_sum = {}
    for e in ("doublet", "pintle"):
        g = sorted([x for x in grids if x["kind"] == e], key=lambda x: x["n"])
        grid_sum[e] = {"levels": [{"cells_per_ref": x["n"], "cd": x["cd"], "cc": x["cc"]} for x in g],
                       "cd_change_finest_two_pct": float(100 * abs(g[-1]["cd"] - g[-2]["cd"]) / g[-1]["cd"])}

    def cd_design(e):
        return float(at60(e, DESIGN_FINISH).cd_solver)

    summary = {
        "generated_by": "src/run_pipeline.py",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "platform": platform.platform(), "runtime_s": round(time.time() - t0, 1)},
        "design": design,
        "solver": {"theta_upwind_blend": THETA, "grid_cells_per_ref": GRID, "finish_design_case": DESIGN_FINISH,
                   "ks_over_Ra": 5.0, "per_element": solver_sum, "dmls_ra_band_analytical_penalty": band,
                   "grid_study": grid_sum,
                   "all_cases_converged": bool(df.converged.all()),
                   "max_mass_imbalance": float(df.mass_imbalance.max()),
                   "n_cases": int(len(df))},
        "headline": {
            "doublet_d_orifice_mm": dbl["d_orifice"] * 1e3, "doublet_n_orifices": dbl["n_orifices"],
            "pintle_gap_mm": pin["gap"] * 1e3, "pintle_r_post_mm": pin["r_post"] * 1e3,
            "design_mdot_kg_s": design["targets"]["mdot_kg_s"],
            "analytic_mdot_60psi_cavitation_limited_kg_s": {e: float(at60(e, DESIGN_FINISH).mdot_cavitation_limited_analytic) for e in ("doublet", "pintle")},
            "solver_mdot_60psi_single_phase_kg_s": {e: float(at60(e, DESIGN_FINISH).mdot_solver) for e in ("doublet", "pintle")},
            "solver_cd_60psi_machined": {e: cd_design(e) for e in ("doublet", "pintle")},
        },
    }
    (RESULTS / "summary_metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    written = export_all(ROOT / "cfd_export", hs.size_doublet(), hs.size_pintle(), FINISHES[DESIGN_FINISH])
    print(f"[pipeline] wrote results/ and {len(written)} CFD export files; total {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
