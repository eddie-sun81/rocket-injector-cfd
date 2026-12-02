"""Unit/regression tests for the cold-flow injector pipeline."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import hydraulic_sizing as hs
from src.cfd_export import block_layout, case_geometry, export_all, hex_volume
from src.orifice_flow_solver import Geometry, OrificeSolver

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def dbl():
    return hs.size_doublet()


@pytest.fixture(scope="module")
def pin():
    return hs.size_pintle()


# ---------------------------------------------------------------- sizing ---
def test_design_point_hits_target_flow_and_stiffness(dbl, pin):
    for des in (dbl, pin):
        mdot = des.cd_design * des.area_total * math.sqrt(2 * hs.RHO_W * hs.DP_DESIGN)
        assert mdot == pytest.approx(hs.MDOT_TARGET, rel=1e-4)
        assert des.velocity == pytest.approx(hs.MDOT_TARGET / (hs.RHO_W * des.area_total), rel=1e-9)
    assert dbl.area_total == pytest.approx(pin.area_total, rel=1e-6)   # interchangeable plates, same flow area
    lo, hi = hs.STIFFNESS_BAND
    assert lo <= hs.STIFFNESS_DESIGN <= hi
    pc = hs.DP_DESIGN / hs.PSI / hs.STIFFNESS_DESIGN
    assert hs.DP_DESIGN / hs.PSI / pc == pytest.approx(hs.STIFFNESS_DESIGN)


def test_colebrook_white_reference_values():
    assert hs.colebrook_white(1e5, 1e-12) == pytest.approx(0.0180, abs=2e-4)           # smooth pipe
    assert hs.colebrook_white(1e8, 0.05) == pytest.approx(0.0716, abs=1e-3)           # fully rough
    assert hs.colebrook_white(1000.0, 0.01) == pytest.approx(0.064)                    # laminar


def test_mdot_scales_with_sqrt_dp(dbl):
    dp = np.array([30.0, 60.0, 100.0])
    a = hs.analytical_sweep(dbl, "doublet", dp)
    ratio = a["mdot_single_phase"][2] / a["mdot_single_phase"][0]
    assert ratio == pytest.approx(math.sqrt(100 / 30), rel=0.02)   # Cd(Re) only weakly dependent
    # exact for a constant-Cd orifice:  mdot = Cd A sqrt(2 rho dP)
    m = [0.7 * dbl.area_total * math.sqrt(2 * hs.RHO_W * p * hs.PSI) for p in dp]
    assert m[2] / m[0] == pytest.approx(math.sqrt(100 / 30), rel=1e-12)


def test_cavitation_number_monotonic_and_choking(dbl):
    dp = np.linspace(30, 100, 36)
    a = hs.analytical_sweep(dbl, "doublet", dp)
    assert np.all(np.diff(a["K"]) < 0)                      # K falls as dP rises
    assert np.all(a["K"] > 1.0)                             # p_down > p_v
    assert np.all(a["mdot_cavitation_limited"] <= a["mdot_single_phase"] + 1e-12)
    # once cavitating, Cc*sqrt(K) governs: mdot grows slower than sqrt(dP)
    cav = a["cavitating"]
    assert cav.any()
    i = np.where(cav)[0]
    g = np.gradient(np.log(a["mdot_cavitation_limited"][i]), np.log(dp[i]))
    assert np.all(g < 0.5)
    # back pressure raises K  (rig variant)
    k_hi = hs.cavitation_number(60 * hs.PSI, hs.P_ATM + 30 * hs.PSI)
    assert k_hi > hs.cavitation_number(60 * hs.PSI, hs.P_ATM)
    # Nurick onset: K_i = (Cd/Cc)^2
    assert dbl.k_onset == pytest.approx((dbl.cd_noncav / hs.CC_SHARP) ** 2)


def test_oring_gland_bounds():
    g = hs.ORingGland().report()
    for key in ("squeeze_nominal_pct", "squeeze_min_pct", "squeeze_max_pct"):
        assert 15.0 <= g[key] <= 25.0, key
    assert g["fill_nominal_pct"] < 85.0 and g["fill_max_pct"] < 85.0


def test_manifold_safety_factor_above_four():
    s = hs.structural_checks()
    assert s["min_safety_factor"] > 4.0
    assert s["proof_pressure_psi"] == pytest.approx(1.5 * s["MEOP_psi"])
    hoop, axial = hs.lame_hoop_axial(1e6, 20e-3, 26e-3)
    assert hoop == pytest.approx(1e6 * (26**2 + 20**2) / (26**2 - 20**2))
    assert hoop > axial


def test_roughness_ordering_analytic(dbl):
    re = dbl.re_d
    cd = [hs.cd_with_roughness(re, dbl.l_over_d, 5.0 * ra * 1e-6 / dbl.d_orifice) for ra in (0.8, 1.6, 15.0)]
    assert cd[0] > cd[1] > cd[2]


# --------------------------------------------------------------- solver ---
@pytest.fixture(scope="module")
def solved_doublet():
    s = OrificeSolver(Geometry.doublet(n=12), theta=0.2)
    res = s.solve(4.5e4, 0.0, max_time=45.0, t_min_cold=36.0, keep_fields=True)
    return s, res


def test_mass_conservation_across_contraction(solved_doublet):
    s, res = solved_doublet
    q = s.g.area_orifice
    flux = s.mass_fluxes()
    assert np.max(np.abs(flux - q) / q) < 1e-9          # every x-plane carries the inlet flux
    i_c = int(round(s.g.x_up / s.dx))
    assert flux[i_c - 2] == pytest.approx(flux[i_c + 2], rel=1e-9)   # across the area change
    assert flux[0] == pytest.approx(flux[-1], rel=1e-9)
    # continuity residual in every fluid cell
    div = (s.u[1:] - s.u[:-1]) / s.dx + (s.rf[1:][None, :] * s.v[:, 1:] - s.rf[:-1][None, :] * s.v[:, :-1]) / (s.rc * s.dr)[None, :]
    assert np.abs(div[s.F]).max() < 1e-8


def test_solver_physical_sanity(solved_doublet):
    s, res = solved_doublet
    assert 0.70 < res.cd < 0.90
    assert res.cp_min_wall < 0.0                      # low-pressure vena contracta
    assert 0.0 < res.pressure_recovery < 1.0
    assert np.isfinite(s.u).all() and np.isfinite(s.p).all()
    # orifice velocity profile integrates to the continuity value
    assert res.mass_imbalance < 1e-9


def test_solver_cd_matches_analytic_correlation(solved_doublet):
    s, res = solved_doublet
    ref = hs.cd_with_roughness(4.5e4, 4.0, 1e-9)
    assert abs(res.cd / ref - 1.0) < 0.04


def test_solver_roughness_penalty_matches_pipeline_results():
    f = RESULTS / "pressure_sweep.csv"
    if not f.exists():
        pytest.skip("run src.run_pipeline first")
    df = pd.read_csv(f)
    d = df[(df.element == "doublet") & (df.dp_psi == 60.0)].set_index("finish")
    assert d.loc["reamed", "cd_solver"] > d.loc["machined", "cd_solver"] > d.loc["dmls", "cd_solver"]
    # sweep mdot follows sqrt(dP) within the weak Cd(Re) variation
    r = df[(df.element == "doublet") & (df.finish == "machined")].set_index("dp_psi")["mdot_solver"]
    assert r[100.0] / r[30.0] == pytest.approx(math.sqrt(100 / 30), rel=0.02)
    assert df.converged.all()


# ----------------------------------------------------------- CFD export ---
@pytest.mark.parametrize("kind", ["doublet", "pintle"])
def test_blockmesh_topology_is_valid(kind, dbl, pin):
    geo = case_geometry(kind, dbl, pin)
    verts, blocks, patches = block_layout(geo, 12)
    for b in blocks:
        assert hex_volume(verts, b["v"]) > 0.0
    vol = sum(hex_volume(verts, b["v"]) for b in blocks)
    # wedge volume = (angle / 2pi) * axisymmetric volume
    ang = math.radians(5.0) / (2 * math.pi)
    exp = ang * math.pi * (geo["r_top"] ** 2 * geo["x_up"] + (geo["r_out"] ** 2 - geo["r_in"] ** 2) * geo["length"])
    # plenum above the post/axis region of the pintle is fully fluid for x<0, so same formula applies
    assert vol == pytest.approx(exp, rel=2e-3)
    assert {"inlet", "outlet", "wall", "front", "back"} <= set(patches)
    assert len(patches["outlet"][1]) == 1


def test_cfd_export_files_generated(tmp_path, dbl, pin):
    written = export_all(tmp_path, dbl, pin)
    names = {Path(w).relative_to(tmp_path).as_posix() for w in written}
    for kind in ("doublet", "pintle"):
        for rel in ("0/U", "0/p", "0/k", "0/omega", "0/nut", "constant/transportProperties", "system/blockMeshDict",
                    "system/fvSchemes", "system/fvSolution", "system/controlDict", "Allrun"):
            assert f"openfoam_{kind}/{rel}" in names
        assert f"fluent/injector_{kind}.jou" in names
    ctl = (tmp_path / "openfoam_doublet/system/controlDict").read_text()
    assert "simpleFoam" in ctl
    assert "kOmegaSST" in (tmp_path / "openfoam_doublet/constant/turbulenceProperties").read_text()
    u = (tmp_path / "openfoam_doublet/0/U").read_text()
    geo = case_geometry("doublet", dbl, pin)
    assert f"{geo['u_in']:.9g}" in u
    jou = (tmp_path / "fluent/injector_pintle.jou").read_text()
    assert "kw-sst" in jou and "axisymmetric" in jou and f"{pin.r_outer*1e3:.4f}" in jou
    for f in tmp_path.rglob("*"):
        if f.is_file():
            txt = f.read_text()
            assert txt.count("{") == txt.count("}") or f.suffix == ".jou" or f.name == "Allrun"


def test_summary_json_consistent_if_present():
    f = RESULTS / "summary_metrics.json"
    if not f.exists():
        pytest.skip("run src.run_pipeline first")
    s = json.loads(f.read_text())
    assert s["solver"]["all_cases_converged"]
    assert s["solver"]["max_mass_imbalance"] < 1e-9
    assert s["design"]["structure"]["min_safety_factor"] > 4.0
