"""First-principles hydraulic sizing of interchangeable cold-flow injector elements.

Elements
--------
* Like-on-like impinging doublet (water/water), brass plate
* Coaxial pintle (water annulus + centre air jet), 6061-T6 plate

Design point: 0.25 kg/s water at 60 psi injector pressure drop (dP), with
dP/Pc = 15-20 % "stiffness" implying the hot-fire chamber pressure this
cold-flow element is a simulant for.

All internal units are SI. Pressures in the public API that end in ``_psi``
are psi; everything else is Pa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import brentq

PSI = 6894.757293168
IN = 0.0254

# ---------------------------------------------------------------- fluids ---
RHO_W = 998.2      # kg/m3  water 20 C
MU_W = 1.002e-3    # Pa s
SIGMA_W = 0.0728   # N/m
P_VAP = 2339.0     # Pa     water 20 C
P_ATM = 101325.0   # Pa
RHO_AIR = 1.204    # kg/m3 ambient
R_AIR, GAMMA, T0_AIR = 287.05, 1.4, 293.15

CC_SHARP = 0.611   # Nurick/Von Mises sharp-edge contraction coefficient

# --------------------------------------------------------------- targets ---
MDOT_TARGET = 0.25           # kg/s
DP_DESIGN = 60.0 * PSI       # Pa
STIFFNESS_BAND = (0.15, 0.20)
STIFFNESS_DESIGN = 0.175
MEOP = 100.0 * PSI           # top of the 30-100 psi sweep
PROOF_FACTOR = 1.5


# ------------------------------------------------------------ correlations ---
def colebrook_white(re: float, rel_rough: float) -> float:
    """Darcy friction factor from the Colebrook-White equation (rel_rough = ks/D)."""
    if re < 2300.0:
        return 64.0 / max(re, 1.0)
    f0 = 0.25 / (math.log10(rel_rough / 3.7 + 5.74 / re ** 0.9)) ** 2  # Swamee-Jain seed

    def g(f):
        return 1.0 / math.sqrt(f) + 2.0 * math.log10(rel_rough / 3.7 + 2.51 / (re * math.sqrt(f)))

    return brentq(g, 0.2 * f0, 5.0 * f0, xtol=1e-12)


def cd_noncavitating(re: float, l_over_d: float) -> float:
    """Lichtarowicz-type short-orifice discharge coefficient (smooth wall, sharp inlet).

    1/Cd = 1/Cd_inf + 20 (1 + 2.25 L/D) / Re,   Cd_inf = 0.827 - 0.0085 L/D
    """
    cd_inf = 0.827 - 0.0085 * l_over_d
    return 1.0 / (1.0 / cd_inf + 20.0 * (1.0 + 2.25 * l_over_d) / re)


def cd_with_roughness(re: float, l_over_d: float, ks_over_d: float) -> float:
    """Analytical rough-wall Cd: add the excess Colebrook friction loss over smooth.

    1/Cd^2 = 1/Cd_smooth^2 + (f_rough - f_smooth) L/D
    """
    cd_s = cd_noncavitating(re, l_over_d)
    df = colebrook_white(re, ks_over_d) - colebrook_white(re, 0.0 + 1e-12)
    return 1.0 / math.sqrt(1.0 / cd_s ** 2 + max(df, 0.0) * l_over_d)


def nurick_ki(cd_noncav: float, cc: float = CC_SHARP) -> float:
    """Cavitation-onset cavitation number K_i = (Cd/Cc)^2 (Nurick 1976)."""
    return (cd_noncav / cc) ** 2


def cavitation_number(dp: float, p_back_abs: float = P_ATM) -> float:
    """Nurick K = (p_up - p_v)/(p_up - p_down)."""
    return (dp + p_back_abs - P_VAP) / dp


def cd_effective(re: float, l_over_d: float, dp: float, p_back_abs: float = P_ATM,
                 cc: float = CC_SHARP) -> tuple[float, float, float, bool]:
    """Return (Cd_eff, Cd_noncav, K, cavitating). Cavitating branch: Cd = Cc sqrt(K)."""
    cd0 = cd_noncavitating(re, l_over_d)
    k = cavitation_number(dp, p_back_abs)
    cd_cav = cc * math.sqrt(k)
    return min(cd0, cd_cav), cd0, k, cd_cav < cd0


def smd_weber(d_ref: float, velocity: float, c: float = 3.0) -> float:
    """Weber-scaling Sauter mean diameter  SMD = C d_ref We^(-1/3)  [m].

    Order-of-magnitude estimate (+/-50 %); validate with PDPA / patternator.
    """
    we = RHO_W * velocity ** 2 * d_ref / SIGMA_W
    return c * d_ref * we ** (-1.0 / 3.0)


def air_choked_mdot(d_bore: float, p0_abs: float, cd: float = 0.8) -> tuple[float, float]:
    """Choked (or subsonic if p0 too low) air mass flow and exit velocity [kg/s, m/s]."""
    a = math.pi * d_bore ** 2 / 4.0
    crit = ((GAMMA + 1) / 2) ** (GAMMA / (GAMMA - 1))
    if p0_abs / P_ATM >= crit:
        mdot = cd * a * p0_abs * math.sqrt(GAMMA / (R_AIR * T0_AIR)) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))
        v = math.sqrt(GAMMA * R_AIR * T0_AIR * 2 / (GAMMA + 1))
    else:
        pr = P_ATM / p0_abs
        v = math.sqrt(2 * GAMMA / (GAMMA - 1) * R_AIR * T0_AIR * (1 - pr ** ((GAMMA - 1) / GAMMA)))
        rho = P_ATM / (R_AIR * T0_AIR * pr ** ((GAMMA - 1) / GAMMA))
        mdot = cd * a * rho * v
    return mdot, v


# --------------------------------------------------------------- structures ---
def lame_hoop_axial(p: float, ri: float, ro: float) -> tuple[float, float]:
    """Thick-wall cylinder: max hoop (at bore) and closed-end axial stress [Pa]."""
    hoop = p * (ro ** 2 + ri ** 2) / (ro ** 2 - ri ** 2)
    axial = p * ri ** 2 / (ro ** 2 - ri ** 2)
    return hoop, axial


def plate_bending_ss(p: float, a: float, t: float, nu: float = 0.3) -> float:
    """Max bending stress of a simply supported circular plate under uniform p [Pa]."""
    return 3.0 * (3.0 + nu) / 8.0 * p * (a / t) ** 2


@dataclass
class ORingGland:
    """Parker AS568-224 face-seal gland (liquid, static, internal pressure)."""
    cs_nom: float = 0.139 * IN
    cs_tol: float = 0.004 * IN
    id_ring: float = 1.859 * IN
    depth_nom: float = 0.110 * IN
    depth_tol: float = 0.002 * IN
    width_nom: float = 0.190 * IN
    width_tol: float = 0.002 * IN

    def squeeze(self, cs: float, depth: float) -> float:
        return (cs - depth) / cs

    def fill(self, cs: float, depth: float, width: float) -> float:
        return (math.pi * cs ** 2 / 4.0) / (depth * width)

    def report(self) -> dict:
        cs_lo, cs_hi = self.cs_nom - self.cs_tol, self.cs_nom + self.cs_tol
        d_lo, d_hi = self.depth_nom - self.depth_tol, self.depth_nom + self.depth_tol
        w_lo, w_hi = self.width_nom - self.width_tol, self.width_nom + self.width_tol
        return {
            "designation": "AS568-224 (70A elastomer)",
            "cross_section_in": self.cs_nom / IN,
            "ring_id_in": self.id_ring / IN,
            "gland_depth_in": self.depth_nom / IN,
            "gland_width_in": self.width_nom / IN,
            "squeeze_nominal_pct": 100 * self.squeeze(self.cs_nom, self.depth_nom),
            "squeeze_min_pct": 100 * self.squeeze(cs_lo, d_hi),
            "squeeze_max_pct": 100 * self.squeeze(cs_hi, d_lo),
            "fill_nominal_pct": 100 * self.fill(self.cs_nom, self.depth_nom, self.width_nom),
            "fill_max_pct": 100 * self.fill(cs_hi, d_lo, w_lo),
            "groove_inner_radius_mm": 0.5 * self.id_ring * 1e3,
            "groove_outer_radius_mm": (0.5 * self.id_ring + self.width_nom) * 1e3,
        }


# ------------------------------------------------------------------ sizing ---
@dataclass
class DoubletDesign:
    n_pairs: int = 2
    l_over_d: float = 4.0
    impingement_full_angle_deg: float = 60.0
    impingement_dist_over_d: float = 5.0
    d_orifice: float = 0.0
    n_orifices: int = 0
    area_total: float = 0.0
    cd_design: float = 0.0
    cd_noncav: float = 0.0
    k_design: float = 0.0
    k_onset: float = 0.0
    velocity: float = 0.0
    re_d: float = 0.0
    we_d: float = 0.0
    smd: float = 0.0
    land_length: float = 0.0
    plate_thickness: float = 10e-3
    plate_material: str = "Brass C360 (Sy=124 MPa, annealed, conservative)"


@dataclass
class PintleDesign:
    r_post: float = 4.0e-3      # pintle post outer radius
    l_over_dh: float = 4.0
    d_air_bore: float = 3.0e-3
    p_air_psig: float = 60.0
    gap: float = 0.0
    r_outer: float = 0.0
    d_hyd: float = 0.0
    area_total: float = 0.0
    cd_design: float = 0.0
    cd_noncav: float = 0.0
    k_design: float = 0.0
    k_onset: float = 0.0
    velocity: float = 0.0
    re_dh: float = 0.0
    we_dh: float = 0.0
    smd: float = 0.0
    land_length: float = 0.0
    air_mdot: float = 0.0
    air_velocity: float = 0.0
    glr: float = 0.0
    momentum_flux_ratio: float = 0.0
    plate_thickness: float = 10e-3
    plate_material: str = "Aluminum 6061-T6 (Sy=276 MPa)"


def _size_area(l_over_d_fn, mdot: float, dp: float, p_back: float) -> tuple[float, float, float, float, float]:
    """Solve total flow area so that rho*A*u = mdot with cavitation-aware Cd.

    ``l_over_d_fn(a)`` returns (L/D, D_char) for a given total area so Re and L/D follow geometry.
    Returns (A, Cd_eff, Cd_noncav, K, Re).
    """
    def resid(a):
        lod, dch = l_over_d_fn(a)
        u_ideal = math.sqrt(2 * dp / RHO_W)
        # Re from the actual jet speed: iterate once with Cd guess
        cd = 0.7
        for _ in range(30):
            re = RHO_W * cd * u_ideal * dch / MU_W
            cd_new = cd_effective(re, lod, dp, p_back)[0]
            if abs(cd_new - cd) < 1e-10:
                break
            cd = cd_new
        return cd * a * math.sqrt(2 * RHO_W * dp) - mdot

    a = brentq(resid, 1e-8, 1e-3, xtol=1e-14)
    lod, dch = l_over_d_fn(a)
    cd = 0.7
    u_ideal = math.sqrt(2 * dp / RHO_W)
    for _ in range(50):
        re = RHO_W * cd * u_ideal * dch / MU_W
        cd_new = cd_effective(re, lod, dp, p_back)[0]
        if abs(cd_new - cd) < 1e-12:
            break
        cd = cd_new
    cd_eff, cd0, k, _ = cd_effective(re, lod, dp, p_back)
    return a, cd_eff, cd0, k, re


def size_doublet(mdot: float = MDOT_TARGET, dp: float = DP_DESIGN, p_back: float = P_ATM,
                 n_pairs: int = 2, l_over_d: float = 4.0) -> DoubletDesign:
    n = 2 * n_pairs
    des = DoubletDesign(n_pairs=n_pairs, l_over_d=l_over_d, n_orifices=n)

    def fn(a):
        return l_over_d, math.sqrt(4 * a / (n * math.pi))

    a, cd, cd0, k, re = _size_area(fn, mdot, dp, p_back)
    d = math.sqrt(4 * a / (n * math.pi))
    des.d_orifice, des.area_total, des.cd_design, des.cd_noncav, des.k_design = d, a, cd, cd0, k
    des.k_onset = nurick_ki(cd0)
    des.velocity = mdot / (RHO_W * a)
    des.re_d = RHO_W * des.velocity * d / MU_W
    des.we_d = RHO_W * des.velocity ** 2 * d / SIGMA_W
    des.smd = smd_weber(d, des.velocity)
    des.land_length = l_over_d * d
    return des


def size_pintle(mdot: float = MDOT_TARGET, dp: float = DP_DESIGN, p_back: float = P_ATM,
                r_post: float = 4.0e-3, l_over_dh: float = 4.0) -> PintleDesign:
    des = PintleDesign(r_post=r_post, l_over_dh=l_over_dh)

    def gap_from_area(a):
        # pi[(r+g)^2 - r^2] = a  ->  g^2 + 2 r g - a/pi = 0
        return -r_post + math.sqrt(r_post ** 2 + a / math.pi)

    def fn(a):
        return l_over_dh, 2 * gap_from_area(a)

    a, cd, cd0, k, re = _size_area(fn, mdot, dp, p_back)
    g = gap_from_area(a)
    des.gap, des.r_outer, des.d_hyd = g, r_post + g, 2 * g
    des.area_total, des.cd_design, des.cd_noncav, des.k_design = a, cd, cd0, k
    des.k_onset = nurick_ki(cd0)
    des.velocity = mdot / (RHO_W * a)
    des.re_dh = RHO_W * des.velocity * des.d_hyd / MU_W
    des.we_dh = RHO_W * des.velocity ** 2 * des.d_hyd / SIGMA_W
    des.smd = smd_weber(des.d_hyd, des.velocity)
    des.land_length = l_over_dh * des.d_hyd
    p0 = des.p_air_psig * PSI + P_ATM
    des.air_mdot, des.air_velocity = air_choked_mdot(des.d_air_bore, p0)
    des.glr = des.air_mdot / mdot
    rho_g_exit = RHO_AIR
    des.momentum_flux_ratio = (RHO_W * des.velocity ** 2) / (rho_g_exit * des.air_velocity ** 2)
    return des


def structural_checks(ri: float = 20e-3, ro: float = 26e-3, plate_radius: float = 23.6e-3,
                      plate_t: float = 10e-3) -> dict:
    sy_al, uts_al = 276e6, 310e6
    sy_brass = 124e6
    proof = PROOF_FACTOR * MEOP
    hoop_p, ax_p = lame_hoop_axial(proof, ri, ro)
    hoop_m, _ = lame_hoop_axial(MEOP, ri, ro)
    # flat end/injector plate, simply supported on the O-ring land (conservative vs. clamped)
    sig_plate_brass = plate_bending_ss(proof, plate_radius, plate_t)
    out = {
        "material_manifold": "Aluminum 6061-T6",
        "yield_strength_MPa": sy_al / 1e6,
        "ultimate_strength_MPa": uts_al / 1e6,
        "manifold_bore_mm": 2 * ri * 1e3,
        "manifold_wall_mm": (ro - ri) * 1e3,
        "MEOP_psi": MEOP / PSI,
        "proof_pressure_psi": proof / PSI,
        "hoop_stress_proof_MPa": hoop_p / 1e6,
        "axial_stress_proof_MPa": ax_p / 1e6,
        "sf_hoop_yield_at_proof": sy_al / hoop_p,
        "sf_axial_yield_at_proof": sy_al / ax_p,
        "sf_hoop_ultimate_at_MEOP": uts_al / hoop_m,
        "plate_bending_stress_proof_MPa": sig_plate_brass / 1e6,
        "sf_plate_brass_yield_at_proof": sy_brass / sig_plate_brass,
        "sf_plate_al_yield_at_proof": sy_al / sig_plate_brass,
    }
    out["min_safety_factor"] = min(out["sf_hoop_yield_at_proof"], out["sf_axial_yield_at_proof"],
                                   out["sf_hoop_ultimate_at_MEOP"], out["sf_plate_brass_yield_at_proof"],
                                   out["sf_plate_al_yield_at_proof"])
    return out


def analytical_sweep(design, kind: str, dp_psi: np.ndarray, p_back_abs: float = P_ATM) -> dict:
    """Analytical single-phase and cavitation-limited mdot across a pressure sweep."""
    a = design.area_total
    lod = design.l_over_d if kind == "doublet" else design.l_over_dh
    dch = design.d_orifice if kind == "doublet" else design.d_hyd
    rows = {"dp_psi": [], "mdot_single_phase": [], "mdot_cavitation_limited": [], "cd_noncav": [],
            "cd_eff": [], "K": [], "K_onset": [], "re": [], "cavitating": []}
    for dpp in dp_psi:
        dp = dpp * PSI
        cd = 0.7
        for _ in range(60):
            re = RHO_W * cd * math.sqrt(2 * dp / RHO_W) * dch / MU_W
            cdn = cd_noncavitating(re, lod)
            if abs(cdn - cd) < 1e-12:
                break
            cd = cdn
        cd_eff, cd0, k, cav = cd_effective(re, lod, dp, p_back_abs)
        rows["dp_psi"].append(float(dpp))
        rows["mdot_single_phase"].append(cd0 * a * math.sqrt(2 * RHO_W * dp))
        rows["mdot_cavitation_limited"].append(cd_eff * a * math.sqrt(2 * RHO_W * dp))
        rows["cd_noncav"].append(cd0)
        rows["cd_eff"].append(cd_eff)
        rows["K"].append(k)
        rows["K_onset"].append(nurick_ki(cd0))
        rows["re"].append(re)
        rows["cavitating"].append(bool(cav))
    return {k: np.array(v) for k, v in rows.items()}


def full_design() -> dict:
    """Run the complete sizing and return a JSON-friendly dictionary."""
    dbl = size_doublet()
    pin = size_pintle()
    struct = structural_checks()
    gland = ORingGland().report()
    dp_cav_onset_psi = (P_ATM - P_VAP) / (dbl.k_onset - 1.0) / PSI
    return {
        "fluid": {"rho_water": RHO_W, "mu_water": MU_W, "sigma_water": SIGMA_W,
                  "p_vapor_Pa": P_VAP, "p_ambient_Pa": P_ATM},
        "targets": {"mdot_kg_s": MDOT_TARGET, "dp_psi": DP_DESIGN / PSI,
                    "stiffness_band": list(STIFFNESS_BAND)},
        "stiffness": {
            "design_dp_over_pc": STIFFNESS_DESIGN,
            "implied_hotfire_pc_psi": DP_DESIGN / PSI / STIFFNESS_DESIGN,
            "pc_range_psi": [DP_DESIGN / PSI / STIFFNESS_BAND[1], DP_DESIGN / PSI / STIFFNESS_BAND[0]],
        },
        "doublet": asdict(dbl),
        "pintle": asdict(pin),
        "structure": struct,
        "oring": gland,
        "cavitation": {
            "cc_sharp_edge": CC_SHARP,
            "dp_onset_ambient_discharge_psi_doublet": dp_cav_onset_psi,
            "dp_onset_ambient_discharge_psi_pintle": (P_ATM - P_VAP) / (pin.k_onset - 1.0) / PSI,
            "design_point_cavitating_doublet": bool(dbl.k_design < dbl.k_onset),
            "design_point_cavitating_pintle": bool(pin.k_design < pin.k_onset),
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(full_design(), indent=2))
