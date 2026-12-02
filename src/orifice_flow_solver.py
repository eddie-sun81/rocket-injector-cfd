"""2D axisymmetric viscous internal-flow solver for a sudden-contraction orifice.

Method
------
* Staggered (MAC) structured grid in (x, r); cylindrical metric terms retained.
* Incompressible Navier-Stokes with an effective viscosity nu_e = nu + nu_t, where
  nu_t is a Prandtl mixing-length closure  nu_t = l^2 |S|,  l = min(kappa d_wall, 0.09 b).
* Incremental pressure-correction projection (sparse LU Poisson factorised once);
  explicit convection with a central/upwind blend (theta) and explicit diffusion.
* Stair-step solid mask gives (a) a round orifice  (r < r_o) or (b) an annular pintle
  gap (r_i < r < r_o) behind a sudden contraction from the manifold.
* Wall roughness: a Colebrook-White friction model supplies the orifice-wall shear
  tau_w = (f/8) rho U_sec^2 tanh(u_wall_cell/0.25 U_sec), with f = f_CW(Re_Dh, ks/Dh) and ks = 5 Ra.  The shear is applied
  as a momentum sink in the wall-adjacent cells (log-law resolution is not attempted).
* Solved in non-dimensional form (length = orifice radius or gap, velocity = mean orifice
  velocity, p scaled by rho U^2).  Reynolds number enters via nu_lam and the wall model.

Known limitations (stated in the README): single-phase (no cavitation / hydraulic flip),
steady RANS-lite closure, outlet plane at the orifice exit with ambient static pressure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import distance_transform_edt

from .hydraulic_sizing import colebrook_white

KAPPA = 0.41
RA_TO_KS = 5.0  # equivalent sand-grain roughness ks = 5 Ra


@dataclass
class Geometry:
    kind: str                # "doublet" | "pintle"
    n: int = 14              # cells per reference length
    r_in: float = 0.0        # orifice inner radius (post radius for pintle)  [ref lengths]
    r_out: float = 1.0       # orifice outer radius
    r0: float = 0.0          # domain inner radius (0 -> axis)
    r_top: float = 6.0       # domain outer radius
    x_up: float = 4.0        # plenum length upstream of the contraction
    length: float = 8.0      # orifice land length
    d_hyd: float = 2.0       # hydraulic diameter in ref lengths

    @property
    def area_orifice(self) -> float:
        return math.pi * (self.r_out ** 2 - self.r_in ** 2)

    @staticmethod
    def doublet(n: int = 14, l_over_d: float = 4.0) -> "Geometry":
        return Geometry("doublet", n=n, r_in=0.0, r_out=1.0, r0=0.0, r_top=6.0, x_up=4.0,
                        length=2.0 * l_over_d, d_hyd=2.0)

    @staticmethod
    def pintle(r_post_over_gap: float, n: int = 10, l_over_dh: float = 4.0) -> "Geometry":
        ri = r_post_over_gap
        return Geometry("pintle", n=n, r_in=ri, r_out=ri + 1.0, r0=ri - 5.0, r_top=ri + 6.0,
                        x_up=4.0, length=2.0 * l_over_dh, d_hyd=2.0)


@dataclass
class FlowResult:
    kind: str
    cd: float
    cc: float
    p_in_total: float
    cp_min_wall: float
    pressure_recovery: float
    x_vc: float
    mass_imbalance: float
    steps: int
    converged: bool
    re_d: float
    f_wall: float
    ks_over_d: float
    theta: float
    n: int
    history: list = field(default_factory=list)
    fields: dict | None = None


class OrificeSolver:
    def __init__(self, geom: Geometry, theta: float = 0.35, cfl: float = 0.25):
        self.g = geom
        self.theta = theta
        self.cfl = cfl
        n = geom.n
        self.dx = self.dr = 1.0 / n
        self.nx = int(round((geom.x_up + geom.length) * n))
        self.nr = int(round((geom.r_top - geom.r0) * n))
        nx, nr, dx, dr = self.nx, self.nr, self.dx, self.dr
        self.xf = np.arange(nx + 1) * dx
        self.xc = (np.arange(nx) + 0.5) * dx
        self.rf = geom.r0 + np.arange(nr + 1) * dr
        self.rc = geom.r0 + (np.arange(nr) + 0.5) * dr

        X, R = np.meshgrid(self.xc, self.rc, indexing="ij")
        solid = (X > geom.x_up) & ((R < geom.r_in) | (R > geom.r_out))
        self.F = ~solid
        self.sim_time = 0.0
        F = self.F
        self.mu = np.zeros((nx + 1, nr), bool)
        self.mu[1:nx] = F[:-1] & F[1:]
        self.mu[0] = F[0]
        self.mu[nx] = F[-1]
        self.mv = np.zeros((nx, nr + 1), bool)
        self.mv[:, 1:nr] = F[:, :-1] & F[:, 1:]

        # wall-distance for the mixing length (distance to nearest solid cell centre, in ref lengths)
        padded = np.pad(F, 1, constant_values=True)  # domain boundaries are free-slip, not walls
        dist = distance_transform_edt(padded)[1:-1, 1:-1] * dx
        b = 0.5 * (geom.r_out - geom.r_in)
        if (~F).any():
            lm = KAPPA * np.maximum(dist - 0.5 * dx, 0.5 * dx)
        else:
            lm = np.full_like(dist, 1e9)
        self.lmix = np.minimum(lm, 0.09 * b)
        self.nut_max = 0.004 * b

        # inlet speed from continuity (U_o = 1)
        a_in = math.pi * (geom.r_top ** 2 - geom.r0 ** 2)
        self.u_in = geom.area_orifice / a_in

        # orifice wall-shear geometry masks (faces with a wall above / below, inside the land)
        in_land = (self.xf > geom.x_up + 1e-9)[:, None]
        above = np.zeros_like(self.mu)
        below = np.zeros_like(self.mu)
        above[:, :-1] = ~self.mu[:, 1:]
        above[:, -1] = False   # domain boundary is free-slip
        below[:, 1:] = ~self.mu[:, :-1]
        below[:, 0] = False
        self.wall_above = self.mu & above & in_land
        self.wall_below = self.mu & below & in_land
        self.rc_dr = (self.rc * dr)[None, :]

        self._build_poisson()
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        nx, nr = self.nx, self.nr
        self.u = np.zeros((nx + 1, nr))
        self.v = np.zeros((nx, nr + 1))
        self.p = np.zeros((nx, nr))
        self.nut = np.zeros((nx, nr))
        # continuity-consistent initial axial velocity
        area_open = (self.F * (self.rc * self.dr)[None, :]).sum(axis=1) * 2 * math.pi  # per column
        q = self.g.area_orifice
        for i in range(nx + 1):
            ic = min(max(i, 0), nx - 1)
            col = self.mu[i]
            if col.any():
                self.u[i, col] = q / area_open[ic]
        self.u[0] = self.u_in * self.F[0]

    def _build_poisson(self):
        nx, nr, dx, dr = self.nx, self.nr, self.dx, self.dr
        F = self.F
        idx = -np.ones((nx, nr), int)
        idx[F] = np.arange(F.sum())
        rows, cols, vals = [], [], []
        diag = np.zeros(F.sum())

        # x couplings: right neighbour (i+1)
        a = idx[:-1, :]; b = idx[1:, :]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok]); cols.append(b[ok]); vals.append(np.full(ok.sum(), 1.0 / dx ** 2))
        np.add.at(diag, a[ok], -1.0 / dx ** 2)
        # left neighbour (i-1)
        a = idx[1:, :]; b = idx[:-1, :]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok]); cols.append(b[ok]); vals.append(np.full(ok.sum(), 1.0 / dx ** 2))
        np.add.at(diag, a[ok], -1.0 / dx ** 2)
        # outlet Dirichlet (p = 0 at the exit face, half-cell distance)
        out = idx[-1, :]
        out = out[out >= 0]
        np.add.at(diag, out, -2.0 / dx ** 2)
        # radial couplings
        rc = self.rc[None, :]
        up_coef = (self.rf[1:][None, :] / (rc * dr ** 2)) * np.ones((nx, 1))
        dn_coef = (self.rf[:-1][None, :] / (rc * dr ** 2)) * np.ones((nx, 1))
        a = idx[:, :-1]; b = idx[:, 1:]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok]); cols.append(b[ok]); vals.append(up_coef[:, :-1][ok])
        np.add.at(diag, a[ok], -up_coef[:, :-1][ok])
        a = idx[:, 1:]; b = idx[:, :-1]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok]); cols.append(b[ok]); vals.append(dn_coef[:, 1:][ok])
        np.add.at(diag, a[ok], -dn_coef[:, 1:][ok])
        n = F.sum()
        rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
        L = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.idx = idx
        self.lu = spla.splu(L)

    # ------------------------------------------------------------- turbulence
    def _update_nut(self, nu_lam: float):
        dx, dr = self.dx, self.dr
        uc = 0.5 * (self.u[:-1] + self.u[1:])
        vc = 0.5 * (self.v[:, :-1] + self.v[:, 1:])
        dudx = (self.u[1:] - self.u[:-1]) / dx
        dvdr = (self.v[:, 1:] - self.v[:, :-1]) / dr
        dudr = np.gradient(uc, dr, axis=1)
        dvdx = np.gradient(vc, dx, axis=0)
        s2 = 2 * (dudx ** 2 + dvdr ** 2 + (vc / self.rc[None, :]) ** 2) + (dudr + dvdx) ** 2
        nut = np.minimum(self.lmix ** 2 * np.sqrt(s2), self.nut_max) * self.F
        self.nut = 0.5 * self.nut + 0.5 * nut
        self.nue = self.nut + nu_lam

    # ------------------------------------------------------------------- step
    def step(self, dt: float, f_wall: float):
        u, v, p = self.u, self.v, self.p
        nx, nr, dx, dr, th = self.nx, self.nr, self.dx, self.dr, self.theta
        rf, rc = self.rf, self.rc
        nue = self.nue

        # ---------- u momentum ----------
        uc = 0.5 * (u[:-1] + u[1:])
        ua = (1 - th) * uc + th * np.where(uc > 0, u[:-1], u[1:])
        Fx = uc * ua
        conv = np.zeros_like(u)
        conv[1:nx] = (Fx[1:] - Fx[:-1]) / dx
        vpad = np.concatenate([v[:1], v, v[-1:]], axis=0)
        vb = 0.5 * (vpad[:-1] + vpad[1:])                      # (nx+1, nr+1)
        uL, uR = u[:, :-1], u[:, 1:]
        ur = (1 - th) * 0.5 * (uL + uR) + th * np.where(vb[:, 1:-1] > 0, uL, uR)
        Fr = np.zeros((nx + 1, nr + 1))
        Fr[:, 1:-1] = rf[1:-1][None, :] * vb[:, 1:-1] * ur
        conv += (Fr[:, 1:] - Fr[:, :-1]) / self.rc_dr

        fluxc = nue * (u[1:] - u[:-1]) / dx
        diff = np.zeros_like(u)
        diff[1:nx] = (fluxc[1:] - fluxc[:-1]) / dx
        nuf = np.empty((nx + 1, nr))
        nuf[1:nx] = 0.5 * (nue[:-1] + nue[1:])
        nuf[0], nuf[nx] = nue[0], nue[-1]
        nur = 0.5 * (nuf[:, :-1] + nuf[:, 1:])
        Frd = np.zeros((nx + 1, nr + 1))
        both = self.mu[:, :-1] & self.mu[:, 1:]
        Frd[:, 1:-1] = np.where(both, rf[1:-1][None, :] * nur * (u[:, 1:] - u[:, :-1]) / dr, 0.0)
        diff += (Frd[:, 1:] - Frd[:, :-1]) / self.rc_dr

        tau = (f_wall / 8.0) * np.tanh(u / 0.25)   # U_sec = 1 (constant-area land); sign follows local flow
        wall = -tau * (self.wall_above * (rf[1:][None, :]) + self.wall_below * (rf[:-1][None, :])) / self.rc_dr

        dpdx = np.zeros_like(u)
        dpdx[1:nx] = (p[1:] - p[:-1]) / dx
        ustar = u + dt * (-dpdx - conv + diff + wall) * self.mu
        ustar[0] = self.u_in * self.F[0]
        ustar[nx] = ustar[nx - 1] * self.mu[nx]

        # ---------- v momentum ----------
        ub = np.empty((nx + 1, nr + 1))
        ub[:, 1:-1] = 0.5 * (u[:, :-1] + u[:, 1:])
        ub[:, 0], ub[:, -1] = u[:, 0], u[:, -1]
        vleft, vright = v[:-1], v[1:]
        va = (1 - th) * 0.5 * (vleft + vright) + th * np.where(ub[1:-1] > 0, vleft, vright)
        Fvx = np.empty((nx + 1, nr + 1))
        Fvx[1:-1] = ub[1:-1] * va
        Fvx[0] = ub[0] * v[0]
        Fvx[-1] = ub[-1] * v[-1]
        convv = (Fvx[1:] - Fvx[:-1]) / dx
        vc = 0.5 * (v[:, :-1] + v[:, 1:])
        vr = (1 - th) * vc + th * np.where(vc > 0, v[:, :-1], v[:, 1:])
        Fvr = rc[None, :] * vc * vr
        rfi = np.where(rf > 0, rf, 1.0)[None, 1:-1]
        convv[:, 1:-1] += (Fvr[:, 1:] - Fvr[:, :-1]) / (rfi * dr)

        nuv = np.empty((nx, nr + 1))
        nuv[:, 1:-1] = 0.5 * (nue[:, :-1] + nue[:, 1:])
        nuv[:, 0], nuv[:, -1] = nue[:, 0], nue[:, -1]
        okx = self.mv[1:] & self.mv[:-1]
        fx = np.where(okx, 0.5 * (nuv[1:] + nuv[:-1]) * (v[1:] - v[:-1]) / dx, 0.0)
        fxp = np.vstack([np.zeros((1, nr + 1)), fx, np.zeros((1, nr + 1))])
        diffv = (fxp[1:] - fxp[:-1]) / dx
        frv = rc[None, :] * nue * (v[:, 1:] - v[:, :-1]) / dr
        diffv[:, 1:-1] += (frv[:, 1:] - frv[:, :-1]) / (rfi * dr)
        diffv[:, 1:-1] -= nuv[:, 1:-1] * v[:, 1:-1] / rfi ** 2
        dpdr = np.zeros_like(v)
        dpdr[:, 1:nr] = (p[:, 1:] - p[:, :-1]) / dr
        vstar = v + dt * (-dpdr - convv + diffv) * self.mv

        # ---------- projection ----------
        div = (ustar[1:] - ustar[:-1]) / dx + (rf[1:][None, :] * vstar[:, 1:] - rf[:-1][None, :] * vstar[:, :-1]) / self.rc_dr
        rhs = div[self.F] / dt
        phi = np.zeros((nx, nr))
        phi[self.F] = self.lu.solve(rhs)
        ustar[1:nx] -= dt * (phi[1:] - phi[:-1]) / dx * self.mu[1:nx]
        ustar[nx] += dt * phi[-1] / (0.5 * dx) * self.mu[nx]
        vstar[:, 1:nr] -= dt * (phi[:, 1:] - phi[:, :-1]) / dr * self.mv[:, 1:nr]
        self.u, self.v = ustar, vstar
        self.p = p + phi

    # ---------------------------------------------------------------- outputs
    def inlet_total_pressure(self) -> float:
        w = self.rc * self.dr
        pt = self.p[0] + 0.5 * self.u_in ** 2
        return float((pt * w * self.F[0]).sum() / (w * self.F[0]).sum())

    def mass_fluxes(self) -> np.ndarray:
        w = (self.rc * self.dr)[None, :] * 2 * math.pi
        return (self.u * w).sum(axis=1)

    def stream_function(self) -> np.ndarray:
        psi = np.zeros((self.nx + 1, self.nr + 1))
        psi[:, 1:] = np.cumsum(self.u * (self.rc * self.dr)[None, :], axis=1)
        return psi

    def metrics(self) -> dict:
        g = self.g
        pin = self.inlet_total_pressure()
        cd = 1.0 / math.sqrt(2.0 * pin)
        # vena contracta: minimum forward-flow area inside the land
        i0 = int(round(g.x_up / self.dx)) + 1
        w = (self.rc * self.dr * 2 * math.pi)[None, :]
        a_jet = ((self.u[i0:] > 0) & self.mu[i0:]) * w
        a_jet = a_jet.sum(axis=1)
        k = int(np.argmin(a_jet))
        cc = float(a_jet[k] / g.area_orifice)
        x_vc = float(self.xf[i0 + k] - g.x_up)
        # wall-adjacent static pressure inside the land
        jwall = int(np.ceil((g.r_out - g.r0) / self.dr)) - 1
        pw = self.p[i0 - 1:, jwall]
        cp_min = float(pw.min() / 0.5)
        p_exit = float(self.p[-1, jwall])
        recov = float((p_exit - pw.min()) / (pin - pw.min()))
        fl = self.mass_fluxes()
        q = g.area_orifice
        imb = float(np.max(np.abs(fl - q) / q))
        return {"cd": cd, "cc": cc, "p_in_total": pin, "cp_min_wall": cp_min,
                "pressure_recovery": recov, "x_vc": x_vc, "mass_imbalance": imb}

    # ------------------------------------------------------------------ driver
    def solve(self, re_d: float, ks_over_d: float = 0.0, max_time: float = 90.0, tol: float = 5e-4,
              keep_fields: bool = False, warm: bool = True, t_min_cold: float = 36.0, t_min_warm: float = 10.0,
              window: float = 5.0) -> FlowResult:
        """March to steady state in convective time units (ref length / U_o).

        A cold start sits on a metastable attached-flow plateau before the separation bubble
        forms, so convergence is only accepted after ``t_min`` units AND when Cd has changed by
        less than ``tol`` (relative) over the trailing ``window`` time units.
        """
        g = self.g
        nu_lam = 2.0 / re_d  # nu / (U ref_length) with Re_D = U D / nu, D = 2 ref_length
        f_wall = colebrook_white(re_d, max(ks_over_d, 1e-9)) if ks_over_d >= 0 else 0.0
        if not warm:
            self.reset()
            self.sim_time = 0.0
        cold = getattr(self, "sim_time", 0.0) == 0.0
        t_min = t_min_cold if cold else t_min_warm
        self._update_nut(nu_lam)
        hist, steps, conv_ok, t = [], 0, False, 0.0
        trail = []
        dt = 0.004
        while t < max_time:
            if steps % 50 == 0:
                umax = max(np.abs(self.u).max(), np.abs(self.v).max(), 1.0)
                nmax = float(self.nue.max())
                dt = min(self.cfl * self.dx / umax, 0.2 * self.dx ** 2 / nmax)
            self.step(dt, f_wall)
            steps += 1
            t += dt
            if steps % 20 == 0:
                self._update_nut(nu_lam)
            if steps % 100 == 0:
                cd = self.metrics()["cd"]
                if not np.isfinite(cd):
                    raise FloatingPointError("solver diverged")
                hist.append((steps, cd))
                trail.append((t, cd))
                old = [c for (tt, c) in trail if tt <= t - window]
                if t >= t_min and old and abs(cd - old[-1]) / cd < tol:
                    conv_ok = True
                    break
        self.sim_time = getattr(self, "sim_time", 0.0) + t
        m = self.metrics()
        res = FlowResult(kind=g.kind, steps=steps, converged=conv_ok, re_d=re_d, f_wall=f_wall,
                         ks_over_d=ks_over_d, theta=self.theta, n=g.n, history=hist, **m)
        if keep_fields:
            uc = 0.5 * (self.u[:-1] + self.u[1:])
            vc = 0.5 * (self.v[:, :-1] + self.v[:, 1:])
            res.fields = {"xc": self.xc, "rc": self.rc, "xf": self.xf, "rf": self.rf,
                          "u": uc, "v": vc, "p": self.p.copy(), "psi": self.stream_function(),
                          "fluid": self.F.copy(), "x_up": g.x_up, "r_in": g.r_in, "r_out": g.r_out,
                          "length": g.length, "r0": g.r0, "r_top": g.r_top}
        return res


def ks_over_d_from_ra(ra_um: float, d_hyd_m: float) -> float:
    return RA_TO_KS * ra_um * 1e-6 / d_hyd_m
