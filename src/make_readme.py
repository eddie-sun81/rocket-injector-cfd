"""Render README.md strictly from results/summary_metrics.json and results/*.csv."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    S = json.loads((ROOT / "results/summary_metrics.json").read_text())
    pr = pd.read_csv(ROOT / "results/pressure_sweep.csv")
    D, d, p, st, og = S["design"], S["design"]["doublet"], S["design"]["pintle"], S["design"]["structure"], S["design"]["oring"]
    sv, hl, cav = S["solver"], S["headline"], S["design"]["cavitation"]
    pe = sv["per_element"]
    gs = sv["grid_study"]
    band = sv["dmls_ra_band_analytical_penalty"]

    def row(el, fin):
        r = pe[el][fin]
        return (f"| {el.capitalize()} | {fin} (Ra {r['ra_um']:g} µm) | {r['cd_60psi']:.4f} | {r['cd_analytic_rough_60psi']:.4f} | "
                f"{r['cd_solver_vs_analytic_pct']:+.1f} | {r['cd_penalty_vs_reamed_60psi_pct']:.2f} | {r['cp_min_wall_60psi']:.2f} | "
                f"{r['pressure_recovery_60psi']:.2f} | {r['mdot_60psi_single_phase_kg_s']:.4f} |")

    sweep = pr[(pr.finish == "machined")].pivot(index="dp_psi", columns="element", values=["mdot_solver", "mdot_cavitation_limited_analytic", "K_analytic"])
    sw_rows = "\n".join(
        f"| {dp:g} | {sweep.loc[dp, ('K_analytic', 'doublet')]:.3f} | {sweep.loc[dp, ('mdot_cavitation_limited_analytic', 'doublet')]:.4f} | "
        f"{sweep.loc[dp, ('mdot_solver', 'doublet')]:.4f} | {sweep.loc[dp, ('mdot_solver', 'pintle')]:.4f} |" for dp in sweep.index)

    txt = f"""# Cold-Flow Liquid Rocket Injector: Hydraulic Sizing & Internal-Orifice CFD Pipeline

First-principles sizing and a from-scratch **2D axisymmetric viscous orifice-flow solver** (Python/SciPy) comparing a
**like-on-like impinging doublet** with a **coaxial pintle** on water/air simulants over 30–100 psi feed pressure drop, plus
ready-to-run **OpenFOAM (`simpleFoam`, k-ω SST)** and **ANSYS Fluent** exports for cluster/lab runs.

> Every number below is rendered from `results/` by `src/make_readme.py`. Pipeline runtime: {S['environment']['runtime_s']} s on {S['environment']['platform'].split('-')[0]} ({S['environment']['python']}, NumPy {S['environment']['numpy']}).

## Headline results

| Quantity | Doublet | Pintle |
|---|---|---|
| Geometry | {d['n_orifices']} × Ø{d['d_orifice']*1e3:.3f} mm, L/D = {d['l_over_d']:.0f}, brass | gap {p['gap']*1e3:.3f} mm on r<sub>post</sub> = {p['r_post']*1e3:.1f} mm, L/D<sub>h</sub> = {p['l_over_dh']:.0f}, Al 6061-T6 |
| Design flow @ {D['targets']['dp_psi']:.0f} psi (cavitation-aware) | {hl['analytic_mdot_60psi_cavitation_limited_kg_s']['doublet']:.3f} kg/s | {hl['analytic_mdot_60psi_cavitation_limited_kg_s']['pintle']:.3f} kg/s |
| Velocity / Re / We | {d['velocity']:.1f} m/s / {d['re_d']:.0f} / {d['we_d']:.0f} | {p['velocity']:.1f} m/s / {p['re_dh']:.0f} / {p['we_dh']:.0f} |
| Analytical C<sub>d</sub> (smooth) → C<sub>d</sub> used at design (Nurick-limited) | {d['cd_noncav']:.3f} → {d['cd_design']:.3f} | {p['cd_noncav']:.3f} → {p['cd_design']:.3f} |
| Cavitation number K @ 60 psi vs onset K<sub>i</sub> | {d['k_design']:.2f} vs {d['k_onset']:.2f} | {p['k_design']:.2f} vs {p['k_onset']:.2f} |
| SMD estimate (Weber scaling, ±50 %) | {d['smd']*1e6:.0f} µm | {p['smd']*1e6:.0f} µm |
| 2D solver C<sub>d</sub> @ 60 psi (machined) | {hl['solver_cd_60psi_machined']['doublet']:.3f} | {hl['solver_cd_60psi_machined']['pintle']:.3f} |
| Solver mass flow @ 60 psi, single-phase | {hl['solver_mdot_60psi_single_phase_kg_s']['doublet']:.3f} kg/s | {hl['solver_mdot_60psi_single_phase_kg_s']['pintle']:.3f} kg/s |

Stiffness: ΔP/P<sub>c</sub> = {D['stiffness']['design_dp_over_pc']*100:.1f} % (band {D['targets']['stiffness_band'][0]*100:.0f}–{D['targets']['stiffness_band'][1]*100:.0f} %) ⇒ this ΔP simulates a hot-fire chamber at
**{D['stiffness']['implied_hotfire_pc_psi']:.0f} psi** (range {D['stiffness']['pc_range_psi'][0]:.0f}–{D['stiffness']['pc_range_psi'][1]:.0f} psi). Pintle air side: {p['d_air_bore']*1e3:.1f} mm bore at {p['p_air_psig']:.0f} psig → {p['air_mdot']*1e3:.2f} g/s choked ({p['air_velocity']:.0f} m/s), GLR {p['glr']:.3f}, momentum-flux ratio {p['momentum_flux_ratio']:.2f}.

### Structure and sealing (6061-T6 manifold, proof = 1.5 × MEOP)

| Check | Value |
|---|---|
| MEOP / proof | {st['MEOP_psi']:.0f} / {st['proof_pressure_psi']:.0f} psi |
| Hoop / axial stress at proof | {st['hoop_stress_proof_MPa']:.2f} / {st['axial_stress_proof_MPa']:.2f} MPa → SF {st['sf_hoop_yield_at_proof']:.1f} / {st['sf_axial_yield_at_proof']:.1f} (yield) |
| Brass plate bending at proof | {st['plate_bending_stress_proof_MPa']:.2f} MPa → SF {st['sf_plate_brass_yield_at_proof']:.1f} |
| **Minimum safety factor** | **{st['min_safety_factor']:.1f}** (requirement > 4.0) |
| {og['designation']} squeeze | {og['squeeze_nominal_pct']:.1f} % nominal ({og['squeeze_min_pct']:.1f}–{og['squeeze_max_pct']:.1f} % tolerance stack; target 15–25 %) |
| Gland fill | {og['fill_nominal_pct']:.1f} % nominal, {og['fill_max_pct']:.1f} % worst case (< 85 %) |

### Surface roughness (2D solver, 60 psi; penalty relative to reamed)

| Element | Finish | C<sub>d</sub> solver | C<sub>d</sub> analytical | Δ % | C<sub>d</sub> penalty % | C<sub>p,min,wall</sub> | Pressure recovery | ṁ (kg/s) |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(row(e, f) for e in ('doublet', 'pintle') for f in ('reamed', 'machined', 'dmls'))}

As-printed DMLS (Ra 12–18 µm) costs {band['doublet']['ra_12.0um_penalty_pct']:.1f}–{band['doublet']['ra_18.0um_penalty_pct']:.1f} % of C<sub>d</sub> on the doublet and
{band['pintle']['ra_12.0um_penalty_pct']:.1f}–{band['pintle']['ra_18.0um_penalty_pct']:.1f} % on the pintle (analytical band); the pintle suffers more because its 0.48 mm gap makes
k<sub>s</sub>/D<sub>h</sub> ≈ {pe['pintle']['dmls']['ks_over_d']:.3f}. Across 30–100 psi the doublet penalty stays within
{pe['doublet']['dmls']['cd_penalty_vs_reamed_min_pct']:.2f}–{pe['doublet']['dmls']['cd_penalty_vs_reamed_max_pct']:.2f} %.

### Pressure sweep (machined finish)

| ΔP (psi) | K (ambient discharge) | ṁ doublet, analytical cavitation-limited | ṁ doublet, 2D solver | ṁ pintle, 2D solver |
|---|---|---|---|---|
{sw_rows}

(full data: `results/pressure_sweep.csv`, `results/reynolds_sweep_doublet.csv`)

### Verification

- Solver cases: {sv['n_cases']}, all converged = **{sv['all_cases_converged']}**; max mass-conservation error across the contraction = **{sv['max_mass_imbalance']:.1e}**.
- Grid study (C<sub>d</sub>, reamed, design Re): doublet {', '.join(f"{l['cd']:.4f}" for l in gs['doublet']['levels'])} at {'/'.join(str(l['cells_per_ref']) for l in gs['doublet']['levels'])} cells per r<sub>o</sub> (finest-two change {gs['doublet']['cd_change_finest_two_pct']:.2f} %); pintle {', '.join(f"{l['cd']:.4f}" for l in gs['pintle']['levels'])} at {'/'.join(str(l['cells_per_ref']) for l in gs['pintle']['levels'])} cells per gap ({gs['pintle']['cd_change_finest_two_pct']:.2f} %).
- Independent cross-checks: solver C<sub>d</sub> vs the Lichtarowicz + Colebrook analytical model differs by {pe['doublet']['machined']['cd_solver_vs_analytic_pct']:+.1f} % (doublet) and {pe['pintle']['machined']['cd_solver_vs_analytic_pct']:+.1f} % (pintle). The solver's cavitation-inception ΔP from its own minimum wall pressure is {pe['doublet']['machined']['dp_onset_solver_psi']:.1f} psi vs {cav['dp_onset_ambient_discharge_psi_doublet']:.1f} psi from the Nurick criterion (doublet).
- `pytest`: unit tests for mass conservation, ṁ ∝ √ΔP, K monotonicity, O-ring bounds, safety factor > 4, blockMesh topology (positive hex volumes, wedge volume), export completeness.

## Figures

![Hydraulic curves and cavitation](figures/01_hydraulic_curves_cavitation.png)
![Orifice flowfield contours](figures/02_orifice_flowfield_contours.png)
![Roughness C_d penalty](figures/03_surface_roughness_cd_penalty.png)
![Injector architecture and sealing](figures/04_injector_architecture_sealing.png)

## Important engineering finding

Discharging sharp-edged water orifices to ambient puts this design **inside the Nurick cavitation regime** for ΔP above about
{cav['dp_onset_ambient_discharge_psi_doublet']:.0f} psi (K<sub>i</sub> = {d['k_onset']:.2f}), including the 60 psi design point (K = {d['k_design']:.2f}). The sizing therefore uses the cavitation-limited
C<sub>d</sub> = C<sub>c</sub>√K = {d['cd_design']:.3f} so the plate *delivers* 0.25 kg/s; a single-phase C<sub>d</sub> would over-predict flow by
{(hl['solver_mdot_60psi_single_phase_kg_s']['doublet']/hl['design_mdot_kg_s']-1)*100:.0f} %. Mitigations: radiused/chamfered inlets, back-pressure on the rig, or accept the choked-flow
regime knowingly (the stand then behaves more like a hot-fire injector with a vapour-collapsed vena contracta).

## Governing equations

- Orifice flow: ṁ = C<sub>d</sub> A √(2 ρ ΔP); stiffness ΔP/P<sub>c</sub>.
- Short-orifice C<sub>d</sub> (Lichtarowicz form): 1/C<sub>d</sub> = 1/C<sub>d,∞</sub> + 20(1 + 2.25 L/D)/Re, C<sub>d,∞</sub> = 0.827 − 0.0085 L/D.
- Roughness loss: 1/C<sub>d</sub>² = 1/C<sub>d,smooth</sub>² + (f<sub>rough</sub> − f<sub>smooth</sub>) L/D, with Colebrook–White 1/√f = −2 log<sub>10</sub>(k<sub>s</sub>/3.7D + 2.51/(Re√f)), k<sub>s</sub> = 5 Ra.
- Cavitation: K = (p<sub>up</sub> − p<sub>v</sub>)/(p<sub>up</sub> − p<sub>down</sub>); Nurick onset K<sub>i</sub> = (C<sub>d</sub>/C<sub>c</sub>)², C<sub>c</sub> = 0.611; choked branch C<sub>d</sub> = C<sub>c</sub>√K.
- Droplets: SMD = 3 D We<sup>−1/3</sup> (Weber scaling estimate; validate with PDPA/patternator).
- Structure: Lamé σ<sub>θ</sub> = P(r<sub>o</sub>² + r<sub>i</sub>²)/(r<sub>o</sub>² − r<sub>i</sub>²); σ<sub>z</sub> = P r<sub>i</sub>²/(r<sub>o</sub>² − r<sub>i</sub>²); simply-supported plate σ = 3(3+ν)/8 · P (a/t)². O-ring squeeze = (CS − depth)/CS; fill = (πCS²/4)/(depth × width).
- Solver (axisymmetric, ρ = 1): ∂**u**/∂t + ∇·(**uu**) = −∇p + ∇·(ν<sub>e</sub>∇**u**) + wall shear, ∇·**u** = 0, ν<sub>e</sub> = ν + ℓ²|S|, ℓ = min(κ d<sub>w</sub>, 0.09 b); wall shear τ<sub>w</sub> = (f<sub>CW</sub>/8) ρU² tanh(u/0.25U). C<sub>d</sub> = 1/√(2 Δp<sub>0</sub>*), Δp<sub>0</sub>* = (p<sub>t,in</sub> − p<sub>out</sub>)/ρU<sub>o</sub>².

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib pandas pytest
.venv/bin/python -m src.run_pipeline      # sizing + solver sweeps -> results/ + cfd_export/   (~{S['environment']['runtime_s']:.0f} s)
.venv/bin/python -m src.plots             # figures/*.png at 300 DPI
.venv/bin/python -m src.make_readme       # regenerate this README from results/
.venv/bin/python -m pytest -q
```

Single solver case from Python:

```python
from src.orifice_flow_solver import Geometry, OrificeSolver, ks_over_d_from_ra
s = OrificeSolver(Geometry.doublet(n=28), theta=0.2)
r = s.solve(re_d=45000, ks_over_d=ks_over_d_from_ra(1.6, 2.018e-3))
print(r.cd, r.cc, r.cp_min_wall)
```

### OpenFOAM (Foundation v9+/ESI v2xxx; axisymmetric 5° wedge, `simpleFoam`, k-ω SST, `nutkRoughWallFunction`)

```bash
cd cfd_export/openfoam_doublet     # or openfoam_pintle
./Allrun                           # blockMesh -> checkMesh -> simpleFoam
# C_d = (mdot/rho)/(A_o sqrt(2 (p_in,total - p_out))); controlDict function objects log inlet/outlet p and flux
```
Both `transportProperties` and `physicalProperties` (and both `turbulenceProperties` / `momentumTransport`) are written so either fork picks up its own file. Change wall roughness by editing `Ks` in `0/nut` (k<sub>s</sub> = 5 Ra).

### ANSYS Fluent

```bash
foamMeshToFluent   # in an OpenFOAM case, or mesh the same 2D profile in Fluent Meshing -> injector_doublet.msh
fluent 2ddp -g -i cfd_export/fluent/injector_doublet.jou
```

> **Not executed here:** OpenFOAM and Fluent are not available on this macOS-ARM64 workstation. The exports are generated from the sizing geometry and the blockMesh topology is validated in `pytest` (positive hex volumes, correct wedge volume, patch completeness), but the dictionaries and journal have **not** been run in the solvers; check console echo on first run.

## Limitations (stated plainly)

- The 2D solver is single-phase, steady, with an algebraic mixing-length closure and an equivalent-sand-grain wall-shear model; it does not predict cavitation, hydraulic flip, or the transient jet breakup. The pintle is modelled as a sudden contraction into an annulus, not the full plenum/post geometry.
- C<sub>c</sub> from the solver (forward-flow area, {pe['doublet']['machined']['cc_60psi']:.2f}) is a resolved-bubble metric and is not comparable to Nurick's 0.611; the grid study shows C<sub>d</sub> converging but C<sub>c</sub> remains grid-sensitive.
- SMD correlations are order-of-magnitude. Pintle air assist is sized but not included in the droplet estimate.
- Material properties and the O-ring gland are textbook/catalogue-style values; confirm against current Parker handbook tables and mill certs before hardware release.

## Repository layout

```
src/hydraulic_sizing.py   orifice_flow_solver.py   cfd_export.py   run_pipeline.py   plots.py   make_readme.py
tests/test_propulsion.py  results/ (JSON, CSV, flowfield npz)  figures/  cfd_export/
```
"""
    (ROOT / "README.md").write_text(txt)
    print("README.md written")


if __name__ == "__main__":
    main()
