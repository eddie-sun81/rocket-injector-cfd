# Cold-Flow Liquid Rocket Injector: Hydraulic Sizing & Internal-Orifice CFD Pipeline

First-principles sizing and a from-scratch **2D axisymmetric viscous orifice-flow solver** (Python/SciPy) comparing a
**like-on-like impinging doublet** with a **coaxial pintle** on water/air simulants over 30–100 psi feed pressure drop, plus
ready-to-run **OpenFOAM (`simpleFoam`, k-ω SST)** and **ANSYS Fluent** exports for cluster/lab runs.

> Every number below is rendered from `results/` by `src/make_readme.py`. Pipeline runtime: 238.4 s on macOS (3.11.3, NumPy 2.4.6).

## Headline results

| Quantity | Doublet | Pintle |
|---|---|---|
| Geometry | 4 × Ø2.018 mm, L/D = 4, brass | gap 0.480 mm on r<sub>post</sub> = 4.0 mm, L/D<sub>h</sub> = 4, Al 6061-T6 |
| Design flow @ 60 psi (cavitation-aware) | 0.250 kg/s | 0.250 kg/s |
| Velocity / Re / We | 19.6 m/s / 39361 / 10609 | 19.6 m/s / 18731 / 5048 |
| Analytical C<sub>d</sub> (smooth) → C<sub>d</sub> used at design (Nurick-limited) | 0.790 → 0.680 | 0.786 → 0.680 |
| Cavitation number K @ 60 psi vs onset K<sub>i</sub> | 1.24 vs 1.67 | 1.24 vs 1.66 |
| SMD estimate (Weber scaling, ±50 %) | 275 µm | 168 µm |
| 2D solver C<sub>d</sub> @ 60 psi (machined) | 0.777 | 0.799 |
| Solver mass flow @ 60 psi, single-phase | 0.286 kg/s | 0.294 kg/s |

Stiffness: ΔP/P<sub>c</sub> = 17.5 % (band 15–20 %) ⇒ this ΔP simulates a hot-fire chamber at
**343 psi** (range 300–400 psi). Pintle air side: 3.0 mm bore at 60 psig → 6.87 g/s choked (313 m/s), GLR 0.027, momentum-flux ratio 3.24.

### Structure and sealing (6061-T6 manifold, proof = 1.5 × MEOP)

| Check | Value |
|---|---|
| MEOP / proof | 100 / 150 psi |
| Hoop / axial stress at proof | 4.03 / 1.50 MPa → SF 68.5 / 184.1 (yield) |
| Brass plate bending at proof | 7.13 MPa → SF 17.4 |
| **Minimum safety factor** | **17.4** (requirement > 4.0) |
| AS568-224 (70A elastomer) squeeze | 20.9 % nominal (17.0–24.5 % tolerance stack; target 15–25 %) |
| Gland fill | 72.6 % nominal, 79.1 % worst case (< 85 %) |

### Surface roughness (2D solver, 60 psi; penalty relative to reamed)

| Element | Finish | C<sub>d</sub> solver | C<sub>d</sub> analytical | Δ % | C<sub>d</sub> penalty % | C<sub>p,min,wall</sub> | Pressure recovery | ṁ (kg/s) |
|---|---|---|---|---|---|---|---|---|
| Doublet | reamed (Ra 0.8 µm) | 0.7813 | 0.7850 | -0.5 | 0.00 | -1.11 | 0.41 | 0.2872 |
| Doublet | machined (Ra 1.6 µm) | 0.7775 | 0.7813 | -0.5 | 0.49 | -1.10 | 0.40 | 0.2858 |
| Doublet | dmls (Ra 15 µm) | 0.7496 | 0.7519 | -0.3 | 4.06 | -1.02 | 0.36 | 0.2755 |
| Pintle | reamed (Ra 0.8 µm) | 0.8052 | 0.7800 | +3.2 | 0.00 | -0.86 | 0.36 | 0.2960 |
| Pintle | machined (Ra 1.6 µm) | 0.7987 | 0.7747 | +3.1 | 0.82 | -0.85 | 0.35 | 0.2935 |
| Pintle | dmls (Ra 15 µm) | 0.7475 | 0.7309 | +2.3 | 7.17 | -0.73 | 0.29 | 0.2747 |

As-printed DMLS (Ra 12–18 µm) costs 3.6–4.8 % of C<sub>d</sub> on the doublet and
5.3–7.2 % on the pintle (analytical band); the pintle suffers more because its 0.48 mm gap makes
k<sub>s</sub>/D<sub>h</sub> ≈ 0.078. Across 30–100 psi the doublet penalty stays within
3.96–4.09 %.

### Pressure sweep (machined finish)

| ΔP (psi) | K (ambient discharge) | ṁ doublet, analytical cavitation-limited | ṁ doublet, 2D solver | ṁ pintle, 2D solver |
|---|---|---|---|---|
| 30 | 1.479 | 0.1931 | 0.2018 | 0.2073 |
| 45 | 1.319 | 0.2234 | 0.2474 | 0.2541 |
| 60 | 1.239 | 0.2500 | 0.2858 | 0.2935 |
| 80 | 1.179 | 0.2816 | 0.3300 | 0.3391 |
| 100 | 1.144 | 0.3100 | 0.3690 | 0.3792 |

(full data: `results/pressure_sweep.csv`, `results/reynolds_sweep_doublet.csv`)

### Verification

- Solver cases: 42, all converged = **True**; max mass-conservation error across the contraction = **4.2e-16**.
- Grid study (C<sub>d</sub>, reamed, design Re): doublet 0.7847, 0.7807, 0.7794 at 20/28/40 cells per r<sub>o</sub> (finest-two change 0.16 %); pintle 0.8079, 0.8046, 0.8025 at 16/24/32 cells per gap (0.26 %).
- Independent cross-checks: solver C<sub>d</sub> vs the Lichtarowicz + Colebrook analytical model differs by -0.5 % (doublet) and +3.1 % (pintle). The solver's cavitation-inception ΔP from its own minimum wall pressure is 21.6 psi vs 21.4 psi from the Nurick criterion (doublet).
- `pytest`: unit tests for mass conservation, ṁ ∝ √ΔP, K monotonicity, O-ring bounds, safety factor > 4, blockMesh topology (positive hex volumes, wedge volume), export completeness.

## Figures

![Hydraulic curves and cavitation](figures/01_hydraulic_curves_cavitation.png)
![Orifice flowfield contours](figures/02_orifice_flowfield_contours.png)
![Roughness C_d penalty](figures/03_surface_roughness_cd_penalty.png)
![Injector architecture and sealing](figures/04_injector_architecture_sealing.png)

## Important engineering finding

Discharging sharp-edged water orifices to ambient puts this design **inside the Nurick cavitation regime** for ΔP above about
21 psi (K<sub>i</sub> = 1.67), including the 60 psi design point (K = 1.24). The sizing therefore uses the cavitation-limited
C<sub>d</sub> = C<sub>c</sub>√K = 0.680 so the plate *delivers* 0.25 kg/s; a single-phase C<sub>d</sub> would over-predict flow by
14 %. Mitigations: radiused/chamfered inlets, back-pressure on the rig, or accept the choked-flow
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
.venv/bin/python -m src.run_pipeline      # sizing + solver sweeps -> results/ + cfd_export/   (~238 s)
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
- C<sub>c</sub> from the solver (forward-flow area, 0.86) is a resolved-bubble metric and is not comparable to Nurick's 0.611; the grid study shows C<sub>d</sub> converging but C<sub>c</sub> remains grid-sensitive.
- SMD correlations are order-of-magnitude. Pintle air assist is sized but not included in the droplet estimate.
- Material properties and the O-ring gland are textbook/catalogue-style values; confirm against current Parker handbook tables and mill certs before hardware release.

## Repository layout

```
src/hydraulic_sizing.py   orifice_flow_solver.py   cfd_export.py   run_pipeline.py   plots.py   make_readme.py
tests/test_propulsion.py  results/ (JSON, CSV, flowfield npz)  figures/  cfd_export/
```
