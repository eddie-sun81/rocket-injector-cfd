"""Generate ready-to-run OpenFOAM (simpleFoam, k-omega SST) and ANSYS Fluent setups.

Everything is parameterised from ``hydraulic_sizing`` geometry; nothing is typed by hand.
The cases are axisymmetric 5-degree wedges (OpenFOAM) / axisymmetric 2D (Fluent) of

* ``doublet`` : one round orifice of the like-on-like doublet plate
* ``pintle``  : the annular water gap of the coaxial pintle

They cannot be executed on this macOS-ARM64 workstation (no OpenFOAM/Fluent install);
``tests/test_propulsion.py`` instead validates the generated blockMesh topology
(positive hex volumes, matched vertices) so the files are structurally sound.
"""
from __future__ import annotations

import math
from pathlib import Path

from .hydraulic_sizing import (MU_W, RHO_W, DoubletDesign, PintleDesign, size_doublet, size_pintle)

WEDGE_DEG = 5.0
CMU = 0.09
RA_TO_KS = 5.0


# ------------------------------------------------------------------ geometry ---
def case_geometry(kind: str, doublet: DoubletDesign | None = None, pintle: PintleDesign | None = None,
                  ra_um: float = 1.6) -> dict:
    """Geometry/flow parameters in SI for one export case."""
    if kind == "doublet":
        d = doublet or size_doublet()
        r_in, r_out = 0.0, d.d_orifice / 2.0
        length, u_o, d_h = d.land_length, d.velocity, d.d_orifice
        ref = r_out
        r_top = 6.0 * ref
    elif kind == "pintle":
        p = pintle or size_pintle()
        r_in, r_out = p.r_post, p.r_outer
        length, u_o, d_h = p.land_length, p.velocity, p.d_hyd
        ref = p.gap
        r_top = r_out + 5.0 * ref
    else:
        raise ValueError(kind)
    x_up = 4.0 * ref
    a_o = math.pi * (r_out ** 2 - r_in ** 2)
    a_in = math.pi * r_top ** 2
    u_in = u_o * a_o / a_in
    return {"kind": kind, "r_in": r_in, "r_out": r_out, "r_top": r_top, "x_up": x_up, "length": length,
            "u_o": u_o, "u_in": u_in, "d_hyd": d_h, "ref": ref, "a_o": a_o, "ks": RA_TO_KS * ra_um * 1e-6,
            "ra_um": ra_um, "nu": MU_W / RHO_W}


# ------------------------------------------------------------- blockMesh model ---
def block_layout(geo: dict, cells_per_ref: int = 20):
    """Return (vertices, blocks, patches) for a collapsed-hex wedge blockMesh.

    vertices : list[(x, y, z)];  blocks : list[dict(v=[8 ids], n=(nx,nr,1))];
    patches  : dict[name -> (type, [faces as 4-tuples of vertex ids])]
    """
    ro, ri, rt, xu, L = geo["r_out"], geo["r_in"], geo["r_top"], geo["x_up"], geo["length"]
    x_nodes = [-xu, 0.0, L]
    r_nodes = sorted(set([0.0, ri, ro, rt]))
    ref = geo["ref"]
    ca = math.cos(math.radians(WEDGE_DEG / 2.0))
    sa = math.sin(math.radians(WEDGE_DEG / 2.0))

    def solid(ix, ir):  # orifice column (ix == 1) outside the passage
        return ix == 1 and not (r_nodes[ir] >= ri - 1e-15 and r_nodes[ir + 1] <= ro + 1e-15)

    active = {(ix, ir) for ix in range(2) for ir in range(len(r_nodes) - 1) if not solid(ix, ir)}
    verts, vid = [], {}

    def vertex(ix, ir, side):  # side: -1 back (z<0), +1 front (z>0); axis nodes shared
        r = r_nodes[ir]
        key = (ix, ir, 0 if r == 0.0 else side)
        if key not in vid:
            vid[key] = len(verts)
            verts.append((x_nodes[ix], r * ca, 0.0 if r == 0.0 else side * r * sa))
        return vid[key]

    blocks, faces = [], {}
    for (ix, ir) in sorted(active):
        v = [vertex(ix, ir, -1), vertex(ix + 1, ir, -1), vertex(ix + 1, ir + 1, -1), vertex(ix, ir + 1, -1),
             vertex(ix, ir, +1), vertex(ix + 1, ir, +1), vertex(ix + 1, ir + 1, +1), vertex(ix, ir + 1, +1)]
        nx = max(2, int(round((x_nodes[ix + 1] - x_nodes[ix]) / ref * cells_per_ref)))
        nr = max(2, int(round((r_nodes[ir + 1] - r_nodes[ir]) / ref * cells_per_ref)))
        blocks.append({"v": v, "n": (nx, nr, 1), "ix": ix, "ir": ir})
        faces[(ix, ir)] = {
            "xmin": (v[0], v[4], v[7], v[3]), "xmax": (v[1], v[2], v[6], v[5]),
            "rmin": (v[0], v[1], v[5], v[4]), "rmax": (v[3], v[7], v[6], v[2]),
            "back": (v[0], v[3], v[2], v[1]), "front": (v[4], v[5], v[6], v[7]),
        }
    patches = {"inlet": ("patch", []), "outlet": ("patch", []), "wall": ("wall", []),
               "front": ("wedge", []), "back": ("wedge", [])}
    for (ix, ir), f in faces.items():
        patches["front"][1].append(f["front"])
        patches["back"][1].append(f["back"])
        if ix == 0 and (ix, ir) in active:
            patches["inlet"][1].append(f["xmin"])
            if (1, ir) not in active:               # contraction wall / post face
                patches["wall"][1].append(f["xmax"])
        if ix == 1:
            patches["outlet"][1].append(f["xmax"])
        if (ix, ir + 1) not in active:              # no neighbour above
            if r_nodes[ir + 1] > 0:
                patches["wall"][1].append(f["rmax"])
        if ir > 0 and (ix, ir - 1) not in active and r_nodes[ir] > 0:
            patches["wall"][1].append(f["rmin"])
    return verts, blocks, patches


def hex_volume(verts, hexv) -> float:
    """Volume of a (possibly collapsed) hex from its six outward-oriented faces (divergence theorem)."""
    import numpy as np
    pts = np.array([verts[i] for i in hexv], float)
    c = pts.mean(axis=0)
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]
    vol = 0.0
    for q in faces:
        p = [pts[i] for i in q]
        fc = sum(p) / 4.0
        for k in range(4):
            a, b = p[k], p[(k + 1) % 4]
            area = 0.5 * np.cross(a - fc, b - fc)
            vol += np.dot(area, (fc + a + b) / 3.0 - c) / 3.0
    return float(vol)


def _fmt(v) -> str:
    return f"{v:.9g}"


def block_mesh_dict(geo: dict, cells_per_ref: int = 20) -> str:
    verts, blocks, patches = block_layout(geo, cells_per_ref)
    s = [_header("dictionary", "blockMeshDict", "system"), "convertToMeters 1;\n", "vertices\n("]
    s += [f"    ({_fmt(x)} {_fmt(y)} {_fmt(z)})  // {i}" for i, (x, y, z) in enumerate(verts)]
    s += [");\n", "blocks\n("]
    for b in blocks:
        s.append("    hex (" + " ".join(map(str, b["v"])) + f") ({b['n'][0]} {b['n'][1]} 1) simpleGrading (1 1 1)")
    s += [");\n", "edges\n(\n);\n", "boundary\n("]
    for name, (typ, fl) in patches.items():
        if not fl:
            continue
        s.append(f"    {name}\n    {{\n        type {typ};\n        faces\n        (")
        s += ["            (" + " ".join(map(str, f)) + ")" for f in fl]
        s.append("        );\n    }")
    s += [");\n", "mergePatchPairs\n(\n);\n"]
    return "\n".join(s)


# ------------------------------------------------------------ OpenFOAM files ---
def _header(cls: str, obj: str, loc: str) -> str:
    return (f"/*--------------------------------*- C++ -*----------------------------------*\\\n"
            f"  Generated by src/cfd_export.py  (parameterised from hydraulic_sizing.py)\n"
            f"\\*---------------------------------------------------------------------------*/\n"
            f"FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {cls};\n"
            f"    location    \"{loc}\";\n    object      {obj};\n}}\n"
            f"// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n")


def _field(cls: str, name: str, dims: str, internal: str, bcs: dict) -> str:
    body = [_header(cls, name, "0"), f"dimensions      {dims};\n", f"internalField   {internal};\n", "boundaryField\n{"]
    for patch, spec in bcs.items():
        body.append(f"    {patch}\n    {{")
        body += [f"        {ln}" for ln in spec.strip().splitlines()]
        body.append("    }")
    body.append("}\n")
    return "\n".join(body)


def foam_files(geo: dict, cells_per_ref: int = 20, n_iter: int = 3000) -> dict[str, str]:
    u_o, u_in, nu, d_h = geo["u_o"], geo["u_in"], geo["nu"], geo["d_hyd"]
    k0 = 1.5 * (0.05 * u_o) ** 2
    ell = 0.07 * d_h
    om0 = math.sqrt(k0) / (CMU ** 0.25 * ell)
    nut0 = k0 / om0
    wedge = "type wedge;"
    f: dict[str, str] = {}
    f["0/U"] = _field("volVectorField", "U", "[0 1 -1 0 0 0 0]", f"uniform ({_fmt(u_in)} 0 0)", {
        "inlet": f"type fixedValue;\nvalue uniform ({_fmt(u_in)} 0 0);",
        "outlet": "type inletOutlet;\ninletValue uniform (0 0 0);\nvalue uniform (0 0 0);",
        "wall": "type noSlip;", "front": wedge, "back": wedge})
    f["0/p"] = _field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "uniform 0", {
        "inlet": "type zeroGradient;", "outlet": "type fixedValue;\nvalue uniform 0;",
        "wall": "type zeroGradient;", "front": wedge, "back": wedge})
    f["0/k"] = _field("volScalarField", "k", "[0 2 -2 0 0 0 0]", f"uniform {_fmt(k0)}", {
        "inlet": f"type fixedValue;\nvalue uniform {_fmt(k0)};", "outlet": "type zeroGradient;",
        "wall": f"type kqRWallFunction;\nvalue uniform {_fmt(k0)};", "front": wedge, "back": wedge})
    f["0/omega"] = _field("volScalarField", "omega", "[0 0 -1 0 0 0 0]", f"uniform {_fmt(om0)}", {
        "inlet": f"type fixedValue;\nvalue uniform {_fmt(om0)};", "outlet": "type zeroGradient;",
        "wall": f"type omegaWallFunction;\nvalue uniform {_fmt(om0)};", "front": wedge, "back": wedge})
    f["0/nut"] = _field("volScalarField", "nut", "[0 2 -1 0 0 0 0]", f"uniform {_fmt(nut0)}", {
        "inlet": f"type calculated;\nvalue uniform {_fmt(nut0)};", "outlet": f"type calculated;\nvalue uniform {_fmt(nut0)};",
        "wall": f"type nutkRoughWallFunction;\nKs uniform {_fmt(geo['ks'])};   // ks = 5 Ra, Ra = {geo['ra_um']} um\n"
                f"Cs uniform 0.5;\nvalue uniform {_fmt(nut0)};", "front": wedge, "back": wedge})

    f["constant/transportProperties"] = _header("dictionary", "transportProperties", "constant") + \
        f"transportModel  Newtonian;\nnu              [0 2 -1 0 0 0 0] {_fmt(nu)};\n"
    f["constant/physicalProperties"] = _header("dictionary", "physicalProperties", "constant") + \
        f"viscosityModel  constant;\nnu              [0 2 -1 0 0 0 0] {_fmt(nu)};\n"
    f["constant/turbulenceProperties"] = _header("dictionary", "turbulenceProperties", "constant") + \
        "simulationType  RAS;\nRAS\n{\n    RASModel        kOmegaSST;\n    turbulence      on;\n    printCoeffs     on;\n}\n"
    f["constant/momentumTransport"] = _header("dictionary", "momentumTransport", "constant") + \
        "simulationType  RAS;\nRAS\n{\n    model           kOmegaSST;\n    turbulence      on;\n    printCoeffs     on;\n}\n"
    f["system/blockMeshDict"] = block_mesh_dict(geo, cells_per_ref)

    probes = ""
    for name, patch, op in [("inletP", "inlet", "areaAverage"), ("outletP", "outlet", "areaAverage")]:
        probes += (f"    {name}\n    {{\n        type            surfaceFieldValue;\n"
                   f"        libs            (\"libfieldFunctionObjects.so\");\n        fields          (p);\n"
                   f"        operation       {op};\n        regionType      patch;\n        name            {patch};\n"
                   f"        writeFields     no;\n        writeControl    timeStep;\n        writeInterval   10;\n    }}\n")
    probes += ("    inletFlux\n    {\n        type            surfaceFieldValue;\n        libs            (\"libfieldFunctionObjects.so\");\n"
               "        fields          (phi);\n        operation       sum;\n        regionType      patch;\n        name            inlet;\n"
               "        writeFields     no;\n        writeControl    timeStep;\n        writeInterval   10;\n    }\n")
    f["system/controlDict"] = _header("dictionary", "controlDict", "system") + (
        f"application     simpleFoam;\nstartFrom       startTime;\nstartTime       0;\nstopAt          endTime;\n"
        f"endTime         {n_iter};\ndeltaT          1;\nwriteControl    timeStep;\nwriteInterval   500;\npurgeWrite      2;\n"
        f"writeFormat     ascii;\nwritePrecision  8;\ntimeFormat      general;\ntimePrecision   6;\nrunTimeModifiable true;\n\n"
        f"functions\n{{\n{probes}}}\n"
        f"// Post-processing: Cd = (mdot/rho) / (A_o sqrt(2 (p_in_total - p_out)))  with p in kinematic units,\n"
        f"// p_in_total = areaAverage(p at inlet) + 0.5 u_in^2 ; A_o = {_fmt(geo['a_o'])} m^2 (full-annulus/orifice area)\n")
    f["system/fvSchemes"] = _header("dictionary", "fvSchemes", "system") + (
        "ddtSchemes\n{\n    default         steadyState;\n}\n\n"
        "gradSchemes\n{\n    default         Gauss linear;\n    grad(U)         cellLimited Gauss linear 1;\n}\n\n"
        "divSchemes\n{\n    default         none;\n    div(phi,U)      bounded Gauss linearUpwind grad(U);\n"
        "    div(phi,k)      bounded Gauss limitedLinear 1;\n    div(phi,omega)  bounded Gauss limitedLinear 1;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;\n}\n\n"
        "laplacianSchemes\n{\n    default         Gauss linear corrected;\n}\n\n"
        "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        "snGradSchemes\n{\n    default         corrected;\n}\n\n"
        "wallDist\n{\n    method          meshWave;\n}\n")
    f["system/fvSolution"] = _header("dictionary", "fvSolution", "system") + (
        "solvers\n{\n    p\n    {\n        solver          GAMG;\n        smoother        GaussSeidel;\n"
        "        tolerance       1e-8;\n        relTol          0.01;\n    }\n"
        "    \"(U|k|omega)\"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n"
        "        tolerance       1e-9;\n        relTol          0.1;\n    }\n}\n\n"
        "SIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n    consistent     yes;\n    residualControl\n    {\n"
        "        p               1e-5;\n        U               1e-6;\n        \"(k|omega)\"   1e-6;\n    }\n}\n\n"
        "relaxationFactors\n{\n    equations\n    {\n        U               0.9;\n        \".*\"           0.9;\n    }\n}\n")
    f["Allrun"] = ("#!/bin/sh\ncd \"${0%/*}\" || exit 1\nblockMesh | tee log.blockMesh\ncheckMesh | tee log.checkMesh\n"
                   "simpleFoam | tee log.simpleFoam\n# optional Fluent mesh export:  foamMeshToFluent\n")
    return f


# --------------------------------------------------------------- Fluent journal ---
def fluent_journal(geo: dict, case_name: str, n_iter: int = 2000) -> str:
    """ANSYS Fluent TUI journal (axisymmetric, pressure-based, k-omega SST, water)."""
    return f"""; ANSYS Fluent journal -- {case_name}   (generated by src/cfd_export.py)
; Geometry/flow parameters are taken from hydraulic_sizing.py:
;   orifice outer radius  = {geo['r_out']*1e3:.4f} mm   inner (post) radius = {geo['r_in']*1e3:.4f} mm
;   land length           = {geo['length']*1e3:.4f} mm   mean orifice velocity = {geo['u_o']:.4f} m/s
;   plenum inlet velocity = {geo['u_in']:.5f} m/s   wall ks = {geo['ks']*1e6:.2f} um (5 Ra, Ra = {geo['ra_um']} um)
; Mesh: export from OpenFOAM with `foamMeshToFluent` (patches: inlet, outlet, wall, axis) or mesh
; the same 2D axisymmetric profile in Fluent Meshing, then save as {case_name}.msh.
; NOTE: written to Fluent TUI conventions but not executed in this repo's CI (no licence);
;       check the console echo of each command on first run.
/file/set-tui-version "22.1"
/file/read-case "{case_name}.msh"
/mesh/check
/mesh/scale 1 1
/define/models/solver/pressure-based yes
/define/models/axisymmetric yes
/define/models/steady yes
/define/models/viscous/kw-sst yes
/define/materials/change-create air water-liquid yes constant {RHO_W:.1f} no no yes constant {MU_W:.6g} no no no
/define/boundary-conditions/zone-type inlet velocity-inlet
/define/boundary-conditions/zone-type outlet pressure-outlet
/define/boundary-conditions/set/velocity-inlet inlet () vmag no {geo['u_in']:.6g} quit
/define/boundary-conditions/set/velocity-inlet inlet () turb-intensity 5 quit
/define/boundary-conditions/set/velocity-inlet inlet () turb-hydraulic-diam {geo['d_hyd']:.6g} quit
/define/boundary-conditions/set/pressure-outlet outlet () gauge-pressure no 0 quit
/define/boundary-conditions/set/wall wall () roughness-height no {geo['ks']:.6g} quit
/define/boundary-conditions/set/wall wall () roughness-const no 0.5 quit
/solve/set/discretization-scheme/pressure 12
/solve/set/discretization-scheme/mom 1
/solve/set/discretization-scheme/k 1
/solve/set/discretization-scheme/omega 1
/solve/monitors/residual/convergence-criteria 1e-5 1e-6 1e-6 1e-6 1e-6
/solve/initialize/hyb-initialization
/solve/iterate {n_iter}
/report/surface-integrals/area-weighted-avg inlet () total-pressure no
/report/surface-integrals/area-weighted-avg outlet () pressure no
/report/fluxes/mass-flow no inlet () no
/file/write-case-data "{case_name}_solved.cas.h5"
/exit yes
"""


# --------------------------------------------------------------------- driver ---
def export_all(out_dir: str | Path = "cfd_export", doublet: DoubletDesign | None = None,
               pintle: PintleDesign | None = None, ra_um: float = 1.6) -> list[str]:
    out = Path(out_dir)
    written = []
    for kind in ("doublet", "pintle"):
        geo = case_geometry(kind, doublet, pintle, ra_um)
        case = out / f"openfoam_{kind}"
        for rel, text in foam_files(geo).items():
            p = case / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            if rel == "Allrun":
                p.chmod(0o755)
            written.append(str(p))
        j = out / "fluent" / f"injector_{kind}.jou"
        j.parent.mkdir(parents=True, exist_ok=True)
        j.write_text(fluent_journal(geo, f"injector_{kind}"))
        written.append(str(j))
    return written


if __name__ == "__main__":
    for w in export_all():
        print(w)
