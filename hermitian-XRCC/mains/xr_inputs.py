"""
Inputs (hummr .inp files) for XR of two or more (possibly different) fragments and the supersystem references in the
jointly orthonormalized fragment orbitals:
    core = joint Loewdin of the core MOs of all fragments
    act  = core-projected active MOs of all fragments, joint Loewdin (the span XR's folded Hamiltonian uses)
    virt = the rest, projected out and Loewdin-orthonormalized
The fragment inputs keep the fragment orbitals (MaxIter 0) with the geometry of the fragment in the supersystem frame.

Usage (as a module):
    build(fragments, basis, aux, out_dir, name, mults=[1], charge=0, eps=None, n_roots=1)
    fragments: [{"name", "atoms": [(sym, xyz)], "C0": path, "n_core", "n_act", "charge" (input charge),
                 "mults" (input multiplicities, e.g. "2")}]
Returns the paths {"frag": [input of every fragment], "ref": {(mult, solver): supersystem input}}.
"""
import os
import numpy as np
import xr_paths    # (the QodeApplications directories on sys.path)
from qode.atoms.integrals.external_engines.pybind_lible_ints import pli, lible_basis_name
from qode.atoms.elements import atomic_number
from pair_rotation import read_orbitals, write_orbitals


def loewdin(C, S):
    w, v = np.linalg.eigh(C.T @ S @ C)
    return C @ (v / np.sqrt(w)) @ v.T


def geom_block(atoms):
    return "\n".join(f"  {s} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}" for s, r in atoms)


def general(orbs, charge, mult, basis, aux, ints="RI"):
    return f"""General
  CalcType CASSCF
  Charge {charge}
  Mult {mult}
  Ints {ints}
  Basis {basis}
  AuxBasis {aux}
  OrbGuessName {orbs}
  ExportJSON False
End
"""


def n_electrons(atoms, charge):
    return sum(atomic_number(s) for s, _ in atoms) - charge


def build(fragments, basis, aux, out, name, mults=(1,), charge=0, eps=None, n_roots=1, frag_roots=None, ints="RI"):
    os.makedirs(out, exist_ok=True)
    out = os.path.abspath(out)
    paths = {"frag": [], "ref": {}}
    for f in fragments:
        # the XR fragment input is always the neutral fragment (Charge 0): hummr counts the electrons of a sector of
        # charge c as NEl - c, the XR side (sectors, densities, bridge) as the neutral count minus c, so that the sector
        # charges are absolute (e.g. Cu+ is the sector +1); the orbitals may come from any charge state ("charge" of the
        # fragment only names the SCF the C0 file belongs to)
        n_el = n_electrons(f["atoms"], 0) - 2 * f["n_core"]
        mult_in = f.get("input_mults", "1" if n_el % 2 == 0 else "2")
        mult_list = str(mult_in).split()
        roots = frag_roots or " ".join("2" for _ in mult_list)
        txt = general(os.path.abspath(f["C0"]), 0, mult_in, basis, aux, ints) + f"""
CASSCF
  NEl {n_el}
  NOrb {f["n_act"]}
  NRoots {roots}
  CISolver FCI
  MaxIter 0
End

CI
  DavidsonMaxIter 500
End

Geom
{geom_block(f["atoms"])}
End
"""
        p = f"{out}/{name}_{f['name']}.inp"
        open(p, "w").write(txt)
        paths["frag"].append(p)

    nf = len(fragments)
    atoms = [a for f in fragments for a in f["atoms"]]
    S, _ = pli.overlap_and_kinetic([(s, float(r[0]), float(r[1]), float(r[2]), False) for s, r in atoms],
                                   lible_basis_name(basis))
    S = np.asarray(S)
    Cs = [read_orbitals(f["C0"]) for f in fragments]
    nao = [C.shape[0] for C in Cs]
    nmo = [C.shape[1] for C in Cs]
    Cb = np.zeros((sum(nao), sum(nmo)))
    for f in range(nf):
        Cb[sum(nao[:f]):sum(nao[:f + 1]), sum(nmo[:f]):sum(nmo[:f + 1])] = Cs[f]
    def cols(lo, hi):
        return [i for f in range(nf) for i in range(sum(nmo[:f]) + lo[f], sum(nmo[:f]) + hi[f])]
    nc = [f["n_core"] for f in fragments]
    na = [f["n_act"] for f in fragments]
    core = loewdin(Cb[:, cols([0] * nf, nc)], S) if sum(nc) else np.zeros((sum(nao), 0))
    P = core @ core.T @ S
    act = Cb[:, cols(nc, [nc[f] + na[f] for f in range(nf)])]
    act = loewdin(act - P @ act, S)
    # order [occupied of every fragment, virtual of every fragment] (occupied: the first ceil(N_f / 2) active
    # orbitals of the neutral fragment), so that hummr's HCI starts from the product configuration
    n_el_f = [n_electrons(f["atoms"], 0) - 2 * f["n_core"] for f in fragments]
    n_occ = [(n + 1) // 2 for n in n_el_f]
    off = [sum(na[:f]) for f in range(nf)]
    order = [off[f] + i for f in range(nf) for i in range(n_occ[f])] + \
            [off[f] + i for f in range(nf) for i in range(n_occ[f], na[f])]
    act = act[:, order]
    occ = np.hstack([core, act])
    virt = Cb[:, cols([nc[f] + na[f] for f in range(nf)], nmo)]
    if virt.shape[1]:
        virt = virt - occ @ (occ.T @ S @ virt)
        virt = loewdin(virt, S)
    Cd = np.hstack([core, act, virt])
    dev = np.abs(Cd.T @ S @ Cd - np.eye(Cd.shape[1])).max()
    print(f"supersystem orbitals ({nf} fragments): {Cd.shape}, max |C^T S C - 1| = {dev:.1e}")
    write_orbitals(f"{out}/{name}_dimer.C0", Cd)
    nel = n_electrons(atoms, charge) - 2 * sum(nc)
    norb = sum(na)
    geom = f"\nGeom\n{geom_block(atoms)}\nEnd\n"
    for mult in mults:
        for solver in (["FCI"] if eps is None else ["FCI", "HCI"]):
            ci = "\nCI\n  DavidsonMaxIter 500\nEnd\n" if solver == "FCI" else \
                 f"\nCI\n  EpsilonHCI {eps:.1e}\n  DoHCIPT2 False\n  DavidsonMaxIter 500\nEnd\n"
            txt = general(f"{out}/{name}_dimer.C0", charge, mult, basis, aux, ints) + f"""
CASSCF
  NEl {nel}
  NOrb {norb}
  NRoots {n_roots}
  CISolver {solver}
  MaxIter 0
End
""" + ci + geom
            p = f"{out}/{name}_dimer_m{mult}_{solver.lower()}.inp"
            open(p, "w").write(txt)
            paths["ref"][mult, solver] = p
    return paths


def hummr_scf(atoms, charge, mult, basis, aux, out, ints="RI", conv_tol=1e-8, max_iter=200, level_shift=0.0,
              guess=None):
    """high-spin ROHF (RHF for mult = 1) of a fragment with hummr's SCF (CalcType SCF), run in <out>_scf/; copies the
    .C0 hummr writes ([doubly occupied] [singly occupied] [virtuals], canonical within each block) to out and returns
    the SCF energy.  guess: an optional .C0 file as the orbital guess (default: hummr's core Hamiltonian guess)."""
    import re
    import shutil
    import subprocess
    work = os.path.abspath(out[:-3] + "_scf" if out.endswith(".C0") else out + "_scf")
    os.makedirs(work, exist_ok=True)
    guess_line = f"\n  OrbGuessName {os.path.abspath(guess)}" if guess else ""
    shift_line = f"\n  LevelShift {level_shift}" if level_shift else ""
    with open(f"{work}/scf.inp", "w") as fh:
        fh.write(f"""General
  CalcType SCF
  Charge {charge}
  Mult {mult}
  Ints {ints}
  Basis {basis}
  AuxBasis {aux}{guess_line}
End

SCF
  SCFType {"RHF" if mult == 1 else "ROHF"}
  ConvTol {conv_tol}
  MaxIter {max_iter}{shift_line}
End

Geom
{geom_block(atoms)}
End
""")
    with open(f"{work}/scf.out", "w") as fh:
        subprocess.run(["hummr", "scf.inp"], stdout=fh, stderr=subprocess.STDOUT, cwd=work, check=True)
    found = re.findall(r"E\(SCF\) = +(-?\d+\.\d+)", open(f"{work}/scf.out").read())
    if not found:
        raise RuntimeError(f"hummr SCF did not converge, see {work}/scf.out")
    shutil.copyfile(f"{work}/scf.C0", out)
    return float(found[-1])


def scf_orbitals(atoms, charge, mult, basis, aux, out, engine="hummr", **kw):
    """high-spin ROHF (RHF for mult = 1) orbitals of a fragment, written as a hummr .C0 file in the order
    [doubly occupied] [singly occupied] [virtuals]; returns the path (an existing file is reused).
    engine = "hummr": hummr's SCF (RI-JK with the aux basis, DIIS; keyword arguments go to hummr_scf);
             "python": rohf.py (lible + numpy, the same RI-JK and ROHF)"""
    if not os.path.exists(out):
        if engine == "hummr":
            E = hummr_scf(atoms, charge, mult, basis, aux, out, **kw)
            print(f"{'RHF' if mult == 1 else 'ROHF'} (hummr) {out}: E = {E:.10f}", flush=True)
            return os.path.abspath(out)
        from rohf import rohf
        E, eps, C, S, n_docc, n_socc = rohf([(s, np.asarray(r, dtype=float)) for s, r in atoms], charge, mult,
                                            lible_basis_name(basis), lible_basis_name(aux, aux=True), verbose=False)
        print(f"ROHF {out}: E = {E:.10f}, {n_docc} doubly / {n_socc} singly occupied, orbital energies "
              f"{np.round(eps[:n_docc + n_socc + 4], 4)}", flush=True)
        write_orbitals(out, C)
    return os.path.abspath(out)
