"""
High-spin ROHF (RI-JK, DIIS, Guest-Saunders effective Fock) on lible's AO integrals (the AO order hummr and XR use),
for the orbitals of open-shell fragments (hummr has no ROHF).  Writes a hummr .C0 file with the MOs in the order
    [doubly occupied] [singly occupied] [virtuals]   (canonical within each block)
or, with a reorder spec, chosen MOs first (e.g. the frozen core, then the active ones).

Usage: python rohf.py <xyz> <charge> <multiplicity> <basis> <aux basis> <out.C0> [n_virt_print]
The xyz file may also be "Sym:x,y,z;Sym:x,y,z" (Angstrom).
"""
import sys
import numpy as np
import opt_einsum as oe
import xr_paths    # (the QodeApplications directories on sys.path)
from qode.atoms.integrals.external_engines.pybind_lible_ints import pli, lible_basis_name
from qode.atoms.elements import atomic_number
from pair_rotation import write_orbitals
from rhf_pi import ri_factors_ao, read_xyz

ANG = 1.0 / 0.52917721092


def parse_atoms(spec):
    if ":" in spec and not spec.endswith(".xyz"):
        out = []
        for item in spec.split(";"):
            s, xyz = item.split(":")
            out.append((s.strip(), np.array([float(x) for x in xyz.split(",")])))
        return out
    return read_xyz(spec)


def nuclear_repulsion(atoms):
    E = 0.0
    for i, (si, ri) in enumerate(atoms):
        for sj, rj in atoms[:i]:
            E += atomic_number(si) * atomic_number(sj) / (np.linalg.norm(np.asarray(ri) - np.asarray(rj)) * ANG)
    return E


def geom(atoms):
    return [(s, float(r[0]), float(r[1]), float(r[2]), False) for s, r in atoms]


def rohf(atoms, charge, mult, basis, aux, conv=1e-8, max_iter=300, C_guess=None, level_shift=0.0, verbose=True):
    """(E, eps, C, S, n_docc, n_socc): high-spin ROHF, C canonical in the effective Fock (blocks docc, socc, virt)"""
    S, T = pli.overlap_and_kinetic(geom(atoms), basis)
    U = pli.nuclear_attraction(geom(atoms), basis)
    S, h = np.asarray(S), np.asarray(T) + np.asarray(U)
    B = ri_factors_ao(atoms, basis, aux)
    E_nuc = nuclear_repulsion(atoms)
    n_el = sum(atomic_number(s) for s, _ in atoms) - charge
    n_socc = mult - 1
    n_docc = (n_el - n_socc) // 2
    if 2 * n_docc + n_socc != n_el:
        raise ValueError(f"{n_el} electrons and multiplicity {mult} do not match")
    w, v = np.linalg.eigh(S)
    X = v[:, w > 1e-8] / np.sqrt(w[w > 1e-8])
    def JK(D):
        J = oe.contract("Pmn,P->mn", B, oe.contract("Pkl,kl->P", B, D), optimize=True)
        BC = oe.contract("Pmk,kl->Pml", B, D, optimize=True)
        K = oe.contract("Pml,Pnl->mn", BC, B, optimize=True)
        return J, K
    if C_guess is None:
        _, Cp = np.linalg.eigh(X.T @ h @ X)
        C = X @ Cp
    else:
        C = C_guess
    no, na = n_docc, n_docc + n_socc
    focks, errs, E_old = [], [], 0.0
    for it in range(max_iter):
        Da, Db = C[:, :na] @ C[:, :na].T, C[:, :no] @ C[:, :no].T
        Ja, Ka = JK(Da)
        Jb, Kb = JK(Db) if no else (0 * Ja, 0 * Ka)
        Fa, Fb = h + Ja + Jb - Ka, h + Ja + Jb - Kb
        E = 0.5 * (np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb))) + E_nuc
        # Guest-Saunders effective Fock in the MO basis of C, back-transformed with S C
        Fm_a, Fm_b = C.T @ Fa @ C, C.T @ Fb @ C
        Fc = 0.5 * (Fm_a + Fm_b)
        R = Fc.copy()
        d, s, v_ = slice(0, no), slice(no, na), slice(na, C.shape[1])
        R[d, s], R[s, d] = Fm_b[d, s], Fm_b[s, d]
        R[s, v_], R[v_, s] = Fm_a[s, v_], Fm_a[v_, s]
        if level_shift:
            R[s, s] += 0.5 * level_shift * np.eye(na - no)
            R[v_, v_] += level_shift * np.eye(C.shape[1] - na)
        SC = S @ C
        F_eff = SC @ R @ SC.T
        # the error: the occupied-virtual and docc-socc blocks of R (zero at convergence)
        err_m = np.zeros_like(R)
        err_m[d, s], err_m[d, v_], err_m[s, v_] = R[d, s], R[d, v_], R[s, v_]
        err = SC @ (err_m - err_m.T) @ SC.T
        focks.append(F_eff); errs.append(err)
        focks, errs = focks[-8:], errs[-8:]
        n = len(focks)
        Bm = -np.ones((n + 1, n + 1)); Bm[n, n] = 0
        for i in range(n):
            for j in range(n):
                Bm[i, j] = np.sum(errs[i] * errs[j])
        rhs = np.zeros(n + 1); rhs[n] = -1
        try:
            c = np.linalg.solve(Bm, rhs)[:n]
        except np.linalg.LinAlgError:
            c = np.zeros(n); c[-1] = 1.0
        F = sum(ci * Fi for ci, Fi in zip(c, focks))
        e, Cp = np.linalg.eigh(X.T @ F @ X)
        C = X @ Cp
        if verbose:
            print(f"ROHF iter {it:3d}  E = {E:.10f}  |err| = {np.abs(err).max():.2e}", flush=True)
        if np.abs(err).max() < conv and abs(E - E_old) < 1e-10:
            break
        E_old = E
    else:
        raise RuntimeError("ROHF not converged")
    return E, e, C, S, n_docc, n_socc


if __name__ == "__main__":
    xyz, charge, mult, basis, aux, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
    atoms = parse_atoms(xyz)
    E, eps, C, S, no, ns = rohf(atoms, charge, mult, lible_basis_name(basis), lible_basis_name(aux, aux=True))
    print(f"ROHF energy {E:.10f} ({C.shape[0]} AOs, {no} doubly / {ns} singly occupied)")
    print("orbital energies (effective Fock):", np.round(eps[:no + ns + int(sys.argv[7]) if len(sys.argv) > 7 else no + ns + 6], 4))
    write_orbitals(out, C)
    print(f"wrote {out}")


def pi_order(atoms, basis, C, n_docc, n_socc, n_pi_virt):
    """MO order [sigma occupied (frozen core)] [pi occupied (doubly, then singly)] [pi virtual (lowest n_pi_virt)] [rest]
    for a planar molecule in the xy plane (rhf_pi.z_parity on lible's d/dz couplings); returns (order, n_core, n_act,
    n_act_el)"""
    from rhf_pi import z_parity
    par = z_parity(atoms, basis, C)
    n_occ = n_docc + n_socc
    occ = np.arange(C.shape[1]) < n_occ
    sig_occ = np.nonzero(occ & (par == 1))[0]
    pi_occ = np.nonzero(occ & (par == -1))[0]
    pi_vir = np.nonzero(~occ & (par == -1))[0][:n_pi_virt]
    if any(i >= n_docc for i in sig_occ):
        raise RuntimeError("a singly occupied sigma orbital")
    rest = [i for i in range(C.shape[1]) if i not in set(sig_occ) | set(pi_occ) | set(pi_vir)]
    order = list(sig_occ) + list(pi_occ) + list(pi_vir) + rest
    n_el = 2 * len(pi_occ) - n_socc
    return order, len(sig_occ), len(pi_occ) + len(pi_vir), n_el
