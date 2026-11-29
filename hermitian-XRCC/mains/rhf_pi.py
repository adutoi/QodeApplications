"""
RHF (RI-JK, DIIS) on lible's AO integrals (the AO order hummr uses) for a planar molecule in the xy plane, the
sigma/pi classification of the MOs by their parity under z -> -z, and a hummr .C0 orbital file ordered
    [sigma occupied (frozen core)] [pi occupied] [pi virtual (lowest n_pi_virt)] [remaining virtuals]
for a CASSCF(n_pi_elec, n_pi_occ + n_pi_virt) guess.

Usage: python rhf_pi.py geom.xyz basis aux_basis n_pi_virt out.C0
"""
import xr_paths    # (the QodeApplications directories on sys.path)
import sys
import numpy as np
import opt_einsum as oe
from qode.atoms.integrals.external_engines.pybind_lible_ints import pli
from qode.atoms.integrals.external_engines.pybind_lible_ints import lible_basis_name, _parse_geometry
from pair_rotation import write_orbitals

ANG = 1.0 / 0.52917721092
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def read_xyz(path):
    atoms = []
    for line in open(path):
        w = line.split()
        if len(w) == 4:
            atoms.append((w[0], np.array([float(x) for x in w[1:]])))
    return atoms


def geom_tuples(atoms, shift=0.0):
    return [(s, x, y, z + shift, False) for s, (x, y, z) in atoms]


def nuclear_repulsion(atoms):
    E = 0.0
    for i, (si, ri) in enumerate(atoms):
        for sj, rj in atoms[:i]:
            E += Z[si] * Z[sj] / (np.linalg.norm(ri - rj) * ANG)
    return E


def ri_factors_ao(atoms, basis, aux):
    eng = pli.RIEngine(geom_tuples(atoms), basis, aux)
    nao, naux = eng.num_aos(), eng.num_aux()
    L = np.empty((naux, nao, nao))
    first, n_sh = 0, eng.num_aux_shells()
    while first < n_sh:
        last, funcs = first, []
        while last < n_sh and (not funcs or 8.0 * (len(funcs) + len(eng.aux_shell_functions(last))) * nao * nao <= 5e8):
            funcs += eng.aux_shell_functions(last)
            last += 1
        L[funcs] = eng.eri3_batch(first, last)
        first = last
    w, v = np.linalg.eigh(eng.eri2())
    keep = w > 1e-10
    Jm = v[:, keep] / np.sqrt(w[keep])
    return (Jm.T @ L.reshape(naux, -1)).reshape(-1, nao, nao)


def rhf(atoms, basis, aux, n_occ, conv=1e-9, max_iter=200):
    S, T = pli.overlap_and_kinetic(geom_tuples(atoms), basis)
    U = pli.nuclear_attraction(geom_tuples(atoms), basis)
    S, h = np.asarray(S), np.asarray(T) + np.asarray(U)
    B = ri_factors_ao(atoms, basis, aux)
    E_nuc = nuclear_repulsion(atoms)
    w, v = np.linalg.eigh(S)
    X = v / np.sqrt(w)
    def fock(D):
        J = oe.contract("Pmn,P->mn", B, oe.contract("Pkl,kl->P", B, D))
        BC = oe.contract("Pmk,kl->Pml", B, D)
        K = oe.contract("Pml,Pnl->mn", BC, B)
        return h + 2 * J - K
    e, Cp = np.linalg.eigh(X.T @ h @ X)
    C = X @ Cp
    D = C[:, :n_occ] @ C[:, :n_occ].T
    focks, errs, E_old = [], [], 0.0
    for it in range(max_iter):
        F = fock(D)
        E = np.sum(D * (h + F)) + E_nuc
        err = F @ D @ S - S @ D @ F
        focks.append(F); errs.append(err)
        focks, errs = focks[-8:], errs[-8:]
        n = len(focks)
        Bm = -np.ones((n + 1, n + 1)); Bm[n, n] = 0
        for i in range(n):
            for j in range(n):
                Bm[i, j] = np.sum(errs[i] * errs[j])
        rhs = np.zeros(n + 1); rhs[n] = -1
        c = np.linalg.solve(Bm, rhs)[:n]
        F = sum(ci * Fi for ci, Fi in zip(c, focks))
        e, Cp = np.linalg.eigh(X.T @ F @ X)
        C = X @ Cp
        D = C[:, :n_occ] @ C[:, :n_occ].T
        print(f"RHF iter {it:3d}  E = {E:.10f}  |err| = {np.abs(err).max():.2e}", flush=True)
        if np.abs(err).max() < conv and abs(E - E_old) < 1e-10:
            break
        E_old = E
    return E, e, C, S


def z_parity(atoms, basis, C, delta=1e-3):
    """+1 (sigma) / -1 (pi) per MO: 2-colouring of the coupling by the z-odd operator d/dz (finite differences of the
    overlap of the molecule with itself shifted by +-delta along z)"""
    def cross(shift):
        g = geom_tuples(atoms) + geom_tuples(atoms, shift)
        S2, _ = pli.overlap_and_kinetic(g, basis)
        n = C.shape[0]
        return np.asarray(S2)[:n, n:]
    Dz = (cross(delta) - cross(-delta)) / (2 * delta)
    M = np.abs(C.T @ Dz @ C)
    M /= M.max()
    nmo = C.shape[1]
    parity = np.zeros(nmo, dtype=int)
    for start in range(nmo):
        if parity[start]:
            continue
        parity[start] = 1
        stack = [start]
        while stack:
            i = stack.pop()
            for j in np.nonzero(M[i] > 1e-6)[0]:
                if parity[j] == 0:
                    parity[j] = -parity[i]; stack.append(j)
                elif parity[j] == parity[i]:
                    raise RuntimeError(f"MOs {i}, {j} coupled by d/dz but of equal parity")
    # sigma/pi from the parity of each connected component: the class with the larger in-plane count is sigma; check
    # via the norm of d/dz restricted to the pi-like class: use the fraction of MOs, sigma is the majority
    if (parity == 1).sum() < (parity == -1).sum():
        parity = -parity
    return parity


if __name__ == "__main__":
    xyz, basis, aux, n_pi_virt, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    atoms = read_xyz(xyz)
    basis_l, aux_l = lible_basis_name(basis), lible_basis_name(aux, aux=True)
    n_elec = sum(Z[s] for s, _ in atoms)
    n_occ = n_elec // 2
    E, eps, C, S = rhf(atoms, basis_l, aux_l, n_occ)
    print(f"RHF energy {E:.10f}  ({C.shape[0]} AOs)")
    par = z_parity(atoms, basis_l, C)
    occ = np.arange(C.shape[1]) < n_occ
    sig_occ = np.nonzero(occ & (par == 1))[0]
    pi_occ = np.nonzero(occ & (par == -1))[0]
    pi_vir = np.nonzero(~occ & (par == -1))[0][:n_pi_virt]
    rest = [i for i in range(C.shape[1]) if i not in set(sig_occ) | set(pi_occ) | set(pi_vir)]
    print(f"sigma occupied {len(sig_occ)}, pi occupied {len(pi_occ)} (MOs {list(pi_occ)}, eps {np.round(eps[pi_occ], 4)}), "
          f"pi virtual {list(pi_vir)} (eps {np.round(eps[pi_vir], 4)})")
    order = list(sig_occ) + list(pi_occ) + list(pi_vir) + rest
    write_orbitals(out, C[:, order])
    print(f"wrote {out}: core {len(sig_occ)}, active {len(pi_occ) + len(pi_vir)} ({2 * len(pi_occ)} electrons)")
