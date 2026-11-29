"""
Exact test of supersystem_xr: fragments of 2 spatial orbitals with complete (all charges and spins) fragment bases and
a Hamiltonian that is exactly pairwise, H = sum_f H_f + sum_{f<g} V_fg (hopping, density-density, spin-spin and
partner-induced local potentials; also between non-adjacent fragments, which tests the fermionic sign through the
fragments in between).  The pair blocks of every pair multiplicity are computed in the two-fragment Fock space as the
spin-adapted two-fragment build defines them (coupled basis |(a b) S_p>, fragment i first), the supersystem is
assembled by SupersystemXR and its spectrum per total charge and spin is compared with the exact one.
"""
import itertools
import numpy as np
import opt_einsum as oe
import scipy.sparse as sp
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "hermitian-XRCC"))
from supersystem_xr import Fragment, PairTerm, SupersystemXR, cg

N_SO = 4    # spin orbitals of a fragment: (o0 a, o1 a, o0 b, o1 b)


def fock_ops(n):
    """annihilators of n spin orbitals (Jordan-Wigner, orbital 0 first), sparse"""
    I, Z = sp.identity(2, format="csr"), sp.diags([1.0, -1.0], format="csr")
    a = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))      # |0> = (1,0), |1> = (0,1)
    ops = []
    for p in range(n):
        m = sp.identity(1, format="csr")
        for q in range(n):
            m = sp.kron(m, Z if q < p else (a if q == p else I), format="csr")
        ops.append(m)
    return ops


def so(frag, orb, spin):
    return N_SO * frag + orb + 2 * spin


def local_terms(c, f, par):
    t, U, e0, e1 = par
    cd = lambda p: c[p].T
    H = 0
    for s in (0, 1):
        H = H - t * (cd(so(f, 0, s)) @ c[so(f, 1, s)] + cd(so(f, 1, s)) @ c[so(f, 0, s)])
        H = H + e0 * cd(so(f, 0, s)) @ c[so(f, 0, s)] + e1 * cd(so(f, 1, s)) @ c[so(f, 1, s)]
    for o in (0, 1):
        H = H + U * (cd(so(f, o, 0)) @ c[so(f, o, 0)]) @ (cd(so(f, o, 1)) @ c[so(f, o, 1)])
    return H


def number(c, f):
    return sum(c[so(f, o, s)].T @ c[so(f, o, s)] for o in (0, 1) for s in (0, 1))


def spin_ops(c, frags):
    cd = lambda p: c[p].T
    Sz = sum(0.5 * (cd(so(f, o, 0)) @ c[so(f, o, 0)] - cd(so(f, o, 1)) @ c[so(f, o, 1)]) for f in frags for o in (0, 1))
    Sp = sum(cd(so(f, o, 0)) @ c[so(f, o, 1)] for f in frags for o in (0, 1))
    return Sz, Sp


def pair_terms(c, f, g, par):
    """V_fg (fragment indices f, g in the operator list c); par = (t', W, J, d_f, d_g)"""
    tp, W, J, df, dg = par
    cd = lambda p: c[p].T
    V = 0
    for s in (0, 1):
        V = V - tp * (cd(so(f, 1, s)) @ c[so(g, 0, s)] + cd(so(g, 0, s)) @ c[so(f, 1, s)])
    V = V + W * number(c, f) @ number(c, g)
    Szf, Spf = spin_ops(c, [f])
    Szg, Spg = spin_ops(c, [g])
    V = V + J * (Szf @ Szg + 0.5 * (Spf @ Spg.T + Spf.T @ Spg))
    loc_f = df * sum(cd(so(f, 0, s)) @ c[so(f, 0, s)] for s in (0, 1))
    loc_g = dg * sum(cd(so(g, 1, s)) @ c[so(g, 1, s)] for s in (0, 1))
    return V, loc_f, loc_g


def fragment_states(par):
    """the complete spin-adapted basis of a fragment: sectors [(chg, mult, n)] (local basis order) and the vectors
    {(state, M2): Fock vector}, H_f in the local basis"""
    c = fock_ops(N_SO)
    H = local_terms(c, 0, par).toarray()
    Sz, Sp = spin_ops(c, [0])
    Sz, Sp, Sm = Sz.toarray(), Sp.toarray(), Sp.T.toarray()
    Nop = number(c, 0).toarray()
    sectors, vecs, s = [], {}, 0
    for ne in range(5):
        for mult in (1, 2, 3):
            S2 = mult - 1
            idx = np.flatnonzero((np.abs(np.diag(Nop) - ne) < 1e-9) & (np.abs(2 * np.diag(Sz) - S2) < 1e-9))
            if len(idx) == 0:
                continue
            # highest weight: S+ v = 0
            A = Sp[:, idx]
            _, sv, Vt = np.linalg.svd(A)
            null = Vt[np.sum(sv > 1e-9):].T
            if null.shape[1] == 0:
                continue
            B = idx[None, :].T
            hw = np.zeros((16, null.shape[1]))
            hw[idx] = null
            e, U = np.linalg.eigh(hw.T @ H @ hw)
            hw = hw @ U
            for k in range(hw.shape[1]):
                v = hw[:, k]
                for M2 in range(S2, -S2 - 1, -2):
                    vecs[(s + k, M2)] = v.copy()
                    v = Sm @ v
                    nv = np.linalg.norm(v)
                    if nv > 1e-12:
                        v = v / nv
            sectors.append((2 - ne, mult, hw.shape[1]))
            s += hw.shape[1]
    dim = s
    mult_of = [m for _, m, n in sectors for _ in range(n)]
    H1 = np.zeros((dim, dim))
    for a, b in itertools.product(range(dim), range(dim)):
        if mult_of[a] == mult_of[b]:
            H1[a, b] = vecs[(a, mult_of[a] - 1)] @ H @ vecs[(b, mult_of[b] - 1)]
    return sectors, vecs, H1, mult_of


def local_matrix(vecs, mult_of, op):
    dim = len(mult_of)
    out = np.zeros((dim, dim))
    for a, b in itertools.product(range(dim), range(dim)):
        if mult_of[a] == mult_of[b]:
            out[a, b] = vecs[(a, mult_of[a] - 1)] @ op @ vecs[(b, mult_of[b] - 1)]
    return out


def pair_blocks(fi, fj, par):
    """H2 of every pair multiplicity in the coupled pair basis, and the local terms (fragment i = A, first)"""
    (si, vi, _, mi), (sj, vj, _, mj) = fi, fj
    c = fock_ops(2 * N_SO)
    V, lf, lg = pair_terms(c, 0, 1, par)
    V = V.toarray()
    di, dj = len(mi), len(mj)
    out = {}
    for Sp1 in (1, 2, 3, 4, 5):
        Sp2 = Sp1 - 1
        H2 = np.zeros((di * dj, di * dj))
        vec = {}
        for a, b in itertools.product(range(di), range(dj)):
            v = 0
            for ma in range(-(mi[a] - 1), mi[a], 2):
                mb = Sp2 - ma
                if abs(mb) <= mj[b] - 1:
                    cc = cg(mi[a] - 1, ma, mj[b] - 1, mb, Sp2, Sp2)
                    if cc:
                        v = v + cc * np.kron(vi[(a, ma)], vj[(b, mb)])
            if not np.isscalar(v):
                vec[(a, b)] = v
        if not vec:
            continue
        keys = list(vec)
        M = np.stack([vec[k] for k in keys], axis=1)
        HM = M.T @ V @ M
        for x, (a2, b2) in enumerate(keys):
            for y, (a, b) in enumerate(keys):
                H2[a2 * dj + b2, a * dj + b] = HM[x, y]
        out[Sp1] = H2
    # local terms: embedded in the pair space with the partner empty, i.e. as fragment operators
    cf = fock_ops(N_SO)
    tp, W, J, df, dg = par
    Hf = df * sum(cf[so(0, 0, s)].T @ cf[so(0, 0, s)] for s in (0, 1)).toarray()
    Hg = dg * sum(cf[so(0, 1, s)].T @ cf[so(0, 1, s)] for s in (0, 1)).toarray()
    return out, local_matrix(vi, mi, Hf), local_matrix(vj, mj, Hg)


def exact_spectrum(frag_pars, pair_pars, charge, mult, n):
    N = len(frag_pars)
    c = fock_ops(N_SO * N)
    H = sum(local_terms(c, f, p) for f, p in enumerate(frag_pars))
    for (f, g), p in pair_pars.items():
        V, lf, lg = pair_terms(c, f, g, p)
        H = H + V + lf + lg
    ne = 2 * N - charge
    Nop = sum(number(c, f) for f in range(N)).diagonal()
    Sz, Spl = spin_ops(c, range(N))
    S2 = mult - 1
    idx = np.flatnonzero((np.abs(Nop - ne) < 1e-9) & (np.abs(2 * Sz.diagonal() - S2) < 1e-9))
    Hs = H[idx][:, idx].toarray()
    e, U = np.linalg.eigh(Hs)
    # S^2 = S- S+ + Sz^2 + Sz
    Spl = Spl.tocsr()
    Ssq = (Spl.T @ Spl + Sz @ Sz + Sz)[idx][:, idx].toarray()
    s2 = oe.contract("ik,ij,jk->k", U, Ssq, U)
    S = S2 / 2
    return np.sort(e[np.abs(s2 - S * (S + 1)) < 1e-6])[:n]


def build(frag_pars, pair_pars, charge, mult):
    fr = [fragment_states(p) for p in frag_pars]
    frags = [Fragment(s, H1, n_elec=2) for s, _, H1, _ in fr]
    pairs = []
    for (i, j), p in pair_pars.items():
        H2s, Li, Lj = pair_blocks(fr[i], fr[j], p)
        pairs.append(PairTerm(i, j, H2s, Li, Lj))
    return SupersystemXR(frags, pairs, target_charge=charge, target_mult=mult)


FRAG = [(1.0, 4.0, 0.0, 0.3), (0.8, 3.5, -0.2, 0.1), (1.2, 5.0, 0.1, -0.1), (0.9, 4.5, 0.05, 0.2)]


def pairs_of(N):
    out = {}
    for f, g in itertools.combinations(range(N), 2):
        d = g - f
        out[(f, g)] = (0.35 / d + 0.05 * f, 0.4 / d, 0.3 / d - 0.05 * g, 0.07 * (f + 1), -0.05 * (g + 1))
    return out


@pytest.mark.parametrize("N, charge, mult", [(2, 0, 1), (2, 0, 3), (2, 1, 2), (3, 0, 1), (3, 0, 3), (3, 0, 5),
                                             (3, 1, 2), (3, 1, 4), (3, -1, 2), (4, 0, 1), (4, 0, 3), (4, 1, 2)])
def test_spectrum(N, charge, mult):
    fp, pp = FRAG[:N], pairs_of(N)
    ex = exact_spectrum(fp, pp, charge, mult, 12)
    H = build(fp, pp, charge, mult)
    if H.dim <= 3000:
        e = np.sort(np.linalg.eigvals(H.dense()).real)[:len(ex)]
    else:
        e, _ = H.davidson(min(4, len(ex)), tol=1e-9, log=lambda *a: None)
        ex = ex[:len(e)]
    assert np.allclose(e, ex, atol=1e-9), (e, ex)


if __name__ == "__main__":
    for args in [(2, 0, 1), (3, 0, 1), (3, 0, 3), (3, 1, 2), (3, 1, 4), (4, 0, 1)]:
        N, charge, mult = args
        fp, pp = FRAG[:N], pairs_of(N)
        ex = exact_spectrum(fp, pp, charge, mult, 6)
        H = build(fp, pp, charge, mult)
        e = np.sort(np.linalg.eigvals(H.dense()).real)[:len(ex)] if H.dim <= 3000 else H.davidson(4, tol=1e-9)[0]
        print(args, H.dim, np.abs(e[:len(ex)] - ex[:len(e)]).max(), e[:3], ex[:3])
