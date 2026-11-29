#    (C) Copyright 2026 Marco Bauer
#
#    This file is part of QodeApplications.
#
#    QodeApplications is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    QodeApplications is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with QodeApplications.  If not, see <http://www.gnu.org/licenses/>.
#

"""
XR for N fragments with the dimer interactions only (truncated many-body expansion of the XR Hamiltonian):

    H = sum_i H1_iso(i) + sum_{i<j} P_ij,   P_ij = (H1_A^(ij) - H1_iso) x 1 + 1 x (H1_B^(ij) - H1_iso) + H2_ij

with H1_iso the isolated monomer (symmetric integrals) and H1_A^(ij), H1_B^(ij), H2_ij the monomer and dimer matrices
of the spin-adapted two-fragment build (get_xr_H / get_leakage_metric_H) of the pair (i, j) (fragment i as A, j as B),
i.e. P_ij is the pair Hamiltonian minus the isolated monomers.  For XR[1]/XR[2] each pair has its own S2^-1 (no trimer
overlap terms).

The two-fragment build gives the pair matrices in the spin-coupled pair basis |(a b) S> (a, b fragment states, standard
coupling of A's spin with B's, diagrams/coupl_fac.py) for one pair multiplicity at a time; the pair operator is scalar,
so its matrix elements in the uncoupled basis |a M_a> |b M_b> are

    <a' M_a' b' M_b'| P |a M_a b M_b> = sum_S <S_a' M_a' S_b' M_b'|S M> <S_a M_a S_b M_b|S M> <(a'b')S|P|(ab)S>

The N-fragment problem is solved in the product basis of the M-resolved fragment states with fixed total charge and
total M (all spins S with |M| <= S are contained; the roots are classified by <S^2>, from the same construction with
S_i . S_j = (S(S+1) - S_i(S_i+1) - S_j(S_j+1)) / 2).  Product states of fragments in a row (ordered like the fragments
of the pairs): a pair term whose fragment operators change the electron number parity passes the fragments k between
i and j, sign (-1)^(N_k).  The vectors are block-sparse (blocks of the fragment groups (charge, M) with the total charge
and M), the pair terms are applied block by block (tensordot), the roots by a non-symmetric Davidson with the diagonal
preconditioner.
"""

import time
import itertools
import numpy as np
import opt_einsum as oe

from qode.util import struct, timer


def cg(j1, m1, j2, m2, j, m):
    from hummr_dens.recouple import cg as _cg
    return _cg(j1, m1, j2, m2, j, m)


# ----------------------------------------------------------------------------------------------------------------------
# the matrices of one pair from the two-fragment build
# ----------------------------------------------------------------------------------------------------------------------
def isolated_monomer_H1(ints, dens, monomer_charges, target_multiplicity=1):
    """the isolated monomers (symmetric integrals), as get_xr_H for XR[1]/[2]: [H1 of fragment 0, H1 of fragment 1]"""
    import diagrammatic_expansion
    import XR_term
    import diagram_lists as D
    from diagrams import ST_diagrams, SU_diagrams, SV_diagrams
    from precontract_pairs import precontract_S
    from get_xr_result_spin_adapt import local_sectors
    symm_ints = ints[0]
    t = timer()
    cache = precontract_S(dens, symm_ints, t)
    blocks = [diagrammatic_expansion.blocks(densities=dens, integrals=struct(S=symm_ints.S, **{name: getattr(symm_ints, name)}),
                                            diagrams=diags, contract_cache=cache, timings=t, precon_timings=t,
                                            target_multiplicity=target_multiplicity)
              for name, diags in (("T", ST_diagrams), ("U", SU_diagrams), ("V", SV_diagrams))]
    sectors = [[(chg, mult) for chg, mult, _ in local_sectors(rho['n_states'], monomer_charges[m])] for m, rho in enumerate(dens)]
    return [XR_term.monomer_matrix(blocks[0], {1: D.ST1[0]}, m, sectors[m], t)
            + XR_term.monomer_matrix(blocks[1], {1: D.SU1[0]}, m, sectors[m], t)
            + XR_term.monomer_matrix(blocks[2], {1: D.SV1[0]}, m, sectors[m], t) for m in (0, 1)]


def pair_multiplicities(mults):
    """all pair multiplicities of two fragments with the multiplicities mults"""
    out = set()
    for m1 in mults:
        for m2 in mults:
            for S2 in range(abs(m1 - m2), m1 + m2 - 1, 2):
                out.add(S2 + 1)
    return sorted(out)


# ----------------------------------------------------------------------------------------------------------------------
# the N-fragment Hamiltonian
# ----------------------------------------------------------------------------------------------------------------------
class LocalBasis:
    """
    the M-resolved basis of a fragment: local_sectors [(chg, mult, n)] in the order of the local basis of the
    two-fragment build; groups (chg, M2) of the M-resolved states, each with the arrays state (index in the local basis),
    mult (multiplicity), M2 (doubled M)
    """

    def __init__(self, sectors):
        self.sectors = list(sectors)
        self.dim = sum(n for _, _, n in sectors)
        state, chg, mult = [], [], []
        for c, m, n in sectors:
            state += list(range(len(state), len(state) + n))
            chg += [c] * n
            mult += [m] * n
        self.state_chg = np.array(chg)
        self.state_mult = np.array(mult)
        groups = {}
        for s in range(self.dim):
            m = self.state_mult[s]
            for M2 in range(-(m - 1), m, 2):
                groups.setdefault((int(self.state_chg[s]), M2), []).append((s, M2))
        self.groups = sorted(groups)                                    # [(chg, M2)]
        self.g_state = [np.array([s for s, _ in groups[g]]) for g in self.groups]
        self.g_M2 = [np.array([M2 for _, M2 in groups[g]]) for g in self.groups]
        self.g_mult = [self.state_mult[self.g_state[i]] for i in range(len(self.groups))]
        self.g_size = [len(x) for x in self.g_state]
        self.g_chg = [g[0] for g in self.groups]
        self.g_M = [g[1] for g in self.groups]


def _cg_vectors(mult_a, M2_a, mult_b, M2_b, S2):
    """CG(S_a M_a S_b M_b | S M) for arrays of the two sides (M = M_a + M_b)"""
    out = np.empty(len(mult_a))
    for i, (ma, Ma, mb, Mb) in enumerate(zip(mult_a, M2_a, mult_b, M2_b)):
        out[i] = cg(int(ma) - 1, int(Ma), int(mb) - 1, int(Mb), S2, int(Ma + Mb))
    return out


def pair_blocks(basis, H2_by_mult, H1_A_local=None, H1_B_local=None, thresh=0.0):
    """
    the pair operator in the M-resolved basis of the two fragments (both with the basis basis):
    {(gi', gj', gi, gj): matrix (n_gi' n_gj', n_gi n_gj)}, rows/columns ordered (state of i, state of j);
    H2_by_mult {pair multiplicity: H2 (pair product basis a * dim + b, rows bra)}; H1_A_local, H1_B_local the
    fragment-local terms (H1_A^(ij) - H1_iso, ...) or None
    """
    G = len(basis.groups)
    d = basis.dim
    out = {}
    for gi, gj in itertools.product(range(G), range(G)):
        for gi2, gj2 in itertools.product(range(G), range(G)):
            if basis.g_chg[gi] + basis.g_chg[gj] != basis.g_chg[gi2] + basis.g_chg[gj2]:
                continue
            if basis.g_M[gi] + basis.g_M[gj] != basis.g_M[gi2] + basis.g_M[gj2]:
                continue
            M2 = basis.g_M[gi] + basis.g_M[gj]
            # rows (u, v) of (gi2, gj2), columns (x, y) of (gi, gj)
            ru = np.repeat(np.arange(basis.g_size[gi2]), basis.g_size[gj2])
            rv = np.tile(np.arange(basis.g_size[gj2]), basis.g_size[gi2])
            cx = np.repeat(np.arange(basis.g_size[gi]), basis.g_size[gj])
            cy = np.tile(np.arange(basis.g_size[gj]), basis.g_size[gi])
            su, sv = basis.g_state[gi2][ru], basis.g_state[gj2][rv]
            sx, sy = basis.g_state[gi][cx], basis.g_state[gj][cy]
            rows_p, cols_p = su * d + sv, sx * d + sy
            block = np.zeros((len(ru), len(cx)))
            for mult, H2 in H2_by_mult.items():
                S2 = mult - 1
                if abs(M2) > S2:
                    continue
                cr = _cg_vectors(basis.g_mult[gi2][ru], basis.g_M2[gi2][ru], basis.g_mult[gj2][rv], basis.g_M2[gj2][rv], S2)
                cc = _cg_vectors(basis.g_mult[gi][cx], basis.g_M2[gi][cx], basis.g_mult[gj][cy], basis.g_M2[gj][cy], S2)
                nr, nc = np.flatnonzero(np.abs(cr) > 1e-14), np.flatnonzero(np.abs(cc) > 1e-14)
                if len(nr) == 0 or len(nc) == 0:
                    continue
                block[np.ix_(nr, nc)] += cr[nr, None] * cc[None, nc] * H2[np.ix_(rows_p[nr], cols_p[nc])]
            # fragment-local terms (diagonal in the other fragment's state and in M)
            if H1_A_local is not None and gj == gj2 and gi2 == gi:
                same = (rv[:, None] == cy[None, :]) & (basis.g_M2[gi2][ru][:, None] == basis.g_M2[gi][cx][None, :])
                block += np.where(same, H1_A_local[np.ix_(su, sx)], 0.0)
            if H1_B_local is not None and gi == gi2 and gj2 == gj:
                same = (ru[:, None] == cx[None, :]) & (basis.g_M2[gj2][rv][:, None] == basis.g_M2[gj][cy][None, :])
                block += np.where(same, H1_B_local[np.ix_(sv, sy)], 0.0)
            if np.abs(block).max(initial=0.0) > thresh:
                out[(gi2, gj2, gi, gj)] = block
    return out


def spin_pair_blocks(basis):
    """S_i . S_j in the M-resolved pair basis (as pair_blocks)"""
    d = basis.dim
    mults = sorted(set(int(m) for m in basis.state_mult))
    H2 = {}
    for S in pair_multiplicities(mults):
        val = np.zeros((d * d, d * d))
        sa = (basis.state_mult - 1) / 2
        idx = np.arange(d * d)
        a, b = idx // d, idx % d
        Sv = (S - 1) / 2
        diag = (Sv * (Sv + 1) - sa[a] * (sa[a] + 1) - sa[b] * (sa[b] + 1)) / 2
        val[idx, idx] = diag
        H2[S] = val
    return pair_blocks(basis, H2)


class MultiXR:
    """
    the N-fragment Hamiltonian with the pair operators pairs {(i, j): pair_blocks} (i < j), the isolated monomer
    H1_iso (local basis) and the basis of every fragment (the same LocalBasis for all), in the space of total charge
    target_charge and total doubled M target_M2
    """

    def __init__(self, basis, n_frag, H1_iso, pairs, target_charge=0, target_M2=0, odd_parity_charges=True):
        self.basis, self.N = basis, n_frag
        self.pairs = pairs
        G = len(basis.groups)
        self.keys = [K for K in itertools.product(range(G), repeat=n_frag)
                     if sum(basis.g_chg[g] for g in K) == target_charge and sum(basis.g_M[g] for g in K) == target_M2]
        self.key_index = {K: i for i, K in enumerate(self.keys)}
        self.shapes = [tuple(basis.g_size[g] for g in K) for K in self.keys]
        sizes = [int(np.prod(s)) for s in self.shapes]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.dim = int(self.offsets[-1])
        # the monomer term per group: H1_iso on the group's states (diagonal in M)
        self.h_group = []
        for g in range(G):
            st, M2 = basis.g_state[g], basis.g_M2[g]
            h = H1_iso[np.ix_(st, st)] * (M2[:, None] == M2[None, :])
            self.h_group.append(h)
        # electron number parity of a group: the charge parity (fragments with an even number of electrons when neutral)
        self.g_odd = [abs(c) % 2 == 1 for c in basis.g_chg] if odd_parity_charges else [False] * G
        # the transitions of each pair: by the (gi, gj) of the ket
        self.trans = {}
        for (i, j), blocks in pairs.items():
            by_ket = {}
            for (gi2, gj2, gi, gj), M in blocks.items():
                by_ket.setdefault((gi, gj), []).append((gi2, gj2, M.reshape(basis.g_size[gi2], basis.g_size[gj2],
                                                                               basis.g_size[gi], basis.g_size[gj])))
            self.trans[(i, j)] = by_ket
        self.n_matvec, self.t_matvec = 0, 0.0

    def _stacked(self, i, j, gi, gj, by_ket):
        """the pair blocks of all transitions from the ket groups (gi, gj) of the pair (i, j) stacked: (P, [(rows,
        target groups, odd charge transfer)]), cached"""
        key = (i, j, gi, gj, id(by_ket))
        cache = self.__dict__.setdefault("_stack_cache", {})
        if key not in cache:
            lst = by_ket.get((gi, gj), ())
            if not lst:
                cache[key] = None
            else:
                rows, targets, r0 = [], [], 0
                for gi2, gj2, M in lst:
                    M2 = M.reshape(M.shape[0] * M.shape[1], M.shape[2] * M.shape[3])
                    rows.append(M2)
                    odd = (self.basis.g_chg[gi2] - self.basis.g_chg[gi]) % 2 == 1
                    targets.append((r0, r0 + M2.shape[0], gi2, gj2, odd))
                    r0 += M2.shape[0]
                cache[key] = (np.vstack(rows), targets)
        return cache[key]

    def blocks(self, x):
        return [x[self.offsets[i]:self.offsets[i + 1]].reshape(s) for i, s in enumerate(self.shapes)]

    def matvec(self, x, pairs=None):
        t0 = time.time()
        y = np.zeros_like(x)
        xb, yb = self.blocks(x), self.blocks(y)
        for K, X, Y in zip(self.keys, xb, yb):
            for i in range(self.N):
                Y += np.moveaxis(np.tensordot(self.h_group[K[i]], X, axes=([1], [i])), 0, i)
        for (i, j), by_ket in (self.trans.items() if pairs is None else ((p, self.trans[p]) for p in pairs)):
            between = range(i + 1, j)
            order = [i, j] + [a for a in range(self.N) if a not in (i, j)]
            inv = np.argsort(order)
            for K, X in zip(self.keys, xb):
                stacked = self._stacked(i, j, K[i], K[j], by_ket)
                if stacked is None:
                    continue
                P, targets = stacked
                # all transitions of this (pair, ket block) in one product: X with the axes i, j first
                Xt = np.ascontiguousarray(np.transpose(X, order)).reshape(X.shape[i] * X.shape[j], -1)
                Yt = P @ Xt
                odd_between = sum(self.g_odd[K[k]] for k in between) % 2
                rest = [X.shape[a] for a in order[2:]]
                for r0, r1, gi2, gj2, odd in targets:
                    K2 = list(K)
                    K2[i], K2[j] = gi2, gj2
                    k2 = self.key_index.get(tuple(K2))
                    if k2 is None:
                        continue
                    T = Yt[r0:r1].reshape([self.basis.g_size[gi2], self.basis.g_size[gj2]] + rest)
                    if odd and odd_between:
                        yb[k2] -= np.transpose(T, inv)
                    else:
                        yb[k2] += np.transpose(T, inv)
        self.n_matvec += 1
        self.t_matvec += time.time() - t0
        return y

    def diagonal(self):
        d = np.zeros(self.dim)
        db = self.blocks(d)
        for K, D in zip(self.keys, db):
            for i in range(self.N):
                shape = [1] * self.N
                shape[i] = -1
                D += np.diag(self.h_group[K[i]]).reshape(shape)
            for (i, j), by_ket in self.trans.items():
                for gi2, gj2, M in by_ket.get((K[i], K[j]), ()):
                    if gi2 == K[i] and gj2 == K[j]:
                        dm = oe.contract("uvuv->uv", M)
                        shape = [1] * self.N
                        shape[i], shape[j] = dm.shape
                        D += dm.reshape(shape)
        return d

    def davidson(self, n_roots, guess=None, tol=1e-6, max_iter=200, max_size=None, log=print):
        """the lowest n_roots (real part) right eigenpairs, non-symmetric Davidson with the diagonal preconditioner"""
        diag = self.diagonal()
        max_size = max_size or max(8 * n_roots, 40)
        if guess is None:
            guess = []
            for i in np.argsort(diag)[:n_roots]:
                v = np.zeros(self.dim)
                v[i] = 1.0
                guess.append(v)
        # (preallocated subspace: the vectors are not copied when it grows)
        cap = max_size + n_roots
        Vbuf, AVbuf = np.empty((self.dim, cap)), np.empty((self.dim, cap))
        m = 0

        def add(vecs):
            nonlocal m
            for v in vecs:
                for _ in range(2):
                    v = v - Vbuf[:, :m] @ (Vbuf[:, :m].T @ v)
                nv = np.linalg.norm(v)
                if nv > 1e-8 and m < cap:
                    Vbuf[:, m] = v / nv
                    AVbuf[:, m] = self.matvec(Vbuf[:, m])
                    m += 1

        add(guess)
        for it in range(max_iter):
            V, AV = Vbuf[:, :m], AVbuf[:, :m]
            Hs = V.T @ AV
            w, U = np.linalg.eig(Hs)
            order = np.argsort(w.real)
            w, U = w[order][:n_roots].real, U[:, order][:, :n_roots].real
            X = V @ U
            R = AV @ U - X * w
            res = np.linalg.norm(R, axis=0)
            if it % 5 == 0 or np.all(res < tol):
                log(f"  Davidson {it}: E {np.array2string(w, precision=10)} residuals {np.array2string(res, precision=1)} "
                    f"(subspace {V.shape[1]})")
            if np.all(res < tol):
                break
            if m + n_roots > max_size:
                Q = np.linalg.qr(X)[0]
                m = 0
                add(list(Q.T))
            new = []
            for k in range(n_roots):
                if res[k] < tol:
                    continue
                den = diag - w[k]
                den[np.abs(den) < 1e-4] = 1e-4
                new.append(R[:, k] / den)
            add(new)
        else:
            log(f"WARNING: Davidson not converged after {max_iter} iterations")
        X = X / np.linalg.norm(X, axis=0)
        return w, X

    def expectation(self, other_pairs, x, h_local=None):
        """<x|O|x>/<x|x> for an operator given by pair blocks (other_pairs {(i, j): pair_blocks}) and local diagonals"""
        saved, saved_h = self.trans, self.h_group
        try:
            trans = {}
            for (i, j), blocks in other_pairs.items():
                by_ket = {}
                for (gi2, gj2, gi, gj), M in blocks.items():
                    by_ket.setdefault((gi, gj), []).append((gi2, gj2, M.reshape(self.basis.g_size[gi2], self.basis.g_size[gj2],
                                                                                   self.basis.g_size[gi], self.basis.g_size[gj])))
                trans[(i, j)] = by_ket
            self.trans = trans
            self.h_group = h_local if h_local is not None else [np.zeros((n, n)) for n in self.basis.g_size]
            y = self.matvec(x)
        finally:
            self.trans, self.h_group = saved, saved_h
            self.n_matvec -= 1
        return float(x @ y / (x @ x))

    def spin_squared(self, x):
        """<S^2> of x (sum_i S_i^2 + 2 sum_{i<j} S_i . S_j)"""
        sp = spin_pair_blocks(self.basis)
        sp2 = {p: {k: 2 * v for k, v in sp.items()} for p in itertools.combinations(range(self.N), 2)}
        h = []
        for g in range(len(self.basis.groups)):
            s = (self.basis.g_mult[g] - 1) / 2
            h.append(np.diag(s * (s + 1)))
        return self.expectation(sp2, x, h_local=h)
