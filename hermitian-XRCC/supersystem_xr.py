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
Spin-adapted supersystem Hamiltonian of N fragments from monomer and dimer (pair) Hamiltonians (the many-body
expansion of the XR Hamiltonian truncated after the dimers):

    H = sum_f H1(f) + sum_{(i,j)} P_ij

H1(f) is the isolated monomer, P_ij the pair Hamiltonian of fragments i < j minus their isolated monomers (any set of
pairs, the fragments may differ).  For XR[1]/XR[2] every pair has its own S2^-1, i.e. P_ij is the pair's effective
Hamiltonian; the trimer and higher terms are neglected.

Why the spin coupling has to be redone (and why XR_term._evaluate_block cannot be used beyond the dimer): the
spin-adapted two-fragment build gives P_ij in the coupled pair basis |(a b) S_p> of one pair multiplicity S_p, with
the recoupling factor of that S_p (diagrams/coupl_fac.py) already in the matrix elements, and for XR[1]/[2] the S2
inverse taken in that pair-spin block.  In an N-fragment state the pair has no definite spin, and the plain product of
spin-adapted fragment states is not a basis of the total spin S either: for N >= 3 the same fragment states couple to
S in several ways (intermediate spins).  So P_ij is needed for every S_p, and the supersystem basis carries a coupling
path.  Since P_ij is a spin scalar on the pair, its blocks of all S_p determine it completely, also after the S2
inversion (S2 is a pair scalar as well, block diagonal in S_p).

The basis: product states of fragment states, coupled successively |((S_1 S_2) T_2 S_3) T_3 ... S_N) S>, i.e. the
blocks (sector of every fragment, coupling path T_2..T_{N-1}) with the total charge and multiplicity.  With the pair
operator written as

    P_ij = sum_{S_p} sum_{a'b'ab} <(a'b')S_p|P_ij|(ab)S_p> sum_M |(a'b') S_p M><(ab) S_p M|

its matrix elements between coupled supersystem states (spectators equal) are

    <{a'} s' T'|P_ij|{a} s T> = sign * sum_{S_p} F_{S_p}(s' T', s T) <(a'_i a'_j)S_p|P_ij|(a_i a_j)S_p>

with the purely spin-dependent factor F_{S_p} = <Phi_{s'T'}| (sum_M |s'_i s'_j; S_p M><s_i s_j; S_p M|) |Phi_{s T}>,
computed numerically from the spin functions Phi (vectors in the product of the fragment multiplets, M = S).  The
fermionic sign: fragment states are ordered like the fragments, the operator of fragment j passes the fragments k
between i and j, (-1)^(N_k) if it changes the electron number parity.  CG conventions as hummr_dens.recouple.cg
(standard Condon-Shortley, the coupling of fragment A's spin with B's as in the two-fragment build).
"""

import time
import itertools
from functools import lru_cache
from math import factorial, sqrt

import numpy as np


@lru_cache(maxsize=None)
def cg(j1, m1, j2, m2, j, m):
    """<j1/2 m1/2, j2/2 m2/2 | j/2 m/2> (doubled arguments, Condon-Shortley, Racah's formula; the same as
    hummr_dens.recouple.cg)"""
    if m1 + m2 != m or abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        return 0.0
    if (j1 + m1) % 2 or (j2 + m2) % 2 or (j + m) % 2 or (j1 + j2 + j) % 2:
        return 0.0
    if j < abs(j1 - j2) or j > j1 + j2:
        return 0.0
    f = factorial
    a, b, c, d = (j1 + j2 - j) // 2, (j1 - j2 + j) // 2, (-j1 + j2 + j) // 2, (j1 + j2 + j) // 2 + 1
    pre = sqrt((j + 1) * f(a) * f(b) * f(c) / f(d))
    pre *= sqrt(f((j1 + m1) // 2) * f((j1 - m1) // 2) * f((j2 + m2) // 2) * f((j2 - m2) // 2) * f((j + m) // 2)
                * f((j - m) // 2))
    s = 0.0
    for k in range(0, a + 1):
        t = [a - k, (j1 - m1) // 2 - k, (j2 + m2) // 2 - k, (j - j2 + m1) // 2 + k, (j - j1 - m2) // 2 + k]
        if min(t) < 0:
            continue
        s += (-1) ** k / (f(k) * f(t[0]) * f(t[1]) * f(t[2]) * f(t[3]) * f(t[4]))
    return pre * s


def _triangle(a, b, c):
    """doubled spins a, b couple to c"""
    return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


def coupling_paths(tw, target):
    """the successive coupling paths (T_1 = tw_1, T_2, ..., T_N = target) of the doubled spins tw"""
    paths = [(tw[0],)]
    for k, s in enumerate(tw[1:], start=1):
        last = k == len(tw) - 1
        paths = [p + (T,) for p in paths for T in range(abs(p[-1] - s), p[-1] + s + 1, 2)
                 if (not last or T == target)]
    return [p for p in paths if p[-1] == target]


def _m_index(tw, m2):
    return (tw - m2) // 2         # m = S, S-1, ..., -S


@lru_cache(maxsize=4096)
def coupled_spin_functions(tw, target):
    """the spin functions of all coupling paths of the doubled spins tw (tuple) to the doubled spin target, with
    M = S: (paths, array (n_paths, prod(tw + 1)))"""
    paths = coupling_paths(tw, target)
    dims = [t + 1 for t in tw]
    out = np.zeros((len(paths), int(np.prod(dims))))
    for p, path in enumerate(paths):
        # phi[M] over the multiplets of the first k fragments, for every M of the intermediate spin T_k
        phi = {}
        for m in range(-tw[0], tw[0] + 1, 2):
            v = np.zeros(dims[0])
            v[_m_index(tw[0], m)] = 1.0
            phi[m] = v
        for k in range(1, len(tw)):
            T_prev, T, s = path[k - 1], path[k], tw[k]
            Ms = [T] if k == len(tw) - 1 else range(-T, T + 1, 2)
            new = {}
            for M in Ms:
                v = 0.0
                for m in range(-s, s + 1, 2):
                    Mp = M - m
                    if abs(Mp) > T_prev:
                        continue
                    c = cg(T_prev, Mp, s, m, T, M)
                    if c == 0.0:
                        continue
                    e = np.zeros(dims[k])
                    e[_m_index(s, m)] = 1.0
                    v = v + c * np.multiply.outer(phi[Mp], e)
                new[M] = v
            phi = new
        out[p] = np.asarray(phi[target]).reshape(-1)
    return paths, out


@lru_cache(maxsize=None)
def pair_spin_projector(si_b, sj_b, si_k, sj_k, Sp):
    """sum_M |si_b sj_b; Sp M><si_k sj_k; Sp M| (doubled spins) as array (si_b+1, sj_b+1, si_k+1, sj_k+1)"""
    def vecs(a, b):
        out = {}
        for M in range(-Sp, Sp + 1, 2):
            v = np.zeros((a + 1, b + 1))
            for ma in range(-a, a + 1, 2):
                mb = M - ma
                if abs(mb) <= b:
                    v[_m_index(a, ma), _m_index(b, mb)] = cg(a, ma, b, mb, Sp, M)
            out[M] = v
        return out
    vb, vk = vecs(si_b, sj_b), vecs(si_k, sj_k)
    return sum(np.multiply.outer(vb[M], vk[M]) for M in vb)


@lru_cache(maxsize=65536)
def pair_spin_factor(tw_bra, tw_ket, target, i, j, Sp):
    """F_{Sp}(paths of the bra, paths of the ket) of the pair (i, j) (the spins of the other fragments are equal)"""
    _, Pb = coupled_spin_functions(tw_bra, target)
    _, Pk = coupled_spin_functions(tw_ket, target)
    if not (_triangle(tw_bra[i], tw_bra[j], Sp) and _triangle(tw_ket[i], tw_ket[j], Sp)):
        return None
    O = pair_spin_projector(tw_bra[i], tw_bra[j], tw_ket[i], tw_ket[j], Sp)
    N = len(tw_ket)
    phi = Pk.reshape((Pk.shape[0],) + tuple(t + 1 for t in tw_ket))
    # O on the axes i, j of the ket functions, the result in the bra's multiplets
    y = np.tensordot(O, phi, axes=([2, 3], [1 + i, 1 + j]))          # (bi, bj, path, rest...)
    rest = [a for a in range(N) if a not in (i, j)]
    y = np.moveaxis(y, 2, 0)                                           # (path, bi, bj, rest...)
    # back to the fragment order
    axes = [None] * N
    axes[i], axes[j] = 1, 2
    for n, a in enumerate(rest):
        axes[a] = 3 + n
    y = np.transpose(y, [0] + axes).reshape(Pk.shape[0], -1)
    F = Pb @ y.T                                                       # (bra paths, ket paths)
    return F if np.abs(F).max(initial=0.0) > 1e-14 else None


class Fragment:
    """
    a fragment: its sectors [(chg, mult, n)] in the order of its local basis, its isolated monomer Hamiltonian H1
    (local basis, rows bra) and the electron number of its neutral state (only the parity enters, for the
    fermionic signs)
    """

    def __init__(self, sectors, H1, n_elec=0):
        self.sectors = [(int(c), int(m), int(n)) for c, m, n in sectors if n > 0]
        self.slices, o = [], 0
        for c, m, n in sectors:
            if n > 0:
                self.slices.append(slice(o, o + n))
            o += n
        self.dim = o
        self.H1 = np.asarray(H1)
        self.n_elec = int(n_elec)

    def odd(self, s):
        """electron number parity of sector s"""
        return (self.n_elec - self.sectors[s][0]) % 2 == 1


class PairTerm:
    """
    the pair (i, j), i < j: H2_by_mult {pair multiplicity: matrix} in the pair product basis (index a * dim_j + b of
    the local bases of i and j, rows bra, the coupled basis |(a b) S_p> of the two-fragment build; e.g. the H2 of
    get_xr_H / get_leakage_metric_H for target_multiplicity = S_p, also as memory maps) and the changes of the
    fragment-local terms by the partner H1_i, H1_j (H1^(ij) - H1_iso, or None)
    """

    def __init__(self, i, j, H2_by_mult, H1_i=None, H1_j=None):
        if not i < j:
            raise ValueError("pair (i, j) requires i < j (fragment i is A of the two-fragment build)")
        self.i, self.j = i, j
        self.H2_by_mult = H2_by_mult
        self.H1_i, self.H1_j = H1_i, H1_j


def davidson(matvec, diag, n_roots, guess=None, tol=1e-6, max_iter=200, max_size=None, log=print):
    """the lowest n_roots (real part) right eigenpairs of a non-symmetric operator, diagonal preconditioner"""
    dim = len(diag)
    max_size = max_size or max(8 * n_roots, 40)
    if guess is None:
        guess = []
        for i in np.argsort(diag)[:n_roots]:
            v = np.zeros(dim)
            v[i] = 1.0
            guess.append(v)
    cap = max_size + n_roots
    Vbuf, AVbuf = np.empty((dim, cap)), np.empty((dim, cap))
    m = 0

    def add(vecs):
        nonlocal m
        for v in vecs:
            for _ in range(2):
                v = v - Vbuf[:, :m] @ (Vbuf[:, :m].T @ v)
            nv = np.linalg.norm(v)
            if nv > 1e-8 and m < cap:
                Vbuf[:, m] = v / nv
                AVbuf[:, m] = matvec(Vbuf[:, m])
                m += 1

    add(guess)
    n_roots = min(n_roots, m)
    for it in range(max_iter):
        V, AV = Vbuf[:, :m], AVbuf[:, :m]
        w, U = np.linalg.eig(V.T @ AV)
        order = np.argsort(w.real)
        w, U = w[order][:n_roots].real, U[:, order][:, :n_roots].real
        X = V @ U
        R = AV @ U - X * w
        res = np.linalg.norm(R, axis=0)
        if it % 5 == 0 or np.all(res < tol):
            log(f"  Davidson {it}: E {np.array2string(w, precision=10)} residuals {np.array2string(res, precision=1)} "
                f"(subspace {m})")
        if np.all(res < tol) or m == dim:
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
    return w, X / np.linalg.norm(X, axis=0)


class SupersystemXR:
    """
    the spin-adapted N-fragment Hamiltonian (see the module doc) of the fragments [Fragment] and pairs [PairTerm] in
    the space of total charge target_charge and multiplicity target_mult; vectors are the concatenated blocks
    (n_paths, n_1, ..., n_N) of self.keys (sector index per fragment)
    """

    def __init__(self, fragments, pairs, target_charge=0, target_mult=1, thresh=0.0):
        self.frags, self.N = fragments, len(fragments)
        self.target = target_mult - 1
        tw = [[m - 1 for _, m, _ in f.sectors] for f in fragments]
        self.keys, self.paths = [], []
        for K in itertools.product(*[range(len(f.sectors)) for f in fragments]):
            if sum(f.sectors[s][0] for f, s in zip(fragments, K)) != target_charge:
                continue
            spins = tuple(tw[f][s] for f, s in enumerate(K))
            paths = coupling_paths(spins, self.target)
            if paths:
                self.keys.append(K)
                self.paths.append(len(paths))
        self.key_index = {K: n for n, K in enumerate(self.keys)}
        self.shapes = [(P,) + tuple(f.sectors[s][2] for f, s in zip(fragments, K)) for K, P in zip(self.keys, self.paths)]
        self.offsets = np.concatenate([[0], np.cumsum([int(np.prod(s)) for s in self.shapes])]).astype(int)
        self.dim = int(self.offsets[-1])
        # the fragment-local terms: isolated monomer + the changes by the partners, sector-diagonal blocks
        H1 = [np.array(f.H1, dtype=float) for f in fragments]
        for p in pairs:
            if p.H1_i is not None:
                H1[p.i] = H1[p.i] + np.asarray(p.H1_i)
            if p.H1_j is not None:
                H1[p.j] = H1[p.j] + np.asarray(p.H1_j)
        self.h1 = [[H1[f][sl, sl] for sl in frag.slices] for f, frag in enumerate(fragments)]
        # the pair transitions: per pair and ket block, the stacked matrices of all bra blocks (one GEMM)
        self.pairs = pairs
        self.trans = []
        t0 = time.time()
        for p in pairs:
            self.trans.append(self._pair_transitions(p, thresh))
        self.t_setup = time.time() - t0
        self.n_matvec, self.t_matvec = 0, 0.0

    def spins(self, K):
        return tuple(self.frags[f].sectors[s][1] - 1 for f, s in enumerate(K))

    def _pair_transitions(self, p, thresh):
        i, j = p.i, p.j
        fi, fj = self.frags[i], self.frags[j]
        dj = fj.dim
        # the sector blocks of H2 of every pair multiplicity, read once
        sec_blocks = {}

        def H2_block(Sp1, si2, sj2, si, sj):
            key = (Sp1, si2, sj2, si, sj)
            if key not in sec_blocks:
                H2 = p.H2_by_mult[Sp1]
                a2, b2, a, b = fi.slices[si2], fj.slices[sj2], fi.slices[si], fj.slices[sj]
                rows = (np.arange(a2.start, a2.stop)[:, None] * dj + np.arange(b2.start, b2.stop)[None, :]).ravel()
                cols = (np.arange(a.start, a.stop)[:, None] * dj + np.arange(b.start, b.stop)[None, :]).ravel()
                sec_blocks[key] = np.asarray(H2[np.ix_(rows, cols)] if not isinstance(H2, np.memmap)
                                             else np.asarray(H2[rows])[:, cols])
            return sec_blocks[key]

        by_ket = {}
        for n, K in enumerate(self.keys):
            targets, mats = [], []
            for si2, sj2 in itertools.product(range(len(fi.sectors)), range(len(fj.sectors))):
                K2 = list(K)
                K2[i], K2[j] = si2, sj2
                m = self.key_index.get(tuple(K2))
                if m is None:
                    continue
                tb, tk = self.spins(K2), self.spins(K)
                G = None
                for Sp1 in p.H2_by_mult:
                    F = pair_spin_factor(tb, tk, self.target, i, j, Sp1 - 1)
                    if F is None:
                        continue
                    B = H2_block(Sp1, si2, sj2, K[i], K[j])
                    term = np.kron(F, B)
                    G = term if G is None else G + term
                if G is None or np.abs(G).max(initial=0.0) <= thresh:
                    continue
                odd = fi.odd(si2) != fi.odd(K[i])
                targets.append((m, G.shape[0], odd))
                mats.append(G)
            if mats:
                by_ket[n] = (np.vstack(mats), targets)
        return by_ket

    def blocks(self, x):
        return [x[self.offsets[n]:self.offsets[n + 1]].reshape(s) for n, s in enumerate(self.shapes)]

    def matvec(self, x):
        t0 = time.time()
        y = np.zeros_like(x)
        xb, yb = self.blocks(x), self.blocks(y)
        for K, X, Y in zip(self.keys, xb, yb):
            for f in range(self.N):
                Y += np.moveaxis(np.tensordot(self.h1[f][K[f]], X, axes=([1], [1 + f])), 0, 1 + f)
        for p, by_ket in zip(self.pairs, self.trans):
            i, j = p.i, p.j
            order = [0, 1 + i, 1 + j] + [1 + a for a in range(self.N) if a not in (i, j)]
            inv = np.argsort(order)
            for n, (G, targets) in by_ket.items():
                K, X = self.keys[n], xb[n]
                Xt = np.ascontiguousarray(np.transpose(X, order)).reshape(X.shape[0] * X.shape[1 + i] * X.shape[1 + j], -1)
                Yt = G @ Xt
                odd_between = sum(self.frags[k].odd(K[k]) for k in range(i + 1, j)) % 2 == 1
                rest = [X.shape[a] for a in order[3:]]
                r0 = 0
                for m, rows, odd in targets:
                    s = self.shapes[m]
                    T = Yt[r0:r0 + rows].reshape([s[0], s[1 + i], s[1 + j]] + rest)
                    r0 += rows
                    if odd and odd_between:
                        yb[m] -= np.transpose(T, inv)
                    else:
                        yb[m] += np.transpose(T, inv)
        self.n_matvec += 1
        self.t_matvec += time.time() - t0
        return y

    def diagonal(self):
        d = np.zeros(self.dim)
        db = self.blocks(d)
        for n, (K, D) in enumerate(zip(self.keys, db)):
            for f in range(self.N):
                shape = [1] * (self.N + 1)
                shape[1 + f] = -1
                D += np.diag(self.h1[f][K[f]]).reshape(shape)
            for p, by_ket in zip(self.pairs, self.trans):
                if n not in by_ket:
                    continue
                G, targets = by_ket[n]
                r0 = 0
                for m, rows, _ in targets:
                    if m == n:
                        dg = np.diag(G[r0:r0 + rows]).reshape(D.shape[0], D.shape[1 + p.i], D.shape[1 + p.j])
                        shape = [1] * (self.N + 1)
                        shape[0], shape[1 + p.i], shape[1 + p.j] = dg.shape
                        D += dg.reshape(shape)
                    r0 += rows
        return d

    def dense(self):
        """the full matrix (small systems, tests)"""
        out = np.empty((self.dim, self.dim))
        e = np.zeros(self.dim)
        for k in range(self.dim):
            e[k] = 1.0
            out[:, k] = self.matvec(e)
            e[k] = 0.0
        return out

    def davidson(self, n_roots, **kw):
        return davidson(self.matvec, self.diagonal(), n_roots, **kw)

    def describe(self):
        return (f"{self.N} fragments, {len(self.pairs)} pairs, {self.dim} spin-coupled product states in {len(self.keys)} "
                f"blocks (multiplicity {self.target + 1}), transitions {sum(len(t) for t in self.trans)} "
                f"({sum(G.nbytes for t in self.trans for G, _ in t.values()) / 1e9:.2f} GB), setup {self.t_setup:.1f} s")
