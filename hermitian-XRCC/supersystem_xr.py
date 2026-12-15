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

import os
import sys
import mmap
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


# tall-skinny linear algebra of the Davidson vectors (dim x few columns): MKL's dgemm is slow for the reduction over
# a huge dimension (A^T B, K = dim: a few GFLOP/s), so the rows are split over a thread pool with thread-local
# single-threaded MKL and chunks of TS_CHUNK rows (near the memory bandwidth); numpy fallback without MKL
_TS = {"pid": None, "n": 0, "pool": None, "gemm": False}
TS_CHUNK = 16384
TS_MIN = 1 << 16          # (rows: shorter matrices with plain numpy)


def _ts():
    if _TS["gemm"] is False:
        try:
            import ctypes
            mkl = ctypes.CDLL("libmkl_rt.so.2")
            g = mkl.cblas_dgemm
            I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
            g.argtypes = [I, I, I, I, I, I, D, P, I, P, I, D, P, I]
            g.restype = None
            _TS["gemm"], _TS["local"] = g, lambda: mkl.MKL_Set_Num_Threads_Local(ctypes.c_int(1))
        except (OSError, AttributeError):
            _TS["gemm"] = None
    n = int(os.environ.get("XR_SS_TR_THREADS") or SupersystemXR._tr_threads_default
            or os.environ.get("OMP_NUM_THREADS") or 1)
    if _TS["pid"] != os.getpid() or _TS["n"] != n:
        from concurrent.futures import ThreadPoolExecutor
        old = _TS["pool"] if _TS["pid"] == os.getpid() else None
        if old is not None:
            old.shutdown(wait=True)
        init = _TS.get("local") if _TS["gemm"] else None
        _TS.update(pid=os.getpid(), n=n, pool=ThreadPoolExecutor(n, initializer=init) if n > 1 else None)
    return _TS


def _blas2d(*arrs):
    return all(x.dtype == np.float64 and x.ndim == 2 and x.strides[1] == 8 and x.strides[0] % 8 == 0
               and x.strides[0] // 8 >= max(x.shape[1], 1) for x in arrs)


def _rows(fn, n_rows):
    """fn(a, b) for row ranges covering [0, n_rows), in the threads of the pool; returns the list of results"""
    ts = _ts()
    if ts["pool"] is None or n_rows < TS_MIN:
        return [fn(0, n_rows)]
    e = [int(x) for x in np.linspace(0, n_rows, ts["n"] + 1)]
    return list(ts["pool"].map(lambda j: fn(e[j], e[j + 1]), range(ts["n"])))


def ts_tdot(A, B):
    """A^T B, A (dim, p), B (dim, q) (row strides arbitrary, unit column stride)"""
    ts = _ts()
    p, q = A.shape[1], B.shape[1]
    if not ts["gemm"] or ts["pool"] is None or A.shape[0] < TS_MIN or p == 0 or q == 0 or not _blas2d(A, B):
        return A.T @ B
    g, la, lb = ts["gemm"], A.strides[0] // 8, B.strides[0] // 8
    pa, pb = A.ctypes.data, B.ctypes.data

    def part(a, b):
        out = np.zeros((p, q))
        for c in range(a, b, TS_CHUNK):
            n = min(TS_CHUNK, b - c)
            g(101, 112, 111, p, q, n, 1.0, pa + 8 * c * la, la, pb + 8 * c * lb, lb, 1.0, out.ctypes.data, q)
        return out
    return np.sum(_rows(part, A.shape[0]), axis=0)


def ts_mm(A, C, out=None, alpha=1.0, beta=0.0):
    """out = alpha A C + beta out, A (dim, p), C (p, q) small; out (dim, q) new if None"""
    C = np.ascontiguousarray(C, dtype=float)
    p, q = C.shape
    if out is None:
        out, beta = np.empty((A.shape[0], q)), 0.0
    ts = _ts()
    if not ts["gemm"] or ts["pool"] is None or A.shape[0] < TS_MIN or p == 0 or q == 0 or not _blas2d(A, out):
        if p == 0:
            out *= beta
        elif beta == 0.0:
            np.matmul(A, C, out=out) if out.flags.c_contiguous else out.__setitem__(slice(None), A @ C)
            if alpha != 1.0:
                out *= alpha
        else:
            out *= beta
            out += alpha * (A @ C)
        return out
    g, la, lo, pa, po = ts["gemm"], A.strides[0] // 8, out.strides[0] // 8, A.ctypes.data, out.ctypes.data

    def part(a, b):
        for c in range(a, b, TS_CHUNK):
            n = min(TS_CHUNK, b - c)
            g(101, 111, 111, n, q, p, alpha, pa + 8 * c * la, la, C.ctypes.data, q, beta, po + 8 * c * lo, lo)
    _rows(part, A.shape[0])
    return out


def ts_copy(dst, src):
    def part(a, b):
        np.copyto(dst[a:b], src[a:b])
    _rows(part, dst.shape[0])


def davidson(matvec, diag, n_roots, guess=None, tol=1e-6, max_iter=200, max_size=None, log=print, matmat=None,
             e_tol=None, res_loose=1e-4, n_keep=None):
    """the lowest n_roots (real part) right eigenpairs of a non-symmetric operator, diagonal preconditioner;
    matmat(V) (dim x k) -> A V: the new vectors of an iteration in one call (else matvec per vector).
    Block orthogonalization (two GEMM passes against the subspace, then within the block), the projected matrix
    updated with the new columns/rows only, thick restart to n_keep (default 2 n_roots) Ritz vectors without new
    operator products (A V of the restart vectors from A V and the subspace coefficients).  Converged when all
    residuals < tol, or (e_tol given) when the energies changed by less than e_tol and all residuals < res_loose.
    The vector algebra in the row-parallel tall-skinny kernels (ts_*)."""
    dim = len(diag)
    diag = np.ascontiguousarray(diag, dtype=float)
    max_size = max_size or max(8 * n_roots, 40)
    n_keep = min(n_keep or 2 * n_roots, max_size - n_roots)
    if guess is None:
        guess = np.zeros((dim, n_roots))
        for c, i in enumerate(np.argsort(diag)[:n_roots]):
            guess[i, c] = 1.0
    else:
        guess = np.column_stack(list(guess)) if not isinstance(guess, np.ndarray) or guess.ndim == 1 \
            else np.array(guess, dtype=float)
    cap = max_size + n_roots
    Vbuf, AVbuf = np.empty((dim, cap)), np.empty((dim, cap))
    Hs = np.zeros((cap, cap))
    m = 0
    stats = {"products": 0, "t_ops": 0.0, "t_alg": 0.0}

    def orthonormalize(W):
        # W (dim, k): normalized, against V[:, :m] (two passes), then within the block (eigenvectors of the Gram
        # matrix); returns a new array
        nrm = np.sqrt(np.maximum(np.diag(ts_tdot(W, W)), 0.0))
        ok = nrm > 1e-300
        W = ts_mm(W, np.diag(1.0 / np.where(ok, nrm, 1.0))[:, ok])
        for _ in range(2):
            if m:
                ts_mm(Vbuf[:, :m], ts_tdot(Vbuf[:, :m], W), out=W, alpha=-1.0, beta=1.0)
            s, U = np.linalg.eigh(ts_tdot(W, W))
            keep = s > 1e-14
            if not keep.any():
                return W[:, :0]
            W = ts_mm(W, U[:, keep] / np.sqrt(s[keep]))
        return W

    def add(W):
        nonlocal m
        t0 = time.time()
        W = orthonormalize(W)
        k = min(W.shape[1], cap - m)
        if k == 0:
            return
        m0, m1 = m, m + k
        ts_copy(Vbuf[:, m0:m1], W[:, :k])
        del W
        stats["t_alg"] += time.time() - t0
        t0 = time.time()
        if matmat is not None:
            AW = matmat(Vbuf[:, m0:m1])
            t1 = time.time()
            ts_copy(AVbuf[:, m0:m1], AW)
            del AW
            stats["t_alg"] += time.time() - t1
            t0 += time.time() - t1
        else:
            for c in range(m0, m1):
                AVbuf[:, c] = matvec(Vbuf[:, c])
        stats["products"] += k
        stats["t_ops"] += time.time() - t0
        t0 = time.time()
        Hs[:m1, m0:m1] = ts_tdot(Vbuf[:, :m1], AVbuf[:, m0:m1])
        if m0:
            Hs[m0:m1, :m0] = ts_tdot(Vbuf[:, m0:m1], AVbuf[:, :m0])
        m = m1
        stats["t_alg"] += time.time() - t0

    add(guess)
    del guess
    n_roots = min(n_roots, m)
    w_old = None
    for it in range(max_iter):
        t0 = time.time()
        w_all, U_all = np.linalg.eig(Hs[:m, :m])
        order = np.argsort(w_all.real)
        w, U = w_all[order][:n_roots].real, U_all[:, order][:, :n_roots].real
        U = U / np.linalg.norm(U, axis=0)
        V, AV = Vbuf[:, :m], AVbuf[:, :m]
        # residuals R = A V U - V U w (the Ritz vectors themselves are not needed)
        R = ts_mm(AV, U)
        ts_mm(V, U * w, out=R, alpha=-1.0, beta=1.0)
        res = np.sqrt(np.maximum(np.diag(ts_tdot(R, R)), 0.0))
        dE = np.inf if w_old is None else float(np.max(np.abs(w - w_old)))
        w_old = w
        done = np.all(res < tol) or (e_tol is not None and dE < e_tol and np.all(res < res_loose)) or m == dim
        stats["t_alg"] += time.time() - t0
        if it % 5 == 0 or done:
            log(f"  Davidson {it}: E {np.array2string(w, precision=10)} residuals {np.array2string(res, precision=1)} "
                f"(subspace {m}, dE {dE:.1e})")
        if done:
            break
        t0 = time.time()
        # the correction vectors of the unconverged roots (preconditioned residuals)
        act = [k for k in range(n_roots) if res[k] >= tol]
        T = np.empty((dim, len(act)))
        wa = w[act]

        def precond(a, b):
            den = diag[a:b, None] - wa[None, :]
            den[np.abs(den) < 1e-4] = 1e-4
            np.divide(R[a:b, act], den, out=T[a:b])
        _rows(precond, dim)
        del R
        if m + len(act) > cap:
            # thick restart: the n_keep lowest Ritz vectors (orthonormalized in the subspace coordinates)
            Uk = U_all[:, order][:, :n_keep].real
            Q, _ = np.linalg.qr(Uk)
            k = Q.shape[1]
            for buf in (Vbuf, AVbuf):
                Bn = ts_mm(buf[:, :m], Q)
                ts_copy(buf[:, :k], Bn)
                del Bn
            Hn = Q.T @ Hs[:m, :m] @ Q
            Hs[:] = 0.0
            Hs[:k, :k] = Hn
            m = k
        stats["t_alg"] += time.time() - t0
        add(T)
        del T
    else:
        log(f"WARNING: Davidson not converged after {max_iter} iterations")
    log(f"  Davidson: {it + 1} iterations, {stats['products']} operator products {stats['t_ops']:.1f} s, "
        f"vector algebra {stats['t_alg']:.1f} s")
    w_all, U_all = np.linalg.eig(Hs[:m, :m])
    order = np.argsort(w_all.real)
    w, U = w_all[order][:n_roots].real, U_all[:, order][:, :n_roots].real
    X = ts_mm(Vbuf[:, :m], U)
    return w, X / np.sqrt(np.diag(ts_tdot(X, X)))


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
        self._prof = [0.0, 0.0, 0.0, 0.0]    # _apply: transpose in, GEMM, transpose out (s), GEMM flops
        self._all_units = [u for _, u in self._units()]
        self._pool = None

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

    # ------------------------------------------------------------------------------------------------------------
    # the operator: units of work (the local terms of a block, the transitions of one pair from one ket block),
    # applied to several vectors at once (an extra last axis); optionally in forked worker processes
    # ------------------------------------------------------------------------------------------------------------

    def _units(self):
        """[(cost, unit)]: ("h1", n) the fragment-local terms of block n, ("pair", p, n) the transitions of pair p
        from ket block n; cost ~ flops per vector"""
        units = []
        for n, s in enumerate(self.shapes):
            size = int(np.prod(s))
            units.append((size * sum(s[1:]), ("h1", n)))
        for q, by_ket in enumerate(self.trans):
            for n, (G, _) in by_ket.items():
                units.append((G.shape[0] * int(np.prod(self.shapes[n])), ("pair", q, n)))
        return units

    _tr = {"pid": None, "pool": None, "n": 1}

    @classmethod
    def _tr_pool(cls):
        """the thread pool of the transposes of this process (XR_SS_TR_THREADS, default: the OpenMP threads; numpy's
        copies and additions release the GIL), created lazily per process (forked workers have their own)"""
        if cls._tr["pid"] != os.getpid():
            n = int(os.environ.get("XR_SS_TR_THREADS") or cls._tr_threads_default
                    or os.environ.get("OMP_NUM_THREADS") or 1)
            from concurrent.futures import ThreadPoolExecutor
            cls._tr.update(pid=os.getpid(), n=n, pool=ThreadPoolExecutor(n) if n > 1 else None)
        return cls._tr

    _tr_threads_default = None
    TR_MIN = 1 << 20      # (elements: smaller arrays in one thread)

    @classmethod
    def _par(cls, dst, src, op):
        """dst = src (op "copy"), dst += src ("add") or dst -= src ("sub"), src a (transposed) view of dst's shape;
        in chunks along the longest axis (without the last) in the threads of _tr_pool"""
        tr = cls._tr_pool()
        if tr["pool"] is None or dst.size < cls.TR_MIN or dst.ndim < 2:
            chunks = [slice(None)]
            ax = 0
        else:
            ax = int(np.argmax(dst.shape[:-1]))
            L = dst.shape[ax]
            nc = min(tr["n"], L)
            b = np.linspace(0, L, nc + 1).astype(int)
            chunks = [slice(b[c], b[c + 1]) for c in range(nc)]

        def job(sl):
            idx = (slice(None),) * ax + (sl,)
            d, s_ = dst[idx], (src[idx] if src is not None else None)
            if op == "zero":
                d[...] = 0.0
            elif op == "copy":
                np.copyto(d, s_)
            elif op == "add":
                np.add(d, s_, out=d)
            else:
                np.subtract(d, s_, out=d)
        if len(chunks) == 1:
            job(chunks[0])
        else:
            list(tr["pool"].map(job, chunks))

    def _apply(self, units, X, Y):
        """Y += H X for the given units; X, Y (dim, k), C order"""
        k = X.shape[1]
        N = self.N
        for unit in units:
            if unit[0] == "h1":
                n = unit[1]
                K, s = self.keys[n], self.shapes[n]
                Xb = X[self.offsets[n]:self.offsets[n + 1]].reshape(s + (k,))
                Yb = Y[self.offsets[n]:self.offsets[n + 1]].reshape(s + (k,))
                for f in range(N):
                    Yb += np.moveaxis(np.tensordot(self.h1[f][K[f]], Xb, axes=([1], [1 + f])), 0, 1 + f)
                continue
            _, q, n = unit
            p = self.pairs[q]
            G, targets = self.trans[q][n]
            i, j = p.i, p.j
            K, s_n = self.keys[n], self.shapes[n]
            Xb = X[self.offsets[n]:self.offsets[n + 1]].reshape(s_n + (k,))
            order = [0, 1 + i, 1 + j] + [1 + a for a in range(N) if a not in (i, j)] + [N + 1]
            inv = np.argsort(order)
            t0 = time.perf_counter()
            Xv = np.transpose(Xb, order)
            Xt = np.empty(Xv.shape)
            self._par(Xt, Xv, "copy")
            Xt = Xt.reshape(s_n[0] * s_n[1 + i] * s_n[1 + j], -1)
            t1 = time.perf_counter()
            Yt = G @ Xt
            t2 = time.perf_counter()
            prof = self._prof
            prof[0] += t1 - t0
            prof[1] += t2 - t1
            prof[3] += 2.0 * G.shape[0] * G.shape[1] * Xt.shape[1]
            odd_between = sum(self.frags[a].odd(K[a]) for a in range(i + 1, j)) % 2 == 1
            rest = [Xb.shape[a] for a in order[3:]]      # (the spectators and the vector axis)
            r0 = 0
            for m, rows, odd in targets:
                s = self.shapes[m]
                T = Yt[r0:r0 + rows].reshape([s[0], s[1 + i], s[1 + j]] + rest)
                r0 += rows
                Ym = Y[self.offsets[m]:self.offsets[m + 1]].reshape(s + (k,))
                self._par(Ym, np.transpose(T, inv), "sub" if odd and odd_between else "add")
            prof[2] += time.perf_counter() - t2

    def matmat(self, V):
        """H V for V (dim, k)"""
        t0 = time.time()
        V = np.asarray(V)
        k = V.shape[1]
        if self._pool is not None:
            Y = self._pool_matmat(V)
        else:
            X = np.ascontiguousarray(V)
            Y = np.zeros((self.dim, k))
            self._apply(self._all_units, X, Y)
        self.n_matvec += k
        self.t_matvec += time.time() - t0
        return Y

    def matvec(self, x):
        return self.matmat(np.asarray(x)[:, None])[:, 0]

    def start_workers(self, W, threads=None, kmax=8, log=print):
        """W forked worker processes (W - 1 children + this process) for matmat, each with threads OpenMP/BLAS
        threads (default OMP_NUM_THREADS // W) on its own block of cores; the units are distributed statically by
        their cost (largest first, to the least loaded worker); the vectors and the partial results are exchanged
        in anonymous shared memory (kmax vectors per round: X, and one partial H X per worker); the transitions
        are shared copy-on-write"""
        self.stop_workers()
        if W <= 1:
            return
        import bridge_parallel as bp
        T = int(threads or max(1, int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1) // W))
        units = sorted(self._units(), key=lambda t: -t[0])
        load, mine = [0.0] * W, [[] for _ in range(W)]
        for cost, unit in units:
            w = int(np.argmin(load))
            load[w] += cost
            mine[w].append(unit)
        nbytes = self.dim * kmax * 8
        shm = mmap.mmap(-1, nbytes * (W + 1))
        dim = self.dim

        def view(slot, k):
            # slot 0: X, slot 1 + w: the partial H X of worker w; (dim, k) C-contiguous for every k <= kmax
            return np.frombuffer(shm, dtype=np.float64, count=dim * k, offset=nbytes * slot).reshape(dim, k)
        sys.stdout.flush(); sys.stderr.flush()
        pipes, pids = [], []
        for w in range(1, W):
            r_cmd, w_cmd = os.pipe()
            r_ack, w_ack = os.pipe()
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    os.close(w_cmd); os.close(r_ack)
                    for fd in [q for pr in pipes for q in pr]:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    bp._pin(w, T, W, all_threads=False)
                    bp._set_threads(T, child=True)
                    SupersystemXR._tr_threads_default = T
                    while True:
                        msg = os.read(r_cmd, 8)
                        if len(msg) < 8:
                            break
                        k = int.from_bytes(msg, "little")
                        if k == 0:
                            break
                        Xk, Yw = view(0, k), view(1 + w, k)
                        self._par(Yw, None, "zero")
                        self._apply(mine[w], Xk, Yw)
                        os.write(w_ack, b"1")
                    code = 0
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    sys.stderr.flush()
                finally:
                    os._exit(code)
            os.close(r_cmd); os.close(w_ack)
            pipes.append((w_cmd, r_ack))
            pids.append(pid)
        T_old = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)
        bp._set_threads(T)
        pinned = bp._pin(0, T, W, all_threads=True)
        SupersystemXR._tr_threads_default = T
        SupersystemXR._tr["pid"] = None
        self._pool = {"W": W, "T": T, "T_old": T_old, "pinned": pinned, "shm": shm, "view": view, "kmax": kmax,
                      "pipes": pipes, "pids": pids, "mine": mine, "load": load}
        log(f"supersystem matmat: {W} workers x {T} threads, {len(units)} units, relative loads "
            f"{np.array2string(np.array(load) / max(load), precision=3)}, shared buffers {nbytes * (W + 1) / 1e9:.2f} GB")

    def _pool_matmat(self, V):
        P = self._pool
        W, kmax = P["W"], P["kmax"]
        k_all = V.shape[1]
        Y = np.empty((self.dim, k_all))
        for c0 in range(0, k_all, kmax):
            k = min(kmax, k_all - c0)
            view = P["view"]
            Xk, Y0 = view(0, k), view(1, k)
            self._par(Xk, V[:, c0:c0 + k], "copy")
            for w_cmd, _ in P["pipes"]:
                os.write(w_cmd, int(k).to_bytes(8, "little"))
            self._par(Y0, None, "zero")
            self._apply(P["mine"][0], Xk, Y0)
            Yc = Y[:, c0:c0 + k]
            self._par(Yc, Y0, "copy")
            for w, (_, r_ack) in enumerate(P["pipes"], start=1):
                if os.read(r_ack, 1) != b"1":
                    raise RuntimeError(f"supersystem matmat: worker {w} failed")
                self._par(Yc, view(1 + w, k), "add")
        return Y

    def stop_workers(self):
        P = getattr(self, "_pool", None)
        self._pool = None
        if P is None:
            return
        import bridge_parallel as bp
        for w_cmd, r_ack in P["pipes"]:
            try:
                os.write(w_cmd, (0).to_bytes(8, "little"))
                os.close(w_cmd); os.close(r_ack)
            except OSError:
                pass
        for pid in P["pids"]:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
        bp._set_threads(P["T_old"])
        bp._unpin(P["pinned"])
        SupersystemXR._tr_threads_default = None
        SupersystemXR._tr["pid"] = None
        shm = P.pop("shm")
        P.clear()                  # (the numpy views of the buffer first)
        try:
            shm.close()
        except BufferError:        # (a view still alive elsewhere: freed with it)
            pass

    def __del__(self):
        try:
            self.stop_workers()
        except Exception:
            pass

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
        return davidson(self.matvec, self.diagonal(), n_roots, matmat=self.matmat, **kw)

    def describe(self):
        return (f"{self.N} fragments, {len(self.pairs)} pairs, {self.dim} spin-coupled product states in {len(self.keys)} "
                f"blocks (multiplicity {self.target + 1}), transitions {sum(len(t) for t in self.trans)} "
                f"({sum(G.nbytes for t in self.trans for G, _ in t.values()) / 1e9:.2f} GB), setup {self.t_setup:.1f} s")
