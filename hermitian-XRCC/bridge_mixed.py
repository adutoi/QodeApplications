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
The terms of H with legs on the strong and on the weak orbitals (option B of the exact-bridge ansatz, K strong pairs).

A term (with k weak overlap factors of (1/k!) :X^k:, X = sum_i sigma_i sum_spin (a+_{A i} a~_{B i} + a+_{B i} a~_{A i}),
and the H legs, normal-ordered without contractions; the contractions of an overlap annihilator with an H creator, the
delta terms, move that creator to the paired orbital of the other fragment with the weight sigma) is a product of
spin-orbital legs.  Reordered into (bridge legs)(weak A legs)(weak B legs), each block normal-ordered (sign of the
permutation), its matrix element between the states (bridge creators)(weak A)(weak B)|vac> is

    (-1)^{p_w n(b')} (-1)^{p_B N(w'_A)} <b|T_B X_b|b'> <w_A|X_A|w'_A> <w_B|X_B|w'_B>      (p: parities of the blocks)

with M-resolved elements: the bridge from its determinant matrices (bridge_tables.py), the weak fragments from hummr's
reduced densities of the active orbitals (all paths, restr 0) by spin_tensors.decompose and Wigner-Eckart (strings with
more creators than annihilators by their adjoint).  The product states are summed over their M components (CG).

Evaluation (MixedEvaluator): the spin, M and bridge algebra only gives scalar coefficients of the density paths; the
integrals and overlap weights of all topologies with the same weak leg kinds are combined with them into effective
tensors and contracted once per pair of density paths, either with both layout densities open or, for a large
density, with its H slots contracted with the integrals inside hummr (contract_density_sector).
"""

import itertools
import time
from collections import OrderedDict
from functools import lru_cache
import numpy as np
import opt_einsum as oe

from hummr_dens import fast_np
from scipy.linalg.blas import dgemm as _dgemm


class ByteLRU(object):
    """dict-like cache of arrays with a total size limit (least recently used entries dropped)"""
    def __init__(self, max_bytes):
        self.max_bytes, self.bytes, self.data = max_bytes, 0, OrderedDict()
        self.hits = self.stored = self.dropped = self.too_large = 0
    def get(self, key, make):
        if key in self.data:
            self.data.move_to_end(key)
            self.hits += 1
            return self.data[key]
        value = make()
        size = self._size(value)
        if size <= self.max_bytes:
            self.data[key] = value
            self.bytes += size
            self.stored += 1
            while self.bytes > self.max_bytes:
                _, old = self.data.popitem(last=False)
                self.bytes -= self._size(old)
                self.dropped += 1
        else:
            self.too_large += 1
        return value
    def summary(self):
        return (f"{self.hits} hits, {self.stored} stored, {self.dropped} dropped, {self.too_large} too large; "
                f"{len(self.data)} kept, {self.bytes / 1e9:.2f} GB (limit {self.max_bytes / 1e9:.2f} GB)")
    @staticmethod
    def _size(value):
        if value is None:
            return 0
        return sum(v.nbytes for v in value.values()) if isinstance(value, dict) else value.nbytes
from spin_tensors import cg2, decompose, _adjoint_leg
from bridge_tables import occupation

# spin-orbital legs as spherical legs: c_alpha = c_{+1/2}, c_beta = c_{-1/2}, a_alpha = -at_{-1/2}, a_beta = at_{+1/2}
SPHERICAL = {("c", 0): (1, 1.0), ("c", 1): (-1, 1.0), ("a", 0): (-1, -1.0), ("a", 1): (1, 1.0)}


@lru_cache(maxsize=None)
def _decomposition(n_c, n_a, m2s):
    """{(rank2, path): coefficient} of the product of spherical legs (layout order) in the tensors of the type"""
    Q2 = sum(m2s)
    out = {}
    for path, c in decompose({tuple(m2s): 1.0}, n_c, n_a, 0, Q2).items():
        out[path[1][-1] if path[1] else 0, path] = c
    return out


class WeakOperators(object):
    """M-resolved matrix elements of normal-ordered spin-orbital strings between the weak basis vectors of one fragment"""
    def __init__(self, fragment, basis, n_val, cache_bytes=2 * 2**30):
        self.fragment, self.basis, self.n_val = fragment, basis, n_val
        self._reduced = ByteLRU(cache_bytes)
    def vectors(self, sector):
        return self.basis.basis[sector[0]][sector[1]]
    def reduced(self, n_c, n_a, bra_sector, ket_sector, cache=True, n_w=None):
        """{path: rho (bra, ket, active orbitals in layout order)} in the CG convention, lowering types (n_a >= n_c);
        n_w: only the first n_w (weak) orbitals on every slot (the elements with a strong orbital vanish between weak
        states), formed by hummr without the others (XR_MIXED_WEAK_SLOTS=0: all orbitals)"""
        n_act = self.fragment.n_act
        if n_w is not None and (n_w >= n_act or not WEAK_SLOTS):
            n_w = None
        def make():
            from hummr_dens.pybind_interface import cg_factor
            nb, nk = len(self.vectors(bra_sector)), len(self.vectors(ket_sector))
            slots = None if n_w is None else [list(range(n_w))] * (n_c + n_a)
            # (XR_BRIDGE_MEMDEBUG: the RSS rise of the hummr call per type, and the largest bra x ket of the type)
            with _section(f"hummr density_sector n_c {n_c} n_a {n_a}"):
                vb, vk = list(self.vectors(bra_sector)), list(self.vectors(ket_sector))
                dens = self.fragment.density_sector(n_c, n_a, 0, bra_sector, ket_sector, vb, vk) if slots is None \
                    else self.fragment.density_sector(n_c, n_a, 0, bra_sector, ket_sector, vb, vk, slot_orbitals=slots)
            if MEMDEBUG:
                v = _mem_sizes.setdefault((n_c, n_a), [0, 0, 0])
                v[0] = max(v[0], nb * nk); v[1] = max(v[1], sum(np.asarray(r).nbytes for r in dens.values()))
                v[2] += 1
            # (the CG factor divided out in place, channel by channel: before, a divided copy of all channels was
            #  made while hummr's arrays were alive, twice the density at the peak; the arrays are fresh from hummr,
            #  NumPy-owned or, packed, owned by a capsule)
            out = {}
            for channel in list(dens):
                rho = np.asarray(dens.pop(channel))
                cg = cg_factor(channel)
                if rho.flags.writeable:
                    np.divide(rho, cg, out=rho)
                else:
                    rho = rho / cg
                out[channel[4]] = rho
            return out
        key = (n_c, n_a, bra_sector, ket_sector) + (() if n_w is None else (n_w,))
        return self._reduced.get(key, make) if cache else make()
    def element(self, legs, bra_sector, ket_sector, M2b, M2k):
        """<w_bra S M2b/2| prod legs |w_ket S' M2k/2> (bra, ket, active orbital of every leg), legs [(kind, spin)] in
        layout order (all c before all a)"""
        n_c = sum(1 for k, _ in legs if k == "c"); n_a = len(legs) - n_c
        if not legs:
            # no operator on this fragment: the overlap of the (orthonormal) weak basis vectors
            nb = len(self.vectors(bra_sector))
            same = bra_sector == ket_sector and M2b == M2k and abs(M2b) <= bra_sector[1] - 1
            return np.eye(nb) if same else np.zeros((nb, len(self.vectors(ket_sector))))
        if n_c <= n_a:
            return self._lowering([SPHERICAL[l] for l in legs], n_c, n_a, bra_sector, ket_sector, M2b, M2k)
        # more creators: <b|X|k> = <k|X^+|b>, X^+ = the adjoint legs in reversed order (again c's before a's)
        sph = [SPHERICAL[l] for l in legs]
        kinds = [k for k, _ in legs]
        adj, phase = [], 1.0
        for (m2, ph), kind in zip(reversed(sph), reversed(kinds)):
            p, _, m2_new = _adjoint_leg(kind, m2)
            adj.append((m2_new, 1.0)); phase *= p * ph
        X = self._lowering(adj, n_a, n_c, ket_sector, bra_sector, M2k, M2b)
        L = len(legs)
        return phase * X.transpose([1, 0] + [2 + (L - 1 - j) for j in range(L)])
    def _lowering(self, sph, n_c, n_a, bra_sector, ket_sector, M2b, M2k):
        m2s = tuple(m for m, _ in sph)
        phase = np.prod([p for _, p in sph]) if sph else 1.0
        Q2 = sum(m2s)
        S2b, S2k = bra_sector[1] - 1, ket_sector[1] - 1
        nb, nk = len(self.vectors(bra_sector)), len(self.vectors(ket_sector))
        n_act = self.fragment.n_act
        out = np.zeros((nb, nk) + (n_act,) * len(sph))
        if M2b != M2k + Q2 or abs(M2b) > S2b or abs(M2k) > S2k:
            return out
        # (zero without hummr if the annihilators empty the ket or the creators overfill: hummr does not handle these)
        N_ket = self.n_val - ket_sector[0]
        if N_ket < n_a or N_ket - n_a + n_c > 2 * n_act:
            return out
        red = self.reduced(n_c, n_a, bra_sector, ket_sector)
        for (K2, path), c in _decomposition(n_c, n_a, m2s).items():
            cg = cg2(S2k, M2k, K2, Q2, S2b, M2b)
            if cg != 0.0 and path in red:
                out += (phase * c * cg) * red[path]
        return out


def _parity(perm):
    sign = 1
    perm = list(perm)
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                sign = -sign
    return sign


def mixed_topologies(nmax, include_all=False, K=1):
    """
    [(m, weight, legs, spin_groups, (kind, integral legs))]: the terms with legs on the strong and on the weak orbitals,
    with k overlap factors and delta moves, weak order m = k + number of delta moves <= nmax.  A leg is
    (sub, kind, label, frag): sub "b" (bridge; frag: (fragment, strong orbital 0 ... K-1)), "A"/"B" (weak; label: the
    orbital index variable; the S legs i0, i1, the H legs p, q, r, s).  integral legs: per H leg (label or None,
    fragment of the original orbital, strong orbital or None); spin_groups: pairs of legs with the same spin.
    """
    out = []
    terms = (("M", 1.0, [("c", "p"), ("a", "q")], [(0, 1)]),
             ("G", 0.5, [("c", "p"), ("c", "q"), ("a", "s"), ("a", "r")], [(0, 3), (1, 2)]))
    classes = [("s", f, i) for f in "AB" for i in range(K)] + [("w", "A"), ("w", "B")]
    other = {"A": "B", "B": "A"}
    for kind, factor, hlegs, hgroups in terms:
        for cls in itertools.product(classes, repeat=len(hlegs)):
            n_s = sum(1 for c in cls if c[0] == "s")
            if not include_all and (n_s == 0 or n_s == len(hlegs)):
                continue
            weak_creators = [j for j, ((k, _), c) in enumerate(zip(hlegs, cls)) if k == "c" and c[0] == "w"]
            for n_delta in range(len(weak_creators) + 1):
                for moved in itertools.combinations(weak_creators, n_delta):
                    for k in range(nmax - n_delta + 1):
                        for dirs in itertools.product(("AB", "BA"), repeat=k):
                            legs, groups = [], []
                            for t, d in enumerate(dirs):
                                legs += [(d[0], "c", f"i{t}", None), (d[1], "a", f"i{t}", None)]
                                groups.append((2 * t, 2 * t + 1))
                            off = len(legs)
                            ints = []
                            for j, ((lk, lab), c) in enumerate(zip(hlegs, cls)):
                                f = c[1]
                                if c[0] == "s":
                                    legs.append(("b", lk, None, (f, c[2]))); ints.append((None, f, c[2]))
                                else:
                                    legs.append((other[f] if j in moved else f, lk, lab, None)); ints.append((lab, f, None))
                            groups += [(off + a, off + b) for a, b in hgroups]
                            delta_labels = [hlegs[j][1] for j in moved]
                            out.append((k + n_delta, factor / np.prod(range(1, k + 1)) if k else factor, legs, groups,
                                        (kind, ints), [f"i{t}" for t in range(k)], delta_labels))
    return out


@lru_cache(maxsize=None)
def weak_components(legs, S2b, S2k, M2b, M2k):
    """((path, coefficient), ...): <S2b M2b| prod legs |S2k M2k> = sum coefficient D[path] with D the layout densities
    (WeakOperators.layout_density) of the leg kinds; legs ((kind, spin), ...) in layout order; path "id" for no legs"""
    if not legs:
        return (("id", 1.0),) if S2b == S2k and M2b == M2k and abs(M2b) <= S2b else ()
    n_c = sum(1 for k, _ in legs if k == "c"); n_a = len(legs) - n_c
    sph = [SPHERICAL[l] for l in legs]
    if n_c > n_a:
        # <b|X|k> = <k|X^+|b>, X^+ = the adjoint legs in reversed order (the transposition is in the layout density)
        adj, phase = [], 1.0
        for (m2, ph), (kind, _) in zip(reversed(sph), reversed(legs)):
            p, _, m2_new = _adjoint_leg(kind, m2)
            adj.append((m2_new, 1.0)); phase *= p * ph
        return tuple((path, phase * c) for path, c in _lowering_components(tuple(m for m, _ in adj), n_a, n_c, S2k, S2b,
                                                                           M2k, M2b))
    phase = float(np.prod([p for _, p in sph]))
    return tuple((path, phase * c) for path, c in _lowering_components(tuple(m for m, _ in sph), n_c, n_a, S2b, S2k,
                                                                       M2b, M2k))


def _lowering_components(m2s, n_c, n_a, S2b, S2k, M2b, M2k):
    Q2 = sum(m2s)
    if M2b != M2k + Q2 or abs(M2b) > S2b or abs(M2k) > S2k:
        return ()
    out = {}
    for (K2, path), c in _decomposition(n_c, n_a, m2s).items():
        cg = cg2(S2k, M2k, K2, Q2, S2b, M2b)
        if cg != 0.0:
            out[path] = out.get(path, 0.0) + c * cg
    return tuple(out.items())


def _layout_density(op, kinds, bsec, ksec, n_w, f=None):
    if not MIXED_STATS:
        return _layout_density_impl(op, kinds, bsec, ksec, n_w)
    import time
    t0 = time.perf_counter()
    D = _layout_density_impl(op, kinds, bsec, ksec, n_w)
    _mixed_stat("open density" + ("" if f is None else f" f{f} {''.join(kinds)}"), (id(op), kinds, bsec, ksec, n_w),
                time.perf_counter() - t0,
                sum(v.nbytes for v in D.values()))
    return D


def _layout_density_impl(op, kinds, bsec, ksec, n_w):
    """{path: D (bra, ket, weak orbital of every slot in layout order)} of the strings with these leg kinds, D in the
    convention of weak_components; {} if the strings vanish (hummr does not handle these)"""
    L = len(kinds)
    if not L:
        return {"id": np.eye(len(op.vectors(bsec)))} if bsec == ksec else {}
    n_c = kinds.count("c"); n_a = L - n_c
    n_act = op.fragment.n_act
    lowering = n_c <= n_a
    nc, na, b, k = (n_c, n_a, bsec, ksec) if lowering else (n_a, n_c, ksec, bsec)
    N_ket = op.n_val - k[0]
    if N_ket < na or N_ket - na + nc > 2 * n_act:
        return {}
    cut = (slice(None), slice(None)) + (slice(0, n_w),) * L
    # (hummr forms them over the weak orbitals only, see WeakOperators.reduced; the channels one by one, so that
    #  the full and the cut or transposed array of only one channel coexist)
    red = op.reduced(nc, na, b, k, cache=False, n_w=n_w)
    out = {}
    for path in list(red):
        rho = red.pop(path)
        if rho.shape[2:] != (n_w,) * L:
            rho = rho[cut]
        out[path] = np.ascontiguousarray(rho) if lowering else \
            np.ascontiguousarray(rho.transpose([1, 0] + [2 + (L - 1 - j) for j in range(L)]))
        rho = None
    return out


def _scaled_pair_contract(spec_a, a, spec_b, b, scale_letters, w, out):
    """einsum(spec_a, spec_b, w (once per letter of scale_letters) -> out) as one tensordot: the weight vectors are
    folded into the smaller operand that has the letter (one broadcast product), the remaining letters of only one
    operand summed out, the common ones contracted with the threaded copies of fast_np.  (opt_einsum, given the three
    or more operands, contracts the weights as a Hadamard step or keeps their letter as a batch index; neither is a
    BLAS call, so it falls back to single-threaded numpy.einsum: ~3e3 s of H_mixed in Be2 cc-pVTZ 3.0 A,
    todo_bridge_performance.md R4.)  Letter patterns other than this (repeated letters in an operand, a common letter
    in out) take the opt_einsum route."""
    common = set(spec_a) & set(spec_b)
    if (len(set(spec_a)) != len(spec_a) or len(set(spec_b)) != len(spec_b) or common & set(out)
            or any(l not in spec_a and l not in spec_b for l in scale_letters)
            or sorted(out) != sorted((set(spec_a) | set(spec_b)) - common)):
        return oe.contract(",".join([spec_a, spec_b] + list(scale_letters)) + "->" + out, a, b,
                           *([w] * len(scale_letters)), optimize="greedy",
                           backend="hummr_dens.fast_np" if fast_np.ENABLED else "numpy")
    ops = {"a": [np.asarray(a), spec_a], "b": [np.asarray(b), spec_b]}
    factors = {"a": None, "b": None}
    for l in scale_letters:
        if l in spec_a and l in spec_b:
            t = "a" if ops["a"][0].size <= ops["b"][0].size else "b"
        else:
            t = "a" if l in spec_a else "b"
        x, s = ops[t]
        shape = [1] * x.ndim
        shape[s.index(l)] = len(w)
        f = np.reshape(w, shape)
        factors[t] = f if factors[t] is None else factors[t] * f
    for t in "ab":
        if factors[t] is not None:
            ops[t][0] = ops[t][0] * factors[t]
    for t, o in (("a", "b"), ("b", "a")):
        x, s = ops[t]
        lone = [i for i, l in enumerate(s) if l not in ops[o][1] and l not in out]
        if lone:
            ops[t] = [x.sum(axis=tuple(lone)), "".join(l for i, l in enumerate(s) if i not in lone)]
    (x, sa), (y, sb) = ops["a"], ops["b"]
    summed = [l for l in sa if l in sb]
    E = fast_np.tensordot(x, y, axes=([sa.index(l) for l in summed], [sb.index(l) for l in summed]))
    res = [l for l in sa if l not in summed] + [l for l in sb if l not in summed]
    return E.transpose([res.index(l) for l in out])


def _contracted_density(op, kinds, roles, J, path, bsec, ksec, n_w, keep=None, route="single"):
    if not MIXED_STATS:
        return _contracted_density_impl(op, kinds, roles, J, path, bsec, ksec, n_w, keep)
    import time
    t0 = time.perf_counter()
    F = _contracted_density_impl(op, kinds, roles, J, path, bsec, ksec, n_w, keep)
    key = (id(op), kinds, repr(roles), repr(path), bsec, ksec, n_w, None if keep is None else tuple(int(x) for x in keep),
           _digest(J))
    _mixed_stat(f"hummr F ({route})", key, time.perf_counter() - t0, 0 if F is None else F.nbytes)
    return F


def _contracted_density_impl(op, kinds, roles, J, path, bsec, ksec, n_w, keep=None):
    """F (bra, ket, weak orbital of every S slot (layout order), axes of J after the H slots): the layout density
    (path) of the strings with these leg kinds, its H slots contracted with the first axes of J (weak orbitals) inside
    hummr, without forming the density; None if the strings vanish.  keep: the weak orbitals of the S slots (the
    coupling pairs), hummr skips the others and F has only these on the S slots"""
    from hummr_dens.pybind_interface import cg_factor
    L = len(kinds)
    n_c = kinds.count("c"); n_a = L - n_c
    n_act = op.fragment.n_act
    lowering = n_c <= n_a
    nc, na, b, k = (n_c, n_a, bsec, ksec) if lowering else (n_a, n_c, ksec, bsec)
    N_ket = op.n_val - k[0]
    if N_ket < na or N_ket - na + nc > 2 * n_act:
        return None
    n_H = sum(1 for r in roles if r[0] == "H")
    J = np.pad(J, [(0, n_act - n_w)] * n_H + [(0, 0)] * (J.ndim - n_H))      # (the strong orbital is not a weak index)
    axis, h = [], 0
    for r in roles:
        axis.append(h if r[0] == "H" else -1)
        h += r[0] == "H"
    channel = (b[1], k[1], path[1][-1] if path[1] else 0, 0, path)
    S_orbs = list(range(n_w)) if keep is None else [int(o) for o in keep]
    restrict = [S_orbs if r[0] == "S" else None for r in roles] if keep is not None else None
    F = op.fragment.contract_density_sector(nc, na, 0, b, k, list(op.vectors(b)), list(op.vectors(k)), channel,
                                            axis if lowering else axis[::-1], J,
                                            None if restrict is None else (restrict if lowering else restrict[::-1]))
    F = np.asarray(F) / cg_factor(channel)
    n_S, n_free = L - n_H, J.ndim - n_H
    for ax in range(n_S):
        F = np.take(F, S_orbs, axis=2 + ax)          # (the weak orbitals, or only the coupling ones, of the S slots)
    if not lowering:
        # hummr's slots are the adjoint's: reversed layout order, bra and ket swapped
        F = F.transpose([1, 0] + [2 + n_S - 1 - j for j in range(n_S)] + [2 + n_S + j for j in range(n_free)])
    return np.ascontiguousarray(F)


# the per-structure route of a large density forms it open (with numpy) if it serves at least this many structures per
# path (DENSE_MIN_REBUILT if it does not fit where it is kept, so that it is rebuilt for every transition of the other
# fragment), otherwise it contracts each structure inside hummr (about 0.1 s per structure and path for ccaa, Be2
# cc-pVDZ, against about 0.3 s per path for building the open density)
DENSE_MIN_STRUCTURES, DENSE_MIN_REBUILT = 3, 8

# the per-structure hummr route batches the structures of one call with the same H/S slot pattern of fragment f and
# path (at least BATCH_MIN_STRUCTURES of them): their J (H slots x the rest) side by side, compressed by their column
# rank (SVD, singular values above BATCH_RANK_RTOL times the largest), one hummr contraction with the r columns, and
# F_w = F_Q R_w per structure (exact; speedup_plan_K2_profile.md issue 1: Be2 cc-pVTZ K = 2, 6,564 calls of ~1 s at
# order 2, ~80 structures per pattern); F_Q is kept for the call if it is at most BATCH_MAX_CHUNKS chunk_bytes,
# otherwise the structures of the pattern take the per-structure route.  XR_MIXED_BATCH=0 switches it off.
import os
BATCH_MIN_STRUCTURES, BATCH_RANK_RTOL, BATCH_MAX_CHUNKS = 2, 1e-14, 4
BATCH_ENABLED = os.environ.get("XR_MIXED_BATCH", "1") == "1"
# hummr calls of the per-structure route (batched: structures served by them), printed at exit
ROUTE_CALLS = {"single": 0, "batched": 0, "batched_structures": 0}
import atexit
atexit.register(lambda: any(ROUTE_CALLS.values()) and print("mixed hummr route:", ROUTE_CALLS, flush=True))

# XR_MIXED_STATS=1 (diagnostics): the time of the parts of MixedEvaluator.compute (coefficient blocks, numpy route,
# per-structure hummr route, final projection), and of the hummr contractions (_contracted_density) and the open
# layout densities (_layout_density) keyed by their contents (fragment provider, leg kinds, slots, path, sectors,
# a digest of J): first computations and recomputations of a key computed before (what a memo would save)
MIXED_STATS = os.environ.get("XR_MIXED_STATS", "") == "1"
_mixed_seen, _mixed_totals, _mixed_sections = {}, {}, {}

def _mixed_stat(kind, key, dt, n_bytes):
    rep = "repeat" if key in _mixed_seen else "first"
    _mixed_seen.setdefault(key, n_bytes)
    v = _mixed_totals.setdefault((kind, rep), [0, 0.0, 0])
    v[0] += 1; v[1] += dt; v[2] = max(v[2], n_bytes)
    if _MIXED_KEYS:
        # (XR_MIXED_KEYS=<file>: one line per computed result, to count the recomputations across the workers)
        import json, bridge_parallel
        with open(_MIXED_KEYS, "a") as fh:
            fh.write(json.dumps({"w": bridge_parallel.worker_index(), "kind": kind, "key": repr(key), "dt": dt,
                                 "bytes": n_bytes}) + "\n")

_MIXED_KEYS = os.environ.get("XR_MIXED_KEYS") or None
# (numpy route: rows of E below this many FLOP are formed for the whole chunk in one matrix product, _contract)
BATCH_E_FLOPS = float(os.environ.get("XR_MIXED_BATCH_E_FLOPS", "2e7"))

# XR_BRIDGE_MEMDEBUG=1: the RSS above the entry of each _section (sampled every 20 ms by _MemSampler, attributed to
# all open sections): _mem_sections[name] = [largest rise above the entry, largest RSS within], printed by compute
MEMDEBUG = os.environ.get("XR_BRIDGE_MEMDEBUG", "") == "1"
# open densities of the weak states formed over the weak orbitals only (WeakOperators.reduced); 0: over all, cut here
WEAK_SLOTS = os.environ.get("XR_MIXED_WEAK_SLOTS", "1") != "0"
_mem_sections, _sec_stack, _mem_sizes = {}, [], {}

def _rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


@lru_cache(maxsize=None)
def _weak_scalars(S2, S2s, S2sb, S2k, S2sk, QA, QB, Qb, lA, lB, S2A, S2B, S2Ak, S2Bk):
    """((2 M of the bridge bra, 2 M of the bridge ket, ((path A, path B), weak x CG scalar), ...), ...) of one spin
    assignment and one coupling (2 S_w, 2 S_s) of the bra and ket keys: the scalar factors of _coefficient_block,
    which depend on spin quantum numbers only (the same loops and summation order as before, cached)"""
    out = []
    for M2wk in range(-S2k, S2k + 1, 2):
        M2bk = S2 - M2wk
        M2w, M2b = M2wk + QA + QB, M2bk + Qb
        if abs(M2w) > S2s or abs(M2bk) > S2sk or abs(M2b) > S2sb or M2w + M2b != S2:
            continue
        cgk0 = cg2(S2k, M2wk, S2sk, M2bk, S2, S2)
        cgw = cg2(S2s, M2w, S2sb, M2b, S2, S2)
        if cgk0 == 0.0 or cgw == 0.0:
            continue
        weak = {}
        for M2Ak in range(-S2Ak, S2Ak + 1, 2):
            M2Bk = M2wk - M2Ak
            if abs(M2Bk) > S2Bk:
                continue
            cgk = cgk0 * cg2(S2Ak, M2Ak, S2Bk, M2Bk, S2k, M2wk)
            if cgk == 0.0:
                continue
            M2A, M2B = M2Ak + QA, M2Bk + QB
            if abs(M2A) > S2A or abs(M2B) > S2B:
                continue
            cgb = cgw * cg2(S2A, M2A, S2B, M2B, S2s, M2w)
            if cgb == 0.0:
                continue
            cA = weak_components(lA, S2A, S2Ak, M2A, M2Ak)
            cB = weak_components(lB, S2B, S2Bk, M2B, M2Bk)
            for qA, xa in cA:
                for qB, xb in cB:
                    weak[qA, qB] = weak.get((qA, qB), 0.0) + cgk * cgb * xa * xb
        weak = tuple((q, x) for q, x in weak.items() if x != 0.0)
        if weak:
            out.append((M2b, M2bk, weak))
    return tuple(out)

class _MemSampler(object):
    def __init__(self, dt=0.02):
        import threading, time
        self._stop, self._dt, self._time = False, dt, time
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
    def _run(self):
        while not self._stop:
            r = _rss()
            for frame in list(_sec_stack):
                if r > frame[2]:
                    frame[2] = r
            self._time.sleep(self._dt)
    def close(self):
        self._stop = True

class _section(object):
    """with _section(name): adds the wall time to _mixed_sections[name] (XR_MIXED_STATS) and the RSS rise within it
    to _mem_sections[name] (XR_BRIDGE_MEMDEBUG)"""
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        if MIXED_STATS:
            import time
            self.t0 = time.perf_counter()
        if MEMDEBUG:
            r = _rss()
            self.frame = [self.name, r, r]
            _sec_stack.append(self.frame)
    def __exit__(self, *exc):
        if MIXED_STATS:
            import time
            v = _mixed_sections.setdefault(self.name, [0, 0.0])
            v[0] += 1; v[1] += time.perf_counter() - self.t0
        if MEMDEBUG:
            frame = self.frame
            frame[2] = max(frame[2], _rss())
            if _sec_stack and _sec_stack[-1] is frame:
                _sec_stack.pop()
            elif frame in _sec_stack:
                _sec_stack.remove(frame)
            v = _mem_sections.setdefault(self.name, [0, 0])
            v[0] = max(v[0], frame[2] - frame[1]); v[1] = max(v[1], frame[2])

def _deep_bytes(x, _seen=None):
    """the bytes of the numpy arrays in x (nested dicts, lists, tuples; each array once)"""
    seen = set() if _seen is None else _seen
    if isinstance(x, np.ndarray):
        base = x if x.base is None else x.base
        if id(base) in seen or not isinstance(base, np.ndarray):
            return 0 if id(base) in seen else x.nbytes
        seen.add(id(base))
        return base.nbytes
    if isinstance(x, dict):
        return sum(_deep_bytes(v, seen) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_deep_bytes(v, seen) for v in x)
    return 0

def _digest(a):
    import hashlib
    a = np.ascontiguousarray(a)
    return (a.shape, hashlib.blake2b(a.view(np.uint8).ravel(), digest_size=16).digest())

_mixed_counts = {}

def _place_group(G, pool):
    """G in RAM within pool's limit, else file-backed (explicit_store.place_in); in RAM without hummr_dens"""
    try:
        from hummr_dens import explicit_store
    except ImportError:
        return G
    return explicit_store.place_in(G, pool, tag="g")

def _count(name, *values):
    v = _mixed_counts.setdefault(name, [0.0] * len(values))
    for i, x in enumerate(values):
        v[i] += x

def mixed_stats_report(header=""):
    if not MIXED_STATS:
        return
    for name, v in _mixed_counts.items():
        print(f"MIXED STATS {header}: {name}: " + ", ".join(f"{x:.6g}" for x in v))
    print(f"MIXED STATS {header}: parts (calls, wall s; nested: the hummr route contains its hummr calls and densities)")
    for name, (n, t) in sorted(_mixed_sections.items(), key=lambda kv: -kv[1][1]):
        print(f"   {name:34s} {n:8d} calls {t:10.1f} s")
    print(f"MIXED STATS {header}: hummr contractions and open densities by contents (calls, s, largest result MB); "
          f"distinct keys {len(_mixed_seen)}, {sum(_mixed_seen.values()) / 1e9:.2f} GB for all distinct results")
    for (kind, rep), (n, t, nb) in sorted(_mixed_totals.items()):
        print(f"   {kind:24s} {rep:7s} {n:8d} calls {t:10.1f} s  {nb / 1e6:10.1f} MB")


# (debugging) XR_MIXED_FILTER: a python expression in kind ("M"/"G"), sig (per H leg "s"/"w" + original fragment,
# e.g. ("sA", "wB")), m (weak order), nd (number of delta moves), k (overlap factors); only the terms with a true value
_DEBUG_FILTER = os.environ.get("XR_MIXED_FILTER")


def _debug_keep(top):
    m, _, _, _, (kind, ints), slabels, dlabels = top
    sig = tuple(("w" if strong is None else "s") + f for _, f, strong in ints)
    return bool(eval(_DEBUG_FILTER, {}, dict(kind=kind, sig=sig, m=m, nd=len(dlabels), k=len(slabels))))


class MixedEvaluator(object):
    """
    order-resolved H^(m) of the mixed terms (mixed_topologies) of the product states (total spin of the assembly)
        assembly:   bridge_assembly.BridgeAssembly (expansion of the product states, bridge tables, n_val, K)
        weak_ops:   [WeakOperators] of the fragments;  M, G: bridge_assembly.active_integrals;  sigma: increasing, the
                    K strong pairs last (the weak pair j of the active orbital index j)
        orders:     the weak orders m evaluated (default all, the others are zero)
        memory_budget: bytes (as for the XR builds); the shares are listed in __init__ (open densities, memo, ...);
                    1/32 for the intermediates formed at a time.  A fragment's density of more than 1/512 per path is
                    contracted per structure over its H slots (the S slots stay open; cached): with numpy from the open
                    density if that has at most 1/32 per path (built once for all structures), otherwise inside hummr
                    without forming it (Be2 cc-pVDZ: the four-operator densities, 0.25 GB per path, with numpy instead
                    of 1371 hummr contractions of 0.12 s; the five-operator ones, 2.8 GB per path, in hummr)
    The topologies are grouped by their leg structure (structure key: the legs without labels); the integrals and
    overlap weights of the topologies of one structure are summed into W (weak slots of A, then of B).  Per pair of
    weak sector pairs (quad), the spin, M and bridge algebra gives scalar coefficients of (structure, density path of
    A, density path of B); the W of all structures with the same weak leg kinds are combined with these coefficients
    and contracted once with the two layout densities.
    """
    def __init__(self, assembly, weak_ops, M, G, sigma, n_act, nmax, memory_budget=8e9, orders=None, memo_bytes=None,
                 group_bytes=None, open_bytes=None, held_bytes=None):
        self.asm, self.ops, self.M, self.G, self.nmax = assembly, weak_ops, M, G, nmax
        self.K = assembly.K
        # (per fragment: different fragments have different active spaces; the weak pair j is the active orbital j of
        #  both, j < n_pairs - K, pair_rotation.corresponding_rotations_general; sigma: the n_pairs pair overlaps)
        self.n_actf = [int(x) for x in np.broadcast_to(n_act, 2)]
        self.n_wf = [n - self.K for n in self.n_actf]
        self.n_act, self.n_w = self.n_actf[0], self.n_wf[0]
        self.sw = np.asarray(sigma[:len(sigma) - self.K])
        # the weak pairs that couple (sigma above a pair threshold, zero otherwise): with fewer than all, the S slots of
        # the per-structure routes run over these only (hummr skips the others, the open densities are sliced); always
        # for fragments with different weak spaces (the S slots then run over the pairs)
        keep = np.flatnonzero(self.sw != 0.0)
        self.keep = keep if len(keep) < min(self.n_wf) or self.n_wf[0] != self.n_wf[1] else None
        # (the coupling pairs as a slice when they are a contiguous range, as usual: then the open densities are cut
        #  on them as views and copied once with the threaded copy, instead of one single-threaded np.take per S axis)
        self._keep_slice = None
        if self.keep is not None and len(self.keep) and np.array_equal(self.keep, np.arange(self.keep[0], self.keep[-1] + 1)):
            self._keep_slice = slice(int(self.keep[0]), int(self.keep[-1]) + 1)
        self.space, self.tables = assembly.tables.space, assembly.tables
        self.orders = set(range(nmax + 1) if orders is None else orders)
        # (the intermediates formed at a time: B/32, at most XR_TRANSIENT_CAP_BYTES, as the transient chunks of streamed.py)
        from hummr_dens.streamed import TRANSIENT_CAP_BYTES
        self.chunk_bytes = min(memory_budget / 32, TRANSIENT_CAP_BYTES)
        self.open_bytes, self.dense_bytes = memory_budget / 512, memory_budget / 32
        if "XR_MIXED_OPEN_BYTES" in os.environ:     # (tests: forces the per-structure hummr route for small densities)
            self.open_bytes = self.dense_bytes = float(os.environ["XR_MIXED_OPEN_BYTES"])
        # The shares of memory_budget B (this stage runs after the weak terms, whose caches are released by then):
        #   memo_bytes (default B/4): the memo of the hummr contractions of the per-structure route (_contracted_memo:
        #       the batched F_Q and the single F, keyed by their contents).  They depend on one fragment's sector pair
        #       only but are needed for every transition of the other fragment (Cu2+ 2.50 A K1: 4176 of 5712 batched
        #       hummr calls, 1054 of 1427 s, were recomputations).  XR_MIXED_MEMO_GB overrides it, 0 switches it off;
        #   B/4 the open layout densities (_dens; Cu2+ 2.50 A K1 with 1 GB: 2426 of 2853 rebuilt, 136 s);
        #   B/32 each the contracted densities (_fcache), the W (_wcache) and the bridge factors (_bra_ops);
        #   B/32 the intermediates formed at a time (chunk_bytes), up to 4 x that for the held densities of A;
        #   group_bytes (default B/16, up to twice that held): the collected terms of the grouped contraction
        #       (_flush_group); XR_MIXED_GROUP_MB overrides it, 0 is the term-by-term loop.
        #   open_bytes (default B/4) the cache of the open layout densities (_dens) and held_bytes (default B/8) the
        #       open densities of A held for its current transition (_held, mostly the same arrays as in _dens): an
        #       open density above both was rebuilt for every transition of B (Fe2+/water 2.50 A K1 with B = 30 GB:
        #       ccaaa up to 14 GB, 1183 of 1822 open densities rebuilt, 1717 s).  XR_MIXED_OPEN_GB and
        #       XR_MIXED_HELD_GB override them.
        # In total about 7/8 B plus the live Y and the projection.
        if memo_bytes is None:
            memo_bytes = memory_budget / 4
        if "XR_MIXED_MEMO_GB" in os.environ:
            memo_bytes = float(os.environ["XR_MIXED_MEMO_GB"]) * 1e9
        self._memo = ByteLRU(memo_bytes or 0)
        if open_bytes is None:
            open_bytes = memory_budget / 4
        if "XR_MIXED_OPEN_GB" in os.environ:
            open_bytes = float(os.environ["XR_MIXED_OPEN_GB"]) * 1e9
        self._dens = ByteLRU(open_bytes)
        if held_bytes is None:
            held_bytes = 4 * self.chunk_bytes
        if "XR_MIXED_HELD_GB" in os.environ:
            held_bytes = float(os.environ["XR_MIXED_HELD_GB"]) * 1e9
        self.held_bytes = held_bytes
        # y_bytes (default B/8): the Y of one quad (the dense (pair, m) entries of its bra x ket key pairs, before the
        #   projection) is formed for parts of its pairs at most this large (_pair_chunks); it was not budgeted:
        #   [Cu(hfac)2]-nitroxide row-3 298 K K1, one (A, B) entry 5 GB, the Y of a quad > 60 GB.  XR_MIXED_Y_GB
        #   overrides it.
        self.y_bytes = memory_budget / 8
        # groups_ram (default B/4): the coefficient groups of compute (C of the product states, dense per key) in RAM; the
        #   further ones file-backed in the density spill directory (explicit_store.place_in, bitwise the same; the
        #   page cache keeps them while there is room): row-3 30 K K1 singlet 27.8 GB, triplet ~70 GB expected.
        #   XR_MIXED_GROUPS_RAM_GB overrides it.
        self.groups_ram = memory_budget / 4
        if "XR_MIXED_GROUPS_RAM_GB" in os.environ:
            self.groups_ram = float(os.environ["XR_MIXED_GROUPS_RAM_GB"]) * 1e9
        if "XR_MIXED_Y_GB" in os.environ:
            self.y_bytes = float(os.environ["XR_MIXED_Y_GB"]) * 1e9
        if group_bytes is None:
            group_bytes = memory_budget / 16
        if "XR_MIXED_GROUP_MB" in os.environ:
            group_bytes = float(os.environ["XR_MIXED_GROUP_MB"]) * 1e6
        self.group_bytes = group_bytes
        self._fcache = ByteLRU(memory_budget / 32)
        self._wcache = ByteLRU(memory_budget / 32)
        self._bra_ops = ByteLRU(memory_budget / 32)       # (bridge legs, bra states, M, ket states, M') -> bridge factors
        self._vtb_cache, self._tb_blocks = {}, {}
    def _bridge_block(self, lb, bras, M2b, kets, M2k):
        """<b M2b| T_B (bridge legs lb) |k M2k> (bras, kets), cached: per sector (n_alpha, n_beta) of the bra states the
        rows v T_B with the legs applied as dense sector blocks (bridge_tables.BridgeSpace.row_block), times the ket
        vectors of the sector reached"""
        def make():
            sp = self.space
            T = np.zeros((len(bras), len(kets)))
            ket_sec = [sp.sector_of(occupation(k[0]) + occupation(k[1]), M2k) for k in kets]
            by_sec = {}
            for r, b in enumerate(bras):
                by_sec.setdefault(sp.sector_of(occupation(b[0]) + occupation(b[1]), M2b), []).append(r)
            for sec, rows in by_sec.items():
                if sp.sector_dets(sec) is None:
                    continue
                R, cur = np.array([self._vtb(bras[r], M2b, sec) for r in rows]), sec
                for ((f, i), kind), spin in lb:
                    blk = sp.row_block(sp.so(f, spin, i), kind, cur)
                    if blk is None:
                        R = None
                        break
                    cur, B = blk
                    R = R @ B
                if R is None:
                    continue
                cols = [c for c, ks in enumerate(ket_sec) if ks == cur]
                if cols:
                    idx = sp.sector_dets(cur)
                    Kv = np.array([self.tables.vectors[kets[c], M2k][idx] for c in cols])
                    T[np.ix_(rows, cols)] = R @ Kv.T
            return T
        return self._bra_ops.get((lb, bras, M2b, kets, M2k), make)
    def _vtb(self, b, M2, sec):
        """v T_B of the bridge state b (2M = M2) on its sector"""
        key = (b, M2)
        if key not in self._vtb_cache:
            if sec not in self._tb_blocks:
                self._tb_blocks[sec] = self.space.block(self.tables.TB, sec, sec)
            idx = self.space.sector_dets(sec)
            self._vtb_cache[key] = self.tables.vectors[b, M2][idx] @ self._tb_blocks[sec]
        return self._vtb_cache[key]
    def _density(self, f, kinds, bsec, ksec):
        return self._dens.get((f, kinds, bsec, ksec), lambda: _layout_density(self.ops[f], kinds, bsec, ksec, self.n_wf[f], f))
    def _weights(self, top):
        """J (the H slots of A, then of B, in layout order) of a topology: weight x integral x delta weights"""
        m, weight, legs, sgroups, (ikind, ints), slabels, dlabels = top
        order = sorted(range(len(legs)), key=lambda j: ("bAB".index(legs[j][0]), legs[j][1] != "c", j))
        fr = {"A": 0, "B": 1}
        if ikind == "M":
            I = self.M[fr[ints[0][1]], fr[ints[1][1]]]
        else:
            # the legs are in operator order (p, q, s, r), G[p, q, r, s]: axes brought into the leg order
            p, q, s_, r = ints
            I = self.G[fr[p[1]], fr[q[1]], fr[r[1]], fr[s_[1]]].transpose(0, 1, 3, 2)
        n_wf = self.n_wf
        I = I[tuple(slice(0, n_wf[fr[f]]) if strong is None else n_wf[fr[f]] + strong for _, f, strong in ints)]
        letters = {"p": "p", "q": "q", "r": "r", "s": "s"}
        S_letters = {"i0": "ij", "i1": "kl"}            # (on A, on B): sum_i sigma_i on both fragments
        ops, specs = [I], ["".join(letters[lab] for lab, _, strong in ints if strong is None)]
        for d in dlabels:
            # (the delta move: sigma of the pair of the integral's orbital, zero beyond the pairs)
            n_orig = n_wf[fr[next(f for lab, f, _ in ints if lab == d)]]
            ops.append(np.pad(self.sw, (0, n_orig - len(self.sw)))); specs.append(letters[d])
        H_legs = [j for sub in "AB" for j in order if legs[j][0] == sub and legs[j][2] not in S_letters]
        H_out = "".join(letters[legs[j][2]] for j in H_legs)
        J = weight * oe.contract(",".join(specs) + "->" + H_out, *ops)
        if n_wf[0] != n_wf[1]:
            # a moved leg lands on the other fragment: its axis to that fragment's weak orbitals (beyond the pairs zero)
            for ax, j in enumerate(H_legs):
                n = n_wf[fr[legs[j][0]]]
                if J.shape[ax] > n:
                    J = np.take(J, range(n), axis=ax)
                elif J.shape[ax] < n:
                    J = np.pad(J, [(0, n - J.shape[ax]) if a == ax else (0, 0) for a in range(J.ndim)])
        return J
    def _on_pairs(self, D, slots):
        """the layout density D (bra, ket, slots) with its S slots (slots[j] == "S") on the coupling pairs only"""
        if self._keep_slice is not None:
            idx = [slice(None)] * D.ndim
            for j, t in enumerate(slots):
                if t == "S":
                    idx[2 + j] = self._keep_slice
            return fast_np.contiguous(D[tuple(idx)]) if any(t == "S" for t in slots) else D
        for j, t in enumerate(slots):
            if t == "S":
                D = np.take(D, self.keep, axis=2 + j)
        return D
    def _full_weights(self, key, st, m):
        """W (all weak slots of A, then of B, in layout order) of the structure: J x the S factors
        sigma_i delta(i_A, i_B) (formed when needed, cached)"""
        def make():
            roles = st["roles"]
            S_letters = {"i0": "ij", "i1": "kl"}
            ops, specs = [st["J"][m]], ["".join(r[1] for f in (0, 1) for r in roles[f] if r[0] == "H")]
            sw = self.sw if self.keep is None else self.sw[self.keep]      # (the S axes on the coupling pairs only)
            for t in sorted({r[1] for r in roles[0] + roles[1] if r[0] == "S"}):
                ops.append(np.diag(sw)); specs.append(S_letters[t])
            out = "".join(S_letters[r[1]][f] if r[0] == "S" else r[1] for f in (0, 1) for r in roles[f])
            return oe.contract(",".join(specs) + "->" + out, *ops).reshape(-1)
        return self._wcache.get((key, m), make)
    def _structures(self, select):
        """{structure key: structure data with J per weak order}"""
        structs = {}
        for top in mixed_topologies(self.nmax, include_all=select is not None, K=self.K):
            if (select is not None and not select(top)) or top[0] not in self.orders:
                continue
            if _DEBUG_FILTER is not None and not _debug_keep(top):
                continue
            m, _, legs, sgroups = top[:4]
            key = (tuple((l[0], l[1], l[3]) for l in legs), tuple(sgroups))
            if key not in structs:
                order = sorted(range(len(legs)), key=lambda j: ("bAB".index(legs[j][0]), legs[j][1] != "c", j))
                blocks = {sub: [j for j in order if legs[j][0] == sub] for sub in "bAB"}
                structs[key] = dict(
                    J={}, roles=tuple(tuple(("S", legs[j][2]) if legs[j][2] in ("i0", "i1") else ("H", legs[j][2])
                                            for j in blocks[sub]) for sub in "AB"),
                    legs=[(l[0], l[1], l[3]) for l in legs], sgroups=sgroups, blocks=blocks, eps=_parity(order),
                    kinds=tuple(tuple(legs[j][1] for j in blocks[sub]) for sub in "AB"),
                    dN=tuple(sum(1 if legs[j][1] == "c" else -1 for j in blocks[sub]) for sub in "AB"),
                    docc=sum(1 if legs[j][1] == "c" else -1 for j in blocks["b"]))
                st = structs[key]
                st["spins"] = self._spin_assignments(st["legs"], sgroups, blocks)
            J = structs[key]["J"]
            J[m] = J[m] + self._weights(top) if m in J else self._weights(top)
        return structs
    def _quad_key(self, Lb, Lk, quad):
        """the part of the _coefficient_block cache key shared by all structures of one quad (formed once per quad: the
        tuples of the bra and ket keys were rebuilt for every structure, ~0.6 ms per call, 428212 calls in Fe2+/water
        2.50 A K1)"""
        wA, wAk, wB, wBk = quad
        return (tuple(b[:2] for b in Lb), tuple(k[:2] for k in Lk), wA[1], wB[1], wAk[1], wBk[1],
                (self.asm.n_val[0] - wAk[0]) % 2)
    def _coefficient_block(self, key, st, Lb, Lk, quad, qkey=None):
        """{(path A, path B): coefficients (bra keys Lb, ket keys Lk)} of the structure between the bridge x weak states
        of one quad (weak sectors (A, A', B, B')), keys (2 S_s, bridge state, ...): per spin assignment and ket projection,
        the bridge factors of all bridge states are one matrix (_bridge_block), the weak and CG factors a scalar per
        pair of density paths (cached by the structure, the bridge states, the spins and the ket charge parity of A)"""
        wA, wAk, wB, wBk = quad
        ckey = (key,) + (self._quad_key(Lb, Lk, quad) if qkey is None else qkey)
        if ckey in self._coef:
            return self._coef[ckey]
        blocks = st["blocks"]
        pA, pB = len(blocks["A"]) % 2, len(blocks["B"]) % 2
        occ_k = np.array([occupation(k[1][0]) + occupation(k[1][1]) for k in Lk])
        sign_k = st["eps"] * (-1.0) ** (((pA + pB) % 2) * occ_k + pB * (self.asm.n_val[0] - wAk[0]))
        S2A, S2B, S2Ak, S2Bk = wA[1] - 1, wB[1] - 1, wAk[1] - 1, wBk[1] - 1
        S2 = self.asm.S2               # the total spin, the stretched component M = S (the singlet: S_w = S_s)
        acc = {}
        # rows / columns grouped by (2 S_w, 2 S_s) of the bra / ket keys (2 S_w, bridge state (c_A, c_B, 2 S_s), ...)
        for S2s, S2sb in sorted({(b[0], b[1][2]) for b in Lb}):
            rows = [i for i, b in enumerate(Lb) if (b[0], b[1][2]) == (S2s, S2sb)]
            bras = tuple(Lb[i][1] for i in rows)
            for S2k, S2sk in sorted({(k[0], k[1][2]) for k in Lk}):
                cols = [i for i, k in enumerate(Lk) if (k[0], k[1][2]) == (S2k, S2sk)]
                kets = tuple(Lk[i][1] for i in cols)
                block = np.ix_(rows, cols)
                for QA, QB, Qb, lA, lB, lb in st["spins"]:
                    for M2b, M2bk, weak in _weak_scalars(S2, S2s, S2sb, S2k, S2sk, QA, QB, Qb, lA, lB,
                                                         S2A, S2B, S2Ak, S2Bk):
                        T = self._bridge_block(lb, bras, M2b, kets, M2bk)
                        if not T.any():
                            continue
                        for q, x in weak:
                            if q not in acc:
                                acc[q] = np.zeros((len(Lb), len(Lk)))
                            acc[q][block] += x * T
        out = {}
        for q, A in acc.items():
            A *= sign_k[None, :]
            if A.any():
                out[q] = A
        self._coef[ckey] = out
        return out
    @staticmethod
    def _spin_assignments(legs, sgroups, blocks):
        """[(Q2 of A, Q2 of B, Q2 of the bridge, legs of A, legs of B, legs of the bridge)] for all spins of the groups"""
        out = []
        for spins in itertools.product((0, 1), repeat=len(sgroups)):
            spin = {}
            for (x, y), s in zip(sgroups, spins):
                spin[x] = spin[y] = s
            QA, QB = (sum(SPHERICAL[legs[j][1], spin[j]][0] for j in blocks[sub]) for sub in "AB")
            Qb = sum((1 if spin[j] == 0 else -1) * (1 if legs[j][1] == "c" else -1) for j in blocks["b"])
            out.append((QA, QB, Qb, tuple((legs[j][1], spin[j]) for j in blocks["A"]),
                        tuple((legs[j][1], spin[j]) for j in blocks["B"]),
                        tuple(((legs[j][2], legs[j][1]), spin[j]) for j in blocks["b"])))
        return out
    def compute(self, products, select=None):
        """[H^(m)]; select(topology) -> bool restricts the terms (tests)"""
        n = len(products)
        out = [np.zeros((n, n)) for _ in range(self.nmax + 1)]
        # the product states grouped by (2 S_s, bridge state, weak sector A, weak sector B): C (products, n_A n_B),
        # stored compact: groups[key] holds the rows of the product states rows_of[key] (ascending) that the key
        # reaches, the other rows are zero (Cu2+/water 2.50 A K1: 0.53 GB dense, products x all columns)
        acc = {}
        for P, (S2s, b), (wA, wB), c, xA, xB in self.asm._expansion(products):
            rows = acc.setdefault((S2s, b, wA, wB), {})
            v = c * np.outer(xA, xB).ravel()
            if P in rows:
                rows[P] += v
            else:
                rows[P] = v
        groups, rows_of = {}, {}
        self._group_pool = {"ram": 0, "limit": self.groups_ram, "mapped": 0}
        # (key by key, each key's rows dropped once stacked: with acc kept to the end, its rows and the groups were
        #  both alive, and the freed rows stayed in the heap: [Cu(hfac)2]-nitroxide row-3 298 K K1 triplet, groups
        #  35.65 GB, RSS 11 -> 85 GB at the start of this stage, 27 GB of it free heap; trimmed below)
        for key in list(acc):
            rows = acc.pop(key)
            P = sorted(p for p, v in rows.items() if np.any(v != 0.0))
            width = len(next(iter(rows.values())))
            rows_of[key] = np.array(P, dtype=np.intp)
            groups[key] = _place_group(np.array([rows[p] for p in P]).reshape(len(P), width), self._group_pool)
        acc = rows = None
        import heap
        heap.trim(force=True)
        quads = {}
        for bkey in groups:
            for kkey in groups:
                quads.setdefault((bkey[2], kkey[2], bkey[3], kkey[3]), []).append((bkey, kkey))
        structs = self._structures(select)
        n_m = max(1, len({m for st in structs.values() for m in st["J"]}))    # (the orders m of the Y entries)
        # the structures of one contraction: the same weak leg kinds (and, with coupling pairs restricted, the same S
        # slots, so that the S axes of the open densities and of W run over the coupling pairs only)
        by_kinds = {}
        for key, st in structs.items():
            mask = None if self.keep is None else tuple(tuple(r[0] for r in st["roles"][f]) for f in (0, 1))
            by_kinds.setdefault((st["kinds"], mask), []).append(key)
        self._coef = {}
        # the transitions of one fragment (the outer one) outside, the other's inside: the large open densities of the
        # outer fragment are held for all transitions of the inner one (_held), those of the inner one are left to the
        # cache.  The outer fragment is the one with the more expensive open densities (_choose_outer; before
        # 2026-11-28 always A: 4_a borylene|N2 K1, B the larger, ccaaa / cccaa of B rebuilt ~920 times, 820 s of 2702 s)
        self._outer = self._choose_outer(quads)
        self._held, self._held_at = {}, None
        # XR_BRIDGE_MEMDEBUG=1: the peak RSS per tenth of the quads and what the caches hold (in GB)
        mon = None
        if os.environ.get("XR_BRIDGE_MEMDEBUG", "") == "1":
            from bridge_assembly import _StageMonitor
            mon, n_quads, step = _StageMonitor(), len(quads), max(1, len(quads) // 10)
            sampler = _MemSampler()
            groups_bytes = _deep_bytes(groups) + _deep_bytes(rows_of)
            print(f"MIXED MEMDEBUG start: RSS {_rss() / 1e9:.2f} GB, {n} product states, {len(groups)} keys, groups "
                  f"{groups_bytes / 1e9:.2f} GB (in RAM {self._group_pool['ram'] / 1e9:.2f}, file-backed "
                  f"{self._group_pool['mapped'] / 1e9:.2f})", flush=True)
        y_max = [0]
        # (bridge_parallel: the loop over the quads in forked workers if XR_WORKERS > 1; one unit of work is
        #  a run of quads with the same transition of fragment A, so its held densities stay with one worker)
        import bridge_parallel
        def body():
            owns = bridge_parallel.owns
            mine = [True]
            for iq, ((wA, wAk, wB, wBk), pairs) in enumerate(self._quad_order(quads)):
                if mon is not None and iq and (iq % step == 0 or iq == n_quads - 1):
                    mon.peak = max(mon.peak, mon.rss())
                    held = sum(ByteLRU._size(v) for v in self._held.values())
                    import heap as _heap
                    mi = _heap.info()
                    hp = "" if mi is None else (f"; heap in use {mi.uordblks / 1e9:.2f} / free {mi.fordblks / 1e9:.2f} / "
                                                f"mmapped {mi.hblkhd / 1e9:.2f}")
                    print(f"MIXED MEMDEBUG quads {iq}/{n_quads}: peak RSS {mon.peak / 1e9:.2f} GB, now {mon.rss() / 1e9:.2f}"
                          f" GB; memo {self._memo.bytes / 1e9:.2f}, open densities {self._dens.bytes / 1e9:.2f}, held "
                          f"{held / 1e9:.2f}, F {self._fcache.bytes / 1e9:.2f}, W {self._wcache.bytes / 1e9:.2f}, bridge "
                          f"factors {self._bra_ops.bytes / 1e9:.2f}, out {sum(o.nbytes for o in out) / 1e9:.2f}, groups "
                          f"{groups_bytes / 1e9:.2f}, Y (largest since the last line) {y_max[0] / 1e9:.2f}, coefficient "
                          f"blocks {_deep_bytes(self._coef) / 1e9:.2f}, vtb {_deep_bytes(self._vtb_cache) / 1e9:.2f}, "
                          f"tb {_deep_bytes(self._tb_blocks) / 1e9:.2f}{hp}", flush=True)
                    mon.peak = mon.rss()
                    y_max[0] = 0
                h = self._outer
                outer = (wA, wAk) if h == 0 else (wB, wBk)
                if self._held_at != outer:
                    if self._held_at is not None:
                        self._release_outer_work(h)
                    self._held, self._held_at = {}, outer
                    mine[0] = owns("mixed", outer)
                    if mine[0] and bridge_parallel._unit_log is not None:
                        nq = sum(1 for q in quads if self._outer_of(q) == outer)
                        vb, vk = self.ops[h].vectors(outer[0]), self.ops[h].vectors(outer[1])
                        bridge_parallel.unit_start("mixed", outer, orders=sorted(self.orders), n_quads=nq,
                                                   model=self._unit_cost(quads, outer),
                                                   nA=len(vb) * len(vk), nAb=len(vb), nAk=len(vk),
                                                   csfAb=len(vb[0]) if len(vb) else 0, csfAk=len(vk[0]) if len(vk) else 0,
                                                   dN=wAk[0] - wA[0])
                if not mine[0]:
                    continue
                dN = (wAk[0] - wA[0], wBk[0] - wB[0])
                # the bra and ket keys of the quad (pairs: all of their combinations, the bra key outer)
                Lb, Lk = list(dict.fromkeys(b for b, _ in pairs)), list(dict.fromkeys(k for _, k in pairs))
                if len(pairs) != len(Lb) * len(Lk):
                    raise RuntimeError("MixedEvaluator: the pairs of a quad are not all combinations of its bra and ket keys")
                # (the pairs of the quad in parts whose Y fits y_bytes, see _pair_chunks: each part is independent)
                for Lb, Lk in self._pair_chunks(Lb, Lk, (wA, wAk, wB, wBk), n_m):
                    Y = {}
                    qkey = self._quad_key(Lb, Lk, (wA, wAk, wB, wBk))
                    for (kinds, mask), keys in by_kinds.items():
                        keys = [k for k in keys if structs[k]["dN"] == dN]
                        if not keys:
                            continue
                        # C[(pair, m, path A, path B)][(structure, m)]
                        C, wid = {}, {}
                        for key in keys:
                            st = structs[key]
                            with _section("coefficient blocks"):
                                cblock = self._coefficient_block(key, st, Lb, Lk, (wA, wAk, wB, wBk), qkey)
                            for (qA, qB), A in cblock.items():
                                ws = [wid.setdefault((key, m), len(wid)) for m in st["J"]]
                                ib, ik = np.nonzero(A)
                                for i, k, c in zip(ib.tolist(), ik.tolist(), A[ib, ik].tolist()):
                                    for m, w in zip(st["J"], ws):
                                        row = C.setdefault((i * len(Lk) + k, m, qA, qB), {})
                                        row[w] = row.get(w, 0.0) + c
                        if not C:
                            continue
                        sizes = [len(self.ops[f].vectors(bs)) * len(self.ops[f].vectors(ks)) * self.n_wf[f] ** len(kinds[f]) * 8
                                 for f, (bs, ks) in enumerate(((wA, wAk), (wB, wBk)))]
                        f = int(sizes[1] > sizes[0])
                        if sizes[f] > self.open_bytes and any(r[0] == "H" for r in structs[keys[0]]["roles"][f]):
                            with _section("hummr route (_contract_hummr)"):
                                self._contract_hummr(f, structs, C, wid, (wA, wAk, wB, wBk), Y, sizes[f])
                            continue
                        with _section("open densities (numpy route)"):
                            DA = self._held_density(0, kinds[0], (wA, wAk))
                            DB = self._held_density(1, kinds[1], (wB, wBk))
                        rows = [r for r in C if r[2] in DA and r[3] in DB]
                        if not rows:
                            continue
                        if mask is not None:
                            DA, DB = ({q: self._on_pairs(D, mask[f]) for q, D in Df.items()} for f, Df in ((0, DA), (1, DB)))
                        with _section("weights W (numpy route)"):
                            Wlist = [self._full_weights(k, structs[k], m) for k, m in wid]
                        if len(Wlist) * Wlist[0].nbytes <= self.chunk_bytes:
                            Wlist = np.stack(Wlist)
                        by_paths = {}
                        for r in rows:
                            by_paths.setdefault(r[2:], []).append(r)
                        for (qA, qB), rs in by_paths.items():
                            with _section("numpy route (_contract)"):
                                self._contract(DA[qA], DB[qB], rs, C, Wlist, Y)
                    if mon is not None:
                        y_max[0] = max(y_max[0], _deep_bytes(Y))
                    with _section("projection onto the products"):
                        self._project(Y, Lb, Lk, groups, rows_of, out)
                    Y = None                    # (freed before the next part is formed)
                    # (the freed Y, open densities and intermediates back to the system: heap.trim checks at most
                    #  every XR_TRIM_INTERVAL s; before, nothing trimmed in this stage, 27 GB of free heap resident in
                    #  the row-3 298 K K1 triplet)
                    heap.trim()
            bridge_parallel.unit_stop()
            if bridge_parallel.in_region() and bridge_parallel.worker_index() > 0:
                mixed_stats_report(f"worker {bridge_parallel.worker_index()}")
            return out
        out = bridge_parallel.run(body, f"bridge mixed terms, orders {sorted(self.orders)}", self._scale_budgets)
        if mon is not None:
            mon.close()
            sampler.close()
            print("MIXED MEMDEBUG RSS rise within the parts (largest above the entry of the part; largest RSS within, GB):")
            for name, (rise, top) in sorted(_mem_sections.items(), key=lambda kv: -kv[1][0]):
                print(f"   {name:44s} {rise / 1e9:8.2f} {top / 1e9:8.2f}", flush=True)
            print("MIXED MEMDEBUG hummr density_sector per type (n_c, n_a): calls, largest bra x ket, largest result GB")
            for (nc_, na_), (nbk, nbytes, calls) in sorted(_mem_sizes.items()):
                print(f"   ({nc_}, {na_}) {calls:6d} {nbk:8d} {nbytes / 1e9:8.3f}", flush=True)
        rel = self.__dict__.get("_release_stats")
        print(f"MIXED MEMO orders {sorted(self.orders)}: hummr contractions {self._memo.summary()}; open densities "
              f"{self._dens.summary()}" + ("" if rel is None else f"; outer-transition releases {rel[0]} "
              f"({rel[1] / 1e9:.2f} GB, {rel[2]:.1f} s)"), flush=True)
        mixed_stats_report(f"orders {sorted(self.orders)}, {len(quads)} quads")
        return out
    def _release_outer_work(self, h):
        """the outer fragment's transition is done: frees the work data of its (weak) hummr instance (intermediate
        spaces, op lists, engines; rebuilt on demand), so that one transition's work data is resident at a time; not if
        the inner fragment uses the same instance.  XR_RELEASE_TRANSITION_WORK=0: kept"""
        if os.environ.get("XR_RELEASE_TRANSITION_WORK", "1") == "0":
            return
        engine = getattr(getattr(self.ops[h], "fragment", None), "_engine", None)
        other = getattr(getattr(self.ops[1 - h], "fragment", None), "_engine", None)
        release = getattr(engine, "release_work_data", None)
        if release is None or engine is other:
            return
        t0 = time.time()
        freed = release(True)
        stats = self.__dict__.setdefault("_release_stats", [0, 0.0, 0.0])
        stats[0] += 1; stats[1] += freed; stats[2] += time.time() - t0

    def _outer_of(self, q):
        """the transition of the outer fragment in the quad q = (bra A, ket A, bra B, ket B)"""
        return tuple(q[:2]) if self._outer == 0 else tuple(q[2:4])
    def _choose_outer(self, quads):
        """the fragment whose transitions run outside (0 or 1; XR_MIXED_OUTER forces one): the one whose open densities
        cost more, as the sum over its distinct transitions of states x states x the geometric mean of the CSF
        dimensions (the inner fragment's open densities are requested once per transition of the outer one)"""
        env = os.environ.get("XR_MIXED_OUTER", "")
        if env in ("0", "1"):
            return int(env)
        cost = [0.0, 0.0]
        for f in (0, 1):
            for bs, ks in {(q[2 * f], q[2 * f + 1]) for q in quads}:
                vb, vk = self.ops[f].vectors(bs), self.ops[f].vectors(ks)
                if len(vb) and len(vk):
                    cost[f] += len(vb) * len(vk) * np.sqrt(len(vb[0]) * len(vk[0]))
        return int(cost[1] > cost[0])
    def _unit_cost(self, quads, a):
        """(bridge_parallel) the predicted cost of the run of quads of the transition a of the outer fragment: per quad
        the states of both transitions times the geometric means of the CSF dimensions of A and of B (summed)"""
        def size(f, sec):
            v = self.ops[f].vectors(sec)
            return len(v), (len(v[0]) if len(v) else 0)
        cost = 0.0
        for q in quads:
            if self._outer_of(q) != a:
                continue
            (nAb, cAb), (nAk, cAk), (nBb, cBb), (nBk, cBk) = (size(f, q[i]) for i, f in enumerate((0, 0, 1, 1)))
            cost += nAb * nAk * nBb * nBk * (np.sqrt(cAb * cAk) + np.sqrt(cBb * cBk))
        return cost
    def _quad_order(self, quads):
        """the quads in the order of the loop: sorted by the transition of the outer fragment first (serial), or with
        several workers grouped by that transition, the groups in the order of their predicted cost (largest first, so
        the dynamic claims end balanced)"""
        import bridge_parallel
        items = sorted(quads.items(), key=lambda q: (repr(self._outer_of(q[0])), repr(q[0])))
        if bridge_parallel.workers() <= 1:
            return items
        groups, cost, sizes = {}, {}, {}
        def size(f, sec):
            if (f, sec) not in sizes:
                v = self.ops[f].vectors(sec)
                sizes[f, sec] = (len(v), len(v[0]) if len(v) else 0)
            return sizes[f, sec]
        for q in items:
            (wA, wAk, wB, wBk) = q[0]
            a = self._outer_of(q[0])
            groups.setdefault(a, []).append(q)
            (nAb, cAb), (nAk, cAk), (nBb, cBb), (nBk, cBk) = size(0, wA), size(0, wAk), size(1, wB), size(1, wBk)
            cost[a] = cost.get(a, 0.0) + nAb * nAk * nBb * nBk * (np.sqrt(cAb * cAk) + np.sqrt(cBb * cBk))
        order = sorted(groups, key=lambda a: (-cost[a], repr(a)))
        return [q for a in order for q in groups[a]]
    def _pair_chunks(self, Lb, Lk, quad, n_m):
        """the bra keys Lb and ket keys Lk of a quad in parts [(Lb part, Lk part)] whose Y (n_m dense entries of
        (nA, nAk, nB, nBk) per bra x ket key pair) fits y_bytes; one pair at least.  The parts are exact: a Y entry,
        its coefficients and its projection belong to one pair"""
        wA, wAk, wB, wBk = quad
        entry = 8 * n_m * len(self.ops[0].vectors(wA)) * len(self.ops[0].vectors(wAk)) \
                * len(self.ops[1].vectors(wB)) * len(self.ops[1].vectors(wBk))
        if entry * len(Lb) * len(Lk) <= self.y_bytes:
            return [(Lb, Lk)]
        n_pairs = max(1, int(self.y_bytes // entry))
        ck = min(len(Lk), n_pairs)
        cb = max(1, n_pairs // ck)
        parts = [(Lb[i:i + cb], Lk[j:j + ck]) for i in range(0, len(Lb), cb) for j in range(0, len(Lk), ck)]
        _count("Y split: quads, parts, pairs", 1, len(parts), len(Lb) * len(Lk))
        return parts
    def _scale_budgets(self, factor):
        """(bridge_parallel) the caches and chunk sizes of this evaluator times factor; returns the restore function"""
        caches = (self._memo, self._dens, self._fcache, self._wcache, self._bra_ops)
        old = [c.max_bytes for c in caches], self.chunk_bytes, self.group_bytes, self.held_bytes, self.y_bytes
        for c in caches:
            c.max_bytes *= factor
        self.chunk_bytes *= factor
        self.group_bytes *= factor
        self.y_bytes *= factor
        # (the open densities of the current transition of A are needed for every quad of its run, which one worker
        #  evaluates: they are held up to the unscaled budget of the open densities (as in the serial run, where they
        #  stay in _dens).  Scaled down, the largest no longer fit anywhere and were rebuilt for every quad: Fe2+/water
        #  2.50 A K1, 2 workers, ccaaa of 14.4 GB, 1180 s for one transition.  It does not raise the peak: the density
        #  is live during every quad of the run anyway, and its rebuild has a transient of the same size)
        self.held_bytes = max(self.held_bytes, old[0][1])
        def restore():
            for c, mb in zip(caches, old[0]):
                c.max_bytes = mb
            self.chunk_bytes, self.group_bytes, self.held_bytes, self.y_bytes = old[1], old[2], old[3], old[4]
        return restore
    def _project(self, Y, Lb, Lk, groups, rows_of, out):
        """out[m] += sum_(b, k) G_b Y[(b, k), m] G_k^T for the pairs of one quad (pair index b * len(Lk) + k), one
        order at a time: the kets of all pairs side by side (G_K over the product states reached by any ket key),
        one product per bra key with its own rows only (groups compact, rows_of), accumulated over the product
        states reached by any bra key"""
        by_m = {}
        for (pi, m), Yp in Y.items():
            by_m.setdefault(m, {})[pi] = Yp
        rows_B = np.unique(np.concatenate([rows_of[b] for b in Lb]))
        rows_K = np.unique(np.concatenate([rows_of[k] for k in Lk]))
        if not len(rows_B) or not len(rows_K):
            return
        for m, Ym in by_m.items():
            Yp0 = next(iter(Ym.values()))
            nA, nAk, nB, nBk = Yp0.shape
            dK, dB = nAk * nBk, nA * nB
            ks = sorted({pi % len(Lk) for pi in Ym})
            bs = [b for b in sorted({pi // len(Lk) for pi in Ym}) if len(rows_of[Lb[b]])]
            # (the route by flop count: dense, G_b (Y_b G_K^T) with G_K over all kets (zeros outside each ket key's
            #  rows), or block by block, each ket key with its own rows and the cheaper order of the two products;
            #  the latter if it needs less than half the flops: 4_a borylene|N2 K1, projection 1127 s of 2702 s)
            rK = len(rows_K)
            r_k = {k: len(rows_of[Lk[k]]) for k in ks}
            n_bk = {b: sum(1 for k in ks if (b * len(Lk) + k) in Ym) for b in bs}
            dense = sum(dB * len(ks) * dK * rK + len(rows_of[Lb[b]]) * dB * rK for b in bs)
            blocks = sum(min(dB * dK * r_k[k] + len(rows_of[Lb[b]]) * dB * r_k[k],
                             len(rows_of[Lb[b]]) * dB * dK + len(rows_of[Lb[b]]) * dK * r_k[k])
                         for b in bs for k in ks if (b * len(Lk) + k) in Ym)
            R = np.zeros((len(rows_B), rK))
            if blocks < 0.5 * dense:
                cols = {k: np.searchsorted(rows_K, rows_of[Lk[k]]) for k in ks}
                _count("projection route blocks", 1)
                for b in bs:
                    Gb = groups[Lb[b]]
                    rb = np.searchsorted(rows_B, rows_of[Lb[b]])
                    Rb = np.zeros((len(rb), rK))
                    for k in ks:
                        Yp = Ym.get(b * len(Lk) + k)
                        if Yp is None:
                            continue
                        Y2 = Yp.transpose(0, 2, 1, 3).reshape(dB, dK)
                        Gk = groups[Lk[k]]
                        if dB * dK * r_k[k] + len(rb) * dB * r_k[k] <= len(rb) * dB * dK + len(rb) * dK * r_k[k]:
                            Rb[:, cols[k]] += Gb @ (Y2 @ Gk.T)
                        else:
                            Rb[:, cols[k]] += (Gb @ Y2) @ Gk.T
                    R[rb] += Rb
                out[m][np.ix_(rows_B, rows_K)] += R
                continue
            _count("projection route dense", 1)
            GK = np.zeros((rK, len(ks) * dK))                              # (rows_K, len(ks) dK)
            for j, k in enumerate(ks):
                GK[np.searchsorted(rows_K, rows_of[Lk[k]]), j * dK:(j + 1) * dK] = groups[Lk[k]]
            for b in bs:
                Yrow = np.zeros((dB, len(ks) * dK))
                Yrow5 = Yrow.reshape(nA, nB, len(ks), nAk, nBk)     # (a view: each block written once, transposed)
                for j, k in enumerate(ks):
                    Yp = Ym.get(b * len(Lk) + k)
                    if Yp is not None:
                        Yrow5[:, :, j] = Yp.transpose(0, 2, 1, 3)
                R[np.searchsorted(rows_B, rows_of[Lb[b]])] += groups[Lb[b]] @ (Yrow @ GK.T)
            out[m][np.ix_(rows_B, rows_K)] += R
    def _contract(self, DA, DB, rows, C, Wlist, Y):
        """Y[(pair, m)] (a, A, b, B) += sum_x DA[a, A, xA] DB[b, B, xB] W_eff[row](xA, xB) for the rows of one path pair"""
        nA, nAk = DA.shape[:2]; nB, nBk = DB.shape[:2]
        XA, XB = int(np.prod(DA.shape[2:])), int(np.prod(DB.shape[2:]))
        DA, DB = np.ascontiguousarray(DA.reshape(nA * nAk, XA)), np.ascontiguousarray(DB.reshape(nB * nBk, XB))
        DAT, DBT = DA.T, DB.T           # (F-ordered views, the operands of dgemm below)
        u, v = nA * nAk, nB * nBk
        # (rows per chunk: the effective tensors and the intermediates of the chunk within chunk_bytes)
        step = max(1, int(self.chunk_bytes // (8 * (XA * XB + max(XA * v, XB * u) + u * v))))
        for c0 in range(0, len(rows), step):
            rs = rows[c0:c0 + step]
            R = len(rs)
            sec = _section("  numpy route: W_eff = C W")
            sec.__enter__()
            if isinstance(Wlist, np.ndarray):
                Cm = np.zeros((R, len(Wlist)))
                for i, r in enumerate(rs):
                    for w, c in C[r].items():
                        Cm[i, w] = c
                Weff = Cm @ Wlist
            else:
                # (the stacked W would exceed chunk_bytes)
                Weff = np.zeros((R, XA * XB))
                for i, r in enumerate(rs):
                    for w, c in C[r].items():
                        Weff[i] += c * Wlist[w]
            Weff = Weff.reshape(R, XA, XB)
            sec.__exit__()
            if MIXED_STATS:
                _count("numpy route: chunks, rows, W_eff GFLOP, T GFLOP, E GFLOP, u, v, XA, XB (sums)", 1, R,
                       2e-9 * R * (len(Wlist) if isinstance(Wlist, np.ndarray) else 1) * XA * XB,
                       2e-9 * R * min(XA * XB * v, XA * XB * u), 2e-9 * R * min(XA * u * v, XB * u * v), u, v, XA, XB)
            sec = _section("  numpy route: T = W_eff D")
            sec.__enter__()
            if _MIXED_KEYS:
                import time as _t
                _ch = [_t.perf_counter()]
            if XA * XB * v + XA * u * v <= XA * XB * u + XB * u * v:
                T = (Weff.reshape(R * XA, XB) @ DB.T).reshape(R, XA, v)          # (R, xA, bB)
                by_A = True
            else:
                T = (Weff.transpose(0, 2, 1).reshape(R * XB, XA) @ DA.T).reshape(R, XB, u)
                by_A = False
            sec.__exit__()
            sec = _section("  numpy route: Y += D T")
            sec.__enter__()
            if _MIXED_KEYS:
                _ch.append(_t.perf_counter())
            # E_r = DA T_r (by_A: einsum("ux,rxv->ruv")) or T_r^T DB^T (einsum("vy,ryu->ruv")), each accumulated into
            # Y by the matrix product itself (dgemm with beta = 1, in the transposed, Fortran-ordered view of the
            # C-ordered Y entry): no E of the chunk, no second pass to add it (Fe2+/water 2.50 A K1: 1.15e6
            # additions, 1164 s)
            if R > 1 and 2 * XA * u * v * (1 if by_A else XB / XA) < BATCH_E_FLOPS:
                # (small rows: E of all rows of the chunk as one matrix product, then one addition per row; the
                #  per-row dgemm of these is dominated by its call and thread overhead with several workers, reduced
                #  Cu2+/water 2.00 A K1 4 x 8: median 0.23 ms for 0.1 MFLOP)
                if by_A:
                    Eall = (DA @ T.transpose(1, 0, 2).reshape(XA, R * v)).reshape(u, R, v)
                    Erow = lambda i: Eall[:, i, :]
                else:
                    Eall = (T.transpose(0, 2, 1).reshape(R * u, XB) @ DBT).reshape(R, u, v)
                    Erow = lambda i: Eall[i]
                for i, r in enumerate(rs):
                    key = r[:2]
                    y = Y.get(key)
                    if y is not None and y.shape == (nA, nAk, nB, nBk) and y.flags.c_contiguous:
                        y.reshape(u, v)[...] += Erow(i)
                    else:
                        e = np.ascontiguousarray(Erow(i)).reshape(nA, nAk, nB, nBk)
                        Y[key] = y + e if y is not None else e
                rs = ()
            for i, r in enumerate(rs):
                key = r[:2]
                Tr = T[i]
                y = Y.get(key)
                if y is not None and y.shape == (nA, nAk, nB, nBk) and y.flags.c_contiguous and y.dtype == np.float64 \
                        and Tr.dtype == np.float64:
                    c = y.reshape(u, v).T                                           # (v, u), F-ordered view of y
                    if by_A:
                        out = _dgemm(1.0, Tr.T, DAT, 1.0, c, overwrite_c=True)       # (v, x) (x, u)
                    else:
                        out = _dgemm(1.0, DBT, Tr.T, 1.0, c, trans_a=True, trans_b=True, overwrite_c=True)
                    if not np.shares_memory(out, y):
                        y += out.T.reshape(y.shape)
                    continue
                e = (DA @ Tr if by_A else Tr.T @ DB.T).reshape(nA, nAk, nB, nBk)  # (a fresh C-ordered array)
                if y is not None and y.shape == e.shape:
                    fast_np.iadd(y, e)               # (in place: the entries own their memory)
                else:
                    Y[key] = y + e if y is not None else e
            sec.__exit__()
            if _MIXED_KEYS:
                import json, bridge_parallel
                with open(_MIXED_KEYS, "a") as fh:
                    fh.write(json.dumps({"w": bridge_parallel.worker_index(), "kind": "chunk", "R": R, "u": u, "v": v,
                                         "XA": XA, "XB": XB, "nW": len(Wlist), "by_A": by_A,
                                         "dt_T": _ch[1] - _ch[0], "dt_E": _t.perf_counter() - _ch[1]}) + "\n")
    def _contract_hummr(self, f, structs, C, wid, quad, Y, path_bytes):
        """Y[(pair, m)] += sum_w C[row, w] E_w: E_w of the structure (and order) w with the H slots of fragment f
        contracted inside hummr (_contracted_density, cached) and the other fragment's layout density open"""
        g = 1 - f
        secs = ((quad[0], quad[1]), (quad[2], quad[3]))
        terms = {}                                  # (w, path f, path g) -> [(row, coefficient)]
        for r, row in C.items():
            for w, c in row.items():
                terms.setdefault((w, r[2 + f], r[2 + g]), []).append((r[:2], c))
        S_letters = {"i0": "i", "i1": "k"}
        wlist = list(wid)
        kinds_f = structs[wlist[0][0]]["kinds"][f]
        # the open density of f (numpy route) if it is available, or if it has several structures per path and fits
        # where it is kept (all paths: the held densities for A, the cache for B; otherwise it is rebuilt for every
        # transition of the other fragment, Be2 cc-pVDZ: 1.3 GB ccaa four times, 39 s instead of 18 s for the weak
        # orders 0 and 1); otherwise the hummr contractions per structure
        dense = (f == self._outer and kinds_f in self._held) or (f, kinds_f) + secs[f] in self._dens.data
        if not dense and path_bytes <= self.dense_bytes:
            n_paths = len({qf for _, qf, _ in terms})
            fits = n_paths * path_bytes <= (self.held_bytes if f == self._outer else self._dens.max_bytes)
            dense = len({(w, qf) for w, qf, _ in terms}) >= (DENSE_MIN_STRUCTURES if fits else DENSE_MIN_REBUILT) * n_paths
        # (dense: the open density of f, fetched once for all structures of this call, all of the same leg kinds)
        with _section("  hummr route: open density of f"):
            Df = self._held_density(f, kinds_f, secs[f]) if dense else None
        Dperm = {}          # (path, H slots of f) -> the open density with the H slots last, contiguous (bra ket S, H)
        Dg_pairs = {}       # (path, slots of g) -> the other fragment's density with its S slots on the coupling pairs
        # (sorted by the path and the H slots of f, so only one such copy is held at a time)
        H_of = lambda w: tuple(r[0] for r in structs[wlist[w][0]]["roles"][f])
        groups, held = {}, [0]      # (Dg, specs, shape of F) -> the collected terms (group_bytes, _flush_group)
        with _section("  hummr route: batches (SVD, hummr F_Q)"):
            batched = self._batch_contracted(f, structs, wlist, terms, secs) if not dense and BATCH_ENABLED else {}
        for (w, qf, qg), rows in sorted(terms.items(), key=lambda t: (repr(t[0][1]), H_of(t[0][0]))):
            key, m = wlist[w]
            st = structs[key]
            kinds, roles = st["kinds"], st["roles"]
            with _section("  hummr route: open density of g"):
                Dg = self._density(g, kinds[g], *secs[g]).get(qg)
            if Dg is None:
                continue
            J = st["J"][m]
            if f == 1:
                n_HA = sum(1 for r in roles[0] if r[0] == "H")
                J = J.transpose(list(range(n_HA, J.ndim)) + list(range(n_HA)))
            if dense:
                # (the open density of f, contracted over its H slots with numpy: F as _contracted_density)
                def make(J=J, roles=roles, qf=qf):
                    D = Df.get(qf)
                    if D is None:
                        return None
                    H_axes = tuple(2 + j for j, r in enumerate(roles[f]) if r[0] == "H")
                    if (qf, H_axes) not in Dperm:
                        Dperm.clear()
                        rest = [a for a in range(D.ndim) if a not in H_axes]
                        Dt = D.transpose(rest + list(H_axes))
                        if self.keep is not None:
                            # (the S slots, now right after bra and ket, on the coupling pairs only)
                            if self._keep_slice is not None:
                                Dt = Dt[(slice(None),) * 2 + (self._keep_slice,) * (len(rest) - 2)]
                            else:
                                for ax in range(len(rest) - 2):
                                    Dt = np.take(Dt, self.keep, axis=2 + ax)
                        Dperm[qf, H_axes] = fast_np.contiguous(Dt)
                    Dp = Dperm[qf, H_axes]
                    n_H = len(H_axes)
                    out_shape = Dp.shape[:Dp.ndim - n_H] + J.shape[n_H:]
                    X_H = int(np.prod(Dp.shape[Dp.ndim - n_H:]))
                    return (Dp.reshape(-1, X_H) @ J.reshape(X_H, -1)).reshape(out_shape)
                with _section("  hummr route: F from the open density"):
                    F = self._fcache.get((f, key, m, qf, secs[f]), make)
            elif (w, qf) in batched:
                with _section("  hummr route: F of a batch (F_Q R_w)"):
                    F = batched[w, qf]()
            else:
                def single(J=J, kinds=kinds, roles=roles, qf=qf):
                    ROUTE_CALLS["single"] += 1
                    return self._contracted_memo(f, kinds[f], roles[f], J, qf, secs[f][0], secs[f][1], "single")
                with _section("  hummr route: F single (cached)"):
                    F = self._fcache.get((f, key, m, qf, secs[f]), single)
            if F is None:
                continue
            sw = self.sw
            if self.keep is not None:
                sw = self.sw[self.keep]
                g_slots = tuple(r[0] for r in roles[g])
                if (qg, g_slots) not in Dg_pairs:
                    Dg_pairs[qg, g_slots] = self._on_pairs(Dg, g_slots)
                Dg = Dg_pairs[qg, g_slots]
            sf, sg = ("aA", "bB") if f == 0 else ("bB", "aA")
            spec_F = sf + "".join(S_letters[r[1]] for r in roles[f] if r[0] == "S") \
                        + "".join(r[1] for r in roles[g] if r[0] == "H")
            spec_g = sg + "".join(S_letters[r[1]] if r[0] == "S" else r[1] for r in roles[g])
            S_used = [S_letters[r[1]] for r in roles[f] if r[0] == "S"]
            # (the sigma factors folded into the smaller operand, then one tensordot with the threaded copies of
            #  fast_np, todo_bridge_performance.md R3/R4)
            if self.group_bytes:
                # (collected: the terms of one contraction against the same Dg, _flush_group)
                gkey = (id(Dg), spec_F, spec_g, tuple(S_used), F.shape)
                grp = groups.get(gkey)
                if grp is None:
                    grp = groups[gkey] = {"Dg": Dg, "sw": sw, "spec": (spec_F, spec_g, S_used), "F": [], "rows": [],
                                          "rk": set(), "bytes": 0,
                                          "e_bytes": 8 * F.shape[0] * F.shape[1] * Dg.shape[0] * Dg.shape[1]}
                new_rk = {rk for rk, _ in rows} - grp["rk"]
                grp["F"].append(F); grp["rows"].append(rows); grp["rk"] |= new_rk
                # (the F, and the E of the terms and of the rows: an upper limit of what the flush holds)
                added = F.nbytes + grp["e_bytes"] * (1 + len(new_rk))
                grp["bytes"] += added; held[0] += added
                if grp["bytes"] >= self.group_bytes:
                    held[0] -= grp["bytes"]
                    self._flush_group(groups.pop(gkey), Y)
                elif held[0] >= 2 * self.group_bytes:
                    for gk in list(groups):
                        self._flush_group(groups.pop(gk), Y)
                    held[0] = 0
                continue
            with _section("  hummr route: F x open density of g"):
                E = _scaled_pair_contract(spec_F, F, spec_g, Dg, S_used, sw, "aAbB")
            if MIXED_STATS:
                _count("term-by-term: terms, rows, E GB", 1, len(rows), E.nbytes * len(rows) / 1e9)
            t_acc = _section("  hummr route: accumulation into Y")
            t_acc.__enter__()
            for rk, c in rows:
                if rk in Y and Y[rk].shape == E.shape:
                    fast_np.iadd(Y[rk], E, c)        # (in place: the entries own their memory)
                else:
                    Y[rk] = Y[rk] + c * E if rk in Y else c * E
            t_acc.__exit__()
        for gk in list(groups):
            self._flush_group(groups.pop(gk), Y)
    def _flush_group(self, grp, Y):
        """Y[rk] += sum_t C[rk, t] contract(F_t, Dg) for the collected terms t of one contraction (the same specs,
        the same Dg): with fewer rows than terms the F are combined first (G_r = sum_t C[r, t] F_t, one contraction
        per row), otherwise the stacked F are contracted at once and combined after (E_r = sum_t C[r, t] E_t), each
        as one matrix product; then one addition per row instead of one per (term, row)"""
        Fs, rows_t = grp["F"], grp["rows"]
        spec_F, spec_g, S_used = grp["spec"]
        T = len(Fs)
        rk_index = {}
        for rows in rows_t:
            for rk, _ in rows:
                rk_index.setdefault(rk, len(rk_index))
        R = len(rk_index)
        with _section("  hummr route: grouped: stack and combine F"):
            Cm = np.zeros((R, T))
            for t, rows in enumerate(rows_t):
                for rk, c in rows:
                    Cm[rk_index[rk], t] += c
            shape = Fs[0].shape
            # (one preallocated stack filled by threaded copies: np.stack copies on one thread, 73 s of Fe2+/water
            #  2.50 A K1)
            Fst = np.empty((T,) + shape, dtype=np.result_type(*Fs))
            for t, F in enumerate(Fs):
                fast_np.copy_into(Fst[t], F)
            Fst = Fst.reshape(T, -1)
            if R < T:
                X, mix = (Cm @ Fst).reshape((R,) + shape), None
            else:
                X, mix = Fst.reshape((T,) + shape), Cm
            Fst = None
        z = next(l for l in "zyxwvutsrqponmlj" if l not in spec_F + spec_g)
        with _section("  hummr route: grouped: contraction with g"):
            E = _scaled_pair_contract(z + spec_F, X, spec_g, grp["Dg"], S_used, grp["sw"], z + "aAbB")
            X = None
            if mix is not None:
                E = (mix @ E.reshape(T, -1)).reshape((R,) + E.shape[1:])
        if MIXED_STATS:
            _count("grouped: groups, terms, rows (term-by-term), rows (grouped)", 1, T, sum(len(r) for r in rows_t), R)
            _count("grouped: E GB term-by-term, grouped", grp["e_bytes"] * sum(len(r) for r in rows_t) / 1e9,
                   grp["e_bytes"] * R / 1e9)
        with _section("  hummr route: grouped: accumulation into Y"):
            for rk, i in rk_index.items():
                e = E[i]
                if rk in Y and Y[rk].shape == e.shape:
                    fast_np.iadd(Y[rk], e)           # (in place: the entries own their memory)
                else:
                    Y[rk] = Y[rk] + e if rk in Y else np.array(e)
    def _batch_contracted(self, f, structs, wlist, terms, secs):
        """{(w, path f): () -> F_w} for the structures of this call batched by their slot pattern on f and path
        (BATCH_MIN_STRUCTURES): one _contracted_density call per pattern with the column-compressed stack of their J"""
        groups = {}
        for (w, qf, _) in terms:
            key, m = wlist[w]
            if (f, key, m, qf, secs[f]) in self._fcache.data:
                continue
            pattern = tuple(r[0] for r in structs[key]["roles"][f])
            groups.setdefault((pattern, qf), {})[w] = None
        out = {}
        for (pattern, qf), ws in groups.items():
            ws = list(ws)
            if len(ws) < BATCH_MIN_STRUCTURES:
                continue
            st0 = structs[wlist[ws[0]][0]]
            kinds, roles = st0["kinds"][f], st0["roles"][f]
            n_H, n_S = pattern.count("H"), pattern.count("S")
            n_s = self.n_wf[f] if self.keep is None else len(self.keep)
            lead = len(self.ops[f].vectors(secs[f][0])) * len(self.ops[f].vectors(secs[f][1])) * n_s ** n_S
            Js, shapes = [], []
            for w in ws:
                key, m = wlist[w]
                J = structs[key]["J"][m]
                if f == 1:
                    n_HA = sum(1 for r in structs[key]["roles"][0] if r[0] == "H")
                    J = J.transpose(list(range(n_HA, J.ndim)) + list(range(n_HA)))
                shapes.append(J.shape[n_H:])
                Js.append(J.reshape(self.n_wf[f] ** n_H, -1))
            Jall = np.hstack(Js)
            with _section("batch SVD of the J stacks"):
                U, sv, Vt = np.linalg.svd(Jall, full_matrices=False)
            r = int(np.sum(sv > BATCH_RANK_RTOL * sv[0])) if sv.size and sv[0] > 0 else 0
            if r == 0 or 8 * lead * r > BATCH_MAX_CHUNKS * self.chunk_bytes:
                continue
            FQ = self._contracted_memo(f, kinds, roles, U[:, :r].reshape((self.n_wf[f],) * n_H + (r,)), qf,
                                       secs[f][0], secs[f][1], "batched")
            ROUTE_CALLS["batched"] += 1
            ROUTE_CALLS["batched_structures"] += len(ws)
            R = sv[:r, None] * Vt[:r]
            if FQ is None:
                for w in ws:
                    out[w, qf] = lambda: None
                continue
            head = FQ.shape[:-1]
            FQ2 = FQ.reshape(-1, r)
            c0 = 0
            for w, shape, Jw in zip(ws, shapes, Js):
                n = Jw.shape[1]
                out[w, qf] = (lambda Rw=np.ascontiguousarray(R[:, c0:c0 + n]), shape=tuple(shape), FQ2=FQ2, head=head:
                              (FQ2 @ Rw).reshape(head + shape))
                c0 += n
        return out
    def _contracted_memo(self, f, kinds, roles, J, qf, bsec, ksec, route):
        """_contracted_density through the memo (key: the contents; the stored result read-only)"""
        def make():
            F = _contracted_density(self.ops[f], kinds, roles, J, qf, bsec, ksec, self.n_wf[f], self.keep, route=route)
            if F is not None:
                F.flags.writeable = False
            return F
        if not self._memo.max_bytes:
            return make()
        key = (f, kinds, repr(roles), repr(qf), bsec, ksec, _digest(J))
        return self._memo.get(key, make)
    def _held_density(self, f, kinds, sec):
        """the open density of fragment f, held for the current transition of the outer fragment (f = _outer, within
        held_bytes in total), otherwise from the cache"""
        if f == getattr(self, "_outer", 0):
            if kinds not in self._held:
                D = self._density(f, kinds, *sec)
                if sum(ByteLRU._size(v) for v in self._held.values()) + ByteLRU._size(D) <= self.held_bytes:
                    self._held[kinds] = D
                return D
            return self._held[kinds]
        return self._density(f, kinds, *sec)
