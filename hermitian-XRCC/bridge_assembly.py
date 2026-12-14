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
Assembly of the exact-bridge ansatz from the spin-adapted ingredients (step 5), K strong pairs: the overlap.

A fragment state is |Psi_I S_I> = sum_parts [w_I(part)^{S_w} x s(c)^{s}]^{S_I} (strong_split.py: weak part w first,
the coupled strong configuration c of spin s second (bridge_tables.StrongConfigs; for K = 1 s = 0 for the occupations
0, 2 and 1/2 for 1), the strong creators left of the weak part; for K > 1 the sequentially coupled components of the
splitting are recoupled to this form, StrongConfigs.recouple).
For a product state, coupled A first to the total spin S (here the singlet), the strong creators of B are moved to the
left of the weak part of A (sign (-1)^{N(w_A) n(c_B)}) and the spins are recoupled (9j)

    [[w_A s_A]^{S_A} [w_B s_B]^{S_B}]^S = sum_{S_w S_s} [S_A S_B S_w S_s]^{1/2} {S_wA s_A S_A; S_wB s_B S_B; S_w S_s S}
                                           [[w_A w_B]^{S_w} [s_A s_B]^{S_s}]^S,

into a weak dimer state (XR's coupled product of the weak bases, A first) and a bridge state (bridge_tables.py).  The
overlap operator of the corresponding-orbital basis factorizes, S = T_B (x) S_w, T_B the exact one of the strong pairs
(even, spin scalar, on the bridge) and S_w the one of the weak pairs, whose order-k terms are XR's own overlap terms
(get_xr_result_spin_adapt.overlap_terms) between the weak bases with the strong pairs removed from the inter-fragment S.
For S = 0, S_w = S_s, and

    S^(k)[P, P'] = sum c_P(parts) c_P'(parts') t_B[b, b'](S_s) S_w^(k)[(w_A w_B), (w'_A w'_B)](S_w = S_s).
"""

import itertools
import numpy as np
import opt_einsum as oe
from sympy import Rational
from sympy.physics.wigner import wigner_9j
from functools import lru_cache
from qode.util import struct, timer
from qode.util.dynamic_array import dynamic_array, wrap, cached
from qode.math.tensornet import raw
from get_ints import tensor_wrapper, pair_compressed, factorized_wrapper
from get_xr_result_spin_adapt import S_term_blocks
import XR_term
import diagram_lists as D
from bridge_tables import BridgeTables, occupation, spin2
from strong_split import WEAK_BASIS_RTOL


@lru_cache(maxsize=None)
def ninej2(*args2):
    """9j symbol of the doubled arguments (row-wise)"""
    return float(wigner_9j(*[Rational(a, 2) for a in args2], prec=None))


def _per_fragment_mos(strong_mo):
    """[[MO indices of fragment 0], [of fragment 1]] from a number or list (the same on both fragments) or a pair of
    lists (per fragment)"""
    if np.ndim(strong_mo) == 2 or (isinstance(strong_mo, (list, tuple)) and len(strong_mo) == 2
                                   and all(isinstance(x, (list, tuple, np.ndarray, range)) for x in strong_mo)):
        return [[int(x) for x in np.atleast_1d(m)] for m in strong_mo]
    return [[int(x) for x in np.atleast_1d(strong_mo)]] * 2


def weak_overlap_ints(ints, strong_mo):
    """ints with the strong pairs (MO indices strong_mo, a number or a list on both fragments, or a pair of lists per
    fragment) removed from the
    inter-fragment blocks of the symmetric S (the S of the weak overlap series; in the corresponding-orbital basis S_AB
    is diagonal).  For a pair-compressed S (get_ints with pair_thresh) the weak S is the product of the pair factors
    without the strong pairs, returned as S_factors (precontract_pairs.precontract_S, diagrams/pair_slots.py)"""
    strong_mo = _per_fragment_mos(strong_mo)
    S = ints[0].S
    factors = getattr(ints[0], "S_factors", None)
    if factors is None:
        def block(i, j):
            B = np.array(raw(S[i, j]), dtype=float, copy=True)
            if i != j:
                B[strong_mo[i], :] = 0.0
                B[:, strong_mo[j]] = 0.0
            return B
        S_raw = dynamic_array(block, S.ranges)
        return (struct(S=wrap(S_raw, [cached, tensor_wrapper(timer())])),) + tuple(ints[1:])
    def weak_factors(i, j):
        L, R = factors[i, j]
        # a strong pair is the factor column on its strong orbital (unit vectors in the corresponding orbitals)
        norms = np.linalg.norm(L, axis=0) * np.linalg.norm(R, axis=0)
        on_strong = np.zeros(L.shape[1], dtype=bool)
        for mo_i, mo_j in zip(strong_mo[i], strong_mo[j]):
            col = np.abs(L[mo_i]) * np.abs(R[mo_j]) > 0.5 * norms
            if col.sum() != 1:
                raise RuntimeError(f"weak_overlap_ints: no unique strong pair (MOs {mo_i}, {mo_j}) among the pair factors of S[{i}, {j}]")
            on_strong |= col
        keep = ~on_strong
        if not keep.any():
            return np.zeros((L.shape[0], 1)), R[:, :1]
        return L[:, keep], R[:, keep]
    w_factors = dynamic_array([cached, weak_factors], factors.ranges)
    S_raw = pair_compressed(dynamic_array(lambda i, j: np.asarray(raw(S[i, j])), S.ranges), w_factors)
    return (struct(S=wrap(S_raw, [cached, factorized_wrapper(w_factors, timer())]), S_factors=w_factors),) + tuple(ints[1:])


def product_states(states, target_mult=1, target_charge=0):
    """the product states (sector A, i_A, sector B, i_B) coupled to the total charge and multiplicity, in the order of
    the prototype (bridge_det.setup): sector pairs sorted, charges adding up to target_charge, multiplicities that can
    couple to target_mult (the singlet: equal multiplicities)"""
    keys = [sorted((chg, mult) for chg, by_mult in states[f].items() for mult, vecs in by_mult.items() if len(vecs)) for f in range(2)]
    S2 = target_mult - 1
    out = []
    for kA in keys[0]:
        for kB in keys[1]:
            if kA[0] + kB[0] == target_charge and abs(kA[1] - kB[1]) <= S2 <= kA[1] + kB[1] - 2 \
                    and (kA[1] + kB[1] - S2) % 2 == 0:
                for iA in range(len(states[0][kA[0]][kA[1]])):
                    for iB in range(len(states[1][kB[0]][kB[1]])):
                        out.append((kA, iA, kB, iB))
    return out


def active_integrals(ints, n_core, n_act):
    """the biorthogonal integrals of the active orbitals with the frozen core folded in, per fragment block:
    M[f1, f2] (n_act x n_act) = T + sum_n U[n] + sum_core (2 <p c|q c> - <p c|c q>) and the physical
    G[f1..f4][p, q, r, s] = <p q|r s> (creators p, q, annihilators r, s, electron 1 p -> r, electron 2 q -> s;
    H = sum M a+_p a~_q + 1/2 sum G a+_p a+_q a~_s a~_r).  XR's spatial V is half of it, <p q|r s> = 2 V[p, q, r, s]
    (verified against the brute-force integrals, Be2 6-31G)"""
    bior = ints[1]
    n_core, n_act = [int(x) for x in np.broadcast_to(n_core, 2)], [int(x) for x in np.broadcast_to(n_act, 2)]
    act = [slice(n_core[f], n_core[f] + n_act[f]) for f in range(2)]
    core = [slice(0, n_core[f]) for f in range(2)]
    blk = lambda X, *idx: np.asarray(raw(X[idx]))
    M, V = {}, {}
    for f1, f2 in itertools.product(range(2), repeat=2):
        m = blk(bior.T, f1, f2) + sum(blk(bior.U, nuc, f1, f2) for nuc in range(2))
        for g in range(2):
            m = m + 4 * oe.contract("pcqc->pq", blk(bior.V, f1, g, f2, g)[:, core[g], :, core[g]]) \
                  - 2 * oe.contract("pccq->pq", blk(bior.V, f1, g, g, f2)[:, core[g], core[g], :])
        M[f1, f2] = m[act[f1], act[f2]]
    for fs in itertools.product(range(2), repeat=4):
        V[fs] = 2 * blk(bior.V, *fs)[tuple(act[f] for f in fs)]
    return M, V



# XR_BRIDGE_MEMDEBUG=1: per stage of BridgeAssembly.compute the time, the peak RSS (sampled every 0.2 s by a thread)
# and memory_report at its end (where the bridge's memory goes, see the Cu2+ K = 1 scans: ~90 GB at 1.80 A)
import os as _os
import time as _time
# XR_BRIDGE_ANALYSIS=1 (projected assembly): the ranks of the product-state components per weak sector, the size of
# the weak-dimer contractions against a fragment-level projection, and per sector block of the order-2 terms its
# evaluation time and the largest projected contribution (screening potential); with XR_KERNEL_STATS=1 also the
# hummr kernel recomputations by (S_w, term)
BRIDGE_ANALYSIS = _os.environ.get("XR_BRIDGE_ANALYSIS", "") == "1"

def _kernel_context(ctx):
    try:
        from hummr_dens import streamed
    except ImportError:
        return
    streamed.KERNEL_CONTEXT[0] = ctx
BRIDGE_MEMDEBUG = _os.environ.get("XR_BRIDGE_MEMDEBUG", "") == "1"
# drop the memoized diagram blocks of diagrammatic_expansion.blocks after each dimer_matrix of the bridge (they are
# not reused there; XR_BRIDGE_DROP_BLOCKS=0 keeps them, for comparisons)
DROP_BLOCK_RESULTS = _os.environ.get("XR_BRIDGE_DROP_BLOCKS", "1") != "0"


try:
    from hummr_dens import cache_audit
except ImportError:
    class cache_audit:
        set_phase = staticmethod(lambda name: None)

# Between the weak spin blocks (XR_BRIDGE_BLOCK_RELEASE=1, default): the kernel memo goes to the disk spill (read
# back on its next request, never recomputed; kept in memory without a spill directory), the embedded vectors of the
# sigma routes are dropped (rebuilt on request, a scatter of the state vectors), and malloc_trim(0) returns the free
# arena pages (heap.trim before 2026-12-12 only trimmed when the free arena bytes grew, which they do not when freed
# pages are reused; it now also tests the resident memory beyond the live malloc data).
# The (11|3) triplet K=1 entered its largest block with 69 GB, of them 6.5 GB memo, 1.8 GB embedded vectors and
# ~12 GB free arena pages, and its order-2 potential terms there need more than 36 GB on top.
BLOCK_RELEASE = _os.environ.get("XR_BRIDGE_BLOCK_RELEASE", "1") == "1"
# The order of the weak spin blocks (XR_BRIDGE_BLOCK_ORDER): "size" (default) the largest dimension first, i.e. at the
# lowest memory (the blocks add up into the same matrices, the order changes nothing else), "spin" ascending S_w.
BLOCK_ORDER = _os.environ.get("XR_BRIDGE_BLOCK_ORDER", "size")

def _release_block_caches(mon, S2w):
    """after the terms of one weak spin: collects the blocks of its terms (reference cycles), whose pre-contraction
    caches then drop their intermediates from the shared caches (precontract._forget_storage; no later S_w uses them);
    with BLOCK_RELEASE also the kernel memo (to the disk spill) and the embedded vectors, then malloc_trim"""
    import gc
    import precontract as _pc
    before = dict(_pc.FORGET_STATS)
    gc.collect()
    if mon:
        mon.stage(f"S2w {S2w}: pre-contraction caches of the block dropped ({_pc.FORGET_STATS['storages'] - before['storages']} "
                  f"storages, {_pc.FORGET_STATS['entries'] - before['entries']} intermediates, "
                  f"{(_pc.FORGET_STATS['bytes'] - before['bytes']) / 1e9:.2f} GB in the LRU caches)")
    if not BLOCK_RELEASE:
        return
    memo = emb = rest = 0
    try:
        from hummr_dens import streamed
        if streamed.SPILL_DIR is not None:
            memo = streamed._kernel_memo_bytes[0]
            streamed._kernel_memo_evict(0)
            memo -= streamed._kernel_memo_bytes[0]
        for p in list(streamed.INSTANCES):
            sr = getattr(p, "_sigma_route", None)
            if sr is not None and getattr(sr, "_emb", None):
                emb += sum(sum(getattr(a, "nbytes", 0) for a in (v if isinstance(v, (list, tuple)) else
                                                                  v.values() if isinstance(v, dict) else [v]))
                           for v in sr._emb.values())
                sr._emb.clear()
            if sr is not None and hasattr(sr, "clear_rest"):
                rest += sr.clear_rest()
    except ImportError:
        pass
    gc.collect()
    import heap
    trimmed = 0
    if heap._libc is not None:
        r0 = heap.rss()
        heap._libc.malloc_trim(0)
        trimmed = max(r0 - heap.rss(), 0)
        heap.mark_trimmed()
    if mon:
        mon.stage(f"S2w {S2w}: released between blocks (kernel memo {memo / 1e9:.2f} GB to the spill, embedded vectors "
                  f"{emb / 1e9:.2f} GB, open-index cache {rest / 1e9:.2f} GB, malloc_trim {trimmed / 1e9:.2f} GB)")
    else:
        print(f"bridge S2w {S2w}: released kernel memo {memo / 1e9:.2f} GB (spill), embedded vectors {emb / 1e9:.2f} GB, "
              f"open-index cache {rest / 1e9:.2f} GB, "
              f"malloc_trim {trimmed / 1e9:.2f} GB", flush=True)
    if BIG_ARRAYS:
        big_array_census(f"after S2w {S2w}")
    if TRACE_MALLOC:
        trace_malloc_report(f"after S2w {S2w}")

# XR_BRIDGE_BIGARRAYS=1 (diagnostics): after each weak spin block, the numpy arrays above 10 MB that Python objects
# still reference, grouped by their holder (container type, owner class and attribute / key), to find what stays alive
BIG_ARRAYS = _os.environ.get("XR_BRIDGE_BIGARRAYS", "0") == "1"
# XR_STACK_ON_USR1=1 (diagnostics): the Python stacks of all threads to stderr on SIGUSR1 (faulthandler; no cost until
# then), e.g. sent by a watchdog when the RSS jumps, to find the allocation site of a transient peak
if _os.environ.get("XR_STACK_ON_USR1", "0") == "1":
    import faulthandler as _fh, signal as _signal, sys as _sys
    _fh.register(_signal.SIGUSR1, file=_sys.stderr, all_threads=True)
# with it, XR_BRIDGE_BIGARRAYS_EVERY=<s>: also during the terms, between transitions (heap.PERIODIC), the RSS, heap,
# cache inventory and census at most every <s> seconds (where the memory grows within one long stage)
BIG_ARRAYS_EVERY = float(_os.environ.get("XR_BRIDGE_BIGARRAYS_EVERY", "0"))

def _periodic_census():
    import heap, time as _t
    i = heap.info()
    print(f"PERIODIC [{_t.strftime('%H:%M:%S')}] RSS {heap.rss() / 1e9:.2f} GB, heap in use "
          f"{(i.uordblks if i else 0) / 1e9:.2f} / free {(i.fordblks if i else 0) / 1e9:.2f} / mmapped "
          f"{(i.hblkhd if i else 0) / 1e9:.2f} GB", flush=True)
    if CACHE_INVENTORY:
        print(f"PERIODIC caches {cache_inventory()}", flush=True)
    big_array_census("periodic", top=12)

if BIG_ARRAYS and BIG_ARRAYS_EVERY > 0:
    import heap as _heap
    _heap.PERIODIC.append([BIG_ARRAYS_EVERY, _periodic_census, _time.monotonic()])

def big_array_census(tag, min_bytes=int(float(_os.environ.get("XR_BRIDGE_BIGARRAYS_MIN", "1e6"))), top=30):
    import gc
    from collections import defaultdict

    import sys as _sys
    mods = {id(m.__dict__): m.__name__ for m in list(_sys.modules.values()) if hasattr(m, "__dict__")}

    owners, chains = {}, {}

    def owner(d):
        if id(d) not in owners:
            owners[id(d)] = _owner(d)
        return owners[id(d)]

    def _owner(d):
        for r in gc.get_referrers(d):
            if getattr(r, "__dict__", None) is d:
                return type(r).__module__ + "." + type(r).__qualname__
            if isinstance(r, dict) and id(r) in mods:          # a module-level dict: <module>.<name>
                name = next((k for k, v in r.items() if v is d), "?")
                return f"{mods[id(r)]}.{name}"
            rd = getattr(r, "__dict__", None)                  # an attribute (inline values, Python >= 3.13)
            if isinstance(rd, dict) and not isinstance(r, type):
                name = next((k for k, v in rd.items() if v is d), None)
                if name is not None:
                    return f"{type(r).__module__}.{type(r).__qualname__}.{name}"
            if isinstance(r, dict):                            # an attribute: <class>.<attribute>
                name = next((k for k, v in r.items() if v is d), None)
                if isinstance(name, str):
                    inst = next((o for o in gc.get_referrers(r) if getattr(o, "__dict__", None) is r), None)
                    if inst is not None:
                        return f"{type(inst).__qualname__}.{name}"
        return None

    def chain(d, depth=6):
        """the referrer path of an unlabelled container (diagnostics): type names, with the key or attribute under
        which each holder keeps the previous object; a closure cell is followed to its function"""
        path, cur, mine = [], d, set()
        seen_ids = {id(d)}
        import types as _types
        for _ in range(depth):
            refs = gc.get_referrers(cur)
            mine.add(id(refs))
            refs = [r for r in refs if id(r) not in seen_ids and id(r) not in mine and r is not objs
                    and not isinstance(r, _types.FrameType)]
            if not refs:
                break
            r = next((x for x in refs if isinstance(x, _types.FunctionType)), refs[0])
            seen_ids.add(id(r))
            if isinstance(r, _types.FunctionType):
                path.append(f"function {r.__module__}.{r.__qualname__}")
                break
            if isinstance(r, dict):
                k = next((k for k, v in r.items() if v is cur), "?")
                path.append(f"dict[{str(k)[:40]}]")
            elif isinstance(r, tuple) and isinstance(cur, _types.CellType):
                fn = next((x for x in gc.get_referrers(r) if isinstance(x, _types.FunctionType)), None)
                if fn is not None:
                    path.append(f"closure of {fn.__module__}.{fn.__qualname__}")
                    break
                path.append(f"tuple({len(r)})")
            elif isinstance(r, (list, tuple)):
                path.append(f"{type(r).__name__}({len(r)})")
            else:
                name = next((k for k, v in getattr(r, "__dict__", {}).items() if v is cur), "")
                path.append(f"{type(r).__module__}.{type(r).__qualname__}.{name}")
            cur = r
        return " <- ".join(path)

    def describe(obj, arr):
        t = type(obj)
        if isinstance(obj, dict):
            key = next((k for k, v in obj.items() if v is arr or (isinstance(v, tuple) and any(x is arr for x in v))),
                       None)
            if len(obj) > 8 and key is not None:
                key = type(key).__name__                       # a cache: group its entries
            o = owner(obj)
            if o:
                return f"{o}.{key}"
            if id(obj) not in chains:
                chains[id(obj)] = chain(obj)
            return f"dict[{str(key)[:60]}] ({len(obj)} items) <- {chains[id(obj)]}"
        if isinstance(obj, (list, tuple)):
            return f"{t.__name__} of {len(obj)}"
        return f"{t.__module__}.{t.__qualname__}"

    seen, groups = {}, defaultdict(lambda: [0, 0, set()])
    # (arrays reachable from known structures, labelled directly: the explicit small densities of the providers)
    known = {}
    def collect(x, label, depth=0):
        if isinstance(x, np.ndarray):
            b = x
            while isinstance(getattr(b, "base", None), np.ndarray):
                b = b.base
            known.setdefault(id(b), label)
        elif isinstance(x, dict) and depth < 8:
            for v in x.values():
                collect(v, label, depth + 1)
        elif isinstance(x, (list, tuple)) and depth < 8:
            for v in x:
                collect(v, label, depth + 1)
    try:
        from hummr_dens.streamed import INSTANCES as _inst
        for p in list(_inst):
            collect(getattr(p, "active_small", None), "StreamedDensities.active_small (explicit small densities)")
            collect(getattr(p, "overlaps", None), "StreamedDensities.overlaps")
    except ImportError:
        pass
    objs = gc.get_objects()
    for obj in objs:
        try:
            refs = gc.get_referents(obj)
        except Exception:
            continue
        # arrays in tuples of atomic objects (e.g. (array, float) memo entries): the tuples are untracked by gc
        flat = []
        def untracked(r, depth=0):
            # containers gc does not track (tuples / dicts of atomic objects, e.g. {key: ndarray}): their arrays
            for x in (r.values() if isinstance(r, dict) else r):
                if isinstance(x, np.ndarray):
                    flat.append(x)
                elif isinstance(x, (tuple, dict)) and not gc.is_tracked(x) and depth < 4:
                    untracked(x, depth + 1)
        for r in refs:
            if isinstance(r, (tuple, dict)) and not gc.is_tracked(r):
                untracked(r)
            else:
                flat.append(r)
        for r in flat:
            if not isinstance(r, np.ndarray):
                continue
            b = r
            while isinstance(getattr(b, "base", None), np.ndarray):
                b = b.base
            if b.nbytes < min_bytes or id(b) in seen:
                continue
            seen[id(b)] = b.nbytes
            g = groups[known[id(b)] if id(b) in known else describe(obj, r)]
            g[0] += b.nbytes; g[1] += 1
            if len(g[2]) < 3:
                g[2].add(str(b.shape))
    total = sum(seen.values())
    print(f"BIG ARRAYS [{tag}] {len(seen)} arrays >= {min_bytes / 1e6:.0f} MB, {total / 1e9:.2f} GB", flush=True)
    for k, (nb, n, shapes) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:top]:
        print(f"BIG ARRAYS [{tag}]   {nb / 1e9:7.2f} GB in {n:5d}: {k}; shapes {', '.join(sorted(shapes))}", flush=True)

# XR_BRIDGE_TRACEMALLOC=1 (diagnostics): tracemalloc from before the weak blocks on; after each block the live traced
# allocations of numpy (domain 389047) and of Python grouped by allocation site (traceback), compared with mallinfo's
# mmapped (what neither traces is C/C++ memory)
TRACE_MALLOC = _os.environ.get("XR_BRIDGE_TRACEMALLOC", "0") == "1"

def trace_malloc_report(tag, top=25):
    import tracemalloc, heap
    if not tracemalloc.is_tracing():
        tracemalloc.start(int(_os.environ.get("XR_BRIDGE_TRACEMALLOC_FRAMES", "12")))
        print(f"TRACEMALLOC [{tag}] started; mmapped {heap._libc.mallinfo2().hblkhd / 1e9:.2f} GB", flush=True)
        return
    import gc
    gc.collect()
    snap = tracemalloc.take_snapshot()
    np_dom = snap.filter_traces([tracemalloc.DomainFilter(True, 389047)])
    py_dom = snap.filter_traces([tracemalloc.DomainFilter(False, 389047)])
    tot = lambda sn: sum(t.size for t in sn.traces)
    mi = heap._libc.mallinfo2()
    print(f"TRACEMALLOC [{tag}] live since start: numpy {tot(np_dom) / 1e9:.2f} GB ({len(np_dom.traces)}), python "
          f"{tot(py_dom) / 1e9:.2f} GB; mmapped {mi.hblkhd / 1e9:.2f} GB, heap in use {mi.uordblks / 1e9:.2f} GB", flush=True)
    for st in np_dom.statistics("traceback")[:top]:
        if st.size < 1e7:
            break
        frames = [f"{_os.path.basename(f.filename)}:{f.lineno}" for f in st.traceback]
        print(f"TRACEMALLOC [{tag}]   {st.size / 1e9:6.2f} GB in {st.count:5d}: {' < '.join(reversed(frames[-12:]))}", flush=True)

CACHE_INVENTORY = _os.environ.get("XR_BRIDGE_CACHES", "0") == "1"

def cache_inventory():
    """(XR_BRIDGE_CACHES=1, with XR_BRIDGE_MEMDEBUG) the bytes held by every cache the weak terms fill: the kernel memo,
    per density provider (hummr_dens.streamed.StreamedDensities) its explicit / reuse / transformed / batch / chunk
    caches and the v_b caches of its sigma route, the density caches of the hummr engines (the fragment's own, the
    extended and J engines of the sigma route), the pre-contraction caches; in GB"""
    GB, out = 1e9, []
    try:
        from hummr_dens import streamed
    except ImportError:
        return "(no hummr_dens)"
    out.append(f"kernel memo {streamed._kernel_memo_bytes[0] / GB:.2f} ({len(streamed._kernel_memo)})")
    engines, nb = {}, lambda d: sum(sum(a.nbytes for a in v) if isinstance(v, (list, tuple)) else
                                    sum(a.nbytes for a in v.values()) if isinstance(v, dict) else
                                    getattr(v, "nbytes", 0) for v in d.values())
    for p in sorted(list(streamed.INSTANCES), key=id):
        try:
            sr = p._sigma_route
            chunk = 0
            for v in p._chunk_memo.values():
                for part in v:
                    chunk += nb(part) if isinstance(part, dict) else sum(getattr(a, "nbytes", 0) for a in part)
            parts = [f"explicit {p._cache_bytes / GB:.2f} ({len(p._cache)})", f"reuse {p._reuse_bytes / GB:.2f}",
                     f"transformed {p._transform_bytes / GB:.2f}", f"batch {p._batch_bytes / GB:.2f}",
                     f"chunk {chunk / GB:.2f}"]
            if sr is not None:
                parts.append(f"sigma v {(sr._v_bytes + sr._v3_bytes) / GB:.2f}, emb {nb(sr._emb) / GB:.2f}, "
                             f"open-index {getattr(sr, '_rest_bytes', 0) / GB:.2f}")
            if p.memory_budget is not None:
                parts.append(f"limit {p.memory_budget / GB:.2f}")
            out.append(f"provider {id(p) % 100000}: " + ", ".join(parts))
            frag = p.fragment
            engines[id(frag._engine)] = ("own", frag._engine)
            for store in ("_sigma_ext", "_sigma_j"):
                for entry in frag.__dict__.get(store, {}).values():
                    if entry[0] is not frag:
                        engines[id(entry[0]._engine)] = (store[7:], entry[0]._engine)
        except Exception as err:    # (diagnostics only)
            out.append(f"provider {id(p) % 100000}: ({type(err).__name__}: {err})")
    for kind, eng in engines.values():
        if hasattr(eng, "memory_info"):          # CIManager::memoryInfo (bytes)
            m = eng.memory_info()
            out.append(f"engine {kind} {id(eng) % 100000}: cached engines {m['counted'] / GB:.2f} "
                       f"({int(m['engines'])}; vectors {m['vectors'] / GB:.2f}, op lists {m['engine_ops'] / GB:.2f}), "
                       f"shared ops {m['shared_ops'] / GB:.2f}, tables {m['tables'] / GB:.2f}, intermediate spaces "
                       f"{m['intermediate_spaces'] / GB:.2f} / {m['intermediate_cfgs'] / GB:.2f}, last open "
                       f"{m['last_open'] / GB:.2f}")
        elif hasattr(eng, "density_cache_info"):
            n, total, largest, peak = eng.density_cache_info()
            out.append(f"engine {kind} {id(eng) % 100000}: {total / GB:.2f} ({n}, peak {peak / GB:.2f})")
    import precontract as _pc
    out.append(f"precontract small {_pc._small_bytes / GB:.2f}, large {_pc._large_bytes / GB:.2f}")
    return "; ".join(out)

class _StageMonitor(object):
    def __init__(self):
        import threading, time as _t
        self._t, self.peak, self._stop = _t, 0, False
        self.t0 = _t.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.trace = _os.environ.get("XR_BRIDGE_TRACEMALLOC", "0") == "1"
        if self.trace:
            import tracemalloc
            tracemalloc.start(8)

    @staticmethod
    def rss():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return 0

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.rss())
            self._t.sleep(0.2)

    def stage(self, name):
        from get_xr_result_spin_adapt import memory_report
        self.peak = max(self.peak, self.rss())
        import precontract as _pc
        print(f"BRIDGE MEMDEBUG [{name}] {self._t.time() - self.t0:.1f} s, peak RSS {self.peak / 1e9:.2f} GB, now "
              f"{self.rss() / 1e9:.2f} GB; precontract small <=1MB stored {_pc._unbounded_count} / "
              f"{_pc._unbounded_bytes / 1e9:.2f} GB (cumulative), small >1MB {_pc._small_bytes / 1e9:.2f} GB, large "
              f"{_pc._large_bytes / 1e9:.2f} GB", flush=True)
        memory_report(f"bridge {name}")
        if CACHE_INVENTORY:
            print(f"BRIDGE CACHES [{name}] {cache_inventory()}", flush=True)
        if BIG_ARRAYS and "V2" in name:
            big_array_census(name.strip())
        if self.trace:
            import tracemalloc
            snap = tracemalloc.take_snapshot()
            stats = snap.statistics("traceback")
            print(f"BRIDGE TRACE [{name}] traced total {sum(s.size for s in stats) / 1e9:.2f} GB in {len(stats)} "
                  f"tracebacks", flush=True)
            for st in stats[:6]:
                print(f"BRIDGE TRACE   {st.size / 1e9:.3f} GB in {st.count} blocks:", flush=True)
                for fr in st.traceback.format()[-16:]:
                    print(f"BRIDGE TRACE      {fr}", flush=True)
        self.peak, self.t0 = self.rss(), self._t.time()

    def close(self):
        self._stop = True

class BridgeAssembly(object):
    """
    order-resolved overlap S^(k) and Hamiltonian H^(k) (k = 0 ... nmax, weak orders) of the singlet product states, K
    strong pairs
        split:        per fragment {(chg, mult): {path: (sector, parts)}} (strong_split.StrongSplit)
        bases:        per fragment strong_split.WeakBasis
        weak_dens:    per fragment the densities of the weak bases (build_frag_densities, xr_level 2 for the
                      Hamiltonian, with add_extra_densities)
        ints:         the integrals in the corresponding-orbital basis
        strong_mo:    MO indices of the K strong orbitals (increasing; the same on both fragments, a number for K = 1,
                      or a pair of lists, per fragment), sigma their overlaps
        n_val:        active electrons of the neutral fragment (N of a sector of charge chg: n_val - chg), or a pair
                      (per fragment)
        target_mult:  the total multiplicity 2S + 1 of the product states (product_states with the same target_mult)
        s_nmax:       the highest weak order of the overlap (nmax ... 4, default nmax): the orders above nmax only enter
                      S (the metric of the leakage-metric ansatz and the overlap check, see run_xr), never H
    The weak dimer matrices are built only for the pairs of weak sectors the product states reach, one weak spin S_w at a
    time (combined with the bridge tables and released before the next one).
    projected:    (default) the weak dimer matrices are never formed: every sector block is projected onto the product states as
                  soon as it is evaluated (_ProjectionSink), so the memory has no (weak dimension)^2 term (dense: the
                  S and H orders and the expansion V, e.g. Fe2+ 1.80 A K1, S_w 3: 64009^2, 32.8 GB per matrix)
    """
    def __init__(self, split, bases, weak_dens, ints, strong_mo, sigma, nmax, n_val, pair_slots=2.5, v_thresh=None,
                 s_nmax=None, target_mult=1, projected=True):
        self.split, self.bases, self.nmax = split, bases, nmax
        self.n_val = [int(x) for x in np.broadcast_to(n_val, 2)]           # (per fragment)
        self.S2 = target_mult - 1
        self.s_nmax = nmax if s_nmax is None else s_nmax
        if not nmax <= self.s_nmax <= 4:
            raise ValueError(f"s_nmax has to be in {nmax} ... 4 (the S expansion is implemented up to order 4), not {s_nmax}")
        self.strong_mo = _per_fragment_mos(strong_mo)
        self.K = len(self.strong_mo[0])
        self.tables = BridgeTables(sigma if self.K > 1 else float(np.atleast_1d(sigma)[0]), self.K)
        self.TB = self.tables.reduced(self.tables.TB)                       # {(bridge, bridge'): t}, on demand
        self.ints, self.ints_w, self.weak_dens = ints, weak_overlap_ints(ints, strong_mo), weak_dens
        self.n_states = [rho['n_states'] if rho is not None else None for rho in weak_dens]
        self.pair_slots = pair_slots        # (for a pair-compressed S, see get_leakage_metric_H, leakage_pair_slots)
        self.v_thresh = v_thresh            # factorized V of the order-2 bior terms (leakage_v_thresh[2]), None: complete V
        # projected assembly (no dense weak-dimer matrices, see _ProjectionSink; the default); XR_BRIDGE_PROJECTED=0 / 1
        # overrides it for every caller (e.g. the workflows without the option)
        env = _os.environ.get("XR_BRIDGE_PROJECTED", "")
        self.projected = {"0": False, "1": True}.get(env, projected)
    def components(self, f, sector, i):
        """[(strong configuration, S2_w, weak sector, coefficients over the weak basis of that sector)] of state i of a
        parent sector"""
        out = []
        for path in self.split[f][sector]:
            if (sector, path) in self.bases[f].coef:
                wsec, X = self.bases[f].coef[sector, path]
                for label, r in self.tables.configs.recouple(path, sector[1] - 1):
                    out.append((label, wsec[1] - 1, wsec, X[:, i] if r == 1.0 else r * X[:, i]))
        return out
    def _expansion(self, products):
        """[(P, (2 S_w, bridge state (c_A, c_B, 2 S_s)), (weak sector A, weak sector B), c, x_A, x_B)]: the product
        states in the recoupled basis [[w_A w_B]^{S_w} [s_A s_B]^{S_s}]^S (the singlet: S_w = S_s)"""
        out, S2 = [], self.S2
        for P, (kA, iA, kB, iB) in enumerate(products):
            S2A, S2B = kA[1] - 1, kB[1] - 1
            for cA, S2wA, wsecA, xA in self.components(0, kA, iA):
                for cB, S2wB, wsecB, xB in self.components(1, kB, iB):
                    sA, sB = spin2(cA), spin2(cB)
                    sign = (-1) ** ((self.n_val[0] - wsecA[0]) * occupation(cB))
                    for S2s in range(abs(sA - sB), sA + sB + 1, 2):
                        for S2w in range(abs(S2wA - S2wB), S2wA + S2wB + 1, 2):
                            if not abs(S2w - S2s) <= S2 <= S2w + S2s:
                                continue
                            nj = ninej2(S2wA, sA, S2A, S2wB, sB, S2B, S2w, S2s, S2)
                            if nj != 0.0:
                                c = sign * np.sqrt((S2A + 1) * (S2B + 1) * (S2w + 1) * (S2s + 1)) * nj
                                out.append((P, (S2w, (cA, cB, S2s)), (wsecA, wsecB), c, xA, xB))
        return out
    def strong_table(self, n_core, n_act):
        """scalar bridge table of T_B X_b, X_b the terms of H with all indices on the strong orbitals (frozen core folded
        in, active_integrals), in the coupled bridge basis (on demand)"""
        M, V = active_integrals(self.ints, n_core, n_act)
        sp, frags, K = self.tables.space, ("A", "B"), self.K
        s0 = [int(n) - K for n in np.broadcast_to(n_act, 2)]          # the strong orbitals are the last K active ones
        legs = [(f, i) for f in range(2) for i in range(K)]
        X = 0 * sp.eye()
        for (f1, i), (f2, j) in itertools.product(legs, repeat=2):
            m = M[f1, f2][s0[f1] + i, s0[f2] + j]
            if m != 0.0:
                X = X + m * sum(sp.op(frags[f1], sg, "c", i) @ sp.op(frags[f2], sg, "a", j) for sg in (0, 1))
        for (fp, ip), (fq, iq), (fr, ir), (ft, it) in itertools.product(legs, repeat=4):
            v = V[fp, fq, fr, ft][s0[fp] + ip, s0[fq] + iq, s0[fr] + ir, s0[ft] + it]
            if v != 0.0:
                p, q, r, t = frags[fp], frags[fq], frags[fr], frags[ft]
                X = X + 0.5 * v * sum(sp.op(p, s1, "c", ip) @ sp.op(q, s2, "c", iq) @ sp.op(t, s2, "a", it)
                                      @ sp.op(r, s1, "a", ir) for s1 in (0, 1) for s2 in (0, 1))
        return self.tables.reduced(self.tables.TB @ X)
    def compute(self, products, hamiltonian=True, n_core=None, n_act=None, orders=None):
        """{"S": [S^(k)], "H_weak": [H^(k)] of the terms without strong-orbital indices (E_core S^(k) contained),
        "H_strong": [H^(k)] of the terms with only strong-orbital indices (with n_core, n_act)}; orders: the weak
        orders k evaluated (default all of H, 0 ... nmax, the others are zero).  S has the orders 0 ... s_nmax, H
        0 ... nmax; orders above nmax are only allowed with hamiltonian=False"""
        orders = sorted(range(self.nmax + 1) if orders is None else orders)
        if hamiltonian and orders and orders[-1] > self.nmax:
            raise ValueError(f"the weak orders {[k for k in orders if k > self.nmax]} above nmax = {self.nmax} only enter S "
                             "(hamiltonian=False)")
        if orders and orders[-1] > self.s_nmax:
            raise ValueError(f"weak orders above s_nmax = {self.s_nmax}: {orders}")
        mon = _StageMonitor() if BRIDGE_MEMDEBUG else None
        expansion = self._expansion(products)
        n, t = len(products), timer()
        out = {"S": [np.zeros((n, n)) for _ in range(self.s_nmax + 1)]}
        if hamiltonian:
            out["H_weak"] = [np.zeros((n, n)) for _ in range(self.nmax + 1)]
            int_sets = delta_integrals(self.ints, self.ints_w[0].S)
            if n_core is not None:
                out["H_strong"] = [np.zeros((n, n)) for _ in range(self.nmax + 1)]
                strong_table = self.strong_table(n_core, n_act)
        # (bridge_parallel: the loop in forked workers if XR_WORKERS > 1, the transitions of the first
        #  fragment in XR_term.dimer_matrix shared among them, their parts of out summed)
        def body():
            if BIG_ARRAYS:
                big_array_census("before the weak blocks")
            if TRACE_MALLOC:
                trace_malloc_report("before the weak blocks")
            blocks = []
            for S2w in sorted({key[0] for _, key, _, _, _, _ in expansion}):
                part = [e for e in expansion if e[1][0] == S2w]
                # the pairs of weak sectors reached (dimer-sector ordering of XR_term.dimer_matrix restricted to them)
                pairs = sorted({e[2] for e in part})
                offset, start = {}, 0
                for wA, wB in pairs:
                    offset[wA, wB] = start
                    start += self.n_states[0][wA[0]][wA[1]] * self.n_states[1][wB[0]][wB[1]]
                blocks.append((S2w, part, pairs, offset, start))
            if BLOCK_ORDER == "size":       # the largest block first (see BLOCK_ORDER)
                blocks.sort(key=lambda b: -b[4])
            for S2w, part, pairs, offset, start in blocks:
                cache_audit.set_phase(f"weak S2w {S2w}{'' if hamiltonian else ' (S only)'}")
                if mon:
                    mon.stage(f"S2w {S2w}: setup, {len(pairs)} weak sector pairs, dimension {start}")
                if self.projected:
                    self._compute_projected(part, pairs, offset, out, orders, hamiltonian, n_core,
                                            int_sets if hamiltonian else None, strong_table if hamiltonian and n_core is not None else None,
                                            S2w, t, mon)
                    _release_block_caches(mon, S2w)
                    continue
                V = {}
                for P, key, (wA, wB), c, xA, xB in part:
                    if key not in V:
                        V[key] = np.zeros((start, n))
                    o = offset[wA, wB]
                    V[key][o:o + len(xA) * len(xB), P] += c * np.outer(xA, xB).ravel()
                if mon:
                    mon.stage(f"S2w {S2w}: V, {len(V)} keys, {sum(v.nbytes for v in V.values()) / 1e9:.2f} GB")
                S_blocks = S_term_blocks(self.weak_dens, self.ints_w[0], t, t, S2w + 1)
                weak = {"S": []}
                for k in range(self.s_nmax + 1):
                    weak["S"].append(XR_term.dimer_matrix(S_blocks, {0: D.S0[0]} if k == 0 else {2: D.S2[k]}, (0, 1), pairs, t,
                                                          symmetric=True) if k in orders else None)
                    if DROP_BLOCK_RESULTS:
                        S_blocks.drop_results()
                if mon:
                    mon.stage(f"S2w {S2w}: S terms")
                if hamiltonian:
                    weak["H_weak"] = weak_hamiltonian_terms(self.weak_dens, pairs, self.ints_w[0], int_sets, S2w + 1, self.nmax,
                                                            orders, self.pair_slots, self.v_thresh, mon=mon)
                if mon:
                    mon.stage(f"S2w {S2w}: H_weak terms")
                tables = {"S": self.TB, "H_weak": self.TB}
                if hamiltonian and n_core is not None:
                    weak["H_strong"], tables["H_strong"] = weak["S"], strong_table
                for name, terms in weak.items():
                    table = tables[name]
                    for key2, V2 in V.items():
                        MV = {k: terms[k] @ V2 for k in orders}
                        for key1, V1 in V.items():
                            tb = table.get((key1[1], key2[1]), 0.0)
                            if tb != 0.0:
                                for k in orders:
                                    out[name][k] += tb * (V1.T @ MV[k])
                weak = V = None
                if mon:
                    mon.stage(f"S2w {S2w}: products with V, released")
                _release_block_caches(mon, S2w)
            return out
        import bridge_parallel
        if bridge_parallel.workers() > 1:
            bridge_parallel.set_costs("weak", self._unit_costs())
        out = bridge_parallel.run(body, f"bridge weak terms{'' if hamiltonian else ' (S only)'}")
        if mon:
            mon.close()
        return out


    def _unit_costs(self):
        """(bridge_parallel) the predicted cost of every transition of fragment A over the weak stage: the states of
        the transition times the geometric mean of the CSF dimensions of its two sectors (Cu2+/water reduced 2.00 A
        K1: correlation 0.83 with the measured totals over all dimer_matrix calls; the states alone 0.72)"""
        rho = self.weak_dens[0]
        prov = next((v.provider for v in rho.values() if hasattr(v, "provider")), None)
        nb, nk = rho.get("n_states_bra", rho["n_states"]), rho["n_states"]
        def csf(states, c, m):
            try:
                return len(states[c][m][0])
            except (TypeError, KeyError, IndexError):
                return 1
        secs_b = [(c, m) for c in nb for m in nb[c] if nb[c][m]]
        secs_k = [(c, m) for c in nk for m in nk[c] if nk[c][m]]
        return {(b, k): nb[b[0]][b[1]] * nk[k[0]][k[1]] *
                        np.sqrt(csf(prov.bra if prov else None, *b) * csf(prov.ket if prov else None, *k))
                for b in secs_b for k in secs_k}

    def _compute_projected(self, part, pairs, offset, out, orders, hamiltonian, n_core, int_sets, strong_table, S2w, t, mon):
        """compute for one weak spin S2w without the dense weak-dimer matrices (projected): the expansion of the
        product states per weak sector pair, and every sector block of S^(k) / H_w^(m) projected onto them as soon as
        it is evaluated (_ProjectionSink)"""
        n = out["S"][0].shape[0]
        X = _PairExpansion(part, pairs, offset, self.n_states, n)
        if BRIDGE_ANALYSIS:
            X.analysis(S2w, pairs, self.n_states)
        if mon:
            mon.stage(f"S2w {S2w}: projected expansion, {len(X.keys)} keys, {X.nbytes / 1e9:.3f} GB (file-backed "
                      f"{X.pool['mapped'] / 1e9:.3f})")
        S_blocks = S_term_blocks(self.weak_dens, self.ints_w[0], t, t, S2w + 1)
        for k in range(self.s_nmax + 1):
            if k not in orders:
                continue
            targets = [(out["S"][k], self.TB)]
            if hamiltonian and n_core is not None:
                targets.append((out["H_strong"][k], strong_table))    # (H_strong uses the weak S, see compute)
            _kernel_context((S2w, f"S order {k}", "bridge weak"))
            sink = _ProjectionSink(X, targets, f"S2w {S2w}, S order {k}")
            XR_term.dimer_matrix(S_blocks, {0: D.S0[0]} if k == 0 else {2: D.S2[k]}, (0, 1), pairs, t, symmetric=True,
                                 sink=sink)
            sink.report()
            if DROP_BLOCK_RESULTS:
                S_blocks.drop_results()
        if mon:
            mon.stage(f"S2w {S2w}: S terms (projected)")
        if hamiltonian:
            weak_hamiltonian_terms(self.weak_dens, pairs, self.ints_w[0], int_sets, S2w + 1, self.nmax, orders,
                                   self.pair_slots, self.v_thresh, mon=mon,
                                   sinks=lambda m, label="": _ProjectionSink(X, [(out["H_weak"][m], self.TB)],
                                                                             f"S2w {S2w}, {label}"))
        _kernel_context((None, "outside the weak bridge", "other"))
        try:
            from hummr_dens import streamed
            streamed.kernel_stats_report(f"after S2w {S2w}")
        except ImportError:
            pass
        if mon:
            mon.stage(f"S2w {S2w}: H_weak terms (projected), released")


class _PairExpansion(object):
    """the expansion of the product states of one weak spin over the weak dimer basis, per weak sector pair (the dense
    V of compute restricted to its nonzero rows and columns): block[a][key] = (cols, X), X (dim_a x len(cols)) with
    the rows of pair a (iA * nB + iB, the ordering of XR_term.dimer_matrix) and the product states cols"""
    def __init__(self, part, pairs, offset, n_states, n):
        acc = {}
        for P, key, (wA, wB), c, xA, xB in part:
            col = acc.setdefault(offset[wA, wB], {}).setdefault(key, {})
            v = c * np.outer(xA, xB).ravel()
            col[P] = col[P] + v if P in col else v
        self.block, self.keys, self.nbytes = {}, set(), 0
        # (XR_BRIDGE_X_RAM_GB: the blocks beyond this many GB file-backed in the density spill directory,
        #  explicit_store.place_in, bitwise the same; default all in RAM.  Row-3 30 K K1 triplet S2w 2: 26.7 GB)
        lim = _os.environ.get("XR_BRIDGE_X_RAM_GB")
        self.pool = {"ram": 0, "limit": None if not lim else float(lim) * 1e9, "mapped": 0}
        try:
            from hummr_dens import explicit_store as _store
        except ImportError:
            _store = None
        # (block by block, the columns of each dropped once stacked, then trimmed: with acc kept to the end, the
        #  columns and the blocks were both alive and the freed columns stayed in the heap, [Cu(hfac)2]-nitroxide
        #  row-3 30 K K1 triplet S2w 2: X 26.7 GB, RSS 40 -> 89 GB, the weak terms from there OOM at 100G)
        for o in list(acc):
            by_key = acc.pop(o)
            self.block[o] = {}
            for key in list(by_key):
                col = by_key.pop(key)
                cols = np.array(sorted(col))
                M = np.ascontiguousarray(np.stack([col[P] for P in cols], axis=1))
                col = None
                if _store is not None and self.pool["limit"] is not None:
                    M = _store.place_in(M, self.pool, tag="x")
                self.block[o][key] = (cols, M)
                self.keys.add(key)
                self.nbytes += M.nbytes
        acc = by_key = None
        import heap
        heap.trim(force=True)
        self.part = part if BRIDGE_ANALYSIS else None
    def analysis(self, S2w, pairs, n_states):
        """(XR_BRIDGE_ANALYSIS) per fragment and weak sector: its weak basis size, the number of distinct component
        vectors x of the product states in it and their numerical rank; the summed sizes of the final contractions of
        the weak-dimer blocks (sum over block pairs dim_a dim_b) against a fragment-level projection (sum over block
        pairs of the product terms a x b)"""
        vecs = [{}, {}]
        terms = {}
        for P, key, (wA, wB), c, xA, xB in self.part:
            for f, (w, x) in enumerate(((wA, xA), (wB, xB))):
                vecs[f].setdefault(w, {})[hash(np.round(x, 12).tobytes())] = x
            terms[wA, wB] = terms.get((wA, wB), 0) + 1
        print(f"BRIDGE ANALYSIS S2w {S2w}: {len(self.part)} product-state terms over {len(pairs)} weak sector pairs")
        tot = [[0, 0, 0], [0, 0, 0]]
        for f in range(2):
            for w, d in sorted(vecs[f].items()):
                V = np.array(list(d.values()))
                s = np.linalg.svd(V, compute_uv=False) if V.size else np.zeros(0)
                r = int((s > 1e-10 * s[0]).sum()) if s.size else 0
                nw = n_states[f][w[0]][w[1]]
                tot[f][0] += nw; tot[f][1] += len(d); tot[f][2] += r
                print(f"   fragment {f} weak sector {w}: basis {nw}, distinct component vectors {len(d)}, rank {r}")
            print(f"   fragment {f} total: basis {tot[f][0]}, component vectors {tot[f][1]}, rank {tot[f][2]}")
        dims = [n_states[0][wA[0]][wA[1]] * n_states[1][wB[0]][wB[1]] for wA, wB in pairs]
        n_terms = [terms.get(p, 0) for p in pairs]
        dense = sum(dims) ** 2
        proj = sum(n_terms) ** 2
        print(f"   weak-dimer dimension {sum(dims)}, product-state terms {sum(n_terms)}: final-contraction size "
              f"sum dim_a dim_b = {dense:.3e} vs fragment-level sum t_a t_b = {proj:.3e} (ratio {dense / max(proj, 1):.0f})")


class _ProjectionSink(object):
    """sink of XR_term.dimer_matrix: the sector block M (rows of pair a, columns of pair b) projected onto the product
    states, out[cols1, cols2] += table[key1[1], key2[1]] X_a[key1]^T M X_b[key2] for every target (out, table)
    (the dense compute: out += tb V1^T (M V2))"""
    def __init__(self, X, targets, label=""):
        self.X, self.targets, self.label = X, targets, label
        self.stats = [] if BRIDGE_ANALYSIS else None    # per block: (evaluation s, largest projected contribution)
        self.t_last = _time.perf_counter()
    def __call__(self, Ibeg, Iend, Jbeg, Jend, M):
        t_eval = _time.perf_counter() - self.t_last
        bra, ket = self.X.block.get(Ibeg), self.X.block.get(Jbeg)
        big = 0.0
        if bra is not None and ket is not None:
            for key2, (cols2, X2) in ket.items():
                MX2 = None
                for key1, (cols1, X1) in bra.items():
                    for out, table in self.targets:
                        tb = table.get((key1[1], key2[1]), 0.0)
                        if tb != 0.0:
                            if MX2 is None:
                                MX2 = M @ X2
                            add = tb * (X1.T @ MX2)
                            out[np.ix_(cols1, cols2)] += add
                            if self.stats is not None and add.size:
                                big = max(big, float(np.abs(add).max()))
        if self.stats is not None:
            self.stats.append((t_eval, big))
        self.t_last = _time.perf_counter()
    def report(self):
        if not self.stats:
            return
        t = np.array([a for a, _ in self.stats]); c = np.array([b for _, b in self.stats])
        parts = []
        for th in (1e-12, 1e-10, 1e-8, 1e-6):
            m = c < th
            parts.append(f"< {th:.0e}: {int(m.sum())} blocks / {t[m].sum():.1f} s")
        print(f"BRIDGE SCREENING [{self.label}] {len(c)} blocks, {t.sum():.1f} s; largest projected contribution "
              + "; ".join(parts), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Hamiltonian, part 1: the terms without strong-orbital indices
#
# <Phi| S H |Phi'> with S = T_B (x) S_w.  For a term without strong legs (and the frozen core), H acts on the weak dimer
# only (even), so it contributes t_B[b, b'] <W| S_w H_w |W'>, the latter XR's S H diagrams between the weak bases.
# XR's diagram with k overlap factors omits the contractions of an overlap annihilator with a creator of H on the same
# fragment (the delta terms, see results_xr_order_states.tex, "The code's order counting equals the oracle's"); the
# exact order-m term of the biorthogonal counting is therefore
#     H_w^(m) = D_m[bior] + D_{m-1}[delta1] + D_{m-2}[delta2],
# D_k[X] the diagrams with k (weak) overlap factors and the integrals X, delta1 the biorthogonal integrals with Delta_w
# (the inter-fragment weak overlap) applied to one creation index (T, U: the creation index, V: positions 0 and 1,
# summed), delta2 to both creation indices of V.
# ---------------------------------------------------------------------------------------------------------------------

import diagrammatic_expansion
import XR_term
import diagram_lists as D
from diagrams import ST_diagrams, SU_diagrams, SV_diagrams
from precontract_pairs import precontract_S, V_factorized_blocks
import XR_tensor


def _plain(rule, ranges):
    return wrap(dynamic_array(rule, ranges), [cached, lambda r: (lambda *idx: XR_tensor.init(r(*idx)))])


def delta_integrals(ints, S_w):
    """{"bior": (T, U, V), "delta1": (T, U, V), "delta2": (None, None, V)} of the biorthogonal integrals of ints and
    the weak overlap S_w (dynamic array of the S blocks)"""
    bior = ints[1]
    Delta = {(i, 1 - i): np.asarray(raw(S_w[i, 1 - i])) for i in (0, 1)}
    blk = lambda X, *idx: np.asarray(raw(X[idx]))
    T1 = _plain(lambda i, j: Delta[i, 1 - i] @ blk(bior.T, 1 - i, j), bior.T.ranges)
    U1 = _plain(lambda n, i, j: Delta[i, 1 - i] @ blk(bior.U, n, 1 - i, j), bior.U.ranges)
    def V1(i, j, k, l):
        a = np.tensordot(Delta[i, 1 - i], blk(bior.V, 1 - i, j, k, l), axes=([1], [0]))
        b = np.tensordot(Delta[j, 1 - j], blk(bior.V, i, 1 - j, k, l), axes=([1], [1])).transpose(1, 0, 2, 3)
        return a + b
    def V2(i, j, k, l):
        X = np.tensordot(Delta[i, 1 - i], blk(bior.V, 1 - i, 1 - j, k, l), axes=([1], [0]))
        return np.tensordot(Delta[j, 1 - j], X, axes=([1], [1])).transpose(1, 0, 2, 3)
    return {"bior": (bior.T, bior.U, bior.V), "delta1": (T1, U1, _plain(V1, bior.V.ranges)),
            "delta2": (None, None, _plain(V2, bior.V.ranges))}


# Diagrams that diagram_lists.py leaves out because they transfer three electrons in one direction, which is impossible
# for fragment charges in {-1, 0, +1}; the weak parts reach charge +2 (the strong orbital's electrons removed from a
# cation), so the weak dimer needs them (Be2 6-31G: without them, errors of 3e-4 / 2e-3 at the orders 1 / 2 in the
# block (A anion, B cation) <-> (A cation, B anion)).
EXTRA_DIAGRAMS = {"T": {2: ["s01s01t01"]},
                  "U": {2: ["s01s01u001", "s01s01u101"]},
                  "V": {1: ["s01v0011"], 2: ["s01s01v0001", "s01s01v0010", "s01s01v0111", "s01s01v1011", "s01s01v0011"]}}


class _TermProfile(object):
    """XR_DIAGRAM_PROFILE=1: per-diagram wall times of one dimer_matrix call (XR_term.DIAGRAM_PROFILE) and, for the
    factorized V (v_thresh), the routes the V pre-contractions took and the kept ranks; XR_BRIDGE_CPROFILE=<prefix>
    also writes a cProfile dump <prefix>_<term>.pstats of the terms matching XR_BRIDGE_CPROFILE_MATCH (default
    "order 2, bior V")"""
    def __init__(self, name, block):
        self.name, self.block, self.on = name, block, XR_term.DIAGRAM_PROFILE is not None
        self.cprof = None
        if not self.on:
            return
        XR_term.DIAGRAM_PROFILE.clear()
        general = block._supersys_info.contract_cache.general
        if hasattr(general, "usage"):
            general.usage.clear()
        prefix = _os.environ.get("XR_BRIDGE_CPROFILE")
        if prefix and _os.environ.get("XR_BRIDGE_CPROFILE_MATCH", "order 2, bior V") in name:
            import cProfile
            self.cprof, self.path = cProfile.Profile(), f"{prefix}_{_TermProfile.count}_{name.replace(' ', '_').replace(',', '')}.pstats"
            _TermProfile.count += 1
            self.cprof.enable()
        self.t0 = _time.perf_counter()
    count = 0
    def report(self):
        if not self.on:
            return
        wall = _time.perf_counter() - self.t0
        if self.cprof is not None:
            self.cprof.disable()
            self.cprof.dump_stats(self.path)
        prof = XR_term.DIAGRAM_PROFILE
        look, acc = sum(v[1] for v in prof.values()), sum(v[2] for v in prof.values())
        print(f"DIAGRAM PROFILE [{self.name}] wall {wall:.1f} s, diagram lookups {look:.1f} s, accumulation {acc:.1f} s")
        for d, (n, tl, ta, nb) in sorted(prof.items(), key=lambda it: -it[1][1] - it[1][2]):
            print(f"   {d:16s} {n:7d} calls  lookup {tl:9.1f} s  accum {ta:7.1f} s  largest block {nb / 1e6:9.2f} MB")
        general = self.block._supersys_info.contract_cache.general
        if hasattr(general, "usage"):
            print(f"   factorized-V routes (route, own axes, V axes): {dict(general.usage)}")
            ranks = {}
            for (blocks, own), (kept, full) in general.ranks.items():
                ranks.setdefault((len(own), len(blocks)), []).append(f"{kept}/{full}")
            print(f"   kept/full ranks by (own axes, V axes): {ranks}")
        if self.cprof is not None:
            print(f"   cProfile dump: {self.path}")


def weak_hamiltonian_terms(weak_dens, dimer_sectors, ints_w, int_sets, target_multiplicity, nmax, orders=None, pair_slots=2.5,
                           v_thresh=None, mon=None, sinks=None):
    """[H_w^(m)] (m = 0 ... nmax, those not in orders None) of the weak dimer in the ordering of XR_term.dimer_matrix
    over dimer_sectors; ints_w: the weak overlap (weak_overlap_ints), in the pair basis if it has pair factors;
    v_thresh: the order-2 diagrams of the bior V terms with the factorized V (V_factorized_precontract), as
    leakage_v_thresh[2] in the normal XR (Be2 cc-pVTZ: their pre-contractions over all orbital pairs of the other
    fragment, 1 GB per channel, are the peak memory of the bridge otherwise);
    sinks: m -> sink of XR_term.dimer_matrix: the terms of order m are handed to it block by block instead of being
    summed into matrices (projected assembly), the orders are then returned as None"""
    t = timer()
    orders = range(nmax + 1) if orders is None else orders
    S_w = ints_w.S
    cache = precontract_S(weak_dens, ints_w, t)
    if mon:
        mon.stage("  H_weak: precontract_S")
    kinds = (("T", ST_diagrams, D.ST1, D.ST2), ("U", SU_diagrams, D.SU1, D.SU2), ("V", SV_diagrams, D.SV1, D.SV2))
    blocks = {}
    for cls, Xs in int_sets.items():
        for (name, diagrams, _, _), X in zip(kinds, Xs):
            if X is not None:
                blocks[cls, name] = diagrammatic_expansion.blocks(densities=weak_dens, integrals=struct(**{"S": S_w, name: X}),
                                                                   diagrams=diagrams, contract_cache=cache, timings=t,
                                                                   precon_timings=t, target_multiplicity=target_multiplicity)
                blocks[cls, name]._supersys_info.pair_slots = pair_slots
    if v_thresh is not None and 2 in orders and ("bior", "V") in blocks:
        blocks["bior", "V2"] = V_factorized_blocks(weak_dens, struct(S=S_w, V=int_sets["bior"][2]), SV_diagrams, cache, t, t,
                                                   target_multiplicity, v_thresh)
        blocks["bior", "V2"]._supersys_info.pair_slots = pair_slots
    out = []
    for m in range(nmax + 1):
        if m not in orders:
            out.append(None)
            continue
        H = 0
        for j, cls in enumerate(("bior", "delta1", "delta2")):
            k = m - j
            if k < 0:
                continue
            for name, _, X1, X2 in kinds:
                if (cls, name) in blocks:
                    terms = {1: X1[0], 2: X2[0]} if k == 0 else {2: X2[k] + EXTRA_DIAGRAMS[name].get(k, [])}
                    block = blocks.get((cls, name + "2"), blocks[cls, name]) if k == 2 else blocks[cls, name]
                    prof = _TermProfile(f"order {m}, {cls} {name}", block)
                    if sinks is None:
                        H = H + XR_term.dimer_matrix(block, terms, (0, 1), dimer_sectors, t)
                    else:
                        _kernel_context((target_multiplicity - 1, f"order {m}, {cls} {name}", "bridge weak"))
                        sink = sinks(m, f"order {m}, {cls} {name}")
                        XR_term.dimer_matrix(block, terms, (0, 1), dimer_sectors, t, sink=sink)
                        sink.report()
                    prof.report()
                    if DROP_BLOCK_RESULTS:
                        block.drop_results()    # (no diagram of a block recurs in another order, see drop_results)
                    if mon:
                        mon.stage(f"  H_weak: order {m}, {cls} {name}{'2' if block is blocks.get((cls, name + '2')) else ''}, "
                                  f"{sum(len(v) for v in terms.values())} diagrams")
        out.append(H if sinks is None else None)
    return out


# density types of the diagrams in EXTRA_DIAGRAMS that the standard XR density build does not contain (lowering types;
# their raising partners ccc, cccc, cccca are generated by wrap_dens_and_build_transpose), with the restr_ca channels
EXTRA_DENSITY_TYPES = (("aaa", 0, 3, (0,)), ("aaaa", 0, 4, (0,)), ("caaaa", 1, 4, (0, 1)))


def add_extra_densities(fragment, basis, rho):
    """adds the types of EXTRA_DENSITY_TYPES (and their adjoint partners) between the weak basis vectors to the density
    dictionary rho of the weak bases (in place); they only connect weak sectors whose charges differ by n_a - n_c.
    With streamed densities (rho holds a streamed provider), the large ones (aaaa, caaaa: at least STREAMED_MIN_OPS
    operators) are streamed by that provider like the large XR types, i.e. only their contractions with the integrals
    are formed (built explicitly in the full MO space they took 23 GB in Be2 cc-pVTZ, killed: caaaa between the charge
    +2 and the anion weak parts, 30^5 entries per state pair and channel); the small aaa is built explicitly and also
    given to the provider as an active density (the core terms of caaaa)"""
    from hummr_dens.pybind_interface import wrap_dens_and_build_transpose
    from hummr_dens.streamed import StreamedDensityType, STREAMED_MIN_OPS
    adjoint = lambda name: "".join("c" if x == "a" else "a" for x in reversed(name))
    provider = next((v.provider for v in rho.values() if isinstance(v, StreamedDensityType)), None)
    states = basis.states()
    dens_inp = {}
    for name, n_c, n_a, restrs in EXTRA_DENSITY_TYPES:
        if provider is not None and n_c + n_a >= STREAMED_MIN_OPS:
            provider.native.add(name)
            rho[name] = StreamedDensityType(provider, name)
            rho[adjoint(name)] = StreamedDensityType(provider, adjoint(name))
            continue
        for chg_k, by_mult_k in states.items():
            chg_b = chg_k + n_a - n_c
            for mult_b, bra in states.get(chg_b, {}).items():
                for mult_k, ket in by_mult_k.items():
                    if abs(mult_b - mult_k) > n_c + n_a:
                        continue
                    for restr in restrs:
                        for channel, data in fragment.density_sector(n_c, n_a, restr, (chg_b, mult_b), (chg_k, mult_k),
                                                                     list(bra), list(ket)).items():
                            dens_inp.setdefault(name, {}).setdefault((chg_b, chg_k), {})[channel] = np.asarray(data)
    if dens_inp:
        if provider is None:
            extra = wrap_dens_and_build_transpose(dens_inp, n_core=fragment.xr_n_core, n_mo=fragment.xr_n_mo)
        else:
            extra, active = wrap_dens_and_build_transpose(dens_inp, n_core=fragment.xr_n_core, n_mo=fragment.xr_n_mo,
                                                          keep_active=True)
            for small in {id(d): d for d in provider.active_small.values()}.values():
                for name, by_chg in active.items():
                    for chg_pair, by_channel in by_chg.items():
                        small.setdefault(name, {}).setdefault(chg_pair, {}).update(by_channel)
        for name, by_chg in extra.items():
            for chg_pair, by_channel in by_chg.items():
                rho.setdefault(name, {}).setdefault(chg_pair, {}).update(by_channel)
    return rho


# ---------------------------------------------------------------------------------------------------------------------
# Option A: T_B on the bra, all terms by one rectangular XR build
#
#     <Phi| T_B S_w H |Phi'> = <T_B Phi| S_w H |Phi'>      (T_B Hermitian, commutes with S_w)
#
# T_B Phi is expanded in products of "glued" fragment states [w (x) s']^{S'} (a strong configuration s' on a weak part
# w, the adjoint of the splitting), recoupled from the bridge basis by the same 9j as in BridgeAssembly.  The glued
# states of every sector get an orthonormal basis (SVD); XR's S H diagrams between the glued bras and the original kets
# (rectangular densities, weak overlap S_w, the integrals of the delta terms) give all terms of H at once, the T_B part
# exactly (in the bra states, no contraction is omitted).
# ---------------------------------------------------------------------------------------------------------------------

def add_extra_densities_rect(fragment, bra, ket, rho):
    """add_extra_densities for different bra and ket states ({chg: {mult: [vectors]}}): the lowering types between bra
    and ket and the raising partners from the lowering types between ket and bra, with the bra-ket overlaps of the
    frozen-core embedding"""
    from hummr_dens.pybind_interface import wrap_dens_and_build_transpose
    def overlaps(B, K):
        return {(chg, mult): np.array(B[chg][mult]) @ np.array(K[chg][mult]).T for chg in B for mult in B[chg]
                if chg in K and mult in K[chg]}
    for (X, Y, parts) in ((bra, ket, "direct"), (ket, bra, "reversed")):
        dens_inp = {}
        for name, n_c, n_a, restrs in EXTRA_DENSITY_TYPES:
            for chg_k, by_mult_k in Y.items():
                chg_b = chg_k + n_a - n_c
                for mult_b, bvecs in X.get(chg_b, {}).items():
                    for mult_k, kvecs in by_mult_k.items():
                        if abs(mult_b - mult_k) > n_c + n_a:
                            continue
                        for restr in restrs:
                            for channel, data in fragment.density_sector(n_c, n_a, restr, (chg_b, mult_b), (chg_k, mult_k),
                                                                         list(bvecs), list(kvecs)).items():
                                dens_inp.setdefault(name, {}).setdefault((chg_b, chg_k), {})[channel] = np.asarray(data)
        if dens_inp:
            extra = wrap_dens_and_build_transpose(dens_inp, n_core=fragment.xr_n_core, n_mo=fragment.xr_n_mo,
                                                  overlaps=overlaps(X, Y), parts=parts)
            for name, by_chg in extra.items():
                for chg_pair, by_channel in by_chg.items():
                    for channel, data in by_channel.items():
                        rho.setdefault(name, {}).setdefault(chg_pair, {}).setdefault(channel, data)
    return rho


class GluedAssembly(object):
    """
    order-resolved S^(k), H^(k) (k = 0 ... nmax, weak orders) of the singlet product states, K = 1, option A
        splitter:     strong_split.StrongSplit of the fragments (hummr fragment, the strong orbital)
        split, bases: as for BridgeAssembly;  states: the original (rotated) states per fragment
        build_rect:   build_rect(frag, ket_states, bra_states) -> rectangular densities (build_frag_densities, xr_level 2)
    """
    def __init__(self, splitter, split, bases, states, build_rect, ints, strong_mo, sigma, nmax, n_val):
        self.splitter, self.bases, self.states, self.nmax, self.n_val = splitter, bases, states, nmax, n_val
        self.helper = BridgeAssembly(split, bases, [None, None], ints, strong_mo, sigma, nmax, n_val)
        if np.ndim(n_val) != 0 or np.ndim(strong_mo) > 1:
            raise NotImplementedError("the glued bridge (option A) is implemented for identical fragments")
        if self.helper.K != 1:
            raise NotImplementedError("the glued bridge (option A) is implemented for one strong pair")
        self.build_rect, self.ints = build_rect, ints
        self._glue = {}
    def glue_matrix(self, chg, mult, occ, mult_w):
        """G (CSFs of (chg, mult) x CSFs of the weak sector (chg + occ, mult_w)): the glued state of a weak vector w is
        G w (the adjoint of the splitting: <b|glue(w)> = <part(b)|w>)"""
        if (chg, mult) not in self._glue:
            dim = self.splitter.dim(chg, mult)
            self._glue[chg, mult] = self.splitter.split_one(chg, mult, np.eye(dim), self.splitter.strong[0])
        part = self._glue[chg, mult].get((occ, mult_w))
        return None if part is None else part[1]
    def _bra_expansion(self, products):
        """[(P, (sector A, glued vector A), (sector B, glued vector B), c)] of T_B Phi_P"""
        TB, out = self.helper.tables.table(0, 0, ((), ()), ()), []
        for P, (S2s, b), (wA, wB), c, xA, xB in self.helper._expansion(products):
            WA = self.bases[0].basis[wA[0]][wA[1]].T @ xA                     # the weak parts as CSF vectors
            WB = self.bases[1].basis[wB[0]][wB[1]].T @ xB
            S2wA, S2wB = wA[1] - 1, wB[1] - 1
            for (b2, b1), t in TB.items():
                if b1 != b or t == 0.0:
                    continue
                cA, cB, _ = b2
                occA, occB = occupation(cA), occupation(cB)
                sA, sB = spin2(cA), spin2(cB)
                sign = (-1) ** ((self.n_val - wA[0]) * occB)
                for S2A in range(abs(S2wA - sA), S2wA + sA + 1, 2):
                    S2B = S2A                                                    # singlet
                    if not abs(S2wB - sB) <= S2B <= S2wB + sB:
                        continue
                    nj = ninej2(S2wA, sA, S2A, S2wB, sB, S2B, S2s, S2s, 0)
                    if nj == 0.0:
                        continue
                    GA = self.glue_matrix(wA[0] - occA, S2A + 1, occA, wA[1])
                    GB = self.glue_matrix(wB[0] - occB, S2B + 1, occB, wB[1])
                    if GA is None or GB is None:
                        continue
                    cc = c * t * sign * np.sqrt((S2A + 1) * (S2B + 1)) * (S2s + 1) * nj
                    out.append((P, ((wA[0] - occA, S2A + 1), GA @ WA), ((wB[0] - occB, S2B + 1), GB @ WB), cc))
        return out
    def compute(self, products):
        """{"S": [S^(k)], "H": [H^(k)] (E_core S^(k) contained)}"""
        n = len(products)
        expansion = self._bra_expansion(products)
        # orthonormal bases of the glued bra states per fragment and sector
        stacks = [{}, {}]
        for _, gA, gB, _ in expansion:
            for f, (sec, v) in enumerate((gA, gB)):
                stacks[f].setdefault(sec, []).append(v)
        gbasis = [{}, {}]
        for f in range(2):
            for sec, vs in stacks[f].items():
                _, sv, Vt = np.linalg.svd(np.array(vs), full_matrices=False)
                keep = sv > WEAK_BASIS_RTOL * sv[0] if sv[0] > 0 else np.zeros(len(sv), dtype=bool)
                if keep.any():
                    gbasis[f][sec] = Vt[keep]
        # bra (glued bases) and ket (original states) with the same sectors (a zero vector where one side has none)
        bra, ket = [], []
        for f in range(2):
            secs = set(gbasis[f]) | {(c, m) for c, bm in self.states[f].items() for m, v in bm.items() if len(v)}
            b, k = {}, {}
            for (c, m) in secs:
                dim = self.splitter.dim(c, m)
                b.setdefault(c, {})[m] = list(gbasis[f][c, m]) if (c, m) in gbasis[f] else [np.zeros(dim)]
                kv = self.states[f].get(c, {}).get(m, [])
                k.setdefault(c, {})[m] = list(kv) if len(kv) else [np.zeros(dim)]
            bra.append(b); ket.append(k)
        dens = [add_extra_densities_rect(self.splitter.fragment, bra[f], ket[f], self.build_rect(f, ket[f], bra[f]))
                for f in range(2)]
        # sector pairs: the glued bra pairs and the original (singlet) ket pairs
        bra_pairs = {(gA[0], gB[0]) for _, gA, gB, _ in expansion}
        ket_pairs = {(kA, kB) for kA, _, kB, _ in products}
        pairs = sorted(bra_pairs | ket_pairs)
        n_bra = [{(c, m): len(v) for c, bm in bra[f].items() for m, v in bm.items()} for f in range(2)]
        n_ket = [{(c, m): len(v) for c, bm in ket[f].items() for m, v in bm.items()} for f in range(2)]
        boff, koff, Ib, Jk = {}, {}, 0, 0
        for pA, pB in pairs:
            boff[pA, pB], koff[pA, pB] = Ib, Jk
            Ib += n_bra[0][pA] * n_bra[1][pB]
            Jk += n_ket[0][pA] * n_ket[1][pB]
        # rows: the coefficients of T_B Phi_P over the glued product basis; columns: the original product states
        R = np.zeros((Ib, n))
        for P, (sA, vA), (sB, vB), c in expansion:
            xa, xb = gbasis[0][sA] @ vA, gbasis[1][sB] @ vB
            o = boff[sA, sB]
            R[o:o + len(xa) * len(xb), P] += c * np.outer(xa, xb).ravel()
        cols = np.array([koff[kA, kB] + iA * n_ket[1][kB] + iB for kA, iA, kB, iB in products])
        t = timer()
        ints_w = self.helper.ints_w
        S_blocks = S_term_blocks(dens, ints_w[0], t, t, 1)
        out = {"S": [], "H": []}
        for k in range(self.nmax + 1):
            M = XR_term.dimer_matrix(S_blocks, {0: D.S0[0]} if k == 0 else {2: D.S2[k]}, (0, 1), pairs, t)
            out["S"].append(R.T @ M[:, cols])
        int_sets = delta_integrals(self.ints, ints_w[0].S)
        for M in weak_hamiltonian_terms(dens, pairs, ints_w[0], int_sets, 1, self.nmax):
            out["H"].append(R.T @ M[:, cols])
        return out


# ---------------------------------------------------------------------------------------------------------------------
# overlap check of the bridge (the counterpart of get_xr_result_spin_adapt.check_overlap)
# ---------------------------------------------------------------------------------------------------------------------

def bridge_overlap_check(S, xr_orders, max_order=None):
    """
    The overlap check of check_overlap for the bridge matrices S = [S^(k)] (weak orders k = 0 ... len(S) - 1): in XR the
    order-0 overlap is the identity, in the bridge it is S^(0) = T_B (x) 1 (the strong pairs exact), whose lowest
    eigenvalue only reflects the product basis with the exact strong pairs.  The convergence of the weak overlap series
    is therefore judged by the eigenvalues of S^[n] = sum_{k <= n} S^(k) relative to S^(0) (the generalized problem
    S^[n] x = l S^(0) x, i.e. S^(0)^-1/2 S^[n] S^(0)^-1/2, = S2^[n] of check_overlap for S^(0) = 1): the weak series is
    fine while the lowest l stays well above 0; l < 0 makes S^[n] indefinite (the weak corrections are not small
    against the order 0; Be2 cc-pVTZ 3.0 A, K = 1, pairs with sigma 0.86, 0.70, 0.70, 0.62 in the weak series: -0.09 at
    n = 2).  Prints the absolute and relative lowest eigenvalues of every n, warns (S_WARN_THRESH, S_CONV_THRESH) for
    the orders xr_orders as check_overlap, relative to max_order (default the highest one in S).  Returns
    {n: (lowest absolute, lowest relative, largest relative)}.
    """
    from scipy.linalg import eigh
    from get_xr_result_spin_adapt import S_WARN_THRESH, S_CONV_THRESH
    max_order = len(S) - 1 if max_order is None else max_order
    S0 = (S[0] + S[0].T) / 2
    spectra = {}
    S_n = np.zeros_like(S0)
    for n in range(max_order + 1):
        S_n = S_n + S[n]
        Sym = (S_n + S_n.T) / 2
        absolute = np.linalg.eigvalsh(Sym)[0]
        rel = eigh(Sym, S0, eigvals_only=True) if n > 0 else np.ones(1)
        spectra[n] = (absolute, rel[0], rel[-1])
    print("bridge overlap of the product states: lowest eigenvalue of S^[n] (weak orders up to n) / lowest and largest "
          "eigenvalue relative to S^(0)")
    for n, (absolute, low, high) in spectra.items():
        print(f"    n = {n}: {absolute:9.5f} / {low:9.5f} / {high:9.5f}")
    ref = spectra[max_order][1]
    if max_order > 0 and ref < S_WARN_THRESH:
        print(f"WARNING: bridge: the weak overlap expansion is not converged at order {max_order} or the weak product basis "
              f"is nearly linearly dependent (lowest relative eigenvalue {ref:.5f})")
    for n in xr_orders:
        if n < 1 or n > max_order:
            continue
        low = spectra[n][1]
        if low < S_WARN_THRESH:
            print(f"WARNING: bridge XR[{n}]: S^[{n}] is {'indefinite' if low < 0 else 'nearly singular'} relative to S^(0) "
                  f"(lowest relative eigenvalue {low:.5f}), E({n}) {'has' if low < 0 else 'may have'} spurious eigenvalues")
        elif n < max_order and abs(low - ref) > S_CONV_THRESH * abs(ref):
            print(f"WARNING: bridge XR[{n}]: the lowest relative eigenvalue of S^[{n}] ({low:.5f}) deviates by "
                  f"{abs(low - ref) / abs(ref):.0%} from the one at order {max_order} ({ref:.5f}), the weak overlap expansion "
                  f"is not converged at XR[{n}]")
    return spectra


# ---------------------------------------------------------------------------------------------------------------------
# the bridge energies E(n) with root following
# ---------------------------------------------------------------------------------------------------------------------

# the switch between the two routes of the generalized eigenproblem H_n x = E S_n x (pencil_eig)
EIG_SOLVE_MAX_EST = 1e-3      # largest a priori error estimate eps |H|_1 |S^-1|_1 (Eh) of the S^-1 H route
EIG_SOLVE_MAX_BERR = 1e-13    # largest backward error of a chosen root of the S^-1 H route (else QZ)


def pencil_eig(H, S, method=None):
    """
    The real eigenpairs of the (nonsymmetric) pencil H x = E S x, sorted by E: (E, V, info), info = {"route": "solve" |
    "qz", "est": the a priori error estimate of the solve route (Eh, None if not computed)}.
    Two routes with the same eigenvalues and eigenvectors:
      solve: the standard eigenproblem of S^-1 H (LU of S, threaded MKL dgeev), ~15x faster than QZ on one core and
             threaded (n = 3000: 8 s on 16 cores; QZ n = 2000: 82 s, it runs on one core whatever the thread count);
      qz:    scipy eig(H, S) (dggev), backward stable for any S including singular ones (infinite eigenvalues).
    method None (default: the environment variable XR_BRIDGE_EIG, default "auto"): "auto" takes the solve route if its
    error estimate eps |H|_1 |S^-1|_1 (|S^-1|_1 from the LAPACK condition estimate dgecon of the LU) is at most
    EIG_SOLVE_MAX_EST (Eh), else QZ; bridge_energies also checks the backward error of the chosen roots (QZ if above
    EIG_SOLVE_MAX_BERR).
    Tests (dummy bridge pencils S = B^T B + e_S, H = B^T h B - 1500 e_S + noise, |H| ~ 1500 Eh as in the production runs,
    near-linear dependence of B down to singular values^2 of 1e-13, indefinite S down to -3e-3; n = 80 against 40-digit
    mpmath, n = 1000 against QZ): the solve route is as accurate as QZ (1e-11 Eh, backward errors 1e-15) up to an
    estimate of ~1e-2; at 0.1 / 1 / 10 / 100 its error is 1e-10 / 1e-9 / 1e-9 ... 1e-7 / 4e-8 Eh with backward errors
    of 1e-13 / 1e-12 / 1e-11 / 1e-10 (QZ 1e-11 Eh throughout); for an indefinite S the two differ by up to 1e-8 Eh where
    the eigenvalue itself is ill conditioned (QZ backward error 3e-13, solve 1e-15).  The production pencils (lowest
    eigenvalue of S^[n] 0.25 - 0.5) have estimates of ~1e-11, far from the switch.
    """
    from scipy.linalg import eig, lu_factor, lu_solve, get_lapack_funcs, LinAlgError
    method = method or _os.environ.get("XR_BRIDGE_EIG", "auto")
    if method not in ("auto", "solve", "qz"):
        raise ValueError(f"pencil_eig: method {method!r} (auto, solve or qz)")
    est = None
    route = "qz"
    if method != "qz" and np.all(np.isfinite(S)) and np.all(np.isfinite(H)):
        try:
            norm_S = np.linalg.norm(S, 1)
            lu = lu_factor(S, check_finite=False)
            gecon, = get_lapack_funcs(("gecon",), (lu[0],))
            rcond, info = gecon(lu[0], norm_S, norm="1")
            est = np.finfo(float).eps * np.linalg.norm(H, 1) / (rcond * norm_S) if rcond > 0 else np.inf
            if method == "solve" or (info == 0 and est <= EIG_SOLVE_MAX_EST):
                w, V = eig(lu_solve(lu, H, check_finite=False), check_finite=False)
                route = "solve"
        except (LinAlgError, ValueError, ZeroDivisionError):
            route = "qz"
    if route == "qz":
        w, V = eig(H, S)
    fin = np.isfinite(w)
    real = np.flatnonzero(fin & (np.abs(w.imag) < 1e-8 * max(1.0, np.max(np.abs(w[fin].real)) if fin.any() else 1.0)))
    real = real[np.argsort(w[real].real)]
    return w[real].real, V[:, real].real, {"route": route, "est": est}


def pencil_backward_error(H, S, E, x):
    """|H x - E S x| / ((|H|_2 + |E| |S|_2) |x|) (the 2-norms of H and S estimated by the Frobenius norms / sqrt(n))."""
    n = max(1, H.shape[0])
    return float(np.linalg.norm(H @ x - E * (S @ x)) / ((np.linalg.norm(H) + abs(E) * np.linalg.norm(S)) / np.sqrt(n)
                                                          * np.linalg.norm(x)))


def bridge_energies(S, H, roots, root_following=True, verbose=True, eig_method=None):
    """
    E(n) of the bridge for the weak orders n = 0 ... len(H) - 1: the real eigenvalues of S_n^-1 H_n (S_n, H_n the sums of
    S[k], H[k] up to k = n) of the target roots (indices, 0 the ground state).
    root_following False: the roots in the ordering of the real eigenvalues (the lowest ones).
    root_following True (default): the target roots of n = 0 (S_0 positive definite) as above, those of n > 0 the real
    eigenvectors x with the largest weight of the n = 0 target vector c in the S_0 metric,
        (c^T S_0 x)^2 / (c^T S_0 c x^T S_0 x)
    (each root assigned once, the targets in their order).  An indefinite S_n (S_n relative to S_0 with negative
    eigenvalues, bridge_overlap_check) has spurious roots far below the physical one, whose eigenvectors have almost no S_n
    norm (x^T S_n x / x^T S_0 x of 0.02 - 0.08) and no weight of the order-0 ground state; the physical root keeps a
    weight of about 0.8 - 1.  Be2 cc-pVTZ 3.0 A, K = 1 (lowest relative eigenvalues of S_1 / S_2 -0.52 / -0.015), errors
    vs FCI: lowest roots +212 uEh / -4.66 Eh / -268 mEh, root following +212 / +794 / +367 uEh; canonical orthogonalization
    of S_n (relative eigenvalues above 0.15) or the removal of fragment states (as the K = 0 overlap truncation, without
    reoptimization) are far worse; well conditioned S_n (Cu2+-OH2) give the lowest roots.
    Returns ({n: array of E(n) of the roots}, {n: array of the weights of the chosen roots}); the chosen eigenvectors are
    kept in bridge_energies.last_vectors ({n: [vector per root]}).
    The eigenproblems: pencil_eig (eig_method None / "auto": S_n^-1 H_n if its error estimate is small, else QZ); a
    chosen root of the S_n^-1 H_n route with a backward error above EIG_SOLVE_MAX_BERR repeats that order with QZ.
    """
    roots = list(roots)
    S0 = S[0]
    energies, weights, vectors = {}, {}, {}
    ref = None
    S_n = np.zeros_like(S0)
    H_n = np.zeros_like(S0)
    routes = []

    def choose(E, V, n):
        if n == 0 or not root_following or ref is None:
            return [k if k < len(E) else None for k in roots]
        norms = oe.contract("ij,ij->j", V, S0 @ V)
        free = np.ones(len(E), bool)
        chosen = []
        for c in ref:
            if c is None or not free.any():
                chosen.append(None)
                continue
            wt = (c @ S0 @ V) ** 2 / (norms * (c @ S0 @ c))
            wt[~free] = -1
            j = int(np.argmax(wt))
            free[j] = False
            chosen.append(j)
        return chosen

    for n in range(len(H)):
        S_n = S_n + S[n]
        H_n = H_n + H[n]
        t0 = _time.time()
        E, V, info = pencil_eig(H_n, S_n, eig_method)
        chosen = choose(E, V, n)
        berr = max([pencil_backward_error(H_n, S_n, E[j], V[:, j]) for j in chosen if j is not None], default=0.0)
        note = ""
        if info["route"] == "solve" and berr > EIG_SOLVE_MAX_BERR and (eig_method or _os.environ.get("XR_BRIDGE_EIG", "auto")) == "auto":
            note = f" -> QZ (backward error {berr:.1e})"
            E, V, info = pencil_eig(H_n, S_n, "qz")
            chosen = choose(E, V, n)
            berr = max([pencil_backward_error(H_n, S_n, E[j], V[:, j]) for j in chosen if j is not None], default=0.0)
        routes.append(f"{n}: {'S^-1 H' if info['route'] == 'solve' or note else 'QZ'}{note} ("
                      + (f"estimate {info['est']:.0e}, " if info["est"] is not None else "")
                      + f"backward error {berr:.0e}, {_time.time() - t0:.0f} s)")
        lowest = np.array([E[k] if k < len(E) else np.nan for k in roots])
        if n == 0:
            ref = [V[:, k] if k is not None else None for k in chosen]
        energies[n] = np.array([E[j] if j is not None else np.nan for j in chosen])
        vectors[n] = [V[:, j] if j is not None else None for j in chosen]
        weights[n] = np.array([((ref[i] @ S0 @ V[:, j]) ** 2 / ((V[:, j] @ S0 @ V[:, j]) * (ref[i] @ S0 @ ref[i])))
                               if j is not None and ref[i] is not None else np.nan for i, j in enumerate(chosen)])
        if verbose and n > 0 and root_following and not np.allclose(energies[n], lowest, equal_nan=True):
            print(f"bridge XR[{n}] root following: the roots {[int(np.searchsorted(E, e)) for e in energies[n]]} of "
                  f"the real eigenvalues (weights of the XR[0] target vectors {np.round(weights[n], 3)}) instead of the "
                  f"lowest ones {lowest} (spurious roots of an indefinite S^[{n}])")
    if verbose:
        print(f"bridge E(n) eigenproblems ({S0.shape[0]} product states): " + "; ".join(routes))
    bridge_energies.last_vectors = vectors    # (the chosen eigenvectors per order, for the decomposition)
    return energies, weights


# ---------------------------------------------------------------------------------------------------------------------
# diagnostics of the bridge energies: intruder states and the sensitivity to the fragment state space
# ---------------------------------------------------------------------------------------------------------------------

def bridge_diagnostics(S, H, labels, roots, energies, window=0.02, mix_thresh=0.05, min_weight=0.95, drops=(1, 2),
                       sens_thresh=1e-4, max_dim=4000):
    """
    Two checks of E(n) (bridge_energies with root following), printed as they are seen (energies in uEh); the
    state-space variation (minutes for ~1000 product states) only if the intruder check (one diagonalization per order)
    warns:
    intruders: for n >= 1 every real root within window (Eh) of the followed one with a weight of the XR[0] target vector
        (S_0 metric, as bridge_energies) above mix_thresh, or a followed root with a weight below min_weight: the
        physical state is then shared with an intruder (Be2 cc-pVTZ K = 1 3.1 A, XR[2]: weights 0.91 / 0.14 at -875 /
        -7526 uEh vs FCI);
    state-space sensitivity: E(n) after dropping the last k = drops states of one sector of one fragment (each sector of
        each fragment separately, every sector keeps one state; no reoptimization, i.e. the rows and columns of those
        product states removed); a WARNING if E(n >= 1) varies by more than sens_thresh (Eh).  An ill-conditioned weak
        series (S^[n] relative to S^(0) indefinite or nearly singular) amplifies the state-space differences between
        neighbouring geometries (Be2 K = 1 XR[2]: 2.7 A -1.2 ... +6.4 mEh, 3.2 A -8 ... +6 uEh).
    labels: per product state (charge A, mult A, i_A, charge B, mult B, i_B) (the "products" of bridge_out).
    Skipped (printed) for more than max_dim product states.  Returns {n: (min, max) of the variation of E(n)} (Eh).
    """
    roots = list(roots)
    labels = np.asarray(labels)
    D = S[0].shape[0]
    # intruders (the eigenproblems as in bridge_energies, pencil_eig)
    E0, V0, _ = pencil_eig(H[0], S[0])
    refs = [V0[:, k] if k < len(E0) else None for k in roots]
    warned = False
    S_n = np.zeros_like(S[0]); H_n = np.zeros_like(S[0])
    for n in range(len(H)):
        S_n = S_n + S[n]; H_n = H_n + H[n]
        if n == 0:
            continue
        E, V, _ = pencil_eig(H_n, S_n)
        norms = oe.contract("ij,ij->j", V, S[0] @ V)
        for i, c in enumerate(refs):
            if c is None or not np.isfinite(energies[n][i]):
                continue
            wt = (c @ S[0] @ V) ** 2 / (norms * (c @ S[0] @ c))
            j = int(np.argmin(np.abs(E - energies[n][i])))
            mixing = [k for k in np.flatnonzero((wt > mix_thresh) & (np.abs(E - E[j]) < window)) if k != j]
            if mixing or wt[j] < min_weight:
                warned = True
                print(f"WARNING: bridge XR[{n}] root {roots[i]}: the followed root has an XR[0] weight of {wt[j]:.3f}"
                      + (", it shares the XR[0] state with the root(s) " + ", ".join(f"{(E[k] - E[j]) * 1e6:+.0f} uEh away (weight "
                         f"{wt[k]:.3f})" for k in mixing) + " (intruder state)" if mixing else ""))
    # state-space sensitivity
    if not warned:
        return {}
    if D > max_dim:
        print(f"bridge state-space sensitivity: skipped ({D} product states > {max_dim})")
        return {}
    sectors = [sorted({(int(c), int(m)) for c, m in labels[:, 3 * f:3 * f + 2]}) for f in (0, 1)]
    size = [{sec: int(labels[(labels[:, 3 * f] == sec[0]) & (labels[:, 3 * f + 1] == sec[1]), 3 * f + 2].max()) + 1
             for sec in sectors[f]} for f in (0, 1)]
    var = {n: [] for n in range(len(H))}
    n_eval = 0
    for f in (0, 1):
        for sec in sectors[f]:
            for k in drops:
                if size[f][sec] - k < 1:
                    continue
                drop = (labels[:, 3 * f] == sec[0]) & (labels[:, 3 * f + 1] == sec[1]) & (labels[:, 3 * f + 2] >= size[f][sec] - k)
                keep = np.flatnonzero(~drop)
                ix = np.ix_(keep, keep)
                E_k, _ = bridge_energies([s[ix] for s in S], [h[ix] for h in H], roots, verbose=False)
                n_eval += 1
                for n in range(len(H)):
                    var[n].append(E_k[n] - energies[n])
    if not n_eval:
        return {}
    out = {}
    drops_txt = "-".join(str(k) for k in drops)
    for n in range(len(H)):
        d = np.array(var[n])                  # (evaluations, roots)
        lo, hi = np.nanmin(d, axis=0), np.nanmax(d, axis=0)
        out[n] = (lo, hi)
        txt = ", ".join(f"{a * 1e6:+.0f} ... {b * 1e6:+.0f}" for a, b in zip(lo, hi))
        big = n >= 1 and np.nanmax(np.abs(d)) > sens_thresh
        print(f"{'WARNING: ' if big else ''}bridge XR[{n}]: dropping {drops_txt} states per sector ({n_eval} evaluations, one "
              f"sector of one fragment each, no reoptimization) varies the target by {txt} uEh"
              + (" (the weak series amplifies differences of the fragment state space)" if big else ""))
    return out
