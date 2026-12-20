#    (C) Copyright 2024, 2026 Marco Bauer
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

# Spin-adapted (CSF based) state solver.
#
# The fragment state spaces are stored as
#
#     states[frag][chg][mult] = list of CSF coefficient vectors
#
# which is the format provided and consumed by the hummr density backend.
#
# Currently only the gradient free variant is implemented: in every iteration the state space
# of both fragments is enlarged by states from a pool of candidate states (additional_states, e.g.
# further hummr roots or simply all CSFs as unit vectors, see unit_vector_pool),
# the XR Hamiltonian is built and diagonalized in this enlarged space and the fragment state
# spaces are compressed again by keeping the dominant eigenvectors of the fragment reduced
# density matrices of the target state(s), sector by sector.
#
# With use_gradients=True the fragments are optimized alternately with the state gradients of
# state_gradients_csf.py (gradient based variant, as in state_solver.py): the state space of the optimized
# fragment is enlarged by the gradients of its states (and, if a pool is given, the state space of the other
# fragment by states from the pool), followed by the same diagonalization and compression.

from get_xr_result_spin_adapt import memory_report, get_xr_H, get_xr_states_from_H, local_sectors, drop_empty_sectors, product_basis_mask, \
                                     multiplicities_couple
from state_gradients_csf import state_gradients
from state_screening import orthogonalize
from qode.util import struct, timer
import excitonic

import os
import time
import pickle
import numpy as np
import scipy as sp

# davidson_compress: the eigenpairs of a sector's reduced density matrix rho = X X^T from the thin SVD of X if X has at
# most this many columns per row (exact), otherwise from the accumulated rho (the largest eigenpairs only)
COMPRESS_SVD_MAX_RATIO = 0.5
# XR_COMPRESS=dense: the former route (the complete eigendecomposition of the dense rho of every sector)
COMPRESS_DENSE = os.environ.get("XR_COMPRESS", "") == "dense"
# the SVD route keeps the columns of X in memory; once those of a sector exceed COMPRESS_RECOMPRESS_BYTES
# (XR_COMPRESS_RECOMPRESS_MB), they are replaced by U s of their thin SVD without the singular values with
# s^2 < COMPRESS_RECOMPRESS_REL x s_max^2 (X X^T unchanged up to that, i.e. exact in double precision).  Without it the
# columns of all dimer terms of the pentacene dimer m3 (fragment 1, ~5e5 rows per sector) grew past 25 GB and the run
# ran out of memory (2026-11-28)
COMPRESS_RECOMPRESS_BYTES = float(os.environ.get("XR_COMPRESS_RECOMPRESS_MB", "2000")) * 1e6
COMPRESS_RECOMPRESS_REL = 1e-15
# ... and without the components with s^2 < COMPRESS_TRUNC x dens_filter_thresh (XR_COMPRESS_TRUNC; 0: only the
# relative cut above): the kept states have rho eigenvalues > dens_filter_thresh, which such components change by at
# most COMPRESS_TRUNC x dens_filter_thresh (and the states by about that over the gap).  Recompressed also whenever the
# columns added since the last recompression exceed max(COMPRESS_MIN_NEW, the kept rank): the SVD costs ~ n m^2, so
# chunks of about the rank are the cheapest
COMPRESS_TRUNC = float(os.environ.get("XR_COMPRESS_TRUNC", "1e-4"))
COMPRESS_MIN_NEW = 64
# Davidson sweeps: a (chg, mult) sector of a fragment whose weight in the (perturbed) reduced density matrix, the
# trace of its rho over that of all sectors, is below SECTOR_DROP_THRESH (XR_SECTOR_DROP; 0: never) is dropped from
# the fragment's states (and with it from its rows when it is optimized itself, i.e. for good), from the second sweep
# on (the first one gives every sector the chance to grow).  E.g. the quintets of the pentacene singlet (1e-8 of the
# weight): their states only cost columns (the other fragment's states) and CSF rows of every sigma
SECTOR_DROP_THRESH = float(os.environ.get("XR_SECTOR_DROP", "1e-7"))
# Davidson sweeps: adaptive residual tolerance per sweep step (XR_DAV_TOL_ADAPT=0: davidson_tol throughout): the
# early steps change the state spaces far more than a tight residual changes the result, so the tolerance is
# min(DAV_TOL_LOOSE, sqrt(DAV_TOL_FACTOR x |dE|)) with |dE| the largest change of the target energies in the previous
# step (DAV_TOL_LOOSE in the first two steps), davidson_tol once |dE| < 10 conv_thresh; the convergence is only
# accepted after two steps at davidson_tol (the final energies have the full accuracy)
DAV_TOL_ADAPT = os.environ.get("XR_DAV_TOL_ADAPT", "1") != "0"
DAV_TOL_LOOSE = float(os.environ.get("XR_DAV_TOL_LOOSE", "1e-3"))
DAV_TOL_FACTOR = 1e-2
# XR_DAV_TOL_STEP=f (0 < f < 1): the tolerance falls by at most the factor f per step (a jump from DAV_TOL_LOOSE to
# davidson_tol costs one long Davidson, e.g. 55 iterations in naphthalene); 0: no limit
DAV_TOL_STEP = float(os.environ.get("XR_DAV_TOL_STEP", "0"))
# the tolerance never loosens again: at most the tightest one used so far (XR_DAV_TOL_MONOTONIC=0: the former rule).
# Without it the pentacene dimer m1 (2026-11-28) went loose -> full -> loose -> full: a slowly drifting root changed
# the energies of consecutive steps by > 10 conv_thresh after three steps at davidson_tol (~1.7 h each instead of
# ~0.5 h), the loose steps then undid part of the convergence of the full ones
DAV_TOL_MONOTONIC = os.environ.get("XR_DAV_TOL_MONOTONIC", "1") != "0"


def adaptive_davidson_tol(energies, step_tols, davidson_tol, conv_thresh, force_full=False):
    """the Davidson residual tolerance of the next sweep step (see DAV_TOL_ADAPT), from the target energies of the
    previous steps and the tolerances used in them"""
    if not DAV_TOL_ADAPT or force_full:
        return davidson_tol
    loose = max(davidson_tol, DAV_TOL_LOOSE)
    if len(energies) < 2:
        tol = loose
    else:
        dE = float(np.max(np.abs(np.atleast_1d(energies[-1]) - np.atleast_1d(energies[-2]))))
        tol = min(loose, max(davidson_tol, np.sqrt(DAV_TOL_FACTOR * dE))) if dE >= 10 * conv_thresh else davidson_tol
    if DAV_TOL_STEP > 0 and step_tols:
        tol = max(tol, min(DAV_TOL_STEP * step_tols[-1], loose))
    if DAV_TOL_MONOTONIC and step_tols:
        tol = min(tol, min(step_tols))
    return tol
# Davidson sweeps: the densities of the fragment that was not changed by the previous step are reused (before: both
# fragments rebuilt at every step, ~40-130 s per fragment for anthracene); XR_REUSE_DENS=0 switches it off
REUSE_DENS = os.environ.get("XR_REUSE_DENS", "1") == "1"
# XR_MEMDEBUG=1: a breakdown of the memory held at the end of every Davidson sweep step (H^eff tensors, density
# caches, hummr engines, tracemalloc of the Python/numpy allocations by source line)
MEMDEBUG = os.environ.get("XR_MEMDEBUG", "") == "1"
DAV_MEMMAP = os.environ.get("XR_DAV_MEMMAP") or None    # see davidson
if MEMDEBUG:
    import tracemalloc
    tracemalloc.start(1)


# XR_STAGE_MEM=1: RSS, glibc heap (in use / free in the arenas), hummr's memory_info at the stages of a Davidson sweep
# step (before/after building H^eff, after its diagonal, the latter also after malloc_trim: freed but unreturned heap)
STAGE_MEM = os.environ.get("XR_STAGE_MEM", "") == "1"


def _heap_dump(label):
    """tcmalloc heap profile dump (LD_PRELOAD libtcmalloc and HEAPPROFILE=<prefix> set; no-op otherwise)"""
    if not os.environ.get("HEAPPROFILE"):
        return
    import ctypes
    try:
        lib = ctypes.CDLL(None)
        if lib.IsHeapProfilerRunning():
            lib.HeapProfilerDump(label.encode()[:60])
            print(f"HEAPDUMP {label}", flush=True)
    except (AttributeError, OSError) as e:
        print(f"HEAPDUMP failed: {e!r}", flush=True)


def _stage_mem(stage, frag, emb=None, trim=False):
    if not STAGE_MEM:
        return
    _heap_dump(f"f{frag} {stage}")
    import ctypes
    from get_xr_result_spin_adapt import _mallinfo2
    GB = 1e9
    def rss():
        with open("/proc/self/status") as f:
            return {l.split(":")[0]: int(l.split()[1]) * 1024 for l in f if l.startswith(("VmRSS", "VmHWM"))}
    libc = ctypes.CDLL("libc.so.6"); libc.mallinfo2.restype = _mallinfo2
    m = libc.mallinfo2(); st = rss()
    line = (f"STAGEMEM frag {frag} [{stage}]: RSS {st['VmRSS'] / GB:.2f} GB (peak {st['VmHWM'] / GB:.2f}), heap in use "
            f"{m.uordblks / GB:.2f} GB, free in arenas {m.fordblks / GB:.2f} GB, mmapped {m.hblkhd / GB:.2f} GB")
    if emb is not None and hasattr(emb.fragment._engine, "memory_info"):
        info = emb.fragment._engine.memory_info()
        line += "; hummr " + ", ".join(f"{k} {v / GB:.2f} GB" if k not in ("engines", "intermediate_spaces",
                                       "intermediate_cfgs", "sparse_blocks", "sparse_sides") else f"{k} {int(v)}"
                                       for k, v in info.items())
    print(line, flush=True)
    if trim:
        libc.malloc_trim(0)
        print(f"STAGEMEM frag {frag} [{stage}, after malloc_trim]: RSS {rss()['VmRSS'] / GB:.2f} GB", flush=True)


def _dens_bytes(obj, depth=0, seen=None, out=None):
    """XR_STAGE_MEM diagnostics: bytes of the numpy arrays reachable from a density object (dicts, lists, tuples,
    attributes of plain objects), split into own data and foreign (C++) buffers; each buffer is counted once"""
    if seen is None:
        seen = set()
    if out is None:
        out = {"own": 0, "foreign": 0, "n": 0, "foreign_types": {}}
    if depth > 12 or id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        if base is not obj:
            if id(base) in seen:
                return out
            seen.add(id(base))
        out["n"] += 1
        if base.base is None:
            out["own"] += base.nbytes
        else:
            out["foreign"] += base.nbytes
            t = type(base.base).__name__
            out["foreign_types"][t] = out["foreign_types"].get(t, 0) + base.nbytes
        return out
    if isinstance(obj, dict):
        for v in obj.values():
            _dens_bytes(v, depth + 1, seen, out)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _dens_bytes(v, depth + 1, seen, out)
    elif hasattr(obj, "__dict__") and not type(obj).__module__.startswith(("hummr_python", "pybind11", "builtins")):
        for v in vars(obj).values():
            _dens_bytes(v, depth + 1, seen, out)
    return out


def _stage_dens(stage, frag, dens, release_work=None):
    """XR_STAGE_MEM: the array bytes held by the density objects; XR_STAGE_RELEASE=1 additionally releases the
    hummr work data of both fragments (a diagnostic: rebuilt on demand) and drops all cached density engines, and
    reports the heap freed by each"""
    if not STAGE_MEM:
        return
    GB = 1e9
    out, seen = None, set()
    for d in dens:
        out = _dens_bytes(d, 0, seen, out)
    print(f"STAGEDENS frag {frag} [{stage}]: {out['n']} arrays, own data {out['own'] / GB:.2f} GB, foreign buffers "
          f"{out['foreign'] / GB:.2f} GB {({k: round(v / GB, 2) for k, v in out['foreign_types'].items()})}", flush=True)
    try:
        from hummr_dens.streamed import INSTANCES
        for p in list(INSTANCES):
            eng = p.fragment._engine
            info = eng.memory_info() if hasattr(eng, "memory_info") else {}
            print(f"STAGEDENS frag {frag} [{stage}] provider {id(p) % 10000} engine {id(eng) % 10000}: cache "
                  f"{p.cache_bytes() / GB:.2f} GB; " + ", ".join(f"{k} {v / GB:.2f}" for k, v in info.items()),
                  flush=True)
    except Exception as e:
        print(f"STAGEDENS providers: {e!r}")
    if os.environ.get("XR_STAGE_RELEASE", "") != "1":
        return
    import ctypes
    from get_xr_result_spin_adapt import _mallinfo2
    libc = ctypes.CDLL("libc.so.6"); libc.mallinfo2.restype = _mallinfo2
    heap = lambda: libc.mallinfo2().uordblks / GB
    h0 = heap()
    if release_work is not None:
        for f in range(2):
            release_work(f)
            print(f"STAGEDENS frag {frag} [{stage}]: heap in use after releasing the work data of fragment {f}: "
                  f"{heap():.2f} GB (before {h0:.2f})", flush=True)
    try:
        from hummr_dens.streamed import INSTANCES
        provs = {id(p.fragment._engine): p for p in list(INSTANCES)}
        for p in provs.values():
            p.fragment._engine.set_density_cache_limit(0)
        print(f"STAGEDENS frag {frag} [{stage}]: heap in use after dropping all cached density engines {heap():.2f} GB",
              flush=True)
        for p in provs.values():
            if p.memory_budget is not None:
                p.fragment._engine.set_density_cache_limit(int(p.memory_budget))
    except Exception as e:
        print(f"STAGEDENS engine drop: {e!r}")


def _memdebug(stage, emb, extra):
    GB = 1e9
    nbytes = lambda a: getattr(a, "nbytes", 0)
    d = sum(nbytes(T) for T in emb.dimer.values())
    m = sum(nbytes(T) for T in emb.monomer.values())
    big = sorted(((nbytes(T), k) for k, T in emb.dimer.items()), key=lambda t: -t[0])[:5]
    print(f"MEMDEBUG [{stage}] emb: {len(emb.dimer)} dimer tensors {d / GB:.2f} GB, {len(emb.monomer)} monomer "
          f"{m / GB:.3f} GB, diagonal {nbytes(getattr(emb, '_diagonal', None)) / GB:.2f} GB, dim_a {emb.dim_a}, "
          f"dim_b {emb.dim_b}; largest dimer tensors {[(round(b / GB, 3), k[0][0], k[1], k[2], k[3]) for b, k in big]}")
    for name, obj in extra.items():
        print(f"MEMDEBUG [{stage}] {name}: {obj / GB:.2f} GB")
    try:
        from hummr_dens.streamed import INSTANCES
        seen = set()
        for p in list(INSTANCES):
            eng = p.fragment._engine
            line = f"provider {id(p) % 10000}: cache {p.cache_bytes() / GB:.2f} GB"
            if id(eng) not in seen and hasattr(eng, "memory_info"):
                seen.add(id(eng))
                info = eng.memory_info()
                line += f", engine {id(eng) % 10000}: " + ", ".join(
                    f"{k} {v / GB:.2f} GB" if k not in ("engines", "intermediate_spaces", "intermediate_cfgs", "sparse_blocks", "sparse_sides")
                    else f"{k} {int(v)}" for k, v in info.items())
            print(f"MEMDEBUG [{stage}] {line}")
    except Exception as e:
        print(f"MEMDEBUG [{stage}] providers: {e!r}")
    import gc, ctypes
    gc.collect()
    ext, n_ext, owned = 0, 0, 0
    for o in gc.get_objects():
        if isinstance(o, np.ndarray):
            base = o
            while isinstance(getattr(base, "base", None), np.ndarray):
                base = base.base
            if base.base is not None and not isinstance(base.base, (bytes, bytearray, memoryview)):
                ext += o.nbytes; n_ext += 1
            elif o.base is None:
                owned += o.nbytes
        elif isinstance(o, (list, tuple)) and len(o) and isinstance(o[0], np.ndarray):
            pass
    print(f"MEMDEBUG [{stage}] gc-tracked arrays: own data {owned / GB:.2f} GB, C++/foreign buffers {ext / GB:.2f} GB "
          f"({n_ext} arrays)")
    try:
        from get_xr_result_spin_adapt import _mallinfo2
        libc = ctypes.CDLL("libc.so.6"); libc.mallinfo2.restype = _mallinfo2
        heap = lambda: libc.mallinfo2().uordblks / GB
        from hummr_dens.streamed import INSTANCES
        engines = {id(p.fragment._engine): p.fragment._engine for p in list(INSTANCES)}
        h0 = heap()
        if os.environ.get("XR_MEMDEBUG_DROP", "") != "1":    # (dropping all cached engines alters the run)
            raise RuntimeError(f"heap in use {h0:.2f} GB (engine drop test off, XR_MEMDEBUG_DROP=1)")
        for eng in engines.values():
            eng.set_density_cache_limit(0)
        h1 = heap()
        for p in list(INSTANCES):
            if p.memory_budget is not None:
                p.fragment._engine.set_density_cache_limit(int(p.memory_budget))
        print(f"MEMDEBUG [{stage}] heap in use {h0:.2f} GB, after dropping all cached engines {h1:.2f} GB")
    except Exception as e:
        print(f"MEMDEBUG [{stage}] engine drop test failed: {e!r}")
    import tracemalloc
    snap = tracemalloc.take_snapshot()
    stats = snap.statistics("lineno")
    print(f"MEMDEBUG [{stage}] tracemalloc total {sum(s.size for s in stats) / GB:.2f} GB, top lines:")
    for st in stats[:15]:
        print(f"MEMDEBUG     {st.size / GB:8.3f} GB {st.count:8d} blocks  {st.traceback[0].filename.split('/')[-1]}:{st.traceback[0].lineno}")
    print(f"MEMDEBUG [{stage}] traced peak {tracemalloc.get_traced_memory()[1] / GB:.2f} GB", flush=True)
    tracemalloc.reset_peak()


def _states_key(frag_states):
    """fingerprint of a fragment's states (sectors, shapes and the bytes of the vectors)"""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for chg in sorted(frag_states):
        for mult in sorted(frag_states[chg]):
            h.update(repr((chg, mult, len(frag_states[chg][mult]))).encode())
            for v in frag_states[chg][mult]:
                h.update(np.ascontiguousarray(v, dtype=float).tobytes())
    return h.digest()



def count_states(states):
    return {chg: {mult: len(vecs) for mult, vecs in mult_dict.items()} for chg, mult_dict in states.items()}

def unit_vector_pool(states, n_passes=1, csf_indices=None):
    """
    Pool of candidate states consisting of all CSFs of every sector, i.e. unit vectors (zero vectors with a
    single 1) in the CSF basis of the sector.  The dimension is taken from the given states (at least one
    state per sector is required).  Candidates, which are (nearly) contained in the current state space,
    are skipped by the solver, so the pool can be passed through completely.
    n_passes:    the CSFs are offered this many times (CSFs discarded in an early compression can become
                 relevant again later)
    csf_indices: optional csf_indices[chg][mult] = CSF indices, which restrict the pool of the sector to these
                 CSFs (e.g. those of a selected CI space, see hummr_dens.space_selection)
    """
    pool = {}
    for chg, mult_dict in states.items():
        for mult, vecs in mult_dict.items():
            if len(vecs) == 0:
                raise ValueError(f"unit_vector_pool needs at least one state in sector (chg {chg}, mult {mult}) for its dimension")
            unit_vectors = np.eye(len(vecs[0]))
            if csf_indices is not None:
                unit_vectors = unit_vectors[csf_indices[chg][mult]]
            pool.setdefault(chg, {})[mult] = list(unit_vectors) * n_passes
    return pool

def real_eigenvectors(vals, vecs, degeneracy_tol=1e-7, imag_tol=1e-10):
    """
    real, unit-norm eigenvectors (columns) of a real non-symmetric matrix from the (complex) ones of numpy/scipy eig,
    for real eigenvalues vals: a non-degenerate eigenvector is real up to its phase, which is fixed; the eigenvectors
    of a degenerate cluster (|E_i - E_j| < degeneracy_tol, e.g. the two components of a Pi state) may be complex
    mixtures, which are replaced by an orthonormal real basis of the same space (the leading left singular vectors
    of their real and imaginary parts; any basis of an eigenspace is one of eigenvectors)
    """
    vals = np.real(np.asarray(vals))
    out = np.zeros(vecs.shape)
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and abs(vals[j] - vals[j - 1]) < degeneracy_tol:
            j += 1
        block = vecs[:, i:j]
        vec = block[:, 0] * np.conj(block[np.argmax(np.abs(block[:, 0])), 0])
        if j - i == 1 and np.linalg.norm(np.imag(vec)) <= imag_tol * np.linalg.norm(vec):
            out[:, i] = np.real(vec) / np.linalg.norm(np.real(vec))
        elif j - i == 1:
            # complex, but no degenerate partner among the given roots (e.g. the list ends within a degenerate
            # cluster): the dominant real direction of its span
            print(f"WARNING: the eigenvector of {vals[i]:.8f} is complex (degenerate with a root not solved for?), "
                  "its dominant real direction is used")
            U = np.linalg.svd(np.stack([np.real(vec), np.imag(vec)], axis=1), full_matrices=False)[0]
            out[:, i] = U[:, 0]
        else:
            U, s, _ = np.linalg.svd(np.concatenate([np.real(block), np.imag(block)], axis=1), full_matrices=False)
            if s[j - i - 1] < 1e-8 * s[0]:
                raise ValueError(f"the eigenvectors of the degenerate roots {vals[i:j]} do not span a real space of their dimension")
            out[:, i:j] = U[:, :j - i]
        i = j
    return out

def save_states(path, states, csf_layout, **info):
    """
    writes the fragment states states[frag][chg][mult] (lists of CSF vectors) together with the CSF layout of their
    space ({chg: {mult: [(cfg, pos, dim)]}}, dens_provider.csf_layout) and optional info (e.g. the geometry), so that
    load_states can map them onto another (selected) CSF space; csf_layout: one for all fragments, or a list (per
    fragment, different fragments)
    """
    with open(path, "wb") as f:
        pickle.dump({"states": [{chg: {mult: [np.asarray(v, dtype=float) for v in vecs] for mult, vecs in by_mult.items()}
                                 for chg, by_mult in frag_states.items()} for frag_states in states],
                     "csf_layout": csf_layout, "info": info}, f)

def map_states(states, old_layout, new_layout):
    """
    states[chg][mult] (CSF vectors of the space old_layout) on the CSF space new_layout via their CFGs (the CSFs of a
    CFG do not depend on the rest of the space), without orthonormalization: exact if new_layout contains all CFGs of
    old_layout (e.g. a selected space and its extension), CFGs missing in new_layout are dropped
    """
    out = {}
    for chg, by_mult in states.items():
        for mult, vecs in by_mult.items():
            old = {cfg: (pos, dim) for cfg, pos, dim in old_layout[chg][mult]}
            new = new_layout[chg][mult]
            n_new = sum(dim for _, _, dim in new)
            mapped = []
            for vec in vecs:
                v = np.zeros(n_new)
                for cfg, pos, dim in new:
                    if cfg in old:
                        v[pos:pos + dim] = vec[old[cfg][0]:old[cfg][0] + dim]
                mapped.append(v)
            out.setdefault(chg, {})[mult] = mapped
    return out

def load_states(path, csf_layout_all, thresh=1e-8):
    """
    reads the states written by save_states and maps them onto the CSF space with csf_layout via their CFGs (the
    CSFs of a CFG do not depend on the rest of the space; CFGs missing in the new space are dropped, new ones get zero
    coefficients), then orthonormalizes them per sector (vectors with a norm below thresh after the mapping are
    dropped). csf_layout: one for all fragments, or a list (per fragment; also the written layout may be such a list).
    Returns (states[frag][chg][mult], info).
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    per_frag = lambda lay, f: lay[f] if isinstance(lay, (list, tuple)) else lay
    states = []
    for f_index, frag_states in enumerate(data["states"]):
        old_layout, csf_layout_f = per_frag(data["csf_layout"], f_index), per_frag(csf_layout_all, f_index)
        mapped = {}
        for chg, by_mult in frag_states.items():
            for mult, vecs in by_mult.items():
                if chg not in csf_layout_f or mult not in csf_layout_f[chg]:
                    continue
                old = {cfg: (pos, dim) for cfg, pos, dim in old_layout[chg][mult]}
                new_layout = csf_layout_f[chg][mult]
                n_new = sum(dim for _, _, dim in new_layout)
                out = []
                for vec in vecs:
                    v = np.zeros(n_new)
                    for cfg, pos, dim in new_layout:
                        if cfg in old:
                            v[pos:pos + dim] = vec[old[cfg][0]:old[cfg][0] + dim]
                    for u in out:
                        v -= (u @ v) * u
                    if np.linalg.norm(v) > thresh:
                        out.append(v / np.linalg.norm(v))
                if out:
                    mapped.setdefault(chg, {})[mult] = out
        states.append(mapped)
    return states, data["info"]

def optimize_states(max_iter, xr_order, states, additional_states, ints, build_dens, monomer_charges, target_multiplicity,
                    target_charge=0, max_states_per_sector=15, conv_thresh=1e-6, dens_filter_thresh=1e-7, target_state=0, eval_reduced=False,
                    exhaust_pool=False, lin_dep_thresh=1e-6, use_gradients=False, grad_level="herm", grad_conv_thresh=1e-5,
                    pool_order="given", embedded=None, use_davidson=False, davidson_tol=1e-5, davidson_max_iter=100,
                    davidson_max_size=40, dm_perturbation=1e-3, davidson_preconditioner=True, dm_vectors="right",
                    state_weights=None, target_weights=None, space_conv_thresh=1e-6, sector_drop_thresh=None,
                    release_work=None):
    """
    max_iter:              maximum number of enlarge-diagonalize-compress cycles
    target_state:          index (0: lowest root of the target block) or list of indices of the roots the states are
                           optimized for (state averaging): the compressions keep the dominant eigenvectors of the
                           averaged reduced density matrix sum_k w_k rho_k (the Davidson sweeps: of the target roots of
                           the embedded problem, with the perturbation averaged in the same way); the energies are then
                           arrays over the target roots, converged if all of them are.  The roots below the highest
                           target are always solved for (the eigenvectors are found by their order), whether they are
                           targets or not
    target_weights:        weights w_k of the target roots (normalized to one; default: equal weights)
    states:                states[frag][chg][mult] = list of CSF vectors (initial guess), modified in place
    additional_states:     same structure, pool of candidate states, which are added successively
    exhaust_pool:          only stop due to convergence once the pool has been passed through completely
                           (with a unit-vector pool the energy may stagnate for some iterations, before an
                           important CSF is reached)
    lin_dep_thresh:        candidates whose component orthogonal to the current state space is smaller are skipped
    use_gradients:         gradient based variant: alternately enlarge the state space of one fragment by its state
                           gradients (and the other one from the pool, if given)
    grad_level:            "herm" (right eigenvector only) or "full" (exact gradient of the non-hermitian eigenvalue,
                           left and right eigenvectors), see state_gradients_csf.py.  Since the compression keeps the
                           dominant states of the reduced density matrix of the right eigenvector, the fixed point of
                           this solver is the one of the "herm" gradient (the "full" gradient does not vanish there, so
                           the solver does not converge with it, although each step is a valid search direction).
    grad_conv_thresh:      the gradient based variant is converged, if additionally the norm of the gradients is below
    build_dens:            build_dens(frag, states[frag]) -> fragment densities as needed by get_xr_H
    max_states_per_sector: the enlarged state space contains at most this many states per (chg, mult) sector, unless
                           the sector already holds more states (after compression), in which case it may grow by 1/3
                           of its current size, i.e. the cap is max(max_states_per_sector, 4/3 * n_current)
    pool_order:            "given": the pool is passed through in its order, "cipsi": after every solve, the remaining
                           pool vectors v of each fragment are reordered by their first-order (Epstein-Nesbet)
                           importance sum_b (v^T r_b)^2 / (E - <v b|H^eff|v b>)^2, r = (H^eff - E) x the residual of
                           the target state x in the fragment's complete CSF space (embedded XR[0] problem, the
                           current states projected out, the diagonal element in the diagonal approximation
                           sum_p v_p^2 H^eff_{pb,pb}, exact for the CSF pool), most important first; "residual": the
                           same without the denominator, ||v^T r||^2
    embedded:              embedded(frag, dens, H1) -> embedded.EmbeddedHamiltonian of fragment frag (pool_order="cipsi",
                           use_davidson)
    use_davidson:          Davidson sweeps instead of the pool: alternately for both fragments, the target state of the
                           XR[0] problem with the fragment's complete (selected) CSF space and the other fragment's
                           states fixed (embedded.py) is solved with a non-symmetric Davidson (residual norm
                           davidson_tol, at most davidson_max_iter iterations, subspace restarted at
                           davidson_max_size), and the fragment's states are replaced by the eigenvectors of its
                           (perturbed, see dm_perturbation) reduced density matrix per sector with eigenvalues above
                           dens_filter_thresh (at least one, at most max_states_per_sector); XR[0] only, several target
                           roots with a block Davidson (all roots up to the highest target)
    davidson_preconditioner: diagonal (Davidson) preconditioner (D - theta)^-1 with the diagonal D of H^eff
    dm_perturbation:       weight alpha of the density-matrix perturbation of the Davidson sweeps (White's correction
                           of single-site DMRG): rho += alpha sum_t Y_t Y_t^T with Y_t the contributions of the dimer
                           terms to H^eff x, which contain the fragment's directions coupling the target state to
                           the other fragment's states outside its current set (without it, the number of states per
                           sector cannot grow beyond the other fragment's); these directions are the ones XR[1] and
                           XR[2] couple to, so alpha also decides how well the states describe the higher XR orders
    dm_vectors:            the vectors of the reduced density matrix of the Davidson sweeps: "right" (the right
                           eigenvector x) or "left_right" (additionally the left eigenvector l of the non-symmetric
                           H^eff, from a second Davidson with (H^eff)^T: rho = (X X^T + L L^T) / 2 with ||x|| = ||l|| = 1,
                           and the perturbation alpha/2 sum_t (Y_t Y_t^T + Z_t Z_t^T), Z_t the dimer-term contributions to
                           (H^eff)^T l); the error of the Ritz value in the truncated space is of the order of the
                           products of the parts of l and x outside of it
    release_work:          Davidson sweeps: release_work(frag) frees the work data of fragment frag's density engine
                           (hummr's intermediate CI spaces, op lists and engines, which are rebuilt on demand), called
                           for the other fragment as soon as the embedded Hamiltonian of a step is built (the other
                           fragment's densities are only needed for it), so that one fragment's work data is resident
                           during the Davidson iterations and the compression; None: kept
    sector_drop_thresh:    Davidson sweeps: sectors below this weight are dropped from the second sweep on (None:
                           SECTOR_DROP_THRESH, i.e. XR_SECTOR_DROP or 1e-7; 0: never)
    space_conv_thresh:     Davidson sweeps: converged only if additionally the state spaces have settled, i.e. in the
                           last step of each fragment the weight of its new states outside the span of its previous ones,
                           sum_i w_i (1 - |P_old v_i|^2) / sum_i w_i (w_i the eigenvalues of the reduced density matrix
                           of the compression, summed over the sectors), is below this threshold (None: energy only).
                           The energy alone can miss a new state: anthracene dimer, a restart sweep from the energy-
                           converged states added a singlet state of weight 4e-4 (relative 7e-5) and lowered XR[0] by
                           62 uEh
    state_weights:         if given (a list of two dicts), state_weights[frag][chg][mult] is set to the weights of the final
                           states in the reduced density matrix of their last compression (perturbed for the Davidson
                           sweeps), in the order of the states, e.g. to truncate the state space further afterwards
    eval_reduced:          additionally evaluate the energy in the compressed state space (debugging only,
                           requires an additional density and Hamiltonian build per iteration)
    returns the energy histories of the enlarged and of the compressed state spaces (the latter only if eval_reduced)
    and the optimized states
    """
    target_states = [int(target_state)] if np.ndim(target_state) == 0 else [int(k) for k in target_state]
    if len(set(target_states)) != len(target_states) or min(target_states) < 0:
        raise ValueError(f"target_state has to be a root index or a list of distinct root indices, not {target_state!r}")
    if target_weights is None:
        target_weights = np.full(len(target_states), 1 / len(target_states))
    else:
        target_weights = np.asarray(target_weights, dtype=float)
        if target_weights.shape != (len(target_states),) or np.any(target_weights < 0) or target_weights.sum() <= 0:
            raise ValueError(f"target_weights {target_weights} do not fit the target states {target_states}")
        target_weights = target_weights / target_weights.sum()
    n_roots = max(target_states) + 1     # the roots that are solved for

    pool_tracker = [{chg: {mult: 0 for mult in mult_dict} for chg, mult_dict in additional_states[frag].items()} for frag in range(2)]

    def pool_exhausted():
        return all(pool_tracker[frag][chg][mult] >= len(pool) for frag in range(2)
                   for chg, mult_dict in additional_states[frag].items() for mult, pool in mult_dict.items())

    def solve_left_right(dens):
        """target energy, right and left eigenvectors (reshaped to the product dimensions) and H1"""
        if len(target_states) > 1:
            raise NotImplementedError("the gradient based variant is only implemented for a single target state")
        from get_xr_result_spin_adapt import get_xr_H_target
        if target_charge is not None:
            # (the dimer term only in the target product states, excitonic.IndexedBlock)
            H1, H2 = get_xr_H_target(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge)
            mask = H2.index
        else:
            H1, H2 = get_xr_H(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge=target_charge)
            mask = product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity)
        out = struct(log=lambda *args: None)
        E, vec_l, vec_r = excitonic.fci((H1, [[None, H2], [None, None]]), out, timer(), target_state=target_states[0],
                                        get_left_and_right=True, basis_mask=mask)
        dims = [H.shape[0] for H in H1]
        def real(vec):
            vec = vec * np.conj(vec[np.argmax(np.abs(vec))]) / np.abs(vec[np.argmax(np.abs(vec))])
            if np.linalg.norm(np.imag(vec)) > 1e-10 * np.linalg.norm(vec):
                raise ValueError("imaginary part of eigenvector is not negligible")
            return np.real(vec)
        vec_r, vec_l = real(vec_r), real(vec_l)
        return np.real(E), (vec_r / np.linalg.norm(vec_r)).reshape(dims), vec_l.reshape(dims), H1

    def add_gradient_states(frag, gradients):
        """append the gradients (orthogonalized against the current states) to the state space of frag"""
        n_added, norms = 0, []
        for chg, mult_dict in gradients.items():
            for mult, grads in mult_dict.items():
                current = [np.array(vec, dtype=float) for vec in states[frag][chg][mult]]
                n_before = len(current)
                for g in grads:
                    norms.append(np.linalg.norm(g))
                    Q = np.array(current)
                    g = g - Q.T @ (Q @ g)
                    g = g - Q.T @ (Q @ g)
                    if np.linalg.norm(g) < grad_conv_thresh * 1e-2:    # (nearly) vanishing or already contained
                        continue
                    current.append(g / np.linalg.norm(g))
                n_added += len(current) - n_before
                states[frag][chg][mult] = current
                print(f"frag {frag}, chg {chg}, mult {mult}: {len(current) - n_before} gradient states added, "
                      f"gradient norms {np.array2string(np.array(norms[-len(grads):]), precision=1)}")
        return n_added, np.sqrt(np.sum(np.square(norms)))

    def enlarge_state_space(frag):
        """
        add linearly independent states from the pool until max(max_states_per_sector, 4/3 * n_current) is reached
        (candidates, which are already contained in the current state space, are skipped); returns the number of
        added states
        """
        n_added = 0
        for chg, mult_dict in additional_states[frag].items():
            for mult, pool in mult_dict.items():
                current = [np.array(vec, dtype=float) for vec in states[frag].setdefault(chg, {}).setdefault(mult, [])]
                n_before, n_skipped = len(current), 0
                # sectors, which require many states, may push beyond max_states_per_sector by a relative increase of 1/3
                # (the XR evaluation scales as the fourth order in the number of states, so this is roughly a factor of 3)
                max_states = max(max_states_per_sector, n_before * 4 // 3)
                Q = np.array(current) if len(current) > 0 else None    # orthonormal rows
                while len(current) < max_states and pool_tracker[frag][chg][mult] < len(pool):
                    vec = np.array(pool[pool_tracker[frag][chg][mult]], dtype=float)
                    pool_tracker[frag][chg][mult] += 1
                    if len(current) > 0:
                        vec = vec - Q.T @ (Q @ vec)
                        vec = vec - Q.T @ (Q @ vec)    # second pass for numerical orthogonality
                    norm = np.linalg.norm(vec)
                    if norm < lin_dep_thresh:
                        n_skipped += 1
                        continue
                    current.append(vec / norm)
                    Q = np.array(current)
                n_added += len(current) - n_before
                states[frag][chg][mult] = current
                if len(current) > n_before or n_skipped > 0:
                    print(f"frag {frag}, chg {chg}, mult {mult}: {len(current) - n_before} states added, {n_skipped} skipped "
                          f"({len(pool) - pool_tracker[frag][chg][mult]} left in pool)")
        return n_added

    last = struct(H1=None)

    def cipsi_reorder(dens, E, target_vec):
        """reorders the remaining pool vectors of both fragments by their first-order importance (see pool_order)"""
        if xr_order != 0 or len(target_states) > 1:
            raise NotImplementedError("pool_order='cipsi' is implemented for XR[0] and a single target state")
        for frag in range(2):
            remaining = {(chg, mult): pool_tracker[frag][chg][mult] for chg, mult_dict in additional_states[frag].items()
                         for mult, pool in mult_dict.items() if pool_tracker[frag][chg][mult] < len(pool)}
            if not remaining:
                continue
            emb = embedded(frag, dens, last.H1)
            d = target_vec if frag == 0 else target_vec.T          # (fragment's local states, other's local states)
            x = emb.states_to_csf(drop_empty_sectors(states[frag]), d)
            r = emb.sigma(x) - E * x
            allowed = allowed_pairs(emb)
            for (chg, mult), start in remaining.items():
                if (chg, mult) not in emb.rows:
                    continue
                r_s = r[emb.rows[(chg, mult)]]
                if len(states[frag][chg][mult]) > 0:
                    C = np.array(states[frag][chg][mult], dtype=float)
                    r_s = r_s - C.T @ (C @ r_s)
                pool = additional_states[frag][chg][mult]
                rest = pool[start:]
                if pool_order == "residual":
                    importance = [np.sum((np.asarray(v, dtype=float) @ r_s) ** 2) for v in rest]
                else:
                    # Epstein-Nesbet: sum_b (v^T r_b)^2 / (E - <v b|H^eff|v b>)^2, the diagonal element in the
                    # diagonal approximation sum_p v_p^2 D[p, b] (exact for the CSF pool)
                    D_s, cols = emb.diagonal()[emb.rows[(chg, mult)]], allowed[emb.rows[(chg, mult)]].any(axis=0)
                    importance = []
                    for v in rest:
                        v = np.asarray(v, dtype=float)
                        denom = E - (v ** 2) @ D_s[:, cols]
                        denom = np.where(np.abs(denom) < 1e-4, np.copysign(1e-4, denom), denom)
                        importance.append(np.sum(((v @ r_s[:, cols]) / denom) ** 2))
                order = np.argsort(importance)[::-1]
                pool[start:] = [rest[i] for i in order]
                print(f"frag {frag}, chg {chg}, mult {mult}: pool reordered by first-order importance "
                      f"(largest {importance[order[0]]:.2e}, {len(rest)} remaining)")

    def solve(dens, roots=None):
        """energies (a scalar for a single root) and eigenvectors (reshaped to the product dimensions) of the roots
        (default: the target states) in the product basis of the current states"""
        roots = target_states if roots is None else roots
        n_states = [count_states(drop_empty_sectors(states[frag])) for frag in range(2)]
        from get_xr_result_spin_adapt import get_xr_H_target
        if target_charge is not None:
            # (the dimer term only in the target product states, excitonic.IndexedBlock)
            H1, H2 = get_xr_H_target(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge)
            mask = H2.index
        else:
            H1, H2 = get_xr_H(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge=target_charge)
            mask = product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity)
        last.H1 = H1
        # an int target_state allows excitonic.fci to use the sparse eigensolver
        E, vecs = get_xr_states_from_H(H1, H2, target_state=roots if len(roots) > 1 else roots[0], basis_mask=mask)
        H2 = None
        vecs = vecs.reshape(vecs.shape[0], -1)
        dims = [H.shape[0] for H in H1]
        real_vecs = real_eigenvectors(np.atleast_1d(E), vecs)
        target_vecs = [real_vecs[:, i].reshape(dims) for i in range(len(roots))]
        return np.real(E), target_vecs, n_states

    def compress_state_space(target_vecs, n_states):
        """
        Replace the states of every sector by the dominant eigenvectors of the (state-averaged) fragment
        reduced density matrix restricted to this sector. Contributions of the reduced density matrix
        between different sectors are neglected (they vanish for spin-pure target states, if the
        sectors differ in multiplicity, and always if they differ in charge).
        """
        dens_mats = [sum(w * vec @ vec.T for w, vec in zip(target_weights, target_vecs)),   # contract over frag 1
                     sum(w * vec.T @ vec for w, vec in zip(target_weights, target_vecs))]   # contract over frag 0
        for frag in range(2):
            for chg, mult, sl in local_sectors(n_states[frag], monomer_charges[frag]):
                rho = dens_mats[frag][sl, sl]
                eigvals, eigvecs = sp.linalg.eigh(0.5 * (rho + rho.T))
                order = np.argsort(eigvals)[::-1]
                eigvals, eigvecs = eigvals[order], eigvecs[:, order]
                keep = eigvals > dens_filter_thresh
                C = np.array(states[frag][chg][mult])   # n_sector_states x n_csf
                new_C = eigvecs[:, keep].T @ C
                if len(new_C) > 0:
                    new_C = orthogonalize(new_C, eps=dens_filter_thresh)
                states[frag][chg][mult] = [vec for vec in new_C]
                if state_weights is not None:
                    state_weights[frag].setdefault(chg, {})[mult] = eigvals[keep][:len(new_C)]
                print(f"frag {frag}, chg {chg}, mult {mult}: {len(new_C)} of {C.shape[0]} states kept, "
                      f"dens eigvals {np.array2string(eigvals[keep], precision=2)}, "
                      f"largest discarded {np.max(eigvals[~keep], initial=0.):.2e}")

    def allowed_pairs(emb):
        """mask of x[p, b]: the sector pairs with the target charge, whose multiplicities can couple to the target"""
        mask = np.zeros((emb.dim_a, emb.dim_b), dtype=bool)
        for sec_a, rows in emb.rows.items():
            for sec_b, cols in emb.cols.items():
                if sec_a[0] + sec_b[0] == target_charge and multiplicities_couple(sec_a[1], sec_b[1], target_multiplicity):
                    mask[rows, cols] = True
        return mask

    def davidson(emb, x0s, E0s, transpose=False, tol=None, consume_guess=False):
        """the lowest len(x0s) (real) eigenpairs of H^eff (transpose: (H^eff)^T, i.e. the left eigenvectors) in the
        allowed sector pairs, ordered by their energy, starting from x0s (non-symmetric block Davidson; the converged
        roots get no further correction vectors).  Returns (thetas, xs) with unit-norm x[p, b]."""
        mask = allowed_pairs(emb)
        n = int(mask.sum())
        k = len(x0s)
        if n < k:
            raise ValueError(f"the embedded problem has {n} dimensions, fewer than the {k} roots solved for")
        diag = emb.diagonal()[mask] if davidson_preconditioner else None
        sigma = emb.sigma_T if transpose else emb.sigma
        davidson_tol_ = davidson_tol if tol is None else tol
        max_size = min(max(davidson_max_size, 4 * k), n)
        t_dav, t_sig, n_sig = time.time(), 0.0, 0
        def apply(v):
            nonlocal t_sig, n_sig
            t0 = time.time()
            x = np.zeros(mask.shape)
            x[mask] = v
            out = sigma(x)[mask]
            t_sig += time.time() - t0
            n_sig += 1
            return out
        # the subspace V and W = H^eff V in preallocated (max_size + k) x n blocks (rows), so that the products with
        # them need no copies (before: lists, turned into arrays by every Ritz step and orthogonalization, ~4 copies
        # of the subspace at once, ~24 GB for the phenalenyl dimer at n = 12.7 M); with XR_DAV_MEMMAP=<dir> the
        # blocks are memory-mapped files in <dir> (the subspace streamed from disk by the products)
        cap = max_size + k
        if DAV_MEMMAP:
            import tempfile
            files = [tempfile.NamedTemporaryFile(dir=DAV_MEMMAP, suffix=".dav") for _ in range(2)]
            V, W = (np.memmap(f.name, dtype=float, mode="w+", shape=(cap, n)) for f in files)
        else:
            V, W = np.empty((cap, n)), np.empty((cap, n))
        m = 0
        def orthonormal_add(ts):
            """appends the components of ts orthogonal to V (normalized, linearly independent ones only)"""
            nonlocal m
            for t in ts:
                t = np.array(t, dtype=float)
                for _ in range(2):
                    if m:
                        t -= V[:m].T @ (V[:m] @ t)
                norm = np.linalg.norm(t)
                if norm > 1e-10:
                    V[m] = t / norm
                    W[m] = apply(V[m])
                    m += 1
        def ritz():
            """the lowest k Ritz pairs by their real part, the vectors real (phase-fixed) and normalized"""
            vals, vecs = sp.linalg.eig(V[:m] @ W[:m].T)
            order = np.argsort(vals.real)[:k]
            thetas, Y = vals[order], vecs[:, order]
            for j in range(k):
                if abs(thetas[j].imag) > 1e-8:
                    print(f"WARNING: Davidson Ritz value {thetas[j]:.8f} is complex, its real part is used")
            # (V is orthonormal, so the real basis of y is one of u = V y; complex conjugate Ritz pairs and the complex
            #  mixtures of degenerate ones are replaced by a real basis of their span)
            Y = real_eigenvectors(thetas.real, Y, degeneracy_tol=1e-8 + 1e-8 * np.abs(thetas.real).max())
            return thetas.real, Y
        orthonormal_add([x0[mask] for x0 in x0s])
        if consume_guess:
            # (the caller's full-size guesses (dim_a x dim_b each, ~7x the Davidson dimension) are not needed any more:
            #  released for the whole Davidson, 4 x 5.3 GB for the anthracene (14,14) dimer at 97 M (2026-12-18))
            x0s.clear()
        orthonormal_add([np.random.default_rng(m).standard_normal(n) for _ in range(k - m)])
        thetas, res = np.asarray(E0s, dtype=float), np.full(k, np.inf)
        for it in range(davidson_max_iter):
            thetas, Y = ritz()
            U, WY = V[:m].T @ Y, W[:m].T @ Y
            R = WY - U * thetas
            res = np.linalg.norm(R, axis=0)
            if np.all(res < davidson_tol_):
                break
            if m + int(np.sum(res >= davidson_tol_)) > max_size:
                # restart with the current Ritz vectors (orthonormalized, W transformed alike)
                Q, Rq = np.linalg.qr(U)
                WQ = WY @ np.linalg.inv(Rq)
                m = Q.shape[1]
                V[:m], W[:m] = Q.T, WQ.T
                Q = WQ = None
            ts = []
            for j in np.flatnonzero(res >= davidson_tol_):
                if davidson_preconditioner:
                    # diagonal (Davidson) preconditioner, small denominators bounded
                    denom = diag - thetas[j]
                    ts.append(-R[:, j] / np.where(np.abs(denom) < 1e-4, np.copysign(1e-4, denom), denom))
                else:
                    ts.append(R[:, j])
            n_before = m
            WY = R = None
            orthonormal_add(ts)
            ts = None
            if m == n_before:
                break
        V = W = None
        print(f"Davidson{' (left)' if transpose else ''}: E = {np.array2string(thetas, precision=10)}, residuals "
              f"{np.array2string(res, precision=2)} after {it + 1} iterations (dimension {n}, tolerance {davidson_tol_:.1e})")
        t_tot = time.time() - t_dav
        print(f"TIMING Davidson: {t_tot:.1f} s, {n_sig} sigma {t_sig:.1f} s ({t_sig / max(n_sig, 1):.1f} s each), "
              f"subspace algebra {t_tot - t_sig:.1f} s{' (memmap)' if DAV_MEMMAP else ''}")
        xs = []
        for j in range(k):
            x = np.zeros(mask.shape)
            x[mask] = U[:, j] / np.linalg.norm(U[:, j])
            xs.append(x)
        return thetas, xs

    def davidson_compress(frag, emb, xs, x_lefts=None, allow_drop=False):
        """the fragment's new states: dominant eigenvectors of its (perturbed) reduced density matrix per sector,
        averaged over the target roots with target_weights (of the right eigenvectors xs, and the left ones x_lefts,
        if given, see dm_vectors)"""
        # (one root at a time: its full-size vectors (dim_a x dim_b, ~7x the Davidson dimension) are released from the
        #  lists xs / x_lefts after its columns and dimer terms are added; with all 4 roots at once the compression of
        #  the anthracene (14,14) dimer at 97 M ran out of memory (2026-12-18))
        n_roots_c = len(xs)
        def root_vecs_of(r):
            w = target_weights[r]
            xl = x_lefts[r] if x_lefts is not None else None
            if xl is None:
                return [(xs[r], False, w)]
            return [(xs[r], False, w / 2), (xl / np.linalg.norm(xl), True, w / 2)]
        # rho = X X^T per sector, the columns of X: sqrt(w) v[rows] and sqrt(dm_perturbation w) y[rows] of the dimer
        # terms y (only the ones with nonzero rows in the sector are kept).  If X has clearly fewer columns than rows,
        # the eigenpairs come from the thin SVD of X (exact; O(n m^2) instead of the O(n^3) eigh of the dense n x n rho,
        # which was ~25 % of the wall time of the naphthalene dimer, cc-pVDZ (10e,10o) fragments); otherwise rho is
        # accumulated and only its largest max_states_per_sector + 1 eigenpairs are computed
        change = {"missing": 0.0, "total": 0.0, "sin": 0.0, "counts": {}}
        sector_weight = {}
        def nonzero_cols(block):
            return block[:, np.flatnonzero(np.any(block != 0, axis=0))]
        cols = {sec: [np.zeros((rows.stop - rows.start, 0))] for sec, rows in emb.rows.items()}    # (empty sectors: 0 columns)
        n_cols = {sec: 0 for sec in emb.rows}
        rhos = {}
        n_recompress = [0]
        rank = {sec: 0 for sec in emb.rows}
        prof = {"terms": 0.0, "add": 0.0, "svd": 0.0, "blocks": 0}
        def recompress(sec):
            t0 = time.time()
            X = np.hstack(cols[sec])
            cols[sec] = None
            U, sv, _ = sp.linalg.svd(X, full_matrices=False, lapack_driver="gesdd")
            del X
            cut = max(COMPRESS_RECOMPRESS_REL * sv[0] ** 2, COMPRESS_TRUNC * dens_filter_thresh) if len(sv) else 0.0
            k = max(1, int(np.sum(sv ** 2 > cut))) if len(sv) and sv[0] > 0 else 1
            cols[sec] = [U[:, :k] * sv[:k]]
            n_cols[sec] = rank[sec] = k
            n_recompress[0] += 1
            prof["svd"] += time.time() - t0
        def add(sec, block):
            # only the nonzero columns: a dimer term's y[rows] is nonzero only on the other fragment's states of the
            # b_bra sectors that couple (~8-20 of its dim_b = 56-118 pentacene states); with all columns the X of the
            # pentacene dimer (4 roots x ~100 terms x ~1e5 rows x dim_b) was 20-40 GB and the runs ran out of memory
            # after their first Davidson (2026-11-27)
            nzc = np.flatnonzero(np.any(block != 0, axis=0))
            if not len(nzc):
                return
            if len(nzc) < block.shape[1]:
                block = block[:, nzc]
            n = emb.rows[sec].stop - emb.rows[sec].start
            if sec not in rhos and not COMPRESS_DENSE and n_cols[sec] + block.shape[1] <= COMPRESS_SVD_MAX_RATIO * n:
                cols[sec].append(block)
                n_cols[sec] += block.shape[1]
                if (n_cols[sec] * n * 8 > COMPRESS_RECOMPRESS_BYTES
                        or n_cols[sec] - rank[sec] > max(COMPRESS_MIN_NEW, rank[sec])):
                    recompress(sec)
                return
            if sec not in rhos:
                X = np.hstack(cols[sec])
                rhos[sec] = X @ X.T
                cols[sec] = None
            rhos[sec] += block @ block.T
        for r in range(n_roots_c):
          vecs = root_vecs_of(r)
          for v, _, w in vecs:
            for sec, rows in emb.rows.items():
                add(sec, np.sqrt(w) * v[rows])
          if dm_perturbation > 0:
            # the dimer-term contributions one at a time (all of them at once: one dim_a x dim_b array per term)
            # (only each term's nonzero block, see dimer_term_blocks; dimer_terms: one full dim_a x dim_b array per term)
            for v, tr, w in vecs:
                blocks = emb.dimer_term_blocks(v, transpose=tr) if hasattr(emb, "dimer_term_blocks") else \
                    ((sec, y[rows]) for y in emb.dimer_terms(v, transpose=tr) for sec, rows in emb.rows.items())
                t0 = time.time()
                for sec, block in blocks:
                    t1 = time.time()
                    prof["terms"] += t1 - t0
                    if block.size and np.any(block):
                        add(sec, np.sqrt(dm_perturbation * w) * block)
                        prof["blocks"] += 1
                    t0 = time.time()
                    prof["add"] += t0 - t1
          vecs = v = None
          xs[r] = None
          if x_lefts is not None:
              x_lefts[r] = None
        for (chg, mult), rows in emb.rows.items():
            sec = (chg, mult)
            n = rows.stop - rows.start
            if sec not in rhos and COMPRESS_DENSE:
                X = np.hstack(cols[sec])
                rhos[sec] = X @ X.T
            if sec not in rhos:
                X = np.hstack(cols[sec])
                cols[sec] = None
                if X.shape[1] == 0:    # (an empty sector: one zero column, as before the zero columns were dropped)
                    X = np.zeros((n, 1))
                U, sv, _ = sp.linalg.svd(X, full_matrices=False, lapack_driver="gesdd")
                eigvals, eigvecs = np.concatenate([sv ** 2, np.zeros(max(0, n - len(sv)))]), U
                # (the zero columns are dropped: U can have fewer columns than the states kept with a
                #  dens_filter_thresh <= 0; completed by orthonormal zero-weight vectors up to the largest
                #  max_states_per_sector + 1 as the eigh route, as the SVD with the zero columns did)
                k = min(n, max_states_per_sector + 1)
                if U.shape[1] < k:
                    R = np.random.default_rng(0).standard_normal((n, k - U.shape[1]))
                    for _ in range(2):
                        R -= U @ (U.T @ R)
                    eigvecs = np.hstack([U, np.linalg.qr(R)[0]])
                route = f"svd {n} x {X.shape[1]}" + (f", {n_recompress[0]} recompressions so far" if n_recompress[0] else "")
            elif COMPRESS_DENSE:
                eigvals, eigvecs = sp.linalg.eigh(rhos.pop(sec))
                route = f"eigh {n} (complete)"
            else:
                k = min(n, max_states_per_sector + 1)
                eigvals, eigvecs = sp.linalg.eigh(rhos.pop(sec), subset_by_index=[n - k, n - 1])
                eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]
                route = f"eigh {n} (largest {k})"
            order = np.argsort(eigvals, kind="stable")[::-1]
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order[order < eigvecs.shape[1]]]
            # states with a weight in the (perturbed) density matrix above dens_filter_thresh, at most max_states_per_sector
            n_keep = max(1, min(max_states_per_sector, int(np.sum(eigvals > dens_filter_thresh))))
            # the change of the state space of the sector: the weight of the new states outside the old span
            old = states[frag].get(chg, {}).get(mult, [])
            w_new = np.maximum(eigvals[:n_keep], 0.0)
            if len(old):
                Q = np.linalg.qr(np.stack([np.asarray(o) for o in old], axis=1))[0]
                proj = Q.T @ eigvecs[:, :n_keep]
                out_new = np.clip(1.0 - np.sum(proj ** 2, axis=0), 0.0, 1.0)
                out_old = np.clip(1.0 - np.sum(proj ** 2, axis=1), 0.0, 1.0) if n_keep >= len(old) else np.ones(1)
                change["missing"] += float(w_new @ out_new)
                change["sin"] = max(change["sin"], float(np.sqrt(max(out_new.max(), out_old.max()))))
            else:
                change["missing"] += float(w_new.sum())
                change["sin"] = 1.0
            change["total"] += float(w_new.sum())
            change["counts"][sec] = (len(old), n_keep)
            sector_weight[sec] = float(np.sum(np.maximum(eigvals, 0.0)))
            states[frag][chg][mult] = [eigvecs[:, i].copy() for i in range(n_keep)]
            if state_weights is not None:
                state_weights[frag].setdefault(chg, {})[mult] = eigvals[:n_keep]
            print(f"frag {frag}, chg {chg}, mult {mult}: {n_keep} states kept, dens eigvals "
                  f"{np.array2string(eigvals[:n_keep], precision=2)}, largest discarded "
                  f"{eigvals[n_keep] if n_keep < len(eigvals) else 0.:.2e} ({route})")
        total_weight = sum(sector_weight.values())
        drop = SECTOR_DROP_THRESH if sector_drop_thresh is None else sector_drop_thresh
        if allow_drop and drop > 0 and total_weight > 0:
            for (chg, mult), wsec in sector_weight.items():
                if wsec / total_weight < drop and len(sector_weight) > 1:
                    del states[frag][chg][mult]
                    if not states[frag][chg]:
                        del states[frag][chg]
                    if state_weights is not None:
                        state_weights[frag].get(chg, {}).pop(mult, None)
                    change["counts"][(chg, mult)] = (change["counts"][(chg, mult)][0], 0)
                    print(f"frag {frag}, chg {chg}, mult {mult}: sector dropped (weight {wsec / total_weight:.1e} of "
                          f"the reduced density matrix < sector_drop_thresh = {drop:.0e})")
        print(f"COMPRESSPROF fragment {frag}: dimer terms {prof['terms']:.1f} s, adding {prof['add'] - prof['svd']:.1f} s, "
              f"recompression SVDs {prof['svd']:.1f} s ({n_recompress[0]}), {prof['blocks']} blocks", flush=True)
        rel = change["missing"] / change["total"] if change["total"] > 0 else 0.0
        grown = {sec: c for sec, c in change["counts"].items() if c[0] != c[1]}
        print(f"state space change of fragment {frag}: weight outside the previous space {rel:.2e} (relative), "
              f"largest principal-angle sine {change['sin']:.2e}, states per sector changed {grown or 'none'}")
        return rel

    energies, reduced_energies = [], []
    if use_davidson:
        if xr_order != 0:
            raise NotImplementedError("the Davidson sweeps are implemented for XR[0]")
        if dm_vectors not in ("right", "left_right"):
            raise ValueError(f"unknown dm_vectors {dm_vectors!r}")
        all_roots = list(range(n_roots))
        dens_kept = [None, None]    # (states key, densities) per fragment, see REUSE_DENS
        space_changes = []          # per sweep step, see space_conv_thresh
        step_tols, force_full_tol = [], False    # Davidson tolerance per sweep step, see DAV_TOL_ADAPT
        for it in range(max_iter):
            for frag in range(2):
                print(f"\n###### Davidson sweep {it}, fragment {frag} ######")
                try:                                  # (XR_CACHE_AUDIT=1: one audit phase per sweep step)
                    from hummr_dens import cache_audit
                    cache_audit.set_phase(f"sweep {it} frag {frag}")
                except ImportError:
                    pass
                dens = emb = None    # (the previous densities and H^eff are released before building the new ones)
                # (and the previous step's guess and result vectors: each spans the full product space of the previous
                #  active fragment, ~7x the Davidson dimension, 3.3 GB per root for the anthracene (14,14) dimer at 59 M,
                #  so that with 4 target roots ~26 GB stayed alive through the next step and its Davidson (OOM, 2026-12-17))
                x0s = xs = x_lefts = None
                keys = [_states_key(states[f]) if REUSE_DENS else None for f in range(2)]
                for f in range(2):
                    if dens_kept[f] is not None and dens_kept[f][0] != keys[f]:
                        dens_kept[f] = None
                dens = []
                t_step = time.time()
                _stage_mem("step start", frag)
                for f in range(2):
                    if dens_kept[f] is None:
                        dens_kept[f] = (keys[f], build_dens(f, states[f]))
                        _stage_mem(f"after the densities of fragment {f}", frag)
                    else:
                        print(f"densities of fragment {f} reused (states unchanged)")
                    dens.append(dens_kept[f][1])
                if not REUSE_DENS:
                    dens_kept = [None, None]
                _stage_dens("after the densities", frag, dens, release_work)
                t_dens = time.time() - t_step
                E, root_vecs, n_states = solve(dens, roots=all_roots)
                t_solve = time.time() - t_step - t_dens
                _stage_mem("after the solve (before H^eff)", frag, trim=True)
                emb = embedded(frag, dens, last.H1)
                _stage_mem("after H^eff", frag, emb)
                if release_work is not None:
                    # (the other fragment's densities were only needed for H^eff; its hummr work data is rebuilt when
                    #  it is the active fragment again)
                    release_work(1 - frag)
                x0s = [emb.states_to_csf(drop_empty_sectors(states[frag]), d if frag == 0 else d.T) for d in root_vecs]
                t_emb = time.time() - t_step - t_dens - t_solve
                if STAGE_MEM:
                    t_diag = time.time(); emb.diagonal()
                    _stage_mem(f"after the H^eff diagonal ({time.time() - t_diag:.1f} s)", frag, emb, trim=True)
                t_d = time.time()
                tol = adaptive_davidson_tol(energies, step_tols, davidson_tol, conv_thresh, force_full_tol)
                step_tols.append(tol)
                thetas, xs = davidson(emb, x0s, np.atleast_1d(E), tol=tol, consume_guess=True)
                x0s = None
                if dm_vectors == "left_right":
                    x_lefts = davidson(emb, xs, thetas, transpose=True, tol=tol)[1]
                    x_lefts = [x_lefts[k] for k in target_states]
                else:
                    x_lefts = None
                energies.append(thetas[target_states] if len(target_states) > 1 else thetas[target_states[0]])
                t_d = time.time() - t_d
                t_c = time.time()
                xs_bytes = sum(x.nbytes for x in xs)
                # (the target vectors are handed over: davidson_compress releases each one after its root is done)
                xs = [xs[k] for k in target_states]
                space_changes.append(davidson_compress(frag, emb, xs, x_lefts, allow_drop=it >= 1))
                xs = x_lefts = None
                if hasattr(emb, "release"):
                    emb.release()
                t_c = time.time() - t_c
                try:
                    import heap
                    heap.trim(min_free=1 << 28)    # (the end of a sweep step: what the step freed back to the system)
                except ImportError:
                    pass
                print(f"TIMING [Davidson sweep {it}, fragment {frag}] total {time.time() - t_step:.1f} s: densities "
                      f"{t_dens:.1f}, solve {t_solve:.1f}, H^eff setup {t_emb:.1f}, Davidson {t_d:.1f}, compress {t_c:.1f}")
                memory_report(f"Davidson sweep {it}, fragment {frag}")
                if MEMDEBUG:
                    _memdebug(f"Davidson sweep {it}, fragment {frag}", emb,
                              {"xs": xs_bytes, "states": sum(np.asarray(v).nbytes for f in range(2)
                               for bm in states[f].values() for vs in bm.values() for v in vs)})
                print(f"History of embedded XR[0] energies (without nuc_rep):", energies)
            print("History of the state space changes (relative weight outside the previous space):",
                  np.array2string(np.array(space_changes), precision=2))
            if len(energies) > 2 and np.all(np.abs(energies[-1] - energies[-3]) < conv_thresh):
                if max(step_tols[-2:]) > davidson_tol:
                    print(f"energy converged with the adaptive Davidson tolerance {max(step_tols[-2:]):.1e}: "
                          f"one more sweep at davidson_tol = {davidson_tol:.1e}")
                    force_full_tol = True
                    continue
                if space_conv_thresh is None or max(space_changes[-2:]) < space_conv_thresh:
                    print("Converged!!!")
                    break
                print(f"energy converged, but the state spaces still change ({max(space_changes[-2:]):.2e} >= "
                      f"space_conv_thresh {space_conv_thresh:.1e})")
        else:
            print(f"WARNING: max_iter = {max_iter} reached before convergence")
        dens = emb = dens_kept = None
        if release_work is not None:
            for frag in range(2):
                release_work(frag)
        for frag in range(2):
            states[frag] = drop_empty_sectors(states[frag])
        return energies, reduced_energies, states

    if use_gradients:
        grad_norms = []
        for it in range(max_iter):
            for frag in range(2):
                print(f"\n###### state solver iteration {it}, gradients on fragment {frag} ######")
                enlarge_state_space(1 - frag)
                dens = [build_dens(f, states[f]) for f in range(2)]
                E, d, d_left, H1 = solve_left_right(dens)
                print(f"energy before adding the gradients: {E}")
                gradients = state_gradients(frag, states, dens, E, d, H1, ints, build_dens, monomer_charges, target_multiplicity,
                                            xr_order=xr_order, grad_level=grad_level, d_left=d_left)
                n_added, grad_norm = add_gradient_states(frag, gradients)
                grad_norms.append(grad_norm)
                dens[frag] = build_dens(frag, states[frag])
                E, target_vecs, n_states = solve(dens)
                energies.append(E)
                print(f"state space before compression: {n_states}")
                compress_state_space(target_vecs, n_states)
                print(f"state space after compression: {[count_states(drop_empty_sectors(states[f])) for f in range(2)]}")
                if eval_reduced:
                    dens = [build_dens(f, states[f]) for f in range(2)]
                    reduced_energies.append(solve(dens)[0])
                    print("History of XR energies in compressed state spaces:", reduced_energies)
                print(f"History of XR[{xr_order}] energies in enlarged state spaces (without nuc_rep):", energies)
                print("History of gradient norms:", np.array2string(np.array(grad_norms), precision=2))
            # converged, if a full cycle (both fragments) changes the energy by less than conv_thresh with small gradients
            if (len(energies) > 2 and np.all(np.abs(energies[-1] - energies[-3]) < conv_thresh)
                    and max(grad_norms[-2:]) < grad_conv_thresh and pool_exhausted()):
                print("Converged!!!")
                break
        else:
            print(f"WARNING: max_iter = {max_iter} reached before convergence")
        for frag in range(2):
            states[frag] = drop_empty_sectors(states[frag])
        return energies, reduced_energies, states

    for it in range(max_iter):
        print(f"\n###### state solver iteration {it} ######")
        n_added = sum(enlarge_state_space(frag) for frag in range(2))
        if n_added == 0 and it > 0:
            print("pool of additional states is exhausted" if pool_exhausted() else
                  "no room for additional states (no sector can grow after compression)")
            break
        dens = [build_dens(frag, states[frag]) for frag in range(2)]
        E, target_vecs, n_states = solve(dens)
        energies.append(E)
        if pool_order in ("cipsi", "residual"):
            cipsi_reorder(dens, E, target_vecs[0])
        print(f"state space before compression: {n_states}")
        compress_state_space(target_vecs, n_states)
        print(f"state space after compression: {[count_states(drop_empty_sectors(states[frag])) for frag in range(2)]}")
        if eval_reduced:
            dens = [build_dens(frag, states[frag]) for frag in range(2)]
            reduced_energies.append(solve(dens)[0])
            print("History of XR energies in compressed state spaces:", reduced_energies)
        print(f"History of XR[{xr_order}] energies in enlarged state spaces (without nuc_rep):", energies)
        if len(energies) > 1 and np.all(np.abs(energies[-1] - energies[-2]) < conv_thresh):
            if exhaust_pool and not pool_exhausted():
                print("energy change below threshold, but the pool is not exhausted yet")
            else:
                print("Converged!!!")
                break
    else:
        if not pool_exhausted():
            print(f"WARNING: max_iter = {max_iter} reached before the pool was passed through")

    for frag in range(2):
        states[frag] = drop_empty_sectors(states[frag])

    return energies, reduced_energies, states
