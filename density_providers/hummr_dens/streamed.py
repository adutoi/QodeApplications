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
Streamed evaluation of the contractions of the large density types (4 and more operators, e.g. ccaa) with the
integrals (the pre-contractions of hermitian-XRCC/precontract.py), without keeping these densities.

A contraction of a density of the Python convention (CG convention, embedded into the full MO space with the frozen
core, reversed partners for the raising / mult_bra > mult_ket channels) is resolved into contractions of the active
densities as hummr returns them (lowering and self-adjoint types, stretched elements):
    - reversed channels via the adjoint type (dens_util.reversed_densities_spin_adapt),
    - the frozen core via the active part plus the core terms (frozen_core.embed), contracted instead of placed,
      which require the lower active densities,
    - the active densities of the large types are built by hummr for one bra x ket sector pair at a time (all
      channels) and kept in an LRU cache up to memory_budget / 4 bytes (half of the budget for the density engines hummr keeps, see EXPLICIT_FRACTION); the small types (a, aa, ca, caa) are kept.
The active contractions of the large types are done by hummr directly (CIManager::contractGeneralDensitySector,
only the nonzero blocks per intermediate CSF block, no density is formed) if there is a single tensor and no index
repeats; otherwise (or with kernel=False) hummr builds the channels explicitly (stage 1). With a memory budget, the
contractions with outputs about as large as the density use the cached explicit densities as well (_prefer_cached).
"""

from __future__ import annotations

import os
import itertools
import weakref
from collections import OrderedDict

import numpy as np
import opt_einsum as oe
try:
    import state_window    # (hermitian-XRCC: the state chunks of XR_term)
except ImportError:
    state_window = None

# XR_KERNEL_STATS=1: every hummr kernel contraction (_kernel) keyed by (provider, type, sector pair, channel, labels,
# tensor contents), with the context set by the caller (KERNEL_CONTEXT[0], e.g. the bridge's (S_w, term)): the time
# of first computations and of recomputations of a key computed before, by where the first computation happened
# (diagnostics of the reuse across terms, orders and weak spins; kernel_stats_report)
KERNEL_STATS = {} if os.environ.get("XR_KERNEL_STATS", "") == "1" else None
KERNEL_CONTEXT = [None]
import atexit
if KERNEL_STATS is not None:
    atexit.register(lambda: kernel_stats_report("at exit"))
_kernel_totals = {}

def _kernel_stat(key, dt, memo=False):
    ctx = KERNEL_CONTEXT[0]
    first = KERNEL_STATS.get(key)
    if memo:
        kind = "memo hit"
    elif first is None:
        KERNEL_STATS[key] = ctx
        kind = "first"
    elif first == ctx:
        kind = "repeat, same term"
    elif ctx is not None and first is not None and first[0] == ctx[0]:
        kind = "repeat, other term same S_w"
    else:
        kind = "repeat, other S_w / stage"
    stage = None if ctx is None else ctx[2] if len(ctx) > 2 else None
    v = _kernel_totals.setdefault((stage, kind), [0, 0.0])
    v[0] += 1
    v[1] += dt

def kernel_stats_report(header=""):
    if KERNEL_STATS is not None:
        print(f"KERNEL STATS {header} (stage, kind): calls, s; distinct keys {len(KERNEL_STATS)}")
        for k, (n, t) in sorted(_kernel_totals.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            print(f"   {k}: {n} calls, {t:.1f} s")
    if header != "at exit" and (KERNEL_MEMO_STATS["hits"] or KERNEL_MEMO_STATS["stored"]):
        print(f"KERNEL MEMO {header}: {kernel_memo_summary()}", flush=True)


# The kernel memo: the results of hummr's kernel contractions (_kernel) of all providers, keyed by the provider, the
# density type, sector pair, channel, slot pattern and the contents of the tensor (a digest of its bytes), least
# recently used dropped above KERNEL_MEMO_BYTES (all providers together; set_kernel_memo_limit, XR_KERNEL_MEMO_GB).
# The bra and ket states of a provider are fixed, so a key determines the result.  The repeats it serves: the bridge
# evaluates its weak dimer terms once per weak spin S_w with new pre-contraction caches but the same weak densities
# and integrals (Cu2+ K1 2.50 A: 4414 of 5743 kernel calls, 1964 of 2563 s were repeats of a contraction of an
# earlier S_w).  The memo keeps read-only copies, the callers get arrays of their own.  Off by default (0); the
# workflows switch it on for the bridge's weak terms (workflow_general.run_xr, bridge_kernel_memo_gb / kernel_memo_gb),
# XR_KERNEL_MEMO_GB sets it for any run.
KERNEL_MEMO_BYTES = float(os.environ.get("XR_KERNEL_MEMO_GB", "0")) * 1e9
_kernel_memo = OrderedDict()     # (id(provider), key) -> result
_kernel_memo_bytes = [0]
KERNEL_MEMO_STATS = {"hits": 0, "stored": 0, "dropped": 0, "too large": 0, "saved s": 0.0,
                     "spilled": 0, "spill write s": 0.0, "spill hits": 0, "spill read s": 0.0}
# The memo spill: entries the memo drops are written to the density spill directory (SPILL_DIR, within SPILL_LIMIT
# together with the density spill) and read back on their next request instead of being recomputed by hummr.  The
# bridge requests the kernels of every weak spin S_w in the same order, a cycle longer than the memo, so the LRU memo
# alone serves almost none of them (4_b borylene b-cut K1 triplet, S_w 0: 663 kernels of 65 s on average, 42.9 GB of
# results, 508 dropped from the 10 GB memo).  Only the process that imported the module writes (forked workers
# would leave their files); the files go with their provider, with clear_kernel_memo and at exit.
_kernel_memo_spilled = {}        # (id(provider), key) -> (file, bytes, dt)
_MEMO_PID = os.getpid()
atexit.register(lambda: (KERNEL_MEMO_STATS["hits"] or KERNEL_MEMO_STATS["stored"]) and
                print(f"KERNEL MEMO at exit: {kernel_memo_summary()}"))
atexit.register(lambda: os.getpid() == _MEMO_PID and _remove_memo_spill(list(_kernel_memo_spilled)))

# The density spill: explicit densities (_native) dropped from the LRU cache of a provider are written to disk
# (SPILL_DIR, one file per sector pair with all its channels, at most SPILL_LIMIT in all) and read back instead of
# being rebuilt by hummr.  The repeats it serves: the bridge's weak terms (once per weak spin S_w and per term class)
# need the same densities again after the cache has dropped them (7_triplet b-cut K1, weak states up to 96 per
# sector: 844 builds of 3.3 s on average).  The files are removed with their provider (and at exit).  Off with
# SPILL_DIR None; the workflows set it (xr_workflow.run_xr density_spill_dir), XR_DENSITY_SPILL_DIR for any run.
# The size limit (the density spill and the kernel memo spill together): SPILL_LIMIT, a number of GB (default
# SPILL_DEFAULT_GB) or "auto"; resolved when the spill is first written (_spill_limit): a number at most
# SPILL_FREE_FRACTION of the free space of the directory then (with a warning if the number was larger), "auto" that
# fraction itself.  Every write also keeps SPILL_RESERVE_FRACTION of that free space free (other processes may fill
# the disk meanwhile); a file that does not fit is not written (rebuilt / recomputed instead).  Files of processes that
# no longer exist (an OOM kill or a signal skips the cleanup at exit) are removed when the spill is first used.
# XR_DENSITY_SPILL_GB sets the limit for any run (a number or "auto").
SPILL_DIR = os.environ.get("XR_DENSITY_SPILL_DIR") or None
SPILL_DEFAULT_GB = 100.0
SPILL_FREE_FRACTION = 0.9
SPILL_RESERVE_FRACTION = 0.05
SPILL_LIMIT = os.environ.get("XR_DENSITY_SPILL_GB") or SPILL_DEFAULT_GB
_spill_bytes = [0]
_spill_resolved = {}     # directory -> (limit bytes, reserve bytes)
NATIVE_STATS = {"builds": 0, "build s": 0.0, "rebuilds": 0, "rebuild s": 0.0, "spilled": 0, "spill write s": 0.0,
                "reads": 0, "read s": 0.0, "spill full": 0}

def set_density_spill(directory, max_gb=None):
    """the directory of the density spill (None: off), optionally its limit: GB or "auto" (see SPILL_LIMIT)"""
    global SPILL_DIR, SPILL_LIMIT
    SPILL_DIR = None if directory is None else os.path.abspath(directory)
    if max_gb is not None:
        SPILL_LIMIT = _parse_spill_limit(max_gb)
        _spill_resolved.clear()

def _parse_spill_limit(value):
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    gb = float(value)
    if gb < 0:
        raise ValueError(f"density spill limit: a number of GB >= 0 or 'auto', not {value!r}")
    return gb

def _remove_stale_spill(directory):
    """removes the spill files (dens_<pid>_*, memo_<pid>_*) of processes that no longer exist"""
    import re
    removed, n_bytes = 0, 0
    try:
        names = os.listdir(directory)
    except OSError:
        return
    for name in names:
        m = re.match(r"(?:dens|memo)_(\d+)_.*\.(?:pkl|npy)$", name)
        if m is None or int(m.group(1)) == os.getpid():
            continue
        try:
            os.kill(int(m.group(1)), 0)
            continue                                   # (alive, or not ours to signal: kept)
        except ProcessLookupError:
            pass
        except OSError:
            continue
        path = os.path.join(directory, name)
        try:
            n_bytes += os.path.getsize(path)
            os.remove(path)
            removed += 1
        except OSError:
            pass
    if removed:
        print(f"density spill: removed {removed} files ({n_bytes / 1e9:.1f} GB) of finished processes from {directory}",
              flush=True)

def _spill_limit():
    """(limit, reserve) in bytes of the spill in SPILL_DIR, resolved on first use (see SPILL_LIMIT)"""
    import shutil
    if SPILL_DIR in _spill_resolved:
        return _spill_resolved[SPILL_DIR]
    os.makedirs(SPILL_DIR, exist_ok=True)
    _remove_stale_spill(SPILL_DIR)
    free = shutil.disk_usage(SPILL_DIR).free + _spill_bytes[0]
    usable = SPILL_FREE_FRACTION * free
    setting = _parse_spill_limit(SPILL_LIMIT)
    if setting == "auto":
        limit, how = usable, f"auto: {SPILL_FREE_FRACTION:.0%} of the free space"
    else:
        limit, how = min(setting * 1e9, usable), f"{setting:g} GB set"
        if setting * 1e9 > usable:
            print(f"WARNING: density spill limit {setting:g} GB above {SPILL_FREE_FRACTION:.0%} of the free space of "
                  f"{SPILL_DIR} ({free / 1e9:.1f} GB free): limited to {usable / 1e9:.1f} GB", flush=True)
    _spill_resolved[SPILL_DIR] = (limit, SPILL_RESERVE_FRACTION * free)
    print(f"density spill {SPILL_DIR}: limit {limit / 1e9:.1f} GB ({how}; {free / 1e9:.1f} GB free)", flush=True)
    return _spill_resolved[SPILL_DIR]

def _spill_fits(n_bytes):
    """a new spill file of n_bytes stays within the limit and leaves the reserve free"""
    import shutil
    limit, reserve = _spill_limit()
    if _spill_bytes[0] + n_bytes > limit:
        return False
    try:
        return shutil.disk_usage(SPILL_DIR).free - n_bytes >= reserve
    except OSError:
        return False

def native_summary():
    s = NATIVE_STATS
    return (f"{s['builds']} explicit density builds ({s['build s']:.1f} s; {s['rebuilds']} of them rebuilds, "
            f"{s['rebuild s']:.1f} s), {s['reads']} read from the spill ({s['read s']:.1f} s; {s['spilled']} written, "
            f"{s['spill write s']:.1f} s, {_spill_bytes[0] / 1e9:.1f} GB on disk, {s['spill full']} not written: full)")

atexit.register(lambda: NATIVE_STATS["builds"] and print(f"EXPLICIT DENSITIES at exit: {native_summary()}"))

def _remove_spill(files, sizes):
    for f in files:
        try:
            os.remove(f)
            _spill_bytes[0] -= sizes.get(f, 0)
        except OSError:
            pass

def set_kernel_memo_limit(n_bytes):
    """the byte limit of the kernel memo (0 or None: off, the memo and its spill are emptied)"""
    global KERNEL_MEMO_BYTES
    KERNEL_MEMO_BYTES = 0.0 if n_bytes is None else float(n_bytes)
    if KERNEL_MEMO_BYTES > 0:
        _kernel_memo_evict(KERNEL_MEMO_BYTES)
    else:
        clear_kernel_memo()

def clear_kernel_memo():
    _kernel_memo_evict(0, spill=False)
    _remove_memo_spill(list(_kernel_memo_spilled))

def _remove_memo_spill(keys):
    for k in keys:
        fname, n_bytes, _ = _kernel_memo_spilled.pop(k)
        try:
            os.remove(fname)
        except OSError:
            pass
        _spill_bytes[0] -= n_bytes

def _spill_memo_entry(k, result, dt):
    """writes one dropped memo entry to the spill (True if it is there)"""
    if k in _kernel_memo_spilled:
        return True
    if SPILL_DIR is None or os.getpid() != _MEMO_PID or not _spill_fits(result.nbytes):
        return False
    import time
    t0 = time.perf_counter()
    fname = os.path.join(SPILL_DIR, f"memo_{os.getpid()}_{len(_kernel_memo_spilled)}_{KERNEL_MEMO_STATS['spilled']}.npy")
    try:
        os.makedirs(SPILL_DIR, exist_ok=True)
        np.save(fname, result, allow_pickle=False)
    except OSError as err:
        print(f"WARNING: kernel memo spill to {SPILL_DIR} failed ({err})", flush=True)
        try:
            os.remove(fname)
        except OSError:
            pass
        return False
    _kernel_memo_spilled[k] = (fname, result.nbytes, dt)
    _spill_bytes[0] += result.nbytes
    KERNEL_MEMO_STATS["spilled"] += 1
    KERNEL_MEMO_STATS["spill write s"] += time.perf_counter() - t0
    return True

def _kernel_memo_get(k):
    """(result, dt) of a memo key from memory or from the spill (then back in memory), None if neither"""
    hit = _kernel_memo.get(k)
    if hit is not None:
        _kernel_memo.move_to_end(k)
        return hit
    if k not in _kernel_memo_spilled:
        return None
    import time
    t0 = time.perf_counter()
    fname, _, dt = _kernel_memo_spilled[k]
    try:
        result = np.load(fname, allow_pickle=False)
    except (OSError, ValueError):
        _remove_memo_spill([k])
        return None
    result.flags.writeable = False
    KERNEL_MEMO_STATS["spill hits"] += 1
    KERNEL_MEMO_STATS["spill read s"] += time.perf_counter() - t0
    _kernel_memo[k] = (result, dt)
    _kernel_memo_bytes[0] += result.nbytes
    _kernel_memo_evict(KERNEL_MEMO_BYTES)
    return result, dt

def _kernel_memo_evict(limit, provider_id=None, spill=True):
    if provider_id is not None:
        for k in [k for k in _kernel_memo if k[0] == provider_id]:
            _kernel_memo_bytes[0] -= _kernel_memo.pop(k)[0].nbytes
        _remove_memo_spill([k for k in _kernel_memo_spilled if k[0] == provider_id])
        return
    while _kernel_memo and _kernel_memo_bytes[0] > limit:
        k, (dropped, dt) = _kernel_memo.popitem(last=False)
        _kernel_memo_bytes[0] -= dropped.nbytes
        if not (spill and _spill_memo_entry(k, dropped, dt)):
            KERNEL_MEMO_STATS["dropped"] += 1

def kernel_memo_summary():
    s = KERNEL_MEMO_STATS
    return (f"{s['hits']} hits (saved about {s['saved s']:.1f} s), {s['stored']} stored, {s['dropped']} dropped, "
            f"{s['too large']} too large; {len(_kernel_memo)} kept, {_kernel_memo_bytes[0] / 1e9:.2f} GB "
            f"(limit {KERNEL_MEMO_BYTES / 1e9:.2f} GB)"
            + (f"; spill: {s['spilled']} written ({s['spill write s']:.1f} s), {s['spill hits']} read back "
               f"({s['spill read s']:.1f} s), {len(_kernel_memo_spilled)} on disk" if s["spilled"] else ""))

from hummr_dens import fast_np
from hummr_dens import sigma_route
from hummr_dens import cache_audit

from dens_util import adjoint_name
from spin_tensors import reversal, cg2

STREAMED_MIN_OPS = 4    # types with at least this many operators are streamed, the others kept explicitly
# The provider's budget P (memory_budget of the constructor) gives the share M = P/2 (self.memory_budget): M for
# hummr's engine of the fragment (densities and shared op lists half each, engine_limit; one shared hummr instance for a
# homodimer), and in units of M EXPLICIT_FRACTION for the LRU cache of explicit densities (_native),
# CACHED_DENSITY_FRACTION for the transformed densities and as the size of the transient chunks (at most
# TRANSIENT_CAP_BYTES), the reuse cache, the batch memo, the chunk memo and the sigma route (provider_fraction).
# get_xr_result_spin_adapt.budget_shares chooses P so that all of them (and the pre-contraction caches) add up to the
# budget B of the build (before 2026-11-20: P = B/2, with the op lists, the sigma route and the chunk memo on top)
EXPLICIT_FRACTION = 0.5
# hummr's density cache limit of the fragment engine: ENGINE_DENSITY_FRACTION of the engine share M; hummr's shared op
# lists (SharedOps) follow that limit, so densities and op lists together stay within M (before: the limit was M, and
# the op lists came on top)
ENGINE_DENSITY_FRACTION = 0.5
def engine_limit(M):
    """the density cache limit (bytes) of a hummr engine with the share M (densities + shared op lists)"""
    return int(ENGINE_DENSITY_FRACTION * M)
# the byte limit of the engine of one hummr contraction call (its ket chunks, CIManager::ketSideLimit), a transient:
# None follows the engine's density cache limit (before 2026-12-07 always; with budgets of ~20 GB about 1 GB, which
# split the 4-operator contractions of the Fe(tpy)(CN)3 triplet into chunks of 1-10 kets, 3.5-4x slower); set by
# get_xr_result_spin_adapt.budget_tiers from the budget (HUMMR_KET_SIDE_LIMIT overrides it in hummr)
KET_SIDE_BYTES = None

def _apply_ket_side(engine):
    if engine is not None and hasattr(engine, "set_ket_side_limit"):
        engine.set_ket_side_limit(0 if KET_SIDE_BYTES is None else int(KET_SIDE_BYTES))

def set_ket_side_limit(n_bytes):
    """the per-call limit of hummr's contractions for all providers (None: their density cache limit)"""
    global KET_SIDE_BYTES
    KET_SIDE_BYTES = None if not n_bytes else float(n_bytes)
    for p in list(INSTANCES):
        _apply_ket_side(getattr(getattr(p, "fragment", None), "_engine", None))
# _chunked: the results kept for the other channels (_chunk_memo), CHUNK_MEMO_FRACTION of the provider cache (before:
# up to the whole provider cache)
CHUNK_MEMO_FRACTION = 0.25
# the transient chunks (explicit densities built for chunks of bra states, transformed densities, the kernel's rest
# densities, the hummr-side limits of these calls) are at most min(CACHED_DENSITY_FRACTION x provider cache,
# TRANSIENT_CAP_BYTES): beyond a few hundred MB larger chunks bring no speed, only a higher peak, so with large
# budgets only the caches grow
TRANSIENT_CAP_BYTES = float(os.environ.get("XR_TRANSIENT_CAP_BYTES") or 2e9)
CACHED_DENSITY_FRACTION = 0.25    # largest explicit density channel (of the cache) built at once, see _prefer_cached, _chunked
CHUNK_MEMO_SIZE = 4               # requests whose results for the other channels _chunked keeps
CHUNK_CHANNELS_GUESS = 4          # channels per sector pair assumed by _chunked before the first chunk
# contract_transformed: the operand contracted by hummr as well (_fused), if its free part has at most FUSED_MAX_G
# entries (e.g. one-electron integrals on two slots: Be2 cc-pVTZ 0.3 s instead of 0.9 s per call); a larger free part
# makes the intermediates per block-0 index larger than the density rows (V with free indices: up to 10 times slower)
FUSED = True
FUSED_MAX_G = 8
# _two_stage: transformed densities whose channels of a sector pair exceed CACHED_DENSITY_FRACTION of the cache are
# built for chunks of the bra states and contracted right away (_transformed_chunked), instead of all at once and kept
# (Be2 cc-pVTZ bridge, ccaa with two slots in the pair basis, 40 x 40 states: 1 GB per channel); with it, the
# pre-contractions with slots in the pair basis always use the transformed densities (transform_fits)
TRANSFORM_CHUNKS = True
TRANSFORM_CHUNK_BYTES = None    # (tests: the bytes per chunk instead of CACHED_DENSITY_FRACTION of the cache)
# _kernel: hummr's normal-ordering corrections build the rest densities (two operators less) explicitly over all root
# pairs of the call, about KERNEL_REST_PATHS coupling paths of them at once (Be2 cc-pVTZ bridge, cccaaa between 24 x 24
# cation states: 3.3 GB per ccaa rest path, 13 GB above the budget per call); the kets are chunked so that they stay
# within the cache (KERNEL_CHUNK_BYTES for tests; smaller chunks repeat the bra side: 6-31G with single kets 2x slower)
KERNEL_REST_PATHS = 5
KERNEL_CHUNK_BYTES = None
# _kernel_batched: the contractions of the types with at least BATCH_MIN_OPS operators with up to BATCH_MAX_TENSORS
# tensors (per density type and slot pattern) in one kernel pass, XR_KERNEL_BATCH=0 switches it off
KERNEL_BATCH = os.environ.get("XR_KERNEL_BATCH", "1") == "1"
# _prefer_cached: explicit densities for the contractions with small outputs as well if all channels of the sector
# pair fit into CACHED_DENSITY_FRACTION of the cache, XR_EXPLICIT_REUSE=0 switches it off
EXPLICIT_REUSE = os.environ.get("XR_EXPLICIT_REUSE", "1") == "1"
REUSE_FRACTION = 1 / 16
BATCH_MIN_OPS = 5
BATCH_MAX_TENSORS = int(os.environ.get("XR_BATCH_MAX_TENSORS", 8))
BATCH_MEMO_FRACTION = 1 / 16
BATCH_MAX_UNUSED = 2
BATCH_DEBUG = os.environ.get("XR_BATCH_DEBUG", "") == "1"
def provider_fraction():
    """the caches and transients of one provider in units of its share M = memory_budget / 2 (without hummr's engine of
    the fragment, which can be shared by the providers of identical fragments): explicit densities, transformed
    densities, one transient chunk, the reuse cache, the batch memo, the chunk memo and the sigma route"""
    return (EXPLICIT_FRACTION + 2 * CACHED_DENSITY_FRACTION + REUSE_FRACTION + BATCH_MEMO_FRACTION + CHUNK_MEMO_FRACTION
            + sigma_route.SIGMA_FRACTION)
INSTANCES = weakref.WeakSet()    # the live providers (memory diagnostics, cache_bytes)
ROUTE_CALLS = {}                  # the routes of the active contractions of all providers, printed at exit
def _count(provider, key, n=1):
    provider.calls[key] = provider.calls.get(key, 0) + n
    ROUTE_CALLS[key] = ROUTE_CALLS.get(key, 0) + n
import atexit
atexit.register(lambda: ROUTE_CALLS and print("streamed density routes:", dict(sorted(ROUTE_CALLS.items()))))
atexit.register(sigma_route.print_stats)
KERNEL_BENCH = os.environ.get("XR_KERNEL_BENCH", "") == "1"


class StreamedDensityType:
    """stands in for the densities of one large type in the density dictionary of a fragment (see precontract.py)"""
    def __init__(self, provider, name):
        self.provider, self.name = provider, name


def _letters():
    return iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

def _matrix_chain(operands, out_labels):
    """
    the contraction of one tensor with matrices that each replace one of its labels by a new one (e.g. the
    transformation of a density into the pair basis, hermitian-XRCC/pair_basis.py), matrix by matrix from the last
    axis of the tensor on, so that the largest step needs no copy of the tensor; None for other patterns
    """
    (tensor, labels), matrices = operands[0], operands[1:]
    labels = list(labels)
    if len(matrices) < 2 or len(set(labels)) != len(labels) or any(m.ndim != 2 for m, _ in matrices):
        return None
    replaced = {}
    for m, (a, b) in matrices:
        if a not in labels or a in out_labels or b in labels or b in replaced.values() or a in replaced:
            return None
        replaced[a] = b
    if sorted(map(str, [replaced.get(l, l) for l in labels])) != sorted(map(str, out_labels)):
        return None
    for axis in reversed(range(len(labels))):
        for m, (a, b) in matrices:
            if a == labels[axis]:
                tensor = np.moveaxis(np.tensordot(tensor, m, axes=([axis], [0])), -1, axis)
                labels[axis] = b
    return fast_np.transpose_copy(tensor, [labels.index(l) for l in out_labels])

class _SlotMatrix(np.ndarray):
    """marks the matrices of contract_transformed (kept by the slicing of _add_term)"""

def _marked_slots(orb_labels, operands):
    """({slot label: matrix}, {slot label: new label}, other operands) of the marked 2D matrices on density slots
    (contract_transformed), None without any"""
    matrices, new_labels, others = {}, {}, []
    for array, labels in operands:
        if isinstance(array, _SlotMatrix) and array.ndim == 2 and labels[0] in orb_labels and labels[0] not in matrices:
            matrices[labels[0]] = np.ascontiguousarray(np.asarray(array))
            new_labels[labels[0]] = labels[1]
        else:
            others.append((np.asarray(array), labels))
    return (matrices, new_labels, others) if matrices else None

def _slot_matrices(orb_labels, operands, out):
    """
    ([matrix of slot j], [new label of slot j]) if every density slot (orb_labels, all contracted) is contracted
    with exactly one matrix of its own, which replaces it by a new label of the output (the transformation into the
    pair basis), otherwise None
    """
    if any(isinstance(l, int) for l in orb_labels) or len(operands) != len(orb_labels):
        return None
    by_label = {}
    for array, labels in operands:
        if np.ndim(array) != 2 or len(labels) != 2 or labels[0] not in orb_labels or labels[1] not in out:
            return None
        by_label[labels[0]] = (np.ascontiguousarray(array), labels[1])
    if len(by_label) != len(orb_labels):
        return None
    return [by_label[l][0] for l in orb_labels], [by_label[l][1] for l in orb_labels]

def contract_labelled(operands, out_labels):
    """einsum over [(array, labels)] with arbitrary hashable labels, output in the order of out_labels"""
    if len(operands) > 2:
        result = _matrix_chain(operands, out_labels)
        if result is not None:
            return result
    mapping, letters = {}, _letters()
    def letter(label):
        if label not in mapping:
            mapping[label] = next(letters)
        return mapping[label]
    subscripts = ",".join("".join(letter(l) for l in labels) for _, labels in operands)
    subscripts += "->" + "".join(letter(l) for l in out_labels)
    return oe.contract(subscripts, *[array for array, _ in operands], optimize="greedy",
                       backend="hummr_dens.fast_np" if fast_np.ENABLED else "numpy")


class StreamedDensities:
    """
    Provider of the contractions of the large density types of one fragment for one set of bra and ket states.
    fragment:      the HummrXRFragment (hummr engine, frozen core)
    bra/ket:       states[chg][mult] = list of CI vectors
    active_small:  {swapped: active densities of the small types} (CG convention, active space, as hummr returns
                   them), for the bra/ket states (swapped False) and the ket/bra states (swapped True)
    overlaps:      {swapped: {(chg, mult): <bra|ket>}} for the core terms (None: identity, same bra and ket states)
    """
    def __init__(self, fragment, bra, ket, xr_level, active_small, overlaps=None, memory_budget=None, kernel=True):
        from hummr_python import HummrForXRMain
        from hummr_dens.pybind_interface import to_cg_convention, cg_factor
        self._to_cg, self._cg_factor = to_cg_convention, cg_factor
        self.kernel = kernel
        self.calls = {"kernel": 0, "explicit": 0}    # active contractions of the large types
        self.fragment, self.bra, self.ket = fragment, bra, ket
        # (the XR orbital space: all MOs with the frozen core embedded, or the active orbitals with fold_core)
        self.n_core, self.n_act = fragment.xr_n_core, fragment.n_act
        self.n_mo = fragment.xr_n_mo
        self.active_small, self.overlaps = active_small, overlaps
        # the budget is shared by the explicit densities cached here and the density engines hummr keeps between
        # the calls (ket sides, block operators, normal-ordering rest densities; without a budget hummr's default)
        self.memory_budget = None if memory_budget is None else memory_budget / 2
        if memory_budget is not None:
            fragment._engine.set_density_cache_limit(engine_limit(self.memory_budget))
        _apply_ket_side(fragment._engine)
        self._cache, self._cache_bytes = OrderedDict(), 0
        self._built = set()                           # keys of _native built so far (rebuild statistics)
        self._spilled, self._spill_sizes = {}, {}     # key -> file of the density spill (see SPILL_DIR)
        self._spill_finalizer, self._spill_ok, self._owner_pid = None, True, os.getpid()
        self._memo_finalizer = None    # (drops this provider's entries of the kernel memo, see _kernel)
        self._bench_seen = {}
        self._batch_memo, self._batch_recipes, self._batch_bytes = OrderedDict(), {}, 0    # see _kernel_batched
        self._reuse_cache, self._reuse_bytes, self._reuse_pending = OrderedDict(), 0, False    # see _native
        INSTANCES.add(self)
        self._chunk_memo, self._n_channels = OrderedDict(), {}    # see _chunked
        self._eye = None                                          # identity of the active space (_two_stage)
        # the V contractions of the 5-/6-index types on their rank-0 pairs (sigma_route.py; selected and complete
        # spaces, the latter on the fragment's own engine)
        self._sigma_route = sigma_route.SigmaRoute(self) if sigma_route.SIGMA_ROUTE and kernel else None
        self._transform_memo, self._transform_bytes = OrderedDict(), 0    # see _transformed
        self.native = set()    # names of the types hummr computes (lowering and self-adjoint) up to xr_level
        for level in range(xr_level + 1):
            for name, n_c, n_a, restr in HummrForXRMain.xr_density_strings(level):
                self.native.add(name)

    def streamed_types(self):
        """the large types and their adjoints"""
        large = {name for name in self.native if len(name) >= STREAMED_MIN_OPS}
        return large | {adjoint_name(name) for name in large}

    # ------------------------------------------------------------------------------------------------------------
    # public: one contraction of a density of the Python convention
    # ------------------------------------------------------------------------------------------------------------

    def contract(self, name, chg_pair, channel, rho_labels, operands, slot_orbitals=None):
        """
        sum over the contracted labels of rho[name][chg_pair][channel](0, 1, *rho_labels) times the operands
        [(array, labels)], with rho_labels in the canonical slot order of the density (views already applied).
        Output axes: the integer labels in increasing order (0 and 1 the bra and ket states).
        slot_orbitals: {free label: active orbitals} the caller needs on these free slots only; hummr's kernel then
        skips the other orbitals (their entries are zero), the other routes compute them anyway (only a speedup)
        """
        window = state_window.provider_for(self) if state_window is not None else None
        if window is not None:
            return window.contract(name, chg_pair, channel, rho_labels, operands, slot_orbitals)
        labels = [0, 1] + list(rho_labels) + [l for _, ls in operands for l in ls]
        out = sorted({l for l in labels if isinstance(l, int)})
        return self._full(name, tuple(chg_pair), tuple(channel), (0, 1), list(rho_labels), operands, out, False,
                          slot_orbitals or None)

    def windowed(self, sector, start, stop):
        """
        this provider for the bra states start:stop of the bra sector (chg, mult) and all other states unchanged (a
        state chunk, see hermitian-XRCC/state_window.py): the bra vectors, the small active densities (their bra axis,
        or for the swapped ones the ket axis, the bra states as kets) and the overlaps restricted to them; the caches
        are its own (empty), the engines and the extended spaces of the sigma route are shared
        """
        chg, mult = sector
        rows = slice(int(start), int(stop))
        clone = object.__new__(StreamedDensities)
        clone.__dict__.update(self.__dict__)
        clone.bra = {c: dict(by_mult) for c, by_mult in self.bra.items()}
        clone.bra[chg][mult] = list(self.bra[chg][mult])[rows]
        def sliced(by_name, axis):
            out = {}
            for name, by_chg in by_name.items():
                out[name] = {}
                for chg_pair, by_channel in by_chg.items():
                    if chg_pair[axis] != chg:
                        out[name][chg_pair] = by_channel
                        continue
                    out[name][chg_pair] = {channel: ((np.asarray(rho)[rows] if axis == 0 else np.asarray(rho)[:, rows])
                                                     if channel[axis] == mult else rho)
                                           for channel, rho in by_channel.items()}
            return out
        clone.active_small = {False: sliced(self.active_small[False], 0), True: sliced(self.active_small[True], 1)}
        if self.overlaps is None:
            # (the same bra and ket states: the identity, its rows / columns of the window)
            eye = {(c, m): np.eye(len(vecs)) for c, by_mult in self.ket.items() for m, vecs in by_mult.items()}
            clone.overlaps = {False: {k: (S[rows] if k == (chg, mult) else S) for k, S in eye.items()},
                              True: {k: (S[:, rows] if k == (chg, mult) else S) for k, S in eye.items()}}
        else:
            clone.overlaps = {False: {k: (np.asarray(S)[rows] if k == (chg, mult) else S) for k, S in self.overlaps[False].items()},
                              True: {k: (np.asarray(S)[:, rows] if k == (chg, mult) else S) for k, S in self.overlaps[True].items()}}
        clone.calls = {"kernel": 0, "explicit": 0}
        # (the caches of the clones come on top of the parent's, which stay: each clone gets 1 / (1 + MAX_CLONES) of the
        # parent's share, so the provider with its clones stays within twice its budget; with the full share each, the
        # Be2 cc-pVTZ 3.5 A K = 1 bridge (B = 20 GB) grew from 57 GB to an out-of-memory kill at 90 GB)
        if self.memory_budget is not None:
            clone.memory_budget = self.memory_budget / (1 + getattr(state_window, "MAX_CLONES", 2))
        clone._cache, clone._cache_bytes = OrderedDict(), 0
        # (windows are short-lived: no spill of their own)
        clone._built, clone._spilled, clone._spill_sizes = set(), {}, {}
        clone._spill_finalizer, clone._spill_ok = None, False
        clone._memo_finalizer = None
        clone._batch_memo, clone._batch_recipes, clone._batch_bytes = OrderedDict(), {}, 0
        clone._reuse_cache, clone._reuse_bytes, clone._reuse_pending = OrderedDict(), 0, False
        clone._chunk_memo = OrderedDict()
        clone._transform_memo, clone._transform_bytes = OrderedDict(), 0
        clone._sigma_route = sigma_route.SigmaRoute(clone) if self._sigma_route is not None else None
        INSTANCES.add(clone)
        return clone

    def contract_transformed(self, name, chg_pair, channel, rho_labels, matrices, operands):
        """
        contract with the slots of rho_labels in matrices ({label: (F (n_mo x K), new label)}) contracted with F as
        well, the K columns under the new label (the label itself for a free slot); the large types are evaluated by
        hummr's transformation (all slots, the others with the identity, _two_stage) and then contracted with the
        operands (see transform_fits for the size)
        """
        window = state_window.provider_for(self) if state_window is not None else None
        if window is not None:
            return window.contract_transformed(name, chg_pair, channel, rho_labels, matrices, operands)
        rho = [("pair", l) if l in matrices else l for l in rho_labels]
        ops = [(np.asarray(F).view(_SlotMatrix), [("pair", l), new]) for l, (F, new) in matrices.items()] + list(operands)
        labels = [0, 1] + list(rho_labels) + [l for _, ls in ops for l in ls]
        out = sorted({l for l in labels if isinstance(l, int)})
        return self._full(name, tuple(chg_pair), tuple(channel), (0, 1), rho, ops, out, False)

    def transform_fits(self, name, chg_pair, channel, dims, alternative_bytes=0):
        """the transformed density (dims per slot, e.g. K or n_act) of all channels of the sector pair fits into
        CACHED_DENSITY_FRACTION of the cache (contract_transformed), or is not larger than alternative_bytes (the
        size of the result the caller would build instead)"""
        window = state_window.provider_for(self) if state_window is not None else None
        if window is not None:
            return window.transform_fits(name, chg_pair, channel, dims, alternative_bytes)
        if self.memory_budget is None or len(name) < STREAMED_MIN_OPS:
            return self.memory_budget is not None
        bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
        try:
            bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, False)
        except KeyError:
            return False
        if TRANSFORM_CHUNKS:
            return True
        n_channels = self._n_channels.get((name, channel[3], bra_sector, ket_sector, False), CHUNK_CHANNELS_GUESS)
        n_bytes = 8 * len(bra_vecs) * len(ket_vecs) * int(np.prod(dims)) * n_channels
        return n_bytes <= max(self._transient_bytes(), alternative_bytes)

    def sector_sizes(self, chg_pair, channel):
        """the numbers of bra and ket states of the channel (0, 0 without states)"""
        window = state_window.provider_for(self) if state_window is not None else None
        if window is not None:
            return window.sector_sizes(chg_pair, channel)
        try:
            bra_vecs, ket_vecs = self._sector_states((chg_pair[0], channel[0]), (chg_pair[1], channel[1]), False)
        except KeyError:
            return 0, 0
        return len(bra_vecs), len(ket_vecs)

    # ------------------------------------------------------------------------------------------------------------
    # reversed channels
    # ------------------------------------------------------------------------------------------------------------

    def _is_native_channel(self, name, chg_pair, channel):
        if name not in self.native:
            return False
        # self-adjoint types are computed for mult_bra <= mult_ket (equal charges), see CIManager
        return not (adjoint_name(name) == name and chg_pair[0] == chg_pair[1] and channel[0] > channel[1])

    def _full(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals=None):
        if self._is_native_channel(name, chg_pair, channel):
            return self._embedded(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals)
        # X = name from its adjoint Y: rho^X_BA(P) = sum_P' c(P,P') ratio rho^Y_AB(P') with Y's slot j carrying the
        # index of X's slot perm[j] (dens_util.reversed_densities_spin_adapt)
        mult_x_bra, mult_x_ket, rank2, restr, path_x = channel
        name_y = adjoint_name(name)
        mult_a, mult_b = mult_x_ket, mult_x_bra                 # Y's bra and ket multiplicities
        sa2, sb2 = mult_a - 1, mult_b - 1
        q2 = sb2 - sa2
        denom = cg2(sa2, sa2, rank2, q2, sb2, sb2)
        if abs(denom) < 1e-12:
            raise KeyError(f"no reversed density {name} {chg_pair} {channel}")
        ratio = cg2(sb2, sb2, rank2, -q2, sa2, sa2) / denom
        perm, coefs = reversal(name.count("c"), name.count("a"), restr, path_x, q2)
        y_labels = [orb_labels[p] for p in perm]
        y_states = (state_labels[1], state_labels[0])
        # (summed in place: _embedded returns a new array with a frozen core, scaled in place then; without one it may
        # be a view of a cached density and is scaled into a new array)
        result = None
        for path_y, coef in coefs.items():
            term = self._embedded(name_y, (chg_pair[1], chg_pair[0]), (mult_a, mult_b, rank2, restr, path_y), y_states,
                                  y_labels, operands, out, not swapped, slot_orbitals)
            if self.n_core:
                term *= coef * ratio
            else:
                term = (coef * ratio) * term
            if result is None:
                result = term
            else:
                result += term
        return 0 if result is None else result

    # ------------------------------------------------------------------------------------------------------------
    # frozen core
    # ------------------------------------------------------------------------------------------------------------

    def _embedded(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals=None):
        """contraction of a native density embedded into the full MO space (frozen_core.embed, contracted)"""
        if self.n_core == 0:
            return self._active(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals)
        from frozen_core import core_terms
        n_c, n_a = name.count("c"), name.count("a")
        N = n_c + n_a
        mult_bra, mult_ket, rank2, restr, path = channel
        result = np.zeros(self._out_shape(chg_pair, channel, state_labels, orb_labels, operands, out, swapped))
        # active part
        self._add_term(result, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped,
                       ["act"] * N, list(range(N)))
        # core terms: core slots on core orbitals, the remaining slots carry a lower active density
        q2 = mult_bra - mult_ket
        for n_core_slots in range(2, N + 1, 2):
            for core_slots in itertools.combinations(range(N), n_core_slots):
                for core_orbitals in itertools.product(range(self.n_core), repeat=n_core_slots):
                    term = core_terms(n_c, n_a, restr, path, q2, core_slots, core_orbitals, self.n_core)
                    if term is None:
                        continue
                    (n_c_act, n_a_act), restr_act, slot_of, coefs = term
                    assign = ["act"] * N
                    for s, K in zip(core_slots, core_orbitals):
                        assign[s] = K
                    name_act = "c" * n_c_act + "a" * n_a_act
                    for path_act, coef in coefs.items():
                        if name_act == "":
                            if chg_pair[0] != chg_pair[1] or mult_bra != mult_ket:
                                continue
                            key = ("overlap", mult_bra)
                        else:
                            key = (mult_bra, mult_ket, rank2, restr_act, path_act)
                        self._add_term(result, name_act, chg_pair, key, state_labels, orb_labels, operands, out,
                                       swapped, assign, list(slot_of), coef)
        return result

    def _out_shape(self, chg_pair, channel, state_labels, orb_labels, operands, out, swapped):
        bra, ket = (self.ket, self.bra) if swapped else (self.bra, self.ket)
        sizes = {state_labels[0]: len(bra[chg_pair[0]][channel[0]]), state_labels[1]: len(ket[chg_pair[1]][channel[1]])}
        for l in orb_labels:
            sizes[l] = self.n_mo
        for array, labels in operands:
            for l, n in zip(labels, array.shape):
                sizes.setdefault(l, n)
        return tuple(sizes[l] for l in out)

    def _add_term(self, result, name_act, chg_pair, key, state_labels, orb_labels, operands, out, swapped, assign,
                  slot_of, coef=1.0):
        """
        result += coef * contribution of the active density name_act (key: channel, ("overlap", mult) for the
        bra-ket overlap of the core terms without any active operator), whose
        slot j sits on the original slot slot_of[j]; assign[s] = "act" (active orbitals) or the core orbital
        """
        active = slice(self.n_core, self.n_core + self.n_act)
        on_slot = {l: s for s, l in enumerate(orb_labels)}
        # integrals restricted to the orbitals of the density slots they are contracted with
        ops = []
        for array, labels in operands:
            index, kept = [], []
            for l in labels:
                if not isinstance(l, int) and l in on_slot:
                    a = assign[on_slot[l]]
                    index.append(active if a == "act" else a)
                    if a == "act":
                        kept.append(l)
                else:
                    index.append(slice(None))
                    kept.append(l)
            ops.append((array[tuple(index)], kept))
        # placement into the output
        out_index, out_eff = [], []
        for l in out:
            if l in on_slot:
                a = assign[on_slot[l]]
                out_index.append(active if a == "act" else a)
                if a == "act":
                    out_eff.append(l)
            else:
                out_index.append(slice(None))
                out_eff.append(l)
        act_labels = [orb_labels[s] for s in slot_of]
        term = self._active(name_act, chg_pair, key, state_labels, act_labels, ops, out_eff, swapped)
        # (in place, threaded for large terms: no temporary of the output size)
        fast_np.iadd(result[tuple(out_index)], term, coef)

    # ------------------------------------------------------------------------------------------------------------
    # active densities
    # ------------------------------------------------------------------------------------------------------------

    def _active(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals=None):
        if name == "":
            mult = channel[1]
            if self.overlaps is None:
                ket = self.bra if swapped else self.ket
                rho = np.eye(len(ket[chg_pair[1]][mult]))
            else:
                rho = self.overlaps[swapped][(chg_pair[0], mult)]
        elif len(name) < STREAMED_MIN_OPS:
            rho = self.active_small[swapped][name][chg_pair][channel]
        else:
            sig = self._sigma(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped)
            if sig is not None:
                return sig
            marked = _marked_slots(orb_labels, operands)
            if marked is not None:
                return self._two_stage(name, chg_pair, channel, state_labels, orb_labels, marked, out, swapped)
            self._reuse_pending = False
            restricted = slot_orbitals is not None and any(isinstance(l, int) and l in slot_orbitals for l in orb_labels)
            if self.kernel and (restricted or not self._prefer_cached(orb_labels, operands, chg_pair, channel, swapped)):
                result = self._kernel(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped,
                                      slot_orbitals if restricted else None)
                if result is not None and restricted:
                    _count(self, "kernel_restricted")
                if result is not None:
                    _count(self, "kernel")
                    if KERNEL_BENCH and len(name) >= 5 and not restricted:
                        self._bench(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, result)
                    return result
            _count(self, "explicit")
            bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
            factors = _slot_matrices(orb_labels, operands, out)
            if factors is not None and self.memory_budget is not None:
                return self._transformed(name, channel, bra_sector, ket_sector, state_labels, orb_labels, factors, out,
                                         swapped)
            if self._too_large(name, bra_sector, ket_sector, swapped):
                return self._chunked(name, channel, bra_sector, ket_sector, state_labels, orb_labels, operands, out, swapped)
            reuse, self._reuse_pending = self._reuse_pending, False
            rho = self._native(name, channel[3], bra_sector, ket_sector, swapped, reuse)[channel]
        return contract_labelled([(rho, list(state_labels) + list(orb_labels))] + list(operands), out)

    def _sigma(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped):
        """the contractions of the 5-/6-index types with the fragment's V on their two rank-0 pairs by the sigma route
        (sigma_route.py), None for all others"""
        if self._sigma_route is None:
            return None
        spec = self._sigma_route.match(name, channel, orb_labels, operands)
        if spec is None:
            return None
        W, free, t_free = spec
        bra_vecs, ket_vecs = self._sector_states((chg_pair[0], channel[0]), (chg_pair[1], channel[1]), swapped)
        result = self._sigma_route.compute(name, chg_pair, channel, W, free, bra_vecs, ket_vecs, swapped)
        cg = self._cg_factor(channel)
        result *= 1.0 / cg
        labels = list(state_labels) + [orb_labels[s] for s in free] + list(t_free)
        result = np.transpose(result, [labels.index(l) for l in out])
        _count(self, "sigma")
        if sigma_route.SIGMA_CHECK:
            ref = self._kernel(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped)
            err = np.abs(result - ref).max()
            print(f"SIGMA_CHECK {name} {chg_pair} {channel} swapped {swapped}: max |sigma - kernel| {err:.2e} "
                  f"(max |kernel| {np.abs(ref).max():.2e})", flush=True)
        return result

    def _bench(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, result):
        """XR_KERNEL_BENCH=1 (diagnostics): the kernel call vs the explicit density of the sector pair (built once) and
        the contraction from it, timed again for the first calls of each sector pair"""
        import time
        bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
        key = (name, channel[3], bra_sector, ket_sector, swapped)
        n = self._bench_seen.get(key, 0)
        self._bench_seen[key] = n + 1
        if n >= 3:
            return
        t0 = time.time()
        r = self._kernel(name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped)
        t1 = time.time()
        built = key in self._cache
        rho = self._native(name, channel[3], bra_sector, ket_sector, swapped)[channel]
        t2 = time.time()
        r2 = contract_labelled([(rho, list(state_labels) + list(orb_labels))] + list(operands), out)
        t3 = time.time()
        tensor = np.ascontiguousarray(np.asarray(operands[0][0]))
        t_labels = list(operands[0][1])
        stacked = np.ascontiguousarray(np.stack([tensor] * 4, axis=-1))
        slot_axis = [t_labels.index(l) if not isinstance(l, int) else -1 for l in orb_labels]
        bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
        args = (name.count("c"), name.count("a"), channel[3], bra_sector, ket_sector, bra_vecs, ket_vecs, channel, slot_axis)
        t4 = time.time()
        raw4 = np.asarray(self.fragment.contract_density_sector(*args, stacked, None))
        t5 = time.time()
        raw1 = np.asarray(self.fragment.contract_density_sector(*args, tensor, None))
        t6 = time.time()
        diff4 = np.max(np.abs(raw4[..., 0] - raw1))
        nb = sum(a.nbytes for a in self._cache[key].values())
        print(f"KERNEL_BENCH {name} {bra_sector}->{ket_sector} ch {channel[:4]} labels {orb_labels}: kernel {t1-t0:.2f} s, "
              f"explicit build {t2-t1:.2f} s ({'cached' if built else 'new'}, {nb/1e9:.2f} GB all channels), "
              f"contraction {t3-t2:.3f} s, max diff {np.max(np.abs(np.asarray(r2) - np.asarray(result))):.1e}; "
              f"raw kernel 1 tensor {t6-t5:.2f} s, 4 stacked {t5-t4:.2f} s (diff {diff4:.1e})", flush=True)

    def cache_bytes(self):
        """bytes of the explicit densities and transformed densities cached by this provider"""
        return self._cache_bytes + getattr(self, "_transform_bytes", 0) + self._batch_bytes + self._reuse_bytes

    def _sector_states(self, bra_sector, ket_sector, swapped):
        bra, ket = (self.ket, self.bra) if swapped else (self.bra, self.ket)
        try:
            return bra[bra_sector[0]][bra_sector[1]], ket[ket_sector[0]][ket_sector[1]]
        except KeyError:
            raise KeyError(f"no states between {bra_sector} and {ket_sector}")

    def _too_large(self, name, bra_sector, ket_sector, swapped):
        """one channel of the explicit density of the sector pair exceeds CACHED_DENSITY_FRACTION of the cache"""
        if self.memory_budget is None:
            return False
        bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
        return 8 * len(bra_vecs) * len(ket_vecs) * self.n_act ** len(name) > self._transient_bytes()

    def _two_stage(self, name, chg_pair, channel, state_labels, orb_labels, marked, out, swapped):
        """contract_transformed for an active density of a large type: hummr's transformation of the marked slots
        (the others with the identity, skipped by hummr), then the contraction with the other operands"""
        matrices, new_labels, others = marked
        if self._eye is None or self._eye.shape[0] != self.n_act:
            self._eye = np.eye(self.n_act)
        t_labels = [l for l in orb_labels if l not in matrices]
        if FUSED and len(others) == 1 and t_labels and set(t_labels) <= set(others[0][1]) \
                and all(l in out for l in others[0][1] if l not in t_labels) and len(set(others[0][1])) == len(others[0][1]) \
                and others[0][0].size <= FUSED_MAX_G * self.n_act ** len(t_labels):
            return self._fused(name, chg_pair, channel, state_labels, orb_labels, matrices, new_labels, t_labels,
                               others[0], out, swapped)
        mats = [matrices.get(l, self._eye) for l in orb_labels]
        news = [new_labels.get(l, l) for l in orb_labels]
        inner = list(state_labels) + news
        self._n_channels.setdefault((name, channel[3], (chg_pair[0], channel[0]), (chg_pair[1], channel[1]), swapped),
                                    CHUNK_CHANNELS_GUESS)
        bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
        if TRANSFORM_CHUNKS and self.memory_budget is not None and state_labels[0] in out:
            bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
            per_bra = 8 * len(ket_vecs) * int(np.prod([m.shape[1] for m in mats]))
            n_channels = self._n_channels[(name, channel[3], bra_sector, ket_sector, swapped)]
            if per_bra * len(bra_vecs) * n_channels > self._transform_chunk_bytes():
                return self._transformed_chunked(name, channel, bra_sector, ket_sector, state_labels, mats, news,
                                                 others, out, swapped)
        rho = self._transformed(name, channel, bra_sector, ket_sector, state_labels,
                                orb_labels, (mats, news), inner, swapped)
        return contract_labelled([(rho, inner)] + others, out) if others else np.transpose(rho, [inner.index(l) for l in out])

    def _fused(self, name, chg_pair, channel, state_labels, orb_labels, matrices, new_labels, t_labels, operand, out,
               swapped):
        """
        _two_stage with the operand contracted by hummr as well (HummrXRFragment.transformed_contracted_sector): the
        slots of t_labels are never formed over the orbitals in the product part; all channels of the sector pair at
        once, the other channels kept (_chunk_memo)
        """
        array, labels = operand
        free = [l for l in labels if l not in t_labels]
        T = fast_np.transpose_copy(array, [list(labels).index(l) for l in t_labels + free])
        mats = [matrices.get(l, self._eye) for l in orb_labels]
        bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
        signature = (tuple((m.shape, hash(m.tobytes())) for m in mats), T.shape, hash(T.tobytes()))
        key = ("fused", name, channel[3], bra_sector, ket_sector, swapped, tuple(state_labels), tuple(orb_labels),
               tuple(new_labels.get(l) for l in orb_labels), tuple(free), tuple(out), signature)
        memo = self._chunk_memo.get(key)
        if memo is not None and channel in memo[1]:
            self._chunk_memo.move_to_end(key)
            return memo[1].pop(channel)
        bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
        data = self.fragment.transformed_contracted_sector(name.count("c"), name.count("a"), channel[3], bra_sector,
                                                           ket_sector, bra_vecs, ket_vecs, mats,
                                                           [l in t_labels for l in orb_labels], T,
                                                           self._transient_bytes())
        self._n_channels[(name, channel[3], bra_sector, ket_sector, swapped)] = len(data)
        free_shape = T.shape[len(t_labels):]
        labels_out = list(state_labels) + [new_labels[l] for l in orb_labels if l in matrices] + free
        perm = [labels_out.index(l) for l in out]
        results = {}
        for ch, a in data.items():
            a = self._to_cg(name, ch, np.asarray(a))
            a = a.reshape(a.shape[:-1] + tuple(free_shape))
            results[ch] = fast_np.transpose_copy(a, perm)
        result = results.pop(channel)
        if results:
            self._chunk_memo[key] = ([T], results)
            while len(self._chunk_memo) > CHUNK_MEMO_SIZE:
                self._chunk_memo.popitem(last=False)
        return result

    def _transformed(self, name, channel, bra_sector, ket_sector, state_labels, orb_labels, factors, out, swapped):
        """
        the contraction with one matrix per slot (_slot_matrices, e.g. the transformation into the pair basis,
        hermitian-XRCC/pair_basis.py) by hummr directly (HummrXRFragment.transformed_density_sector: no density over
        all orbitals, intermediates within CACHED_DENSITY_FRACTION of the cache), for all channels of the sector
        pair at once.  The transformed densities (slot order, CG convention) are kept in an LRU cache of at most
        CACHED_DENSITY_FRACTION of the provider cache (at least the last sector pair), keyed by the density and the
        matrices only, so that all pre-contractions with the same slots in the pair basis share them.
        """
        matrices, new_labels = factors
        signature = tuple((m.shape, hash(np.ascontiguousarray(m).tobytes())) for m in matrices)    # (small matrices)
        key = (name, channel[3], bra_sector, ket_sector, swapped, signature)
        data = self._transform_memo.get(key)
        if data is not None:
            self._transform_memo.move_to_end(key)
        else:
            bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
            raw = self.fragment.transformed_density_sector(name.count("c"), name.count("a"), channel[3], bra_sector,
                                                           ket_sector, bra_vecs, ket_vecs, matrices,
                                                           self._transient_bytes())
            self._n_channels[(name, channel[3], bra_sector, ket_sector, swapped)] = len(raw)
            data = {ch: self._to_cg(name, ch, np.asarray(array)) for ch, array in raw.items()}
            raw = None
            self._transform_memo[key] = data
            self._transform_bytes += sum(a.nbytes for a in data.values())
            while self._transform_bytes > CACHED_DENSITY_FRACTION * self.memory_budget and len(self._transform_memo) > 1:
                self._transform_bytes -= sum(a.nbytes for a in self._transform_memo.popitem(last=False)[1].values())
        labels = list(state_labels) + list(new_labels)
        # (a copy: the callers may scale the result in place)
        return fast_np.transpose_copy(data[channel], [labels.index(l) for l in out])

    def _transform_chunk_bytes(self):
        return self._transient_bytes() if TRANSFORM_CHUNK_BYTES is None else TRANSFORM_CHUNK_BYTES

    def _transient_bytes(self):
        """the size of one transient chunk (see TRANSIENT_CAP_BYTES)"""
        return min(CACHED_DENSITY_FRACTION * self.memory_budget, TRANSIENT_CAP_BYTES)

    def _transformed_chunked(self, name, channel, bra_sector, ket_sector, state_labels, mats, news, others, out,
                             swapped):
        """
        _two_stage for a transformed density too large for the cache: hummr's transformation for chunks of the bra
        states (all channels of a chunk within CACHED_DENSITY_FRACTION of the cache, not cached), contracted with the
        other operands right away for all channels; the results of the other channels are kept (_chunk_memo), as in
        _chunked
        """
        signature = (tuple((m.shape, hash(m.tobytes())) for m in mats),
                     tuple((array.__array_interface__["data"][0], array.shape, array.strides, tuple(labels))
                           for array, labels in others))
        key = ("transformed", name, channel[3], bra_sector, ket_sector, swapped, tuple(state_labels), tuple(news),
               tuple(out), signature)
        memo = self._chunk_memo.get(key)
        if memo is not None and channel in memo[1]:
            self._chunk_memo.move_to_end(key)
            return memo[1].pop(channel)
        bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
        sector_key = (name, channel[3], bra_sector, ket_sector, swapped)
        per_bra = 8 * len(ket_vecs) * int(np.prod([m.shape[1] for m in mats]))
        inner = list(state_labels) + list(news)
        axis = list(out).index(state_labels[0])
        results, b0 = {}, 0
        while b0 < len(bra_vecs):
            n_channels = self._n_channels.get(sector_key, CHUNK_CHANNELS_GUESS)
            chunk = max(1, int(self._transform_chunk_bytes() // (per_bra * n_channels)))
            data = self.fragment.transformed_density_sector(name.count("c"), name.count("a"), channel[3], bra_sector,
                                                            ket_sector, bra_vecs[b0:b0 + chunk], ket_vecs, mats,
                                                            self._transient_bytes())
            self._n_channels[sector_key] = len(data)
            for ch in list(data):
                rho = self._to_cg(name, ch, np.asarray(data.pop(ch)))
                part = contract_labelled([(rho, inner)] + others, out) if others else \
                       np.transpose(rho, [inner.index(l) for l in out])
                rho = None
                if ch not in results:
                    # (filled chunk by chunk: no list of parts next to the concatenated result)
                    shape = list(part.shape)
                    shape[axis] = len(bra_vecs)
                    results[ch] = np.empty(shape)
                index = [slice(None)] * part.ndim
                index[axis] = slice(b0, b0 + part.shape[axis])
                results[ch][tuple(index)] = part
                part = None
            b0 += chunk
        result = results.pop(channel)
        if results:
            self._chunk_memo[key] = ([array for array, _ in others], results)
            # (also within the cache in bytes, at least the newest entry: its channels are requested right after)
            n_bytes = lambda entry: sum(a.nbytes for a in entry[1].values())
            while len(self._chunk_memo) > 1 and (len(self._chunk_memo) > CHUNK_MEMO_SIZE or
                                                 sum(map(n_bytes, self._chunk_memo.values())) > CHUNK_MEMO_FRACTION * self.memory_budget):
                self._chunk_memo.popitem(last=False)
        return result

    def _chunked(self, name, channel, bra_sector, ket_sector, state_labels, orb_labels, operands, out, swapped):
        """
        the explicit contraction for a density too large for the cache (_too_large): built for chunks of the bra
        states (all channels of a chunk within CACHED_DENSITY_FRACTION of the cache, not cached), contracted right
        away for all channels hummr returns with the chunk; the results of the other channels are kept (_chunk_memo, last few
        requests), since the same contraction is usually requested for all channels of the sector pair
        """
        signature = tuple((array.__array_interface__["data"][0], array.shape, array.strides, tuple(labels))
                          for array, labels in operands)
        key = (name, channel[3], bra_sector, ket_sector, swapped, tuple(state_labels), tuple(orb_labels), tuple(out), signature)
        memo = self._chunk_memo.get(key)
        if memo is not None and channel in memo[1]:
            self._chunk_memo.move_to_end(key)
            return memo[1].pop(channel)
        bra_vecs, ket_vecs = self._sector_states(bra_sector, ket_sector, swapped)
        # (all channels of a chunk within CACHED_DENSITY_FRACTION of the cache; their number is known after the first
        #  chunk of a sector pair, before that at most CHUNK_CHANNELS_GUESS are assumed)
        sector_key = (name, channel[3], bra_sector, ket_sector, swapped)
        per_bra = 8 * len(ket_vecs) * self.n_act ** len(name)
        parts, b0 = {}, 0
        while b0 < len(bra_vecs):
            n_channels = self._n_channels.get(sector_key, CHUNK_CHANNELS_GUESS)
            chunk = max(1, int(self._transient_bytes() // (per_bra * n_channels)))
            data = self.fragment.density_sector(name.count("c"), name.count("a"), channel[3], bra_sector, ket_sector,
                                                bra_vecs[b0:b0 + chunk], ket_vecs)
            self._n_channels[sector_key] = len(data)
            b0 += chunk
            for ch in list(data):
                rho = self._to_cg(name, ch, np.asarray(data.pop(ch)))
                parts.setdefault(ch, []).append(contract_labelled([(rho, list(state_labels) + list(orb_labels))]
                                                                  + list(operands), out))
                rho = None
        axis = list(out).index(state_labels[0])
        results = {ch: (p[0] if len(p) == 1 else np.concatenate(p, axis=axis)) for ch, p in parts.items()}
        result = results.pop(channel)
        if results:
            # (the operands are kept with the results, so that their memory, i.e. the data pointers of the key, cannot
            #  be reused by other arrays meanwhile)
            self._chunk_memo[key] = ([array for array, _ in operands], results)
            while len(self._chunk_memo) > CHUNK_MEMO_SIZE:
                self._chunk_memo.popitem(last=False)
        return result

    def _prefer_cached(self, orb_labels, operands, chg_pair, channel, swapped):
        """
        With a memory budget, contractions whose output is about as large as the density (e.g. two free density
        indices and two free axes of the tensor, the 4-index intermediates of XR[2]) use the cached explicit
        densities (_native), which then serve all such contractions of the sector pair, instead of rebuilding the
        density in every call (as hummr does for them, see contractChannel), unless one channel of the density of the
        sector pair exceeds CACHED_DENSITY_FRACTION of the cache (the cache keeps at least the last one, and the
        contraction copies it once more; Be2 cc-pVTZ, 20 x 20 states: 2.3 GB per ccaa channel)
        """
        if self.memory_budget is None or len(operands) != 1:
            return False
        tensor, t_labels = operands[0]
        n_act = self.fragment.n_act
        free_t = [axis for axis, label in enumerate(t_labels) if label not in orb_labels]
        out_size = n_act ** sum(isinstance(l, int) for l in orb_labels) * int(np.prod([tensor.shape[a] for a in free_t]))
        if out_size * n_act < n_act ** len(orb_labels):
            # a small output: hummr's kernel avoids the explicit density, unless all channels of the sector pair fit
            # into the reuse cache (REUSE_FRACTION of the cache, EXPLICIT_REUSE): one build then serves all contractions of
            # the sector pair (naphthalene dimer, 5-index types: build 0.9 s for all channels, each contraction
            # 0.03 s, a kernel call 3.2 s; ~8 contractions per sector pair in XR[2])
            if not EXPLICIT_REUSE:
                return False
            try:
                bra_vecs, ket_vecs = self._sector_states((chg_pair[0], channel[0]), (chg_pair[1], channel[1]), swapped)
            except KeyError:
                return False
            n_channels = CHUNK_CHANNELS_GUESS    # (channels per sector pair, an estimate)
            # (kept in the small reuse cache only, which they have to fit: they are needed while the contractions of
            #  their sector pair are evaluated, see _native)
            self._reuse_pending = 8 * len(bra_vecs) * len(ket_vecs) * n_act ** len(orb_labels) * n_channels \
                                  <= REUSE_FRACTION * self.memory_budget
            return self._reuse_pending
        try:
            return not self._too_large("x" * len(orb_labels), (chg_pair[0], channel[0]), (chg_pair[1], channel[1]), swapped)
        except KeyError:
            return False

    def _kernel(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals=None):
        """the active contraction done by hummr directly, None if the pattern is not supported (results kept in the
        kernel memo, see KERNEL_MEMO_BYTES)"""
        if len(operands) != 1:
            return None
        tensor, t_labels = operands[0]
        t_labels = list(t_labels)
        letters = [l for l in orb_labels if not isinstance(l, int)]
        if len(set(letters)) != len(letters) or len(set(t_labels)) != len(t_labels):
            return None                                       # diagonal (repeated index)
        if any(not isinstance(l, int) and l not in orb_labels for l in t_labels):
            return None                                       # trace within the tensor
        if any(not isinstance(l, int) and l not in t_labels for l in orb_labels):
            return None                                       # density index summed without the tensor
        slot_axis = [t_labels.index(l) if not isinstance(l, int) else -1 for l in orb_labels]
        restrict = None if slot_orbitals is None else \
                   [slot_orbitals.get(l) if isinstance(l, int) else None for l in orb_labels]
        # (the result before the transposition to out: bra, ket, the free density slots, the free tensor axes)
        labels = list(state_labels) + [l for l in orb_labels if isinstance(l, int)] \
                 + [l for a, l in enumerate(t_labels) if a not in slot_axis]
        perm = [labels.index(l) for l in out]
        timed = KERNEL_STATS is not None or KERNEL_MEMO_BYTES > 0
        if timed:
            import time
            t0 = time.perf_counter()
        key = None
        if KERNEL_STATS is not None or KERNEL_MEMO_BYTES > 0:
            import hashlib
            arr = np.ascontiguousarray(np.asarray(tensor))
            key = (name, tuple(chg_pair), tuple(channel), bool(swapped), tuple(slot_axis),
                   None if restrict is None else tuple(None if r is None else tuple(np.asarray(r).ravel().tolist())
                                                       for r in restrict),
                   arr.shape, arr.dtype.str, hashlib.blake2b(arr.view(np.uint8).ravel(), digest_size=16).digest())
        if KERNEL_MEMO_BYTES > 0:
            hit = _kernel_memo_get((id(self), key))
            if hit is not None:
                result, dt = hit
                cache_audit.hit("kernel", (id(self), key))
                KERNEL_MEMO_STATS["hits"] += 1
                KERNEL_MEMO_STATS["saved s"] += dt
                _count(self, "kernel_memo_hits")
                if KERNEL_STATS is not None:
                    _kernel_stat((id(self),) + key, 0.0, memo=True)
                return np.array(np.transpose(result, perm))    # (the callers own their results, e.g. scale them in place)
        result = self._kernel_impl(name, chg_pair, channel, swapped, tensor, slot_axis, restrict)
        if key is not None:
            cache_audit.compute("kernel", (id(self), key), result.nbytes)
        if timed:
            dt = time.perf_counter() - t0
            if KERNEL_STATS is not None:
                _kernel_stat((id(self),) + key, dt)
            if KERNEL_MEMO_BYTES > 0:
                if result.nbytes > KERNEL_MEMO_BYTES / 4:
                    KERNEL_MEMO_STATS["too large"] += 1
                else:
                    if not self._memo_finalizer:
                        self._memo_finalizer = weakref.finalize(self, _kernel_memo_evict, 0, id(self))
                    kept = np.array(result)
                    kept.flags.writeable = False
                    _kernel_memo[(id(self), key)] = (kept, dt)
                    _kernel_memo_bytes[0] += result.nbytes
                    KERNEL_MEMO_STATS["stored"] += 1
                    _kernel_memo_evict(KERNEL_MEMO_BYTES)
        return np.transpose(result, perm)

    def _kernel_impl(self, name, chg_pair, channel, swapped, tensor, slot_axis, restrict):
        cg = self._cg_factor(channel)
        if abs(cg) < 1e-12:
            raise KeyError(f"the channel {channel} of {name} vanishes")
        bra, ket = (self.ket, self.bra) if swapped else (self.bra, self.ket)
        bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
        try:
            bra_vecs, ket_vecs = bra[bra_sector[0]][bra_sector[1]], ket[ket_sector[0]][ket_sector[1]]
        except KeyError:
            raise KeyError(f"no states for the density {name} between {bra_sector} and {ket_sector}")
        limit = None if self.memory_budget is None else \
                self._transient_bytes() if KERNEL_CHUNK_BYTES is None else KERNEL_CHUNK_BYTES
        per_ket = 8 * len(bra_vecs) * self.n_act ** (len(name) - 2) * KERNEL_REST_PATHS
        chunk = len(ket_vecs) if limit is None or len(name) < 4 else max(1, int(limit // per_ket))
        if restrict is None and KERNEL_BATCH and len(name) >= BATCH_MIN_OPS:
            # (with ket chunks as well: each chunk one batched pass, the companions' results kept per chunk; before
            #  2026-11-28 the chunked calls were not batched, every tensor a pass of its own over all chunks)
            if chunk >= len(ket_vecs):
                result = self._kernel_batched(name, channel, bra_sector, ket_sector, bra_vecs, ket_vecs, slot_axis,
                                              tensor, swapped)
            else:
                result = np.concatenate([np.asarray(self._kernel_batched(
                                             name, channel, bra_sector, ket_sector, bra_vecs, ket_vecs[k0:k0 + chunk],
                                             slot_axis, tensor, swapped, ket_range=(k0, k0 + chunk)))
                                         for k0 in range(0, len(ket_vecs), chunk)], axis=1)
        elif chunk >= len(ket_vecs):
            result = self.fragment.contract_density_sector(name.count("c"), name.count("a"), channel[3], bra_sector,
                                                           ket_sector, bra_vecs, ket_vecs, channel, slot_axis, tensor,
                                                           restrict)
        else:
            # (the result is linear in the kets: their chunks side by side)
            result = np.concatenate([np.asarray(self.fragment.contract_density_sector(
                                         name.count("c"), name.count("a"), channel[3], bra_sector, ket_sector, bra_vecs,
                                         ket_vecs[k0:k0 + chunk], channel, slot_axis, tensor, restrict))
                                     for k0 in range(0, len(ket_vecs), chunk)], axis=1)
        result = np.asarray(result)
        if not result.flags.writeable:
            result = np.array(result)
        result *= 1.0 / cg                   # CG convention (in place, the array is new)
        return result

    def _kernel_batched(self, name, channel, bra_sector, ket_sector, bra_vecs, ket_vecs, old_axis, tensor, swapped,
                        ket_range=None):
        """
        hummr's kernel for one tensor, together with the other tensors this density type was contracted with on the
        same slots before (the same pattern for another sector pair or channel): stacked along an extra free axis,
        the density chains of one pass serve all of them (naphthalene dimer XR[2]: the 5-index types with the four
        V blocks of dV1 and V on their slots); the results of the others are kept until they are requested
        (BATCH_MEMO_FRACTION of the budget, least recently computed dropped); ket_range: the kets are the chunk
        (start, stop) of the ket sector (its results and those of the companions are kept per chunk)
        """
        # (canonical axis order of the tensor: the axes of the contracted slots in slot order, then its free axes in
        #  their order, which keeps the output layout; requests contracting the same slots then share a stack)
        tensor = np.asarray(tensor, dtype=float)
        contracted = [a for a in old_axis if a >= 0]
        free_axes = [a for a in range(tensor.ndim) if a not in contracted]
        tensor = np.ascontiguousarray(np.transpose(tensor, contracted + free_axes))
        slot_axis = [-1] * len(old_axis)
        for j, slot in enumerate(i for i, a in enumerate(old_axis) if a >= 0):
            slot_axis[slot] = j
        pattern = (name, swapped, tuple(slot_axis), tensor.shape)
        sector = (bra_sector, ket_sector, tuple(channel), ket_range)
        first_chunk = ket_range is None or ket_range[0] == 0    # (the usage counts once per call, not per chunk)
        tkey = (tensor.shape, hash(tensor.tobytes()))
        memo = self._batch_memo.pop((pattern, sector, tkey), None)
        recipe = self._batch_recipes.setdefault(pattern, OrderedDict())
        if BATCH_DEBUG:
            print("BATCH", id(self) % 10000, pattern, sector, tkey[1] % 100000, "hit" if memo is not None else "miss",
                  [(k[1] % 100000, e[1]) for k, e in recipe.items()], flush=True)
        if memo is not None:
            self._batch_bytes -= memo.nbytes
            if tkey in recipe and first_chunk:
                recipe[tkey][1] = 0    # (used: stays a companion)
            _count(self, "batch_hits", 1)
            return memo
        # (companions whose results were computed twice in a row without being requested are not stacked any more)
        others = [(k, e[0]) for k, e in recipe.items()
                  if k != tkey and e[1] < BATCH_MAX_UNUSED and (pattern, sector, k) not in self._batch_memo]
        args = (name.count("c"), name.count("a"), channel[3], bra_sector, ket_sector, bra_vecs, ket_vecs, channel, slot_axis)
        if tkey not in recipe or first_chunk:
            recipe[tkey] = [tensor, 0]
        recipe.move_to_end(tkey)
        while len(recipe) > BATCH_MAX_TENSORS:
            recipe.popitem(last=False)
        if not others:
            _count(self, "batch_single", 1)
            return self.fragment.contract_density_sector(*args, tensor, None)
        stacked = np.ascontiguousarray(np.stack([tensor] + [t for _, t in others], axis=-1))
        result = np.asarray(self.fragment.contract_density_sector(*args, stacked, None))
        _count(self, "batched", 1)
        _count(self, "batch_rows", len(others))
        for i, (k, _) in enumerate(others, start=1):
            if k in recipe and first_chunk:
                recipe[k][1] += 1
            part = np.ascontiguousarray(result[..., i])
            self._batch_memo[(pattern, sector, k)] = part
            self._batch_bytes += part.nbytes
        limit = None if self.memory_budget is None else BATCH_MEMO_FRACTION * self.memory_budget
        while limit is not None and self._batch_bytes > limit and self._batch_memo:
            _, dropped = self._batch_memo.popitem(last=False)
            self._batch_bytes -= dropped.nbytes
            _count(self, "batch_dropped", 1)
        return np.ascontiguousarray(result[..., 0])

    def _native(self, name, restr, bra_sector, ket_sector, swapped, reuse=False):
        """active densities (CG convention) of all channels of one sector pair, built by hummr (LRU cache; reuse: the
        small LRU cache of the densities taken for small-output contractions, see _prefer_cached)"""
        key = (name, restr, bra_sector, ket_sector, swapped)
        for cache in (self._cache, self._reuse_cache):
            if key in cache:
                cache.move_to_end(key)
                cache_audit.hit("native", (id(self), key))
                return cache[key]
        import time
        t0 = time.perf_counter()
        if key in self._spilled:
            import pickle
            with open(self._spilled[key], "rb") as f:
                data = pickle.load(f)
            NATIVE_STATS["reads"] += 1
            cache_audit.hit("native", (id(self), key))
            NATIVE_STATS["read s"] += time.perf_counter() - t0
        else:
            bra, ket = (self.ket, self.bra) if swapped else (self.bra, self.ket)
            try:
                bra_vecs, ket_vecs = bra[bra_sector[0]][bra_sector[1]], ket[ket_sector[0]][ket_sector[1]]
            except KeyError:
                raise KeyError(f"no states for the density {name} between {bra_sector} and {ket_sector}")
            data = self.fragment.density_sector(name.count("c"), name.count("a"), restr, bra_sector, ket_sector,
                                                bra_vecs, ket_vecs)
            data = {channel: self._to_cg(name, channel, np.asarray(array)) for channel, array in data.items()}
            dt = time.perf_counter() - t0
            NATIVE_STATS["builds"] += 1
            NATIVE_STATS["build s"] += dt
            if key in self._built:
                NATIVE_STATS["rebuilds"] += 1
                NATIVE_STATS["rebuild s"] += dt
            self._built.add(key)
            cache_audit.compute("native", (id(self), key), sum(array.nbytes for array in data.values()))
        n_bytes = sum(array.nbytes for array in data.values())
        if reuse:
            self._reuse_cache[key] = data
            self._reuse_bytes += n_bytes
            while self._reuse_bytes > REUSE_FRACTION * self.memory_budget and len(self._reuse_cache) > 1:
                _, evicted = self._reuse_cache.popitem(last=False)
                self._reuse_bytes -= sum(array.nbytes for array in evicted.values())
            return data
        self._cache[key] = data
        self._cache_bytes += n_bytes
        while self.memory_budget is not None and self._cache_bytes > EXPLICIT_FRACTION * self.memory_budget and len(self._cache) > 1:
            evicted_key, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= sum(array.nbytes for array in evicted.values())
            self._spill(evicted_key, evicted)
        return data

    def _spill(self, key, data):
        """writes the dropped explicit densities of one sector pair to the density spill (once per key)"""
        # (not in forked workers, which may exit without the finalizers: their files would stay)
        if SPILL_DIR is None or not self._spill_ok or key in self._spilled or os.getpid() != self._owner_pid:
            return
        n_bytes = sum(array.nbytes for array in data.values())
        if not _spill_fits(n_bytes):
            NATIVE_STATS["spill full"] += 1
            return
        import pickle, time
        t0 = time.perf_counter()
        os.makedirs(SPILL_DIR, exist_ok=True)
        fname = os.path.join(SPILL_DIR, f"dens_{os.getpid()}_{id(self):x}_{len(self._spilled)}.pkl")
        if self._spill_finalizer is None:
            self._spill_files = []
            self._spill_finalizer = weakref.finalize(self, _remove_spill, self._spill_files, self._spill_sizes)  # (also at exit)
        try:
            with open(fname, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        except OSError as err:
            print(f"WARNING: density spill to {SPILL_DIR} failed ({err}), switched off for this provider", flush=True)
            self._spill_ok = False
            _remove_spill([fname], {})
            return
        self._spilled[key] = fname
        self._spill_sizes[fname] = n_bytes
        self._spill_files.append(fname)
        _spill_bytes[0] += n_bytes
        NATIVE_STATS["spilled"] += 1
        NATIVE_STATS["spill write s"] += time.perf_counter() - t0
