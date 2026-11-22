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
State windows: the XR blocks of a large sector pair evaluated over contiguous ranges ("chunks") of the bra states of one
fragment sector, so that the pre-contracted intermediates, densities and diagram products, which are all linear in the
number of bra states, are formed in pieces (XR_term.dimer_matrix, monomer_matrix).

Be2 cc-pVTZ 3.0 A, K = 2 bridge, weak sectors of 58 states: one factorized-V pre-contraction of the order-2 diagram
s01s01v1100 was 7.1 GB for one sector pair, with its transposed copy and the 6-index products about 28 GB at once.

While a window is active for a fragment (its density dictionary), every consumer sees only the window's bra states of
its sector:
  - n_bra, overlap:     the number of bra states and the rows of the bra-ket overlap (XR_term, build_diagram)
  - density:            the explicit densities (bra axis 0) of the windowed sector, sliced (precontract, precontract_pairs,
                        build_diagram)
  - provider_for:       the density providers of the fragment (streamed.StreamedDensities, pair_basis._PairProvider)
                        hand their calls to a clone restricted to the window's bra vectors
  - cache_token, memo_token: the caches of state-dependent results (precontract.cached_if_small, the memo of
                        diagrammatic_expansion) extend their keys by the window, which is deterministic (fragment,
                        sector, rows): a chunk that recurs (the same rows in the next block) finds its intermediates.

The size gate (plan): the largest intermediate of a block is estimated from the numbers of states and orbitals and the
largest number of orbital indices of an intermediate of its diagrams (read once from the diagram's source, see
max_orbital_indices), PEAK_FACTOR times that for the copies and products formed with it.  Only if this exceeds
chunk_bytes() is the block chunked: the fragment with the larger estimate is chunked, the other one is evaluated
whole once and its intermediates are pinned in the caches of precontract for all chunks (they are the ones requested
once per chunk), see XR_term.  The first chunk is sized from the estimate, the following ones from the largest
intermediate measured in the first one (note).

Two-sided chunks: if the other fragment of a dimer block is too large to be evaluated whole as well (PEAK_FACTOR times
its estimate above XR_term.OUTER_FRACTION of the threshold), its bra states are chunked too, in an outer loop; its
intermediates are pinned for the inner chunks of one outer chunk and dropped after it.  The pinned intermediates may
exceed the cache limits of precontract by at most the threshold (beyond, they are dropped and recomputed).

Off by default (run_xr state_chunks=False; configure).  Be2 cc-pVTZ bridge, memory budget B = 20 GB, threshold 5 GB
(CHUNK_FRACTION), 2026-11-21/22:
  - K = 1, 3.5 A: without chunks 57 GB peak, 81 min; one-sided chunks 74 GB, 104 min (weak stage 3518 -> 4927 s), the
    same energies.  With the windowed provider clones on the full cache limits of their parent (before the clone
    budget of streamed.windowed): out of memory at 90 GB.
  - K = 2, 3.0 A: without chunks and with one-sided chunks out of memory at 90 GB (the intermediate of the unchunked
    fragment in the neutral blocks, 58 x 58 states, alone 22 GB); two-sided chunks stay at 38 GB, but the neutral
    blocks are cut into windows of 1 x 2 states, thousands of diagram calls of 14 s each: stopped after 10 h in the
    first of the three weak builds.  The memory of a diagram call (about 3.3 GB) hardly depends on the window size,
    so a larger threshold (state_chunks in GB, e.g. 40) gives far fewer chunks; not tested to the end.
So the chunks are an option for the extreme cases that do not fit otherwise, at a large cost in time.

The threshold: state_chunks=True gives CHUNK_FRACTION of the memory budget (get_xr_result_spin_adapt.apply_memory_budget),
a number the threshold in GB; XR_STATE_CHUNK_GB overrides both (0: no chunking).  Without a budget the blocks are not
chunked (except for XR_STATE_CHUNK_GB).
"""
import os
import re
import inspect
from collections import OrderedDict

import numpy

PEAK_FACTOR = 4           # transient bytes per byte of the largest intermediate (copies, diagram products)
CHUNK_FRACTION = 0.25     # of the memory budget: the transient bytes of one chunk
MAX_CLONES = 2            # windowed provider clones kept per provider (their caches are their own)

_chunk_bytes = [None]
_mode = [False]     # run_xr state_chunks: False (off), True (CHUNK_FRACTION of the budget) or the threshold in GB
STATS = {"blocks": 0, "chunked": 0, "chunks": 0}


def set_chunk_bytes(n_bytes):
    """the transient bytes allowed for the evaluation of one block (None or 0: no chunking)"""
    _chunk_bytes[0] = None if not n_bytes else float(n_bytes)

def configure(state_chunks):
    """run_xr state_chunks: False / None / 0 (no chunks, the default), True (CHUNK_FRACTION of the memory budget) or the
    threshold in GB"""
    _mode[0] = state_chunks
    if not state_chunks:
        _chunk_bytes[0] = None

def threshold_for_budget(memory_budget):
    """the threshold (bytes) for the memory budget of one XR Hamiltonian build, None without chunks (see configure)"""
    mode = _mode[0]
    if not mode or memory_budget is None:
        return None
    if mode is True:
        return CHUNK_FRACTION * float(memory_budget)
    return float(mode) * 1e9

def chunk_bytes():
    env = os.environ.get("XR_STATE_CHUNK_GB")
    if env:
        return float(env) * 1e9 if float(env) > 0 else None
    return _chunk_bytes[0]


class Window(object):
    def __init__(self, frag, index, sector, start, stop):
        self.frag, self.index, self.sector = frag, index, tuple(sector)
        self.start, self.stop = int(start), int(stop)
        self.slice = slice(self.start, self.stop)
        self.token = ("window", index, self.sector, self.start, self.stop)
        self.peak = 0             # largest intermediate (bytes) of the windowed fragment, see note

_by_dict = {}       # id(fragment density dict) -> Window
_by_index = {}      # fragment index -> Window
_providers = {}     # id(provider) -> (provider, Window)
_clones = OrderedDict()   # (id(provider), token) -> clone


def activate(frag, index, sector, start, stop):
    """restricts the bra states of sector (chg, mult) of the fragment frag (its density dictionary, index its position
    in the densities of the caller) to start:stop; returns the Window (deactivate it after use)"""
    if id(frag) in _by_dict or index in _by_index:
        raise RuntimeError("state_window: a fragment can only have one window at a time")
    w = Window(frag, index, sector, start, stop)
    _by_dict[id(frag)] = w
    _by_index[index] = w
    for value in frag.values():
        provider = getattr(value, "provider", None)
        if provider is not None:
            _providers[id(provider)] = (provider, w)
    return w

def deactivate(w):
    _by_dict.pop(id(w.frag), None)
    _by_index.pop(w.index, None)
    for key in [k for k, (_, x) in _providers.items() if x is w]:
        del _providers[key]

def active():
    return bool(_by_dict)


# ---------------------------------------------------------------------------------------------------------------------
# the consumers
# ---------------------------------------------------------------------------------------------------------------------

def _window_of(frag, chg, mult):
    w = _by_dict.get(id(frag)) if _by_dict else None
    if w is not None and w.sector == (chg, mult):
        return w
    return None

def n_bra(frag, chg, mult):
    """frag['n_states_bra'][chg][mult], restricted to an active window"""
    w = _window_of(frag, chg, mult)
    return frag["n_states_bra"][chg][mult] if w is None else w.stop - w.start

def overlap(frag, chg, mult, default=None):
    """the bra-ket overlap of the sector (frag['overlap'], else default), its rows restricted to an active window"""
    S = frag["overlap"][chg][mult] if "overlap" in frag else default
    w = _window_of(frag, chg, mult)
    if w is None or S is None:
        return S
    return numpy.asarray(S)[w.slice]

def slice_bra(rho, sl):
    """the density rho (bra state axis first) restricted to the bra states sl"""
    from diagrams.build_diagram import density_view
    if isinstance(rho, density_view):
        return density_view(slice_bra(rho.rho, sl), rho.positions, rho.sign)
    if isinstance(rho, numpy.ndarray):
        return rho[sl]
    from qode.math.tensornet import raw, tl_tensor
    return tl_tensor.init(numpy.asarray(raw(rho))[sl])

def density(frag, chg_pair, channel, rho):
    """an explicit density of frag (resolved for chg_pair and channel), restricted to an active window"""
    if not _by_dict or rho is None:
        return rho
    mult_bra = None if channel is None else channel[0]
    w = _window_of(frag, chg_pair[0], mult_bra)
    return rho if w is None else slice_bra(rho, w.slice)

def provider_for(provider):
    """the clone of provider restricted to the active window of its fragment (None without one); the clones are
    made by provider.windowed(sector, start, stop) and kept per provider and window (at most MAX_CLONES)"""
    if not _providers:
        return None
    entry = _providers.get(id(provider))
    if entry is None or entry[0] is not provider:
        return None
    w = entry[1]
    key = (id(provider), w.token)
    clone = _clones.get(key)
    if clone is None:
        clone = provider.windowed(w.sector, w.start, w.stop)
        _clones[key] = clone
        own = [k for k in _clones if k[0] == id(provider)]
        while len(own) > MAX_CLONES:
            del _clones[own.pop(0)]
    else:
        _clones.move_to_end(key)
    return clone

def release_clones():
    """drops all windowed provider clones (and with them their caches)"""
    _clones.clear()

def cache_token(index):
    """the window of the fragment with this index (the caches of state-dependent results extend their keys by it)"""
    w = _by_index.get(index) if _by_index else None
    return None if w is None else w.token

def memo_token():
    """all active windows (key extension of the memoized diagram blocks), None without any"""
    if not _by_index:
        return None
    return tuple(sorted(w.token for w in _by_index.values()))

def note(index, n_bytes):
    """an intermediate of n_bytes of the fragment with this index was formed (the largest one of a window is used to
    size the following chunks)"""
    w = _by_index.get(index) if _by_index else None
    if w is not None and n_bytes > w.peak:
        w.peak = n_bytes


# ---------------------------------------------------------------------------------------------------------------------
# the size gate
# ---------------------------------------------------------------------------------------------------------------------

_orb_indices = {}
_CALL = re.compile(r"X\.([ca]+\d[A-Za-z0-9#_]*)\(([^)]*)\)")

def max_orbital_indices(contraction):
    """the largest number of orbital indices (the arguments besides the bra and ket state) of the densities and
    pre-contractions a diagram contraction accesses (X.<label>(i, j, p, ...)), read once from its source; 4 if it
    cannot be read"""
    key = getattr(contraction, "__qualname__", None), getattr(contraction, "__module__", None)
    if key not in _orb_indices:
        try:
            src = inspect.getsource(contraction)
            src = "\n".join(line.split("#", 1)[0] for line in src.splitlines())    # (the commented reference lines)
            counts = [len([a for a in args.split(",") if a.strip()]) - 2 for _, args in _CALL.findall(src)]
            _orb_indices[key] = max(counts) if counts else 0
        except (OSError, TypeError):
            _orb_indices[key] = 4
    return _orb_indices[key]

def block_orbital_indices(op_blocks, active_diagrams):
    """max_orbital_indices over the diagrams {frag_order: [labels]} of a blocks object"""
    catalog = getattr(getattr(op_blocks, "_diagrams", None), "catalog", None)
    k = 0
    for frag_order, labels in active_diagrams.items():
        for label in labels:
            try:
                contraction = catalog[frag_order][label].contraction
            except (TypeError, KeyError, AttributeError):
                return 4
            k = max(k, max_orbital_indices(contraction))
    return k

def n_orbitals(frag):
    """the number of orbitals of the density slots of a fragment (its provider's MO space, else the last axis of an
    explicit density)"""
    for value in frag.values():
        provider = getattr(value, "provider", None)
        n = getattr(provider, "n_mo", None)
        if n:
            return int(n)
    for value in frag.values():
        if isinstance(value, dict):
            for by_channel in value.values():
                if isinstance(by_channel, dict):
                    for rho in by_channel.values():
                        shape = getattr(rho, "shape", None)
                        if shape is not None and len(shape) > 2:
                            return int(shape[-1])
    return 0

def estimate(n_bra_states, n_ket_states, n_orb, k):
    """bytes of the largest intermediate of a sector pair (k orbital indices)"""
    return 8.0 * n_bra_states * n_ket_states * float(n_orb) ** k

def rows_per_chunk(n_rows, bytes_per_row, other_bytes=0.0):
    """the number of bra states per chunk such that PEAK_FACTOR times the windowed intermediates and the pinned
    intermediates of the other fragment (other_bytes) stay within chunk_bytes() (at least one state)"""
    limit = chunk_bytes()
    if limit is None or bytes_per_row <= 0:
        return n_rows
    room = max(limit - other_bytes, 0.25 * limit)
    return int(max(1, min(n_rows, room // (PEAK_FACTOR * bytes_per_row))))


import atexit
atexit.register(lambda: STATS["chunked"] and print(f"state chunks: {STATS['chunked']} of {STATS['blocks']} sector blocks "
                                                     f"chunked ({STATS.get('two-sided', 0)} two-sided, {STATS.get('outer chunks', 0)} outer chunks), "
                                                     f"{STATS['chunks']} chunks", flush=True))
