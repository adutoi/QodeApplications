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
Sigma route for the contractions of the 5- and 6-index densities with the fragment's own two-electron integrals on
their two rank-0 pairs (restr_ca = 2, e.g. ccaaa#pqXsr_Vpqrs of XR[1], cccaaa / ccaaaa / ccccaa ...#pqXXsr_Vpqrs of
XR[2]), which dominate XR[1] and XR[2] (hummr's kernel builds n_act^(N-2) ket-side intermediates per ket for them).

With W the tensor on the canonical slots (c_1, c_2, a_1, a_2) (pairs (c_1, a_1), (c_2, a_2) of rank 0) and
O(W) = sum W ccaa(restr_ca 2, rank 0) = -:E E:_W the two-body operator of the ccaa channel (hummr's conventions,
streamed.py), the channels of these types are products of O(W) with the remaining operators (no contractions, all c's
are on the left, the rank-0 coupling with O(W) is trivial):

    ccaaa (path (0,0,1))       = O(W) at_X                 -> <b|O(W) at_X|k>   = a-density (v_b, k)
    ccaaaa (path (0,0,1,K))    = O(W) [at_X x at_Y]^K      -> <b|O(W) aa^K|k>   = aa-density (v_b, k)
    cccaaa (path (0,0,k))      = -[c_X :E E:_W at_Y]^k     =  O(W) ca^k_XY - sum_pqs U^X_pqs D_qpsY
                                                           -> ca-density (v_b, k) - (ccaa, restr_ca 1, path (0,k)) . U

with v_b = <b|O(W) (its components <b|O(W)|J> over the CSFs J of the bra sector, an open contraction), and the
commutator [:E E:_W, c_X] = sum_pqs U^X_pqs c_p (sum_t c_qt a_st), U^X_pqs = W_pqXs + W_qpsX, which gives the ccaa
term D (layout (c_q, c_p, a_s, at_Y), (c_q, a_s) of rank 0, (c_p, at_Y) of rank k).

The intermediate J has to run over all CFGs connected to the ket space by the remaining operators (one or two
electrons removed, or a single excitation), which are not in the selected spaces: v_b is built by a second hummr
engine whose sectors are the selected CFGs extended by these (no CI solution, get_states with 0 roots), the states
embedded by their CFG blocks (csf_layout).  For complete CI spaces the extension adds nothing (every sector has all
its CFGs, and hummr has all multiplicities of the requested charges, see with_intermediate_sectors): the fragment's own
engine serves with an identity embedding (_identity).  Cost: one open two-body contraction per bra state (instead of the
n_act^4 x CSFs ket-side intermediates per ket for cccaaa) and the small densities between v_b and the kets.

XR_SIGMA_ROUTE=0 switches it off (kernel route as before); XR_SIGMA_CHECK=1 compares every result with the kernel.
"""

import os
import time
from collections import OrderedDict

import numpy as np
import opt_einsum as oe

from hummr_dens import recouple as rc

SIGMA_ROUTE = os.environ.get("XR_SIGMA_ROUTE", "1") == "1"
SIGMA_CHECK = os.environ.get("XR_SIGMA_CHECK", "") == "1"
TIMINGS = os.environ.get("HUMMR_XR_TIMINGS", "") != ""
# The sizes below are the defaults without a memory budget (provider.memory_budget None); with a budget they follow
# the provider's share M = provider.memory_budget, read when they are used (so that bridge_parallel.scale_budgets
# divides them in the workers as well): SIGMA_FRACTION = M/2 for the whole route, M/8 each for the open chunks (at most
# XR_TRANSIENT_CAP_BYTES, as the transient chunks of streamed.py), the v_b caches (_v and _v3 together), the extended
# engine and all J engines together; the share of an engine covers its densities and its shared op lists (which follow
# its density cache limit), i.e. its limit is half of the share (before: open chunks M/4, v_b caches M/4 each for _v
# and _v3, extended engine M/2, J engines M/2, the op lists on top: up to 1.5 M + 1 M).  An explicit environment
# variable wins in both cases (the engine variables are density cache limits, as before).
SIGMA_FRACTION = 0.5
SIGMA_PART = SIGMA_FRACTION / 4
TRANSIENT_CAP_BYTES = float(os.environ.get("XR_TRANSIENT_CAP_BYTES") or 2e9)
def _env_bytes(name):
    return float(os.environ[name]) if os.environ.get(name) else None
OPEN_CHUNK_BYTES = _env_bytes("XR_SIGMA_CHUNK_BYTES") or 4e9         # ket-side bytes of one open contraction
V_CACHE_BYTES = _env_bytes("XR_SIGMA_CACHE_BYTES") or 4e9            # cached v_b vectors
EXT_CACHE_BYTES = _env_bytes("XR_SIGMA_EXT_CACHE_BYTES") or 8e9      # density cache of the extended engine
# the cache of the open-index route (_rest: short densities and the pieces of the factorization), least recently used
# dropped above its limit (SIGMA_PART of the budget, else REST_CACHE_BYTES).  Before, it was only cleared at 4096
# entries: the triplet [Fe(tpy)(CN)3]- K=1 (A sectors up to 287 states) grew by tens of GB within one weak block, and its
# keys (id of the vectors) are never requested again after the block (released by the bridge, clear_rest)
REST_CACHE_BYTES = _env_bytes("XR_SIGMA_REST_BYTES") or 4e9
REST_STATS = {"hits": 0, "stored": 0, "dropped": 0, "GB stored": 0.0}
import atexit
atexit.register(lambda: REST_STATS["stored"] and print(f"SIGMA OPEN-INDEX CACHE at exit: {REST_STATS['stored']} stored "
                                                      f"({REST_STATS['GB stored']:.2f} GB), {REST_STATS['hits']} hits, "
                                                      f"{REST_STATS['dropped']} dropped", flush=True))
# the commutator term of cccaaa from the explicit ccaa density (restr_ca 1) of the sector pair and a GEMM, instead of
# hummr's kernel with the free axis X of U (naphthalene XR[2]: 57 s with the kernel)
COMM_EXPLICIT = os.environ.get("XR_SIGMA_COMM_EXPLICIT", "1") == "1"
# the monomer two-body matrix (ccaa#pqrs_Vpqrs, diagram v0000) by open contractions as well
MONOMER = os.environ.get("XR_SIGMA_MONOMER", "1") == "1"
# V on three slots of a string (its fourth index free, e.g. cccaa#pXXsr_Vp#rs of XR[2]) by the factorization of
# recouple.py; J_ENGINES: the hummr engines with the intermediate sectors kept at a time
OPEN3 = os.environ.get("XR_SIGMA_OPEN3", "1") == "1"
OPEN3_MIN_OPS = int(os.environ.get("XR_SIGMA_OPEN3_MIN_OPS", 5))       # (the 4-index ones: explicit, cheap)
# the order of the two groups: "left" (V group on the bra side, contraction terms if needed) or "auto" (fewer
# contraction terms first)
OPEN3_ORDER = os.environ.get("XR_SIGMA_OPEN3_ORDER", "left")
# the open contractions of the V group: "trial" (hummr's general mode for one trial state, the free indices as its
# outputs; anthracene 267 s vs 392 s), "diag" (one call per free index, all trial states) or "general" (all at once)
# the sigma vectors of the V group per chunk of trial states: "batch" (default) one open contraction in hummr's batched
# diagonal mode (W's free axis e as columns shared by all trial states; builds without it: "trial"), "trial" one call per
# trial state (the former default), "diag" one call per column e, "block" one call with a block-diagonal T
OPEN3_MODE = os.environ.get("XR_SIGMA_OPEN3_MODE", "batch")
_BATCHED_OK = [True]
J_ENGINES = int(os.environ.get("XR_SIGMA_J_ENGINES", 8))
J_CACHE_BYTES = _env_bytes("XR_SIGMA_J_CACHE_BYTES") or 1e9           # density cache of each J engine
# XR_SIGMA_DROP_OPEN=1: the engines of the open contractions of _v_vectors dropped after each call (the bra states are
# the fixed fragment states, so they can recur with other W: a memory/time trade-off, off by default)
SIGMA_DROP_OPEN = os.environ.get("XR_SIGMA_DROP_OPEN", "0") == "1"

# name -> (remaining operator string (n_c, n_a), its restr_ca, the extension of the bra sector)
TYPES = {"ccaaa": ((0, 1), 0, "a"), "ccaaaa": ((0, 2), 0, "aa"), "cccaaa": ((1, 1), 0, "ca")}

BY_TYPE = {}     # (name, number of free slots) -> [calls, s]

# Chunks of the open contractions by measured bytes (as EmbeddedHamiltonian._open): hummr's engine of an open
# contraction holds a transient proportional to the number of trial vectors (its sparse sides), which the a priori
# estimates of the callers (8 n^2 dim per vector and the like) can miss by far.  The first call per (engine, kind)
# runs a probe chunk of OPEN_PROBE vectors and reads hummr's last_open_info (engine bytes, trial vectors); the chunks
# then follow the larger of the estimate and the measured bytes per vector (an older hummr without it: the estimate).
# XR_SIGMA_MEASURED=0: the estimates only.  All-zero trial vectors are left out (zero columns; XR_SIGMA_DROP_ZERO=0:
# kept).
OPEN_MEASURED = os.environ.get("XR_SIGMA_MEASURED", "1") != "0"
OPEN_DROP_ZERO = os.environ.get("XR_SIGMA_DROP_ZERO", "1") != "0"
OPEN_PROBE = 2
_OPEN_PER_VEC = {}    # (id(engine), kind) -> measured bytes per trial vector


def _measured_per_vec(engine):
    """engine bytes per trial vector of hummr's last open contraction (None without last_open_info)"""
    info = getattr(engine, "last_open_info", None)
    if not OPEN_MEASURED or info is None:
        return None
    v = info()
    if len(v) < 2 or v[1] <= 0:
        return None
    return float(v[0]) / float(v[1])


def open_chunks(engine, kind, n, budget, estimate_per_vec):
    """generator of the chunk sizes over n trial vectors within budget bytes: per vector the larger of the estimate
    and the bytes hummr measured for this (engine, kind); without a measurement the first chunk is a probe of
    OPEN_PROBE vectors, measured after it (the caller runs its contraction between the steps)"""
    key = (id(engine), kind)
    done = 0
    while done < n:
        per = max(estimate_per_vec, _OPEN_PER_VEC.get(key, 0.0), 1.0)
        probe = OPEN_MEASURED and key not in _OPEN_PER_VEC and hasattr(engine, "last_open_info")
        size = min(n - done, OPEN_PROBE if probe else max(1, int(budget // per)))
        yield done, done + size
        if probe:
            m = _measured_per_vec(engine)
            if m is not None:
                _OPEN_PER_VEC[key] = m
        done += size


def nonzero_vectors(vectors):
    """the indices of the vectors that are not all zero (all of them with XR_SIGMA_DROP_ZERO=0)"""
    if not OPEN_DROP_ZERO:
        return list(range(len(vectors)))
    return [i for i, v in enumerate(vectors) if np.any(v)]
STATS = {"calls": 0, "s_open": 0.0, "s_dens": 0.0, "s_comm": 0.0, "s_setup": 0.0, "n_open": 0, "n_open3": 0,
         "s_open3": 0.0, "v_sets": 0, "v_trials": 0, "v_cols": 0, "v_dim": 0}


def _remove(cfgs):
    out = set()
    for s in cfgs:
        for i, ch in enumerate(s):
            if ch != "0":
                out.add(s[:i] + ("1" if ch == "2" else "0") + s[i + 1:])
    return out


def _add(cfgs):
    out = set()
    for s in cfgs:
        for i, ch in enumerate(s):
            if ch != "2":
                out.add(s[:i] + ("2" if ch == "1" else "1") + s[i + 1:])
    return out


def _fits(cfg, mult):
    nue = cfg.count("1")
    return nue >= mult - 1 and (nue - (mult - 1)) % 2 == 0


def extended_spaces(layout, kinds):
    """
    {chg: {mult: CFGs}}: the selected CFGs of every sector (layout of the fragment) and, as a bra sector, those
    reachable from the ket sectors by the remaining operators of kinds ('a': one electron removed from charge chg-1,
    'aa': two from chg-2, 'ca': a single excitation within chg, multiplicities within reach of the spin coupling)
    """
    cfgs = {(chg, mult): {c for c, _, _ in entries} for chg, by_mult in layout.items() for mult, entries in by_mult.items()}
    ext = {sec: set(v) for sec, v in cfgs.items()}
    for (chg_b, mult_b) in cfgs:
        for (chg_k, mult_k), ket in cfgs.items():
            dm = abs(mult_b - mult_k)
            if "a" in kinds and chg_b == chg_k + 1 and dm == 1:
                reach = _remove(ket)
            elif "aa" in kinds and chg_b == chg_k + 2 and dm in (0, 2):
                reach = _remove(_remove(ket))
            elif "ca" in kinds and chg_b == chg_k and dm <= 2:
                reach = _add(_remove(ket))
            else:
                continue
            ext[(chg_b, mult_b)] |= {c for c in reach if _fits(c, mult_b)}
    out = {}
    for (chg, mult), v in ext.items():
        out.setdefault(chg, {})[mult] = sorted(v)
    return out


class SigmaRoute:
    """the sigma route of one provider (StreamedDensities); the extended engine is shared by the providers of a fragment"""

    def __init__(self, provider):
        self.p = provider
        self._v = {}            # (bra sector, swapped, W key) -> list of v_b (extended layout)
        self._v_bytes = 0
        self._emb = {}          # (sector, swapped / "bra"/"ket", id) -> embedded vectors
        self._v3, self._v3_bytes = {}, 0     # open-index route: sigma vectors of the V group (LRU)
        self._rest = OrderedDict()   # open-index route: short densities and the pieces of the factorization (LRU)
        self._rest_bytes = 0

    # ---------------------------------------------------------------------------------------- memory limits
    def _limit(self, env, fraction, default):
        if _env_bytes(env) is not None:
            return _env_bytes(env)
        M = self.p.memory_budget
        return default if M is None else fraction * M

    @property
    def _open_chunk(self):
        return min(self._limit("XR_SIGMA_CHUNK_BYTES", SIGMA_PART, OPEN_CHUNK_BYTES), TRANSIENT_CAP_BYTES) \
            if _env_bytes("XR_SIGMA_CHUNK_BYTES") is None else _env_bytes("XR_SIGMA_CHUNK_BYTES")

    @property
    def _v_cache(self):
        """bytes of _v and _v3 together"""
        return self._limit("XR_SIGMA_CACHE_BYTES", SIGMA_PART, V_CACHE_BYTES)

    @property
    def _ext_cache(self):
        """density cache limit of the extended engine (half of its share; the op lists follow the limit)"""
        return self._limit("XR_SIGMA_EXT_CACHE_BYTES", SIGMA_PART / 2, EXT_CACHE_BYTES)

    @property
    def _j_cache(self):
        """density cache limit of every J engine (half of its share of SIGMA_PART / J_ENGINES)"""
        return self._limit("XR_SIGMA_J_CACHE_BYTES", SIGMA_PART / (2 * J_ENGINES), J_CACHE_BYTES)

    @property
    def _rest_cache(self):
        return self._limit("XR_SIGMA_REST_BYTES", SIGMA_PART, REST_CACHE_BYTES)

    def _rest_get(self, key):
        value = self._rest.get(key)
        if value is not None:
            self._rest.move_to_end(key)
            REST_STATS["hits"] += 1
        return value

    def _rest_put(self, key, value):
        """value (a dict of arrays) cached under key within _rest_cache (least recently used dropped); returns value"""
        nbytes = sum(np.asarray(v).nbytes for v in value.values())
        self._rest[key] = (value, nbytes)
        self._rest_bytes += nbytes
        REST_STATS["stored"] += 1
        REST_STATS["GB stored"] += nbytes / 1e9
        while self._rest and self._rest_bytes > self._rest_cache:
            _, (_, nb) = self._rest.popitem(last=False)
            self._rest_bytes -= nb
            REST_STATS["dropped"] += 1
        return value

    def clear_rest(self):
        """drops the open-index cache (bytes freed)"""
        n = self._rest_bytes
        self._rest.clear()
        self._rest_bytes = 0
        return n

    def apply_limits(self):
        """the current limits on the existing extended and J engines of the fragment and on the v_b caches (after a
        change of provider.memory_budget, e.g. bridge_parallel.scale_budgets in a worker)"""
        frag = self.p.fragment
        for store, limit in (("_sigma_ext", self._ext_cache), ("_sigma_j", self._j_cache)):
            for entry in frag.__dict__.get(store, {}).values():
                if entry[0] is not frag:    # (complete spaces: the fragment's own engine, limited by the provider)
                    entry[0]._engine.set_density_cache_limit(int(limit))
        if self._v_bytes + self._v3_bytes > self._v_cache:
            self._v.clear(); self._v3.clear()
            self._v_bytes = self._v3_bytes = 0

    def _keep_v(self, key, value):
        """_v[key] = value within _v_cache (shared with _v3; the whole _v is dropped when full, as before)"""
        nbytes = sum(v.nbytes for v in value) if isinstance(value, list) else value.nbytes
        if self._v_bytes + self._v3_bytes + nbytes > self._v_cache:
            self._v.clear()
            self._v_bytes = 0
        self._v[key] = value
        self._v_bytes += nbytes

    # --------------------------------------------------------------------------------------------------------
    def match(self, name, channel, orb_labels, operands):
        """
        (W, free slots, free labels of W) or None if the contraction is not of these kinds: W on the canonical slots
        (c_1, c_2, a_1, a_2) for V on the two rank-0 pairs, or on the three V slots (slot order) and its free axis
        """
        if not SIGMA_ROUTE or len(operands) != 1:
            return None
        spec = self._match_pairs(name, channel, orb_labels, operands) if channel[3] == 2 else None
        return spec if spec is not None else self._match_open(name, orb_labels, operands)

    def _match_pairs(self, name, channel, orb_labels, operands):
        if name == "ccaa":
            # the fragment's own two-body matrix <b|O(W)|k> (v0000, all four slots contracted): v_b . k in the
            # selected space of the sector (no extension), instead of the explicit ccaa density of the sector pair
            tensor, t_labels = operands[0]
            if not MONOMER or channel[2] != 0 or np.ndim(tensor) != 4 or any(isinstance(l, int) for l in orb_labels) \
                    or sorted(map(str, orb_labels)) != sorted(map(str, t_labels)) or len(set(t_labels)) != 4:
                return None
            t_labels = list(t_labels)
            W = np.ascontiguousarray(np.transpose(np.asarray(tensor, dtype=float), [t_labels.index(l) for l in orb_labels]))
            return W, [], []
        if name not in TYPES:
            return None
        tensor, t_labels = operands[0]
        t_labels = list(t_labels)
        n_c = name.count("c")
        pair_slots = [0, 1, n_c, n_c + 1]
        pair_labels = [orb_labels[s] for s in pair_slots]
        if np.ndim(tensor) != 4 or len(set(t_labels)) != 4 or sorted(map(str, pair_labels)) != sorted(map(str, t_labels)):
            return None
        if any(isinstance(l, int) for l in pair_labels):
            return None
        free = [s for s in range(len(orb_labels)) if s not in pair_slots]
        if not all(isinstance(orb_labels[s], int) for s in free) or len({orb_labels[s] for s in free}) != len(free):
            return None
        W = np.ascontiguousarray(np.transpose(np.asarray(tensor, dtype=float), [t_labels.index(l) for l in pair_labels]))
        return W, free, []

    # --------------------------------------------------------------------------------------------------------
    def _engine(self, kind):
        """
        the hummr engine with the selected spaces extended by the CFGs the remaining operators of kind ('a', 'aa',
        'ca') reach from the kets, one per kind and fragment (one engine for all kinds made the XR[1]-type ccaaa terms
        of an XR[2] run work in the 'aa'/'ca' extensions, 7x larger for anthracene, 75 GB in XR[1])
        """
        frag = self.p.fragment
        engines = frag.__dict__.setdefault("_sigma_ext", {})
        if kind in engines:
            return engines[kind]
        if not getattr(frag, "selected", False):
            # complete spaces: nothing to extend, the fragment's own engine (its cache limit stays the provider's)
            engines[kind] = (frag, self._identity(frag))
            return engines[kind]
        from hummr_dens.pybind_interface import HummrXRFragment
        t0 = time.time()
        layout = frag.csf_layout()
        spaces = extended_spaces(layout, {kind})
        eng = HummrXRFragment(xr_level=frag.xr_level, omp_threads=frag.omp_threads)
        eng.initialize(frag.input_file)
        eng.set_selected_cfgs(spaces)
        eng._engine.get_states({chg: {mult: 0 for mult in by_mult} for chg, by_mult in spaces.items()}, frag.xr_level)
        # (its density engines: the open contractions of the bra states, little reuse; anthracene XR[1] peaked at 87 GB
        #  with half the memory budget for them)
        eng._engine.set_density_cache_limit(int(self._ext_cache))
        ext_layout = eng.csf_layout()
        # embedding maps: original CSF positions -> extended positions, per sector
        maps = {}
        for chg, by_mult in layout.items():
            for mult, entries in by_mult.items():
                pos = {c: (p0, n) for c, p0, n in ext_layout[chg][mult]}
                src, dst = [], []
                for c, p0, n in entries:
                    q0, m = pos[c]
                    if m != n:
                        raise RuntimeError(f"sigma route: CFG {c} has {n} CSFs in the selected and {m} in the extended space")
                    src.append(np.arange(p0, p0 + n))
                    dst.append(np.arange(q0, q0 + n))
                dim = sum(n for _, _, n in ext_layout[chg][mult])
                maps[(chg, mult)] = (np.concatenate(src), np.concatenate(dst), dim)
        sizes = {(chg, mult): (len(layout[chg][mult]), len(spaces[chg][mult]), maps[(chg, mult)][2])
                 for chg in layout for mult in layout[chg]}
        engines[kind] = (eng, maps)
        STATS["s_setup"] += time.time() - t0
        if TIMINGS:
            print(f"sigma route: extended spaces {kind!r} (sector: selected CFGs, extended CFGs, extended CSFs) {sizes}, "
                  f"setup {time.time() - t0:.1f} s", flush=True)
        return engines[kind]

    def _embedded(self, kind, sector, vecs):
        key = (kind, sector, id(vecs))
        if key not in self._emb:
            _, maps = self._engine(kind)
            self._emb[key] = self._embed_in(maps, sector, vecs)
        return self._emb[key]

    def _v_vectors(self, kind, bra_sector, swapped, W, bra_vecs):
        """v_b = <b|O(W) over the extended bra sector of the engine of kind (open contraction on the ket side)"""
        # (the same states for swapped and not swapped, e.g. bra = ket, and the transposed V of the swapped
        #  requests, equal up to rounding, share their vectors)
        key = (kind, bra_sector, id(bra_vecs), W.shape, hash(np.round(W, 12).tobytes()))
        if key in self._v:
            return self._v[key]
        eng, maps = self._engine(kind)
        b_ext = self._embedded(kind, bra_sector, bra_vecs)
        dim = maps[bra_sector][2]
        n = W.shape[0]
        # (engine bytes per bra state ~ 2 x 8 n^2 dim: anthracene with 1 x 8 n^2 dim, i.e. 2-3 states per call in
        #  the 0.9 M CSF sectors, peaked at 87 GB instead of ~60 GB; with the shared op lists (hummr) one state per
        #  call costs little)
        per_vec = 8.0 * n * n * dim * 2
        t0 = time.time()
        chg, mult = bra_sector
        nz = nonzero_vectors(b_ext)
        vs = [None] * len(b_ext)
        nzs = set(nz)
        for i in range(len(b_ext)):
            if i not in nzs:
                vs[i] = np.zeros(dim)
        trial = [b_ext[i] for i in nz]
        for i0, i1 in open_chunks(eng._engine, ("v", kind, bra_sector, n), len(trial), self._open_chunk, per_vec):
            sig = np.asarray(eng._engine.contract_density_open(2, 2, 2, chg, mult, chg, mult, trial[i0:i1], False,
                                                               0, [0, 0, 0, 0], True, W))
            for j in range(sig.shape[1]):
                vs[nz[i0 + j]] = np.ascontiguousarray(sig[:, j])
            STATS["n_open"] += 1
        if SIGMA_DROP_OPEN and hasattr(eng._engine, "drop_open_engines"):
            eng._engine.drop_open_engines()
        STATS["s_open"] += time.time() - t0
        self._keep_v(key, vs)
        return vs

    # --------------------------------------------------------------------------------------------------------
    def compute(self, name, chg_pair, channel, W, free, bra_vecs, ket_vecs, swapped):
        """raw (stretched, hummr's convention) result (bra, ket, free slots in slot order)"""
        STATS["calls"] += 1
        if len(free) == len(name) - 3:           # V on three slots, its fourth axis free (_match_open)
            return self._open_index(name, chg_pair, channel, W, free, bra_vecs, ket_vecs, swapped)
        if name == "ccaa" and not free:
            return self._monomer(chg_pair, channel, W, bra_vecs, ket_vecs, swapped)
        bra_sector, ket_sector = (chg_pair[0], channel[0]), (chg_pair[1], channel[1])
        (n_c_r, n_a_r), restr_r, kind = TYPES[name]
        eng, _ = self._engine(kind)
        k2s, K2s = channel[4]
        path_r = (tuple(k2s[2:]), tuple(K2s[2:]))
        v = self._v_vectors(kind, bra_sector, swapped, W, bra_vecs)
        k_ext = self._embedded(kind, ket_sector, ket_vecs)
        t0 = time.time()
        dens = eng.density_sector(n_c_r, n_a_r, restr_r, bra_sector, ket_sector, v, k_ext)
        key = (channel[0], channel[1], channel[2], restr_r, path_r)
        if key not in dens:
            raise KeyError(f"sigma route: channel {key} missing in {list(dens)}")
        result = np.array(dens[key], dtype=float)
        STATS["s_dens"] += time.time() - t0
        if name == "cccaaa":
            # - sum_pqs U^X_pqs D_qpsY,  U^X_pqs = W_pqXs + W_qpsX on the axes (q, p, s, X)
            t0 = time.time()
            k3 = k2s[2]
            T4 = np.ascontiguousarray(oe.contract("pqxs->qpsx", W) + W)
            ch = (channel[0], channel[1], channel[2], 1, ((0, k3), (0, k3)))
            # (one channel of that density has n_b n_k n^4 elements, not bounded by the budget otherwise: the provider's
            #  LRU cache keeps at least one entry; Be2 cc-pVTZ 3.0 A K2, weak sectors of 58 states: 19 GB per channel,
            #  the out-of-memory kill at the 100 GB cap; the kernel route instead if it exceeds a transient chunk)
            n_orb = T4.shape[0]
            explicit_bytes = 8.0 * len(bra_vecs) * len(ket_vecs) * n_orb ** 4
            if COMM_EXPLICIT and explicit_bytes <= self.p._transient_bytes():
                STATS["comm_explicit"] = STATS.get("comm_explicit", 0) + 1
                # the explicit ccaa density of the sector pair (CG convention, the provider's LRU cache: one build serves
                # all channels and calls), back to stretched elements (the same CG factor as the cccaaa channel)
                D = self.p._native("ccaa", 1, bra_sector, ket_sector, swapped)[ch]       # (b, k, q, p, s, Y)
                R = np.tensordot(D, T4, axes=([2, 3, 4], [0, 1, 2]))                       # (b, k, Y, X)
                R *= self.p._cg_factor(ch)
            else:
                STATS["comm_kernel"] = STATS.get("comm_kernel", 0) + 1
                R = np.asarray(self.p.fragment.contract_density_sector(2, 2, 1, bra_sector, ket_sector, bra_vecs,
                                                                       ket_vecs, ch, [0, 1, 2, -1], T4, None))
            result -= np.transpose(R, (0, 1, 3, 2))
            STATS["s_comm"] += time.time() - t0
        return result


    # --------------------------------------------------------------------------------------------------------
    # V on three slots (its fourth axis free): the factorization of recouple.py
    # --------------------------------------------------------------------------------------------------------
    def _match_open(self, name, orb_labels, operands):
        """(W (the V slots in slot order, then the free axis), free slots, [free label of the tensor]) or None"""
        if not OPEN3 or len(name) < OPEN3_MIN_OPS or name.count("c") > name.count("a"):
            return None
        tensor, t_labels = operands[0]
        t_labels = list(t_labels)
        if np.ndim(tensor) != 4 or len(set(map(str, t_labels))) != 4:
            return None
        letters = [l for l in t_labels if not isinstance(l, int)]
        t_free = [l for l in t_labels if isinstance(l, int)]
        if len(letters) != 3 or len(t_free) != 1:
            return None
        vslots = [s for s, l in enumerate(orb_labels) if not isinstance(l, int)]
        if len(vslots) != 3 or sorted(map(str, (orb_labels[s] for s in vslots))) != sorted(map(str, letters)):
            return None
        free = [s for s in range(len(orb_labels)) if s not in vslots]
        free_labels = [orb_labels[s] for s in free]
        if len(free) > 2 or len(set(free_labels)) != len(free) or t_free[0] in free_labels:
            return None
        W = np.ascontiguousarray(np.transpose(np.asarray(tensor, dtype=float),
                                              [t_labels.index(orb_labels[s]) for s in vslots] + [t_labels.index(t_free[0])]))
        return W, free, t_free

    def _j_engine(self, chg_J, seq, chg_src):
        """
        hummr engine with the selected spaces of all sectors and, at charge chg_J, the CFGs reached from the CFGs of
        the sectors of charge chg_src by the operator kinds seq (in the order of application), joined with the
        selected ones, for all multiplicities they support: (engine, embedding maps, J multiplicities)
        """
        frag = self.p.fragment
        cache = frag.__dict__.setdefault("_sigma_j", {})
        key = (chg_J, tuple(seq), chg_src)
        if key in cache:
            cache[key] = cache.pop(key)          # (LRU order)
            return cache[key]
        while len(cache) >= J_ENGINES:
            old = next(iter(cache))
            del cache[old]
        from hummr_dens.pybind_interface import HummrXRFragment
        t0 = time.time()
        layout = frag.csf_layout()
        if not getattr(frag, "selected", False):
            # complete spaces: the fragment's own engine, if it has every multiplicity of charge chg_J (hummr then
            # has their complete spaces, which contain whatever the operators reach); otherwise the generic engine
            # below (complete CFG lists)
            j_mults = [m for m in frag.multiplicities(chg_J) if m in layout.get(chg_J, {})]
            if j_mults and len(j_mults) == len(frag.multiplicities(chg_J)):
                cache[key] = (frag, self._identity(frag), j_mults)
                return cache[key]
        spaces = {(chg, mult): {c for c, _, _ in entries} for chg, by_mult in layout.items() for mult, entries in by_mult.items()}
        src = set()
        for (chg, mult), cfgs in spaces.items():
            if chg == chg_src:
                src |= cfgs
        reach = set(src)
        for k in seq:
            reach = _add(reach) if k == "c" else _remove(reach)
        mults = sorted({m for m in frag.multiplicities(chg_J)})
        j_mults = []
        for m in mults:
            cfgs = {c for c in reach if _fits(c, m)}
            if cfgs:
                spaces.setdefault((chg_J, m), set()).update(cfgs)
                j_mults.append(m)
        sel = {}
        for (chg, mult), cfgs in spaces.items():
            sel.setdefault(chg, {})[mult] = sorted(cfgs)
        eng = HummrXRFragment(xr_level=frag.xr_level, omp_threads=frag.omp_threads)
        eng.initialize(frag.input_file)
        eng.set_selected_cfgs(sel)
        eng._engine.get_states({chg: {mult: 0 for mult in by_mult} for chg, by_mult in sel.items()}, frag.xr_level)
        eng._engine.set_density_cache_limit(int(self._j_cache))
        ext_layout = eng.csf_layout()
        maps = {}
        for chg, by_mult in layout.items():
            for mult, entries in by_mult.items():
                pos = {c: (p0, n) for c, p0, n in ext_layout[chg][mult]}
                src_i, dst_i = [], []
                for c, p0, n in entries:
                    q0, m = pos[c]
                    src_i.append(np.arange(p0, p0 + n))
                    dst_i.append(np.arange(q0, q0 + n))
                maps[(chg, mult)] = (np.concatenate(src_i), np.concatenate(dst_i),
                                     sum(n for _, _, n in ext_layout[chg][mult]))
        for m in j_mults:
            maps.setdefault((chg_J, m), (None, None, sum(n for _, _, n in ext_layout[chg_J][m])))
        cache[key] = (eng, maps, j_mults)
        STATS["s_setup"] += time.time() - t0
        if TIMINGS:
            print(f"sigma route (open index): J engine charge {chg_J} from charge {chg_src} by {''.join(seq)}: "
                  f"CSFs {[(m, maps[(chg_J, m)][2]) for m in j_mults]}, setup {time.time() - t0:.1f} s", flush=True)
        return cache[key]

    @staticmethod
    def _identity(frag):
        """embedding maps of a complete fragment onto its own engine: {(chg, mult): (src, dst, dim)}, src = dst"""
        maps = {}
        for chg, by_mult in frag.csf_layout().items():
            for mult, entries in by_mult.items():
                idx = np.arange(sum(n for _, _, n in entries))
                maps[(chg, mult)] = (idx, idx, len(idx))
        return maps

    @staticmethod
    def _embed_in(maps, sector, vecs):
        src, dst, dim = maps[sector]
        out = []
        for v in vecs:
            e = np.zeros(dim)
            e[dst] = np.asarray(v)[src]
            out.append(e)
        return out

    def _rest_density(self, nc, na, adjoint, bra_sector, ket_sector, bra_vecs, ket_vecs, swapped):
        """the stretched densities of a short string between b and k (fragment's own engine), all channels, cached"""
        key = ("rest", nc, na, adjoint, bra_sector, ket_sector, id(bra_vecs), id(ket_vecs))
        hit = self._rest_get(key)
        if hit is not None:
            return hit[0]
        frag = self.p.fragment
        if not adjoint:
            d = frag.density_sector(nc, na, 0, bra_sector, ket_sector, bra_vecs, ket_vecs)
            value = {ch: np.asarray(v) for ch, v in d.items()}
        else:
            d = frag.density_sector(nc, na, 0, ket_sector, bra_sector, ket_vecs, bra_vecs)
            value = {(ch[1], ch[0]) + tuple(ch[2:]): np.swapaxes(np.asarray(v), 0, 1) for ch, v in d.items()}
        return self._rest_put(key, value)

    def _open_index(self, name, chg_pair, channel, W, free, bra_vecs, ket_vecs, swapped):
        """
        sum_V W(V slots, e) <b|T^ch|k> (raw, stretched: (bra, ket, free slots in slot order, e)) by the factorization
        of the channel into the V group and the free group (recouple.factorize): the V group as open contractions
        (sigma vectors over the intermediate sector J, one per state and free index e), summed over its channels with
        the factorization coefficients, the free group as one density call per J multiplicity between these and the
        other states, plus the contraction terms (short explicit densities)
        """
        t_all = time.time()
        n_c, n_a = name.count("c"), name.count("a")
        kinds = ["c"] * n_c + ["a"] * n_a
        vs = tuple(s for s in range(n_c + n_a) if s not in free)
        xs = tuple(free)
        mb, mk, rank2 = channel[0], channel[1], channel[2]
        path = (tuple(channel[4][0]), tuple(channel[4][1]))
        bra_sector, ket_sector = (chg_pair[0], mb), (chg_pair[1], mk)
        n = W.shape[-1]
        # the order of the two groups (V group left: the free group's operators applied to the ket give J)
        options = sorted([(rc.n_contractions(n_c, vs, xs), 0, vs, xs, 1), (rc.n_contractions(n_c, xs, vs), 1, xs, vs, 2)])
        _, _, g1, g2, vgroup = options[0] if OPEN3_ORDER == "auto" else (0, 0, vs, xs, 1)
        can = lambda g: sorted(g, key=lambda s: (0 if kinds[s] == "c" else 1, s))
        if vgroup == 1:
            seq = [kinds[s] for s in reversed(can(g2))]
            chg_J = ket_sector[0] + sum(1 if kinds[s] == "a" else -1 for s in g2)
            chg_src = ket_sector[0]
        else:
            seq = ["a" if kinds[s] == "c" else "c" for s in can(g1)]
            chg_J = bra_sector[0] - sum(1 if kinds[s] == "a" else -1 for s in g1)
            chg_src = bra_sector[0]
        eng, maps, j_mults = self._j_engine(chg_J, seq, chg_src)
        prods, contr = rc.factorize(n_c, n_a, path, rank2, mb, mk, tuple(g1), tuple(g2), tuple(j_mults))
        nb, nk = len(bra_vecs), len(ket_vecs)
        # (the free axis of W may be compressed, e.g. pair-basis V: its own size n; the free slots have n_act)
        result = np.zeros((nb, nk) + (W.shape[0],) * len(xs) + (n,))
        whash = hash(np.round(W, 12).tobytes())
        # the products grouped by (mJ, XV): one set of sigma vectors and one density call of the free group's type per
        # group, for all channels of the sector pair (cached)
        groups = {}
        for (mJ, X1, X2), F in prods.items():
            XV, XX = (X1, X2) if vgroup == 1 else (X2, X1)
            groups.setdefault((mJ, XV), []).append((XX, F))
        for (mJ, XV), items in sorted(groups.items()):
            XXtype = items[0][0][:3]
            dkey = ("pieces", vgroup, bra_sector, ket_sector, id(bra_vecs), id(ket_vecs), chg_J, tuple(seq), chg_src, mJ,
                    XV, XXtype, whash)
            hit = self._rest_get(dkey)
            if hit is not None:
                dens = hit[0]
            else:
                dens = self._rest_put(dkey, self._open_pieces(eng, maps, vgroup, (chg_J, mJ), XV, XXtype, W, vs, bra_sector,
                                                     ket_sector, bra_vecs, ket_vecs, vkey=("v", vgroup, chg_J, tuple(seq),
                                                                                          chg_src, mJ, XV, whash)))
            for XX, F in items:
                adj2, nc2, na2, sl2, r2, p2 = XX
                if vgroup == 1:
                    chk = (mJ, mk, r2, 0, p2) if not adj2 else (mk, mJ, r2, 0, p2)
                else:
                    chk = (mb, mJ, r2, 0, p2) if not adj2 else (mJ, mb, r2, 0, p2)
                if chk not in dens:
                    continue
                A = dens[chk]                         # (b, k, e, free group slots in the order sl2)
                result += F * np.transpose(A, [0, 1] + [3 + list(sl2).index(s) for s in xs] + [2])
        t0 = time.time()
        let = "pqrstuvw"
        for (deltas, X), F in contr.items():
            adj, ncr, nar, slr, rr, pr = X
            d = self._rest_density(ncr, nar, adj, bra_sector, ket_sector, bra_vecs, ket_vecs, swapped)
            chk = (mb, mk, rr, 0, pr)
            if chk not in d:
                continue
            lab = {s: let[s] for s in range(n_c + n_a)}
            for x, y in deltas:
                lab[y] = lab[x]
            sub = ("BK" + "".join(lab[s] for s in slr) + "," + "".join(lab[s] for s in vs) + "e->BK"
                   + "".join(lab[s] for s in xs) + "e")
            result += F * oe.contract(sub, d[chk], W, optimize=True)
        STATS["s_comm"] += time.time() - t0
        STATS["n_open3"] += 1
        STATS["s_open3"] += time.time() - t_all
        bt = BY_TYPE.setdefault((name, len(xs), vgroup), [0, 0.0])
        bt[0] += 1
        bt[1] += time.time() - t_all
        return result

    def _v_open(self, eng, maps, vgroup, J, XV, W, vs, trial_sector, trial_states, i0, i1, key, cache):
        """
        the sigma vectors of the V group (channel XV) for the trial states i0:i1: (dim_J, (trial, e)) with
        sum_V W(.., e) <b|XV|J> (vgroup 1, trial = bra) or sum_V W(.., e) <J|XV|k> (vgroup 2, trial = ket)
        """
        if key in self._v3:
            self._v3[key] = self._v3.pop(key)            # (LRU order)
            return self._v3[key]
        adjV, ncV, naV, slV, rV, pV = XV
        n = W.shape[-1]
        Wt = np.transpose(W, [list(vs).index(s) for s in slV] + [len(vs)])
        pflat = list(pV[0]) + list(pV[1])
        tr = self._embed_in(maps, trial_sector, trial_states[i0:i1])
        m = len(tr)
        if vgroup == 1:
            # <b|XV|J>: XV between (b, J), or the adjoint channel between (J, b)
            args = (trial_sector, J, False) if not adjV else (J, trial_sector, True)
        else:
            # <J|XV|k>
            args = (J, trial_sector, True) if not adjV else (trial_sector, J, False)
        (s1, s2, open_bra) = args
        t0 = time.time()
        out = np.empty((maps[J][2], m, n))
        mode = OPEN3_MODE
        if mode == "batch" and _BATCHED_OK[0]:
            try:
                sig = eng._engine.contract_density_open(ncV, naV, 0, s1[0], s1[1], s2[0], s2[1], tr, open_bra, rV, pflat,
                                                        True, np.ascontiguousarray(Wt))
                out[:] = np.asarray(sig).reshape(out.shape)
                STATS["n_open"] += 1
            except ValueError as err:
                _BATCHED_OK[0] = False      # (hummr build without the batched mode)
                print(f"sigma route: no batched open contractions ({err}), one per trial state", flush=True)
                mode = "trial"
        elif mode == "batch":
            mode = "trial"
        if mode == "trial":
            for i in range(m):
                sig = eng._engine.contract_density_open(ncV, naV, 0, s1[0], s1[1], s2[0], s2[1], [tr[i]], open_bra, rV,
                                                        pflat, False, np.ascontiguousarray(Wt[..., None]))
                out[:, i, :] = np.asarray(sig)
                STATS["n_open"] += 1
        elif mode == "diag":
            for e in range(n):
                sig = eng._engine.contract_density_open(ncV, naV, 0, s1[0], s1[1], s2[0], s2[1], tr, open_bra, rV, pflat,
                                                        True, np.ascontiguousarray(Wt[..., e]))
                out[:, :, e] = np.asarray(sig)
                STATS["n_open"] += 1
        elif mode == "block":
            T = np.zeros(Wt.shape[:-1] + (m * n, m))
            for i in range(m):
                T[..., i * n:(i + 1) * n, i] = Wt
            sig = eng._engine.contract_density_open(ncV, naV, 0, s1[0], s1[1], s2[0], s2[1], tr, open_bra, rV, pflat,
                                                    False, T)
            out[:] = np.asarray(sig).reshape(out.shape)
            STATS["n_open"] += 1
        STATS["s_open"] += time.time() - t0
        STATS["v_sets"] += 1; STATS["v_trials"] += m; STATS["v_cols"] += n; STATS["v_dim"] += out.shape[0]
        out = out.reshape(out.shape[0], m * n)
        if cache and out.nbytes <= self._v_cache:
            while self._v3 and self._v_bytes + self._v3_bytes + out.nbytes > self._v_cache:
                self._v3_bytes -= self._v3.pop(next(iter(self._v3))).nbytes
            self._v3[key] = out
            self._v3_bytes += out.nbytes
        return out


    def _open_pieces(self, eng, maps, vgroup, J, XV, XXtype, W, vs, bra_sector, ket_sector, bra_vecs, ket_vecs, vkey):
        """
        {channel of the free group's type: (b, k, e, its slots)}: the sigma vectors of the V group (channel XV) with W,
        then the densities of the free group's type between them and the other states (trial states in chunks)
        """
        adjX, ncX, naX = XXtype
        n = W.shape[-1]
        trial_sector, other_sector = (bra_sector, ket_sector) if vgroup == 1 else (ket_sector, bra_sector)
        trial_states, other_states = (bra_vecs, ket_vecs) if vgroup == 1 else (ket_vecs, bra_vecs)
        other = self._embed_in(maps, other_sector, other_states)
        dim_J = maps[J][2]
        n_t = len(trial_states)
        est = 8.0 * dim_J * n * 3
        # (the open engine holds the trial vectors' sparse sides on top of V and the densities: chunks by measured
        #  bytes, see open_chunks; one chunk over all trial states keeps its V in the cache as before)
        single = OPEN_MEASURED and (id(eng._engine), ("v3", repr(XV), J, n)) in _OPEN_PER_VEC and \
            n_t * max(est, _OPEN_PER_VEC[id(eng._engine), ("v3", repr(XV), J, n)]) <= self._open_chunk
        if not OPEN_MEASURED or not hasattr(eng._engine, "last_open_info"):
            single = n_t * est <= self._open_chunk
        out = {}
        for i0, i1 in open_chunks(eng._engine, ("v3", repr(XV), J, n), n_t, self._open_chunk, est):
            m = i1 - i0
            V = self._v_open(eng, maps, vgroup, J, XV, W, vs, trial_sector, trial_states, i0, i1,
                             vkey + (trial_sector, id(trial_states), i0, i1), single and m == n_t)
            v = [V[:, j] for j in range(V.shape[1])]
            t0 = time.time()
            if vgroup == 1:
                # <v|XX|k> (rows: trial, e)
                if not adjX:
                    d = {ch: np.asarray(a) for ch, a in eng.density_sector(ncX, naX, 0, J, ket_sector, v, other).items()}
                else:
                    d = {ch: np.swapaxes(np.asarray(a), 0, 1)
                         for ch, a in eng.density_sector(ncX, naX, 0, ket_sector, J, other, v).items()}
                for ch, a in d.items():
                    a = a.reshape((m, n) + a.shape[1:])
                    out.setdefault(ch, []).append(np.swapaxes(a, 1, 2))            # (b, k, e, slots)
            else:
                # <b|XX|w> (columns: trial, e)
                if not adjX:
                    d = {ch: np.asarray(a) for ch, a in eng.density_sector(ncX, naX, 0, bra_sector, J, other, v).items()}
                else:
                    d = {ch: np.swapaxes(np.asarray(a), 0, 1)
                         for ch, a in eng.density_sector(ncX, naX, 0, J, bra_sector, v, other).items()}
                for ch, a in d.items():
                    out.setdefault(ch, []).append(a.reshape((a.shape[0], m, n) + a.shape[2:]))   # (b, k, e, slots)
            STATS["s_dens"] += time.time() - t0
            del v, V
        axis = 0 if vgroup == 1 else 1
        return {ch: np.concatenate(parts, axis=axis) for ch, parts in out.items()}

    def _monomer(self, chg_pair, channel, W, bra_vecs, ket_vecs, swapped):
        """<b|O(W)|k> = v_b . k with v_b = <b|O(W) by the fragment's own engine (bra and ket sector the same)"""
        if chg_pair[0] != chg_pair[1] or channel[0] != channel[1]:
            raise ValueError("sigma route: the monomer term needs equal bra and ket sectors")
        t0 = time.time()
        sector = (chg_pair[0], channel[0])
        key = ("own", sector, id(bra_vecs), W.shape, hash(np.round(W, 12).tobytes()))
        if key not in self._v:
            n = W.shape[0]
            dim = len(bra_vecs[0])
            engine = self.p.fragment._engine
            nz = nonzero_vectors(bra_vecs)
            Vfull = np.zeros((dim, len(bra_vecs)))
            trial = [bra_vecs[i] for i in nz]
            for i0, i1 in open_chunks(engine, ("own", sector, n), len(trial), self._open_chunk, 8.0 * n * n * dim * 2):
                sig = np.asarray(engine.contract_density_open(
                    2, 2, 2, sector[0], sector[1], sector[0], sector[1], list(trial[i0:i1]), False, 0,
                    [0, 0, 0, 0], True, W))
                Vfull[:, nz[i0:i1]] = sig
                STATS["n_open"] += 1
            self._keep_v(key, Vfull)    # (CSF, bra; before: not counted)
        V = self._v[key]
        result = V.T @ np.stack([np.asarray(k) for k in ket_vecs], axis=1)
        STATS["s_open"] += time.time() - t0
        return result


def print_stats():
    if STATS["calls"]:
        print("sigma route: {calls} calls ({n_open3} with V on three slots, {s_open3:.1f} s), {n_open} open contractions "
              "{s_open:.1f} s, densities {s_dens:.1f} s, commutator/contraction terms {s_comm:.1f} s, setup {s_setup:.1f} s"
              .format(**STATS), flush=True)
        if STATS["v_sets"]:
            k = STATS["v_sets"]
            print(f"sigma route: {k} V-group sigma sets ({OPEN3_MODE if _BATCHED_OK[0] else 'trial'} mode), on average "
                  f"{STATS['v_trials'] / k:.1f} trial states x {STATS['v_cols'] / k:.1f} columns, {STATS['v_dim'] / k:.0f} CSFs",
                  flush=True)
        for key, (n, t) in sorted(BY_TYPE.items(), key=lambda kv: -kv[1][1]):
            print(f"  sigma route (open index) {key[0]} with {key[1]} free slots, V group {'left' if key[2] == 1 else 'right'}:"
                  f" {n} calls {t:.1f} s", flush=True)
