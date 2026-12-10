#    (C) Copyright 2024 Anthony D. Dutoi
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
import os
from collections import OrderedDict
import numpy
import tensorly
from qode.util.dynamic_array import dynamic_array, cached
from qode.math.tensornet     import evaluate, raw, tl_tensor
from diagrams.build_diagram  import resolve_density
import state_window
from hummr_dens.streamed     import StreamedDensityType
from hummr_dens              import cache_audit

# pre-contracted intermediates with at most this many orbital indices (besides the bra and ket state indices) are
# cached for the lifetime of the precontract object; larger ones (only a few XR[2] dimer terms) are kept in an LRU
# cache of at most LARGE_CACHE_BYTES (shared by all precontract objects), from which XR_term.dimer_matrix releases
# those of a fragment transition once all blocks using it are done (release_intermediates)
MAX_CACHED_ORB_INDICES = 3
LARGE_CACHE_BYTES = 1 << 30

_large = OrderedDict()    # (id(storage), indices) -> (storage, bytes, owner, fragment, transition)
_large_bytes = 0
# the intermediates with at most MAX_CACHED_ORB_INDICES orbital indices are cached as well, but above
# SMALL_UNBOUNDED_BYTES only within SMALL_CACHE_BYTES (least recently used dropped): with many states their three
# orbital indices are not small any more (Be2 cc-pVTZ bridge, weak bases of about 40 states per sector: 0.3 GB each,
# growing without bound to an out-of-memory kill)
SMALL_UNBOUNDED_BYTES = 1 << 20
SMALL_CACHE_BYTES = 1 << 30
_small = OrderedDict()    # (id(storage), indices) -> (storage, bytes, fragment, transition)
_small_bytes = 0
# (fragment, transition) whose cached intermediates are not evicted (pin / unpin): the unchunked fragment of a block
# evaluated in state chunks (XR_term, state_window.py), whose intermediates every chunk requests again
_pinned = set()
PIN_STATS = {"dropped": 0}    # (pinned intermediates dropped beyond _pin_extra)
_unbounded_bytes = 0      # (diagnostics: bytes of the cached intermediates at most SMALL_UNBOUNDED_BYTES, ever stored)
_unbounded_count = 0

def set_small_cache_limit(n_bytes):
    """byte limit of the cached intermediates with few orbital indices above SMALL_UNBOUNDED_BYTES"""
    global SMALL_CACHE_BYTES
    SMALL_CACHE_BYTES = int(n_bytes)
    _trim_small()

def _pin_extra():
    """the bytes the pinned intermediates may hold beyond the cache limits: the transient bytes of a state chunk (the
    estimate of the pinned intermediates can be far too low: Be2 cc-pVTZ 3.0 A K = 2 bridge, 2.5 GB estimated, 29 GB
    pinned); beyond, the pinned ones are dropped as well, least recently used first, and recomputed when requested"""
    return state_window.chunk_bytes() or 0

def _trim_small():
    global _small_bytes
    if _pinned:
        for key in [k for k, (_, _, f, t) in _small.items() if (f, t) not in _pinned]:
            if _small_bytes <= SMALL_CACHE_BYTES:
                break
            storage, n_bytes, _, _ = _small.pop(key)
            storage.pop(key[1], None)
            _small_bytes -= n_bytes
        while _small and _small_bytes > SMALL_CACHE_BYTES + _pin_extra():
            key, (storage, n_bytes, _, _) = _small.popitem(last=False)
            storage.pop(key[1], None)
            _small_bytes -= n_bytes
            PIN_STATS["dropped"] += 1
        return
    while _small and _small_bytes > SMALL_CACHE_BYTES:
        key, (storage, n_bytes, _, _) = _small.popitem(last=False)
        storage.pop(key[1], None)
        _small_bytes -= n_bytes

def set_large_cache_limit(n_bytes):
    """byte limit of the cache of the large intermediates (0: not cached, computed for every diagram call)"""
    global LARGE_CACHE_BYTES
    LARGE_CACHE_BYTES = int(n_bytes)
    _trim_large()

def _remove_large(key):
    global _large_bytes
    storage, n_bytes, _, _, _ = _large.pop(key)
    storage.pop(key[1], None)
    _large_bytes -= n_bytes

def _trim_large():
    if _pinned:
        for key in [k for k, (_, _, _, f, t) in _large.items() if (f, t) not in _pinned]:
            if _large_bytes <= LARGE_CACHE_BYTES:
                break
            _remove_large(key)
        while _large and _large_bytes > LARGE_CACHE_BYTES + _pin_extra():
            _remove_large(next(iter(_large)))
            PIN_STATS["dropped"] += 1
        return
    while _large and _large_bytes > LARGE_CACHE_BYTES:
        _remove_large(next(iter(_large)))

def pin(fragment, transition):
    """keeps the cached intermediates of the density of fragment for transition ((chg_i, mult_i), (chg_j, mult_j))
    beyond the cache limits until unpin"""
    _pinned.add((fragment, transition))

def unpin(fragment, transition):
    _pinned.discard((fragment, transition))
    _trim_large()
    _trim_small()

def release_window(fragment, token):
    """drops the cached intermediates of the density of fragment for the state window token (state_window.Window.token:
    the last element of their indices, see cached_if_small), when the window is done"""
    global _small_bytes
    for key in [k for k, (_, _, _, f, _) in _large.items() if f == fragment and k[1] and k[1][-1] == token]:
        _remove_large(key)
    for key in [k for k, (_, _, f, _) in _small.items() if f == fragment and k[1] and k[1][-1] == token]:
        storage, n_bytes, _, _ = _small.pop(key)
        storage.pop(key[1], None)
        _small_bytes -= n_bytes

def release_large(owner, fragment, transition):
    """drops the large intermediates of the density of fragment for the transition ((chg_i, mult_i), (chg_j, mult_j))"""
    for key in [key for key, (_, _, o, f, t) in _large.items() if o is owner and f == fragment and t == transition]:
        _remove_large(key)

# XR_PRECON_STATS=1: per label, the computed intermediates (calls, recomputations of keys computed before, bytes,
# seconds), printed at exit (diagnostics of the cache policy)
PRECON_STATS = os.environ.get("XR_PRECON_STATS", "") == "1"
_stats = {}
_seen = set()
if PRECON_STATS:
    import atexit, time as _time
    @atexit.register
    def _print_stats():
        print("precontraction stats (label: calls, recomputed, GB computed, GB recomputed, s, s recomputed, max shape):")
        for k, v in sorted(_stats.items(), key=lambda kv: -kv[1][4])[:40]:
            print(f"  {k}: {v[0]} {v[1]} {v[2]/1e9:.2f} {v[3]/1e9:.2f} {v[4]:.1f} {v[5]:.1f} {v[6]}")

import itertools as _itertools
import weakref
_uids = _itertools.count()
FORGET_STATS = {"storages": 0, "entries": 0, "bytes": 0}

def _forget_storage(storage):
    """drops the entries of storage (of a cached_if_small that no longer exists) from the shared caches"""
    global _small_bytes
    n = len(storage)
    if n == 0:
        return
    keys_large = [k for k, v in _large.items() if v[0] is storage]
    keys_small = [k for k, v in _small.items() if v[0] is storage]
    n_bytes = 0
    for key in keys_large:
        n_bytes += _large[key][1]
        _remove_large(key)
    for key in keys_small:
        _, nb, _, _ = _small.pop(key)
        _small_bytes -= nb
        n_bytes += nb
    storage.clear()
    FORGET_STATS["storages"] += 1
    FORGET_STATS["entries"] += n
    FORGET_STATS["bytes"] += n_bytes

class cached_if_small(object):
    def __init__(self, rule, owner=None, fragment=None, label=None):
        self.label = label
        self.rule = rule
        self.storage = {}
        self.owner, self.fragment = owner, fragment
        self.uid = next(_uids)    # (cache_audit: ids of freed storages are reused)
        # the shared LRU caches (_small, _large) refer to the storage, not to this object: once this object (with the
        # precontract object it belongs to) is gone, nobody can request its intermediates again, and its entries are
        # dropped from the shared caches (before, they stayed until the LRU pushed them out, and with them the whole
        # storage, all intermediates up to SMALL_UNBOUNDED_BYTES included: the bridge builds new precontract objects
        # for every weak spin S_w, none of whose intermediates a later S_w uses, see cache_audit)
        weakref.finalize(self, _forget_storage, self.storage)
    def __call__(self, *indices):
        global _large_bytes, _small_bytes, _unbounded_bytes, _unbounded_count
        # (with a state window on the fragment, its results are those of the window's bra states: stored under the
        #  indices extended by the window, see state_window.py)
        window = state_window.cache_token(self.fragment) if self.fragment is not None else None
        skey = indices if window is None else indices + (window,)
        if skey in self.storage:
            key = (id(self.storage), skey)
            if key in _large:
                _large.move_to_end(key)
            elif key in _small:
                _small.move_to_end(key)
            cache_audit.hit("precontract", (self.uid, skey))
            return self.storage[skey]
        if PRECON_STATS:
            t0 = _time.time()
        result = self.rule(*indices)
        if cache_audit.ON:
            cache_audit.compute("precontract", (self.uid, skey),
                                0 if result is None else 8 * int(numpy.prod(result.shape)))
        if PRECON_STATS and result is not None:
            dt, nb = _time.time() - t0, 8 * int(numpy.prod(result.shape))
            k = (self.label, self.fragment, len(result.shape) - 2)
            v = _stats.setdefault(k, [0, 0, 0, 0, 0.0, 0.0, ()])
            rep = (id(self.owner), self.label, self.fragment, indices) in _seen
            _seen.add((id(self.owner), self.label, self.fragment, indices))
            v[0] += 1; v[1] += rep; v[2] += nb; v[3] += nb * rep; v[4] += dt; v[5] += dt * rep
            if nb > 8 * int(numpy.prod(v[6] or (0,))): v[6] = tuple(result.shape)
        if window is not None and result is not None:
            state_window.note(self.fragment, 8 * int(numpy.prod(result.shape)))
        transition = ((indices[0], indices[2]), (indices[1], indices[3])) if len(indices) >= 4 else None
        if result is None or len(result.shape) - 2 <= MAX_CACHED_ORB_INDICES:
            self.storage[skey] = result
            n_bytes = 0 if result is None else 8 * int(numpy.prod(result.shape))
            if n_bytes > SMALL_UNBOUNDED_BYTES:
                _small[(id(self.storage), skey)] = (self.storage, n_bytes, self.fragment, transition)
                _small_bytes += n_bytes
                _trim_small()
            else:
                _unbounded_bytes += n_bytes
                _unbounded_count += 1
        elif self.owner is not None and LARGE_CACHE_BYTES > 0:
            # indices: (chg_i, chg_j, mult_bra, mult_ket, rank2, restr_ca, path, views)
            key = (id(self.storage), skey)
            n_bytes = 8 * int(numpy.prod(result.shape))
            self.storage[skey] = result
            _large[key] = (self.storage, n_bytes, self.owner, self.fragment, transition)
            _large_bytes += n_bytes
            _trim_large()
        return result



#"cca#pqX_U#pq##"
#cca(p,q,0) @ V(p,q,1,2)

def precontract(densities, integrals, timings):
    n_frag = len(densities)
    owner = object()    # identifies the large intermediates of this object in the shared cache

    def mother_rule(label):
        n_indices = label.count("#")

        def contract_rho_int(*indices):
            rho_label, int_label = label.split("_")
            rho_type, rho_idxstr = rho_label.split("#")
            int_type, int_idxstr = int_label[0], int_label[1:]
            rho_indices = []
            int_indices = []
            int_blocks  = []
            block_idx = 0
            free_idx  = 2
            if int_type=="U":
                block_idx += 1
                int_blocks += [indices[block_idx]]
                int_idxstr = int_idxstr[1:]
            for idx in rho_idxstr:
                if idx=="X":
                    rho_indices += [free_idx]
                    free_idx += 1
                else:
                    rho_indices += [idx]
            for idx in int_idxstr:
                if idx=="#":
                    int_indices += [free_idx]
                    free_idx += 1
                    block_idx += 1
                    int_blocks += [indices[block_idx]]
                else:
                    int_indices += [idx]
                    int_blocks += [indices[0]]
            int_blocks = tuple(int_blocks)
            if int_type=="S":  ints = integrals[int_blocks]    # makes the calling signature inhomogeneous to force error otherwise
            if int_type=="T":  ints = integrals.T[int_blocks]
            if int_type=="U":  ints = integrals.U[int_blocks]
            if int_type=="V":  ints = integrals.V[int_blocks]
            densities_m = densities[indices[0]]
            Dchg = rho_type.count("a") - rho_type.count("c")    # get rid of this and allow the exception

            def contract_rho_int_m(chg_i,chg_j,*channel):
                # channel: (mult_bra, mult_ket, rank2, restr_ca, path, views) for spin-adapted densities, see
                # coupl_fac.diagram_couplings (the view maps the density onto the index order of this label)
                if chg_i-chg_j==Dchg:
                    if isinstance(densities_m[rho_type], StreamedDensityType):
                        # large type: contraction evaluated by the provider (hummr_dens/streamed.py)
                        if channel is None or len(channel) < 6:
                            raise NotImplementedError("streamed densities require spin-adapted channels with views")
                        positions, sign = dict(channel[5])[label]
                        canonical = [rho_indices[p] for p in positions]    # see build_diagram.density_view
                        timings.start()
                        try:
                            result = densities_m[rho_type].provider.contract(rho_type, (chg_i, chg_j), tuple(channel[:5]),
                                                                             canonical, [(raw(ints), int_indices)])
                        except KeyError as err:
                            raise RuntimeError(f"missing density {rho_type} for charges {(chg_i,chg_j)} and channel {channel[:5]}: {err}")
                        if sign != 1:
                            result *= sign    # in place, the provider returns new arrays
                        result = tl_tensor.init(result)
                        timings.record(label)
                        return result
                    try:
                        rho = resolve_density(densities_m[rho_type][chg_i,chg_j], channel, label)
                        rho = state_window.density(densities_m, (chg_i, chg_j), channel, rho)
                    except KeyError as err:
                        raise RuntimeError(f"missing density {rho_type} for charges {(chg_i,chg_j)} and channel {channel[:5]}: {err}")
                    timings.start()
                    result = evaluate(rho(*([0,1]+rho_indices)) @ ints(*int_indices))
                    timings.record(label)
                    return result
                else:
                    print("None was returned here")
                    return None
            #return dynamic_array(cached(contract_rho_int_m), [densities_m["n_states"].keys()]*2)  # no specification between bra and ket needed, because only keys are required
            # no specification between bra and ket needed, because only keys are required
            unique_mults = tuple({
                mult 
                for chg_dict in densities_m["n_states"].values() 
                for mult in chg_dict.keys()
            })
            possible_rank2 = (0,1,2,3,4,5,6,7,8)  # god help us, if these are not sufficient
            # since sigma is block diagonal for hermitian subsystem Hamiltonians and we are
            # looking at maximum at 2 particle operators, this should never be higher than 2
            possible_restr_ca = (0,1,2,3)
            # path and access views are arbitrary hashable objects (see coupl_fac.diagram_couplings)
            if None in unique_mults:    # not spin adapted
                possible_rank2, possible_restr_ca = (None,), (None,)
            ranges_with_mults = [densities_m["n_states"].keys()]*2 + [unique_mults]*2 + [possible_rank2] + [possible_restr_ca] + [None]*2
            if getattr(getattr(densities_m.get(rho_type), "provider", None), "uncached", False):
                return dynamic_array(contract_rho_int_m, ranges_with_mults)    # e.g. the probe of embedded.py
            return dynamic_array(cached_if_small(contract_rho_int_m, owner, indices[0], label), ranges_with_mults)

        def contract_rho_rho_int(*indices):
            raise NotImplementedError

        if label.count("_")==1:    # good enough for now
            return dynamic_array(cached(contract_rho_int), [range(n_frag)]*n_indices)

    class _hack(object):    # wraps single string index as 1-tuple to not confuse dynamic_array
        def __init__(self, dyn_array):
            self.dyn_array = dyn_array
        def __getitem__(self, key):
            return self.dyn_array[(key,)]
        def release(self, fragment, transition):
            """drops the large intermediates of fragment for the transition ((chg_i, mult_i), (chg_j, mult_j))"""
            release_large(owner, fragment, transition)

    return _hack(dynamic_array(cached(mother_rule), [None]))
