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

# Spin-adapted counterpart of get_xr_result.py.
#
# The fragment state spaces are organized in sectors (charge, multiplicity) and the local
# basis of every fragment is ordered as
#
#     charge (in the order of monomer_charges) -> multiplicity (ascending) -> state
#
# H1 and H2 returned from get_xr_H are given in this local ordering, where H2 is in the
# tensor-product ordering (fragment-0 index major) expected by excitonic.fci.

import numpy
import qode.util
from qode.util.dynamic_array import dynamic_array, wrap, cached
from qode.math.tensornet import raw
import qode.math
from qode.util import struct, timer
import excitonic
import diagrammatic_expansion   # defines information structure for housing results of diagram evaluations
import XR_term                  # knows how to use ^this information to pack a matrix for use in XR model
from diagrams import S_diagrams, ST_diagrams, SU_diagrams, SV_diagrams    # definitions of diagrams needed for S and SH
import os
import precontract as precontract_module
from precontract import precontract
from precontract_pairs import precontract_S, V_factorized_blocks
from pair_basis import has_pair_basis, pair_basis_S
import diagram_lists as D

# default byte budget of the cached intermediates of one XR Hamiltonian build (see resolve_memory_budget)
DEFAULT_MEMORY_BUDGET = 8e9

# overlap checks (see check_overlap): warn if the lowest eigenvalue of the product-state overlap S2^[n] in the target
# block is below S_WARN_THRESH (nearly singular or indefinite, XR[n] then has spurious eigenvalues), or deviates by more
# than S_CONV_THRESH (relative) from the one of the highest order of the check (overlap expansion not converged at n)
S_WARN_THRESH = 0.05
S_CONV_THRESH = 0.2



def drop_empty_sectors(states):
    """
    Remove (charge, multiplicity) sectors without any states (and charges without any
    multiplicity), because they can neither be handed to the density builder nor to the
    Hamiltonian build.
    """
    ret = {}
    for chg, mult_dict in states.items():
        non_empty = {mult: vecs for mult, vecs in mult_dict.items() if len(vecs) > 0}
        if non_empty:
            ret[chg] = non_empty
    return ret

def count_sectors(states):
    return sorted((chg, mult) for chg, mult_dict in states.items() for mult in mult_dict)

def local_sectors(n_states, monomer_charges):
    """
    Ordered list of (charge, multiplicity, slice) for the local basis of one fragment.
    This is the single place defining the local ordering used for H1, H2 and the eigenvectors.
    """
    ret = []
    offset = 0
    for chg in monomer_charges:
        if chg not in n_states:
            continue
        for mult in sorted(n_states[chg]):
            n = n_states[chg][mult]
            ret.append((chg, mult, slice(offset, offset + n)))
            offset += n
    return ret

def estimate_xr_memory(n_mo, n_act, xr_level, states, n_frag=2):
    """
    Rough memory (bytes) of one XR Hamiltonian build besides the budgeted caches, for n_frag fragments like the one
    with the states (states[chg][mult] = vectors), n_mo orbitals and n_act active orbitals:
        - the integrals of the supersystem (a few tensors of (n_frag n_mo)^4),
        - the cached pre-contracted intermediates with at most 3 orbital indices (per fragment ~ n_labels x the
          bra-ket state pairs of the sector pairs x n_act^3; n_labels grows with the XR order),
        - the transient 4-index intermediates of XR[2] (a few dozen of the largest sector pair x n_act^4),
        - a fixed overhead (Python, libraries, hummr's CI spaces).
    The coefficients are calibrated on all-electron Be2 cc-pVTZ XR[2] (n_act = 30, 3 states per sector); this is
    only meant for choosing the cache budget.
    """
    n_states = [len(vecs) for by_mult in states.values() for vecs in by_mult.values() if len(vecs) > 0]
    pairs = sum(n_states) ** 2                       # bra-ket state pairs over all sector pairs (upper bound)
    largest_pair = max(n_states) ** 2 if n_states else 0
    n_labels = {0: 3, 1: 6}.get(xr_level, 9)
    integrals = 5 * (n_frag * n_mo) ** 4
    small = n_frag * n_labels * pairs * n_act ** 3
    transient = 35 * largest_pair * n_act ** 4 if xr_level >= 2 else 35 * largest_pair * n_act ** 3
    return 8 * (integrals + small + transient) + 1e9

def _meminfo():
    """(MemTotal, MemAvailable) in bytes and the resident memory of this process"""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, value = line.split(":")
            info[key] = int(value.split()[0]) * 1024
    with open("/proc/self/status") as f:
        rss = next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS"))
    return info["MemTotal"], info["MemAvailable"], rss

class _mallinfo2(__import__("ctypes").Structure):
    _fields_ = [(name, __import__("ctypes").c_size_t) for name in
                ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

# memory_report: XR_MEMREPORT=0 switches the report off, XR_MALLOC_TRIM=0 the malloc_trim(0) of trim=True
MEMREPORT = os.environ.get("XR_MEMREPORT", "1") == "1"
MALLOC_TRIM = os.environ.get("XR_MALLOC_TRIM", "1") == "1"

def memory_report(stage, fragments=(), trim=False):
    """
    one line at a stage boundary (speedup_plan_K2_profile.md issue 3): RSS of the process, glibc's heap (in use /
    free but kept in the arenas / mmapped), the large pre-contraction cache and hummr's density-engine cache of the
    given fragments (HummrXRFragment or engines with density_cache_info), to tell live data from memory that glibc
    keeps after it was freed; trim: malloc_trim(0) afterwards (glibc returns the free arena memory to the system)
    and the RSS after it
    """
    if not MEMREPORT and not trim:
        return
    import ctypes
    def rss():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return 0
    GB = 1e9
    parts = [f"RSS {rss() / GB:.2f} GB"]
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallinfo2.restype = _mallinfo2
        mi = libc.mallinfo2()
        # (free: glibc's count, which includes pages already returned by malloc_trim; resident free: RSS - in use -
        #  mmapped, the freed memory that is still resident, plus a constant rest of about 1 GB)
        parts.append(f"heap in use {mi.uordblks / GB:.2f} / free {mi.fordblks / GB:.2f} / mmapped {mi.hblkhd / GB:.2f} GB, "
                     f"resident free {(rss() - mi.uordblks - mi.hblkhd) / GB:.2f} GB")
    except (OSError, AttributeError):
        libc = None
    parts.append(f"large cache {precontract_module._large_bytes / GB:.2f} GB")
    try:
        from hummr_dens.streamed import INSTANCES
        parts.append(f"explicit densities {sum(p.cache_bytes() for p in list(INSTANCES)) / GB:.2f} GB")
        from hummr_dens import explicit_store
        parts.append(explicit_store.summary())
    except ImportError:
        pass
    import heap
    if heap.stats["trims"]:
        parts.append(f"heap trims {heap.stats['trims']} ({heap.stats['released_bytes'] / GB:.2f} GB released)")
    try:
        from diagrammatic_expansion import RELEASE_STATS
        if RELEASE_STATS["calls"]:
            parts.append(f"hummr transition releases {RELEASE_STATS['calls']} ({RELEASE_STATS['bytes'] / GB:.2f} GB, "
                         f"{RELEASE_STATS['seconds']:.1f} s)")
    except ImportError:
        pass
    seen = set()
    for frag in fragments:
        engine = getattr(frag, "_engine", frag)
        if id(engine) in seen or not hasattr(engine, "density_cache_info"):
            continue
        seen.add(id(engine))
        n, total, largest, peak = engine.density_cache_info()
        parts.append(f"hummr engines {n}: {total / GB:.2f} GB (largest {largest / GB:.2f}, largest so far {peak / GB:.2f})")
    if trim and MALLOC_TRIM and libc is not None:
        import gc
        gc.collect()
        libc.malloc_trim(0)
        parts.append(f"after malloc_trim RSS {rss() / GB:.2f} GB")
    if MEMREPORT:
        print(f"MEMORY [{stage}] " + ", ".join(parts), flush=True)

def resolve_memory_budget(memory_budget, n_mo, n_act, xr_level, states, n_frag=2):
    """
    The byte budget of the cached intermediates of one XR Hamiltonian build:
        - a number: used as given,
        - None: DEFAULT_MEMORY_BUDGET,
        - "auto" or ("auto", node_memory[, fraction]): as large as possible, such that the estimated memory of the
          build (estimate_xr_memory) plus the budget fill fraction (default 0.85) of the node memory (default
          MemTotal, minus what other processes use; a given node_memory is used as it is).
    """
    if memory_budget is None:
        return DEFAULT_MEMORY_BUDGET
    if isinstance(memory_budget, TieredBudget):
        return memory_budget
    if memory_budget == "auto" or (isinstance(memory_budget, tuple) and memory_budget[0] == "auto"):
        spec = memory_budget if isinstance(memory_budget, tuple) else ("auto",)
        fraction = spec[2] if len(spec) > 2 else 0.85
        total, available, rss = _meminfo()
        if len(spec) > 1 and spec[1] is not None:
            node_memory, others = spec[1], 0
        else:
            node_memory, others = total, max(total - available - rss, 0)
        estimate = estimate_xr_memory(n_mo, n_act, xr_level, states, n_frag)
        return max(fraction * node_memory - others - estimate, 0.0)
    return float(memory_budget)

# Tiers of a budget B (2026-12-07): up to TIER_BASE_BYTES all limited caches and transients share B as budget_shares
# splits it (as before); the next KET_SIDE_MAX_BYTES go to hummr's per-call limit (streamed.set_ket_side_limit, the
# ket chunks of one contraction, before always the engine's density cache limit, ~1 GB at 20 GB, 3.5-4x slower for
# the 4-operator contractions of the Fe(tpy)(CN)3 triplet); then all shares grow together up to TIER_GROWTH x the base;
# the rest ("extra") goes only to the stores that pay off ever more for large systems: half to the pre-contraction
# caches (large : small = 2 : 1), half to the explicit densities kept in RAM (explicit_store) and, in the bridge, a
# third of it to the kernel memo first (all of them spill to disk or recompute beyond their limits).  The explicit
# densities (types with < 4 operators, the bridge's extra densities; data, not a cache, before uncounted) keep
# EXPLICIT_RAM_FRACTION x min(B, base) + their part of the extra in RAM, the rest file-backed (explicit_store.py).
TIER_BASE_BYTES = float(os.environ.get("XR_TIER_BASE_BYTES") or 20e9)
KET_SIDE_MAX_BYTES = float(os.environ.get("XR_KET_SIDE_MAX_BYTES") or 8e9)
TIER_GROWTH = float(os.environ.get("XR_TIER_GROWTH") or 2.0)
EXPLICIT_RAM_FRACTION = 0.5

def budget_tiers(memory_budget):
    """{"B", "ket" (hummr's per-call limit, 0: its density cache limit), "prop" (split by budget_shares), "extra"
    (pre-contraction caches only)} of the budget B, see TIER_BASE_BYTES"""
    B = float(memory_budget)
    ket = min(max(B - TIER_BASE_BYTES, 0.0), KET_SIDE_MAX_BYTES)
    prop = min(B - ket, TIER_GROWTH * TIER_BASE_BYTES)
    return {"B": B, "ket": ket, "prop": prop, "extra": B - ket - prop}

class TieredBudget(float):
    """a budget (its value: the sum) with given tiers (budget_tiers), e.g. the share of the bridge's weak builds"""
    def __new__(cls, ket, prop, extra):
        obj = float.__new__(cls, ket + prop + extra)
        obj.tiers = {"B": ket + prop + extra, "ket": ket, "prop": prop, "extra": extra}
        return obj

PRECONTRACT_LARGE_FRACTION = 1 / 8
PRECONTRACT_SMALL_FRACTION = 1 / 16
_BUDGET_PRINTED = set()

def budget_shares(memory_budget, n_frag=2, n_engines=None):
    """
    The split of the budget B of one XR Hamiltonian build over all caches and transient chunks that have a limit, such
    that they add up to B (every size can be overridden by its environment variable, see the modules):
      precontract large / small intermediates      B/8, B/16 (here)
      per hummr engine of a fragment                M = P/2: densities M/2 (set_density_cache_limit, streamed.engine_limit)
                                                    and its shared op lists M/2 (SharedOps follow the limit);
                                                    identical fragments share one engine (n_engines)
      per density provider (budget P, M = P/2)      explicit densities M/2, transformed densities M/4, one transient
                                                    chunk M/4 (at most XR_TRANSIENT_CAP_BYTES, default 2 GB), reuse
                                                    cache M/16, batch memo M/16, chunk memo M/4, sigma route M/2
                                                    (streamed.provider_fraction, sigma_route.SIGMA_FRACTION)
    i.e. B = 3/16 B + n_engines M + n_frag provider_fraction M.  Not covered: live data (the explicit small densities
    with fewer than 4 operators, integrals, the matrices being built), hummr's transient intermediates within one call
    (e.g. the owned embedding up to min(4 GB, the engine limit), its thread-local chain outputs) and Python
    transients.  The bridge splits its budget itself (xr_workflow.run_xr: kernel memo B/3; MixedEvaluator).
    Before (2026-11-20): P = B/2 with the op lists, the sigma route (up to 1.5 M) and the chunk memo (up to 2 M) on top
    of the 13/16 B of the documented shares.  Returns a dict with B, P, M and the shares in bytes.
    """
    from hummr_dens import streamed as streamed_module
    B = float(memory_budget)
    n_eng = n_frag if n_engines is None else max(1, min(int(n_engines), n_frag))
    f_prov = streamed_module.provider_fraction()
    M = (1 - PRECONTRACT_LARGE_FRACTION - PRECONTRACT_SMALL_FRACTION) * B / (n_eng + n_frag * f_prov)
    return {"B": B, "P": 2 * M, "M": M, "n_engines": n_eng, "n_providers": n_frag,
            "precontract large": PRECONTRACT_LARGE_FRACTION * B, "precontract small": PRECONTRACT_SMALL_FRACTION * B,
            "hummr engines": n_eng * M, "providers": n_frag * f_prov * M}

def hummr_engine_count(dens_builder, names):
    """the number of distinct hummr engines of the fragments names (identical fragments share one)"""
    try:
        return len({id(dens_builder.engine.fragments[n]._engine) for n in names})
    except (AttributeError, KeyError):
        return None

def apply_memory_budget(memory_budget, n_frag=2, n_engines=None):
    """
    Sets the precontract cache limits for the budget B of one XR Hamiltonian build and returns the budget P of one
    density provider, from the split of budget_shares (all limited caches and transients within B; n_engines: the
    distinct hummr engines, default n_frag).
    """
    tiers = memory_budget.tiers if isinstance(memory_budget, TieredBudget) else budget_tiers(memory_budget)
    shares = budget_shares(tiers["prop"], n_frag, n_engines)
    shares["precontract large"] += 1 / 3 * tiers["extra"]
    shares["precontract small"] += 1 / 6 * tiers["extra"]
    shares["explicit RAM"] = EXPLICIT_RAM_FRACTION * min(tiers["B"], TIER_BASE_BYTES) + tiers["extra"] / 2
    from hummr_dens import explicit_store
    if os.environ.get("XR_EXPLICIT_RAM_BYTES") is None:
        explicit_store.set_ram_limit(shares["explicit RAM"])
    precontract_module.set_large_cache_limit(shares["precontract large"])
    precontract_module.set_small_cache_limit(shares["precontract small"])
    from hummr_dens import streamed as streamed_module
    streamed_module.set_ket_side_limit(tiers["ket"] or None)
    # (the transient bytes of one sector block: larger ones are evaluated in state chunks, see state_window.py)
    import state_window
    threshold = state_window.threshold_for_budget(shares["B"])
    state_window.set_chunk_bytes(threshold)
    key = (round(tiers["B"]), round(tiers["extra"]), shares["n_engines"], n_frag)
    if key not in _BUDGET_PRINTED:
        _BUDGET_PRINTED.add(key)
        gb = lambda x: f"{x / 1e9:.2f}"
        print(f"memory budget {gb(tiers['B'])} GB (hummr per-call limit "
              f"{gb(tiers['ket']) + ' GB' if tiers['ket'] else 'of its density cache'}, split {gb(tiers['prop'])} GB, "
              f"extra for the pre-contraction caches and explicit densities {gb(tiers['extra'])} GB; explicit "
              f"densities in RAM up to {gb(explicit_store.RAM_LIMIT or 0)} GB): precontract {gb(shares['precontract large'])} + "
              f"{gb(shares['precontract small'])} GB, {shares['n_engines']} hummr engine(s) of {gb(shares['M'])} GB "
              f"(densities and op lists half each), {n_frag} density providers of {gb(shares['P'])} GB "
              f"({gb(shares['providers'])} GB in total for their caches, transient chunks and sigma routes); "
              + ("no state chunks" if state_window.chunk_bytes() is None else
                 f"sector blocks with more than {gb(state_window.chunk_bytes())} GB of intermediates in state chunks"),
              flush=True)
    return shares["P"]

def build_frag_densities(dens_builder, frag_name, states, xr_level, n_elec_ref, bra_states=None, streamed=False,
                         memory_budget=None):
    """
    states[chg][mult] = list of CSF vectors
    bra_states:         optional different bra states (same structure, e.g. single CSFs for the state gradients),
                        the densities are then <bra_states|...|states> and the Hamiltonian rectangular.  For
                        xr_level >= 1 the overlap (S) diagrams are additionally built between the bra states
                        (rho['bra_bra'], only the types with at most 2 operators), since H2 = S2^-1 S2H2 requires
                        S2 in the bra space.  This is exact if the bra states span the ket states (per sector,
                        e.g. all single CSFs as bra), which get_xr_H checks.
    streamed:           the large density types (4 and more operators) are not built, their contractions with the
                        integrals are evaluated on demand (hummr_dens/streamed.py)
    memory_budget:      bytes for the cached intermediates of the XR Hamiltonian build (None: DEFAULT_MEMORY_BUDGET,
                        "auto": as large as the node memory allows, see resolve_memory_budget)
    Returns the density dictionary of one fragment, including the bookkeeping entries
    required by diagrammatic_expansion.
    """
    states = drop_empty_sectors(states)
    options = {}
    if hasattr(dens_builder, "engine"):    # hummr backend (the reference backend of the tests has no such options)
        fragment = dens_builder.engine.fragments[frag_name]
        memory_budget = apply_memory_budget(resolve_memory_budget(memory_budget, fragment.xr_n_mo, fragment.n_act,
                                                                  xr_level, states),
                                            n_engines=hummr_engine_count(dens_builder, list(dens_builder.engine.fragments)))
        options = dict(streamed=streamed, memory_budget=memory_budget)
    if bra_states is None:
        rho = dens_builder.build_densities(frag_name, xr_level, states, states, **options)
        bra_states = states
    else:
        bra_states = drop_empty_sectors(bra_states)
        if count_sectors(bra_states) != count_sectors(states):
            raise ValueError("bra and ket states need to have the same (chg, mult) sectors")
        rho = dens_builder.build_densities(frag_name, xr_level, bra_states, states, **options)
    rho['n_states'] = {chg: {mult: len(vecs) for mult, vecs in mult_dict.items()} for chg, mult_dict in states.items()}
    rho['n_states_bra'] = {chg: {mult: len(vecs) for mult, vecs in mult_dict.items()} for chg, mult_dict in bra_states.items()}
    # <bra|ket> per sector, which replaces the Kronecker delta of spectator fragments (e.g. in u100)
    rho['overlap'] = {chg: {mult: (numpy.eye(len(vecs)) if bra_states is states else
                                   numpy.array(bra_states[chg][mult], dtype=float) @ numpy.array(vecs, dtype=float).T)
                            for mult, vecs in mult_dict.items()} for chg, mult_dict in states.items()}
    rho['n_elec'] = {chg: n_elec_ref - chg for chg in states}
    rho['rectangular'] = bra_states is not states
    if rho['rectangular'] and xr_level >= 1:
        rho['unspanned_sectors'] = []    # checked by get_xr_H
        for chg, mult_dict in states.items():
            for mult, vecs in mult_dict.items():
                B, K = numpy.array(bra_states[chg][mult], dtype=float), numpy.array(vecs, dtype=float)
                residual = K - numpy.linalg.lstsq(B.T, K.T, rcond=None)[0].T @ B
                if numpy.linalg.norm(residual) > 1e-8 * max(1.0, numpy.linalg.norm(K)):
                    rho['unspanned_sectors'].append((chg, mult))
        bra_bra = dens_builder.build_densities(frag_name, 0, bra_states, bra_states, max_ops=2)
        bra_bra['n_states'] = bra_bra['n_states_bra'] = rho['n_states_bra']
        bra_bra['overlap'] = {chg: {mult: numpy.array(vecs, dtype=float) @ numpy.array(vecs, dtype=float).T
                                    for mult, vecs in mult_dict.items()} for chg, mult_dict in bra_states.items()}
        bra_bra['n_elec'] = rho['n_elec']
        bra_bra['rectangular'] = False
        rho['bra_bra'] = bra_bra
    return rho

def target_block(dens, dimer_sectors, target_charge, target_multiplicity, key='n_states'):
    """mask over the dimer-sector ordering of XR_term.dimer_matrix: the product states with the total charge
    target_charge (None: all), whose multiplicities can couple to target_multiplicity"""
    return numpy.concatenate([
        numpy.full(dens[0][key][chg0][mult0] * dens[1][key][chg1][mult1],
                   (target_charge is None or chg0 + chg1 == target_charge) and multiplicities_couple(mult0, mult1, target_multiplicity))
        for (chg0, mult0), (chg1, mult1) in dimer_sectors])

def dimer_sector_list(dens, monomer_charges):
    """the sector pairs ((chg0, mult0), (chg1, mult1)) of the dimer-sector ordering of XR_term.dimer_matrix"""
    frag_sectors = [local_sectors(rho['n_states'], monomer_charges[m]) for m, rho in enumerate(dens)]
    return [((chg0, mult0), (chg1, mult1)) for chg0, mult0, _ in frag_sectors[0] for chg1, mult1, _ in frag_sectors[1]]

def dimer_labels(n_states, monomer_charges):
    """for every product state of the dimer-sector ordering of XR_term.dimer_matrix (row-major within every sector
    pair) the local state indices (i0, i1) of the two fragments in the ordering of local_sectors (n_states[frag]:
    {chg: {mult: number of states}})"""
    frag_sectors = [local_sectors(n_states[m], monomer_charges[m]) for m in range(2)]
    return numpy.concatenate([numpy.stack(numpy.meshgrid(numpy.arange(sl0.start, sl0.stop), numpy.arange(sl1.start, sl1.stop),
                                                         indexing="ij"), axis=-1).reshape(-1, 2)
                              for _, _, sl0 in frag_sectors[0] for _, _, sl1 in frag_sectors[1]])

def S_term_blocks(dens, symm_ints, timings, precon_timings, target_multiplicity):
    """the blocks of the S diagrams (diagrammatic_expansion.blocks), in the basis of the orbital pairs for a
    pair-compressed S of a dimer (pair_basis.py)"""
    if has_pair_basis(dens, symm_ints):
        dens_k, S_k = pair_basis_S(dens, symm_ints)
        return diagrammatic_expansion.blocks(densities=dens_k, integrals=S_k, diagrams=S_diagrams,
                                             contract_cache=precontract(dens_k, S_k, precon_timings), timings=timings,
                                             precon_timings=precon_timings, target_multiplicity=target_multiplicity)
    return diagrammatic_expansion.blocks(densities=dens, integrals=symm_ints.S, diagrams=S_diagrams,
                                         contract_cache=precontract_S(dens, symm_ints, precon_timings), timings=timings,
                                         precon_timings=precon_timings, target_multiplicity=target_multiplicity)

def overlap_terms(ints, dens, monomer_charges, target_multiplicity, max_order, order_ints=None, terms=None):
    """
    {k: the order-k term of the product-state overlap S2} (k = 0: the identity) for k = 0 ... max_order, in the full
    dimer-sector ordering of XR_term.dimer_matrix (all sector pairs).  order_ints: {k: ints} the integrals of the
    order-k term (get_ints, e.g. with pair_thresh), the remaining orders with ints.  terms: a dict of terms already
    computed for the same densities and order_ints, which are reused; the missing ones are added to it (so that the
    caller can share them between the overlap truncation, check_overlap and the metric of the XR orders).
    The orders 3 and 4 require the densities of xr_level 1 and 2 (build_frag_densities).  Since the terms are
    symmetric, only the blocks with bra <= ket are evaluated (XR_term.dimer_matrix, symmetric).
    """
    if any(rho.get('rectangular', False) for rho in dens):
        raise ValueError("the overlap matrices require square densities (bra states = ket states)")
    if max_order > 4:
        raise NotImplementedError("the S expansion is implemented up to order 4")
    order_ints = dict(order_ints or {})
    terms = {} if terms is None else terms
    missing = [k for k in range(max_order + 1) if k not in terms]
    if not missing:
        return terms
    t = timer()
    dimer_sectors = dimer_sector_list(dens, monomer_charges)
    S_blocks = {}
    for k in missing:
        symm_ints = order_ints.get(k, ints)[0]
        if id(symm_ints) not in S_blocks:
            S_blocks[id(symm_ints)] = S_term_blocks(dens, symm_ints, t, t, target_multiplicity)
        diagrams = {0: D.S0[0]} if k == 0 else {2: D.S2[k]}
        terms[k] = XR_term.dimer_matrix(S_blocks[id(symm_ints)], diagrams, (0, 1), dimer_sectors, t, symmetric=True)
    return terms

def target_pairs(dens, monomer_charges, target_charge, target_multiplicity):
    """the sector pairs ((chg0, mult0), (chg1, mult1)) of the dimer-sector ordering (dimer_sector_list) with the total charge
    target_charge and multiplicities coupling to target_multiplicity: the only ones that contribute to the target states;
    XR_term.dimer_matrix over this list gives the target block (target_block) of the matrix of all sector pairs"""
    return [((c0, m0), (c1, m1)) for (c0, m0), (c1, m1) in dimer_sector_list(dens, monomer_charges)
            if c0 + c1 == target_charge and multiplicities_couple(m0, m1, target_multiplicity)]

def target_product_index(dens, monomer_charges, pairs):
    """the product-basis index (local ordering of local_sectors, fragment-0 index major, as excitonic.fci) of every row of
    the dimer-sector ordering of the sector pairs (for pair: for state0: for state1)"""
    sectors = [{(chg, mult): sl for chg, mult, sl in local_sectors(rho['n_states'], monomer_charges[m])} for m, rho in enumerate(dens)]
    nB = sum(sl.stop - sl.start for sl in sectors[1].values())
    if not pairs:
        return numpy.zeros(0, int)
    return numpy.concatenate([(numpy.arange(sectors[0][s0].start, sectors[0][s0].stop)[:, None] * nB
                               + numpy.arange(sectors[1][s1].start, sectors[1][s1].stop)[None, :]).ravel() for s0, s1 in pairs])

def target_S_key(target_charge, target_multiplicity, k):
    """the key of the target-block order-k overlap term (target_S_term) in the shared terms dicts"""
    return ("target", target_charge, target_multiplicity, k)

def target_S_term(S_blocks, dens, monomer_charges, target_multiplicity, target_charge, k, timings):
    """
    the order-k term of the product-state overlap S2 (k = 0: the identity) only in the target block (target_block: total
    charge target_charge, multiplicities coupling to target_multiplicity), rows in the dimer-sector ordering restricted to
    the block; built sector block by sector block through the sink of XR_term.dimer_matrix (only the target sector pairs
    are evaluated, no matrix of all sector pairs), in the workers of bridge_parallel if they are enabled (each worker
    fills the blocks it owns, the partial matrices are summed)
    """
    pairs = target_pairs(dens, monomer_charges, target_charge, target_multiplicity)
    diagrams = {0: D.S0[0]} if k == 0 else {2: D.S2[k]}
    # (the dimer-sector ordering of the target pairs alone is the target-block ordering of the full one)
    return _matrix_in_workers(lambda: XR_term.dimer_matrix(S_blocks, diagrams, (0, 1), pairs, timings, symmetric=True),
                              f"S2 order {k} (target block)")

def subset_overlap_terms(terms, n_states, keep, monomer_charges):
    """
    the overlap terms of a state space reduced to the states keep[frag] (boolean masks over the local states of fragment
    frag) of the state space with n_states[frag] ({chg: {mult: n}}): principal submatrices (orthonormal fragment states)
    of the full terms (int keys, dimer-sector ordering of all sector pairs) and of the target-block ones (target_S_key).
    The one place that knows the layout of both (the overlap truncation of the workflows).
    """
    labels = dimer_labels(n_states, monomer_charges)
    rows = keep[0][labels[:, 0]] & keep[1][labels[:, 1]]
    pseudo = [{"n_states": n_states[frag]} for frag in range(2)]
    new = {}
    for k, term in terms.items():
        if isinstance(k, tuple) and k[0] == "target":
            r = rows[target_block(pseudo, dimer_sector_list(pseudo, monomer_charges), k[1], k[2])]
        else:
            r = rows
        new[k] = term[numpy.ix_(r, r)]
    return new

def overlap_matrices(ints, dens, monomer_charges, target_multiplicity, target_charge=0, orders=(1, 2, 3), order_ints=None,
                     terms=None, return_getter=False):
    """
    ({n: S2^[n]}, labels): the product-state overlap S2 with the S expansion up to order n for the requested orders, in
    the target block (target_block), and for every row the local state indices (i0, i1) of the two fragments in the
    ordering of local_sectors.  The orders 3 and 4 require the densities of xr_level 1 and 2 (build_frag_densities).
    order_ints, terms: see overlap_terms (the order-k terms are taken from / added to terms).
    Cost (Be2, Davidson-XR[0] states, streamed): S2^[1] + S2^[2] about 1/3 of the XR[0] Hamiltonian build, S2^[3] about
    as much as the latter (factor 0.5 in 6-31G, 1.4 in cc-pVDZ, growing with the number of orbitals), S2^[4] 10 to 35
    times more (without the pair compression of the orders 3 and 4).  For a subset of the (orthonormal) fragment states,
    S2^[n] is the principal submatrix of the rows whose local states are both kept.
    """
    labels = dimer_labels([rho['n_states'] for rho in dens], monomer_charges)
    dimer_sectors = dimer_sector_list(dens, monomer_charges)
    mask = target_block(dens, dimer_sectors, target_charge, target_multiplicity)
    terms = {} if terms is None else terms
    # (the order-k terms only in the target block, target_S_term: neither the matrices of all sector pairs nor their
    #  products are formed; Cu2O2 {Cu-O2}|{Cu} with ~45k product states: > 100 GB for the full terms of the orders 0 ... 3.
    #  They are kept in terms under the keys target_S_key, shared with the overlap truncation (inherit_terms) and the
    #  metric of the leakage form; the full terms of an int key, if a caller provides them, are sliced instead)
    order_ints_ = dict(order_ints or {})
    missing = [k for k in range(max(orders) + 1) if k not in terms and target_S_key(target_charge, target_multiplicity, k) not in terms]
    t = timer()
    S_blocks = {}
    for k in missing:
        symm_ints = order_ints_.get(k, ints)[0]
        if id(symm_ints) not in S_blocks:
            S_blocks[id(symm_ints)] = S_term_blocks(dens, symm_ints, t, t, target_multiplicity)
        terms[target_S_key(target_charge, target_multiplicity, k)] = target_S_term(
            S_blocks[id(symm_ints)], dens, monomer_charges, target_multiplicity, target_charge, k, t)
    S_blocks = None
    def get(n):
        return terms[n][numpy.ix_(mask, mask)] if n in terms else terms[target_S_key(target_charge, target_multiplicity, n)]
    if return_getter:
        return get, labels[mask]
    matrices, S2 = {}, None
    for n in range(max(orders) + 1):
        if S2 is None:
            S2 = get(n).copy()
        else:
            S2 += get(n)
        if n in orders:
            matrices[n] = S2 if n == max(orders) else S2.copy()    # (the terms are symmetric, symmetric builds)
    return matrices, labels[mask]

def overlap_spectra(ints, dens, monomer_charges, target_multiplicity, target_charge=0, max_order=3, order_ints=None, terms=None):
    """
    {n: (lowest, largest eigenvalue)} of the product-state overlap S2 with the S expansion up to order n = 1 ...
    max_order, in the target block (see overlap_matrices)
    """
    # (one running sum of the target-block terms, the extreme eigenvalues iteratively: Cu2O2 {Cu-O2}|{Cu} triplet with
    #  33787 target product states, 9.1 GB per matrix, needed > 100 GB with a symmetrized copy of every order)
    get, _ = overlap_matrices(ints, dens, monomer_charges, target_multiplicity, target_charge, range(1, max_order + 1),
                              order_ints, terms, return_getter=True)
    spectra = {}
    S2 = get(0).copy()
    for n in range(1, max_order + 1):
        S2 += get(n)
        spectra[n] = extreme_eigenvalues(S2)
    S2 = None
    return spectra

def lowest_eigenvalue(S, rows=None, dense_cutoff=2000, n_low=3, tol=1e-8):
    """the lowest eigenvalue of the principal submatrix S[rows][:, rows] of the symmetric S (rows: boolean mask, None: all):
    dense for up to dense_cutoff rows, otherwise by Lanczos with products of S itself (no copy of the submatrix)"""
    idx = numpy.arange(S.shape[0]) if rows is None else numpy.flatnonzero(rows)
    if len(idx) <= dense_cutoff:
        return numpy.linalg.eigvalsh(S[numpy.ix_(idx, idx)])[0]
    import scipy.sparse.linalg as sla
    if len(idx) == S.shape[0]:
        op = S
    else:
        def mv(x):
            y = numpy.zeros(S.shape[0], dtype=numpy.result_type(S, x)); y[idx] = numpy.ravel(x)
            return (S @ y)[idx]
        op = sla.LinearOperator((len(idx), len(idx)), matvec=mv, dtype=S.dtype)
    return float(numpy.min(sla.eigsh(op, k=min(n_low, len(idx) - 2), which="SA", tol=tol, return_eigenvectors=False)))

def extreme_eigenvalues(S, n_low=3, dense_cutoff=2000, tol=1e-8):
    """(lowest, largest) eigenvalue of the symmetric S: dense for up to dense_cutoff rows, otherwise iteratively (Lanczos,
    scipy.sparse.linalg.eigsh: the n_low lowest and the largest, matrix-vector products only, no copy of S)"""
    if S.shape[0] <= dense_cutoff:
        w = numpy.linalg.eigvalsh(S)
        return w[0], w[-1]
    import scipy.sparse.linalg as sla
    low = sla.eigsh(S, k=min(n_low, S.shape[0] - 2), which="SA", tol=tol, return_eigenvectors=False)
    high = sla.eigsh(S, k=1, which="LA", tol=tol, return_eigenvectors=False)
    return float(numpy.min(low)), float(numpy.max(high))

def check_overlap(ints, dens, monomer_charges, target_multiplicity, target_charge=0, max_order=3, xr_orders=(1, 2),
                  order_ints=None, terms=None):
    """
    Prints the lowest and largest eigenvalues of the product-state overlap S2^[n], n = 1 ... max_order (overlap_spectra)
    and warns for the orders xr_orders (XR[n] with n >= 1), whose S2^[n] is nearly singular or indefinite, or whose
    lowest eigenvalue is not converged (S_WARN_THRESH, S_CONV_THRESH, relative to the one of max_order), and if the
    product basis itself is nearly linearly dependent (lowest eigenvalue of max_order).  order_ints, terms: see
    overlap_terms.  Returns the spectra.
    """
    spectra = overlap_spectra(ints, dens, monomer_charges, target_multiplicity, target_charge, max_order, order_ints, terms)
    print(f"overlap of the product states (target block): lowest / largest eigenvalue of S2 with the S expansion up to order n")
    for n, (low, high) in spectra.items():
        print(f"    n = {n}: {low:9.5f} / {high:9.5f}")
    ref = spectra[max_order][0]
    if ref < S_WARN_THRESH:
        print(f"WARNING: the product basis is nearly linearly dependent or the overlap expansion is not converged at order "
              f"{max_order} (lowest eigenvalue {ref:.5f})")
    for n in xr_orders:
        if n < 1 or n > max_order:
            continue
        low = spectra[n][0]
        if low < S_WARN_THRESH:
            print(f"WARNING: XR[{n}]: S2^[{n}] is {'indefinite' if low < 0 else 'nearly singular'} (lowest eigenvalue {low:.5f}), "
                  f"XR[{n}] {'has' if low < 0 else 'may have'} spurious eigenvalues")
        elif n < max_order and abs(low - ref) > S_CONV_THRESH * abs(ref):
            print(f"WARNING: XR[{n}]: the lowest eigenvalue of S2^[{n}] ({low:.5f}) deviates by {abs(low - ref) / abs(ref):.0%} "
                  f"from the one at order {max_order} ({ref:.5f}), the overlap expansion is not converged at XR[{n}]")
    return spectra

def overlap_truncation(S2, labels, weights, sector_slices, min_eigval, max_weight):
    """
    The fragment states to remove, such that the lowest eigenvalue of the product-state overlap S2 (target block, with
    the local state indices labels of its rows, overlap_matrices) is at least min_eigval: the states are removed in the
    order of increasing weights (weights[frag], local ordering), as long as their weight is below max_weight and their
    sector keeps at least one state.  Since S2 of a subset of the states is a principal submatrix, its lowest eigenvalue
    does not decrease with every removal (Cauchy interlacing), so the smallest number of removals is found by bisection.
    Returns (keep[frag] boolean masks over the local states, lowest eigenvalue, number of removed states).
    """
    sector_of = [numpy.concatenate([numpy.full(sl.stop - sl.start, k) for k, sl in enumerate(slices)]) for slices in sector_slices]
    left = [numpy.array([sl.stop - sl.start for sl in slices]) for slices in sector_slices]
    candidates = []
    for w, frag, i in sorted((w, frag, i) for frag in range(2) for i, w in enumerate(weights[frag]) if w < max_weight):
        if left[frag][sector_of[frag][i]] > 1:
            left[frag][sector_of[frag][i]] -= 1
            candidates.append((frag, i))
    def keep_masks(k):
        keep = [numpy.ones(len(w), dtype=bool) for w in weights]
        for frag, i in candidates[:k]:
            keep[frag][i] = False
        return keep
    def lowest(k):
        keep = keep_masks(k)
        rows = keep[0][labels[:, 0]] & keep[1][labels[:, 1]]
        return lowest_eigenvalue(S2, rows)
    lo, hi = 0, len(candidates)
    if lowest(lo) >= min_eigval:
        hi = lo
    elif lowest(hi) >= min_eigval:
        while hi - lo > 1:    # lowest(lo) < min_eigval <= lowest(hi)
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if lowest(mid) < min_eigval else (lo, mid)
    return keep_masks(hi), lowest(hi), hi

# the sums of dimer matrices of several sets of blocks (S2H2, dL^[2]) in one pass over the sector blocks (XR_term.
# dimer_matrix with a list): the pre-contractions of all of them for a fragment transition are requested together,
# so that hummr's kernel can serve the integrals of several of them in one density pass (_kernel_batched);
# XR_JOINT_PASS=0: one pass per set of blocks
JOINT_PASS = os.environ.get("XR_JOINT_PASS", "1") == "1"

def dimer_matrix_sum(terms, dimer_sectors, matrix_timer):
    """sum over (blocks, diagrams) of XR_term.dimer_matrix(blocks, diagrams, (0,1), dimer_sectors)"""
    if JOINT_PASS:
        return XR_term.dimer_matrix(terms, None, (0,1), dimer_sectors, matrix_timer)
    return sum(XR_term.dimer_matrix(b, t, (0,1), dimer_sectors, matrix_timer) for b, t in terms)

def _s2h2(blocks, xr_order, dimer_sectors, matrix_timer):
    """S2H2 of XR[1]/[2] in the dimer-sector ordering of XR_term.dimer_matrix, including the monomer terms (blocks: the
    ST/SU/SV blocks of get_xr_H with the symmetric, biorthogonal and V_diff integrals)"""
    if xr_order == 1:
        return dimer_matrix_sum([(blocks.ST_symm, {1: D.ST1[0], 2: D.ST2[0]}), (blocks.SU_symm, {1: D.SU1[0], 2: D.SU2[0]}),
                                 (blocks.ST_bior, {2: D.ST2[1]}), (blocks.SU_bior, {2: D.SU2[1]}),
                                 (blocks.SV_diff, {1: D.SV1[0], 2: D.SV2[0]}), (blocks.SV_bior, {2: D.SV2[1]})],
                                dimer_sectors, matrix_timer)
    elif xr_order == 2:
        return dimer_matrix_sum([(blocks.ST_symm, {1: D.ST1[0], 2: D.ST2[0] + D.ST2[1]}),
                                 (blocks.SU_symm, {1: D.SU1[0], 2: D.SU2[0] + D.SU2[1]}),
                                 (blocks.ST_bior, {2: D.ST2[2]}), (blocks.SU_bior, {2: D.SU2[2]}),
                                 (blocks.SV_symm, {1: D.SV1[0], 2: D.SV2[0]}), (blocks.SV_diff, {2: D.SV2[1]}),
                                 (blocks.SV_bior, {2: D.SV2[2]})], dimer_sectors, matrix_timer)
    raise NotImplementedError(f"S2H2 is implemented for the xr orders 1 and 2, not {xr_order}")

def _product_ordering(H2blocked, dens, frag_sectors, dimer_sectors):
    """
    H2 reordered from the dimer-sector ordering of XR_term.dimer_matrix, i.e.
        for sector pair: for state0: for state1
    into the tensor-product ordering of the local fragment bases (see local_sectors)
    (rows refer to the bra states, columns to the ket states, which differ for rectangular builds)
    """
    rho0, rho1 = dens
    def product_mapping(key):
        dimer_index = {}
        idx = 0
        for (chg0, mult0), (chg1, mult1) in dimer_sectors:
            for state0 in range(rho0[key][chg0][mult0]):
                for state1 in range(rho1[key][chg1][mult1]):
                    dimer_index[(chg0, mult0, state0, chg1, mult1, state1)] = idx
                    idx += 1
        frag_states = [[(chg, mult, state) for chg, mult in frag_sectors[m] for state in range(rho[key][chg][mult])] for m, rho in enumerate(dens)]
        return [dimer_index[key0 + key1] for key0 in frag_states[0] for key1 in frag_states[1]]
    return H2blocked[numpy.ix_(product_mapping('n_states_bra'), product_mapping('n_states'))]

def _in_workers(fn, label):
    """fn() (a list of dimer matrices) in the forked workers of bridge_parallel (XR_WORKERS > 1 or run_xr(workers=...)):
    every worker evaluates the transitions of fragment 0 it owns in XR_term.dimer_matrix, the partial matrices are
    summed; serial with one worker"""
    try:
        import bridge_parallel
    except ImportError:
        return fn()
    return bridge_parallel.run(fn, label)

def _matrix_in_workers(fn, label):
    """_in_workers for one dimer matrix (fn: a linear sum of XR_term.dimer_matrix calls only, no products of them)"""
    return _in_workers(lambda: [fn()], label)[0]

def xr_H_lean(dens, monomer_charges):
    """True if the dense dimer matrices of all sector pairs (get_xr_H) would exceed XR_H_LEAN_GB (default 4) per matrix,
    so that the solvers use get_xr_H0_target instead"""
    n = [sum(sl.stop - sl.start for _, _, sl in local_sectors(rho['n_states'], monomer_charges[m])) for m, rho in enumerate(dens)]
    return 8.0 * (n[0] * n[1]) ** 2 > float(os.environ.get("XR_H_LEAN_GB", "4")) * 1e9

def get_xr_H_target(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge, **leakage_kw):
    """
    H1 and the dimer term of XR[xr_order] only in the product states of the target charge and spin (target_pairs): H2 as
    excitonic.IndexedBlock (matrix in the dimer-sector ordering of the target pairs, product indices
    target_product_index), for excitonic.fci / get_xr_states_from_H.  Neither a matrix of all sector pairs nor a
    reordered copy is formed (Cu2O2 {Cu-O2}|{Cu}: 114k product states, 34k in the target block).  XR[0]: one pass of
    XR_term.dimer_matrix over the target pairs; XR[n >= 1]: the leakage form in target mode (get_leakage_metric_H with
    target_charge, identical to get_xr_H for exact integrals; leakage_kw: its further options).
    """
    if xr_order >= 1:
        return get_leakage_metric_H(ints, dens, monomer_charges, target_multiplicity, target_charge=target_charge,
                                    metric_order=xr_order, leakage_order=xr_order, **leakage_kw)
    diag_timer, precon_timer, matrix_timer = timer(), timer(), timer()
    symm_ints, bior_ints, nuc_rep = ints
    contract_cache = precontract_S(dens, symm_ints, precon_timer)
    blk = lambda integrals, diagrams: diagrammatic_expansion.blocks(densities=dens, integrals=integrals, diagrams=diagrams,
                                                                    contract_cache=contract_cache, timings=diag_timer,
                                                                    precon_timings=precon_timer, target_multiplicity=target_multiplicity)
    ST = blk(struct(S=symm_ints.S, T=bior_ints.T), ST_diagrams)
    SU = blk(struct(S=symm_ints.S, U=bior_ints.U), SU_diagrams)
    SV = blk(struct(S=symm_ints.S, V=bior_ints.V), SV_diagrams)
    frag_sectors = [[(chg, mult) for chg, mult, _ in local_sectors(rho['n_states'], monomer_charges[m])] for m, rho in enumerate(dens)]
    H1 = [XR_term.monomer_matrix(ST, {1: D.ST1[0]}, m, frag_sectors[m], matrix_timer)
          + XR_term.monomer_matrix(SU, {1: D.SU1[0]}, m, frag_sectors[m], matrix_timer)
          + XR_term.monomer_matrix(SV, {1: D.SV1[0]}, m, frag_sectors[m], matrix_timer) for m in [0, 1]]
    pairs = target_pairs(dens, monomer_charges, target_charge, target_multiplicity)
    H2 = _matrix_in_workers(lambda: XR_term.dimer_matrix([(ST, {2: D.ST2[0]}), (SU, {2: D.SU2[0]}), (SV, {2: D.SV2[0]})], None,
                                                         (0, 1), pairs, matrix_timer), "XR[0] dimer terms (target block)")
    return H1, excitonic.IndexedBlock(H2, target_product_index(dens, monomer_charges, pairs), owned=True)

def get_xr_H0_target(ints, dens, monomer_charges, target_multiplicity, target_charge):
    """(deprecated) get_xr_H_target of XR[0], returned as H1, H2 block, its index array"""
    H1, H2 = get_xr_H_target(ints, dens, 0, monomer_charges, target_multiplicity, target_charge)
    return H1, H2.matrix, H2.index

def get_xr_H(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge=None):
    """
    target_charge: if given, XR[1]/[2] warn if the lowest eigenvalue of the inverted S2 in the block of this total
                   charge (and the multiplicities coupling to target_multiplicity) is below S_WARN_THRESH
    """
    diag_timer = timer()
    precon_timer = timer()
    matrix_timer = timer()

    symm_ints, bior_ints, nuc_rep = ints

    # The engines that build the terms
    BeN_rho = dens
    contract_cache = precontract_S(BeN_rho, symm_ints, precon_timer)
    ST_blocks_symm = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, T=symm_ints.T), diagrams=ST_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
    SU_blocks_symm = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, U=symm_ints.U), diagrams=SU_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
    SV_blocks_symm = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, V=symm_ints.V), diagrams=SV_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
    ST_blocks_bior = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, T=bior_ints.T), diagrams=ST_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
    SU_blocks_bior = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, U=bior_ints.U), diagrams=SU_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
    SV_blocks_bior = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, V=bior_ints.V), diagrams=SV_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)

    # sectors under consideration (empty sectors have already been dropped from the densities)
    frag_sectors = [[(chg, mult) for chg, mult, _ in local_sectors(rho['n_states'], monomer_charges[m])] for m, rho in enumerate(BeN_rho)]

    # the sector pairs, which cannot couple to target_multiplicity, are kept here on purpose,
    # since the tensor-product basis of excitonic.fci requires them. They just do not couple.
    dimer_sectors = [(sec0, sec1) for sec0 in frag_sectors[0] for sec1 in frag_sectors[1]]

    #########
    # Build
    #########

    if xr_order == 0:
        # XR[0] is the zeroth order of S H with the biorthogonal Hamiltonian, so the monomer terms are built with the
        # biorthogonal integrals as well (as the dimer terms); the symmetric ones would add the fragment-local part
        # of the first-order correction (h_pq - h^p_q) without its dimer counterpart (Be2 6-31G 4.5 A: -3.6 mEh)
        # Note on the bookkeeping: only H1 x 1 + 1 x H1 + H2 enters for a dimer.  In the paper (arXiv:2409.07628,
        # eqs. newexcitonic2b/c, S0HmonomerB, S0Hdimer) H1 is the isolated monomer (own nuclei, symmetric integrals,
        # as for XR[1]/[2] below) and H2 contains the fragment-local terms of the dimer with biorthogonal minus
        # symmetric integrals.  Here these fragment-local dimer terms are kept in H1 instead (biorthogonal H1, no
        # subtraction in H2), which gives the same dimer Hamiltonian, but H1 is then not the isolated-monomer
        # Hamiltonian (unlike for XR[1]/[2]).  For more than two fragments this has to follow the paper (one
        # fragment-local correction per dimer, with that dimer's biorthogonal integrals).  The embedded Davidson
        # (embedded.py, H1_other) relies on the biorthogonal H1 here.
        H1 = []
        for m in [0,1]:
            H1 += [  XR_term.monomer_matrix(ST_blocks_bior, {1: D.ST1[0]}, m, frag_sectors[m], matrix_timer) \
                   + XR_term.monomer_matrix(SU_blocks_bior, {1: D.SU1[0]}, m, frag_sectors[m], matrix_timer) \
                   + XR_term.monomer_matrix(SV_blocks_bior, {1: D.SV1[0]}, m, frag_sectors[m], matrix_timer) ]

        def dimer_terms():
            H2 = XR_term.dimer_matrix(ST_blocks_bior, {2: D.ST2[0]}, (0,1), dimer_sectors, matrix_timer)
            H2 += XR_term.dimer_matrix(SU_blocks_bior, {2: D.SU2[0]}, (0,1), dimer_sectors, matrix_timer)
            H2 += XR_term.dimer_matrix(SV_blocks_bior, {2: D.SV2[0]}, (0,1), dimer_sectors, matrix_timer)
            return [H2]
        H2blocked, = _in_workers(dimer_terms, "XR[0] dimer terms")
    elif xr_order in (1, 2):
        # as in get_xr_result.get_xr_H:  H2 = S2^-1 S2H2 - (monomer terms), with the S expansion up to xr_order
        # S2 is inverted in the bra space, i.e. for rectangular builds (bra != ket states) it is built from the
        # densities between the bra states (see build_frag_densities)
        if any(rho.get('rectangular', False) and 'bra_bra' not in rho for rho in BeN_rho):
            raise ValueError("rectangular XR[1]/[2] Hamiltonians require the bra-bra densities (build_frag_densities with xr_level >= 1)")
        for rho in BeN_rho:
            if rho.get('unspanned_sectors'):
                raise ValueError(f"the bra states do not span the ket states of the sectors (chg, mult) {rho['unspanned_sectors']}, "
                                 "which the rectangular XR[1]/[2] Hamiltonian requires (S2 is inverted in the bra space)")
        S_rho = [rho['bra_bra'] if rho.get('rectangular', False) else rho for rho in BeN_rho]
        S_cache = contract_cache if all(a is b for a, b in zip(S_rho, BeN_rho)) else precontract_S(S_rho, symm_ints, precon_timer)
        S_blocks       = diagrammatic_expansion.blocks(densities=S_rho, integrals=symm_ints.S, diagrams=S_diagrams, contract_cache=S_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
        SV_blocks_diff = diagrammatic_expansion.blocks(densities=BeN_rho, integrals=struct(S=symm_ints.S, V=bior_ints.V_diff), diagrams=SV_diagrams, contract_cache=contract_cache, timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)

        # H1: the isolated monomers (symmetric integrals, arXiv:2409.07628 eq. S0HmonomerB), subtracted again from H2
        # below; this differs from the bookkeeping of XR[0] above, see the note there
        H1 = []
        for m in [0,1]:
            H1 += [  XR_term.monomer_matrix(ST_blocks_symm, {1: D.ST1[0]}, m, frag_sectors[m], matrix_timer) \
                   + XR_term.monomer_matrix(SU_blocks_symm, {1: D.SU1[0]}, m, frag_sectors[m], matrix_timer) \
                   + XR_term.monomer_matrix(SV_blocks_symm, {1: D.SV1[0]}, m, frag_sectors[m], matrix_timer) ]

        S_diagrams_order = D.S2[1] if xr_order == 1 else D.S2[1] + D.S2[2]
        def dimer_terms():
            S2 = XR_term.dimer_matrix(S_blocks, {0: D.S0[0], 2: S_diagrams_order}, (0,1), dimer_sectors, matrix_timer)
            S2H2 = _s2h2(struct(ST_symm=ST_blocks_symm, SU_symm=SU_blocks_symm, SV_symm=SV_blocks_symm, ST_bior=ST_blocks_bior,
                                SU_bior=SU_blocks_bior, SV_bior=SV_blocks_bior, SV_diff=SV_blocks_diff), xr_order, dimer_sectors,
                         matrix_timer)
            H1_dimer = XR_term.dimer_matrix(ST_blocks_symm, {1: D.ST1[0]}, (0,1), dimer_sectors, matrix_timer)
            H1_dimer += XR_term.dimer_matrix(SU_blocks_symm, {1: D.SU1[0]}, (0,1), dimer_sectors, matrix_timer)
            H1_dimer += XR_term.dimer_matrix(SV_blocks_symm, {1: D.SV1[0]}, (0,1), dimer_sectors, matrix_timer)
            return [S2, S2H2, H1_dimer]
        S2, S2H2, H1_dimer = _in_workers(dimer_terms, f"XR[{xr_order}] dimer terms")

        # The rows/columns of the sector pairs, which cannot couple to target_multiplicity, vanish (they are only
        # kept for the tensor-product basis), so S2 is inverted on the coupling ones (identity elsewhere).
        coupling = numpy.concatenate([
            numpy.full(S_rho[0]['n_states'][chg0][mult0] * S_rho[1]['n_states'][chg1][mult1],
                       multiplicities_couple(mult0, mult1, target_multiplicity))
            for (chg0, mult0), (chg1, mult1) in dimer_sectors])
        if target_charge is not None:
            block = target_block(S_rho, dimer_sectors, target_charge, target_multiplicity)
            S2_target = S2[numpy.ix_(block, block)]
            low = numpy.linalg.eigvalsh(0.5 * (S2_target + S2_target.T))[0]
            if low < S_WARN_THRESH:
                print(f"WARNING: XR[{xr_order}]: S2^[{xr_order}] is {'indefinite' if low < 0 else 'nearly singular'} "
                      f"(lowest eigenvalue {low:.5f} in the target block), XR[{xr_order}] {'has' if low < 0 else 'may have'} spurious eigenvalues")
        S2 = S2 + numpy.diag(~coupling * 1.0)
        S2inv = qode.math.precise_numpy_inverse(S2)

        H2blocked  = S2inv @ S2H2
        H2blocked -= H1_dimer
    else:
        raise NotImplementedError(f"xr order {xr_order} is not implemented for the spin-adapted build")

    H2 = _product_ordering(H2blocked, BeN_rho, frag_sectors, dimer_sectors)

    return H1, H2

def multiplicities_couple(mult1, mult2, target_mult):
    """True if two fragment multiplicities can couple to target_mult (always for spin orbitals, i.e. None)"""
    if target_mult is None or mult1 is None or mult2 is None:
        return True
    return abs(mult1 - mult2) + 1 <= target_mult <= mult1 + mult2 - 1 and (mult1 + mult2 + target_mult) % 2 == 1

def product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity):
    """
    Boolean mask over the tensor-product basis (ordering of get_xr_H), which selects the product
    states with total charge target_charge and fragment multiplicities that can couple to
    target_multiplicity. The remaining product states are spurious: their spin-coupled states do
    not exist for this target, but they still appear in the tensor-product basis with their bare
    monomer energies (and may even be lower than the target state for non-singlet targets).
    """
    frag_states = [[(chg, mult) for chg, mult, sl in local_sectors(rho['n_states'], monomer_charges[m]) for _ in range(sl.stop - sl.start)]
                   for m, rho in enumerate(dens)]
    return numpy.array([chg0 + chg1 == target_charge and multiplicities_couple(mult0, mult1, target_multiplicity)
                        for chg0, mult0 in frag_states[0] for chg1, mult1 in frag_states[1]])

def get_xr_states_from_H(H1, H2, target_state=0, basis_mask=None, ref_vecs=None, coupling_masked=False):
    """ref_vecs: optional root following (excitonic.fci): the roots with the largest weights of these vectors (e.g. the
    XR[0] eigenvectors of the same state space) instead of the lowest ones"""
    out = struct(log=qode.util.textlog(echo=True))
    diagonalizer_timer = timer()
    if isinstance(H2, excitonic.IndexedBlock):
        basis_mask = H2.index        # (the target product states, in the order of the block: no reordered copy)
    E, T = excitonic.fci((H1,[[None,H2],[None,None]]), out, diagonalizer_timer, target_state=target_state, basis_mask=basis_mask,
                         ref_vecs=ref_vecs, coupling_masked=coupling_masked)
    get_xr_states_from_H.last_H1 = H1    # (the fragment Hamiltonians, for the state energies of the decomposition)
    out.log("\nTotal Excitonic Energy (without nuc_rep) = ", E)
    return E, T

def xr_approximated(xr_order, leakage_ints=None, metric_ints=None, leakage_v_thresh=None):
    """True if one of the approximations (pair-compressed integrals of the leakage increments or of the overlap
    terms, factorized V of the order-2 increment) applies to XR[xr_order], see get_xr_states"""
    return xr_order >= 1 and (any(k <= xr_order for k in (leakage_ints or {})) or any(k <= xr_order for k in (metric_ints or {}))
                              or (xr_order >= 2 and (leakage_v_thresh or {}).get(2) is not None))

def get_xr_states(ints, dens, xr_order, monomer_charges, target_multiplicity, target_state=0, target_charge=0,
                  leakage_ints=None, metric_ints=None, leakage_v_thresh=None, metric_terms=None, leakage_pair_slots=2.5,
                  leakage_cache=None, ref_vecs=None):
    """
    XR[xr_order] energies and states.  If one of the approximations leakage_ints (orders k <= xr_order), metric_ints
    (orders k <= xr_order) or leakage_v_thresh (xr_order 2) applies (xr_approximated), XR[n] is evaluated in the
    equivalent leakage form H0 + (S2^[n])^-1 L^[n] (get_leakage_metric_H with metric_order = leakage_order = n, which
    is identical to get_xr_H for exact integrals); since 2026-11-24 every XR[n >= 1], and with a target_charge every
    order is built only in the target product states (get_xr_H_target).  metric_terms, leakage_pair_slots: see
    get_leakage_metric_H.  leakage_cache: a dict shared by the evaluations of several orders in the same state space
    (get_leakage_metric_H cache); with it, XR[1] is evaluated in the leakage form as well, so that XR[2] reuses its
    H0, L^[1] and S2 terms.  ref_vecs: root following, see get_xr_states_from_H.
    """
    # (XR[n >= 1] always in the leakage form, identical for exact integrals: with target_charge it is built and inverted
    #  in the target block only, get_leakage_metric_H, instead of the inverse of the S2 of all sector pairs of get_xr_H)
    if xr_order >= 1:
        return get_leakage_metric_states(ints, dens, monomer_charges, target_multiplicity, target_state=target_state,
                                         target_charge=target_charge, metric_order=xr_order, leakage_order=xr_order,
                                         leakage_ints=leakage_ints, metric_ints=metric_ints, leakage_v_thresh=leakage_v_thresh,
                                         metric_terms=metric_terms, leakage_pair_slots=leakage_pair_slots, cache=leakage_cache,
                                         ref_vecs=ref_vecs)
    if target_charge is not None:
        H1, H2 = get_xr_H_target(ints, dens, 0, monomer_charges, target_multiplicity, target_charge)
        return get_xr_states_from_H(H1, H2, target_state=target_state, ref_vecs=ref_vecs)
    H1, H2 = get_xr_H(ints, dens, xr_order, monomer_charges, target_multiplicity, target_charge=target_charge)
    mask = product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity)
    return get_xr_states_from_H(H1, H2, target_state=target_state, basis_mask=mask, ref_vecs=ref_vecs)

def _int_difference(A, B, two_electron=False):
    """the integrals A - B (blocked as A, wrapped as in get_ints)"""
    from get_ints import tensor_wrapper, tensor_wrapper2
    def rule(*indices):
        return numpy.asarray(raw(A[indices])) - numpy.asarray(raw(B[indices]))
    return wrap(dynamic_array(rule, A.ranges), [cached, (tensor_wrapper2 if two_electron else tensor_wrapper)(timer())])

# leakage_v_thresh[2] also factorizes the inter-fragment blocks of V_diff - V in the order-2 diagrams SV2[1] of dL^[2]
# (otherwise only those of V in SV2[2]); XR_FACTORIZE_DV=0 switches it off
FACTORIZE_V_DIFFERENCE = os.environ.get("XR_FACTORIZE_DV", "1") == "1"

def get_leakage_metric_H(ints, dens, monomer_charges, target_multiplicity, target_charge=None, metric_order=4,
                         leakage_ints=None, metric_ints=None, leakage_v_thresh=None, leakage_order=2, metric_terms=None,
                         leakage_pair_slots=2.5, cache=None, return_parts=False):
    """
    return_parts: also return the parts of H2 (struct H0, metric, leakage in the dimer-sector ordering, frag_sectors,
                  dimer_sectors), H2 = H0 + metric^-1 leakage (xr_state_variation)
    H1, H2 (as get_xr_H) of the leakage-metric ansatz

        H = H0 + (S2^[metric_order])^-1 L^[leakage_order],    L^[n] = S2H2^[n] - S2^[n] H0

    For metric_order = leakage_order = n this is XR[n] (n = 1, 2) in the leakage form (get_xr_states uses it for the
    approximated XR orders); the leakage-metric ansatz proper is leakage_order 2 with metric_order 3 or 4.

    with the exact (biorthogonal) XR[0] Hamiltonian H0 (H1 is the one of XR[0]).  Since L^[2] contains -S2^[2] H0, this
    is S2^-1 [S2H2^[2] + sum_{k=3..n} S2_(k) H0], i.e. the S orders 3 ... n of S H are resolved with the exact
    Hamiltonian of the product space (exact for a complete fragment state space); only the leakage of these orders out
    of the product space is neglected.  (Be2 cc-pVDZ with metric_order 4: within +22 to +40 uEh of FCI at 3.0 - 4.0 A
    in the complete optimized state space, XR[2] +86 uEh at 4.0 A.)
    leakage_ints: {k: ints} the integrals (get_ints, e.g. with pair_thresh) of the order-k increment
                  L^[k] - L^[k-1] (k = 1, 2), the remaining orders with ints.  Be2 cc-pVDZ: a pair-compressed order 2
                  (pair_thresh 0.02 / 0.1) is within 10 / 50 uEh of the exact one, a compressed order 1 fails
                  (1e2 to 1e3 uEh, the small pairs couple to the large core and nuclear-attraction integrals)
    metric_ints:  {k: ints} the integrals of the order-k term of S2^[metric_order] (k = 1 ... metric_order), the
                  remaining orders with ints.  Be2 cc-pVDZ: compressed orders 3 and 4 (pair_thresh 0.1) change the
                  energy by less than 8 uEh, except for a nearly singular metric (complete state space at 3.0 A,
                  lowest eigenvalue 0.02: +50 uEh)
    leakage_v_thresh: {2: threshold}: the order-2 diagrams of the order-2 increment (the S2V terms of order 2) are
                  evaluated with the inter-fragment blocks of V factorized into (axes on one fragment) x (axes on the
                  other fragment), keeping the singular values above the threshold (precontract_pairs.
                  V_factorized_precontract); all other terms with the complete V
    leakage_pair_slots: the overlap-connected free density slots of the leakage diagrams in the basis of the pairs of
                  the pair-compressed overlap (diagrams/pair_slots.py, exact): a number r if r K <= n_orb, True always,
                  False never (faster for few pairs, lower peak memory in any case, see run_xr)
    (leakage_ints, metric_ints and leakage_v_thresh entries of orders above leakage_order / metric_order are ignored.)
    metric_terms: {k: the order-k term of S2} already computed with the integrals metric_ints.get(k, ints) for these
                  densities (overlap_terms), which are used instead of evaluating them again
    Requires the densities of xr_level 2 (xr_level 1 for leakage_order = metric_order = 1, xr_level 1 for
    metric_order 3; square, bra states = ket states).
    cache:        a dict shared by consecutive calls with the same densities, integrals and approximations (e.g. XR[1]
                  and then XR[2]): the blocks and the terms (H0, L^[1], S2 orders, dL^[2]) of the first call are reused,
                  so XR[2] after XR[1] only adds dL^[2] and S2_(2) (the dict holds them until it is dropped)
    """
    if any(rho.get('rectangular', False) for rho in dens):
        raise ValueError("the leakage-metric Hamiltonian requires square densities (bra states = ket states)")
    if leakage_order not in (1, 2):
        raise ValueError(f"leakage_order has to be 1 or 2, not {leakage_order}")
    if not leakage_order <= metric_order <= 4:
        raise ValueError(f"metric_order has to be in {leakage_order} ... 4, not {metric_order}")
    leakage_ints = {k: i for k, i in (leakage_ints or {}).items() if k <= leakage_order}
    metric_ints = {k: i for k, i in (metric_ints or {}).items() if k <= metric_order}
    if not set(leakage_ints) <= {1, 2}:
        raise ValueError(f"leakage_ints: the leakage is implemented for the orders 1 and 2, not {sorted(leakage_ints)}")
    leakage_v_thresh = {k: v for k, v in (leakage_v_thresh or {}).items() if k <= leakage_order}
    if not set(leakage_v_thresh) <= {2}:
        raise ValueError(f"leakage_v_thresh: the factorized V is implemented for the order 2, not {sorted(leakage_v_thresh)}")
    if not set(metric_ints) <= set(range(1, metric_order + 1)):
        raise ValueError(f"metric_ints: orders {sorted(metric_ints)} outside of 1 ... {metric_order}")
    diag_timer = timer()
    precon_timer = timer()
    matrix_timer = timer()

    frag_sectors = [[(chg, mult) for chg, mult, _ in local_sectors(rho['n_states'], monomer_charges[m])] for m, rho in enumerate(dens)]
    dimer_sectors = [(sec0, sec1) for sec0 in frag_sectors[0] for sec1 in frag_sectors[1]]
    # target mode (target_charge given): every dimer matrix only over the sector pairs of the target charge and coupling
    # multiplicities (target_pairs; their dimer-sector ordering is the target block of the full one), see below
    work_sectors = dimer_sectors if target_charge is None else target_pairs(dens, monomer_charges, target_charge, target_multiplicity)
    def M(blocks, terms):
        return XR_term.dimer_matrix(blocks, terms, (0,1), work_sectors, matrix_timer)

    # the blocks of every set of integrals (compressed ones only enter through their orders), and their terms
    # (the key leaves out leakage_v_thresh, which only enters dL^[2], memoized with it: filtered by the order above,
    #  it is {} for XR[1] and would otherwise drop the XR[1] terms before XR[2])
    if cache is not None and cache.get("key") != (id(dens), leakage_pair_slots):
        cache.clear()
        cache.update(key=(id(dens), leakage_pair_slots), engines={}, memo={})
    engines, memo = (cache["engines"], cache["memo"]) if cache is not None else ({}, {})
    def engine(i):
        if id(i) not in engines:
            symm_ints, bior_ints, _ = i
            S = symm_ints.S
            contract_cache = precontract_S(dens, symm_ints, precon_timer)
            def B(integrals, diagrams):
                blocks = diagrammatic_expansion.blocks(densities=dens, integrals=integrals, diagrams=diagrams, contract_cache=contract_cache,
                                                       timings=diag_timer, precon_timings=precon_timer, target_multiplicity=target_multiplicity)
                blocks._supersys_info.pair_slots = leakage_pair_slots    # (diagrams/pair_slots.py)
                return blocks
            engines[id(i)] = struct(B=B, contract_cache=contract_cache,
                                    S=S_term_blocks(dens, symm_ints, diag_timer, precon_timer, target_multiplicity),
                                    ST_symm=B(struct(S=S, T=symm_ints.T), ST_diagrams), SU_symm=B(struct(S=S, U=symm_ints.U), SU_diagrams),
                                    SV_symm=B(struct(S=S, V=symm_ints.V), SV_diagrams), ST_bior=B(struct(S=S, T=bior_ints.T), ST_diagrams),
                                    SU_bior=B(struct(S=S, U=bior_ints.U), SU_diagrams), SV_bior=B(struct(S=S, V=bior_ints.V), SV_diagrams),
                                    SV_diff=B(struct(S=S, V=bior_ints.V_diff), SV_diagrams))
        return engines[id(i)]
    def term(i, name, f):
        if target_charge is not None:
            name = (name, "target", target_charge, target_multiplicity)
        if (id(i), name) not in memo:
            memo[id(i), name] = f()
        return memo[id(i), name]
    def S_order(i, k):
        """the order-k term of S2 (k = 0: the identity; symmetric, see overlap_terms)"""
        return term(i, ("S", k), lambda: _matrix_in_workers(lambda: XR_term.dimer_matrix(
            engine(i).S, {0: D.S0[0]} if k == 0 else {2: D.S2[k]}, (0,1), dimer_sectors, matrix_timer, symmetric=True),
            f"S2 order {k}"))
    for k, matrix in (metric_terms or {}).items():
        if isinstance(k, int) and k <= metric_order:      # (the full terms; the target-block ones below)
            memo[id(metric_ints.get(k, ints)), ("S", k)] = matrix
    # target mode (target_charge given): S2 conserves the total charge and the sector pairs, which do not couple to
    # target_multiplicity, only have identity rows in the metric, so the target block of metric^-1 L is exactly
    # metric_tb^-1 L_tb, and L_tb = S2H2_tb - S_tb H0_tb; only the target blocks of the S2 terms (target_S_term, shared
    # with overlap_matrices through metric_terms), of L and of the metric are formed and inverted.  Outside the target
    # block H2 is H0 alone (these product states are outside the basis mask of every diagonalization)
    tb = target_charge is not None
    if tb:
        for k in range(metric_order + 1):
            key = target_S_key(target_charge, target_multiplicity, k)
            if metric_terms and key in metric_terms:
                memo[id(metric_ints.get(k, ints)), (("S_tb", k), "target", target_charge, target_multiplicity)] = metric_terms[key]
    def S_tb(i, k):
        """the order-k term of S2 in the target block"""
        def f():
            T = target_S_term(engine(i).S, dens, monomer_charges, target_multiplicity, target_charge, k, matrix_timer)
            if metric_terms is not None and i is metric_ints.get(k, ints):
                metric_terms[target_S_key(target_charge, target_multiplicity, k)] = T
            return T
        return term(i, ("S_tb", k), f)
    def H0(i, monomer=True):
        """the XR[0] Hamiltonian (dimer-sector ordering) with or without the monomer terms"""
        e = engine(i)
        def f():
            # (one pass over the sector blocks for the sum of the three terms: one matrix, not three)
            terms = {1: D.ST1[0], 2: D.ST2[0]} if monomer else {2: D.ST2[0]}
            return XR_term.dimer_matrix([(e.ST_bior, terms), (e.SU_bior, {k: {1: D.SU1, 2: D.SU2}[k][0] for k in terms}),
                                         (e.SV_bior, {k: {1: D.SV1, 2: D.SV2}[k][0] for k in terms})], None, (0,1),
                                        work_sectors, matrix_timer)
        return term(i, ("H0", monomer), lambda: _matrix_in_workers(f, "H0"))
    def L1(i):
        # (the dimer matrices in the workers first, the products of them afterwards in this process)
        def f():
            L = _matrix_in_workers(lambda: _s2h2(engine(i), 1, work_sectors, matrix_timer), "S2H2^[1]")
            S01 = S_tb(i, 0) + S_tb(i, 1) if tb else S_order(i, 0) + S_order(i, 1)
            L -= S01 @ H0(i)
            return L
        return term(i, "L1", f)
    def dL2(i):
        """L^[2] - L^[1]: only the terms of S2H2 that change from XR[1] to XR[2] (_s2h2), i.e. the order-2 diagrams and
        the orders 0 and 1 with the integrals that change between them (as differences), and S2_(2) H0"""
        def f():
            symm_ints, bior_ints, _ = i
            e, S = engine(i), symm_ints.S
            dT = _int_difference(symm_ints.T, bior_ints.T)
            dU = _int_difference(symm_ints.U, bior_ints.U)
            dV0 = _int_difference(symm_ints.V, bior_ints.V_diff, two_electron=True)
            dV1 = _int_difference(bior_ints.V_diff, bior_ints.V, two_electron=True)
            def SV_factorized(V):
                blocks = V_factorized_blocks(dens, struct(S=S, V=V), SV_diagrams, e.contract_cache, diag_timer, precon_timer,
                                             target_multiplicity, leakage_v_thresh[2])
                blocks._supersys_info.pair_slots = leakage_pair_slots
                return blocks
            if leakage_v_thresh.get(2) is None:
                SV_bior, SV_dV1 = e.SV_bior, e.B(struct(S=S, V=dV1), SV_diagrams)
            else:
                SV_bior = SV_factorized(bior_ints.V)
                # (the order-2 diagrams with V_diff - V: ~40 % of the wall time of the naphthalene dimer with the
                #  complete V, see FACTORIZE_V_DIFFERENCE)
                SV_dV1 = SV_factorized(dV1) if FACTORIZE_V_DIFFERENCE else e.B(struct(S=S, V=dV1), SV_diagrams)
            dS2H2 = _matrix_in_workers(lambda: dimer_matrix_sum(
                [(e.B(struct(S=S, T=dT), ST_diagrams), {2: D.ST2[1]}), (e.ST_bior, {2: D.ST2[2]}),
                 (e.B(struct(S=S, U=dU), SU_diagrams), {2: D.SU2[1]}), (e.SU_bior, {2: D.SU2[2]}),
                 (e.B(struct(S=S, V=dV0), SV_diagrams), {1: D.SV1[0], 2: D.SV2[0]}),
                 (SV_dV1, {2: D.SV2[1]}), (SV_bior, {2: D.SV2[2]})], work_sectors, matrix_timer), "dS2H2^[2]")
            dS2H2 -= (S_tb(i, 2) if tb else S_order(i, 2)) @ H0(i)
            return dS2H2
        return term(i, ("dL2", repr(leakage_v_thresh)), f)

    leakage = L1(leakage_ints.get(1, ints))
    if leakage_order == 2:
        leakage = leakage + dL2(leakage_ints.get(2, ints))
    if tb:
        metric = sum(S_tb(metric_ints.get(k, ints), k) for k in range(metric_order + 1))
        metric = 0.5 * (metric + metric.T)
        low = numpy.linalg.eigvalsh(metric)[0]
        if low < S_WARN_THRESH:
            print(f"WARNING: {'leakage metric' if metric_order > leakage_order else f'XR[{metric_order}] (leakage form)'}: S2^[{metric_order}] is {'indefinite' if low < 0 else 'nearly singular'} "
                  f"(lowest eigenvalue {low:.5f} in the target block), the energy {'has' if low < 0 else 'may have'} spurious eigenvalues")
        e = engine(ints)
        H1 = [  XR_term.monomer_matrix(e.ST_bior, {1: D.ST1[0]}, m, frag_sectors[m], matrix_timer)
              + XR_term.monomer_matrix(e.SU_bior, {1: D.SU1[0]}, m, frag_sectors[m], matrix_timer)
              + XR_term.monomer_matrix(e.SV_bior, {1: D.SV1[0]}, m, frag_sectors[m], matrix_timer) for m in [0,1]]
        H0_dimer = H0(ints, monomer=False)
        H2 = numpy.linalg.solve(metric, leakage)
        H2 += H0_dimer
        index = target_product_index(dens, monomer_charges, work_sectors)
        if return_parts:
            return H1, excitonic.IndexedBlock(H2, index, owned=True), \
                   struct(H0=H0_dimer, metric=metric, leakage=leakage, tb=True, pairs=work_sectors, index=index,
                          frag_sectors=frag_sectors, dimer_sectors=dimer_sectors)
        return H1, excitonic.IndexedBlock(H2, index, owned=True)
    metric = sum(S_order(metric_ints.get(k, ints), k) for k in range(metric_order + 1))
    metric = 0.5 * (metric + metric.T)

    # (as for XR[1]/[2] in get_xr_H, the metric is inverted on the sector pairs, which can couple to target_multiplicity)
    coupling = numpy.concatenate([numpy.full(dens[0]['n_states'][chg0][mult0] * dens[1]['n_states'][chg1][mult1],
                                             multiplicities_couple(mult0, mult1, target_multiplicity))
                                  for (chg0, mult0), (chg1, mult1) in dimer_sectors])
    if target_charge is not None:
        block = target_block(dens, dimer_sectors, target_charge, target_multiplicity)
        low = numpy.linalg.eigvalsh(metric[numpy.ix_(block, block)])[0]
        if low < S_WARN_THRESH:
            print(f"WARNING: {'leakage metric' if metric_order > leakage_order else f'XR[{metric_order}] (leakage form)'}: S2^[{metric_order}] is {'indefinite' if low < 0 else 'nearly singular'} "
                  f"(lowest eigenvalue {low:.5f} in the target block), the energy {'has' if low < 0 else 'may have'} spurious eigenvalues")
    metric = metric + numpy.diag(~coupling * 1.0)

    e = engine(ints)
    H1 = [  XR_term.monomer_matrix(e.ST_bior, {1: D.ST1[0]}, m, frag_sectors[m], matrix_timer)
          + XR_term.monomer_matrix(e.SU_bior, {1: D.SU1[0]}, m, frag_sectors[m], matrix_timer)
          + XR_term.monomer_matrix(e.SV_bior, {1: D.SV1[0]}, m, frag_sectors[m], matrix_timer) for m in [0,1]]
    H0_dimer = H0(ints, monomer=False)
    H2blocked = H0_dimer + numpy.linalg.solve(metric, leakage)
    if return_parts:
        return H1, _product_ordering(H2blocked, dens, frag_sectors, dimer_sectors), \
               struct(H0=H0_dimer, metric=metric, leakage=leakage, tb=None, frag_sectors=frag_sectors, dimer_sectors=dimer_sectors)
    return H1, _product_ordering(H2blocked, dens, frag_sectors, dimer_sectors)


def xr_state_variation(H1, parts, dens, monomer_charges, target_charge, target_multiplicity, target_state, ref_vecs, energy,
                       drops=(1, 2)):
    """
    the variation of a K = 0 XR energy (leakage form, parts of get_leakage_metric_H(return_parts=True)) with the fragment
    state space: E after dropping the last k = drops states of one sector of one fragment (each sector of each fragment
    separately, every sector keeps one state; no reoptimization), with root following (ref_vecs).  Dropping states is
    exact on the built matrices: the product states are removed from the metric (identity rows and columns), the
    leakage (zero) and the basis mask, so that H2 = H0 + metric^-1 leakage is the one of the smaller state space.
    Returns (min, max) of E - energy (per target root), the number of evaluations and the cases [(fragment, sector,
    k, E - energy)].
    """
    frag_sectors, dimer_sectors = parts.frag_sectors, parts.dimer_sectors
    target = getattr(parts, "pairs", None) is not None      # (target mode of get_leakage_metric_H: the target pairs only)
    rows_sectors = parts.pairs if target else dimer_sectors
    blocked = [(m0, s0, m1, s1) for m0, m1 in rows_sectors for s0 in range(dens[0]['n_states'][m0[0]][m0[1]])
               for s1 in range(dens[1]['n_states'][m1[0]][m1[1]])]
    frag_states = [[(sec, i) for sec in frag_sectors[m] for i in range(rho['n_states'][sec[0]][sec[1]])] for m, rho in enumerate(dens)]
    mask0 = product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity)
    out = struct(log=lambda *a, **k: None)
    diffs, n_eval, cases = [], 0, []
    for f in (0, 1):
        for sec in frag_sectors[f]:
            n = dens[f]['n_states'][sec[0]][sec[1]]
            for k in drops:
                if n - k < 1:
                    continue
                gone = lambda key, i: key == sec and i >= n - k
                rm = numpy.array([gone(b[2 * f], b[2 * f + 1]) for b in blocked], dtype=bool)
                if not rm.any():
                    continue
                metric = parts.metric.copy(); leakage = parts.leakage.copy()
                metric[rm, :] = 0; metric[:, rm] = 0; metric[rm, rm] = 1
                leakage[rm, :] = 0; leakage[:, rm] = 0
                H2b = numpy.linalg.solve(metric, leakage); H2b += parts.H0
                if target:
                    keep = ~rm
                    H2 = excitonic.IndexedBlock(H2b[numpy.ix_(keep, keep)], parts.index[keep], owned=True)
                    H2b = None
                    E, _ = excitonic.fci((H1, [[None, H2], [None, None]]), out, timer(), target_state=target_state,
                                         ref_vecs=ref_vecs)
                else:
                    H2 = _product_ordering(H2b, dens, frag_sectors, dimer_sectors); H2b = None
                    rm_p = numpy.array([gone(*a if f == 0 else b) for a in frag_states[0] for b in frag_states[1]])
                    E, _ = excitonic.fci((H1, [[None, H2], [None, None]]), out, timer(), target_state=target_state,
                                         basis_mask=mask0 & ~rm_p, ref_vecs=ref_vecs)
                diffs.append(numpy.atleast_1d(numpy.real(E) - numpy.real(energy)))
                cases.append((f, sec, k, diffs[-1]))
                n_eval += 1
    if not diffs:
        return None, 0, []
    d = numpy.array(diffs)
    return (d.min(0), d.max(0)), n_eval, cases

def get_leakage_metric_states(ints, dens, monomer_charges, target_multiplicity, target_state=0, target_charge=0, metric_order=4,
                              leakage_ints=None, metric_ints=None, leakage_v_thresh=None, leakage_order=2, metric_terms=None,
                              leakage_pair_slots=2.5, cache=None, ref_vecs=None):
    """get_xr_states for the leakage-metric Hamiltonian (get_leakage_metric_H); ref_vecs: see get_xr_states_from_H"""
    H1, H2 = get_leakage_metric_H(ints, dens, monomer_charges, target_multiplicity, target_charge=target_charge,
                                  metric_order=metric_order, leakage_ints=leakage_ints, metric_ints=metric_ints,
                                  leakage_v_thresh=leakage_v_thresh, leakage_order=leakage_order, metric_terms=metric_terms,
                                  leakage_pair_slots=leakage_pair_slots, cache=cache)
    mask = product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity)
    return get_xr_states_from_H(H1, H2, target_state=target_state, basis_mask=mask, ref_vecs=ref_vecs)
