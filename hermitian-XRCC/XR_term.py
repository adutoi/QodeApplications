#    (C) Copyright 2023, 2025 Anthony D. Dutoi and Marco Bauer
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

import heap
import numpy
import opt_einsum as oe
import state_window
import precontract as _precontract
import os as _os
import time as _time

# XR_DIAGRAM_PROFILE=1: wall time per diagram name in _evaluate_block, split into the block lookup (the diagram's
# contraction incl. the pre-contractions it triggers first) and the accumulation into the sector block
# (diagram name -> [calls, lookup s, accumulation s, largest block bytes]; reset/read by the caller)
DIAGRAM_PROFILE = {} if _os.environ.get("XR_DIAGRAM_PROFILE", "") == "1" else None
# dimer_matrix drops the memoized dimer diagram blocks of a sector pair once its sector block is complete
# (diagrammatic_expansion.blocks.drop_sector_results; 2026-12-10).  Without it every dense block of every diagram stayed
# alive with its blocks object: the leakage-form XR[2] at K = 0 held ~#diagrams x the matrix (58 GB of 88 GB,
# [Cu(hfac)2]-nitroxide row-3 triplet at 298 K).  Cost: a later dimer_matrix call over the same blocks and diagrams
# evaluates them again (H0 without the monomer terms after H0 with them).  XR_DROP_DIMER_RESULTS=0: kept, as before.
DROP_DIMER_RESULTS = _os.environ.get("XR_DROP_DIMER_RESULTS", "1") != "0"
# With DROP_DIMER_RESULTS (the block is not kept anyway), a dimer diagram is added into the sector block term by term
# (diagrammatic_expansion._multiplicities.add_into, 2026-12-14): the sector block, the diagram block and its newest term
# block were alive together, 36 GB per sector pair in the weak bridge terms of the [Cu(hfac)2]-nitroxide row-3 30 K K1
# triplet (12 GB blocks; the H_weak peaks 66 -> 106 GB), now the sector block and one term block, 24 GB.  Equal to
# rounding, not bitwise (another order of the additions).  XR_ADD_INTO=0: the diagram block formed first, as before.
# Still a lot to gain: the term block is a full-size temporary too; evaluated straight into the sector block (see the
# TODO at add_into) only the sector block would remain, 12 GB.
ADD_INTO = _os.environ.get("XR_ADD_INTO", "1") != "0"
from qode.util import recursive_looper, compound_range

def _can_couple_to_target(multiplicities, target_mult):
    """
    Return True if the fragment multiplicities can couple to target_mult.

    Multiplicities are 2S+1, so for two fragments m1 and m2 the allowed
    total multiplicities are

        |m1-m2|+1, |m1-m2|+3, ..., m1+m2-1.

    For more than two fragments, couple them successively.

    If any multiplicity is None, the calculation is unrestricted and
    this spin-adapted selection rule is not applied.
    """

    if target_mult is None:
        return True

    if any(mult is None for mult in multiplicities):
        return True

    possible = {multiplicities[0]}

    for mult in multiplicities[1:]:
        new_possible = set()

        for m in possible:
            lo = abs(m - mult) + 1
            hi = m + mult - 1

            for total in range(lo, hi + 1, 2):
                new_possible.add(total)

        possible = new_possible

        if not possible:
            return False

    return target_mult in possible


def _multiplicity_block_is_zero(subsys_transitions, target_mult):
    """
    Return True if the bra/ket multiplicity sectors cannot contribute
    to a scalar Hamiltonian matrix element in the requested total-spin
    sector.
    """

    bra_mults = [
        transition[0][1]
        for transition in subsys_transitions
    ]

    ket_mults = [
        transition[1][1]
        for transition in subsys_transitions
    ]

    return (
        not _can_couple_to_target(bra_mults, target_mult)
        or
        not _can_couple_to_target(ket_mults, target_mult)
    )

def _evaluate_block(result, op_blocks, frag_order, active_diagrams, subsys_indices, subsys_transitions, timings, bra_det=False, ket_det=False, apply_target_multiplicity_filter=True):
    # Can handle (sub)systems with any number of fragments using diagrams of any fragment order.
    # So can use for trimer_matrix, etc.
    # !!! Phases for some fragment_order < subsystem_size have not yet been coded in (easy)!
    full = slice(None)
    def ascending(array):
        ascending = True
        if len(array)>1:
            v = array[0]
            for a in array[1:]:
                if a<=v:  ascending = False
                v = a
        return ascending
    #
    rho = op_blocks.densities
    m = subsys_indices    # alias makes code more readable
    n_frag = len(m)
    # (spin-orbital fragment states have the multiplicity None)
    n_states_i = [
        state_window.n_bra(rho[m[x]], chg_i, mult_i)    # (the bra states of a state window, see state_window.py)
        for x,((chg_i,mult_i), _) in enumerate(subsys_transitions)
    ]

    n_states_j = [
        rho[m[x]]['n_states'][chg_j][mult_j]
        for x,(_, (chg_j,mult_j)) in enumerate(subsys_transitions)
    ]
    loops = [(m_,range(n_frag)) for m_ in range(frag_order)]
    def kernel(*frags):
        nonlocal result
        if ascending(frags):    # only loop over unique groups of size frag_order
            other_charges_match = True
            frags_chgs_i, frags_chgs_j = 0, 0
            for x,((chg_i,mult_i),(chg_j,mult_j)) in enumerate(subsys_transitions):
                if x not in frags:
                    if chg_i!=chg_j:  other_charges_match = False
                    if mult_i!=mult_j:other_charges_match = False
                else:
                    frags_chgs_i += chg_i
                    frags_chgs_j += chg_j
                # TODO: make similar test for multiplicities, but that is not quite that simple.
                # One could of course check for all possible multiplicity combinations with the
                # environment, but one probably gets all the contributions already from having the
                # spectator fragments in their ground state, along with their corresponding mult,
                # since the fragments are expected to be weakly coupled and charge transfer as well
                # as spin-flips are only induced by excitations, originating from correlations, which
                # are only part of the active (non-spectator) fragments.
                # TODO: the following charges test only tests, whether the charges are symmetric, which
                # is not general, because also frags of differing frags_chgs can couple!!!
            if other_charges_match and frags_chgs_i==frags_chgs_j:
                # TODO: Once the basis is not required to be the entire tensor product basis
                # anymore, the non-zero sectors can simply be filtered out earlier.
                if apply_target_multiplicity_filter:
                    if _multiplicity_block_is_zero(
                        subsys_transitions,
                        op_blocks.target_multiplicity,
                    ):
                        return
                block = None
                # (result seen with the bra and ket axes of all fragments, as a view; None if that view would need a
                #  copy, or for the determinant variants and blocks with spectator fragments: then the general path)
                direct = None
                if not (bra_det or ket_det) and len(frags) == n_frag:
                    direct = result.view()
                    try:
                        direct.shape = tuple(n_states_i + n_states_j)
                    except AttributeError:
                        direct = None
                for diagram in active_diagrams:
                    timings.start()
                    #diagram_block = op_blocks[tuple(m[x] for x in frags)][tuple(subsys_transitions[x] for x in frags)][diagram]
                    subsys_trans_frags = [subsys_transitions[x] for x in frags]
                    subsys_chgs = tuple((chg_i, chg_j) for ((chg_i,_),(chg_j,_)) in subsys_trans_frags)
                    subsys_mults = tuple((mult_i, mult_j) for ((_,mult_i),(_,mult_j)) in subsys_trans_frags)
                    
                    if ADD_INTO and direct is not None and DROP_DIMER_RESULTS and len(frags) > 1 \
                            and DIAGRAM_PROFILE is None:
                        # (the terms of the diagram added into result one by one, the diagram block never formed,
                        #  see ADD_INTO; False: not of result's shape, memoized now, the general path below)
                        mobj = op_blocks[tuple(m[x] for x in frags)][subsys_chgs][subsys_mults]
                        if hasattr(mobj, "add_into") and mobj.add_into(diagram, direct):
                            mobj.drop(diagram)
                            timings.record("block evaluation")
                            continue
                    if DIAGRAM_PROFILE is not None:
                        _t0 = _time.perf_counter()
                    diagram_block = op_blocks[tuple(m[x] for x in frags)][subsys_chgs][subsys_mults][diagram]
                    if DIAGRAM_PROFILE is not None and diagram_block is not None:
                        diagram_block = numpy.asarray(diagram_block)
                        _t1 = _time.perf_counter()
                        _prof = DIAGRAM_PROFILE.setdefault(diagram, [0, 0.0, 0.0, 0])
                        _prof[0] += 1
                        _prof[1] += _t1 - _t0
                        _prof[3] = max(_prof[3], diagram_block.nbytes)
                    timings.record("block evaluation")
                    if diagram_block is not None and direct is not None:
                        # all fragments active (the dimer blocks): the einsum below would be a plain copy into a
                        # zeroed block, added to result after; add the diagram block into result directly instead
                        db = numpy.asarray(diagram_block)
                        if db.shape == direct.shape:
                            direct += db
                            if DROP_DIMER_RESULTS and len(frags) > 1:
                                # (a block of all fragments is requested once per sector pair: forgotten now, not
                                #  after all diagrams of the pair, see DROP_DIMER_RESULTS)
                                db = diagram_block = None
                                mobj = op_blocks[tuple(m[x] for x in frags)][subsys_chgs][subsys_mults]
                                if hasattr(mobj, "drop"):
                                    mobj.drop(diagram)
                            continue
                    if diagram_block is not None:
                        if block is None:
                            if bra_det:
                                block = numpy.zeros(n_states_i)    # make ndarray
                            elif ket_det:
                                block = numpy.zeros(n_states_j)    # make ndarray
                            else:
                                block = numpy.zeros(n_states_i+n_states_j)    # concatenate lists and make ndarray
                        # !!! phases not yet implemented should be handled here.
                        #count = 0
                        if not (bra_det or ket_det):
                            # the spectator fragments contribute their bra-ket overlap (identity for the same bra
                            # and ket states), i.e. block[bra..., ket...] += diagram_block[frags] * prod_x S_x
                            letters = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
                            bra_l = [next(letters) for _ in range(n_frag)]
                            ket_l = [next(letters) for _ in range(n_frag)]
                            operands = [numpy.asarray(diagram_block)]
                            subscripts = ["".join(bra_l[f] for f in frags) + "".join(ket_l[f] for f in frags)]
                            for x, ((chg_x, mult_x), _) in enumerate(subsys_transitions):
                                if x not in frags:
                                    operands.append(numpy.asarray(state_window.overlap(rho[m[x]], chg_x, mult_x)))
                                    subscripts.append(bra_l[x] + ket_l[x])
                            block += oe.contract(",".join(subscripts) + "->" + "".join(bra_l + ket_l), *operands)
                            if DIAGRAM_PROFILE is not None:
                                DIAGRAM_PROFILE[diagram][2] += _time.perf_counter() - _t1
                            continue
                        for J in compound_range([range(n) for n in n_states_j], inactive=frags):    # with frags of interest inactive, i vs j does not matter here
                            for frag in frags:  J[frag] = full
                            if bra_det or ket_det:
                                indices = tuple(J)
                            else:
                                indices = tuple(J+J)    # concatenate J with itself for "diagonal" element (wrt specified indices)
                            #try:
                            #if block[indices].shape != diagram_block.shape and len(diagram_block.shape) < 4:
                            #    print(block[indices].shape, diagram_block.shape)
                            #    diagram_block = diagram_block.T
                            #    print("diagram block has been transposed...this is just a test...why does it require transposing after all??????")
                            #try:
                            block[indices] += diagram_block
                            #    print("worked")
                            #except:
                            #    print(indices, block[indices], diagram_block)
                            #except IndexError:
                            #    print(indices)
                            #    count += 1
                            #    if count >= 130:
                            #        raise IndexError("blablabla")
                if block is not None:
                    if bra_det:
                        block = block.reshape(numpy.prod(n_states_i))
                    elif ket_det:
                        block = block.reshape(numpy.prod(n_states_j))
                    else:
                        block = block.reshape(numpy.prod(n_states_i), numpy.prod(n_states_j))
                    result += block
    recursive_looper(loops, kernel)

def _mirror_upper(a, rows=2048):
    """a[i, j] = a[j, i] for i > j, in place and in row strips (the same values as numpy.triu(a) + numpy.triu(a, 1).T,
    which forms three more arrays of the size of a: 12 GB sector blocks of the weak bridge terms of the
    [Cu(hfac)2]-nitroxide row-3 space at 30 K)"""
    n = a.shape[0]
    for i0 in range(0, n, rows):
        i1 = min(n, i0 + rows)
        if i0:
            a[i0:i1, :i0] = a[:i0, i0:i1].T
        t = a[i0:i1, i0:i1]
        t[...] = numpy.triu(t) + numpy.triu(t, 1).T

# ---------------------------------------------------------------------------------------------------------------------
# State chunks (state_window.py): a sector block whose largest intermediate (estimated from the numbers of states and
# orbitals and the orbital indices of its diagrams) would exceed state_window.chunk_bytes() is evaluated over ranges of
# the bra states of one fragment: the one with the larger estimate.  The other fragment's intermediates are formed
# once, at the first chunk, and pinned in the caches of precontract until the block is done, since every chunk
# requests them again.  The partition of a fragment transition is kept (_partitions), so that a chunk recurs with the
# same rows in the next block of the transition and finds its intermediates; it is refined from the largest
# intermediate measured in a chunk (state_window.note).
# ---------------------------------------------------------------------------------------------------------------------
_partitions = {}    # (fragment, bra sector, ket sector, orbital indices) -> bytes per bra state (measured or estimated)
_block_orbs = {}    # (id(op_blocks), labels) -> largest number of orbital indices of an intermediate

def _orbital_indices(terms_list):
    k = 0
    for blocks_t, diagrams_t in terms_list:
        key = (id(blocks_t), tuple((fo, tuple(labels)) for fo, labels in sorted(diagrams_t.items())))
        if key not in _block_orbs:
            _block_orbs[key] = state_window.block_orbital_indices(blocks_t, diagrams_t)
        k = max(k, _block_orbs[key])
    return k

def _chunk_plan(terms_list, rhos, subsys_indices, subsys_transitions):
    """None (the block is evaluated whole) or (position c of the chunked fragment, bytes per bra state, the estimate
    of the other fragments' intermediates, the partition key, outer); outer: None, or for a dimer block whose other
    fragment is too large to be evaluated whole as well (PEAK_FACTOR times its estimate above OUTER_FRACTION of the
    threshold) (its position, bytes per bra state, partition key): its bra states are chunked as well (outer loop)"""
    if state_window.chunk_bytes() is None:
        return None
    k = _orbital_indices(terms_list)
    est = []
    for rho, ((chg_i, mult_i), (chg_j, mult_j)) in zip(rhos, subsys_transitions):
        est.append(state_window.estimate(rho['n_states_bra'][chg_i][mult_i], rho['n_states'][chg_j][mult_j],
                                         state_window.n_orbitals(rho), k))
    state_window.STATS["blocks"] += 1
    if state_window.PEAK_FACTOR * sum(est) <= state_window.chunk_bytes():
        return None
    def rows_and_key(x):
        (chg_i, mult_i), (chg_j, mult_j) = subsys_transitions[x]
        n = rhos[x]['n_states_bra'][chg_i][mult_i]
        key = (subsys_indices[x], (chg_i, mult_i), (chg_j, mult_j), k)
        return n, key, _partitions.get(key, est[x] / max(n, 1))
    c = int(numpy.argmax(est))
    n_rows, key, per_row = rows_and_key(c)
    if n_rows < 2:
        return None
    other = sum(est) - est[c]
    outer = None
    if len(rhos) == 2:
        o = 1 - c
        n_o, key_o, per_row_o = rows_and_key(o)
        if n_o >= 2 and state_window.PEAK_FACTOR * n_o * per_row_o > OUTER_FRACTION * state_window.chunk_bytes():
            outer = (o, per_row_o, key_o)
    return c, per_row, other, key, outer

# (two-sided chunks: the share of the threshold for PEAK_FACTOR times the intermediates of the outer fragment's chunk;
#  Be2 cc-pVTZ 3.0 A K = 2 bridge, sectors (0, 1) of 58 states on both fragments: the intermediate of the unchunked
#  fragment of the order-2 diagram s01s01v1100 alone was 22 GB, an out-of-memory kill at 90 GB with one-sided chunks)
OUTER_FRACTION = 0.5

def _evaluate_chunked(evaluate, result, plan, rhos, subsys_indices, subsys_transitions):
    """evaluate(sub_result) over the state chunks of plan (see _chunk_plan); result rows: i_0 * n_1 + i_1"""
    c, per_row, other, key, outer = plan
    n_b = [rho['n_states_bra'][sec[0][0]][sec[0][1]] for rho, sec in zip(rhos, subsys_transitions)]
    if outer is None:
        # the other fragments whole, their intermediates pinned for all chunks
        others = [x for x in range(len(rhos)) if x != c]
        pins = [(subsys_indices[x], tuple(subsys_transitions[x])) for x in others]
        for pin in pins:
            _precontract.pin(*pin)
        state_window.STATS["chunked"] += 1
        try:
            _inner_chunks(evaluate, result, c, per_row, other, key, rhos, subsys_indices, subsys_transitions, n_b,
                          [range(n) for n in n_b])
        finally:
            for pin in pins:
                _precontract.unpin(*pin)
        return
    # two-sided: the outer fragment o in chunks as well, the intermediates of its chunk pinned for the inner chunks
    # of c and dropped after them
    o, per_row_o, key_o = outer
    bra_o = subsys_transitions[o][0]
    pin = (subsys_indices[o], tuple(subsys_transitions[o]))
    state_window.STATS["chunked"] += 1
    state_window.STATS["two-sided"] = state_window.STATS.get("two-sided", 0) + 1
    start_o = 0
    while start_o < n_b[o]:
        rows_o = int(max(1, (OUTER_FRACTION * state_window.chunk_bytes()) // (state_window.PEAK_FACTOR * per_row_o)))
        stop_o = min(n_b[o], start_o + rows_o)
        w_o = state_window.activate(rhos[o], subsys_indices[o], bra_o, start_o, stop_o)
        _precontract.pin(*pin)
        try:
            ranges = [range(n) for n in n_b]
            ranges[o] = range(start_o, stop_o)
            _inner_chunks(evaluate, result, c, per_row, per_row_o * (stop_o - start_o), key, rhos, subsys_indices,
                          subsys_transitions, n_b, ranges)
        finally:
            _precontract.unpin(*pin)
            _precontract.release_window(subsys_indices[o], w_o.token)
            state_window.deactivate(w_o)
        state_window.STATS["outer chunks"] = state_window.STATS.get("outer chunks", 0) + 1
        if w_o.peak > 0:
            per_row_o = max(per_row_o if key_o in _partitions else 0.0, w_o.peak / (stop_o - start_o))
            _partitions[key_o] = per_row_o
        start_o = stop_o

def _inner_chunks(evaluate, result, c, per_row, other, key, rhos, subsys_indices, subsys_transitions, n_b, ranges):
    """evaluate over the chunks of the bra states of fragment c, the other fragments restricted to ranges (their bra
    states in the active windows, all of them otherwise); the rows of a chunk added into result"""
    bra_sec = subsys_transitions[c][0]
    n_rows = n_b[c]
    start = 0
    while start < n_rows:
        stop = start + state_window.rows_per_chunk(n_rows - start, per_row, other)
        w = state_window.activate(rhos[c], subsys_indices[c], bra_sec, start, stop)
        try:
            sub = list(ranges)
            sub[c] = range(start, stop)
            if c == 0 and all(len(r) == n for r, n in zip(sub[1:], n_b[1:])):
                # (a contiguous range of rows: evaluated in place)
                n_rest = int(numpy.prod(n_b[1:]))
                evaluate(result[start * n_rest:stop * n_rest, :])
            else:
                part = numpy.zeros((int(numpy.prod([len(r) for r in sub])), result.shape[1]))
                evaluate(part)
                grids = numpy.meshgrid(*[numpy.asarray(r) for r in sub], indexing="ij")
                rows = numpy.ravel_multi_index(grids, n_b).ravel()
                result[rows, :] += part
        finally:
            state_window.deactivate(w)
        state_window.STATS["chunks"] += 1
        # (the largest intermediate of the chunk sizes the following chunks, and those of the next blocks)
        if w.peak > 0:
            per_row = max(per_row if key in _partitions else 0.0, w.peak / (stop - start))
            _partitions[key] = per_row
        start = stop

def monomer_matrix(
    op_blocks,
    active_diagrams,
    subsys_index,
    monomer_sectors,
    timings,
):
    rho = op_blocks.densities[subsys_index]

    dim_bra = sum(
        rho['n_states_bra'][chg][mult]
        for chg, mult in monomer_sectors
    )

    dim_ket = sum(
        rho['n_states'][chg][mult]
        for chg, mult in monomer_sectors
    )

    Matrix = numpy.zeros((dim_bra, dim_ket))

    Ibeg = 0

    for chg_i, mult_i in monomer_sectors:

        Iend = Ibeg + rho['n_states_bra'][chg_i][mult_i]

        Jbeg = 0

        for chg_j, mult_j in monomer_sectors:

            Jend = Jbeg + rho['n_states'][chg_j][mult_j]

            result = Matrix[Ibeg:Iend, Jbeg:Jend]

            subsys_transitions = [
                (
                    (chg_i, mult_i),
                    (chg_j, mult_j),
                )
            ]

            #TODO: The target multiplicity filter is not applicable for
            # the monomer, but only for the terms, where the most fragments
            # interact, i.e. 2 for dimer, 3 for trimer, etc. In case charges
            # and mults are mixed within the remainder, then target mult needs
            # to be defined or every single combination, even for the dimer case!!!

            # A monomer Hamiltonian is a local spin scalar.
            # It conserves the local multiplicity and charge.
            if chg_i != chg_j:
                Jbeg = Jend
                continue

            if mult_i != mult_j:
                Jbeg = Jend
                continue

            def evaluate(res):
                for frag_order in active_diagrams:

                    _evaluate_block(
                        res,
                        op_blocks,
                        frag_order,
                        active_diagrams[frag_order],
                        (subsys_index,),
                        subsys_transitions,
                        timings,
                        apply_target_multiplicity_filter=False,
                    )
            plan = _chunk_plan([(op_blocks, active_diagrams)], [rho], (subsys_index,), subsys_transitions)
            if plan is None:
                evaluate(result)
            else:
                _evaluate_chunked(evaluate, result, plan, [rho], (subsys_index,), subsys_transitions)

            #if numpy.linalg.norm(result) > 1e-6:
            #    print(subsys_index, subsys_transitions, result)

            Jbeg = Jend

        Ibeg = Iend

    return Matrix


try:
    import bridge_parallel
except ImportError:
    bridge_parallel = None
_unit_call = [0]    # (XR_UNIT_TIMES: the index of the dimer_matrix call)


def dimer_matrix(
    op_blocks,
    active_diagrams,
    subsys_indices,
    dimer_sectors,
    timings,
    bra_det=False,
    ket_det=False,
    symmetric=False,
    sink=None,
):
    # This code is restricted specifically to dimer (sub)systems
    # sink: the full matrix is not formed; every evaluated sector block is handed to sink(Ibeg, Iend, Jbeg, Jend, block)
    #       (rows and columns of the block in the matrix ordering) and None is returned.  With symmetric, the block
    #       below the diagonal is handed over as the transpose of the one above, and a diagonal block symmetrized from
    #       its upper triangle, as in the matrix (see bridge_assembly, projected assembly)
    # symmetric: the matrix is symmetric (e.g. the order-k terms of S2 between the same bra and ket states), so only the
    #            blocks with bra offset <= ket offset are evaluated and the others are filled with their transposes
    # active_diagrams None: op_blocks is a list of (op_blocks, active_diagrams) over the same densities, whose sum is
    #            evaluated in one pass over the sector blocks (the pre-contractions of all of them for a fragment
    #            transition are then requested together, see hummr_dens/streamed.py _kernel_batched)
    terms_list = list(op_blocks) if active_diagrams is None else [(op_blocks, active_diagrams)]
    op_blocks = terms_list[0][0]
    rho1, rho2 = (
        op_blocks.densities[m]
        for m in subsys_indices
    )

    #
    # The ordering above is the matrix ordering.
    #
    bra_offsets = {}
    ket_offsets = {}

    Ibeg = 0
    Jbeg = 0

    for (chg1, mult1), (chg2, mult2) in dimer_sectors:

        key = (chg1, chg2, mult1, mult2)

        dim_bra = (
            rho1['n_states_bra'][chg1][mult1]
            * rho2['n_states_bra'][chg2][mult2]
        )

        dim_ket = (
            rho1['n_states'][chg1][mult1]
            * rho2['n_states'][chg2][mult2]
        )

        bra_offsets[key] = Ibeg
        ket_offsets[key] = Jbeg

        Ibeg += dim_bra
        Jbeg += dim_ket

    Matrix = numpy.zeros((Ibeg, Jbeg)) if sink is None else None

    #
    # Fill every allowed bra/ket sector, looping over the transitions of the first fragment outside and the ones of
    # the second fragment inside: the pre-contracted intermediates of a fragment only depend on its own transition,
    # so the large ones of the first fragment are computed once and released after its inner loop (the small ones
    # stay cached in precontract, the large ones of the second fragment in its LRU cache, as far as it allows).
    #
    sectors1 = list(dict.fromkeys(sec1 for sec1, _ in dimer_sectors))
    sectors2 = list(dict.fromkeys(sec2 for _, sec2 in dimer_sectors))
    releases = [r for r in (getattr(ob, "release_intermediates", None) for ob, _ in terms_list) if r is not None]

    # (bridge_parallel: inside a region of forked workers, every transition of the first fragment is one unit of
    #  work, evaluated by the worker that claims it; the matrix or sink of each worker gets its share, summed after)
    #  (static schedule: the same owner of a transition in every call of the stage, see bridge_parallel.owns)
    in_region = bridge_parallel is not None and bridge_parallel.in_region()
    for bra_sec1 in sectors1:
        for ket_sec1 in sectors1:
            (bra_chg1, bra_mult1), (ket_chg1, ket_mult1) = bra_sec1, ket_sec1
            if in_region and not bridge_parallel.owns("weak", (bra_sec1, ket_sec1)):
                continue
            if bridge_parallel is not None and bridge_parallel._unit_log is not None:
                nB = sum(rho2['n_states_bra'][b2[0]][b2[1]] * rho2['n_states'][k2[0]][k2[1]] for b2 in sectors2 for k2 in sectors2
                         if (bra_chg1, b2[0], bra_mult1, b2[1]) in bra_offsets and (ket_chg1, k2[0], ket_mult1, k2[1]) in ket_offsets)
                prov = next((v.provider for v in rho1.values() if hasattr(v, "provider")), None)
                csf = (lambda st, c, m: len(st[c][m][0]) if prov is not None and st.get(c, {}).get(m) else 0)
                try:
                    from hummr_dens import streamed as _st
                    label = repr(_st.KERNEL_CONTEXT[0])
                except ImportError:
                    label = ""
                bridge_parallel.unit_start("weak", (bra_sec1, ket_sec1), call=_unit_call[0], label=label,
                                           nA=rho1['n_states_bra'][bra_chg1][bra_mult1] * rho1['n_states'][ket_chg1][ket_mult1],
                                           nAb=rho1['n_states_bra'][bra_chg1][bra_mult1], nAk=rho1['n_states'][ket_chg1][ket_mult1],
                                           csfAb=csf(prov.bra, bra_chg1, bra_mult1) if prov is not None else 0,
                                           csfAk=csf(prov.ket, ket_chg1, ket_mult1) if prov is not None else 0,
                                           dN=ket_chg1 - bra_chg1, nB=nB, nBpairs=sum(1 for b2 in sectors2 for k2 in sectors2
                                               if (bra_chg1, b2[0], bra_mult1, b2[1]) in bra_offsets and (ket_chg1, k2[0], ket_mult1, k2[1]) in ket_offsets),
                                           symmetric=bool(symmetric), n_terms=sum(len(d) for _, d in terms_list))

            for bra_sec2 in sectors2:
                for ket_sec2 in sectors2:
                    (bra_chg2, bra_mult2), (ket_chg2, ket_mult2) = bra_sec2, ket_sec2

                    bra_key = (bra_chg1, bra_chg2, bra_mult1, bra_mult2)
                    ket_key = (ket_chg1, ket_chg2, ket_mult1, ket_mult2)
                    if bra_key not in bra_offsets or ket_key not in ket_offsets:
                        continue

                    Ibeg = bra_offsets[bra_key]
                    Iend = Ibeg + rho1['n_states_bra'][bra_chg1][bra_mult1] * rho2['n_states_bra'][bra_chg2][bra_mult2]
                    Jbeg = ket_offsets[ket_key]
                    Jend = Jbeg + rho1['n_states'][ket_chg1][ket_mult1] * rho2['n_states'][ket_chg2][ket_mult2]
                    if symmetric and Ibeg > Jbeg:
                        continue

                    result = Matrix[Ibeg:Iend, Jbeg:Jend] if sink is None else numpy.zeros((Iend - Ibeg, Jend - Jbeg))

                    subsys_transitions = [
                        (bra_sec1, ket_sec1),
                        (bra_sec2, ket_sec2),
                    ]

                    def evaluate(res):
                        for blocks_t, diagrams_t in terms_list:
                            for frag_order in diagrams_t:

                                _evaluate_block(
                                    res,
                                    blocks_t,
                                    frag_order,
                                    diagrams_t[frag_order],
                                    subsys_indices,
                                    subsys_transitions,
                                    timings,
                                    bra_det=bra_det,
                                    ket_det=ket_det,
                                )
                    # (state chunks of a block with too large intermediates, see _chunk_plan)
                    plan = None if (bra_det or ket_det) else \
                        _chunk_plan(terms_list, (rho1, rho2), subsys_indices, subsys_transitions)
                    if plan is None:
                        evaluate(result)
                    else:
                        _evaluate_chunked(evaluate, result, plan, (rho1, rho2), subsys_indices, subsys_transitions)
                    if DROP_DIMER_RESULTS:
                        # (the memoized diagram blocks of this sector pair: not requested again here, see the flag)
                        chgs = ((bra_chg1, ket_chg1), (bra_chg2, ket_chg2))
                        mults = ((bra_mult1, ket_mult1), (bra_mult2, ket_mult2))
                        for ob, _ in terms_list:
                            if hasattr(ob, "drop_sector_results"):
                                ob.drop_sector_results(tuple(subsys_indices), chgs, mults)
                    if sink is not None:
                        if symmetric and Ibeg == Jbeg:
                            _mirror_upper(result)
                        sink(Ibeg, Iend, Jbeg, Jend, result)
                        if symmetric and Ibeg < Jbeg:
                            sink(Jbeg, Jend, Ibeg, Iend, result.T)
                        result = None

            for release in releases:
                release(subsys_indices[0], (bra_sec1, ket_sec1))
            if releases:
                heap.trim()    # (the freed intermediates back to the system, see heap.py)

    state_window.release_clones()
    if bridge_parallel is not None:
        bridge_parallel.unit_stop()
        _unit_call[0] += 1
    if sink is not None:
        if symmetric and bra_offsets != ket_offsets:
            raise ValueError("dimer_matrix: symmetric requires the same bra and ket sectors")
        return None
    if symmetric:
        if Matrix.shape[0] != Matrix.shape[1] or bra_offsets != ket_offsets:
            raise ValueError("dimer_matrix: symmetric requires the same bra and ket sectors")
        # (the blocks with bra offset < ket offset lie in the upper triangle; the diagonal blocks are evaluated
        #  completely, their lower triangles are replaced as well)
        upper = numpy.triu(numpy.ones(Matrix.shape, dtype=bool))
        Matrix = numpy.where(upper, Matrix, Matrix.T)

    return Matrix
