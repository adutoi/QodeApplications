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
import os as _os
import time as _time

# XR_DIAGRAM_PROFILE=1: wall time per diagram name in _evaluate_block, split into the block lookup (the diagram's
# contraction incl. the pre-contractions it triggers first) and the accumulation into the sector block
# (diagram name -> [calls, lookup s, accumulation s, largest block bytes]; reset/read by the caller)
DIAGRAM_PROFILE = {} if _os.environ.get("XR_DIAGRAM_PROFILE", "") == "1" else None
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
        rho[m[x]]['n_states_bra'][chg_i][mult_i]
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
                                    operands.append(numpy.asarray(rho[m[x]]['overlap'][chg_x][mult_x]))
                                    subscripts.append(bra_l[x] + ket_l[x])
                            block += numpy.einsum(",".join(subscripts) + "->" + "".join(bra_l + ket_l), *operands)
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

            for frag_order in active_diagrams:

                _evaluate_block(
                    result,
                    op_blocks,
                    frag_order,
                    active_diagrams[frag_order],
                    (subsys_index,),
                    subsys_transitions,
                    timings,
                    apply_target_multiplicity_filter=False,
                )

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

                    for blocks_t, diagrams_t in terms_list:
                        for frag_order in diagrams_t:

                            _evaluate_block(
                                result,
                                blocks_t,
                                frag_order,
                                diagrams_t[frag_order],
                                subsys_indices,
                                subsys_transitions,
                                timings,
                                bra_det=bra_det,
                                ket_det=ket_det,
                            )
                    if sink is not None:
                        if symmetric and Ibeg == Jbeg:
                            result = numpy.triu(result) + numpy.triu(result, 1).T
                        sink(Ibeg, Iend, Jbeg, Jend, result)
                        if symmetric and Ibeg < Jbeg:
                            sink(Jbeg, Jend, Ibeg, Iend, result.T)
                        result = None

            for release in releases:
                release(subsys_indices[0], (bra_sec1, ket_sec1))
            if releases:
                heap.trim()    # (the freed intermediates back to the system, see heap.py)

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
