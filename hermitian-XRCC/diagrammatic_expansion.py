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

import numpy
from qode.util import struct
from precontract import precontract
import os
import time
import state_window

##########
# This function does the heavy lifting.  Called by instances of innermost class below.
##########

# This function should be moved to build_diagram.py because it will be more understandble in that context (assuming it even survives the next overhaul)
def _build_block(diagram_term, permutation, bra_det, ket_det, label):
    frag_order = len(permutation)
    if frag_order==0:
        result = diagram_term()
    else:
        # (a diagram without any allowed spin coupling evaluates to None; build_diagram marks that up front, so the
        #  term is not evaluated twice, once only to test for None: it was, 2x the work of every weak bridge diagram)
        empty = getattr(diagram_term, "empty", None)
        if empty is True:
            return None
        if empty is None and diagram_term() is None:
            return None
        reorder = [m for m in permutation] + [frag_order+m for m in permutation]
        if bra_det and not ket_det:
            if label == "u100":  # something needs to be done about this special diagram...e.g. evaluate it as a H1 term and add it to H2 later <- Code should be designed from the outside inward
                result = diagram_term(special_processing=reorder[0])#.transpose(reorder[:2])  # transpose is handled in the diagram
            else:
                if len(permutation) == 2:
                    result = diagram_term(contract_last="ket")
                    try:
                        result = result.transpose(reorder[:2])
                    except:
                        result = []    # just reiterating why the try above failed
                else:
                    result = diagram_term().transpose(reorder)
        elif ket_det and not bra_det:
            if label == "u100":  # something needs to be done about this special diagram...e.g. evaluate it as a H1 term and add it to H2 later <- Code should be designed from the outside inward
                result = diagram_term(special_processing=reorder[2])#.transpose(reorder[:2])  # transpose is handled in the diagram
            else:
                if len(permutation) == 2:
                    result = diagram_term(contract_last="bra")
                    try:
                        result = result.transpose([i - 2 for i in reorder[:2]])
                    except:
                        result = []    # just reiterating why the try above failed
                else:
                    result = diagram_term().transpose(reorder)
        else:
            result = diagram_term().transpose(reorder)
    return result

##########
# These classes build something ('blocks' class) that looks like a nested array with lazy evaluation.
# It is specific to the kinds of fragment-divided diagrams in the XR model, which need density matrices to be computed,
#  but it is agnostic to the integrals and diagram implementation.  So should work for S, SH, etc.
##########

class _multiplicities(object):
    def __init__(self,
                 supersys_info,
                 subsystem,
                 charges,
                 multiplicities,
                 diagrams,
                 bra_det,
                 ket_det):

        self._supersys_info = supersys_info
        self._subsystem = subsystem
        self._charges = charges
        self._multiplicities = multiplicities
        self._diagrams = diagrams
        self._bra_det = bra_det
        self._ket_det = ket_det

        self._results = {}

    def __getitem__(self, label):
        # (the blocks of a state window, see state_window.py, are memoized separately)
        window = state_window.memo_token()
        key = label if window is None else (label, window)
        if key not in self._results:

            frag_order = len(self._subsystem)

            try:
                terms = self._diagrams.catalog[frag_order][label](
                    self._supersys_info,
                    tuple(
                        zip(
                            self._subsystem,
                            self._charges,
                            self._multiplicities,
                        )
                    ),
                )

            except KeyError:
                raise NotImplementedError(
                    "diagram '{}' not implemented for {} bodies".format(
                        label,
                        frag_order,
                    )
                )

            else:

                self._results[key] = None

                for term_permutation in terms:

                    if term_permutation is None:
                        continue

                    term, permutation = term_permutation

                    result = _build_block(
                        term,
                        permutation,
                        self._bra_det,
                        self._ket_det,
                        label,
                    )

                    if (self._bra_det or self._ket_det) and len(result) == 0:
                        continue

                    if self._results[key] is None:
                        self._results[key] = result
                    else:
                        self._results[key] += result

        return self._results[key]

    def add_into(self, label, out):
        """out += the block of label, its terms added one by one, without forming (or memoizing) the block: one term
        block alive next to out instead of the block and a term block (2026-12-14; the weak bridge's dense 12 GB sector
        blocks of the [Cu(hfac)2]-nitroxide row-3 30 K K1 triplet: result + block + term = 36 GB per sector pair, now
        24 GB).  The memoized block if there is one (nothing evaluated twice).  Returns False, and changes nothing in
        out, if a term block does not have the shape of out; the block is then memoized as by __getitem__.
        (The terms add into out in another order than out += sum of the terms: equal to rounding, not bitwise.)
        TODO, larger gain: the term block itself is still a full-size temporary, diagram_term() evaluated into a new
        array and transposed (_build_block).  Evaluated straight into out (the contraction's last GEMM accumulating
        into out.transpose(inverse of reorder), beta = 1), the sector pair would need out only: 12 instead of 24 GB
        there, and no extra pass over the block.  Needs an out argument through _build_block and the diagram terms."""
        window = state_window.memo_token()
        key = label if window is None else (label, window)
        if key in self._results:
            block = self._results[key]
            if block is not None:
                block = numpy.asarray(block)
                if block.shape != out.shape:
                    return False
                out += block
            return True
        frag_order = len(self._subsystem)
        try:
            terms = self._diagrams.catalog[frag_order][label](
                self._supersys_info, tuple(zip(self._subsystem, self._charges, self._multiplicities)))
        except KeyError:
            raise NotImplementedError("diagram '{}' not implemented for {} bodies".format(label, frag_order))
        terms = iter(terms)    # (the fallback below continues with the remaining terms)
        added = False
        for term_permutation in terms:
            if term_permutation is None:
                continue
            term, permutation = term_permutation
            result = _build_block(term, permutation, self._bra_det, self._ket_det, label)
            if result is None or ((self._bra_det or self._ket_det) and len(result) == 0):
                continue
            result = numpy.asarray(result)
            if result.shape != out.shape:
                if added:
                    raise ValueError(f"diagram {label}: term blocks of different shapes")
                # (not an all-fragments block of out's shape: memoized as by __getitem__, for the general path)
                self._results[key] = result
                for rest in terms:
                    if rest is None:
                        continue
                    r = _build_block(rest[0], rest[1], self._bra_det, self._ket_det, label)
                    if r is not None and not ((self._bra_det or self._ket_det) and len(r) == 0):
                        self._results[key] = self._results[key] + r
                return False
            out += result
            result = None
            added = True
        return True

    def drop(self, label):
        """forgets the memoized block of label (of the current state window)"""
        window = state_window.memo_token()
        self._results.pop(label if window is None else (label, window), None)
    
class _charges(object):

    def __init__(self,
                 supersys_info,
                 subsystem,
                 charges,
                 diagrams,
                 bra_det,
                 ket_det):

        self._supersys_info = supersys_info
        self._subsystem = subsystem
        self._charges = charges
        self._diagrams = diagrams
        self._bra_det = bra_det
        self._ket_det = ket_det

        self._items = {}

    def __getitem__(self, multiplicities):

        if multiplicities is None:
            multiplicities = tuple()

        multiplicities = tuple(multiplicities)

        if multiplicities not in self._items:

            self._items[multiplicities] = _multiplicities(
                self._supersys_info,
                self._subsystem,
                self._charges,
                multiplicities,
                self._diagrams,
                self._bra_det,
                self._ket_det,
            )

        return self._items[multiplicities]

# original charges class
"""
class _charges(object):
    def __init__(self, supersys_info, subsystem, charges, diagrams, bra_det, ket_det):
        self._supersys_info = supersys_info
        self._subsystem = subsystem
        self._charges = charges
        self._diagrams = diagrams
        self._bra_det = bra_det
        self._ket_det = ket_det
        self._results = {}
    def __getitem__(self, label):
        if label not in self._results:
            frag_order = len(self._subsystem)
            try:
                terms = self._diagrams.catalog[frag_order][label](self._supersys_info, tuple(zip(self._subsystem, self._charges)))
            except:
                raise NotImplementedError("diagram \'{}\' not implemented for {} bodies".format(label, frag_order))
            else:
                self._results[label] = None
                for term_permutation in terms:
                    if term_permutation is not None:
                        term, permutation = term_permutation
                        result = _build_block(term, permutation, self._bra_det, self._ket_det, label)    # This should have a bra_det flag, but not label!
                        if (self._bra_det or self._ket_det) and len(result) == 0:
                            continue
                        if self._results[label] is None:  self._results[label]  = result
                        else:                             self._results[label] += result
        return self._results[label]
"""

class _subsystem(object):
    def __init__(self, supersys_info, subsystem, diagrams, bra_det, ket_det):
        self._supersys_info = supersys_info
        self._subsystem = subsystem
        self._diagrams = diagrams
        self._bra_det = bra_det
        self._ket_det = ket_det
        self._items = {}
    def __getitem__(self, charges):
        if charges is None:  charges = tuple()    # just to make top-level syntax prettier
        charges = tuple(charges)                  # dict index must be hashable
        if charges not in self._items:
            self._items[charges] = _charges(self._supersys_info, self._subsystem, charges, self._diagrams, self._bra_det, self._ket_det)
        return self._items[charges]

def _hummr_engine(dens):
    """the hummr engine behind a fragment's density dictionary (streamed densities), or None"""
    if not isinstance(dens, dict):
        return None
    for value in dens.values():
        provider = getattr(value, "provider", None)
        fragment = getattr(provider, "fragment", None)
        engine = getattr(fragment, "_engine", None)
        if engine is not None:
            return engine
    return None

RELEASE_TRANSITION_WORK = os.environ.get("XR_RELEASE_TRANSITION_WORK", "1") != "0"
RELEASE_STATS = {"calls": 0, "bytes": 0.0, "seconds": 0.0}

def release_hummr_work(densities, fragment):
    """
    frees the work data of fragment's hummr engine (intermediate CI spaces, op lists, density engines; rebuilt on
    demand, hummr's release_work_data with malloc_trim), e.g. after the last block of a transition of the outer fragment
    of XR_term.dimer_matrix; not if another fragment uses the same engine (identical fragments), whose work data would
    have to be rebuilt for every transition.  XR_RELEASE_TRANSITION_WORK=0: kept
    """
    if not RELEASE_TRANSITION_WORK:
        return
    engine = _hummr_engine(densities[fragment])
    release = getattr(engine, "release_work_data", None)
    if release is None:
        return
    if any(_hummr_engine(d) is engine for m, d in enumerate(densities) if m != fragment):
        return
    t0 = time.time()
    RELEASE_STATS["bytes"] += release(True)
    RELEASE_STATS["calls"] += 1
    RELEASE_STATS["seconds"] += time.time() - t0

class blocks(object):
    def __init__(self, densities, integrals, diagrams, contract_cache, timings,
                 precon_timings, bra_det=False, ket_det=False, target_multiplicity=None):
        contract_cache = struct(rho_S=contract_cache, general=precontract(densities, integrals, precon_timings))
        self._supersys_info = struct(densities=densities, integrals=integrals, contract_cache=contract_cache,
                                     timings=timings, target_multiplicity=target_multiplicity)
        self._diagrams = diagrams
        self._bra_det = bra_det
        self._ket_det = ket_det
        self._items = {}
        self.densities = self._supersys_info.densities    # "public" member providing access to system definition
        self.target_multiplicity = self._supersys_info.target_multiplicity
    def release_intermediates(self, fragment, transition):
        """
        drops the large pre-contracted intermediates of the density of fragment for the transition
        ((chg_i, mult_i), (chg_j, mult_j)) (see precontract.cached_if_small), once no block needs them anymore, and the
        work data of the fragment's hummr engine (see release_hummr_work), so that one transition's (sector pair's)
        work data of that fragment is resident at a time
        """
        for cache in (self._supersys_info.contract_cache.rho_S, self._supersys_info.contract_cache.general):
            if hasattr(cache, "release"):
                cache.release(fragment, transition)
        release_hummr_work(self.densities, fragment)
    def drop_results(self):
        """
        forgets the evaluated (memoized) diagram blocks of all subsystems, charges and multiplicities (the pre-contracted
        intermediates stay in their caches); for callers that evaluate each diagram only once per sector block (e.g.
        bridge_assembly.weak_hamiltonian_terms: otherwise all dense sector blocks of all its terms stay alive until the
        blocks object is released, 24 GB of the 33 GB peak of the Cu2+ K1 bridge at 2.50 A)
        """
        self._items = {}
    def drop_sector_results(self, subsystem, charges, multiplicities):
        """
        forgets the evaluated (memoized) diagram blocks of one subsystem and its transition (charges and multiplicities
        as in self[subsystem][charges][multiplicities], all diagram labels and state windows); for XR_term.dimer_matrix
        once a sector block is complete: a dimer block of a sector pair is not requested again in that matrix, and
        the memoized dense blocks of all diagrams of all sector pairs otherwise stay alive with the blocks object
        (the leakage-form XR[2] at K = 0, get_leakage_metric_H: 58 GB of the 88 GB peak of the [Cu(hfac)2]-nitroxide
        row-3 triplet at 298 K, > 100 GB at 30 K)
        """
        sub = self._items.get(tuple(subsystem))
        chg = sub._items.get(tuple(charges)) if sub is not None else None
        if chg is not None:
            chg._items.pop(tuple(multiplicities), None)
    def __getitem__(self, subsystem):
        if subsystem is None:  subsystem = tuple()        # just to make top-level syntax prettier
        subsystem = tuple(subsystem)                      # dict index must be hashable
        if subsystem not in self._items:
            self._items[subsystem] = _subsystem(self._supersys_info, subsystem, self._diagrams, self._bra_det, self._ket_det)
        return self._items[subsystem]
