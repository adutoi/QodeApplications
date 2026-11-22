#    (C) Copyright 2024, 2025, 2026 Anthony D. Dutoi and Marco Bauer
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
import re    # regular expressions
import numpy
from qode.util.dynamic_array import dynamic_array
from .coupl_fac import diagram_couplings
from .fold_pairs import fold_proxy
from .pair_slots import pair_proxy
import state_window

####
# In this file is all the book keeping stuff for getting the right arrays to the diagram contraction
# codes without burdening the user there with too many details (just focusing on some fragments that
# are always numbered from zero onward (but which could be any (permutation of) fragments), and using
# a lightweight syntax.  The backbone is dynamic_array, which could also be called lazy_array.  It
# generates its elements (which in this case are themselves tensors) on demand and caches the ones it
# has generated.  Meanwhile there is an encapsulating structure which interpolates between the relative
# (temporary, dummy, anonymized) indices and the absolute indices that identify specific fragments,
# and it generates its dot-referenced attributes dynanically, but dissecting their names, saving some
# characters over using [""] for dict entries.  it also synthesizes several arrays that (must) live
# at different scopes of the code, making everything look like it is in one place.  Oh, and it keeps
# track of execution times.
###



# This function informs a primitive contraction of the charge cases for which it is valid and the permutations
# of the anonymized fragments for which it should be executed.
def build_diagram(contraction, Dchgs, permutations):
    # The returned function further requires information about the actual fragments composing the subsystem
    # being computed, and their charges.
    def get_permuted_diagrams(supersys_info, subsys_chgs):
        # This function is used immediately below.  It feeds permuted input tensors to the contraction and
        # returns the final objective function that does the contraction once informed of the fragment states.
        label = contraction.__name__
        # _multiplicities supplies
        #     (frag_idx, charge_pair, multiplicity_pair)
        #
        # frag_resolve expects
        #     (frag_idx, (charge_pair, multiplicity_pair))
        #
        # Convert to the combined transition representation here.
        subsys_transitions = tuple(
            (frag_idx, (chg_pair, mult_pair))
            for frag_idx, chg_pair, mult_pair in subsys_chgs
        )
        # Evaluate one contraction, summing over all allowed
        # tensor multiplicities.
        def permuted_diagram(X, phase):
            couplings = diagram_couplings(supersys_info, X, label, len(subsys_chgs))
            # No allowed spin coupling.
            #if len(couplings) == 0:
            #    return 0.0

            def do_contraction(**args):
                if len(couplings) == 0:
                    return None
                supersys_info.timings.start()
                result = None
                for prefactor, channels in couplings:
                    if channels is None:  # plain old unrestricted workflow without spin-adaptation
                        Xk = X
                    else:  # spin-adapted workflow: density channels (rank, path) and access views per fragment
                        Xk = X.with_channels(channels)
                    # overlap-connected slots in the pair basis (pair_slots.py), otherwise an S factor folded into
                    # a pre-contraction (fold_pairs.py)
                    Xp = pair_proxy(Xk, contraction, supersys_info)
                    Xk = fold_proxy(Xk, contraction, supersys_info) if Xp is Xk else Xp
                    # accumulate all allowed combinations of multiplicities and rank with corresponding prefactor
                    # (one pass per coupling instead of three: the result is always a fresh array, as callers add
                    #  into it in place, so the first term is scaled into a new array, never kept as it came)
                    term = contraction(Xk, **args)
                    if result is None:
                        if isinstance(term, numpy.ndarray):
                            result = term * (prefactor * phase) if prefactor * phase != 1 else term.copy()
                        else:
                            result = 0.0 + (prefactor * phase) * term
                    elif isinstance(result, numpy.ndarray) and isinstance(term, numpy.ndarray) \
                            and result.shape == numpy.broadcast_shapes(result.shape, term.shape):
                        if prefactor * phase == 1:
                            result += term
                        elif prefactor * phase == -1:
                            result -= term
                        else:
                            result += (prefactor * phase) * term
                    else:
                        result = result + (prefactor * phase) * term
                supersys_info.timings.record(label)
                return result

            do_contraction.empty = len(couplings) == 0
            return do_contraction
        # build list of fully qualified diagram contraction functions for permutations where charge criteria met
        if permutations is None:  # handles 0-mer/identity case
            return [(permuted_diagram(None, +1), tuple())]
        
        permuted_diagrams = []
        for phase, permutation in permutations:

            X = frag_resolve(supersys_info, subsys_transitions, permutation)

            # charge selection rule
            if not all(
                X.Dchg[m] == Dchg
                for m, Dchg in enumerate(Dchgs)
            ):
                permuted_diagrams.append(None)
                continue

            diagram = permuted_diagram(X, phase)

            if diagram is None:
                permuted_diagrams.append(None)
            else:
                permuted_diagrams.append((diagram, permutation))
        return permuted_diagrams
    # the parts of the diagram, for drivers evaluating the coupling terms one by one (e.g. embedded.py)
    get_permuted_diagrams.contraction, get_permuted_diagrams.Dchgs = contraction, Dchgs
    get_permuted_diagrams.permutations = permutations
    return get_permuted_diagrams


# This class's job is to look up and return information about specific fragments, in specific charge states, in a
# specific permuation, mapping relative (temporary, dummy, anonymized) indices to absolute ones.  It can provide
# blocks of integrals, arrays of density tensors (that take state indices), and cached contractions of such.  It can
# also provide distilled information about numbers of electrons and charge changes.  It provides a very condensed 
# syntax by parsing the string of the attribute requested (avoiding a lot of [""] patterns) and forwarding the 
# request to a dynamic_array that maps indices and computes some distilled quantities.  The dynamic_array rules
# are found after this class definition.
#  supersys_info contains attributes for the full array of integrals (fragment blocked) and density tensors
#  subsys_chgs   is an array of 2-tuples giving the absolute indices of the fragments in the subsystem (always in 
#                ascending order) and their bra and ket charges (also a 2-tuple), relative to the reference state.
#  permutation   gives the ordering of these fragments as they are to be used in the computation qualified by this
#                information structure.
class frag_resolve(object):
    def __init__(self, supersys_info, subsys_chgs, permutation):
        self._storage = {}
	#
        self._supersys_info = supersys_info
        self._n_frag = len(subsys_chgs)
        self._permutation = permutation
        # Some diagrams need to know the number of e- in the ket for the combined "latter" frags of the un(!)permuted subsystem
        n_j = 0
        label = "".join(str(i) for i in range(self._n_frag))
        for m,(frag_idx,((chg_i,chg_j),_)) in enumerate(subsys_chgs):    # before permutation
            n_j += self._supersys_info.densities[frag_idx]['n_elec'][chg_j]
            self._storage["n_j"+label[:m+1]] = n_j%2    # explicitly label which are included in the latter frags (to store all possibilities)
        # rearrange fragments to given permutation
        self._subsys_chgs = [subsys_chgs[m] for m in permutation]
        # dynamically allocated, cached "virtual" arrays for the target information.  Not all integrals provided (or provided differently
        # but if not provided, then it is not needed and can be skipped . . . a little dirty but works
        self._storage["Dchg"] = _Dchg_array(self._subsys_chgs, self._n_frag)
        self._storage["Dmult"] = _Dmult_array(self._subsys_chgs, self._n_frag)
        self._storage["mult"] = _mult_array(self._subsys_chgs, self._n_frag)
        self._storage["n_frag"] = self._n_frag
        self._storage["n_states"] = _n_states_array(self._supersys_info.densities, self._subsys_chgs, self._n_frag)
        self._storage["overlap"] = _overlap_array(self._supersys_info.densities, self._subsys_chgs, self._n_frag)
        try:
            self._storage["s##"]   = _subsys_array(self._supersys_info.integrals.S, self._subsys_chgs, 2, self._n_frag)    # one of these ...
        except:
            self._storage["s##"]   = _subsys_array(self._supersys_info.integrals,   self._subsys_chgs, 2, self._n_frag)    # ... needs to work
        try:
            self._storage["t##"]   = _subsys_array(self._supersys_info.integrals.T, self._subsys_chgs, 2, self._n_frag)
        except:
            pass
        try:
            self._storage["u#_##"] = _subsys_array(self._supersys_info.integrals.U, self._subsys_chgs, 3, self._n_frag)
        except:
            pass
        try:
            self._storage["v####"] = _subsys_array(self._supersys_info.integrals.V, self._subsys_chgs, 4, self._n_frag)
        except:
            pass
        self._densities        = _subsys_array(self._supersys_info.densities,   self._subsys_chgs, 1, self._n_frag)

    def __getattr__(self, attr):
        if (
            attr[:3] == "n_j"
            or attr == "Dchg"
            or attr == "Dmult"
            or attr == "n_states"
            or attr == "overlap"
            or attr == "mult"
            or attr == "n_frag"
        ):
            return self._storage[attr]
        #elif attr == "ket_coeffs":
        #    return _density_array(self._densities, label_template[:-1], self._subsys_chgs, self._n_frag)
        else:
            frag_indices = tuple(int(i) for i in filter(lambda c: c.isdigit(), attr))    # extract the digits from the string (heaven forbid >=9-fragment subsystem)
            label_template = re.sub("\\d", "#", attr)                                     # replace digits with hashes to anonymize the label
            label_template = label_template.replace("U#_", "U#")    # underscore throws off later decisions/splits
            if label_template not in self._storage:    # Then it is a density or a precontraction, and ...
                if "_S" in label_template:             # ... it is a precontraction with S specifically, or ...
                    frag_count = label_template.count("#")
                    self._storage[label_template] = _precontract_array(self._supersys_info.contract_cache.rho_S,    label_template, self._subsys_chgs, frag_count, self._n_frag)
                elif "_" in label_template:            # ... it is a general precontraction, or ...
                    frag_count = label_template.count("#")
                    self._storage[label_template] = _precontract_array(self._supersys_info.contract_cache.general, label_template, self._subsys_chgs, frag_count, self._n_frag)
                else:                                  # ... otherwise must be a single-fragment density
                    self._storage[label_template] = _density_array(self._densities, label_template, self._subsys_chgs, self._n_frag)
            return self._storage[label_template][frag_indices]
    
    def with_channels(self, channels):
        """
        Return a lightweight resolver identical to the current one, except that the density lookups use the
        given channels, one per fragment of the subsystem (in the permuted order),

            (mult_bra, mult_ket, rank2, restr_ca, path, views),

        see coupl_fac.diagram_couplings.
        """
        new = frag_resolve.__new__(frag_resolve)
        new._storage = dict(self._storage)    # everything except the density resolver can be shared
        new._supersys_info = self._supersys_info
        new._n_frag = self._n_frag
        new._permutation = self._permutation
        new._subsys_chgs = tuple(
            (frag_idx, (chg_pair, channel))
            for (frag_idx, (chg_pair, _)), channel in zip(self._subsys_chgs, channels)
        )
        new._densities = _subsys_array(new._supersys_info.densities, new._subsys_chgs, 1, new._n_frag)
        return new



# The things below are wrapper functions to make the dynamic_array objects, encapsulating the rules used as element generators.

"""
def _subsys_array(array, subsys_chgs, n_indices, n_frag, Dmult=None):
    subsystem, transitions = zip(*subsys_chgs)    # "unzip" subsystem indices from their charges
    def _rule(*indices):
        absolute_indices = tuple(subsystem[index] for index in indices)
        if len(absolute_indices)==1:  absolute_indices = absolute_indices[0]
        obj = array[absolute_indices]
        # Density lookup only
        if Dmult is not None and isinstance(obj, dict):
            chg_pair, mult_map = transitions[indices[0]]
            chg_i, chg_j = chg_pair
            mult_i = mult_map[0]
            mult_j = mult_i - Dmult[indices[0]]
            obj = obj[(chg_i, chg_j)][(mult_i, mult_j)]
        return obj
    return dynamic_array(_rule, [range(n_frag)]*n_indices)
"""

def _subsys_array(
    array,
    subsys_chgs,
    n_indices,
    n_frag,
):
    subsystem, transitions = zip(*subsys_chgs)

    def _rule(*indices):

        absolute_indices = tuple(
            subsystem[index]
            for index in indices
        )

        if len(absolute_indices) == 1:
            absolute_indices = absolute_indices[0]

        obj = array[absolute_indices]

        """
        #
        # Density lookup.
        #
        if Dmult is not None and isinstance(obj, dict):

            chg_pair, mult_pair = transitions[indices[0]]

            #chg_i, chg_j = chg_pair

            mult_i, mult_j = mult_pair[:2]
            #mult_j = mult_i - Dmult[indices[0]]
            #mult_j = mult_pair[1]

            # TODO: this check is a bit unneccessary, because it passes if the directional mult diff
            # is correct, but in fact also the actual mults need to be correct, because different
            # absolute mults lead to different recoupling coefficients.
            if Dmult[indices[0]] != mult_i - mult_j:
                raise ValueError(f"provided multiplicities {mult_i, mult_j} don't differ by {Dmult[indices[0]]}")

            #obj = obj[(chg_i, chg_j)]

            #obj = obj[
            #    (
            #        mult_i,
            #        mult_j,
            #        rank2,
            #        restr_ca,
            #    )
            #]

            #print(obj.keys())
            obj = obj[chg_pair][mult_pair]
        """

        return obj

    return dynamic_array(
        _rule,
        [range(n_frag)] * n_indices,
    )

def _Dchg_array(subsys_chgs, n_frag):
    _, transitions = zip(*subsys_chgs)    # "unzip" subsystem indices from their charges
    charges = [transition[0] for transition in transitions]
    def _rule(*indices):
        index = indices[0]
        chg_i, chg_j = charges[index]
        return chg_i - chg_j
    return dynamic_array(_rule, [range(n_frag)])

def _Dmult_array(subsys_chgs, n_frag):
    _, transitions = zip(*subsys_chgs)    # "unzip" subsystem indices from their charges
    mults = [transition[1] for transition in transitions]
    def _rule(*indices):
        index = indices[0]
        mult_i, mult_j, _, _ = mults[index]
        return mult_i - mult_j
    return dynamic_array(_rule, [range(n_frag)])

def _mult_array(subsys_chgs, n_frag):
    _, transitions = zip(*subsys_chgs)
    mults = [transition[1] for transition in transitions]
    def _rule(*indices):
        return mults[indices[0]]#[:2]
    return dynamic_array(_rule, [range(n_frag)])

def _n_states_array(densities, subsys_chgs, n_frag):
    subsystem, transitions = zip(*subsys_chgs)    # "unzip" subsystem indices from their charges
    charges = [transition[0] for transition in transitions]
    mults = [transition[1] for transition in transitions]
    def _rule(*indices):
        index = indices[0]
        chg_i, chg_j = charges[index]
        mult_i, mult_j = mults[index]
        frag = densities[subsystem[index]]
        n_states = frag["n_states"]
        return (state_window.n_bra(frag, chg_i, mult_i), n_states[chg_j][mult_j])
    return dynamic_array(_rule, [range(n_frag)])

def _overlap_array(densities, subsys_chgs, n_frag):
    """
    <bra|ket> of a fragment (n_states_bra x n_states), which takes the place of the Kronecker delta of
    spectator fragments; the identity, if bra and ket states are the same, None for differing sectors
    """
    subsystem, transitions = zip(*subsys_chgs)
    def _rule(*indices):
        index = indices[0]
        (chg_i, chg_j), mults = transitions[index]
        mult_i, mult_j = mults[:2]
        if chg_i != chg_j or mult_i != mult_j:
            return None
        frag = densities[subsystem[index]]
        if "overlap" in frag:
            return state_window.overlap(frag, chg_i, mult_i)
        n_bra, n_ket = frag["n_states_bra"][chg_i][mult_i], frag["n_states"][chg_j][mult_j]
        if n_bra != n_ket:
            raise ValueError("the overlap of different bra and ket state sets is required")
        return state_window.overlap(frag, chg_i, mult_i, default=numpy.eye(n_ket))
    return dynamic_array(_rule, [range(n_frag)])

class density_view(object):
    """
    density accessed with a different index order: canonical slot s sits at the accessed position
    positions[s], and rho_access = sign * rho_canonical (see spin_structure.FragmentStructure.view)
    """
    def __init__(self, rho, positions, sign):
        self.rho, self.positions, self.sign = rho, positions, sign
    def __call__(self, *indices):
        states, orbs = indices[:2], indices[2:]
        result = self.rho(*states, *[orbs[p] for p in self.positions])
        return result if self.sign == 1 else self.sign * result

def resolve_density(by_channel, channel, template):
    """density of a channel (6-entry spin-adapted channel with access views, see coupl_fac.diagram_couplings)"""
    if channel is None or channel[0] is None:    # not spin adapted (spin orbitals)
        return by_channel[(None,) * 5]
    if len(channel) < 6:
        return lookup_channel(by_channel, channel)
    rho = lookup_channel(by_channel, tuple(channel[:5]))
    views = dict(channel[5])
    if template not in views:
        raise KeyError(f"no index view for the density access {template}")
    positions, sign = views[template]
    if positions == tuple(range(len(positions))) and sign == 1:
        return rho
    return density_view(rho, positions, sign)

def lookup_channel(by_channel, key):
    """
    density of a channel (mult_bra, mult_ket, rank2, restr_ca, path); a 4-entry key without the path is
    accepted, if the path is unique (e.g. for all XR[0] densities)
    """
    if key in by_channel:
        return by_channel[key]
    if len(key) == 4:
        matches = [ch for ch in by_channel if ch[:4] == tuple(key)]
        if len(matches) == 1:
            return by_channel[matches[0]]
        if len(matches) > 1:
            raise KeyError(f"channel {key} is ambiguous, the coupling path is required: {matches}")
    raise KeyError(key)

def _density_array(densities, label, subsys_chgs, n_frag):
    _, transitions = zip(*subsys_chgs)
    charges = [transition[0] for transition in transitions]
    mults   = [transition[1] for transition in transitions]
    #print("chgs in _density_array ", charges)
    #print("mults in _density_array ", mults)
    def _rule(*indices):
        index = indices[0]
        by_type = densities[index][label[:-1]]
        if hasattr(by_type, "provider"):
            # density given by a provider (hummr_dens/streamed.py, embedded.py): the density itself, i.e. the
            # provider's contraction without operands, in the slot order of this access
            channel = mults[index]
            positions, sign = dict(channel[5])[label]
            n_slots = len(positions)
            canonical = [2 + p for p in positions]
            rho = by_type.provider.contract(label[:-1], tuple(charges[index]), tuple(channel[:5]), canonical, [])
            from qode.math.tensornet import tl_tensor
            return tl_tensor.init(sign * rho)
        try:
            #print(f"dens for {index, label, charges[index], mults[index]}")
            rho = resolve_density(by_type[charges[index]], mults[index], label)    # charges/mults[index] is the bra and ket charge
            rho = state_window.density(densities[index], charges[index], mults[index], rho)
        except KeyError:
            print(f"key error for ind {index} label {label[:-1]} charg {charges[index]} mult {mults[index][:5]}")
            rho = None    # eventually return an object whose __getitem__ member reports exactly what is missing (in case access is attempted)
        return rho
    return dynamic_array(_rule, [range(n_frag)])

def _precontract_array(contract_cache, label, subsys_chgs, n_indices, n_frag):
    subsystem, transitions = zip(*subsys_chgs)    # "unzip" subsystem indices from their charges
    precon = contract_cache[label]
    n_densities = len(label.split("_")) - 1
    def _rule(*indices):
        rho_transitions = tuple(transitions[m] for m in indices[:n_densities])
        indices = tuple(subsystem[m] for m in indices)
        if len(indices)==1:  indices = indices[0]
        contraction = precon[indices]
        try:
            for transition in rho_transitions:
                charge_pair = transition[0]
                mult_pair   = tuple(transition[1])
                contraction = contraction[charge_pair + mult_pair + (None,) * (6 - len(mult_pair))]
        except KeyError:
            contraction = None    # eventually return an object whose __getitem__ member reports exactly what is missing (in case access is attempted)
        except RuntimeError as err:
            raise RuntimeError(str(err) + f"\nrelative fragments are {indices}")
        return contraction
    return dynamic_array(_rule, [range(n_frag)]*n_indices)
