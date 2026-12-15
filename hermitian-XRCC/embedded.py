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
The XR[0] Hamiltonian of a dimer with the states of one fragment (A) replaced by its complete (selected) CSF space,
the states of the other fragment (B) fixed (the embedded problem of the Davidson sweeps, see the todo file, part D):

    H^eff_{pb,p'b'} = <p|H_A|p'> d_bb' + d_pp' (H_B)_bb' + sum_t sum_I <p|O^A_{t,I}|p'> K^t_bb'[I]

Its action on trial vectors x[p, b] (A's CSFs in the local sector order x B's local states) is evaluated with hummr's
open contractions (CIManager::contractGeneralDensityOpen). The effective tensors K are extracted from the existing
diagram code: every XR[0] diagram term contains exactly one piece of A, whose density is replaced by a probe
(ProbeProvider), which resolves it into hummr's native active densities like the streamed provider (reversed
channels, frozen core) and returns the integral side with A's active slot values on A's bra-state axis, so that the
diagram itself contracts it with B's piece.
"""

import itertools
import os
import numpy as np
import opt_einsum as oe
import heap

from qode.util import struct, timer
from qode.math.tensornet import raw
from hummr_dens.streamed import StreamedDensities, StreamedDensityType, contract_labelled
import diagram_lists as D
# trial-vector chunks of the open contractions, see EmbeddedHamiltonian._open: XR_OPEN_CHUNK = "auto" (default,
# per term from its bytes per trial vector and XR_OPEN_CHUNK_MB), n > 0 (fixed n vectors), 0 (all at once)
_chunk_env = os.environ.get("XR_OPEN_CHUNK", "auto").strip().lower() or "auto"
OPEN_CHUNK = -1 if _chunk_env == "auto" else int(_chunk_env)
OPEN_CHUNK_BYTES = float(os.environ.get("XR_OPEN_CHUNK_MB", "4096")) * 2**20
OPEN_CHUNK_CHECK = os.environ.get("XR_OPEN_CHUNK_CHECK", "") == "1"
_CHUNK_CHECKED = set()
_CHUNK_PER_VEC = {}    # see EmbeddedHamiltonian._open
DIMER_TRIM = os.environ.get("XR_DIMER_TRIM", "1") != "0"      # see EmbeddedHamiltonian._g_trim
DIMER_GROUP = os.environ.get("XR_DIMER_GROUP", "1") != "0"    # see EmbeddedHamiltonian._dimer_groups
# XR_SIGMA_SECTOR_RESIDENT=1: the terms of a sigma call are evaluated grouped by fragment A's sector pair (bra, ket), and
# hummr's work data (intermediate spaces, op lists, engines) is released after every group, so that only one sector
# pair's work data is resident (at the cost of rebuilding it in every sigma call), see EmbeddedHamiltonian.sigma
SIGMA_SECTOR_RESIDENT = os.environ.get("XR_SIGMA_SECTOR_RESIDENT", "0") == "1"
# hummr's shared op lists during the sigma calls of the Davidson (see EmbeddedHamiltonian._sigma_op_cache):
# SIGMA_OP_FRACTION of the memory budget, or XR_SIGMA_OP_CACHE_MB (0: hummr's default, the density cache limit)
SIGMA_OP_FRACTION = 0.25
SIGMA_OP_DEFAULT_BYTES = 4e9    # (without a numeric budget)
from diagrams import ST_diagrams, SU_diagrams, SV_diagrams
from diagrams.build_diagram import frag_resolve
from diagrams.coupl_fac import diagram_couplings
from precontract import precontract
from get_xr_result_spin_adapt import local_sectors
from XR_term import _multiplicity_block_is_zero
import state_window


class ProbeProvider(StreamedDensities):
    """
    Stands in for all densities of fragment A: a contraction of A's density (Python convention) with operands is
    resolved into the native active densities (terms) and returns, per term, the operands with the term's active
    slot values on the bra-state axis (label 0, concatenated over the terms; the ket-state axis has length 1).
    The terms of the last calls are in self.calls: [(name, chg_pair, channel, swapped, n_slots, offset), ...].
    """
    uncached = True    # precontract must not cache the results (the terms are recorded per call)

    def __init__(self, fragment, xr_level):
        super().__init__(fragment, {}, {}, xr_level, active_small=None)
        self.calls = []

    def contract(self, name, chg_pair, channel, rho_labels, operands):
        self._mode, self._terms = "count", []
        super().contract(name, chg_pair, channel, rho_labels, operands)
        offsets, self._P = [], 0
        for term in self._terms:
            offsets.append(self._P)
            self._P += self.n_act ** term[4]
        self._mode, self._next, self._offsets = "compute", 0, offsets
        result = super().contract(name, chg_pair, channel, rho_labels, operands)
        self.calls.append([term + (offset,) for term, offset in zip(self._terms, offsets)])
        return result

    def _out_shape(self, chg_pair, channel, state_labels, orb_labels, operands, out, swapped):
        sizes = {0: self._P if self._mode == "compute" else 1, 1: 1}
        for l in orb_labels:
            sizes[l] = self.n_mo
        for array, labels in operands:
            for l, n in zip(labels, array.shape):
                sizes.setdefault(l, n)
        return tuple(sizes[l] for l in out)

    def _active(self, name, chg_pair, channel, state_labels, orb_labels, operands, out, swapped, slot_orbitals=None):
        # (density slots that are outputs are restricted to the active orbitals here, see _add_term)
        sizes = {0: self._P if self._mode == "compute" else 1, 1: 1}
        for l in orb_labels:
            sizes[l] = self.n_act
        for array, labels in operands:
            for l, n in zip(labels, array.shape):
                sizes.setdefault(l, n)
        shape = tuple(sizes[l] for l in out)
        if self._mode == "count":
            self._terms.append((name, tuple(chg_pair), tuple(channel), swapped, len(orb_labels)))
            return np.zeros(shape)
        t, self._next = self._next, self._next + 1
        offset, k = self._offsets[t], len(orb_labels)
        # identities put the active slot values on the pseudo axes ("p", j)
        identity = np.eye(self.n_act)
        pseudo = [("p", j) for j in range(k)]
        others = [l for l in out if l not in (0, 1)]
        operands = list(operands) + [(identity, [pseudo[j], orb_labels[j]]) for j in range(k)]
        block = contract_labelled(operands, pseudo + others) if operands else np.ones(())
        block = np.reshape(block, (self.n_act ** k,) + block.shape[k:])
        result = np.zeros(shape)
        index = [slice(None)] * len(out)
        index[out.index(0)] = slice(offset, offset + self.n_act ** k)
        index[out.index(1)] = 0
        # the remaining axes of the result are the others in the order of out
        result[tuple(index)] = block
        return result


def probe_densities(fragment, real, xr_level):
    """density dictionary of fragment A for the probe: all types by the probe, the bookkeeping of the real one"""
    from dens_util import adjoint_name
    probe = ProbeProvider(fragment, xr_level)
    names = set(probe.native) | {adjoint_name(name) for name in probe.native}
    dens = {name: StreamedDensityType(probe, name) for name in names}
    for key in ("n_states", "n_states_bra", "overlap", "n_elec"):
        dens[key] = real[key]
    dens["rectangular"] = False
    return dens, probe


def _diagram_sets(ints, frag_order):
    """(diagram catalog, integrals, labels) of the XR[0] Hamiltonian (get_xr_H, xr_order 0: biorthogonal integrals
    for the monomer and the dimer terms)"""
    symm, bior, _ = ints
    if frag_order == 1:
        return [(ST_diagrams, struct(S=symm.S, T=bior.T), D.ST1[0]), (SU_diagrams, struct(S=symm.S, U=bior.U), D.SU1[0]),
                (SV_diagrams, struct(S=symm.S, V=bior.V), D.SV1[0])]
    return [(ST_diagrams, struct(S=symm.S, T=bior.T), D.ST2[0]), (SU_diagrams, struct(S=symm.S, U=bior.U), D.SU2[0]),
            (SV_diagrams, struct(S=symm.S, V=bior.V), D.SV2[0])]


class EmbeddedHamiltonian:
    """
    H^eff of fragment a (0 or 1 of the dimer) for the fixed states of the other fragment: dens are the densities of
    both fragments for the current states (as for get_xr_H, the ones of fragment a only provide the sectors and
    bookkeeping), fragment the HummrXRFragment of a, H1_other the monomer Hamiltonian of the other fragment
    (from get_xr_H). Trial vectors: x[p, b] with p over a's CSFs of its sectors (local order, see local_sectors) and b
    over the other fragment's local states.
    """
    def __init__(self, a, ints, dens, fragment, monomer_charges, H1_other, target_multiplicity=1, xr_level=0,
                 memory_budget=None):
        self.a, self.b = a, 1 - a
        self.memory_budget = memory_budget
        self.target_multiplicity = target_multiplicity
        self.fragment, self.monomer_charges = fragment, monomer_charges
        self.H1_other = H1_other
        layout = fragment.csf_layout()
        self.sectors_a = [(chg, mult) for chg, mult, _ in local_sectors(dens[a]['n_states'], monomer_charges[a])]
        self.n_csf = {sec: sum(dim for _, _, dim in layout[sec[0]][sec[1]]) for sec in self.sectors_a}
        self.rows, offset = {}, 0
        for sec in self.sectors_a:
            self.rows[sec] = slice(offset, offset + self.n_csf[sec])
            offset += self.n_csf[sec]
        self.dim_a = offset
        self.cols = {(chg, mult): sl for chg, mult, sl in local_sectors(dens[self.b]['n_states'], monomer_charges[self.b])}
        self.dim_b = max(sl.stop for sl in self.cols.values())
        self.timings = timer()
        probe_dens, self.probe = probe_densities(fragment, dens[a], xr_level)
        both = [None, None]
        both[a], both[self.b] = probe_dens, dens[self.b]
        self.monomer, self.dimer = {}, {}    # effective tensors, see _collect
        for frag_order in (1, 2):
            for catalog, integrals, labels in _diagram_sets(ints, frag_order):
                info = struct(densities=both, integrals=integrals, timings=self.timings,
                              target_multiplicity=target_multiplicity,
                              contract_cache=struct(rho_S=precontract(both, getattr(integrals, "S", integrals), self.timings),
                                                    general=precontract(both, integrals, self.timings)))
                self._collect(info, catalog, labels, frag_order)

    def _collect(self, info, catalog, labels, frag_order):
        """K tensors of all diagram terms: monomer[(term, sector)] = T[slots], dimer[(term, a_bra, a_ket, b_ket)] =
        T[slots, b (all of the other fragment's local states), b' (its ket sector)]"""
        a, b = self.a, self.b
        if frag_order == 1:
            subsystems = [((a,), [((sec,), (sec,))]) for sec in self.sectors_a]
        else:
            pairs = []
            for a_bra, a_ket in itertools.product(self.sectors_a, repeat=2):
                for b_bra, b_ket in itertools.product(self.cols, repeat=2):
                    t = [None, None]
                    t[a], t[b] = (a_bra, a_ket), (b_bra, b_ket)
                    # the blocks XR_term evaluates: total charge conserved, coupling to the target multiplicity
                    if a_bra[0] + b_bra[0] != a_ket[0] + b_ket[0]:
                        continue
                    if _multiplicity_block_is_zero(t, self.target_multiplicity):
                        continue
                    pairs.append(t)
            subsystems = [((0, 1), pairs)]
        for subsystem, transitions in subsystems:
            for trans in transitions:
                if frag_order == 1:
                    trans = [(trans[0][0], trans[1][0])]
                subsys_chgs = tuple((frag, ((t[0][0], t[1][0]), (t[0][1], t[1][1]))) for frag, t in zip(subsystem, trans))
                # (the other fragment's bra states in state chunks if the intermediates of the transition are too
                #  large, see state_window.py; the K tensors themselves are stored whole)
                for self._b_offset in self._b_chunks(frag_order, trans, catalog, labels, info):
                    for label in labels:
                        diagram = catalog.catalog[frag_order][label]
                        if diagram.permutations is None:
                            continue
                        for phase, permutation in diagram.permutations:
                            X = frag_resolve(info, subsys_chgs, permutation)
                            if not all(X.Dchg[m] == Dchg for m, Dchg in enumerate(diagram.Dchgs)):
                                continue
                            couplings = diagram_couplings(info, X, label, len(subsys_chgs))
                            m_a = permutation.index(subsystem.index(a))
                            for prefactor, channels in couplings:
                                Xk = X if channels is None else X.with_channels(channels)
                                self.probe.calls = []
                                if label == "u100":
                                    # special diagram (density of the permuted fragment 0, overlap of fragment 1)
                                    res = np.asarray(raw(Xk.ca0pq_U1pq(0, 1)))
                                    if m_a == 1:    # fragment a only enters by its overlap <p|x>
                                        self._add_overlap(phase * prefactor * res, trans)
                                        continue
                                    value = oe.contract("ij,kl->ikjl", res, np.asarray(Xk.overlap[1]))
                                else:
                                    value = diagram.contraction(Xk)
                                if value is None or (isinstance(value, list) and len(value) == 0):
                                    continue
                                if len(self.probe.calls) != 1:
                                    raise RuntimeError(f"diagram {label}: expected one density of fragment {a}, "
                                                       f"found {len(self.probe.calls)}")
                                value = phase * prefactor * np.asarray(value)
                                self._add(value, frag_order, m_a, trans, self.probe.calls[0])
                self._b_offset = 0

    def _b_chunks(self, frag_order, trans, catalog, labels, info):
        """the offsets of the state chunks of the other fragment's bra states for a dimer transition (one chunk at 0
        if the estimated intermediates fit state_window.chunk_bytes()), the window of each chunk active while the
        caller evaluates it"""
        if frag_order == 1 or state_window.chunk_bytes() is None:
            yield 0
            return
        b = self.b
        rho_b = info.densities[b]
        (b_bra, b_ket) = trans[b]
        n_rows = rho_b['n_states_bra'][b_bra[0]][b_bra[1]]
        k = 0
        for label in labels:
            diagram = catalog.catalog[frag_order][label]
            if diagram.permutations is not None:
                k = max(k, state_window.max_orbital_indices(diagram.contraction))
        est = state_window.estimate(n_rows, rho_b['n_states'][b_ket[0]][b_ket[1]], state_window.n_orbitals(rho_b), k)
        if state_window.PEAK_FACTOR * est <= state_window.chunk_bytes() or n_rows < 2:
            yield 0
            return
        per_row, start = est / n_rows, 0
        state_window.STATS["chunked"] += 1
        while start < n_rows:
            stop = start + state_window.rows_per_chunk(n_rows - start, per_row)
            w = state_window.activate(rho_b, b, b_bra, start, stop)
            try:
                yield start
            finally:
                state_window.deactivate(w)
            state_window.STATS["chunks"] += 1
            if w.peak > 0:
                per_row = w.peak / (stop - start)
            start = stop
        state_window.release_clones()

    def _add(self, value, frag_order, m_a, trans, terms):
        n = self.fragment.n_act
        if frag_order == 1:
            # axes (A bra = pseudo, A ket = 1)
            sec = trans[0][0]
            for name, chg_pair, channel, swapped, k, offset in terms:
                T = value[offset:offset + n ** k, 0].reshape((n,) * k)
                key = ((name, chg_pair, channel, swapped), sec)
                self.monomer[key] = self.monomer.get(key, 0) + T
            return
        # axes (i of permuted fragment 0, i of 1, j of 0, j of 1)
        a_bra, a_ket = trans[self.a]
        b_bra, b_ket = trans[self.b]
        m_b = 1 - m_a
        value = np.transpose(value, (m_a, 2 + m_a, m_b, 2 + m_b))[:, 0]    # (pseudo, b, b')
        for name, chg_pair, channel, swapped, k, offset in terms:
            T = value[offset:offset + n ** k].reshape((n,) * k + value.shape[1:])
            key = ((name, chg_pair, channel, swapped), a_bra, a_ket, b_ket)
            if key not in self.dimer:
                self.dimer[key] = np.zeros((n,) * k + (self.dim_b, T.shape[-1]))
            rows = self.cols[b_bra]
            start = rows.start + getattr(self, "_b_offset", 0)    # (a state chunk of b_bra, see _b_chunks)
            self.dimer[key][..., start:start + T.shape[-2], :] += T

    def _add_overlap(self, value, trans):
        """dimer term in which fragment a only enters by its overlap: value[b, b'] (the other fragment's piece)"""
        a_bra, a_ket = trans[self.a]
        b_bra, b_ket = trans[self.b]
        if a_bra != a_ket:
            return
        key = (("", (a_bra[0], a_bra[0]), ("overlap", a_bra[1]), False), a_bra, a_ket, b_ket)
        if key not in self.dimer:
            self.dimer[key] = np.zeros((self.dim_b, value.shape[1]))
        start = self.cols[b_bra].start + getattr(self, "_b_offset", 0)    # (a state chunk of b_bra, see _b_chunks)
        self.dimer[key][start:start + value.shape[0], :] += value

    def _open(self, term, trial, T, diagonal, transpose=False):
        """sigma of one native term (see _open_all), with the trial vectors in chunks: hummr's open contraction applies
        the rest of the chain to all trial vectors at once (its sparse sides, e.g. block 1 of ccaa for every orbital
        pair of every intermediate CSF block), a transient proportional to their number (pentacene (22,22) HCI
        fragments: 170-430 MB per vector for the monomer ccaa terms; naphthalene (10,10): ~5 MB).
        The chunk follows these bytes, not a count: XR_OPEN_CHUNK=auto (default) measures the bytes per vector of each
        term once per process (its first chunk of 2 vectors, hummr's last_open_info) and uses chunks of
        XR_OPEN_CHUNK_MB (default 4096) MB; n > 0: fixed chunks of n; 0: all at once.  (The speed no longer depends on the chunk: hummr's
        diagonal mode is one GEMM per block since 2026-11-27, see HUMMR_OPEN_DIAG_GEMM; before, chunks of 8 were faster
        because the old loop left the cache.)  All-zero trial vectors are left out (of the 56 columns
        only the ~8 B states that couple to the target charge and spin are nonzero per A sector: the main saving of
        the pentacene ccaa transient, 7 -> 1-3 GB).  diagonal: the output columns are
        the trial vectors (concatenated); else T's last axis runs over them and the chunks' contributions add up.
        XR_OPEN_CHUNK_CHECK=1: the first chunked call per term is compared with the unchunked one"""
        # all-zero trial vectors (e.g. the sectors the guess does not occupy) contribute nothing: left out (and they
        # would make the probe below see empty sparse sides)
        nz = [i for i, v in enumerate(trial) if np.any(v)]
        if len(nz) < len(trial):
            T = np.asarray(T)
            if not nz:
                # sigma lives on the open side (native bra if open_bra, see _open_all); columns: the trial vectors
                # (diagonal) or the g axis of T
                _, chg_pair, channel, swapped = term
                out_sec = (chg_pair[0], channel[0]) if swapped == transpose else (chg_pair[1], channel[1])
                return np.zeros((self.n_csf[out_sec], len(trial) if diagonal else T.shape[-2]))
            part = self._open(term, [trial[i] for i in nz], T if diagonal else T[..., nz], diagonal, transpose)
            if not diagonal:
                return part
            out = np.zeros((part.shape[0], len(trial)))
            out[:, nz] = part
            return out
        n = len(trial)
        if OPEN_CHUNK == 0 or n <= 1 or (OPEN_CHUNK > 0 and n <= OPEN_CHUNK):
            return self._open_all(term, trial, T, diagonal, transpose)
        T = np.asarray(T)
        # bytes per trial vector by (engine, term, transpose), kept across the H^eff of the sweeps (same spaces)
        key = (id(self.fragment._engine), term, transpose)
        out, k0 = None, 0
        while k0 < n:
            per_vec = _CHUNK_PER_VEC.get(key)
            probe = OPEN_CHUNK < 0 and per_vec is None
            if OPEN_CHUNK > 0:
                size = OPEN_CHUNK
            elif probe:
                size = 2
            else:
                size = int(max(1, OPEN_CHUNK_BYTES // per_vec))
            k1 = min(n, k0 + size)
            if diagonal:
                part = self._open_all(term, trial[k0:k1], T, True, transpose)
                out = part if out is None else np.concatenate([out, part], axis=1)
            else:
                part = self._open_all(term, trial[k0:k1], T[..., k0:k1], False, transpose)
                out = part if out is None else out + part
            if probe:
                info = getattr(self.fragment._engine, "last_open_info", None)
                b = info()[0] if info is not None else None
                # (the engine's bytes over the vectors of the probe chunk: includes its fixed part, so slightly
                #  conservative; an older hummr without last_open_info: chunks of 8)
                pv = OPEN_CHUNK_BYTES / 8 if b is None else b / (k1 - k0)
                _CHUNK_PER_VEC[key] = pv = float(max(pv, 1.0))
                if os.environ.get("XR_OPEN_CHUNK_VERBOSE", "") == "1":
                    print(f"XR_OPEN_CHUNK auto {term[0]!r} {term[1]} {term[2][:2]}{' T' if transpose else ''}: "
                          f"{pv / 2**20:.2f} MB per vector, chunks of {int(max(1, OPEN_CHUNK_BYTES // pv))}", flush=True)
            k0 = k1
        if OPEN_CHUNK_CHECK and term[0] not in _CHUNK_CHECKED:
            _CHUNK_CHECKED.add(term[0])
            ref = self._open_all(term, trial, T, diagonal, transpose)
            print(f"XR_OPEN_CHUNK check {term[0]!r} ({n} vectors, per vector {_CHUNK_PER_VEC.get(key)}): max |diff| "
                  f"{np.abs(out - ref).max():.2e} (max |sigma| {np.abs(ref).max():.2e})", flush=True)
        return out

    def _open_all(self, term, trial, T, diagonal, transpose=False):
        """sigma of one native term: open bra (native bra = A's bra CSFs) or open ket (swapped: native ket), for
        transpose the other side (trial vectors on A's bra CSFs, sigma on its ket CSFs)"""
        name, chg_pair, channel, swapped = term
        if name == "":
            raise ValueError("overlap terms are handled separately")
        n_c, n_a = name.count("c"), name.count("a")
        path = list(channel[4][0]) + list(channel[4][1])
        sigma = self.fragment._engine.contract_density_open(n_c, n_a, channel[3], chg_pair[0], channel[0], chg_pair[1],
                                                            channel[1], list(trial), swapped == transpose, channel[2], path,
                                                            diagonal, np.ascontiguousarray(T))
        if os.environ.get("XR_OPEN_CHUNK_VERBOSE", "") == "2" and hasattr(self.fragment._engine, "last_open_info"):
            b = self.fragment._engine.last_open_info()
            print(f"XR_OPEN_BYTES {name!r} {chg_pair} {channel[:2]}{' T' if transpose else ''} {len(trial)} vectors: "
                  f"{b[0] / 2**20:.1f} MB", flush=True)
        return np.asarray(sigma) / self.probe._cg_factor(channel)

    def _csf_diagonal(self, term, sec, T):
        """sum_slots <p|O|p>[slots] T[slots, g] of one native term for all CSFs p of sector sec: (CSF, g)"""
        name, chg_pair, channel, swapped = term
        if chg_pair[0] != chg_pair[1] or channel[0] != channel[1] or (chg_pair[0], channel[0]) != sec:
            raise ValueError(f"term {term} is not diagonal in sector {sec}")
        # <p|O^+|p> = <p|O|p> (real), the swapped (adjoint) terms need no special treatment
        n_c, n_a = name.count("c"), name.count("a")
        path = list(channel[4][0]) + list(channel[4][1])
        diag = self.fragment._engine.contract_density_csf_diagonal(n_c, n_a, channel[3], chg_pair[0], channel[0],
                                                                   channel[2], path, np.ascontiguousarray(T))
        return np.asarray(diag) / self.probe._cg_factor(channel)

    def diagonal(self):
        """the diagonal of H^eff: D[p, b] = H^eff_{pb,pb} (for the Davidson preconditioner and the CIPSI denominator)"""
        if hasattr(self, "_diagonal"):
            return self._diagonal
        D = np.zeros((self.dim_a, self.dim_b)) + np.real(np.diag(np.asarray(self.H1_other)))[None, :]
        for (term, sec), T in self.monomer.items():
            rows = self.rows[sec]
            if term[0] == "":
                D[rows] += float(T)
                continue
            D[rows] += self._csf_diagonal(term, sec, np.asarray(T)[..., None])
        for (term, a_bra, a_ket, b_ket), T in self.dimer.items():
            if a_bra != a_ket:
                continue
            cols = self.cols[b_ket]
            j = np.arange(cols.stop - cols.start)
            T_diag = np.asarray(T)[..., cols.start + j, j]    # (slots, b) with b = b' in b_ket
            if term[0] == "":
                D[self.rows[a_bra], cols] += T_diag[None, :]
                continue
            D[self.rows[a_bra], cols] += self._csf_diagonal(term, a_bra, np.ascontiguousarray(T_diag))
        self._diagonal = D
        return D

    def _sigma_op_cache(self):
        """raises hummr's shared op-list cache for the sigma calls (once, until release()): by default it follows the
        density cache limit, the engines' share of the budget for the density builds (1.4 GB at a 20 GB budget), so the
        ~70 op lists of the pentacene sigma (~5 GB) were rebuilt in every sigma (329 misses -> 67 at 8 GB, sigma
        97 -> 92 s); the densities are built when the sigma calls start, their share is free"""
        if getattr(self, "_op_cache_set", False):
            return
        self._op_cache_set = True
        setter = getattr(self.fragment._engine, "set_op_cache_limit", None)
        env = os.environ.get("XR_SIGMA_OP_CACHE_MB")
        if setter is None or "HUMMR_OP_CACHE_BYTES" in os.environ:
            return
        if env is not None:
            limit = float(env) * 2**20
        else:
            limit = SIGMA_OP_FRACTION * self.memory_budget if self.memory_budget else SIGMA_OP_DEFAULT_BYTES
        if limit > 0:
            setter(float(limit))

    def release(self):
        """the op-list cache back to hummr's default (after the Davidson and the compression of a sweep step)"""
        if getattr(self, "_op_cache_set", False):
            setter = getattr(self.fragment._engine, "set_op_cache_limit", None)
            if setter is not None:
                setter(-1.0)
            self._op_cache_set = False

    def _drop_open_engines(self):
        """hummr's engines of the open contractions hold the trial vectors of one sigma, which do not recur: dropped
        after every sigma (they held most of the memory of the phenalenyl Davidson sweeps, see dropOpenEngines)"""
        drop = getattr(self.fragment._engine, "drop_open_engines", None)
        if drop is not None and os.environ.get("XR_DROP_OPEN", "1") != "0":    # (XR_DROP_OPEN=0: the old behavior)
            drop()
            # (the engines' sparse sides are millions of small blocks, freed from the arenas of all OpenMP threads,
            #  which glibc keeps; heap.trim returns them, rate limited, see heap.py)
            heap.trim()

    def dimer_terms(self, x, transpose=False):
        """the contributions of the individual dimer terms to H^eff x (transpose: (H^eff)^T x), for the density-matrix
        perturbation (generator, one dim_a x dim_b array at a time)"""
        try:
            for (term, a_bra, a_ket, b_ket), T in self.dimer.items():
                y = np.zeros((self.dim_a, self.dim_b))
                self._add_dimer_term(y, x, term, a_bra, a_ket, b_ket, T, transpose)
                yield y
        finally:
            self._drop_open_engines()

    def dimer_term_blocks(self, x, transpose=False):
        """the contributions of the individual dimer terms to H^eff x (transpose: (H^eff)^T x), for the density-matrix
        perturbation, as (sector, block): block the term's nonzero part of y[rows[sector]], only the columns of the
        other fragment's states it can reach (dimer_terms without its full dim_a x dim_b zero array per term; the
        column order is not the one of y, which X X^T of davidson_compress does not need)"""
        try:
            for (term, a_bra, a_ket, b_ket), T in self.dimer.items():
                cols = self.cols[b_ket]
                if not transpose:
                    if term[0] == "":
                        T = np.asarray(T)
                        g = np.flatnonzero(np.any(T != 0, axis=1))
                        yield a_bra, x[self.rows[a_ket]][:, cols] @ T[g].T
                        continue
                    g, Tg = self._g_trim((term, a_bra, a_ket, b_ket), T)
                    trial = [x[self.rows[a_ket], j] for j in range(cols.start, cols.stop)]
                    yield a_bra, self._open(term, trial, Tg, False)
                    continue
                if term[0] == "":
                    yield a_ket, x[self.rows[a_bra]] @ T
                    continue
                # only the trial vectors on the g rows of T (the others meet zeros of T)
                g, Tg = self._g_trim((term, a_bra, a_ket, b_ket), T)
                xa = x[self.rows[a_bra]]
                trial = [xa[:, j] for j in (range(g.start, g.stop) if isinstance(g, slice) else g)]
                yield a_ket, self._open(term, trial, np.swapaxes(Tg, -1, -2), False, transpose=True)
        finally:
            self._drop_open_engines()

    def _g_trim(self, key, T):
        """the rows of a dimer term's T[..., g, b'] on the other fragment's bra states g that are not all zero (only
        the b_bra sectors that couple, ~8-20 of dim_b = 56-118 pentacene states) and T restricted to them, cached per
        key.  hummr's non-diagonal open contraction costs ~ the number of g columns (the product with T and every op's
        M Y have one column per g), so the zero rows were most of the dimer-term time.  XR_DIMER_TRIM=0: all rows"""
        cache = self.__dict__.setdefault("_g_trim_cache", {})
        if key not in cache:
            T = np.asarray(T)
            if not DIMER_TRIM:
                cache[key] = (slice(0, T.shape[-2]), T)
            else:
                nz = np.flatnonzero(np.any(T != 0, axis=tuple(range(T.ndim - 2)) + (T.ndim - 1,)))
                if len(nz) and nz[-1] - nz[0] + 1 == len(nz):
                    g = slice(int(nz[0]), int(nz[-1]) + 1)
                else:
                    g = nz
                cache[key] = (g, np.ascontiguousarray(T[..., g, :]))
        return cache[key]

    def _dimer_groups(self):
        """the dimer terms (without the overlap ones) grouped by (term, a_bra, a_ket): one open contraction per group
        with the trial vectors of all its b_ket sectors at once (x[rows(a_ket)] on their columns) and T's g rows the
        union of the groups' (see _g_trim), T zero where a b_ket's term has no g row (exact: the b_ket sectors act on
        disjoint trial columns).  The same A ket vectors then enter one engine instead of one per b_ket.
        XR_DIMER_GROUP=0: one contraction per term"""
        if hasattr(self, "_groups"):
            return self._groups
        by = {}
        for key, T in self.dimer.items():
            term, a_bra, a_ket, b_ket = key
            if term[0] == "":
                continue
            by.setdefault((term, a_bra, a_ket) if DIMER_GROUP else key, []).append((b_ket, key, T))
        groups = []
        for gkey, members in by.items():
            members.sort(key=lambda m: self.cols[m[0]].start)
            g_sets = [self._g_trim(key, T)[0] for _, key, T in members]
            g_all = np.unique(np.concatenate([np.arange(self.dim_b)[g] for g in g_sets]))
            if len(g_all) and g_all[-1] - g_all[0] + 1 == len(g_all):
                g_all = slice(int(g_all[0]), int(g_all[-1]) + 1)
            n_g = len(np.arange(self.dim_b)[g_all])
            cols = [self.cols[b_ket] for b_ket, _, _ in members]
            n_cols = sum(c.stop - c.start for c in cols)
            if len(members) == 1:
                g, Tg = self._g_trim(members[0][1], members[0][2])
                groups.append((gkey, members[0][1][1], members[0][1][2], g, cols, Tg))
                continue
            T0 = np.asarray(members[0][2])
            Tm = np.zeros(T0.shape[:-2] + (n_g, n_cols))
            pos_of = {int(v): i for i, v in enumerate(np.arange(self.dim_b)[g_all])}
            c0 = 0
            for (b_ket, key, T), c in zip(members, cols):
                g, Tg = self._g_trim(key, T)
                rows_m = [pos_of[int(v)] for v in np.arange(self.dim_b)[g]]
                Tm[..., rows_m, c0:c0 + (c.stop - c.start)] = Tg
                c0 += c.stop - c.start
            groups.append((gkey, members[0][1][1], members[0][1][2], g_all, cols, Tm))
        self._groups = groups
        return groups

    @staticmethod
    def _add_cols(y_rows, g, part):
        """y_rows[:, g] += part (g a slice or an index array)"""
        if isinstance(g, slice):
            y_rows[:, g] += part
        else:
            y_rows[:, g] = y_rows[:, g] + part

    def _add_dimer_term(self, y, x, term, a_bra, a_ket, b_ket, T, transpose):
        """y += (one dimer term of H^eff) x, or its transpose"""
        cols = self.cols[b_ket]
        if not transpose:
            if term[0] == "":
                y[self.rows[a_bra]] += x[self.rows[a_ket]][:, cols] @ T.T
                return
            g, Tg = self._g_trim((term, a_bra, a_ket, b_ket), T)
            trial = [x[self.rows[a_ket], j] for j in range(cols.start, cols.stop)]
            self._add_cols(y[self.rows[a_bra]], g, self._open(term, trial, Tg, False))
            return
        # (H^eff)^T: from A's bra CSFs and all of the other fragment's states to A's ket CSFs and the states of b_ket
        if term[0] == "":
            y[self.rows[a_ket], cols] += x[self.rows[a_bra]] @ T
            return
        trial = [x[self.rows[a_bra], j] for j in range(self.dim_b)]
        y[self.rows[a_ket], cols] += self._open(term, trial, np.swapaxes(T, -1, -2), False, transpose=True)

    def _sigma_units(self, x):
        """the terms of one sigma call as (A bra sector, A ket sector, kind, evaluate(sigma)), in the order of the
        monomer terms, the overlap dimer terms and the grouped dimer terms (see sigma)"""
        units = []
        for (term, sec), T in self.monomer.items():
            rows = self.rows[sec]
            if term[0] == "":
                units.append((sec, sec, ("monomer", "", sec, sec), lambda s, T=T, rows=rows: s.__setitem__(
                    rows, s[rows] + float(T) * x[rows])))
                continue
            def ev(s, term=term, T=T, rows=rows):
                trial = [x[rows, j] for j in range(self.dim_b)]
                s[rows] += self._open(term, trial, T, True)
            units.append((sec, sec, ("monomer", term[0], sec, sec), ev))
        for (term, a_bra, a_ket, b_ket), T in self.dimer.items():
            if term[0] != "":
                continue
            units.append((a_bra, a_ket, ("dimer", "", a_bra, a_ket),
                          lambda s, term=term, a_bra=a_bra, a_ket=a_ket, b_ket=b_ket, T=T:
                          self._add_dimer_term(s, x, term, a_bra, a_ket, b_ket, T, False)))
        for gkey, a_bra, a_ket, g, cols, Tg in self._dimer_groups():
            def ev(s, gkey=gkey, a_bra=a_bra, a_ket=a_ket, g=g, cols=cols, Tg=Tg):
                rows = self.rows[a_ket]
                trial = [x[rows, j] for c in cols for j in range(c.start, c.stop)]
                self._add_cols(s[self.rows[a_bra]], g, self._open(gkey[0], trial, Tg, False))
            units.append((a_bra, a_ket, ("dimer", gkey[0][0], a_bra, a_ket), ev))
        return units

    def sigma(self, x):
        """H^eff x for x[p, b] (A's CSFs x the other fragment's local states); XR_SIGMA_SECTOR_RESIDENT=1: the terms
        grouped by A's sector pair, hummr's work data released after every group (see SIGMA_SECTOR_RESIDENT)"""
        prof = _SigmaProfile.get()
        scan = os.environ.get("XR_OPEN_CHUNK_SCAN", "")
        if prof and scan:    # (profiling: sigma call i with the i-th XR_OPEN_CHUNK setting of the comma list)
            global OPEN_CHUNK
            setting = scan.split(",")[min(prof.calls, len(scan.split(",")) - 1)].strip().lower()
            OPEN_CHUNK = -1 if setting == "auto" else int(setting)
            print(f"SIGMAPROF sigma {prof.calls + 1}: XR_OPEN_CHUNK={setting}", flush=True)
        self._sigma_op_cache()
        sigma = x @ np.asarray(self.H1_other).T
        units = self._sigma_units(x)
        release = getattr(self.fragment._engine, "release_work_data", None) if SIGMA_SECTOR_RESIDENT else None
        if release is not None:
            # (stable: within a sector pair the terms keep their order)
            order = {sp: i for i, sp in enumerate(sorted({(u[0], u[1]) for u in units}))}
            units.sort(key=lambda u: order[(u[0], u[1])])
        for i, (a_bra, a_ket, key, ev) in enumerate(units):
            t0 = prof.start() if prof and key[1] != "" else None
            ev(sigma)
            if t0 is not None: prof.stop(t0, key)
            if release is not None and (i + 1 == len(units) or units[i + 1][:2] != (a_bra, a_ket)):
                t_r = prof.start() if prof else None
                release(True)
                if t_r is not None: prof.stop(t_r, ("release", "", a_bra, a_ket))
        if prof: prof.report(self)
        if prof and os.environ.get("XR_SIGMA_CHECKSUM", "") == "1":
            print(f"SIGMAPROF checksum sigma {prof.calls}: sum {sigma.sum():.15e} norm {np.linalg.norm(sigma):.15e}",
                  flush=True)
        self._drop_open_engines()
        if prof: prof.after_drop(self)
        return sigma

    def sigma_T(self, x):
        """(H^eff)^T x for x[p, b], e.g. for the left eigenvectors (H^eff is not symmetric at XR[0])"""
        self._sigma_op_cache()
        sigma = x @ np.asarray(self.H1_other)
        for (term, sec), T in self.monomer.items():
            rows = self.rows[sec]
            if term[0] == "":
                sigma[rows] += float(T) * x[rows]
                continue
            trial = [x[rows, j] for j in range(self.dim_b)]
            sigma[rows] += self._open(term, trial, T, True, transpose=True)
        for (term, a_bra, a_ket, b_ket), T in self.dimer.items():
            self._add_dimer_term(sigma, x, term, a_bra, a_ket, b_ket, T, True)
        self._drop_open_engines()
        return sigma

    def states_to_csf(self, states_a, d):
        """x[p, b] of the product-basis vector d[a, b] (a over A's local states) for A's states (CI vectors per sector)"""
        x = np.zeros((self.dim_a, self.dim_b))
        offset = 0
        for chg, mult, sl in local_sectors({c: {m: len(v) for m, v in bm.items()} for c, bm in states_a.items()},
                                           self.monomer_charges[self.a]):
            C = np.array(states_a[chg][mult], dtype=float).T    # (CSF, state)
            x[self.rows[(chg, mult)]] += C @ d[sl]
        return x


class _SigmaProfile:
    """XR_SIGMA_PROFILE=N: for the first N sigma calls of H^eff, the time and the RSS growth (resident set, /proc) per
    term (kind, operator string of A, A's bra and ket sectors), hummr's memory_info of the fragment engine before and
    after drop_open_engines, and the RSS and the peak (VmHWM); XR_SIGMA_STOP=1 ends the run (SystemExit) after the
    N-th sigma (memory/runtime diagnostics without the full Davidson)"""
    _inst = None

    def __init__(self, n):
        self.n, self.calls, self.rows = n, 0, {}

    @classmethod
    def get(cls):
        n = int(os.environ.get("XR_SIGMA_PROFILE", "0") or 0)
        if n <= 0:
            return None
        if cls._inst is None:
            cls._inst = cls(n)
        return cls._inst if cls._inst.calls < n else None

    @staticmethod
    def _status():
        out = {}
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmRSS", "VmHWM")):
                    k, v = line.split(":")
                    out[k] = int(v.split()[0]) * 1024
        return out

    def start(self):
        import time
        return (time.time(), self._status()["VmRSS"])

    def stop(self, t0, key):
        import time
        st = self._status()
        r = self.rows.setdefault(key, [0, 0.0, 0, 0])
        r[0] += 1; r[1] += time.time() - t0[0]; r[2] = max(r[2], st["VmRSS"] - t0[1]); r[3] = max(r[3], st["VmHWM"])
        if st["VmRSS"] - t0[1] > 1e9:    # (printed at once: a run killed by its memory cap still shows the culprit)
            print(f"SIGMAPROF   + {(st['VmRSS'] - t0[1]) / 1e9:.2f} GB in {time.time() - t0[0]:.1f} s: {key}, RSS "
                  f"{st['VmRSS'] / 1e9:.2f} GB", flush=True)

    def _engine_info(self, emb):
        eng = emb.fragment._engine
        if not hasattr(eng, "memory_info"):
            return "no memory_info"
        return ", ".join(f"{k} {v / 1e9:.2f} GB" if k not in ("engines", "intermediate_spaces", "intermediate_cfgs",
                                                               "sparse_blocks", "sparse_sides") else f"{k} {int(v)}"
                         for k, v in eng.memory_info().items())

    def report(self, emb):
        GB = 1e9
        self.calls += 1
        st = self._status()
        tot = sum(r[1] for r in self.rows.values())
        print(f"SIGMAPROF sigma {self.calls}: {tot:.1f} s in {len(self.rows)} terms, RSS {st['VmRSS'] / GB:.2f} GB, "
              f"peak {st['VmHWM'] / GB:.2f} GB, dim_a {emb.dim_a}, dim_b {emb.dim_b}")
        by_kind = {}
        for (kind, name, a, b), r in self.rows.items():
            k = by_kind.setdefault((kind, name), [0, 0.0, 0])
            k[0] += r[0]; k[1] += r[1]; k[2] = max(k[2], r[2])
        for (kind, name), k in sorted(by_kind.items(), key=lambda t: -t[1][1]):
            print(f"SIGMAPROF   {kind:7s} {name:6s} {k[0]:5d} calls {k[1]:8.1f} s, max RSS growth in one call "
                  f"{k[2] / GB:6.2f} GB")
        for key, r in sorted(self.rows.items(), key=lambda t: -t[1][2])[:8]:
            print(f"SIGMAPROF   largest RSS growth {r[2] / GB:6.2f} GB ({r[1]:.1f} s): {key}")
        print(f"SIGMAPROF   hummr before drop: {self._engine_info(emb)}", flush=True)
        self.rows = {}

    def after_drop(self, emb):
        st = self._status()
        print(f"SIGMAPROF   hummr after drop: {self._engine_info(emb)}; RSS {st['VmRSS'] / 1e9:.2f} GB", flush=True)
        if self.calls >= self.n and os.environ.get("XR_SIGMA_STOP", "") == "1":
            raise SystemExit(f"XR_SIGMA_STOP after {self.calls} sigma calls")
