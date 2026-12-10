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
Spin-adapted splitting of fragment states by the occupation of the strong orbitals (exact-bridge ansatz, step 2).

In the corresponding-orbital basis with the strong orbitals last (pair_rotation.py), a state |Psi S S> with the last
strong orbital s splits as

    |Psi S S> = chi0 + a+_{s alpha} a+_{s beta} chi2 + sum_{S_w = S -+ 1/2} sum_m <S_w, S-m; 1/2, m|S S> a+_{s m} chi1[S_w]_{S-m}

with weak states (orbital s empty): chi0 (N, S), chi2 = a_{s beta} a_{s alpha} Psi (N - 2, S) and chi1[S_w] (N - 1, a
multiplet of spin S_w, given by its M = S_w component), a+_{s, +1/2} = a+_{s alpha}, a+_{s, -1/2} = a+_{s beta}.  Since
hummr's CSFs are genealogical in increasing orbital order, the weak parts are vectors of hummr's own CSF sectors (zero
on the CSFs with orbital s occupied), so their densities come from the same hummr instance.  They are obtained from
hummr's densities between the strong-empty unit CSFs of the target sector and the states, without assuming a CSF
convention:
  - single annihilator (stretched elements, at_{+1/2} = a_beta, at_{-1/2} = -a_alpha):
        <b S_w S_w| at_q(s) |Psi S S> = -<S_w S_w; 1/2 1/2|S S> chi1[S - 1/2][b]           (q = -1/2)
                                       =  <S_w S_w; 1/2 -1/2|S S> chi1[S + 1/2][b]          (q = +1/2)
  - pair annihilator, rank-0 channel at (s, s): -sqrt(2) <b| a_{s beta} a_{s alpha} |Psi>   (verified, Be 6-31G).
More strong orbitals (the last K active orbitals) are split recursively, the last one first: in a weak part all later
orbitals are empty, so the next strong orbital is again the last possible open shell of the genealogical coupling.
A component is labelled by the path of (orbital, occupation, multiplicity of the weak part after removing it).
"""

from functools import lru_cache
import os
import numpy as np
from sympy import Rational
from sympy.physics.quantum.cg import CG


def _unit_rows(dim, idx):
    """the unit CSF vectors e_i (i in idx) as rows, without the dense (dim, dim) identity (98010 CSFs: 77 GB)"""
    E = np.zeros((len(idx), dim)); E[np.arange(len(idx)), idx] = 1.0
    return E


@lru_cache(maxsize=None)
def clebsch_gordan(twoj1, twom1, twoj2, twom2, twoJ, twoM):
    h = lambda x: Rational(x, 2)
    return float(CG(h(twoj1), h(twom1), h(twoj2), h(twom2), h(twoJ), h(twoM)).doit())


def required_sectors(fragment, sectors, n_strong, glue=False):
    """{chg: [mult]} of all sectors reached by removing up to 2 n_strong electrons from the sectors {chg: [mult]} (those
    with CSFs in the active space), i.e. the ones hummr has to be initialized with for the splitting; glue: also the
    sectors of the glued states (a strong configuration of up to 2 n_strong electrons on such a weak part, i.e. charge
    shifts down to -2 n_strong) and their weak parts"""
    out = {}
    shifts = range(-2 * n_strong, 4 * n_strong + 1) if glue else range(2 * n_strong + 1)
    for chg, mults in sectors.items():
        for dq in shifts:
            for m in fragment.multiplicities(chg + dq):
                if any(abs(m - m0) <= abs(dq) + (2 * n_strong if glue else 0) for m0 in mults):
                    out.setdefault(chg + dq, set()).add(m)
    return {chg: sorted(ms) for chg, ms in out.items()}


def split_closure(selected, n_strong=1):
    """
    the selected CI spaces {chg: {mult: CFGs}} extended by the CFGs the splitting reaches (with the n_strong strong
    orbitals last, CFG strings of 0/1/2 per active orbital), the strong orbitals emptied one after the other (the last
    one first, as StrongSplit): a CFG with the strong orbital singly occupied gives the CFG with that orbital empty in the
    sectors (chg + 1, mult -+ 1) of the weak part chi^1, a doubly occupied one in (chg + 2, mult) of chi^2, wherever the
    open shells allow the multiplicity; an empty one stays.  The weak parts of the selected states (and the intermediate
    parts of the recursive splitting) then lie in the selected spaces of their sectors (XR sectors, e.g. the neutral
    weak parts of the anion states, and the extra sectors of the splitting), i.e. the splitting is exact.
    """
    out = {chg: {mult: set(cfgs) for mult, cfgs in by_mult.items()} for chg, by_mult in selected.items()}
    def reach(chg, mult, cfg, positions):
        if not positions:
            return
        p, rest = positions[0], positions[1:]
        if cfg[p] == "0":
            reach(chg, mult, cfg, rest)
            return
        weak = cfg[:p] + "0" + cfg[p + 1:]
        n_open = weak.count("1")
        targets = [(chg + 1, mult - 1), (chg + 1, mult + 1)] if cfg[p] == "1" else [(chg + 2, mult)]
        for c, m in targets:
            if m >= 1 and n_open >= m - 1 and (n_open - m + 1) % 2 == 0:
                out.setdefault(c, {}).setdefault(m, set()).add(weak)
                reach(c, m, weak, rest)
    for chg, by_mult in selected.items():
        for mult, cfgs in by_mult.items():
            for cfg in cfgs:
                reach(chg, mult, cfg, [len(cfg) - 1 - j for j in range(n_strong)])
    return out


def state_closure(states, layout, n_strong=1, thresh=1e-8):
    """
    split_closure restricted to the CFGs the states actually populate: the CFGs of layout (the selected spaces of the
    states, {chg: {mult: [(cfg, pos, dim)]}}) plus the strong-empty CFGs reached from the CFGs with a weight above
    thresh (largest weight sum over the CSFs of the CFG of any state of any fragment); the weak parts lose at most the
    weight of the dropped CFGs (visible in the norm sum rule of the splitting).  states: [states[chg][mult]] per fragment
    """
    populated, kept = {}, {}
    for st in states:
        for chg, by_mult in st.items():
            for mult, vecs in by_mult.items():
                if not len(vecs):
                    continue
                V = np.asarray(vecs, dtype=float)
                for cfg, pos, dim in layout[chg][mult]:
                    kept.setdefault(chg, {}).setdefault(mult, set()).add(cfg)
                    if cfg[-n_strong:] != "0" * n_strong and (V[:, pos:pos + dim] ** 2).sum(axis=1).max() > thresh:
                        populated.setdefault(chg, {}).setdefault(mult, set()).add(cfg)
    closure = split_closure(populated, n_strong)
    for chg, by_mult in closure.items():
        for mult, cfgs in by_mult.items():
            kept.setdefault(chg, {}).setdefault(mult, set()).update(cfgs)
    return kept


class StrongSplit(object):
    """splitting of the states of one fragment (hummr fragment, all sectors involved initialized) by the occupation of
    the strong active orbitals (indices, the last ones); selected: the CI spaces are selected ones extended by
    split_closure, so a sector without CFGs receives no weak parts (instead of being refused)"""
    def __init__(self, fragment, strong, selected=False):
        self.fragment, self.selected = fragment, selected
        self.strong = sorted(strong, reverse=True)                  # the last one first
        self.layout = fragment.csf_layout()
        self.n_act = next(len(cfg) for by_mult in self.layout.values() for lst in by_mult.values() for cfg, _, _ in lst)
        self._channels = {}         # (n_a, bra sector, ket sector) -> (rank2, path, restr) of the channel used
        self.check = os.environ.get("XR_SPLIT_CHECK", "") not in ("", "0")
    def _channel(self, n_a, bra, ket, want, ket_vec):
        """the channel (restr_ca, rank2, path) of the annihilation string a (n_a 1) or aa (n_a 2, the rank-0 one)
        from bra <- ket, found from a density with a single unit bra (cheap)"""
        key = (n_a, bra, ket)
        if key not in self._channels:
            dens = self.fragment.density_sector(0, n_a, 0, bra, ket, [_unit_rows(self.dim(*bra), [0])[0]],
                                                [np.asarray(ket_vec, dtype=float)])
            chans = [ch for ch in dens if want(ch)]
            if len(chans) != 1:
                raise RuntimeError(f"expected one channel of {'a' * n_a} for {bra} <- {ket}, found {len(chans)}")
            ch = chans[0]
            self._channels[key] = (ch[3], ch[2], list(ch[4][0]) + list(ch[4][1]))
        return self._channels[key]
    def _apply(self, n_a, bra, ket, vecs, tensor, want):
        """(n_states, dim(bra)): the open-bra contraction sum_slots tensor[slots] <k|a..a[slots]|vec> for all CSFs k of
        bra at once (hummr's sigma route), instead of the densities with one unit bra per CSF of bra"""
        restr, rank2, path = self._channel(n_a, bra, ket, want, vecs[0])
        out = self.fragment._engine.contract_density_open(0, n_a, restr, bra[0], bra[1], ket[0], ket[1],
                                                          [np.ascontiguousarray(v) for v in vecs], True, rank2, path,
                                                          True, np.ascontiguousarray(tensor, dtype=float))
        return np.asarray(out, dtype=float).reshape(self.dim(*bra), len(vecs)).T      # (hummr: bra CSF, state)
    def dim(self, chg, mult):
        return sum(n for _, _, n in self.layout[chg][mult])
    def exists(self, chg, mult):
        """the sector has CSFs; a sector that has CSFs in the active space but was not initialized in hummr is refused
        (its parts would be lost silently; see required_sectors)"""
        if chg in self.layout and mult in self.layout[chg] and self.dim(chg, mult) > 0:
            return True
        if mult in self.fragment.multiplicities(chg) and not self.selected:
            raise RuntimeError(f"sector (charge {chg}, multiplicity {mult}) is needed for the splitting but not "
                               f"initialized in hummr (request it in get_states, see required_sectors)")
        return False
    def empty_mask(self, chg, mult, orbitals):
        """CSFs of the sector with all the given orbitals empty"""
        mask = np.zeros(self.dim(chg, mult), dtype=bool)
        for cfg, start, n in self.layout[chg][mult]:
            mask[start:start + n] = all(cfg[o] == "0" for o in orbitals)
        return mask
    def split_one(self, chg, mult, vecs, s, done=()):
        """one strong orbital s (the orbitals done already empty): {(occ, mult_w): (sector, vectors (n_states, dim))};
        occ 0: chi0, 2: chi2, 1: chi1[S_w] with mult_w = 2 S_w + 1"""
        vecs = np.asarray(vecs, dtype=float).reshape(-1, self.dim(chg, mult))
        empty = tuple(done) + (s,)
        out = {}
        out[0, mult] = ((chg, mult), vecs * self.empty_mask(chg, mult, empty)[None, :])
        twoS = mult - 1
        for mult_w in (mult - 1, mult + 1):
            if mult_w < 1 or not self.exists(chg + 1, mult_w):
                continue
            mask = self.empty_mask(chg + 1, mult_w, empty)
            idx = np.flatnonzero(mask)
            if not len(idx):
                continue
            e_s = np.zeros(self.n_act); e_s[s] = 1.0
            rho = self._apply(1, (chg + 1, mult_w), (chg, mult), vecs, e_s, lambda ch: True)[:, idx].T   # (bra, state)
            if self.check:
                bras = list(_unit_rows(self.dim(chg + 1, mult_w), idx))
                dens = self.fragment.density_sector(0, 1, 0, (chg + 1, mult_w), (chg, mult), bras, list(vecs))
                ref = np.asarray(next(iter(dens.values())))[:, :, s]
                print(f"XR_SPLIT_CHECK a_{s} {(chg + 1, mult_w)} <- {(chg, mult)}: max |diff| "
                      f"{np.abs(rho - ref).max():.2e} (max |ref| {np.abs(ref).max():.2e})", flush=True)
            twoSw = mult_w - 1
            if mult_w == mult - 1:
                coef = -clebsch_gordan(twoSw, twoSw, 1, 1, twoS, twoS)
            else:
                coef = clebsch_gordan(twoSw, twoSw, 1, -1, twoS, twoS)
            chi = np.zeros((len(vecs), self.dim(chg + 1, mult_w)))
            chi[:, idx] = rho.T / coef
            out[1, mult_w] = ((chg + 1, mult_w), chi)
        if self.exists(chg + 2, mult):
            idx = np.flatnonzero(self.empty_mask(chg + 2, mult, empty))
            if len(idx):
                E_ss = np.zeros((self.n_act, self.n_act)); E_ss[s, s] = 1.0
                aa = self._apply(2, (chg + 2, mult), (chg, mult), vecs, E_ss, lambda ch: ch[2] == 0)[:, idx]  # (state, bra)
                if self.check:
                    bras = list(_unit_rows(self.dim(chg + 2, mult), idx))
                    dens = self.fragment.density_sector(0, 2, 0, (chg + 2, mult), (chg, mult), bras, list(vecs))
                    ref = [np.asarray(r) for ch, r in dens.items() if ch[2] == 0][0][:, :, s, s].T
                    print(f"XR_SPLIT_CHECK aa_{s}{s} {(chg + 2, mult)} <- {(chg, mult)}: max |diff| "
                          f"{np.abs(aa - ref).max():.2e} (max |ref| {np.abs(ref).max():.2e})", flush=True)
                chi = np.zeros((len(vecs), self.dim(chg + 2, mult)))
                chi[:, idx] = -aa / np.sqrt(2.0)
                out[2, mult] = ((chg + 2, mult), chi)
        return out
    def __call__(self, chg, mult, vecs):
        """all strong orbitals: {path: (sector, vectors (n_states, dim))}, path = ((orbital, occ, mult_w), ...) in the
        order of splitting (the last strong orbital first)"""
        parts = {(): ((chg, mult), np.asarray(vecs, dtype=float).reshape(-1, self.dim(chg, mult)))}
        done = []
        for s in self.strong:
            new = {}
            for path, ((c, m), v) in parts.items():
                for (occ, mult_w), (sector, chi) in self.split_one(c, m, v, s, done).items():
                    new[path + ((s, occ, mult_w),)] = (sector, chi)
            parts = new
            done.append(s)
        return parts


WEAK_BASIS_RTOL = 1e-12             # singular values (relative to the largest of the sector) kept in the weak basis


class WeakBasis(object):
    """
    orthonormal basis of the weak parts of one fragment, per weak sector: the weak parts (zero on the strong-occupied
    CSFs, neither normalized nor orthogonal, possibly linearly dependent) of all split states that fall into a sector
    are spanned by orthonormal vectors W (SVD of the stacked parts); every part is W^T X.  The densities of the weak
    parts are therefore X_bra^T rho_W X_ket with the densities rho_W between the basis vectors, which the standard
    density machinery builds (orthonormal states, identity overlaps as assumed by the frozen-core embedding and the
    spectator overlaps).
        split:   {(chg, mult): {path: ((chg_w, mult_w), parts (n_states, dim))}} (StrongSplit of all sectors)
        basis:   {chg_w: {mult_w: W (n_basis, dim)}}
        coef:    {((chg, mult), path): ((chg_w, mult_w), X (n_basis, n_states))}
    """
    def __init__(self, split, rtol=WEAK_BASIS_RTOL):
        stacks = {}
        for parent, parts in split.items():
            for path, (sector, chi) in parts.items():
                stacks.setdefault(sector, []).append(chi)
        self.basis, self.spectra = {}, {}
        for (chg, mult), chis in stacks.items():
            A = np.vstack(chis)
            _, sv, Vt = np.linalg.svd(A, full_matrices=False)
            # (the CSFs on which all parts vanish, e.g. those with a strong orbital occupied: exactly zero in W, as
            #  in exact arithmetic; the SVD leaves ~1e-17 there, which hides the exact zeros from hummr's orbital
            #  masks and zero-block skips, 7_triplet b-cut K1: no mask on fragment A)
            Vt[:, ~np.any(A != 0, axis=0)] = 0.0
            self.spectra[chg, mult] = sv
            keep = sv > rtol * sv[0] if len(sv) and sv[0] > 0 else np.zeros(len(sv), dtype=bool)
            if keep.any():
                self.basis.setdefault(chg, {})[mult] = Vt[keep]
        self.coef = {}
        for parent, parts in split.items():
            for path, (sector, chi) in parts.items():
                if sector[1] in self.basis.get(sector[0], {}):
                    W = self.basis[sector[0]][sector[1]]
                    self.coef[parent, path] = (sector, W @ chi.T)
                    dev = np.abs(W.T @ self.coef[parent, path][1] - chi.T).max()
                    if dev > max(1e-10, 10 * rtol) * max(1.0, np.abs(chi).max()):
                        raise RuntimeError(f"weak part {parent} {path} not spanned by the weak basis ({dev:.1e})")
    def states(self):
        """{chg: {mult: [basis vectors]}} (the input of build_frag_densities)"""
        return {chg: {mult: list(W) for mult, W in by_mult.items()} for chg, by_mult in self.basis.items()}
    def sizes(self):
        return {chg: {mult: len(W) for mult, W in by_mult.items()} for chg, by_mult in self.basis.items()}


def part_density(rho_W, X_bra, X_ket):
    """density between weak parts from the one between basis vectors (bra, ket, orbitals...): X_bra^T rho_W X_ket"""
    rho_W = np.asarray(rho_W)
    return np.tensordot(X_bra.T, np.tensordot(rho_W, X_ket, axes=([1], [0])), axes=([1], [0])).transpose(
        [0, rho_W.ndim - 1] + list(range(1, rho_W.ndim - 1)))
