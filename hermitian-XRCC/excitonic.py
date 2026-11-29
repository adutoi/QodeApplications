#    (C) Copyright 2018 Anthony D. Dutoi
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
import time
import numpy
import opt_einsum as oe
import scipy
import itertools
import qode
from   qode.util import sort_eigen
from   qode.many_body import CCSD
from   qode.many_body.hierarchical_fluctuations.excitonic import SD_operator, H_012_operator, inv_diagE, BakerCampbellHausdorff, space_traits
from   hamiltonian import braket_loops

import scipy.sparse as sp




def ccsd(H, out, resources, diis_start=0):
	monomer_Hamiltonians, dimer_Couplings = H
	states_per_frag = [h.shape[0] for h in monomer_Hamiltonians]

	out.log("Digesting H ...")
	E0, H = H_012_operator(states_per_frag, monomer_Hamiltonians, dimer_Couplings)

	out.log("Setting up fragment-energy preconditioner ...")
	invH0 = inv_diagE([numpy.diag(F) for F in monomer_Hamiltonians], states_per_frag)

	out.log("Initializing T ...")
	T = SD_operator(states_per_frag)		# Initialized to zero

	BCH = BakerCampbellHausdorff(states_per_frag, resources)
	out.log("Baker-Campbell-Hausdorff module initialized.")

	out.log("Performing coupled-cluster iterations ...")
	t_ccsd_start = time.time()
	dE, T = CCSD(H, T, invH0, BCH, space_traits, out.log.sublog(), thresh=1e-10, diis_start=diis_start)
	E = E0 + dE
	t_ccsd_end = time.time()

	out.log("CCSD Time {}".format(t_ccsd_end - t_ccsd_start))
	out.log("CCSD Energy =", E, 'Hartree')
	return E, T



def fci_old(H, out, target_state=0):
	#monomer_Hamiltonians, _, _ = H
	monomer_Hamiltonians, _ = H
	N_frag = len(monomer_Hamiltonians)
	states_per_frag = monomer_Hamiltonians[0].shape[0]
	for h in monomer_Hamiltonians:
		if h.shape[0]!=states_per_frag:  raise AssertionError	# Only for homogeneous systems right now

	out.log("Building ...")
	Hmat = numpy.zeros((states_per_frag**N_frag, states_per_frag**N_frag))
	braket_loops(Hmat, N_frag, states_per_frag, H)

	out.log("Diagonalizing ...")
	dim = Hmat.shape[0]
	if True:	# Because Lanczos does not yet handle non-hermitian matrices
		#for i, row in enumerate(Hmat):
		#	for j, elem in enumerate(row):
		#		if abs(elem) > 1e-2:
		#			print((i,j), elem)
		print(Hmat[:7, :7])
		vals, vecs = sort_eigen(numpy.linalg.eig(Hmat))
		E = vals[target_state]
	else:
		traits = qode.math.numpy_space.real_traits(dim)
		S = qode.math.linear_inner_product_space(traits)
		H = S.lin_op(Hmat)
		v = S.member(qode.util.basis_vector(0,dim))
		(Eval,Evec), = qode.math.lanczos.lowest_eigen(H, [v], thresh=1e-8)
		print("... Done.  \n\nE_gs = {}\n".format(Eval))
		E = Eval

	out.log("FCI Energy  =", E)
	return E, vecs[target_state]


def _build_fci_matrix_old(monomer_Hamiltonians, dimer_Couplings):
    """
    Build the Hamiltonian in the tensor-product basis.

    monomer_Hamiltonians[m]:
        square matrix for fragment m

    dimer_Couplings[m][n]:
        square matrix in the product basis of fragments m and n

    The local fragment dimensions need not be equal.
    """

    N_frag = len(monomer_Hamiltonians)

    dims = [
        H.shape[0]
        for H in monomer_Hamiltonians
    ]

    for m, H in enumerate(monomer_Hamiltonians):
        if H.shape != (dims[m], dims[m]):
            raise ValueError(
                f"Monomer Hamiltonian {m} is not square: {H.shape}"
            )

    dim_total = numpy.prod(dims)

    Hmat = numpy.zeros(
        (dim_total, dim_total),
        dtype=numpy.result_type(
            *monomer_Hamiltonians,
            *[
                dimer_Couplings[m][n]
                for m in range(N_frag)
                for n in range(m + 1, N_frag)
                if dimer_Couplings[m][n] is not None
            ],
        ),
    )

    def flat_index(indices):
        index = 0
        for m, i in enumerate(indices):
            index = index * dims[m] + i
        return index

    for bra in itertools.product(*[range(dim) for dim in dims]):
        I = flat_index(bra)

        for ket in itertools.product(*[range(dim) for dim in dims]):
            J = flat_index(ket)

            value = 0.0

            # -------------------------------------------------------------
            # Monomer terms:
            #
            # H_m acts on fragment m and identity on every other
            # fragment. Therefore all other bra/ket indices must agree.
            # -------------------------------------------------------------
            for m in range(N_frag):

                if all(
                    bra[n] == ket[n]
                    for n in range(N_frag)
                    if n != m
                ):
                    value += monomer_Hamiltonians[m][
                        bra[m], ket[m]
                    ]

            # -------------------------------------------------------------
            # Dimer terms:
            #
            # H_mn acts on fragments m and n and identity on all
            # remaining fragments.
            # -------------------------------------------------------------
            for m in range(N_frag):
                for n in range(m + 1, N_frag):

                    coupling = dimer_Couplings[m][n]

                    if coupling is None:
                        continue

                    if not all(
                        bra[k] == ket[k]
                        for k in range(N_frag)
                        if k != m and k != n
                    ):
                        continue

                    i = bra[m] * dims[n] + bra[n]
                    j = ket[m] * dims[n] + ket[n]

                    value += coupling[i, j]

            Hmat[I, J] = value

    return Hmat


def _embed_two_body(coupling, m, n, dims):
    """Embed a coupling in the (m,n) product basis into the full space (identity elsewhere)."""
    N = len(dims)
    rest = [k for k in range(N) if k not in (m, n)]
    order = [m, n] + rest
    d_order = [dims[k] for k in order]
    d_rest = int(numpy.prod([dims[k] for k in rest])) if rest else 1

    K = sp.kron(sp.csr_matrix(coupling), sp.identity(d_rest, format="csr"), format="csr")
    if not rest:                       # 2 fragments: already in the right order
        return K

    # permute tensor axes from (m,n,rest...) back to (0,1,...,N-1)
    inv = numpy.argsort(order)
    D = int(numpy.prod(dims))
    K = K.toarray().reshape(d_order + d_order)          # dense only if N>2
    K = K.transpose(list(inv) + [N + i for i in inv]).reshape(D, D)
    return sp.csr_matrix(K)


def _build_fci_matrix(monomer_Hamiltonians, dimer_Couplings, sparse=False):
    N = len(monomer_Hamiltonians)
    dims = [H.shape[0] for H in monomer_Hamiltonians]
    for m, H in enumerate(monomer_Hamiltonians):
        if H.shape != (dims[m], dims[m]):
            raise ValueError(f"Monomer Hamiltonian {m} is not square: {H.shape}")
    D = int(numpy.prod(dims))

    # monomer terms: I x ... x H_m x ... x I
    Hmat = sp.csr_matrix((D, D), dtype=numpy.result_type(
        *monomer_Hamiltonians,
        *[dimer_Couplings[m][n] for m in range(N) for n in range(m+1, N)
          if dimer_Couplings[m][n] is not None]))
    for m in range(N):
        left  = sp.identity(int(numpy.prod(dims[:m])),   format="csr")
        right = sp.identity(int(numpy.prod(dims[m+1:])), format="csr")
        Hmat = Hmat + sp.kron(sp.kron(left, sp.csr_matrix(monomer_Hamiltonians[m])), right, format="csr")

    # dimer terms
    for m in range(N):
        for n in range(m+1, N):
            c = dimer_Couplings[m][n]
            if c is not None:
                Hmat = Hmat + _embed_two_body(c, m, n, dims)

    return Hmat if sparse else Hmat.toarray()


class IndexedBlock:
    """
    A coupling term given only on a subset of the tensor-product basis: matrix[i, j] is the element between the product
    states index[i] and index[j] (product ordering of all fragments, fragment-0 index major), the term vanishes outside.
    E.g. the XR dimer term in the product states of the target charge and spin (get_xr_result_spin_adapt.get_xr_H_target),
    for which neither the matrix of all sector pairs nor a reordered copy is ever formed.  owned: excitonic.fci may use
    (and overwrite) matrix as the storage of the Hamiltonian block, if its index is the selection, i.e. no second copy.
    """
    def __init__(self, matrix, index, owned=False):
        self.matrix, self.index, self.owned = matrix, numpy.asarray(index), owned
        if matrix.shape != (len(self.index), len(self.index)):
            raise ValueError(f"IndexedBlock: matrix {matrix.shape} does not match {len(self.index)} indices")
    @property
    def dtype(self):
        return self.matrix.dtype
    @property
    def nbytes(self):
        return self.matrix.nbytes


def _masked_block(monomer_Hamiltonians, dimer_Couplings, sel, dims, row_chunk=2048):
    """
    the block H[sel][:, sel] of sum_f H1_f + sum_{m<n} H2_mn (any number of fragments, product ordering fragment-0 index
    major), built directly in the selected product states (dense), without the tensor-product matrix of the full space
    (whose CSR copy of a dense coupling and the Kronecker monomer terms needed several copies of the full D x D matrix:
    N2 6-orbital fragments with ~400 states, D ~ 60 000, > 100 GB).  The couplings may be dense pair matrices (dims[m] *
    dims[n] square, pair index a_m * dims[n] + a_n), sparse ones, or IndexedBlock (only their indices are filled; an
    owned IndexedBlock on exactly the selection becomes the storage of the block, without a copy).  Empty couplings (None)
    are skipped.
    """
    N = len(dims)
    loc = numpy.unravel_index(sel, dims)              # (the local state of every fragment for every selected state)
    mats = [numpy.asarray(h.toarray() if sp.issparse(h) else h) for h in monomer_Hamiltonians]
    couplings = [(m, n, dimer_Couplings[m][n]) for m in range(N) for n in range(m + 1, N) if dimer_Couplings[m][n] is not None]
    dtype = numpy.result_type(*mats, *[c.dtype for _, _, c in couplings])
    n_sel = len(sel)
    block = None
    for k, (m, n, c) in enumerate(couplings):
        if isinstance(c, IndexedBlock) and c.owned and len(c.index) == n_sel and numpy.array_equal(c.index, sel) \
                and c.matrix.dtype == dtype:
            block = c.matrix                          # (in place: no copy of the largest matrix)
            couplings.pop(k)
            break
    if block is None:
        block = numpy.zeros((n_sel, n_sel), dtype=dtype)
    pos = None
    for m, n, c in couplings:
        if isinstance(c, IndexedBlock):
            if pos is None:
                pos = {int(I): i for i, I in enumerate(sel)}
            p = numpy.array([pos.get(int(I), -1) for I in c.index])
            if (p < 0).any():
                raise ValueError("IndexedBlock: indices outside the selected product states")
            block[numpy.ix_(p, p)] += c.matrix
            continue
        pair = loc[m] * dims[n] + loc[n]
        rest = [g for g in range(N) if g not in (m, n)]
        for r0 in range(0, n_sel, row_chunk):
            r = slice(r0, min(n_sel, r0 + row_chunk))
            part = c[pair[r]][:, pair].toarray() if sp.issparse(c) else numpy.asarray(c)[numpy.ix_(pair[r], pair)]
            for g in rest:
                part = part * (loc[g][r, None] == loc[g][None, :])
            block[r] += part
    for f in range(N):
        rest = [g for g in range(N) if g != f]
        for r0 in range(0, n_sel, row_chunk):
            r = slice(r0, min(n_sel, r0 + row_chunk))
            part = mats[f][numpy.ix_(loc[f][r], loc[f])]
            for g in rest:
                part = part * (loc[g][r, None] == loc[g][None, :])
            block[r] += part
    return block


def _masked_two_fragment_block(monomer_Hamiltonians, coupling, sel, dims, row_chunk=2048, coupling_masked=False):
    """(two fragments, see _masked_block; coupling_masked: coupling is the block of the selected states)"""
    if coupling is not None and coupling_masked and not isinstance(coupling, IndexedBlock):
        coupling = IndexedBlock(coupling, sel)
    return _masked_block(monomer_Hamiltonians, [[None, coupling], [None, None]], numpy.asarray(sel), dims, row_chunk)


def root_weights(ref, vecs):
    """the weights |ref^H x|^2 / (|ref|^2 |x|^2) of the reference vector ref in the columns x of vecs"""
    ref = numpy.asarray(ref).ravel()
    return numpy.abs(numpy.conj(ref) @ vecs) ** 2 / (numpy.vdot(ref, ref).real * oe.contract("ij,ij->j", numpy.conj(vecs), vecs).real)


def fci(H, out, timings, target_state=0, get_left_and_right=False, dense_cutoff=1000, basis_mask=None, ref_vecs=None,
        follow_candidates=40, mix_thresh=0.05, mix_window=0.02, coupling_masked=False):
    """
    basis_mask: optional boolean array (or index list) over the tensor-product basis selecting the
                states to diagonalize in (e.g. only a given total charge and the fragment spin pairs,
                which can couple to the target multiplicity). The returned eigenvectors are given in
                the full tensor-product basis, with zeros for the states outside of the mask.
    ref_vecs:   optional root following: the reference vectors (full tensor-product basis, one per target root, e.g. the
                XR[0] eigenvectors in the same state space); the returned roots are the real eigenvectors with the
                largest weights of the reference vectors (root_weights, each root assigned once, the targets in their
                order) instead of the lowest ones, among the lowest follow_candidates (all for a dense diagonalization)
                real eigenvalues; the choice and the lowest roots are logged, the lowest roots are stored in
                fci.last_lowest (energies) and the weights in fci.last_weights; fci.last_mixing: per target the other
                real roots within mix_window (Eh) with a weight above mix_thresh, as (energy difference, weight)
    With a mask (or IndexedBlock couplings, whose indices are then the selection if no mask is given) only the selected
    block is built (_masked_block, any number of fragments); coupling_masked (deprecated): the dimer coupling H[0][1] is
    the block of the masked states, as an IndexedBlock on the selection.
    """

    monomer_Hamiltonians, dimer_Couplings = H

    out.log("Building ...")

    timings.start()

    dims = [h.shape[0] for h in monomer_Hamiltonians]
    D_full = int(numpy.prod(dims))
    indexed = [c for row in dimer_Couplings for c in row if isinstance(c, IndexedBlock)]
    if basis_mask is None and indexed:
        basis_mask = indexed[0].index
    if basis_mask is None:
        sel = numpy.arange(D_full)
    else:
        sel = numpy.flatnonzero(basis_mask) if numpy.asarray(basis_mask).dtype == bool else numpy.asarray(basis_mask)
    if coupling_masked:
        if len(monomer_Hamiltonians) != 2 or basis_mask is None:
            raise ValueError("coupling_masked requires two fragments and a basis_mask")
        dimer_Couplings = [[None, IndexedBlock(dimer_Couplings[0][1], sel)], [None, None]]
    if basis_mask is not None:
        Hblock = _masked_block(monomer_Hamiltonians, dimer_Couplings, sel, dims)
    else:
        Hmat = _build_fci_matrix(
            monomer_Hamiltonians,
            dimer_Couplings,
            sparse=True,
        )
        Hblock = Hmat[sel][:, sel]
        Hmat = None

    timings.record("Build global H from H1 and H2")

    out.log("Diagonalizing ...")

    timings.start()

    D = Hblock.shape[0]

    # Ensure target_state is a numpy array if it's a list/tuple for safe 2D slicing
    is_sequence = isinstance(target_state, (list, tuple, numpy.ndarray))
    if is_sequence:
        target_state_idx = numpy.asarray(target_state)
    else:
        target_state_idx = target_state

    vecs_l = None
    if D <= dense_cutoff or get_left_and_right or is_sequence or ref_vecs is not None and D <= 8 * dense_cutoff:
        A = Hblock.toarray() if sp.issparse(Hblock) else Hblock
        Hblock = None
        if get_left_and_right:
            vals, vecs_l, vecs = scipy.linalg.eig(A, left=True, right=True, check_finite=False)
        else:
            vals, vecs = scipy.linalg.eig(A, check_finite=False, overwrite_a=True)
        A = None
        idx = numpy.argsort(vals.real)
        vals, vecs = vals[idx], vecs[:, idx]
        if vecs_l is not None:
            vecs_l = vecs_l[:, idx]
    else:
        k = int(numpy.max(target_state_idx)) + 1
        if ref_vecs is not None:
            k = max(k, min(follow_candidates, D - 2))
        vals, vecs = sp.linalg.eigs(Hblock, k=k, which="SR", ncv=min(max(2*k+1, 40), D-1))
        idx = numpy.argsort(vals.real)
        vals, vecs = vals[idx], vecs[:, idx]

    timings.record("Diagonalization")

    fci.last_lowest = vals[target_state_idx]
    fci.last_weights = None
    fci.last_mixing = None
    if ref_vecs is not None:
        targets = numpy.atleast_1d(target_state_idx)
        refs = [r[sel] for r in (numpy.asarray(ref_vecs).reshape(D_full, -1).T)]
        scale = max(1.0, numpy.abs(vals.real).max())
        real = numpy.flatnonzero(numpy.abs(vals.imag) < 1e-8 * scale)
        free = numpy.ones(len(real), bool)
        chosen, weights, mixing = [], [], []
        for t, ref in zip(targets, refs):
            wt = root_weights(ref, vecs[:, real])
            wt_all = wt.copy()
            wt[~free] = -1
            j = int(numpy.argmax(wt))
            free[j] = False
            chosen.append(real[j])
            weights.append(wt[j])
            # (the other real roots near the followed one, which carry a weight of the reference: intruder states)
            dE = vals[real].real - vals[real[j]].real
            mixing.append([(float(dE[k]), float(wt_all[k])) for k in numpy.flatnonzero((wt_all > mix_thresh) & (numpy.abs(dE) < mix_window))
                           if k != j])
        fci.last_mixing = mixing
        chosen = numpy.array(chosen)
        fci.last_weights = numpy.array(weights)
        if min(weights) < 0.5:
            out.log(f"WARNING: root following: the largest weight of a reference vector in the {len(real)} real roots is only "
                    f"{min(weights):.3f}" + ("" if len(vals) == D else f" (only the lowest {len(vals)} roots were computed)"))
        lowest = [real[t] if t < len(real) else t for t in targets]
        if list(chosen) != list(lowest):
            out.log(f"root following: the roots {list(chosen)} (weights of the reference vectors {numpy.round(weights, 3)}, "
                    f"energies {vals[chosen].real}) instead of the lowest real ones {vals[lowest].real}")
        else:
            out.log(f"root following: the lowest roots (weights of the reference vectors {numpy.round(weights, 3)})")
        fci.last_lowest = vals[lowest] if is_sequence else vals[lowest[0]]
        target_state_idx = chosen if is_sequence else chosen[0]

    E = vals[target_state_idx]

    out.log("FCI Energy  =", E)

    def embed(v):
        full = numpy.zeros((D_full,) + v.shape[1:], dtype=v.dtype)
        full[sel] = v
        return full

    if get_left_and_right:
        return E, embed(vecs_l[:, target_state_idx]), embed(vecs[:, target_state_idx])
    else:
        return E, embed(vecs[:, target_state_idx])
