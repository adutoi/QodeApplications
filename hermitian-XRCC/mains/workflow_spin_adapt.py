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

# Spin-adapted counterpart of workflow.py, based on xr0-ccsd-from-hummr-hdf5.py.
#
# Usage:
#     python [-u] workflow_spin_adapt.py

import os
# numpy's mkl_rt defaults to Intel's OpenMP layer, hummr links mkl_gnu_thread + libgomp: one runtime for both (before
# numpy / MKL are loaded; an explicit export, e.g. in a job script, takes precedence; todo_bridge_performance.md R3)
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

from get_ints import get_ints, projected_overlap
from get_xr_result_spin_adapt import memory_report, get_xr_states, get_leakage_metric_states, build_frag_densities, check_overlap, overlap_matrices, overlap_truncation, local_sectors, dimer_labels
from state_solver_csf import optimize_states, count_states, unit_vector_pool, save_states, load_states
import qode.math.tensornet as tensornet
from qode.util import timer
from dens_provider import DensBackend
from hummr_dens.space_selection import selected_csf_indices, project_states, select_spaces, n_csfs, read_spaces

import os
import time
import numpy as np
import tensorly as tl

from hummr_dens import fast_np
fast_np.use_with_tensorly()    # (tl.plugins.use_opt_einsum with the threaded copies of fast_np, todo_bridge_performance.md R3)
tensornet.backend_contract_path(False)

np.set_printoptions(legacy="1.21")  # this gets rid of the print update in numpy 2

class empty(object):  pass

HCI_EPSILON_HUMMR = 1e-5    # hummr's default EpsilonHCI (src/info_objects/ci_info.h), run_xr(hci_epsilon=True)



def run_xr(displacement, max_iter, xr_order_final=0, xr_order_solver=0, dens_filter_thresh_solver=1e-7, target_state=0,
           target_multiplicity=1, target_charge=0, n_init_states=3, max_states_per_sector=15, n_pool_roots=30, conv_thresh=1e-6, space_conv_thresh=1e-6, davidson_max_size=40, eval_reduced=False,
           hummr_input="/home/marco/hummr_tests/scratch/be_631g_fci.inp", basis="6-31G", pool="roots", n_csf_passes=1,
           use_gradients=False, grad_level="herm", grad_conv_thresh=1e-5, selected_cfgs=None, selected_engine="hci",
           hci_epsilon=None, selection_roots=3, field_strength=1e-3, selection_dir=None, streamed=False,
           memory_budget="auto", pool_order="given", use_davidson=False, dm_perturbation=1e-3, davidson_tol=1e-5,
           davidson_preconditioner=True, dm_vectors="right", overlap_check_order=4, selected_spaces_dir=None,
           states_in=None, states_out=None, overlap_min_eigval=0.15, overlap_max_weight=1e-5, overlap_reoptimize=True,
           overlap_max_cycles=4, leakage_metric_order=None, leakage_pair_thresh=None, metric_pair_thresh=None,
           leakage_v_thresh={2: 1e-5}, leakage_pair_slots=2.5, pair_rotation=False, bridge_strong="auto", bridge_out=None,
           bridge_mode="factorized", bridge_pair_thresh=None, bridge_closure_thresh=1e-8,
           bridge_weak_rtol=1e-4, bridge_sigma_thresh=0.9, bridge_v_thresh=1e-4, bridge_s_thresh=None, bridge_root_following=True, transform_chunks=False, state_chunks=False, target_weights=None, eval_states=None,
           fold_core=True, integrals="ri", aux_basis="hummr"):
    """
    fold_core:             the frozen core orbitals of both fragments are orthonormalized jointly and folded into the
                           one-electron operator (get_ints fold_core, fold_frozen_core): the core potential of fragment m
                           becomes part of its nuclear attraction U[m], the core energies part of the nuclear repulsion,
                           and all integrals, densities (hummr fragment fold_core: active-space densities, no frozen-core
                           embedding) and XR contractions run over the active orbitals only.  Exact for the frozen core
                           (no core-core overlap terms in the S expansion), and the densities no longer grow with the
                           core (n_core + n_act orbitals per fragment and the core terms of the streamed types otherwise).
                           False: the core is embedded into the densities and treated by the XR expansion (the results
                           of results_xr_order_states.tex before the folding)
    integrals:             "exact": the two-electron integrals from the AO four-index tensor of lible (transformed to the
                           fragment orbitals, the complete AO tensor is held); "ri": RI (density fitting) with aux_basis,
                           built by lible in batches directly in the (core-projected) fragment orbitals (get_ints
                           integrals="ri", Qode pybind_lible_ints.RI_factors); with fold_core only the core and active
                           orbitals are transformed, which makes large molecules (e.g. acene dimers) possible
    aux_basis:             the auxiliary basis of integrals="ri" (lible name or hummr name, e.g. def2-JK), or "hummr": the
                           AuxBasis of the hummr input (which then has to use Ints RI)
    Basis check: the basis of the integrals (basis, Qode/lible) and of hummr (the Basis of hummr_input, from which the
    orbitals and states of every fragment come) have to agree, also the auxiliary basis if both use RI.  Every fragment
    is checked against the input it is initialized from (fragments could in principle have different bases and
    methods; here both are the same molecule, B possibly with its own rotated input), see
    hummr_dens.pybind_interface.check_basis_consistency: a different main or auxiliary basis is an error, a different
    two-electron treatment (exact in XR, RI in hummr, or vice versa) is reported.  hummr itself is initialized from its
    input file only, so the check reads the General block of these files (user-defined basis files are not checked).
    target_state:          root (0: the lowest one of the target block, target_charge and target_multiplicity) or list
                           of roots, e.g. [0, 1], for which the fragment states are optimized (state averaging: the
                           solver compresses with the reduced density matrix averaged over the target roots with
                           target_weights, state_solver_csf.optimize_states) and which the final evaluations return:
                           with a list, every energy (solver histories, final_en and the bridge energies) is an array
                           over the target roots.  The roots are counted from the lowest one in every evaluation, also
                           for the XR orders n >= 1 (a spurious root below the physical ones shifts the count)
    target_weights:        weights of the target roots in the state averaging (default: equal)
    eval_states:           the roots of the final evaluations (and of the bridge), if they differ from the target roots of
                           the optimization (default: target_state), e.g. [0, 1, 2] for states optimized for [0]
    xr_order_final:        XR order (or list of orders) of the final evaluation in the optimized state space
    leakage_metric_order:  if given (2, 3 or 4), the final evaluation also includes the leakage-metric ansatz
                           H0 + (S2^[n])^-1 L^[2] with n = leakage_metric_order and L^[2] = S2H2^[2] - S2^[2] H0
                           (get_xr_result_spin_adapt.get_leakage_metric_H), as final_en["metric"] (final_en is then
                           a dict, also for an integer xr_order_final); its state space is truncated with the overlap
                           criterion of S2^[n] (see overlap_min_eigval); requires the densities of xr_level 2.
                           With the bridge (bridge_strong > 0, factorized mode): the same ansatz with the bridge matrices,
                           S^-1_[n] [H_[m] + (S_[n] - S_[m]) H0], H0 = S^(0)^-1 H^(0) (the strong pairs exact, weak order
                           0), m = max(xr_order_final) the order of the leakage (n >= m), S^(3), S^(4) the weak orders 3
                           and 4 of T_B (x) S_w (with metric_pair_thresh, by default with bridge_pair_thresh compressed
                           as the order 2); as final_en["metric"]
    The approximations leakage_pair_thresh, metric_pair_thresh and leakage_v_thresh apply to the entire computation:
    to the XR orders n >= 1 of the final evaluation (their orders k <= n; XR[n] is then evaluated in the equivalent
    leakage form H0 + (S2^[n])^-1 L^[n], get_xr_result_spin_adapt.get_xr_states), to the leakage-metric ansatz, and
    metric_pair_thresh also to the overlap truncation and the overlap check.  Only leakage_metric_order selects the
    leakage-metric ansatz itself (a metric of a higher order than the leakage).
    leakage_pair_thresh:   {order: threshold}: the order-k increment of the leakage L^[k] - L^[k-1] (k = 1, 2) is
                           evaluated with the inter-fragment overlap restricted to the corresponding-orbital pairs with
                           a singular value above the threshold (consistently, i.e. also in the biorthogonalization,
                           get_ints pair_thresh); orders without a threshold (or None) are exact.  Be2 cc-pVDZ: order 2
                           with 0.02 (0.1) within 10 (50) uEh of the exact one, a compressed order 1 fails (1e2 to 1e3
                           uEh)
    metric_pair_thresh:    {order: threshold} as leakage_pair_thresh for the order-k terms of the overlap S2 (k = 1 ...
                           4; the metric of the leakage-metric ansatz and of the XR orders, the overlap truncation and
                           the overlap check).  Be2 cc-pVDZ: orders 3 and 4 with 0.1 change the energy by less than
                           8 uEh (+50 uEh for a nearly singular metric, lowest eigenvalue 0.02)
    leakage_v_thresh:      {2: threshold}: the order-2 diagrams of the order-2 increment of the leakage (XR[2] and the
                           leakage-metric ansatz) are evaluated with the inter-fragment blocks of V factorized by
                           fragment (singular values above the threshold, precontract_pairs.V_factorized_precontract);
                           XR[0], L^[1] and the lower-order terms of the increment use the complete V ({} or
                           {2: None}: complete V everywhere).  Be2 cc-pVDZ, 3.4 / 4.0 A: 1e-5 changes the energy by -0.2 / 0.0 uEh, 1e-4 by
                           -0.6 / +0.1 uEh (about 25 % faster than the complete V at 4.0 A), 1e-3 by +17 / +8 uEh
    leakage_pair_slots:    the free density slots that only meet overlap factors in the diagrams of the leakage (L^[1]
                           and the order-2 increment, i.e. XR[1]/XR[2] with leakage_pair_thresh and the leakage-metric
                           ansatz) in the basis of the K corresponding-orbital pairs of leakage_pair_thresh
                           (diagrams/pair_slots.py, exact): a number r uses it if r K <= n_orb, True always, False
                           never.  With few pairs it brings a speed up (Be2 cc-pVDZ, K = 5 of 14: 41.5 -> 36.4 s) and
                           lowers the peak memory; with many pairs it is slower but still lowers the peak memory
                           (cc-pVTZ at 3.0 A, K = 19 of 30, overlap_min_eigval 0.05: 370 -> 432 s, peak 21.1 -> 16.5 GB),
                           so the default 2.5 switches it off there, and True trades the runtime for the memory.
                           With bridge_strong > 0 it is always True (the bridge always uses the pair basis)
    pair_rotation:         the final evaluation in the corresponding orbitals of the core-projected valence overlap
                           (S_AB diagonal, strongest pairs as the last active orbitals; fragment A rotated by U, B by V
                           of S_AB = U s V^T), with the optimized states transformed exactly to the rotated orbitals
                           (pair_rotation.py; complete CSF spaces only).  XR is invariant under this rotation; it is the
                           basis of the exact-bridge ansatz.  "first": the corresponding orbitals of the SCF orbitals of
                           the hummr input are computed before anything else and written as the orbital guess of rotated
                           inputs (directory rotated_<input name>_<displacement>), so that the selection of the CI spaces,
                           hummr and the state optimization work in them (required for selected spaces; fragment B's
                           orbitals are the mirror images of A's up to signs, so A's selected spaces serve both, B's
                           initial roots come from hummr in B's orbitals)
    bridge_strong:         number K of strong pairs of the exact-bridge ansatz (0: none, normal XR), or "auto": the number of
                           corresponding-orbital pairs whose overlap sigma (singular value of the core-projected valence
                           overlap S_AB, computed from the orbitals of the hummr input before anything else) exceeds
                           bridge_sigma_thresh.  With K > 0 the final evaluation is the bridge only: its energies E(n)
                           for the orders n of xr_order_final (weak orders, n <= 2; the normal XR evaluation and the
                           overlap truncation are skipped, the overlap check is bridge_overlap_check with the bridge S).  Implemented for K <= 3 (more pairs above the threshold are
                           refused; bridge_mode "glued" only for K = 1).  The strong pairs are the K largest sigma; with a
                           degenerate pair at the boundary (e.g. K = 2 in Be2, one of the two pi pairs) the result depends
                           on the split within the degenerate pairs (the SVD's choice).  Implies pair_rotation (with
                           selected CI spaces "first", and the selected spaces extended by strong_split.split_closure):
                           hummr is initialized with the sectors needed to split the states by the occupation of the K
                           strong orbitals (strong_split.required_sectors, not part of the XR basis), and the rotated
                           final states are split (strong_split.py; their weights are printed)
    bridge_s_thresh:       None, or the bridge energies (factorized mode) also with the overlap S_n of every weak order n
                           screened: the lowest roots of X^T H_n X, X = U s^-1/2 over the eigenvectors of S_n with
                           eigenvalues s above bridge_s_thresh (canonical orthogonalization), printed and returned as the
                           extra final_en entries "bridge XR[n] S>thresh"; the unscreened S_n^-1 H_n energies stay the
                           final ones.  The lowest eigenvalues of every S_n are printed either way (S_1, and with large
                           weak bases S_2, can be indefinite).  Be2 cc-pVTZ 3.0 A (weak rtol 1e-4, HCI eps 1e-5, reference
                           -29.23842049): XR[0] -29.23821 unscreened (S_0 positive, lowest 0.006), -29.22918 with 0.05
                           (11 vectors dropped): the small-S directions are not noise; XR[2] (S_2 lowest -0.084)
                           -46.46 unscreened, -29.24040 / -29.23148 with 0.02 / 0.05
    bridge_sigma_thresh:   the threshold of bridge_strong="auto".  Be2 (XR[2] vs FCI in results_xr_order_states.tex):
                           XR[2] deviates by more than about 50 uEh below about 3.4 A, where the largest sigma is 0.80
                           (6-31G), 0.91 (cc-pVDZ) and 0.97 (cc-pVTZ); 0.9 takes the bridge from 3.5 A (cc-pVDZ), 4.2 A
                           (cc-pVTZ) and 2.8 A (6-31G) on.
                           Important: increase/tighten the threshold for a small basis!
    bridge_out:            optional file (.npz) for the order-resolved matrices of the bridge (S, H_weak, H_strong, H_mixed;
                           with bridge_mode "glued" or "both" also S_A, H_A) of the singlet product states of the final
                           states (bridge_assembly.py), with their labels (sector A, i_A, sector B, i_B).  The energies
                           E(n) are real eigenvalues of S_n^-1 H_n of the factorized matrices (bridge_root_following:
                           True, the default, the roots of the largest weight of the XR[0] target vectors, see
                           bridge_assembly.bridge_energies; False the lowest ones)
    bridge_mode:           "glued" (T_B on the bra, one rectangular XR build of all terms, bridge_assembly.GluedAssembly: S_A,
                           H_A), "factorized" (bridge tables x weak dimer terms, BridgeAssembly and bridge_mixed.
                           MixedEvaluator: S, H_weak, H_strong, H_mixed) or "both"
    bridge_closure_thresh: with selected CI spaces, the weak parts are evaluated in a hummr instance of their own whose
                           spaces add the strong-empty CFGs reached from the CFGs with a weight above this threshold in the
                           optimized states (strong_split.state_closure; the dropped weight shows in the norm sum rule)
    bridge_weak_rtol:      the weak parts of every weak sector are spanned by the singular vectors with a singular value
                           above bridge_weak_rtol times the largest (strong_split.WeakBasis; Be2 cc-pVDZ HCI: 1e-4 keeps
                           29 of 37 and 21 of 31 neutral vectors, the bridge 28 % faster, the energies within 3e-10 Eh of
                           1e-12).  Keep 1e-4 (or tighter): Be2 cc-pVDZ 3.0 A, K = 1, the bridge order 2 with HCI 1e-3 and
                           rtol 1e-3 is 86 uEh above FCI, with complete spaces and rtol 1e-4 6.5 uEh below it (the share of
                           the two thresholds not separated)
    bridge_pair_thresh:    factorized mode: the order-2 terms with the inter-fragment overlap restricted to the
                           corresponding-orbital pairs with a singular value above the threshold (as leakage_pair_thresh
                           for XR[2]: get_ints with pair_thresh, i.e. also in the biorthogonalization, and sigma of the
                           mixed terms; the weak overlap in the pair basis with leakage_pair_slots); orders 0 and 1 exact
    bridge_v_thresh:       factorized mode: the order-2 bior terms of the weak parts with the factorized V (as leakage_v_thresh
                           for XR[2], V_factorized_precontract); None: the complete V (Be2 cc-pVTZ: with the factorized V,
                           the lazy rank factor in the order-2 contractions of the weak dimer let them form a 10 GB
                           intermediate)
    transform_chunks:      streamed densities: the densities transformed into the pair basis (pre-contractions with slots in
                           the pair basis) are built by hummr for chunks of the bra states within the memory budget and
                           contracted right away (hummr_dens.streamed.TRANSFORM_CHUNKS), instead of all channels of a
                           sector pair at once (False; then the fallback over all orbitals if they do not fit: Be2 cc-pVTZ
                           bridge, 40 x 40 weak states, 1 GB per channel, out of memory at 25 GB)
    state_chunks:         the XR blocks of a large sector pair evaluated over chunks of the bra states (hermitian-XRCC/
                           state_window.py, two-sided if both fragments are large): False (default, off), True (blocks
                           with more than a quarter of the memory budget of intermediates) or the threshold in GB;
                           XR_STATE_CHUNK_GB overrides it.  Only for the extreme cases that do not fit otherwise: Be2
                           cc-pVTZ bridge (budget 20 GB), K = 1 3.5 A 57 -> 74 GB peak and 81 -> 104 min with one-sided
                           chunks; K = 2 3.0 A out of memory at 90 GB without and with one-sided chunks, two-sided at
                           38 GB but stopped after 10 h in the first weak build (windows of 1 x 2 states; a larger
                           threshold gives far fewer chunks, see state_window.py)
    n_init_states:        number of (lowest) hummr roots per (chg, mult) sector used as initial guess
    pool:                  "roots": the remaining ones of n_pool_roots hummr roots per sector serve as pool of additional
                                    states for the solver (instead of the state screening)
                           "csf":   all CSFs of every sector (unit vectors) serve as pool, which is passed through
                                    completely (only n_init_states hummr roots are computed, max_iter has to be large enough),
                                    n_csf_passes times
                           "none":  no pool (only sensible with use_gradients)
    use_gradients:         gradient based solver variant (fragments alternately enlarged by their state gradients,
                           see state_gradients_csf.py), with grad_level "herm" (right eigenvector, the fixed point of
                           the solver) or "full" (left and right eigenvectors, exact gradient of the eigenvalue)
    n_pool_roots:          number of hummr roots per sector computed in total for pool="roots"
    selected_cfgs:         optional selected CI space {chg: {mult: set of CFGs}} (hummr_dens.space_selection), used
                           according to selected_engine (the number of initial roots per sector is capped at the number
                           of CSFs of its selected space)
    hci_epsilon:           if given (and selected_cfgs is None), the CI spaces are selected first with this HCI threshold
                           as the union of independent selections (hummr_dens.space_selection.select_spaces) for the
                           actual dimer geometry: the bare fragment, the point charge of the charge-transfer partner
                           (charged sectors) and the six weak fields +-field_strength along x, y and z.  None (default):
                           the complete CI spaces; True: hummr's own default threshold HCI_EPSILON_HUMMR (EpsilonHCI 1e-5,
                           hummr src/info_objects/ci_info.h).  Use 1e-5 ... 1e-4 for production: 1e-3 costs of the order of
                           1e2 uEh in the bridge already in cc-pVDZ (see bridge_weak_rtol), more in cc-pVTZ; for small
                           fragments such as Be (at most 3 active electrons) the complete spaces are cheap and preferable
    selection_roots:       number of (lowest) roots per sector each selection run is done for
    field_strength:        strength F (a.u.) of the uniform fields of the selection runs
    selection_dir:         directory of the selection runs and the CFG files of the union (union_c<chg>_m<mult>.cfgs),
                           default: selection_<input name>_<hci_epsilon>_<displacement>
    selected_spaces_dir:   if given (and selected_cfgs is None), the selected CI spaces are read from the CFG files of a
                           previous selection in this directory (union_c<chg>_m<mult>.cfgs, see selection_dir) instead
                           of running the selections (hci_epsilon is then not used), e.g. to reuse them for the other
                           geometries of a scan
    states_in:             if given, file (written with states_out) with the fragment states to start from instead of the
                           n_init_states hummr roots, mapped onto the current CSF space via the CFGs (state_solver_csf.
                           load_states; sectors without states get the hummr roots), e.g. the optimized states of a
                           nearby geometry; with max_iter = 0 they are used for the final evaluation as they are
    states_out:            if given, file to which the final optimized fragment states are written (with their CSF
                           layout and the geometry, state_solver_csf.save_states)
    selected_engine:       "hci": every sector is solved in its selected space (HCI without further selection, hummr's
                                  HCIManager), the states, the pool and the densities live in the selected spaces only
                           "fci": the states and the pool are restricted to the selected CSFs (the FCI roots projected
                                  onto them and orthonormalized), while the densities are still built by the
                                  complete-space (FCI) engine (validation, requires the complete spaces)
    streamed:              the large density types (4 and more operators, e.g. ccaa) are not built, their
                           contractions with the integrals are evaluated on demand, see hummr_dens/streamed.py
    memory_budget:         bytes for the cached intermediates of every XR Hamiltonian build ("auto" or ("auto", node
                           memory[, fraction]): as large as the node memory allows, None: 8 GB), see
                           get_xr_result_spin_adapt.resolve_memory_budget
    max_states_per_sector: maximum number of states per sector during the solver iterations
    pool_order:            "given", "cipsi" or "residual": the remaining pool is reordered after every solve by the
                           first-order (Epstein-Nesbet, "cipsi", or residual only, "residual") importance from the
                           embedded XR[0] problem (state_solver_csf.optimize_states, embedded.py)
    use_davidson:          Davidson sweeps instead of the pool (state_solver_csf.optimize_states): every fragment is
                           optimized in its complete (selected) CSF space with the other fragment's states fixed
                           (XR[0], single target state; use pool="none"), with the density-matrix perturbation of
                           weight dm_perturbation (see state_solver_csf.optimize_states); per sector, the states with
                           a weight above dens_filter_thresh_solver in the fragment's (perturbed) reduced density
                           matrix are kept, at most max_states_per_sector
    davidson_max_size:     Davidson sweeps: the subspace size at which the Davidson restarts (memory: two vectors of the
                           embedded problem per subspace vector, the largest part of the sweeps for large fragments)
    space_conv_thresh:     Davidson sweeps: additionally the change of the state spaces (relative weight of the new states
                           outside the previous ones) has to be below it, see state_solver_csf.optimize_states
    davidson_tol:          residual norm at which the Davidson iterations of a sweep step are converged
    davidson_preconditioner: diagonal preconditioner for the Davidson iterations (diagonal of the embedded Hamiltonian)
    dm_vectors:            "right" or "left_right": eigenvectors of the embedded problem the reduced density matrix of
                           the Davidson sweeps is built from (see state_solver_csf.optimize_states)
    overlap_check_order:   maximum order n (1 ... 4, default 4) of the overlap check: for every final state space, the
                           lowest and largest eigenvalues of the product-state overlap S2^[n'] (S expansion up to order
                           n' = 1 ... n, the orders with metric_pair_thresh compressed) are printed, with warnings for
                           the final XR orders, if S2 is nearly singular, indefinite or not converged relative to order
                           n (get_xr_result_spin_adapt.check_overlap); the S2 terms are shared with the overlap
                           truncation and the metric (Be2 cc-pVDZ, 32 states per fragment: orders 0 - 4 in 1.2 s with
                           metric_pair_thresh {3: 0.1, 4: 0.1}, 4 s exact); None: no check
    overlap_min_eigval:    for every final order n >= 1, the optimized state space is truncated further, until the lowest
                           eigenvalue of the product-state overlap S2^[n] (target block) is at least this value: the
                           states are removed in the order of increasing weight in the reduced density matrix of the
                           solver (the XR[0] one of the final state space, if the solver did not provide them, e.g.
                           for states_in with max_iter = 0), as long as their weight is below overlap_max_weight and
                           every sector keeps one state (get_xr_result_spin_adapt.overlap_truncation); XR[0] is always
                           evaluated in the complete optimized state space.  A nearly singular or indefinite S2^[n]
                           makes XR[n] erratic (poles, spurious roots); in Be2 6-31G/cc-pVDZ, XR[1] is smooth for a
                           lowest eigenvalue above about 0.15.  None: no truncation
    overlap_max_weight:    states with a larger weight are never removed by the truncation (the largest
                           dens_filter_thresh_solver effectively used)
    overlap_reoptimize:    after a truncation, the states are reoptimized (Davidson sweeps, use_davidson only, starting
                           from the truncated states, at most max_iter sweeps) with dens_filter_thresh_solver raised to
                           the largest weight of the removed states, so that the smaller state space is optimal for its
                           size, and the overlap criterion is checked again, at most overlap_max_cycles times (with a
                           final plain truncation, if it is still not met); the filter threshold only grows, up to
                           overlap_max_weight
    """
    if pool not in ("roots", "csf", "none"):
        raise ValueError(f"unknown pool {pool!r}")
    import hummr_dens.streamed as streamed_module
    streamed_module.TRANSFORM_CHUNKS = transform_chunks
    import state_window
    state_window.configure(state_chunks)
    tensornet.initialize_timer()
    tensornet.tensorly_backend.initialize_timer()

    if eval_states is None:
        eval_states = target_state
    n_frag = 2
    def assemble(mos, core, active=None):
        """the displaced fragments with the MO coefficients mos[m] and the frozen core MOs core (empty for all-electron
        inputs; projected out of the valence in get_ints, the densities already include the doubly occupied core, see
        density_providers/hummr_dens embed_frozen_core)"""
        frags = []
        for m in range(n_frag):
            Be = empty()
            Be.atoms = [["Be", [0, 0, m * displacement]]]    # displaced along z
            Be.charge = 0
            Be.n_elec_ref = 4
            Be.basis = empty()
            Be.basis.n_spatial_orb = mos[m].shape[1]
            Be.basis.AOcode = basis
            Be.basis.core = core
            Be.basis.MOcoeffs = mos[m]
            if active is not None:
                Be.basis.active = list(active)    # (the orbitals kept by get_ints fold_core; default: all non-core)
            frags.append(Be)
        return frags
    # the core projection (get_ints.direct_CoreProj) alone does not retain the orthonormality of the valence orbitals
    # within a fragment, which get_ints restores by default (orthonormalize_valence=True, Loewdin within each fragment)
    project_core = True
    monomer_charges = [[0, +1, -1], [0, +1, -1]]
    sectors = {0: [1, 3], +1: [2], -1: [2, 4]}   # chg: [mult]

    #########
    # initial MOs and states
    #########

    dens_builder = DensBackend("hummr")
    roots = {chg: {mult: (n_pool_roots if pool == "roots" else n_init_states) for mult in mults} for chg, mults in sectors.items()}
    frag_name = "Be"
    # compute only unique fragments
    final_orders = [xr_order_final] if isinstance(xr_order_final, int) else list(xr_order_final)
    # the final evaluations: the XR orders and the leakage-metric ansatz ("metric"), with the order of the overlap S2
    # each one inverts (truncation criterion)
    evaluations = final_orders + (["metric"] if leakage_metric_order is not None else [])
    def overlap_order(ev):
        return leakage_metric_order if ev == "metric" else ev
    def ev_name(ev):
        return f"leakage metric (S2^[{leakage_metric_order}])" if ev == "metric" else f"XR[{ev}]"
    if leakage_metric_order is not None and not 2 <= leakage_metric_order <= 4:
        raise ValueError(f"leakage_metric_order has to be 2, 3 or 4, not {leakage_metric_order}")
    if selected_engine not in ("hci", "fci"):
        raise ValueError(f"unknown selected_engine {selected_engine!r}")
    selected_run = selected_cfgs is not None or selected_spaces_dir is not None or hci_epsilon is not None
    # the corresponding orbitals of the orbitals of the hummr input, before anything else (needed for bridge_strong="auto"
    # and pair_rotation="first")
    early = None
    if bridge_strong == "auto" or pair_rotation == "first" or (bridge_strong and selected_run):
        from pair_rotation import corresponding_rotations, valence_overlap, orbital_file, read_orbitals
        from hummr_dens.pybind_interface import frozen_core_from_input
        mo_scf = read_orbitals(orbital_file(hummr_input))
        n_core_in, n_act_in = frozen_core_from_input(hummr_input, mo_scf.shape[1])[:2]
        # (the active MOs passed as in the production integrals: get_ints Loewdin-orthonormalizes the projected active
        #  orbitals among themselves, so the default "all non-core active" would give corresponding orbitals of a
        #  different (jointly orthonormalized) active space and an S_AB that is not diagonal in them, inconsistent with
        #  the mixed bridge terms (which assume diag(sigma)), see workflow_general.py)
        ints_scf = projected_overlap(assemble([mo_scf, mo_scf], list(range(n_core_in)),
                                              range(n_core_in, n_core_in + n_act_in)), timer(), backend="lible")
        S_val = valence_overlap(ints_scf, (0, 1), n_core_in, n_act_in)
        ints_scf = None
        early = (mo_scf, n_core_in, S_val) + tuple(corresponding_rotations(S_val))
        if bridge_strong == "auto":
            bridge_strong = int((early[5] > bridge_sigma_thresh).sum())
            print(f"bridge_strong auto: {bridge_strong} pair(s) with sigma above {bridge_sigma_thresh} (largest sigma "
                  f"{np.array2string(early[5][::-1][:3], precision=4)})")
            if bridge_strong > 3:
                raise NotImplementedError(f"{bridge_strong} corresponding-orbital pairs have sigma above {bridge_sigma_thresh}; "
                                          "the bridge is implemented for up to three strong pairs (bridge_strong <= 3 or a "
                                          "larger bridge_sigma_thresh)")
    if bridge_strong > 0 and leakage_metric_order is not None and leakage_metric_order < max(final_orders):
        raise ValueError(f"with the bridge, leakage_metric_order ({leakage_metric_order}) has to be at least the leakage order "
                         f"max(xr_order_final) = {max(final_orders)}")
    if bridge_strong > 0 and not pair_rotation:
        pair_rotation = "first" if selected_run else True
    if bridge_strong > 0 and leakage_pair_slots is not True:
        # the bridge always evaluates the overlap-connected free density slots in the pair basis
        print(f"bridge_strong = {bridge_strong}: leakage_pair_slots {leakage_pair_slots!r} -> True")
        leakage_pair_slots = True
    if selected_run and pair_rotation and pair_rotation != "first":
        raise ValueError('pair_rotation with selected CI spaces requires pair_rotation="first"')
    frag_mos = None     # (with pair_rotation="first") the MO coefficients of every fragment in its corresponding orbitals
    if pair_rotation == "first":
        from pair_rotation import valence_overlap, rotated_mo_coeffs, rotated_input, mirror_deviation
        mo_scf, n_core_in, S_val, R_A, R_B, sigma = early
        frag_mos = [rotated_mo_coeffs(mo_scf, n_core_in, R) for R in (R_A, R_B)]
        rot_dir = f"rotated_{os.path.splitext(os.path.basename(hummr_input))[0]}_{displacement}"
        hummr_input_B = rotated_input(hummr_input, frag_mos[1], rot_dir, "B")
        hummr_input = rotated_input(hummr_input, frag_mos[0], rot_dir, "A")
        print(f"pair rotation (first): sigma = {np.array2string(sigma[::-1], precision=4)} (strongest first), "
              f"B's orbitals the mirror images of A's up to signs within {mirror_deviation(S_val, R_A, R_B):.1e}; "
              f"rotated input {hummr_input}")
    if selected_cfgs is None and selected_spaces_dir is not None:
        selected_cfgs = read_spaces(selected_spaces_dir, sectors)
        print(f"selected CFGs per sector (read from {selected_spaces_dir}):",
              {chg: {mult: len(cfgs) for mult, cfgs in by_mult.items()} for chg, by_mult in selected_cfgs.items()})
    if hci_epsilon is True:
        hci_epsilon = HCI_EPSILON_HUMMR
    if selected_cfgs is None and hci_epsilon is not None:
        # the unique fragment (in the frame of its hummr input) occurs at z = 0 and at z = displacement, its
        # environment is the other one (no partial charges for the neutral Be neighbour, it is nonpolar)
        environments = [[{"atoms": [("Be", (0.0, 0.0, +displacement))], "partial_charges": None}],
                        [{"atoms": [("Be", (0.0, 0.0, -displacement))], "partial_charges": None}]]
        n_roots = {chg: {mult: selection_roots for mult in mults} for chg, mults in sectors.items()}
        scratch = selection_dir or f"selection_{os.path.splitext(os.path.basename(hummr_input))[0]}_{hci_epsilon:.0e}_{displacement}"
        selected_cfgs = select_spaces(hummr_input, sectors, n_roots, hci_epsilon, environments, field_strength=field_strength,
                                      scratch_dir=scratch, include_fields=True)
        print("selected CFGs per sector:", {chg: {mult: len(cfgs) for mult, cfgs in by_mult.items()} for chg, by_mult in selected_cfgs.items()})
    use_hci = selected_cfgs is not None and selected_engine == "hci"
    if use_hci:
        # at most as many roots as the selected space has CSFs
        roots = {chg: {mult: min(n, n_csfs(selected_cfgs[chg][mult], mult)) for mult, n in by_mult.items()}
                 for chg, by_mult in roots.items()}
    split_sectors = None
    if bridge_strong > 0:
        from strong_split import required_sectors
        if selected_cfgs is None:
            split_sectors = lambda engine: required_sectors(engine, sectors, bridge_strong,
                                                            glue=bridge_out is not None and bridge_mode in ("glued", "both"))
        # (selected spaces: the splitting works in a hummr instance of its own after the optimization, see below)
    (mo_coeffs, hummr_states) = dens_builder.init_backend([[frag_name, hummr_input, roots, max(final_orders + [xr_order_solver]
                                                                                            + ([2] if leakage_metric_order is not None else [])),
                                                            selected_cfgs if use_hci else None,
                                                            split_sectors]])[0]
    if frag_mos is not None and np.abs(mo_coeffs - frag_mos[0]).max() > 1e-12:
        raise RuntimeError("pair_rotation first: hummr did not keep the rotated orbitals of its input (MaxIter 0?)")
    csf_indices = None
    if selected_cfgs is not None and not use_hci:
        csf_indices = selected_csf_indices(dens_builder.csf_layout(frag_name), selected_cfgs)
        hummr_states = {chg: {mult: project_states(vecs, csf_indices[chg][mult], len(vecs)) for mult, vecs in mult_dict.items()}
                        for chg, mult_dict in hummr_states.items()}
        print("selected CSFs per sector:", {chg: {mult: len(idx) for mult, idx in mult_dict.items()} for chg, mult_dict in csf_indices.items()})

    states_per_frag = [hummr_states] * n_frag
    if frag_mos is not None:
        # fragment B: the roots of hummr in B's corresponding orbitals (same CI spaces, the same CSF layout), as the
        # initial states (A's roots are eigenstates in A's orbitals only); this hummr instance is dropped afterwards
        from hummr_dens.pybind_interface import HummrXRFragment
        frag_B = HummrXRFragment(xr_level=0)
        frag_B.initialize(hummr_input_B)
        if use_hci:
            frag_B.set_selected_cfgs({chg: {mult: cfgs for mult, cfgs in by_mult.items() if chg in roots and mult in roots[chg]}
                                      for chg, by_mult in selected_cfgs.items() if chg in roots})
        states_B = frag_B.get_states(roots if use_hci else frag_B.with_intermediate_sectors(roots))
        if csf_indices is not None:
            states_B = {chg: {mult: project_states(vecs, csf_indices[chg][mult], len(vecs)) for mult, vecs in by_mult.items()}
                        for chg, by_mult in states_B.items() if chg in csf_indices}
        layout_A, layout_B = dens_builder.csf_layout(frag_name), frag_B.csf_layout()
        if any(layout_A[chg][mult] != layout_B[chg][mult] for chg in roots for mult in roots[chg]):
            raise RuntimeError("pair_rotation first: the CSF layouts of the hummr instances of A and B differ")
        states_per_frag = [hummr_states, {chg: {mult: states_B[chg][mult] for mult in by_mult} for chg, by_mult in roots.items()}]
        frag_B = states_B = None
    states = [{chg: {mult: [np.array(vec) for vec in vecs[:n_init_states]] for mult, vecs in mult_dict.items()}
               for chg, mult_dict in st.items()} for st in states_per_frag]
    if states_in is not None:
        read_states, info = load_states(states_in, dens_builder.csf_layout(frag_name))
        for frag in range(n_frag):
            for chg, by_mult in read_states[frag].items():
                for mult, vecs in by_mult.items():
                    if chg in states[frag] and mult in states[frag][chg]:
                        states[frag][chg][mult] = vecs
        print(f"initial states read from {states_in} ({info}):", [count_states(states[frag]) for frag in range(n_frag)])
    if pool == "roots":
        additional_states = [{chg: {mult: [np.array(vec) for vec in vecs[n_init_states:]] for mult, vecs in mult_dict.items()}
                              for chg, mult_dict in st.items()} for st in states_per_frag]
    elif pool == "csf":
        additional_states = [unit_vector_pool(states[frag], n_passes=n_csf_passes, csf_indices=csf_indices) for frag in range(n_frag)]
    else:
        additional_states = [{} for _ in range(n_frag)]

    #########
    # "Assemble" the supersystem for the displaced fragments and get integrals
    #########

    hummr_main = dens_builder.engine.fragments[frag_name]
    hummr_main.fold_core = fold_core    # active-space densities without the frozen-core embedding (get_ints fold_core)
    BeN = assemble(frag_mos or [mo_coeffs] * n_frag, dens_builder.frozen_core(frag_name),
                   range(hummr_main.n_core, hummr_main.n_core + hummr_main.n_act))
    # the basis (and auxiliary basis) of the integrals has to be the one of the hummr input of every fragment (B: its
    # own rotated input with pair_rotation="first", otherwise A's); hummr is initialized from these files only
    from hummr_dens.pybind_interface import check_basis_consistency, hummr_basis_info
    if integrals == "ri" and aux_basis == "hummr":
        aux_basis = hummr_basis_info(hummr_input)["aux_basis"]
        if aux_basis in (None, "auto"):
            raise ValueError(f'integrals="ri" with aux_basis="hummr" requires an explicit AuxBasis in {hummr_input}')
    check_basis_consistency(BeN, [hummr_input, hummr_input_B if frag_mos is not None else hummr_input],
                            integrals=integrals, aux_basis=aux_basis)
    int_args = dict(spin_ints=False, backend="lible", fold_core=fold_core, integrals=integrals,
                    aux_basis=aux_basis if integrals == "ri" else None)

    int_timer = timer()
    ints = get_ints(BeN, project_core, int_timer, **int_args)
    pair_ints_cache = {}
    def pair_ints(thresh):
        """the integrals with the inter-fragment overlap restricted to the orbital pairs above thresh (None: ints)"""
        if thresh is None:
            return ints
        if thresh not in pair_ints_cache:
            pair_ints_cache[thresh] = get_ints(BeN, project_core, int_timer, pair_thresh=thresh, **int_args)
        return pair_ints_cache[thresh]
    # the integrals of the approximated orders (see leakage_pair_thresh, metric_pair_thresh), for all evaluations
    leakage_ints = {k: pair_ints(th) for k, th in (leakage_pair_thresh or {}).items()}
    metric_ints = {k: pair_ints(th) for k, th in (metric_pair_thresh or {}).items()}
    nuc_rep = ints[2]
    E_nuc = sum(nuc_rep[m1,m2] for m1 in range(n_frag) for m2 in range(m1+1))

    def embedded(frag, dens, H1):
        from embedded import EmbeddedHamiltonian
        return EmbeddedHamiltonian(frag, ints, dens, dens_builder.engine.fragments[frag_name], monomer_charges,
                                   H1[1 - frag], target_multiplicity=target_multiplicity)

    def release_xr_caches(fragment, budget):
        """drops the cached intermediates of the XR builds (the large pre-contractions, hummr's density engines of
        fragment) and restores their limits for the builds to come (as build_frag_densities sets them for budget)"""
        import gc
        import precontract as precontract_module
        from get_xr_result_spin_adapt import apply_memory_budget
        limit = precontract_module.LARGE_CACHE_BYTES
        precontract_module.set_large_cache_limit(0)
        precontract_module.set_large_cache_limit(limit)
        fragment._engine.set_density_cache_limit(0)
        from get_xr_result_spin_adapt import hummr_engine_count
        from hummr_dens.streamed import engine_limit
        P = apply_memory_budget(budget, n_engines=hummr_engine_count(dens_builder, list(dens_builder.engine.fragments)))
        fragment._engine.set_density_cache_limit(engine_limit(P / 2))
        precontract_module.set_large_cache_limit(limit)    # (apply_memory_budget sets it as well)
        gc.collect()
        memory_report("release_xr_caches", [fragment], trim=True)

    def build_dens(frag, frag_states, xr_level=xr_order_solver, bra_states=None):
        # both fragments are the same molecule, so they share the hummr instance
        return build_frag_densities(dens_builder, frag_name, frag_states, xr_level, BeN[frag].n_elec_ref, bra_states=bra_states,
                                    streamed=streamed, memory_budget=memory_budget)

    #########
    # Optimize the fragment states
    #########

    def solve_states(start_states, dens_filter, n_iter, pool_states):
        """optimized states (start_states is not modified) and their weights (state_solver_csf.optimize_states)"""
        start_states = [{chg: {mult: list(vecs) for mult, vecs in by_mult.items()} for chg, by_mult in st.items()} for st in start_states]
        state_weights = [{}, {}]
        result = optimize_states(n_iter, xr_order_solver, start_states, pool_states, ints, build_dens,
                                 monomer_charges, target_multiplicity, target_charge=target_charge,
                                 max_states_per_sector=max_states_per_sector,
                                 conv_thresh=conv_thresh, dens_filter_thresh=dens_filter,
                                 target_state=target_state, eval_reduced=eval_reduced, exhaust_pool=(pool == "csf"),
                                 use_gradients=use_gradients, grad_level=grad_level, grad_conv_thresh=grad_conv_thresh,
                                 pool_order=pool_order, embedded=embedded, use_davidson=use_davidson, davidson_tol=davidson_tol,
                                 davidson_preconditioner=davidson_preconditioner,
                                 dm_perturbation=dm_perturbation, dm_vectors=dm_vectors, state_weights=state_weights,
                                 target_weights=target_weights, space_conv_thresh=space_conv_thresh,
                                 davidson_max_size=davidson_max_size)
        return result, state_weights

    (energies, reduced_energies, states), weights = solve_states(states, dens_filter_thresh_solver, max_iter, additional_states)

    #########
    # Final evaluation in the optimized state space
    #########

    # (for several final XR orders, e.g. [1, 2], with the same optimized states; the densities are built once
    #  for the highest order, since they contain all lower ones)
    print("final state space:", [count_states(states[frag]) for frag in range(n_frag)])
    if states_out is not None:
        save_states(states_out, states, dens_builder.csf_layout(frag_name), displacement=displacement, basis=basis,
                    hummr_input=hummr_input)
        print(f"final states written to {states_out}")
    if pair_rotation == "first":
        hummr_frag = dens_builder.engine.fragments[frag_name]
        n_core, n_act = hummr_frag.n_core, hummr_frag.n_act
        n_core_x = hummr_frag.xr_n_core    # the offset of the active orbitals in the integrals (0 with fold_core)
        dev = np.abs(valence_overlap(ints, (0, 1), n_core_x, n_act) - np.diag(sigma)).max()
        print(f"pair rotation (first): max deviation of S_AB from diag(sigma) {dev:.1e}")
    elif pair_rotation:
        from pair_rotation import corresponding_rotations, valence_overlap, rotated_mo_coeffs, StateRotation
        if selected_cfgs is not None:
            raise NotImplementedError('pair_rotation after the optimization requires the complete CSF spaces (use "first")')
        hummr_frag = dens_builder.engine.fragments[frag_name]
        n_core, n_act = hummr_frag.n_core, hummr_frag.n_act
        n_core_x = hummr_frag.xr_n_core    # the offset of the active orbitals in the integrals (0 with fold_core)
        R_A, R_B, sigma = corresponding_rotations(valence_overlap(ints, (0, 1), n_core_x, n_act))
        for frag, R in enumerate((R_A, R_B)):
            BeN[frag].basis.MOcoeffs = rotated_mo_coeffs(BeN[frag].basis.MOcoeffs, n_core, R)
            states[frag] = StateRotation(hummr_frag, R)(states[frag])
        ints = get_ints(BeN, project_core, int_timer, **int_args)
        pair_ints_cache.clear()
        leakage_ints = {k: pair_ints(th) for k, th in (leakage_pair_thresh or {}).items()}
        metric_ints = {k: pair_ints(th) for k, th in (metric_pair_thresh or {}).items()}
        dev = np.abs(valence_overlap(ints, (0, 1), n_core_x, n_act) - np.diag(sigma)).max()
        print(f"pair rotation: sigma = {np.array2string(sigma[::-1], precision=4)} (strongest first, the last active "
              f"orbitals), max deviation of the rotated S_AB from diag(sigma) {dev:.1e}")
    bridge_en = {}     # {n: E(n)} of the exact-bridge ansatz (factorized mode)
    bridge_en_screened = {}    # the same with the overlap screened (bridge_s_thresh)
    if bridge_strong > 0:
        from strong_split import StrongSplit
        bridge_states, bridge_frag_name = states, frag_name
        if selected_cfgs is not None:
            # selected spaces: the weak parts need the strong-empty CFGs reached from the CFGs the optimized states
            # populate (above bridge_closure_thresh); they get a hummr instance of their own in the selected spaces
            # extended by them, into which the states are mapped exactly, so that the spaces of the optimization and of
            # the final XR evaluation stay the selected ones
            from strong_split import state_closure
            from state_solver_csf import map_states
            layout = dens_builder.csf_layout(frag_name)
            weak_cfgs = state_closure(states, layout, bridge_strong, bridge_closure_thresh)
            print(f"splitting closure from the optimized states (weights above {bridge_closure_thresh:.0e}), CFGs "
                  "per sector (selected before):", {chg: {mult: f"{len(cfgs)} ({len(layout.get(chg, {}).get(mult, []))})"
                                                          for mult, cfgs in by_mult.items()}
                                                    for chg, by_mult in sorted(weak_cfgs.items())})
            bridge_frag_name = frag_name + "_weak"
            dens_builder.add_fragment([bridge_frag_name, hummr_input, {chg: {mult: 1 for mult in by_mult} for chg, by_mult in weak_cfgs.items()},
                                       2, weak_cfgs])
            weak_layout = dens_builder.csf_layout(bridge_frag_name)
            bridge_states = [map_states(states[frag], layout, weak_layout) for frag in range(n_frag)]
            hummr_frag = dens_builder.engine.fragments[bridge_frag_name]
            hummr_frag.fold_core = fold_core
        splitter = StrongSplit(hummr_frag, range(n_act - bridge_strong, n_act), selected=selected_cfgs is not None)
        # {(chg, mult): {path: (sector, weak parts (n_states, dim))}} per fragment (the input of the bridge densities)
        split_states = [{(chg, mult): splitter(chg, mult, vecs) for chg, by_mult in bridge_states[frag].items()
                         for mult, vecs in by_mult.items() if len(vecs)} for frag in range(n_frag)]
        for frag in range(n_frag):
            for (chg, mult), parts in sorted(split_states[frag].items()):
                w = {path: np.einsum("ij,ij->i", chi, chi) for path, (_, chi) in parts.items()}
                total = sum(w.values())
                vacant = [path for path in w if all(occ == 0 for _, occ, _ in path)][0]
                i = int(np.argmin(w[vacant]))                       # the state with the largest weight on the strong orbitals
                # (occupations of the strong orbitals, the last one first / multiplicities of the weak parts after each)
                label = lambda path: "".join(str(occ) for _, occ, _ in path) + "/" + ",".join(str(m) for _, _, m in path)
                print(f"strong split fragment {frag}, sector ({chg:+d}, {mult}): norm sum rule {np.abs(total - 1).max():.1e}; "
                      f"state {i} (occupations of the strong orbitals, the last first / multiplicities of the weak parts): "
                      + ", ".join(f"{label(path)} {w[path][i]:.4f}" for path in sorted(w)))
        # orthonormal bases of the weak parts per weak sector; their densities rho_W (the densities of the weak parts are
        # X_bra^T rho_W X_ket, strong_split.part_density) are built on demand by the bridge assembly, so that they do
        # not stay in memory next to the densities of the final evaluation
        from strong_split import WeakBasis
        weak_bases = [WeakBasis(split_states[frag], rtol=bridge_weak_rtol) for frag in range(n_frag)]
        def weak_densities(frag, xr_level):
            return build_frag_densities(dens_builder, bridge_frag_name, weak_bases[frag].states(), xr_level, BeN[frag].n_elec_ref,
                                        streamed=streamed, memory_budget=memory_budget)
        print("weak bases (charge: {multiplicity: size}):", [weak_bases[frag].sizes() for frag in range(n_frag)])
        for frag in range(n_frag):
            print(f"weak basis fragment {frag}, singular values of the weak parts per sector, number above (1e-12, 1e-8, "
                  "1e-6, 1e-4, 1e-3) x the largest:",
                  {sec: tuple(int((sv > t * sv[0]).sum()) for t in (1e-12, 1e-8, 1e-6, 1e-4, 1e-3))
                   for sec, sv in sorted(weak_bases[frag].spectra.items()) if len(sv) and sv[0] > 0})
        if not 1 <= bridge_strong <= 3:
            raise NotImplementedError(f"the bridge assembly is implemented for bridge_strong = 1 ... 3, not {bridge_strong}")
        if bridge_strong > 1 and bridge_mode in ("glued", "both"):
            raise NotImplementedError("the glued bridge (option A) is implemented for bridge_strong = 1")
        nmax_b = max(final_orders)
        if nmax_b > 2:
            raise NotImplementedError(f"the bridge is implemented up to the weak order 2, not {nmax_b}")
        # the overlap up to the weak order of the leakage-metric ansatz and of the overlap check (orders above nmax_b:
        # S only, with the integrals of metric_pair_thresh)
        s_nmax_b = min(4, max(nmax_b, leakage_metric_order or 0, overlap_check_order or 0))
        from bridge_assembly import BridgeAssembly, product_states
        products = product_states(states)
        from bridge_assembly import add_extra_densities, GluedAssembly
        out = {}
        if bridge_mode in ("factorized", "both"):
            from bridge_assembly import active_integrals
            from bridge_mixed import WeakOperators, MixedEvaluator
            weak_dens = [add_extra_densities(hummr_frag, weak_bases[frag], weak_densities(frag, 2)) for frag in range(n_frag)]
            from get_xr_result_spin_adapt import resolve_memory_budget
            budget = resolve_memory_budget(memory_budget, hummr_frag.xr_n_mo, n_act, 2, weak_bases[0].states())
            # the order 2 with the overlap restricted to the pairs above bridge_pair_thresh (all of its terms, also
            # the biorthogonalization and sigma of the mixed terms), the orders 0 and 1 exact
            runs = [(ints, sigma, None)] if bridge_pair_thresh is None or nmax_b < 2 else \
                   [(ints, sigma, (0, 1)), (pair_ints(bridge_pair_thresh), np.where(sigma > bridge_pair_thresh, sigma, 0.0), (2,))]
            # the terms without mixed legs of all runs first, then the densities of the weak bases and the cached
            # intermediates of their XR builds are released before the mixed terms (which use neither)
            assemblies = []
            # with a bridge the weak overlap is always in the pair basis (diagrams/pair_slots.py): the fallback of
            # leakage_pair_slots = r for r K > n_orb builds the explicit ccaa densities (Be2 cc-pVTZ 2.5 A, K = 2 with 14
            # weak pairs of 30 orbitals: 3x slower H_weak, +75 GB peak)
            bridge_pair_slots = True if bridge_strong > 0 else leakage_pair_slots
            for run_ints, run_sigma, orders in runs:
                strong_mos = [n_core_x + n_act - bridge_strong + i for i in range(bridge_strong)]
                assembly = BridgeAssembly(split_states, weak_bases, weak_dens, run_ints, strong_mos, sigma[-bridge_strong:], nmax_b,
                                          hummr_frag._n_act_elec + hummr_frag._input_charge, pair_slots=bridge_pair_slots,
                                          v_thresh=bridge_v_thresh, s_nmax=s_nmax_b)
                mats = assembly.compute(products, n_core=n_core_x, n_act=n_act, orders=orders)
                for name in ("S", "H_weak", "H_strong"):
                    mat = np.array(mats[name])
                    out[name] = mat if name not in out else out[name] + mat
                assembly.weak_dens = mats = None
                assemblies.append((assembly, run_ints, run_sigma, orders))
            # the overlap orders above nmax_b (no Hamiltonian terms), grouped by their integrals: those of
            # metric_pair_thresh, by default the pair-compressed ones of bridge_pair_thresh as the order 2 (with the
            # exact integrals the order-4 diagram s01s01s10s10 builds the explicit ccaa densities of the weak bases,
            # ~14 GB per sector pair for Be2 cc-pVTZ with 50 weak states)
            by_ints = {}
            for k in range(nmax_b + 1, s_nmax_b + 1):
                k_ints = metric_ints[k] if k in metric_ints else pair_ints(bridge_pair_thresh)
                by_ints.setdefault(id(k_ints), (k_ints, []))[1].append(k)
            for k_ints, ks in by_ints.values():
                t_s = time.time()
                s_assembly = BridgeAssembly(split_states, weak_bases, weak_dens, k_ints, strong_mos, sigma[-bridge_strong:],
                                            nmax_b, hummr_frag._n_act_elec + hummr_frag._input_charge,
                                            pair_slots=bridge_pair_slots, s_nmax=s_nmax_b)
                out["S"] = out["S"] + np.array(s_assembly.compute(products, hamiltonian=False, orders=ks)["S"])
                s_assembly = None
                print(f"bridge overlap, weak orders {ks}: {time.time() - t_s:.1f} s")
            weak_dens = None
            release_xr_caches(hummr_frag, budget)
            for assembly, run_ints, run_sigma, orders in assemblies:
                M_act, G_act = active_integrals(run_ints, n_core_x, n_act)
                mixed = MixedEvaluator(assembly, [WeakOperators(hummr_frag, weak_bases[frag], assembly.n_val[frag]) for frag in range(n_frag)],
                                       M_act, G_act, run_sigma, n_act, nmax_b, memory_budget=budget,
                                       orders=orders).compute(products)
                mixed = np.array(mixed)
                out["H_mixed"] = mixed if "H_mixed" not in out else out["H_mixed"] + mixed
                mixed = None
            assemblies = assembly = None
        if bridge_mode in ("glued", "both") and selected_cfgs is not None:
            raise NotImplementedError("the glued bridge (option A) is not implemented for selected CI spaces")
        if bridge_mode in ("glued", "both"):
            def build_rect(frag, ket, bra):
                return build_frag_densities(dens_builder, frag_name, ket, 2, BeN[frag].n_elec_ref, bra_states=bra,
                                            streamed=streamed, memory_budget=memory_budget)
            glued = GluedAssembly(splitter, split_states, weak_bases, states, build_rect, ints, n_core_x + n_act - 1,
                                  sigma[-1], nmax_b, hummr_frag._n_act_elec + hummr_frag._input_charge).compute(products)
            out.update(S_A=np.array(glued["S"]), H_A=np.array(glued["H"]))
            glued = None
        if bridge_out is not None:
            np.savez(bridge_out, **out, products=np.array([(kA[0], kA[1], iA, kB[0], kB[1], iB) for kA, iA, kB, iB in products]))
            print(f"bridge matrices (weak orders 0 ... {nmax_b}) of {len(products)} singlet product states written to {bridge_out}")
        if "H_mixed" in out:
            # E(n): the real eigenvalues of S_n^-1 H_n of the target roots, S_n and H_n summed up to the weak order n, by default
            # with root following (bridge_assembly.bridge_energies; the screened and leakage-metric variants: the lowest roots)
            H = out["H_weak"] + out["H_strong"] + out["H_mixed"]
            roots_b = [eval_states] if np.ndim(eval_states) == 0 else list(eval_states)
            def lowest_roots(w):
                w = np.sort(w[np.abs(w.imag) < 1e-8].real)
                E = np.array([w[k] if k < len(w) else np.nan for k in roots_b]) + E_nuc
                return E if np.ndim(eval_states) else E[0]
            from bridge_assembly import bridge_energies
            E_roots, _ = bridge_energies(out["S"], H, roots_b, root_following=bridge_root_following)
            for n in range(len(H)):
                S_n, H_n = out["S"][:n + 1].sum(0), H[:n + 1].sum(0)
                bridge_en[n] = (E_roots[n] + E_nuc) if np.ndim(eval_states) else E_roots[n][0] + E_nuc
                s_ev, s_U = np.linalg.eigh((S_n + S_n.T) / 2)
                print(f"final bridge (K = {bridge_strong}) XR[{n}] energy: {bridge_en[n]}  (S: lowest eigenvalues "
                      f"{np.array2string(s_ev[:3], precision=3)}, {int((s_ev <= 0).sum())} not positive)")
                if bridge_s_thresh is not None:
                    keep = s_ev > bridge_s_thresh
                    X = s_U[:, keep] / np.sqrt(s_ev[keep])
                    bridge_en_screened[n] = lowest_roots(np.linalg.eigvals(X.T @ H_n @ X))
                    print(f"final bridge (K = {bridge_strong}) XR[{n}] energy, S eigenvalues above {bridge_s_thresh} "
                          f"({int((~keep).sum())} of {len(s_ev)} dropped): {bridge_en_screened[n]}")
            if overlap_check_order:
                from bridge_assembly import bridge_overlap_check
                bridge_overlap_check(out["S"], sorted(set(final_orders) | ({leakage_metric_order} if leakage_metric_order else set())),
                                     max_order=min(overlap_check_order, len(out["S"]) - 1))
            if leakage_metric_order is not None:
                # leakage-metric ansatz: S_[n]^-1 [H_[m] + (S_[n] - S_[m]) H0], H0 = S^(0)^-1 H^(0); for n = m this is E(m)
                S_n, S_m, H_m = out["S"][:leakage_metric_order + 1].sum(0), out["S"][:nmax_b + 1].sum(0), H[:nmax_b + 1].sum(0)
                H0 = np.linalg.solve(out["S"][0], H[0])
                bridge_en["metric"] = lowest_roots(np.linalg.eigvals(np.linalg.solve(S_n, H_m + (S_n - S_m) @ H0)))
                print(f"final bridge (K = {bridge_strong}) leakage-metric energy (S^[{leakage_metric_order}], leakage order "
                      f"{nmax_b}): {bridge_en['metric']}")
                H0 = S_n = S_m = H_m = None
        assembly = weak_dens = mats = None
        # the bridge is the final evaluation (its orders: those of xr_order_final)
        final_en = {ev: bridge_en[ev] for ev in evaluations if ev in bridge_en}
        if isinstance(xr_order_final, int) and xr_order_final in final_en and leakage_metric_order is None:
            final_en = final_en[xr_order_final]
        else:
            # (the screened energies as extra entries, the unscreened ones stay the final ones)
            final_en.update({f"bridge XR[{ev}] S>{bridge_s_thresh}": bridge_en_screened[ev] for ev in final_orders
                             if ev in bridge_en_screened})
        dens_builder.finalize_all()
        return [np.real(E) + E_nuc for E in energies], [np.real(E) + E_nuc for E in reduced_energies], final_en
    # the state space of every final order: the complete one, or the one truncated (and reoptimized) by the overlap
    # criterion
    def sector_list(st, frag):
        return local_sectors({chg: {mult: len(vecs) for mult, vecs in by_mult.items()} for chg, by_mult in st[frag].items()},
                             monomer_charges[frag])

    def subset(st, keep):
        """the states of st with keep[frag] (boolean masks over the local states)"""
        ret = []
        for frag in range(n_frag):
            sub = {}
            for chg, mult, sl in sector_list(st, frag):
                sub.setdefault(chg, {})[mult] = [vec for vec, k in zip(st[frag][chg][mult], keep[frag][sl]) if k]
            ret.append(sub)
        return ret

    # The order-k terms of S2 (with metric_ints) of every state space, shared by the overlap truncation, the overlap
    # check and the final evaluations, and the densities of the last state space (one set at a time, released before
    # the next one is built), shared by the overlap truncation and the final evaluation of the same states.
    terms_of = {}    # id(states): (states, {k: order-k term of S2})
    def s_terms(st):
        if id(st) not in terms_of:
            terms_of[id(st)] = (st, {})
        return terms_of[id(st)][1]
    def inherit_terms(st_new, st_old, keep):
        """the S2 terms of the subset st_new of st_old (keep[frag] masks): principal submatrices (orthonormal states)"""
        old = s_terms(st_old)
        if old:
            labels = dimer_labels([{chg: {mult: len(vecs) for mult, vecs in by_mult.items()} for chg, by_mult in st_old[frag].items()}
                                   for frag in range(n_frag)], monomer_charges)
            rows = keep[0][labels[:, 0]] & keep[1][labels[:, 1]]
            s_terms(st_new).update({k: term[np.ix_(rows, rows)] for k, term in old.items()})
    dens_slot = {"states": None, "level": -1, "dens": None}
    def release_dens():
        dens_slot.update(states=None, level=-1, dens=None)
    def shared_dens(st, xr_level):
        """the densities of the state space st (of at least xr_level), built only if the last ones do not fit"""
        if dens_slot["states"] is not st or dens_slot["level"] < xr_level:
            release_dens()
            dens_slot.update(states=st, level=xr_level, dens=[build_dens(frag, st[frag], xr_level=xr_level) for frag in range(n_frag)])
        return dens_slot["dens"]

    def overlap_data(st, w, orders):
        """S2^[n] of the orders, their row labels, the sector slices and the local state weights (w, or the XR[0]
        reduced density matrix diagonal, if w does not cover all states) of the state space st"""
        # (S2^[n] requires the densities of xr_level n - 2)
        dens_t = shared_dens(st, max(0, max(orders) - 2))
        S2, labels = overlap_matrices(ints, dens_t, monomer_charges, target_multiplicity, target_charge, orders,
                                      order_ints=metric_ints, terms=s_terms(st))
        sectors_t = [sector_list(st, frag) for frag in range(n_frag)]
        if w is not None and all(mult in w[frag].get(chg, {}) and len(w[frag][chg][mult]) == len(st[frag][chg][mult])
                                 for frag in range(n_frag) for chg, mult, _ in sectors_t[frag]):
            w_loc = [np.concatenate([w[frag][chg][mult] for chg, mult, _ in sectors_t[frag]]) for frag in range(n_frag)]
        else:
            _, vecs = get_xr_states(ints, dens_t, 0, monomer_charges, target_multiplicity, target_state=target_state,
                                    target_charge=target_charge)
            vecs = np.asarray(vecs).reshape(sectors_t[0][-1][2].stop * sectors_t[1][-1][2].stop, -1)
            n_t = vecs.shape[1]
            weights_t = np.full(n_t, 1 / n_t) if target_weights is None else np.asarray(target_weights) / np.sum(target_weights)
            w_loc = [0, 0]
            for w_t, vec in zip(weights_t, vecs.T):
                vec = vec.reshape(sectors_t[0][-1][2].stop, sectors_t[1][-1][2].stop)
                vec = np.real(vec * np.conj(vec.flat[np.argmax(np.abs(vec))]))
                vec /= np.linalg.norm(vec)
                w_loc = [w_loc[0] + w_t * np.sum(vec ** 2, axis=1), w_loc[1] + w_t * np.sum(vec ** 2, axis=0)]
            print("overlap truncation: no solver weights, the XR[0] reduced density matrices are used")
        return S2, labels, [[sl for _, _, sl in sectors_t[frag]] for frag in range(n_frag)], w_loc

    spaces = {ev: (None, states) for ev in evaluations}    # evaluation: (label, states)
    trunc_evs = [ev for ev in evaluations if overlap_order(ev) >= 1] if overlap_min_eigval is not None else []
    reoptimize = overlap_reoptimize and use_davidson and max_iter > 0
    if trunc_evs:
        full_data = overlap_data(states, weights, sorted(set(overlap_order(ev) for ev in trunc_evs)))
        for ev in trunc_evs:
            order = overlap_order(ev)
            st, w, thresh = states, weights, dens_filter_thresh_solver
            for cycle in range(overlap_max_cycles + 1):
                S2, labels, slices, w_loc = full_data if cycle == 0 else overlap_data(st, w, [order])
                keep, low, n_removed = overlap_truncation(S2[order], labels, w_loc, slices, overlap_min_eigval, overlap_max_weight)
                n_states = [len(k) for k in keep]
                print(f"overlap truncation for {ev_name(ev)} (cycle {cycle}, dens_filter_thresh {thresh:.1e}): lowest eigenvalue of "
                      f"S2^[{order}] {low:.5f} with {n_removed} of {n_states} states removed"
                      + ("" if low >= overlap_min_eigval else f" (below {overlap_min_eigval}, no more states with a weight below "
                                                              f"{overlap_max_weight:.0e})"))
                if n_removed == 0:
                    break
                removed = max(w_loc[frag][i] for frag in range(n_frag) for i in np.flatnonzero(~keep[frag]))
                if not reoptimize or cycle == overlap_max_cycles or removed * (1 + 1e-6) <= thresh:
                    st, parent = subset(st, keep), st
                    inherit_terms(st, parent, keep)
                    break
                thresh = min(overlap_max_weight, removed * (1 + 1e-6))
                print(f"\n###### reoptimization of the states for {ev_name(ev)} with dens_filter_thresh {thresh:.1e} ######")
                release_dens()
                (_, _, st), w = solve_states(subset(st, keep), thresh, max_iter, [{}, {}])
            if st is not states:
                spaces[ev] = (ev, st)
    def hummr_fragments():
        try:
            return list(dens_builder.engine.fragments.values())
        except AttributeError:
            return []
    memory_report("before the final evaluations", hummr_fragments(), trim=True)
    final_en = {}
    for label in dict.fromkeys(label for label, _ in spaces.values()):
        evs = [ev for ev in evaluations if spaces[ev][0] == label]
        sub_states = spaces[evs[0]][1]
        check_order = overlap_check_order or None
        # (S2^[3] requires the densities of xr_level 1, S2^[4] and L^[2] the ones of xr_level 2)
        dens_level = max([2 if ev == "metric" else ev for ev in evs] + ([check_order - 2] if check_order else []))
        dens = shared_dens(sub_states, dens_level)
        terms = s_terms(sub_states)
        print(f"state space of {', '.join(ev_name(ev) for ev in evs)}:", [count_states(sub_states[frag]) for frag in range(n_frag)])
        if check_order:
            check_overlap(ints, dens, monomer_charges, target_multiplicity, target_charge, check_order,
                          xr_orders=sorted(set(overlap_order(ev) for ev in evs)), order_ints=metric_ints, terms=terms)
        approx = dict(leakage_ints=leakage_ints, metric_ints=metric_ints, leakage_v_thresh=leakage_v_thresh, metric_terms=terms,
                      leakage_pair_slots=leakage_pair_slots)
        # (several of XR[1], XR[2] and the leakage metric in this state space: evaluated in the leakage form with
        #  their common terms computed once, get_leakage_metric_H cache)
        leakage_cache = {} if sum(1 for ev in evs if ev in (1, 2, "metric")) >= 2 and os.environ.get("XR_LEAKAGE_CACHE", "1") == "1" \
                        else None
        for ev in evs:
            if ev == "metric":
                E, _ = get_leakage_metric_states(ints, dens, monomer_charges, target_multiplicity, target_state=eval_states,
                                                 target_charge=target_charge, metric_order=leakage_metric_order,
                                                 cache=leakage_cache, **approx)
            else:
                E, _ = get_xr_states(ints, dens, ev, monomer_charges, target_multiplicity, target_state=eval_states,
                                     target_charge=target_charge, leakage_cache=leakage_cache, **approx)
            final_en[ev] = np.real(E) + E_nuc
            print(f"final {ev_name(ev)} energy: {final_en[ev]}")
            memory_report(f"after {ev_name(ev)}", hummr_fragments())
        dens = terms = approx = leakage_cache = None
        if all(spaces[ev][1] is not sub_states for ev in evaluations if spaces[ev][0] != label):
            terms_of.pop(id(sub_states), None)    # (5 matrices of the dimer dimension squared, not needed any more)
    release_dens()
    final_en = {ev: final_en[ev] for ev in evaluations}
    if isinstance(xr_order_final, int) and leakage_metric_order is None:
        final_en = final_en[xr_order_final]

    dens_builder.finalize_all()

    return [np.real(E) + E_nuc for E in energies], [np.real(E) + E_nuc for E in reduced_energies], final_en


if __name__ == "__main__":
    # frozen 1s, state space optimization at XR[0] starting from the lowest 8 states per sector, then XR[0], XR[1] and
    # XR[2] in the optimized (overlap-truncated) state space and the exact-bridge ansatz of the optimized states;
    # streamed density contractions with an 8 GB cache budget
    # (for HCI spaces: hci_epsilon, selected_engine="hci", selected_spaces_dir; also with the bridge)
    # solver = "davidson": Davidson sweeps in the complete (selected) CSF space of one fragment with the other fragment's
    #                      states fixed; per sector, the states with a weight above dens_filter_thresh_solver in the
    #                      (perturbed, dm_perturbation) reduced density matrix are kept; max_iter is the maximum number
    #                      of sweeps. 6-31G, eps = 1e-3: 1e-8 and 1e-2 keep 22 states per fragment instead of 68 (all
    #                      states up to max_states_per_sector) with XR[1]/XR[2] within 6e-6/3e-6 Eh of the latter
    # solver = "cipsi":    passes through all CSFs (pool="csf"), the remaining CSFs reordered by their first-order
    #                      importance after every solve
    solver = "davidson"
    solver_args = {"davidson": dict(pool="none", use_davidson=True, dens_filter_thresh_solver=1e-7, dm_perturbation=1e-2,
                                     davidson_tol=1e-5),
                   "cipsi":    dict(pool="csf", pool_order="cipsi", dens_filter_thresh_solver=1e-7)}[solver]
    # Be2 cc-pVDZ at 3.0 A: Davidson-XR[0] state optimization in the complete (FCI) CSF spaces, then the exact-bridge
    # ansatz (K = 1, factorized) of the optimized states as the final evaluation, at the weak orders of xr_order_final
    # (the normal XR evaluation is skipped with bridge_strong > 0; bridge_strong="auto" would pick K from the pair overlaps
    # sigma > bridge_sigma_thresh), with the order-2 terms restricted to the corresponding-orbital pairs above 0.1
    # (results_xr_order_states.tex, step 5: bridge order 2 within 29 uEh of the exact bridge)
    solver_en, reduced_en, final_en = run_xr(3.0, 50, xr_order_final=[0, 1, 2], n_init_states=8, max_states_per_sector=30,
                                             eval_reduced=True, hummr_input="/cfs/klemming/home/m/mmbau/hummr_tests/scratch/be_ccdz_fci_fcore.inp",
                                             basis="cc-pvdz", use_gradients=False, streamed=True, memory_budget=8e9,
                                             states_in=None, states_out=None,   # e.g. "states_3.0.pkl": read / write the optimized states
                                             overlap_min_eigval=0.15, overlap_max_weight=1e-4, overlap_reoptimize=False,
                                             overlap_check_order=3,
                                             hci_epsilon=1e-4,   # (True: hummr's default 1e-5; None: complete spaces)
                                             # (with HCI spaces the orbitals are rotated first and the weak parts get a
                                             # hummr instance of their own, see bridge_closure_thresh; the selection is
                                             # written to selection_<input>_<eps>_<R>, reuse it with selected_spaces_dir)
                                             bridge_strong=1, bridge_out="bridge_ccdz_3.0.npz", bridge_mode="factorized",
                                             bridge_pair_thresh=0.1, bridge_weak_rtol=1e-4, bridge_closure_thresh=1e-8,
                                             # frozen 1s folded into the one-electron operator (exact for the frozen core,
                                             # active-space densities); integrals="ri" for RI with the AuxBasis of the
                                             # hummr input.  basis (Qode/lible integrals) and the Basis (and AuxBasis, if
                                             # both use RI) of hummr_input must agree: hummr reads them from its input
                                             # file, run_xr checks every fragment against its input (check_basis_consistency)
                                             fold_core=True, integrals="ri",
                                             **solver_args)
    print("solver energies (enlarged state spaces):  ", solver_en)
    print("solver energies (compressed state spaces):", reduced_en)
    for ev, E in final_en.items():
        print(f"final {'leakage-metric' if ev == 'metric' else ev if str(ev).startswith('bridge') else f'XR[{ev}]'} energy:", E)
    #print("ref from HCI with frozen core 6-31G = ", -29.21086186)
    print("ref from the brute-force product-space reference E_P (cc-pVDZ, 3.0 A, complete spaces) = ", -29.2336776283)
    print("ref psi4 frozen-core FCI (cc-pVDZ, 3.0 A) = ", -29.2336957214)
