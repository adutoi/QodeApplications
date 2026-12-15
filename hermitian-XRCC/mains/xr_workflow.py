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
The general XR workflow (spin-adapted, hummr densities):

    run_xr(...)        two fragments (identical: monomer + displacement, or different: fragments=[A, B]), the
                       state optimization, the final XR[n] / bridge energies, optionally the pair export for the
                       N-fragment XR (xr_supersystem.py)
    run_dimer(spec)    a two-fragment system from a short specification (orbital files, active spaces, sectors),
                       with the hummr inputs (xr_inputs.build) and the supersystem reference (FCI / HCI)

Examples (input files): mains/examples/.  Only Qode and hummr's build directory (the pybind module) have to be on
PYTHONPATH; the QodeApplications directories are added here.
"""
import os
import time
import xr_paths    # (the QodeApplications directories on sys.path)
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
import numpy as np
import opt_einsum as oe
import tensorly as tl

from hummr_dens import fast_np
fast_np.use_with_tensorly()    # (as workflow_spin_adapt.py fe75fda: opt_einsum with fast_np's threaded copies)
tensornet.backend_contract_path(False)

np.set_printoptions(legacy="1.21")  # this gets rid of the print update in numpy 2

class empty(object):  pass

HCI_EPSILON_HUMMR = 1e-5    # hummr's default EpsilonHCI (src/info_objects/ci_info.h), run_xr(hci_epsilon=True)



def run_xr(displacement, max_iter, xr_order_final=0, xr_order_solver=0, dens_filter_thresh_solver=1e-7, target_state=0,
           target_multiplicity=1, target_charge=0, n_init_states=3, max_states_per_sector=15, n_pool_roots=30, conv_thresh=1e-6, space_conv_thresh=1e-5, davidson_max_size=40, eval_reduced=False,
           hummr_input="/home/marco/hummr_tests/scratch/be_631g_fci.inp", basis="6-31G", pool="roots", n_csf_passes=1,
           use_gradients=False, grad_level="herm", grad_conv_thresh=1e-5, selected_cfgs=None, selected_engine="hci",
           hci_epsilon=None, selection_roots=3, field_strength=1e-3, selection_dir=None, streamed=False, hci_options=None,
           memory_budget="auto", pool_order="given", use_davidson=False, dm_perturbation=1e-3, davidson_tol=1e-4, sector_drop_thresh=1e-7,
           davidson_preconditioner=True, dm_vectors="right", overlap_check_order=4, selected_spaces_dir=None,
           selection_seed="auto", selection_seed_sectors=False, states_in=None, states_out=None, overlap_min_eigval=0.15, overlap_max_weight=1e-5, overlap_reoptimize=True,
           overlap_max_cycles=4, leakage_metric_order=None, leakage_pair_thresh=None, metric_pair_thresh=None,
           leakage_v_thresh={2: 1e-5}, leakage_pair_slots=2.5, pair_rotation=False, bridge_strong="auto", bridge_out=None, bridge_s_nmax=None,
           bridge_mode="factorized", bridge_pair_thresh=None, bridge_closure_thresh=1e-8,
           bridge_weak_rtol=1e-4, bridge_sigma_thresh=0.9, bridge_v_thresh=1e-4, bridge_projected=True, bridge_root_following=True, bridge_diagnostics=True, root_following=True, state_variation=True, bridge_kernel_memo_gb=None, kernel_memo_gb=0.0, bridge_mixed_memo_gb=None, bridge_mixed_open_gb=None, bridge_mixed_held_gb=None, workers=None, worker_threads=None, hummr_chain_local_max=None, transform_chunks=False, state_chunks=False, target_weights=None, eval_states=None,
           pair_export=None, overlap_only=False,
           fold_core=True, integrals="ri", aux_basis="hummr", monomer=None, frag_name="acene", sectors=None,
           fragments=None, ri_cache_dir="ri_cache", density_spill_dir="dens_spill", density_spill_gb=None, selection_from=None,
           selection_from_mode="use", selection_from_min_overlap=0.9):
    """
    density_spill_dir:     scratch directory for the explicit densities dropped from the in-memory caches of the
                           streamed providers (hummr_dens.streamed SPILL_DIR): read back instead of rebuilt by hummr
                           (the bridge's weak terms need them once per weak spin and term class); the files are
                           removed with their providers; None or False: rebuilt; XR_DENSITY_SPILL_DIR overrides it.
                           The kernel memo of the bridge spills its dropped entries there as well
    density_spill_gb:      the size limit of that spill: GB (None: 100, or XR_DENSITY_SPILL_GB, which overrides it) or
                           "auto" (90 % of the free space of the directory); a number is limited to 90 % of the free
                           space as well, and every write leaves 5 % of it free (hummr_dens.streamed SPILL_LIMIT).
                           Files left by killed runs (dead processes) are removed when the spill is first used
    ri_cache_dir:          the disk cache of the RI integrals (default "ri_cache" in the working directory; a shared
                           directory reuses them across calculations; None or False: no cache).  hummr's RI
                           decomposition b^P_munu of every fragment input (the XR fragment engines, the HCI selection
                           runs, the references; HUMMR_RI_CACHE_DIR, files ri_<hash>.munuP with their .meta check)
                           and the RI factors B[P, p, q] of the XR integrals (get_ints.cached_RI_factors, keyed by
                           geometry, basis sets and orbitals) are computed once and read from there afterwards.  An
                           existing HUMMR_RI_CACHE_DIR in the environment takes precedence.
    fragments:             None (identical fragments: monomer at the origin and displaced by displacement along z, one
                           hummr instance, hummr_input, sectors, frag_name) or two different fragments
                           [{"name": ..., "hummr_input": ..., "atoms": [(symbol, (x, y, z))], "sectors": {chg: [mult]}}]:
                           every fragment has its own hummr input, whose geometry has to be the fragment's place in the
                           dimer (atoms, Angstrom), its own sectors (charges absolute, e.g. Cu+ {+1: [1], 0: [2], +2: [2]}),
                           CI spaces (selected_cfgs / selected_spaces_dir: lists per fragment; hci_epsilon: each selected
                           with the other fragment as environment) and states (states_in/out with a CSF layout per
                           fragment); displacement is only a label (directory names).  Also a rotated copy of the same
                           molecule is such a pair (the staggered dimer).  With the bridge, the corresponding orbitals
                           are pair_rotation.corresponding_rotations_general (different active spaces: weak pairs,
                           unpaired orbitals, strong pairs); not with the glued bridge.  pair_export for different
                           fragments: the pair at its geometry with the states of both fragments as they are (fix them
                           with states_in and max_iter = 0, so that every pair of an N-fragment system uses the same
                           states of a fragment, xr_supersystem.py)
    target_multiplicity, target_charge: of the dimer; the bridge (product states and assembly) for any total spin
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
                           criterion of S2^[n] (see overlap_min_eigval); requires the densities of xr_level 2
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
                           for the orders n of xr_order_final (weak orders, n <= 2; the normal XR evaluation, the overlap
                           truncation and check are skipped).  Implemented for K <= 3 (more pairs above the threshold are
                           refused; bridge_mode "glued" only for K = 1).  The strong pairs are the K largest sigma; with a
                           degenerate pair at the boundary (e.g. K = 2 in Be2, one of the two pi pairs) the result depends
                           on the split within the degenerate pairs (the SVD's choice).  Implies pair_rotation (with
                           selected CI spaces "first", and the selected spaces extended by strong_split.split_closure):
                           hummr is initialized with the sectors needed to split the states by the occupation of the K
                           strong orbitals (strong_split.required_sectors, not part of the XR basis), and the rotated
                           final states are split (strong_split.py; their weights are printed).
                           TODO (automated K choice, also the overlap-screen choice of n2_activation/tools/yh_k.py):
                           take K = 1 when the K = 0 lowest eigenvalue of S2^[2] is below a target-dependent threshold,
                           roughly 0.5 for micro-Hartree and roughly 0.25 for milli-Hartree precision (see
                           overlap_min_eigval).  Not done yet, because it increases the computational cost a lot and has
                           not been tested enough yet.  It would need a restart anyway: the criterion is only known
                           after the K = 0 run, and at the higher K the series might already be converged at a lower
                           order (e.g. at XR[0]), so the order has to be chosen again from the K = 1 series
    bridge_sigma_thresh:   the threshold of bridge_strong="auto".  Be2 (XR[2] vs FCI in results_xr_order_states.tex):
                           XR[2] deviates by more than about 50 uEh below about 3.4 A, where the largest sigma is 0.80
                           (6-31G), 0.91 (cc-pVDZ) and 0.97 (cc-pVTZ); 0.9 takes the bridge from 3.5 A (cc-pVDZ), 4.2 A
                           (cc-pVTZ) and 2.8 A (6-31G) on.
                           Important: increase/tighten the threshold for a small basis!
    overlap_only:          only the overlap check of the final state space, no final energies (returns {} as final
                           energies): K = 0 check_overlap up to overlap_check_order (after the overlap truncation); the
                           bridge the weak overlap series S^[n], n = 0 ... bridge_s_nmax (default 3), without H
    bridge_out:            optional file (.npz) for the order-resolved matrices of the bridge (S, H_weak, H_strong, H_mixed;
                           with bridge_mode "glued" or "both" also S_A, H_A) of the singlet product states of the final
                           states (bridge_assembly.py), with their labels (sector A, i_A, sector B, i_B).  The energies
                           E(n) are real eigenvalues of S_n^-1 H_n of the factorized matrices (bridge_root_following)
    bridge_root_following: True (default): E(n > 0) of the roots whose eigenvectors have the largest weight of the XR[0]
                           target vectors (S_0 metric), not the lowest ones, which an indefinite S^[n] makes spurious
                           (bridge_assembly.bridge_energies); False: the lowest real eigenvalues
    bridge_diagnostics:    True (default): after the bridge energies, the intruder check (warnings) and, only if it warns,
                           the state-space variation (E(n) after dropping 1-2 states of one sector of one fragment, no
                           reoptimization; bridge_assembly.bridge_diagnostics; about a minute for ~1000 product states)
    state_variation:       K = 0 with root_following: True (default): if the intruder check of XR[n] (the other roots within
                           20 mEh with an XR[0] weight above 0.05, or a followed root with a weight below 0.95) warns, the
                           variation of XR[n] after dropping 1-2 states of one sector of one fragment (no reoptimization,
                           get_xr_result_spin_adapt.xr_state_variation; one more build of the XR[n] terms) is printed
    root_following:        K = 0 (plain XR): True (default): XR[n >= 1] (and the leakage metric) are the real roots whose
                           eigenvectors have the largest weight of the XR[0] target vectors of the same state space
                           (the XR[0] of a truncated state space is computed for this), not the lowest ones
                           (excitonic.fci ref_vecs); the lowest roots are printed as well ("final XR[n] energy (lowest
                           root)"); False: the lowest roots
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
                           for XR[2], V_factorized_precontract); default 1e-4 (Cu2+/water 2.50 A K1: order-2 bior V
                           2399 s instead of 2565 s, XR[2] shifted by -0.05 uEh); None: the complete V (Be2 cc-pVTZ: with the factorized V,
                           the lazy rank factor in the order-2 contractions of the weak dimer let them form a 10 GB
                           intermediate)
    bridge_projected:      the weak parts of the bridge without the dense weak-dimer matrices: every sector block of
                           S^(k) and H_w^(m) is projected onto the product states as soon as it is evaluated (no
                           (weak dimension)^2 memory, e.g. Fe2+ 1.80 A K1: 32.8 GB per matrix; bridge_assembly,
                           projected; default; Cu2+/water 2.50 A K1: peak 17.0 -> 7.2 GB, same wall time, energies
                           within 2e-11); False: the dense matrices (identical results up to the summation order)
    bridge_kernel_memo_gb: GB for the memo of hummr's kernel contractions (hummr_dens.streamed, KERNEL_MEMO_BYTES)
                           during the weak terms of the bridge (S, H_weak), emptied afterwards: they are evaluated once
                           per weak spin S_w with the same densities and integrals (Cu2+/water 2.50 A K1: 4414 of 5743
                           kernel calls, 1964 of 2563 s repeated a contraction of an earlier S_w); identical results;
                           0: off.  None (default): from the tiers of the bridge's memory budget B (budget_tiers):
                           a third of the split part and a third of the extra beyond it; the caches of the XR builds
                           of the weak terms get the rest (as apply_memory_budget splits them)
    kernel_memo_gb:        the same memo for all other streamed XR evaluations (solver, final XR[0..2] without the
                           bridge); default off: there the pre-contraction caches already serve the repeats (Cu2+/water
                           2.50 A K0: 8 of 635 kernel calls, 0.2 of 84 s).  XR_KERNEL_MEMO_GB overrides both
    bridge_mixed_memo_gb:  GB for the memo of the hummr contractions of the mixed bridge terms (bridge_mixed.MixedEvaluator
                           memo_bytes): they depend on one fragment's sector pair but are needed for every transition
                           of the other (Cu2+/water 2.50 A K1: 4176 of 5712 batched contractions, 1054 of 1427 s, were
                           repeats); identical results; 0: off; None (default): B/4 (the mixed stage runs after the
                           weak terms' caches are released and splits B itself, see MixedEvaluator);
                           XR_MIXED_MEMO_GB overrides it
    bridge_mixed_open_gb:  GB for the cache of the open layout densities of the mixed terms (MixedEvaluator open_bytes);
                           None (default): B/4.  Fe2+/water 2.50 A K1 at B = 30 GB: the ccaaa open densities reach
                           14 GB, and 1183 of 1822 were rebuilt (1717 s) because they did not fit; identical results;
                           XR_MIXED_OPEN_GB overrides it
    bridge_mixed_held_gb:  GB for the open densities of fragment A kept for its current transition (MixedEvaluator
                           held_bytes; above it they go through the cache above, or are rebuilt for every transition
                           of B); None (default): B/8; XR_MIXED_HELD_GB overrides it
    workers:               forked worker processes (bridge_parallel) of the XR matrix builds: the dimer terms of get_xr_H
                           (K = 0, and in every iteration of the state optimization) and the bridge stages (weak and
                           mixed terms); the transitions of fragment 0 are shared among them, the cache limits divided
                           by the number of workers; None (default): XR_WORKERS (or XR_BRIDGE_WORKERS) or 1 (serial)
    worker_threads:        OpenMP/MKL threads of each worker; None: XR_WORKER_THREADS (or XR_BRIDGE_WORKER_THREADS) or
                           OMP_NUM_THREADS // workers (Cu2+/water K1: one process is as fast with 8 threads as
                           with 32, so e.g. 4 workers x 8 threads on 32 cores)
    hummr_chain_local_max: hummr's chain contractions (contract_density_sector, the kernel route of the streamed
                           densities, also used without the bridge) with outputs of at most this many entries run their
                           blocks in parallel with one output copy per thread (8 bytes x entries x threads, 64 MB per
                           thread at 2^23), larger ones block by block with the threads inside each block (the old
                           path); sets HUMMR_CHAIN_LOCAL_MAX, which hummr reads once per process (at the first chain
                           contraction).  None (default): HUMMR_CHAIN_LOCAL_MAX if set in the environment, else 2^23;
                           0: off (the old path for all).  Reduced Cu2+/water 2.00 A K1, 16 threads: contract_density_sector
                           277 -> 104 s, wall 12:29 -> 9:59 at 2^22, the same peak memory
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
    hci_options:           extra keywords of the CI block of every selection run, e.g. {"EpsilonGen": 3e-4}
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
                           geometries of a scan (as they are, without any check of the orbitals; see selection_from)
    selection_from:        (with hci_epsilon) the selection directory of another, slightly distorted molecule (a
                           selection_dir of an earlier run; different fragments: a list per fragment, None entries
                           select as usual): its spaces are mapped onto the active orbitals of this run by their overlap
                           C_other^T S_AO C (the AO overlap at this geometry; hummr_dens.space_selection.
                           spaces_from_other) and the CFGs relabelled; if an orbital has no partner with |overlap| >=
                           selection_from_min_overlap (orbitals that mix under the distortion, other active space) or
                           the directory lacks the orbitals (selections before 2026-11-27), the spaces are selected as
                           usual.  Needs the same atoms (order, frame), basis and active space.  Sectors missing in it are
                           selected as usual.
    selection_from_mode:   "use" (default): the mapped spaces are taken as they are (no selection runs); "seed": the
                           selection of this molecule starts from them (a superset of the mapped space)
    selection_from_min_overlap: see selection_from
    selection_seed:        (different fragments with hci_epsilon) "auto": if both fragments are the same molecule (the same
                           elements in the same order, e.g. two crystal sites), the selection of the second one starts
                           every sector from the union of the first (space_selection.select_spaces seed_spaces), which
                           saves most of its selection iterations and gives a space at least as good; False: independent
    selection_seed_sectors: (default False) the first selection run of every sector starts from the CFGs of the sectors
                           selected before it (same electron count directly, +-1 electron by single removals /
                           additions; select_spaces seed_sectors).  NOTE: this gives significantly bigger selected
                           spaces (the seeds are kept and the ionized / attached CFGs are many; ions 2.6 - 3.4x the CSFs
                           at eps 1e-3), and correspondingly more expensive densities and XR terms; a seeded sector need
                           not contain the CFGs of its own selection either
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
                           get_xr_result_spin_adapt.resolve_memory_budget; split in tiers (budget_tiers): up to 20 GB
                           all caches as before, the next 8 GB hummr's per-call limit, then all caches up to 40 GB, the
                           rest to the pre-contraction caches, the explicit densities in RAM (beyond: file-backed,
                           hummr_dens/explicit_store.py) and the bridge's kernel memo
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
                           (the earlier steps adaptively looser, see state_solver_csf.DAV_TOL_ADAPT)
                           The actual convergence is much better than these thresholds: the Ritz energies err only
                           quadratically in the residual, and a state-space change of weight w moves the energies by
                           about w times the (small) coupling to the new states.  Naphthalene dimer (4 roots), against
                           davidson_tol 1e-5: 1e-4 -> <= 0.2 uEh, 3e-4 -> <= 1.5 uEh; space_conv_thresh 1e-6 -> 1e-5 no
                           change at all (2026-11-30)
    sector_drop_thresh:    Davidson sweeps: from the second sweep on, a (charge, multiplicity) sector of a fragment with a
                           weight below this in its (perturbed) reduced density matrix is dropped for good (its states and
                           CSF rows; e.g. the quintets of a singlet target); 0: never (see state_solver_csf)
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
                           lowest eigenvalue above about 0.15.  None: no truncation.
                           Note (borylene N2 path, enlarged sectors, 2026-11-30): a lowest eigenvalue of S2^[2] of roughly
                           0.5 and below seems to need the bridge treatment (K = 1) for micro-Hartree precision, and
                           roughly 0.25 is the threshold for milli-Hartree precision (a converged series of the lowest
                           eigenvalue is not enough).  At 0.27 - 0.30, K = 0 XR[1]/XR[2] fell up to 0.76 mEh below FCI
                           although the lowest eigenvalue was converged from order 2 to 3 (7 singlet a 0.297 -> 0.284, 7 triplet a 0.267 -> 0.266), and
                           neither larger state spaces (filter 1e-13, 2.5x the product states) nor more sectors (all
                           charges -3 ... 3) changed it, while K = 1 did (7 singlet a triplet XR[2] -576 -> +2.5 uEh,
                           7 triplet a -758 -> +2.2); the accurate TS2_3 a has 0.64 (+1.2 uEh).  Around 0.4 the K = 0
                           error is smaller but still tens of uEh: 3 a and TS3_4 a (0.425, 0.427) -74.5 / -72.7 uEh,
                           with K = 1 +2.1 / +2.2 uEh.  The truncation here does not cure this (nothing is removed
                           above overlap_min_eigval).  See the TODO in bridge_strong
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
    if ri_cache_dir:
        # (inherited by the hummr subprocesses, read by the in-process hummr engines and get_ints.cached_RI_factors)
        os.environ.setdefault("HUMMR_RI_CACHE_DIR", os.path.abspath(ri_cache_dir))
    import bridge_parallel
    if workers is not None or worker_threads is not None:
        bridge_parallel.set_workers(workers if workers is not None else bridge_parallel.workers(), worker_threads)
    print(f"XR parallelism: {bridge_parallel.workers()} workers x {bridge_parallel.threads_per_worker()} threads "
          f"(the XR matrix builds; hummr CASCI and densities with OMP_NUM_THREADS)", flush=True)
    if hummr_chain_local_max is not None or "HUMMR_CHAIN_LOCAL_MAX" not in os.environ:
        os.environ["HUMMR_CHAIN_LOCAL_MAX"] = str(int(1 << 23 if hummr_chain_local_max is None else hummr_chain_local_max))
    print(f"hummr chain contractions: thread-local outputs up to {os.environ['HUMMR_CHAIN_LOCAL_MAX']} entries", flush=True)
    import hummr_dens.streamed as streamed_module
    streamed_module.TRANSFORM_CHUNKS = transform_chunks
    if os.environ.get("XR_DENSITY_SPILL_DIR") is None:
        streamed_module.set_density_spill(density_spill_dir or None)
    if os.environ.get("XR_DENSITY_SPILL_GB") is None:
        streamed_module.set_density_spill(streamed_module.SPILL_DIR,
                                          streamed_module.SPILL_DEFAULT_GB if density_spill_gb is None else density_spill_gb)
    import state_window
    state_window.configure(state_chunks)
    memo_env = os.environ.get("XR_KERNEL_MEMO_GB")
    memo_bytes = (lambda gb: float(memo_env) * 1e9) if memo_env is not None else (lambda gb: float(gb or 0) * 1e9)
    streamed_module.set_kernel_memo_limit(memo_bytes(kernel_memo_gb))
    tensornet.initialize_timer()
    tensornet.tensorly_backend.initialize_timer()

    if eval_states is None:
        eval_states = target_state
    n_frag = 2
    from qode.atoms.elements import atomic_number
    # the fragments: identical (fragments None: the monomer at the origin and displaced, one hummr instance) or two
    # different ones (each its own hummr input, whose geometry is the fragment's place in the dimer, sectors and states)
    hetero = fragments is not None
    if hetero:
        if len(fragments) != 2:
            raise ValueError("fragments: exactly two fragments")
        frag_names = [str(f["name"]) for f in fragments]
        if frag_names[0] == frag_names[1]:
            raise ValueError("fragments: the two fragments need different names")
        frag_inputs = [os.path.abspath(f["hummr_input"]) for f in fragments]
        frag_atoms = [[(s, tuple(float(x) for x in r)) for s, r in f["atoms"]] for f in fragments]
        frag_sectors = [{int(c): list(m) for c, m in f["sectors"].items()} for f in fragments]
        if bridge_mode != "factorized":
            raise NotImplementedError("the glued bridge (option A) for different fragments")
    else:
        if sectors is None:
            sectors = {0: [1, 3], +1: [2], -1: [2]}   # chg: [mult]
        frag_names = [frag_name, frag_name]
        frag_inputs = [hummr_input, hummr_input]
        frag_atoms = [list(monomer), list(monomer)]          # (B displaced in assemble)
        frag_sectors = [sectors, sectors]
    uniq = [0, 1] if hetero else [0]                         # the fragments with a hummr instance of their own
    def assemble(mos, cores, actives=None, disp=None):
        """the fragments with the MO coefficients mos[m], the frozen core MOs cores[m] (empty for all-electron inputs;
        projected out of the valence in get_ints) and the active MOs actives[m] (the orbitals kept by get_ints
        fold_core; default all non-core); identical fragments: B displaced along z by disp (default: displacement) or
        by the vector disp"""
        frags = []
        for m in range(n_frag):
            Be = empty()
            if hetero:
                # (disp: fragment B shifted by the vector disp, or along z by disp; the isolated monomers of the pair
                #  export)
                shift = np.zeros(3) if disp is None or m == 0 else \
                        np.asarray([0.0, 0.0, disp] if np.ndim(disp) == 0 else disp, dtype=float)
                Be.atoms = [[s, [float(r[0]) + shift[0], float(r[1]) + shift[1], float(r[2]) + shift[2]]] for s, r in frag_atoms[m]]
            else:
                shift = np.asarray([0.0, 0.0, displacement if disp is None else disp] if np.ndim(disp) == 0 else disp, dtype=float)
                Be.atoms = [[s, [float(r[0]) + m * shift[0], float(r[1]) + m * shift[1], float(r[2]) + m * shift[2]]]
                            for s, r in monomer]
            Be.charge = 0
            Be.n_elec_ref = sum(atomic_number(s) for s, _ in frag_atoms[m])
            Be.basis = empty()
            Be.basis.n_spatial_orb = mos[m].shape[1]
            Be.basis.AOcode = basis
            Be.basis.core = list(cores[m])
            Be.basis.MOcoeffs = mos[m]
            if actives is not None:
                Be.basis.active = list(actives[m])
            frags.append(Be)
        return frags
    # the core projection (get_ints.direct_CoreProj) alone does not retain the orthonormality of the valence orbitals
    # within a fragment, which get_ints restores by default (orthonormalize_valence=True, Loewdin within each fragment)
    project_core = True
    # charges of the sectors of every fragment, in the order 0, +1, -1, +2, -2, ...
    monomer_charges = [sorted(frag_sectors[f], key=lambda c: (abs(c), -c)) for f in range(n_frag)]

    #########
    # initial MOs and states
    #########

    dens_builder = DensBackend("hummr")
    roots_f = [{chg: {mult: (n_pool_roots if pool == "roots" else n_init_states) for mult in mults}
                for chg, mults in frag_sectors[f].items()} for f in range(n_frag)]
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
    # (per fragment: different fragments take lists of the selected CFGs / the directories of their selection)
    per_frag = lambda x: (list(x) if hetero else [x, x]) if x is not None else [None, None]
    sel_cfgs, sel_dirs = per_frag(selected_cfgs), per_frag(selected_spaces_dir)
    # the corresponding orbitals of the orbitals of the hummr inputs, before anything else (needed for
    # bridge_strong="auto" and pair_rotation="first"): the active blocks of the core-projected overlap
    from pair_rotation import corresponding_rotations_general, paired_overlap, orbital_file, read_orbitals
    early = None
    if bridge_strong == "auto" or pair_rotation == "first" or (bridge_strong and (selected_run or hetero)):
        from pair_rotation import orbital_file, read_orbitals
        from hummr_dens.pybind_interface import frozen_core_from_input
        from qode.math.tensornet import raw
        mo_scf = [read_orbitals(orbital_file(frag_inputs[f])) for f in range(n_frag)]
        core_act_in = [frozen_core_from_input(frag_inputs[f], mo_scf[f].shape[1])[:2] for f in range(n_frag)]
        # (the active MOs passed as in the production integrals: get_ints Loewdin-orthonormalizes the projected active
        #  orbitals among themselves, so the default "all non-core active" would give corresponding orbitals of a
        #  different (jointly orthonormalized) active space, an S_AB that is not diagonal in them, and mixed bridge
        #  terms (which assume diag(sigma)) inconsistent with S: Be2 6-31G 2.0 A, n_act 4, deviation 2.6e-3)
        ints_scf = projected_overlap(assemble(mo_scf, [range(c) for c, _ in core_act_in],
                                              [range(c, c + n) for c, n in core_act_in]), timer(), backend="lible")
        (cA, nA), (cB, nB) = core_act_in
        S_val = np.asarray(raw(ints_scf[0].S[0, 1]))[cA:cA + nA, cB:cB + nB]
        ints_scf = None
        sigma_scf = np.sort(np.linalg.svd(S_val, compute_uv=False))
        if bridge_strong == "auto":
            bridge_strong = int((sigma_scf > bridge_sigma_thresh).sum())
            print(f"bridge_strong auto: {bridge_strong} pair(s) with sigma above {bridge_sigma_thresh} (largest sigma "
                  f"{np.array2string(sigma_scf[::-1][:3], precision=4)})")
            if bridge_strong > 3:
                raise NotImplementedError(f"{bridge_strong} corresponding-orbital pairs have sigma above {bridge_sigma_thresh}; "
                                          "the bridge is implemented for up to three strong pairs (bridge_strong <= 3 or a "
                                          "larger bridge_sigma_thresh)")
        early = (mo_scf, [c for c, _ in core_act_in], S_val) + tuple(corresponding_rotations_general(S_val, bridge_strong))
    if bridge_strong > 0 and leakage_metric_order is not None:
        raise ValueError("the bridge replaces the final evaluation; leakage_metric_order is not used with it")
    if bridge_strong > 0 and not pair_rotation:
        pair_rotation = "first" if (selected_run or hetero) else True
    if hetero and pair_rotation and pair_rotation != "first":
        raise NotImplementedError('pair_rotation for different fragments: only "first"')
    if bridge_strong > 0 and leakage_pair_slots is not True:
        # the bridge always evaluates the overlap-connected free density slots in the pair basis
        print(f"bridge_strong = {bridge_strong}: leakage_pair_slots {leakage_pair_slots!r} -> True")
        leakage_pair_slots = True
    if selected_run and pair_rotation and pair_rotation != "first":
        raise ValueError('pair_rotation with selected CI spaces requires pair_rotation="first"')
    frag_mos = None     # (with pair_rotation="first") the MO coefficients of every fragment in its corresponding orbitals
    hummr_input_B = None
    if pair_rotation == "first":
        from pair_rotation import rotated_mo_coeffs, rotated_input, mirror_deviation
        mo_scf, n_core_in, S_val, R_A, R_B, sigma = early
        frag_mos = [rotated_mo_coeffs(mo_scf[f], n_core_in[f], R) for f, R in enumerate((R_A, R_B))]
        if hetero:
            rot_dir = f"rotated_{frag_names[0]}_{frag_names[1]}_{displacement}"
            frag_inputs = [rotated_input(frag_inputs[f], frag_mos[f], rot_dir, frag_names[f]) for f in range(n_frag)]
            print(f"pair rotation (first): sigma = {np.array2string(sigma[::-1], precision=4)} (strongest first), active "
                  f"orbitals {S_val.shape}, rotated inputs {frag_inputs}")
        else:
            rot_dir = f"rotated_{os.path.splitext(os.path.basename(hummr_input))[0]}_{displacement}"
            hummr_input_B = rotated_input(hummr_input, frag_mos[1], rot_dir, "B")
            hummr_input = rotated_input(hummr_input, frag_mos[0], rot_dir, "A")
            frag_inputs = [hummr_input, hummr_input]
            print(f"pair rotation (first): sigma = {np.array2string(sigma[::-1], precision=4)} (strongest first), "
                  f"B's orbitals the mirror images of A's up to signs within {mirror_deviation(S_val, R_A, R_B):.1e}; "
                  f"rotated input {hummr_input}")
    for f in uniq:
        if sel_cfgs[f] is None and sel_dirs[f] is not None:
            sel_cfgs[f] = read_spaces(sel_dirs[f], frag_sectors[f])
            print(f"selected CFGs per sector of {frag_names[f]} (read from {sel_dirs[f]}):",
                  {chg: {mult: len(cfgs) for mult, cfgs in by_mult.items()} for chg, by_mult in sel_cfgs[f].items()})
    if hci_epsilon is True:
        hci_epsilon = HCI_EPSILON_HUMMR
    if selection_from is not None and hci_epsilon is None:
        raise ValueError("selection_from needs hci_epsilon (the sectors it does not cover are selected)")
    if selection_from_mode not in ("use", "seed"):
        raise ValueError(f"selection_from_mode {selection_from_mode!r} (use or seed)")
    if hetero and isinstance(selection_from, (str, os.PathLike)):
        raise ValueError("selection_from for different fragments: a list with one directory (or None) per fragment")
    sel_from = per_frag(selection_from)
    for f in uniq:
        if sel_cfgs[f] is None and hci_epsilon is not None:
            # identical fragments: the unique fragment (in the frame of its hummr input) occurs at z = 0 and at
            # z = displacement, its environment is the other one; different fragments: the other fragment as it is
            # (no partial charges)
            if hetero:
                environments = [[{"atoms": list(frag_atoms[1 - f]), "partial_charges": None}]]
            else:
                environments = [[{"atoms": [(s, (float(r[0]), float(r[1]), float(r[2]) + sgn * displacement)) for s, r in monomer],
                                  "partial_charges": None}] for sgn in (+1, -1)]
            n_roots = {chg: {mult: selection_roots for mult in mults} for chg, mults in frag_sectors[f].items()}
            stem = os.path.splitext(os.path.basename(frag_inputs[f]))[0]
            scratch = (selection_dir if not hetero else (None if selection_dir is None else f"{selection_dir}_{frag_names[f]}")) \
                or f"selection_{stem}_{hci_epsilon:.0e}_{displacement}"
            seed_spaces = None
            if (hetero and f == 1 and selection_seed == "auto" and sel_cfgs[0] is not None
                    and [a[0] for a in frag_atoms[0]] == [a[0] for a in frag_atoms[1]]):
                seed_spaces = sel_cfgs[0]
                print(f"selection of {frag_names[1]} seeded with the selected spaces of {frag_names[0]} (same molecule)")
            given = None
            if sel_from[f] is not None:
                # the spaces of a similar molecule, mapped onto the active orbitals of this one
                from hummr_dens.space_selection import spaces_from_other
                from qode.atoms.integrals.external_engines.pybind_lible_ints import pli, lible_basis_name
                S_ao = np.asarray(pli.overlap_and_kinetic([(s, float(r[0]), float(r[1]), float(r[2]), False)
                                                           for s, r in frag_atoms[f]], lible_basis_name(basis))[0])
                given, report = spaces_from_other(sel_from[f], frag_inputs[f], S_ao, frag_sectors[f],
                                                  min_overlap=selection_from_min_overlap)
                print(f"selection of {frag_names[f]} from {sel_from[f]}: {report}"
                      + ("" if given is not None else ": selected as usual"), flush=True)
            sel_cfgs[f] = select_spaces(frag_inputs[f], frag_sectors[f], n_roots, hci_epsilon, environments,
                                        seed_spaces=seed_spaces, field_strength=field_strength, scratch_dir=scratch, include_fields=True,
                                        field_axes=os.environ.get("XR_FIELD_AXES", "xyz"),
                                        field_signs=tuple(+1 if c == "+" else -1 for c in os.environ.get("XR_FIELD_SIGNS", "+-")),
                                        seed_sectors=selection_seed_sectors, given_cfgs=given, given_mode=selection_from_mode,
                                        hci_options=hci_options)
            print(f"selected CFGs per sector of {frag_names[f]}:",
                  {chg: {mult: len(cfgs) for mult, cfgs in by_mult.items()} for chg, by_mult in sel_cfgs[f].items()})
    if not hetero:
        sel_cfgs[1] = sel_cfgs[0]
    use_hci = [sel_cfgs[f] is not None and selected_engine == "hci" for f in range(n_frag)]
    for f in range(n_frag):
        if use_hci[f]:
            # at most as many roots as the selected space has CSFs
            roots_f[f] = {chg: {mult: min(n, n_csfs(sel_cfgs[f][chg][mult], mult)) for mult, n in by_mult.items()}
                          for chg, by_mult in roots_f[f].items()}
    from hummr_dens.pybind_interface import frozen_core_from_input
    from math import comb
    def weyl(n_orb, n_el, mult):
        """the number of CSFs of n_el electrons in n_orb orbitals with the multiplicity mult (Weyl)"""
        S2 = mult - 1
        if n_el < 0 or n_el > 2 * n_orb or (n_el - S2) % 2 or S2 > n_el:
            return 0
        a, b = (n_el - S2) // 2, (n_el + S2) // 2 + 1
        return mult * comb(n_orb + 1, a) * comb(n_orb + 1, b) // (n_orb + 1)
    for f in range(n_frag):
        if not use_hci[f]:
            # complete spaces: at most as many roots as CSFs (e.g. H- in two orbitals: 3 singlets)
            n_mo_f = read_orbitals(orbital_file(frag_inputs[f])).shape[1]
            n_core_f, n_act_in_f = frozen_core_from_input(frag_inputs[f], n_mo_f)[:2]
            n_val0 = sum(atomic_number(s) for s, _ in frag_atoms[f]) - 2 * n_core_f
            empty_secs = [(chg, mult) for chg, by_mult in roots_f[f].items() for mult in by_mult
                          if weyl(n_act_in_f, n_val0 - chg, mult) == 0]
            if empty_secs:
                print(f"fragment {frag_names[f]}: sectors without CSFs in the active space dropped: {empty_secs}")
                frag_sectors[f] = {chg: [m for m in ms if (chg, m) not in empty_secs] for chg, ms in frag_sectors[f].items()}
                frag_sectors[f] = {chg: ms for chg, ms in frag_sectors[f].items() if ms}
                monomer_charges[f] = sorted(frag_sectors[f], key=lambda c: (abs(c), -c))
            roots_f[f] = {chg: {mult: min(n, weyl(n_act_in_f, n_val0 - chg, mult)) for mult, n in by_mult.items()
                                if weyl(n_act_in_f, n_val0 - chg, mult) > 0}
                          for chg, by_mult in roots_f[f].items()}
            roots_f[f] = {chg: by_mult for chg, by_mult in roots_f[f].items() if by_mult}
    roots = roots_f[0]
    split_sectors = [None, None]
    if bridge_strong > 0:
        from strong_split import required_sectors
        for f in range(n_frag):
            if sel_cfgs[f] is None:
                split_sectors[f] = (lambda f: lambda engine: required_sectors(
                    engine, frag_sectors[f], bridge_strong, glue=bridge_out is not None and bridge_mode in ("glued", "both")))(f)
        # (selected spaces: the splitting works in a hummr instance of its own after the optimization, see below)
    xr_level_hummr = max(final_orders + [xr_order_solver] + ([2] if leakage_metric_order is not None else []))
    # states read from a file (states_in, e.g. the pair exports of xr_supersystem): hummr only builds the sector spaces,
    # the initial CI solves are skipped (XR_STATES_IN_SOLVE=1: solved as before)
    skip_solve = None
    if (states_in is not None and max_iter == 0 and frag_mos is None and pool != "roots"
            and os.environ.get("XR_STATES_IN_SOLVE", "0") != "1"):
        import pickle
        with open(states_in, "rb") as fh:
            st_file = pickle.load(fh)["states"]
        covered = [{(chg, mult) for chg, by_mult in st.items() for mult, vecs in by_mult.items() if len(vecs)}
                   for st in st_file]
        covered += [covered[-1]] * (n_frag - len(covered))
        # (identical fragments share one hummr instance: the sectors covered for all of them)
        skip_solve = [covered[f] if hetero else set.intersection(*covered[:n_frag]) for f in uniq]
    init = dens_builder.init_backend([[frag_names[f], frag_inputs[f], roots_f[f], xr_level_hummr,
                                       sel_cfgs[f] if use_hci[f] else None, split_sectors[f]] for f in uniq],
                                     skip_solve=skip_solve)
    memory_report("after the initial solves", trim=True)
    mo_coeffs_f = [init[0][0], init[-1][0]]
    hummr_states_f = [init[0][1], init[-1][1]]
    mo_coeffs = mo_coeffs_f[0]
    for f in uniq:
        if frag_mos is not None and np.abs(mo_coeffs_f[f] - frag_mos[f]).max() > 1e-12:
            raise RuntimeError("pair_rotation first: hummr did not keep the rotated orbitals of its input (MaxIter 0?)")
    csf_indices_f = [None, None]
    for f in uniq:
        if sel_cfgs[f] is not None and not use_hci[f]:
            csf_indices_f[f] = selected_csf_indices(dens_builder.csf_layout(frag_names[f]), sel_cfgs[f])
            hummr_states_f[f] = {chg: {mult: project_states(vecs, csf_indices_f[f][chg][mult], len(vecs))
                                       for mult, vecs in mult_dict.items()} for chg, mult_dict in hummr_states_f[f].items()}
            print(f"selected CSFs per sector of {frag_names[f]}:",
                  {chg: {mult: len(idx) for mult, idx in mult_dict.items()} for chg, mult_dict in csf_indices_f[f].items()})
    if not hetero:
        csf_indices_f[1] = csf_indices_f[0]
    selected_cfgs = sel_cfgs[0]          # (identical fragments: the selected spaces of both)
    any_selected = any(c is not None for c in sel_cfgs)

    states_per_frag = list(hummr_states_f)
    if frag_mos is not None and not hetero:
        # fragment B: the roots of hummr in B's corresponding orbitals (same CI spaces, the same CSF layout), as the
        # initial states (A's roots are eigenstates in A's orbitals only); this hummr instance is dropped afterwards
        from hummr_dens.pybind_interface import HummrXRFragment
        frag_B = HummrXRFragment(xr_level=0)
        frag_B.initialize(hummr_input_B)
        if use_hci[0]:
            frag_B.set_selected_cfgs({chg: {mult: cfgs for mult, cfgs in by_mult.items() if chg in roots and mult in roots[chg]}
                                      for chg, by_mult in selected_cfgs.items() if chg in roots})
        states_B = frag_B.get_states(roots if use_hci[0] else frag_B.with_intermediate_sectors(roots))
        if csf_indices_f[0] is not None:
            states_B = {chg: {mult: project_states(vecs, csf_indices_f[0][chg][mult], len(vecs)) for mult, vecs in by_mult.items()}
                        for chg, by_mult in states_B.items() if chg in csf_indices_f[0]}
        layout_A, layout_B = dens_builder.csf_layout(frag_name), frag_B.csf_layout()
        if any(layout_A[chg][mult] != layout_B[chg][mult] for chg in roots for mult in roots[chg]):
            raise RuntimeError("pair_rotation first: the CSF layouts of the hummr instances of A and B differ")
        states_per_frag = [hummr_states_f[0], {chg: {mult: states_B[chg][mult] for mult in by_mult} for chg, by_mult in roots.items()}]
        frag_B = states_B = None
    states = [{chg: {mult: [np.array(vec) for vec in vecs[:n_init_states]] for mult, vecs in mult_dict.items()}
               for chg, mult_dict in st.items()} for st in states_per_frag]
    def layouts():
        """the CSF layout of every fragment's space (one for identical fragments)"""
        return [dens_builder.csf_layout(frag_names[f]) for f in range(n_frag)] if hetero else dens_builder.csf_layout(frag_name)
    if states_in is not None:
        read_states, info = load_states(states_in, layouts())
        for frag in range(n_frag):
            for chg, by_mult in read_states[frag].items():
                for mult, vecs in by_mult.items():
                    if chg in states[frag] and mult in states[frag][chg]:
                        states[frag][chg][mult] = vecs
        print(f"initial states read from {states_in} ({info}):", [count_states(states[frag]) for frag in range(n_frag)])
        if skip_solve:
            no_states = [(frag, chg, mult) for frag in range(n_frag) for chg, by_mult in states[frag].items()
                         for mult, vecs in by_mult.items() if len(vecs) == 0]
            if no_states:
                raise RuntimeError(f"states_in without the initial solves: no states for {no_states} in {states_in} "
                                   "(XR_STATES_IN_SOLVE=1 solves them)")
    if pool == "roots":
        additional_states = [{chg: {mult: [np.array(vec) for vec in vecs[n_init_states:]] for mult, vecs in mult_dict.items()}
                              for chg, mult_dict in st.items()} for st in states_per_frag]
    elif pool == "csf":
        additional_states = [unit_vector_pool(states[frag], n_passes=n_csf_passes, csf_indices=csf_indices_f[frag]) for frag in range(n_frag)]
    else:
        additional_states = [{} for _ in range(n_frag)]

    #########
    # "Assemble" the supersystem for the displaced fragments and get integrals
    #########

    hummr_f = [dens_builder.engine.fragments[frag_names[f]] for f in range(n_frag)]
    for f in uniq:
        # (hummr counts the electrons of the sector of charge c as NEl - c, XR as the neutral count minus c: the sector
        #  charges are absolute only for a neutral input)
        if hummr_f[f]._input_charge != 0:
            raise ValueError(f"{frag_inputs[f]}: the fragment input has to be the neutral fragment (Charge 0, NEl of the "
                             "neutral fragment); the sector charges are absolute")
    for f in uniq:
        hummr_f[f].fold_core = fold_core    # active-space densities without the frozen-core embedding (get_ints fold_core)
    hummr_main = hummr_f[0]
    BeN = assemble(frag_mos or mo_coeffs_f, [dens_builder.frozen_core(frag_names[f]) for f in range(n_frag)],
                   [range(hummr_f[f].n_core, hummr_f[f].n_core + hummr_f[f].n_act) for f in range(n_frag)])
    # the basis (and auxiliary basis) of the integrals has to be the one of the hummr input of every fragment (identical
    # fragments: B its own rotated input with pair_rotation="first", otherwise A's); hummr is initialized from these
    # files only
    from hummr_dens.pybind_interface import check_basis_consistency, hummr_basis_info
    if integrals == "ri" and aux_basis == "hummr":
        aux_basis = hummr_basis_info(frag_inputs[0])["aux_basis"]
        if aux_basis in (None, "auto"):
            raise ValueError(f'integrals="ri" with aux_basis="hummr" requires an explicit AuxBasis in {frag_inputs[0]}')
    check_basis_consistency(BeN, frag_inputs if hetero else [hummr_input, hummr_input_B or hummr_input],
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
        budget = memory_budget if isinstance(memory_budget, (int, float)) else None
        return EmbeddedHamiltonian(frag, ints, dens, hummr_f[frag], monomer_charges,
                                   H1[1 - frag], target_multiplicity=target_multiplicity, memory_budget=budget)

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

    def release_work(frag):
        """frees the work data of fragment frag's hummr engine (intermediate spaces, op lists, density engines; rebuilt
        on demand) and returns the freed heap to the system (malloc_trim); not for identical fragments, which share one
        instance.  XR_RELEASE_WORK=0: kept (the old behavior)"""
        if hummr_f[frag] is hummr_f[1 - frag] or os.environ.get("XR_RELEASE_WORK", "1") == "0":
            return
        release = getattr(hummr_f[frag]._engine, "release_work_data", None)
        if release is None:
            return
        t0 = time.time()
        freed = release(True)
        print(f"released the hummr work data of fragment {frag}: {freed / 1e9:.2f} GB in {time.time() - t0:.1f} s",
              flush=True)

    def build_dens(frag, frag_states, xr_level=xr_order_solver, bra_states=None):
        # (identical fragments share the hummr instance)
        return build_frag_densities(dens_builder, frag_names[frag], frag_states, xr_level, BeN[frag].n_elec_ref, bra_states=bra_states,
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
                                 davidson_max_size=davidson_max_size, sector_drop_thresh=sector_drop_thresh,
                                 release_work=release_work)
        return result, state_weights

    (energies, reduced_energies, states), weights = solve_states(states, dens_filter_thresh_solver, max_iter, additional_states)

    #########
    # Final evaluation in the optimized state space
    #########

    # (for several final XR orders, e.g. [1, 2], with the same optimized states; the densities are built once
    #  for the highest order, since they contain all lower ones)
    print("final state space:", [count_states(states[frag]) for frag in range(n_frag)])
    if states_out is not None:
        save_states(states_out, states, layouts(), displacement=displacement, basis=basis,
                    hummr_input=frag_inputs if hetero else hummr_input)
        print(f"final states written to {states_out}")
    from pair_rotation import valence_overlap
    # per fragment: the active orbitals and their offset in the integrals (0 with fold_core)
    n_act_f = [hummr_f[f].n_act for f in range(n_frag)]
    n_core_x_f = [hummr_f[f].xr_n_core for f in range(n_frag)]
    if pair_rotation == "first":
        dev = np.abs(valence_overlap(ints, (0, 1), n_core_x_f, n_act_f)
                     - paired_overlap(sigma, n_act_f[0], n_act_f[1], bridge_strong)).max()
        print(f"pair rotation (first): max deviation of S_AB from the paired sigma {dev:.1e}")
    elif pair_rotation:
        from pair_rotation import corresponding_rotations, rotated_mo_coeffs, StateRotation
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
    if bridge_strong > 0:
        from strong_split import StrongSplit
        bridge_states = states
        bridge_names = list(frag_names)
        hummr_b = list(hummr_f)          # the hummr instances of the splitting and the weak parts (per fragment)
        for f in uniq:
            if sel_cfgs[f] is None:
                continue
            # selected spaces: the weak parts need the strong-empty CFGs reached from the CFGs the optimized states
            # populate (above bridge_closure_thresh); they get a hummr instance of their own in the selected spaces
            # extended by them, into which the states are mapped exactly, so that the spaces of the optimization and of
            # the final XR evaluation stay the selected ones
            from strong_split import state_closure
            from state_solver_csf import map_states
            layout = dens_builder.csf_layout(frag_names[f])
            users = [g for g in range(n_frag) if frag_names[g] == frag_names[f]]      # (identical fragments: both)
            weak_cfgs = state_closure([states[g] for g in users], layout, bridge_strong, bridge_closure_thresh)
            print(f"splitting closure of {frag_names[f]} from the optimized states (weights above {bridge_closure_thresh:.0e}), "
                  "CFGs per sector (selected before):", {chg: {mult: f"{len(cfgs)} ({len(layout.get(chg, {}).get(mult, []))})"
                                                               for mult, cfgs in by_mult.items()}
                                                         for chg, by_mult in sorted(weak_cfgs.items())})
            name_w = frag_names[f] + "_weak"
            dens_builder.add_fragment([name_w, frag_inputs[f], {chg: {mult: 1 for mult in by_mult} for chg, by_mult in weak_cfgs.items()},
                                       2, weak_cfgs])
            weak_layout = dens_builder.csf_layout(name_w)
            bridge_states = list(bridge_states)
            for g in users:
                bridge_states[g] = map_states(states[g], layout, weak_layout)
                bridge_names[g] = name_w
                hummr_b[g] = dens_builder.engine.fragments[name_w]
            hummr_b[f].fold_core = fold_core
        splitters = [StrongSplit(hummr_b[f], range(n_act_f[f] - bridge_strong, n_act_f[f]), selected=sel_cfgs[f] is not None)
                     for f in range(n_frag)]
        splitter = splitters[0]
        # {(chg, mult): {path: (sector, weak parts (n_states, dim))}} per fragment (the input of the bridge densities)
        split_states = [{(chg, mult): splitters[frag](chg, mult, vecs) for chg, by_mult in bridge_states[frag].items()
                         for mult, vecs in by_mult.items() if len(vecs)} for frag in range(n_frag)]
        for frag in range(n_frag):
            for (chg, mult), parts in sorted(split_states[frag].items()):
                w = {path: oe.contract("ij,ij->i", chi, chi) for path, (_, chi) in parts.items()}
                total = sum(w.values())
                vacant = [path for path in w if all(occ == 0 for _, occ, _ in path)]
                i = int(np.argmin(w[vacant[0]])) if vacant else 0   # the state with the largest weight on the strong orbitals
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
        # the bridge's memory budget B (the stages run one after the other, each within B): in the weak terms a
        # third for the kernel memo (bridge_kernel_memo_gb) and the rest for the caches of the XR builds; the mixed
        # terms split B themselves (MixedEvaluator)
        # (tiers, get_xr_result_spin_adapt.budget_tiers: the per-call limit of hummr first, then the split part, of
        #  which the memo gets a third, then the extra, half to the memo and half to the pre-contraction caches)
        from get_xr_result_spin_adapt import resolve_memory_budget, budget_tiers, TieredBudget
        fb = int(np.argmax([hummr_b[f].xr_n_mo for f in range(n_frag)]))
        budget = resolve_memory_budget(memory_budget, hummr_b[fb].xr_n_mo, n_act_f[fb], 2, weak_bases[fb].states())
        tiers = budget_tiers(budget)
        bridge_memo = memo_bytes(bridge_kernel_memo_gb) if (bridge_kernel_memo_gb is not None or memo_env is not None) \
            else tiers["prop"] / 3 + tiers["extra"] / 3
        bridge_memo = max(bridge_memo, memo_bytes(kernel_memo_gb))
        weak_prop = max(tiers["prop"] + tiers["extra"] - bridge_memo, tiers["prop"] / 4)
        weak_budget = TieredBudget(tiers["ket"], min(weak_prop, 2 / 3 * tiers["prop"]),
                                   max(weak_prop - 2 / 3 * tiers["prop"], 0.0))
        ket_txt = f"{tiers['ket'] / 1e9:.2f} GB" if tiers["ket"] else "of its density cache"
        print(f"bridge memory budget {budget / 1e9:.2f} GB: hummr per-call limit {ket_txt}, "
              f"kernel memo {bridge_memo / 1e9:.2f} GB, caches of the weak XR builds "
              f"{(weak_budget - tiers['ket']) / 1e9:.2f} GB (of them extra for the pre-contraction caches and the "
              f"explicit densities {weak_budget.tiers['extra'] / 1e9:.2f} GB); the mixed terms split the whole budget", flush=True)

        def weak_densities(frag, xr_level):
            return build_frag_densities(dens_builder, bridge_names[frag], weak_bases[frag].states(), xr_level, BeN[frag].n_elec_ref,
                                        streamed=streamed, memory_budget=weak_budget)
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
        if bridge_mode in ("glued", "both") and (target_multiplicity != 1 or target_charge != 0):
            raise NotImplementedError("the glued bridge (option A) is implemented for the neutral singlet")
        nmax_b = max(final_orders)
        if nmax_b > 2:
            raise NotImplementedError(f"the bridge is implemented up to the weak order 2, not {nmax_b}")
        from bridge_assembly import BridgeAssembly, product_states
        products = product_states(states, target_multiplicity, target_charge)
        print(f"bridge: {len(products)} product states of multiplicity {target_multiplicity}, charge {target_charge:+d}")
        from bridge_assembly import add_extra_densities, GluedAssembly
        # per fragment: the strong MOs (the last K active orbitals) and the active electrons of the neutral fragment
        strong_mos = [[n_core_x_f[f] + n_act_f[f] - bridge_strong + i for i in range(bridge_strong)] for f in range(n_frag)]
        n_val_f = [hummr_b[f]._n_act_elec + hummr_b[f]._input_charge for f in range(n_frag)]
        out = {}
        if bridge_mode in ("factorized", "both"):
            from bridge_assembly import active_integrals
            from bridge_mixed import WeakOperators, MixedEvaluator
            weak_dens = [add_extra_densities(hummr_b[frag], weak_bases[frag], weak_densities(frag, 2)) for frag in range(n_frag)]
            if overlap_only:
                t_s = time.time()
                s_max = 3 if bridge_s_nmax is None else bridge_s_nmax
                s_assembly = BridgeAssembly(split_states, weak_bases, weak_dens, ints, strong_mos, sigma[-bridge_strong:], nmax_b,
                                            n_val_f, pair_slots=leakage_pair_slots, target_mult=target_multiplicity,
                                            s_nmax=max(s_max, nmax_b), projected=bridge_projected)
                S_only = np.array(s_assembly.compute(products, hamiltonian=False, orders=list(range(s_max + 1)))["S"])
                print(f"bridge overlap only, weak orders 0 ... {s_max}: {time.time() - t_s:.1f} s", flush=True)
                from bridge_assembly import bridge_overlap_check
                bridge_overlap_check(S_only, final_orders)
                s_assembly = weak_dens = S_only = None
                dens_builder.finalize_all()
                return [np.real(E) + E_nuc for E in energies], [np.real(E) + E_nuc for E in reduced_energies], {}
            # the order 2 with the overlap restricted to the pairs above bridge_pair_thresh (all of its terms, also
            # the biorthogonalization and sigma of the mixed terms), the orders 0 and 1 exact
            runs = [(ints, sigma, None)] if bridge_pair_thresh is None or nmax_b < 2 else \
                   [(ints, sigma, (0, 1)), (pair_ints(bridge_pair_thresh), np.where(sigma > bridge_pair_thresh, sigma, 0.0), (2,))]
            # the terms without mixed legs of all runs first, then the densities of the weak bases and the cached
            # intermediates of their XR builds are released before the mixed terms (which use neither)
            assemblies = []
            t_weak = time.time()
            streamed_module.set_kernel_memo_limit(bridge_memo)
            for run_ints, run_sigma, orders in runs:
                assembly = BridgeAssembly(split_states, weak_bases, weak_dens, run_ints, strong_mos, sigma[-bridge_strong:], nmax_b,
                                          n_val_f, pair_slots=leakage_pair_slots, v_thresh=bridge_v_thresh,
                                          target_mult=target_multiplicity, s_nmax=bridge_s_nmax,
                                          projected=bridge_projected)
                mats = assembly.compute(products, n_core=n_core_x_f, n_act=n_act_f, orders=orders)
                for name in ("S", "H_weak", "H_strong"):
                    mat = np.array(mats[name])
                    out[name] = mat if name not in out else out[name] + mat
                assembly.weak_dens = mats = None
                assemblies.append((assembly, run_ints, run_sigma, orders))
            if bridge_s_nmax is not None and bridge_s_nmax > nmax_b:
                # the overlap orders nmax_b + 1 ... bridge_s_nmax (S only, exact integrals; diagnostics of the
                # convergence of the weak-overlap series, they do not enter the energies E(n))
                t_s = time.time()
                s_orders = list(range(nmax_b + 1, bridge_s_nmax + 1))
                s_assembly = BridgeAssembly(split_states, weak_bases, weak_dens, ints, strong_mos, sigma[-bridge_strong:], nmax_b,
                                            n_val_f, pair_slots=leakage_pair_slots, target_mult=target_multiplicity,
                                            s_nmax=bridge_s_nmax, projected=bridge_projected)
                out["S"] = out["S"] + np.array(s_assembly.compute(products, hamiltonian=False, orders=s_orders)["S"])
                s_assembly = None
                print(f"bridge overlap, weak orders {s_orders}: {time.time() - t_s:.1f} s", flush=True)
            weak_dens = None
            print(f"TIMING bridge weak terms (S, H_weak, H_strong): {time.time() - t_weak:.1f} s; kernel memo: "
                  f"{streamed_module.kernel_memo_summary()}; {streamed_module.native_summary()}", flush=True)
            streamed_module.clear_kernel_memo()
            streamed_module.set_kernel_memo_limit(memo_bytes(kernel_memo_gb))
            for f in uniq:
                release_xr_caches(hummr_b[f], budget)
            t_mixed = time.time()
            try:
                from hummr_dens import cache_audit
                cache_audit.set_phase("mixed")
            except ImportError:
                pass
            for assembly, run_ints, run_sigma, orders in assemblies:
                M_act, G_act = active_integrals(run_ints, n_core_x_f, n_act_f)
                mixed = MixedEvaluator(assembly, [WeakOperators(hummr_b[frag], weak_bases[frag], n_val_f[frag]) for frag in range(n_frag)],
                                       M_act, G_act, run_sigma, n_act_f, nmax_b, memory_budget=budget,
                                       orders=orders, memo_bytes=None if bridge_mixed_memo_gb is None else float(bridge_mixed_memo_gb) * 1e9,
                                       open_bytes=None if bridge_mixed_open_gb is None else float(bridge_mixed_open_gb) * 1e9,
                                       held_bytes=None if bridge_mixed_held_gb is None else float(bridge_mixed_held_gb) * 1e9).compute(products)
                mixed = np.array(mixed)
                out["H_mixed"] = mixed if "H_mixed" not in out else out["H_mixed"] + mixed
                mixed = None
            print(f"TIMING bridge mixed terms (H_mixed): {time.time() - t_mixed:.1f} s", flush=True)
            assemblies = assembly = None
        if bridge_mode in ("glued", "both") and any_selected:
            raise NotImplementedError("the glued bridge (option A) is not implemented for selected CI spaces")
        if bridge_mode in ("glued", "both"):
            n_core_x, n_act = n_core_x_f[0], n_act_f[0]
            def build_rect(frag, ket, bra):
                return build_frag_densities(dens_builder, frag_name, ket, 2, BeN[frag].n_elec_ref, bra_states=bra,
                                            streamed=streamed, memory_budget=memory_budget)
            glued = GluedAssembly(splitter, split_states, weak_bases, states, build_rect, ints, n_core_x + n_act - 1,
                                  sigma[-1], nmax_b, n_val_f[0]).compute(products)
            out.update(S_A=np.array(glued["S"]), H_A=np.array(glued["H"]))
            glued = None
        if bridge_out is not None:
            np.savez(bridge_out, **out, products=np.array([(kA[0], kA[1], iA, kB[0], kB[1], iB) for kA, iA, kB, iB in products]))
            print(f"bridge matrices (weak orders 0 ... {nmax_b}) of {len(products)} product states written to {bridge_out}")
        if "S" in out:
            from bridge_assembly import bridge_overlap_check
            bridge_overlap_check(out["S"], final_orders)
        if "H_mixed" in out:
            # E(n): the real eigenvalues of S_n^-1 H_n of the target roots (S_n and H_n summed up to the weak order n), by
            # default with root following (bridge_assembly.bridge_energies)
            H = out["H_weak"] + out["H_strong"] + out["H_mixed"]
            from bridge_assembly import bridge_energies
            roots_b = [eval_states] if np.ndim(eval_states) == 0 else list(eval_states)
            E_roots, _ = bridge_energies(out["S"], H, roots_b, root_following=bridge_root_following)
            # (kept before the diagnostics: their sensitivity checks call bridge_energies on subsets of the product
            #  states, which replaces bridge_energies.last_vectors with vectors of fewer states)
            root_vectors = dict(bridge_energies.last_vectors)
            if bridge_diagnostics:
                from bridge_assembly import bridge_diagnostics as diagnose
                diagnose(out["S"], H, [(kA[0], kA[1], iA, kB[0], kB[1], iB) for kA, iA, kB, iB in products], roots_b, E_roots)
            try:
                # the target roots decomposed into the bridge product states (biorthogonal weights in S_n), see xr_decomposition
                import xr_decomposition
                lab = np.array([[(kA[0], kA[1], iA), (kB[0], kB[1], iB)] for kA, iA, kB, iB in products])
                S_n = np.zeros_like(out["S"][0])
                for n in range(len(H)):
                    S_n = S_n + out["S"][n]
                    for r, v in enumerate(root_vectors.get(n, [])):
                        if v is not None:
                            xr_decomposition.report(v, lab, M=S_n, names=frag_names, title=f"bridge (K = {bridge_strong}) XR[{n}]"
                                                    + (f" root {r}" if len(roots_b) > 1 else ""),
                                                    level="full" if n == len(H) - 1 else "summary")
                S_n = None
            except Exception as exc:
                print(f"bridge decomposition skipped: {type(exc).__name__}: {exc}")
            for n in range(len(H)):
                E_b = E_roots[n] + E_nuc
                bridge_en[n] = E_b if np.ndim(eval_states) else E_b[0]
                print(f"final bridge (K = {bridge_strong}) XR[{n}] energy: {bridge_en[n]}")
        assembly = weak_dens = mats = None
        # the bridge is the final evaluation (its orders: those of xr_order_final)
        final_en = {ev: bridge_en[ev] for ev in final_orders if ev in bridge_en}
        if isinstance(xr_order_final, int) and xr_order_final in final_en:
            final_en = final_en[xr_order_final]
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
            from get_xr_result_spin_adapt import subset_overlap_terms
            n_states = [{chg: {mult: len(vecs) for mult, vecs in by_mult.items()} for chg, by_mult in st_old[frag].items()}
                        for frag in range(n_frag)]
            s_terms(st_new).update(subset_overlap_terms(old, n_states, keep, monomer_charges))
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
    def export_pairs(spec):
        """
        the pair matrices for an N-fragment XR with dimer interactions (supersystem_xr.py, multi_xr.py): with the states
        of fragment 0 on both fragments, for every displacement d of spec["displacements"] (along z, or a translation
        vector [x, y, z] of fragment B; file label d{z} or d{x}_{y}_{z}) and XR order of spec["orders"] the monomer
        matrices H1 (A, B) and H2 of all pair multiplicities, the isolated monomer H1_iso and the nuclear repulsions,
        written to spec["dir"] (npy files and info.json)
        """
        import json as json_module
        from get_xr_result_spin_adapt import get_xr_H, get_leakage_metric_H, local_sectors
        from multi_xr import isolated_monomer_H1, pair_multiplicities
        if leakage_ints or metric_ints:
            raise NotImplementedError("pair_export with pair-compressed integrals")
        out = spec["dir"]
        os.makedirs(out, exist_ok=True)
        st_ev = spaces[evaluations[0]][1]
        if hetero:
            export_pairs_hetero(spec, st_ev)
            return
        # the states of all fragments (identical fragments): "union" (default) the orthonormal basis of the span of
        # both fragments' states per sector (their charged sectors need not be equivalent, e.g. benzene: 10 anion and
        # 7 cation states on fragment 0, 7 and 10 on fragment 1), "first" fragment 0's; False (diagnostics only): the
        # dimer's own states of fragment 1, the pair matrices then do not describe identical fragments
        mode = spec.get("same_states", "union")
        if mode == "union":
            st_u = {}
            for chg in set(st_ev[0]) | set(st_ev[1]):
                for mult in set(st_ev[0].get(chg, {})) | set(st_ev[1].get(chg, {})):
                    # fragment 0's states and the directions of fragment 1's states outside their span with a norm
                    # above union_tol (the two sets span nearly the same space, e.g. benzene singlets: overlap
                    # singular values >= 0.99999; a plain SVD of both sets kept the differences as extra states)
                    A = [np.asarray(v) for v in st_ev[0].get(chg, {}).get(mult, [])]
                    B = [np.asarray(v) for v in st_ev[1].get(chg, {}).get(mult, [])]
                    Q = np.linalg.qr(np.stack(A, axis=1))[0] if A else np.zeros((len(B[0]), 0))
                    extra = []
                    if B:
                        Rm = np.stack(B, axis=1)
                        Rm = Rm - Q @ (Q.T @ Rm)
                        U, sv, _ = np.linalg.svd(Rm, full_matrices=False)
                        extra = [U[:, i].copy() for i in range(len(sv)) if sv[i] > spec.get("union_tol", 0.1)]
                    st_u.setdefault(chg, {})[mult] = [Q[:, i].copy() for i in range(Q.shape[1])] + extra
            st = [st_u, st_u]
            print("pair export: union of the fragment states", count_states(st_u))
        elif mode == "first" or mode is True:
            st = [st_ev[0], st_ev[0]]
        else:
            st = [st_ev[0], st_ev[1]]
        orders = list(spec.get("orders", [0, 1, 2]))
        dens = shared_dens(st, max(orders))
        sectors = [(chg, mult, sl.stop - sl.start) for chg, mult, sl in local_sectors(dens[0]['n_states'], monomer_charges[0])]
        mults = pair_multiplicities(sorted({m for _, m, _ in sectors}))
        info = {"sectors": sectors, "monomer_charges": monomer_charges[0], "pair_mults": mults, "orders": orders,
                "displacements": list(spec["displacements"]), "nuc_pair": {}, "timings": {},
                "n_elec": int(hummr_main._n_act_elec + hummr_main._input_charge)}
        t_all = time.time()
        def d_label(d):
            return str(d) if np.ndim(d) == 0 else "_".join(f"{float(x):g}" for x in d)
        info["labels"] = [d_label(d) for d in spec["displacements"]]
        for d in spec["displacements"]:
            t0 = time.time()
            BeN_d = assemble([mo_coeffs] * n_frag, [dens_builder.frozen_core(frag_name)] * n_frag,
                             [range(hummr_main.n_core, hummr_main.n_core + hummr_main.n_act)] * n_frag, disp=d)
            ints_d = get_ints(BeN_d, project_core, int_timer, **int_args)
            nuc = ints_d[2]
            info["nuc_pair"][d_label(d)] = float(nuc[1, 0])
            info.setdefault("nuc_full", {})[d_label(d)] = [float(nuc[0, 0]), float(nuc[1, 0]), float(nuc[1, 1])]
            info["timings"][f"ints {d_label(d)}"] = time.time() - t0
            for mult in mults:
                cache = {}
                for order in orders:
                    t0 = time.time()
                    if order == 0:
                        H1, H2 = get_xr_H(ints_d, dens, 0, monomer_charges, mult)
                    else:
                        H1, H2 = get_leakage_metric_H(ints_d, dens, monomer_charges, mult, metric_order=order,
                                                      leakage_order=order, leakage_v_thresh=leakage_v_thresh,
                                                      leakage_pair_slots=leakage_pair_slots, cache=cache)
                    tag = f"d{d_label(d)}_o{order}"
                    if mult == target_multiplicity:
                        # (the dimer energy of these matrices, as the final evaluation solves it)
                        from get_xr_result_spin_adapt import get_xr_states_from_H, product_basis_mask
                        E_d, _ = get_xr_states_from_H(H1, H2, target_state=eval_states,
                                                      basis_mask=product_basis_mask(dens, monomer_charges, target_charge, mult))
                        print(f"pair export: dimer XR[{order}] energy at {d_label(d)} A in the exported state space: "
                              f"{np.real(E_d) + nuc[0, 0] + nuc[1, 0] + nuc[1, 1]}", flush=True)
                    np.save(f"{out}/H2_{tag}_m{mult}.npy", np.asarray(H2))
                    if mult == mults[0]:
                        np.save(f"{out}/H1A_{tag}.npy", np.asarray(H1[0]))
                        np.save(f"{out}/H1B_{tag}.npy", np.asarray(H1[1]))
                    info["timings"][f"{tag} m{mult}"] = time.time() - t0
                    print(f"pair export: d {d_label(d)}, XR[{order}], pair multiplicity {mult}: {time.time() - t0:.1f} s", flush=True)
                cache = None
        # the isolated monomer (H1_iso, the nuclear repulsion and frozen-core energy e_iso of a fragment): at a
        # displacement where the other fragment has no influence (the core projection makes nuc[m, m] and the
        # symmetric monomer terms depend on the partner: benzene, nuc[0, 0] at 3.5 vs 10.5 A differs by 0.2 mEh)
        d_iso = float(spec.get("d_iso", 100.0))
        BeN_d = assemble([mo_coeffs] * n_frag, [dens_builder.frozen_core(frag_name)] * n_frag,
                         [range(hummr_main.n_core, hummr_main.n_core + hummr_main.n_act)] * n_frag, disp=d_iso)
        ints_d = get_ints(BeN_d, project_core, int_timer, **int_args)
        H1_iso = isolated_monomer_H1(ints_d, dens, monomer_charges, target_multiplicity)
        np.save(f"{out}/H1_iso.npy", np.asarray(H1_iso[0]))
        info["H1_iso"] = "H1_iso.npy"
        info["e_iso"] = float(ints_d[2][0, 0])
        info["d_iso"] = d_iso
        ints_d = BeN_d = None
        info["timings"]["total"] = time.time() - t_all
        with open(f"{out}/info.json", "w") as f:
            json_module.dump(info, f, indent=1)
        print(f"pair export to {out}: {time.time() - t_all:.1f} s", flush=True)

    def export_pairs_hetero(spec, st_ev):
        """
        the pair matrices of two different fragments for the N-fragment XR (xr_supersystem.py): the pair at its own
        geometry with the states st_ev of both fragments, for every XR order of spec["orders"] the monomer matrices H1
        (A, B) and H2 of all pair multiplicities, the isolated monomers H1_iso_A, H1_iso_B (fragment B shifted by
        spec["d_iso"], default 100 A along z) and the nuclear repulsions (nuc_full [A-A, B-A, B-B], e_iso [A, B]),
        written to spec["dir"] (npy files and info.json, label spec.get("label", "pair"))
        """
        import json as json_module
        from get_xr_result_spin_adapt import get_xr_H, get_leakage_metric_H, local_sectors, get_xr_states_from_H, product_basis_mask
        from multi_xr import isolated_monomer_H1
        if leakage_ints or metric_ints:
            raise NotImplementedError("pair_export with pair-compressed integrals")
        if bridge_strong:
            raise NotImplementedError("pair_export with the bridge")
        out = spec["dir"]
        os.makedirs(out, exist_ok=True)
        orders = list(spec.get("orders", [0, 1, 2]))
        # (the state space object of the final evaluation itself: shared_dens keeps its densities, a new list would
        #  rebuild them)
        st = st_ev if len(st_ev) == 2 else [st_ev[0], st_ev[1]]
        dens = shared_dens(st, max(orders))
        sectors_f = [[(chg, mult, sl.stop - sl.start) for chg, mult, sl in local_sectors(dens[f]['n_states'], monomer_charges[f])]
                     for f in range(n_frag)]
        mults_f = [sorted({m for _, m, _ in s}) for s in sectors_f]
        mults = sorted({S2 + 1 for mA in mults_f[0] for mB in mults_f[1] for S2 in range(abs(mA - mB), mA + mB - 1, 2)})
        # (the active electrons of the neutral fragment: the parity of the fermionic signs of the N-fragment build)
        n_elec = [int(hummr_f[f]._n_act_elec + hummr_f[f]._input_charge) for f in range(n_frag)]
        label = str(spec.get("label", "pair"))
        info = {"hetero": True, "fragments": list(frag_names), "sectors": sectors_f, "monomer_charges": monomer_charges,
                "n_elec": n_elec, "pair_mults": mults, "orders": orders, "labels": [label], "nuc_full": {}, "timings": {}}
        t_all = time.time()
        nuc = ints[2]
        info["nuc_full"][label] = [float(nuc[0, 0]), float(nuc[1, 0]), float(nuc[1, 1])]
        for mult in mults:
            cache = {}
            for order in orders:
                t0 = time.time()
                if order == 0:
                    H1, H2 = get_xr_H(ints, dens, 0, monomer_charges, mult)
                else:
                    H1, H2 = get_leakage_metric_H(ints, dens, monomer_charges, mult, metric_order=order,
                                                  leakage_order=order, leakage_v_thresh=leakage_v_thresh,
                                                  leakage_pair_slots=leakage_pair_slots, cache=cache)
                tag = f"d{label}_o{order}"
                if mult == target_multiplicity:
                    E_d, _ = get_xr_states_from_H(H1, H2, target_state=eval_states,
                                                  basis_mask=product_basis_mask(dens, monomer_charges, target_charge, mult))
                    print(f"pair export: dimer XR[{order}] energy of {label} in the exported state space: "
                          f"{np.real(E_d) + nuc[0, 0] + nuc[1, 0] + nuc[1, 1]}", flush=True)
                np.save(f"{out}/H2_{tag}_m{mult}.npy", np.asarray(H2))
                if mult == mults[0]:
                    np.save(f"{out}/H1A_{tag}.npy", np.asarray(H1[0]))
                    np.save(f"{out}/H1B_{tag}.npy", np.asarray(H1[1]))
                info["timings"][f"{tag} m{mult}"] = time.time() - t0
                print(f"pair export: {label}, XR[{order}], pair multiplicity {mult}: {time.time() - t0:.1f} s", flush=True)
            cache = None
        # the isolated monomers: fragment B far away (the core projection makes nuc[m, m] and the symmetric monomer
        # terms depend on the partner)
        d_iso = spec.get("d_iso", 100.0)
        BeN_d = assemble(frag_mos or mo_coeffs_f, [dens_builder.frozen_core(frag_names[f]) for f in range(n_frag)],
                         [range(hummr_f[f].n_core, hummr_f[f].n_core + hummr_f[f].n_act) for f in range(n_frag)], disp=d_iso)
        ints_d = get_ints(BeN_d, project_core, int_timer, **int_args)
        H1_iso = isolated_monomer_H1(ints_d, dens, monomer_charges, target_multiplicity)
        np.save(f"{out}/H1_iso_A.npy", np.asarray(H1_iso[0]))
        np.save(f"{out}/H1_iso_B.npy", np.asarray(H1_iso[1]))
        info["e_iso"] = [float(ints_d[2][0, 0]), float(ints_d[2][1, 1])]
        info["d_iso"] = d_iso
        ints_d = BeN_d = None
        info["timings"]["total"] = time.time() - t_all
        with open(f"{out}/info.json", "w") as f:
            json_module.dump(info, f, indent=1)
        print(f"pair export to {out}: {time.time() - t_all:.1f} s", flush=True)

    def hummr_fragments():
        try:
            return list(dens_builder.engine.fragments.values())
        except AttributeError:
            return []
    memory_report("before the final evaluations", hummr_fragments(), trim=True)
    final_en = {}
    lowest_en = {}
    def decompose_final(ev, vecs, dens, terms, evs):
        # the target state(s) decomposed into the fragment states (xr_decomposition): charges, charge/multiplicity
        # combinations and (for the last order of this state space) the largest product states; biorthogonal weights in
        # the metric S2^[n] of XR[n] (the cached target-block overlap terms), |c|^2 for XR[0]
        import xr_decomposition
        from get_xr_result_spin_adapt import target_pairs, target_product_index, target_S_key, product_basis_mask, get_xr_states_from_H
        try:
            secs = [local_sectors(rho['n_states'], monomer_charges[m]) for m, rho in enumerate(dens)]
            if target_charge is not None:
                sel = target_product_index(dens, monomer_charges, target_pairs(dens, monomer_charges, target_charge, target_multiplicity))
            else:
                sel = np.flatnonzero(product_basis_mask(dens, monomer_charges, target_charge, target_multiplicity))
            order = leakage_metric_order if ev == "metric" else ev
            M = None
            if order != 0:
                keys = [target_S_key(target_charge, target_multiplicity, k) for k in range(order + 1)]
                M = [terms[k] for k in keys] if target_charge is not None and all(k in terms for k in keys) else "missing"
            if isinstance(M, str):
                print(f"decomposition of {ev_name(ev)}: the overlap terms of the target block are not cached, weights |c|^2")
                M = None
            H1 = getattr(get_xr_states_from_H, "last_H1", None)
            fe = xr_decomposition.fragment_energies(H1, secs) if H1 is not None else None
            V = np.asarray(vecs).reshape(int(np.prod([max(sl.stop for _, _, sl in s) for s in secs])), -1)
            for r in range(V.shape[1]):
                xr_decomposition.report(V[sel, r], xr_decomposition.product_labels(sel, secs), M=M, names=frag_names,
                                        frag_energies=fe, title=f"{ev_name(ev)}" + (f" root {r}" if V.shape[1] > 1 else ""),
                                        level="full" if ev == evs[-1] else "summary")
        except Exception as exc:     # (the analysis must never cost an energy)
            print(f"decomposition of {ev_name(ev)} skipped: {type(exc).__name__}: {exc}")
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
        if overlap_only:
            continue
        approx = dict(leakage_ints=leakage_ints, metric_ints=metric_ints, leakage_v_thresh=leakage_v_thresh, metric_terms=terms,
                      leakage_pair_slots=leakage_pair_slots)
        # (several of XR[1], XR[2] and the leakage metric in this state space: evaluated in the leakage form with
        #  their common terms computed once, get_leakage_metric_H cache)
        leakage_cache = {} if sum(1 for ev in evs if ev in (1, 2, "metric")) >= 2 and os.environ.get("XR_LEAKAGE_CACHE", "1") == "1" \
                        else None
        ref_vecs = None
        if root_following and evs[0] != 0:
            # (the XR[0] target vectors of this state space as the reference of the root following)
            _, ref_vecs = get_xr_states(ints, dens, 0, monomer_charges, target_multiplicity, target_state=eval_states,
                                        target_charge=target_charge)
            print(f"root following: the XR[0] reference vectors of the state space of {', '.join(ev_name(ev) for ev in evs)}")
        for ev in evs:
            follow = ref_vecs if root_following and ev != 0 else None
            if ev == "metric":
                E, vecs = get_leakage_metric_states(ints, dens, monomer_charges, target_multiplicity, target_state=eval_states,
                                                    target_charge=target_charge, metric_order=leakage_metric_order,
                                                    cache=leakage_cache, ref_vecs=follow, **approx)
            else:
                E, vecs = get_xr_states(ints, dens, ev, monomer_charges, target_multiplicity, target_state=eval_states,
                                        target_charge=target_charge, leakage_cache=leakage_cache, ref_vecs=follow, **approx)
            if ev == 0 and root_following:
                ref_vecs = vecs
            final_en[ev] = np.real(E) + E_nuc
            print(f"final {ev_name(ev)} energy: {final_en[ev]}")
            decompose_final(ev, vecs, dens, terms, evs)
            vecs = None
            if follow is not None:
                import excitonic
                lowest_en[ev] = np.real(excitonic.fci.last_lowest) + E_nuc
                print(f"final {ev_name(ev)} energy (lowest root): {lowest_en[ev]} (weight of the XR[0] vector in the followed "
                      f"root {np.round(excitonic.fci.last_weights, 4)})")
                # intruder check (the roots of this diagonalization); only if it warns, the state-space variation
                warned = False
                for t, (wt, mix) in enumerate(zip(excitonic.fci.last_weights, excitonic.fci.last_mixing)):
                    if mix or wt < 0.95:
                        warned = True
                        print(f"WARNING: {ev_name(ev)} root {t}: the followed root has an XR[0] weight of {wt:.3f}"
                              + (", it shares the XR[0] state with the root(s) " + ", ".join(
                                  f"{dE * 1e6:+.0f} uEh away (weight {w:.3f})" for dE, w in mix) + " (intruder state)" if mix else ""))
                if warned and state_variation:
                    from get_xr_result_spin_adapt import get_leakage_metric_H, xr_state_variation
                    t_var = time.time()
                    m_ord, l_ord = (leakage_metric_order, 2) if ev == "metric" else (ev, ev)
                    H1_v, _, parts = get_leakage_metric_H(ints, dens, monomer_charges, target_multiplicity,
                                                          target_charge=target_charge, metric_order=m_ord, leakage_order=l_ord,
                                                          cache=leakage_cache, return_parts=True, **approx)
                    var, n_eval, cases = xr_state_variation(H1_v, parts, dens, monomer_charges, target_charge, target_multiplicity,
                                                     eval_states, ref_vecs, E)
                    H1_v = parts = None
                    if var is not None:
                        txt = ", ".join(f"{a * 1e6:+.0f} ... {b * 1e6:+.0f}" for a, b in zip(*var))
                        print(f"{ev_name(ev)}: dropping 1-2 states per sector ({n_eval} evaluations, one sector of one fragment "
                              f"each, no reoptimization) varies the target by {txt} uEh ({time.time() - t_var:.1f} s)")
                        n_show = len(cases) if os.environ.get("XR_STATE_VARIATION_ALL") == "1" else 2
                        for f_, sec, k, d in sorted(cases, key=lambda c: -np.abs(c[3]).max())[:n_show]:
                            print(f"    (largest: fragment {f_}, sector (charge, multiplicity) {sec}, {k} state(s) dropped: "
                                  f"{', '.join(f'{x * 1e6:+.0f}' for x in d)} uEh)")
            memory_report(f"after {ev_name(ev)}", hummr_fragments())
        dens = terms = approx = leakage_cache = ref_vecs = None
        if all(spaces[ev][1] is not sub_states for ev in evaluations if spaces[ev][0] != label):
            terms_of.pop(id(sub_states), None)    # (5 matrices of the dimer dimension squared, not needed any more)
    if pair_export is not None:
        export_pairs(pair_export)
    release_dens()
    final_en = {ev: final_en[ev] for ev in evaluations if ev in final_en}
    if isinstance(xr_order_final, int) and leakage_metric_order is None and not overlap_only:
        final_en = final_en[xr_order_final]

    dens_builder.finalize_all()

    return [np.real(E) + E_nuc for E in energies], [np.real(E) + E_nuc for E in reduced_energies], final_en




def run_dimer(spec, **run_xr_kw):
    """
    a two-fragment system (identical or different fragments, given as two fragments): the hummr inputs and the
    jointly orthonormalized supersystem orbitals (xr_inputs.build), the supersystem reference and run_xr for every
    multiplicity; writes spec["dir"]/result.json and returns it.
    spec: {"name", "basis", "aux", "charge" (total), "mults": [target multiplicities], "orders": [0, 1, 2],
           "bridge": K (0: plain XR), "eps": HCI epsilon of the fragment spaces (None: complete), "ref": "FCI", "HCI"
           or None, "ref_eps", "max_states", "dir", "fragments": [{"name", "atoms": [(sym, xyz)], "C0", "n_core",
           "n_act", "charge" (charge the orbitals belong to), "sectors": {chg: [mult]}}], "run_xr": {keyword arguments}}
    run_xr_kw: further keyword arguments of run_xr (override the defaults below and spec["run_xr"])
    """
    import json
    import re
    import subprocess
    from xr_inputs import build
    out = os.path.abspath(spec.get("dir", "."))
    frags = [dict(f, atoms=[(s, tuple(r)) for s, r in f["atoms"]]) for f in spec["fragments"]]
    paths = build(frags, spec["basis"], spec["aux"], out, spec["name"], mults=spec["mults"], charge=spec.get("charge", 0),
                  eps=spec.get("ref_eps"), n_roots=spec.get("ref_roots", 1), ints=spec.get("ints", "RI"))
    result = json.load(open(f"{out}/result.json")) if os.path.exists(f"{out}/result.json") else {"ref": {}, "xr": {}, "timings": {}}

    def hummr_energy(inp):
        log = inp[:-4] + ".out"
        if not os.path.exists(log) or "Final CASSCF energy" not in open(log).read():
            with open(log, "w") as fh:
                subprocess.run(["hummr", inp], stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.dirname(inp), check=True)
        return [float(x) for x in re.findall(r"State +\d+: +Total energy += +(-?\d+\.\d+)", open(log).read())]

    solver = spec.get("ref")
    for mult in spec["mults"]:
        if solver and str(mult) not in result["ref"]:
            t0 = time.time()
            result["ref"][str(mult)] = hummr_energy(paths["ref"][mult, solver])
            result["timings"][f"ref m{mult}"] = time.time() - t0
            print(f"reference {solver} multiplicity {mult}: {result['ref'][str(mult)]}", flush=True)
    json.dump(result, open(f"{out}/result.json", "w"), indent=1)
    fragments = [{"name": f["name"], "hummr_input": p, "atoms": f["atoms"],
                  "sectors": {int(c): m for c, m in f["sectors"].items()}} for f, p in zip(frags, paths["frag"])]
    kw = dict(n_init_states=8, max_states_per_sector=spec.get("max_states", 30), eval_reduced=True, basis=spec["basis"],
              streamed=True, memory_budget=float(spec.get("memory_budget", 8e9)), overlap_min_eigval=0.15,
              overlap_max_weight=1e-4, overlap_reoptimize=False, overlap_check_order=3, hci_epsilon=spec.get("eps"),
              bridge_strong=spec.get("bridge", 0), bridge_mode="factorized", bridge_weak_rtol=1e-4, bridge_closure_thresh=1e-8,
              fold_core=True, integrals="ri", pool="none", use_davidson=True, dens_filter_thresh_solver=1e-7,
              dm_perturbation=1e-2, fragments=fragments, target_charge=spec.get("charge", 0))
    kw.update(spec.get("run_xr", {}))
    kw.update(run_xr_kw)
    cwd = os.getcwd()
    os.chdir(out)
    try:
        for mult in spec["mults"]:
            key = f"{mult}" + (f"_K{spec.get('bridge', 0)}" if spec.get("bridge", 0) else "")
            t0 = time.time()
            solver_en, _, final_en = run_xr(spec.get("label", 0.0), spec.get("max_iter", 50),
                                            xr_order_final=spec.get("orders", [0, 1, 2]), target_multiplicity=mult, **kw)
            final_en = final_en if isinstance(final_en, dict) else {spec.get("orders", [0])[0]: final_en}
            result["xr"][key] = {str(k): float(np.real(v)) for k, v in final_en.items()}
            result["xr"][key]["solver"] = [float(np.real(e)) for e in solver_en][-1:] if len(solver_en) else []
            result["timings"][f"xr {key}"] = time.time() - t0
            ref = result["ref"].get(str(mult), [None])[0]
            for k, v in result["xr"][key].items():
                if k != "solver":
                    print(f"RESULT multiplicity {mult} {('bridge ' if spec.get('bridge') else '')}XR[{k}] {v:.10f}"
                          + (f"  vs ref {ref:.10f}: {1e6 * (v - ref):+.1f} uEh" if ref is not None else ""), flush=True)
            json.dump(result, open(f"{out}/result.json", "w"), indent=1)
    finally:
        os.chdir(cwd)
    return result
