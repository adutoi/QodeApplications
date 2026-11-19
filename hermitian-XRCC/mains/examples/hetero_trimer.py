"""
N-fragment XR with dimer interactions for different fragments (xr_supersystem.run): Li (odd electron number), Be and
H2 on the z axis (cc-pVDZ, RI def2-JK, frozen 1s), against FCI of the trimer in the same active space.

    python hetero_trimer.py [z_Be] [z_H2]          (default 6.0, 9.5 A; results in ./trimer_<z_Be>_<z_H2>/)

The pairwise XR misses the three-body terms of the trimer (at the default geometry about 50 uEh, while the FCI
three-body interaction is 3 uEh: the dropped terms are mostly those of the overlap expansion).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xr_inputs import scf_orbitals
from xr_supersystem import run

z_be = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
z_h2 = float(sys.argv[2]) if len(sys.argv) > 2 else 9.5
work = os.path.abspath(f"trimer_{z_be}_{z_h2}")
os.makedirs(work, exist_ok=True)
basis, aux = "cc-pvdz", "def2-JK"

li = [("Li", (0.0, 0.0, 0.0))]
be = [("Be", (0.0, 0.0, z_be))]
h2 = [("H", (-0.37, 0.0, z_h2)), ("H", (0.37, 0.0, z_h2))]
fragments = [
    {"name": "Li", "atoms": li, "C0": scf_orbitals(li, 0, 2, basis, aux, f"{work}/li.C0"), "n_core": 1, "n_act": 4,
     "charge": 0, "sectors": {0: [2], 1: [1], -1: [1, 3]}},
    {"name": "Be", "atoms": be, "C0": scf_orbitals(be, 0, 1, basis, aux, f"{work}/be.C0"), "n_core": 1, "n_act": 4,
     "charge": 0, "sectors": {0: [1, 3], 1: [2], -1: [2]}},
    {"name": "H2", "atoms": h2, "C0": scf_orbitals(h2, 0, 1, basis, aux, f"{work}/h2.C0"), "n_core": 0, "n_act": 2,
     "charge": 0, "sectors": {0: [1, 3], 1: [2], -1: [2]}},
]
# the keyword arguments of the pair runs (xr_workflow.run_xr)
pair_kw = dict(n_init_states=8, max_states_per_sector=30, eval_reduced=True, streamed=True, memory_budget=8e9,
               overlap_min_eigval=0.15, overlap_max_weight=1e-4, overlap_reoptimize=False, overlap_check_order=3,
               hci_epsilon=None, bridge_strong=0, fold_core=True, integrals="ri", pool="none", use_davidson=True,
               dens_filter_thresh_solver=1e-9, dm_perturbation=1e-2, davidson_tol=1e-7)
res = run(fragments, work, pair_kw, basis, aux, name="lbh", orders=(0, 1, 2), mults=(2,), n_roots=1, ref="FCI")
E_ref = res["ref"][2][0]
for order, by_mult in res["xr"].items():
    print(f"RESULT XR[{order}] {by_mult[2][0]:.10f}   FCI {E_ref:.10f}   {1e6 * (by_mult[2][0] - E_ref):+.2f} uEh")
