"""
Be2 (cc-pVTZ, RI def2-JK, frozen 1s, 29 active orbitals per Be): XR[0-2] with complete fragment state spaces (at most
20 states per sector in the solver), plain XR (K = 0) or the bridge (K strong pairs), no supersystem reference (the
hummr FCI of the dimer, 4 electrons in 58 orbitals, needs more than 13 GB; psi4 frozen-core FCI at 3.5 A:
-29.2377261516 Eh, see plot_spin_adapt_Be2_631G.py).

    python be2_ccpvtz.py [R] [K]          (default R = 3.5 A, K = 0; results in ./be2_ccpvtz_R<R>_K<K>/result.json)

The optimized fragment states are written to states.pkl in the result directory, so that other final settings (e.g.
overlap_min_eigval) can be evaluated with states_in and max_iter = 0 instead of a new optimization.  Cost (3.5 A, K = 0,
16 threads, memory_budget 2 GB, before the sigma route was used for complete spaces): 61 min, peak 16 GB.
XR_BUDGET overrides the memory budget (bytes).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xr_inputs import scf_orbitals
from xr_workflow import run_dimer

R = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
K = int(sys.argv[2]) if len(sys.argv) > 2 else 0
work = os.path.abspath(f"be2_ccpvtz_R{R}_K{K}")
os.makedirs(work, exist_ok=True)
basis, aux = "cc-pvtz", "def2-JK"
C0 = scf_orbitals([("Be", (0.0, 0.0, 0.0))], 0, 1, basis, aux, f"{work}/be.C0")
sectors = {2: [1], 1: [2], 0: [1, 3], -1: [2, 4], -2: [1, 3, 5]}
be = lambda name, z: {"name": name, "atoms": [("Be", (0.0, 0.0, z))], "C0": C0, "n_core": 1, "n_act": 29, "charge": 0,
                      "sectors": sectors}
spec = {
    "name": "be2", "basis": basis, "aux": aux, "charge": 0, "mults": [1], "orders": [0, 1, 2],
    "bridge": K,            # K: the number of strong pairs treated exactly (0: plain XR)
    "eps": None,            # complete fragment CI spaces (a number: HCI selection)
    "ref": None, "label": R, "dir": work, "max_states": 20,
    "fragments": [be("BeA", 0.0), be("BeB", R)],
    "memory_budget": float(os.environ.get("XR_BUDGET", 2e9)),
    # factorized V in the order-2 terms at 1e-4, density filter 1e-7, the optimized states written to states.pkl
    "run_xr": {"leakage_v_thresh": {2: 1e-4}, "dens_filter_thresh_solver": 1e-7,
               "states_out": os.path.join(work, "states.pkl")},
}
run_dimer(spec)
