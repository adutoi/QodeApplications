"""
Be2 (cc-pVTZ, exact integrals, frozen 1s, 29 active orbitals per Be): XR[0-2] with complete fragment state spaces
(FCI, at most 20 states per sector in the solver) of the neutral, cation and anion Be, plain XR (K = 0) or the bridge
(K strong pairs), no supersystem reference (the hummr FCI of the dimer, 4 electrons in 58 orbitals, needs more than
13 GB; psi4 frozen-core FCI at 3.5 A: -29.2377261516 Eh, see plot_spin_adapt_Be2_631G.py).

    python be2_ccpvtz.py [R] [K]          (default R = 3.5 A, K = 0; results in ./be2_ccpvtz_R<R>_K<K>/result.json)

Settings (3.5 A, K = 0, errors vs the psi4 FCI in uEh, 2026-11-20):
  - exact integrals (hummr Ints NoRI, run_xr integrals "exact"): with RI and def2-JK (a JK fitting basis, not one for
    correlation) the Be atom is 138 uEh too low (the dimer 276 uEh) and the interaction changes as well: XR[0/1/2]
    -2045 / -657 / -482 instead of -1521 / +12 / -146 with exact integrals;
  - charges 0, +1, -1 only: with the dications / dianions (Be2- alone has 165k of the 177k CSFs per fragment, weight
    1e-5) the product basis is strongly overcomplete (lowest eigenvalue of S2^[1] -0.76 in the full space) and XR[1]
    is -28.6 mEh off (XR[0] -336 uEh by error cancellation), at 4-6 times the cost;
  - overlap_min_eigval 0.15 (run_dimer's default; 0.05 leaves XR[2] at a nearly singular S2^[2], -1163 uEh with RI).
The optimized fragment states are written to states.pkl in the result directory, so that other final settings (e.g.
overlap_min_eigval) can be evaluated with states_in and max_iter = 0 instead of a new optimization.  Cost (3.5 A,
K = 0, 32 cores, 4 x 8 workers, memory_budget 20 GB): 4.2 min, peak 16 GB.  XR_BUDGET overrides the memory budget
(bytes), XR_WORKERS / XR_WORKER_THREADS set the worker parallelism (bridge_parallel.py).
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
sectors = {1: [2], 0: [1, 3], -1: [2, 4]}
be = lambda name, z: {"name": name, "atoms": [("Be", (0.0, 0.0, z))], "C0": C0, "n_core": 1, "n_act": 29, "charge": 0,
                      "sectors": sectors}
spec = {
    "name": "be2", "basis": basis, "aux": aux, "charge": 0, "mults": [1], "orders": [0, 1, 2],
    "bridge": K,            # K: the number of strong pairs treated exactly (0: plain XR)
    "eps": None,            # complete fragment CI spaces (a number: HCI selection)
    "ints": "NoRI",         # exact integrals in hummr (fragment inputs) ...
    "ref": None, "label": R, "dir": work, "max_states": 20,
    "fragments": [be("BeA", 0.0), be("BeB", R)],
    "memory_budget": float(os.environ.get("XR_BUDGET", 8e9)),
    # factorized V in the order-2 terms at 1e-4, density filter 1e-7, the optimized states written to states.pkl
    "run_xr": {"integrals": "exact",     # ... and in the XR integrals
               "leakage_v_thresh": {2: 1e-4}, "dens_filter_thresh_solver": 1e-7,
               "states_out": os.path.join(work, "states.pkl")},
}
run_dimer(spec)
