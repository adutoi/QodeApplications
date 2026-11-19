"""
Be2 (6-31G, R = 2.0 A, frozen 1s): XR[0-2] with the bridge (K = 1 strong pair) against FCI in the same active space,
complete fragment state spaces (every state of every sector kept), as the exactness check of the bridge.

    python be2_bridge.py [R]          (results in ./be2_R<R>/result.json)

Only Qode and hummr's build directory have to be on PYTHONPATH, hummr on PATH (the FCI reference).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xr_inputs import scf_orbitals
from xr_workflow import run_dimer

R = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
work = os.path.abspath(f"be2_R{R}")
os.makedirs(work, exist_ok=True)

basis, aux = "6-31G", "def2-JK"
C0 = scf_orbitals([("Be", (0.0, 0.0, 0.0))], 0, 1, basis, aux, f"{work}/be.C0")
sectors = {2: [1], 1: [2], 0: [1, 3], -1: [2, 4], -2: [1, 3, 5]}
be = lambda name, z: {"name": name, "atoms": [("Be", (0.0, 0.0, z))], "C0": C0, "n_core": 1, "n_act": 4, "charge": 0,
                      "sectors": sectors}

spec = {
    "name": "be2", "basis": basis, "aux": aux, "charge": 0, "mults": [1], "orders": [0, 1, 2],
    "bridge": 1,            # K: the number of strong pairs treated exactly (0: plain XR)
    "eps": None,            # complete fragment CI spaces (a number: HCI selection)
    "ref": "FCI", "max_states": 5000, "label": R, "dir": work,
    "fragments": [be("BeA", 0.0), be("BeB", R)],
    # complete state spaces: keep every state (no density filter), exact weak series
    "run_xr": {"dens_filter_thresh_solver": -1.0, "bridge_weak_rtol": 1e-12, "memory_budget": 2e9},
}
run_dimer(spec)
