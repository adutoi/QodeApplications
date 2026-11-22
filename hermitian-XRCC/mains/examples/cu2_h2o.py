"""
Cu2+-OH2 (cc-pVDZ, RI def2-JK): the metal-ligand example of the bridge.  Cu2+ with the 3s3p semicore active
(3s3p3d4s, 17 electrons in 10 orbitals), water reduced to 6 electrons in 4 orbitals (1b2, 3a1, 1b1, 4a1), the
strong pair (the lone pair donation into Cu) with the bridge (K = 1), against FCI in the same active space.

    python cu2_h2o.py [R] [K]          (default R = 2.0 A, K = 1; results in ./cu2_h2o_R<R>_K<K>/result.json)

Parallel workers (optional): XR_WORKERS=4 XR_WORKER_THREADS=8 (32 cores), or "workers"/"worker_threads" in spec["run_xr"].
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xr_inputs import scf_orbitals
from xr_workflow import run_dimer

R = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
K = int(sys.argv[2]) if len(sys.argv) > 2 else 1
work = os.path.abspath(f"cu2_h2o_R{R}_K{K}")
os.makedirs(work, exist_ok=True)
basis, aux = "cc-pvdz", "def2-JK"

# water on +z, O towards the metal, C2v (H's away from the metal)
r_oh, half = 0.9572, np.radians(104.52 / 2)
water = [("O", (0.0, 0.0, R)),
         ("H", (r_oh * np.sin(half), 0.0, R + r_oh * np.cos(half))),
         ("H", (-r_oh * np.sin(half), 0.0, R + r_oh * np.cos(half)))]
cu = [("Cu", (0.0, 0.0, 0.0))]

spec = {
    "name": "cu2", "basis": basis, "aux": aux, "charge": 2, "mults": [2], "orders": [0, 1, 2],
    "bridge": K, "eps": None, "ref": "FCI", "max_states": 30, "label": R, "dir": work,
    "fragments": [
        # (the fragment inputs are neutral, the sector charges absolute: Cu2+ is the sector +2)
        {"name": "Cu", "atoms": cu, "C0": scf_orbitals(cu, 2, 2, basis, aux, f"{work}/cu_2plus.C0"),
         "n_core": 5, "n_act": 10, "charge": 2, "sectors": {0: [2], 1: [1, 3], 2: [2, 4], 3: [1, 3], 4: [2]}},
        {"name": "W", "atoms": water, "C0": scf_orbitals(water, 0, 1, basis, aux, f"{work}/water.C0"),
         "n_core": 2, "n_act": 4, "charge": 0, "sectors": {0: [1, 3], 1: [2, 4], -1: [2, 4], 2: [1, 3]}},
    ],
    "run_xr": {"dens_filter_thresh_solver": 1e-9},
}
run_dimer(spec)
