"""
Cofacial acene stacks (eclipsed, spacing d0 = 3.5 A, cc-pVDZ, RI def2-JK): the N-fragment XR with dimer
interactions (spin-adapted, supersystem_xr.py) for N = 2 ... N_max from one dimer calculation.

    python acene_stack.py [benzene | naphthalene] [N_max]          (results in ./<acene>_stack/)

Steps (each skipped if its output exists):
  1. monomer: RHF with the sigma/pi classification (rhf_pi.py), CASSCF(pi) in hummr -> the fragment orbitals;
  2. the dimer at d0: XR state optimization (Davidson-XR[0]) and XR[0-2] (states written to states.pkl);
  3. the pair export with these states for the displacements d0, 2 d0, ..., (N_max - 1) d0 (identical fragments);
  4. the N-fragment problem for N = 2 ... N_max (lowest singlet and triplet roots).
benzene: (6,6) per monomer, complete fragment spaces (minutes); naphthalene: (10,10), HCI fragment spaces with
epsilon 1e-4 (about an hour for the dimer, 32 cores).
"""
import os
import sys
import subprocess
MAINS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MAINS)
from xr_workflow import run_xr
from xr_supersystem import solve

acene = sys.argv[1] if len(sys.argv) > 1 else "benzene"
N_max = int(sys.argv[2]) if len(sys.argv) > 2 else 4
d0 = 3.5
basis, aux = "cc-pvdz", "def2-JK"

GEOMETRIES = {     # planar in the xy plane (the stack along z)
    "benzene": [("C", 1.3915, 0.0, 0.0), ("C", 0.69575, 1.2050743494, 0.0), ("C", -0.69575, 1.2050743494, 0.0),
                ("C", -1.3915, 0.0, 0.0), ("C", -0.69575, -1.2050743494, 0.0), ("C", 0.69575, -1.2050743494, 0.0),
                ("H", 2.4715, 0.0, 0.0), ("H", 1.23575, 2.1403817855, 0.0), ("H", -1.23575, 2.1403817855, 0.0),
                ("H", -2.4715, 0.0, 0.0), ("H", -1.23575, -2.1403817855, 0.0), ("H", 1.23575, -2.1403817855, 0.0)],
    "naphthalene": [("C", 1.2437, 1.4024, 0.0), ("C", 1.2437, -1.4024, 0.0), ("C", -1.2437, 1.4024, 0.0),
                    ("C", -1.2437, -1.4024, 0.0), ("C", 2.4313, 0.7069, 0.0), ("C", 2.4313, -0.7069, 0.0),
                    ("C", -2.4313, 0.7069, 0.0), ("C", -2.4313, -0.7069, 0.0), ("C", 0.0, 0.7114, 0.0),
                    ("C", 0.0, -0.7114, 0.0), ("H", 1.2422, 2.4868, 0.0), ("H", 1.2422, -2.4868, 0.0),
                    ("H", -1.2422, 2.4868, 0.0), ("H", -1.2422, -2.4868, 0.0), ("H", 3.3745, 1.2449, 0.0),
                    ("H", 3.3745, -1.2449, 0.0), ("H", -3.3745, 1.2449, 0.0), ("H", -3.3745, -1.2449, 0.0)],
}
N_PI = {"benzene": 6, "naphthalene": 10}            # pi electrons = pi orbitals of the CAS
HCI_EPS = {"benzene": None, "naphthalene": 1e-4}    # fragment CI spaces (None: complete)

work = os.path.abspath(f"{acene}_stack")
os.makedirs(work, exist_ok=True)
os.chdir(work)
monomer = [(s, (x, y, z)) for s, x, y, z in GEOMETRIES[acene]]
n_pi = N_PI[acene]
geom = "\n".join(f"  {s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in monomer)
def hummr_input(path, orbs, mult, roots, max_iter):
    open(path, "w").write(f"""General
  CalcType CASSCF
  Charge 0
  Mult {mult}
  Ints RI
  Basis {basis}
  AuxBasis {aux}
  OrbGuessName {orbs}
  ExportJSON False
End

CASSCF
  NEl {n_pi}
  NOrb {n_pi}
  NRoots {roots}
  CISolver FCI
  MaxIter {max_iter}
End

Geom
{geom}
End
""")

# 1. monomer orbitals: RHF (sigma core, pi active), CASSCF(pi, pi)
if not os.path.exists(f"{acene}_cas.C0"):
    with open(f"{acene}.xyz", "w") as f:
        f.write(f"{len(monomer)}\n{acene}\n" + "\n".join(f"{s} {x} {y} {z}" for s, (x, y, z) in monomer) + "\n")
    subprocess.run([sys.executable, f"{MAINS}/rhf_pi.py", f"{acene}.xyz", basis, aux, str(n_pi // 2), f"{acene}_rhf_pi.C0"], check=True)
    hummr_input(f"{acene}_cas.inp", os.path.abspath(f"{acene}_rhf_pi.C0"), 1, 1, 100)
    with open(f"{acene}_cas.out", "w") as fh:
        subprocess.run(["hummr", f"{acene}_cas.inp"], stdout=fh, stderr=subprocess.STDOUT, check=True)
# the fragment input: CASSCF orbitals, no orbital optimization (singlets and triplets of the neutral monomer)
frag_inp = os.path.abspath(f"{acene}_frag.inp")
hummr_input(frag_inp, os.path.abspath(f"{acene}_cas.C0"), "1 3", "4 2", 0)

kw = dict(xr_order_final=[0, 1, 2], n_init_states=8, max_states_per_sector=20, eval_reduced=True, hummr_input=frag_inp,
          basis=basis, streamed=True, memory_budget=60e9, overlap_min_eigval=0.15, overlap_max_weight=1e-4,
          overlap_reoptimize=False, overlap_check_order=3, hci_epsilon=HCI_EPS[acene], bridge_strong=0, fold_core=True,
          aux_basis="hummr", pool="none", use_davidson=True, dens_filter_thresh_solver=1e-8, dm_perturbation=1e-2,
          davidson_tol=1e-5, monomer=monomer, integrals="ri", frag_name=acene)
# 2. the dimer: state optimization and XR[0-2]
if not os.path.exists("states.pkl"):
    _, _, final = run_xr(d0, 50, states_out="states.pkl", **kw)
    print("dimer XR energies:", final)
# 3. the pair export (fixed states)
disps = [round(k * d0, 6) for k in range(1, N_max)]
if not os.path.exists("pairs/info.json"):
    run_xr(d0, 0, states_in="states.pkl", pair_export={"dir": "pairs", "displacements": disps, "orders": [0, 1, 2]}, **kw)
# 4. N = 2 ... N_max with dimer interactions (all pairs of the stack)
for N in range(2, N_max + 1):
    layout = {"n_frag": N, "pairs": [{"i": i, "j": j, "export": "pairs", "label": str(round((j - i) * d0, 6))}
                                     for i in range(N) for j in range(i + 1, N)]}
    res = solve(layout, orders=[0, 1, 2], mults=(1, 3), n_roots=2)
    for order, by_mult in res.items():
        print(f"RESULT {acene} N = {N} XR[{order}]: " + ", ".join(f"m{m} {E}" for m, E in by_mult.items()), flush=True)
