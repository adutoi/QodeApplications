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
N-fragment XR with dimer interactions (supersystem_xr.py) from the pair matrices of run_xr(pair_export=...).

Two kinds of exports are read:
  - identical fragments (stacks, xr_workflow.run_xr without fragments): one export with the states of fragment 0 on
    both sides and one displacement per label (H1_iso.npy, e_iso a number);
  - different fragments (run_xr with fragments=[A, B]): one export per pair at its own geometry (info["hetero"],
    H1_iso_A/B.npy, e_iso [A, B], the sectors and active electron numbers of both fragments).

solve(layout, ...) solves a given layout; run(fragments, ...) does the whole workflow for different fragments:
  pass 1  every pair (i, j), i < j, optimized as a dimer (run_xr, states_out);
  union   the states of every fragment from all its pairs: per sector the orthonormal basis of their span (directions
          of the other pairs' states outside the span kept above union_tol), so that every pair uses the same states
          of a fragment;
  pass 2  every pair with these states fixed (states_in, max_iter = 0, no overlap truncation) and pair_export;
  solve   the N-fragment problem (SupersystemXR), optionally next to the supersystem reference (FCI / HCI).
"""
import os
import json
import xr_paths    # (the QodeApplications directories on sys.path)
import time
import pickle
import itertools
import numpy as np

from supersystem_xr import Fragment, PairTerm, SupersystemXR


# ----------------------------------------------------------------------------------------------------------------------
# the N-fragment problem from the exports
# ----------------------------------------------------------------------------------------------------------------------

def _side(info, d_exp, side):
    """(sectors, H1_iso, e_iso, n_elec) of fragment A (side 0) or B (side 1) of an export"""
    if info.get("hetero"):
        tag = "AB"[side]
        return ([tuple(x) for x in info["sectors"][side]], np.load(f"{d_exp}/H1_iso_{tag}.npy"), info["e_iso"][side],
                int(info["n_elec"][side]))
    n_elec = int(info.get("n_elec", os.environ.get("XR_FRAG_NELEC", "0")))
    return [tuple(x) for x in info["sectors"]], np.load(f"{d_exp}/H1_iso.npy"), info["e_iso"], n_elec


def solve(layout, orders=None, mults=(1, 3), n_roots=2, target_charge=0, tol=1e-6, max_size=None, log=print):
    """
    the lowest n_roots roots of every XR order and total multiplicity: layout {"n_frag": N, "pairs": [{"i", "j",
    "export": directory, "label": label of the pair in the export}]} (i < j, fragment i is A of the export);
    a fragment's sectors, isolated monomer and e_iso are taken from the first pair it appears in (and checked
    against the others).  Returns {order: {mult: [total energies]}}
    """
    N = int(layout["n_frag"])
    infos = {}
    def info_of(d):
        if d not in infos:
            infos[d] = json.load(open(f"{d}/info.json"))
        return infos[d]
    frag_data = [None] * N
    for p in layout["pairs"]:
        info = info_of(p["export"])
        for f, side in ((p["i"], 0), (p["j"], 1)):
            data = _side(info, p["export"], side)
            if frag_data[f] is None:
                frag_data[f] = data
            else:
                if data[0] != frag_data[f][0]:
                    raise ValueError(f"fragment {f}: sectors {data[0]} of {p['export']} differ from {frag_data[f][0]}")
                dev = np.abs(data[1] - frag_data[f][1]).max()
                if dev > 1e-6:
                    log(f"WARNING: fragment {f}: isolated monomer of {p['export']} differs by {dev:.1e}")
    if any(d is None for d in frag_data):
        raise ValueError("every fragment has to be in at least one pair")
    frags = [Fragment(s, H1, n_el) for s, H1, _, n_el in frag_data]
    e_iso = [d[2] for d in frag_data]
    orders = orders if orders is not None else info_of(layout["pairs"][0]["export"])["orders"]
    results = {}
    for order in orders:
        pairs = []
        E_nuc = sum(e_iso)
        for p in layout["pairs"]:
            info, d, label = info_of(p["export"]), p["export"], str(p.get("label", "pair"))
            tag = f"d{label}_o{order}"
            H2s = {m: np.load(f"{d}/H2_{tag}_m{m}.npy", mmap_mode="r") for m in info["pair_mults"]}
            pairs.append(PairTerm(p["i"], p["j"], H2s, np.load(f"{d}/H1A_{tag}.npy") - frag_data[p["i"]][1],
                                  np.load(f"{d}/H1B_{tag}.npy") - frag_data[p["j"]][1]))
            n00, n10, n11 = info["nuc_full"][label]
            E_nuc += n10 + (n00 - e_iso[p["i"]]) + (n11 - e_iso[p["j"]])
        for mult in mults:
            t0 = time.time()
            H = SupersystemXR(frags, pairs, target_charge=target_charge, target_mult=mult)
            log(f"XR[{order}] multiplicity {mult}: {H.describe()}")
            w, _ = H.davidson(n_roots, tol=tol, max_size=max_size or max(4 * n_roots, 20))
            log(f"XR[{order}] multiplicity {mult} roots (total energies): " + ", ".join(f"{x + E_nuc:.10f}" for x in w)
                + f"   ({time.time() - t0:.1f} s)")
            results.setdefault(order, {})[mult] = [float(x + E_nuc) for x in w]
            H = None
    return results


# ----------------------------------------------------------------------------------------------------------------------
# the workflow for different fragments
# ----------------------------------------------------------------------------------------------------------------------

def union_states(state_sets, tol=0.1):
    """per (chg, mult) the orthonormal basis of the span of the first set and the directions of the others outside
    it with a norm above tol (the states of one fragment from several pairs)"""
    out = {}
    keys = {(c, m) for st in state_sets for c, by_m in st.items() for m in by_m}
    for chg, mult in sorted(keys):
        Q = None
        for st in state_sets:
            vecs = [np.asarray(v) for v in st.get(chg, {}).get(mult, [])]
            if not vecs:
                continue
            V = np.stack(vecs, axis=1)
            if Q is None:
                Q = np.linalg.qr(V)[0]
                continue
            R = V - Q @ (Q.T @ V)
            R = R - Q @ (Q.T @ R)
            U, sv, _ = np.linalg.svd(R, full_matrices=False)
            keep = sv > tol
            if keep.any():
                Q = np.hstack([Q, U[:, keep]])
        out.setdefault(chg, {})[mult] = [Q[:, k].copy() for k in range(Q.shape[1])]
    return out


def _pair_mult(fa, fb):
    """the lowest pair multiplicity of the fragments' ground sectors (first multiplicity listed for the fragment's
    charge), the target of the pair optimization"""
    ma, mb = fa["sectors"][fa["charge"]][0], fb["sectors"][fb["charge"]][0]
    return abs(ma - mb) + 1


def run(fragments, workdir, run_xr_kw, basis, aux, name="sys", pairs=None, orders=(0, 1, 2), mults=(1,), n_roots=1,
        max_iter=50, union_tol=0.1, ref=None, ref_eps=None, ints="RI", log=print):
    """
    N-fragment XR with dimer interactions for different fragments (module doc).
    fragments: [{"name", "atoms": [(sym, xyz)], "C0", "n_core", "n_act", "charge" (charge of the fragment in the
               supersystem; also the sector of its ground state), "sectors": {chg: [mult]}}] (xr_inputs.build)
    pairs:     [(i, j)], default all; run_xr_kw: the keyword arguments of the pair runs (xr_workflow.run_xr; basis,
               fragments, states, orders and pair_export are set here); ref: None, "FCI" or "HCI" (ref_eps)
    Returns {"xr": {order: {mult: energies}}, "ref": {mult: energies}}
    """
    from xr_inputs import build
    from xr_workflow import run_xr
    from state_solver_csf import save_states
    os.makedirs(workdir, exist_ok=True)
    workdir = os.path.abspath(workdir)
    fragments = [dict(f, sectors={int(c): list(m) for c, m in f["sectors"].items()}, charge=int(f["charge"])) for f in fragments]
    N = len(fragments)
    pairs = sorted(tuple(sorted(p)) for p in (pairs or itertools.combinations(range(N), 2)))
    total_charge = sum(int(f["charge"]) for f in fragments)
    def pair_frags(i, j, d):
        paths = build([fragments[i], fragments[j]], basis, aux, d, f"{name}_{i}{j}", mults=[1], ints=ints)
        return [{"name": fragments[f]["name"], "hummr_input": p, "atoms": fragments[f]["atoms"],
                 "sectors": {int(c): list(m) for c, m in fragments[f]["sectors"].items()}}
                for f, p in zip((i, j), paths["frag"])]
    kw = dict(run_xr_kw)
    kw.update(basis=basis, xr_order_final=list(orders))
    # pass 1: the pair optimizations
    states_of = {f: [] for f in range(N)}
    layout_of = {}
    for i, j in pairs:
        d = f"{workdir}/pair_{i}{j}"
        st_file = f"{d}/states_opt.pkl"
        if not os.path.exists(st_file):
            os.makedirs(d, exist_ok=True)
            cwd = os.getcwd()
            os.chdir(d)
            try:
                run_xr(0.0, max_iter, fragments=pair_frags(i, j, d), target_multiplicity=_pair_mult(fragments[i], fragments[j]),
                       target_charge=int(fragments[i]["charge"]) + int(fragments[j]["charge"]), states_out=st_file, **kw)
            finally:
                os.chdir(cwd)
        data = pickle.load(open(st_file, "rb"))
        for f, k in ((i, 0), (j, 1)):
            states_of[f].append(data["states"][k])
            layout_of[f] = data["csf_layout"][k] if isinstance(data["csf_layout"], (list, tuple)) else data["csf_layout"]
        log(f"pass 1: pair ({i}, {j}) states from {st_file}")
    union = {f: union_states(states_of[f], union_tol) for f in range(N)}
    for f in range(N):
        log(f"fragment {f} ({fragments[f]['name']}): union of the states of {len(states_of[f])} pair(s):",
            {c: {m: len(v) for m, v in by_m.items()} for c, by_m in union[f].items()})
    # pass 2: the pair exports with the common states
    layout = {"n_frag": N, "pairs": []}
    for i, j in pairs:
        d = f"{workdir}/pair_{i}{j}"
        exp = f"{d}/export"
        if not os.path.exists(f"{exp}/info.json"):
            st_in = f"{d}/states_union.pkl"
            save_states(st_in, [union[i], union[j]], [layout_of[i], layout_of[j]])
            cwd = os.getcwd()
            os.chdir(d)
            kw2 = dict(kw, overlap_min_eigval=None, overlap_reoptimize=False)
            try:
                run_xr(0.0, 0, fragments=pair_frags(i, j, d), target_multiplicity=_pair_mult(fragments[i], fragments[j]),
                       target_charge=int(fragments[i]["charge"]) + int(fragments[j]["charge"]), states_in=st_in,
                       pair_export={"dir": exp, "orders": list(orders)}, **kw2)
            finally:
                os.chdir(cwd)
        layout["pairs"].append({"i": i, "j": j, "export": exp, "label": "pair"})
    json.dump(layout, open(f"{workdir}/layout.json", "w"), indent=1)
    result = {"xr": solve(layout, orders=list(orders), mults=mults, n_roots=n_roots, target_charge=total_charge, log=log),
              "ref": {}}
    if ref:
        import re, subprocess
        paths = build(fragments, basis, aux, f"{workdir}/ref", name, mults=list(mults), charge=total_charge,
                      eps=ref_eps if ref == "HCI" else None, n_roots=n_roots, ints=ints)
        for mult in mults:
            inp = paths["ref"][mult, ref]
            log_f = inp[:-4] + ".out"
            if not os.path.exists(log_f) or "Final CASSCF energy" not in open(log_f).read():
                with open(log_f, "w") as fh:
                    subprocess.run(["hummr", inp], stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.dirname(inp), check=True)
            E = [float(x) for x in re.findall(r"State +\d+: +Total energy += +(-?\d+\.\d+)", open(log_f).read())]
            result["ref"][mult] = E[:n_roots]
            log(f"reference {ref} multiplicity {mult}: {E[:n_roots]}")
    json.dump({"xr": {str(o): {str(m): e for m, e in r.items()} for o, r in result["xr"].items()},
               "ref": {str(m): e for m, e in result["ref"].items()}}, open(f"{workdir}/result.json", "w"), indent=1)
    return result
