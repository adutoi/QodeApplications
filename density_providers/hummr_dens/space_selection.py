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
Selection of the CI spaces of the fragments for XR with hummr's HCI.

Per fragment and (charge, multiplicity) sector, several HCI selections (standalone hummr runs; by default each one after the
first starts from the union selected so far, see select_spaces seed_runs) are combined into one union of configurations (CFGs):
    - the bare, isolated fragment (internal correlation, separated-fragment limit),
    - point charges for the charge-transfer partner: the opposite charge of the sector on every neighbouring
      fragment (one run per neighbour), and the atomic partial charges of the neutral neighbours for the neutral
      sectors (if given),
    - weak uniform electric fields +-F along x, y and z (induction and the leading dispersion part, which needs
      the perpendicular directions as well).
The embedding only biases the selected space: the XR Hamiltonian is built from the bare fragment integrals, and the
densities do not depend on the Hamiltonian.  All runs use the orbitals of the given input (MaxIter 0), so that the
CFGs of the different runs refer to the same orbitals.
Optionally (select_spaces seed_sectors) the first run of a sector starts from the CFGs of the sectors selected before
it, and (given_cfgs, e.g. from spaces_from_other) the spaces of another, slightly distorted molecule are used as they
are or as the seed of the selection.  Every selection directory keeps the input and orbitals it was selected with
(selection_input.inp, selection_orbitals.C0), which spaces_from_other maps onto the orbitals of another molecule.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np


def read_blocks(input_file):
    """hummr input as [(block name, [lines])] (block order and lines kept)"""
    blocks, current = [], None
    for line in Path(input_file).read_text().splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if current is None:
            current = (words[0], [])
            blocks.append(current)
        elif words[0] == "End":
            current = None
        else:
            current[1].append(line.strip())
    return blocks

def write_blocks(blocks, input_file):
    text = ""
    for name, lines in blocks:
        text += name + "\n" + "".join(f"  {line}\n" for line in lines) + "End\n\n"
    Path(input_file).write_text(text)

def _set_keyword(lines, keyword, value):
    """replace (or append) the keyword line, value None removes it"""
    lines[:] = [line for line in lines if line.split()[0].lower() != keyword.lower()]
    if value is not None:
        lines.append(f"{keyword} {value}")

def _get_keyword(lines, keyword):
    for line in lines:
        words = line.split()
        if words[0].lower() == keyword.lower():
            return words[1:]
    return None

def selection_input(base_blocks, charge, mult, n_roots, epsilon, cfgs_out, point_charge_file=None, field=None,
                    hci_options=None, cfgs_in=None):
    """
    blocks of the hummr input of one selection run: the base input (frozen core and active space as for XR), for the
    sector (charge, mult) with HCI (threshold epsilon) at fixed orbitals, optionally with point charges or a field
    """
    blocks = [(name, list(lines)) for name, lines in base_blocks]
    names = [name.lower() for name, _ in blocks]
    general = blocks[names.index("general")][1]
    casscf = blocks[names.index("casscf")][1]
    if "ci" not in names:
        blocks.append(("CI", []))
        names.append("ci")
    ci = blocks[names.index("ci")][1]
    base_charge = int((_get_keyword(general, "Charge") or ["0"])[0])
    n_el = int(_get_keyword(casscf, "NEl")[0]) - (charge - base_charge)
    _set_keyword(general, "Charge", charge)
    _set_keyword(general, "Mult", mult)
    _set_keyword(general, "PointChargeFileName", point_charge_file)
    _set_keyword(general, "ElectricField", None if field is None else " ".join(f"{f:.10e}" for f in field))
    _set_keyword(casscf, "NEl", n_el)
    _set_keyword(casscf, "NRoots", n_roots)
    _set_keyword(casscf, "CISolver", "HCI")
    _set_keyword(casscf, "MaxIter", 0)
    _set_keyword(casscf, "FinalFockians", "false")   # (only the CFGs are needed: no generalized Fockians)
    _set_keyword(ci, "EpsilonHCI", f"{epsilon:.3e}")
    _set_keyword(ci, "HCICFGsFname", cfgs_in)     # (starting CFGs, the selection iterates from there)
    _set_keyword(ci, "HCIWriteCFGsFname", cfgs_out)
    # no HCI-PT2 correction (hummr's default DoHCIPT2 true): only the selected CFGs are used, and the PT2 step was
    # ~25 % of a selection run (pentacene (22,22), EpsilonHCIPT2 1e-6: 36 of 158 s); hci_options can still turn it on
    _set_keyword(ci, "DoHCIPT2", "false")
    # hummr's HCI Davidson stops the program after 50 iterations (default DavidsonMaxIter), which is too few for
    # near-degenerate roots, e.g. tetracene (18,18) anion quartets in CT point charges; hci_options can override it
    _set_keyword(ci, "DavidsonMaxIter", 500)
    for keyword, value in (hci_options or {}).items():
        _set_keyword(ci, keyword, value)
    return blocks

def default_hummr_exe():
    """the standalone hummr executable next to the hummr_python module"""
    import hummr_python
    return str(Path(hummr_python.__file__).resolve().parent / "hummr")

def run_selection(blocks, name, scratch_dir, hummr_exe):
    """runs hummr on the input blocks and returns the selected CFGs (the input has to write them to <name>.cfgs)"""
    scratch_dir = Path(scratch_dir)
    inp, cfgs_file = scratch_dir / f"{name}.inp", scratch_dir / f"{name}.cfgs"
    if os.environ.get("XR_SELECTION_REUSE_RUNS") == "1" and inp.exists() and cfgs_file.exists() \
            and cfgs_file.stat().st_mtime >= inp.stat().st_mtime:
        # (opt-in) a finished run of an identical input, e.g. of a selection that was killed later: reused
        new = scratch_dir / f"{name}.inp.new"
        write_blocks(blocks, new)
        same = new.read_bytes() == inp.read_bytes()
        new.unlink()
        if same:
            print(f"selection {name}: finished run with the same input reused", flush=True)
            return set(cfgs_file.read_text().split())
    if cfgs_file.exists():
        cfgs_file.unlink()
    write_blocks(blocks, inp)
    with open(scratch_dir / f"{name}.out", "w") as out:
        result = subprocess.run([hummr_exe, f"{name}.inp"], cwd=scratch_dir, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not cfgs_file.exists():
        raise RuntimeError(f"hummr selection run {name} failed, see {scratch_dir / (name + '.out')}")
    return set(cfgs_file.read_text().split())

def selection_runs(sector, environments, field_strength, include_fields=True, field_axes="xyz", field_signs=(+1, -1)):
    """
    the independent runs of one sector (charge, mult): [(name, point charges [(q, (x, y, z))] or None, field or None)]
    environments: one environment per position of the (unique) fragment, each a list of neighbouring fragments
                  {"atoms": [(element, (x, y, z)), ...], "partial_charges": [q per atom] or None} with the
                  coordinates in Angstrom in the frame of the hummr input of the fragment
    field_axes, field_signs: the field runs (see select_spaces)
    """
    charge, mult = sector
    runs = [("bare", None, None)]
    for ienv, environment in enumerate(environments):
        if charge != 0:
            # charge-transfer partner: the opposite charge, spread over the atoms of the neighbour
            for ineigh, neighbour in enumerate(environment):
                n_atoms = len(neighbour["atoms"])
                charges = [(-charge / n_atoms, xyz) for _, xyz in neighbour["atoms"]]
                runs.append((f"ct_e{ienv}_n{ineigh}", charges, None))
        else:
            charges = [(q, xyz) for neighbour in environment if neighbour.get("partial_charges") is not None
                       for (_, xyz), q in zip(neighbour["atoms"], neighbour["partial_charges"])]
            if charges:
                runs.append((f"pc_e{ienv}", charges, None))
    for axis, label in enumerate("xyz" if include_fields else ""):
        if label not in field_axes:
            continue
        for sign, sign_label in [(s, "p" if s > 0 else "m") for s in field_signs]:
            field = [0.0, 0.0, 0.0]
            field[axis] = sign * field_strength
            runs.append((f"field_{label}{sign_label}", None, field))
    return [(f"c{charge}_m{mult}_{name}", charges, field) for name, charges, field in runs]

def select_spaces(input_file, sectors, n_roots, epsilon, environments, field_strength=1e-3, scratch_dir="selection",
                  hummr_exe=None, hci_options=None, include_fields=True, field_axes="xyz", field_signs=(+1, -1),
                  seed_runs=True, seed_spaces=None, reuse=True, seed_sectors=False, given_cfgs=None, given_mode="use",
                  parallel_sectors=None):
    """
    Union of the independent HCI selections (see module docstring) for every sector of one (unique) fragment.
    input_file:     hummr input of the fragment (orbital guess, basis, frozen core/active space as for XR)
    sectors:        {charge: [mult, ...]}
    n_roots:        {charge: {mult: number of roots}}, the states the selection is done for
    epsilon:        HCI selection threshold (EpsilonHCI), the same for all runs
    environments:   see selection_runs
    field_strength: F in a.u. (weak-response regime, large enough to change the selection at epsilon)
    include_fields: False skips the six field selections (e.g. environments=[] and False: bare selection only)
    field_axes, field_signs: the field runs done (default all six).  Fewer select the same space where symmetry
                    makes runs redundant, e.g. planar fragments in the xy plane with a pi-only active space: a field
                    along z has no matrix elements within the active space (field_axes="xy"); a centrosymmetric
                    fragment: -F gives the CFGs of +F (field_signs=(+1,)).  (Naphthalene and anthracene, eps 1e-4: the
                    -x, -y, +z and -z runs add no CFG in any sector.)
    seed_runs:      every run of a sector after the first one starts from the union selected so far (HCICFGsFname)
                    instead of the HF/guess configurations, which saves most of its selection iterations; the
                    union is the same up to CFGs near the threshold (a seeded run keeps exploring from the larger
                    space), False: independent runs
    seed_spaces:    {charge: {mult: set of CFGs}} or None: the first (bare) run of a sector starts from these CFGs,
                    e.g. the selected spaces of the same molecule at a slightly different geometry (another crystal
                    site: pentacene 0/2 of the herringbone cluster, 94% common CFGs; the seeded bare run converges in
                    ~4 iterations and lowers the energies below the unseeded selection).  hummr keeps every seed CFG
                    (no deselection), so the union contains the seed.  Takes precedence over seed_sectors for its sectors.
    reuse:          sectors whose union already exists in scratch_dir from a selection with the same settings (the
                    key of the input file contents, epsilon, the roots, environments and field settings, stored as
                    <scratch_dir>/union_c<charge>_m<mult>.key) are read instead of selected again
    seed_sectors:   (default False) the first run of every sector starts from the CFGs of the sectors selected before it
                    (the sectors in the order of increasing |charge|, then multiplicity): those with the same number of
                    electrons directly, those with one electron more / less with one electron removed / added in every
                    possible way (seed_cfgs_from_sectors); only CFGs that can carry the multiplicity.  NOTE: this gives
                    significantly bigger selected spaces (hummr keeps the seed CFGs and selects on top of them, and the
                    ionized / attached CFGs of the neighbouring sectors are many more than a sector selects on its own),
                    with correspondingly more expensive densities and XR terms; the default selects every sector from
                    its own guess configuration.  Moreover a seeded sector adds little to its seed and need not contain
                    the CFGs its own selection finds.  Test (7_triplet_b fragment A, eps 1e-3, bare runs; CSFs plain /
                    seeded): c0 m1 840 / 840 (first, unseeded), c0 m3 1494 / 1234 (not a superset), c+1 m2 909 / 3123,
                    c-1 m2 1437 / 3753 (not a superset)
    given_cfgs:     optional {charge: {mult: set of CFGs}} in the orbitals of this input (e.g. the spaces of a slightly
                    distorted molecule mapped onto them, spaces_from_other), for the sectors they contain:
    given_mode:     "use" (default): given_cfgs is the space of the sector, no selection run;
                    "seed": the selection of the sector starts from given_cfgs (its first run; the union then also
                    contains them, i.e. a superset of the given space)
    parallel_sectors: number of sectors selected at the same time (None: XR_SELECTION_PARALLEL, default 1); not with
                    seed_sectors (the sectors depend on each other then)
    Returns {charge: {mult: set of CFGs}} and writes the unions to <scratch_dir>/union_c<charge>_m<mult>.cfgs
    (to be read with HCICFGsFname).
    """
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    hummr_exe = hummr_exe or default_hummr_exe()
    base_blocks = read_blocks(input_file)
    selected = {}
    block = {name.lower(): lines for name, lines in base_blocks}
    n_orb, n_el0 = int(_get_keyword(block["casscf"], "NOrb")[0]), int(_get_keyword(block["casscf"], "NEl")[0])
    charge0 = int((_get_keyword(block["general"], "Charge") or ["0"])[0])
    import hashlib, json
    # (the orbitals enter through the guess file the input names: its contents are part of the key)
    guess = _get_keyword(block["general"], "OrbGuessName")
    guess_path = None if guess is None else (Path(input_file).parent / guess[0])
    guess_hash = hashlib.sha1(guess_path.read_bytes()).hexdigest() if guess_path is not None and guess_path.exists() else None
    if given_mode not in ("use", "seed"):
        raise ValueError(f"select_spaces: given_mode {given_mode!r} (use or seed)")
    # (the input and orbitals of this selection, for spaces_from_other of a similar molecule)
    (scratch_dir / "selection_input.inp").write_text(Path(input_file).read_text())
    if guess_path is not None and guess_path.exists():
        (scratch_dir / "selection_orbitals.C0").write_bytes(guess_path.read_bytes())
    cfgs_hash = lambda cfgs: None if cfgs is None else hashlib.sha1("\n".join(sorted(cfgs)).encode()).hexdigest()
    order = [(charge, mult) for charge, mults in sectors.items() for mult in mults]
    if seed_sectors:
        order.sort(key=lambda cm: (abs(cm[0]), cm[0] < 0, cm[1]))
    def select_sector(charge, mult):
        """the union of the selection runs of one sector (the loop body of the sectors, see parallel_sectors)"""
        n_el = n_el0 - (charge - charge0)
        given = None if given_cfgs is None else given_cfgs.get(charge, {}).get(mult)
        if given is not None:
            bad = [cfg for cfg in given if len(cfg) != n_orb or sum(map(int, cfg)) != n_el]
            if bad:
                raise ValueError(f"select_spaces: given CFGs of c{charge}_m{mult} do not fit {n_orb} orbitals / {n_el} "
                                 f"electrons (e.g. {bad[0]})")
            given = set(mult_compatible(given, mult))
        seed = set()
        if seed_spaces is not None and seed_spaces.get(charge, {}).get(mult):
            seed = set(seed_spaces[charge][mult])
        elif seed_sectors:
            done = {(c, m): selected[c][m] for c, by_mult in selected.items() for m in by_mult}
            seed = seed_cfgs_from_sectors(done, n_el0, charge0, charge, mult)
        if given is not None and given_mode == "seed":
            seed |= given
        key = hashlib.sha1(json.dumps([Path(input_file).read_text(), charge, mult, n_roots[charge][mult], epsilon,
                                       environments, field_strength, include_fields, field_axes, list(field_signs),
                                       seed_runs, hci_options, guess_hash]
                                      + ([] if not seed else [cfgs_hash(seed)])
                                      + ([] if given is None or given_mode != "use" else ["use", cfgs_hash(given)]),
                                      sort_keys=True, default=str).encode()).hexdigest()
        union_file, key_file = scratch_dir / f"union_c{charge}_m{mult}.cfgs", scratch_dir / f"union_c{charge}_m{mult}.key"
        if reuse and union_file.exists() and key_file.exists() and key_file.read_text().strip() == key:
            union = set(union_file.read_text().split())
            print(f"selection c{charge}_m{mult}: {len(union)} CFGs read from {union_file} "
                  f"(same settings)", flush=True)
            return union
        if n_full_csfs(n_orb, n_el, mult) <= n_roots[charge][mult]:
            # (no more CSFs than roots: nothing to select, and hummr's HCI refuses to start; the full space)
            union = full_cfgs(n_orb, n_el, mult)
            print(f"selection c{charge}_m{mult}: full space ({len(union)} CFGs, "
                  f"{n_full_csfs(n_orb, n_el, mult)} CSFs <= {n_roots[charge][mult]} roots), no selection run",
                  flush=True)
            union_file.write_text("".join(f"{cfg}\n" for cfg in sorted(union)))
            key_file.write_text(key + "\n")
            return union
        if given is not None and given_mode == "use":
            union = given
            print(f"selection c{charge}_m{mult}: {len(union)} given CFGs used (no selection run)", flush=True)
            union_file.write_text("".join(f"{cfg}\n" for cfg in sorted(union)))
            key_file.write_text(key + "\n")
            return union
        union = set()
        if seed:
            print(f"selection c{charge}_m{mult}: seeded with {len(seed)} CFGs"
                  + (" (seed spaces)" if seed_spaces is not None and seed_spaces.get(charge, {}).get(mult)
                     else " (other sectors)" if seed_sectors else "")
                  + (" (given)" if given is not None else ""), flush=True)
        for name, charges, field in selection_runs((charge, mult), environments, field_strength, include_fields,
                                                   field_axes, field_signs):
            point_charge_file = None
            if charges is not None:
                point_charge_file = f"{name}.pc"
                (scratch_dir / point_charge_file).write_text(
                    "".join(f"{q:.10f} {x:.10f} {y:.10f} {z:.10f}\n" for q, (x, y, z) in charges))
            cfgs_in = None
            start = (union if seed_runs else set()) | (seed if not union else set())
            if start:
                cfgs_in = f"{name}.seed.cfgs"
                (scratch_dir / cfgs_in).write_text("".join(f"{cfg}\n" for cfg in sorted(start)))
            blocks = selection_input(base_blocks, charge, mult, n_roots[charge][mult], epsilon, f"{name}.cfgs",
                                     point_charge_file=point_charge_file, field=field, hci_options=hci_options,
                                     cfgs_in=cfgs_in)
            cfgs = run_selection(blocks, name, scratch_dir, hummr_exe)
            print(f"selection {name}: {len(cfgs)} CFGs ({len(cfgs - union)} new)", flush=True)
            union |= cfgs
        union_file.write_text("".join(f"{cfg}\n" for cfg in sorted(union)))
        key_file.write_text(key + "\n")
        return union

    # the sectors are independent (unless seed_sectors): parallel_sectors > 1 (or XR_SELECTION_PARALLEL) runs that many
    # sectors at the same time, each in its own hummr process with the OpenMP threads of the environment (e.g. 4 x 16
    # threads; the memory of the runs adds up)
    n_par = parallel_sectors if parallel_sectors is not None else int(os.environ.get("XR_SELECTION_PARALLEL", "1") or 1)
    if seed_sectors or n_par <= 1 or len(order) <= 1:
        for charge, mult in order:
            selected.setdefault(charge, {})[mult] = select_sector(charge, mult)
    else:
        from concurrent.futures import ThreadPoolExecutor
        print(f"selection: {len(order)} sectors, {min(n_par, len(order))} at a time", flush=True)
        with ThreadPoolExecutor(max_workers=min(n_par, len(order))) as pool:
            futures = [(charge, mult, pool.submit(select_sector, charge, mult)) for charge, mult in order]
            for charge, mult, future in futures:
                selected.setdefault(charge, {})[mult] = future.result()
    return selected

def read_spaces(directory, sectors):
    """
    reads the selected CI spaces written by select_spaces (<directory>/union_c<charge>_m<mult>.cfgs), e.g. to reuse
    them for other geometries of a scan: {charge: {mult: set of CFGs}} for the sectors {charge: [mult, ...]}
    """
    directory = Path(directory)
    selected = {}
    for charge, mults in sectors.items():
        for mult in mults:
            cfgs_file = directory / f"union_c{charge}_m{mult}.cfgs"
            if not cfgs_file.exists():
                raise FileNotFoundError(f"no selected CI space {cfgs_file} (run the selection first, e.g. run_xr with "
                                        f"hci_epsilon and selection_dir={str(directory)!r})")
            selected.setdefault(charge, {})[mult] = set(cfgs_file.read_text().split())
    return selected

def n_csfs(cfgs, mult):
    """number of CSFs of the multiplicity in the given CFGs (genealogical, f(N, S) per CFG with N open shells)"""
    from math import comb
    two_s = mult - 1
    total = 0
    for cfg in cfgs:
        n_open = cfg.count("1")
        if n_open >= two_s and (n_open - two_s) % 2 == 0:
            k = (n_open - two_s) // 2
            total += comb(n_open, k) - (comb(n_open, k - 1) if k > 0 else 0)
    return total

def n_full_csfs(n_orb, n_el, mult):
    """number of CSFs of n_el electrons in n_orb orbitals with multiplicity mult (Weyl-Paldus formula)"""
    from math import comb
    two_s = mult - 1
    if n_el < 0 or n_el > 2 * n_orb or two_s > n_el or (n_el - two_s) % 2:
        return 0
    return (two_s + 1) * comb(n_orb + 1, (n_el - two_s) // 2) * comb(n_orb + 1, (n_el + two_s) // 2 + 1) // (n_orb + 1)

def full_cfgs(n_orb, n_el, mult):
    """all CFGs (strings of the orbital occupations 0, 1, 2) of n_el electrons in n_orb orbitals with CSFs of
    multiplicity mult (for small spaces only: enumerates all occupations)"""
    from itertools import product
    return {"".join(map(str, occ)) for occ in product((0, 1, 2), repeat=n_orb)
            if sum(occ) == n_el and n_csfs(["".join(map(str, occ))], mult) > 0}

def mult_compatible(cfgs, mult):
    """the CFGs with at least one CSF of the multiplicity (open shells >= 2S, same parity)"""
    return [cfg for cfg in cfgs if n_csfs([cfg], mult) > 0]

def shift_cfgs(cfgs, delta):
    """the CFGs with one electron removed (delta = -1) or added (delta = +1) in every possible orbital"""
    if delta not in (-1, +1):
        raise ValueError(f"shift_cfgs: delta {delta} (+1 or -1)")
    out = set()
    for cfg in cfgs:
        for i, occ in enumerate(cfg):
            new = int(occ) + delta
            if 0 <= new <= 2:
                out.add(cfg[:i] + str(new) + cfg[i + 1:])
    return out

def seed_cfgs_from_sectors(done, n_el0, charge0, charge, mult):
    """
    seed CFGs of the sector (charge, mult) from the sectors selected so far (done: {(charge, mult): CFGs}): those with
    the same number of electrons directly, those with one electron more / less through shift_cfgs; only CFGs that can
    carry the multiplicity (select_spaces seed_sectors)
    """
    seed = set()
    for (c, m), cfgs in done.items():
        delta = c - charge          # (electrons of this sector minus those of the selected one)
        if delta == 0:
            seed |= set(cfgs)
        elif abs(delta) == 1:
            seed |= shift_cfgs(cfgs, delta)
    return set(mult_compatible(seed, mult))

def relabel_cfgs(cfgs, perm):
    """CFGs in the orbitals of another molecule -> in the own orbitals: own orbital j = other orbital perm[j]"""
    return {"".join(cfg[i] for i in perm) for cfg in cfgs}

def spaces_from_other(other_dir, input_file, ao_overlap, sectors, min_overlap=0.9, printout=print):
    """
    The selected spaces of another (e.g. slightly distorted) molecule, mapped onto the active orbitals of this one.
    other_dir:   a selection directory of select_spaces (union_c<chg>_m<mult>.cfgs, selection_input.inp,
                 selection_orbitals.C0) of a molecule with the same atoms in the same order and frame (aligned
                 coordinates: the orbitals are compared through the AO overlap of this geometry), basis and active
                 space
    input_file:  the hummr input of this molecule (its OrbGuessName orbitals, as for select_spaces)
    ao_overlap:  the AO overlap matrix at the geometry of this molecule
    sectors:     {charge: [mult, ...]}: the sectors wanted (those missing in other_dir are left out)
    The active orbitals are matched by their overlap M = C_other^T S_AO C_own (the AO overlap of this geometry; for a
    small distortion close to a signed permutation): the assignment with the largest |M| (linear_sum_assignment), the
    CFG strings relabelled accordingly.  If an assigned |M| is below min_overlap (orbitals that mix under the distortion,
    e.g. near-degenerate ones, or a different active space), the mapping is not unique and nothing is returned.
    Tested (cached 1e-5 selections of the N2-activation b cut): 7_triplet_b <-> 7_singlet_b (atoms displaced by up to
    0.58 A): smallest assigned |M| 0.91 / 0.92, the mapped spaces contain 87 - 93 % of the CSFs the other point
    selects itself (fragment B 100 %); TS3_4_b <-> 4_b (other frame, 12 A): |M| < 0.06, rejected.
    Returns ({charge: {mult: set of CFGs}} or None, report string).
    """
    from scipy.optimize import linear_sum_assignment
    from hummr_dens.pybind_interface import frozen_core_from_input
    other_dir = Path(other_dir)
    files = [other_dir / "selection_input.inp", other_dir / "selection_orbitals.C0"]
    if not all(f.exists() for f in files):
        return None, f"{other_dir}: no selection_input.inp / selection_orbitals.C0 (selected before they were written)"

    def orbitals(path):
        with open(path, "rb") as fh:
            shape = tuple(int(n) for n in np.fromfile(fh, dtype=np.int32, count=2))
            return np.fromfile(fh, dtype=float, count=shape[0] * shape[1]).reshape(shape)
    guess = None
    for name, lines in read_blocks(input_file):
        if name.lower() == "general":
            guess = _get_keyword(lines, "OrbGuessName")
    if guess is None:
        return None, f"{input_file}: no OrbGuessName"
    own_path = Path(guess[0]) if Path(guess[0]).is_absolute() else Path(input_file).parent / guess[0]
    C_own, C_other = orbitals(own_path), orbitals(files[1])
    S = np.asarray(ao_overlap)
    if C_own.shape[0] != S.shape[0] or C_other.shape[0] != S.shape[0]:
        return None, f"AO dimensions differ (own {C_own.shape[0]}, other {C_other.shape[0]}, overlap {S.shape[0]})"
    core_own, act_own, nel_own, chg_own = frozen_core_from_input(input_file, C_own.shape[1])
    core_oth, act_oth, nel_oth, chg_oth = frozen_core_from_input(files[0], C_other.shape[1])
    if (act_own, nel_own, chg_own) != (act_oth, nel_oth, chg_oth):
        return None, (f"different active spaces (own {act_own} orbitals / {nel_own} electrons / charge {chg_own}, other "
                      f"{act_oth} / {nel_oth} / {chg_oth})")
    M = C_other[:, core_oth:core_oth + act_oth].T @ S @ C_own[:, core_own:core_own + act_own]
    rows, cols = linear_sum_assignment(-np.abs(M))
    perm = np.empty(act_own, int)
    perm[cols] = rows
    assigned = np.abs(M[perm, np.arange(act_own)])
    report = (f"active orbitals mapped (smallest assigned |overlap| {assigned.min():.3f}, orbital {int(assigned.argmin())}"
              + ("" if np.array_equal(perm, np.arange(act_own)) else f"; reordered: {[int(i) for i in perm]}") + ")")
    if assigned.min() < min_overlap:
        return None, report + f": below {min_overlap}, the orbitals do not correspond one to one"
    out = {}
    for charge, mults in sectors.items():
        for mult in mults:
            f = other_dir / f"union_c{charge}_m{mult}.cfgs"
            if f.exists():
                out.setdefault(charge, {})[mult] = relabel_cfgs(f.read_text().split(), perm)
    return out, report

def selected_csf_indices(csf_layout, selected):
    """
    CSF indices of the selected CFGs in the complete CSF space of every sector, e.g. to run the existing (FCI)
    density engine in the selected space.  csf_layout: {charge: {mult: [(cfg, pos, dim)]}} (HummrXRFragment.csf_layout)
    """
    indices = {}
    for charge, mults in selected.items():
        for mult, cfgs in mults.items():
            layout = csf_layout[charge][mult]
            missing = cfgs - {cfg for cfg, _, _ in layout}
            if missing:
                raise ValueError(f"selected CFGs {sorted(missing)[:3]}... are not part of sector (chg {charge}, mult {mult})")
            indices.setdefault(charge, {})[mult] = np.array([pos + mu for cfg, pos, dim in layout if cfg in cfgs
                                                             for mu in range(dim)], dtype=int)
    return indices

def project_states(vecs, indices, n_keep, thresh=1e-8):
    """the vectors projected onto the CSFs indices and orthonormalized (in order), at most n_keep of them"""
    out = []
    for vec in vecs:
        v = np.zeros_like(np.asarray(vec, dtype=float))
        v[indices] = np.asarray(vec, dtype=float)[indices]
        for u in out:
            v -= (u @ v) * u
        norm = np.linalg.norm(v)
        if norm > thresh:
            out.append(v / norm)
        if len(out) == n_keep:
            break
    return out
