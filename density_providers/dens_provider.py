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



def reorder_to_layout(vecs, cfgs, dims, layout, sector):
    """the worker's vectors (CSF blocks in the order cfgs, dims) in the CSF order of layout [(cfg, pos, dim)]"""
    import numpy as np
    if len(cfgs) == len(layout) and all(c == l[0] for c, l in zip(cfgs, layout)):
        if any(int(d) != l[2] for d, l in zip(dims, layout)):
            raise RuntimeError(f"solve worker {sector}: CSF counts differ from the main process")
        return [np.ascontiguousarray(v) for v in vecs]
    if len(cfgs) != len(layout):
        raise RuntimeError(f"solve worker {sector}: {len(cfgs)} CFGs, the main process {len(layout)}")
    src = {}
    pos = 0
    for c, d in zip(cfgs, dims):
        src[str(c)] = (pos, int(d))
        pos += int(d)
    perm = np.empty(pos, dtype=np.int64)
    for cfg, p, d in layout:
        q, dq = src[cfg]
        if dq != d:
            raise RuntimeError(f"solve worker {sector}: CFG {cfg} has {dq} CSFs, the main process {d}")
        perm[p:p + d] = np.arange(q, q + d)
    return [np.ascontiguousarray(v[perm]) for v in vecs]


def _cgroup_limit():
    """the memory limit of this process's cgroup (systemd-run MemoryMax of run_capped.sh), or None"""
    try:
        with open("/proc/self/cgroup") as f:
            path = f.read().strip().split("::")[-1]
        with open(f"/sys/fs/cgroup{path}/memory.max") as f:
            v = f.read().strip()
        return None if v == "max" else float(v)
    except (OSError, ValueError, IndexError):
        return None


def _rss():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) * 1024
    return 0


def solve_selected_sectors(frags):
    """
    The initial CI solves of the selected sectors of all fragments in worker processes (hummr_dens/solve_worker.py,
    OMP_NUM_THREADS threads each), largest sectors first; returns {fragment index: {(chg, mult): (vectors, cfgs, dims)}}.
    The sectors are independent and the workers do the same HCI solve as the main process (identical vectors up to the
    sign/rotation freedom of the eigensolver).  2026-12-10:
      - workers also for a single process at a time (XR_SOLVE_PARALLEL=1): each solve's memory goes back to the system
        with its process (the in-process solves of the tetracene (18,18) dimer at EpsilonHCI 2e-5 left 64 GB of free
        arena pages); XR_SOLVE_IN_PROCESS=1: the old in-process solves (returns {})
      - checkpoint: the result of every sector is kept in solve_workers/cache/ under a hash of the job (input file
        contents, sector, roots, CFGs, hummr module); a rerun (e.g. after a crash in the sweeps) reads it instead of
        solving again (the 8 solves of that run took 19 h).  XR_SOLVE_CACHE=0: neither read nor written
      - memory-aware parallelism: at most XR_SOLVE_PARALLEL (default XR_SELECTION_PARALLEL, else 1) workers, and a
        further one only starts if the estimated peaks of all running ones fit XR_SOLVE_MEMORY_BYTES (default 85% of
        the cgroup limit minus the main process's RSS; none: no memory limit).  The estimate is bytes per CFG (per
        multiplicity, else the largest ratio, x 1.25) from the peaks the finished workers report; until the first
        worker of the run has finished (or with XR_SOLVE_PEAK_PER_CFG given) only one runs
    2026-12-12: also the complete (unselected) sectors with roots (XR_SOLVE_COMPLETE=auto, the default: for active
    spaces with NOrb >= XR_SOLVE_COMPLETE_NORB = 12, 1: always, 0: in process as before), one
    worker at a time (no CFG count for the estimate): the in-process complete (14,14) solves of the anthracene pair
    (sectors up to 5.0 M CSFs) were killed at the 110 GB cap when fragment 1 started; the intermediate sectors of a
    complete fragment then only get their spaces in the main process (0 roots, as with skip_solve)
    """
    import os, sys, json, subprocess, time, hashlib, threading, re
    from pathlib import Path
    import numpy as np
    if os.environ.get("XR_SOLVE_IN_PROCESS", "0") == "1":
        return {}
    n_par = max(int(os.environ.get("XR_SOLVE_PARALLEL", os.environ.get("XR_SELECTION_PARALLEL", "1")) or 1), 1)
    use_cache = os.environ.get("XR_SOLVE_CACHE", "1") != "0"
    complete = os.environ.get("XR_SOLVE_COMPLETE", "auto")    # 1: all, 0: none, auto: NOrb >= XR_SOLVE_COMPLETE_NORB

    def complete_in_workers(input_file):
        if complete in ("0", "1"):
            return complete == "1"
        try:                                     # (a worker's start, ~2.5 s, dominates the small complete solves)
            norb = int(re.search(r"^\s*NOrb\s+(\d+)", Path(input_file).read_text(), re.M | re.I).group(1))
        except (OSError, AttributeError, ValueError):
            return False
        return norb >= int(os.environ.get("XR_SOLVE_COMPLETE_NORB", "12"))
    jobs = []
    for i, frag in enumerate(frags):
        sel = frag[4] if len(frag) > 4 else None
        if sel is None and not complete_in_workers(frag[1]):
            continue
        for chg, by_mult in frag[2].items():
            for mult, n in by_mult.items():
                if sel is None:                  # complete sector: cfgs None
                    if n > 0:
                        jobs.append((i, int(chg), int(mult), int(n), None, str(frag[1])))
                    continue
                cfgs = sel.get(chg, {}).get(mult)
                if n > 0 and cfgs:
                    jobs.append((i, int(chg), int(mult), int(n), sorted(cfgs), str(frag[1])))
    if not jobs:
        return {}
    jobs.sort(key=lambda j: -len(j[4]) if j[4] is not None else 0)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    for k in ("LD_PRELOAD", "HEAPPROFILE"):     # heap profiling (tcmalloc) only in the parent process
        env.pop(k, None)
    try:                                         # (without importing it: pybind_interface sets it up first)
        import importlib.util
        mod = Path(importlib.util.find_spec("hummr_python").origin).stat()
        module_tag = f"{mod.st_size}_{int(mod.st_mtime)}"
    except (ImportError, AttributeError, OSError, TypeError):
        module_tag = "?"
    mem_env = os.environ.get("XR_SOLVE_MEMORY_BYTES")
    cg = _cgroup_limit()
    mem_limit = float(mem_env) if mem_env else (0.85 * cg - _rss() if cg else None)
    ratio = {}                                   # mult -> peak bytes per CFG (max over the finished workers)
    if os.environ.get("XR_SOLVE_PEAK_PER_CFG"):
        ratio[None] = float(os.environ["XR_SOLVE_PEAK_PER_CFG"])
    t0 = time.perf_counter()
    print(f"initial solves: {len(jobs)} sectors ({sum(j[4] is None for j in jobs)} complete) in worker processes, at most {min(n_par, len(jobs))} at a time "
          f"({env.get('OMP_NUM_THREADS', '?')} threads each), memory for the workers "
          f"{'unlimited' if mem_limit is None else f'{mem_limit / 1e9:.1f} GB'}, cache {'on' if use_cache else 'off'}",
          flush=True)

    def estimate(job):
        if job[4] is None:                       # complete sector: size unknown here, alone
            return None
        r = ratio.get(job[2]) or max(ratio.values(), default=None)
        return None if r is None else 1.25 * r * len(job[4])

    def cache_file(job):
        i, chg, mult, n, cfgs, input_file = job
        h = hashlib.sha1()
        h.update(Path(input_file).read_bytes())
        h.update(json.dumps([chg, mult, n, module_tag]).encode())
        h.update(b"<complete>" if cfgs is None else "\n".join(cfgs).encode())
        d = Path(input_file).resolve().parent / "solve_workers" / "cache"
        return d / f"c{chg}_m{mult}_n{n}_{h.hexdigest()[:20]}.npz"

    def run(job):
        i, chg, mult, n, cfgs, input_file = job
        wdir = Path(input_file).resolve().parent / "solve_workers"
        wdir.mkdir(exist_ok=True)
        tag = f"f{i}_{Path(input_file).stem}_c{chg}_m{mult}"
        out = wdir / f"{tag}.npz"
        with open(wdir / f"{tag}.json", "w") as f:
            json.dump({"input_file": str(Path(input_file).resolve()), "charge": chg, "mult": mult, "n_roots": n,
                       "cfgs": cfgs, "out": str(out)}, f)
        t = time.perf_counter()
        with open(wdir / f"{tag}.log", "w") as log:
            r = subprocess.run([sys.executable, "-m", "hummr_dens.solve_worker", str(wdir / f"{tag}.json")],
                               stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(wdir))
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"solve worker {tag} failed (exit {r.returncode}), see {wdir / (tag + '.log')}")
        peak = None
        with open(wdir / f"{tag}.log") as log:
            for line in log:
                if line.startswith("SOLVEWORKER") and "roots in" in line:
                    print(f"{line.strip()} (wall {time.perf_counter() - t:.1f} s)", flush=True)
                    m = re.search(r"peak ([0-9.]+) GB", line)
                    peak = float(m.group(1)) * 1e9 if m else None
        if use_cache:
            c = cache_file(job)
            c.parent.mkdir(exist_ok=True)
            os.replace(out, c)
            out = c
        d = np.load(out)
        res = (d["vectors"], [str(c) for c in d["cfgs"]], d["dims"])
        if not use_cache:
            out.unlink()
        return res, peak

    any_module = os.environ.get("XR_SOLVE_CACHE_ANY_MODULE", "") == "1"

    def matching_checkpoint(job):
        """XR_SOLVE_CACHE_ANY_MODULE=1 (2026-12-14): a checkpoint of the sector written with another hummr module
        (the key contains the module's size and time, a rebuild for diagnostics alone changes it) whose stored CFGs
        are exactly the job's (as a set); for the user's reruns where the solver is known to be unchanged"""
        i, chg, mult, n, cfgs, input_file = job
        if cfgs is None:
            return None
        want = set(cfgs)
        for c in sorted((Path(input_file).resolve().parent / "solve_workers" / "cache").glob(f"c{chg}_m{mult}_n{n}_*.npz")):
            try:
                stored = np.load(c)["cfgs"]
            except (OSError, ValueError, KeyError):
                continue
            if len(stored) == len(want) and set(str(x) for x in stored) == want:
                return c
        return None

    presolved = {}
    pending = []
    for job in jobs:
        c = cache_file(job) if use_cache else None
        if c is not None and not c.exists() and any_module:
            c = matching_checkpoint(job) or c
        if c is not None and c.exists():
            d = np.load(c)
            presolved.setdefault(job[0], {})[(job[1], job[2])] = (d["vectors"], [str(x) for x in d["cfgs"]], d["dims"])
            print(f"initial solve f{job[0]} c{job[1]}_m{job[2]}: read from the checkpoint {c.name}", flush=True)
        else:
            pending.append(job)
    lock = threading.Condition()
    running = {}                                 # id(job) -> estimate (None: unknown)
    errors = []

    def worker(job):
        try:
            res, peak = run(job)
            with lock:
                presolved.setdefault(job[0], {})[(job[1], job[2])] = res
                if peak is not None and job[4] is not None:
                    ratio[job[2]] = max(ratio.get(job[2], 0.0), peak / len(job[4]))
        except Exception as e:                   # (re-raised in the main thread)
            with lock:
                errors.append(e)
        finally:
            with lock:
                running.pop(id(job), None)
                lock.notify_all()

    def may_start(job):
        if not running:
            return True
        if len(running) >= n_par:
            return False
        est = estimate(job)
        if est is None or any(v is None for v in running.values()):
            return False
        return mem_limit is None or sum(running.values()) + est <= mem_limit

    threads = []
    with lock:
        while pending or running:
            if errors:
                break
            started = False
            for job in list(pending):
                if may_start(job):
                    pending.remove(job)
                    running[id(job)] = estimate(job)
                    est = running[id(job)]
                    print(f"initial solve f{job[0]} c{job[1]}_m{job[2]} "
                          f"({'complete' if job[4] is None else f'{len(job[4])} CFGs'}) started, "
                          f"{len(running)} running, estimated peak "
                          f"{'unknown' if est is None else f'{est / 1e9:.1f} GB'}", flush=True)
                    th = threading.Thread(target=worker, args=(job,), daemon=True)
                    th.start()
                    threads.append(th)
                    started = True
                    break
            if not started:
                lock.wait(timeout=30)
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    print(f"initial solves done after {time.perf_counter() - t0:.1f} s", flush=True)
    return presolved


class DensBackend:
    def __init__(self, backend):
        self.backend = backend

    def init_backend(self, frags, skip_solve=None):
        """skip_solve: per fragment None or the set of sectors (chg, mult) whose states are read from a file instead
        (states_in of run_xr): hummr builds their CSF spaces (and those of the intermediate sectors) without solving
        them (0 roots, empty states returned for them); the other sectors are solved as usual"""
        if self.backend == "hummr":
            from hummr_dens.pybind_interface import HummrXREngine

            self.engine = HummrXREngine()
            #engine.configure()

            # frags should be [frag_name, input_file, roots, xr_level] or
            # [frag_name, input_file, roots, xr_level, selected CFGs {chg: {mult: CFGs}}] (selected CI spaces) or
            # [..., selected CFGs or None, extra_sectors]: extra_sectors(fragment engine) -> {chg: [mult]} sectors
            # hummr has to be initialized with in addition (e.g. for splitting the states, strong_split.py)
            presolved = solve_selected_sectors(frags)
            return [self.add_fragment(frag, presolved.get(i), skip_solve=None if skip_solve is None else skip_solve[i])
                    for i, frag in enumerate(frags)]

    def add_fragment(self, frag, presolved=None, skip_solve=None):
        """
        initializes one more fragment frag (see init_backend; e.g. after the state optimization, a fragment of the same
        molecule in other CI spaces) and returns [mo_coeffs, states]
        presolved: {(chg, mult): (vectors, cfgs, dims)} sectors solved by worker processes (solve_selected_sectors):
                   hummr only builds their spaces (0 roots), the vectors are taken from the workers
        """
        if self.backend == "hummr":
            frag_engine = self.engine.add_fragment(
                frag[0],
                xr_level=frag[3],
            )

            """
            input_file = be.prepare_input(
                scratch_dir="scratch",
                filename="Be.inp",

                calc_type="CASSCF",
                charge=0,
                multiplicities=[1, 3],

                orb_guess="/home/marco/hummr_tests/Be_mos.C0",

                ints="RI",
                basis="6-31G",
                aux_basis="def2-JK",

                n_electrons=4,
                n_orbitals=9,
                nroots=[4, 2],

                ci_solver="FCI",
                max_iter=0,
                orb_step="SuperCIPTDIIS",
                switch_orb_step="DIIS",

                geometry=["Be 0 0 0"],
            )
            """

            mo_coeffs = frag_engine.initialize(frag[1])
            if len(frag) > 4 and frag[4] is not None:
                frag_engine.set_selected_cfgs(frag[4])

            # The extra (intermediate) sectors are only needed by hummr itself (their CSF spaces), they are
            # dropped from the returned states, i.e. they enter neither the densities nor the XR basis.
            roots = frag[2]
            requested = frag_engine.with_intermediate_sectors(roots)
            if len(frag) > 5 and frag[5] is not None:
                requested = {chg: dict(by_mult) for chg, by_mult in requested.items()}
                for chg, mults in frag[5](frag_engine).items():
                    for mult in mults:
                        requested.setdefault(chg, {}).setdefault(mult, 1)
                # (the intermediate sectors of the extra charges as well: the densities between the weak parts, e.g.
                #  ccaa within the charge +3 weak parts of Cu2+ states, resolve the identity over all multiplicities of
                #  those charges)
                requested = frag_engine.with_intermediate_sectors(requested)
            if presolved:
                # complete fragment (no selected CFGs): its intermediate sectors only need their spaces (0 roots)
                inter0 = not (len(frag) > 4 and frag[4] is not None)
                requested = {chg: {mult: (0 if (chg, mult) in presolved or (inter0 and mult not in roots.get(chg, {}))
                                          else n) for mult, n in by_mult.items()}
                             for chg, by_mult in requested.items()}
            if skip_solve:
                # the sectors read from a file and the intermediate sectors (spaces only): 0 roots
                requested = {chg: {mult: (0 if (chg, mult) in skip_solve or mult not in roots.get(chg, {}) else n)
                                   for mult, n in by_mult.items()} for chg, by_mult in requested.items()}
            states = frag_engine.get_states(requested, allow_zero=bool(presolved) or bool(skip_solve))
            if presolved:
                layout = frag_engine.csf_layout()
                for (chg, mult), (vecs, cfgs, dims) in presolved.items():
                    states[chg][mult] = reorder_to_layout(vecs, cfgs, dims, layout[chg][mult], (chg, mult))
            states = {chg: {mult: vecs for mult, vecs in by_mult.items() if mult in roots.get(chg, {})}
                      for chg, by_mult in states.items() if chg in roots}

            return [mo_coeffs, states]
        raise NotImplementedError

    def build_densities(
            self,
            #frag_ind,
            #dens_builder_stuff,
            frag_name,
            xr_level,
            bra_states,
            ket_states,
            #n_threads,
            streamed=False,
            memory_budget=None,
            max_ops=-1,
            ):
        """
        Build all fragment density tensors required by get_xr_H.
        streamed: the contractions of the large types are evaluated on demand (hummr_dens/streamed.py), keeping
                  at most memory_budget bytes of their densities
        max_ops:  only the types with at most this many operators (-1: all types of xr_level)

        state_coeffs[chg] has shape
            (n_states, n_csf)

        Returns the density object expected by get_xr_H.
        """
        if self.backend == "in_house":
            pass
            #from densities import build_tensors  # from Be-states (set PYTHONPATH for this to work)
            #return build_tensors(*dens_builder_stuff[frag_ind][:-1],
            #                      options=dens_builder_stuff[frag_ind][-1],
            #                      n_threads=n_threads)
        elif self.backend == "hummr":
            # only pybind11 interface available here, but if you need it, there is an additional
            # JSON import in the hummr directory, as well as in the Be-states.dens_from_hummr.py
            return self.engine.fragments[frag_name].compute_densities(
                            bra=bra_states,
                            ket=ket_states,
                            xr_level=xr_level,
                            streamed=streamed,
                            memory_budget=memory_budget,
                            max_ops=max_ops,
                        )
        else:
            raise NotImplementedError

    def frozen_core(self, frag_name):
        """
        Indices of the frozen (doubly occupied) core MOs of a fragment, as needed for
        basis.core of the core projection in get_ints.  The densities returned by
        build_densities already include the core (see embed_frozen_core).
        """
        if self.backend == "hummr":
            return list(range(self.engine.fragments[frag_name].n_core))
        return []

    def csf_layout(self, frag_name):
        """{charge: {mult: [(cfg, first CSF position, number of CSFs)]}} of the sectors of a fragment"""
        if self.backend == "hummr":
            return self.engine.fragments[frag_name].csf_layout()
        raise NotImplementedError

    def finalize_all(self):
        if self.backend == "hummr":
            for hummr_instance in self.engine.fragments.values():
                hummr_instance.finalize()
        else:
            pass
