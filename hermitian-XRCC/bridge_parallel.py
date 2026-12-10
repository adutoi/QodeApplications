"""
Forked workers for the XR matrix builds without releasing the GIL: the dimer terms of get_xr_H (K = 0, also in every
iteration of the state optimization) and the bridge stages (BridgeAssembly.compute, MixedEvaluator.compute).

The hummr bindings keep the GIL during their calls, so threads inside one process can't overlap the hummr work.  The
bridge stages instead run in W processes: worker 0 is the calling process, workers 1 ... W-1 are forked from it after
the setup of the stage (fragment states, densities, integrals, product-state expansion), so these read-only data are
shared copy-on-write and not duplicated.

Work distribution: every worker walks the same sequence of units (the transitions of the first fragment in
XR_term.dimer_matrix, the groups of quads with the same transition of fragment A in MixedEvaluator.compute) and
evaluates a unit only if it claims it first (claim(): a byte per unit in shared memory under a lock).  Faster workers
move ahead and take the later units (dynamic load balancing), all others skip it at once.  Each worker returns its
partial sums of the projected matrices (products x products per order, small), worker 0 adds them up.  The sums are
the same up to round-off; the order of the additions depends on which worker took which unit, so the results are not
bitwise reproducible (differences of order 1e-15 relative).

Memory: the caches built after the fork are per worker, so their limits (precontract, kernel memo, density providers,
the caches of MixedEvaluator) are divided by W inside every worker (scale_budgets) and restored in worker 0 afterwards.
What grows with W are the transients of each worker.

Options: XR_WORKERS (default 1: serial), XR_WORKER_THREADS (OpenMP/MKL threads per worker, default
OMP_NUM_THREADS // W, at least 1); or set_workers(n, threads) from run_xr (workers, worker_threads).  The old names
XR_BRIDGE_WORKERS / XR_BRIDGE_WORKER_THREADS are still read if the new ones are not set.
Cu2+/water reduced 2.00 A K1: 8, 16 and 32 threads of one process give the same wall time, so W workers of
32 / W threads each should scale.

Worker logs: the standard output of worker w > 0 goes to bridge_worker<w>.log in XR_BRIDGE_LOG_DIR (default: the
working directory; each stage appends to it).
"""
import os, sys, mmap, ctypes, time, traceback, tempfile
import multiprocessing
import numpy as np

_workers = int(os.environ.get("XR_WORKERS") or os.environ.get("XR_BRIDGE_WORKERS") or 1)
_threads_env = os.environ.get("XR_WORKER_THREADS") or os.environ.get("XR_BRIDGE_WORKER_THREADS")
_threads = int(_threads_env) if _threads_env else None

# the state of the current parallel region (None outside): the worker index, the shared claim buffer, the lock, the
# local unit counter
_region = None
MAX_UNITS = 1 << 24

# XR_UNIT_TIMES=<file>: one JSON line per unit of work (the stage, the unit's key, its sizes, its wall time), for the
# cost model of the static distribution of the units
_unit_log = os.environ.get("XR_UNIT_TIMES") or None
_unit_open = [None]

def unit_start(stage, key, **info):
    """start timing one unit (no-op without XR_UNIT_TIMES); the previous one is closed first"""
    if _unit_log is None:
        return
    unit_stop()
    _unit_open[0] = (time.perf_counter(), stage, repr(key), info)

def unit_stop():
    if _unit_log is None or _unit_open[0] is None:
        return
    import json
    t0, stage, key, info = _unit_open[0]
    _unit_open[0] = None
    with open(_unit_log, "a") as f:
        f.write(json.dumps({"stage": stage, "key": key, "wall": time.perf_counter() - t0, **info}) + "\n")


def set_workers(n, threads=None):
    """the number of workers and the threads of each (None: OMP_NUM_THREADS // n)"""
    global _workers, _threads
    _workers = max(1, int(n or 1))
    _threads = None if threads is None else max(1, int(threads))

def workers():
    return _workers

def threads_per_worker():
    if _threads is not None:
        return _threads
    total = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)
    return max(1, total // _workers)

def in_region():
    return _region is not None

def worker_index():
    return 0 if _region is None else _region["w"]

def claim():
    """True if the current worker evaluates the next unit of the common sequence (always outside a region)"""
    r = _region
    if r is None:
        return True
    i = r["next"]
    r["next"] = i + 1
    if i >= MAX_UNITS:
        return i % r["W"] == r["w"]          # (beyond the buffer: static round robin)
    buf = r["buf"]
    if buf[i] != 0:
        return buf[i] == r["w"] + 1
    with r["lock"]:
        if buf[i] == 0:
            buf[i] = r["w"] + 1
    won = buf[i] == r["w"] + 1
    if won:
        r["taken"] += 1
    return won


# ---- static ownership of the units (XR_BRIDGE_SCHEDULE=static, the default; "dynamic": claim() as before) ----
# Every unit (a transition of fragment A) belongs to one worker for the whole stage, in every dimer_matrix call (all
# orders, diagram classes and weak spins) of the weak stage, and for its run of quads in the mixed stage.  The
# intermediates of that transition (the kernel memo of the contractions with it, its held densities, its
# pre-contractions) are therefore built by one worker only, as in the serial run; only the intermediates of fragment
# B are built by every worker that needs them.  The owners come from a plan: the units sorted by their predicted cost
# over the stage, each given to the worker with the least predicted load so far (longest processing time first),
# computed identically by every worker (no communication).  The workers do not wait for each other between the
# dimer_matrix calls, so only the totals per unit over the stage matter.  Costs: a unit log of an earlier run of the
# same system (XR_UNIT_COSTS=<units.jsonl from XR_UNIT_TIMES>, e.g. the neighbouring point of a scan), otherwise the
# model of the stage (set_costs).  A unit missing from the plan is owned by the first worker that reaches it
# (sticky: a shared table indexed by a hash of the key).
SCHEDULE = os.environ.get("XR_BRIDGE_SCHEDULE", "static")
# per stage: the mixed stage meets every transition of A once (its held densities are dropped after its run of quads),
# so ownership keeps nothing there; it claims its units dynamically, in the order of their predicted cost (largest
# first, see MixedEvaluator.compute).  XR_BRIDGE_SCHEDULE_<STAGE> overrides it (static / dynamic)
STAGE_SCHEDULE = {"weak": os.environ.get("XR_BRIDGE_SCHEDULE_WEAK", SCHEDULE),
                  "mixed": os.environ.get("XR_BRIDGE_SCHEDULE_MIXED", "dynamic")}
_plans, _model_costs = {}, {}
_STICKY0, _STICKY_SLOTS = MAX_UNITS // 2, MAX_UNITS // 2

def set_costs(stage, costs):
    """the predicted cost {key: cost} of the units of a stage (before run(); the plan is made inside the region)"""
    _model_costs[stage] = dict(costs)
    _plans.pop(stage, None)

def _logged_costs(stage):
    path = os.environ.get("XR_UNIT_COSTS")
    if not path or not os.path.exists(path):
        return {}
    import json
    out = {}
    with open(path) as f:
        for line in f:
            u = json.loads(line)
            if u.get("stage") == stage:
                k = _key(u["key"])
                out[k] = out.get(k, 0.0) + u["wall"]
    return out

def _key(k):
    """the canonical repr of a unit key (numpy integers as plain ints, so that the keys of the model, of the unit log
    and of owns() agree: a repr of numpy.int64 is 'np.int64(1)')"""
    def norm(x):
        if isinstance(x, (tuple, list)):
            return tuple(norm(v) for v in x)
        if hasattr(x, "item") and not isinstance(x, (str, bytes)):
            return x.item()
        return x
    if isinstance(k, str):
        import ast
        try:
            k = ast.literal_eval(k)
        except (ValueError, SyntaxError):
            return k
    return repr(norm(k))

def plan(stage, W):
    """{repr(key): worker} for the units of a stage with predicted costs (LPT), and the predicted loads"""
    model = {_key(k): float(c) for k, c in _model_costs.get(stage, {}).items()}
    logged = _logged_costs(stage)
    common = [k for k in model if k in logged]
    if logged and (not model or len(common) >= 0.5 * len(model)):
        # (the logged wall times; the units missing from the log (mostly those without work in that run) at their
        #  model cost in the units of the log, the ratio of the two over the common units)
        m_sum = sum(model[k] for k in common)
        scale = sum(logged[k] for k in common) / m_sum if m_sum > 0 else 0.0
        costs = {k: logged[k] if k in logged else model[k] * scale for k in (set(model) | set(logged))}
        source = f"unit log ({len(common)} of {len(model)} model units logged)"
    else:
        costs, source = model, "model"
    loads, owner = [0.0] * W, {}
    for k, c in sorted(costs.items(), key=lambda kc: (-kc[1], kc[0])):
        w = min(range(W), key=lambda i: (loads[i], i))
        owner[k] = w
        loads[w] += c
    return owner, loads, source

def owns(stage, key):
    """True if the current worker evaluates this unit (always outside a region; claim() with the dynamic schedule)"""
    r = _region
    if r is None:
        return True
    if STAGE_SCHEDULE.get(stage, SCHEDULE) == "dynamic":
        return claim()
    if stage not in _plans:
        owner, loads, source = plan(stage, r["W"])
        _plans[stage] = owner
        if owner:
            tot = sum(loads) or 1.0
            print(f"BRIDGE PARALLEL plan {stage}: {len(owner)} units from the {source}, predicted loads "
                  f"{' '.join(f'{l / tot:.3f}' for l in loads)} (largest unit {max(_model_or(owner, stage)) / tot:.3f})",
                  flush=True)
    rk = _key(key)
    w = _plans[stage].get(rk)
    if w is None:
        import hashlib
        slot = _STICKY0 + int.from_bytes(hashlib.blake2b(f"{stage}:{rk}".encode(), digest_size=8).digest(), "little") \
               % _STICKY_SLOTS
        buf = r["buf"]
        if buf[slot] == 0:
            with r["lock"]:
                if buf[slot] == 0:
                    buf[slot] = r["w"] + 1
        w = int(buf[slot]) - 1
    if w == r["w"]:
        r["taken"] += 1
        return True
    return False

def _model_or(owner, stage):
    model = {_key(k): float(c) for k, c in _model_costs.get(stage, {}).items()}
    logged = _logged_costs(stage)
    return [logged.get(k, model.get(k, 0.0)) for k in owner] or [0.0]


def _set_threads(n, child=False):
    try:
        ctypes.CDLL("libgomp.so.1").omp_set_num_threads(int(n))
    except OSError:
        pass
    for lib in ("libmkl_rt.so.2", "libmkl_rt.so"):
        try:
            ctypes.CDLL(lib).MKL_Set_Num_Threads(ctypes.c_int(int(n)))
            break
        except (OSError, AttributeError):
            continue
    try:
        from hummr_dens import fast_np
        fast_np._n_threads = int(n)
        if fast_np._pool is not None:
            # (in a forked child the pool's threads do not exist; in worker 0 the pool is rebuilt with fewer threads)
            if not child:
                fast_np._pool.shutdown(wait=True)
            fast_np._pool = None
    except ImportError:
        pass


def scale_budgets(factor):
    """the cache limits of the weak terms times factor (precontract, kernel memo, density providers); returns a
    function that restores them"""
    undo = []
    try:
        import precontract as pc
        large, small = pc.LARGE_CACHE_BYTES, pc.SMALL_CACHE_BYTES
        pc.set_large_cache_limit(large * factor); pc.set_small_cache_limit(small * factor)
        undo.append(lambda: (pc.set_large_cache_limit(large), pc.set_small_cache_limit(small)))
    except ImportError:
        pass
    try:
        from hummr_dens import streamed
        ket = streamed.KET_SIDE_BYTES
        if ket:
            streamed.set_ket_side_limit(ket * factor)    # (the per-call limit of hummr: each worker its share)
            undo.append(lambda: streamed.set_ket_side_limit(ket))
        memo = streamed.KERNEL_MEMO_BYTES
        if memo:
            streamed.set_kernel_memo_limit(memo * factor)
            undo.append(lambda: streamed.set_kernel_memo_limit(memo))
        for p in list(streamed.INSTANCES):
            mb = getattr(p, "memory_budget", None)
            if mb is None:
                continue
            p.memory_budget = mb * factor
            engine = getattr(getattr(p, "fragment", None), "_engine", None)
            route = getattr(p, "_sigma_route", None)
            if engine is not None and hasattr(engine, "set_density_cache_limit"):
                engine.set_density_cache_limit(streamed.engine_limit(mb * factor))
            if route is not None:
                route.apply_limits()    # (its limits follow p.memory_budget; the existing extended / J engines)
            def back(p=p, mb=mb, engine=engine, route=route):
                p.memory_budget = mb
                if engine is not None and hasattr(engine, "set_density_cache_limit"):
                    engine.set_density_cache_limit(streamed.engine_limit(mb))
                if route is not None:
                    route.apply_limits()
            undo.append(back)
    except ImportError:
        pass
    def restore():
        for u in reversed(undo):
            u()
    return restore


def _remove_tagged_files(tag):
    """removes the hummr integral container files of this worker (<calc name>.<tag>.*.tmp, see HUMMR_TMP_TAG in
    run): os._exit skips the destructors that delete them.  Looked for in the working directory and the directories
    of the hummr inputs of the live density providers"""
    if not tag:
        return
    import glob
    dirs = {os.getcwd()}
    try:
        from hummr_dens import streamed
        for p in list(streamed.INSTANCES):
            path = getattr(getattr(p, "fragment", None), "input_file", None)
            if path:
                dirs.add(os.path.dirname(os.path.abspath(path)))
    except ImportError:
        pass
    for d in dirs:
        for f in glob.glob(os.path.join(glob.escape(d), f"*.{tag}.*.tmp")):
            try:
                os.remove(f)
            except OSError:
                pass


def _save(path, result):
    flat = {}
    def walk(x, key):
        if isinstance(x, np.ndarray):
            flat[key] = x
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{key}/d:{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{key}/l:{i}")
        elif x is not None:
            raise TypeError(f"bridge_parallel: result part {key} of type {type(x)}")
    walk(result, "")
    np.savez(path, **{f"a{i}": v for i, v in enumerate(flat.values())}, keys=np.array(list(flat), dtype=object))


def _add_saved(path, result):
    with np.load(path, allow_pickle=True) as z:
        for i, key in enumerate(z["keys"]):
            target = result
            parts = key.split("/")[1:]
            for p in parts[:-1]:
                kind, name = p.split(":", 1)
                target = target[int(name)] if kind == "l" else target[_dict_key(target, name)]
            kind, name = parts[-1].split(":", 1)
            k = int(name) if kind == "l" else _dict_key(target, name)
            if target[k] is None:
                target[k] = np.array(z[f"a{i}"])
            else:
                target[k] += z[f"a{i}"]


def _dict_key(d, name):
    for k in d:
        if str(k) == name:
            return k
    raise KeyError(name)


def cache_factor(W):
    """the factor of the cache limits inside every worker: XR_BRIDGE_CACHE_SCALE (e.g. 1: the full limits in every
    worker, if the memory allows), default 1 / W (the same total as the serial run)"""
    v = os.environ.get("XR_BRIDGE_CACHE_SCALE")
    return float(v) if v else 1.0 / W


# XR_BRIDGE_PIN (default 1): every worker on its own block of T cores of the process's affinity set (if it has at
# least W x T): unpinned, the workers' threads are preempted by each other's, and a threaded BLAS call waits a time
# slice for its last thread (reduced Cu2+/water 2.00 A K1 4 x 8: 0.1 MFLOP matrix products of a median 0.23 ms,
# tails of 9 ms, instead of 12 us)
PIN = os.environ.get("XR_BRIDGE_PIN", "1") == "1"

def _pin(w, T, W, all_threads):
    """pins this process (all of its threads if all_threads) to the w-th block of T cores; returns the old affinity
    {tid: cpus} to restore, or None"""
    if not PIN or not hasattr(os, "sched_setaffinity"):
        return None
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < W * T:
        return None
    mine = set(cpus[w * T:(w + 1) * T])
    tids = [int(t) for t in os.listdir("/proc/self/task")] if all_threads else [0]
    old = {}
    for tid in tids:
        try:
            old[tid] = os.sched_getaffinity(tid)
            os.sched_setaffinity(tid, mine)
        except OSError:
            pass
    return old

def _unpin(old):
    """the old affinity of this process back, for all of its threads (also those started while pinned)"""
    if not old:
        return
    main = old.get(os.getpid(), next(iter(old.values())))
    for tid in [int(t) for t in os.listdir("/proc/self/task")]:
        try:
            os.sched_setaffinity(tid, old.get(tid, main))
        except OSError:
            pass

def run(fn, label, budget_hook=None):
    """fn() in W workers (the results, nested dicts / lists of arrays of the same structure, summed); serial with
    one worker or inside a region.  budget_hook(factor) -> restore: further cache limits to divide by W"""
    global _region
    W = _workers
    if W <= 1 or _region is not None:
        return fn()
    _plans.clear()
    T = threads_per_worker()
    cf = cache_factor(W)
    buf_map = mmap.mmap(-1, MAX_UNITS)                   # (anonymous, shared with the forked workers)
    buf = np.frombuffer(buf_map, dtype=np.uint8)
    lock = multiprocessing.get_context("fork").Lock()
    tmp = tempfile.mkdtemp(prefix="xr_bridge_par_", dir=os.environ.get("XR_BRIDGE_PAR_TMP") or None)
    sys.stdout.flush(); sys.stderr.flush()
    t0 = time.perf_counter()
    pids = {}
    for w in range(1, W):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                log = open(os.path.join(os.environ.get("XR_BRIDGE_LOG_DIR") or ".", f"bridge_worker{w}.log"), "a")
                os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2)
                sys.stdout = os.fdopen(1, "w", buffering=1); sys.stderr = sys.stdout
                print(f"===== {label}: worker {w} of {W}, {T} threads", flush=True)
                # (hummr engines created in this worker write their integral container files under a name of their
                #  own: without RI, the workers otherwise shared <input>.pqrs.tmp etc., and one deleted the file
                #  another was reading; hummr IntegralContainers, HUMMR_TMP_TAG)
                os.environ["HUMMR_TMP_TAG"] = f"xrw{w}_{os.getpid()}"
                _pin(w, T, W, all_threads=False)
                _set_threads(T, child=True)
                restore = [scale_budgets(cf)] + ([budget_hook(cf)] if budget_hook else [])
                _region = {"w": w, "W": W, "buf": buf, "lock": lock, "next": 0, "taken": 0}
                result = fn()
                _save(os.path.join(tmp, f"w{w}.npz"), result)
                print(f"===== {label}: worker {w} done, {_region['taken']} of {_region['next']} units, "
                      f"{time.perf_counter() - t0:.1f} s", flush=True)
                code = 0
            except BaseException:
                traceback.print_exc()
                sys.stdout.flush()
            finally:
                _remove_tagged_files(os.environ.get("HUMMR_TMP_TAG"))
                os._exit(code)
        pids[pid] = w
    # worker 0: this process
    T_old = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)
    _set_threads(T)
    pinned = _pin(0, T, W, all_threads=True)
    restore = [scale_budgets(cf)] + ([budget_hook(cf)] if budget_hook else [])
    _region = {"w": 0, "W": W, "buf": buf, "lock": lock, "next": 0, "taken": 0}
    try:
        result = fn()
        units, taken = _region["next"], _region["taken"]
    finally:
        _region = None
        _plans.clear()
        for r in reversed(restore):
            r()
        _set_threads(T_old)
        _unpin(pinned)
    t_own = time.perf_counter() - t0
    failed = []
    for _ in range(W - 1):
        pid, status = os.waitpid(-1, 0)
        if status != 0:
            failed.append(pids.get(pid))
    if failed:
        raise RuntimeError(f"bridge_parallel {label}: workers {failed} failed, see bridge_worker<w>.log")
    for w in range(1, W):
        _add_saved(os.path.join(tmp, f"w{w}.npz"), result)
        os.remove(os.path.join(tmp, f"w{w}.npz"))
    os.rmdir(tmp)
    del buf
    buf_map.close()
    print(f"BRIDGE PARALLEL {label}: {W} workers x {T} threads, schedule {STAGE_SCHEDULE}, cache factor {cf:.3g}, {'pinned' if pinned else 'not pinned'}, {units} units "
          f"(worker 0 took {taken}); worker 0 done "
          f"after {t_own:.1f} s, all after {time.perf_counter() - t0:.1f} s; {cgroup_peak_report()}", flush=True)
    return result


def cgroup_peak_report():
    """the peak memory of this process's cgroup (all workers together; memcap.sh runs every job in its own scope)"""
    try:
        with open("/proc/self/cgroup") as f:
            path = f.read().strip().split("::", 1)[1]
        with open(f"/sys/fs/cgroup{path}/memory.peak") as f:
            peak = int(f.read())
        with open(f"/sys/fs/cgroup{path}/memory.current") as f:
            cur = int(f.read())
        return f"cgroup memory peak {peak / 1e9:.2f} GB (now {cur / 1e9:.2f} GB)"
    except (OSError, IndexError, ValueError):
        return "cgroup memory peak unknown"
