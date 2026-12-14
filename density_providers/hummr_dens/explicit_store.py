"""
File-backed explicit densities (2026-12-07).

The explicit densities of the types with fewer than STREAMED_MIN_OPS operators (and the explicit extra densities of
the bridge, bridge_assembly.add_extra_densities) were kept in RAM without a limit: 19.6 GB of the 57 GB of the
[Fe(tpy)(CN)3]- triplet K=1 bridge in S2w 2 (weak bases of up to 287 states per sector, (n_bra, n_ket, 11^k)).
They are data every term reads, not a cache, so they cannot be dropped; beyond RAM_LIMIT bytes in RAM, every further
array is placed in a file-backed memory map in the density spill directory (streamed.SPILL_DIR, counted in its limit)
instead: the values are the same (bitwise), the kernel keeps the pages in the page cache while there is room and
drops (and later rereads) them under memory pressure instead of an out-of-memory kill.

    set_ram_limit(n_bytes)   the bytes of explicit densities kept in RAM (None: no limit, all in RAM, as before);
                             get_xr_result_spin_adapt.apply_memory_budget sets it from the budget tiers,
                             XR_EXPLICIT_RAM_BYTES for any run
    place(array)             the array itself (RAM) or a file-backed copy (numpy memmap, writable)
    summary()                the bytes in RAM / in files (MEMORY reports)
The files go with their arrays (weakref.finalize, only in the process that wrote them) and at exit; files of dead
processes are removed by streamed._remove_stale_spill (dens_<pid>_*.npy).  Without a spill directory, or if a file
does not fit, the array stays in RAM.
"""
import os, itertools, weakref
import numpy as np

_env = os.environ.get("XR_EXPLICIT_RAM_BYTES")
RAM_LIMIT = float(_env) if _env else None
MIN_BYTES = 1 << 20                 # smaller arrays always stay in RAM
_ram, _mapped = [0], [0]
STATS = {"in RAM": 0, "mapped": 0, "map write s": 0.0, "no spill": 0}
_PID = os.getpid()
_ids = itertools.count()


def set_ram_limit(n_bytes):
    global RAM_LIMIT
    RAM_LIMIT = None if n_bytes is None else float(n_bytes)


def summary():
    return (f"explicit densities in RAM {_ram[0] / 1e9:.2f} GB (limit "
            f"{'none' if RAM_LIMIT is None else f'{RAM_LIMIT / 1e9:.2f} GB'}), file-backed {_mapped[0] / 1e9:.2f} GB "
            f"({STATS['mapped']} arrays)")


def _release_ram(n_bytes):
    _ram[0] -= n_bytes


def _release_file(path, n_bytes):
    if os.getpid() != _PID:
        return                       # (a forked worker: the file belongs to the parent)
    from hummr_dens import streamed
    try:
        os.remove(path)
    except OSError:
        pass
    _mapped[0] -= n_bytes
    streamed._spill_bytes[0] -= n_bytes


def place(array):
    """array in RAM (within RAM_LIMIT) or a file-backed copy of it, see the module"""
    array = np.asarray(array)
    n_bytes = array.nbytes
    from hummr_dens import streamed
    if RAM_LIMIT is None or n_bytes < MIN_BYTES or _ram[0] + n_bytes <= RAM_LIMIT:
        _ram[0] += n_bytes
        weakref.finalize(array, _release_ram, n_bytes)
        STATS["in RAM"] += 1
        return array
    if streamed.SPILL_DIR is None or not streamed._spill_fits(n_bytes):
        STATS["no spill"] += 1
        _ram[0] += n_bytes
        weakref.finalize(array, _release_ram, n_bytes)
        return array
    import time
    t0 = time.perf_counter()
    path = os.path.join(streamed.SPILL_DIR, f"dens_{os.getpid()}_x{next(_ids)}.npy")
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=array.dtype, shape=array.shape)
    mapped[...] = array
    mapped.flush()
    STATS["map write s"] += time.perf_counter() - t0
    STATS["mapped"] += 1
    _mapped[0] += n_bytes
    streamed._spill_bytes[0] += n_bytes
    weakref.finalize(mapped, _release_file, path, n_bytes)
    return mapped


def place_in(array, pool, tag="p"):
    """as place, with the RAM limit of pool ({"ram": bytes in RAM, "limit": bytes or None, "mapped": bytes in files})
    instead of RAM_LIMIT (other large data that every term reads, e.g. bridge_mixed's coefficient groups, 2026-12-11)"""
    array = np.asarray(array)
    n_bytes = array.nbytes
    from hummr_dens import streamed
    def keep():
        pool["ram"] += n_bytes
        weakref.finalize(array, _pool_release, pool, "ram", n_bytes)
        return array
    if pool["limit"] is None or n_bytes < MIN_BYTES or pool["ram"] + n_bytes <= pool["limit"]:
        return keep()
    if streamed.SPILL_DIR is None or not streamed._spill_fits(n_bytes):
        STATS["no spill"] += 1
        return keep()
    import time
    t0 = time.perf_counter()
    path = os.path.join(streamed.SPILL_DIR, f"dens_{os.getpid()}_{tag}{next(_ids)}.npy")
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=array.dtype, shape=array.shape)
    mapped[...] = array
    mapped.flush()
    STATS["map write s"] += time.perf_counter() - t0
    pool["mapped"] += n_bytes
    streamed._spill_bytes[0] += n_bytes
    weakref.finalize(mapped, _pool_release_file, pool, path, n_bytes)
    return mapped


def _pool_release(pool, field, n_bytes):
    pool[field] -= n_bytes


def _pool_release_file(pool, path, n_bytes):
    if os.getpid() != _PID:
        return
    from hummr_dens import streamed
    try:
        os.remove(path)
    except OSError:
        pass
    pool["mapped"] -= n_bytes
    streamed._spill_bytes[0] -= n_bytes


import atexit
atexit.register(lambda: STATS["mapped"] and print(f"EXPLICIT DENSITY STORE at exit: {summary()}, "
                                                   f"{STATS['map write s']:.1f} s writing", flush=True))
