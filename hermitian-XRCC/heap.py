"""
glibc heap control for the long XR builds (naphthalene dimer profile: ~10 GB of freed memory kept in the arenas
at the end of XR[2], on top of ~13 GB live data).

pin_mmap_threshold(): glibc serves allocations above M_MMAP_THRESHOLD (128 kB) by mmap, but raises the threshold
    dynamically to the size of every freed mmapped block (up to 32 MB), after which the large numpy arrays of the
    pre-contractions come from the arenas, where they fragment them and are not returned to the system.  A fixed
    threshold (mallopt, which switches the dynamic adjustment off) keeps them on mmap; done at import,
    XR_MMAP_THRESHOLD bytes (default 4 MB, 0: glibc's dynamic default).
trim(): malloc_trim(0) if the arenas keep more than min_free bytes (XR_TRIM_MIN_FREE, default 1 GB), called by
    XR_term.dimer_matrix after each transition of the first fragment (where its large intermediates are released);
    XR_MALLOC_TRIM=0 switches it off.
"""
import ctypes, os, time

MMAP_THRESHOLD = int(float(os.environ.get("XR_MMAP_THRESHOLD", 4 << 20)))
TRIM_MIN_FREE = int(float(os.environ.get("XR_TRIM_MIN_FREE", 1 << 30)))
TRIM = os.environ.get("XR_MALLOC_TRIM", "1") == "1"
# at most one check per TRIM_INTERVAL seconds: mallinfo2 walks the whole heap (about 3 ms with a fragmented 15 GB
# heap), and trim() was called after every fragment-A transition, 4332 calls, 16 s in Cu2+/water 2.50 A K1 weak
# (10 s: Fe2+/water 2.50 A K1 trimmed 34 times in 4.4 h, ~3 GB each; a trim up to 10 s later holds < 0.1 GB more, and
#  arrays above the mmap threshold go back to the system on free anyway; at 1 s the checks still cost 34 s)
TRIM_INTERVAL = float(os.environ.get("XR_TRIM_INTERVAL", 10.0))
M_MMAP_THRESHOLD = -3
stats = {"trims": 0, "released_bytes": 0}

class mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallinfo2.restype = mallinfo2
except (OSError, AttributeError):
    _libc = None

def info():
    """glibc's mallinfo2 (None without glibc)"""
    return None if _libc is None else _libc.mallinfo2()

def pin_mmap_threshold(n_bytes=MMAP_THRESHOLD):
    if _libc is not None and n_bytes > 0:
        _libc.mallopt(M_MMAP_THRESHOLD, ctypes.c_int(int(n_bytes)))

def rss():
    """resident set size of the process in bytes"""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

_last_free = [0]     # the free arena bytes right after the last trim
# the resident anonymous memory not accounted for by live malloc data (RssAnon - in-use arena bytes - mmapped chunks),
# right after the last trim: mostly free arena pages touched again.  The free-bytes test alone misses them: freed pages
# that are reused and freed again leave fordblks unchanged (it counts the madvised pages already), and in the weak
# bridge terms of the [Cu(hfac)2]-nitroxide row-3 30 K K1 triplet 26 GB of them became resident again without a trim
# (RSS 48 -> 22 GB at the trim between the weak spins; with two 12 GB sector blocks on top, OOM at 100G, 2026-12-12).
_last_excess = [0]

def _rss_anon():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None

def _excess(mi=None):
    """RssAnon - uordblks - hblkhd in bytes (None without /proc)"""
    anon = _rss_anon()
    if anon is None or _libc is None:
        return None
    mi = mi or _libc.mallinfo2()
    return anon - mi.uordblks - mi.hblkhd

def mark_trimmed():
    """the reference points of trim() after a malloc_trim (also one made outside trim())"""
    if _libc is not None:
        _last_free[0] = _libc.mallinfo2().fordblks
        e = _excess()
        if e is not None:
            _last_excess[0] = e
_last_check = [-1e30]

# diagnostics: callables run from trim() (i.e. between the transitions of XR_term.dimer_matrix) at most every
# interval seconds each, [interval, fn, last time] (bridge_assembly XR_BRIDGE_BIGARRAYS_EVERY)
PERIODIC = []

def resident_free():
    """bytes of RSS that are neither live malloc data (in use) nor mmapped blocks: free memory that glibc keeps in its
    arenas (plus a roughly constant rest: Python's own arenas, thread stacks, code)"""
    m = _libc.mallinfo2()
    return rss() - m.uordblks - m.hblkhd

def trim(min_free=TRIM_MIN_FREE, force=False):
    """malloc_trim(0) if the free bytes in the arenas exceed min_free and have grown by more than min_free since the
    last trim, or the resident memory beyond the live malloc data has (_excess, see _last_excess); returns the bytes of RSS released.  (glibc gives the free pages back with madvise, but they stay
    counted as free arena memory in mallinfo2, so after one trim the plain test fordblks > min_free stayed true and
    every later call trimmed again: 3648 calls, 53 s in the weak bridge terms of Cu2+/water 2.50 A K1.)"""
    if PERIODIC:
        t = time.monotonic()
        for entry in PERIODIC:
            if t - entry[2] >= entry[0]:
                entry[2] = t
                entry[1]()
    if _libc is None or not TRIM:
        return 0
    now = time.monotonic()
    if now - _last_check[0] < TRIM_INTERVAL and not force:    # (force: after a known large release, see bridge_mixed)
        return 0
    _last_check[0] = now
    mi = _libc.mallinfo2()
    free, excess = mi.fordblks, _excess(mi)
    grown_free = free > min_free and free - _last_free[0] > min_free
    grown_excess = excess is not None and excess - _last_excess[0] > min_free
    if not (grown_free or grown_excess):
        if free < _last_free[0]:
            _last_free[0] = free
        if excess is not None and excess < _last_excess[0]:
            _last_excess[0] = excess
        return 0
    before = rss()
    _libc.malloc_trim(0)
    released = max(before - rss(), 0)
    mark_trimmed()
    stats["trims"] += 1
    stats["released_bytes"] += released
    return released

pin_mmap_threshold()
