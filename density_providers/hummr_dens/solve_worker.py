"""
Initial CI solves of the selected (HCI) sectors, and of the complete sectors (cfgs None), in worker processes (XR_SOLVE_PARALLEL, see dens_provider.init_backend).

Each sector's eigenproblem in its selected CFG space (HCI without selection iterations) runs in a separate Python
process with a hummr instance of its own and OMP_NUM_THREADS threads; the main process then only builds the sector
spaces (get_states with 0 roots) and takes the vectors from the workers.  Before, the sectors were solved one after
the other in the main process (tetracene (18,18) at eps 5e-5: 8 sectors, 3:45 h on 16 threads).

    python -m hummr_dens.solve_worker job.json

job.json: {"input_file", "charge", "mult", "n_roots", "cfgs", "out"}; writes out (npz: vectors (n_roots, n_csf), the
CFGs and their CSF counts in the order of the vectors) and prints the heap/RSS around the solve.
"""
import json, os, sys, time


def _mem():
    import ctypes
    try:
        libc = ctypes.CDLL("libc.so.6")

        class mallinfo2(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
                                                       "fsmblks", "uordblks", "fordblks", "keepcost")]
        libc.mallinfo2.restype = mallinfo2
        m = libc.mallinfo2()
        heap = f"heap in use {m.uordblks / 1e9:.2f} GB, mmapped {m.hblkhd / 1e9:.2f} GB, "
    except (OSError, AttributeError):
        heap = ""
    st = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "VmHWM")):
                st[line.split(":")[0]] = int(line.split()[1]) * 1024
    return heap + f"RSS {st.get('VmRSS', 0) / 1e9:.2f} GB (peak {st.get('VmHWM', 0) / 1e9:.2f} GB)"


def main(job_file):
    import numpy as np
    with open(job_file) as f:
        job = json.load(f)
    chg, mult, n_roots = int(job["charge"]), int(job["mult"]), int(job["n_roots"])
    from hummr_dens.pybind_interface import HummrXRFragment
    t0 = time.perf_counter()
    frag = HummrXRFragment(xr_level=0)
    frag.initialize(job["input_file"])
    if job["cfgs"] is not None:                  # (None: the complete CSF space of the sector)
        frag.set_selected_cfgs({chg: {mult: job["cfgs"]}})
    print(f"SOLVEWORKER c{chg}_m{mult}: initialized after {time.perf_counter() - t0:.1f} s, {_mem()}", flush=True)
    t1 = time.perf_counter()
    states = frag.get_states({chg: {mult: n_roots}})
    vecs = np.array([np.asarray(v) for v in states[chg][mult]])
    layout = frag.csf_layout()[chg][mult]
    print(f"SOLVEWORKER c{chg}_m{mult}: {len(layout)} CFGs, {vecs.shape[1]} CSFs, {vecs.shape[0]} roots in "
          f"{time.perf_counter() - t1:.1f} s, {_mem()}", flush=True)
    tmp = job["out"] + ".tmp.npz"
    np.savez(tmp, vectors=vecs, cfgs=np.array([c for c, _, _ in layout]), dims=np.array([d for _, _, d in layout]))
    os.replace(tmp, job["out"])


if __name__ == "__main__":
    main(sys.argv[1])
