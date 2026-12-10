"""
XR_CACHE_AUDIT=1: records the computations and the cache hits of the cached intermediates per phase (the bridge sets
the phase to the weak spin S_w, then to the mixed terms), to tell which cached entries a later phase uses again, and
whether a change of the cache policy causes recomputations (diagnostics only; off by default, no cost then).
    compute(cache, key, n_bytes)   an entry was computed (built, contracted) in the current phase
    hit(cache, key)                an entry was served from the cache (or its disk spill)
    report()                       per cache and phase: computations, of them recomputations (keys computed before),
                                   hits on entries of the same / of earlier phases, and of the entries computed in the
                                   phase the bytes that a later phase uses again (hit or recomputed); printed at exit
The keys are those of the caches (with the id of the owning object where the cache has one).
"""
import os, atexit
from collections import OrderedDict

ON = os.environ.get("XR_CACHE_AUDIT", "0") == "1"
_phase = ["start"]
_phases = OrderedDict([("start", None)])
_rec = {}    # (cache, key) -> [bytes, [(phase, "c"/"h"), ...]]


def set_phase(name):
    if ON:
        _phase[0] = name
        _phases.setdefault(name, None)


def compute(cache, key, n_bytes):
    if ON:
        r = _rec.setdefault((cache, key), [0, []])
        r[0] = max(r[0], int(n_bytes))
        r[1].append((_phase[0], "c"))


def hit(cache, key):
    if ON:
        r = _rec.setdefault((cache, key), [0, []])
        r[1].append((_phase[0], "h"))


def summary():
    """{cache: {phase: counts}} (see report)"""
    order = {p: i for i, p in enumerate(_phases)}
    out = {}
    for (cache, key), (nb, ev) in _rec.items():
        first = {}
        for i, (ph, kind) in enumerate(ev):
            s = out.setdefault(cache, {}).setdefault(ph, dict(computed=0, recomputed=0, GB_recomputed=0.0, hits_same=0,
                                                               hits_earlier=0, GB_used_later=0.0, GB_computed=0.0))
            if kind == "c":
                s["computed"] += 1
                s["GB_computed"] += nb / 1e9
                if any(k == "c" for _, k in ev[:i]):
                    s["recomputed"] += 1
                    s["GB_recomputed"] += nb / 1e9
                first.setdefault(ph, i)
            else:
                origin = next((p for p, k in ev[:i] if k == "c"), None)
                if origin == ph:
                    s["hits_same"] += 1
                else:
                    s["hits_earlier"] += 1
        # the bytes computed in a phase that a later phase uses again
        for ph in first:
            if any(order[p] > order[ph] for p, _ in ev):
                out[cache][ph]["GB_used_later"] += nb / 1e9
    return out


def report():
    if not ON or not _rec:
        return
    print("CACHE AUDIT (per cache and phase: computed, recomputed (GB), hits on entries of the same / earlier phases, "
          "GB computed, of them used again by a later phase):", flush=True)
    for cache, phases in sorted(summary().items()):
        for ph in _phases:
            if ph in phases:
                s = phases[ph]
                print(f"CACHE AUDIT {cache:12s} {ph:28s} computed {s['computed']:6d}, recomputed {s['recomputed']:5d} "
                      f"({s['GB_recomputed']:.2f}), hits {s['hits_same']:6d} / {s['hits_earlier']:6d}, "
                      f"GB {s['GB_computed']:.2f}, used later {s['GB_used_later']:.2f}", flush=True)


atexit.register(report)
