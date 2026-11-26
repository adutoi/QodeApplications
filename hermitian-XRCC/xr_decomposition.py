"""
Decomposition of an XR target state into the fragment states: the weights of the charge distributions, of the charge
and multiplicity combinations, and of the single product states (any number of fragments).

Weights.  XR[n] diagonalizes M^-1 K in the (non-orthogonal) product basis, with M = S2^[n] (the order-n overlap of the
product states, the identity for XR[0]) and K symmetric; its right eigenvector c holds the coefficients of the product
states and its left eigenvector is M c.  The natural weights are therefore the biorthogonal (left x right) ones,
    w_i = c_i (M c)_i / (c^T M c),
i.e. the Chirgwin-Coulson weights: they add up to 1 exactly, but single ones can be slightly negative where products
overlap strongly.  The bridge (generalized problem H c = E S c with the order-n bridge overlap S) uses the same form.
As a check, the Loewdin weights u_i^2 / |u|^2 with u = M^1/2 c (positive, but spread over overlapping products) are given
for blocks up to lowdin_max product states.  Charge distributions and charge/multiplicity combinations are sums over
whole fragment sectors and therefore invariant under rotations of the fragment states within a sector; the weights of
single product states refer to the fragment states as optimized (labelled by their energy within the sector).
Cost: one product M c (and an eigendecomposition of M for the Loewdin weights), negligible next to the XR build.
"""
import numpy as np


def weights(c, M=None, lowdin_max=4000):
    """(Chirgwin-Coulson weights, Loewdin weights or None) of the coefficient vector c in the metric M (None: orthonormal)"""
    c = np.real_if_close(np.asarray(c))
    if M is None:
        w = np.abs(c) ** 2
        return w / w.sum(), None
    # (M may be given as a list of terms, e.g. the cached overlap orders S2_k, k <= n: applied term by term, no summed copy)
    terms = M if isinstance(M, (list, tuple)) else [M]
    Mc = sum(T @ c for T in terms)
    w = np.real(np.conj(c) * Mc) / np.real(np.vdot(c, Mc))
    wl = None
    if len(c) <= lowdin_max:
        M = sum(np.asarray(T.toarray() if hasattr(T, "toarray") else T) for T in terms)
        lam, U = np.linalg.eigh(0.5 * (M + M.T))
        u = U @ (np.sqrt(np.clip(lam, 0.0, None)) * (U.T @ c))
        wl = np.abs(u) ** 2 / np.sum(np.abs(u) ** 2)
    return w, wl


def report(c, labels, M=None, names=None, frag_energies=None, top=10, min_weight=0.005, lowdin_max=4000, title="",
           level="full", out=print):
    """
    Print the decomposition of the target vector c (coefficients of the product states whose labels are given).
    labels:        per product state, per fragment (charge, multiplicity, state index within the sector)
                   (array of shape (n_products, n_frag, 3))
    M:             the metric of the product states (n_products x n_products, or a list of terms that add up to it), None
                   for an orthonormal basis (XR[0])
    names:         fragment names; frag_energies: per fragment {(charge, multiplicity): array of state energies (Eh)}
                   (e.g. the diagonal of the fragment Hamiltonian), printed relative to the lowest state of the sector
    level:         "full" (charges, charge/multiplicity combinations, the top product states) or "summary" (charges and
                   charge/multiplicity combinations)
    Returns {"charges": {...}, "sectors": {...}, "products": [(weight, label), ...]}.
    """
    labels = np.asarray(labels)
    n_frag = labels.shape[1]
    names = names or [f"frag{f}" for f in range(n_frag)]
    w, wl = weights(c, M, lowdin_max)
    def group(key):
        g, gl = {}, {}
        for i, lab in enumerate(labels):
            k = key(lab)
            g[k] = g.get(k, 0.0) + w[i]
            if wl is not None:
                gl[k] = gl.get(k, 0.0) + wl[i]
        return g, gl
    by_charge, by_charge_l = group(lambda lab: tuple(int(x) for x in lab[:, 0]))
    by_sector, by_sector_l = group(lambda lab: tuple((int(q), int(m)) for q, m in lab[:, :2]))
    metric = "biorthogonal (Chirgwin-Coulson) weights" if M is not None else "weights |c|^2 (orthonormal product basis)"
    out(f"decomposition{(' of ' + title) if title else ''} into the fragment states ({metric}"
        + (", Loewdin weights in brackets" if wl is not None else "") + f"; fragments {', '.join(names)}):")
    def line(k, g, gl, txt):
        return f"    {g[k]:7.4f}" + (f" [{gl[k]:7.4f}]" if gl else "") + f"  {txt}"
    out("  charges (" + ", ".join(names) + "):")
    for k in sorted(by_charge, key=lambda k: -abs(by_charge[k])):
        if abs(by_charge[k]) >= min_weight:
            out(line(k, by_charge, by_charge_l, "(" + ", ".join(f"{q:+d}" for q in k) + ")"))
    out("  charges and multiplicities 2S+1:")
    for k in sorted(by_sector, key=lambda k: -abs(by_sector[k])):
        if abs(by_sector[k]) >= min_weight:
            out(line(k, by_sector, by_sector_l, " x ".join(f"{n}(q {q:+d}, 2S+1 {m})" for n, (q, m) in zip(names, k))))
    products = sorted(((w[i], labels[i]) for i in range(len(w))), key=lambda p: -abs(p[0]))
    if level == "full":
        out(f"  largest product states (state i of a sector, with its energy above the lowest state of that sector):")
        for wt, lab in products[:top]:
            parts = []
            for f, (q, m, i) in enumerate(lab):
                dE = ""
                if frag_energies is not None and (int(q), int(m)) in frag_energies[f]:
                    e = np.asarray(frag_energies[f][(int(q), int(m))])
                    dE = f", {1e3 * (e[int(i)] - e.min()):+.1f} mEh"
                parts.append(f"{names[f]}(q {int(q):+d}, 2S+1 {int(m)}, #{int(i)}{dE})")
            out(f"    {wt:7.4f}  " + " x ".join(parts))
        rest = 1.0 - sum(p[0] for p in products[:top])
        out(f"    {rest:7.4f}  (all other {max(0, len(products) - top)} product states)")
    return dict(charges=by_charge, sectors=by_sector, products=products)


def product_labels(sel, sectors_per_fragment):
    """
    labels (charge, multiplicity, index within the sector) per fragment of the product states sel (flat indices of the
    tensor-product basis, fragment-0 index major), with sectors_per_fragment[f] = [(charge, multiplicity, slice)] the
    local ordering of fragment f (get_xr_result_spin_adapt.local_sectors)
    """
    dims = [max(sl.stop for _, _, sl in secs) for secs in sectors_per_fragment]
    loc = np.unravel_index(np.asarray(sel), dims)
    lab = np.zeros((len(sel), len(dims), 3), int)
    for f, secs in enumerate(sectors_per_fragment):
        q = np.zeros(dims[f], int); m = np.zeros(dims[f], int); k = np.zeros(dims[f], int)
        for chg, mult, sl in secs:
            q[sl], m[sl], k[sl] = chg, mult, np.arange(sl.stop - sl.start)
        lab[:, f, 0], lab[:, f, 1], lab[:, f, 2] = q[loc[f]], m[loc[f]], k[loc[f]]
    return lab


def fragment_energies(H1, sectors_per_fragment):
    """per fragment {(charge, multiplicity): diagonal of the fragment Hamiltonian H1[f] in that sector} (Eh)"""
    ret = []
    for h, secs in zip(H1, sectors_per_fragment):
        d = np.real(np.diag(h.toarray() if hasattr(h, "toarray") else np.asarray(h)))
        ret.append({(chg, mult): d[sl] for chg, mult, sl in secs})
    return ret
