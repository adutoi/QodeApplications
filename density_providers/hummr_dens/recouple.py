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
Spin algebra of hummr's spin-adapted operator strings (conventions of fullci/densities_general.cpp), numerically from
the explicit spin components: the factorization of one channel of a string into the product of two operator groups
(the slots of a two-body tensor and the free slots), resolved over the intermediate spin sectors J,

    <b S_b| T^ch_Q |k S_k>  =  sum_(J, p1, p2) F(J, p1, p2) sum_J <b||X_p1||J> <J||X_p2||k>   (stretched elements)
                              + sum (contraction terms: shorter strings with orbital deltas)

with X_p a channel of hummr's (native, n_c <= n_a) type of the group or the adjoint of one (groups with more c's than
a's).  Used by sigma_route.py for the contractions with the two-body integrals on three slots (one free index).

Conventions (densities_general.cpp): a channel (path) is the operator sum_m C_path(m) c_1 ... c_nc at_1 ... at_na
(canonical slot order: all c's, then all a's, in slot order) with C_path the CG components of the left-nested
coupling of the blocks B^k = -sqrt(2) [c x at]^k (pairs (c_i, a_i)) and the single at's; at_{+1/2} = a_beta,
at_{-1/2} = -a_alpha.  Stretched elements <I S_I S_I| T^K_q |J S_J S_J> (q = S_I - S_J).

Spins are doubled throughout (m2 = +-1 for spin 1/2).  An operator is (kind, slot, s2): kind 'c' or 'a' (plain
annihilator a_s), s2 its spin projection (the spin of the orbital, +1 alpha, -1 beta).
"""

from functools import lru_cache
from math import factorial, sqrt
from itertools import product

ZERO = 1e-12


# --------------------------------------------------------------------------------------------------------------
# Clebsch-Gordan coefficients (Condon-Shortley), doubled arguments
# --------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def cg(j1, m1, j2, m2, j, m):
    """<j1/2 m1/2, j2/2 m2/2 | j/2 m/2>"""
    if m1 + m2 != m or abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        return 0.0
    if (j1 + m1) % 2 or (j2 + m2) % 2 or (j + m) % 2 or (j1 + j2 + j) % 2:
        return 0.0
    if j < abs(j1 - j2) or j > j1 + j2:
        return 0.0
    f = factorial
    a = (j1 + j2 - j) // 2
    b = (j1 - j2 + j) // 2
    c = (-j1 + j2 + j) // 2
    d = (j1 + j2 + j) // 2 + 1
    pre = sqrt((j + 1) * f(a) * f(b) * f(c) / f(d))
    pre *= sqrt(f((j1 + m1) // 2) * f((j1 - m1) // 2) * f((j2 + m2) // 2) * f((j2 - m2) // 2) * f((j + m) // 2)
                * f((j - m) // 2))
    s = 0.0
    for k in range(0, a + 1):
        t = [a - k, (j1 - m1) // 2 - k, (j2 + m2) // 2 - k, (j - j2 + m1) // 2 + k, (j - j1 - m2) // 2 + k]
        if min(t) < 0:
            continue
        s += (-1) ** k / (f(k) * f(t[0]) * f(t[1]) * f(t[2]) * f(t[3]) * f(t[4]))
    return pre * s


# --------------------------------------------------------------------------------------------------------------
# paths and their components (as enumeratePaths / pathComponents)
# --------------------------------------------------------------------------------------------------------------
def enumerate_paths(n_c, n_a, rank2, restr_ca=0):
    """[(k2 tuple, K2 tuple)] of the string type (n_c, n_a) with total 2K = rank2"""
    out = []

    def rec(i, k2, K2):
        if i == n_a:
            if K2[-1] == rank2:
                out.append((tuple(k2), tuple(K2)))
            return
        ranks = ([0] if i < restr_ca else [0, 2]) if i < n_c else [1]
        for k in ranks:
            if i == 0:
                rec(i + 1, k2 + [k], K2 + [k])
            else:
                prev = K2[-1]
                for K in range(abs(prev - k), prev + k + 1, 2):
                    rec(i + 1, k2 + [k], K2 + [K])

    if n_a > 0:
        rec(0, [], [])
    return out


def all_paths(n_c, n_a):
    """all (rank2, path) of the type, unrestricted"""
    out = []
    for rank2 in range(0, n_c + n_a + 1):
        for p in enumerate_paths(n_c, n_a, rank2):
            out.append((rank2, p))
    return out


def _block_components(ca, k2, q2):
    out = {}
    if ca:
        for mc in (1, -1):
            ma = q2 - mc
            if abs(ma) != 1:
                continue
            c = cg(1, mc, 1, ma, k2, q2)
            if abs(c) > ZERO:
                out[(mc, ma)] = -sqrt(2.0) * c
    elif k2 == 1 and abs(q2) == 1:
        out[(q2,)] = 1.0
    return out


@lru_cache(maxsize=None)
def path_components(n_c, n_a, path, Q2):
    """{m (doubled, of the operators in product order c_1 at_1 c_2 at_2 ... at_extra): coefficient}"""
    k2s, K2s = path

    def comps(i, Qi):
        if i == 0:
            return _block_components(0 < n_c, k2s[0], Qi)
        out = {}
        k2 = k2s[i]
        for q2 in range(-k2, k2 + 1, 2):
            Qp = Qi - q2
            if abs(Qp) > K2s[i - 1]:
                continue
            c = cg(K2s[i - 1], Qp, k2, q2, K2s[i], Qi)
            if abs(c) < ZERO:
                continue
            left = comps(i - 1, Qp)
            right = _block_components(i < n_c, k2, q2)
            for ml, cl in left.items():
                for mr, cr in right.items():
                    m = ml + mr
                    out[m] = out.get(m, 0.0) + c * cl * cr
        return out

    return {m: c for m, c in comps(len(k2s) - 1, Q2).items() if abs(c) > ZERO}


def _product_to_slots(n_c, n_a, m):
    """m in product order -> (c slots m, a slots m) in slot order"""
    mc = [m[2 * i] for i in range(n_c)]
    ma = [m[2 * i + 1] if i < n_c else m[n_c + i] for i in range(n_a)]
    return mc, ma


@lru_cache(maxsize=None)
def channel_spin_coeffs(n_c, n_a, path, Q2):
    """
    the channel operator (component Q2) as {spins: coefficient}, spins = the plain spin projections of the operators of
    the canonical string (c_1 ... c_nc a_1 ... a_na), at_m converted to plain a's (at_{+1} = a_{-1}, at_{-1} = -a_{+1})
    """
    out = {}
    for m, c in path_components(n_c, n_a, path, Q2).items():
        mc, ma = _product_to_slots(n_c, n_a, m)
        coef = c
        spins_a = []
        for x in ma:
            spins_a.append(-x)
            if x == -1:
                coef = -coef
        key = tuple(mc) + tuple(spins_a)
        out[key] = out.get(key, 0.0) + coef
    return {k: v for k, v in out.items() if abs(v) > ZERO}


@lru_cache(maxsize=None)
def channel_basis(n_c, n_a):
    """
    the expansion of every canonical spin string of the type in the channels: {spins: [(rank2, path, Q2, coef)]}
    with string(spins) = sum coef T^(rank2, path)_Q2 (the channels are orthogonal in the spin components)
    """
    out = {}
    for rank2, path in all_paths(n_c, n_a):
        for Q2 in range(-rank2, rank2 + 1, 2):
            comps = channel_spin_coeffs(n_c, n_a, path, Q2)
            norm = sum(v * v for v in comps.values())
            for s, v in comps.items():
                out.setdefault(s, []).append((rank2, path, Q2, v / norm))
    return out


# --------------------------------------------------------------------------------------------------------------
# operator strings: normal ordering (Wick) of products of spin strings
# --------------------------------------------------------------------------------------------------------------
def _canonical_sign(ops):
    """sort to canonical order (c's by slot, then a's by slot): (sign, sorted ops); ops without repeated slots"""
    key = [(0 if k == "c" else 1, slot) for k, slot, _ in ops]
    order = sorted(range(len(ops)), key=lambda i: key[i])
    inv = 0
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if order[i] > order[j]:
                inv += 1
    return (-1) ** inv, tuple(ops[i] for i in order)


def normal_order(ops):
    """
    ops (list of (kind, slot, s2)) as a sum of normal-ordered canonical strings with orbital deltas:
    [(coef, deltas (frozenset of slot pairs), canonical ops)], using a_x c_y = delta_xy delta_s - c_y a_x
    """
    terms = {}

    def rec(coef, deltas, seq):
        for i in range(len(seq) - 1):
            if seq[i][0] == "a" and seq[i + 1][0] == "c":
                a, c = seq[i], seq[i + 1]
                # exchange
                rec(-coef, deltas, seq[:i] + [c, a] + seq[i + 2:])
                # contraction
                if a[2] == c[2]:
                    rec(coef, deltas | {(min(a[1], c[1]), max(a[1], c[1]))}, seq[:i] + seq[i + 2:])
                return
        sign, can = _canonical_sign(seq)
        key = (frozenset(deltas), can)
        terms[key] = terms.get(key, 0.0) + sign * coef

    rec(1.0, frozenset(), list(ops))
    return [(v, k[0], k[1]) for k, v in terms.items() if abs(v) > ZERO]


def string_type(ops):
    """(n_c, n_a, c slots, a slots) of canonical ops"""
    cs = [o[1] for o in ops if o[0] == "c"]
    as_ = [o[1] for o in ops if o[0] == "a"]
    return len(cs), len(as_), tuple(cs), tuple(as_)


def expand_string(ops):
    """
    canonical ops as a sum of hummr channels of its type or of the adjoints of the channels of the adjoint type:
    [(coef, adjoint, n_c, n_a, slots (the slots of the channel's operators in its canonical order), rank2, path, Q2)]
    with ops = sum coef X, X = T^(rank2, path)_Q2 or (T^(rank2, path)_Q2)^dagger
    """
    n_c, n_a, cs, as_ = string_type(ops)
    if n_c <= n_a:
        spins = tuple(o[2] for o in ops)
        return [(coef, False, n_c, n_a, cs + as_, rank2, path, Q2)
                for rank2, path, Q2, coef in channel_basis(n_c, n_a).get(spins, [])]
    # adjoint: (o_1 ... o_n)^dagger = o_n^dagger ... o_1^dagger, then to canonical order
    adj = [("a" if k == "c" else "c", slot, s) for k, slot, s in reversed(ops)]
    sign, can = _canonical_sign(adj)
    n_c2, n_a2, cs2, as2 = string_type(can)
    spins = tuple(o[2] for o in can)
    return [(sign * coef, True, n_c2, n_a2, cs2 + as2, rank2, path, Q2)
            for rank2, path, Q2, coef in channel_basis(n_c2, n_a2).get(spins, [])]


def _spin_change(ops):
    """doubled change of M by the operator string"""
    return sum(s if k == "c" else -s for k, _, s in ops)


def we_ratio(adjoint, rank2, Q2, S_left, M_left, S_right, M_right):
    """
    <left S M_left| X |right S M_right> / (stretched element of the channel), X = T_Q2 or (T_Q2)^dagger
    (doubled spins; the stretched element of the adjoint is <right||T||left>, i.e. <right S S|T|left S S>)
    """
    if not adjoint:
        st = cg(S_right, S_right, rank2, S_left - S_right, S_left, S_left)
        if abs(st) < ZERO:
            return 0.0
        return cg(S_right, M_right, rank2, Q2, S_left, M_left) / st
    # <left M_l| T^dagger_Q |right M_r> = <right M_r| T_Q |left M_l>
    st = cg(S_left, S_left, rank2, S_right - S_left, S_right, S_right)
    if abs(st) < ZERO:
        return 0.0
    return cg(S_left, M_left, rank2, Q2, S_right, M_right) / st


# --------------------------------------------------------------------------------------------------------------
# the factorization of one channel
# --------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def factorize(n_c, n_a, path, rank2, mult_b, mult_k, group1, group2, mults_J):
    """
    The channel (n_c, n_a, path, rank2) between bra mult_b and ket mult_k with its slots split into group1 (left) and
    group2 (right) (slot tuples, slots numbered c_1 .. c_nc = 0 .. n_c-1, a_i = n_c + i):

    returns (products, contractions):
      products: {(mult_J, X1, X2): F}, X = (adjoint, n_c, n_a, slots, rank2, path) of the two groups, with
                stretched <b|T^ch|k> = sum F sum_J st(X1)(b, J) st(X2)(J, k) + contractions,
                st(X) = <left||X||right> stretched; for an adjoint X the stretched element of its channel between
                (right, left)
      contractions: {(deltas, X): F} with the shorter strings between b and k (deltas: slot pairs set equal)
    mults_J: the multiplicities allowed for the intermediate sectors
    """
    S_b, S_k = mult_b - 1, mult_k - 1
    Q2 = S_b - S_k
    kinds = ["c"] * n_c + ["a"] * n_a
    g1 = list(group1)
    g2 = list(group2)
    products, contractions = {}, {}
    for spins, cch in channel_spin_coeffs(n_c, n_a, path, Q2).items():
        ops1 = [(kinds[s], s, spins[s]) for s in g1]
        ops2 = [(kinds[s], s, spins[s]) for s in g2]
        _, ops1 = _canonical_sign(ops1)
        _, ops2 = _canonical_sign(ops2)
        terms = normal_order(ops1 + ops2)
        full = [(c, d, o) for c, d, o in terms if not d]
        if len(full) != 1:
            raise RuntimeError("factorize: the product does not contain the string once")
        eps = full[0][0]                          # string = eps * (G1 G2 - lower terms)
        canonical = tuple((kinds[s], s, spins[s]) for s in range(n_c + n_a))
        if full[0][2] != canonical:
            raise RuntimeError("factorize: unexpected string")
        # product term
        dM2 = _spin_change(ops2)
        M_J = S_k + dM2
        e1, e2 = expand_string(tuple(ops1)), expand_string(tuple(ops2))
        for mult_J in mults_J:
            S_J = mult_J - 1
            if abs(M_J) > S_J or (S_J - M_J) % 2:
                continue
            for c1, adj1, nc1, na1, sl1, r1, p1, q1 in e1:
                w1 = we_ratio(adj1, r1, q1, S_b, S_b, S_J, M_J)
                if abs(w1) < ZERO:
                    continue
                for c2, adj2, nc2, na2, sl2, r2, p2, q2 in e2:
                    w2 = we_ratio(adj2, r2, q2, S_J, M_J, S_k, S_k)
                    if abs(w2) < ZERO:
                        continue
                    key = (mult_J, (adj1, nc1, na1, sl1, r1, p1), (adj2, nc2, na2, sl2, r2, p2))
                    products[key] = products.get(key, 0.0) + cch * eps * c1 * c2 * w1 * w2
        # contraction terms: string = eps G1 G2 - eps sum lower
        for c, d, o in terms:
            if not d:
                continue
            for cr, adjr, ncr, nar, slr, rr, pr, qr in expand_string(o):
                w = we_ratio(adjr, rr, qr, S_b, S_b, S_k, S_k)
                if abs(w) < ZERO:
                    continue
                key = (d, (adjr, ncr, nar, slr, rr, pr))
                contractions[key] = contractions.get(key, 0.0) - eps * cch * c * cr * w
    products = {k: v for k, v in products.items() if abs(v) > 1e-10}
    contractions = {k: v for k, v in contractions.items() if abs(v) > 1e-10}
    return products, contractions


def n_contractions(n_c, group1, group2):
    """the number of possible contractions (a's of group1 with c's of group2)"""
    a1 = sum(1 for s in group1 if s >= n_c)
    c2 = sum(1 for s in group2 if s < n_c)
    return a1 * c2
