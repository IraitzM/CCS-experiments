"""Approximate counterdiabatic (CD) driving for the annealing Hamiltonian.

Conventions match the rest of the package. Energies are in GHz and times in
ns, the evolution is ``exp(-2 pi i H t)`` (so hbar = 1 / 2 pi), and

    H(s) = g(s) * Xbar + b(s) * Zbar,   Xbar = -sum_i X_i,
    Zbar = sum_ij J_ij Z_i Z_j (+ sum_i h_i Z_i),

with ``g = Gamma(s)`` and ``b = B(s)`` read from the ADV1 schedule.

The gauge potential is approximated with the nested-commutator expansion of
Claeys, Pandey, Sels and Polkovnikov (PRL 123, 090602, 2019), the same family
used by Grabarits, Balducci and del Campo (arXiv:2410.02520):

    A^(l) = i hbar sum_{k=1}^{l} beta_k S_{2k-1},   S_1 = [Xbar, Zbar],
    S_n = [H, S_{n-1}],

and the coefficients ``beta_k(s)`` minimise the action Tr(G^2) with
``G = dH/ds + (i/hbar)[A, H] = dH/ds + sum_k beta_k S_{2k}``. The driven
Hamiltonian is ``H_CD = H + (ds/dt) A``.

Since ``ad_H = g ad_Xbar + b ad_Zbar``, every ``S_n`` is a polynomial in
(g, b) whose operator coefficients ``T_{n-1}[p]`` (p = power of g) do not
depend on time. They are computed once per lattice with the Pauli algebra
below, and so are their Hilbert-Schmidt inner products. Each time step then
needs only a tiny linear solve.

Pauli strings are stored as ``c * X^x Z^z`` with 64-bit masks ``x``, ``z``,
so lattices up to 64 spins are supported.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from numpy.polynomial import Chebyshev, Polynomial

from .core import Schedule, spin_signs

HBAR = 1.0 / (2.0 * np.pi)
Edges = Sequence[tuple[int, int, float]]
ScheduleFn = Callable[[float], tuple[float, float, float, float]]


def _parity(a: np.ndarray) -> np.ndarray:
    """Parity (0 or 1) of the number of set bits of each mask."""
    return (np.bitwise_count(a) & 1).astype(np.int8)


@dataclass
class PauliSum:
    """Operator ``sum_k c_k X^{x_k} Z^{z_k}`` with uint64 masks."""

    x: np.ndarray
    z: np.ndarray
    c: np.ndarray

    @classmethod
    def from_terms(cls, x, z, c, tol: float = 1e-12) -> PauliSum:
        """Build a sum from raw terms, merging repeated strings and dropping zeros."""
        x = np.asarray(x, dtype=np.uint64)
        z = np.asarray(z, dtype=np.uint64)
        c = np.asarray(c, dtype=np.complex128)
        if x.size == 0:
            return cls(x, z, c)
        order = np.lexsort((z, x))
        x, z, c = x[order], z[order], c[order]
        new = np.ones(x.size, dtype=bool)
        new[1:] = (x[1:] != x[:-1]) | (z[1:] != z[:-1])
        starts = np.flatnonzero(new)
        csum = np.add.reduceat(c, starts)
        x, z = x[starts], z[starts]
        keep = np.abs(csum) > tol
        return cls(x[keep], z[keep], csum[keep])

    @classmethod
    def empty(cls) -> PauliSum:
        """The zero operator."""
        return cls.from_terms([], [], [])

    @property
    def nterms(self) -> int:
        """Number of strings."""
        return self.x.size

    def scaled(self, a: complex) -> PauliSum:
        """The same operator multiplied by ``a``."""
        return PauliSum(self.x, self.z, self.c * a)

    def __add__(self, other: PauliSum) -> PauliSum:
        """Sum of two Pauli sums."""
        return PauliSum.from_terms(
            np.concatenate([self.x, other.x]),
            np.concatenate([self.z, other.z]),
            np.concatenate([self.c, other.c]),
        )

    def support(self) -> np.ndarray:
        """Number of qubits each string acts on."""
        return np.bitwise_count(self.x | self.z)


def _commutator_terms(
    x1: np.ndarray, z1: np.ndarray, c1: np.ndarray, B: PauliSum
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``[P_t, Q_u]`` for column vectors of strings ``P_t`` against every string ``Q_u`` of B.

    Returns a mask of the pairs that do not commute and, on the full ``(t, u)`` grid,
    the masks and coefficients of the products: ``[P, Q] = 2 P Q`` when they
    anticommute.
    """
    p12 = _parity(z1 & B.x[None, :])  # sign of X^x1 Z^z1 X^x2 Z^z2 reordering
    p21 = _parity(B.z[None, :] & x1)
    m = p12 != p21
    coef = 2.0 * (1 - 2 * p12.astype(np.int64)) * (c1 * B.c[None, :])
    return m, x1 ^ B.x[None, :], z1 ^ B.z[None, :], coef


def commutator(A: PauliSum, B: PauliSum, chunk: int = 4_000_000) -> PauliSum:
    """[A, B] for Pauli sums, processed in chunks of A."""
    if A.nterms == 0 or B.nterms == 0:
        return PauliSum.empty()
    xs, zs, cs = [], [], []
    step = max(1, chunk // max(1, B.nterms))
    for s in range(0, A.nterms, step):
        sl_ = slice(s, s + step)
        m, xx, zz, coef = _commutator_terms(A.x[sl_, None], A.z[sl_, None], A.c[sl_, None], B)
        if not m.any():
            continue
        xs.append(xx[m])
        zs.append(zz[m])
        cs.append(coef[m])
        # keep memory in check by compressing as we go
        if sum(a.size for a in xs) > 8 * chunk:
            P = PauliSum.from_terms(np.concatenate(xs), np.concatenate(zs), np.concatenate(cs))
            xs, zs, cs = [P.x], [P.z], [P.c]
    if not xs:
        return PauliSum.empty()
    return PauliSum.from_terms(np.concatenate(xs), np.concatenate(zs), np.concatenate(cs))


def inner(A: PauliSum, B: PauliSum) -> complex:
    """Normalised Hilbert-Schmidt product Tr(A B) / 2^N."""
    if A.nterms == 0 or B.nterms == 0:
        return 0.0
    x = np.concatenate([A.x, B.x])
    z = np.concatenate([A.z, B.z])
    tag = np.concatenate([np.zeros(A.nterms, np.int8), np.ones(B.nterms, np.int8)])
    c = np.concatenate([A.c, B.c])
    o = np.lexsort((tag, z, x))
    x, z, tag, c = x[o], z[o], tag[o], c[o]
    match = (x[1:] == x[:-1]) & (z[1:] == z[:-1]) & (tag[:-1] == 0) & (tag[1:] == 1)
    i = np.flatnonzero(match)
    # (X^x Z^z)(X^x Z^z) = (-1)^{|z & x|} I
    sgn = 1 - 2 * _parity(z[i] & x[i]).astype(np.int64)
    return complex(np.sum(c[i] * c[i + 1] * sgn))


def ising_operators(n: int, edges: Edges, h=None) -> tuple[PauliSum, PauliSum]:
    """Return (Xbar, Zbar) for the given lattice."""
    one = np.uint64(1)
    xb = PauliSum.from_terms(
        [one << np.uint64(i) for i in range(n)], np.zeros(n, np.uint64), -np.ones(n)
    )
    zz = [(1 << i) | (1 << j) for i, j, _ in edges]
    zc = [float(J) for _, _, J in edges]
    if h is not None:
        for i, hi in enumerate(h):
            if hi != 0.0:
                zz.append(1 << i)
                zc.append(float(hi))
    zb = PauliSum.from_terms(np.zeros(len(zz), np.uint64), np.array(zz, np.uint64), zc)
    return xb, zb


def _monomials(g: float, b: float, m: int) -> np.ndarray:
    """``[b^m, g b^(m-1), ..., g^m]``: the powers that multiply ``T[m][p]``."""
    return np.array([g**p * b ** (m - p) for p in range(m + 1)])


class NestedCD:
    """Precomputed nested-commutator CD expansion up to a given order.

    ``T[m][p]`` is the coefficient of ``g^p b^(m-p)`` in ``ad_H^m [Xbar, Zbar]``,
    so ``S_{m+1} = sum_p g^p b^(m-p) T[m][p]``.
    """

    def __init__(
        self,
        n: int,
        edges: Edges,
        order: int = 1,
        h=None,
        max_terms: int = 20_000_000,
        verbose: bool = False,
        coeffs: str = "variational",
        gap_frac: float = 0.2,
        gap_fn: Callable | None = None,
    ) -> None:
        """Build the operator expansion and its Gram tensors.

        ``coeffs`` is "variational" (action minimisation, Sels and Polkovnikov) or
        "chebyshev" (odd polynomial fit of -1/omega on [Delta, omega_max], Finzgar et al.).
        For "chebyshev", ``gap_fn(s, g, b) -> (Delta, omega_max)`` sets the window.
        By default omega_max is twice the largest single-spin energy scale,
        2 max_i (g + b sum_j |J_ij| + b |h_i|), and Delta = gap_frac * omega_max.
        """
        self.n = n
        self.order = order
        self.coeffs = coeffs
        self.gap_frac = float(gap_frac)
        self.gap_fn = gap_fn
        loc = np.zeros(n)
        for i, j, J in edges:
            loc[i] += abs(J)
            loc[j] += abs(J)
        if h is not None:
            loc += np.abs(np.asarray(h, float))
        self._loc_max = float(loc.max()) if n else 0.0
        self.Xb, self.Zb = ising_operators(n, edges, h)
        T = [[commutator(self.Xb, self.Zb)]]
        for m in range(1, 2 * self.order):  # need S_{2l} = sum T[2l-1]
            row = []
            for p in range(m + 1):
                acc = PauliSum.empty()
                if p >= 1:
                    acc = commutator(self.Xb, T[m - 1][p - 1])
                if p <= m - 1:
                    tz = commutator(self.Zb, T[m - 1][p])
                    acc = tz if p == 0 else acc + tz
                row.append(acc)
                if acc.nterms > max_terms:
                    raise MemoryError(f"T[{m}][{p}] has {acc.nterms} terms")
            T.append(row)
            if verbose:
                print(f"  T[{m}]: terms per p = {[t.nterms for t in row]}", flush=True)
        self.T = T
        # Gram tensors for the even S operators (odd m) and their overlap with dH
        self.even_m = [2 * k - 1 for k in range(1, self.order + 1)]
        self.G: dict[tuple[int, int], np.ndarray] = {}
        for a in self.even_m:
            for b in self.even_m:
                if (b, a) in self.G:
                    self.G[(a, b)] = self.G[(b, a)].T
                    continue
                M = np.zeros((a + 1, b + 1))
                for p in range(a + 1):
                    for q in range(b + 1):
                        M[p, q] = inner(T[a][p], T[b][q]).real
                self.G[(a, b)] = M
        self.vX = {a: self._overlaps(a, self.Xb) for a in self.even_m}
        self.vZ = {a: self._overlaps(a, self.Zb) for a in self.even_m}

    def _overlaps(self, m: int, P: PauliSum) -> np.ndarray:
        """Real parts of ``<T[m][p], P>`` for every ``p``."""
        return np.array([inner(self.T[m][p], P).real for p in range(m + 1)])

    def window(self, s: float | None, g: float, b: float) -> tuple[float, float]:
        """Spectral window ``(Delta, omega_max)`` of the Chebyshev fit at one instant."""
        if self.gap_fn is not None:
            return self.gap_fn(s, g, b)
        wmax = 2.0 * (abs(g) + abs(b) * self._loc_max)
        return self.gap_frac * wmax, wmax

    def betas(
        self, g: float, b: float, dg: float, db: float, rcond: float = 1e-10, s: float | None = None
    ) -> np.ndarray:
        """Coefficients beta_k (k = 1..order) at one instant."""
        if self.coeffs == "chebyshev":
            lo, hi = self.window(s, g, b)
            c = chebyshev_inverse_coeffs(self.order, lo, hi)
            return (g * db - dg * b) * c  # ad_H^(2k-1) dH = (g b' - g' b) S_(2k-1)
        L = self.order
        Gm = np.zeros((L, L))
        rhs = np.zeros(L)
        for j, a in enumerate(self.even_m):
            ma = _monomials(g, b, a)
            rhs[j] = -(ma @ (dg * self.vX[a] + db * self.vZ[a]))
            for k, c in enumerate(self.even_m):
                Gm[j, k] = ma @ self.G[(a, c)] @ _monomials(g, b, c)
        beta, *_ = np.linalg.lstsq(Gm, rhs, rcond=rcond)
        return beta

    def _gauge_index(self) -> list[tuple[int, int, int]]:
        """``(k, m, p)`` of every gauge component: order k, nesting depth m = 2k-2, power p."""
        return [(k, 2 * k - 2, p) for k in range(1, self.order + 1) for p in range(2 * k - 1)]

    def gauge_components(self) -> list[tuple[int, int, PauliSum]]:
        """Operators multiplying each scalar in A: list of (k, p, PauliSum).

        A = i hbar sum_k beta_k sum_p g^p b^(2k-2-p) T[2k-2][p].
        """
        # i * T is Hermitian
        return [(k, p, self.T[m][p].scaled(1j)) for k, m, p in self._gauge_index()]

    def gauge_weights(
        self, g: float, b: float, dg: float, db: float, sdot: float, s: float | None = None
    ) -> np.ndarray:
        """Scalar weight of each gauge component at one instant."""
        beta = self.betas(g, b, dg, db, s=s)
        return np.array(
            [HBAR * sdot * beta[k - 1] * g**p * b ** (m - p) for k, m, p in self._gauge_index()]
        )


def chebyshev_inverse_coeffs(d: int, lo: float, hi: float) -> np.ndarray:
    """c_1..c_d with p(w) = sum_k c_k w^(2k-1) close to -1/w for lo <= |w| <= hi.

    Following Finzgar et al. (PRL 135, 180602, App. A): interpolate -1/u on
    u in [lo^2, hi^2] at Chebyshev nodes with a degree d-1 polynomial Q, then
    p(w) = w Q(w^2). The exact gauge potential has p(w) = -1/w, because
    (ad_H^m dH)_mn = w_mn^m dH_mn and A_mn = -i hbar dH_mn / w_mn.
    """
    lo2, hi2 = float(lo) ** 2, float(hi) ** 2
    if hi2 <= lo2 * (1 + 1e-12):
        q = np.zeros(d)
        q[0] = -1.0 / lo2
        return q
    Q = Chebyshev.interpolate(lambda u: -1.0 / u, d - 1, domain=[lo2, hi2])
    q = Q.convert(kind=Polynomial).coef
    out = np.zeros(d)
    out[: len(q)] = q
    return out


def _hermitian_string(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Phase that makes X^x Z^z Hermitian: (X^x Z^z)^dag = (-1)^{|x & z|} X^x Z^z."""
    return np.where(_parity(x & z) == 1, 1j, 1.0)


def _row_commutator(
    x: np.ndarray, z: np.ndarray, c: np.ndarray, B: PauliSum
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """[P_t, B] for every single string P_t = c_t X^x_t Z^z_t, keeping the row index t."""
    m, xx, zz, coef = _commutator_terms(x[:, None], z[:, None], c[:, None], B)
    rows = np.broadcast_to(np.arange(x.size)[:, None], m.shape)[m]
    return rows, xx[m], zz[m], coef[m]


def _index_of(keys: PauliSum, xq: np.ndarray, zq: np.ndarray) -> np.ndarray:
    """Position in ``keys`` of each string ``(xq, zq)``, all of which must be present."""
    o = np.lexsort((keys.z, keys.x))
    kv = np.rec.fromarrays([keys.x[o], keys.z[o]])
    qv = np.rec.fromarrays([xq, zq])
    return o[np.searchsorted(kv, qv)]


def _solve_pos(M: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Solve ``M a = r`` for a positive semi-definite ``M``, robust to near singularity.

    Cholesky is ~40x faster than an SVD-based least-squares solve and agrees with
    it to 1e-14 when M is well conditioned. M becomes singular late in the anneal,
    once the transverse field is off: then r vanishes too and the CD term is zero.
    A tiny ridge keeps Cholesky usable there, instead of a minute-long lstsq.
    """
    if not np.any(r):
        return np.zeros_like(r)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", sl.LinAlgWarning)
            return sl.solve(M, r, assume_a="pos", check_finite=False)
    except (np.linalg.LinAlgError, sl.LinAlgWarning):
        M = M + 1e-10 * np.abs(np.diag(M)).max() * np.eye(len(M))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", sl.LinAlgWarning)
                return sl.solve(M, r, assume_a="pos", check_finite=False)
        except np.linalg.LinAlgError:
            a, *_ = np.linalg.lstsq(M, r, rcond=1e-10)
            return a


class LocalCD:
    """Nested-commutator ansatz with one variational coefficient per Pauli string.

    The strings are those of the global expansion up to ``order``
    (Y_i Z_j at first order, three-spin strings at second order, ...), as in the
    site-resolved ansatz of Grabarits, Balducci and del Campo (arXiv:2410.02520).
    A = hbar sum_t alpha_t O_t with O_t Hermitian strings, and alpha minimises
    Tr(G^2), G = dH/ds + (i/hbar)[A, H]. With C_t = i[O_t, H] = g CX_t + b CZ_t the
    normal equations are quadratic in (g, b), so all Gram matrices are precomputed.
    """

    def __init__(self, n: int, edges: Edges, order: int = 1, h=None) -> None:
        """Collect the strings of the global expansion and precompute the Gram matrices."""
        base = NestedCD(n, edges, order=order, h=h)
        self.Xb, self.Zb = base.Xb, base.Zb
        Ps = [P for m in range(0, 2 * order - 1, 2) for P in base.T[m]]
        xs = np.concatenate([P.x for P in Ps])
        zs = np.concatenate([P.z for P in Ps])
        U = PauliSum.from_terms(xs, zs, np.ones(xs.size))
        self.x, self.z = U.x, U.z
        self.phase = _hermitian_string(self.x, self.z)
        T = self.x.size
        rX = _row_commutator(self.x, self.z, 1j * self.phase, self.Xb)  # i[O_t, Xbar]
        rZ = _row_commutator(self.x, self.z, 1j * self.phase, self.Zb)
        # common column index over every string that appears
        allx = np.concatenate([rX[1], rZ[1], self.Xb.x, self.Zb.x])
        allz = np.concatenate([rX[2], rZ[2], self.Xb.z, self.Zb.z])
        keys = PauliSum.from_terms(allx, allz, np.ones(allx.size))
        K = keys.x.size
        sigma = (1 - 2 * _parity(keys.x & keys.z)).astype(float)
        MX = sp.csr_matrix((rX[3], (rX[0], _index_of(keys, rX[1], rX[2]))), shape=(T, K))
        MZ = sp.csr_matrix((rZ[3], (rZ[0], _index_of(keys, rZ[1], rZ[2]))), shape=(T, K))
        vX = np.zeros(K, complex)
        vX[_index_of(keys, self.Xb.x, self.Xb.z)] = self.Xb.c
        vZ = np.zeros(K, complex)
        vZ[_index_of(keys, self.Zb.x, self.Zb.z)] = self.Zb.c
        S = sp.diags(sigma)
        self.GXX = (MX @ S @ MX.T).toarray().real
        self.GZZ = (MZ @ S @ MZ.T).toarray().real
        self.GXZ = (MX @ S @ MZ.T).toarray().real
        self.rXX = (MX @ (sigma * vX)).real
        self.rZX = (MZ @ (sigma * vX)).real
        self.rXZ = (MX @ (sigma * vZ)).real
        self.rZZ = (MZ @ (sigma * vZ)).real
        self.order = order

    @property
    def nterms(self) -> int:
        """Number of Pauli strings, one coefficient each."""
        return self.x.size

    def alphas(self, g: float, b: float, dg: float, db: float) -> np.ndarray:
        """Per-string coefficients alpha_t at one instant."""
        M = g * g * self.GXX + g * b * (self.GXZ + self.GXZ.T) + b * b * self.GZZ
        r = -(dg * (g * self.rXX + b * self.rZX) + db * (g * self.rXZ + b * self.rZZ))
        if not (g or b):
            return np.zeros_like(r)
        return _solve_pos(M, r)

    def gauge_components(self) -> list[tuple[int, int, PauliSum]]:
        """One component per string: ``(1, t, O_t)``."""
        return [
            (1, t, PauliSum(self.x[t : t + 1], self.z[t : t + 1], self.phase[t : t + 1]))
            for t in range(self.nterms)
        ]

    def gauge_weights(
        self, g: float, b: float, dg: float, db: float, sdot: float, s: float | None = None
    ) -> np.ndarray:
        """Scalar weight of each string at one instant."""
        return HBAR * sdot * self.alphas(g, b, dg, db)


CDTerms = NestedCD | LocalCD


def build_cd(name: str, n: int, edges: Edges) -> CDTerms | None:
    """CD variant from a short name: ``bare``, ``var-<l>``, ``cheb-<l>`` or ``local-<l>``.

    ``var`` is the global nested-commutator expansion with variational coefficients,
    ``cheb`` the same operators with Chebyshev coefficients and ``local`` one
    variational coefficient per string; ``<l>`` is the order.
    """
    if name == "bare":
        return None
    kind, _, order = name.rpartition("-")
    if kind == "var":
        return NestedCD(n, edges, order=int(order))
    if kind == "cheb":
        return NestedCD(n, edges, order=int(order), coeffs="chebyshev")
    if kind == "local":
        return LocalCD(n, edges, order=int(order))
    raise ValueError(f"unknown CD variant: {name}")


def schedule_with_derivatives(sched: Schedule) -> ScheduleFn:
    """Return a function s -> (g, b, dg/ds, db/ds) from the tabulated schedule."""
    s_arr, G, B = sched
    dG = np.gradient(G, s_arr)
    dB = np.gradient(B, s_arr)

    def f(s: float) -> tuple[float, float, float, float]:
        """Schedule and its derivatives at ``s``, by linear interpolation."""
        return (
            float(np.interp(s, s_arr, G)),
            float(np.interp(s, s_arr, B)),
            float(np.interp(s, s_arr, dG)),
            float(np.interp(s, s_arr, dB)),
        )

    return f


# ---------------------------------------------------------------------------
# Dense/sparse statevector simulation for small systems (validation, studies)
# ---------------------------------------------------------------------------


def pauli_to_sparse(P: PauliSum, n: int) -> sp.csr_matrix:
    """Sparse matrix of a Pauli sum in the computational (Z) basis."""
    N = 1 << n
    if P.nterms == 0:
        return sp.csr_matrix((N, N), dtype=np.complex128)
    idx = np.arange(N, dtype=np.uint64)
    rows, cols, vals = [], [], []
    for x in np.unique(P.x):
        sel = P.x == x
        diag = np.zeros(N, dtype=np.complex128)
        for z, c in zip(P.z[sel], P.c[sel], strict=True):
            diag += c * (1 - 2 * _parity(idx & z).astype(np.float64))
        nz = diag != 0
        # (X^x v)[i] = v[i ^ x]  ->  M[i ^ x, i] = diag[i]
        rows.append((idx[nz] ^ x).astype(np.int64))
        cols.append(idx[nz].astype(np.int64))
        vals.append(diag[nz])
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)
    )


def _one_norm(M: sp.csr_matrix) -> float:
    """Induced 1-norm (largest column sum of absolute values) of a sparse matrix."""
    return float(abs(M).sum(axis=0).max())


class SmallSystem:
    """Exact annealing (optionally with CD terms) for n <~ 16 spins."""

    def __init__(
        self, n: int, edges: Edges, order: int = 0, h=None, cd: CDTerms | None = None
    ) -> None:
        """Build the sparse Hamiltonian terms.

        ``order > 0`` builds a global variational NestedCD; or pass any ``cd`` object
        with ``gauge_components()`` and ``gauge_weights(g, b, dg, db, sdot, s)``.
        """
        self.n = n
        self.order = order
        self.edges = edges
        self.Xb, self.Zb = ising_operators(n, edges, h)
        self.MX = pauli_to_sparse(self.Xb, n)
        self.MZ = pauli_to_sparse(self.Zb, n)
        self.zdiag = self.MZ.diagonal().real
        self.cd = cd
        if self.cd is None and order > 0:
            self.cd = NestedCD(n, edges, order=order, h=h)
        self.MA = []
        if self.cd is not None:
            self.MA = [pauli_to_sparse(P, n) for _, _, P in self.cd.gauge_components()]
        self.nX, self.nZ = _one_norm(self.MX), _one_norm(self.MZ)
        self.nA = [_one_norm(M) for M in self.MA]

    def _cd_weights(
        self, s: float, sched_point: tuple[float, float, float, float], sdot: float, cd_scale: float
    ) -> np.ndarray | None:
        """Weights of the CD components at ``s``, or None when CD is off."""
        if self.cd is None or cd_scale == 0.0:
            return None
        return self.cd.gauge_weights(*sched_point, sdot, s=s) * cd_scale

    def hamiltonian(
        self, s: float, sfun: ScheduleFn, sdot: float, cd_scale: float = 1.0
    ) -> sp.csr_matrix:
        """Driven Hamiltonian ``H(s) + (ds/dt) A(s)`` as a sparse matrix."""
        point = sfun(s)
        g, b = point[:2]
        H = g * self.MX + b * self.MZ
        w = self._cd_weights(s, point, sdot, cd_scale)
        if w is not None:
            for wk, M in zip(w, self.MA, strict=True):
                H = H + wk * M
        return H

    def ground_state(self, s: float, sfun: ScheduleFn) -> np.ndarray:
        """Ground state of the bare Hamiltonian at ``s``."""
        g, b, _, _ = sfun(s)
        H = g * self.MX + b * self.MZ
        if self.n <= 10:
            _, vecs = np.linalg.eigh(H.toarray())
        else:
            _, vecs = sla.eigsh(H, k=1, which="SA")
        return vecs[:, 0].astype(np.complex128)

    def evolve(
        self,
        ta: float,
        sched: Schedule,
        dt: float = 0.005,
        cd_scale: float = 1.0,
        observe: Callable[[np.ndarray], Any] | None = None,
        every: int = 10,
        floquet_f: float | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, Any]]]:
        """Midpoint exponential integrator from the instantaneous ground state.

        With ``floquet_f`` (GHz) the first-order global CD term is not added directly.
        Instead the two schedule terms oscillate in quadrature,
            g -> g + a cos(2 pi f t),  b -> b + a' sin(2 pi f t),
        whose leading high-frequency effective term is i (a a' / 2f) [Xbar, Zbar].
        Matching it to (ds/dt) i hbar beta_1 [Xbar, Zbar] gives a a' = f (ds/dt) beta_1 / pi.
        This needs only the controls an annealer already has. ``self.cd`` must be a
        NestedCD; only its first-order coefficient is used.

        Returns the final state and ``observe(psi)`` every ``every`` steps, with ``s``.
        """
        sfun = schedule_with_derivatives(sched)
        psi = self.ground_state(0.0, sfun)
        if floquet_f is not None:
            dt = min(dt, 1.0 / (40.0 * floquet_f))
        nsteps = round(ta / dt)
        dt = ta / nsteps
        sdot = 1.0 / ta
        obs = []
        for k in range(nsteps):
            s = (k + 0.5) * dt / ta
            point = sfun(s)
            g, b, dg, db = point
            w = None
            if floquet_f is not None:
                if not isinstance(self.cd, NestedCD):
                    raise TypeError("Floquet modulation needs a NestedCD")
                t = (k + 0.5) * dt
                prod = floquet_f * sdot * self.cd.betas(g, b, dg, db, s=s)[0] / np.pi
                amp = np.sqrt(abs(prod))
                g = g + amp * np.cos(2 * np.pi * floquet_f * t)
                b = b + np.sign(prod) * amp * np.sin(2 * np.pi * floquet_f * t)
            else:
                w = self._cd_weights(s, point, sdot, cd_scale)
            terms = [(g, self.MX, self.nX), (b, self.MZ, self.nZ)]
            if w is not None:
                terms += list(zip(w, self.MA, self.nA, strict=True))
            psi = self._taylor_step(terms, psi, dt)
            if observe is not None and (k + 1) % every == 0:
                obs.append(((k + 1) * dt / ta, observe(psi)))
        return psi, obs

    @staticmethod
    def _taylor_step(terms, psi: np.ndarray, dt: float, tol: float = 1e-12, max_terms: int = 60):
        """Psi <- exp(-2 pi i dt H) psi, with H = sum w_k M_k, by Taylor series.

        The step is split so that 2 pi dt ||H||_1 stays below ~1.
        """
        norm = sum(abs(w) * nrm for w, _, nrm in terms)
        nsub = max(1, int(np.ceil(2 * np.pi * dt * norm)))
        h = dt / nsub
        for _ in range(nsub):
            out = psi.copy()
            v = psi
            for j in range(1, max_terms):
                Hv = sum(w * (M @ v) for w, M, _ in terms)
                v = (-2j * np.pi * h / j) * Hv
                out += v
                if np.linalg.norm(v) < tol:
                    break
            psi = out
        return psi

    # observables -----------------------------------------------------------
    def correlations(self, psi: np.ndarray) -> np.ndarray:
        """Matrix of ``<Z_i Z_j>`` (with ones on the diagonal)."""
        spins = spin_signs(self.n)
        return (spins * (np.abs(psi) ** 2)[None, :]) @ spins.T

    def problem_energy(self, psi: np.ndarray) -> float:
        """Expectation value of the classical problem Hamiltonian Zbar."""
        return float(np.sum(np.abs(psi) ** 2 * self.zdiag))

    def ground_energy(self) -> float:
        """Exact classical ground-state energy."""
        return float(self.zdiag.min())

    def ground_probability(self, psi: np.ndarray, tol: float = 1e-9) -> float:
        """Total probability of the classical ground states."""
        e0 = self.zdiag.min()
        return float(np.sum(np.abs(psi[self.zdiag < e0 + tol]) ** 2))

    def entanglement(self, psi: np.ndarray, cut: int) -> float:
        """Von Neumann entropy (bits) between qubits < cut and the rest."""
        M = psi.reshape(1 << (self.n - cut), 1 << cut)
        p = np.linalg.svd(M, compute_uv=False) ** 2
        p = p[p > 1e-14]
        return float(-np.sum(p * np.log2(p)))
