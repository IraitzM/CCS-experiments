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
from dataclasses import dataclass
import numpy as np

HBAR = 1.0 / (2.0 * np.pi)


def _parity(a):
    return (np.bitwise_count(a) & 1).astype(np.int8)


@dataclass
class PauliSum:
    """Operator ``sum_k c_k X^{x_k} Z^{z_k}`` with uint64 masks."""
    x: np.ndarray
    z: np.ndarray
    c: np.ndarray

    @classmethod
    def from_terms(cls, x, z, c, tol=1e-12):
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

    @property
    def nterms(self):
        return int(self.x.size)

    def scaled(self, a):
        return PauliSum(self.x, self.z, self.c * a)

    def __add__(self, other):
        return PauliSum.from_terms(np.concatenate([self.x, other.x]),
                                   np.concatenate([self.z, other.z]),
                                   np.concatenate([self.c, other.c]))

    def support(self):
        """Number of qubits each string acts on."""
        return np.bitwise_count(self.x | self.z)


def commutator(A: PauliSum, B: PauliSum, chunk=4_000_000) -> PauliSum:
    """[A, B] for Pauli sums, processed in chunks of A."""
    if A.nterms == 0 or B.nterms == 0:
        return PauliSum.from_terms([], [], [])
    xs, zs, cs = [], [], []
    step = max(1, chunk // max(1, B.nterms))
    x2, z2, c2 = B.x[None, :], B.z[None, :], B.c[None, :]
    for s in range(0, A.nterms, step):
        x1 = A.x[s:s + step, None]
        z1 = A.z[s:s + step, None]
        c1 = A.c[s:s + step, None]
        p12 = _parity(z1 & x2)          # sign of X^x1 Z^z1 X^x2 Z^z2 reordering
        p21 = _parity(z2 & x1)
        m = p12 != p21
        if not m.any():
            continue
        sign = (1 - 2 * p12.astype(np.int64))
        coef = 2.0 * sign * (c1 * c2)
        xx = np.broadcast_to(x1 ^ x2, m.shape)[m]
        zz = np.broadcast_to(z1 ^ z2, m.shape)[m]
        xs.append(xx)
        zs.append(zz)
        cs.append(coef[m])
        # keep memory in check by compressing as we go
        if sum(a.size for a in xs) > 8 * chunk:
            P = PauliSum.from_terms(np.concatenate(xs), np.concatenate(zs),
                                    np.concatenate(cs))
            xs, zs, cs = [P.x], [P.z], [P.c]
    if not xs:
        return PauliSum.from_terms([], [], [])
    return PauliSum.from_terms(np.concatenate(xs), np.concatenate(zs),
                               np.concatenate(cs))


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


def ising_operators(n, edges, h=None):
    """Return (Xbar, Zbar) for the given lattice."""
    one = np.uint64(1)
    xb = PauliSum.from_terms([one << np.uint64(i) for i in range(n)],
                             np.zeros(n, np.uint64), -np.ones(n))
    zx, zz, zc = [], [], []
    for i, j, J in edges:
        zx.append(0)
        zz.append((1 << int(i)) | (1 << int(j)))
        zc.append(float(J))
    if h is not None:
        for i, hi in enumerate(h):
            if hi != 0.0:
                zx.append(0)
                zz.append(1 << i)
                zc.append(float(hi))
    zb = PauliSum.from_terms(np.array(zx, np.uint64), np.array(zz, np.uint64), zc)
    return xb, zb


class NestedCD:
    """Precomputed nested-commutator CD expansion up to a given order.

    ``T[m][p]`` is the coefficient of ``g^p b^(m-p)`` in ``ad_H^m [Xbar, Zbar]``,
    so ``S_{m+1} = sum_p g^p b^(m-p) T[m][p]``.
    """

    def __init__(self, n, edges, order=1, h=None, max_terms=20_000_000,
                 verbose=False, coeffs="variational", gap_frac=0.2, gap_fn=None):
        """coeffs: "variational" (action minimisation, Sels and Polkovnikov) or
        "chebyshev" (odd polynomial fit of -1/omega on [Delta, omega_max], Finzgar et al.).

        For "chebyshev", ``gap_fn(s, g, b) -> (Delta, omega_max)`` sets the window.
        By default omega_max is twice the largest single-spin energy scale,
        2 max_i (g + b sum_j |J_ij| + b |h_i|), and Delta = gap_frac * omega_max.
        """
        self.n = n
        self.order = int(order)
        self.coeffs = coeffs
        self.gap_frac = float(gap_frac)
        self.gap_fn = gap_fn
        loc = np.zeros(n)
        for i, j, J in edges:
            loc[int(i)] += abs(J)
            loc[int(j)] += abs(J)
        if h is not None:
            loc += np.abs(np.asarray(h, float))
        self._loc_max = float(loc.max()) if n else 0.0
        self.Xb, self.Zb = ising_operators(n, edges, h)
        K = commutator(self.Xb, self.Zb)
        mmax = 2 * self.order - 1            # need S_{2l} = sum T[2l-1]
        T = [[K]]
        for m in range(1, mmax + 1):
            row = []
            for p in range(m + 1):
                acc = None
                if p - 1 >= 0:
                    acc = commutator(self.Xb, T[m - 1][p - 1])
                if p <= m - 1:
                    tz = commutator(self.Zb, T[m - 1][p])
                    acc = tz if acc is None else acc + tz
                row.append(acc)
                if acc.nterms > max_terms:
                    raise MemoryError(f"T[{m}][{p}] has {acc.nterms} terms")
            T.append(row)
            if verbose:
                print(f"  T[{m}]: terms per p = {[t.nterms for t in row]}", flush=True)
        self.T = T
        # Gram tensors for the even S operators (odd m) and their overlap with dH
        self.even_m = [2 * k - 1 for k in range(1, self.order + 1)]
        self.G = {}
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
        self.vX = {a: np.array([inner(T[a][p], self.Xb).real for p in range(a + 1)])
                   for a in self.even_m}
        self.vZ = {a: np.array([inner(T[a][p], self.Zb).real for p in range(a + 1)])
                   for a in self.even_m}

    @staticmethod
    def _mono(g, b, m):
        return np.array([g ** p * b ** (m - p) for p in range(m + 1)])

    def window(self, s, g, b):
        if self.gap_fn is not None:
            return self.gap_fn(s, g, b)
        wmax = 2.0 * (abs(g) + abs(b) * self._loc_max)
        return self.gap_frac * wmax, wmax

    def betas(self, g, b, dg, db, rcond=1e-10, s=None):
        """Coefficients beta_k (k = 1..order) at one instant."""
        if self.coeffs == "chebyshev":
            lo, hi = self.window(s, g, b)
            c = chebyshev_inverse_coeffs(self.order, lo, hi)
            return (g * db - dg * b) * c     # ad_H^(2k-1) dH = (g b' - g' b) S_(2k-1)
        L = self.order
        Gm = np.zeros((L, L))
        rhs = np.zeros(L)
        for j, a in enumerate(self.even_m):
            ma = self._mono(g, b, a)
            rhs[j] = -(ma @ (dg * self.vX[a] + db * self.vZ[a]))
            for k, c in enumerate(self.even_m):
                mc = self._mono(g, b, c)
                Gm[j, k] = ma @ self.G[(a, c)] @ mc
        beta, *_ = np.linalg.lstsq(Gm, rhs, rcond=rcond)
        return beta

    def gauge_components(self):
        """Operators multiplying each scalar in A: list of (k, p, PauliSum).

        A = i hbar sum_k beta_k sum_p g^p b^(2k-2-p) T[2k-2][p].
        """
        out = []
        for k in range(1, self.order + 1):
            m = 2 * k - 2
            for p in range(m + 1):
                out.append((k, p, self.T[m][p].scaled(1j)))  # i * T is Hermitian
        return out

    def gauge_weights(self, g, b, dg, db, sdot, s=None):
        """Scalar weight of each gauge component at one instant."""
        beta = self.betas(g, b, dg, db, s=s)
        w = []
        for k in range(1, self.order + 1):
            m = 2 * k - 2
            for p in range(m + 1):
                w.append(HBAR * sdot * beta[k - 1] * g ** p * b ** (m - p))
        return np.array(w)


def chebyshev_inverse_coeffs(d, lo, hi):
    """c_1..c_d with p(w) = sum_k c_k w^(2k-1) close to -1/w for lo <= |w| <= hi.

    Following Finzgar et al. (PRL 135, 180602, App. A): interpolate -1/u on
    u in [lo^2, hi^2] at Chebyshev nodes with a degree d-1 polynomial Q, then
    p(w) = w Q(w^2). The exact gauge potential has p(w) = -1/w, because
    (ad_H^m dH)_mn = w_mn^m dH_mn and A_mn = -i hbar dH_mn / w_mn.
    """
    from numpy.polynomial import Chebyshev
    lo2, hi2 = float(lo) ** 2, float(hi) ** 2
    if hi2 <= lo2 * (1 + 1e-12):
        q = np.zeros(d)
        q[0] = -1.0 / lo2
        return q
    Q = Chebyshev.interpolate(lambda u: -1.0 / u, d - 1, domain=[lo2, hi2])
    q = Q.convert(kind=np.polynomial.Polynomial).coef
    out = np.zeros(d)
    out[:len(q)] = q
    return out


def _hermitian_string(x, z):
    """Phase that makes X^x Z^z Hermitian: (X^x Z^z)^dag = (-1)^{|x & z|} X^x Z^z."""
    return np.where(_parity(x & z) == 1, 1j, 1.0)


def _row_commutator(x, z, c, B: PauliSum):
    """[P_t, B] for every single string P_t = c_t X^x_t Z^z_t, keeping the row index t."""
    x1, z1, c1 = x[:, None], z[:, None], c[:, None]
    p12 = _parity(z1 & B.x[None, :])
    p21 = _parity(B.z[None, :] & x1)
    m = p12 != p21
    rows = np.broadcast_to(np.arange(x.size)[:, None], m.shape)[m]
    coef = (2.0 * (1 - 2 * p12.astype(np.int64)) * (c1 * B.c[None, :]))[m]
    return rows, (x1 ^ B.x[None, :])[m], (z1 ^ B.z[None, :])[m], coef


class LocalCD:
    """Nested-commutator ansatz with one variational coefficient per Pauli string.

    The strings are those of the global expansion up to ``order``
    (Y_i Z_j at first order, three-spin strings at second order, ...), as in the
    site-resolved ansatz of Grabarits, Balducci and del Campo (arXiv:2410.02520).
    A = hbar sum_t alpha_t O_t with O_t Hermitian strings, and alpha minimises
    Tr(G^2), G = dH/ds + (i/hbar)[A, H]. With C_t = i[O_t, H] = g CX_t + b CZ_t the
    normal equations are quadratic in (g, b), so all Gram matrices are precomputed.
    """

    def __init__(self, n, edges, order=1, h=None):
        import scipy.sparse as sp
        base = NestedCD(n, edges, order=order, h=h)
        self.Xb, self.Zb = base.Xb, base.Zb
        xs = np.concatenate([P.x for m in range(0, 2 * order - 1, 2) for P in base.T[m]])
        zs = np.concatenate([P.z for m in range(0, 2 * order - 1, 2) for P in base.T[m]])
        U = PauliSum.from_terms(xs, zs, np.ones(xs.size))
        self.x, self.z = U.x, U.z
        self.phase = _hermitian_string(self.x, self.z)
        T = self.x.size
        rX = _row_commutator(self.x, self.z, 1j * self.phase, self.Xb)   # i[O_t, Xbar]
        rZ = _row_commutator(self.x, self.z, 1j * self.phase, self.Zb)
        # common column index over every string that appears
        allx = np.concatenate([rX[1], rZ[1], self.Xb.x, self.Zb.x])
        allz = np.concatenate([rX[2], rZ[2], self.Xb.z, self.Zb.z])
        keys = PauliSum.from_terms(allx, allz, np.ones(allx.size))
        K = keys.x.size
        def cols(xq, zq):
            o = np.lexsort((keys.z, keys.x))
            kx, kz = keys.x[o], keys.z[o]
            # binary search on (x, z) via a combined structured view
            kv = np.rec.fromarrays([kx, kz]); qv = np.rec.fromarrays([xq, zq])
            return o[np.searchsorted(kv, qv)]
        sigma = (1 - 2 * _parity(keys.x & keys.z)).astype(float)
        MX = sp.csr_matrix((rX[3], (rX[0], cols(rX[1], rX[2]))), shape=(T, K))
        MZ = sp.csr_matrix((rZ[3], (rZ[0], cols(rZ[1], rZ[2]))), shape=(T, K))
        vX = np.zeros(K, complex); vX[cols(self.Xb.x, self.Xb.z)] = self.Xb.c
        vZ = np.zeros(K, complex); vZ[cols(self.Zb.x, self.Zb.z)] = self.Zb.c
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
    def nterms(self):
        return int(self.x.size)

    def alphas(self, g, b, dg, db):
        M = g * g * self.GXX + g * b * (self.GXZ + self.GXZ.T) + b * b * self.GZZ
        r = -(dg * (g * self.rXX + b * self.rZX) + db * (g * self.rXZ + b * self.rZZ))
        if not (g or b):
            return np.zeros_like(r)
        # Cholesky is ~40x faster than an SVD-based least-squares solve and agrees with
        # it to 1e-14 when M is well conditioned. M becomes singular late in the anneal,
        # once the transverse field is off: then r vanishes too and the CD term is zero.
        # A tiny ridge keeps Cholesky usable there, instead of a minute-long lstsq.
        import warnings
        import scipy.linalg as sl
        if not np.any(r):
            return np.zeros_like(r)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", sl.LinAlgWarning)
                return sl.solve(M, r, assume_a="pos", check_finite=False)
        except (np.linalg.LinAlgError, sl.LinAlgWarning):
            lam = 1e-10 * np.abs(np.diag(M)).max()
            M = M + lam * np.eye(len(M))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", sl.LinAlgWarning)
                    return sl.solve(M, r, assume_a="pos", check_finite=False)
            except np.linalg.LinAlgError:
                a, *_ = np.linalg.lstsq(M, r, rcond=1e-10)
                return a

    def gauge_components(self):
        return [(1, t, PauliSum(self.x[t:t + 1], self.z[t:t + 1], self.phase[t:t + 1]))
                for t in range(self.nterms)]

    def gauge_weights(self, g, b, dg, db, sdot, s=None):
        return HBAR * sdot * self.alphas(g, b, dg, db)


def schedule_with_derivatives(sched):
    """Return a function s -> (g, b, dg/ds, db/ds) from the tabulated schedule."""
    s_arr, G, B = sched
    dG = np.gradient(G, s_arr)
    dB = np.gradient(B, s_arr)

    def f(s):
        return (np.interp(s, s_arr, G), np.interp(s, s_arr, B),
                np.interp(s, s_arr, dG), np.interp(s, s_arr, dB))
    return f


# ---------------------------------------------------------------------------
# Dense/sparse statevector simulation for small systems (validation, studies)
# ---------------------------------------------------------------------------

def pauli_to_sparse(P: PauliSum, n):
    """Sparse matrix of a Pauli sum in the computational (Z) basis."""
    import scipy.sparse as sp
    N = 1 << n
    idx = np.arange(N, dtype=np.uint64)
    rows, cols, vals = [], [], []
    if P.nterms == 0:
        return sp.csr_matrix((N, N), dtype=np.complex128)
    ux = np.unique(P.x)
    for x in ux:
        sel = P.x == x
        diag = np.zeros(N, dtype=np.complex128)
        for z, c in zip(P.z[sel], P.c[sel]):
            diag += c * (1 - 2 * _parity(idx & z).astype(np.float64))
        nz = diag != 0
        # (X^x v)[i] = v[i ^ x]  ->  M[i ^ x, i] = diag[i]
        rows.append((idx[nz] ^ x).astype(np.int64))
        cols.append(idx[nz].astype(np.int64))
        vals.append(diag[nz])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))


class SmallSystem:
    """Exact annealing (optionally with CD terms) for n <~ 16 spins."""

    def __init__(self, n, edges, order=0, h=None, cd=None):
        """order > 0 builds a global variational NestedCD; or pass any ``cd`` object
        with ``gauge_components()`` and ``gauge_weights(g, b, dg, db, sdot, s)``."""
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
        _n1 = lambda M: float(abs(M).sum(axis=0).max())
        self.nX, self.nZ = _n1(self.MX), _n1(self.MZ)
        self.nA = [_n1(M) for M in self.MA]

    def hamiltonian(self, s, sfun, sdot, cd_scale=1.0):
        g, b, dg, db = sfun(s)
        H = g * self.MX + b * self.MZ
        if self.cd is not None and cd_scale != 0.0:
            w = self.cd.gauge_weights(g, b, dg, db, sdot, s=s) * cd_scale
            for wk, M in zip(w, self.MA):
                H = H + wk * M
        return H

    def ground_state(self, s, sfun):
        import scipy.sparse.linalg as sla
        g, b, _, _ = sfun(s)
        H = g * self.MX + b * self.MZ
        if self.n <= 10:
            vals, vecs = np.linalg.eigh(H.toarray())
        else:
            vals, vecs = sla.eigsh(H, k=1, which="SA")
        return vecs[:, 0].astype(np.complex128)

    def evolve(self, ta, sched, dt=0.005, cd_scale=1.0, observe=None,
               every=10, floquet_f=None):
        """Midpoint exponential integrator from the instantaneous ground state.

        With ``floquet_f`` (GHz) the first-order global CD term is not added directly.
        Instead the two schedule terms oscillate in quadrature,
            g -> g + a cos(2 pi f t),  b -> b + a' sin(2 pi f t),
        whose leading high-frequency effective term is i (a a' / 2f) [Xbar, Zbar].
        Matching it to (ds/dt) i hbar beta_1 [Xbar, Zbar] gives a a' = f (ds/dt) beta_1 / pi.
        This needs only the controls an annealer already has. ``self.cd`` must be a
        NestedCD; only its first-order coefficient is used.
        """
        sfun = schedule_with_derivatives(sched)
        psi = self.ground_state(0.0, sfun)
        if floquet_f is not None:
            dt = min(dt, 1.0 / (40.0 * floquet_f))
        nsteps = int(round(ta / dt))
        dt = ta / nsteps
        sdot = 1.0 / ta
        obs = []
        for k in range(nsteps):
            s = (k + 0.5) * dt / ta
            g, b, dg, db = sfun(s)
            if floquet_f is not None:
                t = (k + 0.5) * dt
                beta1 = self.cd.betas(g, b, dg, db, s=s)[0]
                prod = floquet_f * sdot * beta1 / np.pi
                amp = np.sqrt(abs(prod))
                g = g + amp * np.cos(2 * np.pi * floquet_f * t)
                b = b + np.sign(prod) * amp * np.sin(2 * np.pi * floquet_f * t)
            terms = [(g, self.MX, self.nX), (b, self.MZ, self.nZ)]
            if self.cd is not None and cd_scale != 0.0 and floquet_f is None:
                w = self.cd.gauge_weights(g, b, dg, db, sdot, s=s) * cd_scale
                terms += list(zip(w, self.MA, self.nA))
            psi = self._taylor_step(terms, psi, dt)
            if observe is not None and (k + 1) % every == 0:
                obs.append(((k + 1) * dt / ta, observe(psi)))
        return psi, obs

    @staticmethod
    def _taylor_step(terms, psi, dt, tol=1e-12, max_terms=60):
        """psi <- exp(-2 pi i dt H) psi, with H = sum w_k M_k, by Taylor series.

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
    def correlations(self, psi):
        p = np.abs(psi) ** 2
        n = self.n
        idx = np.arange(1 << n)
        spins = 1 - 2 * ((idx[None, :] >> np.arange(n)[:, None]) & 1)
        zi = spins * p[None, :]
        C = zi @ spins.T
        return C

    def problem_energy(self, psi):
        return float(np.sum(np.abs(psi) ** 2 * self.zdiag))

    def ground_energy(self):
        return float(self.zdiag.min())

    def ground_probability(self, psi, tol=1e-9):
        e0 = self.zdiag.min()
        return float(np.sum(np.abs(psi[self.zdiag < e0 + tol]) ** 2))

    def entanglement(self, psi, cut):
        """Von Neumann entropy (bits) between qubits < cut and the rest."""
        n = self.n
        M = psi.reshape(1 << (n - cut), 1 << cut)
        s = np.linalg.svd(M, compute_uv=False)
        p = s ** 2
        p = p[p > 1e-14]
        return float(-np.sum(p * np.log2(p)))
