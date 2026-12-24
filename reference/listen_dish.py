"""reference/listen_dish.py — water in a ROUND DISH, judge for webapp/native/dish.c.

PUT-IN     : potential flow in a vertical cylinder (radius R, flat floor at depth
             d): no flow through wall or floor; gravity g + a(t) and surface
             tension; Craig-Sulem expansion of the surface equations to third
             order (the c005 equations with D = k tanh kd instead of k);
             the water line at the wall does not move (pinned, zero height);
             optional static meniscus: slope of the resting surface at the wall.
             Weak-friction decay rates: bulk or film, floor, side wall
             (Stokes layers), one rate per free oscillation.
EMERGED    : natural frequencies, waves sent out by the meniscus, onset, shapes.
             No shape, wave number or frequency is written anywhere.
CLAIM-TIER : measured (within the model); compared with experiments in c008.
FLOORS     : water line pinned at every amplitude; friction does not couple the
             oscillations; no extra loss where water, wall and air meet;
             |slope| << 1. With a pinned edge the error against the exact
             problem falls only 4-5 times when the wave is halved (8 when sliding).

Method: h and the surface potential are sums of cylinder waves R_mn(r) e^{im th}
with no flow through the wall. A pinned edge bends more sharply than any finite
sum can: the rest (everything finer than kmax) follows quasi-statically and is
the closed function T_m(r) = [static response to a unit edge slope] - [its
resolved part]; it carries the slope that keeps the edge height at zero.
"""
import numpy as np
from scipy.special import ive, jnp_zeros, jv, jvp

G = 9.81


class Dish:
    def __init__(self, R, d, kapmax, sigma=0.0728, rho=998.0, nu=1.004e-6, film=False,
                 slope=0.0, nr=None, nt=None, pinned=True):
        self.R, self.d, self.s = R, d, sigma/rho
        kc2 = G/self.s
        kc = np.sqrt(kc2)
        nr = nr or int(1.3*kapmax) + 12
        x, w = np.polynomial.legendre.leggauss(nr)
        self.r = R*np.sqrt((x + 1)/2)
        self.w = w/2                                   # sum w f = int f 2 r dr / R^2
        self.M = []
        m = 0
        r, xc = self.r, kc*R
        while True:
            z = jnp_zeros(m, int(kapmax/np.pi) + 3)
            z = z[z <= kapmax]
            if len(z) == 0:
                break
            k = z/R
            nrm = 1/(np.abs(jv(m, z))*np.sqrt(1 - (m/z)**2))
            F = jv(m, np.outer(r, k))*nrm
            dF = jvp(m, np.outer(r, k))*k*nrm
            e = jv(m, z)*nrm
            # static response to unit slope at the wall, minus its resolved part
            full = lambda q: ive(m, kc*q)*np.exp(kc*(q - R))
            dIR = kc*0.5*((ive(m - 1, xc) if m else ive(1, xc)) + ive(m + 1, xc))
            dfull = kc*0.5*((ive(m - 1, kc*r) if m else ive(1, kc*r)) + ive(m + 1, kc*r))*np.exp(kc*(r - R))
            t = (2/R)*e/(kc2 + k*k)
            mean = (2/R)/kc2 if m == 0 else 0.0
            T, dT = full(r)/dIR - F@t - mean, dfull/dIR - dF@t
            C = ive(m, xc)/dIR - e@t - mean
            if m == 0:
                self.hs = slope*(full(r)/dIR - mean)      # static meniscus, zero volume
            H, dH = (F - np.outer(T, e)/C, dF - np.outer(dT, e)/C) if pinned else (F, dF)
            K = np.diag(G + self.s*k*k) + (self.s*(2/R)/C*np.outer(e, e) if pinned else 0)
            D = k*np.tanh(k*d)
            sq = np.sqrt(D)
            w2, V = np.linalg.eigh(sq[:, None]*K*sq[None, :])
            om = np.sqrt(w2)
            gam = (V*V).T@np.array([decay(k, d, o, nu, film) for o in om]).T
            P = V/sq[:, None]                              # potential of each mode, unit rate
            gam = np.diag(gam) + np.sqrt(nu*om/2)*np.einsum("aj,ab,bj->j", P, wall_form(m, k, z, R, d), P)
            self.M.append(dict(k=k, z=z, F=F, dF=dF, H=H, dH=dH, K=K, D=D, sq=sq, V=V, om=om,
                               gam=gam))
            m += 1
        self.nm = m
        self.nt = nt or 4*m
        self.th = 2*np.pi*np.arange(self.nt)/self.nt

    # coefficients are lists over m >= 0 of complex arrays; f = Re-sum over +-m
    def syn(self, c, tab, fac=lambda m, r: 1.0):
        a = np.zeros((len(self.r), self.nt//2 + 1), complex)
        for m, M in enumerate(self.M):
            a[:, m] = fac(m, self.r)*(M[tab]@c[m])
        return np.fft.irfft(a*self.nt, self.nt, axis=1)

    def ana(self, f, tab, fac=lambda m, r: 1.0):
        a = np.fft.rfft(f, axis=1)/self.nt
        return [M[tab].T@(self.w*fac(m, self.r)*a[:, m]) for m, M in enumerate(self.M)]

    def D(self, f):
        return self.syn([M["D"]*q for M, q in zip(self.M, self.ana(f, "F"))], "F")

    def forces(self, c, p, a):
        """everything except the linear, undriven part: (dc/dt, dp/dt)"""
        im = lambda m, r: 1j*m/r
        mi = lambda m, r: -1j*m/r
        h = self.syn(c, "H")
        W = self.syn([M["D"]*q for M, q in zip(self.M, p)], "F")
        lap = self.syn([-M["k"]**2*q for M, q in zip(self.M, p)], "F")
        pr, pt = self.syn(p, "dF"), self.syn(p, "F", im)
        hr, ht = self.syn(c, "dH"), self.syn(c, "H", im)
        q = self.D(h*W)
        X = self.ana(h*q + .5*h*h*lap - h*W, "F")
        Y = self.ana(h*h*W, "F")
        Z1, Z2 = self.ana(h*pr, "dF"), self.ana(h*pt, "F", mi)
        dc = [M["D"]*x - .5*M["k"]**2*y + z1 + z2 for M, x, y, z1, z2 in zip(self.M, X, Y, Z1, Z2)]
        g2 = hr*hr + ht*ht
        g = .5*W*W - .5*(pr*pr + pt*pt) - W*(h*lap + q) - a*(h + self.hs[:, None])
        A = self.ana(g, "H")
        B1, B2 = self.ana(hr*g2, "dH"), self.ana(ht*g2, "H", mi)
        return dc, [x + .5*self.s*(y + z) for x, y, z in zip(A, B1, B2)]

    def energy(self, c, p):
        """the Hamiltonian whose equations these are (per unit rho*pi*R^2)"""
        h, W = self.syn(c, "H"), self.syn([M["D"]*q for M, q in zip(self.M, p)], "F")
        P = self.syn(p, "F")
        lap = self.syn([-M["k"]**2*q for M, q in zip(self.M, p)], "F")
        pr, pt = self.syn(p, "dF"), self.syn(p, "F", lambda m, r: 1j*m/r)
        hr, ht = self.syn(c, "dH"), self.syn(c, "H", lambda m, r: 1j*m/r)
        g2 = hr*hr + ht*ht
        q = self.D(h*W)
        dens = .5*(P*W + h*(pr*pr + pt*pt) - h*W*W + h*h*lap*W + h*W*q) - self.s*g2*g2/8
        lin = sum((1 if m == 0 else 2)*.5*np.real(np.conj(x)@M["K"]@x) for m, (M, x) in enumerate(zip(self.M, c)))
        return float(self.w@dens.mean(axis=1) + lin)

    def prop(self, c, p, t):
        oc, op = [], []
        for M, x, y in zip(self.M, c, p):
            V, S, om = M["V"], M["sq"], M["om"]
            u, v = V.T@(x/S), V.T@(S*y)
            e = np.exp(-M["gam"]*t)
            C, Q = np.cos(om*t), np.sin(om*t)
            oc.append(S*(V@(e*(C*u + Q/om*v))))
            op.append(V@(e*(C*v - om*Q*u))/S)
        return oc, op

    def run(self, c, p, a_of_t, T, dt):
        add = lambda x, y, f: [i + f*j for i, j in zip(x, y)]
        for n in range(int(round(T/dt))):
            t = n*dt
            k1 = self.forces(c, p, a_of_t(t))
            k2 = self.forces(*self.prop(add(c, k1[0], dt/2), add(p, k1[1], dt/2), dt/2), a_of_t(t + dt/2))
            e = self.prop(c, p, dt/2)
            k3 = self.forces(add(e[0], k2[0], dt/2), add(e[1], k2[1], dt/2), a_of_t(t + dt/2))
            k4 = self.forces(*self.prop(add(e[0], k3[0], dt), add(e[1], k3[1], dt), dt/2), a_of_t(t + dt))
            x = self.prop(add(c, k1[0], dt/6), add(p, k1[1], dt/6), dt)
            y = self.prop([i + j for i, j in zip(k2[0], k3[0])], [i + j for i, j in zip(k2[1], k3[1])], dt/2)
            c = add(add(x[0], y[0], dt/3), k4[0], dt/6)
            p = add(add(x[1], y[1], dt/3), k4[1], dt/6)
        return c, p


def decay(k, d, om, nu, film):
    """amplitude decay rates [1/s] of cylinder waves (wavenumbers k) moving at
    om, from the surface and the floor. Over the disc the waves are orthogonal:
    their losses add."""
    s = np.sqrt(nu*om/2)
    E = np.exp(-2*k*d)
    sh = (1 - E*E)/2                                   # sinh 2kd * e^{-2kd}
    top = .5*k*s/np.tanh(k*d) + .25*nu*k*k if film else 2*nu*k*k
    return top + k*s*E/sh


def wall_form(m, k, z, R, d):
    """Stokes layer on the side wall: rate/sqrt(nu om/2) = p.Q.p for a motion with
    potential sum p_a R_a(r) cosh k_a(z+d)/cosh k_a d and sum D p^2 = 1. Along the
    wall the waves are NOT orthogonal; with a pinned edge they largely cancel."""
    e = np.sign(jv(m, z))/np.sqrt(1 - (m/z)**2)
    t, a, b = np.tanh(k*d), k[:, None], k[None, :]
    same = np.eye(len(k), dtype=bool)
    P = (t[:, None] + t[None, :])/(a + b)
    N = np.where(same, d*(1 - t[:, None]**2), (t[:, None] - t[None, :])/np.where(same, 1, a - b))
    return np.outer(e, e)*((m/R)**2*(P + N)/2 + a*b*(P - N)/2)/R


def exact_rates(D, c, p, nth=3):
    """dh/dt and pressure-side rate from the FULL nonlinear potential problem for
    the same surface: phi = sum b_mn R_mn e^{im th} cosh k(z+d)/cosh kd fitted to
    the given values ON the deformed surface (least squares), no expansion."""
    h, P = D.syn(c, "H"), D.syn(p, "F")
    hr, ht = D.syn(c, "dH"), D.syn(c, "H", lambda m, r: 1j*m/r)
    n0, n1 = h.shape
    w = np.sqrt(np.repeat(D.w, n1))
    cols, zz, rr, tt = [np.ones(n0*n1)], [np.zeros(n0*n1)], [np.zeros(n0*n1)], [np.zeros(n0*n1)]
    H = h.ravel()
    for m, M in enumerate(D.M):
        for n, k in enumerate(M["k"]):
            ch = (np.exp(k*H) + np.exp(-k*(H + 2*D.d)))/(1 + np.exp(-2*k*D.d))
            sh = (np.exp(k*H) - np.exp(-k*(H + 2*D.d)))/(1 + np.exp(-2*k*D.d))
            F, dF = np.repeat(M["F"][:, n], n1), np.repeat(M["dF"][:, n], n1)
            r = np.repeat(D.r, n1)
            th = np.tile(D.th, n0)
            for q, dq in ((np.cos(m*th), -m*np.sin(m*th)), (np.sin(m*th), m*np.cos(m*th))):
                if abs(q).max() == 0:
                    continue
                cols.append(F*q*ch); zz.append(k*F*q*sh); rr.append(dF*q*ch); tt.append(F*dq/r*ch)
    A = np.array(cols).T
    b = np.linalg.lstsq(A*w[:, None], P.ravel()*w, rcond=None)[0]
    z, r, t = (np.array(q).T@b for q in (zz, rr, tt))
    return (z - r*hr.ravel() - t*ht.ravel()).reshape(h.shape)
