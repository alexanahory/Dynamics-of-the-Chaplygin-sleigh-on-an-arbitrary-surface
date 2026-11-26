"""Figure for Appendix A.2: the Chaplygin sleigh on the sphere (Suslov problem).

(a) Flow of the closed equations (sphere-reduced) in the (calV, omega)-plane,
    styled like the cylinder figure: grey streamlines, coloured motions starting
    at dots, black markers for the equilibria of each energy level.
(b) Contact path on the sphere of one motion of (a), converging to the great
    circle <y, sigma_inf> = 0 of Proposition (umbilic-asym).
Classical RK4 throughout. Usage: sphere_fig.py OUTBASE
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1]
ELEV_DEG = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
TVIS = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5

# body of Figure 2 with beta > 0, on the unit sphere
rs, m = 1.0, 1.0
a, I1, I2, I3 = 0.5, 0.05, 0.10, 0.08
J1, J2, J3 = I1, I2 + m * a**2, I3 + m * a**2
beta = J2 - J1
Bs = m * rs**2 + J2                 # I_22, inertia about the centre of the sphere
B = Bs / rs**2                      # effective mass
COLOR = "#2a78d6"
INK, MUTED = "#222222", "#9a9a96"


# ------------------------------------------------------------ reduced system
def f_red(y):
    cV, om = y
    return np.array([m * a * rs * om**2 / Bs, -m * a * rs * cV * om / J3])


def rk4(f, y0, T, dt=1e-2, every=1):
    n = int(round(T / dt)); y = np.array(y0, float); out = [y.copy()]
    for k in range(n):
        k1 = f(y); k2 = f(y + dt / 2 * k1); k3 = f(y + dt / 2 * k2); k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (k + 1) % every == 0:
            out.append(y.copy())
    return np.array(out)


def start(E, th):
    """Point of the energy ellipse E at phase angle theta of (theta)."""
    return np.array([np.sqrt(2 * E / Bs) * np.cos(th), np.sqrt(2 * E / J3) * np.sin(th)])


# ------------------------------------------------------------ full system on the sphere
def f_full(y):
    """y = (x, gamma, V, omega) in R^3 x R^3 x R x R; (recon) and (reduced)."""
    x, g, V, om = y[:3], y[3:6], y[6], y[7]
    n = x / rs; kappa = -1.0 / rs; sig = np.cross(n, g)
    return np.concatenate([V * g, om * sig + V * kappa * n,
                           [m * a * om**2 / B, -m * a * V * om / J3]])


def hat(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def f_eps(y):
    """Independent check: R in SO(3) with dR/dt = R hat(xi), xi = (0, calV, omega),
    and the e2, e3 components of the Euler--Poincare--Suslov equations."""
    R = y[:9].reshape(3, 3); cV, om = y[9], y[10]
    xi = np.array([0.0, cV, om])
    return np.concatenate([(R @ hat(xi)).ravel(), f_red(np.array([cV, om]))])


# ------------------------------------------------------------ motions of panel (a)
LEVELS = [0.125, 0.5, 1.0]
ICS = [(0.125, 2.2), (0.125, -1.0), (0.5, 2.7), (0.5, -2.3), (1.0, 1.0), (1.0, -2.75)]
BMOT = (0.5, 2.7)                   # the motion drawn on the sphere in (b)

checks = {"beta": beta, "J3": J3, "Bs": Bs}
for (E, th) in ICS:
    Y = rk4(f_red, start(E, th), 40.0)
    En = 0.5 * (Bs * Y[:, 0]**2 + J3 * Y[:, 1]**2)
    checks["E=%.3f th0=%.2f" % (E, th)] = {
        "energy_drift": float(np.max(np.abs(En - E))),
        "calV_end/calV0": float(Y[-1, 0] / np.sqrt(2 * E / Bs)),
        "omega_end": float(Y[-1, 1])}

# rate of Corollary (convergence): z = tan(theta/2) satisfies dz/dt = -G z
E, th0 = BMOT
G = m * a * np.sqrt(2 * E) / (np.sqrt(B) * J3)
Y = rk4(f_red, start(E, th0), 10.0)
th = np.arctan2(np.sqrt(J3) * Y[:, 1], np.sqrt(Bs) * Y[:, 0])
t = np.arange(len(Y)) * 1e-2
zr = np.tan(th / 2) * np.exp(G * t) / np.tan(th0 / 2)
checks["rate_G"] = {"G": float(G), "max|z e^{Gt}/z0 - 1|": float(np.max(np.abs(zr - 1)))}

# ------------------------------------------------------------ contact path for (b)
x0 = np.array([0.0, 0.0, rs]); g0 = np.array([1.0, 0.0, 0.0])
cV0, om0 = start(E, th0)
TB = 12.0
YF = rk4(f_full, np.concatenate([x0, g0, [rs * cV0, om0]]), TB)
X, Gm, V = YF[:, :3], YF[:, 3:6], YF[:, 6]
Sig = np.cross(X / rs, Gm)
sig_inf = Sig[-1] / np.linalg.norm(Sig[-1])
tF = np.arange(len(YF)) * 1e-2
YE = rk4(f_eps, np.concatenate([np.eye(3).ravel(), [cV0, om0]]), TB)
XE = rs * YE[:, :9].reshape(-1, 3, 3)[:, :, 2]
GE = YE[:, :9].reshape(-1, 3, 3)[:, :, 0]
checks["contact_path"] = {
    "max| |x|-rs |": float(np.max(np.abs(np.linalg.norm(X, axis=1) - rs))),
    "max|<gamma,x>|": float(np.max(np.abs(np.sum(Gm * X, axis=1)))),
    "max| |gamma|-1 |": float(np.max(np.abs(np.linalg.norm(Gm, axis=1) - 1))),
    "max|x - x_EPS|": float(np.max(np.linalg.norm(X - XE, axis=1))),
    "max|gamma - gamma_EPS|": float(np.max(np.linalg.norm(Gm - GE, axis=1))),
    "|<x(t),sig_inf>| at t=4,8,12": [float(abs(X[int(k / 1e-2)] @ sig_inf)) for k in (4, 8, 12)],
    "t_cusp (V=0)": float(tF[np.argmax(V > 0)]),
}

# ------------------------------------------------------------ figure
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444"})
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.25), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1.15, 1]})

# (a) reduced flow
ax = axs[0]
VL, WL = 1.35, 2.7
vg = np.linspace(-VL, VL, 81); wg = np.linspace(-WL, WL, 81)
VV, WW = np.meshgrid(vg, wg)
U = m * a * rs * WW**2 / Bs; W = -m * a * rs * VV * WW / J3
ax.streamplot(vg, wg, U, W, density=1.0, color=MUTED, linewidth=0.45, arrowsize=0.6)
ax.axhline(0, color=INK, lw=0.8, zorder=3)
for (E, th) in ICS:
    Yc = rk4(f_red, start(E, th), 40.0, every=5)
    ax.plot(Yc[:, 0], Yc[:, 1], color=COLOR, lw=1.3, solid_capstyle="round", zorder=4)
    ax.plot(*start(E, th), "o", ms=4.2 if (E, th) == BMOT else 2.8, color=COLOR, zorder=6)
for E in LEVELS:
    v0 = np.sqrt(2 * E / Bs)
    ax.plot(v0, 0, "o", ms=7, mew=1.2, mec=INK, mfc=INK, zorder=7, clip_on=False)
    ax.plot(-v0, 0, "o", ms=7, mew=1.2, mec=INK, mfc="white", zorder=7, clip_on=False)
ax.annotate("(b)", start(*BMOT), xytext=(-14, 6), textcoords="offset points",
            fontsize=8, color=INK, ha="center")
ax.set_xlim(-VL, VL); ax.set_ylim(-WL, WL)
ax.set_xlabel(r"$\mathcal{V}$"); ax.set_ylabel(r"$\omega$")
ax.set_title(r"(a) reduced flow", loc="left", fontsize=9)

# (b) contact path on the sphere, orthographic view
ax = axs[1]
# view: sig_inf points "up" in the picture, so the limit great circle is a
# horizontal ellipse; the azimuth is chosen to keep the transient in front
u1 = np.cross(sig_inf, [0.3, 0.1, 0.9]); u1 /= np.linalg.norm(u1); u2 = np.cross(sig_inf, u1)
ELEV = np.radians(ELEV_DEG)
best = None
for b in np.linspace(0, 2 * np.pi, 360, endpoint=False):
    dd = np.sin(ELEV) * sig_inf + np.cos(ELEV) * (np.cos(b) * u1 + np.sin(b) * u2)
    sc = np.min(X[tF <= TVIS] @ dd)
    if best is None or sc > best[0]:
        best = (sc, dd)
d = best[1]
ev = sig_inf - (sig_inf @ d) * d; ev /= np.linalg.norm(ev)
eh = np.cross(ev, d)


def proj(P):
    return P @ eh, P @ ev, P @ d


def draw_curve(P, front_kw, back_kw):
    h, v, z = proj(P)
    for mask, kw in ((z >= 0, front_kw), (z < 0, back_kw)):
        hh = np.where(mask, h, np.nan); vv = np.where(mask, v, np.nan)
        ax.plot(hh, vv, **kw)


ang = np.linspace(0, 2 * np.pi, 721)
ax.plot(rs * np.cos(ang), rs * np.sin(ang), color=INK, lw=0.7)
GRID = dict(color="#d6d6d2", lw=0.45)                              # graticule about sig_inf, front only
for lat in np.radians([-60, -30, 30, 60]):
    P = rs * (np.sin(lat) * sig_inf + np.cos(lat) * (np.outer(np.cos(ang), u1) + np.outer(np.sin(ang), u2)))
    draw_curve(P, GRID, dict(alpha=0))
for lon in np.radians(np.arange(0, 180, 30)):
    w = np.cos(lon) * u1 + np.sin(lon) * u2
    P = rs * (np.outer(np.cos(ang), w) + np.outer(np.sin(ang), sig_inf))
    draw_curve(P, GRID, dict(alpha=0))
# limit great circle {<y, sig_inf> = 0}
P = rs * (np.outer(np.cos(ang), u1) + np.outer(np.sin(ang), u2))
# contact path, then the limit great circle on top of it
draw_curve(X, dict(color=COLOR, lw=1.3, solid_capstyle="round"), dict(color=COLOR, lw=0.9, alpha=0.35))
draw_curve(P, dict(color=INK, lw=0.8, ls=(0, (4, 2.5)), zorder=5), dict(color=INK, lw=0.6, ls=(0, (1, 2)), alpha=0.5))
h0, v0_, _ = proj(X[:1]); ax.plot(h0, v0_, "o", ms=4.2, color=COLOR, zorder=6)
ic = np.argmax(V > 0); hc, vc, zc = proj(X[ic:ic + 1])
ax.annotate(r"$V=0$", (hc[0], vc[0]), xytext=(-2, 7), textcoords="offset points", ha="center",
            fontsize=8, color=INK)
ax.set_aspect("equal"); ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.axis("off")
ax.set_title(r"(b) contact path, $0\leq t\leq %d$" % TB, loc="left", fontsize=9)

handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec=INK, ms=6, label=r"sink on its energy level"),
           Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=6, label=r"source on its energy level"),
           Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2.5)), label=r"limit great circle")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)
checks["cusp_visible"] = bool(zc[0] > 0)
checks["view"] = {"elev": ELEV_DEG, "min depth of transient": float(best[0]), "<d,sig_inf>": float(d @ sig_inf)}
print(json.dumps(checks, indent=1))
