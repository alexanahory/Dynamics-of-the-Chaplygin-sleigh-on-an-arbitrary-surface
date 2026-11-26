"""Figure 2: Chaplygin sleigh on a circular cylinder (Proposition prop:cylinder).

Same script as the October version, with the blade angle written psi (the angle
of Section 4.3, measured from the rulings) and J3 in place of I_eff.
Reduced flow on the torus (psi, theta) at fixed energy E, for a body with
beta>0 and a body with beta<0, the contact paths on the unrolled cylinder,
and the algebraic asymptotics for beta<0.  Classical RK4 throughout.
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1]

R, m, E = 1.0, 1.0, 0.5           # radius, mass, energy  -> v0 = sqrt(2E/m) = 1
BODIES = {
    "pos": dict(a=0.5, I1=0.05, I2=0.10, I3=0.08, color="#2a78d6"),
    "neg": dict(a=0.2, I1=0.30, I2=0.05, I3=0.28, color="#eb6834"),
}
for b in BODIES.values():
    b["beta"] = m * b["a"]**2 + b["I2"] - b["I1"]
    b["J3"] = b["I3"] + m * b["a"]**2
v0 = np.sqrt(2 * E / m)


def Bfun(psi, b):
    s, c = np.sin(psi), np.cos(psi)
    return m + ((m*b["a"]**2 + b["I2"]) * s**4 + b["I1"] * s**2 * c**2) / R**2


def Theta(psi, b):
    return b["beta"] * np.sin(psi)**3 * np.cos(psi) / R**2


def rhs(y, b):
    """y = (psi, theta, z, vartheta); E fixed through theta."""
    psi, th = y[0], y[1]
    B = Bfun(psi, b)
    V = np.sqrt(2 * E / B) * np.cos(th)
    om = np.sqrt(2 * E / b["J3"]) * np.sin(th)
    f = (Theta(psi, b) * V - m * b["a"] * om) / np.sqrt(B * b["J3"])
    return np.array([om, f, V * np.cos(psi), V * np.sin(psi) / R])


def rk4(y0, b, T, dt=1e-2, every=1):
    n = int(round(T / dt))
    y = np.array(y0, float)
    out = [y.copy()]
    for k in range(n):
        k1 = rhs(y, b); k2 = rhs(y + dt/2*k1, b)
        k3 = rhs(y + dt/2*k2, b); k4 = rhs(y + dt*k3, b)
        y = y + dt/6*(k1 + 2*k2 + 2*k3 + k4)
        if (k + 1) % every == 0:
            out.append(y.copy())
    return np.array(out), dt * every


def wrap_segments(psi, th):
    """Map to [0,pi) x [-pi,pi) and split at wrap-around jumps."""
    P = np.mod(psi, np.pi); Q = np.mod(th + np.pi, 2*np.pi) - np.pi
    br = np.where((np.abs(np.diff(P)) > np.pi/2) | (np.abs(np.diff(Q)) > np.pi))[0]
    return np.split(P, br + 1), np.split(Q, br + 1)


# ---------- linearisation check of the equilibrium types (cf. proof) ----------
def jac(p, b, h=1e-6):
    J = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(4); e[j] = h
        J[:, j] = (rhs(p + e, b)[:2] - rhs(p - e, b)[:2]) / (2*h)
    return J

report = {}
for key, b in BODIES.items():
    report[key] = {"beta": b["beta"], "J3": b["J3"]}
    for name, p in [("fwd cross", (np.pi/2, 0)), ("bwd cross", (np.pi/2, np.pi)),
                    ("fwd ruling", (0, 0)), ("bwd ruling", (0, np.pi))]:
        ev = np.linalg.eigvals(jac(np.array([*p, 0, 0]), b))
        report[key][name] = [complex(round(x.real, 4), round(x.imag, 4)).__repr__() for x in ev]

# types from the table in the proof of the cylinder proposition
TYPES = {
    "pos": {"fwd cross": "sink", "bwd cross": "source", "fwd ruling": "nh-saddle", "bwd ruling": "nh-saddle"},
    "neg": {"fwd cross": "saddle", "bwd cross": "saddle", "fwd ruling": "nh-sink", "bwd ruling": "nh-source"},
}
MARK = {  # marker, filled?
    "sink": ("o", True), "source": ("o", False), "saddle": ("x", True),
    "nh-sink": ("s", True), "nh-source": ("s", False), "nh-saddle": ("+", True),
}
LOC = {"fwd cross": [(np.pi/2, 0)], "bwd cross": [(np.pi/2, np.pi), (np.pi/2, -np.pi)],
       "fwd ruling": [(0, 0), (np.pi, 0)],
       "bwd ruling": [(0, np.pi), (0, -np.pi), (np.pi, np.pi), (np.pi, -np.pi)]}

# ---------------------------- figure ----------------------------
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444"})
fig, axs = plt.subplots(2, 2, figsize=(6.6, 6.0), constrained_layout=True)
INK, MUTED = "#222222", "#9a9a96"

pg = np.linspace(0, np.pi, 61); tg = np.linspace(-np.pi, np.pi, 81)
PP, TT = np.meshgrid(pg, tg)

ics = {"pos": [(0.25, 2.6), (0.9, -2.2), (2.3, 2.9), (2.8, -0.6), (0.4, 0.6), (1.9, 1.4), (1.2, -1.0)],
       "neg": [(1.3, 2.7), (1.75, -2.6), (1.0, 0.9), (2.2, -0.9), (1.45, 0.2), (1.7, -0.25), (0.6, -2.0)]}
Tport = {"pos": 40.0, "neg": 120.0}

for ax, key, lab in [(axs[0, 0], "pos", r"(a)"), (axs[0, 1], "neg", r"(b)")]:
    b = BODIES[key]
    U = np.zeros_like(PP); W = np.zeros_like(PP)
    for i in range(PP.shape[0]):
        for j in range(PP.shape[1]):
            d = rhs(np.array([PP[i, j], TT[i, j], 0, 0]), b)
            U[i, j], W[i, j] = d[0], d[1]
    ax.streamplot(pg, tg, U, W, density=1.1, color=MUTED, linewidth=0.45, arrowsize=0.6)
    for (p0, q0) in ics[key]:
        Y, _ = rk4([p0, q0, 0, 0], b, Tport[key], dt=1e-2, every=5)
        Ps, Qs = wrap_segments(Y[:, 0], Y[:, 1])
        for P, Q in zip(Ps, Qs):
            ax.plot(P, Q, color=b["color"], lw=1.3, solid_capstyle="round")
        ax.plot(p0, q0, "o", ms=2.8, color=b["color"])
    for name, pts in LOC.items():
        mk, filled = MARK[TYPES[key][name]]
        for (p, q) in pts:
            if mk in "x+":
                ax.plot(p, q, mk, ms=9, mew=1.8, color=INK, clip_on=False, zorder=5)
            else:
                ax.plot(p, q, mk, ms=8, mew=1.3, mec=INK, mfc=INK if filled else "white",
                        clip_on=False, zorder=5)
    ax.set_xlim(0, np.pi); ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks([0, np.pi/2, np.pi]); ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_yticks([-np.pi, 0, np.pi]); ax.set_yticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
    ax.set_xlabel(r"blade angle $\psi$ (from the rulings)")
    ax.set_ylabel(r"$\theta$")
    ax.set_title(lab + r"  $\beta=%.2f$" % b["beta"], loc="left", fontsize=9)

# (c) contact paths on the unrolled cylinder
ax = axs[1, 0]
paths = {"pos": (0.4, 0.3, 30.0), "neg": (1.2, 0.3, 30.0)}
for key, (p0, q0, T) in paths.items():
    b = BODIES[key]
    Y, _ = rk4([p0, q0, 0, 0], b, T, dt=1e-2, every=5)
    ax.plot(R * Y[:, 3], Y[:, 2], color=b["color"], lw=1.6, label=(r"$\beta=%.2f$" % b["beta"]))
    ax.plot(R * Y[0, 3], Y[0, 2], "o", ms=3, color=b["color"])
ax.set_xlabel(r"$R\vartheta$ (unrolled azimuth)"); ax.set_ylabel(r"$z$ (along the axis)")
ax.set_title(r"(c) contact paths, $0\leq t\leq 30$", loc="left", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_aspect("equal", adjustable="datalim")

# (d) algebraic asymptotics for beta<0 (part (ii) of the proposition)
ax = axs[1, 1]
b = BODIES["neg"]
T = 2.0e4
Y, dts = rk4([1.2, 0.3, 0, 0], b, T, dt=2e-2, every=50)
t = np.arange(len(Y)) * dts
psiinf = np.pi * np.round(Y[-1, 0] / np.pi)
dpsi = np.abs(Y[:, 0] - psiinf); azi = np.abs(Y[:, 3])
msk = t > 1
C1 = np.sqrt(m * b["a"] * R**2 / (2 * abs(b["beta"]) * v0))
C2 = np.sqrt(2 * m * b["a"] * v0 / abs(b["beta"]))
ax.loglog(t[msk], dpsi[msk], color=b["color"], lw=1.6, label=r"$|\psi-\psi_\infty|$")
ax.loglog(t[msk], azi[msk], color=b["color"], lw=1.6, ls=(0, (1, 1.2)), label=r"$|\vartheta|$")
tt = np.logspace(1.3, np.log10(T), 50)
ax.loglog(tt, C1 / np.sqrt(tt), "--", color=INK, lw=0.9)
ax.loglog(tt, C2 * np.sqrt(tt), "--", color=INK, lw=0.9)
ax.text(tt[-1], C1/np.sqrt(tt[-1]) * 2.2, r"$\left(\frac{maR^2}{2|\beta|v_0t}\right)^{1/2}$",
        ha="right", va="bottom", fontsize=8, color=INK)
ax.text(tt[20], C2*np.sqrt(tt[20]) * 1.6, r"$\left(\frac{2mav_0t}{|\beta|}\right)^{1/2}$",
        ha="right", va="bottom", fontsize=8, color=INK)
ax.set_xlabel(r"$t$"); ax.set_ylabel("rad")
ax.set_title(r"(d) $\beta<0$: predicted rates (dashed)", loc="left", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="lower left")

# marker legend
handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec=INK, ms=6, label="sink"),
           Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=6, label="source"),
           Line2D([], [], ls="", marker="x", color=INK, mew=1.6, ms=7, label="saddle"),
           Line2D([], [], ls="", marker="s", mfc=INK, mec=INK, ms=6, label="non-hyperbolic sink"),
           Line2D([], [], ls="", marker="s", mfc="white", mec=INK, ms=6, label="non-hyperbolic source"),
           Line2D([], [], ls="", marker="+", color=INK, mew=1.6, ms=8, label="non-hyperbolic saddle")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)

report["asymptotics"] = {
    "psi_inf": float(psiinf), "T": T,
    "ratio_dpsi_end": float(dpsi[-1] / (C1 / np.sqrt(t[-1]))),
    "ratio_azi_end": float(azi[-1] / (C2 * np.sqrt(t[-1]))),
}
print(json.dumps(report, indent=1))
