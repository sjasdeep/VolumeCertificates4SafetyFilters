import json, os
import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "report", "figs")
RES = os.path.join(HERE, "results")
os.makedirs(FIGS, exist_ok=True); os.makedirs(RES, exist_ok=True)

P_MAX, Q_MAX, T = 2.0, 2.0, 3.0
rng = np.random.default_rng(0)

# ----------------------------------------------------------------------------- values
def ell(p, q):
    return np.maximum(p, np.abs(q) - 1.0)

def V(p, q):
    a = np.abs(q)
    return np.maximum(a - 1.0, 0.5 * (p + a - 1.0))

def Vt(p, q, sig):
    s = np.sqrt(q * q + sig * sig)
    return np.maximum(s - 1.0, 0.5 * (p + s - 1.0))

def backup(p, q, sig, tie=0.0):
    # pi_t = sign(dVt/dq). dVt/dq has the sign of q; at q == 0 the gradient vanishes.
    u = np.sign(q)
    return np.where(q == 0.0, tie, u)

def crash_closed_form(p, q):
    # Rollout of pi_t from (p,q) with q != 0 is a straight line with |q| growing at unit rate,
    # so J(x) = min_t max(p - t, |q| + t - 1) = V(x) (T is long enough). Crash iff J <= 0.
    return V(p, q) <= 0.0

def rollout_backup(p, q, sig, dt=1e-3, tie=0.0):
    # Numerical Euler rollout of pi_t; returns J = min_t l(x(t)). Used to validate the closed form.
    p = p.copy(); q = q.copy(); J = ell(p, q)
    for _ in range(int(T / dt)):
        u = backup(p, q, sig, tie)
        p = p - dt; q = q + dt * u
        J = np.minimum(J, ell(p, q))
    return J

# --------------------------------------------- exact areas via 1D integration over q
QG = np.linspace(-Q_MAX, Q_MAX, 2_000_001)
DQ = QG[1] - QG[0]

def p_learned_lo(q, sig, d):
    # inf{p : Vt(p,q) >= d}; -inf if the whole column is in S_d.
    s = np.sqrt(q * q + sig * sig)
    return np.where(s - 1.0 >= d, -np.inf, 1.0 + 2.0 * d - s)

def p_true_hi(q):
    # sup{p : V(p,q) <= 0} = 1 - |q| for |q| <= 1 (else no unsafe states).
    return np.where(np.abs(q) <= 1.0, 1.0 - np.abs(q), -np.inf)

def areas(sig, d):
    lo = np.clip(p_learned_lo(QG, sig, d), 0.0, P_MAX)
    hi = np.clip(p_true_hi(QG), 0.0, P_MAX)
    vol = np.sum(P_MAX - lo) * DQ                       # |S_d cap D|
    bad = np.sum(np.clip(hi - lo, 0.0, None)) * DQ      # |{Vt >= d, V <= 0} cap D|
    return vol, bad

def eps_vol(sig, d):
    vol, bad = areas(sig, d)
    return bad / vol

def rho(sig, d, hd=1e-6):
    # Failure rate on Gamma_d under the coarea (thin-shell) measure: rho = bad'(d) / vol'(d).
    v1, b1 = areas(sig, d - hd); v2, b2 = areas(sig, d + hd)
    return (b1 - b2) / (v1 - v2)

def g_closed(a):
    # bad area / sigma^2 for d = a*sigma/2, 0 < a < 1:  g(a) = asinh(t_a) - a t_a, t_a = (1-a^2)/(2a).
    t = (1 - a * a) / (2 * a)
    return np.arcsinh(t) - a * t

# --------------------------------------------------------------- sampling helpers
def sample_S(sig, d, n):
    # Uniform samples from S_d cap D by rejection from Unif(D).
    out_p, out_q = [], []
    got = 0
    while got < n:
        p = rng.uniform(0, P_MAX, 4 * n); q = rng.uniform(-Q_MAX, Q_MAX, 4 * n)
        m = Vt(p, q, sig) >= d
        out_p.append(p[m]); out_q.append(q[m]); got += m.sum()
    return np.concatenate(out_p)[:n], np.concatenate(out_q)[:n]

def sample_shell(sig, d, h, n):
    # Uniform samples from the shell {d <= Vt < d + h} cap D (sampled near the wall front for efficiency).
    out_p, out_q = [], []
    got = 0
    while got < n:
        p = rng.uniform(0, P_MAX, 4 * n); q = rng.uniform(-Q_MAX, Q_MAX, 4 * n)
        v = Vt(p, q, sig); m = (v >= d) & (v < d + h)
        out_p.append(p[m]); out_q.append(q[m]); got += m.sum()
    return np.concatenate(out_p)[:n], np.concatenate(out_q)[:n]

def eps_upper(k, n, beta):
    # Scenario / binomial bound: smallest eps with sum_{i<=k} C(n,i) eps^i (1-eps)^(n-i) <= beta.
    return float(beta_dist.ppf(1 - beta, k + 1, n - k))

# ------------------------------------------------------------- filtered closed loop
def nominal(name, p, q, c, dt):
    if name == "center":     # steer toward the middle of the wall (goal directly behind it)
        return -np.clip(q / dt, -1.0, 1.0)
    if name == "straight":   # keep heading
        return np.zeros_like(q)
    if name == "random":     # random constant lateral velocity per episode, |c| <= 0.4
        return c
    raise ValueError(name)

def run_filter(name, sig, d, n, dt=1e-3, tie=0.0):
    # Predictive sampled-data filter: switch permanently to the backup at the first step whose nominal
    # action would lead to Vt <= d (so switch states stay inside S_d, in a thin band above d).
    p = rng.uniform(1.5, 2.0, n); q = rng.uniform(-0.5, 0.5, n)
    c = rng.uniform(-0.4, 0.4, n)   # gentle random drift; keeps switches on the front of the wall
    switched = np.zeros(n, bool); qa = np.full(n, np.nan); pa = np.full(n, np.nan)
    J = ell(p, q)
    for _ in range(int(T / dt)):
        un = nominal(name, p, q, c, dt)
        new = (~switched) & (Vt(p - dt, q + dt * un, sig) <= d)
        qa[new] = q[new]; pa[new] = p[new]; switched |= new
        u = np.where(switched, backup(p, q, sig, tie), un)
        p = p - dt; q = q + dt * u
        J = np.minimum(J, ell(p, q))
    return dict(fail=float(np.mean(J <= 0)), p_switch=float(switched.mean()), qa=qa, pa=pa)

def front_branch_weight(sig, d, qs):
    # Coarea weight of Gamma_d per unit q. On the front branch p = 1 + 2d - s(q) the weight is
    # |dp/dVt| = 2; the two side branches (|q| ~ 1 + d, 0 <= p <= d) have length <= d and are
    # handled separately (see density_ratio_bound).
    lo = p_learned_lo(qs, sig, d)
    return np.where((lo >= 0) & (lo <= P_MAX), 2.0, 0.0)

def density_ratio_bound(qa, sig, d, bin_width=0.05):
    # Histogram estimate of M = sup dnu/dmu on Gamma_d, with mu the coarea measure (q-parametrized).
    # Bin masses of mu are integrated on a fine sub-grid, so partially covered edge bins are handled exactly.
    # Switch states outside the front branch (side branches) are excluded from the sup and reported.
    qa = qa[np.isfinite(qa)]
    edges = np.arange(-Q_MAX, Q_MAX + 1e-12, bin_width)
    fine = np.linspace(-Q_MAX, Q_MAX, 400_001)
    w = front_branch_weight(sig, d, fine)
    mu = np.histogram(fine, bins=edges, weights=w)[0]; mu = mu / mu.sum()
    nu = np.histogram(qa, bins=edges)[0] / max(len(qa), 1)
    on = mu > 0
    ratio = np.where(on, nu / np.where(on, mu, 1.0), 0.0)
    return float(np.max(ratio)), float(nu[~on].sum())

# ====================================================================== experiments
results = {}

# (1) closed form vs numerical rollouts (validation)
sig = 0.2; d = sig / 4
p, q = sample_S(sig, d, 200_000)
Jn = rollout_backup(p, q, sig)
agree = np.mean((Jn <= 0) == crash_closed_form(p, q))
results["rollout_validation"] = dict(sigma=sig, n=200_000, agreement=float(agree),
                                     mc_eps=float(np.mean(Jn <= 0)), exact_eps=float(eps_vol(sig, d)))
print("validation:", results["rollout_validation"])

# (2) sweep over sigma at d = sigma/4
rows = []
BETA = 1e-6
for sig in [0.2, 0.1, 0.05, 0.02]:
    d = sig / 4
    ev = eps_vol(sig, d); rh = rho(sig, d)
    vol, bad = areas(sig, d)
    # Lin-Bansal-style volume certificate with N samples
    N = 2_000_000
    p, q = sample_S(sig, d, N); k = int(np.sum(crash_closed_form(p, q)))
    eps_cert = eps_upper(k, N, BETA)
    # shell certificate, h small relative to the sliver depth sigma/2 - d
    h = 0.02 * (sig / 2 - d); Ns = 200_000
    ps, qs_ = sample_shell(sig, d, h, Ns); ks = int(np.sum(crash_closed_form(ps, qs_)))
    eps_shell = eps_upper(ks, Ns, BETA)
    fil = {}
    for name in ["center", "straight", "random"]:
        r = run_filter(name, sig, d, 20_000)
        M, off = density_ratio_bound(r["qa"], sig, d) if name != "center" else (float("inf"), 0.0)
        fil[name] = dict(fail=r["fail"], p_switch=r["p_switch"], M_hat=M, switch_mass_off_front=off,
                         transfer_bound=(min(1.0, r["p_switch"] * M * eps_shell) if np.isfinite(M) else 1.0))
    tie = run_filter("center", sig, d, 5_000, tie=1.0)["fail"]
    row = dict(sigma=sig, delta=d, bad_area=bad, bad_area_closed=sig**2 * g_closed(0.5), vol=vol,
               eps_vol=ev, rho=rh, k=k, N=N, eps_cert=eps_cert, ks=ks, Ns=Ns, h=h, eps_shell=eps_shell,
               filter=fil, center_fail_tiebreak=tie)
    rows.append(row)
    print(f"sigma={sig}: eps_vol={ev:.2e} (cert {eps_cert:.2e}, k={k}) rho={rh:.3e} (shell cert {eps_shell:.2e}, ks={ks}) "
          + " ".join(f"{n}: fail={v['fail']:.4f} M={v['M_hat']:.2f} off={v['switch_mass_off_front']:.3f} bound={v['transfer_bound']:.4f}" for n, v in fil.items())
          + f" center(tie=+1)={tie:.3f}")
results["sweep"] = rows

# (3) threshold selection: eps_vol(d) and rho(d) as d decreases, sigma = 0.05
sig = 0.05
ds = np.linspace(0.002, 0.0249, 120) * 1.0
ev_curve = np.array([eps_vol(sig, x) for x in ds])
rho_curve = np.array([rho(sig, x) for x in ds])
eps_star = 1e-4
feas = ds[ev_curve <= eps_star]
d_star = float(feas.min())
results["threshold"] = dict(sigma=sig, eps_star=eps_star, d_star=d_star,
                            eps_at_dstar=float(eps_vol(sig, d_star)), rho_at_dstar=float(rho(sig, d_star)))
print("threshold:", results["threshold"])

with open(os.path.join(RES, "toy_results.json"), "w") as f:
    json.dump(results, f, indent=1, default=float)

# ===================================================================== table (LaTeX)
def sci(x):
    if x == 0: return "$0$"
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    return f"${m:.1f}\\!\\times\\!10^{{{e}}}$"

lines = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"$\sigma$ & $\epsilon_{\mathrm{vol}}$ (exact / cert.) & $\rho(\delta)$ & \multicolumn{3}{c}{filter failure: center / straight / random} \\",
         r"\midrule"]
for r in rows:
    f = r["filter"]
    lines.append(f"{r['sigma']:g} & {sci(r['eps_vol'])} / {sci(r['eps_cert'])} & {sci(r['rho'])} & "
                 f"{f['center']['fail']:.2f} & {f['straight']['fail']:.3f} & {f['random']['fail']:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(FIGS, "toy_table.tex"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ===================================================================== figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "legend.frameon": False})
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984"

# --- geometry figure (sigma = 0.2 for visibility)
sig = 0.2; d = sig / 4
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax = axes[0]
qq = np.linspace(-0.6, 0.6, 801); pp = np.linspace(0.6, 1.4, 801)
Qm, Pm = np.meshgrid(qq, pp)
bad = (Vt(Pm, Qm, sig) >= d) & (V(Pm, Qm) <= 0)
ax.contourf(Qm, Pm, bad.astype(float), levels=[0.5, 1.5], colors=[ORANGE], alpha=0.45)
ax.contour(Qm, Pm, V(Pm, Qm), levels=[0], colors=[INK], linewidths=1.2)
ax.contour(Qm, Pm, Vt(Pm, Qm, sig), levels=[d], colors=[BLUE], linewidths=1.2, linestyles="--")
ax.plot([], [], color=INK, lw=1.2, label=r"$V=0$ (true boundary)")
ax.plot([], [], color=BLUE, lw=1.2, ls="--", label=r"$\tilde V=\delta$ (switching surface)")
ax.fill_between([], [], color=ORANGE, alpha=0.45, label=r"$S_\delta\cap B$")
ax.set_xlabel(r"lateral offset $q$"); ax.set_ylabel(r"distance to wall $p$")
ax.set_title(r"(a) learned set near the kink, $\sigma=0.2$", fontsize=9)
ax.legend(loc="upper right", fontsize=7)
ax.set_xlim(-0.6, 0.6); ax.set_ylim(0.6, 1.4)

ax = axes[1]
# trajectories under the filter: center-seeking vs straight
dt = 1e-3
def traj(name, p0, q0, c=0.0):
    p, q = np.array([p0]), np.array([q0]); P, Q = [p0], [q0]; sw = None
    for k in range(int(2.2 / dt)):
        un = nominal(name, p, q, np.array([c]), dt)
        if sw is None and Vt(p - dt, q + dt * un, sig)[0] <= d: sw = (q[0], p[0])
        u = backup(p, q, sig) if sw is not None else un
        p = p - dt; q = q + dt * u; P.append(p[0]); Q.append(q[0])
    return np.array(Q), np.array(P), sw
pp2 = np.linspace(-0.3, 2.0, 600); qq2 = np.linspace(-1.6, 1.6, 600)
Q2, P2 = np.meshgrid(qq2, pp2)
ax.contourf(Q2, P2, (ell(P2, Q2) <= 0).astype(float), levels=[0.5, 1.5], colors=[MUTED], alpha=0.35)
ax.contour(Q2, P2, Vt(P2, Q2, sig), levels=[d], colors=[BLUE], linewidths=1.0, linestyles="--")
for q0 in [-0.45, -0.2, 0.3, 0.5]:
    Qt, Pt, sw = traj("center", 1.9, q0)
    ax.plot(Qt, Pt, color=ORANGE, lw=1.0)
    ax.plot(*sw, "o", color=ORANGE, ms=4, mec="white", mew=0.6)
for q0 in [-0.45, 0.35]:
    Qt, Pt, sw = traj("straight", 1.9, q0)
    ax.plot(Qt, Pt, color=AQUA, lw=1.0)
    ax.plot(*sw, "o", color=AQUA, ms=4, mec="white", mew=0.6)
ax.plot([], [], color=ORANGE, lw=1.0, label="center-seeking nominal")
ax.plot([], [], color=AQUA, lw=1.0, label="straight nominal")
ax.text(0, -0.17, "wall", ha="center", va="center", fontsize=7, color=INK)
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-0.3, 2.0)
ax.set_xlabel(r"lateral offset $q$"); ax.set_ylabel(r"$p$")
ax.set_title("(b) filtered closed loop (dots: switch)", fontsize=9)
ax.legend(loc="center left", fontsize=7, bbox_to_anchor=(0.0, 0.62))
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_toy_geometry.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(RES, "fig_toy_geometry.png"), dpi=160, bbox_inches="tight")

# --- threshold figure
th = results["threshold"]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ax.semilogy(ds / 0.05, ev_curve, color=BLUE, lw=1.6, label=r"$\epsilon_{\mathrm{vol}}(\delta)$ (average over $S_\delta$)")
ax.semilogy(ds / 0.05, rho_curve, color=ORANGE, lw=1.6, label=r"$\rho(\delta)$ (rate on $\Gamma_\delta$)")
ax.axhline(eps_star, color=MUTED, lw=0.8, ls=":")
ax.axvline(th["d_star"] / 0.05, color=MUTED, lw=0.8, ls=":")
ax.text(th["d_star"] / 0.05 + 0.01, 3e-6, r"$\delta^\star$", fontsize=8, color=INK)
ax.text(0.42, eps_star * 1.4, r"$\epsilon^\star$", fontsize=8, color=INK)
ax.set_xlabel(r"threshold $\delta/\sigma$"); ax.set_ylabel("failure probability")
ax.set_title(r"toy example, $\sigma=0.05$", fontsize=9)
ax.legend(loc="lower left", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_toy_threshold.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(RES, "fig_toy_threshold.png"), dpi=160, bbox_inches="tight")
print("done")
