import argparse, json, os
import numpy as np
from scipy.stats import beta as beta_dist

p = argparse.ArgumentParser()
p.add_argument("--exp", default=None, help="DeepReach experiment dir (only needed for the slice figure)")
p.add_argument("--ckpt", default=None)
p.add_argument("--gt", default=None)
p.add_argument("--device", default=None)
p.add_argument("--results", default="ese6180/results")
p.add_argument("--out", default=None, help="output folder (default: --results)")
p.add_argument("--min_n", type=int, default=300, help="min samples behind a plotted rate")
args = p.parse_args()
out = args.out or args.results
os.makedirs(out, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, INK, MUTED, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#1b1b1b", "#8a8984", "#d6d5d0"
CTRL = {"lane": (ORANGE, "lane keeping"), "goal": (BLUE, "goal reaching"), "random": (GREEN, "random turning")}
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def save(fig, name):
    for ext, dpi in (("pdf", 300), ("png", 200)):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


def clopper_pearson(k, n, conf=0.95):
    a = 1.0 - conf
    lo = beta_dist.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def surface_coords(x):
    # bearing: position angle around the obstacle (0 = directly left of it, the start side).
    # psi: heading relative to pointing straight at the obstacle center (psi = 0: turning left or right ties).
    phi = np.arctan2(x[:, 1], x[:, 0])
    return wrap(phi - np.pi), wrap(x[:, 2] - (phi + np.pi))


vs = json.load(open(os.path.join(args.results, "verify_summary.json")))
d_star, eps_t, h, beta_ = vs["delta_star"], vs["eps_target"], vs["band"], vs.get("beta", 1e-6)
z = np.load(os.path.join(args.results, "verify_calibration.npz"))
v_cal, J_cal = z["v"], z["J"]
fail = J_cal <= 0

# ------------------------------------------------------------------ 1. threshold: two lines
fv = v_cal[fail & (v_cal >= 0)]
x_max = 1.15 * float(fv.max()) if len(fv) else 3 * d_star
d = np.linspace(0.0, x_max, 300)
s_all, s_fail = np.sort(v_cal), np.sort(v_cal[fail])
N = len(s_all) - np.searchsorted(s_all, d, side="left")
k = len(s_fail) - np.searchsorted(s_fail, d, side="left")
Nb = np.searchsorted(s_all, d + h, side="right") - np.searchsorted(s_all, d, side="right")
kb = np.searchsorted(s_fail, d + h, side="right") - np.searchsorted(s_fail, d, side="right")
eps = np.where((N >= args.min_n) & (k > 0), k / np.maximum(N, 1), np.nan)
rho = np.where((Nb >= args.min_n) & (kb > 0), kb / np.maximum(Nb, 1), np.nan)

inS = v_cal >= d_star
inB = (v_cal > d_star) & (v_cal <= d_star + h)
N0, k0, Nb0, kb0 = int(inS.sum()), int((inS & fail).sum()), int(inB.sum()), int((inB & fail).sum())
rho0, eps0 = kb0 / max(Nb0, 1), k0 / max(N0, 1)

fig, ax = plt.subplots(figsize=(3.4, 2.4))
S = 1e3  # plot delta in units of 1e-3 so the tick labels stay short
ax.plot(S * d, eps, color=BLUE, lw=1.8, label="uniform on the safe set (certified)")
ax.plot(S * d, rho, color=ORANGE, lw=1.8, label="switching band (used by the filter)")
ax.axhline(eps_t, color=MUTED, lw=0.8, ls=":")
ax.axvline(S * d_star, color=MUTED, lw=0.8, ls=":")
ax.plot([S * d_star], [rho0], "o", color=ORANGE, ms=4)
ax.annotate(f"{rho0 / eps_t:.0f}$\\times$ target", xy=(S * d_star, rho0), xytext=(8, 2), textcoords="offset points",
            fontsize=8, color=INK)
ax.set_yscale("log")
ax.set_xlim(0, S * x_max)
ax.text(S * x_max, eps_t * 1.25, "target $\\epsilon^\\star$", fontsize=8, color=MUTED, ha="right", va="bottom")
ax.text(S * d_star, ax.get_ylim()[0] * 1.6, " chosen $\\delta^\\star$", fontsize=8, color=MUTED)
ax.set_xlabel(r"threshold $\delta$ ($\times 10^{-3}$)")
ax.set_ylabel("backup failure rate")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
save(fig, "fig_dubins_threshold")

# numbers for the report
stats = dict(delta_star=d_star, eps_target=eps_t, beta=beta_, band=h)
stats["calibration_at_delta_star"] = dict(
    N=N0, k=k0, eps_emp=eps0,
    eps_cert=float(beta_dist.ppf(1 - beta_, k0 + 1, N0 - k0)) if k0 < N0 else 1.0,
    band_N=Nb0, band_k=kb0, rho=rho0, rho_ci=list(clopper_pearson(kb0, Nb0)), rho_over_eps_target=rho0 / eps_t)
stats["fresh_batch"] = dict(vol_eps_emp=vs["vol_cert"]["eps_emp"], vol_eps_cert=vs["vol_cert"]["eps_cert"],
                            band_eps_emp=vs["band_cert"]["eps_emp"], band_eps_cert=vs["band_cert"]["eps_cert"],
                            band_over_vol=vs["band_cert"]["eps_emp"] / max(vs["vol_cert"]["eps_emp"], 1e-12),
                            band_over_eps_target=vs["band_cert"]["eps_emp"] / eps_t)
bd = np.load(os.path.join(args.results, "verify_band_samples.npz"))
failB = bd["J"] <= 0
if np.isfinite(bd["V_true"]).all():
    u_ = bd["V_true"] <= 0
    stats["band_crosstab"] = dict(n=int(len(failB)), backup_failed=int(failB.sum()), grid_unsafe=int(u_.sum()),
                                  failed_and_grid_unsafe=int((failB & u_).sum()),
                                  failed_but_grid_safe=int((failB & ~u_).sum()),
                                  grid_unsafe_but_survived=int((u_ & ~failB).sum()))
print(json.dumps(stats, indent=1))
with open(os.path.join(out, "threshold_stats.json"), "w") as fh:
    json.dump(stats, fh, indent=1)

# ------------------------------------------------------------------ 2-3. filter figures
fpath = os.path.join(args.results, "filter_summary.json")
if os.path.exists(fpath):
    names = [r["controller"] for r in json.load(open(fpath))["results"]]
    sw = np.load(os.path.join(args.results, "filter_switch_states.npz"))
    bB, pB = surface_coords(bd["x"])
    rng = np.random.default_rng(0)

    # 2. heading profile, cropped to where things happen
    lim = 1.5
    edges = np.linspace(-lim, lim, 41)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    nB = np.histogram(pB, bins=edges)[0]
    kB = np.histogram(pB[failB], bins=edges)[0]
    rate = np.where(nB >= 30, 100 * kB / np.maximum(nB, 1), np.nan)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=True)
    a1.step(ctr, rate, where="mid", color=INK, lw=1.4)
    a1.set_ylabel("backup fails (%)")
    a1.set_ylim(0, None)
    for nm in names:
        xs = sw[f"{nm}_x"]
        if len(xs):
            dens = np.histogram(surface_coords(xs)[1], bins=edges)[0] / (len(xs) * (edges[1] - edges[0]))
            a2.step(ctr, dens, where="mid", lw=1.4, color=CTRL.get(nm, (INK, nm))[0], label=CTRL.get(nm, (INK, nm))[1])
    a2.set_ylabel("switch states\n(density)")
    a2.set_xlabel(r"heading relative to the obstacle, $\psi$ (rad)")
    a2.set_xlim(-lim, lim)
    a2.legend(fontsize=7, loc="upper right")
    for a in (a1, a2):
        a.axvline(0, color=MUTED, lw=0.6, ls=":")
    fig.tight_layout()
    save(fig, "fig_dubins_switch_psi")

    # 3. one scatter: where the backup fails vs where each filter switches
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.scatter(pB[failB], bB[failB], s=2, color=INK, lw=0, rasterized=True)
    order = [m for m in ["random", "goal", "lane"] if m in names] + [m for m in names if m not in CTRL]
    for nm in order:  # most spread-out first so the narrow lane-keeping cluster stays visible
        xs = sw[f"{nm}_x"]
        if len(xs):
            xs = xs[rng.permutation(len(xs))[:1500]]
            b, s = surface_coords(xs)
            ax.scatter(s, b, s=3, color=CTRL.get(nm, (INK, nm))[0], alpha=0.5, lw=0, rasterized=True)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 2.5)
    ax.set_xlabel(r"heading relative to the obstacle, $\psi$ (rad)")
    ax.set_ylabel("position around the obstacle (rad)")
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=INK, label="backup fails from here")]
    handles += [Line2D([], [], ls="", marker="o", ms=4, color=CTRL.get(nm, (INK, nm))[0],
                       label=f"{CTRL.get(nm, (INK, nm))[1]} switches here") for nm in names]
    ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, "fig_dubins_switch_states")
else:
    print("no filter_summary.json yet; skipping filter figures")


# ------------------------------------------------------------------ 4. one slice (needs the model)
def slice_figure(value_fn, true_fn, goalR):
    n = 241
    X, Y = np.meshgrid(np.linspace(-0.9, 0.6, n), np.linspace(-0.6, 0.6, n))
    S = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.add_patch(plt.Circle((0, 0), goalR, color=LIGHT, lw=0))
    if true_fn is not None:
        ax.contour(X, Y, true_fn(S).reshape(n, n), levels=[0.0], colors=[INK], linewidths=2.2)
    ax.contour(X, Y, value_fn(S).reshape(n, n), levels=[d_star], colors=[ORANGE], linewidths=1.2, linestyles="--")
    ax.annotate("", xy=(-0.62, 0.45), xytext=(-0.82, 0.45), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax.text(-0.83, 0.5, "car heading", fontsize=7)
    ax.text(0, 0, "obstacle", fontsize=7, ha="center", va="center")
    ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    handles = [Line2D([], [], color=INK, lw=2.2, label="true safe-set boundary"),
               Line2D([], [], color=ORANGE, lw=1.2, ls="--", label=r"learned switching surface $\tilde V=\delta^\star$")]
    ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    save(fig, "fig_dubins_slices")


if args.exp:
    import torch
    from common import GroundTruth, Learned, load_experiment, pick_device
    dev = pick_device(args.device)
    opt, dyn, model = load_experiment(args.exp, args.ckpt, dev)
    L = Learned(dyn, model, opt.tMax, dev)
    gt = GroundTruth(args.gt) if args.gt else None
    slice_figure(lambda S: L.value(torch.tensor(S, dtype=torch.float32, device=dev)).cpu().numpy(), gt, dyn.goalR)
