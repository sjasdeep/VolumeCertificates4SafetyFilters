import argparse, json, os, time
import numpy as np
import torch
from common import GroundTruth, Learned, eps_upper, load_experiment, pick_device, sample_level_band

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True)
p.add_argument("--ckpt", default=None)
p.add_argument("--gt", default=None)
p.add_argument("--device", default=None)
p.add_argument("--results", default="ese6180/results", help="folder with verify_summary.json; outputs go here too")
p.add_argument("--delta", type=float, default=None, help="override delta* from verify_summary.json")
p.add_argument("--controllers", nargs="+", default=["lane", "goal", "random"])
p.add_argument("--n", type=int, default=20_000, help="episodes per controller")
p.add_argument("--dt", type=float, default=0.0025)
p.add_argument("--t_nom", type=float, default=4.0, help="max duration of the nominal phase")
p.add_argument("--beta", type=float, default=1e-6)
p.add_argument("--bins", type=int, default=12)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = pick_device(args.device)
opt, dyn, model = load_experiment(args.exp, args.ckpt, dev)
L = Learned(dyn, model, opt.tMax, dev)
gt = GroundTruth(args.gt) if args.gt else None
with open(os.path.join(args.results, "verify_summary.json")) as f:
    vs = json.load(f)
delta = vs["delta_star"] if args.delta is None else args.delta
band = vs["band"]
W = dyn.omega_max
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def nominal(name, x, c):
    # Nominal policies (all saturated at omega_max). The obstacle is the disk at the origin.
    px, py, th = x[:, 0], x[:, 1], x[:, 2]
    if name == "lane":      # lane keeping on y = 0, heading +x: drives straight at the obstacle center
        th_des = -torch.atan(3.0 * py)
    elif name == "goal":    # go to a goal directly behind the obstacle
        th_des = torch.atan2(0.0 - py, 0.9 - px)
    elif name == "random":  # constant random turn rate per episode
        return c
    else:
        raise ValueError(name)
    return torch.clamp(4.0 * wrap(th_des - th), -W, W)


def initial_states(n):
    # x0 ~ Unif([-0.95,-0.75] x [-0.3,0.3] x [-0.4,0.4]), conditioned on V~(x0) > delta.
    out = []
    while sum(len(o) for o in out) < n:
        x = torch.rand(4 * n, 3, device=dev)
        x = x * torch.tensor([0.2, 0.6, 0.8], device=dev) + torch.tensor([-0.95, -0.3, -0.4], device=dev)
        out.append(x[L.value(x) > delta])
    return torch.cat(out)[:n]


def run(name):
    n = args.n
    x = initial_states(n)
    c = (torch.rand(n, device=dev) * 0.8 - 0.4) * W
    J = dyn.boundary_fn(x)
    switched = torch.zeros(n, dtype=torch.bool, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    t_sw = torch.zeros(n, device=dev)
    x_sw = torch.full((n, 3), float("nan"), device=dev)
    fail_nom = torch.zeros(n, dtype=torch.bool, device=dev)
    steps = int(round((args.t_nom + opt.tMax) / args.dt))
    for k in range(steps):
        t = k * args.dt
        live = ~done
        if not live.any():
            break
        # predictive monitor (only for episodes still in the nominal phase)
        mon = live & ~switched
        if mon.any():
            idx = mon.nonzero().squeeze(-1)
            u_try = nominal(name, x[mon], c[mon]).unsqueeze(-1)
            x_try = dyn.equivalent_wrapped_state(x[mon] + args.dt * dyn.dsdt(x[mon], u_try, None))
            new = idx[L.value(x_try) <= delta]
            switched[new] = True; t_sw[new] = t; x_sw[new] = x[new]
            # episodes whose nominal phase timed out (never switched) or left the domain end safely
            out_of_box = (x[:, 0].abs() > 1) | (x[:, 1].abs() > 1)
            done |= (~switched) & ((t >= args.t_nom) | out_of_box)
        live = ~done
        u = torch.zeros(n, 1, device=dev)
        nm = live & ~switched
        bk = live & switched
        if nm.any():
            u[nm, 0] = nominal(name, x[nm], c[nm])
        if bk.any():
            tau = torch.clamp(opt.tMax - (t - t_sw[bk]), min=opt.tMin)
            u[bk] = L.control(x[bk], tau)
        xn = dyn.equivalent_wrapped_state(x + args.dt * dyn.dsdt(x, u, None))
        x = torch.where(live.unsqueeze(-1), xn, x)
        l = dyn.boundary_fn(x)
        fail_nom |= live & ~switched & (l <= 0)
        J = torch.where(live, torch.minimum(J, l), J)
        done |= switched & (t + args.dt - t_sw >= opt.tMax - 1e-9)
    fail = (J <= 0).cpu().numpy()
    sw = switched.cpu().numpy()
    xs = x_sw.cpu().numpy()
    res = dict(controller=name, n=n, p_switch=float(sw.mean()), fail=float(fail.mean()), k_fail=int(fail.sum()),
               fail_cert=eps_upper(int(fail.sum()), n, args.beta),
               fail_during_nominal=float(fail_nom.float().mean()),
               fail_given_switch=float(fail[sw].mean()) if sw.any() else 0.0)
    if gt is not None and sw.any():
        res["switch_truly_unsafe"] = float(np.mean(gt(xs[sw]) <= 0))
    if sw.any():
        va = L.value(torch.tensor(xs[sw], device=dev)).cpu().numpy() - delta
        res["switch_value_minus_delta_min_max"] = [float(va.min()), float(va.max())]
        if va.max() > band or va.min() <= 0:
            print(f"WARNING [{name}]: switch states have V~ - delta in [{va.min():.4f}, {va.max():.4f}], "
                  f"outside the certified band (0, {band}]. Rerun verify.py with a larger --band or use a smaller --dt.")
    return res, xs[sw], fail[sw]


def surface_coords(x):
    # Symmetry coordinates: bearing phi of the car seen from the obstacle, and heading psi relative to
    # pointing straight at the obstacle center (psi = 0 is the dispersal surface: left/right tie).
    phi = np.arctan2(x[:, 1], x[:, 0])
    psi = wrap(x[:, 2] - (phi + np.pi))
    return phi, psi


# band reference distribution mu (uniform on the switching band), no rollouts needed
xb, _, _ = sample_level_band(L, 200_000, delta, delta + band, dev)
phib, psib = surface_coords(xb.cpu().numpy())
rng2 = [[-np.pi, np.pi], [-np.pi, np.pi]]
Hmu, ex, ey = np.histogram2d(phib, psib, bins=args.bins, range=rng2)
Hmu = Hmu / Hmu.sum()

t0 = time.time()
results, switch_states = [], {}
for name in args.controllers:
    res, xs, fs = run(name)
    if len(xs):
        phi, psi = surface_coords(xs)
        Hnu, _, _ = np.histogram2d(phi, psi, bins=[ex, ey]); Hnu = Hnu / Hnu.sum()
        ok = Hmu > 20 / 200_000
        M = float(np.max(np.where(ok, Hnu / np.where(ok, Hmu, 1), 0.0)))
        res["M_hat"] = M
        res["M_hat_mass_outside_reliable_bins"] = float(Hnu[~ok].sum())
        res["transfer_bound"] = min(1.0, res["p_switch"] * M * vs["band_cert"]["eps_cert"])
    switch_states[name] = (xs, fs)
    results.append(res)
    print(json.dumps(res), f"[{time.time() - t0:.0f}s]")

out = dict(delta=delta, band=band, eps_vol_cert=vs["vol_cert"]["eps_cert"], eps_band_cert=vs["band_cert"]["eps_cert"],
           results=results)
with open(os.path.join(args.results, "filter_summary.json"), "w") as f:
    json.dump(out, f, indent=1)
np.savez_compressed(os.path.join(args.results, "filter_switch_states.npz"),
                    **{f"{k}_x": v[0] for k, v in switch_states.items()}, **{f"{k}_fail": v[1] for k, v in switch_states.items()})


# ------------------------------------------------------------------- LaTeX table for the report
def fmt(x):
    if x is None:
        return "--"
    if x == 0:
        return "$0$"
    if abs(x) >= 0.01:
        return f"${x:.3f}$"
    e = int(np.floor(np.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\!\\times\\!10^{{{e}}}$"


tex = [r"\begin{tabular}{lccccc}", r"\toprule",
       r"nominal & $\Pr[\text{switch}]$ & filter failure & direct cert. & switch truly unsafe & $\hat M$ \\",
       r"\midrule"]
for r in results:
    tex.append(f"{r['controller']} & {fmt(r['p_switch'])} & {fmt(r['fail'])} & {fmt(r['fail_cert'])} & "
               f"{fmt(r.get('switch_truly_unsafe'))} & {('%.1f' % r['M_hat']) if 'M_hat' in r else '--'} \\\\")
tex += [r"\midrule",
        f"\\multicolumn{{6}}{{l}}{{$\\delta^\\star={delta:.4f}$; volume cert.\\ $\\epsilon_{{\\mathrm{{vol}}}}\\le$ {fmt(vs['vol_cert']['eps_cert'])}; "
        f"band cert.\\ $\\epsilon_{{\\mathrm{{band}}}}\\le$ {fmt(vs['band_cert']['eps_cert'])} ($\\beta={vs['beta']:g}$)}} \\\\",
        r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(args.results, "dubins_table.tex"), "w") as f:
    f.write("\n".join(tex) + "\n")

# ----------------------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "legend.frameon": False})
COLORS = {"lane": "#eb6834", "goal": "#2a78d6", "random": "#1baf7a"}
bd = np.load(os.path.join(args.results, "verify_band_samples.npz"))
phB, psB = surface_coords(bd["x"]); failB = bd["J"] <= 0
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.scatter(psB[~failB], phB[~failB], s=1, color="#c9c8c3", lw=0, rasterized=True, label="band sample, backup safe")
ax.scatter(psB[failB], phB[failB], s=2, color="#52514e", lw=0, rasterized=True, label="band sample, backup fails")
for name in args.controllers:
    xs, fs = switch_states[name]
    if len(xs):
        phi, psi = surface_coords(xs[:2000])
        ax.scatter(psi, phi, s=3, color=COLORS.get(name, "k"), lw=0, label=f"switch states: {name}", rasterized=True)
ax.set_xlabel(r"relative heading $\psi$ ($0$ = straight at obstacle)")
ax.set_ylabel(r"bearing $\varphi$")
ax.set_xlim(-np.pi, np.pi); ax.set_ylim(-np.pi, np.pi)
ax.legend(fontsize=6, loc="upper left", markerscale=3)
fig.tight_layout(); fig.savefig(os.path.join(args.results, "fig_dubins_switch_states.pdf"), dpi=300)
fig.savefig(os.path.join(args.results, "fig_dubins_switch_states.png"), dpi=160)
print(f"done; results in {args.results}")
