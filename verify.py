import argparse, json, os, time
import numpy as np
import torch
from common import (GroundTruth, Learned, eps_upper, load_experiment, pick_device, sample_level_band)

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True, help="DeepReach experiment dir, e.g. runs/dubins3d")
p.add_argument("--ckpt", default=None)
p.add_argument("--gt", default=None, help="ground-truth npz from ground_truth.py (optional)")
p.add_argument("--device", default=None)
p.add_argument("--dt", type=float, default=0.0025, help="rollout step (DeepReach's default test dt)")
p.add_argument("--n_cal", type=int, default=1_000_000)
p.add_argument("--n_cert", type=int, default=1_000_000)
p.add_argument("--n_band", type=int, default=200_000)
p.add_argument("--band", type=float, default=0.005, help="width h of the switching band (delta, delta+h]")
p.add_argument("--beta", type=float, default=1e-6)
p.add_argument("--eps_target", type=float, default=1e-4)
p.add_argument("--batch", type=int, default=100_000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="ese6180/results")
args = p.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = pick_device(args.device)
opt, dyn, model = load_experiment(args.exp, args.ckpt, dev)
L = Learned(dyn, model, opt.tMax, dev, batch=args.batch)
gt = GroundTruth(args.gt) if args.gt else None
os.makedirs(args.out, exist_ok=True)
box_vol = float(np.prod([r[1] - r[0] for r in dyn.state_test_range()]))
t0 = time.time()

# ------------------------------------------------------------------ batch A: calibration curves
xA, vA, accA = sample_level_band(L, args.n_cal, -1e-12, float("inf"), dev)
JA = L.rollout_cost(xA, args.dt)
xA_np, vA_np, JA_np = xA.cpu().numpy(), vA.cpu().numpy(), JA.cpu().numpy()
VA_true = gt(xA_np) if gt else np.full(len(vA_np), np.nan)
print(f"[A] {len(vA_np)} rollouts in {time.time() - t0:.0f}s; acceptance {accA:.3f}")

np.savez_compressed(os.path.join(args.out, "verify_calibration.npz"), x=xA_np.astype(np.float32), v=vA_np, J=JA_np,
                    V_true=VA_true)
pos = vA_np[vA_np >= 0]
fail_v = vA_np[(JA_np <= 0) & (vA_np >= 0)]
fine_hi = 1.2 * float(np.quantile(fail_v, 0.99)) if len(fail_v) else float(np.quantile(pos, 0.05))
# dense grid where the failures are (delta* is usually tiny) + a coarse grid over the rest
deltas = np.unique(np.concatenate([np.linspace(0.0, max(fine_hi, 1e-4), 800),
                                   np.linspace(0.0, np.quantile(pos, 0.8), 200)]))
curve = dict(delta=[], N=[], k=[], eps_emp=[], eps_cert=[], vol=[], true_unsafe=[], band_N=[], band_k=[], rho=[])
for d in deltas:
    inS = vA_np >= d
    inB = (vA_np > d) & (vA_np <= d + args.band)
    N, k = int(inS.sum()), int((inS & (JA_np <= 0)).sum())
    Nb, kb = int(inB.sum()), int((inB & (JA_np <= 0)).sum())
    curve["delta"].append(float(d)); curve["N"].append(N); curve["k"].append(k)
    curve["eps_emp"].append(k / max(N, 1)); curve["eps_cert"].append(eps_upper(k, N, args.beta))
    curve["vol"].append(box_vol * accA * N / len(vA_np))
    curve["true_unsafe"].append(float(np.mean(VA_true[inS] <= 0)) if gt else float("nan"))
    curve["band_N"].append(Nb); curve["band_k"].append(kb); curve["rho"].append(kb / max(Nb, 1))
ok = [d for d, e in zip(curve["delta"], curve["eps_cert"]) if e <= args.eps_target]
if ok:
    d_star = min(ok)
else:
    d_star = curve["delta"][int(np.argmin(curve["eps_cert"]))]
    print(f"WARNING: no delta reaches eps_target={args.eps_target} with n_cal={args.n_cal}; using the delta "
          f"with the smallest certified eps. Increase --n_cal or --eps_target.")
print(f"[A] delta* = {d_star:.4f}")

# ------------------------------------------------------- batch B: fresh certification at delta*
xS, vS, accS = sample_level_band(L, args.n_cert, d_star, float("inf"), dev)
JS = L.rollout_cost(xS, args.dt).cpu().numpy()
kS = int((JS <= 0).sum())
xB, vB, accB = sample_level_band(L, args.n_band, d_star, d_star + args.band, dev)
JB = L.rollout_cost(xB, args.dt).cpu().numpy()
kB = int((JB <= 0).sum())
xB_np = xB.cpu().numpy()
summary = dict(
    exp=args.exp, beta=args.beta, eps_target=args.eps_target, band=args.band, dt=args.dt, delta_star=d_star,
    vol_cert=dict(N=len(JS), k=kS, eps_emp=kS / len(JS), eps_cert=eps_upper(kS, len(JS), args.beta),
                  volume=box_vol * accS,
                  true_unsafe=float(np.mean(gt(xS.cpu().numpy()) <= 0)) if gt else None),
    band_cert=dict(N=len(JB), k=kB, eps_emp=kB / len(JB), eps_cert=eps_upper(kB, len(JB), args.beta),
                   volume=box_vol * accB,
                   true_unsafe=float(np.mean(gt(xB_np) <= 0)) if gt else None),
    seconds=time.time() - t0)
print(json.dumps(summary, indent=1))
with open(os.path.join(args.out, "verify_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
with open(os.path.join(args.out, "verify_curve.json"), "w") as f:
    json.dump(curve, f)
np.savez_compressed(os.path.join(args.out, "verify_band_samples.npz"), x=xB_np, v=vB.cpu().numpy(), J=JB,
                    V_true=gt(xB_np) if gt else np.full(len(JB), np.nan))

# ----------------------------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "legend.frameon": False})
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984"
c = {k: np.array(v) for k, v in curve.items()}
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ax.semilogy(c["delta"], np.maximum(c["eps_emp"], 1e-7), color=BLUE, lw=1.6, label=r"$\hat\epsilon_{\mathrm{vol}}(\delta)$ on $S_\delta$")
ax.semilogy(c["delta"], np.maximum(c["rho"], 1e-7), color=ORANGE, lw=1.6, label=r"$\hat\rho(\delta)$ on switching band")
ax.axhline(args.eps_target, color=MUTED, lw=0.8, ls=":")
ax.axvline(d_star, color=MUTED, lw=0.8, ls=":")
ax.set_xlabel(r"threshold $\delta$"); ax.set_ylabel("failure fraction")
ax.set_title("Dubins3D (DeepReach)", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_dubins_threshold.pdf")); fig.savefig(os.path.join(args.out, "fig_dubins_threshold.png"), dpi=160)

# slices: learned switching surface vs true zero level set
ths = [0.0, np.pi / 2]
n = 241
xs = np.linspace(-1, 1, n)
fig, axes = plt.subplots(1, len(ths), figsize=(3.3 * len(ths) / 1.3, 2.4))
for ax, th in zip(np.atleast_1d(axes), ths):
    X, Y = np.meshgrid(xs, xs)
    S = np.stack([X.ravel(), Y.ravel(), np.full(X.size, th)], 1)
    Vl = L.value(torch.tensor(S, dtype=torch.float32, device=dev)).cpu().numpy().reshape(n, n)
    ax.contour(X, Y, Vl, levels=[d_star], colors=[BLUE], linewidths=1.2, linestyles="--")
    if gt:
        ax.contour(X, Y, gt(S).reshape(n, n), levels=[0.0], colors=[INK], linewidths=1.2)
    ax.add_patch(plt.Circle((0, 0), dyn.goalR, color=MUTED, alpha=0.4))
    ax.set_aspect("equal"); ax.set_title(rf"$\theta={th:.2f}$", fontsize=9)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
np.atleast_1d(axes)[0].plot([], [], color=BLUE, ls="--", label=r"$\tilde V=\delta^\star$")
if gt:
    np.atleast_1d(axes)[0].plot([], [], color=INK, label=r"$V=0$ (grid)")
np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_dubins_slices.pdf")); fig.savefig(os.path.join(args.out, "fig_dubins_slices.png"), dpi=160)
print(f"done in {time.time() - t0:.0f}s; results in {args.out}")
