import glob, inspect, os, pickle, re, sys
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import beta as beta_dist

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dynamics import dynamics as dyn_module  # noqa: E402
from utils import modules  # noqa: E402


def pick_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_experiment(exp_dir, ckpt=None, device="cpu"):
    # Rebuild dynamics + network from runs/<name>/orig_opt.pickle and load the latest checkpoint.
    with open(os.path.join(exp_dir, "orig_opt.pickle"), "rb") as f:
        opt = pickle.load(f)
    cls = getattr(dyn_module, opt.dynamics_class)
    dyn = cls(**{a: getattr(opt, a) for a in inspect.signature(cls).parameters if a != "self"})
    dyn.deepreach_model = opt.deepreach_model
    model = modules.SingleBVPNet(in_features=dyn.input_dim, out_features=1, type=opt.model, mode=opt.model_mode,
                                 final_layer_factor=1.0, hidden_features=opt.num_nl, num_hidden_layers=opt.num_hl)
    if ckpt is None:
        ckdir = os.path.join(exp_dir, "training", "checkpoints")
        cands = glob.glob(os.path.join(ckdir, "model_epoch_*.pth"))
        if not cands:
            raise FileNotFoundError(f"no model_epoch_*.pth in {ckdir}")
        ckpt = max(cands, key=lambda s: int(re.findall(r"(\d+)\.pth", s)[0]))
    sd = torch.load(ckpt, map_location=device)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd)
    model.to(device).eval()
    model.requires_grad_(False)
    print(f"loaded {ckpt}")
    return opt, dyn, model


class Learned:
    # Learned value V~(x, t) and the induced safety controller pi~ = argmax_u dV~/dx . f(x, u).
    # DeepReach time convention: t = tMin is the terminal time (V~ = l); t = tMax is the full horizon.
    # 'Full-horizon value' below means t = tMax (the paper's V~(x, 0)).

    def __init__(self, dyn, model, tmax, device, batch=100_000):
        self.dyn, self.model, self.tmax, self.device, self.batch = dyn, model, tmax, device, batch

    def _coords(self, x, t):
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        t = t.expand(x.shape[0]) if t.ndim == 0 else t
        return torch.cat((t.unsqueeze(-1), x), dim=-1)

    @torch.no_grad()
    def value(self, x, t=None):
        # x: (N, n) tensor on device. Returns V~(x, t) (default t = tMax).
        t = self.tmax if t is None else t
        out = []
        for i in range(0, x.shape[0], self.batch):
            xi = x[i:i + self.batch]
            ti = t if (not torch.is_tensor(t) or t.ndim == 0) else t[i:i + self.batch]
            res = self.model({"coords": self.dyn.coord_to_input(self._coords(xi, ti))})
            out.append(self.dyn.io_to_value(res["model_in"], res["model_out"].squeeze(-1)))
        return torch.cat(out)

    def control(self, x, t):
        # pi~(x, t) for a batch (x and t on device; t scalar or per-sample).
        with torch.enable_grad():
            res = self.model({"coords": self.dyn.coord_to_input(self._coords(x, t))})
            dv = self.dyn.io_to_dv(res["model_in"], res["model_out"].squeeze(-1)).detach()
        return self.dyn.optimal_control(x, dv[..., 1:])

    def rollout_cost(self, x0, dt, steps=None):
        # Roll out pi~ from x0 over the full horizon [tMax -> tMin]; return J = min_t l(x(t)).
        steps = int(round(self.tmax / dt)) if steps is None else steps
        J = []
        for i in range(0, x0.shape[0], self.batch):
            x = x0[i:i + self.batch].clone()
            Ji = self.dyn.boundary_fn(x)
            for k in range(steps):
                u = self.control(x, self.tmax - k * dt)
                x = self.dyn.equivalent_wrapped_state(x + dt * self.dyn.dsdt(x, u, None))
                Ji = torch.minimum(Ji, self.dyn.boundary_fn(x))
            J.append(Ji)
        return torch.cat(J)


def sample_box(dyn, n, device, generator=None):
    # Uniform samples from DeepReach's state_test_range box.
    lo = torch.tensor([r[0] for r in dyn.state_test_range()], device=device)
    hi = torch.tensor([r[1] for r in dyn.state_test_range()], device=device)
    u = torch.rand(n, len(lo), device=device, generator=generator)
    return lo + (hi - lo) * u


def sample_level_band(L, n, lo, hi, device, chunk=2_000_000):
    # Uniform samples from {x in box : lo <= V~(x) < hi} (or <= hi when hi is finite and inclusive)
    # by rejection. Returns (states, values, acceptance_rate).
    xs, vs, tried = [], [], 0
    got = 0
    while got < n:
        x = sample_box(L.dyn, chunk, device)
        v = L.value(x)
        m = (v > lo) & (v <= hi)
        xs.append(x[m]); vs.append(v[m]); got += int(m.sum()); tried += chunk
        if tried > 2e9:
            raise RuntimeError("band too thin for rejection sampling")
    return torch.cat(xs)[:n], torch.cat(vs)[:n], got / tried


def eps_upper(k, n, beta):
    # Scenario/binomial bound: smallest eps with sum_{i<=k} C(n,i) eps^i (1-eps)^(n-i) <= beta.
    if n <= 0:
        return 1.0
    return float(beta_dist.ppf(1.0 - beta, k + 1, n - k))


class GroundTruth:
    # Trilinear lookup of the grid value function (periodic in theta).

    def __init__(self, path):
        d = np.load(path)
        ths = np.concatenate([d["ths"], [d["ths"][0] + 2 * np.pi]])
        V = np.concatenate([d["V"], d["V"][:, :, :1]], axis=2)
        self.f = RegularGridInterpolator((d["xs"], d["ys"], ths), V, bounds_error=False, fill_value=None)
        self.th0 = d["ths"][0]

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64).copy()
        x[:, 2] = (x[:, 2] - self.th0) % (2 * np.pi) + self.th0
        return self.f(x)
