import argparse, os, time
import numpy as np
import jax.numpy as jnp
import hj_reachability as hj

p = argparse.ArgumentParser()
p.add_argument("--velocity", type=float, default=0.6)
p.add_argument("--omega_max", type=float, default=1.1)
p.add_argument("--goalR", type=float, default=0.25)
p.add_argument("--tMax", type=float, default=1.0)
p.add_argument("--box", type=float, default=1.5, help="grid covers [-box, box]^2 (larger than DeepReach's [-1,1]^2 to keep boundary effects away)")
p.add_argument("--nxy", type=int, default=151)
p.add_argument("--nth", type=int, default=101)
p.add_argument("--out", type=str, default="ese6180/results/dubins_gt.npz")
args = p.parse_args()


class Dubins3D(hj.ControlAndDisturbanceAffineDynamics):
    def __init__(self, v, wmax):
        self.v = v
        super().__init__(control_mode="max", disturbance_mode="min",
                         control_space=hj.sets.Box(jnp.array([-wmax]), jnp.array([wmax])),
                         disturbance_space=hj.sets.Box(jnp.array([0.0]), jnp.array([0.0])))

    def open_loop_dynamics(self, state, time):
        return jnp.array([self.v * jnp.cos(state[2]), self.v * jnp.sin(state[2]), 0.0])

    def control_jacobian(self, state, time):
        return jnp.array([[0.0], [0.0], [1.0]])

    def disturbance_jacobian(self, state, time):
        return jnp.array([[0.0], [0.0], [0.0]])


grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
    hj.sets.Box(np.array([-args.box, -args.box, -np.pi]), np.array([args.box, args.box, np.pi])),
    (args.nxy, args.nxy, args.nth), periodic_dims=2)
l = jnp.linalg.norm(grid.states[..., :2], axis=-1) - args.goalR

settings = hj.SolverSettings.with_accuracy("very_high", hamiltonian_postprocessor=hj.solver.backwards_reachable_tube)
times = np.linspace(0.0, -args.tMax, 11)
t0 = time.time()
values = hj.solve(settings, Dubins3D(args.velocity, args.omega_max), grid, times, l)
print(f"solved in {time.time() - t0:.1f}s")

V = np.asarray(values[-1])
xs = np.asarray(grid.coordinate_vectors[0]); ys = np.asarray(grid.coordinate_vectors[1]); ths = np.asarray(grid.coordinate_vectors[2])
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez_compressed(args.out, xs=xs, ys=ys, ths=ths, V=V, l=np.asarray(l), **vars(args))
inside = (np.abs(grid.states[..., 0]) <= 1) & (np.abs(grid.states[..., 1]) <= 1)
print(f"saved {args.out}; fraction of [-1,1]^2 x [-pi,pi] with V > 0: {np.mean(np.asarray(V)[np.asarray(inside)] > 0):.4f}")
