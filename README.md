# Do Volume Certificates Certify Safety Filters?

ESE 6180 final project. Tests whether sampling-based certificates for DeepReach value
functions (Lin & Bansal, 2024) still hold when the learned value is used as a safety filter.

## Files

| File | What it does | Needs |
|---|---|---|
| `toy_wall.py` | 2D wall example: closed-form gap, threshold curve, filter runs | NumPy, SciPy, Matplotlib |
| `ground_truth.py` | Grid ground truth for the Dubins car | `hj_reachability` (JAX) |
| `common.py` | Shared helpers (model loading, sampling, bounds) | DeepReach |
| `verify.py` | Threshold selection, volume and band certificates | DeepReach |
| `filter_experiment.py` | Safety-filter runs with three nominal controllers | DeepReach |
| `make_figures.py` | Dubins figures and threshold stats | DeepReach |

Put the DeepReach scripts in `deepreach/ese6180/`. Skip DeepReach's `requirements.txt`
and install PyTorch for your GPU instead.

## Run

    python toy_wall.py                                   # toy example (any env)

    # from deepreach/, after training runs/dubins3d (Dubins3D, avoid, goalR 0.25)
    python ese6180/ground_truth.py                       # in the JAX env
    python ese6180/verify.py            --exp runs/dubins3d --gt ese6180/results/dubins_gt.npz
    python ese6180/filter_experiment.py --exp runs/dubins3d --gt ese6180/results/dubins_gt.npz
    python ese6180/make_figures.py      --exp runs/dubins3d --gt ese6180/results/dubins_gt.npz
