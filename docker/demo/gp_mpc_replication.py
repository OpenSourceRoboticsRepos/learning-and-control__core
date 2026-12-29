"""Pendulum and segway simulations of the paper with the authors' classes.

Stages: jac ident swing segway (default: all). Raw data and figures go to OUT_DIR.
Settings marked [paper], [test] (authors' tests) or [ours] (not given anywhere).
"""
import json
import os
import sys
import time
import warnings
from copy import deepcopy
from multiprocessing import get_context

import cvxpy
import numpy as np
import torch as th
from matplotlib import pyplot as plt
from numpy import pi
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import brentq
from scipy.stats import spearmanr

from core.controllers import MPCController
from core.learning import (AdditiveKernel, GPScaler, MultiplicativeKernel, PeriodicKernel, RBFKernel,
                           ScaledGaussianProcess)
from core.systems import AffineGPSystem, InvertedPendulum, Segway3D
from core.trajopt import GPTrajectoryOptimizer, TrajectoryOptimizer

OUT = os.environ.get("OUT_DIR", "/out")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4,5,6,7,8,9").split(",")]
PROCS = int(os.environ.get("PROCS", "2"))
MASS, LENGTH, U_MAX = 0.25, 0.5, 0.6              # [paper]
HK = 3 / 34                                       # [test] T=35 points in 3 s, 34 transitions
FIT = dict(n_iters=50, lr=0.5)                    # [test]
DT_SEG, STEPS_SEG, N_SEG = 0.05, 1000, 20         # [paper], [paper], [ours]
START = np.array([0.5, 4.5, 0.0, 0.0, 0.0, 0.0, 0.0])
GOALS = np.array([[1.5, 4], [1.5, 3], [1.5, 2], [1.5, 1], [1.5, .5], [2, 4.5], [3, 4.5], [3.5, 4.5], [3.5, 3],
                  [4, 2.5], [4.5, 2], [4.5, 1], [4.5, .5]])  # read from Fig. 4a, order is ours
Q_SEG = np.diag([200., 200., 20., .5, .5, 2., .5])  # [ours]
QF_SEG = 10 * Q_SEG                               # [ours]
SEG = dict(iters=1, du=None, dither=2.)            # convex problems per step [paper: 1]; trust region on u; input dither
LOOKAHEAD = 1.0                                   # [ours] position reference at most 1 m away

warnings.filterwarnings("ignore")  # deprecated torch functions in the authors' code
_term = sys.stderr  # stdout is silenced below


def say(*a):
    print("[demo]", *a, file=_term, flush=True)


_solve = cvxpy.Problem.solve
fallbacks = [0]


def solve(self, *args, **kwargs):
    """The authors use Gurobi (commercial) for the GP runs. Here: OSQP, their default; if it does not converge, the
    same problem with the cost divided by 1e6 (same minimiser) goes to ECOS."""
    try:
        val = _solve(self, *args, **kwargs)
        if self.status in ("optimal", "optimal_inaccurate"):
            return val
    except cvxpy.error.SolverError:
        pass
    fallbacks[0] += 1
    scaled = cvxpy.Problem(cvxpy.Minimize(self.objective.args[0] / 1e6), self.constraints)
    val = _solve(scaled, solver="ECOS", max_iters=500)
    self._status = scaled.status
    return val


cvxpy.Problem.solve = solve


def quiet():
    """The authors' code prints every kernel and every solver iteration (also from C)."""
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    th.set_num_threads(1)


def product_kernel(n_rbf):
    """k_p(angle) * k_rbf(rest), eqs. 16 and 17; period 2 in scaled units = 2 pi."""
    return MultiplicativeKernel([PeriodicKernel(p_prior=2., learn_period=False), RBFKernel(n_rbf, ard_num_dims=True)],
                                active_dims=[[0], list(range(1, n_rbf + 1))])


def additive_kernel():
    """Kernel of tests/test_gp_mpc.py::test_mpc_pendulum."""
    return AdditiveKernel([MultiplicativeKernel([PeriodicKernel(p_prior=2., learn_period=False), RBFKernel(1)],
                                                active_dims=[[0], [0]]), RBFKernel(2, ard_num_dims=True)],
                          active_dims=[[0], [1, 2]])


def fit(X, Y, kernel, xlim, ylim, **kw):
    t = th.from_numpy
    xlim, ylim = np.asarray(xlim, float), np.asarray(ylim, float)
    kw = dict(kw or FIT)
    state = deepcopy(kernel.state_dict())
    while True:
        kernel.load_state_dict(state)
        gp = ScaledGaussianProcess(t(X), t(Y), kernel, x_scaler=GPScaler(t(-xlim), t(xlim)),
                                   y_scaler=GPScaler(t(-ylim), t(ylim)))
        try:
            gp.train_model(**kw)
            return gp
        except RuntimeError as e:  # noise-free data: the noise variance can shrink until Cholesky fails
            kw["n_iters"] -= 10
            say("fit: Cholesky failed, retry with", kw["n_iters"], "iterations")
            if kw["n_iters"] < 10:
                raise e


def hyper(gp):
    return {k: v.detach().numpy() for k, v in gp.named_parameters()}


def pend_data(seed, n, dt, u_max):
    rng = np.random.RandomState(seed)
    dyn = InvertedPendulum(MASS, LENGTH)
    X = np.stack([rng.uniform(-pi, pi, n), rng.uniform(-5, 5, n), rng.uniform(-u_max, u_max, n)], axis=1)
    Xp = np.stack([dyn.step(x[:2], x[2:], 0., dt, 1e-10, 1e-10) for x in X])
    return X, Xp


def pend_gp(X, Xp, dt, xlim=None):
    """Paper: change of state, kernel eq. 16 (the RBF part also takes u)."""
    D = Xp - X[:, :2]
    gp = fit(X, D, product_kernel(2), xlim or [pi, 5., U_MAX], np.abs(D).max(axis=0))
    return gp, AffineGPSystem(gp, 2, 1, dt, force_delta_mode=True)


# ---------------------------------------------------------------- D: derivative
def own_gp(gp, kind, Xs):
    """Independent numpy GP: mean, variance, Jacobian of the mean, in physical units."""
    h = {k: np.exp(v) for k, v in hyper(gp).items()}
    lo, dx = gp.x_scaler.xmins.numpy(), gp.x_scaler.deltas.numpy()
    ylo, dy = gp.y_scaler.xmins.numpy(), gp.y_scaler.deltas.numpy()
    A, Y = gp.train_x.numpy(), gp.train_y.numpy()
    B = (Xs - lo) / dx * 2 - 1

    def per(d, ls, sv):
        k = sv * np.exp(-2 * np.sin(pi * d / 2) ** 2 / ls ** 2)
        return k, k * (-pi / ls ** 2) * np.sin(pi * d)

    def rbf(d, ls, sv):
        k = sv * np.exp(-.5 * ((d / ls) ** 2).sum(-1))
        return k, -k[..., None] * d / ls ** 2

    def k_dk(P, R):
        d = P[:, None, :] - R[None, :, :]
        p = "kernel.kernels."
        J = np.zeros(d.shape)
        if kind == "product":
            a, da = per(d[..., 0], h[p + "0._length_scale"], h[p + "0._signal_variance"])
            b, db = rbf(d[..., 1:], h[p + "1._length_scale"], h[p + "1._signal_variance"])
            J[..., 0] = da * b
            J[..., 1:] = a[..., None] * db
            return a * b, J
        a, da = per(d[..., 0], h[p + "0.kernels.0._length_scale"], h[p + "0.kernels.0._signal_variance"])
        b, db = rbf(d[..., :1], h[p + "0.kernels.1._length_scale"], h[p + "0.kernels.1._signal_variance"])
        c, dc = rbf(d[..., 1:], h[p + "1._length_scale"], h[p + "1._signal_variance"])
        J[..., 0] = da * b + a * db[..., 0]
        J[..., 1:] = dc
        return a * b + c, J

    s2 = h["_noise_variance"]
    K = k_dk(A, A)[0] + s2 * np.eye(len(A))
    ks, J = k_dk(B, A)
    alpha = np.linalg.solve(K, Y)
    mean = (ks @ alpha + 1) * dy / 2 + ylo
    kss = np.array([k_dk(b[None], b[None])[0][0, 0] for b in B])
    var = (kss - np.einsum("ij,ji->i", ks, np.linalg.solve(K, ks.T)) + s2)[:, None] * dy ** 2 / 4
    jac = np.einsum("ijk,ja->iak", J, alpha) * dy[None, :, None] / dx[None, None, :]
    jac_a = np.einsum("ijk,ja->iak", J, gp.alpha.detach().numpy()) * dy[None, :, None] / dx[None, None, :]
    return mean, var, jac, jac_a, kss[:, None] * dy ** 2 / 4


def check_derivative(name, gp, kind, Xs, dyn, n):
    tx = th.from_numpy(Xs)
    mean, cov = gp(tx)
    ia = np.arange(len(Xs))
    mean, cov = mean.detach().numpy(), cov.detach().numpy()[ia, ia]
    var = np.einsum("iaa->ia", cov)
    J = gp.ddx(tx)[0].detach().numpy()
    m2, v2, J2, J2a, prior = own_gp(gp, kind, Xs)
    half = gp.x_scaler.deltas.numpy() / 2

    def fd(fun, width):
        cols = []
        for i in range(Xs.shape[1]):
            e = np.zeros(Xs.shape[1])
            e[i] = 1e-4 * width[i]
            cols.append((fun(Xs + e) - fun(Xs - e)) / (2 * e[i]))
        return np.stack(cols, axis=2)
    J3 = fd(lambda Z: gp(th.from_numpy(Z))[0].detach().numpy(), half)

    def rel(a, b):
        return float((np.abs(a - b).max(axis=(0, 2)) / np.abs(b).max(axis=(0, 2))).max())
    # the discrete-time A, B, C of eq. 13 through the authors' AffineGPSystem
    pad = Xs.shape[1] - (n - (2 if n == 7 else 0))
    lead = np.zeros((len(Xs), 2 if n == 7 else 0))
    xs, us = np.concatenate([lead, Xs[:, :-pad]], axis=1), Xs[:, -pad:]
    A, B, C, _ = dyn.jacobian_exp(xs, us)
    step = dyn.vec_step(xs, us)
    lin = np.einsum("iab,ib->ia", A, xs) + np.einsum("iab,ib->ia", B, us) + C
    skip = lead.shape[1]
    Afd = fd(lambda Z: dyn.vec_step(np.concatenate([lead, Z[:, :-pad]], axis=1), Z[:, -pad:]), half)
    AB = np.concatenate([A[:, :, skip:], B], axis=2)
    res = dict(jac_vs_closed_form=rel(J, J2), jac_same_alpha=rel(J, J2a), jac_vs_fd=rel(J, J3), AB_vs_fd=rel(AB, Afd),
               affine_model_at_point=float(np.abs(lin - step).max()),
               mean_vs_own=float(np.abs(mean - m2).max() / np.abs(m2).max()),
               var_vs_own=float((np.abs(var - v2) / v2).max()),
               var_vs_own_over_prior=float((np.abs(var - v2) / prior).max()))
    say(f"derivative {name}:", json.dumps({k: float(f"{v:.2e}") for k, v in res.items()}))
    np.savez(f"{OUT}/jacobian_{name}.npz", x=Xs, jac_authors=J, jac_closed=J2, jac_fd=J3, mean=mean, mean_own=m2, var=var,
             var_own=v2, train_x_scaled=gp.train_x.numpy(), train_y_scaled=gp.train_y.numpy(),
             x_lim=half, y_lim=gp.y_scaler.deltas.numpy() / 2, **hyper(gp))
    ok = res["jac_vs_closed_form"] <= 1e-8 and res["jac_vs_fd"] <= 1e-5 and res["mean_vs_own"] <= 1e-8 \
        and res["var_vs_own_over_prior"] <= 1e-8
    return ok, res


# ---------------------------------------------------------------- P1: identification
def ident(arg):
    seed, n = arg
    quiet()
    dt = 0.01
    X, Xp = pend_data(seed, n, dt, 0.)
    gp, dyn = pend_gp(X, Xp, dt)
    th_g, thd_g = np.linspace(-pi, pi, 100), np.linspace(-5, 5, 100)
    G = np.stack(np.meshgrid(th_g, thd_g, indexing="ij"), axis=-1).reshape(-1, 2)
    f_hat = np.stack([dyn.eval_dot(g, np.zeros(1), 0.) for g in G])
    f = np.stack([G[:, 1], 9.81 / LENGTH * np.sin(G[:, 0])], axis=1)
    err = np.linalg.norm(f_hat - f, axis=1)
    np.savez(f"{OUT}/ident_n{n}_seed{seed}.npz", X=X, Xp=Xp, grid=G, f_hat=f_hat, f=f, err=err, **hyper(gp))
    r = dict(seed=seed, n=n, rel=err.mean() / np.linalg.norm(f, axis=1).mean(), mean=err.mean(), median=np.median(err),
             max=err.max())
    say("ident", {k: round(float(v), 4) for k, v in r.items()})
    return r


# ---------------------------------------------------------------- P2, P3: swing-up
def pend_mpc(plan_dyn, gp, mode="CTN_ONE_PT", t_end=5.0):
    true = InvertedPendulum(MASS, LENGTH)
    kw = dict(max_delta_u=np.array([1.]), solver="OSQP")                      # [test]
    if gp:
        opt = GPTrajectoryOptimizer(15, HK, plan_dyn, **kw)                  # [test] horizon 15
    else:
        opt = TrajectoryOptimizer(15, HK, plan_dyn, collocation_mode=getattr(TrajectoryOptimizer.COLLOCATION_MODE, mode), **kw)
    opt.add_static_quad_cost(Q=np.diag([1e3, 1e2]))                          # [test]
    opt.add_terminal_cost(np.diag([1e7, 1e6]))                               # [test]
    opt.add_input_constraints(u_min=-U_MAX * np.ones(1), u_max=U_MAX * np.ones(1))
    xs, us, pred = [], [], []

    def step(x, t, xt_prev, ut_prev):
        xs.append(x.copy())
        xt, ut = opt.eval(x, max_cvx_iters=10, ws_xt=xt_prev, ws_ut=ut_prev, converge_tol=1)  # [test]
        pred.append(xt[1].copy())
        us.append(ut[0].copy())
        return xt, ut
    ts = np.arange(int(round(t_end / HK)) + 1) * HK
    note = ""
    try:
        X, _ = true.simulate(np.array([-pi, 0.]), MPCController(plan_dyn, step), ts)
    except Exception as e:  # a solver failure counts as a failed swing-up
        note = f"{type(e).__name__}: {str(e)[:80]}"
        k = len(us)
        X = np.array(xs[:k] + [true.step(xs[k - 1], us[k - 1], 0., HK)]) if k else np.array(xs)
    us, pred = np.array(us), np.array(pred)
    err = np.linalg.norm(pred - X[1:len(pred) + 1], axis=1) if len(pred) else np.array([])
    return dict(ts=ts, xs=X, us=us, pred=pred, err=err, note=note)


def in_box(X):
    return (np.abs((X[:, 0] + pi) % (2 * pi) - pi) <= .1) & (np.abs(X[:, 1]) <= .2)


def swing(arg):
    name, seed = arg
    quiet()
    extra = {}
    t0 = time.time()
    if name == "gp_uniform":
        X, Xp = pend_data(seed, 34, HK, U_MAX)
        gp, dyn = pend_gp(X, Xp, HK)
        r = pend_mpc(dyn, True)
        extra = dict(X=X, Xp=Xp, **hyper(gp))
    elif name.startswith("gp_traj"):
        d = np.load(f"{OUT}/pendulum_mpc_data.npz")
        X, Xp = np.concatenate([d["xs"][:-1], d["us"]], axis=1), d["xs"][1:]
        if name == "gp_traj_test":       # exactly the settings of test_gp_mpc.py
            gp = fit(X, Xp, additive_kernel(), [2 * pi, pi, .6], [2 * pi, pi], n_iters=50, lr=.5)
            dyn = AffineGPSystem(gp, 2, 1, HK)
        else:
            gp, dyn = pend_gp(X, Xp, HK, [pi, float(np.abs(X[:, 1]).max()), U_MAX])
        r = pend_mpc(dyn, True)
        extra = dict(X=X, Xp=Xp, **hyper(gp))
    else:
        m, l_, mode = {"true": (1, 1, "CTN_ONE_PT"), "true_trapezoidal": (1, 1, "TRAPEZOIDAL"),
                       "wrong_mass_x1.4": (1.4, 1, "CTN_ONE_PT"), "wrong_length_x1.3": (1, 1.3, "CTN_ONE_PT")}[name]
        r = pend_mpc(InvertedPendulum(MASS * m, LENGTH * l_), False, mode)
    X = r["xs"]
    full = len(r["us"]) == len(r["ts"]) - 1
    inside = in_box(X)
    r["success"] = bool(full and inside[r["ts"][:len(X)] >= r["ts"][-1] - .5 - 1e-9].all())
    r["test_3s"] = bool(len(X) > 34 and np.abs(X[34]).max() <= .1)
    r["first"] = int(np.argmax(inside)) if inside.any() else -1
    if name == "true":
        np.savez(f"{OUT}/pendulum_mpc_data.npz", xs=X[:35], us=r["us"][:34])
    np.savez(f"{OUT}/swing_{name}_seed{seed}.npz", **{k: v for k, v in r.items()}, **extra)
    say(f"swing {name} seed {seed}: success={r['success']} at_3s={r['test_3s']} t_reach={r['first'] * HK:.2f}s "
        f"final={np.round(X[-1], 3)} max|thd|={np.abs(X[:, 1]).max():.2f} median_err={np.median(r['err']):.2e} "
        f"fallback_solves={fallbacks[0]} ({time.time() - t0:.0f}s) {r['note']}")
    return name, seed, r


# ---------------------------------------------------------------- S1-S4: segway
class Fallen(Exception):
    pass


def segway_eq():
    s = Segway3D()
    return brentq(lambda p: s.eval_dot(np.array([0, 0, 0, 0, 0, p, 0.]), np.zeros(2), 0.)[6], -.5, .5)


def segway_run(name, plan_dyn, gp, x0, goals):
    true, psi_eq = Segway3D(), segway_eq()
    opt = (GPTrajectoryOptimizer if gp else TrajectoryOptimizer)(N_SEG, DT_SEG, plan_dyn, solver="OSQP",
                                                               max_delta_u=SEG["du"])
    opt.add_input_constraints(u_min=-6 * np.ones(2), u_max=6 * np.ones(2))     # [paper]
    xs, us, pred, idx = [], [], [], []
    state = dict(g=0, last=-1, reached=np.full(len(goals), -1))
    t0, dither = time.time(), np.random.RandomState(0)

    def step(x, t, xt_prev, ut_prev):
        k = len(xs)
        xs.append(x.copy())
        if abs(x[5]) > 1.2:
            raise Fallen(f"fell at t={k * DT_SEG:.2f}s")
        g = state["g"]
        if np.linalg.norm(goals[g] - x[:2]) < 1.0 and state["reached"][g] < 0:   # [paper] 1 m
            state["reached"][g] = k
            state["g"] = g = min(g + 1, len(goals) - 1)
        idx.append(g)
        d = goals[g] - x[:2]
        dist = np.linalg.norm(d)
        ref = np.zeros(7)
        ref[:2] = x[:2] + d * min(1., LOOKAHEAD / max(dist, 1e-9))
        turn = (np.arctan2(d[1], d[0]) - x[2] + pi) % (2 * pi) - pi
        ref[2] = x[2] + (np.clip(turn, -1, 1) if dist > .5 else 0.)
        ref[5] = psi_eq
        opt.const_costs = []
        opt.add_static_quad_cost(Q=Q_SEG, offset=ref)
        opt.add_terminal_cost(QF_SEG, offset=ref)
        # Algorithm 1: one convex problem per step; the first step iterates from the zero-input guess
        xt, ut = opt.eval(x, max_cvx_iters=10 if xt_prev is None else SEG["iters"], ws_xt=xt_prev, ws_ut=ut_prev, converge_tol=1e-3)
        if not gp and SEG["dither"]:                      # data collection only
            ut = ut.copy()
            ut[0] = np.clip(ut[0] + dither.uniform(-SEG["dither"], SEG["dither"], 2), -6, 6)
        us.append(ut[0].copy())
        pred.append(xt[1].copy())
        if k % 200 == 0:
            say(f"segway {name}: step {k} goal {g + 1}/{len(goals)} x={np.round(x, 2)} ({time.time() - t0:.0f}s)")
        return xt, ut
    note = ""
    ts = np.arange(STEPS_SEG + 1) * DT_SEG
    try:
        X, _ = true.simulate(x0, MPCController(plan_dyn, step), ts)
    except Exception as e:  # fall or solver failure: keep what was done
        note, X = f"{type(e).__name__}: {str(e)[:80]}", np.array(xs)
    n = min(len(pred), len(X) - 1)
    err = np.linalg.norm(np.array(pred[:n]) - X[1:n + 1], axis=1)
    acc = np.abs(np.diff(X[:n + 1, 3])) / DT_SEG
    r = dict(ts=ts, xs=X, us=np.array(us[:n]), pred=np.array(pred[:n]), err=err, goal=np.array(idx), goals=goals,
             reached=state["reached"], psi_eq=psi_eq, note=note)
    m = dict(goals=int((state["reached"] >= 0).sum()), steps=n, complete=bool((state["reached"] >= 0).all() and n == STEPS_SEG),
             t_last=float(state["reached"][-1] * DT_SEG), tilt=float(np.abs(X[:, 5] - psi_eq).max()),
             end_tilt=float(np.abs(X[-1, 5] - psi_eq)), end_dist=float(np.linalg.norm(X[-1, :2] - goals[-1])),
             err_med=float(np.median(err)), err_max=float(err.max()), spearman=float(spearmanr(err, acc)[0]),
             fallback_solves=fallbacks[0], note=note)
    np.savez(f"{OUT}/segway_{name}.npz", **r)
    say(f"segway {name}:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))
    return r, m


def segway_gp(data="true"):
    d = np.load(f"{OUT}/segway_{data}.npz")
    xs, us = d["xs"], d["us"]
    n = len(us)
    X, D = np.concatenate([xs[:n, 2:], us], axis=1), xs[1:n + 1] - xs[:n]
    lim = np.abs(X).max(axis=0)
    lim[0] = pi                                                       # period 2 in scaled units = 2 pi
    Z = X / lim
    lab = fcluster(linkage(Z, "ward"), 180, "maxclust")               # [paper] 180; linkage [ours]
    pick = []
    for c in np.unique(lab):
        i = np.flatnonzero(lab == c)
        pick.append(i[np.argmin(((Z[i] - Z[i].mean(axis=0)) ** 2).sum(axis=1))])
    pick = np.array(pick)
    gp = fit(X[pick], D[pick], product_kernel(6), lim, np.abs(D).max(axis=0))
    np.savez(f"{OUT}/segway_gp_model_{data}.npz", pick=pick, X=X[pick], D=D[pick], lim=lim, **hyper(gp))
    return gp, AffineGPSystem(gp, 7, 2, DT_SEG, dyn_dims=[2, 3, 4, 5, 6]), X


def segway_job(arg):
    name, x0 = arg
    quiet()
    if name == "true":
        return name, segway_run(name, Segway3D(), False, x0, GOALS)[1]
    return name, segway_run(name, segway_gp()[1], True, x0, GOALS)[1]


# ---------------------------------------------------------------- figures and main
def figures():
    have = os.path.exists
    if have(f"{OUT}/ident_n37_seed{SEEDS[0]}.npz"):
        d = np.load(f"{OUT}/ident_n37_seed{SEEDS[0]}.npz")
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        ax[0].quiver(d["X"][:, 0], d["X"][:, 1], *(d["Xp"] - d["X"][:, :2]).T, color="k")
        g, f = d["grid"].reshape(100, 100, 2), d["f_hat"].reshape(100, 100, 2)
        ax[1].streamplot(g[:, 0, 0], g[0, :, 1], f[..., 0].T, f[..., 1].T, color="0.4", linewidth=.7)
        ax[1].plot(d["X"][:, 0], d["X"][:, 1], "r.")
        im = ax[2].pcolormesh(g[..., 0], g[..., 1], d["err"].reshape(100, 100), shading="auto")
        fig.colorbar(im, ax=ax[2])
        for a, t in zip(ax, ["37 samples, 0.01 s", "estimated dynamics", "||f_hat - f||"]):
            a.set(title=t, xlabel="theta [rad]", ylabel="theta dot [rad/s]")
        fig.savefig(f"{OUT}/fig2_pendulum_identification.png", dpi=110)
    names = ["true"] + [f"gp_uniform_seed{s}" for s in SEEDS]
    names[0] = "true_seed0"
    if have(f"{OUT}/swing_true_seed0.npz"):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for n in reversed(names):
            if not have(f"{OUT}/swing_{n}.npz"):
                continue
            d = np.load(f"{OUT}/swing_{n}.npz")
            st = dict(color="k", lw=2, label="true-model MPC") if n == "true_seed0" else \
                dict(color="tab:blue", lw=.8, label="GP-MPC, one line per seed" if n == names[1] else None)
            ax[0].plot(*d["xs"].T, **st)
            ax[1].semilogy(d["ts"][:len(d["err"])], d["err"], **st)
        ax[0].set(xlabel="theta [rad]", ylabel="theta dot [rad/s]", xlim=(-8, 8), ylim=(-12, 12))
        ax[1].set(xlabel="time [s]", ylabel="one-step prediction error")
        ax[0].legend()
        fig.savefig(f"{OUT}/fig3_pendulum_swingup.png", dpi=110)
    if have(f"{OUT}/segway_gp_same.npz"):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        for n, c in (("true", "0.6"), ("gp_same", "tab:blue")):
            d = np.load(f"{OUT}/segway_{n}.npz")
            ax[0].plot(*d["xs"][:, :2].T, color=c, label=n)
            ax[1].plot(d["ts"][:len(d["xs"])], d["xs"][:, 5], color=c)
            ax[2].plot(d["ts"][:len(d["err"])], d["err"], color=c)
        ax[0].plot(*d["goals"].T, "g.", label="goals")
        ax[1].axhline(d["psi_eq"], color="r", lw=.8)
        ax[0].legend()
        ax[0].set(xlabel="X [m]", ylabel="Y [m]", aspect="equal")
        ax[1].set(xlabel="time [s]", ylabel="psi [rad]")
        ax[2].set(xlabel="time [s]", ylabel="one-step prediction error")
        fig.savefig(f"{OUT}/fig4_segway.png", dpi=110)


def main():
    stages = sys.argv[1:] or ["jac", "ident", "swing", "segway"]
    quiet()
    res, raw, t0 = {}, {}, time.time()
    pool = get_context("spawn").Pool(PROCS, maxtasksperchild=1)
    rng = np.random.RandomState(1)
    oks = []
    if "jac" in stages:
        X, Xp = pend_data(SEEDS[0], 34, HK, U_MAX)
        Xs = rng.uniform(-1, 1, (60, 3)) * [pi, 5, U_MAX]
        gp, dyn = pend_gp(X, Xp, HK)
        ok, raw["jac_pendulum"] = check_derivative("pendulum_eq16", gp, "product", Xs, dyn, 2)
        oks.append(ok)
        gp = fit(X, Xp, additive_kernel(), [2 * pi, 10, .6], [2 * pi, 10], n_iters=50, lr=.5)
        ok, raw["jac_additive"] = check_derivative("pendulum_additive", gp, "additive", Xs, AffineGPSystem(gp, 2, 1, HK), 2)
        oks.append(ok)
    if "ident" in stages:
        R = pool.map(ident, [(s, n) for n in (37, 30) for s in SEEDS], chunksize=1)
        for n in (37, 30):
            v = np.array([r["rel"] for r in R if r["n"] == n])
            say(f"identification with {n} samples: mean error / mean |f|: median {np.median(v):.3f}, range {v.min():.3f}-{v.max():.3f}")
            raw[f"ident_{n}"] = v.tolist()
        res["P1"] = bool(np.median(raw["ident_37"]) <= .10)
    if "swing" in stages:
        first = pool.apply(swing, (("true", 0),))
        jobs = [("true_trapezoidal", 0), ("wrong_mass_x1.4", 0), ("wrong_length_x1.3", 0), ("gp_traj_test", 0), ("gp_traj_eq16", 0)]
        R = [first] + pool.map(swing, jobs + [("gp_uniform", s) for s in SEEDS], chunksize=1)
        tr, G = first[2], [r for n, s, r in R if n == "gp_uniform"]
        k = tr["first"] if tr["first"] > 0 else len(tr["err"])
        n_ok = sum(r["success"] for r in G)
        low = sum(np.median(r["err"][:k]) < np.median(tr["err"][:k]) for r in G)
        end = [float(np.median(r["err"][-6:])) for r in G]
        res["P2"] = bool(tr["success"] and n_ok >= .8 * len(G))
        res["P3"] = bool(low >= .8 * len(G) and np.median(tr["err"][-6:]) < np.median(end))
        raw["swing"] = {f"{n}_{s}": dict(success=r["success"], at_3s=r["test_3s"], err_swing=float(np.median(r["err"][:k])),
                                         err_end=float(np.median(r["err"][-6:]))) for n, s, r in R}
        say(f"swing-up: true-model MPC {tr['success']}, GP-MPC {n_ok}/{len(G)} seeds; one-step error in the swing-up: true "
            f"{np.median(tr['err'][:k]):.2e}, GP lower in {low}/{len(G)} seeds; at the end: true {np.median(tr['err'][-6:]):.1e}, "
            f"GP median {np.median(end):.1e}")
    if "segway" in stages:
        x0 = START.copy()
        _, m = pool.apply(segway_job, (("true", x0),))
        res["S1"] = m["complete"]
        raw["segway"] = {"true": m}
        jobs = [("gp_same", x0)]
        for i in range(3):
            jobs.append((f"gp_perturbed{i}", x0 + rng.uniform(-1, 1, 7) * [.3, .3, .3, .2, .2, .1, .1]))
        gp, dyn, X = segway_gp()
        ok, raw["jac_segway"] = check_derivative("segway_eq17", gp, "product", X[rng.choice(len(X), 40, False)], dyn, 7)
        oks.append(ok)
        raw["segway"].update(dict(pool.map(segway_job, jobs, chunksize=1)))
        m = raw["segway"]["gp_same"]
        res["S2"] = m["complete"]
        res["S3"] = bool(m["complete"] and m["tilt"] <= .6 and m["end_tilt"] <= .05)
        res["S4"] = bool(m["err_med"] <= .05 and m["err_max"] <= .7 and m["spearman"] > .2)
    pool.close()
    if oks:
        res["D"] = all(oks)
    figures()
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(dict(checks=res, raw=raw, seconds=time.time() - t0), f, indent=1)
    say("checks:", " ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in sorted(res.items())), f"({time.time() - t0:.0f} s)")
    say("RESULT:", "PASS" if res and all(res.values()) else "FAIL")
    return 0 if res and all(res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
