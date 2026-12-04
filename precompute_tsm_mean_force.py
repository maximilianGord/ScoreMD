"""Precompute a TSM bank of posterior mean forces E[F_ret(x0) | z_t] for (coarse-grained) ALDP.

For every training frame z0 (CG coordinates, Kabsch-aligned as in ALDPDataset) and each of M draws:

    t ~ U[t_min, t_max]  (the part of the training range with sigma_t <= sigma_max, VP SDE)
    z_t = alpha_t z0 + sigma_t * std * eps,   eps ~ N(0, I) in normalized CG coordinates

and the force target is the posterior mean of the retained-atom force,

    E[F_ret(x0) | z_t],  x0 ~ p(x0 | z_t) ∝ exp(-U(x0) / kbT) N(z_t; alpha_t M x0, (sigma_t std)^2 I),

estimated by preconditioned MALA over all 22 atoms (OpenMM forces). Only the retained atoms are restrained by the
noise; the eliminated atoms are sampled from their Boltzmann conditional. Each chain starts from the paired full-atom
frame x0 that generated z_t, which is an exact draw from p(x0 | z_t); the chain uses a fixed step size (tuned on a
separate, discarded pilot chain), so every chain state has the posterior as its marginal and the chain average is an
unbiased estimate of E[F_ret | z_t] for any chain length. Its variance is never larger than that of F_ret(x0).

Enhanced sampling (--enhanced <npz> from generate_aldp_metad.py): the frames are the biased force positions
(train.force_data), x0 ~ p_b(x0) ∝ exp(-(U + V) / kbT) with a frozen bias V(phi, psi). The paired frame is then an
exact draw from the *biased* posterior p_b(x0 | z_t) ∝ exp(-(U + V) / kbT) N(...), so the chain samples that posterior
(exact for any chain length, as above) and the states are reweighted by exp(+V(x) / kbT) (self-normalized over the
chain) to estimate the Boltzmann posterior mean E_p[F_ret(x0) | z_t] of the *unbiased* force F = -grad U. force_x0 is
the unbiased force of the paired frame (as computed by train.py).

The output is the bank format read by train.py (_attach_tsm_bank): t (N, M), noise (N, M, D), mean_force (N, M, D),
force_x0 (N, D) in kJ/(mol nm), mean_force_dot_x (N, M) = E[F_ret(x0) . (x0_ret - centre) | z_t] in kJ/mol (the force part of the
temporal target; positions relative to the unweighted centre of the retained atoms, like the centred training data), plus diagnostics and a json meta string.

Usage:
    python precompute_tsm_mean_force.py --cg-level FULL --sigma-max 0.05 --draws 4 --steps 1000 --workers 40
    python precompute_tsm_mean_force.py --cg-level FULL --sigma-max 0.05 --limit 200 --steps 50 200 1000  # convergence check
    python precompute_tsm_mean_force.py --like-run <run dir> --sigma-max 0.1  # dataset exactly as in that run's config

Next to a bank, a Markdown summary (<bank>.md) records the command, git commit, data hash and diagnostics.
"""

import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
# one BLAS thread per worker process (inherited by the spawned workers); otherwise each worker starts ~#cores threads
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

KJ_NM = None  # set in workers (openmm units)
_CTX = None
_KEEP = None
_KBT = None
_BIASED = False
BIAS_GROUP = 1  # force group of the frozen bias (generate_aldp_metad.frozen_bias_force)


def _init_worker(system_xml, keep, kbT, biased=False):
    global _CTX, _KEEP, _KBT, KJ_NM, _BIASED
    import openmm as mm
    import openmm.unit as unit

    system = mm.XmlSerializer.deserialize(system_xml)
    _CTX = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
    _KEEP = np.asarray(keep)
    _KBT = kbT
    _BIASED = biased
    KJ_NM = (unit.kilojoule_per_mole, unit.kilojoule_per_mole / unit.nanometer)


def _energy_force(x):
    _CTX.setPositions(x.reshape(-1, 3))
    st = _CTX.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(KJ_NM[0]), st.getForces(asNumpy=True).value_in_unit(KJ_NM[1]).reshape(-1)


def _energy_force_bias(x):
    """Total (U + V) energy and force, plus the bias V and its force (zero without enhanced sampling)."""
    u, f = _energy_force(x)
    if not _BIASED:
        return u, f, 0.0, np.zeros_like(f)
    st = _CTX.getState(getEnergy=True, getForces=True, groups={BIAS_GROUP})
    return u, f, st.getPotentialEnergy().value_in_unit(KJ_NM[0]), st.getForces(asNumpy=True).value_in_unit(KJ_NM[1]).reshape(-1)


def _hessian(x, eps=1e-4):
    dim = x.size
    H = np.empty((dim, dim))
    for j in range(dim):
        p, m = x.copy(), x.copy()
        p[j] += eps
        m[j] -= eps
        H[:, j] = -(_energy_force(p)[1] - _energy_force(m)[1]) / (2 * eps)
    return 0.5 * (H + H.T)


def _mala(x0, xt, obs, alpha, s_phys, H, steps, rng, h=None, adapt=False, max_width=0.05):
    """Preconditioned MALA on p(x0 | z_t). Returns (sum of F_obs over states, sum of F_obs^2, acceptance, h, n,
    sum of F_obs . x_obs over states, Monte Carlo check |mean of 1st half - mean of 2nd half| / |mean|).

    With a frozen bias (_BIASED), the chain samples p_b(x0 | z_t) ∝ exp(-(U + V)/kbT) N(...) and the returned sums are
    n times the self-normalized exp(+V/kbT)-weighted moments of the unbiased force, i.e. s1 / n estimates E_p[F_obs | z_t].
    """
    kbT = _KBT
    mask = np.zeros(x0.size)
    mask[obs] = 1.0
    P = H / kbT + np.diag(mask * alpha**2 / s_phys**2)
    w, V = np.linalg.eigh(0.5 * (P + P.T))
    w = np.maximum(w, 1.0 / max_width**2)
    L = V / np.sqrt(w)
    Linv = (V * np.sqrt(w)).T

    def logp_grad(x):
        u, f, v, f_v = _energy_force_bias(x)  # u, f include the bias (if any); f - f_v is the unbiased force
        r = xt - alpha * x[obs]
        g = f / kbT
        g[obs] += alpha * r / s_phys**2
        # F_obs . (x_obs - centre): positions relative to the unweighted centre of the retained atoms, as the
        # training data (centred) and the model (CenterMolecule); the chain's free centre of mass would only add a
        # zero-mean net-force x centre term
        x_obs = x[obs].reshape(-1, 3)
        fx = np.sum((f - f_v)[obs].reshape(-1, 3) * (x_obs - x_obs.mean(axis=0)))
        return -u / kbT - np.sum(r**2) / (2 * s_phys**2), g, ((f - f_v)[obs], v, fx)

    x = x0.copy()
    logp, g, f = logp_grad(x)
    h = 0.5 if h is None else h
    states = [f]  # include the exact starting draw
    n, acc = 1, 0
    for _ in range(steps):
        mean = x + 0.5 * h * (L @ (L.T @ g))
        y = mean + np.sqrt(h) * (L @ rng.standard_normal(x.size))
        logp_y, g_y, f_y = logp_grad(y)
        mean_back = y + 0.5 * h * (L @ (L.T @ g_y))
        log_q_fwd = -np.sum((Linv @ (y - mean)) ** 2) / (2 * h)
        log_q_bwd = -np.sum((Linv @ (x - mean_back)) ** 2) / (2 * h)
        accept = np.log(rng.uniform()) < logp_y - logp + log_q_bwd - log_q_fwd
        if accept:
            x, logp, g, f = y, logp_y, g_y, f_y
        acc += accept
        if adapt:
            h *= np.exp(0.05 * ((1.0 if accept else 0.0) - 0.6))
        else:
            states.append(f)
            n += 1
    forces = np.stack([s[0] for s in states])
    log_w = np.array([s[1] for s in states]) / kbT  # all zero without bias -> plain chain average
    w = np.exp(log_w - log_w.max())
    w = w / w.sum()
    s1, s2 = n * (w @ forces), n * (w @ forces**2)
    # F_obs . (x_obs - centre) of each state: its posterior mean E[F . x0 | z_t] (x0 centred like the training data)
    # is the force part of the temporal (d/dt log p_t) target, which needs E[s0 . x0 | x_t] besides E[s0 | x_t]
    s_fx = n * (w @ np.array([s[2] for s in states]))
    # Monte Carlo check: weighted mean force of the first vs the second half of the chain, relative to the mean
    half = len(states) // 2
    if half > 0:
        m1 = w[:half] @ forces[:half] / max(w[:half].sum(), 1e-300)
        m2 = w[half:] @ forces[half:] / max(w[half:].sum(), 1e-300)
        mc_rel = float(np.linalg.norm(m1 - m2) / (np.linalg.norm(s1 / n) + 1e-12))
    else:
        mc_rel = np.nan
    return s1, s2, acc / max(steps, 1), h, n, s_fx, mc_rel


def _process_frame(args):
    """One frame: Hessian once, then M draws, each with a pilot (discarded) and fixed-h chains of several lengths."""
    idx, x_full, ts, eps, alphas, sigmas, std, steps_list, pilot, seed = args
    rng = np.random.default_rng([seed, idx])
    obs = (3 * _KEEP[:, None] + np.arange(3)).reshape(-1)
    x_full = np.asarray(x_full, dtype=np.float64)
    _, f_tot, _, f_v = _energy_force_bias(x_full)
    f0 = f_tot - f_v  # unbiased force of the paired frame
    H = _hessian(x_full)
    z0 = x_full[obs]
    M = len(ts)
    out_mean = np.empty((len(steps_list), M, obs.size))
    out_var = np.empty((len(steps_list), M))
    out_acc = np.empty((len(steps_list), M))
    out_fx = np.empty((len(steps_list), M))
    out_rel = np.empty((len(steps_list), M))
    for m in range(M):
        s_phys = sigmas[m] * std
        xt = alphas[m] * z0 + s_phys * eps[m]
        _, _, _, h, _, _, _ = _mala(x_full, xt, obs, alphas[m], s_phys, H, pilot, rng, adapt=True)
        for k, steps in enumerate(steps_list):
            s1, s2, acc, _, n, s_fx, rel = _mala(x_full, xt, obs, alphas[m], s_phys, H, steps, rng, h=h)
            mean = s1 / n
            out_mean[k, m] = mean
            out_var[k, m] = np.sum(s2 / n - mean**2)  # tr Var of single-state F_obs along the chain
            out_acc[k, m] = acc
            out_fx[k, m] = s_fx / n
            out_rel[k, m] = rel
    return idx, f0[obs], out_mean, out_var, out_acc, out_fx, out_rel


def vp_t_of_sigma(sigma, beta_min=0.1, beta_max=20.0):
    """Inverse of the VP std: solve 1 - exp(2 lmc(t)) = sigma^2 with lmc(t) = -t b0/2 - t^2 (b1 - b0)/4."""
    c = -0.5 * np.log(1.0 - sigma**2)  # = t b0/2 + t^2 (b1 - b0)/4
    a, b = 0.25 * (beta_max - beta_min), 0.5 * beta_min
    return (-b + np.sqrt(b * b + 4 * a * c)) / (2 * a)


def vp_alpha_sigma(t, beta_min=0.1, beta_max=20.0):
    lmc = -0.5 * t * beta_min - 0.25 * t**2 * (beta_max - beta_min)
    return np.exp(lmc), np.sqrt(1.0 - np.exp(2 * lmc))


def git_commit():
    """Short HEAD sha, marked if this script differs from the commit."""
    try:
        root = os.path.dirname(os.path.abspath(__file__))
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", os.path.basename(__file__)], cwd=root,
                                        text=True).strip()
        return sha + (f" ({os.path.basename(__file__)} not committed)" if dirty else "")
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--like-run", default=None, help="run directory whose .hydra/config.yaml defines the dataset "
                   "(overrides --cg-level, --limit-samples, --dataset-seed)")
    p.add_argument("--cg-level", default="FULL")
    p.add_argument("--limit-samples", type=int, default=50_000, help="dataset.limit_samples of the training run")
    p.add_argument("--dataset-seed", type=int, default=0)
    p.add_argument("--sigma-max", type=float, required=True, help="tsm_sigma_max (normalized VP std)")
    p.add_argument("--t-min", type=float, default=1e-5, help="lower end of the training loss range")
    p.add_argument("--draws", type=int, default=4, help="M noisy samples per frame")
    p.add_argument("--steps", type=int, nargs="+", default=[1000],
                   help="MALA chain length(s); with several, the bank uses the last, the others are diagnostics")
    p.add_argument("--pilot", type=int, default=200, help="discarded step-size adaptation steps per draw")
    p.add_argument("--limit", type=int, default=None, help="only the first N frames (convergence check, no bank)")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--enhanced", default=None, help="biased frames (generate_aldp_metad.py aldp_metad.npz), as "
                   "dataset.enhanced of the training run; the bank is then computed for train.force_data")
    p.add_argument("--bias-grid", default=None, help="frozen bias grid (default: bias.npz next to --enhanced)")
    args = p.parse_args()

    import openmm as mm
    from scoremd.data.dataset.aldp import ALDPDataset
    from scoremd.utils.file import get_persistent_storage

    if args.like_run is not None:  # the dataset exactly as configured for that training run
        from hydra_zen import instantiate
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(os.path.join(args.like_run, ".hydra", "config.yaml"))
        if args.enhanced is not None:
            cfg.dataset.enhanced = args.enhanced
        elif cfg.dataset.get("enhanced") is not None:
            args.enhanced = str(cfg.dataset.enhanced)
        ds = instantiate(cfg.dataset)
        if not isinstance(ds, ALDPDataset):
            raise ValueError(f"--like-run {args.like_run}: dataset is {type(ds).__name__}, not ALDPDataset")
        level = cfg.dataset.get("coarse_graining_level", "NONE")
        args.cg_level = str(getattr(level, "name", level)).split(".")[-1].upper()
        args.limit_samples = cfg.dataset.get("limit_samples")
        args.dataset_seed = cfg.dataset.get("seed", 0)
    else:
        ds = ALDPDataset(args.cg_level, limit_samples=args.limit_samples, validation=False, seed=args.dataset_seed,
                         enhanced=args.enhanced)
    # the bank belongs to the positions of the force term: the biased frames under enhanced sampling
    train = np.asarray(ds.train.data if args.enhanced is None else ds.train.force_data, dtype=np.float64)
    full = np.asarray(ds._train_force_coordinates, dtype=np.float64)
    keep = np.asarray(ds._atoms_to_keep)
    std, kbT = float(ds.std), float(ds.kbT)
    obs = (3 * keep[:, None] + np.arange(3)).reshape(-1)
    err = np.abs(full[:, obs] - train).max()
    if err > 1e-5:
        raise RuntimeError(f"Aligned full-atom frames do not match the CG training data (max err {err:.2e} nm).")
    data_sha = hashlib.sha256(np.asarray(train, dtype=np.float32).tobytes()).hexdigest()
    N = len(train) if args.limit is None else min(args.limit, len(train))
    D = train.shape[1]

    # resolve and create the output location before the (long) computation, so saving cannot fail at the end
    if args.out is None:
        if args.limit is not None:
            args.out = f"tsm_mean_force_check_{args.cg_level.lower()}_sigma{args.sigma_max:g}_N{N}.npz"
        else:
            args.out = os.path.join(get_persistent_storage(), "tsm_mean_force",
                                    f"aldp_{args.cg_level.lower()}{'_metad' if args.enhanced else ''}_sigma{args.sigma_max:g}_M{args.draws}_"
                                    f"K{args.steps[-1]}_seed{args.seed}.npz")
    if not args.out.endswith(".npz"):
        raise ValueError(f"--out must end in .npz, got {args.out}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".write_test", "w"):
        pass
    os.remove(args.out + ".write_test")

    t_max = float(vp_t_of_sigma(args.sigma_max))
    rng = np.random.default_rng(args.seed)
    ts = rng.uniform(args.t_min, t_max, size=(N, args.draws))
    noise = rng.standard_normal((N, args.draws, D))
    alphas, sigmas = vp_alpha_sigma(ts)
    print(f"{args.cg_level}: {N} frames x {args.draws} draws, D={D}, std={std:.5f} nm, kbT={kbT:.4f}, "
          f"sigma<={args.sigma_max} -> t in [{args.t_min}, {t_max:.6f}], steps={args.steps}, pilot={args.pilot}",
          flush=True)

    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(ds._dataset.system.system))
    if args.enhanced is not None:
        from generate_aldp_metad import frozen_bias_force

        if args.bias_grid is None:
            args.bias_grid = os.path.join(os.path.dirname(os.path.abspath(args.enhanced)), "bias.npz")
        if any(f.getForceGroup() == BIAS_GROUP for f in system.getForces()):
            raise RuntimeError(f"force group {BIAS_GROUP} of the bias is already used by the ALDP system")
        system.addForce(frozen_bias_force(args.bias_grid))
        # check: the frozen bias reproduces V stored with the biased frames (dihedrals are rotation invariant)
        sel = np.load(args.enhanced)
        kj_mol = __import__("openmm.unit", fromlist=["unit"]).kilojoule_per_mole
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
        for k in range(0, len(sel["bias"]), max(1, len(sel["bias"]) // 5)):
            ctx.setPositions(np.asarray(sel["xyz"][k], dtype=np.float64))
            v = ctx.getState(getEnergy=True, groups={BIAS_GROUP}).getPotentialEnergy().value_in_unit(
                kj_mol)
            if abs(v - sel["bias"][k]) > 1e-2:
                raise RuntimeError(f"bias grid {args.bias_grid} gives V={v:.4f}, frame {k} stores {sel['bias'][k]:.4f}")
        del ctx, sel
    system_xml = mm.XmlSerializer.serialize(system)
    jobs = [(i, full[i], ts[i], noise[i], alphas[i], sigmas[i], std, args.steps, args.pilot, args.seed) for i in range(N)]
    S = len(args.steps)
    force_x0 = np.empty((N, D))
    mean_force = np.empty((S, N, args.draws, D))
    chain_var = np.empty((S, N, args.draws))
    acc = np.empty((S, N, args.draws))
    mean_fx = np.empty((S, N, args.draws))
    mc_rel = np.empty((S, N, args.draws))
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, _init_worker, (system_xml, keep, kbT, args.enhanced is not None)) as pool:
        for done, (i, f0, m, v, a, fx, r) in enumerate(pool.imap_unordered(_process_frame, jobs, chunksize=4), 1):
            force_x0[i], mean_force[:, i], chain_var[:, i], acc[:, i], mean_fx[:, i], mc_rel[:, i] = f0, m, v, a, fx, r
            if done % max(1, N // 50) == 0 or done == N:
                el = time.time() - t0
                print(f"  {done}/{N} frames, {el / 60:.1f} min elapsed, ~{el / done * (N - done) / 60:.1f} min left",
                      flush=True)

    # diagnostics: how much of the single-frame target noise the chain average removes
    single = chain_var.mean(axis=(1, 2))  # tr Var[F_obs | z_t] (posterior), averaged
    for k, steps in enumerate(args.steps):
        removed = np.mean(np.sum((mean_force[k] - force_x0[:, None]) ** 2, -1))
        print(f"steps={steps:5d}: acceptance {acc[k].mean():.3f}, posterior tr Var[F_ret|z_t] ~ {single[k]:.4g}, "
              f"E|mean - F(x0)|^2 = {removed:.4g}, E|F(x0)|^2 = {np.mean(np.sum(force_x0**2, -1)):.4g} (kJ/mol/nm)^2, "
              f"median MC half-split error {np.nanmedian(mc_rel[k]):.3f}",
              flush=True)

    meta = dict(
        date=datetime.datetime.now().isoformat(timespec="seconds"), command="python " + " ".join(sys.argv),
        git_commit=git_commit(), like_run=args.like_run, dataset_frames=int(len(train)), data_sha256=data_sha,
        frames=int(N), dataset=f"aldp_{args.cg_level}", limit_samples=args.limit_samples, dataset_seed=args.dataset_seed,
        sigma_max=args.sigma_max, t_min=args.t_min, t_max=t_max, draws=args.draws, steps=args.steps[-1],
        steps_list=args.steps, pilot=args.pilot, seed=args.seed, std=std, kbT=kbT, sde="VP(0.1, 20)",
        sampler="preconditioned MALA from the paired full-atom frame, fixed step size, start state included",
        enhanced=args.enhanced, bias_grid=args.bias_grid,
        reweighting="chain on p_b(x0|z_t), states weighted by exp(V/kbT)" if args.enhanced else None,
    )
    tmp_out = args.out[: -len(".npz")] + ".partial.npz"  # written first, then renamed: readers never see a half file
    np.savez(
        tmp_out, meta=json.dumps(meta), t=ts.astype(np.float32), noise=noise.astype(np.float32),
        mean_force=mean_force[-1].astype(np.float32), force_x0=force_x0.astype(np.float32),
        mean_force_all_steps=mean_force.astype(np.float32), chain_var=chain_var.astype(np.float32),
        acceptance=acc.astype(np.float32),
        mean_force_dot_x=mean_fx[-1].astype(np.float64),  # E[F_ret . (x0_ret - centre) | z_t] in kJ/mol
        mc_rel_error=mc_rel[-1].astype(np.float32), mc_rel_error_all_steps=mc_rel.astype(np.float32),
        data_sha256=data_sha,
    )
    os.replace(tmp_out, args.out)

    # Markdown summary next to the bank: how much of the per-frame force noise the posterior average removes
    mf, diff = mean_force[-1], mean_force[-1] - force_x0[:, None]
    rms = lambda a: np.sqrt((a**2).reshape(*a.shape[:-1], -1, 3).sum(-1).mean())  # noqa: E731
    rows = [
        ["date", meta["date"]], ["command", f"`{meta['command']}`"], ["git commit", meta["git_commit"]],
        ["dataset", f"aldp {args.cg_level}" + (f" (config from `{args.like_run}`)" if args.like_run else
                                                f", limit_samples={args.limit_samples}, seed={args.dataset_seed}")],
        ["frames", f"{N} of {len(train)} training frames (sha256 {data_sha[:12]}…)"],
        ["noise draws per frame", f"{args.draws}, t ~ U[{args.t_min:g}, {t_max:.5f}] (σ_t ≤ {args.sigma_max})"],
        ["MALA steps per draw", f"{args.steps} after a discarded pilot of {args.pilot} (step-size adaptation)"],
        ["acceptance", f"{acc[-1].mean():.2f} (min {acc[-1].min():.2f})"],
        ["Monte Carlo check", f"median |half 1 − half 2| / |mean force| = {np.nanmedian(mc_rel[-1]):.3f}"],
        ["enhanced sampling", f"{args.enhanced} (bias grid {args.bias_grid}, states reweighted by exp(V/kbT))"
                              if args.enhanced else "no"],
        ["rms F(x0) per atom", f"{rms(force_x0):.0f} kJ/mol/nm"],
        ["rms mean force per atom", f"{rms(mf):.0f} kJ/mol/nm"],
        ["rms (F(x0) − mean force) per atom", f"{rms(diff):.0f} kJ/mol/nm (target noise removed)"],
        ["E[F · x_c | z_t]", f"mean {mean_fx[-1].mean():.1f}, std {mean_fx[-1].std():.1f} kJ/mol "
                             f"(virial check: the average over frames and draws should be −(D − 3) kbT = "
                             f"{-(D - 3) * kbT:.1f} kJ/mol)"],
    ]
    lines = ["# TSM posterior mean-force bank", "", "| | |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    lines += ["", "## Reproduce", "", "```bash", f"pixi run {meta['command']}", "```", ""]
    with open(args.out[: -len(".npz")] + ".md", "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))
    print(f"Saved {args.out} and {args.out[:-len('.npz')]}.md ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
