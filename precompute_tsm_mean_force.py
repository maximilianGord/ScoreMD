"""Precompute the posterior mean force E[F(x0) | x_t] as TSM target for atomistic ALDP (loss_type='tsm').

Plain TSM regresses the score at x_t onto F(x0) / (kbT alpha_t), the force of the clean frame that generated x_t. Its
expectation given x_t is the true score, but it is noisy: x0 is only known up to the posterior

    p(x0 | x_t)  ~  exp(-U(x0) / kbT) * N(x_t; alpha_t x0, sigma_t^2 std^2 I)      (x in nm, std = dataset.std),

and the stiff bond/angle forces vary strongly across it. Replacing F(x0) by its posterior mean E[F(x0) | x_t] keeps the
same expectation (the true score) and removes that noise. Since the mean force depends on x_t, it is stored together
with the noisy sample: for every training frame x0 and each of --draws draws,

    t ~ U[t_min, t_max]  with sigma(t_max) = --sigma-max (the TSM window of tsm_type=noise_cutoff),
    eps ~ N(0, I) in normalized coordinates, x_t = alpha_t x0 / std + sigma_t eps (as in training),
    mean_force = (1/K) sum_k F(x0^(k)) over a Markov chain on p(x0 | x_t),
    mean_force_dot_x = (1/K) sum_k F(x0^(k)) . (x0^(k) - centre)   (E[F . x0 | x_t], kJ/mol; the force part of the
                       temporal target of loss_type='fdual' with a bank; x centred over the observed atoms, unweighted,
                       as the training frames),

where the chain is MALA preconditioned with the local posterior precision H / kbT + alpha_t^2 / (sigma_t std)^2 I
(H: Hessian of U at x0, by finite differences of the OpenMM forces), as in evaluation/tsm_target_variance.py. It starts
at the generating frame x0, which is an exact posterior draw, so no burn-in is needed for the estimate to be unbiased;
the first quarter of the steps adapts the step size and is discarded. Forces are OpenMM forces (Reference platform,
double precision) of the system that generated the data, in kJ/(mol nm).

Output (--out, default storage/tsm_mean_force/<name>.npz) with, for N training frames and M draws:
  t (N, M), noise (N, M, 66), mean_force (N, M, 66), mean_force_dot_x (N, M), force_x0 (N, 66),
  acceptance (N, M), mc_rel_error (N, M)   (|mean of 1st half - mean of 2nd half| / |mean force|, a Monte Carlo check),
  data_sha256, and the settings. A Markdown summary is written next to it.

Train with it (only the force target of the TSM term changes; DSM is unchanged):
    python train.py ... training_schedule.losses.0.loss.loss_type=tsm \
        training_schedule.losses.0.loss.tsm_type=noise_cutoff training_schedule.losses.0.loss.tsm_sigma_max=0.1 \
        training_schedule.losses.0.loss.tsm_mean_force_bank=<path to .npz>

The dataset is given by the same Hydra overrides as for train.py (built from the dataset store in stores.py), e.g.
    python precompute_tsm_mean_force.py dataset=aldp dataset.limit_samples=50_000 dataset.validation=False \
        dataset.coarse_graining_level=none [--draws 4] [--steps 200] [--sigma-max 0.1] [--workers 16]
        [--enhanced <metad npz>] [--frames N (test on the first N frames)]
or taken from an existing run with --like-run <run dir> (its .hydra/config.yaml) instead of the overrides.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import openmm as mm
import openmm.unit as unit
from hydra_zen import instantiate
from omegaconf import OmegaConf

from scoremd.diffusion.classic.sde import VP

KJ, NM = unit.kilojoule_per_mole, unit.nanometer

_ctx = None  # one OpenMM context per worker process


def _init_worker(system_xml):
    global _ctx
    system = mm.XmlSerializer.deserialize(system_xml)
    _ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))


def energy_force(x):
    """Potential energy (kJ/mol) and force (kJ/mol/nm, flat) at x (flat, nm)."""
    _ctx.setPositions(x.reshape(-1, 3))
    st = _ctx.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(KJ), st.getForces(asNumpy=True).value_in_unit(KJ / NM).reshape(-1)


def hessian(x, eps=1e-4):
    """Hessian of U at x by central differences of the forces, (D, D), symmetrized."""
    H = np.empty((x.size, x.size))
    for j in range(x.size):
        d = np.zeros(x.size)
        d[j] = eps
        H[:, j] = -(energy_force(x + d)[1] - energy_force(x - d)[1]) / (2 * eps)
    return 0.5 * (H + H.T)


def mean_force_chain(x0, xt, alpha, s_phys, H, kbT, steps, rng, keep=None):
    """Preconditioned MALA on p(x0 | x_t), started at x0; returns the posterior means E[F | x_t], E[F . x_c | x_t]
    and diagnostics.

    x0 is the full-atom frame (flat, 66). With ``keep`` (flat indices of the coarse-grained coordinates), x_t only
    observes those coordinates, the remaining atoms are integrated out under the Boltzmann prior, and the returned
    force is the projected force F(x0)[keep] (as the CG training targets, ALDPDataset.project_forces). F . x_c uses
    the same projected force and the observed coordinates x[keep] centred by their unweighted mean (the centring of
    the training frames); it is the same function of the chain state as the force, so it needs no extra force calls.
    """
    keep = np.arange(x0.size) if keep is None else keep
    mask = np.zeros(x0.size)
    mask[keep] = 1.0

    def logp_grad(x):
        u, f = energy_force(x)
        r = np.zeros(x0.size)
        r[keep] = xt - alpha * x[keep]
        return -u / kbT - np.sum(r**2) / (2 * s_phys**2), f / kbT + alpha * r / s_phys**2, f[keep]

    P = H / kbT + np.diag(mask) * alpha**2 / s_phys**2  # local posterior precision
    w, V = np.linalg.eigh(P)
    w = np.maximum(w, 1.0 / 0.05**2)  # posterior widths <= 0.05 nm (H can have negative eigenvalues)
    L = V / np.sqrt(w)  # preconditioner C = L L^T = P^-1
    Linv = (V * np.sqrt(w)).T

    x = x0.copy()
    logp, g, f = logp_grad(x)
    def f_dot_xc(x, f):
        xk = x[keep].reshape(-1, 3)
        return float(np.dot(f, (xk - xk.mean(0)).reshape(-1)))

    h, n_adapt, accepted, forces, fx = 0.5, steps // 4, 0, [], []
    for k in range(steps):
        mean = x + 0.5 * h * (L @ (L.T @ g))
        y = mean + np.sqrt(h) * (L @ rng.standard_normal(x.size))
        logp_y, g_y, f_y = logp_grad(y)
        mean_back = y + 0.5 * h * (L @ (L.T @ g_y))
        log_q_fwd = -np.sum((Linv @ (y - mean)) ** 2) / (2 * h)
        log_q_bwd = -np.sum((Linv @ (x - mean_back)) ** 2) / (2 * h)
        accept = np.log(rng.uniform()) < logp_y - logp + log_q_bwd - log_q_fwd
        if accept:
            x, logp, g, f = y, logp_y, g_y, f_y
        if k < n_adapt:  # adapt the step size towards 60% acceptance, then freeze it
            h *= np.exp(0.05 * (float(accept) - 0.6))
        else:
            accepted += accept
            forces.append(f)
            fx.append(f_dot_xc(x, f))
    forces = np.asarray(forces)
    mean_force = forces.mean(0)
    half = len(forces) // 2
    rel = np.linalg.norm(forces[:half].mean(0) - forces[half:].mean(0)) / (np.linalg.norm(mean_force) + 1e-12)
    return mean_force, float(np.mean(fx)), accepted / (steps - n_adapt), rel


def process_frame(job):
    """All draws for one training frame. job = (index, x0 in nm, settings); seeded by (seed, index)."""
    i, x0, s = job
    keep = s["keep"]
    rng = np.random.default_rng([s["seed"], i])
    H = hessian(x0)
    f0 = energy_force(x0)[1][keep]
    x0_cg = x0[keep]
    out = {"t": [], "noise": [], "mean_force": [], "mean_force_dot_x": [], "acceptance": [], "mc_rel_error": []}
    for _ in range(s["draws"]):
        t = rng.uniform(s["t_min"], s["t_max"])
        lmc = -0.5 * t * s["beta_min"] - 0.25 * t**2 * (s["beta_max"] - s["beta_min"])
        alpha, sigma = np.exp(lmc), np.sqrt(-np.expm1(2 * lmc))
        eps = rng.standard_normal(x0_cg.size)
        xt = alpha * x0_cg + sigma * s["std"] * eps  # = std * (alpha x0 / std + sigma eps), in nm
        mf, mfx, acc, rel = mean_force_chain(x0, xt, alpha, sigma * s["std"], H, s["kbT"], s["steps"], rng, keep)
        for key, val in zip(out, (t, eps, mf, mfx, acc, rel)):
            out[key].append(val)
    return i, f0, {key: np.asarray(val) for key, val in out.items()}


def t_of_sigma(sde, sigma, t_min):
    """Smallest t with sigma_t >= sigma (bisection; sigma_t is increasing)."""
    lo, hi = t_min, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(sde.std(np.asarray(mid))) < sigma else (lo, mid)
    return 0.5 * (lo + hi)


def dataset_config(overrides):
    """Dataset config from the dataset store of stores.py with Hydra-style overrides, as train.py composes it:
    ``dataset=<name>`` picks the entry (default aldp), ``dataset.<key>=<value>`` sets its fields."""
    from hydra_zen import ZenStore

    from stores import create_dataset_store

    store = ZenStore()

    name, fields = "aldp", []
    for o in overrides:
        key, sep, value = o.partition("=")
        if not sep or not (key == "dataset" or key.startswith("dataset.")):
            raise ValueError(f"expected dataset=<name> or dataset.<key>=<value>, got {o!r}")
        if key == "dataset":
            name = value
        else:
            fields.append(f"{key[len('dataset.'):]}={value}")
    create_dataset_store(store)
    return OmegaConf.merge(OmegaConf.structured(store["dataset", name]), OmegaConf.from_dotlist(fields))


def git_commit():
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
    p.add_argument("overrides", nargs="*", help="dataset overrides as for train.py: dataset=aldp dataset.<key>=<value>")
    p.add_argument("--like-run", default=None,
                   help="instead of the overrides: run directory whose .hydra/config.yaml defines the dataset")
    p.add_argument("--sigma-max", type=float, default=0.1)
    p.add_argument("--t-min", type=float, default=1e-5, help="lower end of the training time range")
    p.add_argument("--draws", type=int, default=4, help="noise draws (t, eps) per training frame")
    p.add_argument("--steps", type=int, default=200, help="MALA steps per draw (first quarter adapts, is discarded)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=None, help="only the first N training frames (for testing)")
    p.add_argument("--out", default=None)
    p.add_argument("--enhanced", default=None, help="biased frames npz (generate_aldp_metad.py) for the force term")
    args = p.parse_args()

    if (args.like_run is None) == (not args.overrides):
        p.error("give the dataset either as overrides (dataset=aldp dataset.<key>=<value> ...) or with --like-run")
    if args.like_run is not None:
        cfg = OmegaConf.load(os.path.join(args.like_run, ".hydra", "config.yaml"))
    else:
        cfg = OmegaConf.create({"dataset": dataset_config(args.overrides)})
    level = str(cfg.dataset.get("coarse_graining_level", "")).lower()
    if level not in ("none", "remove_hydrogens"):
        raise ValueError("only atomistic ALDP or REMOVE_HYDROGENS (CG10) is supported.")
    if args.enhanced is not None:  # biased frames (generate_aldp_metad.py) for the force term, as dataset.enhanced
        cfg.dataset.enhanced = args.enhanced
    dataset = instantiate(cfg.dataset)
    train = dataset.train
    # positions of the force term: the biased frames under enhanced sampling (train.py _force_positions)
    data = np.asarray(train.data if train.force_data is None else train.force_data, dtype=np.float64)  # (N, D), nm
    full = np.asarray(dataset.force_coordinates_for(train), dtype=np.float64).reshape(len(data), -1)  # (N, 66)
    keep = (np.asarray(dataset._atoms_to_keep)[:, None] * 3 + np.arange(3)).reshape(-1)
    gap = np.abs(full[:, keep] - data).max()
    assert gap < 1e-4, f"force-term frames should equal the kept atoms of their full-atom frames (max gap {gap:.2e})"
    data_sha = hashlib.sha256(np.asarray(data, dtype=np.float32).tobytes()).hexdigest()
    n = len(data) if args.frames is None else min(args.frames, len(data))

    sde = VP()
    s = {
        "seed": args.seed, "draws": args.draws, "steps": args.steps, "std": float(dataset.std),
        "kbT": float(dataset.kbT), "t_min": args.t_min, "t_max": t_of_sigma(sde, args.sigma_max, args.t_min),
        "beta_min": 0.1, "beta_max": 20.0,  # VP() defaults, as in get_loss
    }
    enh = "_metad" if args.enhanced else ""
    name = f"aldp_{level}{enh}_sigma{args.sigma_max:g}_M{args.draws}_K{args.steps}_seed{args.seed}" + (
        f"_first{n}" if args.frames else "")
    out = args.out or os.path.join("storage", "tsm_mean_force", f"{name}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    print(f"{n} frames x {args.draws} draws, {args.steps} MALA steps, sigma <= {args.sigma_max} "
          f"(t in [{s['t_min']:g}, {s['t_max']:.5f}]), std = {s['std']:.5f} nm, {args.workers} workers", flush=True)

    t = np.empty((n, args.draws))
    noise = np.empty((n, args.draws, data.shape[1]), dtype=np.float32)
    mean_force = np.empty((n, args.draws, data.shape[1]))
    mean_force_dot_x = np.empty((n, args.draws))
    force_x0 = np.empty((n, data.shape[1]))
    acceptance = np.empty((n, args.draws))
    mc_rel_error = np.empty((n, args.draws))
    start = time.time()
    system_xml = mm.XmlSerializer.serialize(dataset._dataset.system.system)
    with Pool(args.workers, initializer=_init_worker, initargs=(system_xml,)) as pool:
        s_job = dict(s, keep=keep)
        jobs = ((i, full[i], s_job) for i in range(n))
        for done, (i, f0, r) in enumerate(pool.imap_unordered(process_frame, jobs, chunksize=8), 1):
            t[i], noise[i], mean_force[i], force_x0[i] = r["t"], r["noise"], r["mean_force"], f0
            acceptance[i], mc_rel_error[i] = r["acceptance"], r["mc_rel_error"]
            mean_force_dot_x[i] = r["mean_force_dot_x"]
            if done % 500 == 0 or done == n:
                el = time.time() - start
                print(f"  {done}/{n} frames, {el / 60:.1f} min, ETA {el / done * (n - done) / 60:.1f} min", flush=True)

    meta = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": "python " + " ".join(sys.argv), "git_commit": git_commit(), "like_run": args.like_run,
        "dataset_overrides": args.overrides,
        "sigma_max": args.sigma_max, **s, "coarse_graining_level": level, "enhanced": args.enhanced, "frames": n, "dataset_frames": len(data), "data_sha256": data_sha,
    }
    np.savez(out, t=t, noise=noise, mean_force=mean_force, mean_force_dot_x=mean_force_dot_x, force_x0=force_x0,
             acceptance=acceptance,
             mc_rel_error=mc_rel_error, data_sha256=data_sha, meta=json.dumps(meta))

    # summary: how much of the per-frame force is noise that the posterior average removes
    diff = mean_force - force_x0[:, None]
    rows = [
        ["date", meta["date"]], ["command", f"`{meta['command']}`"], ["git commit", meta["git_commit"]],
        ["dataset config from", f"`{args.like_run}`" if args.like_run else f"`{' '.join(args.overrides)}`"],
        ["frames", f"{n} of {len(data)} training frames (sha256 {data_sha[:12]}…)"],
        ["noise draws per frame", f"{args.draws}, t ~ U[{s['t_min']:g}, {s['t_max']:.5f}] (σ_t ≤ {args.sigma_max})"],
        ["MALA steps per draw", f"{args.steps} (first {args.steps // 4} adapt the step size and are discarded)"],
        ["acceptance", f"{acceptance.mean():.2f} (min {acceptance.min():.2f})"],
        ["Monte Carlo check", f"median |half 1 − half 2| / |mean force| = {np.median(mc_rel_error):.3f}"],
        ["coarse graining / enhanced", f"{level} / {args.enhanced}"],
        ["rms F(x0) per atom", f"{np.sqrt((force_x0**2).reshape(n, -1, 3).sum(-1).mean()):.0f} kJ/mol/nm"],
        ["rms mean force per atom", f"{np.sqrt((mean_force**2).reshape(n, args.draws, -1, 3).sum(-1).mean()):.0f} kJ/mol/nm"],
        ["rms (F(x0) − mean force) per atom", f"{np.sqrt((diff**2).reshape(n, args.draws, -1, 3).sum(-1).mean()):.0f} "
                                              "kJ/mol/nm (target noise removed)"],
        ["E[F · x_c | x_t]", f"mean {mean_force_dot_x.mean():.1f}, std {mean_force_dot_x.std():.1f} kJ/mol "
                             f"(virial check: the average over frames and draws should be −(D − 3) kbT = "
                             f"{-(len(keep) - 3) * s['kbT']:.1f} kJ/mol)"],
    ]
    lines = ["# TSM posterior mean-force bank", "", "| | |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    lines += ["", "## Reproduce", "", "```bash", f"pixi run {meta['command']}", "```", ""]
    with open(out[:-4] + ".md", "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))
    print(f"Saved {out} and {out[:-4]}.md ({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
