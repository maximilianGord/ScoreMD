"""Atomistic force labels for the protein-only "Arch from the Stones" chignolin frames by re-solvation.

The xtc frames contain only the protein, but its forces depend on the solvent. For every frame the solvent is
re-sampled from its equilibrium distribution given the protein, and the force is evaluated once:
  1. the protein frame is placed (by translation) onto the protein of the solvated starting box of run1 (t = 0); waters
     overlapping the protein are removed and re-inserted at random free positions, ions likewise, so the system keeps
     the composition of the original runs (166 protein atoms, 1907 TIP3P, 2 Na+) and the validated topology applies;
  2. with the protein frozen, the solvent is energy-minimized and equilibrated (NVT, V-rescale, 340 K) for --eq-ps;
  3. the forces of all atoms are evaluated once with the validated setup (setup/rebuilt.tpr: CHARMM22*, PME,
     h-bond constraints, exactly the energies of the original tpr) via gmx mdrun -rerun; protein forces are kept.
Protein + solvent is then a sample of the joint equilibrium distribution, and the residue sum of the protein forces is
an unbiased sample of the C-alpha mean force (valid with the rigid X-H bonds).

Runs (in this order): control (frame 0 of run1, whose original solvent is known, re-solvated --control-seeds times),
convergence (--convergence-frames frames, forces at 0 and every 5 ps up to the largest --convergence-eq-ps), and
the labels of --n-frames random frames of chignolin_arch_ca.h5 at --eq-ps. With --frames (npy of h5 frame indices, e.g.
train_frames_50k.npy = the training frames of dataset=chignolin with dataset.limit_samples=50000) only those frames are
labelled and control/convergence are skipped. Labels are checkpointed to --out/checkpoint.npz every --checkpoint
frames; a restarted run resumes from it.

Outputs in --out: frames.npy (indices into chignolin_arch_ca.h5), xyz.npy (N, 166, 3) the protein frames (nm),
forces.npy (N, 166, 3) and forces_sum.npy (N, 10, 3) in kJ/(mol nm), convergence.npz, control.npz, meta.json.
GROMACS (gmx) must be on PATH or in ~/.pixi/bin.

Usage: python label_chignolin_arch_forces.py [--n-frames 3000] [--eq-ps 20] [--workers 7] [--ntomp 8]
       python label_chignolin_arch_forces.py --frames storage/chignolin_arch/train_frames_50k.npy --eq-ps 5 \
           --out storage/chignolin_arch/forces_50k
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing import Pool

import mdtraj as md
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

log = logging.getLogger("label_chignolin_arch_forces")
ROOT = "storage/chignolin_arch"
SETUP = os.path.join(ROOT, "setup")
GMX = shutil.which("gmx") or os.path.expanduser("~/.pixi/bin/gmx")
N_PROT = 166
MDP_COMMON = """cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
vdw-modifier = Potential-shift
rvdw = 1.0
DispCorr = EnerPres
fourierspacing = 0.125
pme-order = 4
constraints = none
freezegrps = Protein
freezedim = Y Y Y
"""
EM_MDP = MDP_COMMON + "integrator = steep\nnsteps = 5000\nemtol = 500\nemstep = 0.01\n"
NVT_MDP = MDP_COMMON + """integrator = md
dt = 0.002
nsteps = {nsteps}
nstxout = {nstxout}
nstvout = 0
nstfout = 0
nstenergy = 0
nstlog = 0
tcoupl = V-rescale
tc-grps = System
tau-t = 0.1
ref-t = 340
pcoupl = No
gen-vel = yes
gen-temp = 340
gen-seed = {seed}
comm-mode = None
"""


def read_template():
    lines = open(os.path.join(SETUP, "start_run1.gro")).read().splitlines()
    n = int(lines[1])
    atoms = lines[2 : 2 + n]
    xyz = np.array([[float(a[20:28]), float(a[28:36]), float(a[36:44])] for a in atoms])
    box = float(lines[2 + n].split()[0])
    resname = np.array([a[5:10].strip() for a in atoms])
    return lines[0], atoms, xyz, box, resname


TITLE, ATOMS, TEMPLATE, BOX, RESNAME = read_template()
WATERS = np.flatnonzero(RESNAME == "SOL").reshape(-1, 3)  # (1907, 3): OW, HW1, HW2
IONS = np.flatnonzero(RESNAME == "NA")
WATER_SHAPE = TEMPLATE[WATERS[0]] - TEMPLATE[WATERS[0][0]]


def build_system(protein, rng, clash=0.25, gap=0.23, batch=4096):
    """Template solvent around the new protein frame, same composition; returns coordinates and #moved molecules."""
    x = TEMPLATE.copy()
    x[:N_PROT] = protein + (TEMPLATE[:N_PROT].mean(0) - protein.mean(0))
    prot_tree = cKDTree(np.mod(x[:N_PROT], BOX), boxsize=BOX)
    near = lambda pts, tree, r: np.isfinite(tree.query(np.mod(pts, BOX), distance_upper_bound=r)[0])  # noqa: E731
    moved = [w for w in WATERS if near(x[w], prot_tree, clash).any()]
    moved += [np.array([i]) for i in IONS if near(x[[i]], prot_tree, clash + 0.1).any()]
    present = np.ones(len(x), bool)
    for m in moved:
        present[m] = False
    for m in moved:
        tree = cKDTree(np.mod(x[present], BOX), boxsize=BOX)
        for _ in range(1000):
            centres = rng.uniform(0, BOX, (batch, 1, 3))
            shapes = np.einsum("bij,aj->bai", Rotation.random(batch, random_state=rng).as_matrix(), WATER_SHAPE)
            cand = centres + (shapes if len(m) == 3 else 0.0)
            ok = ~near(cand.reshape(-1, 3), tree, gap).reshape(batch, -1).any(1)
            if ok.any():
                x[m] = cand[np.argmax(ok)][: len(m)]
                present[m] = True
                break
        else:
            raise RuntimeError("could not re-insert a solvent molecule")
    return x, len(moved)


def write_gro(path, x):
    with open(path, "w") as fh:
        fh.write(f"{TITLE}\n{len(x)}\n")
        for a, (px, py, pz) in zip(ATOMS, x):
            fh.write(f"{a[:20]}{px:8.3f}{py:8.3f}{pz:8.3f}\n")
        fh.write(f"{BOX:10.5f}{BOX:10.5f}{BOX:10.5f}\n")


def gmx(args, cwd, stdin=None):
    r = subprocess.run([GMX, *args], cwd=cwd, input=stdin, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gmx {args[0]} failed (return code {r.returncode}):\n{r.stderr[-2000:]}")


def protein_forces(trr, cwd, ntomp):
    """Rerun with the validated setup; returns (n_frames, 166, 3) protein forces in kJ/(mol nm)."""
    rebuilt = os.path.abspath(os.path.join(SETUP, "rebuilt.tpr"))
    gmx(["mdrun", "-s", rebuilt, "-rerun", trr, "-deffnm", "rerun", "-nb", "cpu", "-pme", "cpu", "-ntmpi", "1",
         "-ntomp", str(ntomp)], cwd)
    gmx(["traj", "-f", "rerun.trr", "-s", rebuilt, "-of", "f.xvg", "-xvg", "none"], cwd, stdin="Protein\n")
    data = np.loadtxt(os.path.join(cwd, "f.xvg"), ndmin=2)
    return data[:, 1:].reshape(len(data), N_PROT, 3)


def label(job, attempts=3):
    """label_once with up to `attempts` fresh solvent placements; returns forces None (and logs) if all fail."""
    for a in range(attempts):
        try:
            return label_once(job, a)
        except Exception as e:  # noqa: BLE001 - a GROMACS crash on one frame must not stop the run
            log.warning(f"frame {job[0]} attempt {a + 1}/{attempts} failed: {str(e)[:300]}")
    return job[0], None, 0, 0.0


def label_once(job, attempt=0):
    """One frame: build, minimize and equilibrate the solvent, return protein forces at the requested times (ps)."""
    key, protein, seed, times_ps, ntomp, tmp = job
    seed = seed + 1_000_003 * attempt
    rng = np.random.default_rng(seed)
    cwd = tempfile.mkdtemp(dir=tmp)
    t0 = time.time()
    try:
        x, n_moved = build_system(protein, rng)
        write_gro(os.path.join(cwd, "start.gro"), x)
        top = os.path.abspath(os.path.join(SETUP, "topol.top"))
        open(os.path.join(cwd, "em.mdp"), "w").write(EM_MDP)
        gmx(["grompp", "-f", "em.mdp", "-c", "start.gro", "-p", top, "-o", "em.tpr", "-maxwarn", "5"], cwd)
        gmx(["mdrun", "-s", "em.tpr", "-deffnm", "em", "-nb", "cpu", "-pme", "cpu", "-ntmpi", "1", "-ntomp", str(ntomp)], cwd)
        out = []
        if 0 in times_ps:
            out.append(protein_forces("em.gro", cwd, ntomp)[0])
        later = sorted(t for t in times_ps if t > 0)
        if later:
            step = int(round(np.gcd.reduce([int(round(t * 1000)) for t in later]) / 2))  # ps -> steps of 2 fs
            nsteps = int(round(later[-1] / 0.002))
            open(os.path.join(cwd, "nvt.mdp"), "w").write(NVT_MDP.format(nsteps=nsteps, nstxout=step, seed=seed % 2**31))
            gmx(["grompp", "-f", "nvt.mdp", "-c", "em.gro", "-p", top, "-o", "nvt.tpr", "-maxwarn", "5"], cwd)
            gmx(["mdrun", "-s", "nvt.tpr", "-deffnm", "nvt", "-nb", "cpu", "-pme", "cpu", "-ntmpi", "1", "-ntomp", str(ntomp)], cwd)
            f = protein_forces("nvt.trr", cwd, ntomp)  # frames at 0, step, 2 step, ... (2 fs units)
            saved = np.arange(len(f)) * step * 0.002
            out += [f[int(np.argmin(np.abs(saved - t)))] for t in later]
        return key, np.stack(out).astype(np.float32), n_moved, time.time() - t0
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


def residue_sum(forces, residue):
    return np.stack([forces[..., residue == r, :].sum(-2) for r in range(residue.max() + 1)], axis=-2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-frames", type=int, default=3000)
    parser.add_argument("--eq-ps", type=float, default=20.0)
    parser.add_argument("--convergence-frames", type=int, default=50)
    parser.add_argument("--convergence-eq-ps", default="0,5,10,20,40")
    parser.add_argument("--control-seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--ntomp", type=int, default=8)
    parser.add_argument("--h5-stride", type=int, default=6, help="as in prepare_chignolin_arch.py")
    parser.add_argument("--out", default=os.path.join(ROOT, "forces_poc"))
    parser.add_argument("--frames", default=None, help="npy of h5 frame indices to label (skips control/convergence)")
    parser.add_argument("--checkpoint", type=int, default=500)
    parser.add_argument("--tmp", default=None, help="scratch directory for the per-frame GROMACS runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.makedirs(args.out, exist_ok=True)
    tmp = args.tmp or tempfile.mkdtemp(prefix="arch_forces_")
    os.makedirs(tmp, exist_ok=True)

    full = np.load(os.path.join(ROOT, "full/xyz.npy"), mmap_mode="r")
    ids = np.load(os.path.join(ROOT, "full/ids.npy"))
    h5_rows = np.flatnonzero(ids[:, 1] % args.h5_stride == 0)  # row of full/xyz.npy for every frame of the h5 file
    residue = np.array([a.residue.index for a in md.load(os.path.join(ROOT, "cln025_arch.pdb")).topology.atoms])
    rng = np.random.default_rng(0)
    pool = Pool(args.workers)
    meta = {"eq_ps": args.eq_ps, "gmx": GMX, "setup": SETUP, "units": "kJ/(mol nm)",
            "method": "re-solvation of the protein frame, solvent minimized + NVT 340 K with frozen protein, one force "
                      "evaluation with setup/rebuilt.tpr (validated against the original tpr)"}

    if args.frames is None:
        frames = checks(args, full, h5_rows, residue, rng, pool, tmp, meta)
    else:
        frames = np.sort(np.load(args.frames))
        meta["frames_file"] = args.frames

    # labels (checkpointed)
    ckpt = os.path.join(args.out, "checkpoint.npz")
    forces, moved, secs, failed = {}, [], [], []
    if os.path.exists(ckpt):
        c = np.load(ckpt)
        forces = dict(zip(c["frames"].tolist(), c["forces"]))
        moved, secs = c["moved"].tolist(), c["secs"].tolist()
        log.info(f"resuming: {len(forces)} frames from {ckpt}")
    todo = [int(i) for i in frames if int(i) not in forces]  # frames that failed before are retried
    jobs = [(i, np.asarray(full[h5_rows[i]], np.float64), 10_000 + i, [args.eq_ps], args.ntomp, tmp) for i in todo]
    t0 = time.time()
    for k, (key, f, n_moved, sec) in enumerate(pool.imap_unordered(label, jobs)):
        if f is None:
            failed.append(key)
            log.warning(f"frame {key} failed {len(failed)} times in total so far; stored as NaN")
            continue
        forces[key] = f[0]
        moved.append(n_moved)
        secs.append(sec)
        if (k + 1) % 100 == 0:
            rate = (time.time() - t0) / (k + 1)
            log.info(f"{len(forces)}/{len(frames)} frames, {rate:.2f} s per frame (wall), "
                     f"eta {(len(jobs) - k - 1) * rate / 3600:.1f} h")
        if (k + 1) % args.checkpoint == 0:
            keys = list(forces)
            np.savez(ckpt + ".part.npz", frames=np.array(keys), forces=np.stack([forces[i] for i in keys]),
                     moved=np.array(moved), secs=np.array(secs))
            os.replace(ckpt + ".part.npz", ckpt)
    nan = np.full((N_PROT, 3), np.nan, np.float32)
    f = np.stack([forces.get(int(i), nan) for i in frames])
    np.save(os.path.join(args.out, "frames.npy"), frames)
    np.save(os.path.join(args.out, "xyz.npy"), np.stack([np.asarray(full[h5_rows[i]], np.float32) for i in frames]))
    np.save(os.path.join(args.out, "forces.npy"), f)
    np.save(os.path.join(args.out, "forces_sum.npy"), residue_sum(f, residue).astype(np.float32))
    meta["labels"] = {"frames": int(len(frames)), "failed_frames (NaN)": [int(i) for i in failed], "moved_molecules_mean": float(np.mean(moved)),
                      "seconds_per_frame_worker": float(np.mean(secs)), "wall_seconds_last_session": float(time.time() - t0),
                      "workers": args.workers, "ntomp": args.ntomp}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    log.info(f"done: {meta['labels']}")
    pool.close()
    shutil.rmtree(tmp, ignore_errors=True)


def checks(args, full, h5_rows, residue, rng, pool, tmp, meta):
    """Control and convergence runs; returns the --n-frames random frames to label."""
    # control: frame 0 of run1 is the protein of start_run1.gro, whose original solvent is known
    gold = protein_forces(os.path.abspath(os.path.join(SETUP, "start_run1.gro")), tempfile.mkdtemp(dir=tmp), args.ntomp)[0]
    jobs = [(s, np.asarray(full[0], np.float64), 1000 + s, [args.eq_ps], args.ntomp, tmp) for s in range(args.control_seeds)]
    ctrl = sorted(pool.map(label, jobs))
    ctrl_f = np.stack([c[1][0] for c in ctrl])
    np.savez(os.path.join(args.out, "control.npz"), original_solvent=gold, resolvated=ctrl_f,
             original_sum=residue_sum(gold, residue), resolvated_sum=residue_sum(ctrl_f, residue))
    s_gold, s_res = residue_sum(gold, residue), residue_sum(ctrl_f, residue)
    z = (s_gold - s_res.mean(0)) / s_res.std(0, ddof=1)
    meta["control"] = {"seeds": args.control_seeds, "residue_sum_label_std": float(s_res.std(0, ddof=1).mean()),
                       "original_vs_resolvated_z_rms": float(np.sqrt((z**2).mean()))}
    log.info(f"control: {meta['control']}")

    # convergence of the labels with the equilibration length
    times = [float(t) for t in args.convergence_eq_ps.split(",")]
    conv_idx = rng.choice(len(h5_rows), args.convergence_frames, replace=False)
    jobs = [(int(i), np.asarray(full[h5_rows[i]], np.float64), 2000 + k, times, args.ntomp, tmp) for k, i in enumerate(conv_idx)]
    conv = sorted(pool.map(label, jobs))
    conv_f = np.stack([c[1] for c in conv])  # (frames, times, 166, 3)
    np.savez(os.path.join(args.out, "convergence.npz"), frames=np.array([c[0] for c in conv]), times_ps=np.array(times),
             forces=conv_f, forces_sum=residue_sum(conv_f, residue))
    s = residue_sum(conv_f, residue)
    meta["convergence"] = {f"{t:g} ps": {"rms_label": float(np.sqrt((s[:, k] ** 2).mean())),
                                         "rms_change_to_longest": float(np.sqrt(((s[:, k] - s[:, -1]) ** 2).mean()))}
                           for k, t in enumerate(times)}
    log.info(f"convergence: {json.dumps(meta['convergence'])}")

    rest = np.setdiff1d(np.arange(len(h5_rows)), conv_idx)
    return np.sort(rng.choice(rest, args.n_frames, replace=False))


if __name__ == "__main__":
    main()
