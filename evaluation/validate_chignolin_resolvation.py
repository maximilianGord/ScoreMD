"""Check 2 for the re-solvation labels of label_chignolin_arch_forces.py: compare them with true forces from real MD.

The Arch frames contain only the protein, so the labels re-sample the water around each frame. Here the true water is
known: a fully solvated system is simulated with the original settings (CHARMM22*, TIP3P, 340 K, h-bond constraints),
and for each saved frame the force on the protein with the real water is computed ("true" label). The same protein
frame is then re-solvated twice with the labelling pipeline (labels r1, r2). If re-solvation is correct, the true
label and the re-solvated labels are exchangeable draws given the protein conformation:
  - the mean of (true - (r1 + r2) / 2) is zero for every C-alpha bead and component;
  - rms(true - r1) equals rms(r2 - r1) (same spread around the same conditional mean).
Two systems: start_run1.gro (folded, the original box) and an unfolded Arch frame solvated with the pipeline.

Outputs: storage/chignolin_arch/check_resolvation/{results.npz, summary.json}.
Usage: python evaluation/validate_chignolin_resolvation.py [--md-ns 2] [--frame-ps 8] [--ntomp 4]
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mdtraj as md  # noqa: E402
import numpy as np  # noqa: E402
from mdtraj.formats import TRRTrajectoryFile  # noqa: E402

from label_chignolin_arch_forces import (  # noqa: E402
    BOX, EM_MDP, N_PROT, NVT_MDP, ROOT, SETUP, build_system, gmx, label, protein_forces, residue_sum, write_gro)
from prepare_chignolin_arch import make_whole  # noqa: E402

log = logging.getLogger("validate_chignolin_resolvation")
TOP = md.load(os.path.join(ROOT, "cln025_arch.pdb")).topology
RESIDUE = np.array([a.residue.index for a in TOP.atoms])


def md_mdp(nsteps, nstxout):
    s = open(os.path.join(SETUP, "rerun.mdp")).read()
    s = s.replace("nsteps               = 0", f"nsteps = {nsteps}").replace("nstfout              = 1", "nstfout = 0")
    s = s.replace("nstenergy            = 1", "nstenergy = 0")
    return s + f"nstxout = {nstxout}\nnstvout = 0\ngen-vel = yes\ngen-temp = 340\ngen-seed = 7\n"


def true_md(job):
    """Solvated system -> free MD -> protein frames (whole) and their true protein forces."""
    name, start_gro, ns, frame_ps, burn_ps, ntomp, cwd = job
    os.makedirs(cwd, exist_ok=True)
    top = os.path.abspath(os.path.join(SETUP, "topol.top"))
    if os.path.exists(os.path.join(cwd, "md.gro")):  # finished in an earlier run (--work)
        log.info(f"{name}: reusing {cwd}/md.trr")
    else:
        run_md(cwd, top, start_gro, ns, frame_ps, burn_ps, ntomp)
    with TRRTrajectoryFile(os.path.join(cwd, "md.trr")) as f:
        xyz, time_ps, _, _, _ = f.read()
    forces = protein_forces(os.path.join(cwd, "md.trr"), cwd, ntomp)  # same force evaluation as the labels
    keep = time_ps >= burn_ps
    prot = make_whole(xyz[keep, :N_PROT].astype(np.float64), TOP, np.full(3, BOX))
    log.info(f"{name}: {keep.sum()} frames of true MD")
    return name, prot, forces[keep]


def run_md(cwd, top, start_gro, ns, frame_ps, burn_ps, ntomp):
    open(os.path.join(cwd, "md.mdp"), "w").write(md_mdp(int((ns * 1000 + burn_ps) / 0.002), int(frame_ps / 0.002)))
    gmx(["grompp", "-f", "md.mdp", "-c", start_gro, "-p", top, "-o", "md.tpr", "-maxwarn", "5"], cwd)
    gmx(["mdrun", "-s", "md.tpr", "-deffnm", "md", "-nb", "cpu", "-pme", "cpu", "-ntmpi", "1", "-ntomp", str(ntomp)], cwd)


def solvate_unfolded(frame_xyz, cwd, ntomp):
    """Unfolded protein frame in the pipeline's water (EM + 20 ps NVT, frozen protein) -> gro for the free MD."""
    os.makedirs(cwd, exist_ok=True)
    if os.path.exists(os.path.join(cwd, "nvt.gro")):
        return os.path.join(os.path.abspath(cwd), "nvt.gro")
    x, _ = build_system(frame_xyz, np.random.default_rng(1))
    write_gro(os.path.join(cwd, "start.gro"), x)
    top = os.path.abspath(os.path.join(SETUP, "topol.top"))
    open(os.path.join(cwd, "em.mdp"), "w").write(EM_MDP)
    gmx(["grompp", "-f", "em.mdp", "-c", "start.gro", "-p", top, "-o", "em.tpr", "-maxwarn", "5"], cwd)
    gmx(["mdrun", "-s", "em.tpr", "-deffnm", "em", "-nb", "cpu", "-pme", "cpu", "-ntmpi", "1", "-ntomp", str(ntomp)], cwd)
    open(os.path.join(cwd, "nvt.mdp"), "w").write(NVT_MDP.format(nsteps=10000, nstxout=10000, seed=3))
    gmx(["grompp", "-f", "nvt.mdp", "-c", "em.gro", "-p", top, "-o", "nvt.tpr", "-maxwarn", "5"], cwd)
    gmx(["mdrun", "-s", "nvt.tpr", "-deffnm", "nvt", "-nb", "cpu", "-pme", "cpu", "-ntmpi", "1", "-ntomp", str(ntomp)], cwd)
    return os.path.join(os.path.abspath(cwd), "nvt.gro")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--md-ns", type=float, default=2.0)
    parser.add_argument("--frame-ps", type=float, default=8.0)
    parser.add_argument("--burn-ps", type=float, default=100.0)
    parser.add_argument("--eq-ps", type=float, default=5.0, help="as used for the labels")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ntomp", type=int, default=4)
    parser.add_argument("--out", default=os.path.join(ROOT, "check_resolvation"))
    parser.add_argument("--work", default=None, help="reuse the work directory (finished MD) of an earlier run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.makedirs(args.out, exist_ok=True)
    work = os.path.abspath(args.work or tempfile.mkdtemp(dir=args.out, prefix="work_"))  # gmx runs in other cwds

    # unfolded start: the Arch frame with the largest C-alpha RMSD to frame 0 of run1 (folded) among 20k random frames
    full = np.load(os.path.join(ROOT, "full/xyz.npy"), mmap_mode="r")
    ca_xyz = np.load(os.path.join(ROOT, "ca/xyz.npy"), mmap_mode="r")
    idx = np.sort(np.random.default_rng(0).choice(len(ca_xyz), 20000, replace=False))
    t = md.Trajectory(np.array(ca_xyz[idx]), TOP.subset(TOP.select("name CA")))
    unfolded = int(idx[np.argmax(md.rmsd(t, md.Trajectory(np.array(ca_xyz[:1]), t.topology)))])
    starts = {"folded (start_run1.gro)": os.path.abspath(os.path.join(SETUP, "start_run1.gro")),
              f"unfolded (Arch row {unfolded})": solvate_unfolded(np.asarray(full[unfolded], np.float64),
                                                                    os.path.join(work, "unfolded_start"), args.ntomp)}

    with Pool(args.workers) as pool:
        mds = pool.map(true_md, [(n, g, args.md_ns, args.frame_ps, args.burn_ps, args.ntomp, os.path.join(work, f"md{k}"))
                                 for k, (n, g) in enumerate(starts.items())])
        prot = np.concatenate([m[1] for m in mds])
        true_f = np.concatenate([m[2] for m in mds])
        system = np.concatenate([np.full(len(m[1]), k) for k, m in enumerate(mds)])
        jobs = [((i, s), prot[i], 50_000 + 2 * i + s, [args.eq_ps], args.ntomp, work) for i in range(len(prot)) for s in (0, 1)]
        res = {}
        for k, (key, f, _, _) in enumerate(pool.imap_unordered(label, jobs)):
            if f is None:
                raise RuntimeError(f"re-solvation of frame {key} failed")
            res[key] = f[0]
            if (k + 1) % 50 == 0:
                log.info(f"{k + 1}/{len(jobs)} re-solvation labels")
    r = np.stack([[res[(i, s)] for s in (0, 1)] for i in range(len(prot))])  # (n, 2, 166, 3)

    t_sum, r_sum = residue_sum(true_f, RESIDUE), residue_sum(r, RESIDUE)  # (n, 10, 3), (n, 2, 10, 3)
    np.savez(os.path.join(args.out, "results.npz"), protein=prot, true_forces=true_f, resolvated_forces=r,
             true_sum=t_sum, resolvated_sum=r_sum, system=system)
    summary = {"eq_ps": args.eq_ps, "units": "kJ/(mol nm), residue-sum labels"}
    for k, (name, _, _) in enumerate(mds):
        m = system == k
        d = t_sum[m] - r_sum[m].mean(1)  # true - mean of the two re-solvations
        z = d.mean(0) / (d.std(0, ddof=1) / np.sqrt(m.sum()))
        rms = lambda a: float(np.sqrt((a**2).mean()))  # noqa: E731
        summary[name] = {
            "frames": int(m.sum()),
            "mean_difference_z_rms (1 = consistent)": rms(z),
            "mean_difference_max_abs_z": float(np.abs(z).max()),
            "rms(true - r1)": rms(t_sum[m] - r_sum[m, 0]), "rms(r2 - r1)": rms(r_sum[m, 1] - r_sum[m, 0]),
            "rms label true": rms(t_sum[m]), "rms label resolvated": rms(r_sum[m]),
        }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
