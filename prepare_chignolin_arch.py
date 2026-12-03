"""Convert the unbiased CLN025 reference runs of "The Arch from the Stones" (Zenodo 15583283) into npy arrays.

Data: reference_Chignolin.zip (md5 d8a6de6fd1b493ca70cd703b15a725b2, CC BY 4.0). CLN025 (YYDPETGTWY, charged termini,
166 atoms), CHARMM22*, 1907 TIP3P waters + 2 Na+, PME, NVT, 2 fs, V-rescale thermostat at 340 K (GROMACS 2023);
3 independent unbiased runs of 100 us, protein-only xtc with frames every 10 ps, plus the full-system tpr of each run.

The xtc files are extracted next to the zip (--extract-dir, e.g. on /ds) and read with mdtraj; every --stride-th frame
is kept. The protein topology (cln025_arch.pdb, atom order of the tpr/xtc) must exist in --root (written from the tpr).

Outputs in --root (units: nm; frames sorted by run, then time):
  full/xyz.npy (N, 166, 3) float32 all protein atoms (for recomputing forces later, e.g. after re-solvation);
  full/ids.npy (N, 2) = (run index 0-2, frame index after striding); full/time_ps.npy (N,);
  ca/xyz.npy (N, 10, 3); ca/ids.npy; meta.json;
  chignolin_arch_ca.h5: C-alpha trajectory every --h5-stride kept frames (default 600 ps, 500,001 frames), loaded by
  SingleProteinDataset as dataset=chignolin (stores.py), with the DESRES TICA model and C-alpha PDB from storage/deshaw.

Usage: python prepare_chignolin_arch.py --zip /ds/.../reference_Chignolin.zip --extract-dir /ds/.../chignolin_arch
           [--root storage/chignolin_arch] [--stride 10]
"""

import argparse
import json
import logging
import os
import zipfile
from multiprocessing import Pool

import mdtraj as md
import numpy as np
from mdtraj.formats import XTCTrajectoryFile

log = logging.getLogger("prepare_chignolin_arch")
RUNS = ["run1", "run2", "run3"]


def extract(zip_path, member, dest):
    out = os.path.join(dest, os.path.basename(member))
    with zipfile.ZipFile(zip_path) as z:
        info = z.getinfo(member)
        if os.path.exists(out) and os.path.getsize(out) == info.file_size:
            return out
        with z.open(member) as src, open(out + ".part", "wb") as dst:
            while chunk := src.read(64 << 20):
                dst.write(chunk)
    os.replace(out + ".part", out)
    return out


def read_run(job):
    zip_path, extract_dir, run, stride, chunk = job
    xtc = extract(zip_path, f"home/piasenti/Zenodo_repo/CHN/{run}/chn_{run}.xtc", extract_dir)
    xyz, times, start = [], [], 0
    with XTCTrajectoryFile(xtc) as f:
        while True:
            x, t, _, _ = f.read(n_frames=chunk)
            if len(x) == 0:
                break
            keep = (start + np.arange(len(x))) % stride == 0
            xyz.append(x[keep].astype(np.float32))
            times.append(t[keep])
            start += len(x)
    return run, np.concatenate(xyz), np.concatenate(times), start


def make_whole(xyz, top, box):
    """Undo periodic wrapping: place every atom at the minimum image of its parent along a bond spanning tree.
    The runs are NVT, so the cubic box (nm) is constant."""
    nb = {a.index: [] for a in top.atoms}
    for b in top.bonds:
        nb[b[0].index].append(b[1].index)
        nb[b[1].index].append(b[0].index)
    order, parent, seen = [], {}, {0}
    stack = [0]
    while stack:
        i = stack.pop()
        order.append(i)
        for j in nb[i]:
            if j not in seen:
                seen.add(j)
                parent[j] = i
                stack.append(j)
    if len(order) != top.n_atoms:
        raise ValueError("bond graph is not connected")
    out = xyz.copy()
    for j in order[1:]:
        d = out[:, j] - out[:, parent[j]]
        out[:, j] = out[:, parent[j]] + d - box * np.round(d / box)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--extract-dir", required=True)
    parser.add_argument("--root", default="storage/chignolin_arch")
    parser.add_argument("--stride", type=int, default=10, help="keep every n-th 10 ps frame (10 -> 100 ps)")
    parser.add_argument("--chunk", type=int, default=200_000)
    parser.add_argument("--h5-stride", type=int, default=6,
                        help="stride on the kept frames for chignolin_arch_ca.h5 (6 x 100 ps = 600 ps -> 500,001 frames, "
                             "about the size of the DESRES chignolin data used by ScoreMD)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.makedirs(args.extract_dir, exist_ok=True)
    top = md.load(os.path.join(args.root, "cln025_arch.pdb")).topology
    ca = [int(i) for i in top.select("name CA")]

    with Pool(len(RUNS)) as pool:
        results = pool.map(read_run, [(args.zip, args.extract_dir, r, args.stride, args.chunk) for r in RUNS])
    xyz = np.concatenate([r[1] for r in results])
    time_ps = np.concatenate([r[2] for r in results])
    ids = np.concatenate([np.stack([np.full(len(r[1]), k), np.arange(len(r[1]))], 1) for k, r in enumerate(results)])
    if xyz.shape[1:] != (top.n_atoms, 3):
        raise ValueError(f"trajectory has {xyz.shape[1]} atoms, topology {top.n_atoms}")
    with XTCTrajectoryFile(os.path.join(args.extract_dir, "chn_run1.xtc")) as f:
        box = np.diag(f.read(n_frames=1)[3][0]).astype(np.float32)
    xyz = make_whole(xyz, top, box)
    for name, arr in [("full", xyz)]:
        os.makedirs(os.path.join(args.root, name), exist_ok=True)
        np.save(os.path.join(args.root, name, "xyz.npy"), arr)
    np.save(os.path.join(args.root, "full", "ids.npy"), ids)
    np.save(os.path.join(args.root, "full", "time_ps.npy"), time_ps)
    os.makedirs(os.path.join(args.root, "ca"), exist_ok=True)
    np.save(os.path.join(args.root, "ca", "xyz.npy"), xyz[:, ca])
    np.save(os.path.join(args.root, "ca", "ids.npy"), ids)
    # C-alpha training trajectory for SingleProteinDataset (dataset=chignolin in stores.py), like DESRES' chignolin-0_ca.h5
    h5 = xyz[:, ca][(ids[:, 1] % args.h5_stride) == 0]
    md.Trajectory(h5, top.subset(ca)).save_hdf5(os.path.join(args.root, "chignolin_arch_ca.h5"))
    meta = {
        "source": "The Arch from the Stones, Zenodo 15583283 (reference_Chignolin.zip), CC BY 4.0",
        "system": "CLN025, charged termini, CHARMM22*, 1907 TIP3P + 2 Na+, PME, NVT, 2 fs, V-rescale 340 K, GROMACS 2023",
        "runs": {r[0]: {"frames_in_xtc": int(r[3]), "frames_kept": int(len(r[1])),
                        "time_ps_first_last": [float(r[2][0]), float(r[2][-1])]} for r in results},
        "stride": args.stride, "frame_interval_ps": float(np.median(np.diff(results[0][2]))),
        "ids": "(run index 0-2 = run1-run3, frame index after striding)", "units": {"xyz": "nm"},
        "ca_indices": ca, "forces": "not included (protein-only xtc); full system defined in raw/chn_run*.tpr",
        "pbc": "made whole along bonds, cubic box (NVT)",
        "training_file": {"path": "chignolin_arch_ca.h5", "frames": int(len(h5)),
                          "frame_interval_ps": float(np.median(np.diff(results[0][2]))) * args.h5_stride},
    }
    with open(os.path.join(args.root, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    log.info(json.dumps(meta["runs"]))


if __name__ == "__main__":
    main()
