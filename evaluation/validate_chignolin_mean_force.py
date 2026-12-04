"""Check 1 for the chignolin force labels (label_chignolin_arch_forces.py): do the labels average to the mean force?

The residue-sum label of a frame is a noisy sample of the C-alpha mean force -dA/dy, with A(y) = -kT log p(y) the free
energy of the C-alpha coordinates. So, without any model, the labels must agree with the frame histogram:
  1. Stein test: for every C-alpha distance r_ij, E[(f_j - f_i) . u_ij + 4 kT / r_ij] = 0 (integration by parts of
     the density p(y) with test function r_ij; u_ij the unit vector from bead i to j).
  2. Binned test: along a distance r, the bin average of the projected label -(f_j - f_i) . u / 2 - 2 kT / r equals the
     bin average of dA/dr = -kT d log p(r)/dr from a smoothed histogram of all h5 frames.
z = (label average - expected) / standard error; rms z close to 1 means consistent, clearly above 1 means biased.
For comparison the same tests are run with two invalid force maps (C-alpha force only, heavy-atom sum).

Inputs: --labels directory with frames.npy, xyz.npy (N, 166, 3), forces.npy (N, 166, 3), forces_sum.npy (N, 10, 3);
the histogram uses the h5 frames of storage/chignolin_arch/full (rows with ids[:, 1] % 6 == 0).
Outputs in --labels: mean_force_test.png and mean_force_test.json.

Usage: python evaluation/validate_chignolin_mean_force.py --labels storage/chignolin_arch/forces_50k
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mdtraj as md  # noqa: E402
import numpy as np  # noqa: E402

ROOT = "storage/chignolin_arch"
KT = 0.0083144626 * 340  # kJ/mol
PAIRS = [(0, 9), (2, 7), (1, 8), (0, 4), (4, 9)]
INK, INK_2, BASELINE = "#191919", "#666666", "#c2c2c2"
SERIES = {"residue sum": "#257de0", "CA only": "#f47230", "heavy-atom sum": "#00b894"}


def unit(y, i, j):
    d = y[:, j] - y[:, i]
    r = np.linalg.norm(d, axis=1)
    return r, d / r[:, None]


def histogram_slope(r_all, bandwidth, n_grid=1500):
    """dA/dr = -kT d log p / dr on a grid, from a Gaussian-smoothed histogram."""
    h, e = np.histogram(r_all, bins=8000, range=(r_all.min() - 0.05, r_all.max() + 0.05))
    c = 0.5 * (e[1:] + e[:-1])
    grid = np.linspace(r_all.min(), r_all.max(), n_grid)
    slope = np.empty(n_grid)
    for k in range(0, n_grid, 100):  # chunks keep the (grid, bins) weight matrix small
        g = grid[k : k + 100, None]
        w = np.exp(-0.5 * ((g - c[None]) / bandwidth) ** 2) * h
        slope[k : k + 100] = -KT * (w * (c[None] - g) / bandwidth**2).sum(1) / w.sum(1)
    return grid, slope


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=os.path.join(ROOT, "forces_50k"))
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--bandwidth", type=float, default=0.002, help="histogram smoothing (nm); larger flattens wells")
    args = parser.parse_args()

    xyz = np.load(os.path.join(args.labels, "xyz.npy")).astype(np.float64)
    forces = np.load(os.path.join(args.labels, "forces.npy")).astype(np.float64)
    fsum = np.load(os.path.join(args.labels, "forces_sum.npy")).astype(np.float64)
    ok = ~np.isnan(fsum).any((1, 2))
    xyz, forces, fsum = xyz[ok], forces[ok], fsum[ok]
    top = md.load(os.path.join(ROOT, "cln025_arch.pdb")).topology
    ca = np.array(top.select("name CA"))
    res = np.array([a.residue.index for a in top.atoms])
    heavy = np.array([a.element.symbol != "H" for a in top.atoms])
    maps = {"residue sum": fsum, "CA only": forces[:, ca],
            "heavy-atom sum": np.stack([forces[:, (res == r) & heavy].sum(1) for r in range(len(ca))], 1)}
    y = xyz[:, ca]
    ids = np.load(os.path.join(ROOT, "full/ids.npy"))
    y_all = np.load(os.path.join(ROOT, "full/xyz.npy"), mmap_mode="r")[np.flatnonzero(ids[:, 1] % 6 == 0)][:, ca]

    summary = {"frames": int(ok.sum()), "nan_frames_skipped": int((~ok).sum()), "stein_all_distances": {}, "binned": {}}
    for name, f in maps.items():
        z = []
        for i in range(len(ca)):
            for j in range(i + 1, len(ca)):
                r, u = unit(y, i, j)
                s = ((f[:, j] - f[:, i]) * u).sum(1) + 4 * KT / r
                z.append(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
        z = np.array(z)
        summary["stein_all_distances"][name] = {"rms_z": float(np.sqrt((z**2).mean())), "max_abs_z": float(np.abs(z).max())}

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(4 * len(PAIRS), 4.4), constrained_layout=True, facecolor="white")
    for ax, (i, j) in zip(axes, PAIRS):
        key = f"CA{i + 1}-CA{j + 1}"
        r, u = unit(y, i, j)
        r_all, _ = unit(y_all, i, j)
        grid, slope = histogram_slope(r_all, args.bandwidth)
        edges = np.quantile(r, np.linspace(0.01, 0.99, args.bins + 1))
        idx = np.digitize(r, edges) - 1
        bins = range(args.bins)
        centre = np.array([r[idx == k].mean() for k in bins])
        expected = np.array([np.interp(r[idx == k], grid, slope).mean() for k in bins])
        ax.plot(centre, expected, color=INK, lw=2, label="from the frame histogram  -kT d ln p/dr")
        summary["binned"][key] = {}
        for name, f in maps.items():
            g = -((f[:, j] - f[:, i]) * u).sum(1) / 2 - 2 * KT / r
            m = np.array([g[idx == k].mean() for k in bins])
            se = np.array([g[idx == k].std(ddof=1) / np.sqrt((idx == k).sum()) for k in bins])
            z = (m - expected) / se
            summary["binned"][key][name] = {"rms_z": float(np.sqrt((z**2).mean())), "max_abs_z": float(np.abs(z).max())}
            ax.errorbar(centre, m, yerr=se, color=SERIES[name], marker="o", ms=4, lw=1.2, capsize=2, label=f"{name} labels")
        zs = summary["binned"][key]
        ax.set_title(f"{key} distance\nrms z: residue sum {zs['residue sum']['rms_z']:.2f} | CA only "
                     f"{zs['CA only']['rms_z']:.2f} | heavy {zs['heavy-atom sum']['rms_z']:.2f}",
                     loc="left", color=INK, fontsize=9)
        ax.axhline(0, color=BASELINE, lw=0.8)
        ax.set_xlabel("distance r (nm)", color=INK_2)
        ax.tick_params(colors=INK_2)
        for s in ax.spines.values():
            s.set_color(BASELINE)
    axes[0].set_ylabel("dA/dr  (kJ/mol/nm)", color=INK_2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False, labelcolor=INK)
    fig.savefig(os.path.join(args.labels, "mean_force_test.png"), dpi=140, bbox_inches="tight")
    with open(os.path.join(args.labels, "mean_force_test.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
