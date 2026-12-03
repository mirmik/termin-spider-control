"""Verify matched initial states and summarize measured trajectories on a common time grid."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "baseline"


def drift(run):
    first = np.searchsorted(run["t"], 1.)
    delta = run["feet"][first:, :, :2] - run["feet"][first, :, :2]
    return run["t"][first:], 1000 * np.linalg.norm(delta, axis=-1).max(axis=1)


def main(folder):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    colors = {"termin": "#1e746d", "mujoco": "#b14a27"}
    for step in (.5, 1, 2, 5):
        with (np.load(folder / f"termin-{step}ms.npz") as a,
              np.load(folder / f"mujoco-{step}ms.npz") as b):
            for field in ("t", "hip_offset_rad", "joints", "foot_names"):
                np.testing.assert_array_equal(a[field], b[field])
            for field in ("body", "feet", "q"):
                np.testing.assert_allclose(a[field][0], b[field][0], atol=1e-12, rtol=0)
    print("run,final_body_z_m,max_tip_xy_mm,max_effort_after_1s_Nm")
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as run:
            t, dist = drift(run)
            print(f"{file.stem},{run['body'][-1,2]:.6f},{max(dist):.4f},"
                  f"{abs(run['torque'][run['t'] >= 1]).max():.4f}")
            if file.stem not in ("termin-1ms", "mujoco-1ms", "mujoco-1ms-noslip"):
                continue
            engine = file.stem.split("-")[0]
            noslip = file.stem.endswith("noslip")
            label = ("Termin" if engine == "termin" else "MuJoCo") + (" · NoSlip 10" if noslip else "")
            style = dict(color=colors[engine], ls="--" if noslip else "-", label=label)
            axes[0].plot(run["t"], run["body"][:, 2], **style)
            axes[1].plot(t, dist, **style)
    axes[0].set_ylabel("Высота корпуса, м")
    axes[1].set_ylabel("Смещение стопы, мм")
    axes[1].set_yscale("symlog", linthresh=0.1)
    for ax in axes:
        ax.set_xlabel("Время, с")
        ax.axvspan(1, 3, color="black", alpha=.055)
        ax.grid(alpha=.25)
    axes[0].legend()
    fig.savefig(folder / "comparison.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULTS)
    main(parser.parse_args().folder)
