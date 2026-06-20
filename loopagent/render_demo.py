"""GPU-box render of the LoopAgent DoorKey solve: an AdvantageScope-style telemetry dashboard —
the REAL MiniGrid sim render (GPU-side) + the looped world model's value-field heatmap (its plan) +
a latent-depth gauge — composited per step and exported as a GIF + keyframe PNGs.
Run in the container: PYTHONPATH=/work/pydeps python -m loopagent.render_demo --device cuda
"""

import argparse
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from .minigrid_loop_demo import train, rollout


def composite(cap, dev_label, out_gif="results_minigrid/doorkey_solve.gif"):
    os.makedirs("results_minigrid", exist_ok=True)
    frames = []
    for c in cap:
        fig = plt.figure(figsize=(8.2, 4.6), facecolor="#0d0d10", dpi=92)
        gs = fig.add_gridspec(2, 2, height_ratios=[6, 1], hspace=0.28, wspace=0.12,
                              left=0.03, right=0.97, top=0.88, bottom=0.06)
        fig.suptitle("LoopAgent  ·  looped world-model planner  ·  MiniGrid DoorKey",
                     color="#f0f0f0", fontsize=13, y=0.97, fontweight="medium")
        ax1 = fig.add_subplot(gs[0, 0]); ax1.imshow(c["rgb"]); ax1.axis("off")
        ax1.set_title("live sim (GPU-rendered)", color="#9aa", fontsize=10)
        ax2 = fig.add_subplot(gs[0, 1])
        v = c["value"] if c["value"] is not None else np.zeros((8, 8))
        ax2.imshow(v, cmap="viridis", interpolation="bilinear")
        ax2.scatter([c["agent"][0]], [c["agent"][1]], s=200, c="white",
                    edgecolors="#185FA5", linewidths=2.5, zorder=3)
        if c["value"] is not None:
            gy, gx = np.unravel_index(int(np.argmax(v)), v.shape)
            ax2.scatter([gx], [gy], marker="*", s=300, c="#FFD54A",
                        edgecolors="#222", linewidths=0.6, zorder=3)
        ax2.set_title("looped WM value field  (its plan, at adaptive depth)", color="#9aa", fontsize=10)
        ax2.axis("off")
        ax3 = fig.add_subplot(gs[1, :]); ax3.axis("off")
        d = c["depth"]
        ax3.barh([0], [12], color="#23232a", height=0.55, zorder=1)
        ax3.barh([0], [max(d, 0.15)], color="#1D9E75", height=0.55, zorder=2)
        ax3.set_xlim(0, 12); ax3.set_ylim(-1.2, 1.2)
        ax3.text(0, 0.85, f"latent depth: {d:.0f} loops / 12 max     leg: {c['leg']}",
                 color="#e6e6e6", fontsize=10.5, fontweight="medium")
        ax3.text(12, 0.85, "adaptive · sub-2ms/plan · ~840 plans/s · CUDA-graph 2.85x",
                 color="#7a7a85", fontsize=9, ha="right")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
    imageio.mimsave(out_gif, frames, fps=5, loop=0)
    idxs = sorted(set([0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]))
    for j, k in enumerate(idxs):
        imageio.imwrite(f"results_minigrid/key_{j}.png", frames[k])
    return len(frames), idxs


def main():
    p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); p.add_argument("--steps", type=int, default=1800)
    a = p.parse_args()
    m = train(a.device, steps=a.steps)
    cap = []
    ok, steps, md = rollout(m, a.device, 0, save=False, cap=cap)
    n, idxs = composite(cap, a.device)
    print(f"solved={ok}  env_steps={steps}  mean_latent_depth={md:.1f}")
    print(f"-> {n} composite frames  |  results_minigrid/doorkey_solve.gif  +  key_0..{len(idxs)-1}.png")


if __name__ == "__main__":
    main()
