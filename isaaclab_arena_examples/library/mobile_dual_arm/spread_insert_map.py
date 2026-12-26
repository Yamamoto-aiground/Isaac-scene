# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Map where on a bookcase the robot can open a slot with armA and shelve a book into it with armB.

For each board height and each slot position across the bookcase (measured from the side panels), this tries the
demo's two steps at one common lift position, as the demo does them: armA's wedge into the slot with the robot
stopped so that the slot is at robot-frame y ``--spread-ys``, its push towards the panel on armA's side, and, after
the robot rolls on, armB's insertion with the slot at robot-frame y ``--insert-ys``. The bookcase width does not
limit this (the robot drives to each slot); what does is the board height and how close to a side panel the slot
is. Holding the slot open with armA while armB shelves into it is out of reach and is not tried (see the README).

Writes ``spread_insert.json`` and ``spread_insert.png``. Runs without Isaac Sim (needs ``pxr``).

    python -m isaaclab_arena_examples.library.mobile_dual_arm.spread_insert_map --output-dir outputs/mobile-dual-arm-spread-insert
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from isaaclab_arena_examples.library.mobile_dual_arm.robot import LIFT_RANGE

_CACHE = {}


def _robot():
    if not _CACHE:
        from isaaclab_arena_examples.library.mobile_dual_arm.robot import load_arms, load_body

        _CACHE["chains"], _CACHE["body"] = load_arms(), load_body()
    return _CACHE["chains"], _CACHE["body"]


def bookcase(height: float, gap: float, width: float):
    """Return a bookcase with a board at ``height`` and the next board ``gap`` above it."""
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import ShelfSpec

    return ShelfSpec(width=width, levels=(height, height + gap), height=height + gap + 0.30)


def feasible_lifts(task):
    """Return the lift positions at which one step (``spread`` or ``insert``) works, for one slot and stop."""
    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import (
        PlanningError,
        insert_grip,
        stop_pose,
        wedge_grip,
    )
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import environment_tree

    kind, height, gap, width, slot_world, y_robot, lifts = task
    chains, body = _robot()
    spec = bookcase(height, gap, width)
    env = environment_tree(spec, stop_pose(spec, slot_world, y_robot)[1])
    grip = wedge_grip if kind == "spread" else insert_grip
    out = []
    for lift in lifts:
        try:
            grip(chains, body, spec, 0, y_robot, env, lift=float(lift))
            out.append(float(lift))
        except PlanningError:
            pass
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mobile-dual-arm-spread-insert"))
    parser.add_argument("--heights", type=float, nargs=3, default=(0.2, 2.0, 0.1), metavar=("LO", "HI", "STEP"))
    parser.add_argument("--gap", type=float, default=0.36, help="Board spacing above the working board [m].")
    parser.add_argument("--width", type=float, default=1.0, help="Inner bookcase width [m] (it does not matter).")
    parser.add_argument(
        "--panel-distances",
        type=float,
        nargs="+",
        default=(0.03, 0.05, 0.08, 0.12, 0.18, 0.30),
        help="Slot centre distances from a side panel to try [m] (plus the bookcase centre).",
    )
    parser.add_argument("--spread-ys", type=float, nargs="+", default=(-0.35, -0.25, -0.15))
    parser.add_argument("--insert-ys", type=float, nargs="+", default=(0.15, 0.25, 0.35))
    parser.add_argument("--lift-step", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    heights = np.round(np.arange(args.heights[0], args.heights[1] + 1e-9, args.heights[2]), 3)
    lifts = np.round(np.arange(LIFT_RANGE[0], LIFT_RANGE[1] + 1e-9, args.lift_step), 3)
    half = args.width / 2
    # world y of the slot: armA (robot -y) stands on the world +y side, so it pushes towards the +y panel
    positions = [("centre", 0.0, 0.0)]
    for d in args.panel_distances:
        positions += [("push_side", float(d), half - d), ("far_side", float(d), -half + d)]
    tasks, keys = [], []
    for h in heights:
        for name, d, y in positions:
            for kind, ys in (("spread", args.spread_ys), ("insert", args.insert_ys)):
                for yr in ys:
                    tasks.append((kind, float(h), args.gap, args.width, y, float(yr), lifts))
                    keys.append((float(h), name, d, kind, float(yr)))
    t0 = time.time()
    print(f"[map] {len(tasks)} tasks on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        found = dict(zip(keys, pool.map(feasible_lifts, tasks, chunksize=1)))
    print(f"[map] done in {time.time() - t0:.0f} s", flush=True)

    cells = []
    for h in heights:
        for name, d, _ in positions:
            spread = {yr: set(found[(float(h), name, d, "spread", float(yr))]) for yr in args.spread_ys}
            insert = {yr: set(found[(float(h), name, d, "insert", float(yr))]) for yr in args.insert_ys}
            best = None
            for ys, ls in spread.items():
                for yi, li in insert.items():
                    common = ls & li
                    if common and (best is None or max(common) > best["lift"]):
                        best = dict(lift=max(common), spread_y=ys, insert_y=yi, lifts=sorted(common))
            cells.append(
                dict(
                    height=float(h),
                    position=name,
                    panel_distance=d,
                    spread=bool(any(spread.values())),
                    insert=bool(any(insert.values())),
                    both=best is not None,
                    best=best,
                )
            )
    summary = summarize(cells, heights, positions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = dict(
        gap=args.gap,
        spread_ys=args.spread_ys,
        insert_ys=args.insert_ys,
        lift_range=LIFT_RANGE,
        lift_step=args.lift_step,
        summary=summary,
        cells=cells,
    )
    (args.output_dir / "spread_insert.json").write_text(json.dumps(out, indent=2))
    plot(cells, heights, positions, args.output_dir / "spread_insert.png")
    print(json.dumps(summary, indent=2), flush=True)


def summarize(cells, heights, positions) -> dict:
    """Return the board heights where it works at the centre, and per height the closest slot to each panel."""
    by = {(c["height"], c["position"], c["panel_distance"]): c for c in cells}
    centre = [float(h) for h in heights if by[(float(h), "centre", 0.0)]["both"]]
    rows = []
    for h in heights:
        row = dict(height=float(h), centre=by[(float(h), "centre", 0.0)]["both"])
        for side in ("push_side", "far_side"):
            ok = [d for name, d, _ in positions if name == side and by[(float(h), side, d)]["both"]]
            row[f"{side}_min_m"] = min(ok) if ok else None
        rows.append(row)
    return dict(centre_heights=(min(centre), max(centre)) if centre else None, rows=rows)


def plot(cells, heights, positions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # left to right: the far panel, the centre, the panel armA pushes towards
    far = sorted((n, d) for n, d, _ in positions if n == "far_side")
    push = sorted(((n, d) for n, d, _ in positions if n == "push_side"), key=lambda c: -c[1])
    cols = far + [("centre", 0.0)] + push
    by = {(c["height"], c["position"], c["panel_distance"]): c for c in cells}
    grid = np.zeros((len(heights), len(cols)))
    for i, h in enumerate(heights):
        for j, (n, d) in enumerate(cols):
            c = by[(float(h), n, d)]
            grid[i, j] = 3 if c["both"] else (2 if c["insert"] else (1 if c["spread"] else 0))
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#f4b183", "#9dc3e6", "#4a9b5a"])
    ax.imshow(grid, origin="lower", cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{d * 100:.0f}" if n != "centre" else "centre" for n, d in cols], rotation=0, fontsize=8)
    ax.set_yticks(range(len(heights)))
    ax.set_yticklabels([f"{h:.2f}" for h in heights], fontsize=8)
    ax.set_xlabel("slot centre from the side panel [cm]   (left: far panel ... right: panel armA pushes towards)")
    ax.set_ylabel("board height [m]")
    handles = [
        matplotlib.patches.Patch(color=cmap(k), label=t)
        for k, t in enumerate(["neither", "spread only", "insert only", "spread + insert (one lift)"])
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8)
    ax.set_title("armA opens the slot, then armB shelves into it (one lift position)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
