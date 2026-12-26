# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Map how wide and how high along a bookcase each arm can take out or put in a book from one stop.

The bookcase is a parameter (see ``shelf.add_shelf_args``); the room is the S1 library. Writes
``reach.json`` (per level: the reachable stretch of each arm and of both, the lift and grip used, and how
many stops cover the bookcase width) and ``reach.png`` (the height x width map without a bookcase, and the
bookcase seen from the aisle with the reach of each arm per level). Runs without Isaac Sim (needs ``pxr``).

    python -m isaaclab_arena_examples.library.mobile_dual_arm.reach_map --output-dir outputs/mobile-dual-arm-reach
    python -m ... --shelf-width 1.8 --shelf-levels 0.3,0.7,1.1,1.5,1.9 --output-dir ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import numpy as np
import time
from pathlib import Path

from isaaclab_arena_examples.library.mobile_dual_arm.reach import (
    TOOLS,
    IKCache,
    Reach,
    build_cache,
    environment_tree,
    grip_x,
    interval,
    other_arm,
    preference,
    reach_target,
    rest_points,
)
from isaaclab_arena_examples.library.mobile_dual_arm.robot import ARMS, LIFT_RANGE, ROBOT_USD, load_arms, load_body
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import ShelfSpec, add_shelf_args, shelf_from_args

REL = np.round(np.arange(-0.60, 0.701, 0.05), 3)
"""TCP heights relative to the arm base at lift 0 that the IK table covers [m]."""


def cached_ik(chain, tool, x, ys, cache_dir: Path) -> IKCache:
    """Return the IK table of one arm and tool, from ``cache_dir`` when the same robot and grid were solved."""
    stat = Path(ROBOT_USD).stat()
    key = hashlib.sha1(
        json.dumps(
            [str(ROBOT_USD), stat.st_mtime_ns, chain.arm, tool.name, tool.pitch_deg, x, REL.tolist(), ys.tolist()]
        ).encode()
    ).hexdigest()[:12]
    path = cache_dir / f"ik_{chain.arm}_{tool.name}_{key}.npz"
    if path.exists():
        d = np.load(path)
        cache = IKCache(chain, tool.rotation, x, REL, ys)
        for (i, j), ok, p in zip(d["keys"], d["ok"], d["paths"]):
            cache.paths[(int(i), int(j))] = p if ok else None
        return cache
    t0 = time.time()
    cache = build_cache(chain, tool.rotation, x, REL, ys)
    keys = sorted(cache.paths)
    paths = np.array([cache.paths[k] if cache.paths[k] is not None else np.zeros((5, 6)) for k in keys])
    ok = np.array([cache.paths[k] is not None for k in keys])
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, keys=np.array(keys), ok=ok, paths=paths)
    print(f"[reach] IK {chain.arm} {tool.name}: {ok.sum()}/{ok.size} cells in {time.time() - t0:.0f}s", flush=True)
    return cache


def solve_reach(spec: ShelfSpec, ys, heights, stop_y=None, cache_dir=Path("outputs/mobile-dual-arm-reach/cache")):
    """Return the reach of both arms: per height without the bookcase, and per bookcase level.

    Args:
        spec: Bookcase.
        ys: Robot-frame y of the TCP samples [m].
        heights: TCP heights of the map without the bookcase [m].
        stop_y: World y of the robot at the bookcase (default: the bookcase centre).
        cache_dir: Folder of the IK tables.

    Returns:
        {"map": {arm: [[Reach per y] per height]}, "levels": {arm: [[Reach per y] per level]}}.
    """
    stop_y = spec.center_y if stop_y is None else stop_y
    chains, body = load_arms(), load_body()
    env = environment_tree(spec, stop_y)
    x = grip_x(spec)
    caches = {(arm, t.name): cached_ik(chains[arm], t, x, np.asarray(ys), cache_dir) for arm in ARMS for t in TOOLS}
    prefs = {k: preference(c) for k, c in caches.items()}
    out = {"map": {}, "levels": {}}
    for arm in ARMS:
        other = rest_points(body, chains, other_arm(arm))

        def best(z_of_tool, env_tree):
            row = []
            for j in range(len(ys)):
                result = Reach(False, blocked_by="ik")
                for tool in TOOLS:
                    r = reach_target(
                        caches[(arm, tool.name)], body, z_of_tool(tool), j, other, env_tree, prefs[(arm, tool.name)]
                    )
                    if r.ok:
                        result = Reach(True, r.lift, r.q, r.clearance, tool=tool.name)
                        break
                    if result.blocked_by in ("ik", "lift"):
                        result = r
                row.append(result)
            return row

        out["map"][arm] = [best(lambda t, z=z: z, None) for z in heights]
        out["levels"][arm] = [best(lambda t, b=board: b + t.grip_height, env) for board in spec.levels]
        print(f"[reach] {arm} done", flush=True)
    return out


def summarize(spec: ShelfSpec, ys, result, stop_y):
    """Return the per-level summary: reachable stretches (robot-frame y), lift and grips, stops for the width."""
    span = sorted((stop_y - spec.span[1], stop_y - spec.span[0]))  # robot-frame y of the side panels
    inside = (ys >= span[0]) & (ys <= span[1])
    levels = []
    for k, board in enumerate(spec.levels):
        row = dict(level=k, board_z=board)
        oks = {}
        for arm in ARMS:
            reach = result["levels"][arm][k]
            ok = np.array([r.ok for r in reach]) & inside
            oks[arm] = ok
            iv = interval(ys, ok)
            used = [r for r, o in zip(reach, ok) if o]
            blocked = {}
            for r, i in zip(reach, inside):
                if i and not r.ok:
                    blocked[r.blocked_by] = blocked.get(r.blocked_by, 0) + 1
            row[arm] = dict(
                stretch_m=None if iv is None else dict(start=iv[0], end=iv[1], width=iv[2]),
                lift_m=None if not used else [min(r.lift for r in used), max(r.lift for r in used)],
                grips=sorted({r.tool for r in used}),
                min_clearance_mm=None if not used else 1000 * min(r.clearance for r in used),
                blocked=blocked,
            )
        both = oks[ARMS[0]] | oks[ARMS[1]]
        iv = interval(ys, both)
        width = 0.0 if iv is None else iv[2]
        row["either"] = dict(
            stretch_m=None if iv is None else dict(start=iv[0], end=iv[1], width=iv[2]),
            covered_fraction=float(both[inside].mean()) if inside.any() else 0.0,
            stops_for_width=None if width <= 0 else int(np.ceil(spec.width / width - 1e-6)),
        )
        levels.append(row)
    return dict(shelf_span_robot_y=span, levels=levels)


def plot(spec: ShelfSpec, ys, heights, result, summary, path: Path):
    """Draw the height x width map and the bookcase front view with each arm's reach."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap

    if any("Noto Sans CJK JP" in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    colors = ListedColormap(["#f2f2f2", "#4e79a7", "#e15759", "#8c6bb1"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    step = float(np.median(np.diff(ys)))
    hstep = float(np.median(np.diff(heights)))
    code = np.zeros((len(heights), len(ys)), int)
    for bit, arm in enumerate(ARMS):
        code += (1 << bit) * np.array([[r.ok for r in row] for row in result["map"][arm]])
    extent = (ys[0] - step / 2, ys[-1] + step / 2, heights[0] - hstep / 2, heights[-1] + hstep / 2)
    ax = axes[0]
    ax.imshow(code, origin="lower", extent=extent, cmap=colors, vmin=0, vmax=3, aspect="auto", interpolation="nearest")
    ax.set_title("書架なし: 手先が届く高さと横位置 (昇降を使う、1か所から)")
    ax.set_xlabel("横位置 y [m] (ロボット中心から。通路からロボットの背中越しに見て右が +)")
    ax.set_ylabel("手先の高さ [m]")
    for label, c in zip(("armA のみ", "armB のみ", "両腕"), colors.colors[1:]):
        ax.bar(0, 0, color=c, label=label)
    ax.legend(loc="upper right")

    ax = axes[1]
    span = summary["shelf_span_robot_y"]
    ax.add_patch(plt.Rectangle((span[0], 0), span[1] - span[0], spec.height, fill=False, ec="#7a5230", lw=2))
    for k, board in enumerate(spec.levels):
        ax.plot(span, [board, board], color="#7a5230", lw=3)
        row = summary["levels"][k]
        for n, arm in enumerate(ARMS):
            ok = np.array([r.ok for r in result["levels"][arm][k]]) & (ys >= span[0]) & (ys <= span[1])
            z = board + 0.05 + 0.08 * n
            for y, o in zip(ys, ok):
                if o:
                    ax.add_patch(plt.Rectangle((y - step / 2, z - 0.03), step, 0.06, color=colors.colors[1 + n], lw=0))
            st = row[arm]["stretch_m"]
            text = "届かない" if st is None else f"{st['width'] * 1000:.0f} mm"
            ax.text(span[1] + 0.03, z, f"{arm} {text}", va="center", fontsize=9, color=colors.colors[1 + n])
        stops = row["either"]["stops_for_width"]
        ax.text(span[0] - 0.03, board + 0.1, f"{row['either']['covered_fraction'] * 100:.0f}%", ha="right", fontsize=9)
        if stops:
            ax.text(span[0] - 0.03, board + 0.03, f"{stops}か所", ha="right", fontsize=8, color="#555")
    ax.axvline(-0.355, color="#4e79a7", ls=":", lw=1)
    ax.axvline(0.375, color="#e15759", ls=":", lw=1)
    ax.set_xlim(min(ys[0], span[0]) - 0.35, max(ys[-1], span[1]) + 0.45)
    ax.set_title(f"書架 (幅 {spec.width:.2f} m) を通路から見た図: 段ごとに届く範囲。左の % は幅のうち届く割合")
    ax.set_xlabel("横位置 y [m] (ロボット中心から)")
    axes[0].set_ylim(0, max(spec.height, heights[-1]) + 0.05)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mobile-dual-arm-reach"))
    parser.add_argument("--stop-y", type=float, default=None, help="World y of the robot (default: bookcase centre).")
    parser.add_argument("--y-step", type=float, default=0.05)
    parser.add_argument("--y-half", type=float, default=1.0, help="Map half width [m].")
    parser.add_argument("--z-step", type=float, default=0.05)
    add_shelf_args(parser)
    args = parser.parse_args()
    spec = shelf_from_args(args)
    stop_y = spec.center_y if args.stop_y is None else args.stop_y
    ys = np.round(np.arange(-args.y_half, args.y_half + 1e-9, args.y_step), 4)
    heights = np.round(np.arange(0.10, 2.20 + 1e-9, args.z_step), 4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    result = solve_reach(spec, ys, heights, stop_y, args.output_dir / "cache")
    summary = summarize(spec, ys, result, stop_y)
    plot(spec, ys, heights, result, summary, args.output_dir / "reach.png")
    reach_height = {}
    for arm in ARMS:
        ok_z = [z for z, row in zip(heights, result["map"][arm]) if any(r.ok for r in row)]
        reach_height[arm] = None if not ok_z else [float(min(ok_z)), float(max(ok_z))]
    out = dict(
        shelf=spec.to_json(),
        stop_y=stop_y,
        lift_range_m=LIFT_RANGE,
        tools=[dict(name=t.name, pitch_deg=t.pitch_deg, grip_height=t.grip_height) for t in TOOLS],
        tcp_height_range_m=reach_height,
        **summary,
        seconds=time.time() - t0,
    )
    (args.output_dir / "reach.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for row in summary["levels"]:
        parts = []
        for arm in ARMS:
            st = row[arm]["stretch_m"]
            parts.append(f"{arm} " + ("-" if st is None else f"{st['width'] * 1000:4.0f}mm {row[arm]['grips']}"))
        print(
            f"[reach] level {row['level']} z={row['board_z']:.2f}: "
            + " | ".join(parts)
            + f" | covered {row['either']['covered_fraction'] * 100:.0f}% stops {row['either']['stops_for_width']}",
            flush=True,
        )
    print(f"[reach] wrote {args.output_dir / 'reach.json'} and reach.png ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
