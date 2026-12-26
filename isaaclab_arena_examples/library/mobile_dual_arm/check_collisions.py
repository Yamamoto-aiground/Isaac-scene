# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check where the arms hit the mast, the frame, the lift carriage or each other.

From the collision hulls of the robot USD, without physics:

* random joint angles within the limits at the lowest, middle and highest lift position: how often each arm
  hits the body or the other arm (at rest), and which links;
* each joint swept over its range from the rest pose and from a reaching pose: the angle ranges that stay clear;
* the lift swept over its travel with the arms at rest and in the reaching pose.

Writes ``collisions.json`` and ``collisions.png``.

    python -m isaaclab_arena_examples.library.mobile_dual_arm.check_collisions --output-dir outputs/mobile-dual-arm-collisions
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import time
from pathlib import Path

from isaaclab_arena_examples.library.mobile_dual_arm.reach import MIN_BODY, MIN_OTHER
from isaaclab_arena_examples.library.mobile_dual_arm.robot import (
    ARMS,
    LIFT_RANGE,
    arm_clearance,
    arm_link_points,
    load_arms,
    load_body,
    raised,
)

REACH_TCP = (-0.60, 0.25)
"""Reaching pose: TCP x [m] and height above the arm base [m], level tool, in line with the shoulder."""
CAP = 0.06
"""Distances beyond this are not resolved [m]."""


def reach_pose(chain) -> np.ndarray:
    """Return the joint angles of the reaching pose (``REACH_TCP``) of one arm."""
    rng = np.random.default_rng(0)
    seeds = [np.zeros(6)] + [rng.uniform(chain.lower, chain.upper) for _ in range(40)]
    y = chain.base[1] + chain.joints[0].origin[1]
    q = chain.ik((REACH_TCP[0], y, chain.base[2] + REACH_TCP[1]), np.eye(3), seeds)
    assert q is not None, f"{chain.arm}: no IK for the reaching pose"
    return q


def clearance(body, chains, arm, q, lift, other_q=None):
    """Return the Clearance of ``arm`` at ``q`` with the other arm at ``other_q`` (default rest), both at ``lift``."""
    other = ARMS[1 - ARMS.index(arm)]
    pts = arm_link_points(body, raised(chains[arm], lift), q)
    opts = arm_link_points(body, raised(chains[other], lift), np.zeros(6) if other_q is None else other_q)
    return arm_clearance(body, lift, pts, opts, None, cap=CAP)


def hits(c) -> list[str]:
    """Return the contacts of a Clearance: 'body:<arm link>-<body link>' and 'arm:<link>-<link>'."""
    out = []
    if c.body < MIN_BODY:
        out.append(f"body:{c.body_pair[0]}-{c.body_pair[1]}")
    if c.other_arm < MIN_OTHER:
        out.append(f"arm:{c.other_pair[0]}-{c.other_pair[1]}")
    return out


def sample(body, chains, arm, lift, n, rng):
    """Return the random-pose statistics of one arm at one lift position."""
    chain = chains[arm]
    qs = rng.uniform(chain.lower, chain.upper, (n, 6))
    counts, examples, free = {}, {}, 0
    q12_hit = []
    for q in qs:
        h = hits(clearance(body, chains, arm, q, lift))
        free += not h
        q12_hit.append((q[0], q[1], bool(h)))
        for name in h:
            kind = name.split(":")[0] + ":" + name.split(":")[1].split("-")[-1].replace(f"{arm}_", "")
            counts[kind] = counts.get(kind, 0) + 1
            examples.setdefault(name, np.degrees(q).round(1).tolist())
    return dict(
        samples=n,
        collision_free_fraction=free / n,
        hits_by_target=dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        example_poses_deg=dict(list(examples.items())[:12]),
    ), np.array(q12_hit)


def sweep(body, chains, arm, start, lift, step_deg=2.0):
    """Return per joint the clear angle ranges [deg] and the first contact on each side of ``start``."""
    chain = chains[arm]
    out = {}
    for k, joint in enumerate(chain.joints):
        angles = np.arange(np.degrees(joint.lower), np.degrees(joint.upper) + 1e-9, step_deg)
        ok, contact = [], []
        for a in angles:
            q = np.array(start, float)
            q[k] = np.radians(a)
            h = hits(clearance(body, chains, arm, q, lift))
            ok.append(not h)
            contact.append(h[0] if h else "")
        ok = np.array(ok)
        a0 = int(np.argmin(np.abs(angles - np.degrees(start[k]))))
        lo, hi = a0, a0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < len(angles) - 1 and ok[hi + 1]:
            hi += 1
        out[joint.name] = dict(
            limit_deg=[float(np.degrees(joint.lower)), float(np.degrees(joint.upper))],
            clear_from_start_deg=[float(angles[lo]), float(angles[hi])] if ok[a0] else None,
            stopped_low_by=contact[lo - 1] if lo > 0 else "limit",
            stopped_high_by=contact[hi + 1] if hi < len(angles) - 1 else "limit",
            clear_fraction=float(ok.mean()),
            angles=angles.tolist(),
            ok=ok.tolist(),
        )
    return out


def lift_sweep(body, chains, poses, step=0.02):
    """Return the body and arm-to-arm gaps of both arms over the lift travel for each {name: {arm: q}}."""
    lifts = np.arange(LIFT_RANGE[0], LIFT_RANGE[1] + 1e-9, step)
    out = {}
    for name, qs in poses.items():
        rows = []
        for lift in lifts:
            row = dict(lift=float(lift))
            for arm in ARMS:
                c = clearance(body, chains, arm, qs[arm], lift, other_q=qs[ARMS[1 - ARMS.index(arm)]])
                row[arm] = dict(
                    body_mm=min(c.body, CAP) * 1000, pair=list(c.body_pair), arm_mm=min(c.other_arm, CAP) * 1000
                )
            rows.append(row)
        out[name] = rows
    return out


def plot(samples, sweeps, lifts, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if any("Noto Sans CJK JP" in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 6)
    for n, arm in enumerate(ARMS):
        ax = fig.add_subplot(grid[0, 2 * n : 2 * n + 2])
        data = samples[arm]
        bins = (np.linspace(-145, 145, 30), np.linspace(-170, 0, 18))
        total, _, _ = np.histogram2d(np.degrees(data[:, 0]), np.degrees(data[:, 1]), bins=bins)
        hit, _, _ = np.histogram2d(np.degrees(data[:, 0]), np.degrees(data[:, 1]), bins=bins, weights=data[:, 2])
        frac = np.divide(hit, total, out=np.zeros_like(hit), where=total > 0)
        im = ax.imshow(frac.T, origin="lower", extent=(-145, 145, -170, 0), aspect="auto", cmap="Reds", vmin=0, vmax=1)
        ax.set_title(f"{arm}: ぶつかる割合\n(ランダム姿勢, 3 つの昇降位置)")
        ax.set_xlabel("joint1 旋回 [deg]")
        ax.set_ylabel("joint2 肩 [deg]")
        fig.colorbar(im, ax=ax)
    ax = fig.add_subplot(grid[0, 4:6])
    for name, rows in lifts.items():
        for arm, ls in zip(ARMS, ("-", "--")):
            ax.plot([r["lift"] for r in rows], [r[arm]["body_mm"] for r in rows], ls, label=f"{arm} {name}")
    ax.axhline(MIN_BODY * 1000, color="k", lw=0.8)
    ax.set_title("昇降の位置と機体までの最短距離")
    ax.set_xlabel("昇降 [m]")
    ax.set_ylabel("距離 [mm] (60 mm で打ち切り)")
    ax.legend(fontsize=8)
    for n, arm in enumerate(ARMS):
        ax = fig.add_subplot(grid[1, 3 * n : 3 * n + 3])
        for row, (start, data) in enumerate(sweeps[arm].items()):
            for k, (joint, d) in enumerate(data.items()):
                y = k * 2 + row * 0.8
                a, ok = np.array(d["angles"]), np.array(d["ok"])
                ax.scatter(a[ok], np.full(ok.sum(), y), s=4, color="#59a14f" if row == 0 else "#4e79a7")
                ax.scatter(a[~ok], np.full((~ok).sum(), y), s=4, color="#e15759")
        ax.set_yticks([k * 2 + 0.4 for k in range(6)], [f"joint{k + 1}" for k in range(6)])
        ax.set_xlabel("関節角 [deg] (赤: ぶつかる)")
        ax.set_title(f"{arm}: 1 関節ずつ動かしたとき\n(緑: 静止姿勢から, 青: 前に伸ばした姿勢から)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mobile-dual-arm-collisions"))
    parser.add_argument("--samples", type=int, default=1500, help="Random poses per arm and lift position.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chains, body = load_arms(), load_body()
    rng = np.random.default_rng(args.seed)
    lifts = {"low": LIFT_RANGE[0], "mid": 0.0, "high": LIFT_RANGE[1]}
    result = dict(lift_positions_m=lifts, min_body_gap_mm=MIN_BODY * 1000, min_arm_gap_mm=MIN_OTHER * 1000)
    rest = {
        arm: {
            n: [round(v * 1000, 1) for v in (c.body, c.other_arm)]
            for n, c in [("rest", clearance(body, chains, arm, np.zeros(6), 0.0))]
        }
        for arm in ARMS
    }
    result["rest_gaps_mm"] = rest
    random_stats, scatter = {}, {}
    for arm in ARMS:
        random_stats[arm], pts = {}, []
        for name, lift in lifts.items():
            stats, data = sample(body, chains, arm, lift, args.samples, rng)
            random_stats[arm][name] = stats
            pts.append(data)
            print(
                f"[collisions] {arm} lift {name}: {stats['collision_free_fraction'] * 100:.0f}% clear,"
                f" {stats['hits_by_target']}",
                flush=True,
            )
        scatter[arm] = np.vstack(pts)
    result["random"] = random_stats
    reach = {arm: reach_pose(chains[arm]) for arm in ARMS}
    result["reach_pose_deg"] = {arm: np.degrees(q).round(1).tolist() for arm, q in reach.items()}
    sweeps = {
        arm: {"rest": sweep(body, chains, arm, np.zeros(6), 0.0), "reach": sweep(body, chains, arm, reach[arm], 0.0)}
        for arm in ARMS
    }
    result["sweeps"] = {
        arm: {
            start: {j: {k: v for k, v in d.items() if k not in ("angles", "ok")} for j, d in data.items()}
            for start, data in s.items()
        }
        for arm, s in sweeps.items()
    }
    for arm in ARMS:
        for start, data in result["sweeps"][arm].items():
            for j, d in data.items():
                print(
                    f"[collisions] {j} from {start}: clear {d['clear_from_start_deg']} of {d['limit_deg']} "
                    f"(low: {d['stopped_low_by']}, high: {d['stopped_high_by']})",
                    flush=True,
                )
    lift_rows = lift_sweep(body, chains, {"rest": {a: np.zeros(6) for a in ARMS}, "reach": reach})
    result["lift_sweep"] = {
        name: {
            arm: dict(
                min_body_mm=min(r[arm]["body_mm"] for r in rows),
                at_lift=min(rows, key=lambda r: r[arm]["body_mm"])["lift"],
                pair=min(rows, key=lambda r: r[arm]["body_mm"])[arm]["pair"],
            )
            for arm in ARMS
        }
        for name, rows in lift_rows.items()
    }
    print(f"[collisions] lift sweep {json.dumps(result['lift_sweep'])}", flush=True)
    plot(scatter, sweeps, lift_rows, args.output_dir / "collisions.png")
    result["seconds"] = time.time() - t0
    (args.output_dir / "collisions.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[collisions] wrote {args.output_dir} ({result['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
