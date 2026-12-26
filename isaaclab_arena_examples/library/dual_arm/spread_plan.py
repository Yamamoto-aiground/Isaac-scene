# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Plan the two-handed shelving: armB opens a gap that is too narrow for the book, armA inserts the book.

The slot in the row starts narrower than the book. armB puts its closed fingers, turned so they form an upright
wedge, into the slot just above the board and pushes the books on its side away along the board. It holds them
there while armA brings the book from the cart and slides it in beside armB's fingers. armB backs out after armA
lets go, and armA pushes the spine flush.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation

from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain
from isaaclab_arena_examples.library.dual_arm.shelving_plan import (
    B_PARK,
    B_PARK_ROUTE,
    FINGER_OPEN,
    FINGER_SQUEEZE,
    BookGeometry,
    Planner,
    Segment,
    hold,
    joint_move,
    plan_arm_a,
    tool_rotation,
)
from isaaclab_arena_examples.library.dual_arm.shelving_scene import ShelfLayout

FINGERTIP = 0.022
"""TCP to the closed fingertips along the tool axis [m]."""
SPREAD_VIA = (-0.06, -0.25, 1.20, 0.5)
"""armA's transfer via point (TCP position and fraction of the book turn); armB is parked while armA passes it."""
WAIT_OFFSET = (0.14, 0.0, 0.15)
"""Where armA waits with the book while armB opens the slot, from its insertion start: above and beside the
slot, clear of armB's forearm. armA then brings the book straight down to the insertion start [m]."""
B_REACH_VIA = np.radians([-30.0, 0.0, -100.0, 0.0, 0.0, 90.0])
"""armB joint waypoint from its parked pose to the slot, clear of the shelf row."""


@dataclass(frozen=True)
class SpreadGeometry:
    """Where armB's wedge goes and how far it pushes, in the robot frame [m] (angles in degrees)."""

    initial_gap: float = 0.044
    """Clear width of the slot before armB opens it (the book is 50 mm thick)."""
    book_gap: float = 0.0005
    """Gap between the row's books: a packed row, so the first pushed book cannot turn on its own."""
    depth: float = 0.052
    """Fingertip depth behind the row's spines while pushing."""
    tip_height: float = 0.025
    """Fingertip height above the board while pushing (low, so the pushed books slide instead of tipping)."""
    pitch_deg: float = 15.0
    """Tool axis below horizontal."""
    yaw_deg: float = -15.5
    """Tool axis turn about the vertical, tip towards the pushed books: the wedge's flank on their side then runs
    straight into the row. Pushed by a flank slanted across the row, the books turn until they lie along it."""
    entry_offset: float = -0.013
    """Fingertip offset from the slot centre while entering, so the wedge clears both sides once turned."""
    wedge_half: float = 0.0171
    """Half width of the wedge where it passes the spine plane (the pushed book's corner rests there)."""
    hand_half: float = 0.0385
    """Half width of armB's wrist housing across the slot."""
    book_clearance: float = 0.08
    """Gap between armB's wrist housing and the inserted book's side: armB's forearm swings out over the slot
    once the wedge is turned, and must stay clear of the book coming down."""
    right_clearance: float = 0.007
    """Gap between the inserted book and the first book on armA's side."""
    pre_distance: float = 0.06
    """Fingertip distance in front of the spines before entering."""
    exit_distance: float = 0.09
    """Distance armB backs out along its tool axis after armA lets go."""
    relieve: float = 0.003
    """Sideways back-off before armB backs out, so it does not drag the pushed book."""
    stage_rise: float = 0.05
    """armB waits this far above its entry point, in front of the books it will push, while armA leaves rest."""


def spread_layout(geometry: SpreadGeometry = SpreadGeometry(), slot_x: float = 0.06) -> ShelfLayout:
    """Return the shelf layout whose slot starts ``geometry.initial_gap`` wide around ``slot_x``.

    The row stands against a back board: armB can only push it near the spines, which alone would turn it.
    """
    return ShelfLayout(slot_x=slot_x, slot_width=geometry.initial_gap, book_gap=geometry.book_gap, back_stop=True)


def spread_targets(layout: ShelfLayout, book: BookGeometry, geometry: SpreadGeometry) -> dict:
    """Return the wedge positions and the book's slot centre once the slot is open.

    Returns:
        ``wedge_start_x`` and ``wedge_end_x`` (wedge centre before and after pushing), ``insert_x`` (centre of
        the inserted book), ``push`` (how far the first pushed book moves) and ``open_gap`` (slot width when open).
    """
    right_face = layout.slot_x + layout.slot_width / 2
    left_face = layout.slot_x - layout.slot_width / 2
    insert_x = right_face - geometry.right_clearance - book.thickness / 2
    wedge_end_x = insert_x - book.thickness / 2 - geometry.book_clearance - geometry.hand_half
    open_left = wedge_end_x - geometry.wedge_half
    return dict(
        wedge_start_x=layout.slot_x,
        wedge_end_x=wedge_end_x,
        insert_x=insert_x,
        push=left_face - open_left,
        open_gap=right_face - open_left,
    )


def plan_spread_shelving(
    arm_a: ArmChain,
    arm_b: ArmChain,
    layout: ShelfLayout,
    book: BookGeometry = BookGeometry(),
    geometry: SpreadGeometry = SpreadGeometry(),
    *,
    grip_angle_deg: float = -30.0,
    turn_deg: float = 180.0,
    via: tuple[float, float, float, float] = SPREAD_VIA,
    speed: float = 1.0,
):
    """Return the segments of the two-handed shelving and its planning metadata.

    armB first folds down beside the cart. armA takes the book from the cart bin and waits with it high in
    front of the slot while armB opens the slot; armB holds it open while armA lowers and inserts the book,
    lets go and backs off; armB backs out and goes to rest; armA pushes the spine flush and goes to rest.

    Args:
        arm_a: armA chain (takes and inserts the book).
        arm_b: armB chain (opens and holds the slot).
        layout: Working shelf layout (its slot is the narrow starting gap).
        book: The cart book.
        geometry: armB's wedge placement.
        grip_angle_deg: armA's corner-grip pitch below horizontal (negative is down).
        turn_deg: Yaw of the book between the bin and the shelf.
        via: armA's transfer via point (TCP position and fraction of the book turn).
        speed: Duration divisor.

    Returns:
        List of segments and a dict of planning metadata.
    """
    targets = spread_targets(layout, book, geometry)
    pa, pb = Planner(arm_a), Planner(arm_b)
    a_paths = plan_arm_a(
        pa,
        layout,
        book,
        insert_x=targets["insert_x"],
        grip_angle_deg=grip_angle_deg,
        turn_deg=turn_deg,
        via=via,
        wait_offset=WAIT_OFFSET,
    )

    pitch = np.radians(geometry.pitch_deg)
    d_b = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])  # into the shelf, down
    # Fingers close up-down, so the closed pair is an upright wedge across the slot.
    r_b = tool_rotation(d_b, np.cross(d_b, (1.0, 0.0, 0.0)))

    yaw = Rotation.from_euler("z", geometry.yaw_deg, degrees=True).as_matrix()
    d_turned, r_turned = yaw @ d_b, yaw @ r_b

    def wedge_tcp(x, depth, d=d_b):
        tip = np.array([x, layout.spine_y - depth, layout.board_z + geometry.tip_height])
        return tip - d * FINGERTIP

    # Enter level: the fingertip runs along -Y at the push height, starting in front of the spines.
    x_in = targets["wedge_start_x"] + geometry.entry_offset
    tcp_in = wedge_tcp(x_in, geometry.depth)
    tcp_pre = wedge_tcp(x_in, -geometry.pre_distance)
    tcp_open = wedge_tcp(targets["wedge_end_x"], geometry.depth, d_turned)
    tcp_stage = wedge_tcp(targets["wedge_end_x"], -geometry.pre_distance) + [0.0, 0.0, geometry.stage_rise]
    q_b_pre = pb.solve(tcp_pre, r_b, near=np.radians([30.0, -100.0, -30.0, -50.0, 30.0, 100.0]))
    to_pre = pb.line(q_b_pre, tcp_stage, r_b)[::-1]
    q_b_stage = to_pre[0]
    # Enter straight, then turn the wedge about its tip (the turned pose is out of reach in front of the row).
    enter = pb.line(q_b_pre, tcp_in, r_b)
    turn = pb.line(enter[-1], wedge_tcp(x_in, geometry.depth, d_turned), r_turned)
    spread = pb.line(turn[-1], tcp_open, r_turned, step=0.003)
    relieve = pb.line(spread[-1], tcp_open + [geometry.relieve, 0.0, 0.0], r_turned)
    exit_ = pb.line(relieve[-1], tcp_open + [geometry.relieve, 0.0, 0.0] - d_turned * geometry.exit_distance, r_turned)

    rest = np.zeros(6)
    park_route = np.vstack([rest, B_PARK_ROUTE, B_PARK])
    f_closed = max(0.0, book.thickness / 2 - FINGER_SQUEEZE)
    k = 1.0 / speed
    qb_hold = spread[-1]
    p = a_paths
    b_reach = np.vstack([joint_move(B_PARK, B_REACH_VIA, 8), joint_move(B_REACH_VIA, q_b_stage, 8)[1:]])
    qa_wait = p["descend"][0]
    segs = [
        Segment("settle", 1.0, hold(rest), hold(rest), (0, 0), (0, 0), hold=0.5),
        Segment("b_park", 4.0 * k, hold(rest), park_route, (0, 0), (0, 0)),
        Segment("a_reach", 4.0 * k, joint_move(rest, p["q_pre"], 10), hold(B_PARK), (0, FINGER_OPEN), (0, 0)),
        Segment("a_approach", 2.0 * k, p["approach"], hold(B_PARK), (FINGER_OPEN, FINGER_OPEN), (0, 0)),
        Segment("a_close", 1.0, hold(p["q_grip"]), hold(B_PARK), (FINGER_OPEN, f_closed), (0, 0), hold=0.8),
        Segment("a_lift", 1.5 * k, p["lift"], hold(B_PARK), (f_closed, f_closed), (0, 0)),
        Segment("a_pull", 3.0 * k, p["pull"], hold(B_PARK), (f_closed, f_closed), (0, 0)),
        Segment("a_swing_up", 3.0 * k, p["swing_up"], hold(B_PARK), (f_closed, f_closed), (0, 0)),
        Segment("a_swing_down", 3.0 * k, p["swing_down"], hold(B_PARK), (f_closed, f_closed), (0, 0)),
        # armA waits with the book high in front of the slot while armB opens it.
        Segment("b_reach", 4.0 * k, hold(qa_wait), b_reach, (f_closed, f_closed), (0, 0)),
        Segment("b_to_slot", 2.0 * k, hold(qa_wait), to_pre, (f_closed, f_closed), (0, 0)),
        Segment("b_enter", 2.5 * k, hold(qa_wait), enter, (f_closed, f_closed), (0, 0), hold=0.3),
        Segment("b_turn", 1.5 * k, hold(qa_wait), turn, (f_closed, f_closed), (0, 0), hold=0.2),
        Segment("b_spread", 5.0 * k, hold(qa_wait), spread, (f_closed, f_closed), (0, 0), hold=0.5),
        Segment("a_descend", 3.0 * k, p["descend"], hold(qb_hold), (f_closed, f_closed), (0, 0)),
        Segment("a_insert", 3.0 * k, p["insert"], hold(qb_hold), (f_closed, f_closed), (0, 0), hold=0.5),
        Segment("a_release", 1.0, hold(p["insert"][-1]), hold(qb_hold), (f_closed, FINGER_OPEN), (0, 0), hold=0.5),
        Segment("a_retreat", 1.5 * k, p["retreat"], hold(qb_hold), (FINGER_OPEN, FINGER_OPEN), (0, 0)),
        Segment("b_relieve", 0.5 * k, hold(p["retreat"][-1]), relieve, (FINGER_OPEN, FINGER_OPEN), (0, 0)),
        Segment("b_exit", 2.0 * k, hold(p["retreat"][-1]), exit_, (FINGER_OPEN, FINGER_OPEN), (0, 0)),
        Segment("b_home", 4.0 * k, hold(p["retreat"][-1]), joint_move(exit_[-1], rest, 10), (FINGER_OPEN, 0), (0, 0)),
        Segment("a_to_push", 2.0 * k, p["to_push"], hold(rest), (0, 0), (0, 0)),
        Segment("a_push", 3.0 * k, p["push"], hold(rest), (0, 0), (0, 0), hold=0.5),
        Segment("a_push_back", 1.0 * k, p["push_back"], hold(rest), (0, 0), (0, 0)),
        Segment("a_home", 3.0 * k, joint_move(p["push_back"][-1], rest, 10), hold(rest), (0, 0), (0, 0), hold=1.0),
    ]
    meta = dict(
        mode="spread",
        grip_angle_deg=grip_angle_deg,
        turn_deg=turn_deg,
        finger_closed_m=f_closed,
        pick_corner=p["corner"].tolist(),
        grip_tcp=p["grip"].tolist(),
        via_tcp=p["via"].tolist(),
        place_corner=p["place_corner"].tolist(),
        insert_end_tcp=p["insert_end"].tolist(),
        push_end_tcp=p["push_end"].tolist(),
        spine_pre_y=p["spine_pre"],
        spine_target_y=layout.spine_y,
        spread=dict(targets, geometry=geometry.__dict__, wedge_open_tcp=tcp_open.tolist()),
    )
    return segs, meta
