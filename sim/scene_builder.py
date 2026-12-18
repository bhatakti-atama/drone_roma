"""Procedural MuJoCo MjSpec room builder around bitcraze_crazyflie_2.

All MuJoCo accesses use MuJoCo 3.x named access (no mj_name2id / raw indexing).
Supports compiling once per worker and randomizing layouts/visuals in-place on MjModel.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "bitcraze_crazyflie_2"
CF2_XML_PATH = ASSETS_DIR / "cf2.xml"

PAD_COLORS: dict[str, tuple[float, float, float, float]] = {
    "red": (0.88, 0.16, 0.16, 1.0),
    "blue": (0.15, 0.38, 0.90, 1.0),
    "green": (0.14, 0.72, 0.28, 1.0),
    "yellow": (0.94, 0.80, 0.12, 1.0),
}

PAD_NAMES = tuple(f"pad_{c}" for c in PAD_COLORS)
MAX_OBSTACLES = 2
NUM_CLUTTER_BOXES = 5


@dataclass
class SceneLayout:
    """Episode-specific geometric layout for pads, obstacles, and drone start."""

    drone_start_pos: np.ndarray  # (3,)
    pad_positions: dict[str, np.ndarray]  # color -> (3,)
    obstacles: list[tuple[np.ndarray, np.ndarray]]  # list of (pos (3,), half_size (3,))


def _lookat_to_xyaxes(
    cam_pos: np.ndarray,
    lookat: np.ndarray,
    up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyaxes (6,), quat_wxyz (4,)) for a MuJoCo camera looking at target.

    In MuJoCo camera frame: +X is right, +Y is up, -Z is forward (into the scene).
    """
    if up is None:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward = lookat - cam_pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    cam_up = cam_up / np.linalg.norm(cam_up)

    # Rotation matrix whose columns are camera axes [right, cam_up, -forward]
    rot = np.column_stack([right, cam_up, -forward])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    xyaxes = np.concatenate([right, cam_up])
    return xyaxes, quat


def build_room_spec(cfg: dict[str, Any]) -> mujoco.MjSpec:
    """Build a MuJoCo MjSpec containing the Crazyflie 2 in a Kreo Owl Lite indoor room."""
    if not CF2_XML_PATH.exists():
        raise FileNotFoundError(f"Crazyflie 2 asset not found at {CF2_XML_PATH}")

    spec = mujoco.MjSpec.from_file(str(CF2_XML_PATH))

    # Physics & offscreen framebuffer sizing
    spec.option.timestep = float(cfg["physics"]["dt"])
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.visual.global_.offwidth = int(cfg["camera"]["capture_width"])
    spec.visual.global_.offheight = int(cfg["camera"]["capture_height"])
    spec.visual.quality.shadowsize = 2048

    # Upgrade Crazyflie moment actuators to realistic micro-quad torque authority
    # (Menagerie's default -1e-5 N*m is ~100x too weak for responsive velocity tracking)
    moment_gears = {
        "x_moment": [0.0, 0.0, 0.0, 0.0012, 0.0, 0.0],
        "y_moment": [0.0, 0.0, 0.0, 0.0, 0.0012, 0.0],
        "z_moment": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0006],
    }
    for act in spec.actuators:
        if act.name in moment_gears:
            act.gear = moment_gears[act.name]

    # Add high-contrast top canopy marker on cf2 body (mass-neutral visual geom)
    cf2_body = spec.body("cf2")
    cf2_body.add_geom(
        name="cf2_top_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.022],
        size=[0.032, 0.004, 0.0],
        rgba=[1.0, 0.25, 0.85, 1.0],  # High-contrast magenta canopy
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    # Small white front nose indicator (+Y in yaw=0 camera-aligned frame)
    cf2_body.add_geom(
        name="cf2_nose_marker",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.035, 0.020],
        size=[0.008, 0.0, 0.0],
        rgba=[1.0, 1.0, 1.0, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # Procedural floor texture & material (grid/tile cues help monocular depth)
    spec.add_texture(
        name="floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.78, 0.76, 0.72],
        rgb2=[0.66, 0.64, 0.60],
        width=512,
        height=512,
    )
    spec.add_material(
        name="floor_mat",
        textures=["floor_tex", "", "", "", "", "", "", "", "", ""],
        texrepeat=[4.0, 4.0],
        texuniform=True,
        reflectance=0.0,
        specular=0.0,
        shininess=0.0,
    )

    world = spec.worldbody
    arena = cfg["arena"]
    rx = float(arena["room_half_x"])
    ry = float(arena["room_half_y"])
    rh = float(arena["room_height"])

    # Floor plane
    world.add_geom(
        name="room_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, 0.0],
        size=[rx + 1.0, ry + 1.0, 0.1],
        material="floor_mat",
    )

    # 3 visible room walls (back +Y, left -X, right +X) + ceiling
    wall_t = 0.05
    wall_rgba = [0.88, 0.86, 0.82, 1.0]
    world.add_geom(
        name="wall_back",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, ry, rh / 2.0],
        size=[rx, wall_t, rh / 2.0],
        rgba=wall_rgba,
    )
    world.add_geom(
        name="wall_left",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-rx, 0.0, rh / 2.0],
        size=[wall_t, ry, rh / 2.0],
        rgba=wall_rgba,
    )
    world.add_geom(
        name="wall_right",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[rx, 0.0, rh / 2.0],
        size=[wall_t, ry, rh / 2.0],
        rgba=wall_rgba,
    )

    # Overhead lights with cast shadows enabled (directional avoids harsh floor spotlight washout)
    world.add_light(
        name="key_light",
        pos=[0.2, -0.4, rh - 0.1],
        dir=[-0.08, 0.15, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.65, 0.64, 0.62],
        ambient=[0.35, 0.35, 0.35],
        specular=[0.05, 0.05, 0.05],
        castshadow=True,
    )
    world.add_light(
        name="fill_light",
        pos=[-1.2, -1.5, rh - 0.2],
        dir=[0.4, 0.5, -0.8],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.22, 0.22, 0.24],
        ambient=[0.05, 0.05, 0.05],
        specular=[0.0, 0.0, 0.0],
        castshadow=False,
    )

    # Colored landing pads (visual only so drone never snags on pad rim)
    pad_r = float(cfg["tasks"]["pad_radius_m"])
    for color, rgba in PAD_COLORS.items():
        world.add_geom(
            name=f"pad_{color}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, -1.0],  # Placed per episode
            size=[pad_r, 0.006, 0.0],
            rgba=list(rgba),
            contype=0,
            conaffinity=0,
        )

    # Dynamic obstacle pillars (collidable, moved off-scene when unused)
    for i in range(MAX_OBSTACLES):
        world.add_geom(
            name=f"obs_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, -5.0],
            size=[0.14, 0.14, 0.55],
            rgba=[0.42, 0.36, 0.30, 1.0],
            contype=1,
            conaffinity=1,
        )

    # Background room furniture/clutter blocks outside active flight zone (visual DR)
    for i in range(NUM_CLUTTER_BOXES):
        world.add_geom(
            name=f"clutter_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, ry - 0.25, -5.0],
            size=[0.25, 0.20, 0.35],
            rgba=[0.55, 0.48, 0.42, 1.0],
            contype=0,
            conaffinity=0,
        )

    # Fixed exocentric room camera matched to Kreo Owl Lite (fovy=40.6 deg @ 16:9)
    cam_cfg = cfg["camera"]
    cam_pos = np.array(cam_cfg["pos"], dtype=np.float64)
    cam_lookat = np.array(cam_cfg["lookat"], dtype=np.float64)
    xyaxes, _ = _lookat_to_xyaxes(cam_pos, cam_lookat)
    world.add_camera(
        name=cam_cfg["name"],
        pos=cam_pos.tolist(),
        xyaxes=xyaxes.tolist(),
        fovy=float(cam_cfg["fovy_deg"]),
    )

    return spec


def compile_room_model(cfg: dict[str, Any]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the procedural room MjSpec into (MjModel, MjData)."""
    spec = build_room_spec(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def apply_layout_and_dr(
    model: mujoco.MjModel,
    cfg: dict[str, Any],
    layout: SceneLayout,
    rng: np.random.Generator,
    base_cf2_mass: float,
) -> dict[str, Any]:
    """Apply episode layout and domain randomization in-place on MjModel.

    Returns a dict of sampled DR parameters for episode metadata logging.
    """
    dr = cfg["domain_randomization"]
    dr_enabled = bool(dr.get("enabled", True))

    # 1. Place colored pads (with subtle color jitter if DR enabled)
    for color, base_rgba in PAD_COLORS.items():
        geom = model.geom(f"pad_{color}")
        if color in layout.pad_positions:
            pos = layout.pad_positions[color]
            geom.pos[:] = [pos[0], pos[1], 0.006]
        else:
            geom.pos[:] = [0.0, 0.0, -5.0]
        rgba = np.array(base_rgba, dtype=np.float32)
        if dr_enabled:
            rgba[:3] = np.clip(rgba[:3] + rng.uniform(-0.06, 0.06, size=3), 0.05, 0.98)
        geom.rgba[:] = rgba

    # 2. Place obstacles
    for i in range(MAX_OBSTACLES):
        geom = model.geom(f"obs_{i}")
        if i < len(layout.obstacles):
            obs_pos, obs_half = layout.obstacles[i]
            geom.pos[:] = obs_pos
            geom.size[:] = obs_half
            if dr_enabled:
                tone = rng.uniform(0.25, 0.65, size=3)
                geom.rgba[:] = [tone[0], tone[1], tone[2], 1.0]
        else:
            geom.pos[:] = [0.0, 0.0, -5.0]

    # 3. Randomize background room clutter along back/side walls (outside active zone)
    arena = cfg["arena"]
    rx = float(arena["room_half_x"])
    ry = float(arena["room_half_y"])
    for i in range(NUM_CLUTTER_BOXES):
        geom = model.geom(f"clutter_{i}")
        if dr_enabled and rng.random() < 0.75:
            side = int(rng.integers(0, 3))
            hx = float(rng.uniform(0.15, 0.35))
            hy = float(rng.uniform(0.15, 0.30))
            hz = float(rng.uniform(0.20, 0.65))
            if side == 0:  # Back wall
                cx = float(rng.uniform(-rx + 0.4, rx - 0.4))
                cy = ry - hy - 0.08
            elif side == 1:  # Left wall
                cx = -rx + hx + 0.08
                cy = float(rng.uniform(-0.8, ry - 0.5))
            else:  # Right wall
                cx = rx - hx - 0.08
                cy = float(rng.uniform(-0.8, ry - 0.5))
            geom.pos[:] = [cx, cy, hz]
            geom.size[:] = [hx, hy, hz]
            # Neutral indoor furniture tones (wood/gray/beige) so clutter never mimics colored pads
            base_tone = float(rng.uniform(0.32, 0.62))
            tint = rng.uniform(-0.05, 0.05, size=3)
            c = np.clip(base_tone + tint, 0.20, 0.72)
            geom.rgba[:] = [c[0], c[1], c[2], 1.0]
        else:
            geom.pos[:] = [0.0, 0.0, -5.0]

    # 4. Randomize walls & lights
    if dr_enabled:
        wall_rgb = rng.uniform(0.68, 0.94, size=3)
        for wname in ("wall_back", "wall_left", "wall_right"):
            model.geom(wname).rgba[:] = [wall_rgb[0], wall_rgb[1], wall_rgb[2], 1.0]

        intensity = float(rng.uniform(0.50, 0.78))
        ambient = float(rng.uniform(*dr["ambient_range"]))
        warmth = rng.uniform(-0.04, 0.04, size=3)
        key_light = model.light("key_light")
        key_light.pos[:] = [
            float(rng.uniform(-0.7, 0.7)),
            float(rng.uniform(-0.8, 0.4)),
            float(arena["room_height"]) - 0.1,
        ]
        key_light.diffuse[:] = np.clip(intensity + warmth, 0.35, 0.85)
        key_light.ambient[:] = [ambient, ambient, ambient]

    # 5. Randomize camera pose & FOV (Kreo Owl Lite placement jitter)
    cam_cfg = cfg["camera"]
    cam_pos = np.array(cam_cfg["pos"], dtype=np.float64)
    cam_lookat = np.array(cam_cfg["lookat"], dtype=np.float64)
    cam_fovy = float(cam_cfg["fovy_deg"])
    if dr_enabled:
        cam_pos = cam_pos + rng.uniform(-dr["camera_pos_jitter_m"], dr["camera_pos_jitter_m"], size=3)
        cam_lookat = cam_lookat + rng.uniform(
            -dr["camera_lookat_jitter_m"], dr["camera_lookat_jitter_m"], size=3
        )
        cam_fovy += float(rng.uniform(-dr["camera_fovy_jitter_deg"], dr["camera_fovy_jitter_deg"]))

    _, cam_quat = _lookat_to_xyaxes(cam_pos, cam_lookat)
    cam = model.cam(cam_cfg["name"])
    cam.pos[:] = cam_pos
    cam.quat[:] = cam_quat
    cam.fovy[:] = cam_fovy

    # 6. Randomize drone mass (simulates battery weight / thrust-to-weight shift)
    mass_scale = float(rng.uniform(*dr["mass_scale_range"])) if dr_enabled else 1.0
    model.body("cf2").mass[:] = base_cf2_mass * mass_scale

    return {
        "mass_scale": mass_scale,
        "cam_pos": cam_pos.tolist(),
        "cam_lookat": cam_lookat.tolist(),
        "cam_fovy": cam_fovy,
    }
