"""Volumetric reflectivity field for the ``opus_a`` Among Us SVG reconstruction.

This module depthifies the SVG solution produced on the 640x598 ``frame_00``
crewmate target (bent "twerk" pose) into a resolution-independent acoustic /
EM reflectivity volume.

Every solid is expressed in a *reference frame* of 640 x 598 x 420 units
(width x height x depth).  A requested ``(depth, height, width)`` grid is
mapped onto that reference frame through normalised ``[0, 1]^3`` coordinates,
so the silhouette is identical at any resolution.

Geometry constants below are the values measured directly off the target
raster while fitting the SVG (see the measurement notes next to each one):

    body silhouette bbox   x[60, 631]  y[88, 557]     area 198847 px
    body centroid          (341.5, 325.1)
    body inertia ellipse   semi-axes 287.9 x 227.7, major axis at 25.31 deg
    backpack outline       x[148, 401] y[103, 245]  -> c (274.5, 174)
    visor highlight patch  x[33, 86]   y[224, 264]  -> c (59.5, 244)
    silhouette foot span   y = 547 spans x[209, 410]

Only ``numpy`` is used and no file I/O is performed.
"""

import numpy as np

__all__ = ["reflectivity_volume"]

# --- reference frame -------------------------------------------------------
REF_W = 640.0            # target frame width  (px)
REF_H = 598.0            # target frame height (px)
REF_D = 420.0            # chosen front-to-back extent, same px units

# --- measured silhouette ---------------------------------------------------
BODY_CX, BODY_CY = 341.5 + 3.5, 325.1        # centroid of the yellow mask
BODY_ANG_DEG = 25.31                         # inertia major axis
BODY_A = 290.0                               # semi-major (in-plane)
BODY_B = 216.0                               # semi-minor (in-plane)
BODY_CZ, BODY_DZ = 195.0, 165.0              # depth centre / semi-depth
BODY_N = 2.35                                # superellipsoid exponent (boxy)

HEAD_C = (170.0, 230.0, 195.0)               # upper-left lobe (hood/shoulder)
HEAD_R = (110.0, 110.0, 112.0)

LEG_A_C = (245.0, 466.0, 200.0)              # front leg lobe
LEG_A_R = (78.0, 80.0, 95.0)
LEG_B_C = (410.0, 460.0, 200.0)              # rear leg lobe
LEG_B_R = (85.0, 86.0, 100.0)

PACK_C = (274.5, 174.0, 320.0)               # backpack, protrudes backward
PACK_H = (126.5, 71.0, 85.0)
PACK_ROUND = 34.0

VISOR_C = (108.0, 238.0, 95.0)               # visor lens, bulges frontward
VISOR_R = (72.0, 54.0, 80.0)

# --- material response -----------------------------------------------------
SHELL_W = 27.0           # shell thickness (reference px)
BODY_CORE, BODY_SHELL = 0.22, 0.63   # shell peaks at 0.85
LEG_CORE, LEG_SHELL = 0.20, 0.52     # shell peaks at 0.72
PACK_CORE, PACK_SHELL = 0.16, 0.46   # shell peaks at 0.62
VISOR_CORE, VISOR_SHELL = 0.40, 0.58 # shell peaks at 0.98
RIM_VALUE = 0.09         # dark inset groove around the visor
K_HEAD, K_LEG, K_PACK = 46.0, 26.0, 26.0


def _smin(a, b, k):
    """Polynomial smooth minimum of two signed distance fields."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def _ellipsoid(px, py, pz, r, n=2.0):
    """Approximate signed distance to an (super)ellipsoid centred at origin."""
    ax = np.abs(px) / r[0]
    ay = np.abs(py) / r[1]
    az = np.abs(pz) / r[2]
    if n == 2.0:
        f = np.sqrt(ax * ax + ay * ay + az * az)
    else:
        f = (ax ** n + ay ** n + az ** n) ** (1.0 / n)
    return (f - 1.0) * (float(r[0] * r[1] * r[2]) ** (1.0 / 3.0))


def _round_box(px, py, pz, h, rad):
    """Signed distance to an axis-aligned rounded box centred at origin."""
    qx = np.abs(px) - (h[0] - rad)
    qy = np.abs(py) - (h[1] - rad)
    qz = np.abs(pz) - (h[2] - rad)
    ox = np.maximum(qx, 0.0)
    oy = np.maximum(qy, 0.0)
    oz = np.maximum(qz, 0.0)
    outside = np.sqrt(ox * ox + oy * oy + oz * oz)
    inside = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
    return outside + inside - rad


def _shell(sdf, width=SHELL_W):
    """Surface-weighted term: 1 on the boundary, decaying into the interior."""
    t = sdf / width
    return np.exp(-t * t)


def reflectivity_volume(depth, height, width):
    """Return a ``(depth, height, width)`` float32 reflectivity field in [0, 1].

    The array axes are ``(front-to-back, top-to-bottom, left-to-right)``.
    Voxels outside the crewmate are exactly ``0.0``.
    """
    depth, height, width = int(depth), int(height), int(width)
    if depth < 1 or height < 1 or width < 1:
        raise ValueError("depth, height and width must all be >= 1")

    # Normalised [0,1]^3 cell centres mapped into the reference frame.
    x = (((np.arange(width, dtype=np.float32) + 0.5) / width) * REF_W).reshape(1, 1, width)
    y = (((np.arange(height, dtype=np.float32) + 0.5) / height) * REF_H).reshape(1, height, 1)
    z = (((np.arange(depth, dtype=np.float32) + 0.5) / depth) * REF_D).reshape(depth, 1, 1)

    # --- torso: superellipsoid rotated in the image plane ------------------
    ang = np.deg2rad(BODY_ANG_DEG)
    ca, sa = np.float32(np.cos(ang)), np.float32(np.sin(ang))
    dx = x - np.float32(BODY_CX)
    dy = y - np.float32(BODY_CY)
    px = dx * ca + dy * sa
    py = -dx * sa + dy * ca
    pz = z - np.float32(BODY_CZ)
    torso = _ellipsoid(px, py, pz, (BODY_A, BODY_B, BODY_DZ), BODY_N)
    del px, py

    head = _ellipsoid(x - HEAD_C[0], y - HEAD_C[1], z - HEAD_C[2], HEAD_R)
    body = _smin(torso, head, K_HEAD)
    del torso, head

    leg_a = _ellipsoid(x - LEG_A_C[0], y - LEG_A_C[1], z - LEG_A_C[2], LEG_A_R)
    leg_b = _ellipsoid(x - LEG_B_C[0], y - LEG_B_C[1], z - LEG_B_C[2], LEG_B_R)
    legs = _smin(leg_a, leg_b, 12.0)
    del leg_a, leg_b

    pack = _round_box(x - PACK_C[0], y - PACK_C[1], z - PACK_C[2], PACK_H, PACK_ROUND)
    visor = _ellipsoid(x - VISOR_C[0], y - VISOR_C[1], z - VISOR_C[2], VISOR_R)

    # --- occupancy: smooth union of every part -----------------------------
    solid = _smin(body, legs, K_LEG)
    solid = _smin(solid, pack, K_PACK)
    solid = _smin(solid, visor, 14.0)

    inside = solid < 0.0

    # --- per-material reflectivity ----------------------------------------
    out = np.zeros((depth, height, width), dtype=np.float32)

    body_field = (BODY_CORE + BODY_SHELL * _shell(_smin(body, pack, K_PACK))).astype(np.float32)
    leg_field = (LEG_CORE + LEG_SHELL * _shell(legs, 22.0)).astype(np.float32)
    pack_field = (PACK_CORE + PACK_SHELL * _shell(pack, 20.0)).astype(np.float32)
    visor_field = (VISOR_CORE + VISOR_SHELL * _shell(visor, 18.0)).astype(np.float32)

    out[inside] = body_field[inside]
    del body_field

    leg_sel = inside & (legs < np.minimum(body, pack) + 6.0)
    out[leg_sel] = leg_field[leg_sel]
    del leg_field, leg_sel

    pack_sel = inside & (pack < np.minimum(body, legs) + 6.0)
    out[pack_sel] = pack_field[pack_sel]
    del pack_sel, pack_field, legs

    # Dark inset groove hugging the visor rim, then the visor lens itself.
    rim = inside & (visor > -8.0) & (visor < 16.0) & (z < np.float32(VISOR_C[2] + VISOR_R[2] * 0.85))
    out[rim] = np.float32(RIM_VALUE)
    del rim

    visor_sel = inside & (visor < -8.0)
    out[visor_sel] = visor_field[visor_sel]
    del visor_sel, visor_field, visor, body, pack

    out[~inside] = 0.0
    np.clip(out, 0.0, 1.0, out=out)
    return out
