"""Volumetric reflectivity field for the ``opus_b`` Among Us SVG reconstruction.

The 2D solution submitted to the SVG bench is a 640x598 frame of a yellow
crewmate bent into the "twerk" pose.  Every planar coordinate used below was
measured directly off that frame (and is the same number the SVG builder
emitted), so the width/height silhouette of this volume is the silhouette of
the SVG solution:

* ``_BODY_PX``      -- the traced yellow-body contour (69 points, pixel space).
* ``_OUTLINE_PX``   -- half of the black keyline width (31 px stroke), the
                       amount the drawn silhouette extends past the yellow.
* ``_PACK_PX``      -- the backpack quad ``(281,76) (407,162) (224,241)
                       (158,142)`` with its 15 px keyline.
* ``_VISOR_*``      -- the visor ellipse ``c=(60.8,243.5) r=(33.5,14.5)``
                       rotated -32 deg, plus its 16 px black ring.
* ``_CREASE_*``     -- the leg-separation crease that runs from (183,277)
                       down to (138,346) in the drawing.

The third axis is synthesised: the planar drawing is lifted into a rounded
solid whose half-thickness follows the in-plane distance field, the backpack
becomes a rounded box protruding out of the back, the visor becomes a lens
that bulges out of the front of a raised head lobe, and the crease becomes a
depth-wise groove that splits the lower body into two leg lobes (in this pose
the legs occlude one another, so they separate front-to-back rather than
side-to-side -- which is exactly why the planar silhouette shows a crease and
not a gap).

Everything is computed in normalised coordinates, so any ``(depth, height,
width)`` sampling of the same continuous field is returned.
"""

import numpy as np

__all__ = ["reflectivity_volume"]

# ---------------------------------------------------------------------------
# Measured planar geometry (pixels in the original 640 x 598 frame).
# ---------------------------------------------------------------------------

_IMG_W = 640.0
_IMG_H = 598.0

# Traced contour of the yellow body region of the SVG solution.
_BODY_PX = [
    (186, 89), (160, 94), (143, 99), (111, 114), (89, 129), (86, 134),
    (76, 144), (67, 159), (61, 184), (61, 204), (63, 209), (101, 214),
    (105, 219), (107, 224), (107, 234), (100, 244), (77, 264), (75, 269),
    (83, 284), (96, 299), (98, 304), (125, 334), (135, 344), (148, 349),
    (148, 364), (143, 374), (137, 394), (134, 424), (135, 469), (139, 484),
    (146, 499), (152, 509), (166, 524), (191, 539), (215, 549), (240, 554),
    (268, 557), (347, 557), (402, 549), (424, 544), (444, 539), (487, 524),
    (510, 514), (537, 499), (571, 474), (605, 434), (619, 409), (627, 389),
    (631, 369), (631, 349), (628, 329), (621, 304), (611, 279), (597, 254),
    (582, 234), (563, 214), (553, 204), (545, 199), (543, 194), (497, 164),
    (478, 154), (445, 139), (397, 124), (371, 119), (319, 114), (299, 104),
    (231, 99), (230, 94), (211, 89),
]

# Half of the 31 px black keyline: how far the drawn silhouette reaches
# outside the yellow fill.
_OUTLINE_PX = 15.5

# Backpack quad (SVG vertices) and half of its 15 px keyline.
_PACK_PX = [(281.0, 76.0), (407.0, 162.0), (224.0, 241.0), (158.0, 142.0)]
_PACK_KEY_PX = 7.5

# Visor ellipse of the SVG plus its black ring.
_VISOR_CX, _VISOR_CY = 60.8, 243.5
_VISOR_RX, _VISOR_RY = 33.5, 14.5
_VISOR_ANGLE_DEG = -32.0
_VISOR_RING_PX = 16.0

# Leg crease of the SVG: the tapered black wedge (183,277) -> (138,346).  The
# leg split fans out downward from its tip.
_CREASE_TIP = (183.0, 277.0)
_CREASE_R0 = 46.0        # groove opens this far below the crease tip
_CREASE_RSOFT = 210.0    # ... and reaches full width this much further on
_CREASE_A0 = 0.95        # angular fan (radians, measured from +x, y downward)
_CREASE_A1 = 2.40
_CREASE_ASOFT = 0.45

# ---------------------------------------------------------------------------
# Synthesised depth geometry (same pixel unit; the depth axis spans
# ``_DEPTH_PX`` pixels of the *width* scale, so the volume is isotropic).
# ---------------------------------------------------------------------------

_DEPTH_PX = 560.0

_BODY_ZC = 272.0        # mid-plane of the torso
_BODY_HALF = 142.0      # maximum half thickness
_BODY_RIM = 78.0        # in-plane width of the rounded rim
_BODY_SUPER = 2.6       # superellipsoid exponent of the rim profile

_HEAD_A = _VISOR_RX + _VISOR_RING_PX      # head lobe carrying the visor
_HEAD_B = _VISOR_RY + _VISOR_RING_PX
_HEAD_C = 96.0
_HEAD_ZC = _BODY_ZC - 26.0

_LENS_A = _VISOR_RX
_LENS_B = _VISOR_RY
_LENS_C = 58.0
_LENS_ZC = _BODY_ZC - 96.0                # bulges out of the front

_PACK_RIM = 44.0
_PACK_HALF = 96.0
_PACK_ZC = _BODY_ZC + 118.0               # protrudes out of the back

_LEG_ZC = _BODY_ZC + 8.0
_LEG_GAP = 58.0

# Reflectivities: bright shells over dim interiors.
_SHELL_LEN = 26.0       # e-folding depth of the shell, in pixels
_BODY_SHELL, _BODY_CORE = 0.93, 0.20
_PACK_SHELL, _PACK_CORE = 0.86, 0.28
_LENS_SHELL, _LENS_CORE = 0.62, 0.38
_INSET_GAIN = 0.70      # darkening of the rim seating the visor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _smoothstep(t):
    """Hermite ease over [0, 1]; keeps synthesised features from showing seams."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _polygon_fields(gx, gy, poly):
    """Unsigned distance to a closed polygon and an even-odd inside mask."""
    px = np.asarray([p[0] for p in poly], dtype=np.float64)
    py = np.asarray([p[1] for p in poly], dtype=np.float64)
    n = px.size

    dist = np.full(gx.shape, np.inf, dtype=np.float64)
    inside = np.zeros(gx.shape, dtype=bool)

    for i in range(n):
        ax, ay = px[i], py[i]
        bx, by = px[(i + 1) % n], py[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        seg2 = ex * ex + ey * ey
        if seg2 <= 0.0:
            continue
        t = ((gx - ax) * ex + (gy - ay) * ey) / seg2
        np.clip(t, 0.0, 1.0, out=t)
        dx = gx - (ax + t * ex)
        dy = gy - (ay + t * ey)
        np.minimum(dist, np.sqrt(dx * dx + dy * dy), out=dist)

        straddles = (ay > gy) != (by > gy)
        if ey != 0.0:
            xcross = ax + (gy - ay) * ex / ey
            inside ^= straddles & (gx < xcross)

    return dist, inside


def _signed_polygon(gx, gy, poly):
    dist, inside = _polygon_fields(gx, gy, poly)
    return np.where(inside, dist, -dist)


def _rounded_half_thickness(sd, rim, half, power):
    """Half thickness of a rounded slab whose rim spans ``rim`` pixels."""
    s = np.clip(sd / rim, 0.0, 1.0)
    # superellipse profile: 1 at the plateau, 0 at the silhouette edge
    profile = (1.0 - np.power(1.0 - s, power)) ** (1.0 / power)
    return half * profile


def _ellipsoid_inside_depth(gx, gy, gz, cx, cy, cz, a, b, c, ang_deg):
    """Approximate distance below the surface of a rotated ellipsoid."""
    ang = np.deg2rad(ang_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    dx = gx - cx
    dy = gy - cy
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    dz = gz - cz
    g = np.sqrt((xr / a) ** 2 + (yr / b) ** 2 + (dz / c) ** 2)
    return (1.0 - g) * min(a, b, c)


def _shell(q, shell, core, length, softness):
    """Bright-shell reflectivity for a solid whose sub-surface depth is ``q``."""
    inside = q > 0.0
    val = core + (shell - core) * np.exp(-np.maximum(q, 0.0) / length)
    alpha = np.clip(q / softness, 0.0, 1.0)
    return np.where(inside, val * alpha, 0.0)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def reflectivity_volume(depth: int, height: int, width: int) -> np.ndarray:
    """Acoustic/EM reflectivity of the ``opus_b`` crewmate.

    Parameters
    ----------
    depth, height, width:
        Voxel counts along the front-to-back, top-to-bottom and left-to-right
        axes.  Any positive triple works; the field itself is defined on the
        continuous unit cube.

    Returns
    -------
    ``float32`` array of shape ``(depth, height, width)`` with values in
    ``[0, 1]``.  Empty space is exactly ``0``.
    """
    depth = int(depth)
    height = int(height)
    width = int(width)
    if depth < 1 or height < 1 or width < 1:
        raise ValueError("depth, height and width must all be >= 1")

    # Voxel centres in normalised [0, 1] coordinates, then in the pixel unit
    # of the original drawing (so the three axes share one physical scale).
    nx = (np.arange(width, dtype=np.float64) + 0.5) / width
    ny = (np.arange(height, dtype=np.float64) + 0.5) / height
    nz = (np.arange(depth, dtype=np.float64) + 0.5) / depth

    xs = nx * _IMG_W
    ys = ny * _IMG_H
    zs = nz * _DEPTH_PX

    gx = xs[None, :]                      # (1, W)
    gy = ys[:, None]                      # (H, 1)
    gx2d, gy2d = np.broadcast_arrays(gx, gy)
    gx2d = np.ascontiguousarray(gx2d)
    gy2d = np.ascontiguousarray(gy2d)

    # One-voxel softening length keeps the surface from aliasing while leaving
    # the exterior at exactly zero.
    soft = 0.5 * max(_IMG_W / width, _IMG_H / height, _DEPTH_PX / depth)
    soft = max(soft, 1e-6)

    # ---- in-plane fields -------------------------------------------------
    body_sd = _signed_polygon(gx2d, gy2d, _BODY_PX) + _OUTLINE_PX
    body_half = _rounded_half_thickness(
        np.maximum(body_sd, 0.0), _BODY_RIM, _BODY_HALF, _BODY_SUPER
    )

    pack_sd = _signed_polygon(gx2d, gy2d, _PACK_PX) + _PACK_KEY_PX
    pack_half = _rounded_half_thickness(
        np.maximum(pack_sd, 0.0), _PACK_RIM, _PACK_HALF, 2.0
    )

    # Leg groove: opens up below the drawn crease, strongest at the hem and
    # only across the left half of the body where the legs actually are.
    crease_dx = gx2d - _CREASE_TIP[0]
    crease_dy = gy2d - _CREASE_TIP[1]
    crease_r = np.hypot(crease_dx, crease_dy)
    crease_a = np.arctan2(crease_dy, crease_dx)
    reach = _smoothstep((crease_r - _CREASE_R0) / _CREASE_RSOFT)
    fan = _smoothstep((crease_a - _CREASE_A0) / _CREASE_ASOFT) * _smoothstep(
        (_CREASE_A1 - crease_a) / _CREASE_ASOFT
    )
    gap = _LEG_GAP * reach * fan

    # Seat of the visor: a thin annulus just outside the lens footprint.
    ang = np.deg2rad(_VISOR_ANGLE_DEG)
    ca, sa = np.cos(ang), np.sin(ang)
    vdx = gx2d - _VISOR_CX
    vdy = gy2d - _VISOR_CY
    vxr = vdx * ca + vdy * sa
    vyr = -vdx * sa + vdy * ca
    lens_r = np.sqrt((vxr / _LENS_A) ** 2 + (vyr / _LENS_B) ** 2)
    inset_ring = (lens_r > 1.0) & (lens_r < 1.28)

    # ---- assemble the volume slab by slab --------------------------------
    out = np.zeros((depth, height, width), dtype=np.float32)

    for k in range(depth):
        z = zs[k]

        # torso / hood: rounded slab, hollowed along the leg groove
        axial = body_half - np.abs(z - _BODY_ZC)
        groove = np.abs(z - _LEG_ZC) - gap
        groove = np.where(gap > 0.0, groove, np.inf)
        q_body = np.minimum(np.minimum(body_sd, axial), groove)

        # head lobe carrying the visor
        q_head = _ellipsoid_inside_depth(
            gx2d, gy2d, z, _VISOR_CX, _VISOR_CY, _HEAD_ZC,
            _HEAD_A, _HEAD_B, _HEAD_C, _VISOR_ANGLE_DEG,
        )
        q_shell_body = np.maximum(q_body, q_head)

        layer = _shell(q_shell_body, _BODY_SHELL, _BODY_CORE, _SHELL_LEN, soft)
        if z < _BODY_ZC:
            layer = np.where(inset_ring, layer * _INSET_GAIN, layer)

        # backpack protruding backward
        q_pack = np.minimum(pack_sd, pack_half - np.abs(z - _PACK_ZC))
        layer = np.maximum(
            layer, _shell(q_pack, _PACK_SHELL, _PACK_CORE, _SHELL_LEN, soft)
        )

        # visor lens bulging frontward, overriding the body it is set into
        q_lens = _ellipsoid_inside_depth(
            gx2d, gy2d, z, _VISOR_CX, _VISOR_CY, _LENS_ZC,
            _LENS_A, _LENS_B, _LENS_C, _VISOR_ANGLE_DEG,
        )
        lens_layer = _shell(q_lens, _LENS_SHELL, _LENS_CORE, 18.0, soft)
        layer = np.where(q_lens > 0.0, lens_layer, layer)

        out[k] = np.clip(layer, 0.0, 1.0).astype(np.float32)

    return out
