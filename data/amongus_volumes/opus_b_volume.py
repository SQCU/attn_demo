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

Geometry constants are shared with ``src.data.parametric_scenegraph``; no
file I/O or runtime array code remains in this module.
"""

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
