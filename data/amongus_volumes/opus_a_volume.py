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

Geometry constants are shared with ``src.data.parametric_scenegraph``; no
file I/O or runtime array code remains in this module.
"""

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
