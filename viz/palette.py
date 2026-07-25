"""The palette, in ONE place.

Every hex in the system lives here. `viz/encoding.glsl` carries placeholders that
`viz/shader.py` substitutes from these tuples, so the GLSL and the Python cannot
drift apart -- there is no second copy of a color anywhere in the package.

Provenance
----------
BLUE_RAMP is the dataviz skill's documented sequential blue, steps 100..700
verbatim (`references/palette.md` "Sequential hue").

RED_RAMP is DERIVED, and this is a judgement call worth reviewing.  The skill
documents a diverging *pair* (blue <-> red, neutral gray midpoint, "equal step
count per arm") but only ships a 13-step ramp for blue; the reds it documents are
three isolated steps (`#e34948` categorical slot 8, `#d03b3b` critical,
`#e66767` dark slot 8).  A diverging encoding whose two arms have different
lightness schedules reads as asymmetric -- one sign looks "stronger" than the
other at equal magnitude -- which is exactly the artifact that would corrupt the
with-MTP minus without-MTP contrast this whole package exists to show.  So the
red arm is constructed to be an exact lightness/chroma MIRROR of the blue arm:

    hue      = OKLCH hue of the documented `#e34948` (24.9 deg), held constant
    lightness= the blue arm's OKLCH L schedule, step for step
    chroma   = min(blue arm's C at that step, max in-gamut C at that L and hue)

Result: |L_red[i] - L_blue[i]| <= 0.0011 and |C_red[i] - C_blue[i]| <= 0.0007 at
every step, hue spread 0-2 deg along the arm.  Validator (`--ordinal`) on the
4-step subsample of each arm passes all four ramp checks in both modes; the two
poles as categorical marks pass all five in both modes.  See the report.

The cost of the mirror: the arm's L=0.62 step is `#d75853`, which sits ~1.5 OKLab
ΔE from the documented `#e34948` (same L, lower chroma).  If you would rather be
bit-identical to the documented red at the cost of arm asymmetry, change
RED_RAMP here and nowhere else.
"""

# --- sequential / diverging arms (13 steps, light -> dark) ------------------------
BLUE_RAMP = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
)
RED_RAMP = (
    "#fad6d2", "#f4c2be", "#f1aea8", "#ea9a93", "#e4857e", "#dd716a", "#d75853",
    "#c74845", "#b13f3c", "#9e3432", "#892b2a", "#762221", "#621b1a",
)

# The sketch-trajectory view puts TWO sequential contexts on screen at once (each
# arm's path, coloured by training step), which the skill answers with "the second
# takes the next categorical slot's hue (orange), each as its own one-hue ramp".
# Derived exactly like RED_RAMP, at the hue of the documented slot-2 `#eb6834`
# (40.4 deg).  Not used by the field shader -- trajectory geometry only.
ORANGE_RAMP = (
    "#f9d7cb", "#f2c4b4", "#efb19b", "#e89d83", "#e28969", "#da7550", "#d45e2f",
    "#c54e1c", "#af4517", "#9c390c", "#883008", "#752601", "#611f02",
)

RAMP_STEPS = len(BLUE_RAMP)
assert len(RED_RAMP) == RAMP_STEPS == len(ORANGE_RAMP), \
    "the diverging arms must have equal step count"

# --- neutral diverging midpoint (documented) --------------------------------------
NEUTRAL_LIGHT = "#f0efec"
NEUTRAL_DARK = "#383835"

# --- surfaces (documented) ---------------------------------------------------------
SURFACE_LIGHT = "#fcfcfb"
SURFACE_DARK = "#1a1a19"

# --- chrome / ink (documented) -----------------------------------------------------
INK_PRIMARY = {"light": "#0b0b0b", "dark": "#ffffff"}
INK_SECONDARY = {"light": "#52514e", "dark": "#c3c2b7"}
INK_MUTED = "#898781"
GRIDLINE = {"light": "#e1e0d9", "dark": "#2c2c2a"}
AXIS = {"light": "#c3c2b7", "dark": "#383835"}

# --- categorical slots 1 and 2 (documented) ----------------------------------------
# The only two series in the whole package: the with-MTP arm and the without-MTP arm.
# Slot 1 = blue = with-MTP (it is also the negative pole of the diverging ramp, and
# "with is bluer" is the same story in both views).  Slot 2 = orange = without-MTP.
SERIES = {
    "with": {"light": "#2a78d6", "dark": "#3987e5"},
    "without": {"light": "#eb6834", "dark": "#d95926"},
}

# The contour ink on the diverging field: primary ink, so the zero crossing is the
# highest-contrast thing on the plot.
CONTOUR_INK = {"light": "#0b0b0b", "dark": "#ffffff"}


def oklab_lightness(rgb01):
    """OKLCH L for an (..., 3) array of sRGB in [0, 1].

    The design matches the two diverging arms on THIS quantity, not on WCAG
    relative luminance: WCAG luminance weights green at 0.72 and blue at 0.07,
    so two colours that are perceptually equally light read as very different
    numbers there.  Tests that assert the arms are mirrored have to use the
    metric the arms were built on, or they measure the wrong thing.
    """
    import numpy as _np
    c = _np.asarray(rgb01, dtype=_np.float64)
    lin = _np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = _np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]])
    lms = _np.cbrt(lin @ m1.T)
    return lms @ _np.array([0.2104542553, 0.7936177850, -0.0040720468])


def hex_to_rgb(h):
    """'#rrggbb' -> (r, g, b) floats in [0, 1]."""
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def hex_to_rgb255(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def glsl_vec3(h):
    r, g, b = hex_to_rgb(h)
    return f"vec3({r:.9f},{g:.9f},{b:.9f})"


def glsl_vec3_array(name, hexes):
    body = ",".join(glsl_vec3(h) for h in hexes)
    return f"const vec3 {name}[{len(hexes)}] = vec3[{len(hexes)}]({body});"
