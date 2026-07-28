// ============================================================================
//  THE ENCODING.  One source.  Two targets.
// ----------------------------------------------------------------------------
//  This file is the single visual encoding for every field view in the package.
//  It is written to the intersection of GLSL ES 3.00 and GLSL 4.10 core, and is
//  compiled unmodified (apart from a #version + precision preamble, injected by
//  viz/shader.py) by BOTH:
//
//    * WebGL2 in the self-contained HTML target             (#version 300 es)
//    * moderngl / headless CGL for the terminal target      (#version 410 core)
//
//  The colour constants are substituted from viz/palette.py at load time via the
//  double-percent placeholders below, so no hex is ever written twice.
//
//  DETERMINISM CONTRACT.  Every sample is a texelFetch on integer coordinates
//  computed by floor().  There is no hardware filtering, no derivative
//  (dFdx/fwidth), no mipmap, and no dependence on GL_ARB_texture_float linear
//  support.  The only cross-implementation slop is the last bits of log2() and
//  the 8-bit output quantisation, which is why the pixel-agreement test states a
//  tolerance rather than asserting equality.
//
//  PREFILTERING.  Downsampling is done HERE, as an exact area-average (box
//  filter with fractional edge weights) over the source texels a fragment
//  covers.  It is not the caller's job and it is not nearest-neighbour: at
//  terminal resolution a [n_tensors x n_steps] field is routinely 20x wider than
//  the pixel grid, and nearest sampling would alias the training-step structure
//  into moire.  The mask channel is carried through the same average, so missing
//  samples do not drag a cell toward zero -- they just reduce its weight.
//
//  LEGIBILITY.  Magnitude is carried by LUMINANCE DISTANCE FROM THE SURFACE, in
//  both modes and on both arms of the diverging ramp; hue carries only the sign.
//  That is the property that makes the encoding survive being crushed into a
//  terminal cell grid, and it is why both arms are lightness-mirrored (see
//  viz/palette.py).  Nothing in this shader encodes meaning in a hairline.
// ============================================================================

// ---- data ------------------------------------------------------------------
// RG32F.  .r = value * mask (missing pre-zeroed), .g = mask (1 present, 0 missing).
uniform sampler2D u_field;
uniform vec2  u_fieldSize;    // (cols, rows) = (n_steps, n_rows), in texels

// ---- viewport --------------------------------------------------------------
uniform vec4  u_view;         // (x0, y0, x1, y1), normalised field coords in [0,1]
uniform vec2  u_outSize;      // output size in pixels

// ---- normalisation ---------------------------------------------------------
uniform int   u_mode;         // 0 = sequential (magnitude), 1 = diverging (signed)
uniform float u_lo;           // sequential: log2 lower bound
uniform float u_hi;           // sequential: log2 upper bound.  diverging: |v| max
uniform float u_linthresh;    // diverging: symlog linear threshold
uniform float u_floor;        // sequential: value floor before log2

// ---- appearance ------------------------------------------------------------
uniform int   u_dark;         // 0 = light surface, 1 = dark surface
uniform int   u_contour;      // diverging only: 1 = draw the zero crossing
uniform float u_contourPx;    // zero-crossing probe radius, in pixels

in  vec2 v_uv;                // [0,1]^2 across the output, origin bottom-left
out vec4 fragColor;

// ---- palette (substituted from viz/palette.py) -----------------------------
%%BLUE_RAMP%%
%%RED_RAMP%%
const vec3 NEUTRAL_LIGHT = %%NEUTRAL_LIGHT%%;
const vec3 NEUTRAL_DARK  = %%NEUTRAL_DARK%%;
const vec3 SURFACE_LIGHT = %%SURFACE_LIGHT%%;
const vec3 SURFACE_DARK  = %%SURFACE_DARK%%;
const vec3 CONTOUR_LIGHT = %%CONTOUR_LIGHT%%;
const vec3 CONTOUR_DARK  = %%CONTOUR_DARK%%;

const int RAMP_N = %%RAMP_STEPS%%;      // steps per arm
const int ARM_N  = %%RAMP_STEPS%% + 1;  // + the neutral midpoint
const int MAX_TAPS = 64;                // per axis, per fragment

// ============================================================================
//  area-averaged fetch
// ============================================================================
// Returns (mean_value, coverage).  coverage == 0 means every covered texel was
// missing, and the caller paints the surface.
vec2 boxFetch(vec2 px, vec2 halfPx) {
    // fragment footprint, in normalised field coords
    vec2 vlo = u_view.xy;
    vec2 vhi = u_view.zw;
    vec2 span = vhi - vlo;
    vec2 f0 = vlo + span * ((px - halfPx) / u_outSize);
    vec2 f1 = vlo + span * ((px + halfPx) / u_outSize);

    // ... in texel coords
    vec2 t0 = f0 * u_fieldSize;
    vec2 t1 = f1 * u_fieldSize;
    t0 = clamp(t0, vec2(0.0), u_fieldSize);
    t1 = clamp(t1, vec2(0.0), u_fieldSize);

    // EDGE GUARD.  At an exact 1:1 mapping the footprint edges land exactly on
    // texel edges, and float32 evaluation order decides whether floor()/ceil()
    // include the neighbouring texel with weight ~1e-5.  On a LOG display a
    // 1e-5 leak from a neighbour four orders of magnitude away is a visible
    // colour shift, and the two targets pick differently -- so the footprint is
    // shrunk by 1/512 texel (never more than a quarter of its own width), which
    // makes the texel selection identical in both targets at a cost of 0.2% of
    // a texel's area.  Removing this reintroduces ~0.4% disagreeing pixels.
    vec2 guard = min(vec2(1.0 / 512.0), 0.25 * (t1 - t0));
    t0 += guard;
    t1 -= guard;

    ivec2 i0 = ivec2(floor(t0));
    ivec2 i1 = ivec2(ceil(t1)) - ivec2(1);
    i0 = clamp(i0, ivec2(0), ivec2(u_fieldSize) - ivec2(1));
    i1 = clamp(i1, i0, ivec2(u_fieldSize) - ivec2(1));

    ivec2 n = i1 - i0 + ivec2(1);
    // Beyond MAX_TAPS per axis the box degrades to a uniform stride subsample of
    // exactly MAX_TAPS texels.  Deterministic, and identical in both targets.
    ivec2 stride = ivec2(1);
    if (n.x > MAX_TAPS) stride.x = (n.x + MAX_TAPS - 1) / MAX_TAPS;
    if (n.y > MAX_TAPS) stride.y = (n.y + MAX_TAPS - 1) / MAX_TAPS;

    float acc = 0.0;
    float wsum = 0.0;
    float msum = 0.0;

    for (int jj = 0; jj < MAX_TAPS; ++jj) {
        int ty = i0.y + jj * stride.y;
        if (ty > i1.y) break;
        // fractional vertical overlap of texel row [ty, ty+1) with [t0.y, t1.y)
        float wy = min(t1.y, float(ty + 1)) - max(t0.y, float(ty));
        wy = max(wy, 0.0);
        if (stride.y > 1) wy = 1.0;   // subsampled: uniform weights
        for (int ii = 0; ii < MAX_TAPS; ++ii) {
            int tx = i0.x + ii * stride.x;
            if (tx > i1.x) break;
            float wx = min(t1.x, float(tx + 1)) - max(t0.x, float(tx));
            wx = max(wx, 0.0);
            if (stride.x > 1) wx = 1.0;
            float w = wx * wy;
            vec2 s = texelFetch(u_field, ivec2(tx, ty), 0).rg;
            acc  += w * s.r;          // already value*mask
            msum += w * s.g;
            wsum += w;
        }
    }
    if (wsum <= 0.0 || msum <= 0.0) return vec2(0.0, 0.0);
    return vec2(acc / msum, msum / wsum);
}

// ============================================================================
//  normalisation
// ============================================================================
// Magnitudes here span 10^-8 .. 10^1 (grad L2, drift, effective step, histogram
// density), so the sequential map is log2 with an explicit floor rather than a
// linear map that would show one bright row and nothing else.
float normSequential(float v) {
    float lv = log2(max(abs(v), u_floor));
    return clamp((lv - u_lo) / max(u_hi - u_lo, 1e-9), 0.0, 1.0);
}

// The signed difference field crosses zero, so it gets symlog: linear inside
// +-u_linthresh (where log would blow up and manufacture structure out of noise)
// and logarithmic outside.  Returns [-1, 1] with 0 at zero.
float normDiverging(float v) {
    float a = abs(v) / max(u_linthresh, 1e-30);
    float denom = log2(1.0 + u_hi / max(u_linthresh, 1e-30));
    float s = log2(1.0 + a) / max(denom, 1e-9);
    return clamp(sign(v) * s, -1.0, 1.0);
}

// ============================================================================
//  colour
// ============================================================================
vec3 surfaceColor() { return u_dark == 1 ? SURFACE_DARK : SURFACE_LIGHT; }

// Sequential: one hue, monotone lightness.  On a light surface near-zero is the
// lightest step (recedes into the surface, as the sequential rule allows); on a
// dark surface the ramp is anchor-flipped so near-zero is the darkest step.
// Either way |luminance - surface| grows with magnitude.
vec3 sequentialColor(float t) {
    float u = clamp(u_dark == 1 ? (1.0 - t) : t, 0.0, 1.0) * float(RAMP_N - 1);
    int i = int(floor(u));
    i = min(i, RAMP_N - 2);
    return mix(BLUE[i], BLUE[i + 1], u - float(i));
}

// One stop of a diverging arm.  Index 0 is the neutral midpoint; 1..RAMP_N walk
// out to the pole, always AWAY from the surface luminance.
vec3 armStop(int i, bool red) {
    if (i <= 0) return u_dark == 1 ? NEUTRAL_DARK : NEUTRAL_LIGHT;
    int j = u_dark == 1 ? (RAMP_N - i) : (i - 1);
    j = clamp(j, 0, RAMP_N - 1);
    return red ? RED[j] : BLUE[j];
}

// t in [-1, 1].  Negative -> blue (the with-MTP direction), positive -> red.
// Equal step count per arm, gray at zero: the diverging rule, exactly.
vec3 divergingColor(float t) {
    bool red = t > 0.0;
    float u = clamp(abs(t), 0.0, 1.0) * float(ARM_N - 1);
    int i = int(floor(u));
    i = min(i, ARM_N - 2);
    return mix(armStop(i, red), armStop(i + 1, red), u - float(i));
}

// ============================================================================
void main() {
    vec2 px = v_uv * u_outSize;
    vec2 halfPx = vec2(0.5);

    vec2 s = boxFetch(px, halfPx);
    float value = s.x;
    float cover = s.y;

    if (cover <= 0.0) {
        fragColor = vec4(surfaceColor(), 1.0);
        return;
    }

    vec3 rgb;
    float t = 0.0;
    if (u_mode == 1) {
        t = normDiverging(value);
        rgb = divergingColor(t);
    } else {
        rgb = sequentialColor(normSequential(value));
    }

    // Zero crossing.  This is OPTIONAL and off by default at terminal
    // resolution: it is the one hairline in the encoding, so it is never
    // load-bearing -- the diverging hue already carries the sign.  It is a
    // sign-change test between neighbouring probes, not a "near zero" band, so
    // it does not ink flat zero regions.
    if (u_mode == 1 && u_contour == 1 && u_contourPx > 0.0) {
        float r = u_contourPx;
        // A dead band around zero, so float noise in a flat-zero region cannot
        // manufacture a sign change.  Without it the two targets disagree on
        // scattered single pixels of the line -- which is a hairline's inherent
        // fragility, and the reason the contour is optional.
        float zeroEps = u_hi * 1e-6;
        vec2 a = boxFetch(px + vec2(r, 0.0), halfPx);
        vec2 b = boxFetch(px - vec2(r, 0.0), halfPx);
        vec2 c = boxFetch(px + vec2(0.0, r), halfPx);
        vec2 d = boxFetch(px - vec2(0.0, r), halfPx);
        float s0 = sign(value);
        bool cross_ = abs(value) > zeroEps && (
               (a.y > 0.0 && abs(a.x) > zeroEps && sign(a.x) != s0)
            || (b.y > 0.0 && abs(b.x) > zeroEps && sign(b.x) != s0)
            || (c.y > 0.0 && abs(c.x) > zeroEps && sign(c.x) != s0)
            || (d.y > 0.0 && abs(d.x) > zeroEps && sign(d.x) != s0));
        if (cross_) rgb = u_dark == 1 ? CONTOUR_DARK : CONTOUR_LIGHT;
    }

    // Partial coverage at the field edge fades toward the surface, so a field
    // whose last step does not fill the viewport does not fake a hard edge.
    rgb = mix(surfaceColor(), rgb, clamp(cover, 0.0, 1.0));
    fragColor = vec4(rgb, 1.0);
}
