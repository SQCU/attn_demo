"""Target (a): inline in the terminal.  No browser, no window, no file to hunt for.

Two protocols, chosen by CAPABILITY DETECTION rather than by assuming:

  kitty     -- the Kitty graphics protocol (ghostty, kitty, WezTerm).  True
               pixels, one image, no cell-grid quantisation beyond the
               terminal's own.
  halfblock -- U+2580 UPPER HALF BLOCK with a truecolor foreground (top pixel)
               and background (bottom pixel), so one text cell carries two
               vertical pixels.  Works in anything that does 24-bit SGR.

Detection order:
  1. $VIZ_TERM_PROTOCOL, if set to kitty|halfblock|auto (auto = keep going).
  2. If stdout is a tty: ASK the terminal, with the protocol's own
     `a=q` query, and read the reply with a timeout.  This is the only method
     that is actually correct over ssh, inside tmux, and in a terminal that
     lies about $TERM.
  3. Otherwise, fall back to halfblock -- the conservative choice, because
     emitting kitty escapes into a pipe or a dumb terminal dumps base64 into
     the user's scrollback.
"""

import base64
import io
import os
import select
import sys
import termios
import tty

import numpy as np

from . import palette

KITTY = "kitty"
HALFBLOCK = "halfblock"

_KITTY_QUERY = b"\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\"


def _env_override(env):
    v = (env.get("VIZ_TERM_PROTOCOL") or "").strip().lower()
    if v in (KITTY, HALFBLOCK):
        return v
    return None


def query_kitty(stream=None, timeout=0.35):
    """Ask the terminal whether it speaks the graphics protocol.  -> bool.

    Returns False (rather than raising) on any terminal that cannot be put into
    raw mode, which covers pipes, CI, and Windows consoles.
    """
    stream = stream or sys.stdout
    try:
        in_fd = sys.stdin.fileno()
        if not (stream.isatty() and sys.stdin.isatty()):
            return False
        old = termios.tcgetattr(in_fd)
    except Exception:
        return False
    try:
        tty.setraw(in_fd)
        # the graphics query, then a plain DA1 -- every terminal answers DA1, so a
        # terminal that does NOT do graphics still wakes us up instead of hanging
        # for the full timeout.
        stream.buffer.write(_KITTY_QUERY + b"\x1b[c")
        stream.flush()
        buf = b""
        while True:
            r, _, _ = select.select([in_fd], [], [], timeout)
            if not r:
                break
            chunk = os.read(in_fd, 4096)
            if not chunk:
                break
            buf += chunk
            if b"\x1b[?" in buf and b"c" in buf.split(b"\x1b[?")[-1]:
                break
        return b"_Gi=31;OK" in buf
    except Exception:
        return False
    finally:
        try:
            termios.tcsetattr(in_fd, termios.TCSADRAIN, old)
        except Exception:
            pass


def detect_protocol(stream=None, env=None, allow_query=True):
    env = os.environ if env is None else env
    forced = _env_override(env)
    if forced:
        return forced
    stream = stream or sys.stdout
    try:
        istty = stream.isatty()
    except Exception:
        istty = False
    if istty and allow_query and query_kitty(stream):
        return KITTY
    return HALFBLOCK


# ----------------------------------------------------------------------------------
def _png_bytes(img):
    from PIL import Image
    buf = io.BytesIO()
    # no timestamp, no software tag: byte-identical output across runs, so
    # committing a rendered PNG does not churn the diff
    Image.fromarray(img, mode="RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def kitty_escape(img, cols=None, rows=None):
    """Kitty graphics protocol payload for an (h, w, 3) uint8 image -> str.

    f=100 (PNG) rather than f=24 (raw RGB) because the field images are large and
    flat, and the base64 of a raw 900x400 RGB buffer is 1.4 MB of escape sequence
    on every redraw.
    """
    data = base64.b64encode(_png_bytes(img)).decode("ascii")
    ctrl = "a=T,f=100"
    if cols:
        ctrl += f",c={int(cols)}"
    if rows:
        ctrl += f",r={int(rows)}"
    out = []
    chunk = 4096
    i = 0
    while i < len(data):
        piece = data[i:i + chunk]
        i += chunk
        more = 1 if i < len(data) else 0
        head = f"{ctrl},m={more}" if not out else f"m={more}"
        out.append(f"\x1b_G{head};{piece}\x1b\\")
    return "".join(out) + "\n"


def halfblock_text(img):
    """(h, w, 3) uint8 -> a truecolor half-block string, 2 image rows per text row.

    U+2580 with fg = the upper pixel and bg = the lower pixel.  This is a BLOCK,
    not a glyph-shape encoding: nothing here depends on font hinting or on the
    reader being able to resolve a hairline, which is exactly the property the
    encoding was designed for.
    """
    h, w = img.shape[:2]
    if h % 2:
        img = np.concatenate([img, img[-1:]], axis=0)   # odd height: repeat last row
        h += 1
    lines = []
    for y in range(0, h, 2):
        top = img[y]
        bot = img[y + 1]
        parts = []
        pf = pb = None
        for x in range(w):
            tr, tg, tb = int(top[x][0]), int(top[x][1]), int(top[x][2])
            br, bg, bb = int(bot[x][0]), int(bot[x][1]), int(bot[x][2])
            if (tr, tg, tb) != pf:
                parts.append(f"\x1b[38;2;{tr};{tg};{tb}m")
                pf = (tr, tg, tb)
            if (br, bg, bb) != pb:
                parts.append(f"\x1b[48;2;{br};{bg};{bb}m")
                pb = (br, bg, bb)
            parts.append("▀")
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines) + "\n"


def render_to_terminal(img, stream=None, protocol=None, cols=None, rows=None):
    """Write an image to the terminal in whichever protocol is available."""
    stream = stream or sys.stdout
    protocol = protocol or detect_protocol(stream)
    if protocol == KITTY:
        stream.write(kitty_escape(img, cols=cols, rows=rows))
    else:
        stream.write(halfblock_text(img))
    stream.flush()
    return protocol


def terminal_cells(default=(120, 40)):
    try:
        sz = os.get_terminal_size()
        return (sz.columns, sz.lines)
    except Exception:
        return default


def pixel_budget(protocol, cells=None, max_rows=None, cell_px=(8, 17)):
    """How many PIXELS to render for this terminal.

    halfblock gets 1 pixel per cell column and 2 per cell row -- rendering more
    and letting the terminal drop them would alias, which is the whole reason the
    shader area-averages.  kitty gets real pixels, capped so the escape sequence
    stays sane.
    """
    cols, rows = cells or terminal_cells()
    rows = min(rows - 2, max_rows or rows)
    cols = max(20, cols - 2)
    rows = max(6, rows)
    if protocol == KITTY:
        return (cols * cell_px[0], rows * cell_px[1])
    return (cols, rows * 2)


def ansi_ramp_legend(norm, width=None, dark=None):
    """A one-line legend in half-blocks, always present, in ink not in series colour."""
    from .shader import MODE_DIVERGING
    dark = norm.dark if dark is None else dark
    width = width or max(20, min(60, terminal_cells()[0] - 30))
    ink = palette.hex_to_rgb255(palette.INK_SECONDARY["dark" if dark else "light"])
    parts = [f"\x1b[38;2;{ink[0]};{ink[1]};{ink[2]}m"]
    if norm.mode == MODE_DIVERGING:
        parts.append(f"{-norm.hi:+.2e} ")
    else:
        parts.append(f"2^{norm.lo:.1f} ")
    parts.append("\x1b[0m")
    from .render_cpu import _diverging_color, _sequential_color
    for i in range(width):
        t = i / max(width - 1, 1)
        if norm.mode == MODE_DIVERGING:
            rgb = _diverging_color(np.array(2 * t - 1), int(dark))
        else:
            rgb = _sequential_color(np.array(t), int(dark))
        r, g, b = (np.clip(rgb * 255 + 0.5, 0, 255).astype(int)).tolist()
        parts.append(f"\x1b[48;2;{r};{g};{b}m ")
    parts.append("\x1b[0m")
    parts.append(f"\x1b[38;2;{ink[0]};{ink[1]};{ink[2]}m")
    if norm.mode == MODE_DIVERGING:
        parts.append(f" {norm.hi:+.2e}  (symlog, knee {norm.linthresh:.1e})")
    else:
        parts.append(f" 2^{norm.hi:.1f}  (log2)")
    parts.append("\x1b[0m")
    return "".join(parts)
