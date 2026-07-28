"""One shader source, two targets: the terminal and a self-contained HTML file.

    viz/encoding.glsl   THE encoding.  Compiled unmodified by WebGL2 and by
                        headless GL; viz/render_cpu.py is a numpy reference that
                        tests/test_viz.py pins to it pixel for pixel.
    viz/loader.py       the interface to the instrument.  The ONLY wiring point.
    viz/views.py        depth x step, distribution over time, sketch trajectory,
                        the difference triptych, and the AREA-PROPORTIONAL treemap.
    viz/treemap.py      squarified layout, cell area == parameter count.  The
                        depth x step view gives every tensor a row of equal
                        height; this one does not, which is the point.
    viz/mosaic.py       one field, one shader, one viewport per cell.
    viz/terminal.py     kitty graphics protocol, with a half-block fallback.
    viz/html.py         the self-contained interactive target.

    python -m viz show    --demo
    python -m viz treemap --demo
    python -m viz html    --demo --out figures/mtp_viz.html
    python -m viz png     --demo --treemap-evidence --out figures/tm.png
"""

__all__ = ["field", "html", "lines", "loader", "mosaic", "palette",
           "render_cpu", "render_gl", "shader", "terminal", "treemap", "views"]
