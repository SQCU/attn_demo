"""One shader source, two targets: the terminal and a self-contained HTML file.

    viz/encoding.glsl   THE encoding.  Compiled unmodified by WebGL2 and by
                        headless GL; viz/render_cpu.py is a numpy reference that
                        tests/test_viz.py pins to it pixel for pixel.
    viz/loader.py       the interface to the instrument.  The ONLY wiring point.
    viz/views.py        depth x step, distribution over time, sketch trajectory,
                        and the difference triptych.
    viz/terminal.py     kitty graphics protocol, with a half-block fallback.
    viz/html.py         the self-contained interactive target.

    python -m viz --demo show
    python -m viz --demo html --out figures/mtp_viz.html
"""

__all__ = ["field", "html", "lines", "loader", "palette", "render_cpu",
           "render_gl", "shader", "terminal", "views"]
