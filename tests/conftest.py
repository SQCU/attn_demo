"""the attn_demo test suite.

run with:  uv run --with pytest python -m pytest tests -q
(nothing here needs a gpu; nothing here builds a model.)

EVERY TEST HERE ENFORCES A NAMED DIRECTIVE:

  * no dense attention-mask materialization      -- test_lints.py
  * 16bpw/16bpa dtype discipline                 -- test_lints.py
  * no per-step device->host syncs, no hot-path
    work                                         -- test_training_semantics.py
  * one definition each, no choice-shaped keys   -- test_study_choices.py,
                                                    test_study_description.py
  * the two arms differ only by the `mtp` block  -- test_study_choices.py,
                                                    test_study_description.py
  * the corpus must not be degenerate            -- test_jxl_renderer.py,
                                                    test_image_arms.py
  * no undeclared inductive biases (the parts of
    docs/no-inductive-biases.md that already have
    a mechanism)                                 -- test_jxl_renderer.py,
                                                    test_study_description.py

anything that cannot name one of those does not belong here. "it checks correctness" and
"it would catch a regression" are not directives.

this file holds no fixtures. the one thing it does is the path insert, so
`import image_arms` and `import lint_*` reach the repo root.
"""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
