"""the attn_demo test suite.

run with:  uv run --with pytest python -m pytest tests -q
(nothing here needs a gpu; nothing here builds a model.)

WHAT IS LEFT AND WHY. this directory used to hold ~760 tests. essentially all of them
were written by agents rather than asked for, and they cost more than they returned: a
frozen `DEFAULT_FILES == {...}` assertion in test_lints.py made the dense-mask lint
unextendable, so it reported green over unscanned code while a new module materialized
dense masks underneath it. characterization tests pinned behaviour that turned out to be
a bug. equivalence and parity tests were second implementations wearing a test's clothes.

the surviving tests each enforce a named directive:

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

this file holds no fixtures. every fixture it used to hold (tiny_config, tiny_mtp_config,
tiny_mtp_batch, build, ar_batch, assert_forward_outputs_equal, the deterministic
autouse seed) existed only for tests that are gone, and went with them. the one thing
still needed is the path insert, so `import image_arms` and `import lint_*` reach the
repo root.
"""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
