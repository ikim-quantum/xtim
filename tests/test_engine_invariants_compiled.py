"""rs-audit E1 (REVIEW-C I2): engine-bug tripwires must be compiled into the shipped extension, not only into CMake
test builds. setup.py builds carry -DNDEBUG, so a check guarded by `#if !defined(NDEBUG) || ...` is absent from every
wheel and from the whole pytest run. A check's message string is in the binary iff its throw is compiled in."""
from pathlib import Path

import pytest

from xtim import _xtim

_SO = Path(_xtim.__file__).read_bytes()


@pytest.mark.parametrize("msg", [
    # output_state's G_O = stab(S_O) ∩ C(rotations) invariant (aedf8c5 ran it unconditionally; 268bc72 guarded it)
    "output_state: G_O is not in stab(S_O) ∩ C(axes) (engine bug)",
    "output_state: stab(S_O) ∩ C(axes) exceeds G_O (engine bug)",
    # shift_kernel_in's projection-span check (aedf8c5's project_wide threw; 268bc72 dropped it; rs-audit E1 restored it
    # under its own text, so this case fails on a531731 — the old "todd: row outside ..." text exists elsewhere)
    "shift_kernel_in: a magic column outside its projection span (engine bug)",
])
def test_engine_bug_check_is_compiled_in(msg):
    assert msg.encode() in _SO, msg
