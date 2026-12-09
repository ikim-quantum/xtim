"""rs-audit W1 (REVIEW-A I4 / REVIEW-D I2): cl.exe has no __builtin_expect (compiler_builtins.hpp shims ctz / clz /
popcount / parity / prefetch only), so engine sources use XTIM_LIKELY / XTIM_UNLIKELY (qeccore/branch_hint.hpp), the
one place the builtin may appear. Source-only check: skipped where the C++ sources are not shipped."""
import re
from pathlib import Path

import pytest

CPP = Path(__file__).resolve().parents[1] / "cpp"
pytestmark = pytest.mark.skipif(not (CPP / "src").is_dir(), reason="C++ sources not present")


def test_no_raw_builtin_expect():
    bad = []
    for d in ("src", "include", "bindings", "testapi"):
        for p in sorted((CPP / d).rglob("*")):
            if p.suffix not in (".cpp", ".hpp", ".h", ".inc") or p.name == "branch_hint.hpp":
                continue
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                code = line.split("//", 1)[0]
                if re.search(r"\b__builtin_expect\s*\(", code):
                    bad.append(f"{p.relative_to(CPP)}:{i}")
    assert not bad, bad
