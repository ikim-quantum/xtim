"""The version strings must agree, and ``xtim.__version__`` has one source.

``pyproject.toml``'s ``version`` is the single source: ``xtim.__version__`` reads it back from the installed
distribution's metadata or, in a source tree where xtim is not pip-installed, from the tree's own ``pyproject.toml``
with a ``+dev`` marker (``xtim/__init__.py`` holds no version literal; until 2026-12 it held a hand-bumped fallback,
which the claims audit of 2026-08-30, slice D, found unchecked). ``CITATION.cff``'s ``version`` is still bumped by
hand (cut checklist step 1) and is pinned here.

Scope: the source-file checks are source-tree checks by nature. Run against an installed wheel (which ships none of
these files) they skip, and say so plainly — an expected structural skip, not a silent hole.
"""
import pathlib
import re
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PYPROJECT = _ROOT / "pyproject.toml"
_INIT = _ROOT / "xtim" / "__init__.py"
_CITATION = _ROOT / "CITATION.cff"


def _require_source_tree():
    missing = [p.name for p in (_PYPROJECT, _INIT, _CITATION) if not p.is_file()]
    if missing:
        pytest.skip(f"source-tree check: {', '.join(missing)} not present "
                    f"(running against an installed package, which ships none "
                    f"of them)")


def _pyproject_version() -> str:
    import tomllib
    return tomllib.loads(_PYPROJECT.read_text())["project"]["version"]


def _citation_version() -> str:
    m = re.search(r'^version:\s*"([^"]+)"', _CITATION.read_text(), re.M)
    assert m, "could not find version in CITATION.cff"
    return m.group(1)


def test_init_holds_no_version_literal():
    """the single source: no hand-maintained version string in xtim/__init__.py to drift"""
    _require_source_tree()
    assert not re.search(r'"\d+\.\d+\.\d+', _INIT.read_text()), "xtim/__init__.py holds a version literal"


def test_version_reads_the_single_source():
    import xtim
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("xtim")
    except PackageNotFoundError:
        installed = None
    if installed is not None:
        assert xtim.__version__ == installed
    else:
        _require_source_tree()
        assert xtim.__version__ == _pyproject_version() + "+dev"


def test_source_tree_fallback_is_pyproject_plus_dev():
    """with no installed metadata, a source tree reports its own pyproject.toml version (+dev)"""
    _require_source_tree()
    code = ("import importlib.metadata as m\n"
            "def _nf(name):\n    raise m.PackageNotFoundError(name)\n"
            "m.version = _nf\n"
            "import xtim\nprint(xtim.__version__)\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == _pyproject_version() + "+dev", out.stderr


def test_citation_matches_pyproject():
    _require_source_tree()
    assert _citation_version() == _pyproject_version(), (
        f"CITATION.cff ({_citation_version()}) disagrees with pyproject.toml "
        f"({_pyproject_version()}) — citations would name a version that was "
        f"never released")
