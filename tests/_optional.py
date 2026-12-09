"""Optional third-party test dependencies (stim, scipy, ...: the ``[decode]`` / ``[dev]`` extras), imported lazily.

``stim = optional("stim")`` binds a stand-in for the module: its first attribute access imports the module with
``pytest.importorskip``, so a test that uses it SKIPS when the package is absent, while the rest of the test module
still runs (a plain ``import stim`` at module level would fail the whole module's collection in an environment
without the extras, e.g. a bare ``pip install xtim``). With the package installed every attribute is the real
module's: no behaviour change.
"""
import pytest


class _Optional:
    __slots__ = ("_name", "_mod")

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", None)

    def __getattr__(self, attr):
        mod = self._mod
        if mod is None:
            mod = pytest.importorskip(self._name)
            object.__setattr__(self, "_mod", mod)
        return getattr(mod, attr)

    def __repr__(self):
        return f"<optional module {self._name!r}>"


def optional(name: str):
    """A lazily imported optional module: attribute access imports it or skips the calling test."""
    return _Optional(name)
