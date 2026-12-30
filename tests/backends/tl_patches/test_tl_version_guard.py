"""transformer-lens 4 is refused with one clear error at import, not by scattered failures later."""

import importlib.metadata
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.version import Version


def _load_guard():
    """``_tl_patches`` loaded by path: ``import circuitkit`` itself raises under transformer-lens 4."""
    root = Path(importlib.util.find_spec("circuitkit").submodule_search_locations[0])
    spec = importlib.util.spec_from_file_location(
        "_tl_patches_guard", root / "_tl_patches" / "__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load_guard()


@pytest.fixture
def fresh_install(monkeypatch):
    """Run ``install()`` as the first import would: no patch hook on ``sys.meta_path`` yet."""
    monkeypatch.setattr(
        sys,
        "meta_path",
        [f for f in sys.meta_path if not isinstance(f, guard.TransformerLensPatchFinder)],
    )

    def fake_version(version):
        def _version(name):
            if version is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return version

        monkeypatch.setattr(importlib.metadata, "version", _version)

    return fake_version


@pytest.mark.parametrize("version", ["4.4.1", "4.0.0", "4.0.0rc1", "4.0.0.dev0", "5.0.0"])
def test_a_transformer_lens_4_or_later_is_refused(version, fresh_install):
    fresh_install(version)
    with pytest.raises(ImportError) as err:
        guard.install()
    message = str(err.value)
    assert f"transformer-lens {version} is installed" in message
    assert "transformer-lens==3.8.*" in message
    assert 'pip install "transformer-lens==3.8.0"' in message


@pytest.mark.parametrize("version", ["3.8.0", "3.8.1", "3.8.2.post1", "3.9.0", "3.8.0rc1"])
def test_transformer_lens_3_is_not_refused(version):
    guard.check_supported(version)


def test_another_3_8_install_only_warns(fresh_install):
    fresh_install("3.8.1")
    with pytest.warns(UserWarning, match="needs transformer-lens==3.8.0"):
        assert guard.install() is None


def test_a_missing_transformer_lens_is_not_an_error(fresh_install):
    fresh_install(None)
    assert guard.install() is None


def test_import_circuitkit_fails_clearly_under_the_installed_transformer_lens():
    if Version(importlib.metadata.version("transformer-lens")).major < 4:
        pytest.skip("needs transformer-lens 4 installed")
    r = subprocess.run(
        [sys.executable, "-c", "import circuitkit"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert r.returncode != 0, r.stdout
    assert "supports transformer-lens==3.8.* only" in r.stderr, r.stderr[-400:]
