# Copyright 2026-2027 hingebase

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Type checking and linting."""

import contextlib
import importlib.metadata
import os
import pathlib
import platform
import runpy
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import sysconfig
from collections.abc import Generator
from typing import TYPE_CHECKING, NoReturn

import pytest
from nodejs_wheel import executable

if TYPE_CHECKING:
    from _typeshed import StrPath

if sys.platform == "win32":
    from contextlib import nullcontext as _astral_context  # pyright: ignore[reportAssignmentType]
else:
    @contextlib.contextmanager
    def _astral_context(monkeypatch: pytest.MonkeyPatch) -> Generator[object]:
        def execvp(executable: str, args: list[str]) -> NoReturn:
            nonlocal patched
            patched = True
            sys.exit(subprocess.call(args, executable=executable))  # ruff: ignore[subprocess-without-shell-equals-true]
        patched = False
        monkeypatch.setattr(os, "execvp", execvp)
        try:
            yield
        finally:
            assert patched


def test_basedpyright(monkeypatch: pytest.MonkeyPatch) -> None:
    """Type checking with basedpyright."""
    if (
        os.getenv("PIXI_PROJECT_NAME") == "kimnara"
        and sys.platform == "win32"
        and sys.version_info >= (3, 15)
    ):
        executable.ROOT_DIR = os.environ["CONDA_PREFIX"]
    argv = [
        "basedpyright",
        "--pythonpath", sys.executable,
        # "--threads",  # Enable if better performance observed
    ]
    monkeypatch.setattr(sys, "argv", argv)
    _run_module("basedpyright")


@pytest.mark.skipif(
    os.getenv("PIXI_PROJECT_NAME") == "kimnara"
        and os.getenv("PIXI_ENVIRONMENT_NAME", "default") != "default",
    reason="It's unnecessary to run clangd-tidy for each Python environment",
)
def test_clangd_tidy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linting with clangd-tidy."""
    src = pathlib.Path(__file__).parent.with_name("src").resolve(strict=True)
    config = src.with_name("build") / "compile_commands.json"
    if not config.is_file():
        if sys.platform.startswith(("darwin", "win32")):
            pytest.fail("Please run `pixi r configure` manually")
        subprocess.run(["pixi", "r", "--clean-env", "configure"], check=True)  # ruff: ignore[start-process-with-partial-path]
        assert config.is_file()
    argv = ["clangd-tidy", *map(str, src.rglob("*.cpp"))]
    monkeypatch.setattr(sys, "argv", argv)
    _run_module("clangd_tidy")


@pytest.mark.skipif(
    os.getenv("PIXI_PROJECT_NAME") != "kimnara",
    reason="It's unnecessary to run `pip check` with pure-PyPI dependencies",
)
def test_conda_pypi_interoperability() -> None:
    """The Conda packages should have compatible PyPI dependencies."""
    args = ["uv", "pip", "check", "--python", sys.executable]
    subprocess.run(args, check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


@pytest.mark.skipif(
    os.getenv("PIXI_PROJECT_NAME") == "kimnara"
        and os.getenv("PIXI_ENVIRONMENT_NAME", "default") != "default",
    reason="It's unnecessary to run Ruff for each Python environment",
)
def test_ruff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linting with Ruff."""
    args = ["ruff", "check", "--ignore", "FIX002"]
    try:
        importlib.metadata.distribution("ruff")
    except ModuleNotFoundError:
        subprocess.run(args, check=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    else:
        monkeypatch.setattr(sys, "argv", args)
        with _astral_context(monkeypatch):
            _run_module("ruff")


@pytest.mark.skipif(
    os.getenv("PIXI_PROJECT_NAME") == "kimnara"
        and os.getenv("PIXI_ENVIRONMENT_NAME", "default") != "default",
    reason="It's unnecessary to run ryl for each Python environment",
)
@pytest.mark.skipif(
    sys.platform == "darwin" and platform.machine() == "x86_64",
    reason="https://github.com/owenlamont/ryl/pull/130",
)
def test_ryl() -> None:
    """Linting with ryl."""
    subprocess.run([_which("ryl"), "."], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


@pytest.mark.skipif(
    os.getenv("PIXI_PROJECT_NAME") == "kimnara"
        and os.getenv("PIXI_ENVIRONMENT_NAME", "default") != "default",
    reason="It's unnecessary to run Tombi for each Python environment",
)
def test_tombi() -> None:
    """Linting with Tombi."""
    subprocess.run([_which("tombi"), "lint"], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


def _run_module(module_name: str) -> None:
    try:
        runpy.run_module(module_name, run_name="__main__")
    except SystemExit as e:
        code = e.code
    else:
        return
    assert code == 0


def _which(name: str) -> "StrPath":
    normalized_name = os.path.normcase(name + sysconfig.get_config_var("EXE"))
    try:
        dist = importlib.metadata.distribution(name)
    except ModuleNotFoundError:
        pass
    else:
        if paths := dist.files:
            for p in paths:
                if os.path.normcase(p.name) == normalized_name:
                    found = dist.locate_file(p)
                    if isinstance(found, pathlib.Path):
                        return found
                    break
    return normalized_name
