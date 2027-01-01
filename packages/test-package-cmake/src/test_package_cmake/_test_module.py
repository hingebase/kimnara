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

__all__ = [
    "invsqrt",
    "parallel_sleep",
    "pyomp_num_threads",
    "with_gil",
    "without_gil",
]

import contextlib
import platform
import sys
from collections.abc import Callable
from typing import LiteralString, no_type_check

import numpy as np
import optype.numpy as onp
from numba.core import compiler  # pyright: ignore[reportMissingTypeStubs]

import kimnara as kn

_module = kn.Module()
if sys.platform == "win32":
    _lib = f"python3{sys.version_info.minor}"
else:
    _lib = "c"
if sys.version_info >= (3, 13):
    _function_name = "PyThreadState_GetUnchecked"
else:
    _function_name = "_PyThreadState_UncheckedGet"


@_module.func(align="C", fastmath=True)
def invsqrt(x: onp.Array1D[kn.Mut[np.float32]]) -> None:
    for i in range(len(x)):
        x[i] = np.reciprocal(np.sqrt(x[i]))


@no_type_check
def _pyomp_available() -> tuple[
    type[compiler.CompilerBase],
    Callable[[], np.intc],
    Callable[[LiteralString], contextlib.AbstractContextManager[None, None]],
] | None:
    if (
        sys.version_info >= (3, 15)
        or (sys.platform, platform.machine()) not in {
            ("darwin", "arm64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
        }
    ):
        return None
    from numba.openmp import compiler, omp_get_max_threads, openmp_context  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]  # ruff: ignore[import-outside-top-level]
    return compiler.CustomCompiler, omp_get_max_threads, openmp_context


match _pyomp_available():
    case None:
        @_module.func
        def parallel_sleep() -> None:
            pass

        @_module.func
        def pyomp_num_threads() -> np.intc:
            return np.intc(1)
    case CustomCompiler, omp_get_max_threads, openmp:
        @kn.cdecl
        def sleep(seconds: np.uintc) -> np.uintc: ...

        @_module.func(pipeline_class=CustomCompiler)
        def parallel_sleep() -> None:
            with openmp("parallel for num_threads(2)"):
                for _ in range(2):
                    sleep(1)

        @_module.func
        def pyomp_num_threads() -> np.intc:
            return omp_get_max_threads()


@kn.cdecl(lib=_lib, function_name=_function_name)
def _gil_held() -> np.uintp: ...


@_module.func(nogil=False)
def with_gil() -> np.uintp:
    return _gil_held()


@_module.func(nogil=True)
def without_gil() -> np.uintp:
    return _gil_held()


# Taken from numba.tests.test_fastmath
@_module.cfunc(fastmath={"reassoc", "nsz"}, exported_name="with_fast_math")
def _with_fast_math(a: np.float64, b: np.float64) -> np.float64:
    return a - b + b


@_module.cfunc(fastmath={"reassoc"}, exported_name="without_fast_math")
def _without_fast_math(a: np.float64, b: np.float64) -> np.float64:
    return a - b + b
