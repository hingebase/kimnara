# Copyright 2026 hingebase

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

__all__ = ["invsqrt", "with_gil", "without_gil"]

import sys

import numpy as np
import optype.numpy as onp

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
