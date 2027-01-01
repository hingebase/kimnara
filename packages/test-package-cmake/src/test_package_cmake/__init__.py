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

"""A package built with Kimnara."""

__all__ = [
    "call_cfunc_in_numba",
    "dll",
    "erf",
    "erf_cydecl",
    "erf_libm_numba",
    "erf_scipy_ctypes",
    "erf_scipy_numba",
    "hello",
    "invsqrt",
    "lstsq_ctypes",
    "lstsq_numba",
    "parallel_sleep",
    "pyomp_num_threads",
    "qsort",
    "test_logging_capi",
    "with_gil",
    "without_gil",
]

from ._test import (
    call_cfunc_in_numba,
    erf,
    erf_cydecl,
    erf_libm_numba,
    erf_scipy_ctypes,
    erf_scipy_numba,
    hello,
    lstsq_ctypes,
    lstsq_numba,
    qsort,
    test_logging_capi,
)
from ._test_module import __file__ as dll
from ._test_module import (
    invsqrt,
    parallel_sleep,
    pyomp_num_threads,
    with_gil,
    without_gil,
)
