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

"""Test Kimnara modules."""

import ctypes
import math
import platform
import time

import numpy as np
import pytest
import test_package_cmake

_PYOMP_NUM_THREADS = test_package_cmake.pyomp_num_threads()
assert isinstance(_PYOMP_NUM_THREADS, int)


def test_cfunc() -> None:
    """`kn.Module.cfunc` should work as expected."""
    dll = ctypes.cdll[test_package_cmake.dll]
    ftype = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_double)
    with_fast_math = ftype(("with_fast_math", dll))
    without_fast_math = ftype(("without_fast_math", dll))
    expected = 0.5
    assert with_fast_math(expected, math.inf) == expected
    assert math.isnan(without_fast_math(expected, math.inf))


def test_gil() -> None:
    """`kn.Module.func(nogil=)` should work as expected."""
    assert test_package_cmake.with_gil()
    assert not test_package_cmake.without_gil()


@pytest.mark.skipif(
    _PYOMP_NUM_THREADS == 1,
    reason="Unsupported platform, Python version or single-threaded CPU",
)
def test_pyomp() -> None:
    """`kn.Module` should support PyOMP."""
    tic = time.monotonic()
    test_package_cmake.parallel_sleep()
    toc = time.monotonic()
    eps = toc - math.nextafter(toc, -math.inf)
    assert 1-eps < toc-tic < 2-eps  # ruff: ignore[missing-whitespace-around-arithmetic-operator]


@pytest.mark.skipif(
    "AMD64" != platform.machine() != "x86_64",
    reason="This test hasn't been implemented on non-x86 platforms",
)
def test_target_cpu() -> None:
    """`TARGET_CPU` should be respected in module compilation."""
    import test_package_cmake.test_module  # ruff: ignore[import-outside-top-level]
    a = np.zeros(4, np.float32)  # SSE alignment is the default
    a[0] = 1
    np.nextafter.accumulate(a, out=a)
    np.reciprocal.at(a, 3)
    np.nextafter.at(a, [0, 3], np.float32(2))
    b = a.copy()
    test_package_cmake.invsqrt(a)
    test_package_cmake.test_module.invsqrt(b)
    np.asarray_chkfinite(a)
    np.asarray_chkfinite(b)
    for i in range(4):
        assert a[i] != b[i]
