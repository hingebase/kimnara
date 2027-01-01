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

__all__ = ["OpenMPNumPyVectorize", "openmp_available"]

import platform
import sys
from collections.abc import Callable
from typing import override

from . import _genericpool, register_custom_backend


class OpenMPNumPyVectorize(_genericpool.NumPyVectorize):
    @classmethod
    @override
    def backend_pypi_extra(cls) -> str:
        match sys.platform, platform.machine():
            case ("win32", "AMD64") | ("darwin", "x86_64"):
                return "nonfree"
            case _:
                return "pyomp"

    @classmethod
    @override
    def backend_site_package_name(cls) -> str:
        match sys.platform, platform.machine():
            case ("win32", "AMD64") | ("darwin", "x86_64"):
                return "intel-openmp"
            case _:
                return "pyomp"

    @override
    def np_vectorize_impl(self, func: Callable[[int], None], n: int) -> None:
        if not _openmp:
            self.backend_unavailable("LLVM OpenMP runtime is not installed")
        _genericpool.check_num_threads(_openmp)
        excs: list[BaseException] = []
        _openmp.np_vectorize(func, n, excs)
        if excs:
            message = "Error calling OpenMP parallelized function"
            raise BaseExceptionGroup(message, excs)


with _genericpool.add_dll_directory():
    try:
        from . import _openmp
    except ImportError:
        _openmp = None
    else:
        register_custom_backend(
            "openmp",
            _openmp.get_num_threads,
            _openmp.get_thread_id,
            _openmp.parallel_for,
            OpenMPNumPyVectorize,
        )


def openmp_available() -> bool:
    return bool(_openmp)
