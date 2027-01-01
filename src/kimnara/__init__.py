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

"""Kimnara: Modern scientific computing framework."""

__all__ = [
    "AVX",
    "AVX512",
    "SSE",
    "A",
    "Alignment",
    "C",
    "CacheWarning",
    "Error",
    "F",
    "Module",
    "Mut",
    "Pad",
    "PerformanceWarning",
    "RedefinitionError",
    "TypeInferenceError",
    "ValidationError",
    "array",
    "asarray",
    "ccall",
    "cdecl",
    "cfunc",
    "cycall",
    "cydecl",
    "empty",
    "func",
    "gufunc",
    "isaligned",
    "quantity",
    "ufunc",
]

from . import align as align
from . import logging as logging
from . import ops as ops
from . import threading as threading
from . import typing as typing
from ._ffi import ccall, cdecl, cycall, cydecl
from ._functions import Module, cfunc, func, gufunc, ufunc
from ._quantity import quantity
from ._types import AVX, AVX512, SSE, A, Alignment, C, F, Pad
from .align import array, asarray, empty, isaligned
from .exceptions import (
    CacheWarning,
    Error,
    PerformanceWarning,
    RedefinitionError,
    TypeInferenceError,
    ValidationError,
)
from .typing import Mut
