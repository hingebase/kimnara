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

__all__ = ["PyUFunc_FromFuncAndData"]

import collections
import ctypes
import dataclasses
import decimal
import fractions
import math
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Never, override

import llvmlite.binding  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import optype.numpy as onp
from numpy._core._multiarray_umath import _UFUNC_API  # pyright: ignore[reportUnknownVariableType]  # ruff: ignore[import-private-name]
from pint.facets.nonmultiplicative import definitions
from pint.facets.plain import UnitDefinition

import kimnara as kn
from kimnara import _spec, _utils

from . import _accel

if TYPE_CHECKING:
    from kimnara._functions._cfunc import NumbaCFunc

_DecimalLike = decimal.Decimal | fractions.Fraction

_NANF = np.uint32(0x7ff80000)
_NANF_2 = np.uint64(0x7ff800007ff80000)


class _LogarithmicConverter(definitions.LogarithmicConverter):
    @override
    def from_reference(self, value: Any, inplace: bool = False) -> Any:
        scale = self.logfactor / math.log(self.logbase)
        offset = scale * -math.log(self.scale)
        if inplace:
            np.log(value, value)
            _fma(value, scale, offset, value)
        else:
            value = np.log(value)
            if onp.is_array_nd(value):
                _fma(value, scale, offset, value)
            else:
                value = _fma(value, scale, offset)
        return value

    @override
    def to_reference(self, value: Any, inplace: bool = False) -> Any:
        scale = math.log(self.logbase) / self.logfactor
        offset = math.log(self.scale)
        if inplace:
            _fma(value, scale, offset, value)
            np.exp(value, value)
        else:
            value = _fma(value, scale, offset)
            if onp.is_array_nd(value):
                np.exp(value, value)
            else:
                value = np.exp(value)
        return value


class _OffsetConverter(definitions.OffsetConverter):
    @override
    def from_reference(self, value: object, inplace: bool = False) -> Any:
        if isinstance(value, _DecimalLike):
            # https://github.com/hgrecco/pint/pull/2318
            return super().from_reference(value, inplace)
        scale = 1. / self.scale
        offset = -self.offset / self.scale
        if inplace:
            _fma(value, scale, offset, value)
        else:
            value = _fma(value, scale, offset)
        return value

    @override
    def to_reference(self, value: object, inplace: bool = False) -> Any:
        if isinstance(value, _DecimalLike):
            return super().to_reference(value, inplace)
        if inplace:
            _fma(value, self.scale, self.offset, value)
        else:
            value = _fma(value, self.scale, self.offset)
        return value


def _fma(x1: object, x2: object, x3: object, /, out: object = None) -> object:
    global _fma  # ruff: ignore[global-statement]
    with _lock:
        if not _cfuncs:
            cache = _utils.is_editable() is False
            compiler = kn.cfunc(boundscheck=False, cache=cache, nopython=True)
            sfma = compiler(_sfma)
            dfma = compiler(_dfma)
            csfma = compiler(_csfma)
            zdfma = compiler(_zdfma)
            _cfuncs.extend([sfma, dfma, csfma, zdfma])
            _fma = _accel.fma(
                sfma.address,
                dfma.address,
                csfma.address,
                zdfma.address,
            )
    return _fma(x1, x2, x3, out)


def _import_umath() -> Callable[
    [object, None, bytes, int, int, int, int, bytes, bytes, int],
    np.ufunc,
]:
    # ruff: disable[non-lowercase-variable-in-function]
    PyCapsule_GetPointer = ctypes.PYFUNCTYPE(
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.py_object,
        ctypes.c_char_p,
    )(("PyCapsule_GetPointer", ctypes.pythonapi))
    PyUFunc_API = PyCapsule_GetPointer(_UFUNC_API, None)
    # ruff: enable[non-lowercase-variable-in-function]
    return ctypes.PYFUNCTYPE(
        ctypes.py_object,
        ctypes.c_void_p,  # func
        ctypes.c_void_p,  # data
        ctypes.c_char_p,  # types
        ctypes.c_int,  # ntypes
        ctypes.c_int,  # nin
        ctypes.c_int,  # nout
        ctypes.c_int,  # identity
        ctypes.c_char_p,  # name
        ctypes.c_char_p,  # doc
        ctypes.c_int,  # unused
    )(PyUFunc_API[1])


def _update(definition: UnitDefinition) -> UnitDefinition:
    match cvt := definition.converter:
        case definitions.LogarithmicConverter():
            return dataclasses.replace(
                definition,
                converter=_LogarithmicConverter(
                    scale=cvt.scale,
                    logbase=cvt.logbase,
                    logfactor=cvt.logfactor,
                ),
            )
        case definitions.OffsetConverter():
            return dataclasses.replace(
                definition,
                converter=_OffsetConverter(scale=cvt.scale, offset=cvt.offset),
            )
        case _:
            return definition


def _sfma(
    _context: "kn.typing.CPointer[Never]",
    data: "kn.typing.CPointer[np.intp]",
    dimensions: "kn.typing.CPointer[np.intp]",
    strides: "kn.typing.CPointer[np.intp]",
    _auxdata: "kn.typing.CPointer[Never]",
) -> np.intc:
    out1 = data[3]
    os1 = strides[3]
    if strides[1] | strides[2]:
        for _ in range(dimensions[0]):
            kn.ops.cast("kn.typing.CPointer[np.uint32]", out1)[0] = _NANF
            out1 += os1
        return kn.ops.unreachable()
    is1 = strides[0]

    in1 = data[0]
    in2 = kn.ops.cast("kn.typing.CPointer[np.float32]", data[1])[0]
    in3 = kn.ops.cast("kn.typing.CPointer[np.float32]", data[2])[0]
    for _ in range(dimensions[0]):
        kn.ops.cast("kn.typing.CPointer[np.float32]", out1)[0] = kn.ops.fma(
            kn.ops.cast("kn.typing.CPointer[np.float32]", in1)[0],
            in2,
            in3,
        )
        in1 += is1
        out1 += os1
    return np.intc(0)


def _dfma(
    _context: "kn.typing.CPointer[Never]",
    data: "kn.typing.CPointer[np.intp]",
    dimensions: "kn.typing.CPointer[np.intp]",
    strides: "kn.typing.CPointer[np.intp]",
    _auxdata: "kn.typing.CPointer[Never]",
) -> np.intc:
    out1 = data[3]
    os1 = strides[3]
    if strides[1] | strides[2]:
        for _ in range(dimensions[0]):
            kn.ops.cast("kn.typing.CPointer[np.float64]", out1)[0] = math.nan
            out1 += os1
        return kn.ops.unreachable()
    is1 = strides[0]

    in1 = data[0]
    in2 = kn.ops.cast("kn.typing.CPointer[np.float64]", data[1])[0]
    in3 = kn.ops.cast("kn.typing.CPointer[np.float64]", data[2])[0]
    for _ in range(dimensions[0]):
        kn.ops.cast("kn.typing.CPointer[np.float64]", out1)[0] = kn.ops.fma(
            kn.ops.cast("kn.typing.CPointer[np.float64]", in1)[0],
            in2,
            in3,
        )
        in1 += is1
        out1 += os1
    return np.intc(0)


def _csfma(
    _context: "kn.typing.CPointer[Never]",
    data: "kn.typing.CPointer[np.intp]",
    dimensions: "kn.typing.CPointer[np.intp]",
    strides: "kn.typing.CPointer[np.intp]",
    _auxdata: "kn.typing.CPointer[Never]",
) -> np.intc:
    out1 = data[3]
    os1 = strides[3]
    if strides[1] | strides[2]:
        for _ in range(dimensions[0]):
            kn.ops.cast("kn.typing.CPointer[np.uint64]", out1)[0] = _NANF_2
            out1 += os1
        return kn.ops.unreachable()
    is1 = strides[0]

    in1 = data[0]
    in2 = kn.ops.cast("kn.typing.CPointer[np.float32]", data[1])[0]
    in3 = kn.ops.cast("kn.typing.CPointer[np.float32]", data[2])[0]
    for _ in range(dimensions[0]):
        kn.ops.cast("kn.typing.CPointer[np.complex64]", out1)[0] = kn.ops.fma(
            kn.ops.cast("kn.typing.CPointer[np.complex64]", in1)[0],
            in2,
            in3,
        )
        in1 += is1
        out1 += os1
    return np.intc(0)


def _zdfma(
    _context: "kn.typing.CPointer[Never]",
    data: "kn.typing.CPointer[np.intp]",
    dimensions: "kn.typing.CPointer[np.intp]",
    strides: "kn.typing.CPointer[np.intp]",
    _auxdata: "kn.typing.CPointer[Never]",
) -> np.intc:
    out1 = data[3]
    os1 = strides[3]
    if strides[1] | strides[2]:
        for _ in range(dimensions[0]):
            ptr = kn.ops.cast("kn.typing.CPointer[np.float64]", out1)
            ptr[0] = ptr[1] = math.nan
            out1 += os1
        return kn.ops.unreachable()
    is1 = strides[0]

    in1 = data[0]
    in2 = kn.ops.cast("kn.typing.CPointer[np.float64]", data[1])[0]
    in3 = kn.ops.cast("kn.typing.CPointer[np.float64]", data[2])[0]
    for _ in range(dimensions[0]):
        kn.ops.cast("kn.typing.CPointer[np.complex128]", out1)[0] = kn.ops.fma(
            kn.ops.cast("kn.typing.CPointer[np.complex128]", in1)[0],
            in2,
            in3,
        )
        in1 += is1
        out1 += os1
    return np.intc(0)


PyUFunc_FromFuncAndData = _import_umath()
_cfuncs: list["NumbaCFunc"] = []
_lock = threading.Lock()
if llvmlite.binding.get_host_cpu_features().get("fma"):  # pyright: ignore[reportUnknownMemberType]
    # ruff: disable[private-member-access]
    _spec.ureg._units = collections.ChainMap({  # pyright: ignore[reportPrivateUsage]
        k: _update(v) for k, v in _spec.ureg._units.items()  # pyright: ignore[reportPrivateUsage]
    })
    # ruff: enable[private-member-access]
