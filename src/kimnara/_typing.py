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
    "SCT",
    "ArrayLike",
    "CustomInliningRule",
    "FastMathOptions",
    "Input",
    "Number",
    "NumberT",
    "Numeric",
    "NumericInput",
    "NumericOutput",
    "Output",
    "Outputs",
    "Scalar",
    "UFuncKwargs",
    "VarArgsIntrinsic",
]

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import optype.numpy as onp
from numba.core import cpu_options, ir  # pyright: ignore[reportMissingTypeStubs]
from pint.facets.numpy.quantity import NumpyQuantity
from pint.facets.plain import PlainQuantity
from typing_extensions import TypeAliasType, TypedDict, TypeVar  # ruff: ignore[deprecated-import]

if TYPE_CHECKING:
    from llvmlite.ir import Value  # pyright: ignore[reportMissingTypeStubs]

    import kimnara as kn

type Number = (
    np.int8 | np.int16 | np.int32 | np.int64 | np.intp
    | np.uint8 | np.uint16 | np.uint32 | np.uint64 | np.uintp
    | np.float32 | np.float64 | np.complex64 | np.complex128
)
NumberT = TypeVar(
    "NumberT",
    np.int8, np.int16, np.int32, np.int64, np.intp,
    np.uint8, np.uint16, np.uint32, np.uint64, np.uintp,
    np.float32, np.float64, np.complex64, np.complex128,
)
type Numeric = ArrayLike[np.number]
type NumericInput[T: Numeric] = T | PlainQuantity[T]
type NumericOutput[T: Numeric] = T | NumpyQuantity[T]
type Scalar = np.bool_ | Number
SCT = TypeVar(
    "SCT",
    np.bool_,
    np.int8, np.int16, np.int32, np.int64, np.intp,
    np.uint8, np.uint16, np.uint32, np.uint64, np.uintp,
    np.float32, np.float64, np.complex64, np.complex128,
)

_SCT = TypeVar("_SCT", bound=np.generic)
_ShapeT = TypeVar("_ShapeT", bound=tuple[int, ...], default=Any)
ArrayLike = TypeAliasType(
    "ArrayLike",
    _SCT | np.ndarray[_ShapeT, np.dtype[_SCT]],
    type_params=(_SCT, _ShapeT),
)
type Input = complex | ArrayLike[Scalar] | PlainQuantity[ArrayLike[Number]]
type Output = ArrayLike[Scalar] | NumpyQuantity[ArrayLike[Number]]
type Outputs = Output | tuple[Output, ...]

type CustomInliningRule = Callable[[ir.Expr, Any, Any], bool]
type _FastMathFlags = Literal[
    "fast",
    "nnan", "ninf", "nsz", "arcp",
    "contract", "afn", "reassoc",
]
type FastMathOptions = (
    bool
    | set[_FastMathFlags]
    | dict[_FastMathFlags, bool]
    | cpu_options.FastMathOptions
)
type VarArgsIntrinsic = kn.typing.Intrinsic[*tuple[Value, ...]]


class UFuncKwargs(TypedDict, total=False):
    where: onp.ToJustBool | onp.ToJustBoolND | None
    order: Literal["A", "C", "F", "K"]
    subok: bool
