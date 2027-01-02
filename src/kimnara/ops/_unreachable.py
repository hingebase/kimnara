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

__all__ = ["unreachable"]

from typing import TYPE_CHECKING, NoReturn

import numba.extending  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
from numba.core import cpu, types  # pyright: ignore[reportMissingTypeStubs]
from numba.core.typing import context, templates  # pyright: ignore[reportMissingTypeStubs]

if TYPE_CHECKING:
    from llvmlite import ir  # pyright: ignore[reportMissingTypeStubs]

    import kimnara as kn


def unreachable() -> NoReturn:
    message = "Unreachable"
    raise AssertionError(message)


def _codegen(
    context: cpu.CPUContext,
    builder: "ir.IRBuilder",
    _signature: templates.Signature,
    _args: tuple[()],
) -> None:
    pyapi = context.get_python_api(builder)  # pyright: ignore[reportUnknownMemberType]
    pyapi.err_set_string("PyExc_AssertionError", "Unreachable")  # pyright: ignore[reportUnknownMemberType]


@numba.extending.intrinsic  # pyright: ignore[reportUnknownMemberType]
def _intrinsic(_: context.Context) -> "kn.typing.Intrinsic[()]":
    return types.void(), _codegen  # pyright: ignore[reportUnknownVariableType]


def _overload() -> np.intc:
    _intrinsic()  # pyright: ignore[reportCallIssue]
    return np.intc(-1)


numba.extending.overload(unreachable)(lambda: _overload)  # pyright: ignore[reportUnknownMemberType]
