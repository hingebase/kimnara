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

import sys
import warnings
from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Protocol,
    cast,
    overload,
)

from numba.core import compiler, dispatcher, errors, registry  # pyright: ignore[reportMissingTypeStubs]

from kimnara import _utils
from kimnara._typing import CustomInliningRule, FastMathOptions

from . import _cfunc, _func

if TYPE_CHECKING:
    import kimnara as kn

with warnings.catch_warnings(
    action="ignore",
    category=errors.NumbaPendingDeprecationWarning,
):
    from numba.pycc.compiler import ExportEntry  # pyright: ignore[reportMissingTypeStubs]

type _FuncAlignment = str | Literal[
    kn.Alignment.A,
    kn.Alignment.C,
    kn.Alignment.F,
]


class _ExportEntryEx(NamedTuple):
    inner: ExportEntry
    flags: compiler.Flags
    pipeline_class: type[compiler.CompilerBase] | None


class _NumbaFuncDecorator(Protocol):
    @overload
    def __call__[T: _func.Output](
        self,
        wrapped: Callable[..., T],
        /,
    ) -> _func.RestrictedNumbaFunc[T]: ...

    @overload
    def __call__[T: _func.Outputs](
        self,
        wrapped: Callable[..., T],
        /,
    ) -> _func.RestrictedNumbaFunc[T]: ...


class Module:
    def __init__(self, pickling_name: str | None = None) -> None:
        self._exported_functions: dict[str, _ExportEntryEx] = {}
        if pickling_name:
            # ruff: disable[private-member-access]
            try:
                module = sys._getframemodulename(1)  # pyright: ignore[reportPrivateUsage]
            except AttributeError:
                self.__module__ = sys._getframe(1).f_globals["__name__"]  # pyright: ignore[reportPrivateUsage]
                self._name = pickling_name
            # ruff: enable[private-member-access]
            else:
                if not module:
                    message = (
                        "`kn.Module` must be defined at module level "
                        "when `pickling_name` is present"
                    )
                    raise RuntimeError(message)
                self.__module__ = module
                self._name = pickling_name

    @overload
    def cfunc(
        self,
        wrapped: Callable[..., object],
        /,
    ) -> _cfunc.NumbaCFunc: ...

    @overload
    def cfunc(
        self,
        /,
        *,
        boundscheck: bool | None = ...,
        cache: bool | None = ...,
        exported_name: str | None = ...,
        fastmath: FastMathOptions = ...,
        forceinline: bool = ...,
        inline: Literal["always", "never"] | CustomInliningRule = ...,
        pipeline_class: type[compiler.CompilerBase] | None = None,
    ) -> Callable[[Callable[..., object]], _cfunc.NumbaCFunc]: ...

    def cfunc(  # ruff: ignore[too-many-parameters]
        self,
        wrapped: Callable[..., Any] | None = None,
        /,
        *,
        boundscheck: bool | None = None,
        cache: bool | None = None,
        exported_name: str | None = None,
        fastmath: FastMathOptions = False,
        forceinline: bool = False,
        inline: Literal["always", "never"] | CustomInliningRule = "never",
        pipeline_class: type[compiler.CompilerBase] | None = None,
    ) -> Callable[..., Any]:
        if wrapped:
            symbol = self._symbol(exported_name, wrapped)
            cfunc = _cfunc.NumbaCFunc(wrapped)
            self._exported_functions[symbol] = _export_entry(
                symbol,
                cfunc.dispatcher,
                wrapped,
            )
            return cfunc

        def decorator(wrapped: Callable[..., object], /) -> _cfunc.NumbaCFunc:
            symbol = self._symbol(exported_name, wrapped)
            cfunc = _cfunc.NumbaCFunc(
                wrapped,
                boundscheck=boundscheck,
                cache=cache,
                fastmath=fastmath,
                forceinline=forceinline,
                inline=inline,
                pipeline_class=pipeline_class,
            )
            self._exported_functions[symbol] = _export_entry(
                symbol,
                cfunc.dispatcher,
                wrapped,
                pipeline_class=pipeline_class,
            )
            return cfunc
        return decorator

    @property
    def export_entries(self) -> list[_ExportEntryEx]:
        return sorted(
            self._exported_functions.values(),
            key=lambda entry: entry.inner.symbol,
        )

    @overload
    def func[T: _func.Output](
        self,
        wrapped: Callable[..., T],
        /,
    ) -> _func.RestrictedNumbaFunc[T]: ...

    @overload
    def func[T: _func.Outputs](
        self,
        wrapped: Callable[..., T],
        /,
    ) -> _func.RestrictedNumbaFunc[T]: ...

    @overload
    def func(
        self,
        /,
        *,
        align: _FuncAlignment = ...,
        boundscheck: bool | None = ...,
        cache: bool | None = ...,
        error_model: Literal["python", "numpy"] = ...,
        exported_name: str | None = ...,
        fastmath: FastMathOptions = ...,
        forceinline: bool = ...,
        inline: Literal["always", "never"] | CustomInliningRule = ...,
        nogil: bool = ...,
        pipeline_class: type[compiler.CompilerBase] | None = ...,
    ) -> _NumbaFuncDecorator: ...

    def func(  # ruff: ignore[too-many-parameters]
        self,
        wrapped: Callable[..., Any] | None = None,
        /,
        *,
        align: _FuncAlignment = "A",
        boundscheck: bool | None = None,
        cache: bool | None = None,
        error_model: Literal["python", "numpy"] = "numpy",
        exported_name: str | None = None,
        fastmath: FastMathOptions = False,
        forceinline: bool = False,
        inline: Literal["always", "never"] | CustomInliningRule = "never",
        nogil: bool = False,
        pipeline_class: type[compiler.CompilerBase] | None = None,
    ) -> Callable[..., Any]:
        if wrapped:
            symbol = self._symbol(exported_name, wrapped)
            func = _func.RestrictedNumbaFunc(wrapped)
            self._exported_functions[symbol] = _export_entry(
                symbol,
                func.dispatcher,
                wrapped,
            )
            return func

        def decorator[T](
            wrapped: Callable[..., T],
            /,
        ) -> _func.RestrictedNumbaFunc[T]:
            symbol = self._symbol(exported_name, wrapped)
            func = _func.RestrictedNumbaFunc(
                wrapped,
                align=align,
                boundscheck=boundscheck,
                cache=cache,
                error_model=error_model,
                fastmath=fastmath,
                forceinline=forceinline,
                inline=inline,
                nogil=nogil,
                pipeline_class=pipeline_class,
            )
            self._exported_functions[symbol] = _export_entry(
                symbol,
                func.dispatcher,
                wrapped,
                pipeline_class=pipeline_class,
            )
            return func
        return decorator

    def __reduce__(self) -> str:
        return self._name

    def _symbol(
        self,
        exported_name: str | None,
        wrapped: Callable[..., object],
    ) -> str:
        if not exported_name:
            exported_name = wrapped.__name__
        if exported_name in self._exported_functions:
            message = f"duplicated export symbol {exported_name}"
            raise KeyError(message)
        return exported_name


def _export_entry(
    symbol: str,
    disp: dispatcher.Dispatcher,
    wrapped: Callable[..., object],
    pipeline_class: type[compiler.CompilerBase] | None = None,
) -> _ExportEntryEx:
    entry = ExportEntry(symbol, _utils.get_signature(disp), wrapped)
    flags = compiler.Flags()
    opts = cast("registry.CPUDispatcher", disp).targetdescr.options
    opts.parse_as_flags(flags, disp.targetoptions)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    flags.no_compile = True  # pyright: ignore[reportAttributeAccessIssue]
    return _ExportEntryEx(entry, flags, pipeline_class)
