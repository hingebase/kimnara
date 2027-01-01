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

import argparse
import contextlib
import json
import keyword
import os
import pathlib
import platform
import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast, override

import numba.pycc.compiler  # pyright: ignore[reportMissingTypeStubs]
import pydantic
from llvmlite.binding import Linkage, ModuleRef  # pyright: ignore[reportMissingTypeStubs]
from numba.core import (  # pyright: ignore[reportMissingTypeStubs]
    codegen,
    compiler,
    compiler_lock,
    cpu,
    environment,
    funcdesc,
)
from numba.core.runtime import nrtdynmod  # pyright: ignore[reportMissingTypeStubs]

import kimnara as kn

if TYPE_CHECKING:
    from _typeshed import StrPath
    from numba.core.typing.templates import Signature  # pyright: ignore[reportMissingTypeStubs]


def main() -> None:
    if sys.version_info >= (3, 13):
        # https://docs.python.org/3.13/using/cmdline.html#controlling-color
        os.environ["FORCE_COLOR"] = "1"
    root = argparse.ArgumentParser()
    group = root.add_subparsers()
    command = group.add_parser("cmake")
    command.add_argument("target")
    command.add_argument(
        "source",
        type=pydantic.TypeAdapter(
            pydantic.ImportString[kn.Module],
            config={"arbitrary_types_allowed": True},
        ).validate_python,
    )
    command.add_argument("--source-dir")
    command.add_argument("--binary-dir")
    command.add_argument("--target-cpu")
    command.set_defaults(encoding=_cmake)
    root.parse_args(namespace=_Main()).main()


class _Main:
    source: kn.Module
    target: str
    source_dir: str | None
    binary_dir: str | None
    target_cpu: str | None
    encoding: Callable[[], Callable[[list[str]], str | list[str]]]

    def main(self) -> None:
        source_module, extension_name = self.target.rsplit(".", 1)
        _validate(extension_name)
        source_module = "/".join(map(_validate, source_module.split(".")))
        libraries, library_dirs, rpath = _pyomp_libraries(source_module)

        if not (self.target_cpu or "AMD64" != platform.machine() != "x86_64"):
            if os.getenv("CONDA_BUILD"):
                self._inspect_microarch_level(os.environ["BUILD_PREFIX"])
            elif conda_prefix := os.getenv("CONDA_PREFIX"):
                self._inspect_microarch_level(conda_prefix)

        with _RedirectStdout():
            cc = numba.pycc.cc.CC(extension_name)
        export_entries = self.source.export_entries
        mc = numba.pycc.compiler.ModuleCompiler(
            [
                entry.inner for entry in export_entries
                if not entry.flags.no_cpython_wrapper
            ],
            extension_name,
            use_nrt=any(entry.flags.nrt for entry in export_entries),
            cpu_name=self.target_cpu or "",
        )
        # ruff: disable[private-member-access]
        mc.external_init_function = cc._init_function  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
        define_macros = [f"{k}={v}" for k, v in cc._get_mixin_defines()]  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]
        sources = cc._get_mixin_sources()  # pyright: ignore[reportPrivateUsage]
        # ruff: enable[private-member-access]

        extra_object = self._extra_object(extension_name)
        with compiler_lock.global_compiler_lock:
            library = _cull_exports(mc, self.source)
        extra_object.write_bytes(library.emit_native_object())

        encoding = self.encoding()
        obj = {
            "extension_name": extension_name,
            "source_module": source_module,
            "install_rpath": rpath,
            "define_macros": encoding(define_macros),
            "extra_objects": encoding([self._relpath(extra_object)]),
            "libraries": encoding(libraries),
            "library_dirs": encoding(library_dirs),
            "sources": encoding(list(map(self._relpath, sources))),
        }
        json.dump(obj, sys.stdout, ensure_ascii=False, separators=(",", ":"))

    def _extra_object(self, name: str) -> pathlib.Path:
        if sys.platform == "win32":
            name += ".obj"
        else:
            name += ".o"
        if binary_dir := self.binary_dir:
            return pathlib.Path(binary_dir, name)
        return pathlib.Path(name)

    def _inspect_microarch_level(self, conda_prefix: str) -> None:
        conda_meta = pathlib.Path(conda_prefix, "conda-meta")
        for record in conda_meta.glob("x86_64-microarch-level-[1234]-*.json"):
            with record.open(encoding="utf-8") as f:
                obj = json.load(f)
            if obj["name"] == "x86_64-microarch-level":
                version = obj["version"]
                if version == "1":
                    self.target_cpu = "x86-64"
                else:
                    self.target_cpu = "x86-64-v" + version
                return

    def _relpath(self, path: "StrPath") -> str:
        try:
            relpath = os.path.relpath(path, self.source_dir)
        except ValueError:
            pass
        else:
            if not relpath.startswith(".." + os.sep):
                return relpath
        return os.path.abspath(path)  # ruff: ignore[os-path-abspath]


class _RedirectStdout(contextlib.AbstractContextManager[None, None]):
    @override
    def __enter__(self) -> None:
        nul = os.open(os.devnull, os.O_WRONLY)
        try:
            self._backup = os.dup(1)
            try:
                os.dup2(nul, 1)
            except:
                os.close(self._backup)
                raise
        finally:
            os.close(nul)

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
        /,
    ) -> None:
        backup = self._backup
        try:
            os.dup2(backup, 1)
        finally:
            os.close(backup)


def _cmake() -> Callable[[list[str]], str]:
    from scikit_build_core.settings.skbuild_model import CMakeSettingsDefine  # ruff: ignore[import-outside-top-level]
    return CMakeSettingsDefine


# Instead of overriding the private method, we rewrite it as a
# module-level function so that we can call it directly
def _cull_exports(  # ruff: ignore[complex-structure, too-many-branches, too-many-locals]
    mc: numba.pycc.compiler.ModuleCompiler,
    source: kn.Module,
) -> codegen.AOTCodeLibrary:
    mc.exported_function_types = exported_function_types = {}
    mc.function_environments = function_environments = {}
    mc.environment_gvs = environment_gvs = {}
    mc.extra_environments = extra_environments = {}  # pyright: ignore[reportAttributeAccessIssue]

    context = cast("cpu.CPUContext", mc.context)
    library = cast(
        "codegen.AOTCodeLibrary",
        context.codegen().create_library(mc.module_name),  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    )

    if mc.use_nrt:
        nrt_module, _ = nrtdynmod.create_nrt_module(context)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        library.add_ir_module(nrt_module)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]

    export_entries = source.export_entries
    # ruff: disable[private-member-access]
    for entry in export_entries:
        sig = cast("Signature", entry.inner.signature)
        if pipeline_class := entry.pipeline_class:
            cres = cast(
                "compiler.CompileResult",
                compiler.compile_extra(  # pyright: ignore[reportUnknownMemberType]
                    mc.typing_context,
                    context,
                    entry.inner.function,  # pyright: ignore[reportUnknownArgumentType]
                    sig.args,  # pyright: ignore[reportUnknownMemberType]
                    sig.return_type,  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
                    entry.flags,
                    locals={},
                    library=library,
                    pipeline_class=pipeline_class,  # pyright: ignore[reportArgumentType]
                ),
            )
        else:
            cres = cast(
                "compiler.CompileResult",
                compiler.compile_extra(  # pyright: ignore[reportUnknownMemberType]
                    mc.typing_context,
                    context,
                    entry.inner.function,  # pyright: ignore[reportUnknownArgumentType]
                    sig.args,  # pyright: ignore[reportUnknownMemberType]
                    sig.return_type,  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
                    entry.flags,
                    locals={},
                    library=library,
                ),
            )

        for gv in _final_module(library).functions:
            if cast("str", gv.name).startswith("__excinfo_unwrap_args"):
                gv.linkage = "linkonce_odr"

        fndesc = cast("funcdesc.FunctionDescriptor", cres.fndesc)
        get_function = cast(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            "codegen.CPUCodeLibrary",
            cres.library,
        ).get_function
        llvm_func = get_function(fndesc.llvm_func_name)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        llvm_func.linkage = "internal"

        if not entry.flags.no_cpython_wrapper:
            wrapper = get_function(fndesc.llvm_cpython_wrapper_name)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType, reportUnknownVariableType]
            wrapper.name = mc._mangle_method_symbol(entry.inner.symbol)  # pyright: ignore[reportPrivateUsage, reportUnknownArgumentType, reportUnknownMemberType]
            wrapper.linkage = "external"
            fnty = cast(
                "cpu.CPUContext",
                cres.target_context,
            ).call_conv.get_function_type(fndesc.restype, fndesc.argtypes)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
            exported_function_types[entry.inner] = fnty
            function_environments[entry.inner] = cres.environment
            environment_gvs[entry.inner] = fndesc.env_name  # pyright: ignore[reportUnknownMemberType]

            for linkedlib in cast(
                "list[codegen.CPUCodeLibrary]",
                library._linking_libraries,  # pyright: ignore[reportPrivateUsage]
            ):
                for gv in _final_module(linkedlib).global_variables:
                    gvn = cast("str", gv.name)
                    if (
                        gvn.startswith("_ZN08NumbaEnv")
                        and (env := environment.lookup_environment(gvn))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                        and cast("environment.Environment", env).can_cache()
                    ):
                        extra_environments[gvn] = env
        else:
            wrapper = get_function(fndesc.llvm_cfunc_wrapper_name)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            wrapper.name = entry.inner.symbol
            wrapper.storage_class = "dllexport"
            mc.dll_exports.append(entry.inner.symbol)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]

        if cres.library is not library:
            library.add_linking_library(cres.library)  # pyright: ignore[reportUnknownMemberType]

    wrapper_module = library.create_ir_module("wrapper")  # pyright: ignore[reportUnknownMemberType]
    mc._emit_python_wrapper(wrapper_module)  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
    # ruff: enable[private-member-access]
    library.add_ir_module(wrapper_module)  # pyright: ignore[reportUnknownMemberType]

    library.finalize()
    for fn in library.get_defined_functions():  # pyright: ignore[reportUnknownVariableType]
        if fn.name not in mc.dll_exports:  # pyright: ignore[reportUnknownMemberType]
            if Linkage.private != fn.linkage != Linkage.internal:  # pyright: ignore[reportUnknownMemberType]
                fn.visibility = "hidden"
            else:
                fn.visibility = "default"
    return library


def _final_module(library: codegen.CPUCodeLibrary) -> ModuleRef:
    return library._final_module  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType]  # ruff: ignore[private-member-access]


def _pyomp_libraries(source_module: str) -> tuple[list[str], list[str], str]:
    rpath = ""
    match sys.platform:
        case "darwin":
            filename = "libomp.dylib"
            origin = "@loader_path"
        case "linux":
            filename = "libomp.so"
            origin = "$ORIGIN"
        case _:
            return [], [], rpath
    for p in numba.__path__:
        library_dir = pathlib.Path(p, "openmp", "libs", "openmp", "lib")
        if (library_dir / filename).is_file():
            if not os.getenv("CONDA_BUILD"):
                n = source_module.count("/") + 1
                rpath = origin + n * "/.." + "/numba/openmp/libs/openmp/lib"
            return ["omp"], [str(library_dir)], rpath
    return [], [], rpath


def _validate(name: str) -> str:
    if not name.isidentifier() or keyword.iskeyword(name):
        message = f"{name!r} is not a valid Python module name"
        raise ValueError(message)
    return name


if __name__ == "__main__":
    main()
