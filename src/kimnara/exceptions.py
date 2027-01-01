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

"""Exception definitions."""

__all__ = [
    "BackendUnavailableError",
    "CacheWarning",
    "Error",
    "PerformanceWarning",
    "RedefinitionError",
    "ValidationError",
]

import os
import sys
import warnings


class Error(Exception):
    """Base class for known run-time exceptions in Kimnara."""


class BackendConflictError(Error):
    """Using `kn.threading` along with PyOMP."""


class BackendUnavailableError(Error):
    """Threading backends cannot be loaded."""


# ruff: disable[exception-class-without-error-suffix]
class CacheWarning(UserWarning, Error):
    """Numba caching may not work as expected."""


class PerformanceWarning(UserWarning, Error):
    """Performance-related issues that users should be aware of."""
# ruff: enable[exception-class-without-error-suffix]


class RedefinitionError(Error):
    """An external function is redefined with a different signature."""


class TypeInferenceError(Error):
    """Fail to infer runtime type from annotations."""


class ValidationError(FloatingPointError, Error):
    """Error raised by `kn.ops.invalid`.

    This class inherits from `FloatingPointError` to match the behavior
    of `np.errstate(invalid="raise")`.
    """


if (
    sys.platform.startswith("linux")
    and os.getenv("WSL_DISTRO_NAME")
    # https://docs.pytest.org/en/stable/example/simple.html#detect-if-running-from-within-a-pytest-run
    and not os.getenv("PYTEST_VERSION")
):
    # https://github.com/microsoft/WSL/issues/12813
    message = (
        "WSL may incur significant performance penalty in your computation. "
        "Consider switching to native Linux or Windows."
    )
    warnings.warn(message, PerformanceWarning, stacklevel=4)
