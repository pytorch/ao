# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Check whether the CuTeDSL and FlyDSL runtimes are installed, without importing them.

Importing cutlass can break CUDA in processes forked afterwards (seen with
nvidia-cutlass-dsl 4.6.0), so `mxfp8/quant.py` and
`nvfp4_training/hadamard_cutedsl_utils.py` take these checks from here rather than
from `mxfp8/cute_utils.py` and `mxfp8/flydsl_utils.py`, which import the runtimes.
"""

import importlib.machinery
import importlib.util


def _is_installed(module_name: str) -> bool:
    # find_spec("a.b") imports package "a" to read its path, so walk the package
    # path with PathFinder instead and never run a package's __init__. as a result:
    # - a broken install (an __init__ that raises) still counts as installed and
    #   fails at the first kernel call instead of at import
    # - only submodules physically under the parent's __path__ are found, not ones
    #   an __init__ injects or a custom sys.meta_path finder provides
    top, _, rest = module_name.partition(".")
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return False
    name = top
    for part in rest.split(".") if rest else ():
        if spec is None or spec.submodule_search_locations is None:
            return False
        name = f"{name}.{part}"
        spec = importlib.machinery.PathFinder.find_spec(
            name, spec.submodule_search_locations
        )
    return spec is not None


def _missing(packages: dict[str, str]) -> list[str]:
    """Pip names of the packages whose import name (dict key) is not installed."""
    missing = []
    for module_name, package_name in packages.items():
        if not _is_installed(module_name) and package_name not in missing:
            missing.append(package_name)
    return missing


_CUTEDSL_RUNTIME_PACKAGES = {
    "cuda.bindings.driver": "cuda-python",
    "cutlass": "nvidia-cutlass-dsl",
    "cutlass.cute": "nvidia-cutlass-dsl",
    "tvm_ffi": "apache-tvm-ffi",
}


def _missing_cutedsl_runtime_packages() -> list[str]:
    """Check which CuTeDSL runtime packages are missing.

    Returns:
        List of missing package names
    """
    return _missing(_CUTEDSL_RUNTIME_PACKAGES)


def _cutedsl_runtime_available() -> bool:
    """Check if all CuTeDSL runtime packages are available.

    Returns:
        True if all required packages are installed
    """
    return len(_missing_cutedsl_runtime_packages()) == 0


_FLYDSL_RUNTIME_PACKAGES = {
    "flydsl": "flydsl",
    "flydsl.compiler": "flydsl",
    "flydsl.expr": "flydsl",
}


def _missing_flydsl_runtime_packages() -> list[str]:
    """Check which FlyDSL runtime packages are missing.

    Returns:
        List of missing package names
    """
    return _missing(_FLYDSL_RUNTIME_PACKAGES)


def _flydsl_runtime_available() -> bool:
    """Check if all FlyDSL runtime packages are available.

    Returns:
        True if all required packages are installed
    """
    return len(_missing_flydsl_runtime_packages()) == 0
