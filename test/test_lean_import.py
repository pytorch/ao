# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import sys
import tempfile
import unittest

import torch

# modules whose import must not touch the gpu
_MODULES = (
    "torchao",
    "torchao.prototype.mx_formats",
    "torchao.prototype.moe_training",
    # imported by transformers whenever torchao is installed
    "torchao.prototype.safetensors.safetensors_support",
)

# enough of the cutedsl and flydsl runtimes that the checks in
# torchao/prototype/moe_training/kernels/dsl_runtime.py report them installed
_RUNTIME_STUBS = (
    "cutlass/__init__.py",
    "cutlass/cute/__init__.py",
    "flydsl/__init__.py",
    "flydsl/compiler/__init__.py",
    "flydsl/expr/__init__.py",
    "tvm_ffi/__init__.py",
    "cuda/__init__.py",
    "cuda/bindings/__init__.py",
    "cuda/bindings/driver.py",
)


@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
class TestLeanImport(unittest.TestCase):
    def test_torchao_import_does_not_initialize_cuda(self):
        # patch torch.cuda.current_device to ensure it isn't called during
        # torchao import
        def _patched_current_device():
            raise AssertionError("do not call me")

        old_current_device = torch.cuda.current_device
        torch.cuda.current_device = _patched_current_device

        # the import below should not hit the assertion
        import torchao  # noqa: F401

        torch.cuda.current_device = old_current_device

    @unittest.skipIf(
        torch.version.hip is not None,
        "rocm: import torchao still queries the gpu (float8/config.py)",
    )
    def test_torchao_import_is_fork_safe(self):
        # without PYTORCH_NVML_BASED_CUDA_CHECK=1, torch.cuda.is_available()
        # poisons fork: torch marks forked children as bad, and their first
        # cuda call raises. importing cutlass (nvidia-cutlass-dsl 4.6.0) does too.
        env = dict(os.environ)
        env.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
        for module in _MODULES:
            with self.subTest(module=module):
                code = (
                    f"import os, torch, {module}\n"
                    "pid = os.fork()\n"
                    "if pid == 0:\n"
                    "    try:\n"
                    "        torch.zeros(1, device='cuda')\n"
                    "    except BaseException:\n"
                    "        import traceback\n"
                    "        traceback.print_exc()\n"
                    "        os._exit(1)\n"
                    "    os._exit(0)\n"
                    "_, status = os.waitpid(pid, 0)\n"
                    "assert os.waitstatus_to_exitcode(status) == 0\n"
                )
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipIf(
    torch.version.hip is not None,
    "rocm: import torchao still queries the gpu (float8/config.py)",
)
class TestLeanImportNoDeviceQuery(unittest.TestCase):
    def test_torchao_import_does_not_query_cuda(self):
        # runs without a gpu too: any device query during import raises.
        # runtime stubs go first on sys.path, so the runtime-gated imports run even
        # where no runtime is installed. each stub writes its name to a marker file
        # before it raises, which also catches an import inside a try/except.
        # `import torch` itself tries `from cuda.bindings import ...`
        # (torch/cuda/_utils.py), so torch is imported before the stubs go on
        # sys.path and only what the torchao import adds is checked
        with tempfile.TemporaryDirectory() as tmp:
            stubs = os.path.join(tmp, "stubs")
            marker = os.path.join(tmp, "imported.txt")
            for rel in _RUNTIME_STUBS:
                name = rel.removesuffix(".py").removesuffix("/__init__")
                name = name.replace("/", ".")
                path = os.path.join(stubs, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    f.write(
                        "import os\n"
                        "with open(os.environ['TORCHAO_STUB_MARKER'], 'a') as f:\n"
                        f"    f.write('{name}\\n')\n"
                        f"raise AssertionError('{name} was imported')\n"
                    )
            env = dict(os.environ, TORCHAO_STUB_MARKER=marker)
            prelude = f"import sys\nimport torch\nsys.path.insert(0, {stubs!r})\n"

            # the runtimes must look installed, or the gated imports never run.
            # dsl_runtime is loaded from its file so no torchao package __init__ runs
            code = prelude + (
                "import importlib.util, os\n"
                "root = os.path.dirname(importlib.util.find_spec('torchao').origin)\n"
                "path = os.path.join(root, 'prototype/moe_training/kernels/dsl_runtime.py')\n"
                "spec = importlib.util.spec_from_file_location('d', path)\n"
                "d = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(d)\n"
                "missing = (d._missing_cutedsl_runtime_packages()\n"
                "           + d._missing_flydsl_runtime_packages())\n"
                "assert not missing, f'stubs leave {missing} missing'\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            for module in _MODULES:
                with self.subTest(module=module):
                    open(marker, "w").close()
                    code = prelude + (
                        "def _fail(*args, **kwargs):\n"
                        f"    raise AssertionError('import {module} queried the gpu')\n"
                        "for name in ('is_available', 'device_count', 'get_device_capability',\n"
                        "             'get_device_properties', '_lazy_init'):\n"
                        "    setattr(torch.cuda, name, _fail)\n"
                        "before = set(sys.modules)\n"
                        f"import {module}\n"
                        "added = sorted(\n"
                        "    m for m in set(sys.modules) - before\n"
                        "    if m.split('.')[0] in ('cutlass', 'flydsl', 'tvm_ffi')\n"
                        "    or m.split('.')[:2] == ['cuda', 'bindings']\n"
                        ")\n"
                        f"assert not added, f'import {module} imported {{added}}'\n"
                    )
                    result = subprocess.run(
                        [sys.executable, "-c", code],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    with open(marker) as f:
                        imported = f.read().split()
                    msg = f"import {module} ran these stubs\n{result.stderr}"
                    self.assertEqual(imported, [], msg)
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
