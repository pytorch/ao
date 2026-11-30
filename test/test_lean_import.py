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
        # cutlass and flydsl stubs that raise on import go first on sys.path, so
        # importing either fails here even where neither runtime is installed
        with tempfile.TemporaryDirectory() as stubs:
            for pkg in ("cutlass", "flydsl"):
                os.makedirs(os.path.join(stubs, pkg))
                with open(os.path.join(stubs, pkg, "__init__.py"), "w") as f:
                    f.write(f"raise AssertionError('{pkg} was imported')\n")
            for module in _MODULES:
                with self.subTest(module=module):
                    code = (
                        "import sys\n"
                        f"sys.path.insert(0, {stubs!r})\n"
                        "import torch\n"
                        "def _fail(*args, **kwargs):\n"
                        f"    raise AssertionError('import {module} queried the gpu')\n"
                        "for name in ('is_available', 'device_count', 'get_device_capability',\n"
                        "             'get_device_properties', '_lazy_init'):\n"
                        "    setattr(torch.cuda, name, _fail)\n"
                        f"import {module}\n"
                        "for pkg in ('cutlass', 'flydsl'):\n"
                        f"    assert pkg not in sys.modules, f'import {module} imported {{pkg}}'\n"
                    )
                    result = subprocess.run(
                        [sys.executable, "-c", code],
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
