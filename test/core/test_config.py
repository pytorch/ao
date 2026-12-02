# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from unittest import mock

import pytest
import torch

from torchao.core.config import (
    AOBaseConfig,
    config_from_dict,
    config_to_dict,
)
from torchao.prototype.awq import (
    AWQConfig,
)
from torchao.prototype.moe_training.config import (
    Float8TrainingOpConfig,
    MXFP8TrainingOpConfig,
)
from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
from torchao.prototype.parq.quant import StretchedIntxWeightConfig
from torchao.quantization import (
    MappingType,
    PerAxis,
    PerBlock,
    PerGroup,
    PerRow,
    PerTensor,
)
from torchao.quantization.qat import (
    Float8FakeQuantizeConfig,
    IntxFakeQuantizeConfig,
    QATConfig,
    QATStep,
)
from torchao.quantization.quant_api import (
    Float8DynamicActivationFloat8WeightConfig,
    Float8DynamicActivationInt4WeightConfig,
    Float8WeightOnlyConfig,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8DynamicActivationIntxWeightConfig,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
    ModuleFqnToConfig,
    quantize_,
)
from torchao.quantization.quantize_.common.quantization_step import QuantizationStep
from torchao.quantization.quantize_.workflows import IntxPackingFormat
from torchao.utils import is_sm_at_least_89

# Define test configurations as fixtures
configs = [
    Float8DynamicActivationFloat8WeightConfig(),
    Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
    Float8DynamicActivationFloat8WeightConfig(granularity=[PerRow(), PerRow()]),
    Float8DynamicActivationFloat8WeightConfig(
        granularity=[PerBlock([1, 128]), PerBlock([128, 128])]
    ),
    Float8WeightOnlyConfig(
        weight_dtype=torch.float8_e4m3fn,
    ),
    Float8DynamicActivationInt4WeightConfig(),
    Int4WeightOnlyConfig(
        group_size=32,
    ),
    Int4WeightOnlyConfig(
        group_size=128,
        int4_packing_format="tile_packed_to_4d",
        int4_choose_qparams_algorithm="hqq",
        version=2,
    ),
    Int8DynamicActivationInt8WeightConfig(),
    Int8WeightOnlyConfig(
        granularity=PerGroup(128),
    ),
    ModuleFqnToConfig({}),
    ModuleFqnToConfig({"_default": Int4WeightOnlyConfig(), "linear1": None}),
    ModuleFqnToConfig(
        {
            "linear1": Int4WeightOnlyConfig(),
            "linear2": Int8DynamicActivationInt8WeightConfig(),
        }
    ),
    AWQConfig(
        Int4WeightOnlyConfig(group_size=128), step=QuantizationStep.PREPARE_FOR_LOADING
    ),
    AWQConfig(Int4WeightOnlyConfig(group_size=128), step="prepare_for_loading"),
    MXDynamicActivationMXWeightConfig(),
    QATConfig(
        weight_config=IntxFakeQuantizeConfig(
            torch.int32, PerTensor(), quant_min=0, quant_max=65535
        ),
        step=QATStep.PREPARE,
    ),
    QATConfig(
        weight_config=Float8FakeQuantizeConfig(torch.float8_e4m3fn, PerTensor()),
        step=QATStep.PREPARE,
    ),
    MXFP8TrainingOpConfig(),
    Float8TrainingOpConfig(),
]


# Create ids for better test naming
def get_config_ids(configs):
    if not isinstance(configs, list):
        configs = [configs]
    return [config.__class__.__name__ for config in configs]


@pytest.mark.parametrize("config", configs, ids=get_config_ids)
def test_reconstructable_dict_file_round_trip(config):
    """Test saving and loading reconstructable dicts to/from JSON files."""
    # Get a reconstructable dict
    reconstructable = config_to_dict(config)

    # Create a temporary file to save the JSON
    with tempfile.NamedTemporaryFile(
        mode="w+", suffix=".json", delete=False
    ) as temp_file:
        # Write the reconstructable dict as JSON
        json.dump(reconstructable, temp_file)
        temp_file_path = temp_file.name

    try:
        # Read back the JSON file
        with open(temp_file_path, "r") as file:
            loaded_dict = json.load(file)

        # Reconstruct from the loaded dict
        reconstructed = config_from_dict(loaded_dict)

        # Check it's the right class
        assert isinstance(reconstructed, config.__class__)

        # Verify attributes match
        for attr_name in config.__dict__:
            if not attr_name.startswith("_"):  # Skip private attributes
                original_value = getattr(config, attr_name)
                reconstructed_value = getattr(reconstructed, attr_name)

                # Special handling for torch dtypes
                if (
                    hasattr(original_value, "__module__")
                    and original_value.__module__ == "torch"
                ):
                    assert str(original_value) == str(reconstructed_value), (
                        f"Attribute {attr_name} mismatch after file round trip for {config.__class__.__name__}"
                    )
                else:
                    assert original_value == reconstructed_value, (
                        f"Attribute {attr_name} mismatch after file round trip for {config.__class__.__name__}"
                    )

    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="CUDA or XPU not available"
)
@pytest.mark.skipif(
    torch.cuda.is_available() and not is_sm_at_least_89(),
    reason="needs CUDA capability 8.9+",
)
@pytest.mark.parametrize(
    "granularity",
    [
        PerTensor(),
        PerRow(),
        (PerBlock([1, 128]), PerBlock([128, 128])),
    ],
)
def test_granularity_serialization(granularity):
    """
    Ensure that only `import torchao` is needed to load granularities used
    in `Float8DynamicActivationFloat8WeightConfig`.
    """

    device = torch.accelerator.current_accelerator().type
    m = torch.nn.Linear(128, 256, bias=False, dtype=torch.bfloat16, device=device)
    fname = None
    with tempfile.NamedTemporaryFile(delete=False, mode="w") as f:
        config = Float8DynamicActivationFloat8WeightConfig(granularity=granularity)
        quantize_(m, config=config)
        torch.save(m.state_dict(), f.name)
        fname = f.name

    assert fname is not None

    code = f"""
import torch
import torchao
_ = torch.load('{fname}', weights_only=True)
    """

    subprocess_out = subprocess.run(["python"], input=code, text=True)
    os.remove(fname)
    assert subprocess_out.returncode == 0, "failed weights-only load"


# Define a dummy config in a non-allowed module
@dataclass
class DummyNonAllowedConfig(AOBaseConfig):
    # NOTE: must be `version: int` (with type annotations) to
    # overload the version variable from AOBaseConfig
    version: int = 2
    value: int = 42


def test_disallowed_modules():
    """Test that configs from non-allowed modules are rejected during reconstruction."""
    # Create a config from a non-allowed module
    dummy_config = DummyNonAllowedConfig()
    reconstructable = config_to_dict(dummy_config)

    with pytest.raises(
        ValueError,
        match="Failed to find class DummyNonAllowedConfig in any of the allowed modules",
    ):
        config_from_dict(reconstructable)

    # Use mock.patch as a context manager
    with mock.patch("torchao.core.config.ALLOWED_AO_MODULES", {__name__}):
        reconstructed = config_from_dict(reconstructable)
        assert isinstance(reconstructed, DummyNonAllowedConfig)
        assert reconstructed.value == 42
        assert reconstructed.version == 2


def test_version_mismatch():
    """Test that version mismatch prints a warning during reconstruction."""
    # Create a config
    dummy_config = DummyNonAllowedConfig()
    reconstructable = config_to_dict(dummy_config)

    # Modify the version in the dict to create a mismatch
    reconstructable["_version"] = 1

    # Patch to allow the module but should still fail due to version mismatch
    with mock.patch("torchao.core.config.ALLOWED_AO_MODULES", {__name__}):
        with warnings.catch_warnings(record=True) as caught_warnings:
            config_from_dict(reconstructable)
            assert any(
                "Stored version is not the same as current default version of the config"
                in str(w.message)
                for w in caught_warnings
            ), "Didn't get expected warning message for version mismatch"


def test_default_version():
    """Making sure the default version for a new config inheriting from AOBaseConfig is always 1
    because it's the default version that all children has when they haven't explicitly
    defined a version class variable
    """

    @dataclass
    class DummyConfig(AOBaseConfig):
        pass

    config = DummyConfig()
    assert config.version == 1, "Default version must be 1"


def test_mxconfig_include_pybind11_enum_serialization():
    """Test that MXDynamicActivationMXWeightConfig with `swizzled_type`, a
    pybind11-backed enum (torch.nn.functional.SwizzleType) that is not a
    subclass of Python's `enum.Enum`, is serialized to a fully-qualified
    "<module>.<name>" `_type` and correctly reconstructed.
    """
    from torch.nn.functional import SwizzleType

    for swizzle in (SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_32_4_4):
        config = MXDynamicActivationMXWeightConfig(swizzled_type=swizzle)
        reconstructable = config_to_dict(config)

        # The pybind11 enum should be serialized with its fully-qualified
        # module path, not just its (leading-underscore) class name
        assert reconstructable["_data"]["swizzled_type"] == {
            "_type": "torch.nn.functional.SwizzleType",
            "_data": swizzle.name,
        }

        reconstructed = config_from_dict(reconstructable)
        assert isinstance(reconstructed, MXDynamicActivationMXWeightConfig)
        assert reconstructed.swizzled_type is swizzle


# From the quantization_config of pytorch/Qwen3-8B-INT4,
# pytorch/Phi-4-mini-instruct-INT8-INT4 and pytorch/Phi-4-mini-instruct-parq-3w-4e-shared
# on the Hugging Face Hub, and Int8DynamicActivationInt8WeightConfig(version=2) as
# serialized by torchao 0.17.0.
_QDQ_LAYOUT = {"_data": {}, "_type": "QDQLayout", "_version": 1}
_LEGACY_SERIALIZED_CONFIGS = [
    (
        {
            "_data": {
                "group_size": 128,
                "int4_choose_qparams_algorithm": "hqq",
                "int4_packing_format": "tile_packed_to_4d",
                "layout": {
                    "_data": {"inner_k_tiles": 8},
                    "_type": "TensorCoreTiledLayout",
                    "_version": 1,
                },
                "preserve_zero": None,
                "set_inductor_config": True,
                "use_hqq": False,
                "zero_point_domain": {"_data": "NONE", "_type": "ZeroPointDomain"},
            },
            "_type": "Int4WeightOnlyConfig",
            "_version": 2,
        },
        Int4WeightOnlyConfig(
            group_size=128,
            int4_packing_format="tile_packed_to_4d",
            int4_choose_qparams_algorithm="hqq",
        ),
    ),
    (
        {
            "_data": {
                "module_fqn_to_config": {
                    "_default": {
                        "_data": {
                            "act_mapping_type": {
                                "_data": "ASYMMETRIC",
                                "_type": "MappingType",
                            },
                            "intx_packing_format": {
                                "_data": "UNPACKED_TO_INT8",
                                "_type": "IntxPackingFormat",
                            },
                            "layout": _QDQ_LAYOUT,
                            "weight_dtype": {"_data": "int4", "_type": "torch.dtype"},
                            "weight_granularity": {
                                "_data": {"group_size": 32},
                                "_type": "PerGroup",
                                "_version": 1,
                            },
                            "weight_mapping_type": {
                                "_data": "SYMMETRIC",
                                "_type": "MappingType",
                            },
                            "weight_scale_dtype": None,
                        },
                        "_type": "Int8DynamicActivationIntxWeightConfig",
                        "_version": 2,
                    },
                    "model.embed_tokens": {
                        "_data": {
                            "granularity": {
                                "_data": {"axis": 0},
                                "_type": "PerAxis",
                                "_version": 1,
                            },
                            "intx_packing_format": {
                                "_data": "UNPACKED_TO_INT8",
                                "_type": "IntxPackingFormat",
                            },
                            "layout": _QDQ_LAYOUT,
                            "mapping_type": {
                                "_data": "SYMMETRIC",
                                "_type": "MappingType",
                            },
                            "scale_dtype": None,
                            "weight_dtype": {"_data": "int8", "_type": "torch.dtype"},
                        },
                        "_type": "IntxWeightOnlyConfig",
                        "_version": 2,
                    },
                }
            },
            "_type": "ModuleFqnToConfig",
            "_version": 1,
        },
        ModuleFqnToConfig(
            {
                "_default": Int8DynamicActivationIntxWeightConfig(
                    weight_dtype=torch.int4,
                    weight_granularity=PerGroup(32),
                    weight_mapping_type=MappingType.SYMMETRIC,
                    act_mapping_type=MappingType.ASYMMETRIC,
                    intx_packing_format=IntxPackingFormat.UNPACKED_TO_INT8,
                ),
                "model.embed_tokens": IntxWeightOnlyConfig(
                    weight_dtype=torch.int8,
                    granularity=PerAxis(0),
                    mapping_type=MappingType.SYMMETRIC,
                    intx_packing_format=IntxPackingFormat.UNPACKED_TO_INT8,
                ),
            }
        ),
    ),
    (
        {
            "_type": "Int8DynamicActivationInt8WeightConfig",
            "_version": 2,
            "_data": {
                "layout": {"_type": "PlainLayout", "_version": 1, "_data": {}},
                "act_mapping_type": {"_type": "MappingType", "_data": "SYMMETRIC"},
                "weight_only_decode": False,
                "granularity": {"_type": "PerRow", "_version": 1, "_data": {"dim": -1}},
                "set_inductor_config": True,
            },
        },
        Int8DynamicActivationInt8WeightConfig(
            act_mapping_type=MappingType.SYMMETRIC, granularity=PerRow(), version=2
        ),
    ),
    (
        {
            "_data": {
                "activation_quantization": "int8_asym_per_token",
                "b": 3,
                "granularity": {
                    "_data": {"axis": 0},
                    "_type": "PerAxis",
                    "_version": 1,
                },
                "layout": _QDQ_LAYOUT,
                "quant_max": 3.5,
                "quant_min": -3.5,
                "scale_dtype": None,
            },
            "_type": "StretchedIntxWeightConfig",
            "_version": 2,
        },
        StretchedIntxWeightConfig(b=3, quant_min=-3.5, quant_max=3.5),
    ),
]


@pytest.mark.parametrize(
    "serialized, expected",
    _LEGACY_SERIALIZED_CONFIGS,
    ids=["int4", "int8_intx", "int8_int8", "stretched_intx"],
)
def test_config_from_dict_ignores_removed_fields(serialized, expected):
    """Configs saved before the layout system was deleted still load."""
    with pytest.warns(UserWarning, match="Ignoring.*layout"):
        assert config_from_dict(serialized) == expected


@pytest.mark.parametrize(
    "serialized",
    [
        {"_type": "Int4WeightOnlyConfig", "_version": 2, "_data": {"bogus": 1}},
        {
            "_type": "IntxWeightOnlyConfig",
            "_version": 1,
            "_data": {"layout": _QDQ_LAYOUT},
        },
    ],
    ids=["unknown_field", "version_1"],
)
def test_config_from_dict_drops_only_removed_v2_fields(serialized):
    with pytest.raises(ValueError):
        config_from_dict(serialized)


if __name__ == "__main__":
    pytest.main([__file__])
