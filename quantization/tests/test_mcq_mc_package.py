"""The MC-format helpers MCQ's writer, verifier and plain mode share."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import mc_package as package

ACTIVATION_QUANTIZATION = dict(block_size=32, format="mxfp8_e4m3", rounding="nearest", scale_dtype="ue8m0")


def test_codebook_multipliers_are_the_on_disk_marker_values():
    assert package.CODEBOOK_MULTIPLIERS == {"mcg": 0xCBAC1FED, "mul1": 0x83DCD12D}
    assert (package.MCG, package.MUL1) == (0xCBAC1FED, 0x83DCD12D)
    assert package.EXTRA_TENSOR_SPECS["fitq_srow"](256, 384, 4) == ("F32", [384])
    assert package.FITQ_FORMAT == 3
    assert package.mc_manifest.FILES["original"][0] == "model.safetensors.index.json"


def test_tensor_storage_entry_matches_kimi_schema_and_preserves_optional_multiplier():
    geometry = dict(bits=6, in_features=256, out_features=192, stored_out_features=256)
    stored = {"head.trellis": dict(shape=[16, 16, 96], torch_dtype=package.DTYPES["I16"]),
              "head.suh": dict(shape=[256], torch_dtype=package.DTYPES["F16"]),
              "head.svh": dict(shape=[256], torch_dtype=package.DTYPES["F16"]),
              "head.mcg": dict(shape=[], torch_dtype=package.DTYPES["I32"])}
    kimi = dict(quant_format='exl3', bits_per_weight=6, mcg_multiplier=package.MCG,
                in_features=256, out_features=192, stored_out_features=256,
                stored_tensors=stored)
    assert package.tensor_storage_entry(geometry, stored) == kimi
    assert set(kimi) == {'quant_format', 'bits_per_weight', 'mcg_multiplier',
                         'in_features', 'out_features', 'stored_out_features', 'stored_tensors'}
    assert package.tensor_storage_entry(geometry, stored, mul1_multiplier=0.5) == dict(kimi, mul1_multiplier=0.5)
    assert 'mcg_multiplier' not in package.tensor_storage_entry(geometry, stored, mcg_multiplier=None)


@pytest.mark.parametrize('view,filename', [('original', 'quantize_config.json'),
    ('k8-compact', 'quantize_config.k8.json'), ('k6-compact', 'quantize_config.k6.json')])
def test_view_declaration_is_mirrored_in_quantize_config(view, filename):
    inline = dict(quant_method='exl3', format='mcg',
        per_module_metadata=filename + ':tensor_storage',
        activation_quantization=dict(ACTIVATION_QUANTIZATION))
    result = package.quantize_config_for_view(inline, tensor_storage={}, core_view=view)
    assert all(result[key] == value for key, value in inline.items())
    result['activation_quantization']['block_size'] = 64
    assert inline['activation_quantization']['block_size'] == 32


@pytest.mark.parametrize('core_bits', [None, 8, 6])
def test_gptqmodel_mc_schema_preserves_provenance_and_declarations(core_bits):
    pointer = 'quantize_config.json:tensor_storage'
    previous = dict(quant_method='exl3', format='mcg', per_module_metadata=pointer,
                    activation_quantization=dict(ACTIVATION_QUANTIZATION))
    metadata = dict(tensor_storage={}, retained_native_tensors={}, provenance={'producer': 'test'},
                    core_view='original' if core_bits is None else f'k{core_bits}-compact',
                    upstream_activations='k8-compact', **previous)
    quant, config = package.gptqmodel_mc_view(dict(quantization_config=previous), metadata,
        bits=4, core_bits=core_bits, module_include=[])
    for key in ('quant_method', 'method', 'format', 'checkpoint_format'):
        assert quant[key] == 'exl3'
    assert quant['codebook'] == 'mcg' and quant['group_size'] == -1 and quant['desc_act'] is False
    assert all(quant[k] == v for k, v in config['quantization_config'].items())
    assert quant['meta']['source_quantization_config'] == previous
    for key in ('core_view', 'provenance', 'upstream_activations', 'activation_quantization'):
        assert key not in quant and quant['meta'][key] == metadata[key]
    assert ('core_bits' in quant) == (core_bits is not None)
    assert metadata['format'] == 'mcg'


@pytest.mark.parametrize('codebook', ['mul1', 'fitq'])
def test_gptqmodel_mc_view_declares_the_codebook(codebook):
    previous = dict(quant_method='exl3', format='exl3', per_module_metadata='quantize_config.json:tensor_storage')
    quant, config = package.gptqmodel_mc_view(dict(quantization_config=previous), dict(tensor_storage={}),
                                              bits=4, module_include=['^lm_head$'], codebook=codebook)
    declaration = config['quantization_config']
    assert declaration['codebook'] == quant['codebook'] == codebook and quant['lm_head'] is False
    assert declaration.get('codebook_multiplier') == (package.MUL1 if codebook == 'mul1' else None)
    with pytest.raises(ValueError, match='unknown GPTQModel MC codebook'):
        package.gptqmodel_mc_view(dict(quantization_config=previous), dict(tensor_storage={}),
                                  bits=4, module_include=[], codebook='mcq-unknown')
