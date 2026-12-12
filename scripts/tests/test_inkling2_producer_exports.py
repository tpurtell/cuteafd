"""The stage2 producer inventory cannot silently widen an unrelated family."""
import ast
from pathlib import Path
import types
import sys

ROOT = Path(__file__).resolve().parents[2]


def test_predeclared_inkling_producer_stems(monkeypatch):
    class Dtype:
        def __init__(self, name): self.name = name
        def __str__(self): return 'torch.'+self.name
    torch = types.ModuleType('torch')
    torch.dtype = Dtype
    torch.bfloat16, torch.float32 = Dtype('bfloat16'), Dtype('float32')
    monkeypatch.setitem(sys.modules, 'torch', torch)
    modules = {
        'inkling2_convolution': ['compile_inkling2_convolution_aot'],
        'inkling2_clip': ['compile_inkling2_clip_aot'],
        'inkling2_residual': ['compile_inkling2_residual_aot'],
        'inkling2_router': ['compile_inkling2_router_aot', 'compile_inkling2_gate_aot'],
        'inkling2_glue': ['compile_inkling2_norm_aot', 'compile_inkling2_kv_pack_aot'],
    }
    def compiler_stub(**kwargs): return kwargs
    for name, functions in modules.items():
        module = types.ModuleType('b12x.integration.cuteafd.'+name)
        for function in functions: setattr(module, function, compiler_stub)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    tree = ast.parse((ROOT/'python/tools/aot/export_b12x_dsv4_aot.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='inkling2_producer_programs')
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<producer>', 'exec'), scope)
    programs = scope['inkling2_producer_programs'](4096)
    stems = [p[0] for p in programs]
    expected = []
    for suffix in ['bf16', 'f32']:
        expected += [f'conv_static_h4608_{suffix}_v2', f'conv_static_h1024_{suffix}_v2', f'conv_dynamic_h1024_{suffix}_v2']
        expected += [f'clip_{kind}_{name}_{suffix}' for kind, names in [('local', ['q', 'k', 'r']), ('global', ['q', 'r'])] for name in names]
        expected += [f'gate_h6144_{suffix}', f'situ_h2304_{suffix}', f'norm_h4608_{suffix}',
                     f'norm_v_h8_d128_{suffix}']
        expected += [f'kv_pack_{fmt}_{suffix}_v2' for fmt in ['bf16', 'fp8']]
    expected += ['residual_q1_keep', 'residual_q1_add', 'residual_q3_keep', 'residual_q3_add', 'router_e384_k8']
    assert stems == expected
    assert len(stems) == len(set(stems)) == 33
    split = {stem: compiler() for stem, _, _, compiler in scope['inkling2_producer_programs'](4096, 2)}
    assert len(split) == 22 and not set(split).intersection(stems)
    assert split['clip_local_q_f32_tp2']['heads'] == 24
    assert split['clip_local_k_f32_tp2']['heads'] == 4
    assert split['kv_pack_fp8_f32_v2_tp2']['heads'] == 4
    assert split['conv_dynamic_h512_f32_v2']['heads'] == 4

    for stem, _, params, compiler in programs:
        import json
        json.dumps(params)
        runtime = compiler()
        assert runtime['max_rows'] == 4096
        if stem.startswith('clip_global'):
            assert runtime['log_floor'] == 128000 and runtime['log_alpha'] == .1
        if stem == 'router_e384_k8':
            assert runtime['route_scale'] == 8.


def test_padded_load_exports_have_declared_static_geometries(monkeypatch):
    torch = types.ModuleType('torch')
    torch.bfloat16 = object()
    torch.float32 = object()
    monkeypatch.setitem(sys.modules, 'torch', torch)
    glue = types.ModuleType('b12x.integration.cuteafd.inkling2_glue')
    glue.compile_padded_transpose_aot = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, glue.__name__, glue)
    tree = ast.parse((ROOT/'python/tools/aot/export_b12x_dsv4_aot.py').read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'inkling2_load_programs')
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<load>', 'exec'), scope)
    programs = scope['inkling2_load_programs']()
    assert [program[0] for program in programs] == [
        'padded_transpose_bf16_r16_c1024_p64', 'padded_transpose_bf16_r4608_c256_p4608',
        'padded_transpose_f32_r32_c201088_p32',
        'padded_transpose_f32_r32_c100608_p32', 'padded_transpose_f32_r32_c100480_p32']
    stem, op, params, compile_program = programs[0]
    assert stem == 'padded_transpose_bf16_r16_c1024_p64' and op == 'padded_transpose'
    assert params == {'dtype': 'bfloat16', 'rows': 16, 'cols': 1024, 'padded_cols': 64}
    assert compile_program() == {'dtype': torch.bfloat16, 'rows': 16, 'cols': 1024, 'padded_cols': 64}


def test_inkling_projection_and_wire_quantization_inventory():
    tree = ast.parse((ROOT/'python/tools/aot/export_b12x_dsv4_aot.py').read_text())
    shape = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='inkling2_projection_shapes')
    scope = {}
    exec(compile(ast.Module(body=[shape], type_ignores=[]), '<projection>', 'exec'), scope)
    assert scope['inkling2_projection_shapes']() == {
        (4608, 6144), (4608, 768), (4608, 1024), (4608, 48), (4608, 32), (4608, 384),
        (6144, 4608), (64, 1024)}
    assert scope['inkling2_projection_shapes'](2) == {
        (4608, 3072), (4608, 384), (4608, 512), (4608, 24), (4608, 16),
        (3072, 4608), (64, 1024)}
    quant = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='inkling2_input_quant_program')
    calls = [n for n in ast.walk(quant) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id=='compile_mxfp8_rows_quant_aot']
    assert len(calls)==1
    params = {key.arg: ast.literal_eval(key.value) for key in calls[0].keywords if key.arg != 'live_rows'}
    assert params == dict(size_k=4608, expected_m=80, amax_floor=0., wire_rows=True)
    # The exact program is the default; only the #650 twin forwards live_rows=True.
    live = [key for key in calls[0].keywords if key.arg == 'live_rows']
    assert len(live) == 1 and ast.unparse(live[0].value) == 'live_rows'
    assert quant.args.kwonlyargs[0].arg == 'live_rows' and ast.literal_eval(quant.args.kw_defaults[0]) is False
    source = ast.unparse(tree)
    assert "('inkling2', 'expert_input_quant', 'expert_input_quant'" in source
