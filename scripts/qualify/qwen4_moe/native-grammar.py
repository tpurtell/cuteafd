#!/usr/bin/env python3
"""Replay official token decisions through CuteAFD's CPU XGrammar C ABI."""
import argparse
import ctypes as ct
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--library", required=True, type=Path)
parser.add_argument("--grammars", required=True, type=Path)
args = parser.parse_args()
lib = ct.CDLL(str(args.library.resolve()))
handle, integer = ct.c_void_p, ct.c_int
out_handle, out_integer = ct.POINTER(handle), ct.POINTER(integer)
functions = {
    "compiler_create_json": [ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_int32), ct.c_size_t, out_handle],
    "compile": [handle, integer, ct.c_char_p, integer, out_handle],
    "matcher_create": [handle, out_handle],
    "matcher_accept_token": [handle, ct.c_uint32, out_integer],
    "matcher_fill_bitmask": [handle, ct.POINTER(ct.c_uint32), ct.c_size_t, out_integer],
    "matcher_destroy": [handle], "grammar_destroy": [handle], "compiler_destroy": [handle],
}

def invoke(name, *values):
    function = getattr(lib, "cuteafd_xgrammar_" + name)
    error = ct.create_string_buffer(4096)
    suffix = [] if name.endswith("destroy") else [error, len(error)]
    function.argtypes = functions[name] + ([] if not suffix else [handle, ct.c_size_t])
    function.restype = integer
    if function(*values, *suffix):
        raise ValueError(f"{name}: {error.value.decode()}")

compiler = handle()
stops = (ct.c_int32 * 2)(248046, 248044)
invoke("compiler_create_json", (args.grammars / "grammar-tokenizer.json").read_bytes(),
       248320, stops, len(stops), ct.byref(compiler))
specs = {}
cases = json.loads((args.grammars / "grammar-decisions.json").read_bytes())
try:
    mask = (ct.c_uint32 * ((248320 + 31) // 32))()
    decisions = 0
    for case in cases:
        policy = case["policy"]
        if policy not in specs:
            grammar = handle()
            invoke("compile", compiler, 3, (args.grammars / f"grammar-{policy}.json").read_bytes(), 1, ct.byref(grammar))
            specs[policy] = grammar
        matcher = handle()
        invoke("matcher_create", specs[policy], ct.byref(matcher))
        try:
            accepted = integer()
            for token in case["ids"]:
                applied = integer()
                invoke("matcher_fill_bitmask", matcher, mask, len(mask), ct.byref(applied))
                allowed = not applied.value or bool(mask[token // 32] & (1 << (token % 32)))
                invoke("matcher_accept_token", matcher, token, ct.byref(accepted))
                decisions += 1
                if allowed != bool(accepted.value):
                    raise ValueError(f"{policy}/{case['label']}: mask disagrees with accept for ID {token}")
                if not accepted.value:
                    break
            if bool(accepted.value) != case["accepted"]:
                raise ValueError(f"{policy}/{case['label']}: accepted={accepted.value}")
        finally:
            invoke("matcher_destroy", matcher)
finally:
    for grammar in specs.values():
        invoke("grammar_destroy", grammar)
    invoke("compiler_destroy", compiler)
print(f"{len(cases)} native cases passed across {len(specs)} API grammar policies; {decisions} token masks matched accept_token")
