# Integer KV record layout, version 1

This is the binary format of the `i8` and `i4` KV-cache records for v8
(#2942). It is K1's frozen format: sparkinfer-glmrt commit `b61817af`,
`b12x/attention/_shared/kv_int_quant.py` (`KV_INT_LAYOUT_VERSION = 1`). The
Rust definitions are in
[`kv_cache/int_format.rs`](../../rust/crates/cuteafd-core/src/kv_cache/int_format.rs).

Exporting a program does not enable its format. Launches can select:

- **MLA:** GLM 5.3 and Mistral Large 4 (all four RoPE records, on the
  checkpoints that allow them; Mistral Large 4's NoPE layers store `i8` for
  `i8:i8` and `i4` for `i4:i8`), Kimi K3 / K3.1, Hy4 and Hy4-flash (all four
  RoPE records, on the setups they allow) and GLM Flash (`i8` and `i4` NoPE
  records).
- **GQA:** Step-5, Muse, Qwen4, dense Qwen, Inkling, Inkling Mini and MiniMax
  (`i8`, `i8:i4`, `i4`), and MiMo (`i8:i4`, `i4`).
- **SWA `i8`:** Step-5, Muse, Inkling and Inkling Mini, and Hy4-flash with
  integer MLA (its ring is an MLA record).
- **Drafter `i8`:** MiMo, Muse, Kimi MLA DFlash2 and Mistral Large 4's
  `mtp_dspark` (an MLA ring with a BF16 RoPE key).

GLM-family EXLR8 checkpoints (GLM 5.3, Mistral Large 4 and GLM Flash), and
GLM 5.3 checkpoints with plain FP8 attention weights, refuse these records for
the main model. MiMo's full-attention and SWA `i8` is a
different record (symmetric `s8`, FP32 scale per 32 dims). See
[KV cache keys](../options.md#family-support-option-values).

## Groups and codes

Each quantized component (the MLA latent, or one head's K or V) is split into
groups of 64 consecutive values. Each group stores unsigned codes `q` in
`0..=qmax`, plus an FP16 scale `s` and an unsigned zero point `zp` in the
same code domain. `qmax` is 255 for `i8` and 15 for `i4`. All multi-byte
values are little-endian.

- `i8` codes are one `u8` per value. `i8` zero points are one `u8` per group.
- `i4` codes are two per byte. Byte `k` holds `q[2k] | q[2k+1] << 4`, so the
  low nibble is the even element. `i4` zero points are packed the same way,
  two groups per byte. A GQA head uses its own `ceil(G/2)` bytes, and with an
  odd group count `G` the last high nibble is 0.

Writing one group, with each value first sanitized (NaN and -0.0 become +0.0,
then clamped to ±2^126):

1. `lo = min(0, min x)` and `hi = max(0, max x)`. Because the range always
   includes 0, 0.0 is exactly representable.
2. If `hi == lo` (an all-zero group), then `s = +0.0`, `zp = 0`, and every
   `q = 0`.
3. Otherwise `s = fp16_round_up(clamp(div.rn(hi - lo, qmax), 2^-24, 65504))`
   (`cvt.rp.f16.f32`, no flush to zero). Rounding up means the group's ends
   never clip, even with subnormal FP16 scales. The FP32 value of `s` is
   used from here on.
4. `zp = rni(clamp(div.rn(0 - lo, s), 0, qmax))`.
5. `q = clamp(rni(clamp(div.rn(x, s), -qmax, qmax)) + zp, 0, qmax)`.

The tie rule is `rni(x / s) + zp`, not `rni(x / s + zp)`. Half-integer ties
therefore round to even independently of `zp`'s parity, which keeps the
rounding symmetric around 0, and `x == 0` always gives `q == zp`.

Reading: `x = (q - zp) * s`, computed in FP32 (`q - zp` is exact) and rounded
to BF16 with round-to-nearest-even. `q == zp` reads back as exactly 0.0.

### MLA RoPE `i8`

The 64-dim RoPE key keeps the raw range, with an FP32 scale and an FP32
offset:

- `offset = min x`.
- `scale = div.rn(max x - offset, 255)`, or 0 for a constant group.
- `q = rni(clamp(div.rn(x - offset, scale), 0, 255))`, or 0 when `scale == 0`.

Reading: `x = fma.rn(q, scale, offset)`, rounded to BF16. A constant group
comes back exactly.

## Alignment and padding

Records put the payload first and the metadata last:

- Every head's codes start 16 B aligned. A head of `D` values (a multiple of
  64) is at least 32 B of codes, so packing the heads back to back keeps every
  head aligned.
- FP16 scales are 2 B aligned.
- The MLA RoPE FP32 pair is 8 B aligned. A gap before it occurs only for
  non-512 latent widths.
- Zero points follow with no alignment requirement.
- The record is zero-padded to a multiple of 16 B. Gap and padding bytes are
  written as zero, so every writer (prefill, decode, verify) produces
  byte-identical records.

Field order:

- MLA (main caches and MLA drafter rings): latent codes, RoPE payload (BF16
  or `u8`), latent scales, RoPE FP32 pair (`i8` RoPE only), latent zero
  points.
- GQA row (one row per token): K codes, V codes, K scales, V scales, K zero
  points, V zero points. Codes are `[H, D]`, scales `[H, D/64]`, and zero
  points `[H, bytes per head]`, heads in order. K and V may differ in width
  (MiMo: K 192, V 128) and in code (`i8:i4`).
- GQA plane (Step-5 planes, GQA drafter rings): one K or V plane with its
  codes, scales and zero points.

## Choices and names

| Cache | Choices (#2942) | Rust |
|---|---|---|
| MLA | content `i8`/`i4` x RoPE `bf16`/`i8`/NoPE | `MlaIntKvLayout` |
| GQA K:V | `i8`, `i8:i4`, `i4` | `GqaRowIntKvLayout`, `GqaPlaneIntKvLayout` |
| Main-model SWA | `i8` only, as the main cache's record kind (Hy4-flash: `i8` latent, RoPE as the main cache) | `SwaIntKvLayout` |
| Drafter, windowed | `i8` (`i4` refused) | `DraftIntKvLayout` |
| Drafter, full context | `i8`, `i4` | `DraftIntKvLayout` |

A drafter's code applies to its ring's record kind: a GQA drafter stores K and
V planes of that code (`DraftIntKvLayout::plane`), and an MLA drafter (Kimi K3
MLA DFlash2, Mistral Large 4 `mtp_dspark`) stores MLA records with that latent
code and its own RoPE storage (`DraftIntKvLayout::mla`), the same records as
the main MLA cache.

MLA labels follow K2's `canonical_mla_kv_cache`: `i8:bf16`, `i8:i8`,
`i4:bf16`, `i4:i8`, and for NoPE `i8` and `i4`. Program tags follow K2's
symbol-safe `mla_kv_cache_tag`: a BF16 or absent RoPE drops out and `:`
becomes `_` (`i8`, `i8_i8`, `i4`, `i4_i8`). Hy4 names programs
`hy4_mla_rank_norm_pack_{tag}`. The `program_suffix` is `_` plus the tag,
extending the `""`/`"_fp8"` convention of the Kimi and MLA-drafter exporters.
These tags come from K2 R2 (kv-mla-k2-fork `5429e3c2`), which merged the
`i8`/`i8:bf16` names. Kimi and Hy4 exports use these tags; GLM-family
exports put `_kv{tag}` before any row-capacity suffix.

GQA tags use the same rule (`i8`, `i8_i4`, `i4`), and the GQA suffix is
`_kv_{tag}`, extending the rows' `_kv_fp8`.

K1's `fp8_mimo_g64` is MiMo's existing per-64 FP32-scale E4M3 record
(`MimoKvLayout::Fp8`). It is not defined here.

## Worked example

This is K1's adversarial group 13 (`linspace(-0.25, 19.75, 64)` in BF16, with
`x[17] = 0`), run through K1's oracle:

| | `i8` | `i4` |
|---|---|---|
| `lo`, `hi` | -0.25, 19.75 | -0.25, 19.75 |
| `div.rn(20, qmax)` | 0.078431375 | 1.3333334 |
| `s` (FP16 rounded up) | `0x2D06` = 0.0784912109375 | `0x3D56` = 1.333984375 |
| `zp = rni(0.25 / s)` | rni(3.185) = 3 | rni(0.187) = 0 |
| `x[0] = -0.25` | rni(-3.185) + 3 = 0, reads -0.2353515625 | rni(-0.187) + 0 = 0, reads 0.0 |
| `x[1] = 0.068359375` | rni(0.871) + 3 = 4, reads 0.07861328125 | 0, reads 0.0 |
| `x[17] = 0.0` | 3 = `zp`, reads 0.0 | 0 = `zp`, reads 0.0 |
| `x[63] = 19.75` | rni(251.6) + 3 = 255, reads 19.75 | rni(14.8) + 0 = 15, reads 20.0 |

In an `i8:bf16` MLA record holding this as latent group 0, byte 0 is `0x00`,
byte 63 is `0xFF`, bytes 640..641 are `06 2D`, and byte 656 is `0x03`.

The tie rule in action: for the `i8` group {-1, 254, 2.5, -0.5, 0.5, 0, ...},
`s = 1` and `zp = 1`. 2.5 becomes rni(2.5) + 1 = 3 (`rni(3.5)` would give
4), and both -0.5 and 0.5 become 1 (= `zp`).

## Byte maps

The tables below are generated by `layout_table()` in
[`int_format_tests.rs`](../../rust/crates/cuteafd-core/src/kv_cache/int_format_tests.rs).
They sign this spec: the test regenerates the text between the markers,
requires it to match byte for byte, and pins its SHA-256 here and in the code.
Edit the layouts, never these tables.

Layout table SHA-256: `068744544d0b837ccee82a9db2618b96b5f04ceddec0510d91167d0a04bc8ca1`

<!-- kv-int-layout-table:begin -->
### MLA records (512 latent dims, 8 groups)

#### MLA `i8:bf16` + 64 BF16 RoPE: 672 B, program tag `i8`

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 512 | latent codes | [512] u8 |
| 512 | 128 | RoPE key | [64] BF16 |
| 640 | 16 | latent scales | [8] FP16 |
| 656 | 8 | latent zero points | [8] u8 |
| 664 | 8 | padding | zero |

#### MLA `i8:i8` + 64 i8 RoPE: 608 B, program tag `i8_i8`

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 512 | latent codes | [512] u8 |
| 512 | 64 | RoPE key | [64] u8 |
| 576 | 16 | latent scales | [8] FP16 |
| 592 | 8 | RoPE scale, offset | FP32, FP32 |
| 600 | 8 | latent zero points | [8] u8 |

#### MLA `i4:bf16` + 64 BF16 RoPE: 416 B, program tag `i4`

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 256 | latent codes | [512] u4, two per byte, low nibble = even element |
| 256 | 128 | RoPE key | [64] BF16 |
| 384 | 16 | latent scales | [8] FP16 |
| 400 | 4 | latent zero points | [8] u4, two per byte, low nibble = even group, odd tail high nibble 0 |
| 404 | 12 | padding | zero |

#### MLA `i4:i8` + 64 i8 RoPE: 352 B, program tag `i4_i8`

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 256 | latent codes | [512] u4, two per byte, low nibble = even element |
| 256 | 64 | RoPE key | [64] u8 |
| 320 | 16 | latent scales | [8] FP16 |
| 336 | 8 | RoPE scale, offset | FP32, FP32 |
| 344 | 4 | latent zero points | [8] u4, two per byte, low nibble = even group, odd tail high nibble 0 |
| 348 | 4 | padding | zero |

#### MLA `i8`, NoPE: 544 B, program tag `i8`

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 512 | latent codes | [512] u8 |
| 512 | 16 | latent scales | [8] FP16 |
| 528 | 8 | latent zero points | [8] u8 |
| 536 | 8 | padding | zero |

#### MLA `i4`, NoPE: 288 B, program tag `i4`

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 256 | latent codes | [512] u4, two per byte, low nibble = even element |
| 256 | 16 | latent scales | [8] FP16 |
| 272 | 4 | latent zero points | [8] u4, two per byte, low nibble = even group, odd tail high nibble 0 |
| 276 | 12 | padding | zero |

### GQA row records (8 KV heads; each cell is `offset +bytes`)

#### GQA row `i8`: program tag `i8`

| Field | Encoding | D 64 | D 128 | D 192 | D 256 | K 192 / V 128 |
|---|---|---|---|---|---|---|
| K codes | [H, Dk] u8 | 0 +512 | 0 +1024 | 0 +1536 | 0 +2048 | 0 +1536 |
| V codes | [H, Dv] u8 | 512 +512 | 1024 +1024 | 1536 +1536 | 2048 +2048 | 1536 +1024 |
| K scales | [H, Dk/64] FP16 | 1024 +16 | 2048 +32 | 3072 +48 | 4096 +64 | 2560 +48 |
| V scales | [H, Dv/64] FP16 | 1040 +16 | 2080 +32 | 3120 +48 | 4160 +64 | 2608 +32 |
| K zero points | [H, Dk/64] u8 | 1056 +8 | 2112 +16 | 3168 +24 | 4224 +32 | 2640 +24 |
| V zero points | [H, Dv/64] u8 | 1064 +8 | 2128 +16 | 3192 +24 | 4256 +32 | 2664 +16 |
| padding | zero | 1072 +0 | 2144 +0 | 3216 +0 | 4288 +0 | 2680 +8 |
| record | | 1072 | 2144 | 3216 | 4288 | 2688 |

#### GQA row `i8:i4`: program tag `i8_i4`

| Field | Encoding | D 64 | D 128 | D 192 | D 256 | K 192 / V 128 |
|---|---|---|---|---|---|---|
| K codes | [H, Dk] u8 | 0 +512 | 0 +1024 | 0 +1536 | 0 +2048 | 0 +1536 |
| V codes | [H, Dv] u4, two per byte, low nibble = even element | 512 +256 | 1024 +512 | 1536 +768 | 2048 +1024 | 1536 +512 |
| K scales | [H, Dk/64] FP16 | 768 +16 | 1536 +32 | 2304 +48 | 3072 +64 | 2048 +48 |
| V scales | [H, Dv/64] FP16 | 784 +16 | 1568 +32 | 2352 +48 | 3136 +64 | 2096 +32 |
| K zero points | [H, Dk/64] u8 | 800 +8 | 1600 +16 | 2400 +24 | 3200 +32 | 2128 +24 |
| V zero points | [H, Dv/64] u4, two per byte, low nibble = even group, odd tail high nibble 0 | 808 +8 | 1616 +8 | 2424 +16 | 3232 +16 | 2152 +8 |
| padding | zero | 816 +0 | 1624 +8 | 2440 +8 | 3248 +0 | 2160 +0 |
| record | | 816 | 1632 | 2448 | 3248 | 2160 |

#### GQA row `i4`: program tag `i4`

| Field | Encoding | D 64 | D 128 | D 192 | D 256 | K 192 / V 128 |
|---|---|---|---|---|---|---|
| K codes | [H, Dk] u4, two per byte, low nibble = even element | 0 +256 | 0 +512 | 0 +768 | 0 +1024 | 0 +768 |
| V codes | [H, Dv] u4, two per byte, low nibble = even element | 256 +256 | 512 +512 | 768 +768 | 1024 +1024 | 768 +512 |
| K scales | [H, Dk/64] FP16 | 512 +16 | 1024 +32 | 1536 +48 | 2048 +64 | 1280 +48 |
| V scales | [H, Dv/64] FP16 | 528 +16 | 1056 +32 | 1584 +48 | 2112 +64 | 1328 +32 |
| K zero points | [H, Dk/64] u4, two per byte, low nibble = even group, odd tail high nibble 0 | 544 +8 | 1088 +8 | 1632 +16 | 2176 +16 | 1360 +16 |
| V zero points | [H, Dv/64] u4, two per byte, low nibble = even group, odd tail high nibble 0 | 552 +8 | 1096 +8 | 1648 +16 | 2192 +16 | 1376 +8 |
| padding | zero | 560 +0 | 1104 +0 | 1664 +0 | 2208 +0 | 1384 +8 |
| record | | 560 | 1104 | 1664 | 2208 | 1392 |

### GQA plane records (one K or V plane, 8 KV heads; each cell is `offset +bytes`)

#### GQA plane `i8`

| Field | Encoding | D 64 | D 128 | D 192 | D 256 |
|---|---|---|---|---|---|
| codes | [H, D] u8 | 0 +512 | 0 +1024 | 0 +1536 | 0 +2048 |
| scales | [H, D/64] FP16 | 512 +16 | 1024 +32 | 1536 +48 | 2048 +64 |
| zero points | [H, D/64] u8 | 528 +8 | 1056 +16 | 1584 +24 | 2112 +32 |
| padding | zero | 536 +8 | 1072 +0 | 1608 +8 | 2144 +0 |
| record | | 544 | 1072 | 1616 | 2144 |

#### GQA plane `i4`

| Field | Encoding | D 64 | D 128 | D 192 | D 256 |
|---|---|---|---|---|---|
| codes | [H, D] u4, two per byte, low nibble = even element | 0 +256 | 0 +512 | 0 +768 | 0 +1024 |
| scales | [H, D/64] FP16 | 256 +16 | 512 +32 | 768 +48 | 1024 +64 |
| zero points | [H, D/64] u4, two per byte, low nibble = even group, odd tail high nibble 0 | 272 +8 | 544 +8 | 816 +16 | 1088 +16 |
| padding | zero | 280 +8 | 552 +8 | 832 +0 | 1104 +0 |
| record | | 288 | 560 | 832 | 1104 |
<!-- kv-int-layout-table:end -->
