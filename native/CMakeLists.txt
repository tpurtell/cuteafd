cmake_minimum_required(VERSION 3.24)
project(cuteafd_native LANGUAGES C CXX)

# Internal script identity, not CMAKE_BUILD_TYPE (WIP also optimizes kernels).
if(NOT DEFINED CUTEAFD_BUILD_KIND)
  set(CUTEAFD_BUILD_KIND "development")
endif()
set(CUTEAFD_BUILD_KIND "${CUTEAFD_BUILD_KIND}" CACHE INTERNAL "Artifact build identity")
if(NOT CUTEAFD_BUILD_KIND MATCHES "^(development|release)$")
  message(FATAL_ERROR "Invalid internal artifact build identity")
endif()

# Read target and drafter row budgets from the same source used by Rust.
set(CUTEAFD_V41_CAPACITY_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../rust/crates/cuteafd-core/src/dspark_verify.rs")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CUTEAFD_V41_CAPACITY_SOURCE}")
file(READ "${CUTEAFD_V41_CAPACITY_SOURCE}" v41_capacity_source)
foreach(name VERIFY_ROWS DRAFT_LEGACY_ROWS DRAFT_WIDE_ROWS SPARK_DECODE_ROWS)
  string(REGEX MATCH "pub const V41_${name}: usize = ([0-9]+);" matched "${v41_capacity_source}")
  if(NOT matched)
    message(FATAL_ERROR "Missing V41_${name} in Rust capacity contract")
  endif()
  set(CUTEAFD_V41_${name} "${CMAKE_MATCH_1}")
endforeach()
set(CUTEAFD_V41_TARGET_ROWS 1 16 ${CUTEAFD_V41_VERIFY_ROWS} 256 1024 4096)
list(JOIN CUTEAFD_V41_TARGET_ROWS "," CUTEAFD_V41_TARGET_ROWS_ARG)
set(CUTEAFD_V41_SPARK_WIDE_ROWS ${CUTEAFD_V41_TARGET_ROWS} ${CUTEAFD_V41_SPARK_DECODE_ROWS})
list(SORT CUTEAFD_V41_SPARK_WIDE_ROWS COMPARE NATURAL)
list(REMOVE_DUPLICATES CUTEAFD_V41_SPARK_WIDE_ROWS)
list(JOIN CUTEAFD_V41_SPARK_WIDE_ROWS "," CUTEAFD_V41_SPARK_WIDE_ROWS_ARG)
set(CUTEAFD_V41_DRAFT_ROWS 1 16 40 ${CUTEAFD_V41_DRAFT_LEGACY_ROWS} ${CUTEAFD_V41_DRAFT_WIDE_ROWS} 1024 4096)
list(JOIN CUTEAFD_V41_DRAFT_ROWS "," CUTEAFD_V41_DRAFT_ROWS_ARG)
set(CUTEAFD_V41_PROJECTION_ROWS 1 16 ${CUTEAFD_V41_VERIFY_ROWS} ${CUTEAFD_V41_DRAFT_LEGACY_ROWS} 256 1024 4096)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../rust/crates/cuteafd-core/src/concurrency.rs")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../rust/crates/cuteafd-core/src/concurrency.rs" v41_concurrency_source)
string(REGEX MATCH "pub const MAX_CONCURRENCY: u64 = ([0-9]+);" matched "${v41_concurrency_source}")
if(NOT matched)
  message(FATAL_ERROR "Missing compiled concurrency ceiling")
endif()
set(CUTEAFD_V41_MAX_REQUESTS "${CMAKE_MATCH_1}")
math(EXPR CUTEAFD_V41_MAX_DRAFT_MEMBERS "(${CUTEAFD_V41_MAX_REQUESTS} + 1) / 2")
string(REGEX MATCH "pub const MAX_DSPARK_PROPOSALS: usize = ([0-9]+);" matched "${v41_capacity_source}")
if(NOT matched)
  message(FATAL_ERROR "Missing maximum dSpark proposal width")
endif()
math(EXPR CUTEAFD_V41_VOCAB_ROWS "${CUTEAFD_V41_MAX_DRAFT_MEMBERS} * (${CMAKE_MATCH_1} + 1)")
math(EXPR CUTEAFD_V41_WRITE_DESCRIPTOR_BYTES "${CUTEAFD_V41_MAX_REQUESTS} * 24")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/v41_capacity.h"
  "#pragma once\n#define CUTEAFD_V41_VERIFY_ROWS ${CUTEAFD_V41_VERIFY_ROWS}\n#define CUTEAFD_V41_MAX_REQUESTS ${CUTEAFD_V41_MAX_REQUESTS}\n#define CUTEAFD_V41_MAX_DRAFT_MEMBERS ${CUTEAFD_V41_MAX_DRAFT_MEMBERS}\n#define CUTEAFD_V41_VOCAB_ROWS ${CUTEAFD_V41_VOCAB_ROWS}\n#define CUTEAFD_V41_WRITE_DESCRIPTOR_BYTES ${CUTEAFD_V41_WRITE_DESCRIPTOR_BYTES}\n")


# Single-config serving builds should optimize the native host path too.
# Respect an explicitly selected Debug/RelWithDebInfo or multi-config generator.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Native build configuration" FORCE)
endif()

option(CUTEAFD_ENABLE_CUDA "Build CUDA kernels and CUDA-backed ABI functions" OFF)
option(CUTEAFD_ENABLE_VISION_ATTENTION_AOT "Build shared Qwen/GLM BF16 vision attention" OFF)
option(CUTEAFD_ENABLE_FITQ2_VISION_AOT "Export native #1405/#1619 FITQ 2.0 fq6 vision AOT programs for Ling-3.3, GLM-5.4, and Hy4-flash (requires CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON)" OFF)
if(CUTEAFD_ENABLE_FITQ2_VISION_AOT AND NOT CUTEAFD_ENABLE_VISION_ATTENTION_AOT)
  message(FATAL_ERROR
    "CUTEAFD_ENABLE_FITQ2_VISION_AOT requires CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON")
endif()
option(CUTEAFD_ENABLE_FITQ2_NON128_AOT "Export native #1405 FITQ 2.0 plain8 rot_out=64 (Ling-3.3, GLM-5.4) and V4.1 fq6 vision AOT programs" OFF)
option(CUTEAFD_ENABLE_AUDIO_AOT "Build bundled MiMo FP32 and Muse BF16 PCM audio towers" OFF)
option(CUTEAFD_ENABLE_V41_LOCAL_EXPERT_AOT "Build full RTX backbone expert kernels alongside dSpark" OFF)
option(CUTEAFD_EXPORT_LINEINFO "Keep source line info in AOT exports (profiling; checkout-path dependent)" OFF)
option(CUTEAFD_ENABLE_V41_TP2_EXPERT_AOT "Build dual RTX TP2 encoder expert kernels" OFF)
option(CUTEAFD_V41_TP2_COMPACT_EXPERIMENT "Use experimental native compact TP2 experts at capacities 1/16" OFF)
option(CUTEAFD_V41_SPARK_COMPACT_EXPERIMENT "Use experimental compact Spark experts through two live rows" OFF)
# Opt-in Spark TP2/TP3 expert shards. Empty (the default)
# compiles/links no new object or symbol, so every release default behaves
# exactly as the historical Spark TP4 shard. Set to a semicolon list of
# `tp2`/`tp3` on the SM121 expert build to pre-compile those AOT capacity
# variants ahead of runtime. (The exporter always adds an additive
# `spark_tp_degree` manifest field, so byte identity of exported JSON is not
# claimed either way.)
set(CUTEAFD_SPARK_TP_ROLES "" CACHE STRING
  "Extra Spark expert TP roles to build (tp2;tp3;tp6;tp8); empty builds only TP4")
# Deprecated spelling, accepted for one release.
if(DEFINED CUTEAFD_V41_SPARK_TP_ROLES AND NOT CUTEAFD_V41_SPARK_TP_ROLES STREQUAL "")
  message(DEPRECATION "CUTEAFD_V41_SPARK_TP_ROLES is deprecated; use CUTEAFD_SPARK_TP_ROLES")
  if(CUTEAFD_SPARK_TP_ROLES STREQUAL "")
    set(CUTEAFD_SPARK_TP_ROLES "${CUTEAFD_V41_SPARK_TP_ROLES}")
  endif()
endif()
set(CUTEAFD_EXPERT_FAMILIES "" CACHE STRING
  "Extra SM121 routed-expert kernel families as FAMILY:ROLE (e.g. dsv4f:spark)")
set(CUTEAFD_GENERIC_SPARK_COUNTS "" CACHE STRING
  "Opt-in generic EXL3/FP8/NVFP4 Spark TP counts (1..6, semicolon list); empty preserves packaged defaults")
option(CUTEAFD_V41_VOCAB_ROW_EXPERIMENT "Use experimental single-row FP32 vocabulary projection" OFF)
option(CUTEAFD_HY4F_LIVE_CORE "Add live-row Hy4-Flash m80 route, core and sum programs" OFF)
set(CUTEAFD_FITQ_A8_DECODE "qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33;v41_fitq" CACHE STRING
  "Families whose FITQ INT8 decode programs SM120 and SM121 builds export (semicolon list, default: every supported FITQ 2.0 family): qwen4moe's and glmf's dense core and routed experts, hy4f's dense core and slot-package routed experts, the dense core of glimmer, glm54, ling33, v41_fitq and nemochonk, and the dense core + routed experts of nemochonk_nano and nemochonk_flash; empty exports none")
set(fitq_a8_decode_families qwen4moe glmf nemochonk nemochonk_nano nemochonk_flash glimmer hy4f glm54 ling33 v41_fitq)
foreach(family IN LISTS CUTEAFD_FITQ_A8_DECODE)
  if(NOT family IN_LIST fitq_a8_decode_families)
    message(FATAL_ERROR "CUTEAFD_FITQ_A8_DECODE names ${family}, which has no FITQ INT8 decode programs; it takes ${fitq_a8_decode_families}")
  endif()
endforeach()
set(CUTEAFD_FITQ_RAGGED "" CACHE STRING
  "Opt-in FITQ 2.0 routed-expert geometries that also package ragged (-ragged) sibling exports (#1537, semicolon list; default empty)")
set(fitq_ragged_geometries glm glmf qwen4moe hy4f v41 nemochonk_nano nemochonk_flash ling33_unclamped ling33_clamp10)
foreach(geom IN LISTS CUTEAFD_FITQ_RAGGED)
  if(NOT geom IN_LIST fitq_ragged_geometries)
    message(FATAL_ERROR "CUTEAFD_FITQ_RAGGED names ${geom}, which is not a FITQ 2.0 routed slot geometry; it takes ${fitq_ragged_geometries}")
  endif()
endforeach()
set(CUTEAFD_FITQ_DENSE_CODES "" CACHE STRING
  "Extra FITQ codes (semicolon list of fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2, fq2p5, fq3, fq3p5, fq4, fq4p5, fq5, fq5p5) whose dense core programs SM120 builds of Hy4-flash, GLM Flash, GLM-5.4, Ling-3.3, Qwen4 MoE, NemoChonk and Muse-Glimmer export besides fq6 and plain8; empty adds none. V4.1 FITQ includes fq2p5, fq3, fq4, fq5 and fq5p5")
set(fitq_dense_codes fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5)
foreach(code IN LISTS CUTEAFD_FITQ_DENSE_CODES)
  if(NOT code IN_LIST fitq_dense_codes)
    message(FATAL_ERROR "CUTEAFD_FITQ_DENSE_CODES names ${code}; it takes ${fitq_dense_codes} (fq6 and plain8 are always built)")
  endif()
endforeach()
if(CUTEAFD_FITQ_DENSE_CODES AND NOT (CUTEAFD_EXPERT_FAMILIES MATCHES "(^|;)v41:exl3-kfq[^;]*-fitq(;|$)"
    OR CUTEAFD_ENABLE_HY4F_AOT OR CUTEAFD_ENABLE_GLMF_AOT OR CUTEAFD_ENABLE_GLM54_AOT OR CUTEAFD_ENABLE_LING33_AOT
    OR CUTEAFD_ENABLE_QWEN4_MOE_AOT OR CUTEAFD_ENABLE_NEMOCHONK_AOT OR CUTEAFD_ENABLE_MUSE_GLIMMER_AOT))
  message(FATAL_ERROR "CUTEAFD_FITQ_DENSE_CODES needs CUTEAFD_ENABLE_HY4F_AOT, CUTEAFD_ENABLE_GLMF_AOT, CUTEAFD_ENABLE_GLM54_AOT, CUTEAFD_ENABLE_LING33_AOT, CUTEAFD_ENABLE_QWEN4_MOE_AOT, CUTEAFD_ENABLE_NEMOCHONK_AOT, CUTEAFD_ENABLE_MUSE_GLIMMER_AOT or V4.1 FITQ experts")
endif()
option(CUTEAFD_ENABLE_EXL3_PACKAGES "Build loadable mixed EXL3 expert packages" OFF)
option(CUTEAFD_ENABLE_V41_NVFP4_AOT "Build W4A4 ModelOpt NVFP4 expert AOT kernels" OFF)
option(CUTEAFD_ENABLE_V41_EXPERT_AOT "Build native V4.1 expert AOT kernels" OFF)
option(CUTEAFD_ENABLE_V41_NARROW_AOT "Use candidate V4.1 narrow projection scheduling" OFF)
option(CUTEAFD_ENABLE_V41_HC_LAGGED_AOT "Build candidate native lagged mHC begin" OFF)
option(CUTEAFD_ENABLE_V41_FP8_AOT "Build native V4.1 coordinator FP8 AOT kernels" OFF)
option(CUTEAFD_V41_PREFILL_TOP512 "Build experimental V4.1 fused prefill selection" OFF)
if(CUTEAFD_V41_PREFILL_TOP512 AND
    (NOT CUTEAFD_ENABLE_CUDA OR NOT CUTEAFD_ENABLE_V41_FP8_AOT OR CUTEAFD_BUILD_KIND STREQUAL "release"))
  message(FATAL_ERROR "Fused V4.1 prefill selection requires a development coordinator with V4.1 FP8 AOT")
endif()
option(CUTEAFD_V41_INDEX_MXFP4 "Export native MXFP4 overlay scores for V4.1" OFF)
if(CUTEAFD_V41_INDEX_MXFP4 AND NOT CUTEAFD_ENABLE_V41_FP8_AOT)
  message(FATAL_ERROR "Native MXFP4 index scoring requires V4.1 FP8 AOT")
endif()
option(CUTEAFD_ENABLE_DSV4_AOT "Build the DeepSeek V4 coordinator programs" OFF)
option(CUTEAFD_ENABLE_GLM_AOT "Build the GLM 5.x coordinator programs (same table as DeepSeek V4)" OFF)
set(CUTEAFD_GLM_GEOMETRIES "glm;glm2" CACHE STRING
  "GLM program geometries with CUTEAFD_ENABLE_GLM_AOT: glm (GLM 5.x), glm2 (its two-GPU head split)")
option(CUTEAFD_ENABLE_MIMO_AOT "Build the MiMo V2 coordinator programs (same table as DeepSeek V4)" OFF)
set(CUTEAFD_MIMO_GEOMETRIES "mimo" CACHE STRING
  "MiMo program geometries with CUTEAFD_ENABLE_MIMO_AOT: mimo (V2 Flash), mimof (V2.6 Flash MOPD), mimop (V2.6 Pro); suffix 2 selects each two-GPU head split")
option(CUTEAFD_ENABLE_GLM54_AOT "Build the GLM 5.4 coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_GLMF_AOT "Build the GLM 5.3 Flash coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_QWEN4_AOT "Build the Qwen 3.8 Flash Next coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_QWEN_DENSE_AOT "Build dense Qwen 3.5/3.8 BF16 coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_STEP5_AOT "Build Step-5 coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_HY4F_AOT "Build Hy4-flash coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_HY4_AOT "Build Hy4 coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_LFM3_AOT "Build native SM120 LFM3 target coordinator programs" OFF)
option(CUTEAFD_ENABLE_LING33_AOT "Build the Ling-3.3 KDA, CSA and dSpark coordinator union" OFF)
# Private explicit role scope for Ergo qualification; no stock release role
# selects it until the family has complete hardware/owner receipts.
option(CUTEAFD_ENABLE_ERGO_AOT "Build native Ergo coordinator or Spark partial programs" OFF)
option(CUTEAFD_ENABLE_ERNIE55F_AOT "Build ERNIE 5.5 Flash target-only coordinator programs" OFF)
option(CUTEAFD_ENABLE_QWEN4_MOE_AOT "Build Qwen4-35B-A3B MoE coordinator and Spark programs (additive v9 opt-in)" OFF)
option(CUTEAFD_ENABLE_QWEN4_MOE_HEAD_SPLIT_AOT "Build Qwen4 MoE two-GPU head-split BF16 AOT programs (qwen4moe2; opt-in)" OFF)
option(CUTEAFD_ENABLE_NEMOCHONK_AOT "Build NemoChonk MC dense trellis K6/K8 and block-128 FP8 core programs (opt-in)" OFF)
option(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT "Build Muse-Glimmer FITQ 2.0 dense trellis K6 programs (opt-in)" OFF)
option(CUTEAFD_ENABLE_KIMIK3_AOT "Build Kimi K3 coordinator programs (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_MUSE_AOT "Build Muse Spark coordinator programs, K6 core and the partial-reply epilogue (same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_ML4_AOT "Build Mistral Large 4 coordinator programs (ml4 + its K6 core; same table as DeepSeek V4)" OFF)
option(CUTEAFD_ENABLE_MINIMAX_AOT "Build vendor MiniMax native MXFP8 A8 projections" OFF)
option(CUTEAFD_ENABLE_INKLING2_AOT "Build Inkling 2 Small biased-sink GQA attention programs" OFF)
option(CUTEAFD_ENABLE_INKLING2_MINI_AOT "Build Inkling 2 Mini looped transformer programs" OFF)
set(CUTEAFD_DSV4_GEOMETRY "flash,pro,flash2,pro2" CACHE STRING
  "DeepSeek V4 program geometries, comma-separated: flash, pro; flash2 / pro2 their two-GPU head splits")
set(CUTEAFD_DSV4_DECODE_ROWS "64")  # decode program capacity (below 96 keeps mHC on its decode route); recipe, not cached
set(CUTEAFD_DSV4_PREFILL_ROWS "4096")  # prefill program capacity; recipe, not cached
set(CUTEAFD_GLMF_WIDE_DECODE_ROWS "128" CACHE STRING
  "GLM 5.3 Flash wide decode and verify program capacity (serve --decode-rows 128); 0 exports none")
set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;minimax;dsv4;glm;glm54;ml4;step5;mimo;qwen4;qwen4moe;kimik3;ernie55f;lfm3;hy4;hy4f;muse;ergo;inkling2;glimmer;ling33" CACHE STRING
  "Semicolon-separated coordinator namespaces that export zero-waste *_live decode programs for bucketed decode graphs (#300; default: the qualified families; empty disables)")
set(CUTEAFD_CONTEXT_SPLIT_AOT "OFF" CACHE STRING
  "Token-split attention primitives (scored top-k, candidate merge, partial, combine, gather) for the flash/pro/glm/glmf program geometries: OFF, ON (after every other program) or ONLY")
set(CUTEAFD_DSV4_MAX_CONTEXT "1048576" CACHE STRING "Coordinator cache extent compiled into programs (clamped per checkpoint geometry)")
if((CUTEAFD_ENABLE_V41_HC_LAGGED_AOT OR CUTEAFD_ENABLE_V41_NARROW_AOT) AND NOT CUTEAFD_ENABLE_V41_FP8_AOT)
  message(FATAL_ERROR "Candidate mHC/narrow AOT requires V4.1 FP8 AOT")
endif()
option(CUTEAFD_ENABLE_V41_ATTENTION_AOT "Build candidate direct V4.1 attention AOT kernels" OFF)
option(CUTEAFD_ENABLE_V41_PREFILL_TMA "Use bulk TMA staging in the V4.1 register-Q pilot" OFF)
option(CUTEAFD_TEST_V41_GROUPED_GOLDEN "Qualify the V4.1 grouped WO-A prefill epilogue" OFF)
option(CUTEAFD_ENABLE_V41_PREFILL_REG_Q "Pilot register-resident V4.1 FP4 sparse prefill" OFF)
option(CUTEAFD_ENABLE_RDMA "Build RDMA helper components when libibverbs is available" OFF)
option(CUTEAFD_ENABLE_NCCL "Build multi-node NCCL helper components" OFF)
option(CUTEAFD_ENABLE_XGRAMMAR "Build constrained-decoding grammar support" ON)
set(CUTEAFD_CUDA_ARCHITECTURES "120" CACHE STRING "CUDA architectures for native kernels")
set(CUTEAFD_SPARKINFER_SOURCE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/sparkinfer"
  CACHE PATH "Pinned SparkInfer source tree used by every SparkInfer-backed AOT export")
set(CUTEAFD_SPARKINFER_LOCK_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/sparkinfer.lock.json"
  CACHE FILEPATH "Provenance lock for CUTEAFD_SPARKINFER_SOURCE_DIR")
set(CUTEAFD_XGRAMMAR_SOURCE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/xgrammar"
  CACHE PATH "Pinned XGrammar source tree")
set(CUTEAFD_XGRAMMAR_LOCK_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/xgrammar.lock.json"
  CACHE FILEPATH "Provenance lock for CUTEAFD_XGRAMMAR_SOURCE_DIR")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Host CPU targets for the native library's own C/C++ (not the exported AOT
# objects, whose host stubs the exporters pin). The first entry is the base
# libcuteafd_native.so; each further entry also links <isa>/libcuteafd_native.so
# from the same CUDA objects and AOT exports, recompiling only the host C/C++
# (the daemon's host_isa resolver loads the matching one). Empty keeps the
# compiler default. Values: x86-64-v2, x86-64-v4 (coordinator) and grace (GB10:
# Armv9 SVE2/BF16/I8MM/crypto with Neoverse V2 tuning; gcc 13 has no
# cortex-x925, and grace leaves out the RNG and MTE that GB10 lacks).
set(CUTEAFD_HOST_ISA "" CACHE STRING
  "Host CPU targets for native C/C++: base first, then extra variants (x86-64-v2;x86-64-v4 or grace)")
set(CUTEAFD_HOST_ISA_FLAGS_x86-64-v2 -march=x86-64-v2 -mtune=znver4)
set(CUTEAFD_HOST_ISA_FLAGS_x86-64-v4 -march=x86-64-v4 -mtune=znver4)
set(CUTEAFD_HOST_ISA_FLAGS_grace -mcpu=grace)
foreach(isa IN LISTS CUTEAFD_HOST_ISA)
  if(NOT DEFINED CUTEAFD_HOST_ISA_FLAGS_${isa})
    message(FATAL_ERROR "CUTEAFD_HOST_ISA: unknown host target ${isa} (x86-64-v2, x86-64-v4, grace)")
  endif()
endforeach()
set(CUTEAFD_HOST_ISA_BASE "")
set(CUTEAFD_HOST_ISA_VARIANTS "")
if(CUTEAFD_HOST_ISA)
  list(GET CUTEAFD_HOST_ISA 0 CUTEAFD_HOST_ISA_BASE)
  set(CUTEAFD_HOST_ISA_VARIANTS ${CUTEAFD_HOST_ISA})
  list(REMOVE_AT CUTEAFD_HOST_ISA_VARIANTS 0)
endif()
# Host C/C++ flags for one target (an empty ISA adds nothing). FP contraction
# stays off so FMA availability never changes host floating-point results
# between the variants.
function(cuteafd_host_isa_options target isa)
  if(isa STREQUAL "")
    return()
  endif()
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:C,CXX>:${CUTEAFD_HOST_ISA_FLAGS_${isa}};-ffp-contract=off>")
  get_target_property(type ${target} TYPE)
  if(CMAKE_CUDA_COMPILER AND NOT type STREQUAL "STATIC_LIBRARY")
    # nvcc's host compilation of .cu files (only the base library has them).
    string(REPLACE ";" "," cuda_host "${CUTEAFD_HOST_ISA_FLAGS_${isa}};-ffp-contract=off")
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${cuda_host}>")
  endif()
endfunction()

set(CUTEAFD_NATIVE_SOURCES shared/src/cuteafd_native.cc shared/src/remote_arena.cc shared/src/elastic_vmm.cc)
# Headers live beside their code: shared/ and one families/<id>/ tree per
# family. Kernels include common.h/expert_hidden.cuh and the expert family
# sources include v41_experts.cc by name, so shared/cuda and shared/src are
# on the path too.
set(CUTEAFD_NATIVE_INCLUDE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}/shared/include
  ${CMAKE_CURRENT_SOURCE_DIR}/families/deepseek_v41/include
  ${CMAKE_CURRENT_SOURCE_DIR}/shared/cuda
  ${CMAKE_CURRENT_SOURCE_DIR}/shared/src
)

if(CUTEAFD_ENABLE_XGRAMMAR)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  if(NOT EXISTS "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/include/xgrammar/compiler.h" OR
     NOT EXISTS "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/3rdparty/dlpack/include/dlpack/dlpack.h" OR
     NOT EXISTS "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/3rdparty/picojson/picojson.h")
    message(FATAL_ERROR
      "Pinned XGrammar source is incomplete under ${CUTEAFD_XGRAMMAR_SOURCE_DIR}; "
      "initialize third_party/xgrammar and its nested submodules")
  endif()
  set(CUTEAFD_XGRAMMAR_VERIFY_SCRIPT
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/verify-xgrammar-source.py")
  if(NOT EXISTS "${CUTEAFD_XGRAMMAR_VERIFY_SCRIPT}")
    message(FATAL_ERROR
      "XGrammar source verifier was not found: ${CUTEAFD_XGRAMMAR_VERIFY_SCRIPT}")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CUTEAFD_XGRAMMAR_VERIFY_SCRIPT}"
      --source "${CUTEAFD_XGRAMMAR_SOURCE_DIR}"
      --lock "${CUTEAFD_XGRAMMAR_LOCK_FILE}"
    RESULT_VARIABLE CUTEAFD_XGRAMMAR_VERIFY_RESULT
    OUTPUT_VARIABLE CUTEAFD_XGRAMMAR_VERIFY_OUTPUT
    ERROR_VARIABLE CUTEAFD_XGRAMMAR_VERIFY_ERROR
  )
  if(NOT CUTEAFD_XGRAMMAR_VERIFY_RESULT EQUAL 0)
    message(FATAL_ERROR
      "XGrammar source verification failed:\n${CUTEAFD_XGRAMMAR_VERIFY_ERROR}")
  endif()
  string(STRIP "${CUTEAFD_XGRAMMAR_VERIFY_OUTPUT}" CUTEAFD_XGRAMMAR_VERIFY_OUTPUT)
  message(STATUS "${CUTEAFD_XGRAMMAR_VERIFY_OUTPUT}")
  file(GLOB_RECURSE CUTEAFD_XGRAMMAR_SOURCES
    CONFIGURE_DEPENDS
    "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/cpp/*.cc"
  )
  list(FILTER CUTEAFD_XGRAMMAR_SOURCES EXCLUDE REGEX "/cpp/tvm_ffi/.*\\.cc$")
  # Extend the pinned schema factory in a generated translation unit. The
  # anonymous upstream parser is reused without changing the vendored tree.
  file(READ "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/cpp/json_schema_converter.cc" CUTEAFD_SCHEMA_SOURCE)
  set(CUTEAFD_SCHEMA_FACTORY "switch (json_format) {\n    case JSONFormat::kJSON:")
  string(FIND "${CUTEAFD_SCHEMA_SOURCE}" "${CUTEAFD_SCHEMA_FACTORY}" CUTEAFD_SCHEMA_FACTORY_AT)
  if(CUTEAFD_SCHEMA_FACTORY_AT EQUAL -1)
    message(FATAL_ERROR "Pinned XGrammar schema factory no longer matches the V4.1 extension")
  endif()
  # Upstream writes untyped JSON values with ", " whatever separator was asked for.
  set(CUTEAFD_SCHEMA_ITEM "IndentManager(std::nullopt, \", \", false, std::nullopt)")
  string(FIND "${CUTEAFD_SCHEMA_SOURCE}" "${CUTEAFD_SCHEMA_ITEM}" CUTEAFD_SCHEMA_ITEM_AT)
  if(CUTEAFD_SCHEMA_ITEM_AT EQUAL -1)
    message(FATAL_ERROR "Pinned XGrammar rules for untyped JSON values have changed")
  endif()
  string(REPLACE "${CUTEAFD_SCHEMA_ITEM}" "IndentManager(std::nullopt, indent_manager_.separator_, false, std::nullopt)"
    CUTEAFD_SCHEMA_SOURCE "${CUTEAFD_SCHEMA_SOURCE}")
  string(REPLACE "#include \"json_schema_converter.h\""
    "#include \"json_schema_converter.h\"\n#include \"xgrammar_v41_tools.h\"\n#include \"xgrammar_muse_tools.h\"\n#include \"xgrammar_minimax_tools.h\"\n#include \"xgrammar_template_tools.h\""
    CUTEAFD_SCHEMA_SOURCE "${CUTEAFD_SCHEMA_SOURCE}")
  string(REPLACE "${CUTEAFD_SCHEMA_FACTORY}"
    "switch (json_format) {\n    case static_cast<JSONFormat>(5): {\n      V41ToolCallingConverter converter(ref_resolver, \" \");\n      return converter.Convert(spec);\n    }\n    case static_cast<JSONFormat>(6): {\n      MuseToolCallingConverter converter(ref_resolver);\n      return converter.Convert(spec);\n    }\n    case static_cast<JSONFormat>(7): {\n      MiniMaxToolCallingConverter converter(ref_resolver);\n      return converter.Convert(spec);\n    }\n    case static_cast<JSONFormat>(8): {\n      V41ToolCallingConverter converter(ref_resolver, \"\");\n      return converter.Convert(spec);\n    }\n    case static_cast<JSONFormat>(9): case static_cast<JSONFormat>(10): case static_cast<JSONFormat>(11):\n    case static_cast<JSONFormat>(12): case static_cast<JSONFormat>(13): case static_cast<JSONFormat>(14):\n    case static_cast<JSONFormat>(15): {\n      TemplateToolCallingConverter converter(ref_resolver, json_format);\n      return converter.Convert(spec);\n    }\n    case kTemplateJSON: {\n      TemplateJSONConverter converter(ref_resolver, separators.value());\n      return converter.Convert(spec);\n    }\n    case JSONFormat::kJSON:"
    CUTEAFD_SCHEMA_SOURCE "${CUTEAFD_SCHEMA_SOURCE}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/v41_xgrammar_schema.cc" "${CUTEAFD_SCHEMA_SOURCE}")
  list(FILTER CUTEAFD_XGRAMMAR_SOURCES EXCLUDE REGEX "/cpp/json_schema_converter\\.cc$")
  # Correct UTF-8 range tails and Unicode negation in a generated copy. Source
  # provenance is checked above; the patcher additionally verifies its anchors.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_unicode_fsm.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/prepare-xgrammar-unicode.py")
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/prepare-xgrammar-unicode.py"
    --source "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/cpp/grammar_functor.cc"
    --replacement "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_unicode_fsm.inc"
    --output "${CMAKE_CURRENT_BINARY_DIR}/v41_xgrammar_unicode.cc"
    COMMAND_ERROR_IS_FATAL ANY)
  list(FILTER CUTEAFD_XGRAMMAR_SOURCES EXCLUDE REGEX "/cpp/grammar_functor\\.cc$")
  list(APPEND CUTEAFD_XGRAMMAR_SOURCES "${CMAKE_CURRENT_BINARY_DIR}/v41_xgrammar_unicode.cc")
  list(APPEND CUTEAFD_XGRAMMAR_SOURCES "${CMAKE_CURRENT_BINARY_DIR}/v41_xgrammar_schema.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_regular.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_v41_tools.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_muse_tools.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_minimax_tools.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/xgrammar_template_tools.cc")
  add_library(cuteafd_xgrammar STATIC ${CUTEAFD_XGRAMMAR_SOURCES})
  target_include_directories(cuteafd_xgrammar PRIVATE
    "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/cpp" "${CMAKE_CURRENT_SOURCE_DIR}/shared/src")
  target_include_directories(cuteafd_xgrammar
    PUBLIC "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/include"
  )
  target_include_directories(cuteafd_xgrammar SYSTEM PUBLIC
    "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/3rdparty/dlpack/include"
    "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/3rdparty/picojson"
  )
  target_compile_definitions(cuteafd_xgrammar PUBLIC
    XGRAMMAR_ENABLE_CPPTRACE=0
    XGRAMMAR_ENABLE_INTERNAL_CHECK=0
  )
  find_package(Threads REQUIRED)
  target_link_libraries(cuteafd_xgrammar PUBLIC Threads::Threads)
  list(APPEND CUTEAFD_NATIVE_SOURCES shared/src/xgrammar_adapter.cc)
endif()

set(CUTEAFD_BUILD_SPARKINFER_AOT OFF)
# FP8, NVFP4 and native BF16 expert packages (cmake/shared/fp8_moe.cmake).
set(CUTEAFD_FP8_EXPERT_FAMILIES OFF)
if(CUTEAFD_EXPERT_FAMILIES MATCHES ":(fp8|nvfp4|mxfp8)" OR "step5:bf16" IN_LIST CUTEAFD_EXPERT_FAMILIES
   OR "nemochonk_nano:mxfp4" IN_LIST CUTEAFD_EXPERT_FAMILIES
   OR "nemochonk_flash:mxfp4" IN_LIST CUTEAFD_EXPERT_FAMILIES)
  set(CUTEAFD_FP8_EXPERT_FAMILIES ON)
endif()
if(CUTEAFD_ENABLE_AUDIO_AOT OR CUTEAFD_ENABLE_VISION_ATTENTION_AOT OR CUTEAFD_ENABLE_V41_EXPERT_AOT OR CUTEAFD_ENABLE_V41_LOCAL_EXPERT_AOT OR
   CUTEAFD_ENABLE_V41_TP2_EXPERT_AOT OR CUTEAFD_ENABLE_EXL3_PACKAGES OR CUTEAFD_ENABLE_V41_NVFP4_AOT OR CUTEAFD_ENABLE_V41_FP8_AOT OR CUTEAFD_ENABLE_V41_ATTENTION_AOT OR CUTEAFD_ENABLE_DSV4_AOT OR CUTEAFD_ENABLE_GLM_AOT OR CUTEAFD_ENABLE_GLM54_AOT OR
   CUTEAFD_ENABLE_MIMO_AOT OR CUTEAFD_ENABLE_GLMF_AOT OR CUTEAFD_ENABLE_QWEN4_AOT OR CUTEAFD_ENABLE_QWEN_DENSE_AOT OR CUTEAFD_ENABLE_STEP5_AOT OR CUTEAFD_ENABLE_HY4F_AOT OR CUTEAFD_ENABLE_HY4_AOT OR CUTEAFD_ENABLE_ERNIE55F_AOT OR CUTEAFD_ENABLE_QWEN4_MOE_AOT OR CUTEAFD_ENABLE_NEMOCHONK_AOT OR CUTEAFD_ENABLE_MUSE_GLIMMER_AOT OR CUTEAFD_ENABLE_ERGO_AOT OR CUTEAFD_ENABLE_LFM3_AOT OR CUTEAFD_ENABLE_LING33_AOT OR CUTEAFD_ENABLE_INKLING2_MINI_AOT OR CUTEAFD_ENABLE_KIMIK3_AOT OR CUTEAFD_ENABLE_MUSE_AOT OR CUTEAFD_ENABLE_ML4_AOT OR CUTEAFD_ENABLE_MINIMAX_AOT OR CUTEAFD_ENABLE_INKLING2_AOT OR CUTEAFD_FP8_EXPERT_FAMILIES)
  set(CUTEAFD_BUILD_SPARKINFER_AOT ON)
endif()
if(CUTEAFD_BUILD_SPARKINFER_AOT)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  if(NOT EXISTS "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/__init__.py")
    message(FATAL_ERROR
      "SparkInfer was not found under CUTEAFD_SPARKINFER_SOURCE_DIR="
      "${CUTEAFD_SPARKINFER_SOURCE_DIR}. Initialize third_party/sparkinfer or "
      "select an explicit pinned source tree.")
  endif()
  set(CUTEAFD_SPARKINFER_VERIFY_SCRIPT
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/verify-sparkinfer-source.py")
  set(CUTEAFD_SPARKINFER_PYTHON_BOOTSTRAP
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/_pinned_sparkinfer.py")
  if(NOT EXISTS "${CUTEAFD_SPARKINFER_VERIFY_SCRIPT}")
    message(FATAL_ERROR
      "SparkInfer source verifier was not found: ${CUTEAFD_SPARKINFER_VERIFY_SCRIPT}")
  endif()
  if(NOT EXISTS "${CUTEAFD_SPARKINFER_PYTHON_BOOTSTRAP}")
    message(FATAL_ERROR
      "SparkInfer Python bootstrap was not found: "
      "${CUTEAFD_SPARKINFER_PYTHON_BOOTSTRAP}")
  endif()
  set(CUTEAFD_SPARKINFER_VERIFY_COMMAND
    "${Python3_EXECUTABLE}" "${CUTEAFD_SPARKINFER_VERIFY_SCRIPT}"
    --source "${CUTEAFD_SPARKINFER_SOURCE_DIR}"
    --lock "${CUTEAFD_SPARKINFER_LOCK_FILE}"
  )
  set(CUTEAFD_SPARKINFER_PYTHON_ENV
    "CUDA_VISIBLE_DEVICES="
    "CUTEAFD_BUILD_KIND=${CUTEAFD_BUILD_KIND}"
    "CUTEAFD_SPARKINFER_SOURCE_DIR=${CUTEAFD_SPARKINFER_SOURCE_DIR}"
    "CUTEAFD_SPARKINFER_LOCK_FILE=${CUTEAFD_SPARKINFER_LOCK_FILE}"
    # Persisted objects are executable-only ExternalBinaryModules. AOT export
    # needs the live compiler IR consumed by export_to_c(), so never substitute
    # a runtime disk-cache hit in these build-time Python processes.
    "B12X_COMPILE_DISK_CACHE=0"
    "PYTHONDONTWRITEBYTECODE=1"
    "PYTHONPATH=${CUTEAFD_SPARKINFER_SOURCE_DIR}"
  )
  # Triton line info embeds the absolute fork path (PTX .file, DWARF comp_dir),
  # so the same commit in two checkouts exported different bytes (#1485). SASS
  # is identical without it; CUTEAFD_EXPORT_LINEINFO=ON keeps it for source-level
  # profiling (CuTe DSL too), and the export cache keys either choice.
  if(CUTEAFD_EXPORT_LINEINFO)
    list(APPEND CUTEAFD_SPARKINFER_PYTHON_ENV "TRITON_DISABLE_LINE_INFO=0" "CUTE_DSL_LINEINFO=1")
  else()
    list(APPEND CUTEAFD_SPARKINFER_PYTHON_ENV "TRITON_DISABLE_LINE_INFO=1")
  endif()
  # Every export command runs through the content-addressed export cache
  # (scripts/build/export-cache.py): a pass-through unless CUTEAFD_EXPORT_CACHE
  # names a store and CUTEAFD_EXPORT_IMAGE_ID the compiler image.
  set(CUTEAFD_EXPORT_CACHE_COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/export-cache.py" run
    --build-dir "${CMAKE_CURRENT_BINARY_DIR}")
  set(CUTEAFD_EXPORT_LAUNCHER ${CUTEAFD_EXPORT_CACHE_COMMAND} --)
  execute_process(
    COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
    RESULT_VARIABLE CUTEAFD_SPARKINFER_VERIFY_RESULT
    OUTPUT_VARIABLE CUTEAFD_SPARKINFER_VERIFY_OUTPUT
    ERROR_VARIABLE CUTEAFD_SPARKINFER_VERIFY_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )
  if(NOT CUTEAFD_SPARKINFER_VERIFY_RESULT EQUAL 0)
    message(FATAL_ERROR
      "Pinned SparkInfer verification failed:\n${CUTEAFD_SPARKINFER_VERIFY_ERROR}")
  endif()
  message(STATUS "${CUTEAFD_SPARKINFER_VERIFY_OUTPUT}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CUTEAFD_SPARKINFER_LOCK_FILE}"
    "${CUTEAFD_SPARKINFER_VERIFY_SCRIPT}"
  )
  set(CUTEAFD_SPARKINFER_PROVENANCE_INPUTS
    "${CUTEAFD_SPARKINFER_LOCK_FILE}"
    "${CUTEAFD_SPARKINFER_VERIFY_SCRIPT}"
    "${CUTEAFD_SPARKINFER_PYTHON_BOOTSTRAP}"
  )
  file(GLOB_RECURSE CUTEAFD_SPARKINFER_EXPORT_INPUTS
    LIST_DIRECTORIES false
    CONFIGURE_DEPENDS
    "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/*.py"
    "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/*.cu"
    "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/*.cuh"
    "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/*.h"
    "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/*.hpp"
  )
  list(APPEND CUTEAFD_SPARKINFER_EXPORT_INPUTS
    "${CUTEAFD_SPARKINFER_SOURCE_DIR}/pyproject.toml"
  )
  set(CUTEAFD_MXFP4_POLICY_INPUTS
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/mxfp4_layouts.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/mxfp4-layouts.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/../rust/crates/cuteafd-core/src/serving_capacity.rs"
  )
  list(APPEND CUTEAFD_SPARKINFER_EXPORT_INPUTS ${CUTEAFD_MXFP4_POLICY_INPUTS})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CUTEAFD_MXFP4_POLICY_INPUTS})
  add_custom_target(cuteafd_verify_sparkinfer_source
    COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
    COMMENT "Verifying pinned SparkInfer source"
    VERBATIM
  )
endif()

if(CUTEAFD_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/mxfp4-layouts.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/mxfp4_layouts.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json")
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/mxfp4_layouts.py"
    --header "${CMAKE_CURRENT_BINARY_DIR}/cuteafd_mxfp4_layouts.h"
    COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
    --cmake "${CMAKE_CURRENT_BINARY_DIR}/cuteafd_mxfp4_artifacts.cmake"
    COMMAND_ERROR_IS_FATAL ANY)
  include("${CMAKE_CURRENT_BINARY_DIR}/cuteafd_mxfp4_artifacts.cmake")
  # Extract the real undocumented registration ABI; upgrades must match our
  # forwarding static_assert rather than silently corrupting registrations.
  list(GET CUDAToolkit_INCLUDE_DIRS 0 CUTEAFD_CUDA_PRIMARY_INCLUDE_DIR)
  file(READ "${CUTEAFD_CUDA_PRIMARY_INCLUDE_DIR}/crt/host_runtime.h" CUTEAFD_CUDA_HOST_RUNTIME)
  string(REGEX MATCH "extern void CUDARTAPI __cudaRegisterFunction\\([^;]*;"
    CUTEAFD_CUDA_REGISTRATION_ABI "${CUTEAFD_CUDA_HOST_RUNTIME}")
  if(NOT CUTEAFD_CUDA_REGISTRATION_ABI)
    message(FATAL_ERROR "Cannot attest the CUDA registration ABI for TP2 startup")
  endif()
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cuteafd_cuda_registration_abi.h"
    "#pragma once\n#include <cuda_runtime.h>\nextern \"C\" {\n${CUTEAFD_CUDA_REGISTRATION_ABI}\n}\n")
  list(APPEND CUTEAFD_NATIVE_SOURCES shared/src/tp2_kernel_inventory.cc)
  list(APPEND CUTEAFD_NATIVE_SOURCES
    shared/cuda/expert_pack.cu
    shared/cuda/exl3_wire.cu
    shared/cuda/route_reduce.cu
    shared/cuda/expert_usage.cu
    families/deepseek_v41/cuda/engram.cu
    families/deepseek_v41/cuda/v41_dspark.cu
    families/deepseek_v41/cuda/v41_hc.cu
    shared/cuda/expert_router.cu
    shared/cuda/expert_router_grouped.cu
    families/deepseek_v4/cuda/dsv4_dspark.cu
    families/glm5/cuda/glm_dflash.cu
    families/glm5_flash/cuda/glmf_dspark.cu
    families/mistral_large4/cuda/ml4_dspark.cu
    families/glm5/cuda/glm_mla_prefill.cu
    shared/cuda/vocab_head_rows.cu
    families/mimo_v2/cuda/mimo_dflash.cu
    shared/cuda/fp8_block_dequant.cu
    shared/cuda/fp8_grid_kmajor.cu
    shared/cuda/load_scale_gather.cu
    shared/cuda/fp8_load_quant.cu
    shared/cuda/fp8_gemv.cu
    shared/cuda/packed_head.cu
    shared/cuda/l2_prefetch.cu
    families/deepseek_v41/cuda/v41_dspark_cache.cu
    families/deepseek_v41/cuda/v41_dspark_attention.cu
    families/deepseek_v41/cuda/v41_compressor.cu
    families/deepseek_v41/cuda/v41_vision.cu
    shared/cuda/vision_runtime.cu
    families/muse_glimmer/cuda/text.cu
    families/deepseek_v41/cuda/v41_kv.cu
    families/deepseek_v41/cuda/v41_sparse_attention.cu
    shared/cuda/peer_copy.cu
    shared/cuda/peer_exchange.cu
    families/deepseek_v41/cuda/v41_index_scores.cu
    families/deepseek_v41/cuda/v41_index_topk.cu
    families/deepseek_v41/cuda/v41_candidate_blocks.cu
    families/deepseek_v41/cuda/v41_attention_ops.cu
    families/ernie55_flash/cuda/target_ops.cu
    families/ernie55_flash/cuda/draft_kv.cu
    families/ernie55_flash/cuda/draft_head.cu
    shared/cuda/norm.cu
    shared/cuda/mlp.cu
    shared/cuda/residual.cu
    shared/cuda/kv_cache.cu
    shared/cuda/mla_indexing.cu
    shared/cuda/router.cu
    shared/cuda/linear.cu
    shared/cuda/attention.cu
    shared/cuda/draft_attention.cu
    shared/cuda/embedding.cu
    shared/cuda/token_io.cu
    shared/cuda/sampling.cu
    shared/cuda/sampling_gpu.cu
    shared/cuda/tts_qwen3.cu
    shared/cuda/nibbles.cu
    shared/cuda/nvfp4_payload.cu
    shared/cuda/nvfp4_scale.cu
    shared/cuda/qwen3_asr_audio_runtime.cu
    shared/cuda/qwen3_asr_decoder.cu
  )
  # SM120 builds use the family-specific target (sm_120f); every live AOT
  # export and hand kernel is qualified with it.
  if(CUTEAFD_CUDA_ARCHITECTURES STREQUAL "120")
    set(CUTEAFD_CUDA_ARCHITECTURES "120f")
  endif()
endif()

# Every CuTe-DSL AOT export (any program table, expert kernels, EXL3/FP8 packages) calls
# into the CuTe DSL runtime: one condition finds it and links it.
if(CUTEAFD_BUILD_SPARKINFER_AOT)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m cutlass.cute.export.aot_config --libdir
    OUTPUT_VARIABLE CUTEAFD_B12X_AOT_RUNTIME_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
  )
  find_library(CUTEAFD_B12X_AOT_RUNTIME_LIBRARY
    NAMES cute_dsl_runtime
    PATHS "${CUTEAFD_B12X_AOT_RUNTIME_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
  )
endif()

if(CUTEAFD_ENABLE_V41_EXPERT_AOT)
  include(cmake/families/deepseek_v41/v41_experts.cmake)
endif()
if(NOT CUTEAFD_SPARK_TP_ROLES STREQUAL "")
  include(cmake/families/deepseek_v41/v41_spark_tp_experts.cmake)
endif()
if(NOT CUTEAFD_EXPERT_FAMILIES STREQUAL "")
  include(cmake/shared/expert_families.cmake)
endif()
include(cmake/shared/mxfp4_widths.cmake)
if(CUTEAFD_FP8_EXPERT_FAMILIES)
  include(cmake/shared/fp8_moe.cmake)
endif()
# Expert families whose experts carry a per-expert output norm reply per-expert
# partials (shared EXL3 worker epilogue): their Spark image carries the
# expert_partial programs in its program table.
set(CUTEAFD_PARTIAL_REPLY_FAMILIES muse)
set(CUTEAFD_PARTIAL_REPLY_PROGRAMS OFF)
foreach(entry IN LISTS CUTEAFD_EXPERT_FAMILIES)
  string(REGEX MATCH "^[a-z0-9]+" family "${entry}")
  if(entry MATCHES ":exl3-k" AND family IN_LIST CUTEAFD_PARTIAL_REPLY_FAMILIES)
    set(CUTEAFD_PARTIAL_REPLY_PROGRAMS ON)
  endif()
endforeach()
set(CUTEAFD_BUILD_DSV4_PROGRAMS OFF)
if(CUTEAFD_ENABLE_DSV4_AOT OR CUTEAFD_ENABLE_GLM_AOT OR CUTEAFD_ENABLE_GLM54_AOT OR CUTEAFD_ENABLE_MIMO_AOT OR CUTEAFD_ENABLE_GLMF_AOT OR CUTEAFD_ENABLE_QWEN4_AOT OR CUTEAFD_ENABLE_QWEN_DENSE_AOT OR CUTEAFD_ENABLE_STEP5_AOT OR CUTEAFD_ENABLE_HY4F_AOT OR CUTEAFD_ENABLE_HY4_AOT OR CUTEAFD_ENABLE_ERNIE55F_AOT OR CUTEAFD_ENABLE_QWEN4_MOE_AOT OR CUTEAFD_ENABLE_NEMOCHONK_AOT OR CUTEAFD_ENABLE_MUSE_GLIMMER_AOT OR CUTEAFD_ENABLE_ERGO_AOT OR CUTEAFD_ENABLE_LFM3_AOT OR CUTEAFD_ENABLE_LING33_AOT OR CUTEAFD_ENABLE_INKLING2_MINI_AOT OR CUTEAFD_ENABLE_KIMIK3_AOT OR CUTEAFD_ENABLE_MUSE_AOT OR CUTEAFD_ENABLE_ML4_AOT OR CUTEAFD_ENABLE_MINIMAX_AOT OR CUTEAFD_ENABLE_INKLING2_AOT OR CUTEAFD_PARTIAL_REPLY_PROGRAMS OR CUTEAFD_EXPERT_FAMILIES OR CUTEAFD_FP8_EXPERT_FAMILIES OR CUTEAFD_ENABLE_V41_EXPERT_AOT OR CUTEAFD_ENABLE_V41_NVFP4_AOT OR CUTEAFD_ENABLE_EXL3_PACKAGES)
  set(CUTEAFD_BUILD_DSV4_PROGRAMS ON)
  include(cmake/shared/dsv4_programs.cmake)
endif()
if(CUTEAFD_ENABLE_V41_LOCAL_EXPERT_AOT)
  include(cmake/families/deepseek_v41/v41_local_experts.cmake)
endif()
if(CUTEAFD_ENABLE_V41_TP2_EXPERT_AOT)
  include(cmake/families/deepseek_v41/v41_tp2_experts.cmake)
  include(cmake/families/deepseek_v41/v41_dspark_tp2_experts.cmake)
endif()
if(CUTEAFD_ENABLE_V41_FP8_AOT)
  include(cmake/families/deepseek_v41/v41_fp8.cmake)
  include(cmake/families/deepseek_v41/v41_router.cmake)
endif()
if(CUTEAFD_ENABLE_V41_ATTENTION_AOT)
  include(cmake/families/deepseek_v41/v41_attention.cmake)
endif()
if(CUTEAFD_ENABLE_V41_NVFP4_AOT)
  include(cmake/families/deepseek_v41/v41_nvfp4_experts.cmake)
endif()
if(CUTEAFD_ENABLE_EXL3_PACKAGES)
  include(cmake/shared/exl3.cmake)
endif()
if(CUTEAFD_ENABLE_VISION_ATTENTION_AOT)
  include(cmake/shared/vision_attention.cmake)
else()
  list(APPEND CUTEAFD_NATIVE_SOURCES shared/src/vision_attention_stub.cc)
endif()
if(CUTEAFD_ENABLE_AUDIO_AOT)
  include(cmake/shared/audio.cmake)
endif()
if(CUTEAFD_ENABLE_AUDIO_AOT)
  include(cmake/shared/pcm_audio.cmake)
endif()
add_library(cuteafd_memory_callbacks OBJECT shared/src/memory_failure.cc)
set_target_properties(cuteafd_memory_callbacks PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(cuteafd_memory_callbacks PRIVATE ${CUTEAFD_NATIVE_INCLUDE_DIRS})
add_library(cuteafd_native SHARED ${CUTEAFD_NATIVE_SOURCES})
if(CUTEAFD_V41_PREFILL_TOP512)
  include(cmake/families/deepseek_v41/v41_selection.cmake)
endif()
target_link_libraries(cuteafd_native PRIVATE cuteafd_memory_callbacks ${CMAKE_DL_LIBS})
if(CUTEAFD_ENABLE_CUDA)
  target_include_directories(cuteafd_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_options(cuteafd_native PRIVATE "-Wl,--wrap=__cudaRegisterFunction")
endif()
if(CUTEAFD_ENABLE_AUDIO_AOT)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_PCM_DIR}")
  add_dependencies(cuteafd_native cuteafd_pcm_export)
endif()
if(CUTEAFD_ENABLE_AUDIO_AOT)
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_AUDIO_AOT_SM=${CUTEAFD_AUDIO_CAPABILITY})
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_AUDIO_DIR}")
  target_link_libraries(cuteafd_native PRIVATE CUDA::cufft)
  target_link_options(cuteafd_native PRIVATE "-Wl,-z,defs")
  add_dependencies(cuteafd_native cuteafd_audio_export)
endif()
if(CUTEAFD_ENABLE_VISION_ATTENTION_AOT)
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_HAVE_VISION_ATTENTION_AOT=1)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_VISION_ATTENTION_DIR}"
    "${CUTEAFD_VISION_ATTENTION_DIR}/media")
  add_dependencies(cuteafd_native cuteafd_vision_attention_export)
endif()
if(CUTEAFD_ENABLE_EXL3_PACKAGES)
  add_dependencies(cuteafd_native cuteafd_exl3_export)
endif()
if(CUTEAFD_ENABLE_V41_ATTENTION_AOT)
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_HAVE_V41_ATTENTION_AOT=1)
  add_dependencies(cuteafd_native cuteafd_v41_attention_export cuteafd_v41_attention_heads32_export)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_V41_ATTENTION_DIR}")
endif()
if(CUTEAFD_ENABLE_V41_PREFILL_TMA)
  if(NOT CUTEAFD_ENABLE_V41_PREFILL_REG_Q)
    message(FATAL_ERROR "CUTEAFD_ENABLE_V41_PREFILL_TMA requires CUTEAFD_ENABLE_V41_PREFILL_REG_Q")
  endif()
  set_property(SOURCE families/deepseek_v41/cuda/v41_sparse_attention.cu APPEND PROPERTY
    COMPILE_DEFINITIONS CUTEAFD_V41_PREFILL_TMA=1)
endif()
if(CUTEAFD_TEST_V41_GROUPED_GOLDEN)
  if(NOT CUTEAFD_ENABLE_V41_PREFILL_REG_Q OR NOT CUTEAFD_ENABLE_V41_FP8_AOT OR CUTEAFD_ENABLE_V41_PREFILL_TMA)
    message(FATAL_ERROR "Grouped golden requires register-Q and FP8 AOT with TMA disabled")
  endif()
  set_property(SOURCE families/deepseek_v41/cuda/v41_sparse_attention.cu APPEND PROPERTY
    COMPILE_DEFINITIONS CUTEAFD_TEST_V41_GROUPED_OUTPUT=1)
  set_property(SOURCE families/deepseek_v41/src/v41_fp8.cc APPEND PROPERTY
    COMPILE_DEFINITIONS CUTEAFD_TEST_V41_GROUPED_GOLDEN=1)
endif()
if(CUTEAFD_ENABLE_V41_PREFILL_REG_Q)
  set_property(SOURCE families/deepseek_v41/cuda/v41_sparse_attention.cu APPEND PROPERTY
    COMPILE_DEFINITIONS CUTEAFD_V41_PREFILL_REG_Q=1)
endif()
if(CUTEAFD_ENABLE_V41_FP8_AOT)
  # Packed FP8->BF16 conversion requires the SM120 architecture-specific ISA.
  # Keep the normal target's portable image as a fallback in the same fatbin.
  set_property(SOURCE families/deepseek_v41/cuda/v41_sparse_attention.cu APPEND PROPERTY
    COMPILE_OPTIONS "--generate-code=arch=compute_120a,code=sm_120a")
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_HAVE_V41_HC_AOT=1 CUTEAFD_HAVE_V41_ROUTER_AOT=1)
  add_dependencies(cuteafd_native cuteafd_v41_fp8_export cuteafd_v41_index_export cuteafd_v41_router_export)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_V41_FP8_DIR}" "${CUTEAFD_V41_INDEX_DIR}" "${CUTEAFD_V41_ROUTER_DIR}")
endif()
if(CUTEAFD_ENABLE_V41_EXPERT_AOT)
  add_dependencies(cuteafd_native cuteafd_v41_experts_export)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_V41_EXPERT_DIR}")
endif()
if(CUTEAFD_V41_SPARK_TP_EXPERT_TARGETS)
  add_dependencies(cuteafd_native ${CUTEAFD_V41_SPARK_TP_EXPERT_TARGETS})
  target_include_directories(cuteafd_native PRIVATE ${CUTEAFD_V41_SPARK_TP_EXPERT_INCLUDE_DIRS})
endif()
if(CUTEAFD_BUILD_DSV4_PROGRAMS)
  if(NOT CUTEAFD_ENABLE_CUDA)
    message(FATAL_ERROR "Coordinator/Spark program kernel library requires CUTEAFD_ENABLE_CUDA=ON")
  endif()
  # Single baseline host-ISA kernel DSO (libcuteafd_kernels.so) shared across all
  # coordinator host-ISA variants (x86-64-v2 and x86-64-v4). Kept completely out
  # of libcuteafd_native.so and never duplicated by cuteafd_host_isa_variants().
  add_library(cuteafd_kernels SHARED shared/src/dsv4_programs.cc)
  add_dependencies(cuteafd_kernels cuteafd_dsv4_programs_export)
  target_include_directories(cuteafd_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shared/include
    "${CUTEAFD_DSV4_DIR}")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(cuteafd_kernels PRIVATE
      -march=x86-64 -ffp-contract=off -fvisibility=hidden -fvisibility-inlines-hidden)
  else()
    target_compile_options(cuteafd_kernels PRIVATE
      -ffp-contract=off -fvisibility=hidden -fvisibility-inlines-hidden)
  endif()
  set(CUTEAFD_KERNELS_VERSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/shared/src/cuteafd_kernels.version")
  set(CUTEAFD_KERNELS_RPATH "${CUTEAFD_B12X_AOT_RUNTIME_DIR};${CUDAToolkit_LIBRARY_DIR};$ORIGIN")
  set_target_properties(cuteafd_kernels PROPERTIES
    LINK_DEPENDS "${CUTEAFD_KERNELS_VERSION_SCRIPT}"
    BUILD_RPATH "${CUTEAFD_KERNELS_RPATH}"
    INSTALL_RPATH "${CUTEAFD_KERNELS_RPATH}"
  )
  # Whole archive: the table in dsv4_programs.cc names every program symbol, while
  # the version script hides every AOT stub and exports only cuteafd_kernels_program_*.
  # Preserve .symtab on install. release-scope.py checks the local Ling AOT symbols.
  target_link_libraries(cuteafd_kernels PRIVATE
    "-Wl,--whole-archive" "${CUTEAFD_DSV4_ARCHIVE}" "-Wl,--no-whole-archive"
    CUDA::cudart CUDA::cuda_driver "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}")
  target_link_options(cuteafd_kernels PRIVATE
    "-Wl,--version-script=${CUTEAFD_KERNELS_VERSION_SCRIPT}"
    "-Wl,-z,defs"
    "-Wl,--enable-new-dtags")
else()
  # Clear any stale kernel DSO from a reused build directory when programs are OFF.
  file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/libcuteafd_kernels.so")
endif()
if(CUTEAFD_EXPERT_FAMILY_TARGETS)
  add_dependencies(cuteafd_native ${CUTEAFD_EXPERT_FAMILY_TARGETS})
  target_include_directories(cuteafd_native PRIVATE ${CUTEAFD_EXPERT_FAMILY_INCLUDE_DIRS})
endif()
if(CUTEAFD_ENABLE_V41_LOCAL_EXPERT_AOT)
  add_dependencies(cuteafd_native cuteafd_v41_local_experts_export)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_V41_LOCAL_EXPERT_DIR}")
endif()
if(CUTEAFD_ENABLE_V41_TP2_EXPERT_AOT)
  add_dependencies(cuteafd_native cuteafd_v41_tp2_experts_export cuteafd_v41_dspark_tp2_experts_export)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_V41_TP2_EXPERT_DIR}" "${CUTEAFD_V41_DSPARK_TP2_EXPERT_DIR}")
endif()
if(CUTEAFD_ENABLE_V41_NVFP4_AOT)
  foreach(nvfp4_role IN LISTS CUTEAFD_V41_NVFP4_ROLES)
    add_dependencies(cuteafd_native cuteafd_v41_nvfp4_${nvfp4_role}_export)
  endforeach()
  target_include_directories(cuteafd_native PRIVATE ${CUTEAFD_V41_NVFP4_INCLUDE_DIRS})
endif()
target_include_directories(cuteafd_native PUBLIC ${CUTEAFD_NATIVE_INCLUDE_DIRS})
if(CUTEAFD_ENABLE_XGRAMMAR)
  target_link_libraries(cuteafd_native PRIVATE cuteafd_xgrammar)
  target_include_directories(cuteafd_native PRIVATE "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/cpp")
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_XGRAMMAR=1)
else()
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_XGRAMMAR=0)
endif()
if(CUTEAFD_ENABLE_CUDA)
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_CUDA=1)
  if(CUTEAFD_V41_VOCAB_ROW_EXPERIMENT)
    target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_V41_VOCAB_ROW_EXPERIMENT=1)
  endif()
  target_link_libraries(cuteafd_native PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cufft CUDA::cuda_driver)
  set_target_properties(cuteafd_native PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}"
  )
else()
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_CUDA=0)
endif()
if(CUTEAFD_BUILD_SPARKINFER_AOT)
  target_link_libraries(cuteafd_native PUBLIC "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}")
  set_property(TARGET cuteafd_native APPEND PROPERTY BUILD_RPATH "${CUTEAFD_B12X_AOT_RUNTIME_DIR}")
endif()
if(CUTEAFD_ENABLE_RDMA)
  find_path(CUTEAFD_IBVERBS_INCLUDE_DIR infiniband/verbs.h)
  find_library(CUTEAFD_IBVERBS_LIBRARY NAMES ibverbs)
  if(NOT CUTEAFD_IBVERBS_INCLUDE_DIR OR NOT CUTEAFD_IBVERBS_LIBRARY)
    message(FATAL_ERROR "CUTEAFD_ENABLE_RDMA=ON requires libibverbs headers and library")
  endif()
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_RDMA=1)
  target_include_directories(cuteafd_native PRIVATE ${CUTEAFD_IBVERBS_INCLUDE_DIR})
  target_link_libraries(cuteafd_native PUBLIC ${CUTEAFD_IBVERBS_LIBRARY})
else()
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_RDMA=0)
endif()
if(CUTEAFD_ENABLE_NCCL)
  if(NOT CUTEAFD_ENABLE_CUDA)
    message(FATAL_ERROR "CUTEAFD_ENABLE_NCCL=ON requires CUTEAFD_ENABLE_CUDA=ON")
  endif()
  find_path(CUTEAFD_NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(CUTEAFD_NCCL_LIBRARY NAMES nccl REQUIRED)
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_NCCL=1)
  target_include_directories(cuteafd_native PRIVATE ${CUTEAFD_NCCL_INCLUDE_DIR})
  target_link_libraries(cuteafd_native PUBLIC ${CUTEAFD_NCCL_LIBRARY})
else()
  target_compile_definitions(cuteafd_native PRIVATE CUTEAFD_NATIVE_ENABLE_NCCL=0)
endif()

add_executable(cuteafd_native_selftest tests/native_selftest.cc)
target_link_libraries(cuteafd_native_selftest PRIVATE cuteafd_native)
if(CUTEAFD_ENABLE_VISION_ATTENTION_AOT)
  target_compile_definitions(cuteafd_native_selftest PRIVATE CUTEAFD_SELFTEST_HAVE_VISION_ATTENTION_AOT=1)
endif()
if(CUTEAFD_ENABLE_FITQ2_VISION_AOT)
  target_compile_definitions(cuteafd_native_selftest PRIVATE CUTEAFD_SELFTEST_HAVE_FITQ2_VISION_AOT=1)
endif()
# The self-test intentionally uses assertions for both the ABI call and its
# result check. Keep those expressions live in Release builds; defining
# NDEBUG would otherwise skip allocations and make the following copy probe
# dereference an uninitialized buffer.
if(MSVC)
  target_compile_options(cuteafd_native_selftest PRIVATE /UNDEBUG)
else()
  target_compile_options(cuteafd_native_selftest PRIVATE -UNDEBUG)
endif()

enable_testing()
add_test(NAME cuteafd_native_selftest COMMAND cuteafd_native_selftest)
# Load-time FP8 quantization shared with the CUDA load kernels, against the
# host rule's fixture (CPU only).
add_executable(cuteafd_fp8_load_quant_selftest tests/fp8_load_quant_selftest.cc)
target_compile_definitions(cuteafd_fp8_load_quant_selftest PRIVATE
  "CUTEAFD_LOAD_QUANT_FIXTURE=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/fp8_load_quant.bin\"")
add_test(NAME cuteafd_fp8_load_quant_selftest COMMAND cuteafd_fp8_load_quant_selftest)

if(CUTEAFD_ENABLE_XGRAMMAR)
  add_executable(cuteafd_xgrammar_regular_selftest tests/xgrammar_regular_selftest.cc)
  target_link_libraries(cuteafd_xgrammar_regular_selftest PRIVATE cuteafd_xgrammar)
  target_include_directories(cuteafd_xgrammar_regular_selftest PRIVATE
    "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/cpp" "${CMAKE_CURRENT_SOURCE_DIR}/shared/src")
  add_test(NAME cuteafd_xgrammar_regular_selftest COMMAND cuteafd_xgrammar_regular_selftest)
  add_executable(cuteafd_xgrammar_selftest tests/xgrammar_selftest.cc)
  target_link_libraries(cuteafd_xgrammar_selftest PRIVATE cuteafd_native)
  target_compile_definitions(cuteafd_xgrammar_selftest PRIVATE
    "CUTEAFD_XGRAMMAR_TEST_TOKENIZER=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/xgrammar_tiny_tokenizer.json\""
  )
  if(MSVC)
    target_compile_options(cuteafd_xgrammar_selftest PRIVATE /UNDEBUG)
  else()
    target_compile_options(cuteafd_xgrammar_selftest PRIVATE -UNDEBUG)
  endif()
  add_test(NAME cuteafd_xgrammar_selftest COMMAND cuteafd_xgrammar_selftest)
endif()

if(CUTEAFD_BUILD_DSV4_PROGRAMS)
  add_executable(cuteafd_kernels_dso_selftest tests/kernels_dso_selftest.cc)
  target_include_directories(cuteafd_kernels_dso_selftest PRIVATE ${CUTEAFD_NATIVE_INCLUDE_DIRS})
  target_link_libraries(cuteafd_kernels_dso_selftest PRIVATE ${CMAKE_DL_LIBS})
  if(MSVC)
    target_compile_options(cuteafd_kernels_dso_selftest PRIVATE /UNDEBUG)
  else()
    target_compile_options(cuteafd_kernels_dso_selftest PRIVATE -UNDEBUG)
  endif()
  add_dependencies(cuteafd_kernels_dso_selftest cuteafd_kernels cuteafd_native)
  add_test(NAME cuteafd_kernels_dso_selftest
    COMMAND cuteafd_kernels_dso_selftest $<TARGET_FILE:cuteafd_kernels> $<TARGET_FILE:cuteafd_native>)
endif()

if(CUTEAFD_ENABLE_CUDA)
  add_executable(cuteafd_v41_peer_copy_selftest tests/v41_peer_copy_selftest.cc)
  target_link_libraries(cuteafd_v41_peer_copy_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_v41_peer_copy_selftest COMMAND cuteafd_v41_peer_copy_selftest)
  set_tests_properties(cuteafd_v41_peer_copy_selftest PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(cuteafd_expert_width_unset_selftest
    tests/expert_width_unset_selftest.cc)
  target_link_libraries(cuteafd_expert_width_unset_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_expert_width_unset_selftest
    COMMAND cuteafd_expert_width_unset_selftest)
  add_executable(cuteafd_v41_route_reduce_planes_selftest
    tests/v41_route_reduce_planes_selftest.cc)
  target_link_libraries(cuteafd_v41_route_reduce_planes_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_v41_route_reduce_planes_selftest
    COMMAND cuteafd_v41_route_reduce_planes_selftest)
  set_tests_properties(cuteafd_v41_route_reduce_planes_selftest PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(cuteafd_v41_expert_pack_tp3_selftest
    tests/v41_expert_pack_tp3_selftest.cc)
  target_link_libraries(cuteafd_v41_expert_pack_tp3_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_v41_expert_pack_tp3_selftest
    COMMAND cuteafd_v41_expert_pack_tp3_selftest)
  set_tests_properties(cuteafd_v41_expert_pack_tp3_selftest PROPERTIES SKIP_RETURN_CODE 77)
  # Geometry-driven packer check: aligned and compact exact native extents.
  add_executable(cuteafd_v41_expert_pack_geometry_selftest
    tests/v41_expert_pack_geometry_selftest.cc)
  target_include_directories(cuteafd_v41_expert_pack_geometry_selftest PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(cuteafd_v41_expert_pack_geometry_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_v41_expert_pack_geometry_selftest
    COMMAND cuteafd_v41_expert_pack_geometry_selftest)
  set_tests_properties(cuteafd_v41_expert_pack_geometry_selftest PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(cuteafd_v41_fp4_attention_selftest tests/v41_fp4_attention_selftest.cc)
  target_link_libraries(cuteafd_v41_fp4_attention_selftest PRIVATE cuteafd_native CUDA::cudart)
  if(CUTEAFD_ENABLE_V41_ATTENTION_AOT)
    target_compile_definitions(cuteafd_v41_fp4_attention_selftest PRIVATE CUTEAFD_TEST_ATTENTION_AOT=1)
  endif()
  if(CUTEAFD_TEST_V41_GROUPED_GOLDEN)
    target_compile_definitions(cuteafd_v41_fp4_attention_selftest PRIVATE CUTEAFD_TEST_V41_GROUPED_OUTPUT=1)
    target_include_directories(cuteafd_v41_fp4_attention_selftest PRIVATE "${CUTEAFD_V41_FP8_DIR}")
    add_dependencies(cuteafd_v41_fp4_attention_selftest cuteafd_v41_fp8_export)
  endif()
  add_test(NAME cuteafd_v41_fp4_attention_selftest COMMAND cuteafd_v41_fp4_attention_selftest)
  add_executable(cuteafd_cuda_inplace_rope_selftest tests/cuda_inplace_rope_selftest.cc)
  target_link_libraries(cuteafd_cuda_inplace_rope_selftest PRIVATE cuteafd_native)
  add_test(NAME cuteafd_cuda_inplace_rope_selftest COMMAND cuteafd_cuda_inplace_rope_selftest)
  set_tests_properties(cuteafd_cuda_inplace_rope_selftest PROPERTIES TIMEOUT 15)
  add_executable(cuteafd_cuda_checked_argmax_selftest tests/cuda_checked_argmax_selftest.cc)
  target_link_libraries(cuteafd_cuda_checked_argmax_selftest PRIVATE cuteafd_native)
  add_test(NAME cuteafd_cuda_checked_argmax_selftest COMMAND cuteafd_cuda_checked_argmax_selftest)
  set_tests_properties(cuteafd_cuda_checked_argmax_selftest PROPERTIES TIMEOUT 15)
  add_executable(cuteafd_cuda_bf16_gemm_precision_selftest tests/cuda_bf16_gemm_precision_selftest.cc)
  target_link_libraries(cuteafd_cuda_bf16_gemm_precision_selftest PRIVATE cuteafd_native)
  add_test(NAME cuteafd_cuda_bf16_gemm_precision_selftest COMMAND cuteafd_cuda_bf16_gemm_precision_selftest)
  set_tests_properties(cuteafd_cuda_bf16_gemm_precision_selftest PROPERTIES TIMEOUT 120)
  add_executable(cuteafd_cuda_stream_query_selftest tests/cuda_stream_query_selftest.cc)
  target_link_libraries(cuteafd_cuda_stream_query_selftest PRIVATE cuteafd_native CUDA::cudart CUDA::cuda_driver)
  add_test(NAME cuteafd_cuda_stream_query_selftest COMMAND cuteafd_cuda_stream_query_selftest)
  set_tests_properties(cuteafd_cuda_stream_query_selftest PROPERTIES TIMEOUT 15)
  add_executable(cuteafd_cuda_stream_value_selftest tests/cuda_stream_value_selftest.cc)
  target_link_libraries(cuteafd_cuda_stream_value_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_stream_value_selftest COMMAND cuteafd_cuda_stream_value_selftest)
  set_tests_properties(cuteafd_cuda_stream_value_selftest PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_d2h_stream_order_selftest tests/cuda_d2h_stream_order_selftest.cu)
  set_source_files_properties(tests/cuda_d2h_stream_order_selftest.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(cuteafd_cuda_d2h_stream_order_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_cuda_d2h_stream_order_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_d2h_stream_order_selftest COMMAND cuteafd_cuda_d2h_stream_order_selftest)
  set_tests_properties(cuteafd_cuda_d2h_stream_order_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_peer_selftest tests/cuda_peer_selftest.cc)
  target_link_libraries(cuteafd_cuda_peer_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_peer_selftest COMMAND cuteafd_cuda_peer_selftest)
  set_tests_properties(cuteafd_cuda_peer_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_peer_planes_selftest tests/cuda_peer_planes_selftest.cc)
  target_link_libraries(cuteafd_cuda_peer_planes_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_peer_planes_selftest COMMAND cuteafd_cuda_peer_planes_selftest)
  set_tests_properties(cuteafd_cuda_peer_planes_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_load_scale_gather_selftest tests/cuda_load_scale_gather_selftest.cc)
  target_link_libraries(cuteafd_cuda_load_scale_gather_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_load_scale_gather_selftest COMMAND cuteafd_cuda_load_scale_gather_selftest)
  set_tests_properties(cuteafd_cuda_load_scale_gather_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_fp8_grid_kmajor_selftest tests/cuda_fp8_grid_kmajor_selftest.cc)
  target_link_libraries(cuteafd_cuda_fp8_grid_kmajor_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_fp8_grid_kmajor_selftest COMMAND cuteafd_cuda_fp8_grid_kmajor_selftest)
  set_tests_properties(cuteafd_cuda_fp8_grid_kmajor_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_fp8_load_quant_selftest tests/cuda_fp8_load_quant_selftest.cc)
  target_link_libraries(cuteafd_cuda_fp8_load_quant_selftest PRIVATE cuteafd_native CUDA::cudart)
  target_compile_definitions(cuteafd_cuda_fp8_load_quant_selftest PRIVATE
    "CUTEAFD_LOAD_QUANT_FIXTURE=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/fp8_load_quant.bin\"")
  add_test(NAME cuteafd_cuda_fp8_load_quant_selftest COMMAND cuteafd_cuda_fp8_load_quant_selftest)
  set_tests_properties(cuteafd_cuda_fp8_load_quant_selftest PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_scale_codes_selftest tests/cuda_scale_codes_selftest.cc)
  target_include_directories(cuteafd_cuda_scale_codes_selftest PRIVATE
    "${CUTEAFD_XGRAMMAR_SOURCE_DIR}/3rdparty/picojson" "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(cuteafd_cuda_scale_codes_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_cuda_scale_codes_selftest COMMAND cuteafd_cuda_scale_codes_selftest)
  set_tests_properties(cuteafd_cuda_scale_codes_selftest PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  add_executable(cuteafd_cuda_selftest tests/cuda_selftest.cc tests/graph_update_probe.cu)
  set_target_properties(cuteafd_cuda_selftest PROPERTIES CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_cuda_selftest PRIVATE cuteafd_native CUDA::cudart CUDA::cublas CUDA::cuda_driver)
  add_test(NAME cuteafd_cuda_selftest COMMAND cuteafd_cuda_selftest)
  set_tests_properties(cuteafd_cuda_selftest PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(cuteafd_vision_pointwise_selftest tests/vision_pointwise_test.cu)
  set_target_properties(cuteafd_vision_pointwise_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_include_directories(cuteafd_vision_pointwise_selftest PRIVATE ${CUTEAFD_NATIVE_INCLUDE_DIRS})
  target_link_libraries(cuteafd_vision_pointwise_selftest PRIVATE cuteafd_memory_callbacks CUDA::cudart CUDA::cublas)
  add_test(NAME cuteafd_vision_pointwise_selftest COMMAND cuteafd_vision_pointwise_selftest)
  set_tests_properties(cuteafd_vision_pointwise_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  # Chunk-1 GPU target-sampler (K1) device tests. They link the shipped native
  # library and therefore also pin the exported C ABI of sampling_gpu.h.
  # `.cu` because the subnormal/FTZ canary defines a probe kernel compiled with
  # the same CUDA flags as the shipped sampler objects.
  add_executable(cuteafd_v41_sampling_selftest tests/v41_sampling_selftest.cu)
  set_source_files_properties(tests/v41_sampling_selftest.cu PROPERTIES LANGUAGE CUDA)
  # The FTZ canary compiles device code in this target, so it must target the
  # same architecture as the kernels it canaries; without this the executable
  # silently defaults to sm_75 and its probe kernel never launches.
  set_target_properties(cuteafd_v41_sampling_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_v41_sampling_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_v41_sampling_selftest COMMAND cuteafd_v41_sampling_selftest)
  set_tests_properties(cuteafd_v41_sampling_selftest PROPERTIES SKIP_RETURN_CODE 77)
  # Exact 12-bit packed BF16 head: self-verifying pack, every weight bit-exact
  # through the GEMV, an FP64 reference, row-count invariance, the coarse bound
  # and refused corruptions (header of the source for the standalone build).
  add_executable(cuteafd_packed_head_selftest tests/packed_head_selftest.cu)
  set_target_properties(cuteafd_packed_head_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_packed_head_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_packed_head_selftest COMMAND cuteafd_packed_head_selftest)
  set_tests_properties(cuteafd_packed_head_selftest PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
  # Sparse MLA prefill kernels (F16, E4M3) against an FP64 reference, determinism and times.
  add_executable(cuteafd_glm_mla_prefill_selftest tests/glm_mla_prefill_selftest.cu)
  set_target_properties(cuteafd_glm_mla_prefill_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_glm_mla_prefill_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_glm_mla_prefill_selftest COMMAND cuteafd_glm_mla_prefill_selftest 512 656 64 2)
  add_test(NAME cuteafd_glm_mla_prefill_selftest_528 COMMAND cuteafd_glm_mla_prefill_selftest 512 528 64 2)
  # Group-limited router (n_group/topk_group): CPU oracle, Ling 512/8/4/8, batch invariance,
  # live-row masking, control parity, adversarial ties, and invalid-arg rejection.
  add_executable(cuteafd_expert_router_grouped_selftest tests/expert_router_grouped_selftest.cu)
  set_target_properties(cuteafd_expert_router_grouped_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_expert_router_grouped_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_expert_router_grouped_selftest COMMAND cuteafd_expert_router_grouped_selftest)
  set_tests_properties(cuteafd_expert_router_grouped_selftest PROPERTIES SKIP_RETURN_CODE 77)
  # Qwen4 MoE fused router fold + softmax top-k select: bit-identical to FoldScores then the block select.
  add_executable(cuteafd_router_fold_select_selftest tests/router_fold_select_selftest.cu)
  set_target_properties(cuteafd_router_fold_select_selftest PROPERTIES
    CUDA_ARCHITECTURES "${CUTEAFD_CUDA_ARCHITECTURES}")
  target_link_libraries(cuteafd_router_fold_select_selftest PRIVATE cuteafd_native CUDA::cudart)
  add_test(NAME cuteafd_router_fold_select_selftest COMMAND cuteafd_router_fold_select_selftest)
  set_tests_properties(cuteafd_router_fold_select_selftest PROPERTIES SKIP_RETURN_CODE 77)
  if(CUTEAFD_ENABLE_RDMA)
    add_executable(cuteafd_cuda_dmabuf_context_selftest tests/cuda_dmabuf_context_selftest.cc)
    target_link_libraries(cuteafd_cuda_dmabuf_context_selftest PRIVATE cuteafd_native CUDA::cudart CUDA::cuda_driver)
    add_test(NAME cuteafd_cuda_dmabuf_context_selftest COMMAND cuteafd_cuda_dmabuf_context_selftest)
    set_tests_properties(cuteafd_cuda_dmabuf_context_selftest PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  endif()
endif()

# Host-ISA variants (CUTEAFD_HOST_ISA beyond its first entry): the base library
# and its static xgrammar get the base flags; each variant is a copy of the
# finished cuteafd_native target -- same sources, AOT objects and archives,
# definitions, includes, links and export dependencies -- whose host code is
# compiled for that ISA and written to <isa>/libcuteafd_native.so. Deferred, so
# the copy sees every property the family includes and options above set.
function(cuteafd_host_isa_copy_target base variant type isa)
  get_target_property(sources ${base} SOURCES)
  if(type STREQUAL "STATIC_LIBRARY")
    add_library(${variant} STATIC ${sources})
  else()
    add_library(${variant} SHARED ${sources})
  endif()
  foreach(property IN ITEMS COMPILE_DEFINITIONS COMPILE_OPTIONS INCLUDE_DIRECTORIES
      INTERFACE_COMPILE_DEFINITIONS INTERFACE_INCLUDE_DIRECTORIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
      INTERFACE_LINK_LIBRARIES LINK_LIBRARIES LINK_OPTIONS BUILD_RPATH CUDA_ARCHITECTURES
      POSITION_INDEPENDENT_CODE)
    get_target_property(value ${base} ${property})
    if(NOT value STREQUAL "value-NOTFOUND")
      set_property(TARGET ${variant} PROPERTY ${property} "${value}")
    endif()
  endforeach()
  get_target_property(dependencies ${base} MANUALLY_ADDED_DEPENDENCIES)
  if(dependencies)
    add_dependencies(${variant} ${dependencies})
  endif()
  # Per-source options (e.g. v41_sparse_attention.cu's sm_120a code) are source
  # properties, so they follow the sources into the variant unchanged.
  cuteafd_host_isa_options(${variant} "${isa}")
endfunction()

function(cuteafd_host_isa_variants)
  # Copy the variants from the base targets first, so they inherit no base ISA flags.
  foreach(isa IN LISTS CUTEAFD_HOST_ISA_VARIANTS)
    string(MAKE_C_IDENTIFIER "${isa}" suffix)
    if(TARGET cuteafd_xgrammar)
      cuteafd_host_isa_copy_target(cuteafd_xgrammar cuteafd_xgrammar_${suffix} STATIC_LIBRARY "${isa}")
    endif()
    cuteafd_host_isa_copy_target(cuteafd_native cuteafd_native_${suffix} SHARED_LIBRARY "${isa}")
    if(TARGET cuteafd_xgrammar)
      get_target_property(links cuteafd_native_${suffix} LINK_LIBRARIES)
      list(TRANSFORM links REPLACE "^cuteafd_xgrammar$" "cuteafd_xgrammar_${suffix}")
      set_property(TARGET cuteafd_native_${suffix} PROPERTY LINK_LIBRARIES "${links}")
    endif()
    set_target_properties(cuteafd_native_${suffix} PROPERTIES
      OUTPUT_NAME cuteafd_native
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${isa}")
  endforeach()
  if(TARGET cuteafd_xgrammar)
    cuteafd_host_isa_options(cuteafd_xgrammar "${CUTEAFD_HOST_ISA_BASE}")
  endif()
  # The base library's own ISA; self-tests link it and inherit nothing from this.
  cuteafd_host_isa_options(cuteafd_native "${CUTEAFD_HOST_ISA_BASE}")
endfunction()
cmake_language(DEFER CALL cuteafd_host_isa_variants)
# Reproducible CUDA objects (#127): nvcc embeds its temp file name
# (tmpxft_<pid>_...) and random per-TU IDs into every object, so two builds of
# the same source never matched, on one host or across hosts. -objtemp gives
# the intermediates a deterministic name beside the object and --frandom-seed
# fixes the IDs; each translation unit is seeded with its own path relative to
# this source root (unique per file, stable across hosts and build trees).
if(CUTEAFD_ENABLE_CUDA)
  function(cuteafd_reproducible_cuda_objects)
    get_property(targets DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
      get_target_property(type "${target}" TYPE)
      if(type STREQUAL "INTERFACE_LIBRARY" OR type STREQUAL "UTILITY")
        continue()
      endif()
      get_target_property(sources "${target}" SOURCES)
      foreach(source IN LISTS sources)
        if(NOT source MATCHES "\\.cu$")
          continue()
        endif()
        get_filename_component(absolute "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        file(RELATIVE_PATH relative "${CMAKE_CURRENT_SOURCE_DIR}" "${absolute}")
        set_property(SOURCE "${source}" TARGET_DIRECTORY "${target}" APPEND PROPERTY COMPILE_OPTIONS
          "-objtemp" "--frandom-seed=${target}/${relative}")
      endforeach()
    endforeach()
  endfunction()
  cmake_language(DEFER CALL cuteafd_reproducible_cuda_objects)
endif()

# Follow local implementation includes too (the vision test includes a .cu).
function(cuteafd_source_uses_memory_callbacks source visited result)
  get_filename_component(path "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  if(NOT EXISTS "${path}" OR path IN_LIST visited)
    set(${result} FALSE PARENT_SCOPE)
    return()
  endif()
  list(APPEND visited "${path}")
  file(READ "${path}" text)
  if(text MATCHES "memory_failure[.]h")
    set(${result} TRUE PARENT_SCOPE)
    return()
  endif()
  string(REGEX MATCHALL "#[ \t]*include[ \t]*\"[^\"]+\"" includes "${text}")
  get_filename_component(directory "${path}" DIRECTORY)
  foreach(include IN LISTS includes)
    string(REGEX REPLACE ".*\"([^\"]+)\"" "\\1" include "${include}")
    cuteafd_source_uses_memory_callbacks("${directory}/${include}" "${visited}" uses)
    if(uses)
      set(${result} TRUE PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${result} FALSE PARENT_SCOPE)
endfunction()
function(cuteafd_check_memory_callback_links)
  if(TARGET cuteafd_kernels)
    get_target_property(kernel_links cuteafd_kernels LINK_LIBRARIES)
    if("cuteafd_memory_callbacks" IN_LIST kernel_links OR "cuteafd_native" IN_LIST kernel_links)
      message(FATAL_ERROR
        "cuteafd_kernels must not link cuteafd_memory_callbacks or cuteafd_native (single memory-failure callback owner)")
    endif()
  endif()
  get_property(targets DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    if(target STREQUAL "cuteafd_memory_callbacks")
      continue()
    endif()
    get_target_property(sources "${target}" SOURCES)
    foreach(source IN LISTS sources)
      cuteafd_source_uses_memory_callbacks("${source}" "" uses)
      if(uses)
        get_target_property(links "${target}" LINK_LIBRARIES)
        if(NOT "cuteafd_memory_callbacks" IN_LIST links AND NOT "cuteafd_native" IN_LIST links)
          message(FATAL_ERROR "${target} uses wrapped allocators but does not link cuteafd_memory_callbacks")
        endif()
      endif()
    endforeach()
  endforeach()
endfunction()
cmake_language(DEFER CALL cuteafd_check_memory_callback_links)
