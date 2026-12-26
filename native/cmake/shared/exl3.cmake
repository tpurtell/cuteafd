# Each native architecture builds a self-contained set of loadable modules.
# Kernels remain unloaded unless an EXL3 checkpoint is selected at runtime.
if(NOT CUTEAFD_ENABLE_CUDA)
  message(FATAL_ERROR "EXL3 AOT requires CUDA")
endif()
if(CUTEAFD_CUDA_ARCHITECTURES STREQUAL "120" OR CUTEAFD_CUDA_ARCHITECTURES STREQUAL "120f")
  set(CUTEAFD_EXL3_ROLE coordinator)
  set(CUTEAFD_EXL3_LAYOUTS rtx-tp1 rtx-tp2)
elseif(CUTEAFD_CUDA_ARCHITECTURES STREQUAL "121")
  set(CUTEAFD_EXL3_ROLE spark)
  set(CUTEAFD_EXL3_LAYOUTS)  # Checkpoint-derived widths select Spark layouts below.
else()
  message(FATAL_ERROR "EXL3 AOT requires a single native SM120 or SM121 target")
endif()
set(CUTEAFD_EXL3_CAPACITIES "1;16;80;128;256;1024;2048;2752;4096" CACHE STRING "EXL3 batch capacities to package")
set(CUTEAFD_EXL3_TILES "" CACHE STRING "Per-profile EXL3 tiles, for example tp3-width768=16+80:64,256,64,256 or tp3-width768=all:128,128,128,128")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json")
set(CUTEAFD_EXL3_TILE_ARGS)
foreach(tile IN LISTS CUTEAFD_EXL3_TILES)
  if(NOT tile MATCHES "^([A-Za-z0-9._+-]+)=(all|[0-9]+(\\+[0-9]+)*):([0-9]+,[0-9]+,[0-9]+,[0-9]+)$")
    message(FATAL_ERROR "EXL3 tile override must be PROFILE=CAPACITIES:FC1_K,FC1_N,FC2_K,FC2_N: ${tile}")
  endif()
  list(APPEND CUTEAFD_EXL3_TILE_ARGS --tile "${tile}")
endforeach()
# The package must contain every layout this build advertises. Recording the
# request in the manifest is what lets a partial Spark export fail the build (and a
# v10 image verify) instead of shipping a package the launcher cannot serve.
list(JOIN CUTEAFD_EXL3_LAYOUTS "," CUTEAFD_EXL3_REQUIRE_LAYOUTS)
set(CUTEAFD_EXL3_REQUIRE_ARGS --require-layout "${CUTEAFD_EXL3_REQUIRE_LAYOUTS}")
# A Make-based tree never restates a custom command's command line, so changing
# capacities, layouts or tiles would otherwise reuse a warm package. This generated
# file exists only as a dependency, exactly like the expert width stamp:
# `file(GENERATE)` rewrites it only when its content changes, so the timestamp moves
# precisely when the resolved configuration for this family moves.
list(JOIN CUTEAFD_EXL3_CAPACITIES "," CUTEAFD_EXL3_CAPACITIES_ARG)
list(GET CUDAToolkit_INCLUDE_DIRS 0 CUTEAFD_EXL3_CUDA_INCLUDE)
set(CUTEAFD_EXL3_TOOL "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/package_exl3_aot.py")
# EXL3 exports run on CPU with meta buffers and host-wide CPU worker admission
# (python/tools/lib/_export_jobs.py), so families do not need GPU-arena chaining.
set(CUTEAFD_EXL3_FAMILY_MANIFESTS)
set(fitq_registry "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/_fitq_aot.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fitq_registry}")
# Other expert geometries: CUTEAFD_EXPERT_FAMILIES entries FAMILY:exl3-kTIERS
# (for example dsv4p:exl3-k23 for DeepSeek V4 Pro EXL3 K2) each build one
# exl3-FAMILY-kTIERS package with the same layouts, sliced from the family's own
# intermediate size; the daemon selects it from the checkpoint geometry.
foreach(entry IN LISTS CUTEAFD_EXPERT_FAMILIES)
  if(NOT entry MATCHES ":exl3-k")
    continue()
  endif()
  if(NOT entry MATCHES "^(dsv4p|v41|v41_dspark|glm|glmf|qwen4|qwen4moe|kimik3|step5|muse|ml4|inkling2|hy4f|hy4|ernie55f|ergo|ling33_unclamped|ling33_clamp10|nemochonk_nano|nemochonk_flash):exl3-k([2-6][2-6]|2p53|q[0-9kpfq]+|4q[0-9kpfq]+|fq[0-9kpfq]+)(-mul1|-fitq)?$")
    message(FATAL_ERROR "EXL3 expert family ${entry} must be (dsv4p|v41|v41_dspark|glm|glmf|qwen4|qwen4moe|kimik3|step5|muse|ml4|inkling2|hy4f|hy4|ernie55f|ergo|ling33_unclamped|ling33_clamp10|nemochonk_nano|nemochonk_flash):exl3-k<tiers>[-mul1|-fitq], for example dsv4p:exl3-k23")
  endif()
  set(CUTEAFD_EXL3_GEOMETRY "${CMAKE_MATCH_1}")
  set(CUTEAFD_EXL3_FAMILY_TAG "${CMAKE_MATCH_2}")
  set(CUTEAFD_EXL3_CODEBOOK_SUFFIX "${CMAKE_MATCH_3}")
  set(ling33_slots OFF)
  if(CUTEAFD_EXL3_GEOMETRY MATCHES "^ling33_(unclamped|clamp10)$")
    set(ling33_slots ON)
    if(NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq")
      message(FATAL_ERROR "${entry}: Ling-3.3 routed experts require FITQ 2.0 slot packages")
    endif()
  endif()
  # NemoChonk routed EXL3/FITQ is opt-in: SM120 coordinator packages require
  # CUTEAFD_ENABLE_NEMOCHONK_AOT=ON (matching dsv4_programs.cmake, which keeps
  # CUTEAFD_ENABLE_NEMOCHONK_AOT OFF on SM121 Spark builds).
  if(CUTEAFD_EXL3_GEOMETRY MATCHES "^nemochonk_(nano|flash)$"
     AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator"
     AND NOT CUTEAFD_ENABLE_NEMOCHONK_AOT)
    message(FATAL_ERROR "EXL3 expert family ${entry} on SM120 coordinator requires CUTEAFD_ENABLE_NEMOCHONK_AOT=ON (opt-in)")
  endif()
  # Ergo coordinator local EXL3 uses union PROGRAMS.json (ergo_exl3_grouped);
  # exl3-ergo-k45-mul1 is a Spark-only package (#574).
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "ergo" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    continue()
  endif()
  if((CUTEAFD_EXL3_GEOMETRY STREQUAL "hy4" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "ernie55f" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "ergo" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "v41" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "v41_dspark") AND NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-mul1")
    message(FATAL_ERROR "EXL3 expert family ${entry} requires -mul1 (${CUTEAFD_EXL3_GEOMETRY} ships MUL1 only)")
  endif()
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "hy4f" AND NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX MATCHES "^-(mul1|fitq)$")
    message(FATAL_ERROR "EXL3 expert family ${entry} requires -mul1 or -fitq (hy4f ships MUL1 and FITQ only)")
  endif()
  if(CUTEAFD_EXL3_FAMILY_TAG STREQUAL "2p53"
     AND NOT entry STREQUAL "v41:exl3-k2p53-mul1")
    message(FATAL_ERROR "EXL3 expert family ${entry}: the k2p53 tiers (25/3) ship as v41:exl3-k2p53-mul1 only")
  endif()
  set(native_tiers)
  if(CUTEAFD_EXL3_FAMILY_TAG MATCHES "^(q|4q|fq)")
    if(NOT ling33_slots AND NOT entry MATCHES "^(glmf|qwen4moe|nemochonk_nano|nemochonk_flash|hy4f|glm):.*-fitq$")
      message(FATAL_ERROR "Native FITQ pairs require glmf, qwen4moe, nemochonk_nano, nemochonk_flash, hy4f or glm FITQ")
    endif()
    execute_process(COMMAND "${Python3_EXECUTABLE}" "${fitq_registry}" "${CUTEAFD_EXL3_GEOMETRY}" "${CUTEAFD_EXL3_FAMILY_TAG}"
      OUTPUT_VARIABLE native_tiers OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  endif()
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq" AND NOT native_tiers)
    message(FATAL_ERROR "EXL3 expert family ${entry}: FITQ routed experts ship native marker pairs only")
  endif()
  # DeepSeek V4.1 dSpark MTP drafter always runs on coordinator RTX (TP1 or TP2),
  # never on Sparks (#887). Validate syntax/codebook/tiers above before skipping.
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "v41_dspark" AND CUTEAFD_EXL3_ROLE STREQUAL "spark")
    continue()
  endif()
  set(CUTEAFD_EXL3_STAMP_SUFFIX "")
  set(CUTEAFD_EXL3_CODEBOOK_ARGS)
  if(NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "")
    string(SUBSTRING "${CUTEAFD_EXL3_CODEBOOK_SUFFIX}" 1 -1 CUTEAFD_EXL3_CODEBOOK)
    set(CUTEAFD_EXL3_STAMP_SUFFIX "_${CUTEAFD_EXL3_CODEBOOK}")
    set(CUTEAFD_EXL3_CODEBOOK_ARGS --codebook ${CUTEAFD_EXL3_CODEBOOK})
  endif()
  if(native_tiers)
    set(CUTEAFD_EXL3_FAMILY_TIERS ${native_tiers})
  elseif(CUTEAFD_EXL3_FAMILY_TAG STREQUAL "2p53")
    set(CUTEAFD_EXL3_FAMILY_TIERS 25 3)
  else()
    string(REGEX REPLACE "([2-6])" "\\1;" CUTEAFD_EXL3_FAMILY_TIERS "${CUTEAFD_EXL3_FAMILY_TAG}")
    list(FILTER CUTEAFD_EXL3_FAMILY_TIERS EXCLUDE REGEX "^$")
  endif()
  set(CUTEAFD_EXL3_COMPACT_ARGS)
  list(LENGTH CUTEAFD_EXL3_FAMILY_TIERS CUTEAFD_EXL3_TIER_COUNT)
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND CUTEAFD_EXL3_TIER_COUNT EQUAL 2
     AND NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq")
    set(CUTEAFD_EXL3_COMPACT_ARGS --compact-companions)
  endif()
  set(CUTEAFD_EXL3_PACKAGE "${CMAKE_CURRENT_BINARY_DIR}/exl3-${CUTEAFD_EXL3_GEOMETRY}-k${CUTEAFD_EXL3_FAMILY_TAG}${CUTEAFD_EXL3_CODEBOOK_SUFFIX}")
  set(CUTEAFD_EXL3_CONFIG_STAMP "${CMAKE_CURRENT_BINARY_DIR}/exl3_${CUTEAFD_EXL3_GEOMETRY}_k${CUTEAFD_EXL3_FAMILY_TAG}${CUTEAFD_EXL3_STAMP_SUFFIX}_config.stamp")
  set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS ${CUTEAFD_EXL3_LAYOUTS})
  # Qwen's five H128 blocks split into native 384/256 coordinator profiles.
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "qwen4")
    if("rtx-tp2" IN_LIST CUTEAFD_EXL3_GEOMETRY_LAYOUTS)
      list(REMOVE_ITEM CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp2)
      list(APPEND CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp2-rank0 rtx-tp2-rank1)
    endif()
  endif()
  set(CUTEAFD_EXL3_PROFILE_ARGS)
  # Entries are COUNT, FAMILY=COUNT or FAMILY:FORMAT=COUNT; a
  # family none of them names keeps its packaged default layouts.
  # A FITQ package with FAMILY:fitq=COUNT entries takes those alone: the family's others may
  # name worlds that only its compact-storage packages can split.
  set(requested_format exl3)
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq"
     AND ";${CUTEAFD_GENERIC_SPARK_COUNTS}" MATCHES ";${CUTEAFD_EXL3_GEOMETRY}:fitq=")
    set(requested_format fitq)
  endif()
  set(requested_counts)
  foreach(count IN LISTS CUTEAFD_GENERIC_SPARK_COUNTS)
    if(count MATCHES "^([a-z0-9_]+):([a-z0-9]+)=(.*)$")
      if(NOT CMAKE_MATCH_1 STREQUAL CUTEAFD_EXL3_GEOMETRY OR NOT CMAKE_MATCH_2 STREQUAL requested_format)
        continue()
      endif()
      set(count "${CMAKE_MATCH_3}")
    elseif(requested_format STREQUAL "fitq")
      continue()
    elseif(count MATCHES "^([a-z0-9_]+)=(.*)$")
      if(NOT CMAKE_MATCH_1 STREQUAL CUTEAFD_EXL3_GEOMETRY)
        continue()
      endif()
      set(count "${CMAKE_MATCH_2}")
    endif()
    list(APPEND requested_counts "${count}")
  endforeach()
  set(default_counts OFF)
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND "${requested_counts}" STREQUAL "")
    set(default_counts ON)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json" package_ranges)
    string(JSON _exl3_range_entry ERROR_VARIABLE _exl3_range_err GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3")
    if(NOT _exl3_range_err)
      string(JSON count_length LENGTH "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" worlds)
      math(EXPR count_last "${count_length} - 1")
      foreach(index RANGE 0 ${count_last})
        string(JSON count GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" worlds ${index})
        list(APPEND requested_counts "${count}")
      endforeach()
    elseif(ling33_slots)
      set(requested_counts 1 2 4)
    elseif(CUTEAFD_EXL3_GEOMETRY STREQUAL "nemochonk_nano")
      set(requested_counts 1 2 4 8)
    elseif(CUTEAFD_EXL3_GEOMETRY STREQUAL "nemochonk_flash")
      set(requested_counts 1 2 4 7 8)
    else()
      message(FATAL_ERROR "missing ${CUTEAFD_EXL3_GEOMETRY}:exl3 entry in spark-package-ranges.json: ${_exl3_range_err}")
    endif()
  endif()
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "kimik3" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp1 rtx-tp2)
  endif()
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND NOT "${requested_counts}" STREQUAL "")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json" package_ranges)
    string(JSON intermediate ERROR_VARIABLE _exl3_inter_err GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" intermediate)
    if(_exl3_inter_err)
      if(ling33_slots)
        set(intermediate 1280)
      elseif(CUTEAFD_EXL3_GEOMETRY STREQUAL "nemochonk_nano")
        set(intermediate 4096)
      elseif(CUTEAFD_EXL3_GEOMETRY STREQUAL "nemochonk_flash")
        set(intermediate 7168)
      else()
        message(FATAL_ERROR "missing ${CUTEAFD_EXL3_GEOMETRY}:exl3 intermediate in spark-package-ranges.json: ${_exl3_inter_err}")
      endif()
    endif()
    math(EXPR intermediate_blocks "${intermediate} / 128")
    set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS)
    set(requested_profiles)
    if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq")
      # FITQ has no compact storage: the package defaults keep the worlds that split
      # the H128 blocks evenly; an explicitly requested uneven world is an error.
      set(even_counts)
      foreach(count IN LISTS requested_counts)
        if(NOT count MATCHES "^[1-8]$")
          message(FATAL_ERROR "${CUTEAFD_EXL3_GEOMETRY}: TP${count} requires a nonempty H128 slice on each of 1..8 ranks")
        endif()
        if(ling33_slots)
          if(NOT count MATCHES "^(1|2|4)$")
            message(FATAL_ERROR "${entry}: Ling-3.3 routed layouts require 1, 2 or 4 Sparks")
          endif()
          list(APPEND even_counts "${count}")
          continue()
        endif()
        math(EXPR remainder "${intermediate_blocks} % ${count}")
        if(remainder EQUAL 0)
          list(APPEND even_counts "${count}")
        elseif(NOT default_counts)
          message(FATAL_ERROR "${entry}: TP${count} splits the ${intermediate_blocks} H128 blocks unevenly; FITQ routed experts have no compact storage")
        endif()
      endforeach()
      set(requested_counts ${even_counts})
    endif()
    foreach(count IN LISTS requested_counts)
      if(NOT count MATCHES "^[1-8]$" OR count GREATER intermediate_blocks)
        message(FATAL_ERROR "${CUTEAFD_EXL3_GEOMETRY}: TP${count} requires a nonempty H128 slice on each of 1..8 ranks")
      endif()
      # Physical rank directories retain the world size. On four Sparks the two
      # EP groups each split 1280 columns across two TP ranks (256 experts each).
      set(routed_tp "${count}")
      if(ling33_slots AND count EQUAL 4)
        set(routed_tp 2)
      endif()
      math(EXPR last_rank "${count} - 1")
      foreach(rank RANGE 0 ${last_rank})
        list(APPEND CUTEAFD_EXL3_GEOMETRY_LAYOUTS "tp${count}-rank${rank}")
        math(EXPR blocks "${intermediate_blocks} / ${routed_tp}")
        math(EXPR remainder "${intermediate_blocks} % ${routed_tp}")
        if(rank LESS remainder)
          math(EXPR blocks "${blocks} + 1")
        endif()
        math(EXPR width "${blocks} * 128")
        list(APPEND requested_profiles "tp${count}-width${width}")
      endforeach()
    endforeach()
    list(REMOVE_DUPLICATES CUTEAFD_EXL3_GEOMETRY_LAYOUTS)
    list(REMOVE_DUPLICATES requested_profiles)
    foreach(profile IN LISTS requested_profiles)
      list(APPEND CUTEAFD_EXL3_PROFILE_ARGS --profile "${profile}")
    endforeach()
  endif()
  list(JOIN CUTEAFD_EXL3_GEOMETRY_LAYOUTS "," CUTEAFD_EXL3_GEOMETRY_REQUIRE)
  # Kimi K3 wave merging hands the RTX expert kernel one <=2752-row unit or
  # two or three merged units, so its coordinator package carries the 5504 and
  # 8256 extents; Spark ranks keep the per-unit ladder.
  set(CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST ${CUTEAFD_EXL3_CAPACITIES})
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "kimik3" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    list(APPEND CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST 5504 8256)
    list(REMOVE_DUPLICATES CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST)
  endif()
  list(JOIN CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST "," CUTEAFD_EXL3_GEOMETRY_CAPACITIES_ARG)
  string(JOIN "|" CUTEAFD_EXL3_CONFIG_KEY "geometry=${CUTEAFD_EXL3_GEOMETRY}" "role=${CUTEAFD_EXL3_ROLE}"
    "layouts=${CUTEAFD_EXL3_GEOMETRY_REQUIRE}" "capacities=${CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST}"
    "tiers=${CUTEAFD_EXL3_FAMILY_TIERS}" "compact=${CUTEAFD_EXL3_COMPACT_ARGS}" "tiles=${CUTEAFD_EXL3_TILES}")
  if(NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "")
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|codebook=${CUTEAFD_EXL3_CODEBOOK}")
  endif()
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq")
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|fitq_abi=1")
  endif()
  # A FITQ 2.0 slot package (#1053) names the codes of its class, more than two, and always holds the
  # INT8 prefill programs its engine runs.
  list(LENGTH CUTEAFD_EXL3_FAMILY_TIERS tier_count)
  # Pre-C6 pins register the same tier markers but decode a different weight layout.
  # Only add the clamped A8 siblings of GLM Flash and Hy4-flash with the native routed decoder and
  # FP32 row scales (on both SM120 coordinator and SM121 Spark). The package retains A16 for exact
  # prefill and decode.
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq"
     AND NOT CUTEAFD_EXL3_FAMILY_TAG STREQUAL "4q4k6"
     AND tier_count EQUAL 2
     AND (CUTEAFD_EXL3_GEOMETRY STREQUAL "qwen4moe"
          OR (CUTEAFD_EXL3_GEOMETRY MATCHES "^(glmf|hy4f)$"
              AND "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/moe/_shared/kernels/w4a16/fitq2_routed.py"
                  IN_LIST CUTEAFD_SPARKINFER_EXPORT_INPUTS)))
    list(APPEND CUTEAFD_EXL3_CODEBOOK_ARGS --fitq-q-a8)
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|fitq-q-a8")
  endif()
  # GLM-5.4 has only INT8 experts. Ling-3.3 also keeps exact fallback programs.
  set(export_fitq_decode OFF)
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq")
    if(ling33_slots OR CUTEAFD_EXL3_GEOMETRY STREQUAL "glm")
      set(export_fitq_decode ON)
    elseif(CUTEAFD_EXL3_GEOMETRY IN_LIST CUTEAFD_FITQ_A8_DECODE)
      if(tier_count EQUAL 2)
        # Paired decode has no fq5 or fq5p5 form.
        if(CUTEAFD_EXL3_GEOMETRY MATCHES "^(qwen4moe|glmf|nemochonk_nano|nemochonk_flash)$"
           AND NOT CUTEAFD_EXL3_FAMILY_TIERS MATCHES "(^|;)10355?($|;)")
          set(export_fitq_decode ON)
        endif()
      elseif(tier_count GREATER 2)
        # Slot packages decode fq5 and fq5p5 in class X, on both roles (#1193, #1246). NemoChonk's are Spark-only.
        if(CUTEAFD_EXL3_GEOMETRY MATCHES "^(qwen4moe|glmf|hy4f)$"
           OR (CUTEAFD_EXL3_ROLE STREQUAL "spark" AND CUTEAFD_EXL3_GEOMETRY MATCHES "^(nemochonk_nano|nemochonk_flash)$"))
          set(export_fitq_decode ON)
        endif()
      endif()
    endif()
  endif()
  if(export_fitq_decode)
    list(APPEND CUTEAFD_EXL3_CODEBOOK_ARGS --fitq-a8-decode)
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|fitq-a8-decode")
  endif()
  if(CUTEAFD_HY4F_LIVE_CORE AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator" AND entry STREQUAL "hy4f:exl3-k45-mul1")
    list(APPEND CUTEAFD_EXL3_PROFILE_ARGS --hy4f-live-core)
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|hy4f-live-core")
  endif()
  file(GENERATE OUTPUT "${CUTEAFD_EXL3_CONFIG_STAMP}" CONTENT "${CUTEAFD_EXL3_CONFIG_KEY}\n")
  add_custom_command(
    OUTPUT "${CUTEAFD_EXL3_PACKAGE}/manifest.json"
    COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
    COMMAND "${CMAKE_COMMAND}" -E env ${CUTEAFD_SPARKINFER_PYTHON_ENV}
      ${CUTEAFD_EXPORT_LAUNCHER} "${Python3_EXECUTABLE}" "${CUTEAFD_EXL3_TOOL}" build
      --role "${CUTEAFD_EXL3_ROLE}" --geometry "${CUTEAFD_EXL3_GEOMETRY}"
      --capacities "${CUTEAFD_EXL3_GEOMETRY_CAPACITIES_ARG}"
      --bits ${CUTEAFD_EXL3_FAMILY_TIERS} ${CUTEAFD_EXL3_CODEBOOK_ARGS}
      --require-layout "${CUTEAFD_EXL3_GEOMETRY_REQUIRE}" ${CUTEAFD_EXL3_PROFILE_ARGS}
      ${CUTEAFD_EXL3_COMPACT_ARGS} ${CUTEAFD_EXL3_TILE_ARGS}
      --build-dir "${CMAKE_CURRENT_BINARY_DIR}/exl3_exports/${CUTEAFD_EXL3_GEOMETRY}-k${CUTEAFD_EXL3_FAMILY_TAG}${CUTEAFD_EXL3_CODEBOOK_SUFFIX}"
      --output "${CUTEAFD_EXL3_PACKAGE}"
      --cxx "${CMAKE_CXX_COMPILER}" --cuda-include "${CUTEAFD_EXL3_CUDA_INCLUDE}"
      --cuda-libdir "$<TARGET_FILE_DIR:CUDA::cudart>"
      --cuda-driver "$<TARGET_FILE:CUDA::cuda_driver>"
      --runtime "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}"
    DEPENDS "${CUTEAFD_EXL3_TOOL}" "${CUTEAFD_EXL3_CONFIG_STAMP}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json"
      "${fitq_registry}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/_export_jobs.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/_sparkinfer_capabilities.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/export_b12x_exl3_aot.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/export_b12x_exl3_routes_aot.py"
      ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS} ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
    COMMENT "Building ${CUTEAFD_EXL3_GEOMETRY} EXL3 modules and verified runtime package (tiers ${CUTEAFD_EXL3_FAMILY_TIERS})"
    VERBATIM
  )
  list(APPEND CUTEAFD_EXL3_FAMILY_MANIFESTS "${CUTEAFD_EXL3_PACKAGE}/manifest.json")
endforeach()
add_custom_target(cuteafd_exl3_export DEPENDS ${CUTEAFD_EXL3_FAMILY_MANIFESTS})
add_dependencies(cuteafd_exl3_export cuteafd_verify_sparkinfer_source)
