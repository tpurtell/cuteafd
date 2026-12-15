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
# Other expert geometries: CUTEAFD_EXPERT_FAMILIES entries FAMILY:exl3-kTIERS
# (for example dsv4p:exl3-k23 for DeepSeek V4 Pro EXL3 K2) each build one
# exl3-FAMILY-kTIERS package with the same layouts, sliced from the family's own
# intermediate size; the daemon selects it from the checkpoint geometry.
foreach(entry IN LISTS CUTEAFD_EXPERT_FAMILIES)
  if(NOT entry MATCHES ":exl3-k")
    continue()
  endif()
  if(NOT entry MATCHES "^(dsv4p|glm|glmf|qwen4|qwen4moe|kimik3|step5|muse|ml4|inkling2|hy4f|hy4|ernie55f|ergo):exl3-k([2-6][2-6]|2p53|23q[23])(-mul1|-fitq)?$")
    message(FATAL_ERROR "EXL3 expert family ${entry} must be (dsv4p|glm|glmf|qwen4|qwen4moe|kimik3|step5|muse|ml4|inkling2|hy4f|hy4|ernie55f|ergo):exl3-k<tiers>[-mul1|-fitq], for example dsv4p:exl3-k23")
  endif()
  set(CUTEAFD_EXL3_GEOMETRY "${CMAKE_MATCH_1}")
  set(CUTEAFD_EXL3_FAMILY_TAG "${CMAKE_MATCH_2}")
  set(CUTEAFD_EXL3_CODEBOOK_SUFFIX "${CMAKE_MATCH_3}")
  # Ergo coordinator local EXL3 uses union PROGRAMS.json (ergo_exl3_grouped);
  # exl3-ergo-k45-mul1 is a Spark-only package (#574).
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "ergo" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    continue()
  endif()
  if((CUTEAFD_EXL3_GEOMETRY STREQUAL "hy4f" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "hy4" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "ernie55f" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "ergo") AND NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-mul1")
    message(FATAL_ERROR "EXL3 expert family ${entry} requires -mul1 (${CUTEAFD_EXL3_GEOMETRY} ships MUL1 only)")
  endif()
  # MC-FITQ ships one t4/t6 package per geometry (GLM Flash, Qwen4 MoE), the Qwen4 MoE
  # SyAv t2/t3 package (#619), its t2p5/t3 package (#631, tag 2p53 = tiers 25 and 3) and the
  # Q pairs (#796, tags 23q3 = tiers 1032 1033 and 23q2 = 1022 1023), with no compact Spark
  # storage. The 2p53 and 23q tags are FITQ's alone.
  if(CUTEAFD_EXL3_FAMILY_TAG STREQUAL "2p53" AND NOT entry STREQUAL "qwen4moe:exl3-k2p53-fitq")
    message(FATAL_ERROR "EXL3 expert family ${entry}: the t2p5/t3 tiers (k2p53) ship as qwen4moe:exl3-k2p53-fitq only")
  endif()
  if(CUTEAFD_EXL3_FAMILY_TAG MATCHES "^23q" AND NOT entry STREQUAL "qwen4moe:exl3-k${CUTEAFD_EXL3_FAMILY_TAG}-fitq")
    message(FATAL_ERROR "EXL3 expert family ${entry}: the FITQ Q tiers (k23q3, k23q2) ship as qwen4moe:exl3-k23q3-fitq or qwen4moe:exl3-k23q2-fitq only")
  endif()
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-fitq"
     AND NOT entry STREQUAL "glmf:exl3-k46-fitq" AND NOT entry STREQUAL "qwen4moe:exl3-k46-fitq"
     AND NOT entry STREQUAL "qwen4moe:exl3-k23-fitq" AND NOT entry STREQUAL "qwen4moe:exl3-k2p53-fitq"
     AND NOT entry STREQUAL "qwen4moe:exl3-k23q3-fitq" AND NOT entry STREQUAL "qwen4moe:exl3-k23q2-fitq")
    message(FATAL_ERROR "EXL3 expert family ${entry}: FITQ routed experts ship glmf:exl3-k46-fitq, qwen4moe:exl3-k46-fitq, qwen4moe:exl3-k23-fitq, qwen4moe:exl3-k2p53-fitq, qwen4moe:exl3-k23q3-fitq or qwen4moe:exl3-k23q2-fitq only")
  endif()
  set(CUTEAFD_EXL3_STAMP_SUFFIX "")
  set(CUTEAFD_EXL3_CODEBOOK_ARGS)
  if(NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "")
    string(SUBSTRING "${CUTEAFD_EXL3_CODEBOOK_SUFFIX}" 1 -1 CUTEAFD_EXL3_CODEBOOK)
    set(CUTEAFD_EXL3_STAMP_SUFFIX "_${CUTEAFD_EXL3_CODEBOOK}")
    set(CUTEAFD_EXL3_CODEBOOK_ARGS --codebook ${CUTEAFD_EXL3_CODEBOOK})
  endif()
  if(CUTEAFD_EXL3_FAMILY_TAG STREQUAL "2p53")
    # FITQ t2p5's width key is 25 (its code id), decoded beside t3 in that tier order.
    set(CUTEAFD_EXL3_FAMILY_TIERS 25 3)
  elseif(CUTEAFD_EXL3_FAMILY_TAG MATCHES "^23q([23])$")
    # The FITQ Q codes' width keys are their code ids 1000 + 10v + K, in K order.
    set(CUTEAFD_EXL3_FAMILY_TIERS 10${CMAKE_MATCH_1}2 10${CMAKE_MATCH_1}3)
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
  set(requested_counts)
  foreach(count IN LISTS CUTEAFD_GENERIC_SPARK_COUNTS)
    if(count MATCHES "^([a-z0-9]+):([a-z0-9]+)=(.*)$")
      if(NOT CMAKE_MATCH_1 STREQUAL CUTEAFD_EXL3_GEOMETRY OR NOT CMAKE_MATCH_2 STREQUAL "exl3")
        continue()
      endif()
      set(count "${CMAKE_MATCH_3}")
    elseif(count MATCHES "^([a-z0-9]+)=(.*)$")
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
    string(JSON count_length LENGTH "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" worlds)
    math(EXPR count_last "${count_length} - 1")
    foreach(index RANGE 0 ${count_last})
      string(JSON count GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" worlds ${index})
      list(APPEND requested_counts "${count}")
    endforeach()
  endif()
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "kimik3" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp1 rtx-tp2)
  endif()
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND NOT "${requested_counts}" STREQUAL "")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json" package_ranges)
    string(JSON intermediate GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" intermediate)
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
      math(EXPR last_rank "${count} - 1")
      foreach(rank RANGE 0 ${last_rank})
        list(APPEND CUTEAFD_EXL3_GEOMETRY_LAYOUTS "tp${count}-rank${rank}")
        math(EXPR blocks "${intermediate_blocks} / ${count}")
        math(EXPR remainder "${intermediate_blocks} % ${count}")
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
  # The Q3 pair ships INT8 prefill (#830); the Q2 pair's INT8 quality is unmeasured, so it stays A16.
  if(CUTEAFD_EXL3_FAMILY_TAG STREQUAL "23q3")
    list(APPEND CUTEAFD_EXL3_CODEBOOK_ARGS --fitq-q-a8)
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|q-a8")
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
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/_export_jobs.py"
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
