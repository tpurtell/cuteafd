# Exact FP8 routed-expert packages (FAMILY:fp8 entries of CUTEAFD_EXPERT_FAMILIES,
# for example mimo:fp8 or glm:fp8): the checkpoint's E4M3 experts with FP32
# 128x128 block scales, run by b12x fp8_moe programs. Each entry builds
# fp8-FAMILY/ next to the native library: tp1 and tp2 in the SM120 coordinator
# build (RTX local / MTP and TP2 routed layers), tp4, tp2 and tp6 in the SM121 Spark build. The daemon
# resolves <libdir>/fp8/fp8-FAMILY/tp<world>; the artifact scripts install
# the packages there. FAMILY:nvfp4 entries (glm, glmf, qwen4) build
# fp8-FAMILY-nvfp4/ as a compatibility name for NVIDIA ModelOpt W4A4.
# FAMILY:nvfp4a4 builds fp8-FAMILY-nvfp4a4/, the runtime's required package:
# every row count quantizes original BF16 inputs with each expert's calibrated
# input_scale and uses block-scaled FP4 MMAs. No NVFP4 W4A16 serving mode exists.
# A FAMILY:nvfp4 entry builds both naming aliases. glmfdense:nvfp4[a4]
# is GLM 5.3 Flash's NVFP4 dense MLP (one always-selected expert, coordinator tp1).
if(CUTEAFD_CUDA_ARCHITECTURES MATCHES "^120")
  set(CUTEAFD_FP8_MOE_ROLE coordinator)
elseif(CUTEAFD_CUDA_ARCHITECTURES STREQUAL "121")
  set(CUTEAFD_FP8_MOE_ROLE spark)
else()
  message(FATAL_ERROR "FP8 expert packages require a single native SM120 or SM121 target")
endif()
set(CUTEAFD_FP8_MOE_CAPACITIES "1,16,80,128,256,1024,4096")  # recipe, not a cached option
# Spark builds may add fp8-FAMILY-bf16 beside each package: the same slices
# taking BF16 rows instead of FP8 K32 wire rows (the ranks then accept both;
# the coordinator chooses per step, e.g. serve-mimo --expert-input).
set(CUTEAFD_FP8_MOE_BF16_FAMILIES "" CACHE STRING
  "FP8 expert families (mimo;glm;...) that also get a BF16-input Spark package")
list(GET CUDAToolkit_INCLUDE_DIRS 0 CUTEAFD_FP8_MOE_CUDA_INCLUDE)
set(CUTEAFD_FP8_MOE_TOOL "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/package_fp8_moe_aot.py")
# The compiler, SM comparison and placement publisher read the same recipe.
# Reconfigure on edits so the generated per-geometry stamps change too.
if("ling33:fp8" IN_LIST CUTEAFD_EXPERT_FAMILIES OR "ling33_post10:fp8" IN_LIST CUTEAFD_EXPERT_FAMILIES)
  set(fp8_registry "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fp8_registry}")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -I -c
    "import runpy, sys; print(runpy.run_path(sys.argv[1])['LING33_FP8_CAPACITIES'])" "${fp8_registry}"
    OUTPUT_VARIABLE ling33_fp8_capacities OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
set(CUTEAFD_FP8_MOE_MANIFESTS)
set(CUTEAFD_FP8_MOE_ENTRIES)
foreach(entry IN LISTS CUTEAFD_EXPERT_FAMILIES)
  list(APPEND CUTEAFD_FP8_MOE_ENTRIES "${entry}")
  # ModelOpt Qwen keeps MTP experts in FP8 beside NVFP4 routed layers.
  # Local MTP therefore needs the TP1 FP8 package in the same image.
  if(entry MATCHES "^qwen4:nvfp4(a4)?$" AND CUTEAFD_FP8_MOE_ROLE STREQUAL "coordinator")
    list(APPEND CUTEAFD_FP8_MOE_ENTRIES "qwen4:fp8")
  endif()
  if(entry MATCHES ":nvfp4$" AND NOT entry STREQUAL "step5:nvfp4" AND NOT entry STREQUAL "minimax:nvfp4")
    list(APPEND CUTEAFD_FP8_MOE_ENTRIES "${entry}a4")
  endif()
endforeach()
list(REMOVE_DUPLICATES CUTEAFD_FP8_MOE_ENTRIES)
foreach(entry IN LISTS CUTEAFD_FP8_MOE_ENTRIES)
  if(NOT entry MATCHES ":(fp8|mxfp4|nvfp4|nvfp4a4|bf16|mxfp8)$")
    continue()
  endif()
  if(entry MATCHES "^(mimo|mimop|mimof|glm|glmf|qwen4|step5|ling33|ling33_post10):fp8$")
    set(geometry "${CMAKE_MATCH_1}")
    set(count_family "${CMAKE_MATCH_1}")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-${geometry}")
  elseif(entry MATCHES "^(nemochonk_nano|nemochonk_flash):mxfp4$")
    set(geometry "${CMAKE_MATCH_1}")
    set(count_family "${CMAKE_MATCH_1}")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-${geometry}")
  elseif(entry STREQUAL "step5:bf16")
    set(geometry "step5_bf16")
    set(count_family "step5")
    # -bf16 denotes BF16-input FP8; native BF16 weights have a distinct suffix.
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-step5-bf16-weights")
  elseif(entry STREQUAL "step5:nvfp4")
    set(geometry "step5_nvfp4")
    set(count_family "step5")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-step5-nvfp4a4")
  elseif(entry STREQUAL "minimax:nvfp4" OR entry STREQUAL "minimax:nvfp4a4")
    set(geometry "minimax_nvfp4a4")
    set(count_family "minimax")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-minimax-nvfp4a4")
  elseif(entry STREQUAL "inkling2:mxfp8")
    set(geometry "inkling2_mxfp8")
    set(count_family "inkling2")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-inkling2-mxfp8")
  elseif(entry STREQUAL "inkling2:nvfp4a4")
    set(geometry "inkling2_nvfp4")
    set(count_family "inkling2")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-inkling2-nvfp4a4")
  elseif(entry STREQUAL "inkling2_mini:mxfp8")
    if(CUTEAFD_FP8_MOE_ROLE STREQUAL "spark")
      continue()  # Inkling 2 Mini is TP1 coordinator-only (0 Sparks)
    endif()
    set(geometry "inkling2_mini_mxfp8")
    set(count_family "inkling2_mini")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-inkling2_mini-mxfp8")
  elseif(entry STREQUAL "inkling2_mini:nvfp4a4")
    if(CUTEAFD_FP8_MOE_ROLE STREQUAL "spark")
      continue()  # Inkling 2 Mini is TP1 coordinator-only (0 Sparks)
    endif()
    set(geometry "inkling2_mini_nvfp4")
    set(count_family "inkling2_mini")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-inkling2_mini-nvfp4a4")
  elseif(entry MATCHES "^(glm|glmf|glmfdense|qwen4):(nvfp4|nvfp4a4)$")
    if(CMAKE_MATCH_1 STREQUAL "glmfdense" AND CUTEAFD_FP8_MOE_ROLE STREQUAL "spark")
      continue()  # dense MLPs run on the coordinator only
    endif()
    set(geometry "${CMAKE_MATCH_1}_${CMAKE_MATCH_2}")
    set(count_family "${CMAKE_MATCH_1}")
    set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-${CMAKE_MATCH_1}-${CMAKE_MATCH_2}")
  else()
    message(FATAL_ERROR "FP8 expert family ${entry} must be (mimo|mimop|mimof|glm|glmf|qwen4|step5|ling33|ling33_post10):fp8 (mimof/mimop: MXFP4 weights) \
or (glm|glmf|qwen4):nvfp4[a4] (ModelOpt NVFP4, calibrated W4A4 at all row counts) or inkling2:mxfp8 (MXFP8 W8A8) or inkling2:nvfp4a4 (native dynamic-amax NVFP4 W4A4)")
  endif()
  # Both roles carry exact layouts where TP slices differ in width; RTX TP2
  # uses the same whole-H128 contract as the Spark backend.
  set(exact_slices "--exact-slices")
  set(requested_layouts)
  if(geometry STREQUAL "nemochonk_nano" AND CUTEAFD_FP8_MOE_ROLE STREQUAL "coordinator")
    set(requested_layouts --layouts tp1 --input bf16)
  endif()
  if(CUTEAFD_FP8_MOE_ROLE STREQUAL "spark" AND NOT CUTEAFD_GENERIC_SPARK_COUNTS STREQUAL "")
    # Entries are COUNT, FAMILY=COUNT, or FAMILY:FORMAT=COUNT.
    foreach(count IN LISTS CUTEAFD_GENERIC_SPARK_COUNTS)
      if(count MATCHES "^([a-z0-9_]+):([a-z0-9]+)=(.*)$")
        set(format_family "${CMAKE_MATCH_1}")
        set(format_kind "${CMAKE_MATCH_2}")
        set(format_count "${CMAKE_MATCH_3}")
        if(NOT format_family STREQUAL count_family OR NOT entry STREQUAL "${format_family}:${format_kind}")
          continue()
        endif()
        set(count "${format_count}")
      elseif(count MATCHES "^([a-z0-9_]+)=(.*)$")
        if(NOT CMAKE_MATCH_1 STREQUAL count_family)
          continue()
        endif()
        set(count "${CMAKE_MATCH_2}")
      endif()
      if(NOT count MATCHES "^[1-8]$")
        message(FATAL_ERROR "CUTEAFD_GENERIC_SPARK_COUNTS requires counts 1..8, got ${count}")
      endif()
      list(APPEND requested_layouts "tp${count}")
    endforeach()
    if(requested_layouts)
      list(REMOVE_DUPLICATES requested_layouts)
      list(JOIN requested_layouts "," requested_layout_csv)
      set(requested_layouts --layouts "${requested_layout_csv}")
    endif()
  endif()
  if("$ENV{CUTEAFD_WIP_NANO_REPLY}" STREQUAL "ON" AND CUTEAFD_BUILD_KIND STREQUAL "development"
     AND geometry STREQUAL "nemochonk_nano" AND CUTEAFD_FP8_MOE_ROLE STREQUAL "spark")
    list(APPEND requested_layouts --wip-nano-reply)
  endif()
  set(capacities "${CUTEAFD_FP8_MOE_CAPACITIES}")
  if(geometry MATCHES "^ling33(_post10)?$")
    # ABI7 holds eight capacities. Keep m64 and both prefill wave sizes.
    set(capacities "${ling33_fp8_capacities}")
  endif()
  set(stamp "${CMAKE_CURRENT_BINARY_DIR}/fp8_moe_${geometry}.stamp")
  file(GENERATE OUTPUT "${stamp}" CONTENT "abi=7|build=${CUTEAFD_BUILD_KIND}|role=${CUTEAFD_FP8_MOE_ROLE}|capacities=${capacities}|${exact_slices}|${requested_layouts}\n")
  add_custom_command(
    OUTPUT "${package}/manifest.json"
    COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${package}"
    COMMAND "${CMAKE_COMMAND}" -E env ${CUTEAFD_SPARKINFER_PYTHON_ENV}
      ${CUTEAFD_EXPORT_LAUNCHER} "${Python3_EXECUTABLE}" "${CUTEAFD_FP8_MOE_TOOL}" build
      --role "${CUTEAFD_FP8_MOE_ROLE}" --geometry "${geometry}" --capacities "${capacities}" ${exact_slices} ${requested_layouts}
      --build-dir "${CMAKE_CURRENT_BINARY_DIR}/fp8_moe_exports/${geometry}" --output "${package}"
      --cxx "${CMAKE_CXX_COMPILER}" --cuda-include "${CUTEAFD_FP8_MOE_CUDA_INCLUDE}"
      --cuda-libdir "$<TARGET_FILE_DIR:CUDA::cudart>" --runtime "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}"
    DEPENDS "${CUTEAFD_FP8_MOE_TOOL}" "${stamp}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
      ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS} ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
    COMMENT "Building exact FP8 expert package fp8-${geometry} (${CUTEAFD_FP8_MOE_ROLE})"
    VERBATIM)
  list(APPEND CUTEAFD_FP8_MOE_MANIFESTS "${package}/manifest.json")
  # Exact NVFP4 wire: checkpoints whose W4A4 activation quantization is
  # expert-independent (MiniMax: one shared input_global_scale) send the
  # coordinator's pre-quantized rows; this sibling skips the Spark's quantize.
  if(CUTEAFD_FP8_MOE_ROLE STREQUAL "spark" AND geometry STREQUAL "minimax_nvfp4a4")
    set(wire_package "${package}-nvfp4w")
    add_custom_command(
      OUTPUT "${wire_package}/manifest.json"
      COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
      COMMAND "${CMAKE_COMMAND}" -E rm -rf "${wire_package}"
      COMMAND "${CMAKE_COMMAND}" -E env ${CUTEAFD_SPARKINFER_PYTHON_ENV}
        ${CUTEAFD_EXPORT_LAUNCHER} "${Python3_EXECUTABLE}" "${CUTEAFD_FP8_MOE_TOOL}" build
        --role spark --input nvfp4 --geometry "${geometry}" --capacities "${capacities}" ${exact_slices} ${requested_layouts}
        --build-dir "${CMAKE_CURRENT_BINARY_DIR}/fp8_moe_exports_nvfp4w/${geometry}" --output "${wire_package}"
        --cxx "${CMAKE_CXX_COMPILER}" --cuda-include "${CUTEAFD_FP8_MOE_CUDA_INCLUDE}"
        --cuda-libdir "$<TARGET_FILE_DIR:CUDA::cudart>" --runtime "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}"
      DEPENDS "${CUTEAFD_FP8_MOE_TOOL}" "${stamp}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
        ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS} ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
      COMMENT "Building exact FP8 expert package fp8-${geometry}-nvfp4w (spark, exact NVFP4 input)"
      VERBATIM)
    list(APPEND CUTEAFD_FP8_MOE_MANIFESTS "${wire_package}/manifest.json")
  endif()
  if(CUTEAFD_FP8_MOE_ROLE STREQUAL "spark" AND geometry IN_LIST CUTEAFD_FP8_MOE_BF16_FAMILIES AND NOT entry MATCHES ":nvfp4")
    set(bf16_package "${package}-bf16")
    add_custom_command(
      OUTPUT "${bf16_package}/manifest.json"
      COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
      COMMAND "${CMAKE_COMMAND}" -E rm -rf "${bf16_package}"
      COMMAND "${CMAKE_COMMAND}" -E env ${CUTEAFD_SPARKINFER_PYTHON_ENV}
        ${CUTEAFD_EXPORT_LAUNCHER} "${Python3_EXECUTABLE}" "${CUTEAFD_FP8_MOE_TOOL}" build
        --role spark --input bf16 --geometry "${geometry}" --capacities "${capacities}" ${exact_slices} ${requested_layouts}
        --build-dir "${CMAKE_CURRENT_BINARY_DIR}/fp8_moe_exports_bf16/${geometry}" --output "${bf16_package}"
        --cxx "${CMAKE_CXX_COMPILER}" --cuda-include "${CUTEAFD_FP8_MOE_CUDA_INCLUDE}"
        --cuda-libdir "$<TARGET_FILE_DIR:CUDA::cudart>" --runtime "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}"
      DEPENDS "${CUTEAFD_FP8_MOE_TOOL}" "${stamp}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
        ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS} ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
      COMMENT "Building exact FP8 expert package fp8-${geometry}-bf16 (spark, BF16 input)"
      VERBATIM)
    list(APPEND CUTEAFD_FP8_MOE_MANIFESTS "${bf16_package}/manifest.json")
  endif()
endforeach()
add_custom_target(cuteafd_fp8_moe_packages ALL DEPENDS ${CUTEAFD_FP8_MOE_MANIFESTS})
