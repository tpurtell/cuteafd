# The verified coordinator pin must supply the complete selector. Fail at
# configure time before scheduling any exports for an unsupported revision.
if(NOT EXISTS "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/attention/dsa_indexer/_v41_top512.py")
  message(FATAL_ERROR "CUTEAFD_V41_PREFILL_TOP512 requires a verified SparkInfer pin with _v41_top512")
endif()
set(selection_dir "${CMAKE_CURRENT_BINARY_DIR}/v41_selection")
set(selection_exporter "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/export_b12x_v41_selection_aot.py")
set(selection_objects)
set(selection_outputs "${selection_dir}/v41_selection.json")
foreach(mode IN ITEMS tile carry source follower)
  list(APPEND selection_objects "${selection_dir}/v41_select_${mode}.o")
  list(APPEND selection_outputs "${selection_dir}/v41_select_${mode}.h")
endforeach()
add_custom_command(
  OUTPUT ${selection_outputs} ${selection_objects}
  COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
  COMMAND "${CMAKE_COMMAND}" -E env ${CUTEAFD_SPARKINFER_PYTHON_ENV}
    ${CUTEAFD_EXPORT_LAUNCHER} "${Python3_EXECUTABLE}" "${selection_exporter}"
    --output-dir "${selection_dir}"
  DEPENDS "${selection_exporter}" ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS} ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
  VERBATIM)
add_custom_target(cuteafd_v41_selection_export DEPENDS ${selection_outputs} ${selection_objects})
add_dependencies(cuteafd_v41_selection_export cuteafd_verify_sparkinfer_source)
set_source_files_properties(${selection_objects} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_dependencies(cuteafd_native cuteafd_v41_selection_export)
target_sources(cuteafd_native PRIVATE families/deepseek_v41/src/v41_selection.cc ${selection_objects})
target_include_directories(cuteafd_native PRIVATE "${selection_dir}")

# Bind CuTe's mutable launch symbols locally in each host-ISA variant.
# Keep the existing native exports, including the five selection ABI calls.
file(GENERATE OUTPUT "${selection_dir}/selection.version"
  CONTENT "{ local: _mlir_cuteafd_v41_select_*; cuteafd_v41_select_*; };\n")
set_property(SOURCE families/deepseek_v41/src/v41_selection.cc APPEND PROPERTY
  OBJECT_DEPENDS "${selection_dir}/selection.version")
target_link_options(cuteafd_native PRIVATE "-Wl,--version-script=${selection_dir}/selection.version" "-Wl,-z,defs")
