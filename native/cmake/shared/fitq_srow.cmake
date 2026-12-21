# A native package defaults to FP32 when built independently. The WIP
# planner supplies the stored width for both published and new checkpoints.
if(NOT DEFINED CUTEAFD_FITQ_SROW_BYTES AND (CUTEAFD_EXPERT_FAMILIES MATCHES ":exl3-k(q|4q|fq)[0-9kpfq]+-fitq($|;)" OR CUTEAFD_ENABLE_MUSE_GLIMMER_AOT))
  set(CUTEAFD_FITQ_SROW_BYTES 4)
endif()
if(DEFINED CUTEAFD_FITQ_SROW_BYTES AND NOT CUTEAFD_FITQ_SROW_BYTES MATCHES "^[24]$")
  message(FATAL_ERROR "CUTEAFD_FITQ_SROW_BYTES must be 2 or 4")
endif()
if(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT AND NOT CUTEAFD_FITQ_SROW_BYTES STREQUAL "4")
  message(FATAL_ERROR
    "CUTEAFD_ENABLE_MUSE_GLIMMER_AOT requires CUTEAFD_FITQ_SROW_BYTES=4 (FITQ 2.0 FP32 row scales), got '${CUTEAFD_FITQ_SROW_BYTES}'")
endif()
