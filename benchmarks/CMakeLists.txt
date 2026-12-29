set(INTEGRATION_BENCHMARKS
    benchmark_integrators_maximum_step
    benchmark_integrators_single_step
    benchmark_picard_native_precision
    benchmark_graded_picard_replay
    benchmark_taylor_composition_evidence
    benchmark_budgeted_composition_evidence
    benchmark_affine_evidence_trajectory
    benchmark_picard_refinement_measurement
    benchmark_p8_integrators
    benchmark_euler_bounding
    benchmark_p3_integrators
    benchmark_symbolic_flow_step
    benchmark_affine_exponential_step
    benchmark_posterior_integrators
    benchmark_robe25
    benchmark_CVDP
    benchmark_LALO20
    benchmark_cvdp23
    benchmark_spre22
)

# Benchmarking is an interface-only client dependency. The standalone
# Integration library bundles its production object targets, but not
# Logging objects introduced specifically by Benchmarking.
get_target_property(_benchmark_objects logging ARIADNE_PROJECT_OBJECT_TARGETS)
get_target_property(_integration_objects integration ARIADNE_PROJECT_OBJECT_TARGETS)
if(NOT _benchmark_objects OR NOT _integration_objects)
    message(FATAL_ERROR "Missing Integration/Logging object target registration")
endif()
foreach(_object IN LISTS _integration_objects)
    list(REMOVE_ITEM _benchmark_objects "${_object}")
endforeach()

foreach(BENCHMARK IN LISTS INTEGRATION_BENCHMARKS)
    add_executable(${BENCHMARK} ${BENCHMARK}.cpp)
    target_link_libraries(${BENCHMARK} PRIVATE
        ariadne-integration integration ariadne-benchmarking)
    foreach(_object IN LISTS _benchmark_objects)
        target_sources(${BENCHMARK} PRIVATE $<TARGET_OBJECTS:${_object}>)
    endforeach()
endforeach()

add_dependencies(benchmarks ${INTEGRATION_BENCHMARKS})
