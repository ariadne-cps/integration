include(CTest)

set(UNIT_TESTS
    test_bounder
    test_exponential_bounder
    test_integrator
    test_runge_kutta_integrator
    test_inclusion_integrator
    test_selected_inclusion_integrator
    test_multifunction_integrator
    test_validated_integration_step
    test_validated_step_integrator
    test_symbolic_flow_step
    test_coordinated_integration_controller
    test_parameter_partition
    test_native_parameter_step
    test_affine_exponential_step
    test_exponential_series_integrator
    test_posterior_correction
    test_posterior_taylor_integrator
    test_preconditioned_integrator
    test_integrator_configuration
    test_flow_composition_profile
    test_fixed_order_graded_integrator
    test_integrator_adaptive
    test_polynomial_procedure
)

foreach(TEST ${UNIT_TESTS})
    add_executable(${TEST} ${TEST}.cpp)
    target_link_libraries(${TEST} PRIVATE ariadne-integration integration ariadne-testing)
    add_test(NAME ${TEST} COMMAND $<TARGET_FILE:${TEST}> --concise --logtonull)
    set_property(TEST ${TEST} PROPERTY LABELS "integration")
endforeach()

add_custom_target(tests)
add_dependencies(tests ${UNIT_TESTS})

# Compile each module header as the first and only include in a separate
# translation unit. A second include also exercises its inclusion guard.
# This is an opt-in compile-only audit: never add these objects to the library.
file(GLOB_RECURSE _integration_audit_headers
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/.."
    CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../include/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/*.hpp"
)
list(SORT _integration_audit_headers)
set(_integration_audit_sources)
foreach(_header IN LISTS _integration_audit_headers)
    string(REPLACE "/" "_" _stem "${_header}")
    set(_source "${CMAKE_CURRENT_BINARY_DIR}/header_checks/${_stem}.cpp")
    file(GENERATE OUTPUT "${_source}"
        CONTENT "#include \"${_header}\"\n#include \"${_header}\"\n")
    set_source_files_properties("${_source}" PROPERTIES GENERATED TRUE)
    list(APPEND _integration_audit_sources "${_source}")
endforeach()

add_library(integration_header_checks OBJECT EXCLUDE_FROM_ALL ${_integration_audit_sources})
target_include_directories(integration_header_checks PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(integration_header_checks PRIVATE ariadne-integration integration)
set_target_properties(integration_header_checks PROPERTIES
    UNITY_BUILD OFF
    DISABLE_PRECOMPILE_HEADERS ON
)
