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
    test_carried_path_diagnostics
    test_application_continuation
    test_parameter_partition
    test_numerical_bounding
    test_posterior_exponential_evidence
    test_numerical_request
    test_picard_evidence
    test_series_evidence
    test_step_orchestration
    test_composition_accuracy
    test_partition_continuation
    test_conditioned_continuation
    test_output_compression
    test_symbolic_continuation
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

# Bound every Integration C++ test process, including coverage and sanitizer
# builds. A timeout is a failure, never a skipped or passing test.
set(INTEGRATION_TEST_TIMEOUT_SECONDS 120 CACHE STRING "Timeout per Integration C++ test process (seconds)")
if(NOT INTEGRATION_TEST_TIMEOUT_SECONDS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "INTEGRATION_TEST_TIMEOUT_SECONDS must be a positive integer")
endif()

# Named internal cases and suite labels; default CTest registration is per suite.
set(test_coordinated_integration_controller_case_macro COORDINATED_CONTROLLER_CASE)
set(test_coordinated_integration_controller_case_manifest coordinated_integration_controller_cases.inc)
set(test_coordinated_integration_controller_case_label coordinated-controller)
set(test_coordinated_integration_controller_case_grouped TRUE)
set(test_carried_path_diagnostics_case_macro CARRIED_PATH_DIAGNOSTICS_CASE)
set(test_carried_path_diagnostics_case_manifest carried_path_diagnostics_cases.inc)
set(test_carried_path_diagnostics_case_label carried-path-diagnostics)
set(test_application_continuation_case_macro APPLICATION_CONTINUATION_CASE)
set(test_application_continuation_case_manifest application_continuation_cases.inc)
set(test_application_continuation_case_label application-continuation)
set(test_application_continuation_case_grouped TRUE)
set(test_numerical_bounding_case_macro NUMERICAL_BOUNDING_CASE)
set(test_numerical_bounding_case_manifest numerical_bounding_cases.inc)
set(test_numerical_bounding_case_label numerical-bounding)
set(test_posterior_exponential_evidence_case_macro POSTERIOR_EXPONENTIAL_EVIDENCE_CASE)
set(test_posterior_exponential_evidence_case_manifest posterior_exponential_evidence_cases.inc)
set(test_posterior_exponential_evidence_case_label posterior-exponential-evidence)
set(test_numerical_request_case_macro NUMERICAL_REQUEST_CASE)
set(test_numerical_request_case_manifest numerical_request_cases.inc)
set(test_numerical_request_case_label numerical-request)
set(test_picard_evidence_case_macro PICARD_EVIDENCE_CASE)
set(test_picard_evidence_case_manifest picard_evidence_cases.inc)
set(test_picard_evidence_case_label picard-evidence)
set(test_series_evidence_case_macro SERIES_EVIDENCE_CASE)
set(test_series_evidence_case_manifest series_evidence_cases.inc)
set(test_series_evidence_case_label series-evidence)
set(test_step_orchestration_case_macro STEP_ORCHESTRATION_CASE)
set(test_step_orchestration_case_manifest step_orchestration_cases.inc)
set(test_step_orchestration_case_label step-orchestration)
set(test_composition_accuracy_case_macro COMPOSITION_ACCURACY_CASE)
set(test_composition_accuracy_case_manifest composition_accuracy_cases.inc)
set(test_composition_accuracy_case_label composition-accuracy)
set(test_partition_continuation_case_macro PARTITION_CONTINUATION_CASE)
set(test_partition_continuation_case_manifest partition_continuation_cases.inc)
set(test_partition_continuation_case_label partition-continuation)
set(test_conditioned_continuation_case_macro CONDITIONED_CONTINUATION_CASE)
set(test_conditioned_continuation_case_manifest conditioned_continuation_cases.inc)
set(test_conditioned_continuation_case_label conditioned-continuation)
set(test_output_compression_case_macro OUTPUT_COMPRESSION_CASE)
set(test_output_compression_case_manifest output_compression_cases.inc)
set(test_output_compression_case_label output-compression)
set(test_symbolic_continuation_case_macro SYMBOLIC_CONTINUATION_CASE)
set(test_symbolic_continuation_case_manifest symbolic_continuation_cases.inc)
set(test_symbolic_continuation_case_label symbolic-continuation)

foreach(TEST ${UNIT_TESTS})
    add_executable(${TEST} ${TEST}.cpp)
    target_link_libraries(${TEST} PRIVATE ariadne-integration integration ariadne-testing)
    set(_labels integration)
    set(_groups)
    if(DEFINED ${TEST}_case_macro)
        # Validate the same manifest that the executable uses to register cases.
        set(_manifest "${CMAKE_CURRENT_SOURCE_DIR}/${${TEST}_case_manifest}")
        set(_case_macro "${${TEST}_case_macro}")
        list(APPEND _labels "${${TEST}_case_label}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_manifest}")
        file(STRINGS "${_manifest}" _entries)
        set(_cases)
        foreach(_entry IN LISTS _entries)
            if(DEFINED ${TEST}_case_grouped)
                if(NOT _entry MATCHES "^${_case_macro}\\(([a-z][a-z0-9_]*), (test_[A-Za-z0-9_]+)\\)$")
                    message(FATAL_ERROR "Invalid ${TEST} grouped test registration: ${_entry}")
                endif()
                set(_group "${CMAKE_MATCH_1}")
                set(_case "${CMAKE_MATCH_2}")
                if(NOT _group IN_LIST _groups)
                    list(APPEND _groups "${_group}")
                endif()
            else()
                if(NOT _entry MATCHES "^${_case_macro}\\((test_[A-Za-z0-9_]+)\\)$")
                    message(FATAL_ERROR "Invalid ${TEST} test registration: ${_entry}")
                endif()
                set(_case "${CMAKE_MATCH_1}")
            endif()
            if(_case IN_LIST _cases)
                message(FATAL_ERROR "Duplicate ${TEST} test registration: ${_case}")
            endif()
            list(APPEND _cases "${_case}")
        endforeach()
        if(NOT _cases)
            message(FATAL_ERROR "No ${TEST} test cases registered")
        endif()
    endif()
    if(_groups)
        # Heavy suites may use responsibility-based groups instead of individual cases.
        foreach(_group IN LISTS _groups)
            set(_name "${TEST}.${_group}")
            add_test(NAME "${_name}" COMMAND $<TARGET_FILE:${TEST}> --group "${_group}" --concise --logtonull)
            set_tests_properties("${_name}" PROPERTIES
                LABELS "${_labels}"
                TIMEOUT "${INTEGRATION_TEST_TIMEOUT_SECONDS}")
        endforeach()
    else()
        add_test(NAME ${TEST} COMMAND $<TARGET_FILE:${TEST}> --concise --logtonull)
        set_tests_properties(${TEST} PROPERTIES
            LABELS "${_labels}"
            TIMEOUT "${INTEGRATION_TEST_TIMEOUT_SECONDS}")
    endif()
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
