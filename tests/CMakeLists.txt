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
