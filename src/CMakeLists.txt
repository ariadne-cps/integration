add_library(INTEGRATION_SRC OBJECT
    integrator_types.cpp
    integrator_base.cpp
    single_flow_integrator.cpp
    preconditioning.cpp
    series_flow_evidence.cpp
    native_graded_procedure.cpp
    native_flow_chart.cpp
    taylor_series_integrator.cpp
    graded_taylor_series_integrator.cpp
    taylor_series_bounder_integrator.cpp
    taylor_picard_integrator.cpp
    graded_taylor_picard_integrator.cpp
    validated_integration_step.cpp
    integration_step_adapters.cpp
    validated_integration_request.cpp
    validated_step_integrator.cpp
    affine_step_integrator.cpp
    validated_numerical_step.cpp
    symbolic_flow_step.cpp
    coordinated_integration_controller.cpp
    parameter_partition.cpp
    directional_flow_step.cpp
    affine_exponential_step.cpp
    exponential_series_integrator.cpp
    posterior_taylor_integrator.cpp
    multifunction_integrator.cpp
    selected_inclusion_integrator.cpp
    inclusion_integrator.cpp
    bounder.cpp
    exponential_bounder.cpp
    integrator_interface.cpp
    runge_kutta_integrator.cpp
)

target_include_directories(INTEGRATION_SRC PRIVATE
    "${PROJECT_SOURCE_DIR}/include/integration"
)
