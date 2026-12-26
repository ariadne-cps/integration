/***************************************************************************
 *            coordinated_integration_submodule.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file python/bindings/coordinated_integration_submodule.cpp
 *  @brief Native DP/MP accuracy and reconditioning transactions in Python.
 */

#include "integration/coordinated_integration_controller.hpp"
#include "integration/integrator_base.hpp"
#include "function/taylor_function.hpp"
#include "pybind11.hpp"

namespace py = pybind11;
using namespace Ariadne;

namespace {

template<class Raw, class Patch>
auto native_start_map(const std::optional<Patch>& map) {
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        return map;
    } else {
        using Native = std::conditional_t<std::is_same_v<Patch, ValidatedScalarMultivariateFunctionPatch>,
            ValidatedScalarMultivariateTaylorFunctionModel<Raw>, ValidatedVectorMultivariateTaylorFunctionModel<Raw>>;
        if (!map) return std::optional<Native>{};
        const auto* native = dynamic_cast<const Native*>(map->raw_pointer());
        if (!native) throw std::invalid_argument("Native reconditioning start representation is not retained");
        return std::optional<Native>(*native);
    }
}

// Bind the same configuration/evidence contract for both arithmetic families.
template<class Raw, class Controller>
void export_controller(py::module& module, const char* suffix) {
    using Targets = TypedCoordinatedAccuracyTargets<Raw>;
    using Local = TypedCoordinatedLocalAccuracyConfiguration<Raw>;
    using Config = TypedCoordinatedAccuracyConfiguration<Raw>;
    using Branch = TypedCoordinatedBranchCertificate<Raw>;
    using Summary = TypedCoordinatedAccuracyAttemptSummary<Raw>;
    using RC = TypedAdaptiveReconditioningConfiguration<Raw>;
    using Policy = TypedAdaptiveReconditioningPolicy<Raw>;
    using Auxiliary = TypedReconditioningAuxiliaryMap<Raw>;
    using Scalar = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    using Result = TypedReconditionedIntegrationStep<Raw>;
    const auto name = [suffix](const char* base) { return std::string(base) + suffix; };
    py::class_<Targets>(module, name("CoordinatedAccuracyTargets").c_str())
        .def(py::init([](std::optional<std::vector<Raw>> reach, std::optional<std::vector<Raw>> endpoint) {
            return Targets{reach, endpoint};
        }), py::arg("reach") = std::nullopt, py::arg("endpoint") = std::nullopt)
        .def_readwrite("reach", &Targets::reach)
        .def_readwrite("endpoint", &Targets::endpoint);
    py::class_<Local>(module, name("CoordinatedLocalAccuracyConfiguration").c_str())
        .def(py::init([](Raw maximum_error, unsigned retries, bool predict, std::optional<unsigned> divisor, bool recover) {
            return Local{maximum_error, retries, predict, divisor, recover};
        }), py::arg("maximum_error"), py::arg("retry_limit") = 2u, py::arg("predict") = true,
            py::arg("initial_sweep_divisor") = 1024u, py::arg("recover") = false)
        .def_readwrite("maximum_error", &Local::maximum_error)
        .def_readwrite("retry_limit", &Local::retry_limit)
        .def_readwrite("predict", &Local::predict)
        .def_readwrite("initial_sweep_divisor", &Local::initial_sweep_divisor)
        .def_readwrite("recover", &Local::recover);
    py::class_<Config>(module, name("CoordinatedAccuracyConfiguration").c_str())
        .def(py::init([](Targets targets, unsigned retries, bool predict,
            std::optional<CoordinatedDurationConfiguration> duration, std::optional<Local> local) {
            return Config{targets, retries, predict, duration, local};
        }), py::arg("targets") = Targets{}, py::arg("retry_limit") = 0u,
            py::arg("predict_thresholds") = false, py::arg("duration") = std::nullopt,
            py::arg("local") = std::nullopt)
        .def_readwrite("targets", &Config::targets)
        .def_readwrite("retry_limit", &Config::retry_limit)
        .def_readwrite("predict_thresholds", &Config::predict_thresholds)
        .def_readwrite("duration", &Config::duration)
        .def_readwrite("local", &Config::local)
        .def_readwrite("predict_compatible_affine", &Config::predict_compatible_affine)
        .def_readwrite("predict_affine_scalar", &Config::predict_affine_scalar);
    py::class_<Branch>(module, name("CoordinatedBranchCertificate").c_str())
        .def_readonly("physical_targets", &Branch::physical_targets)
        .def_readonly("certified_physical_errors", &Branch::certified_physical_errors)
        .def_readonly("complete", &Branch::complete);
    py::class_<Summary>(module, name("CoordinatedAccuracyAttemptSummary").c_str())
        .def_readonly("requested_duration", &Summary::requested_duration)
        .def_readonly("dispatched_duration", &Summary::dispatched_duration)
        .def_readonly("local_duration", &Summary::local_duration)
        .def_readonly("accepted", &Summary::accepted)
        .def_readonly("rejected_attempt_count", &Summary::rejected_attempt_count)
        .def_readonly("reaches", &Summary::reaches)
        .def_readonly("endpoint", &Summary::endpoint)
        .def_readonly("reach_input_approximation_errors", &Summary::reach_input_approximation_errors)
        .def_readonly("endpoint_input_approximation_errors", &Summary::endpoint_input_approximation_errors);
    py::class_<RC>(module, name("AdaptiveReconditioningConfiguration").c_str())
        .def(py::init([](Raw error, std::optional<SizeType> cap, bool enabled) {
            return RC{error, cap, enabled};
        }), py::arg("maximum_spacial_error"), py::arg("maximum_parameters") = std::nullopt, py::arg("enabled") = true)
        .def_readwrite("maximum_spacial_error", &RC::maximum_spacial_error)
        .def_readwrite("maximum_parameters", &RC::maximum_parameters)
        .def_readwrite("enabled", &RC::enabled);
    py::class_<Policy>(module, name("AdaptiveReconditioningPolicy").c_str())
        .def(py::init<RC>())
        .def("configuration", &Policy::configuration, py::return_value_policy::copy);
    py::class_<Auxiliary>(module, name("ReconditioningAuxiliaryMap").c_str())
        .def(py::init([](const Scalar& map, bool expose, std::optional<Raw> maximum) {
            return Auxiliary{map, expose, maximum};
        }), py::arg("map"), py::arg("expose_error") = false, py::arg("maximum_error") = std::nullopt)
        .def_readwrite("map", &Auxiliary::map)
        .def_readwrite("expose_error", &Auxiliary::expose_error)
        .def_readwrite("maximum_error", &Auxiliary::maximum_error);
    py::class_<Result>(module, name("ReconditionedIntegrationStep").c_str())
        .def_readonly("decision", &Result::decision)
        .def_readonly("step", &Result::step)
        .def_readonly("auxiliary", &Result::auxiliary)
        .def_property_readonly("initial_clock", [](const Result& result) { return native_start_map<Raw>(result.initial_clock); })
        .def_property_readonly("parameters", [](const Result& result) { return native_start_map<Raw>(result.parameters); })
        .def_property_readonly("initial_state", [](const Result& result) { return native_start_map<Raw>(result.initial_state); });
    auto controller = py::class_<Controller>(module, name("CoordinatedIntegrationController").c_str());
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        controller.def(py::init<Config, FloatMP>(), py::arg("configuration"), py::arg("native_limit"))
            .def("native_limit", &Controller::native_limit, py::return_value_policy::copy);
    } else {
        controller.def(py::init<Config>(), py::arg("configuration"));
    }
    controller.def(py::init<const Controller&>())
        .def("configuration", &Controller::configuration, py::return_value_policy::copy)
        .def("last_attempt_summary", &Controller::last_attempt_summary)
        .def("propose_maximum_duration", &Controller::propose_maximum_duration)
        .def("reset_history", &Controller::reset_history)
        .def("step", &Controller::step, py::arg("integrator"), py::arg("request"))
        .def("step_reconditioned", &Controller::step_reconditioned, py::arg("integrator"),
            py::arg("request"), py::arg("reconditioning"),
            py::arg("protected_axes") = std::vector<bool>{}, py::arg("auxiliary") = std::vector<Auxiliary>{});
}

} // namespace

Void export_coordinated_integration(py::module& module) {
    py::class_<CoordinatedDurationConfiguration>(module, "CoordinatedDurationConfiguration")
        .def(py::init([](const StepSizeType& cap, unsigned growth) {
            return CoordinatedDurationConfiguration{cap, growth};
        }), py::arg("cap"), py::arg("growth_interval") = 4u)
        .def_readwrite("cap", &CoordinatedDurationConfiguration::cap)
        .def_readwrite("growth_interval", &CoordinatedDurationConfiguration::growth_interval);
    py::enum_<ReconditioningDecisionStatus>(module, "ReconditioningDecisionStatus")
        .value("Disabled", ReconditioningDecisionStatus::Disabled)
        .value("NotRequired", ReconditioningDecisionStatus::NotRequired)
        .value("Ready", ReconditioningDecisionStatus::Ready)
        .value("ParameterLimitBlocked", ReconditioningDecisionStatus::ParameterLimitBlocked);
    py::class_<ReconditioningPlan>(module, "ReconditioningPlan")
        .def("source_domain", &ReconditioningPlan::source_domain, py::return_value_policy::copy)
        .def("target_domain", &ReconditioningPlan::target_domain)
        .def("retained_axes", &ReconditioningPlan::retained_axes, py::return_value_policy::copy)
        .def("error_axes", &ReconditioningPlan::error_axes);
    py::class_<ReconditioningDecision>(module, "ReconditioningDecision")
        .def_readonly("status", &ReconditioningDecision::status)
        .def_readonly("spatial_pressure", &ReconditioningDecision::spatial_pressure)
        .def_readonly("parameter_pressure", &ReconditioningDecision::parameter_pressure)
        .def_readonly("auxiliary_pressure", &ReconditioningDecision::auxiliary_pressure)
        .def_readonly("plan", &ReconditioningDecision::plan)
        .def_readonly("state_error_axes", &ReconditioningDecision::state_error_axes)
        .def_readonly("state_error_slots", &ReconditioningDecision::state_error_slots)
        .def_readonly("auxiliary_error_slots", &ReconditioningDecision::auxiliary_error_slots);
    export_controller<FloatDP, CoordinatedIntegrationController>(module, "");
    export_controller<FloatMP, CoordinatedIntegrationControllerMP>(module, "MP");
}
