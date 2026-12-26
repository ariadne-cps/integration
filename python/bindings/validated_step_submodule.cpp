/***************************************************************************
 *            validated_step_submodule.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/*
 *  This file is part of Ariadne Integration.
 *
 *  Ariadne Integration is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Integration is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file python/bindings/validated_step_submodule.cpp
 *  @brief Python access to the common validated numerical step contract.
 */

#include "function/taylor_function.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/preconditioning.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"
#include "pybind11.hpp"

using namespace Ariadne;

namespace {

std::vector<ValidatedVectorMultivariateFunctionPatch> python_patches(
    const List<ValidatedVectorMultivariateFunctionPatch>& patches) {
    return {patches.begin(), patches.end()};
}

// Concrete MP Taylor bridges in Function do not inherit the Python
// type-erased patch classes. Copy the native representation explicitly.
template<class Native, class Patch>
Native native_patch_copy(const Patch& patch) {
    const auto* native = dynamic_cast<const Native*>(patch.raw_pointer());
    if (native == nullptr)
        throw std::invalid_argument("Requested native MP Taylor representation is not retained");
    return *native;
}

using MPVector = ValidatedVectorMultivariateTaylorFunctionModelMP;
using MPScalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
using MPDirectional = TypedDirectionalContinuation<FloatMP>;
using MPSymbolicStep = TypedSymbolicTaylorFlowStep<FloatMP>;
using MPSymbolicState = SymbolicRemainderPolicy::Function<FloatMP>;

std::vector<MPVector> python_mp_patches(const List<ValidatedVectorMultivariateFunctionPatch>& patches) {
    std::vector<MPVector> result;
    result.reserve(patches.size());
    for (const auto& patch : patches) result.push_back(native_patch_copy<MPVector>(patch));
    return result;
}

} // namespace

Void export_validated_steps(pybind11::module& module) {
    namespace py = pybind11;

    py::class_<DirectionalContinuation>(module, "DirectionalContinuation")
        .def_property_readonly("direction", [](const DirectionalContinuation& data) { return data.direction; })
        .def_readonly("dynamically_selected", &DirectionalContinuation::dynamically_selected)
        .def_property_readonly("reach_models", [](const DirectionalContinuation& data) {
            return std::vector<ValidatedScalarMultivariateFunctionPatch>(
                data.reach_models.begin(), data.reach_models.end());
        })
        .def_property_readonly("evolve_model", [](const DirectionalContinuation& data) { return data.evolve_model; });

    py::class_<MPDirectional>(module, "DirectionalContinuationMP")
        .def_readonly("direction", &MPDirectional::direction)
        .def_readonly("dynamically_selected", &MPDirectional::dynamically_selected)
        .def_property_readonly("reach_models", [](const MPDirectional& data) {
            std::vector<MPScalar> result;
            for (const auto& patch : data.reach_models) result.push_back(native_patch_copy<MPScalar>(patch));
            return result;
        })
        .def_property_readonly("evolve_model", [](const MPDirectional& data) {
            return native_patch_copy<MPScalar>(data.evolve_model);
        });
    py::class_<MPSymbolicStep>(module, "SymbolicTaylorFlowStepMP")
        .def("reach_models", [](const MPSymbolicStep& step) {
            const auto& maps = step.reach_models();
            return std::vector<MPSymbolicState>(maps.begin(), maps.end());
        })
        .def("reach_sections", [](const MPSymbolicStep& step, const StepSizeType& time) {
            const auto maps = step.reach_sections(time);
            return std::vector<MPSymbolicState>(maps.begin(), maps.end());
        })
        .def("evolve_model", &MPSymbolicStep::evolve_model, py::return_value_policy::copy);

    py::class_<SymbolicTaylorFlowStep>(module, "SymbolicTaylorFlowStep")
        .def("reach_models", &SymbolicTaylorFlowStep::reach_models, py::return_value_policy::copy)
        .def("reach_sections", &SymbolicTaylorFlowStep::reach_sections)
        .def("evolve_model", &SymbolicTaylorFlowStep::evolve_model, py::return_value_policy::copy);

    using MPSymbolicFrame = TypedSymbolicPreconditionedMapping<FloatMP>;
    py::class_<SymbolicPreconditionedMapping>(module, "SymbolicPreconditionedMapping")
        .def_readonly("local", &SymbolicPreconditionedMapping::local)
        .def_readonly("physical_policy", &SymbolicPreconditionedMapping::physical_policy);
    py::class_<MPSymbolicFrame>(module, "SymbolicPreconditionedMappingMP")
        .def_readonly("local", &MPSymbolicFrame::local)
        .def_readonly("physical_policy", &MPSymbolicFrame::physical_policy);
    py::class_<PreconditionedState>(module, "PreconditionedState")
        .def("uses_native_mp", &PreconditionedState::uses_native_mp)
        .def("centre", &PreconditionedState::centre, py::return_value_policy::copy)
        .def("linear_map", &PreconditionedState::linear_map, py::return_value_policy::copy)
        .def("native_centre_mp", &PreconditionedState::native_centre<FloatMP>, py::return_value_policy::copy)
        .def("native_linear_map_mp", &PreconditionedState::native_linear_map<FloatMP>, py::return_value_policy::copy)
        .def("local_domain", &PreconditionedState::local_domain, py::return_value_policy::copy)
        .def("parameter_domain", &PreconditionedState::parameter_domain)
        .def("normalised_mapping", &PreconditionedState::normalised_mapping, py::return_value_policy::copy)
        .def("physical_mapping", &PreconditionedState::physical_mapping, py::return_value_policy::copy)
        .def("has_physical_mapping", &PreconditionedState::has_physical_mapping)
        .def("native_normalised_mapping_mp", [](const PreconditionedState& state) {
            return native_patch_copy<MPVector>(state.normalised_mapping());
        })
        .def("native_physical_mapping_mp", [](const PreconditionedState& state) {
            return native_patch_copy<MPVector>(state.physical_mapping());
        })
        .def("has_symbolic_mapping", &PreconditionedState::has_symbolic_mapping)
        .def("symbolic_mapping", &PreconditionedState::symbolic_mapping, py::return_value_policy::reference_internal)
        .def("native_symbolic_mapping_mp", &PreconditionedState::native_symbolic_mapping<FloatMP>,
            py::return_value_policy::reference_internal);
    py::class_<AffineContinuation>(module, "AffineContinuation")
        .def_property_readonly("strategy", [](const AffineContinuation& data) { return data.strategy; })
        .def_property_readonly("state", [](const AffineContinuation& data) { return data.state; });

    py::class_<ValidatedIntegrationStep>(module, "ValidatedIntegrationStep")
        .def("time_step", &ValidatedIntegrationStep::time_step, py::return_value_policy::copy)
        .def("initial_time", &ValidatedIntegrationStep::initial_time, py::return_value_policy::copy)
        .def("final_time", &ValidatedIntegrationStep::final_time)
        .def("has_explicit_time", &ValidatedIntegrationStep::has_explicit_time)
        .def("constant_parameter_domain", &ValidatedIntegrationStep::constant_parameter_domain, py::return_value_policy::copy)
        .def("reach", &ValidatedIntegrationStep::reach, py::return_value_policy::copy)
        .def("evolve", &ValidatedIntegrationStep::evolve, py::return_value_policy::copy)
        .def("native_precision", &ValidatedIntegrationStep::native_precision)
        .def("native_reach_dp", &ValidatedIntegrationStep::native_reach<FloatDP>, py::return_value_policy::copy)
        .def("native_evolve_dp", &ValidatedIntegrationStep::native_evolve<FloatDP>, py::return_value_policy::copy)
        .def("native_reach_mp", &ValidatedIntegrationStep::native_reach<FloatMP>, py::return_value_policy::copy)
        .def("native_evolve_mp", &ValidatedIntegrationStep::native_evolve<FloatMP>, py::return_value_policy::copy)
        .def("native_reach_models_mp", [](const ValidatedIntegrationStep& step) {
            return python_mp_patches(step.reach_models());
        })
        .def("native_reach_sections_mp", [](const ValidatedIntegrationStep& step, const StepSizeType& time) {
            return python_mp_patches(step.reach_sections(time));
        })
        .def("native_evolve_model_mp", [](const ValidatedIntegrationStep& step) {
            return native_patch_copy<MPVector>(step.evolve_model());
        })
        .def("native_directional_continuations_mp", [](const ValidatedIntegrationStep& step) {
            const auto& certificates = step.native_directional_continuations<FloatMP>();
            return std::vector<MPDirectional>(certificates.begin(), certificates.end());
        })
        .def("has_symbolic_continuation", &ValidatedIntegrationStep::has_symbolic_continuation)
        .def("native_symbolic_continuation_mp", &ValidatedIntegrationStep::native_symbolic_continuation<FloatMP>,
            py::return_value_policy::reference_internal)
        .def("endpoint_clock_map", [](const ValidatedIntegrationStep& step, const MPScalar& clock) {
            return native_patch_copy<MPScalar>(step.endpoint_clock_map(ValidatedScalarMultivariateFunctionPatch(clock)));
        })
        .def("reach_clock_map", [](const ValidatedIntegrationStep& step, SizeType slab, const MPScalar& clock) {
            return native_patch_copy<MPScalar>(step.reach_clock_map(slab, ValidatedScalarMultivariateFunctionPatch(clock)));
        })
        .def("lift_map_to_endpoint_domain", [](const ValidatedIntegrationStep& step, const MPVector& map) {
            return native_patch_copy<MPVector>(step.lift_map_to_endpoint_domain(ValidatedVectorMultivariateFunctionPatch(map)));
        })
        .def("lift_map_to_endpoint_domain", [](const ValidatedIntegrationStep& step, const MPScalar& map) {
            return native_patch_copy<MPScalar>(step.lift_map_to_endpoint_domain(ValidatedScalarMultivariateFunctionPatch(map)));
        })
        .def("lift_map_to_reach_domain", [](const ValidatedIntegrationStep& step, SizeType slab, const MPScalar& map) {
            return native_patch_copy<MPScalar>(step.lift_map_to_reach_domain(slab, ValidatedScalarMultivariateFunctionPatch(map)));
        })
        .def("lift_map_to_reach_domain", [](const ValidatedIntegrationStep& step, SizeType slab, const MPVector& map) {
            return native_patch_copy<MPVector>(step.lift_map_to_reach_domain(slab, ValidatedVectorMultivariateFunctionPatch(map)));
        })
        .def("lift_map_to_reach_parameter_domain", [](const ValidatedIntegrationStep& step, SizeType slab, const MPScalar& map) {
            return native_patch_copy<MPScalar>(step.lift_map_to_reach_parameter_domain(slab, ValidatedScalarMultivariateFunctionPatch(map)));
        })
        .def("lift_map_to_reach_parameter_domain", [](const ValidatedIntegrationStep& step, SizeType slab, const MPVector& map) {
            return native_patch_copy<MPVector>(step.lift_map_to_reach_parameter_domain(slab, ValidatedVectorMultivariateFunctionPatch(map)));
        })
        .def("has_reach_models", &ValidatedIntegrationStep::has_reach_models)
        .def("reach_models", [](const ValidatedIntegrationStep& step) { return python_patches(step.reach_models()); })
        .def("reach_time_index", &ValidatedIntegrationStep::reach_time_index)
        .def("reach_time_offset", &ValidatedIntegrationStep::reach_time_offset, py::return_value_policy::copy)
        .def("reach_sections", [](const ValidatedIntegrationStep& step, const StepSizeType& time) {
            return python_patches(step.reach_sections(time));
        })
        .def("has_affine_continuation", &ValidatedIntegrationStep::has_affine_continuation)
        .def("affine_continuation", &ValidatedIntegrationStep::affine_continuation, py::return_value_policy::reference_internal)
        .def("directional_continuations", [](const ValidatedIntegrationStep& step) {
            const auto& certificates = step.directional_continuations();
            return std::vector<DirectionalContinuation>(certificates.begin(), certificates.end());
        })
        .def("symbolic_continuation", &ValidatedIntegrationStep::symbolic_continuation, py::return_value_policy::reference_internal)
        .def("has_evolve_model", &ValidatedIntegrationStep::has_evolve_model)
        .def("evolve_model", &ValidatedIntegrationStep::evolve_model, py::return_value_policy::copy);

    py::class_<ValidatedBoxMultifunctionInterface>(module, "ValidatedBoxMultifunctionInterface")
        .def("argument_size", &ValidatedBoxMultifunctionInterface::argument_size)
        .def("result_size", &ValidatedBoxMultifunctionInterface::result_size)
        .def("domain", &ValidatedBoxMultifunctionInterface::domain)
        .def("evaluate", &ValidatedBoxMultifunctionInterface::evaluate);
    py::class_<ValidatedTimedBoxMultifunctionInterface>(module, "ValidatedTimedBoxMultifunctionInterface")
        .def("argument_size", &ValidatedTimedBoxMultifunctionInterface::argument_size)
        .def("result_size", &ValidatedTimedBoxMultifunctionInterface::result_size)
        .def("domain", &ValidatedTimedBoxMultifunctionInterface::domain)
        .def("time_domain", &ValidatedTimedBoxMultifunctionInterface::time_domain)
        .def("parameter_domain", &ValidatedTimedBoxMultifunctionInterface::parameter_domain)
        .def("evaluate", &ValidatedTimedBoxMultifunctionInterface::evaluate);
    py::class_<ValidatedInputFieldBoxAdapterDP, ValidatedBoxMultifunctionInterface>(module, "ValidatedInputFieldBoxAdapterDP")
        .def(py::init<const EffectiveVectorMultivariateFunction&, const BoxDomainType&, const BoxDomainType&>(),
             py::arg("field"), py::arg("inputs"), py::arg("states"));
    py::class_<ValidatedTimedInputFieldBoxAdapterDP, ValidatedTimedBoxMultifunctionInterface>(module, "ValidatedTimedInputFieldBoxAdapterDP")
        .def(py::init<const EffectiveVectorMultivariateFunction&, const BoxDomainType&, const IntervalDomainType&, const BoxDomainType&, const BoxDomainType&>(),
             py::arg("field"), py::arg("states"), py::arg("time"), py::arg("parameters"), py::arg("inputs"));

    py::class_<ValidatedIntegrationRequest> request_class(module, "ValidatedIntegrationRequest");
    request_class
        .def(py::init<const ValidatedVectorMultivariateFunction&, const ExactBoxType&, const StepSizeType&, const UpperBoxType&, const StepSizeType&>(),
             py::arg("field"), py::arg("initial"), py::arg("time_step"), py::arg("bounding_box"), py::arg("initial_time") = StepSizeType(0u))
        .def(py::init<const ValidatedVectorMultivariateFunction&, const ExactBoxType&, const StepSizeType&, const StepSizeType&, const ExactBoxType&, const UpperBoxType&>())
        .def(py::init<const ValidatedVectorMultivariateFunction&, const SymbolicTaylorState&, const StepSizeType&, const UpperBoxType&, const StepSizeType&>(),
             py::arg("field"), py::arg("initial"), py::arg("time_step"), py::arg("bounding_box"), py::arg("initial_time") = StepSizeType(0u))
        .def(py::init<const ValidatedVectorMultivariateFunction&, const SymbolicTaylorState&, const StepSizeType&, const StepSizeType&, const ExactBoxType&, const UpperBoxType&>(),
             py::arg("field"), py::arg("initial"), py::arg("initial_time"), py::arg("time_step"), py::arg("constant_parameters"), py::arg("bounding_box"))
        .def(py::init<const ValidatedVectorMultivariateFunction&, const ValidatedIntegrationStep&, const StepSizeType&, const UpperBoxType&>())
        // Keep the Python field alive as long as this borrowing request.
        .def(py::init<const ValidatedBoxMultifunctionInterface&, const ExactBoxType&, const StepSizeType&, const UpperBoxType&, const StepSizeType&>(),
             py::arg("field"), py::arg("initial"), py::arg("time_step"), py::arg("bounding_box"),
             py::arg("initial_time") = StepSizeType(0u), py::keep_alive<1, 2>())
        .def(py::init<const ValidatedBoxMultifunctionInterface&, const ValidatedIntegrationStep&, const StepSizeType&, const UpperBoxType&>(), py::keep_alive<1, 2>())
        .def(py::init<const ValidatedTimedBoxMultifunctionInterface&, const ExactBoxType&, const StepSizeType&, const StepSizeType&, const ExactBoxType&, const UpperBoxType&>(), py::keep_alive<1, 2>())
        .def(py::init<const ValidatedTimedBoxMultifunctionInterface&, const ValidatedIntegrationStep&, const StepSizeType&, const UpperBoxType&>(), py::keep_alive<1, 2>())
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial, const StepSizeType& maximum, const StepSizeType& origin) { return ValidatedIntegrationRequest(field, initial, suggest(maximum), origin); }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time") = StepSizeType(0u))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const ValidatedVectorMultivariateFunctionPatch& initial, const StepSizeType& maximum, const StepSizeType& origin) { return ValidatedIntegrationRequest(field, initial, suggest(maximum), origin); }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time") = StepSizeType(0u))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial, const StepSizeType& maximum, const StepSizeType& origin) { return ValidatedIntegrationRequest(field, initial, suggest(maximum), origin); }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time") = StepSizeType(0u))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial, const StepSizeType& maximum, const StepSizeType& origin, const ExactBoxType& parameters) { return ValidatedIntegrationRequest(field, initial, origin, suggest(maximum), parameters); }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time"), py::arg("constant_parameters"))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const ValidatedVectorMultivariateFunctionPatch& initial, const StepSizeType& maximum, const StepSizeType& origin, const ExactBoxType& parameters) { return ValidatedIntegrationRequest(field, initial, origin, suggest(maximum), parameters); }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time"), py::arg("constant_parameters"))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial, const StepSizeType& maximum, const StepSizeType& origin, const ExactBoxType& parameters) { return ValidatedIntegrationRequest(field, initial, origin, suggest(maximum), parameters); }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time"), py::arg("constant_parameters"))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const ValidatedIntegrationStep& previous, const StepSizeType& maximum) { return ValidatedIntegrationRequest(field, previous, suggest(maximum)); }, py::arg("field"), py::arg("previous"), py::arg("maximum_step"))
        .def_static("with_conditioning", [](const ValidatedVectorMultivariateFunction& field, const ValidatedVectorMultivariateFunctionPatch& initial, const ValidatedScalarMultivariateFunctionPatch& clock, const ValidatedVectorMultivariateFunctionPatch& parameters, const StepSizeType& maximum) { return ValidatedIntegrationRequest::with_conditioning(field, initial, clock, parameters, suggest(maximum)); }, py::arg("field"), py::arg("initial"), py::arg("clock"), py::arg("parameters"), py::arg("maximum_step"))
        .def_static("with_conditioning", [](const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial, const ValidatedScalarMultivariateFunctionPatch& clock, const ValidatedVectorMultivariateFunctionPatch& parameters, const StepSizeType& maximum) { return ValidatedIntegrationRequest::with_conditioning(field, initial, clock, parameters, suggest(maximum)); }, py::arg("field"), py::arg("initial"), py::arg("clock"), py::arg("parameters"), py::arg("maximum_step"))
        .def_static("with_conditioning", [](const ValidatedVectorMultivariateFunction& field, const ValidatedIntegrationStep& previous, const ValidatedScalarMultivariateFunctionPatch& clock, const ValidatedVectorMultivariateFunctionPatch& parameters, const StepSizeType& maximum) { return ValidatedIntegrationRequest::with_conditioning(field, previous, clock, parameters, suggest(maximum)); }, py::arg("field"), py::arg("previous"), py::arg("clock"), py::arg("parameters"), py::arg("maximum_step"))
        .def_static("with_conditioning", [](const ValidatedTimedBoxMultifunctionInterface& field, const ValidatedVectorMultivariateFunctionPatch& initial, const ValidatedScalarMultivariateFunctionPatch& clock, const ValidatedVectorMultivariateFunctionPatch& parameters, const StepSizeType& duration, const UpperBoxType& bound) { return ValidatedIntegrationRequest::with_conditioning(std::cref(field), initial, clock, parameters, duration, bound); }, py::arg("field"), py::arg("initial"), py::arg("clock"), py::arg("parameters"), py::arg("duration"), py::arg("physical_bound"), py::keep_alive<0, 1>())
        .def_static("with_conditioning", [](const ValidatedTimedBoxMultifunctionInterface& field, const ValidatedIntegrationStep& previous, const ValidatedScalarMultivariateFunctionPatch& clock, const ValidatedVectorMultivariateFunctionPatch& parameters, const StepSizeType& duration, const UpperBoxType& bound) { return ValidatedIntegrationRequest::with_conditioning(std::cref(field), previous, clock, parameters, duration, bound); }, py::arg("field"), py::arg("previous"), py::arg("clock"), py::arg("parameters"), py::arg("duration"), py::arg("physical_bound"), py::keep_alive<0, 1>())
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const MPVector& initial,
            const StepSizeType& maximum, const StepSizeType& origin) {
            return ValidatedIntegrationRequest(field, ValidatedVectorMultivariateFunctionPatch(initial), suggest(maximum), origin);
        }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time") = StepSizeType(0u))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const MPSymbolicState& initial,
            const StepSizeType& maximum, const StepSizeType& origin) {
            return ValidatedIntegrationRequest(field, initial, suggest(maximum), origin);
        }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time") = StepSizeType(0u))
        .def_static("with_conditioning", [](const ValidatedVectorMultivariateFunction& field, const MPVector& initial,
            const MPScalar& clock, const MPVector& parameters, const StepSizeType& maximum) {
            return ValidatedIntegrationRequest::with_conditioning(field, ValidatedVectorMultivariateFunctionPatch(initial),
                ValidatedScalarMultivariateFunctionPatch(clock), ValidatedVectorMultivariateFunctionPatch(parameters), suggest(maximum));
        }, py::arg("field"), py::arg("initial"), py::arg("clock"), py::arg("parameters"), py::arg("maximum_step"))
        .def_static("with_conditioning", [](const ValidatedVectorMultivariateFunction& field, const ValidatedIntegrationStep& previous,
            const MPScalar& clock, const MPVector& parameters, const StepSizeType& maximum) {
            return ValidatedIntegrationRequest::with_conditioning(field, previous, ValidatedScalarMultivariateFunctionPatch(clock),
                ValidatedVectorMultivariateFunctionPatch(parameters), suggest(maximum));
        }, py::arg("field"), py::arg("previous"), py::arg("clock"), py::arg("parameters"), py::arg("maximum_step"))
        .def_static("with_maximum_step", [](const ValidatedVectorMultivariateFunction& field, const MPVector& initial,
            const StepSizeType& maximum, const StepSizeType& origin, const ExactBoxType& parameters) {
            return ValidatedIntegrationRequest(field, ValidatedVectorMultivariateFunctionPatch(initial), origin, suggest(maximum), parameters);
        }, py::arg("field"), py::arg("initial"), py::arg("maximum_step"), py::arg("initial_time"), py::arg("constant_parameters"))
        .def("native_initial_mapping_mp", [](const ValidatedIntegrationRequest& request) {
            return native_patch_copy<MPVector>(request.initial_mapping());
        })
        .def("native_initial_clock_mp", [](const ValidatedIntegrationRequest& request) {
            return native_patch_copy<MPScalar>(request.initial_clock());
        })
        .def("native_parameter_mapping_mp", [](const ValidatedIntegrationRequest& request) {
            return native_patch_copy<MPVector>(request.parameter_mapping());
        })
        .def("with_native_mp_bounding_box", &ValidatedIntegrationRequest::with_native_mp_bounding_box)
        .def("has_native_mp_bounding_box", &ValidatedIntegrationRequest::has_native_mp_bounding_box)
        .def("native_mp_bounding_box", &ValidatedIntegrationRequest::native_mp_bounding_box, py::return_value_policy::copy)
        .def("set_affine_local_bound", &ValidatedIntegrationRequest::set_affine_local_bound)
        .def("clear_affine_local_bound", &ValidatedIntegrationRequest::clear_affine_local_bound)
        .def("has_affine_local_bound", &ValidatedIntegrationRequest::has_affine_local_bound)
        .def("has_external_conditioning", &ValidatedIntegrationRequest::has_external_conditioning)
        .def("initial_clock", &ValidatedIntegrationRequest::initial_clock, py::return_value_policy::copy)
        .def("parameter_mapping", &ValidatedIntegrationRequest::parameter_mapping, py::return_value_policy::copy)
        .def("step_size_is_maximum", &ValidatedIntegrationRequest::step_size_is_maximum)
        .def("has_bounding_box", &ValidatedIntegrationRequest::has_bounding_box)
        .def("initial", &ValidatedIntegrationRequest::initial, py::return_value_policy::copy)
        .def("time_step", &ValidatedIntegrationRequest::time_step, py::return_value_policy::copy)
        .def("initial_time", &ValidatedIntegrationRequest::initial_time, py::return_value_policy::copy)
        .def("has_explicit_time", &ValidatedIntegrationRequest::has_explicit_time)
        .def("constant_parameter_domain", &ValidatedIntegrationRequest::constant_parameter_domain, py::return_value_policy::copy)
        .def("bounding_box", &ValidatedIntegrationRequest::bounding_box, py::return_value_policy::copy)
        .def("has_initial_mapping", &ValidatedIntegrationRequest::has_initial_mapping)
        .def("initial_mapping", &ValidatedIntegrationRequest::initial_mapping, py::return_value_policy::copy);

    py::class_<InputApproximationInterface>(module, "InputApproximationInterface")
        .def("is_reach_rigorous", &InputApproximationInterface::is_reach_rigorous);
    py::class_<ZeroApproximation, InputApproximationInterface>(module, "ZeroApproximation").def(py::init<>());
    py::class_<ConstantApproximation, InputApproximationInterface>(module, "ConstantApproximation").def(py::init<>());
    py::class_<AffineApproximation, InputApproximationInterface>(module, "AffineApproximation").def(py::init<>());
    py::class_<SinusoidalApproximation, InputApproximationInterface>(module, "SinusoidalApproximation").def(py::init<>());
    py::class_<InputApproximation>(module, "InputApproximation")
        .def(py::init([](const InputApproximationInterface& approximation) { return InputApproximation(approximation.clone()); }))
        .def("is_reach_rigorous", &InputApproximation::is_reach_rigorous);

    py::class_<TaylorMultifunctionIntegrator, IntegratorBase>(module, "TaylorMultifunctionIntegrator")
        .def(py::init<>());
    py::class_<SelectedParametricMultifunctionIntegrator, IntegratorBase>(module, "SelectedParametricMultifunctionIntegrator")
        .def(py::init<const SingleFlowIntegratorBase&, const InputApproximation&, const InputApproximation&>(),
             py::arg("integrator"), py::arg("reach_approximation"), py::arg("evolve_approximation"))
        .def("reach_index", &SelectedParametricMultifunctionIntegrator::reach_index)
        .def("evolve_index", &SelectedParametricMultifunctionIntegrator::evolve_index);

    py::enum_<ExponentialResidualConstruction>(module, "ExponentialResidualConstruction")
        .value("INTERPOLATION", ExponentialResidualConstruction::INTERPOLATION)
        .value("GRADED", ExponentialResidualConstruction::GRADED);
    py::enum_<ExponentialGradedCandidatePolicy>(module, "ExponentialGradedCandidatePolicy")
        .value("BASELINE_AND_GRADED", ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED)
        .value("GRADED_ONLY", ExponentialGradedCandidatePolicy::GRADED_ONLY);
    py::class_<ExponentialSeriesIntegrator, IntegratorBase>(module, "ExponentialSeriesIntegrator")
        .def(py::init([](double tolerance, DegreeType spatial, DegreeType slab,
                         SizeType maximum_patches, const ExactDouble& minimum_step,
                         DegreeType residual, unsigned refinements,
                         ExponentialResidualConstruction construction,
                         ExponentialGradedCandidatePolicy policy,
                         unsigned defect_order, bool compress_output) {
                 return ExponentialSeriesIntegrator(StepMaximumError(tolerance), SpacialOrder(spatial),
                                                    TemporalOrder(slab), maximum_patches, MinimumStepSize(minimum_step),
                                                    TemporalOrder(residual), refinements, construction, policy, defect_order, compress_output);
             }),
             py::arg("tolerance") = 1e-8, py::arg("spatial_degree") = 4u,
             py::arg("slab_degree") = 8u, py::arg("maximum_patches") = 4096u,
             py::arg("minimum_step") = DEFAULT_MINIMUM_STEP_SIZE.value(),
             py::arg("residual_order") = 0u, py::arg("refinement_iterations") = 2u,
             py::arg("residual_construction") = ExponentialResidualConstruction::INTERPOLATION,
             py::arg("graded_policy") = ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED,
             py::arg("defect_order") = 0u, py::arg("compress_output") = false);
    py::class_<PosteriorTaylorIntegrator, IntegratorBase>(module, "PosteriorTaylorIntegrator")
        .def(py::init([](double tolerance, DegreeType spatial, DegreeType temporal,
                         const ExactDouble& minimum_step) {
                 return PosteriorTaylorIntegrator(StepMaximumError(tolerance), SpacialOrder(spatial),
                                                  TemporalOrder(temporal), MinimumStepSize(minimum_step));
             }),
             py::arg("tolerance") = 1e-8, py::arg("spatial_degree") = 6u,
             py::arg("temporal_degree") = 6u,
             py::arg("minimum_step") = DEFAULT_MINIMUM_STEP_SIZE.value());
}
