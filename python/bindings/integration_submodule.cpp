/***************************************************************************
 *            integration_submodule.cpp
 *
 *  Copyright  2009-26  Pieter Collins, Luca Geretti
 *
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

/** @file python/bindings/integration_submodule.cpp
 *  @brief Provide Python bindings for Integration objects.
 */

#include "function/function.hpp"
#include "function/function_patch.hpp"
#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "integration/integrator_interface.hpp"
#include "integration/runge_kutta_integrator.hpp"
#include "integration/validated_integration_request.hpp"
#include "pybind11.hpp"

#include "function-utilities.hpp"

using namespace Ariadne;

Void export_integrators(pybind11::module& module) {
    pybind11::class_<FlowStepModelType, pybind11::bases<ValidatedVectorMultivariateFunctionPatch>> flow_step_model_class(module, "FlowStepModelType");
    flow_step_model_class.def("__str__", &__cstr__<FlowStepModelType>);

    pybind11::class_<FlowModelType> flow_model_class(module, "FlowModelType");
    flow_model_class.def("size", &FlowModelType::size);
    // Use a lambda here to prevent errors when using Clang/GCC
    flow_model_class.def("__len__", [](const FlowModelType& fm) { return fm.size(); });
    // NOTE: The export below gives 'ValueError: vector::reserve' at runtime when compiled using Clang
    // flow_model_class.def("__len__",&FlowModelType::size);
    // NOTE: The export below produces 'internal compiler error: in fold_convert_loc' with GCC
    // flow_model_class.def("__len__",(SizeType(FlowModelType::*)()const)&FlowModelType::size);
    flow_model_class.def("__getitem__", &__getitem__<FlowModelType, SizeType>);
    flow_model_class.def("__str__", &__cstr__<FlowModelType>);

    pybind11::enum_<ReconditioningStrategy>(module, "ReconditioningStrategy")
        .value("KUHN", ReconditioningStrategy::KUHN);
    pybind11::class_<IntegrationStepSelection>(module, "IntegrationStepSelection")
        .def(pybind11::init<DoublePrecision>(), pybind11::arg("precision"))
        .def(pybind11::init<const FloatMP&>(), pybind11::arg("native_limit"))
        .def("precision", &IntegrationStepSelection::precision)
        .def("native_mp_limit", [](const IntegrationStepSelection& selection) -> std::optional<FloatMP> {
            const auto* limit = selection.native_mp_limit();
            return limit ? std::optional<FloatMP>(*limit) : std::nullopt;
        });
    pybind11::class_<NativeMPLocalAccuracyProposal>(module, "NativeMPLocalAccuracyProposal")
        .def(pybind11::init([](std::optional<FloatMP> limit, std::optional<FloatMP> threshold,
                              std::optional<FloatMP> budget) {
            return NativeMPLocalAccuracyProposal{limit, threshold, budget};
        }), pybind11::arg("step_maximum_error") = std::nullopt,
            pybind11::arg("absolute_sweep_threshold") = std::nullopt,
            pybind11::arg("ordinary_sweep_budget") = std::nullopt)
        .def_readwrite("step_maximum_error", &NativeMPLocalAccuracyProposal::step_maximum_error)
        .def_readwrite("absolute_sweep_threshold", &NativeMPLocalAccuracyProposal::absolute_sweep_threshold)
        .def_readwrite("ordinary_sweep_budget", &NativeMPLocalAccuracyProposal::ordinary_sweep_budget);
    pybind11::class_<IntegratorInterface> integrator_interface_class(module, "IntegratorInterface");
    integrator_interface_class.def("__str__", &__cstr__<IntegratorInterface>);
    integrator_interface_class.def("step", &IntegratorInterface::step);
    integrator_interface_class.def("step_at_precision", &IntegratorInterface::step_at_precision,
        pybind11::arg("request"), pybind11::arg("selection"));
    integrator_interface_class.def("reconditioning_strategy", &IntegratorInterface::reconditioning_strategy);
    integrator_interface_class.def("function_factory", &IntegratorInterface::function_factory, pybind11::return_value_policy::copy);

    pybind11::class_<BounderInterface>(module, "BounderInterface");
    pybind11::class_<EulerBounder, BounderInterface>(module, "EulerBounder")
        .def(pybind11::init([](const ExactDouble& lipschitz, const ExactDouble& minimum_step) {
                 return EulerBounder(LipschitzTolerance(lipschitz), MinimumStepSize(minimum_step));
             }),
             pybind11::arg("lipschitz") = DEFAULT_LIPSCHITZ_TOLERANCE.value(),
             pybind11::arg("minimum_step") = DEFAULT_MINIMUM_STEP_SIZE.value());

    pybind11::enum_<AffinePreconditioningStrategy>(module, "AffinePreconditioningStrategy")
        .value("TRANSLATE", AffinePreconditioningStrategy::TRANSLATE)
        .value("QR", AffinePreconditioningStrategy::QR);
    module.attr("AffinePreconditioning") = module.attr("AffinePreconditioningStrategy");
    pybind11::enum_<AffineBoundingCoordinates>(module, "AffineBoundingCoordinates")
        .value("NATIVE", AffineBoundingCoordinates::NATIVE)
        .value("PHYSICAL", AffineBoundingCoordinates::PHYSICAL);
    pybind11::enum_<AffineEndpointEvaluation>(module, "AffineEndpointEvaluation")
        .value("NATIVE_ENDPOINT", AffineEndpointEvaluation::NATIVE_ENDPOINT)
        .value("PHYSICAL_FLOW_SECTION", AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    pybind11::class_<IntegratorBase, IntegratorInterface>(module, "IntegratorBase")
        .def("set_remainder_policy", &IntegratorBase::set_remainder_policy, pybind11::arg("policy"))
        .def("remainder_policy", &IntegratorBase::remainder_policy)
        .def("set_reconditioning_strategy", &IntegratorBase::set_reconditioning_strategy, pybind11::arg("strategy"))
        .def("set_dynamic_directional_continuation", &IntegratorBase::set_dynamic_directional_continuation, pybind11::arg("enabled"))
        .def("directional_continuation_enabled", &IntegratorBase::directional_continuation_enabled)
        .def("dynamic_directional_continuation_enabled", &IntegratorBase::dynamic_directional_continuation_enabled)
        .def("step_native", &IntegratorBase::step_native, pybind11::arg("request"), pybind11::arg("native_limit"))
        .def("step_reconditioned", &IntegratorBase::step_reconditioned,
            pybind11::arg("request"), pybind11::arg("reconditioning"),
            pybind11::arg("protected_axes") = std::vector<bool>{},
            pybind11::arg("auxiliary") = std::vector<ReconditioningAuxiliaryMap>{})
        .def("step_reconditioned_native", &IntegratorBase::step_reconditioned_native,
            pybind11::arg("request"), pybind11::arg("native_limit"), pybind11::arg("reconditioning"),
            pybind11::arg("protected_axes") = std::vector<bool>{},
            pybind11::arg("auxiliary") = std::vector<TypedReconditioningAuxiliaryMap<FloatMP>>{})
        // The pinned Algebra binding exports DP sweepers only. Construct the
        // native policy here, with no conversion of its numerical parameter.
        .def("set_native_mp_sweeper", [](IntegratorBase& integrator, MultiplePrecision precision,
                std::optional<DegreeType> maximum_degree, std::optional<FloatMP> threshold,
                std::optional<FloatMP> budget) {
            if (threshold && budget)
                throw std::invalid_argument("Specify only one native sweep parameter");
            for (const auto* value : {&threshold, &budget})
                if (*value && ((*value)->precision() != precision || !is_finite(**value) ||
                    **value < FloatMP(0u, precision)))
                    throw std::invalid_argument("Invalid native sweep parameter");
            if (budget && !maximum_degree)
                throw std::invalid_argument("Native error budget requires a degree cap");
            if (maximum_degree && budget)
                integrator.set_native_mp_sweeper(GradedPolicySweeper<FloatMP>(precision, *maximum_degree, GradedSweepMode::ErrorBudget, *budget));
            else if (maximum_degree && threshold)
                integrator.set_native_mp_sweeper(GradedPolicySweeper<FloatMP>(precision, *maximum_degree, GradedSweepMode::Threshold, *threshold));
            else if (maximum_degree)
                integrator.set_native_mp_sweeper(GradedPolicySweeper<FloatMP>(precision, *maximum_degree));
            else if (threshold)
                integrator.set_native_mp_sweeper(ThresholdSweeper<FloatMP>(precision, *threshold));
            else
                integrator.set_native_mp_sweeper(TrivialSweeper<FloatMP>(precision));
        }, pybind11::arg("precision"), pybind11::arg("degree") = std::nullopt,
           pybind11::arg("threshold") = std::nullopt, pybind11::arg("budget") = std::nullopt)
        .def("native_local_accuracy_settings", &IntegratorBase::native_local_accuracy_settings)
        .def("with_native_local_accuracy", [](const IntegratorBase& integrator, const FloatMP& limit,
                                               const NativeMPLocalAccuracyProposal& proposal) {
            auto trial = integrator.with_native_local_accuracy(limit, proposal);
            return pybind11::make_tuple(std::move(trial.solver), trial.limit);
        }, pybind11::arg("limit"), pybind11::arg("proposal"))
        .def("set_native_directional_directions", &IntegratorBase::set_native_directional_directions,
            pybind11::arg("directions"))
        .def("set_directional_directions", &IntegratorBase::set_directional_directions, pybind11::arg("directions"))
        .def("clear_directional_directions", &IntegratorBase::clear_directional_directions)
        .def("set_affine_preconditioning", [](IntegratorBase& integrator, AffinePreconditioningStrategy strategy, double maximum_error, const ExactDouble& minimum_step) { integrator.set_affine_preconditioning(strategy, ExactDouble(maximum_error), MinimumStepSize(minimum_step)); }, pybind11::arg("strategy"), pybind11::arg("physical_maximum_error"), pybind11::arg("minimum_step") = DEFAULT_MINIMUM_STEP_SIZE.value())
        .def("set_native_affine_preconditioning", [](IntegratorBase& integrator, AffinePreconditioningStrategy strategy, const FloatMP& maximum_error, const ExactDouble& minimum_step) {
            integrator.set_native_affine_preconditioning(strategy, maximum_error, MinimumStepSize(minimum_step));
        }, pybind11::arg("strategy"), pybind11::arg("physical_maximum_error"), pybind11::arg("minimum_step") = DEFAULT_MINIMUM_STEP_SIZE.value())
        .def("native_affine_physical_maximum_error", &IntegratorBase::native_affine_physical_maximum_error, pybind11::arg("precision"))
        .def("clear_affine_preconditioning", &IntegratorBase::clear_affine_preconditioning)
        .def("affine_preconditioning", &IntegratorBase::affine_preconditioning)
        .def("affine_physical_maximum_error", &IntegratorBase::affine_physical_maximum_error)
        .def("affine_minimum_step", &IntegratorBase::affine_minimum_step)
        .def("set_affine_bounder", &IntegratorBase::set_affine_bounder)
        .def("clear_affine_bounder", &IntegratorBase::clear_affine_bounder)
        .def("affine_bounder", &IntegratorBase::affine_bounder, pybind11::return_value_policy::reference_internal)
        .def("set_affine_bounding_coordinates", &IntegratorBase::set_affine_bounding_coordinates)
        .def("affine_bounding_coordinates", &IntegratorBase::affine_bounding_coordinates)
        .def("set_affine_endpoint_evaluation", &IntegratorBase::set_affine_endpoint_evaluation)
        .def("affine_endpoint_evaluation", &IntegratorBase::affine_endpoint_evaluation);
    pybind11::class_<SingleFlowIntegratorBase, IntegratorBase> single_flow_class(module, "SingleFlowIntegratorBase");
    single_flow_class.def("flow_step", (FlowStepModelType (SingleFlowIntegratorBase::*)(const ValidatedVectorMultivariateFunction&, const ExactBoxType&) const) & SingleFlowIntegratorBase::flow_step);
    single_flow_class.def("flow_step", (FlowStepModelType (SingleFlowIntegratorBase::*)(const ValidatedVectorMultivariateFunction&, const ExactBoxType&, const StepSizeType&) const) & SingleFlowIntegratorBase::flow_step);
    single_flow_class.def("flow_step", (FlowStepModelType (SingleFlowIntegratorBase::*)(const ValidatedVectorMultivariateFunction&, const ExactBoxType&, const StepSizeType&, const UpperBoxType&) const) & SingleFlowIntegratorBase::flow_step);

    pybind11::class_<TaylorPicardIntegrator, SingleFlowIntegratorBase> taylor_picard_integrator_class(module, "TaylorPicardIntegrator");
    taylor_picard_integrator_class.def(pybind11::init<ApproximateDouble>());
    taylor_picard_integrator_class.def("minimum_temporal_order", &TaylorPicardIntegrator::minimum_temporal_order);
    taylor_picard_integrator_class.def("maximum_temporal_order", &TaylorPicardIntegrator::maximum_temporal_order);
    taylor_picard_integrator_class.def("step_maximum_error", &TaylorPicardIntegrator::step_maximum_error);
    taylor_picard_integrator_class.def("set_minimum_temporal_order", &TaylorPicardIntegrator::set_minimum_temporal_order);
    taylor_picard_integrator_class.def("set_maximum_temporal_order", &TaylorPicardIntegrator::set_maximum_temporal_order);
    taylor_picard_integrator_class.def("set_step_maximum_error", &TaylorPicardIntegrator::set_step_maximum_error);

    pybind11::class_<GradedTaylorPicardIntegrator, SingleFlowIntegratorBase> unbounded_taylor_picard_integrator_class(module, "GradedTaylorPicardIntegrator");
    unbounded_taylor_picard_integrator_class.def(pybind11::init<ApproximateDouble, Order>());
    unbounded_taylor_picard_integrator_class.def("order", &GradedTaylorPicardIntegrator::order);
    unbounded_taylor_picard_integrator_class.def("step_maximum_error", &GradedTaylorPicardIntegrator::step_maximum_error);
    unbounded_taylor_picard_integrator_class.def("error_refinement_minimum_improvement_percentage", &GradedTaylorPicardIntegrator::error_refinement_minimum_improvement_percentage);
    unbounded_taylor_picard_integrator_class.def("set_order", &GradedTaylorPicardIntegrator::set_order);
    unbounded_taylor_picard_integrator_class.def("set_step_maximum_error", &GradedTaylorPicardIntegrator::set_step_maximum_error);
    unbounded_taylor_picard_integrator_class.def("set_error_refinement_minimum_improvement_percentage", &GradedTaylorPicardIntegrator::set_error_refinement_minimum_improvement_percentage);

    pybind11::class_<TaylorSeriesIntegrator, SingleFlowIntegratorBase> taylor_series_integrator_class(module, "TaylorSeriesIntegrator");
    taylor_series_integrator_class.def(pybind11::init<ApproximateDouble, Nat>());
    taylor_series_integrator_class.def("order", &TaylorSeriesIntegrator::order);
    taylor_series_integrator_class.def("has_step_maximum_error", &TaylorSeriesIntegrator::has_step_maximum_error);
    taylor_series_integrator_class.def("step_maximum_error", &TaylorSeriesIntegrator::step_maximum_error);
    taylor_series_integrator_class.def("set_order", &TaylorSeriesIntegrator::set_order);
    taylor_series_integrator_class.def("set_step_maximum_error", &TaylorSeriesIntegrator::set_step_maximum_error);

    pybind11::enum_<GradedTaylorSeriesCorrection>(module, "GradedTaylorSeriesCorrection")
        .value("SERIES", GradedTaylorSeriesCorrection::SERIES)
        .value("GRONWALL", GradedTaylorSeriesCorrection::GRONWALL)
        .value("GRONWALL_WITH_SERIES_FALLBACK", GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
    pybind11::enum_<GradedTaylorSeriesCandidate>(module, "GradedTaylorSeriesCandidate")
        .value("DIRECT", GradedTaylorSeriesCandidate::DIRECT)
        .value("TAYLOR_PATCH", GradedTaylorSeriesCandidate::TAYLOR_PATCH)
        .value("PHYSICAL_AFFINE_PATCH", GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH);
    pybind11::enum_<GradedTaylorSeriesAffineEvaluation>(module, "GradedTaylorSeriesAffineEvaluation")
        .value("TRANSFORMED_FUNCTION", GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION)
        .value("ORIGINAL_PROCEDURE", GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    pybind11::class_<GradedTaylorSeriesIntegrator, SingleFlowIntegratorBase> graded_taylor_series_integrator_class(module, "GradedTaylorSeriesIntegrator");
    graded_taylor_series_integrator_class.def("correction", &GradedTaylorSeriesIntegrator::correction);
    graded_taylor_series_integrator_class.def("set_correction", &GradedTaylorSeriesIntegrator::set_correction);
    graded_taylor_series_integrator_class.def("candidate_construction", &GradedTaylorSeriesIntegrator::candidate_construction);
    graded_taylor_series_integrator_class.def("set_candidate_construction", &GradedTaylorSeriesIntegrator::set_candidate_construction);
    graded_taylor_series_integrator_class.def("gronwall_residual_evaluation_degree", &GradedTaylorSeriesIntegrator::gronwall_residual_evaluation_degree);
    graded_taylor_series_integrator_class.def("set_gronwall_residual_evaluation_degree", &GradedTaylorSeriesIntegrator::set_gronwall_residual_evaluation_degree);
    graded_taylor_series_integrator_class.def("affine_evaluation", &GradedTaylorSeriesIntegrator::affine_evaluation);
    graded_taylor_series_integrator_class.def("set_affine_evaluation", &GradedTaylorSeriesIntegrator::set_affine_evaluation);
    graded_taylor_series_integrator_class.def("minimum_spacial_order", &GradedTaylorSeriesIntegrator::minimum_spacial_order);
    graded_taylor_series_integrator_class.def("minimum_temporal_order", &GradedTaylorSeriesIntegrator::minimum_temporal_order);
    graded_taylor_series_integrator_class.def("set_minimum_spacial_order", &GradedTaylorSeriesIntegrator::set_minimum_spacial_order);
    graded_taylor_series_integrator_class.def("set_minimum_temporal_order", &GradedTaylorSeriesIntegrator::set_minimum_temporal_order);
    graded_taylor_series_integrator_class.def(pybind11::init<ApproximateDouble>());
    graded_taylor_series_integrator_class.def("maximum_spacial_order", &GradedTaylorSeriesIntegrator::maximum_spacial_order);
    graded_taylor_series_integrator_class.def("maximum_temporal_order", &GradedTaylorSeriesIntegrator::maximum_temporal_order);
    graded_taylor_series_integrator_class.def("step_maximum_error", &GradedTaylorSeriesIntegrator::step_maximum_error);
    graded_taylor_series_integrator_class.def("set_maximum_spacial_order", &GradedTaylorSeriesIntegrator::set_maximum_spacial_order);
    graded_taylor_series_integrator_class.def("set_maximum_temporal_order", &GradedTaylorSeriesIntegrator::set_maximum_temporal_order);
    graded_taylor_series_integrator_class.def("set_step_maximum_error", &GradedTaylorSeriesIntegrator::set_step_maximum_error);

    pybind11::class_<RungeKutta4Integrator> runge_kutta_4_integrator_class(module, "RungeKutta4Integrator");
    runge_kutta_4_integrator_class.def(pybind11::init<ApproximateDouble>());
    runge_kutta_4_integrator_class.def("step", pybind11::overload_cast<const ApproximateVectorMultivariateFunction&, const FloatDPApproximationVector&, const FloatDPApproximation&>(&RungeKutta4Integrator::step, pybind11::const_));
    runge_kutta_4_integrator_class.def("evolve", &RungeKutta4Integrator::evolve);
}

Void export_validated_steps(pybind11::module& module);
Void export_coordinated_integration(pybind11::module& module);

Void integration_submodule(pybind11::module& module) {
    export_integrators(module);
    export_validated_steps(module);
    export_coordinated_integration(module);
}
