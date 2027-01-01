/***************************************************************************
 *            tests/test_coordinated_integration_controller.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file tests/test_coordinated_integration_controller.cpp
 *  @brief Exercise the public continuation controller without private headers.
 */

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "function/taylor_multifunction.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-integration.hpp"
#include "../benchmarks/application_accuracy.hpp"
#include "../benchmarks/application_fixtures.hpp"
#include "../benchmarks/common.hpp"
#include "../benchmarks/implementation_path.hpp"
#include "ariadne-testing.hpp"
#include "common_equation_producers.hpp"

using namespace Ariadne;

namespace {

using X = FloatDPBounds;

//! \brief Public numerical configuration, certificates and transactional history.
class TestCoordinatedIntegrationController : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Public MP certificates, fork/reset and rollback on a real continuation.
    void check_public_mp_controller(const IntegratorBase& prototype) {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x), maximum(0.125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.125_x, precision), reach(0.015625_x, precision), endpoint(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
                precision, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            solver->set_function_factory(factory);
            for (bool symbolic : {false, true}) {
                if (symbolic) solver->set_remainder_policy(SymbolicRemainderPolicy(16u));
                else solver->set_remainder_policy(IntervalRemainderPolicy{});
                for (bool affine : {false, true}) {
                    if (affine) solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
                    else solver->clear_affine_preconditioning();
                    TypedCoordinatedAccuracyConfiguration<FloatMP> settings{
                        {std::vector<FloatMP>{reach}, std::vector<FloatMP>{endpoint}}, 1u, true,
                        CoordinatedDurationConfiguration{maximum, 2u},
                        TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 1u, true, std::nullopt, true}};
                    settings.predict_compatible_affine = affine;
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        CoordinatedIntegrationControllerMP(settings, FloatMP(0.125_x, other)));
                    CoordinatedIntegrationControllerMP controller(settings, limit);
                    const auto first = controller.step(*solver, ValidatedIntegrationRequest(field, chart, suggest(cap)));
                    const auto check = [&](const auto& result, const auto& report) {
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_affine_continuation(), affine);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.reaches.size(), result.reach_models().size());
                        ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->physical_targets[0u], endpoint);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->certified_physical_errors[0u].precision(), precision);
                        ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[0u] <= endpoint);
                        for (const auto& branch : report.reaches) {
                            ARIADNE_TESTING_PROVE(branch.complete);
                            ARIADNE_TESTING_EXPECT_EQUAL(branch.physical_targets[0u], reach);
                            ARIADNE_TESTING_PROVE(branch.certified_physical_errors[0u] <= reach);
                        }
                        const auto* native = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_PROVE(refines(B(result.final_time(), precision),
                            (*native)(Vector<B>{B(0u, precision)})[0u]));
                    };
                    check(first, controller.last_attempt_summary());
                    const auto before = controller.propose_maximum_duration(maximum);
                    auto fork = controller;
                    const Sweeper<FloatMP> wrong = GradedPolicySweeper<FloatMP>(
                        other, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, other));
                    solver->set_function_factory(ValidatedFunctionPatchFactory(
                        new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(wrong)));
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        controller.step(*solver, ValidatedIntegrationRequest(field, first, suggest(maximum))));
                    const auto failed = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(!failed.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.propose_maximum_duration(maximum), before);
                    const auto fork_summary = fork.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(fork_summary.accepted);
                    solver->set_function_factory(factory);
                    const auto second = controller.step(*solver, ValidatedIntegrationRequest(field, first, suggest(maximum)));
                    check(second, controller.last_attempt_summary());
                    const auto copied = fork.step(*solver, ValidatedIntegrationRequest(field, first, suggest(maximum)));
                    check(copied, fork.last_attempt_summary());
                    ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), copied.time_step());
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    fork.reset_history();
                    ARIADNE_TESTING_EXPECT_EQUAL(fork.propose_maximum_duration(maximum), maximum);
                    // Composition-only and duration-only policies are independent.
                    settings.local.reset();
                    settings.predict_affine_scalar = false;
                    CoordinatedIntegrationControllerMP composition(settings, limit);
                    const auto composed = composition.step(*solver, ValidatedIntegrationRequest(field, chart, suggest(cap)));
                    check(composed, composition.last_attempt_summary());
                    settings.targets = {};
                    settings.predict_thresholds = false;
                    settings.retry_limit = 0u;
                    settings.predict_compatible_affine = false;
                    CoordinatedIntegrationControllerMP duration(settings, limit);
                    const auto uncontrolled = duration.step(*solver, ValidatedIntegrationRequest(field, chart, suggest(cap)));
                    const auto duration_summary = duration.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(duration_summary.accepted);
                    ARIADNE_TESTING_PROVE(duration_summary.reaches.empty());
                    ARIADNE_TESTING_PROVE(!duration_summary.endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(uncontrolled.time_step(), cap);
                }
            }
        }
    }

    //! \brief Qualify accepted controller history across all seven equation methods.
    void test_public_mp_controller() {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_public_mp_controller(ordinary);
        check_public_mp_controller(graded);
        Ariadne::Testing::for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_public_mp_controller(prototype);
        });
    }

    //! \brief Shared native request transformation and transactional controller history.
    void test_native_mp_reconditioning_transaction() {
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x), maximum(0.125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.125_x, precision), radius(0.015625_x, precision),
                threshold(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
                precision, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            TaylorPicardIntegrator solver(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            solver.set_function_factory(factory);
            auto scalar = Scalar::coordinate(chart, 0u, sweeper);
            auto uncertain = scalar;
            uncertain.model().set_error(FloatMPError(radius));
            const Patch initial({uncertain});
            const ValidatedIntegrationRequest request(field, ValidatedVectorMultivariateFunctionPatch(initial), suggest(cap));
            const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>> auxiliary{{uncertain, true}};
            const TypedAdaptiveReconditioningPolicy<FloatMP> enabled({threshold});
            const TypedAdaptiveReconditioningPolicy<FloatMP> blocked({threshold, 1u});
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            const TypedAdaptiveReconditioningPolicy<FloatMP> wrong({FloatMP(0.0078125_x, other)});
            for (bool symbolic : {false, true}) {
                if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
                else solver.set_remainder_policy(IntervalRemainderPolicy{});
                for (bool affine : {false, true}) {
                    if (affine) solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
                    else solver.clear_affine_preconditioning();
                    TypedCoordinatedAccuracyConfiguration<FloatMP> settings{
                        {std::vector<FloatMP>{radius}, std::vector<FloatMP>{threshold}}, 1u, true,
                        CoordinatedDurationConfiguration{maximum, 2u},
                        TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 1u, true, std::nullopt, true}};
                    CoordinatedIntegrationControllerMP controller(settings, limit);
                    const auto first = controller.step(solver, ValidatedIntegrationRequest(field, chart, suggest(cap)));
                    const auto first_report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(first_report.accepted);
                    const auto history = controller.propose_maximum_duration(maximum);
                    const auto denied = controller.step_reconditioned(solver, request, blocked, {true}, auxiliary);
                    ARIADNE_TESTING_PROVE(denied.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
                    ARIADNE_TESTING_PROVE(!denied.step && denied.auxiliary.empty());
                    const auto denied_report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(!denied_report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.propose_maximum_duration(maximum), history);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        controller.step_reconditioned(solver, request, wrong, {true}, auxiliary));
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.propose_maximum_duration(maximum), history);
                    const auto check = [&](const auto& accepted) {
                        ARIADNE_TESTING_PROVE(accepted.decision.status == ReconditioningDecisionStatus::Ready);
                        ARIADNE_TESTING_REQUIRE(accepted.step && accepted.initial_state && accepted.decision.plan);
                        ARIADNE_TESTING_REQUIRE(accepted.auxiliary.size() == 1u);
                        const auto domain = accepted.decision.plan->target_domain();
                        ARIADNE_TESTING_EXPECT_EQUAL(domain.dimension(), 3u);
                        ARIADNE_TESTING_EXPECT_EQUAL(accepted.auxiliary[0u].domain(), domain);
                        ARIADNE_TESTING_EXPECT_EQUAL(accepted.auxiliary[0u].precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_state->domain(), domain);
                        ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->evolve_model().domain(), domain);
                        ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->has_affine_continuation(), affine);
                        const auto* native = dynamic_cast<const Patch*>(accepted.step->evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                        const Vector<B> sample(3u, B(0u, precision));
                        ARIADNE_TESTING_PROVE(refines(B(accepted.step->final_time(), precision), (*native)(sample)[0u]));
                        ARIADNE_TESTING_PROVE(refines(B(0u, precision), accepted.auxiliary[0u](sample)));
                    };
                    const auto accepted = controller.step_reconditioned(solver, request, enabled, {true}, auxiliary);
                    check(accepted);
                    const auto report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->certified_physical_errors[0u].precision(), precision);
                    ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[0u] <= threshold);
                    check(solver.step_reconditioned_native(request, limit, enabled, {true}, auxiliary));
                    ARIADNE_TESTING_EXPECT_EQUAL(initial.model(0u).error().raw(), radius);
                }
            }
        }
    }

    //! \brief Recondition correlated native start maps and continue on the replacement chart.
    void check_native_mp_correlated_reconditioning(const IntegratorBase& prototype) {
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + parameter});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.125_x, precision), radius(0.015625_x, precision),
                threshold(0.0078125_x, precision);
            const B zero(0u, precision), one(1u, precision), two(2u, precision), three(3u, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
                precision, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const std::unique_ptr<IntegratorBase> owned(prototype.clone());
            auto& solver = *owned;
            solver.set_function_factory(factory);
            const auto coordinate = Scalar::coordinate(chart, 0u, sweeper);
            auto state = coordinate;
            auto clock = coordinate + two;
            auto fixed = -coordinate + one;
            state.model().set_error(FloatMPError(radius));
            clock.model().set_error(FloatMPError(radius));
            fixed.model().set_error(FloatMPError(radius));
            const Patch physical({state}), parameters({fixed});
            const ValidatedScalarMultivariateFunctionPatch clock_map(clock);
            const ValidatedVectorMultivariateFunctionPatch parameter_map(parameters);
            const auto request = ValidatedIntegrationRequest::with_conditioning(
                field, ValidatedVectorMultivariateFunctionPatch(physical), clock_map, parameter_map, suggest(h));
            const TypedAdaptiveReconditioningPolicy<FloatMP> enabled({threshold});
            const TypedAdaptiveReconditioningPolicy<FloatMP> blocked({threshold, 1u});
            const TypedAdaptiveReconditioningPolicy<FloatMP> disabled({threshold, std::nullopt, false});
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            const auto wrong = Scalar::coordinate(chart, 0u, TrivialSweeper<FloatMP>(other));
            for (bool symbolic : {false, true}) {
                if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
                else solver.set_remainder_policy(IntervalRemainderPolicy{});
                for (const auto strategy : {std::optional<AffinePreconditioningStrategy>{},
                                            std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                            std::optional{AffinePreconditioningStrategy::QR}}) {
                    if (strategy) solver.set_affine_preconditioning(*strategy, ExactDouble(0.03125));
                    else solver.clear_affine_preconditioning();
                    TypedCoordinatedAccuracyConfiguration<FloatMP> settings{
                        {std::vector<FloatMP>{radius}, std::vector<FloatMP>{threshold}}, 1u, true,
                        CoordinatedDurationConfiguration{h, 2u},
                        TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 1u, true, std::nullopt, true}};
                    settings.predict_compatible_affine = strategy.has_value();
                    CoordinatedIntegrationControllerMP controller(settings, limit);
                    const auto denied = controller.step_reconditioned(solver, request, blocked);
                    ARIADNE_TESTING_PROVE(denied.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
                    ARIADNE_TESTING_PROVE(!denied.step && !denied.initial_clock && !denied.parameters);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        controller.step_reconditioned(solver, ValidatedIntegrationRequest::with_conditioning(
                            field, ValidatedVectorMultivariateFunctionPatch(physical), clock_map,
                            ValidatedVectorMultivariateFunctionPatch(Patch({wrong})), suggest(h)), enabled));
                    auto inactive_controller = controller;
                    const auto inactive = inactive_controller.step_reconditioned(solver, request, disabled);
                    ARIADNE_TESTING_PROVE(inactive.decision.status == ReconditioningDecisionStatus::Disabled);
                    ARIADNE_TESTING_REQUIRE(inactive.step && inactive.initial_clock && inactive.parameters);
                    ARIADNE_TESTING_EXPECT_EQUAL(inactive.step->evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(inactive.initial_clock->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(inactive.parameters->domain(), chart);

                    const auto accepted = controller.step_reconditioned(solver, request, enabled);
                    ARIADNE_TESTING_PROVE(accepted.decision.status == ReconditioningDecisionStatus::Ready);
                    ARIADNE_TESTING_REQUIRE(accepted.step && accepted.initial_state && accepted.initial_clock &&
                        accepted.parameters && accepted.decision.plan);
                    const auto& plan = *accepted.decision.plan;
                    const auto domain = plan.target_domain();
                    ARIADNE_TESTING_EXPECT_EQUAL(domain.dimension(), 4u);
                    ARIADNE_TESTING_EXPECT_EQUAL(plan.retained_axes().size(), 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.decision.auxiliary_error_slots.size(), 2u);
                    ARIADNE_TESTING_REQUIRE(accepted.decision.auxiliary_error_slots[0u] &&
                        accepted.decision.auxiliary_error_slots[1u]);
                    const auto clock_slot = *accepted.decision.auxiliary_error_slots[0u];
                    const auto parameter_slot = *accepted.decision.auxiliary_error_slots[1u];
                    ARIADNE_TESTING_PROVE(clock_slot != parameter_slot);
                    ARIADNE_TESTING_PROVE(clock_slot >= accepted.decision.state_error_axes);
                    ARIADNE_TESTING_PROVE(parameter_slot >= accepted.decision.state_error_axes);
                    const auto* start = dynamic_cast<const Patch*>(accepted.initial_state->raw_pointer());
                    const auto* origin = dynamic_cast<const Scalar*>(accepted.initial_clock->raw_pointer());
                    const auto* constant = dynamic_cast<const Patch*>(accepted.parameters->raw_pointer());
                    ARIADNE_TESTING_REQUIRE(start != nullptr && origin != nullptr && constant != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(start->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(origin->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(constant->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(start->domain(), domain);
                    ARIADNE_TESTING_EXPECT_EQUAL(origin->domain(), domain);
                    ARIADNE_TESTING_EXPECT_EQUAL(constant->domain(), domain);
                    const auto check_result = [&](const ValidatedIntegrationStep& result) {
                        const auto report = controller.last_attempt_summary();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->certified_physical_errors[0u].precision(), precision);
                        ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[0u] <= threshold);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), domain);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_affine_continuation(), strategy.has_value());
                        ARIADNE_TESTING_PROVE(!result.has_explicit_time());
                    };
                    check_result(*accepted.step);
                    const auto next_clock = accepted.step->endpoint_clock_map(*accepted.initial_clock);
                    const auto next_parameters = accepted.step->lift_map_to_endpoint_domain(*accepted.parameters);
                    const auto second = controller.step(solver, ValidatedIntegrationRequest::with_conditioning(
                        field, *accepted.step, next_clock, next_parameters, suggest(h)));
                    check_result(second);
                    const auto* first_endpoint = dynamic_cast<const Patch*>(accepted.step->evolve_model().raw_pointer());
                    const auto* second_endpoint = dynamic_cast<const Patch*>(second.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(first_endpoint != nullptr && second_endpoint != nullptr);
                    for (const B& u : {B(-0.125_x, precision), B(0.125_x, precision)}) {
                        for (const B& sign : {-one, one}) {
                            Vector<B> point(domain.dimension(), zero);
                            point[0u] = u;
                            point[1u + clock_slot] = one;
                            point[1u + parameter_slot] = sign;
                            const B absolute_time = two + u + B(radius);
                            const B fixed_parameter = one - u + sign * B(radius);
                            ARIADNE_TESTING_PROVE(refines(u, (*start)(point)[0u]));
                            ARIADNE_TESTING_PROVE(refines(absolute_time, (*origin)(point)));
                            ARIADNE_TESTING_PROVE(refines(fixed_parameter, (*constant)(point)[0u]));
                            const B first_duration(accepted.step->time_step(), precision);
                            const B total(accepted.step->time_step() + second.time_step(), precision);
                            const B velocity = three + (one + sign) * B(radius);
                            ARIADNE_TESTING_PROVE(refines(u + velocity * first_duration + hlf(sqr(first_duration)),
                                (*first_endpoint)(point)[0u]));
                            ARIADNE_TESTING_PROVE(refines(u + velocity * total + hlf(sqr(total)),
                                (*second_endpoint)(point)[0u]));
                        }
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(physical.model(0u).error().raw(), radius);
                    ARIADNE_TESTING_EXPECT_EQUAL(clock.model().error().raw(), radius);
                    ARIADNE_TESTING_EXPECT_EQUAL(fixed.model().error().raw(), radius);
                }
            }
        }
    }

    //! \brief Exercise legacy/common benchmark paths with LALO20 coordinated symbolic accuracy.
    void test_lalo20_paired_legacy_common_paths() {
        const SizeType arity = 7u;
        const auto x1 = EffectiveScalarMultivariateFunction::coordinate(arity, 0u);
        const auto x2 = EffectiveScalarMultivariateFunction::coordinate(arity, 1u);
        const auto x3 = EffectiveScalarMultivariateFunction::coordinate(arity, 2u);
        const auto x4 = EffectiveScalarMultivariateFunction::coordinate(arity, 3u);
        const auto x5 = EffectiveScalarMultivariateFunction::coordinate(arity, 4u);
        const auto x6 = EffectiveScalarMultivariateFunction::coordinate(arity, 5u);
        const auto x7 = EffectiveScalarMultivariateFunction::coordinate(arity, 6u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            (14*x3-9*x1)/10, (25*x5-15*x2)/10, (6*x7-8*x2*x3)/10,
            2-13*x3*x4/10, 7*x1/10-x4*x5, (3*x1-31*x6)/10,
            (18*x6-15*x2*x7)/10});
        // ExactBoxType endpoints must be exactly representable dyadics;
        // these outward bounds closely enclose the decimal LALO20 chart.
        const ExactBoxType chart{{1.189453125_x,1.2109375_x},
                                 {1.0390625_x,1.060546875_x},
                                 {1.4892578125_x,1.5107421875_x},
                                 {2.3896484375_x,2.41015625_x},
                                 {0.9892578125_x,1.0107421875_x},
                                 {0.08984375_x,0.1103515625_x},
                                 {0.439453125_x,0.4609375_x}};
        // Coordinated reach/endpoint composition budgets require a carried
        // graded-threshold policy, as in LALO20's accepted benchmark modes.
        const Sweeper<FloatDP> carried_sweeper =
            GradedThresholdSweeper<FloatDP>(dp, 6u, FloatDP(ExactDouble(1e-9), dp));
        const auto initial = ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, carried_sweeper);
        const SymbolicRemainderPolicy symbolic_policy(32u);
        const auto symbolic = make_taylor_function_with_remainder(initial, symbolic_policy);
        const StepSizeType cap(0.00390625_x);
        const FloatDP target(ExactDouble(0.05), dp);
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>(7u, target),
                                       std::vector<FloatDP>(7u, target)},
            2u, true, CoordinatedDurationConfiguration{cap, 2u},
            CoordinatedLocalAccuracyConfiguration{target, 2u, true}};
        GradedTaylorSeriesIntegrator prototype(StepMaximumError(1e-7));
        prototype.set_minimum_spacial_order(5u);
        prototype.set_maximum_spacial_order(5u);
        prototype.set_minimum_temporal_order(5u);
        prototype.set_maximum_temporal_order(5u);
        prototype.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
        // Continuation steps without an explicit initial map use the solver's
        // factory to prepare a carried projection; keep that factory policy
        // compatible with the coordinated composition budget as well.
        prototype.set_sweeper(carried_sweeper);
        prototype.set_remainder_policy(symbolic_policy);

        auto paths = Ariadne::Benchmarking::make_implementation_path_trials(prototype, "paired");
        ARIADNE_TESTING_EXPECT_EQUAL(paths.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(paths[0u].name, std::string("legacy"));
        ARIADNE_TESTING_EXPECT_EQUAL(paths[1u].name, std::string("common"));
        // Composition targets must be independent of native local retuning.
        for (bool control_local : {true, false}) {
            auto selected = settings;
            if (!control_local) selected.local.reset();
            for (const auto& path : paths) {
                CoordinatedIntegrationController controller(selected);
                const auto first = controller.step(*path.solver,
                    ValidatedIntegrationRequest(field, symbolic, suggest(cap)));
                const auto check = [&](const ValidatedIntegrationStep& result) {
                    const auto report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), true);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition().has_value(), path.name == "common");
                    ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->physical_targets.size(), 7u);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->certified_physical_errors.size(), 7u);
                    for (SizeType i = 0u; i != 7u; ++i) {
                        ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->physical_targets[i], target);
                        ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[i] <= target);
                    }
                    ARIADNE_TESTING_REQUIRE(!report.reaches.empty());
                    for (const auto& reach : report.reaches) {
                        ARIADNE_TESTING_PROVE(reach.complete);
                        ARIADNE_TESTING_EXPECT_EQUAL(reach.physical_targets.size(), 7u);
                        ARIADNE_TESTING_EXPECT_EQUAL(reach.certified_physical_errors.size(), 7u);
                        for (SizeType i = 0u; i != 7u; ++i)
                            ARIADNE_TESTING_PROVE(reach.certified_physical_errors[i] <= target);
                    }
                };
                check(first);
                Ariadne::Benchmarking::require_implementation_path(first, path.name == "common");
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    Ariadne::Benchmarking::require_implementation_path(first, path.name != "common"));
                const auto second = controller.step(*path.solver,
                    ValidatedIntegrationRequest(field, first, suggest(cap)));
                check(second);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
            }
        }
    }

    //! \brief Qualify composition-only DP dispatch in both mapped representations and frames.
    void test_dp_composition_only_paths() {
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const FloatDP target(0.015625_x, dp);
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0x1p-15_x, dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(
            ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const CoordinatedAccuracyConfiguration settings{
            {std::vector<FloatDP>{target}, std::vector<FloatDP>{target}},
            1u, true, CoordinatedDurationConfiguration{cap, 2u}, std::nullopt};
        for (bool symbolic : {false, true}) {
            for (bool affine : {false, true}) {
                TaylorSeriesIntegrator prototype(StepMaximumError(1e-7), sweeper,
                    DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
                if (symbolic) prototype.set_remainder_policy(SymbolicRemainderPolicy(16u));
                if (affine)
                    prototype.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
                auto paths = Ariadne::Benchmarking::make_implementation_path_trials(prototype, "paired");
                for (const auto& path : paths) {
                    CoordinatedIntegrationController controller(settings);
                    const auto check = [&](const ValidatedIntegrationStep& result) {
                        const auto report = controller.last_attempt_summary();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition().has_value(), path.name == "common");
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_affine_continuation(), affine);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.reaches.size(), result.reach_models().size());
                        ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                        ARIADNE_TESTING_REQUIRE(report.endpoint->certified_physical_errors.size() == 1u);
                        ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[0u] <= target);
                        for (const auto& reach : report.reaches) {
                            ARIADNE_TESTING_PROVE(reach.complete);
                            ARIADNE_TESTING_REQUIRE(reach.certified_physical_errors.size() == 1u);
                            ARIADNE_TESTING_PROVE(reach.certified_physical_errors[0u] <= target);
                        }
                        const auto value = result.evolve_model()(Vector<X>{X(0u, dp)});
                        ARIADNE_TESTING_PROVE(refines(X(Dyadic(result.final_time()), dp), value[0u]));
                    };
                    const auto first = controller.step(*path.solver, ValidatedIntegrationRequest(field, mapping, suggest(cap)));
                    check(first);
                    const auto second = controller.step(*path.solver, ValidatedIntegrationRequest(field, first, suggest(cap)));
                    check(second);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                    ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
                }
            }
        }
    }

    //! \brief Equal totals do not establish an equal carried step schedule.
    void test_paired_carried_work_schedule() {
        using Ariadne::Benchmarking::CarriedStepWork;
        using Ariadne::Benchmarking::first_carried_work_difference;
        const StepSizeType cap(0.125_x), half(0.0625_x);
        const std::vector<CarriedStepWork> legacy{{cap, cap, half, 1u, 1u}, {cap, cap, cap, 2u, 0u}};
        auto common = legacy;
        ARIADNE_TESTING_PROVE(!first_carried_work_difference(legacy, common).has_value());
        common[0u].accepted = cap;
        common[1u].accepted = half;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 0u);
        common = legacy;
        common[0u].controller_retries = 0u;
        common[1u].controller_retries = 1u;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 0u);
        common = legacy;
        common[1u].reach_patches = 1u;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 1u);
        common = legacy;
        common[1u].dispatched = half;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 1u);
        common = legacy;
        common.pop_back();
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 1u);
    }

    //! \brief Compare complete physical endpoint boxes without conflating width or time.
    void test_paired_carried_endpoint_quality() {
        using Ariadne::Benchmarking::compare_carried_endpoint_boxes;
        const StepSizeType time(0.125_x), earlier(0.0625_x);
        const ExactBoxType wide{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const ExactBoxType narrow{{-0.5_x, 0.5_x}, {-1.0_x, 1.0_x}};
        const ExactBoxType shifted{{0.0_x, 2.0_x}, {-1.0_x, 1.0_x}};
        const ExactBoxType one_dimensional{{-1.0_x, 1.0_x}};
        const auto compare = [&](const ExactBoxType& legacy, const ExactBoxType& common) {
            return std::string(compare_carried_endpoint_boxes(time, legacy, time, common));
        };
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, wide), std::string("equal"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, narrow), std::string("common-inside-legacy"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(narrow, wide), std::string("legacy-inside-common"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, shifted), std::string("incomparable"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, one_dimensional), std::string("incompatible-dimension"));
        ARIADNE_TESTING_EXPECT_EQUAL(
            std::string(compare_carried_endpoint_boxes(time, wide, earlier, wide)),
            std::string("different-time"));
    }

    //! \brief Compare reach slab ranges only on the same exact charts.
    void test_paired_carried_reach_quality() {
        using Ariadne::Benchmarking::CarriedReachBox;
        using Ariadne::Benchmarking::compare_carried_reach_boxes;
        using Ariadne::Benchmarking::same_carried_reach_boxes;
        const ExactBoxType first{{-1.0_x, 1.0_x}, {0.0_x, 0.125_x}};
        const ExactBoxType second{{-1.0_x, 1.0_x}, {0.125_x, 0.25_x}};
        const ExactBoxType wide{{-1.0_x, 1.0_x}};
        const ExactBoxType narrow{{-0.5_x, 0.5_x}};
        const ExactBoxType shifted{{0.0_x, 2.0_x}};
        const std::vector<CarriedReachBox> legacy{
            {first, wide}, {second, wide}, {first, narrow}, {second, wide}};
        auto common = legacy;
        ARIADNE_TESTING_PROVE(same_carried_reach_boxes(legacy, common));
        common[1u].bounds = narrow;
        common[2u].bounds = wide;
        common[3u].bounds = shifted;
        const auto comparison = compare_carried_reach_boxes(legacy, common);
        ARIADNE_TESTING_REQUIRE(comparison.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->equal, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->common_inside, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->legacy_inside, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->incomparable, 1u);
        ARIADNE_TESTING_PROVE(!same_carried_reach_boxes(legacy, common));
        common = legacy;
        common[1u].domain = first;
        ARIADNE_TESTING_PROVE(!compare_carried_reach_boxes(legacy, common).has_value());
        common = legacy;
        common[1u].bounds = second;
        ARIADNE_TESTING_PROVE(!compare_carried_reach_boxes(legacy, common).has_value());
        common = legacy;
        common.pop_back();
        ARIADNE_TESTING_PROVE(!compare_carried_reach_boxes(legacy, common).has_value());
    }

    //! \brief Compare explicit profile invocation counters without claiming full operation equivalence.
    void test_paired_profile_count_signature() {
        using Ariadne::Benchmarking::compare_carried_profile_counts;
        IntegrationDetail::AffineStepProfile legacy, common;
        auto comparison = compare_carried_profile_counts(legacy, common);
        ARIADNE_TESTING_PROVE(comparison.equal());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.legacy_stage_calls, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.common_event_calls, 0u);

        const auto generation = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::ProducerGeneration);
        const auto composition = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::CompositionKernel);
        const auto covering = static_cast<std::size_t>(IntegrationDetail::AffineProfileEvent::CoveringAccepted);
        legacy.measurements[generation].calls = 3u;
        common.measurements[generation].calls = 3u;
        legacy.events[covering] = 2u;
        common.events[covering] = 2u;
        comparison = compare_carried_profile_counts(legacy, common);
        ARIADNE_TESTING_PROVE(comparison.equal());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.legacy_stage_calls, 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.legacy_event_calls, 2u);

        common.measurements[composition].calls = 4u;
        common.events[covering] = 1u;
        comparison = compare_carried_profile_counts(legacy, common);
        ARIADNE_TESTING_PROVE(!comparison.equal());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.stage_differences, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.event_differences, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.common_stage_calls, 7u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.common_event_calls, 1u);
    }

    //! \brief Detect profile invocation-count variation across measured rounds, ignoring time values.
    void test_stable_carried_profile_count_signature() {
        using Ariadne::Benchmarking::same_carried_profile_counts;
        IntegrationDetail::AffineStepProfile first, same, different;
        const auto generation = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::ProducerGeneration);
        const auto accepted = static_cast<std::size_t>(IntegrationDetail::AffineProfileEvent::CoveringAccepted);
        first.measurements[generation].calls = 4u;
        first.events[accepted] = 2u;
        same = first;
        same.measurements[generation].seconds = 0.125;
        ARIADNE_TESTING_PROVE(same_carried_profile_counts(first, same));
        different = first;
        different.measurements[generation].calls = 5u;
        ARIADNE_TESTING_PROVE(!same_carried_profile_counts(first, different));
        different = first;
        different.events[accepted] = 3u;
        ARIADNE_TESTING_PROVE(!same_carried_profile_counts(first, different));
    }

    //! \brief Aggregate only measured profile counts, excluding warmups and inclusive durations.
    void test_accumulate_carried_profile_counts() {
        using Ariadne::Benchmarking::accumulate_carried_profile_counts;
        IntegrationDetail::AffineStepProfile total, first, second;
        const auto generation = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::ProducerGeneration);
        const auto composition = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::CompositionKernel);
        const auto accepted = static_cast<std::size_t>(IntegrationDetail::AffineProfileEvent::CoveringAccepted);
        first.measurements[generation].calls = 2u;
        first.measurements[generation].seconds = 0.25;
        first.events[accepted] = 3u;
        second.measurements[generation].calls = 4u;
        second.measurements[composition].calls = 5u;
        second.measurements[composition].seconds = 0.5;
        second.events[accepted] = 7u;
        accumulate_carried_profile_counts(total, first);
        accumulate_carried_profile_counts(total, second);
        ARIADNE_TESTING_EXPECT_EQUAL(total.measurements[generation].calls, 6u);
        ARIADNE_TESTING_EXPECT_EQUAL(total.measurements[composition].calls, 5u);
        ARIADNE_TESTING_EXPECT_EQUAL(total.events[accepted], 10u);
        ARIADNE_TESTING_PROVE(total.measurements[generation].seconds == 0.0);
        ARIADNE_TESTING_PROVE(total.measurements[composition].seconds == 0.0);
    }

    //! \brief The ordinary carried benchmark selector preserves the chart and remainder on both paths.
    void test_ordinary_carried_benchmark_paths() {
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0x1p-15_x, dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(
            ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const TaylorSeriesIntegrator prototype(StepMaximumError(1e-7), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        for (bool symbolic : {false, true}) {
            auto trials = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "paired", symbolic, 16u);
            ARIADNE_TESTING_REQUIRE(trials.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(trials[0u].name, std::string("legacy"));
            ARIADNE_TESTING_EXPECT_EQUAL(trials[1u].name, std::string("common"));
            for (const auto& trial : trials) {
                const auto check = [&](const ValidatedIntegrationStep& step) {
                    Ariadne::Benchmarking::require_implementation_path(step, trial.name == "common");
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_symbolic_continuation(), symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), false);
                    ARIADNE_TESTING_REQUIRE(!step.reach_models().empty());
                    const auto value = step.evolve_model()(Vector<X>{X(0u, dp)});
                    ARIADNE_TESTING_PROVE(refines(X(Dyadic(step.final_time()), dp), value[0u]));
                };
                const auto first = trial.solver->step(ValidatedIntegrationRequest(field, mapping, suggest(cap)));
                check(first);
                const auto second = trial.solver->step(ValidatedIntegrationRequest(field, first, suggest(cap)));
                check(second);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
            }
        }
    }

    //! \brief Attribute the two local-map transformations without changing the certified result.
    void test_local_map_profile_stages() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedVectorMultivariateFunctionPatch mapping(
            ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const GradedTaylorPicardIntegrator prototype{StepMaximumError(1e-7), Order(8u)};
        auto baseline = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "common", false, 16u);
        auto measured = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "common", false, 16u);
        const ValidatedIntegrationRequest request(field, mapping, suggest(cap));
        const auto ordinary = baseline.front().solver->step(request);
        AffineStepProfile profile;
        const auto observed = [&]() {
            const ScopedAffineStepProfile scope(&profile);
            return measured.front().solver->step(request);
        }();
        Ariadne::Benchmarking::require_implementation_path(ordinary, true);
        Ariadne::Benchmarking::require_implementation_path(observed, true);
        const auto calls = [&](AffineProfileStage stage) {
            return profile.measurements[static_cast<std::size_t>(stage)].calls;
        };
        const auto restriction_calls = calls(AffineProfileStage::ProducerLocalForwardRestriction);
        const auto section_calls = calls(AffineProfileStage::ProducerLocalEndpointSection);
        const auto preparation_calls = calls(AffineProfileStage::ProducerLocalMapPreparation);
        ARIADNE_TESTING_PROVE(restriction_calls > 0u);
        ARIADNE_TESTING_PROVE(section_calls > 0u);
        ARIADNE_TESTING_PROVE(restriction_calls <= preparation_calls);
        ARIADNE_TESTING_PROVE(section_calls <= preparation_calls);
        const auto default_range_calls = calls(AffineProfileStage::ProducerInitialDefaultRange);
        const auto observation_calls = calls(AffineProfileStage::ProducerInitialBernsteinObservation);
        ARIADNE_TESTING_PROVE(default_range_calls > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(default_range_calls, observation_calls);
        ARIADNE_TESTING_PROVE(default_range_calls <= calls(AffineProfileStage::ProducerGeneration));
        ARIADNE_TESTING_EXPECT_EQUAL(observed.final_time().get_d(), ordinary.final_time().get_d());
        ARIADNE_TESTING_EXPECT_EQUAL(observed.evolve_model().domain(), ordinary.evolve_model().domain());
        ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(observed.evolve_model().range())) ==
                              cast_exact_box(UpperBoxType(ordinary.evolve_model().range())));
        ARIADNE_TESTING_EXPECT_EQUAL(observed.reach_models().size(), ordinary.reach_models().size());
        for (SizeType i = 0u; i != ordinary.reach_models().size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(observed.reach_models()[i].domain(), ordinary.reach_models()[i].domain());
            ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(observed.reach_models()[i].range())) ==
                                  cast_exact_box(UpperBoxType(ordinary.reach_models()[i].range())));
        }
    }

    //! \brief Observe the same initial-range operations at native MP precision.
    void test_native_mp_initial_observation_profile() {
        using namespace IntegrationDetail;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const FloatMP limit(0.0078125_x, precision);
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
            precision, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
        const ValidatedVectorMultivariateFunctionPatch mapping(Patch::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        GradedTaylorPicardIntegrator baseline{StepMaximumError(0.0078125), Order(4u)};
        GradedTaylorPicardIntegrator measured{StepMaximumError(0.0078125), Order(4u)};
        // This profile regression needs only a bounded graded step, not
        // the historical unlimited refinement of contracting MP radii.
        baseline.set_maximum_error_refinement_iterations(2u);
        measured.set_maximum_error_refinement_iterations(2u);
        baseline.set_native_mp_sweeper(sweeper);
        measured.set_native_mp_sweeper(sweeper);
        const ValidatedIntegrationRequest request(field, mapping, suggest(cap));
        const auto ordinary = baseline.step_native(request, limit);
        AffineStepProfile profile;
        const auto observed = [&]() {
            const ScopedAffineStepProfile scope(&profile);
            return measured.step_native(request, limit);
        }();
        const auto calls = [&](AffineProfileStage stage) {
            return profile.measurements[static_cast<std::size_t>(stage)].calls;
        };
        const auto default_range_calls = calls(AffineProfileStage::ProducerInitialDefaultRange);
        ARIADNE_TESTING_PROVE(default_range_calls > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(default_range_calls, calls(AffineProfileStage::ProducerInitialBernsteinObservation));
        ARIADNE_TESTING_PROVE(default_range_calls <= calls(AffineProfileStage::ProducerGeneration));
        ARIADNE_TESTING_EXPECT_EQUAL(observed.final_time(), ordinary.final_time());
        const auto compare = [&](const ValidatedVectorMultivariateFunctionPatch& a,
                                 const ValidatedVectorMultivariateFunctionPatch& b) {
            const auto* native_a = dynamic_cast<const Patch*>(a.raw_pointer());
            const auto* native_b = dynamic_cast<const Patch*>(b.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native_a != nullptr && native_b != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native_a->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(native_b->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(native_a->domain(), native_b->domain());
            const auto ra = native_a->range(), rb = native_b->range();
            ARIADNE_TESTING_REQUIRE(ra.dimension() == rb.dimension());
            for (SizeType i = 0u; i != ra.dimension(); ++i) {
                ARIADNE_TESTING_PROVE(ra[i].lower_bound().raw() == rb[i].lower_bound().raw());
                ARIADNE_TESTING_PROVE(ra[i].upper_bound().raw() == rb[i].upper_bound().raw());
            }
            ARIADNE_TESTING_PROVE(native_a->error().raw() == native_b->error().raw());
        };
        compare(observed.evolve_model(), ordinary.evolve_model());
        ARIADNE_TESTING_REQUIRE(observed.reach_models().size() == ordinary.reach_models().size());
        for (SizeType i = 0u; i != ordinary.reach_models().size(); ++i)
            compare(observed.reach_models()[i], ordinary.reach_models()[i]);
    }

    //! \brief Exercise actual CVDP/ROBE25 physical fixtures without running a performance benchmark.
    void check_application_carried_path(const std::string& selected_problem, bool symbolic,
                                        const std::string& selected_path) {
        SizeType matched_problems = 0u;
        const auto check_problem = [&](const std::string& problem, const IntegratorBase& prototype,
                                       const ValidatedVectorMultivariateFunction& field,
                                       const ValidatedVectorMultivariateFunctionPatch& mapping,
                                       double tolerance, const StepSizeType& cap, bool conserve_mass) {
            if (problem != selected_problem) return;
            ++matched_problems;
            const auto chart = mapping.domain();
            const auto accuracy = ApplicationBenchmark::carried_local_accuracy(tolerance);
            auto trials = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "paired", symbolic, 32u);
            ARIADNE_TESTING_REQUIRE(trials.size() == 2u);
            SizeType matched_paths = 0u;
            for (const auto& trial : trials) {
                if (trial.name != selected_path) continue;
                ++matched_paths;
                IntegrationDetail::CoordinatedAccuracyController controller(accuracy);
                const auto check = [&](const ValidatedIntegrationStep& step) {
                    const auto radius = ApplicationBenchmark::certified_carried_local_error(controller, mapping.result_size());
                    ARIADNE_TESTING_PROVE(radius <= accuracy.local->maximum_error);
                    Ariadne::Benchmarking::require_implementation_path(step, trial.name == "common");
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().result_size(), mapping.result_size());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_symbolic_continuation(), symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), false);
                    ARIADNE_TESTING_REQUIRE(!step.reach_models().empty());
                    ARIADNE_TESTING_REQUIRE(step.reach_time_index().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(*step.reach_time_index(), chart.dimension());
                    ARIADNE_TESTING_PROVE(step.time_step().get_d() > 0.0);
                    ARIADNE_TESTING_PROVE(step.time_step().get_d() <= cap.get_d());
                    const auto range = cast_exact_box(UpperBoxType(step.evolve_model().range()));
                    ARIADNE_TESTING_PROVE(!range.is_empty());
                    ARIADNE_TESTING_PROVE(range.is_bounded());
                    for (const auto& reach : step.reach_models()) {
                        const auto domain = reach.domain();
                        ARIADNE_TESTING_EXPECT_EQUAL(domain, product(chart, domain[chart.dimension()]));
                        const auto reach_range = cast_exact_box(UpperBoxType(reach.range()));
                        ARIADNE_TESTING_PROVE(!reach_range.is_empty());
                        ARIADNE_TESTING_PROVE(reach_range.is_bounded());
                    }
                    if (conserve_mass) {
                        const auto values = step.evolve_model()(Vector<X>(mapping.argument_size(), X(0u, dp)));
                        const auto mass = values[0u] + values[1u] + values[2u];
                        ARIADNE_TESTING_PROVE(refines(X(1u, dp), mass));
                    }
                };
                const auto advance = [&](const ValidatedIntegrationRequest& request, unsigned step_index) {
                    try {
                        return controller.step(*trial.solver, request);
                    } catch (const std::exception& failure) {
                        throw std::runtime_error(problem + "/" + trial.name +
                            (symbolic ? "/symbolic" : "/interval") + "/step-" +
                            std::to_string(step_index) + ": " + failure.what());
                    }
                };
                const auto first = advance(ValidatedIntegrationRequest(field, mapping, suggest(cap)), 1u);
                check(first);
                const auto second = advance(ValidatedIntegrationRequest(field, first, suggest(cap)), 2u);
                check(second);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
            }
            ARIADNE_TESTING_EXPECT_EQUAL(matched_paths, 1u);
        };
        const GradedTaylorSeriesIntegrator cvdp_solver{StepMaximumError(1e-7)};
        check_problem("CVDP/graded-series", cvdp_solver, ApplicationBenchmark::coupled_van_der_pol(),
                      ValidatedVectorMultivariateFunctionPatch(ApplicationBenchmark::cvdp_initial_state()),
                      1e-7, StepSizeType(0.0078125_x), false);
        const GradedTaylorSeriesIntegrator robe_solver{StepMaximumError(1e-10)};
        const ValidatedVectorMultivariateFunctionPatch robe_mapping(ApplicationBenchmark::robe25_initial_state());
        const StepSizeType robe_cap(0.0000152587890625_x);
        for (unsigned instance : {1u, 2u, 3u}) {
            check_problem("ROBE25-" + std::to_string(instance) + "/graded-series",
                          robe_solver, ApplicationBenchmark::robertson(instance), robe_mapping,
                          1e-10, robe_cap, true);
        }
        // Exercise the same three additional solver prototypes exposed in
        // both carried application executables on a representative ROBE25 instance.
        const auto additional = IntegratorBenchmark::make_supplemental_application_integrators(1e-10);
        ARIADNE_TESTING_REQUIRE(additional.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(additional[0u].key, std::string("taylor-picard"));
        ARIADNE_TESTING_EXPECT_EQUAL(additional[1u].key, std::string("taylor-series"));
        ARIADNE_TESTING_EXPECT_EQUAL(additional[2u].key, std::string("taylor-series-bounder"));
        for (const auto& entry : additional)
            check_problem("ROBE25-1/" + entry.key, *entry.integrator,
                          ApplicationBenchmark::robertson(1u), robe_mapping,
                          1e-10, robe_cap, true);

        // Complete the seven-method screening on one representative physical
        // instance, including both application exponential constructions.
        const GradedTaylorPicardIntegrator graded_picard{StepMaximumError(1e-10), Order(8u)};
        const PosteriorTaylorIntegrator posterior{StepMaximumError(1e-10)};
        const ExponentialSeriesIntegrator exponential_graded{
            StepMaximumError(1e-10), SpacialOrder(6u), TemporalOrder(8u),
            4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(3u), 0u,
            ExponentialResidualConstruction::GRADED,
            ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, 0u, false};
        const ExponentialSeriesIntegrator exponential_interpolated{
            StepMaximumError(1e-10), SpacialOrder(6u), TemporalOrder(8u),
            4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 2u,
            ExponentialResidualConstruction::INTERPOLATION,
            ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, 0u, false};
        const auto robe_field = ApplicationBenchmark::robertson(1u);
        check_problem("ROBE25-1/graded-picard", graded_picard, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        check_problem("ROBE25-1/posterior-taylor", posterior, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        check_problem("ROBE25-1/exponential-graded", exponential_graded, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        check_problem("ROBE25-1/exponential-interp", exponential_interpolated, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        ARIADNE_TESTING_EXPECT_EQUAL(matched_problems, 1u);
    }

    void test_application_cvdp_graded_series_interval_legacy() {
        check_application_carried_path("CVDP/graded-series", false, "legacy");
    }

    void test_application_cvdp_graded_series_interval_common() {
        check_application_carried_path("CVDP/graded-series", false, "common");
    }

    void test_application_cvdp_graded_series_symbolic_legacy() {
        check_application_carried_path("CVDP/graded-series", true, "legacy");
    }

    void test_application_cvdp_graded_series_symbolic_common() {
        check_application_carried_path("CVDP/graded-series", true, "common");
    }

    void test_application_robe25_1_graded_series_interval_legacy() {
        check_application_carried_path("ROBE25-1/graded-series", false, "legacy");
    }

    void test_application_robe25_1_graded_series_interval_common() {
        check_application_carried_path("ROBE25-1/graded-series", false, "common");
    }

    void test_application_robe25_1_graded_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/graded-series", true, "legacy");
    }

    void test_application_robe25_1_graded_series_symbolic_common() {
        check_application_carried_path("ROBE25-1/graded-series", true, "common");
    }

    void test_application_robe25_2_graded_series_interval_legacy() {
        check_application_carried_path("ROBE25-2/graded-series", false, "legacy");
    }

    void test_application_robe25_2_graded_series_interval_common() {
        check_application_carried_path("ROBE25-2/graded-series", false, "common");
    }

    void test_application_robe25_2_graded_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-2/graded-series", true, "legacy");
    }

    void test_application_robe25_2_graded_series_symbolic_common() {
        check_application_carried_path("ROBE25-2/graded-series", true, "common");
    }

    void test_application_robe25_3_graded_series_interval_legacy() {
        check_application_carried_path("ROBE25-3/graded-series", false, "legacy");
    }

    void test_application_robe25_3_graded_series_interval_common() {
        check_application_carried_path("ROBE25-3/graded-series", false, "common");
    }

    void test_application_robe25_3_graded_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-3/graded-series", true, "legacy");
    }

    void test_application_robe25_3_graded_series_symbolic_common() {
        check_application_carried_path("ROBE25-3/graded-series", true, "common");
    }

    void test_application_robe25_1_taylor_picard_interval_legacy() {
        check_application_carried_path("ROBE25-1/taylor-picard", false, "legacy");
    }

    void test_application_robe25_1_taylor_picard_interval_common() {
        check_application_carried_path("ROBE25-1/taylor-picard", false, "common");
    }

    void test_application_robe25_1_taylor_picard_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/taylor-picard", true, "legacy");
    }

    void test_application_robe25_1_taylor_picard_symbolic_common() {
        check_application_carried_path("ROBE25-1/taylor-picard", true, "common");
    }

    void test_application_robe25_1_taylor_series_interval_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series", false, "legacy");
    }

    void test_application_robe25_1_taylor_series_interval_common() {
        check_application_carried_path("ROBE25-1/taylor-series", false, "common");
    }

    void test_application_robe25_1_taylor_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series", true, "legacy");
    }

    void test_application_robe25_1_taylor_series_symbolic_common() {
        check_application_carried_path("ROBE25-1/taylor-series", true, "common");
    }

    void test_application_robe25_1_taylor_series_bounder_interval_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", false, "legacy");
    }

    void test_application_robe25_1_taylor_series_bounder_interval_common() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", false, "common");
    }

    void test_application_robe25_1_taylor_series_bounder_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", true, "legacy");
    }

    void test_application_robe25_1_taylor_series_bounder_symbolic_common() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", true, "common");
    }

    void test_application_robe25_1_graded_picard_interval_legacy() {
        check_application_carried_path("ROBE25-1/graded-picard", false, "legacy");
    }

    void test_application_robe25_1_graded_picard_interval_common() {
        check_application_carried_path("ROBE25-1/graded-picard", false, "common");
    }

    void test_application_robe25_1_graded_picard_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/graded-picard", true, "legacy");
    }

    void test_application_robe25_1_graded_picard_symbolic_common() {
        check_application_carried_path("ROBE25-1/graded-picard", true, "common");
    }

    void test_application_robe25_1_posterior_taylor_interval_legacy() {
        check_application_carried_path("ROBE25-1/posterior-taylor", false, "legacy");
    }

    void test_application_robe25_1_posterior_taylor_interval_common() {
        check_application_carried_path("ROBE25-1/posterior-taylor", false, "common");
    }

    void test_application_robe25_1_posterior_taylor_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/posterior-taylor", true, "legacy");
    }

    void test_application_robe25_1_posterior_taylor_symbolic_common() {
        check_application_carried_path("ROBE25-1/posterior-taylor", true, "common");
    }

    void test_application_robe25_1_exponential_graded_interval_legacy() {
        check_application_carried_path("ROBE25-1/exponential-graded", false, "legacy");
    }

    void test_application_robe25_1_exponential_graded_interval_common() {
        check_application_carried_path("ROBE25-1/exponential-graded", false, "common");
    }

    void test_application_robe25_1_exponential_graded_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/exponential-graded", true, "legacy");
    }

    void test_application_robe25_1_exponential_graded_symbolic_common() {
        check_application_carried_path("ROBE25-1/exponential-graded", true, "common");
    }

    void test_application_robe25_1_exponential_interp_interval_legacy() {
        check_application_carried_path("ROBE25-1/exponential-interp", false, "legacy");
    }

    void test_application_robe25_1_exponential_interp_interval_common() {
        check_application_carried_path("ROBE25-1/exponential-interp", false, "common");
    }

    void test_application_robe25_1_exponential_interp_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/exponential-interp", true, "legacy");
    }

    void test_application_robe25_1_exponential_interp_symbolic_common() {
        check_application_carried_path("ROBE25-1/exponential-interp", true, "common");
    }

    //! \brief Exercise correlated reconditioning across all seven production equation methods.
    void test_native_mp_correlated_reconditioning() {
        TaylorPicardIntegrator picard(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_native_mp_correlated_reconditioning(picard);
        Ariadne::Testing::for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr)
                check_native_mp_correlated_reconditioning(prototype);
        });
    }

    //! \brief Check native bounds even when reconditioning cannot allocate an error axis.
    void test_native_mp_bound_preflight_before_blocked_reconditioning() {
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const MultiplePrecision precision(128_bits), other(53_bits);
        const FloatMP limit(0.125_x, precision), radius(0.015625_x, precision),
            threshold(0.0078125_x, precision);
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
        auto state = Scalar::coordinate(chart, 0u, sweeper);
        state.model().set_error(FloatMPError(radius));
        const ValidatedIntegrationRequest request(field,
            ValidatedVectorMultivariateFunctionPatch(Patch({state})), suggest(h));
        const auto compatible = request.with_native_mp_bounding_box(Vector<B>{B(-1, 1, precision)});
        TaylorPicardIntegrator solver(StepMaximumError(1e-6));
        solver.set_native_mp_sweeper(sweeper);
        const TypedAdaptiveReconditioningPolicy<FloatMP> blocked({threshold, 1u});
        const auto valid = solver.step_reconditioned_native(compatible, limit, blocked, {true});
        ARIADNE_TESTING_PROVE(valid.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
        ARIADNE_TESTING_PROVE(!valid.step);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            solver.step_reconditioned_native(request.with_native_mp_bounding_box(Vector<B>{B(-1, 1, other)}),
                limit, blocked, {true}));
        const TypedCoordinatedAccuracyConfiguration<FloatMP> settings{
            {}, 0u, false, CoordinatedDurationConfiguration{h, 2u}};
        CoordinatedIntegrationControllerMP controller(settings, limit);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            controller.step_reconditioned(solver, request.with_native_mp_bounding_box(Vector<B>{B(-1, 1, other)}),
                blocked, {true}));
        const auto denied = controller.step_reconditioned(solver, compatible, blocked, {true});
        ARIADNE_TESTING_PROVE(denied.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
        ARIADNE_TESTING_PROVE(!denied.step);
    }

    //! \brief Directional certificates are native, carried across a changed chart, and independent of the controller.
    void check_native_mp_directional_continuation(const IntegratorBase& prototype) {
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1, x-x-1});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const B zero(0u, precision), one(1u, precision);
            const FloatMP limit(0.125_x, precision), radius(0.015625_x, precision), threshold(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
                precision, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const std::unique_ptr<IntegratorBase> owned(prototype.clone());
            auto& solver = *owned;
            solver.set_function_factory(factory);
            auto first_coordinate = Scalar::coordinate(chart, 0u, sweeper);
            first_coordinate.model().set_error(FloatMPError(radius));
            const Patch initial({first_coordinate, Scalar::coordinate(chart, 1u, sweeper)});
            const ValidatedIntegrationRequest request(field, ValidatedVectorMultivariateFunctionPatch(initial), suggest(h));
            solver.set_native_directional_directions(Matrix<B>(1u, 2u, one));
            solver.set_dynamic_directional_continuation(true);
            const TypedAdaptiveReconditioningPolicy<FloatMP> enabled({threshold});
            const TypedCoordinatedAccuracyConfiguration<FloatMP> settings{
                {}, 0u, false, CoordinatedDurationConfiguration{h, 2u}};
            for (bool symbolic : {false, true}) {
                if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
                else solver.set_remainder_policy(IntervalRemainderPolicy{});
                for (const auto strategy : {std::optional<AffinePreconditioningStrategy>{},
                    std::optional{AffinePreconditioningStrategy::TRANSLATE},
                    std::optional{AffinePreconditioningStrategy::QR}}) {
                    if (strategy) solver.set_affine_preconditioning(*strategy, ExactDouble(0.03125));
                    else solver.clear_affine_preconditioning();
                    const auto check = [&](const ValidatedIntegrationStep& step) {
                        const auto& rows = step.native_directional_continuations<FloatMP>();
                        ARIADNE_TESTING_REQUIRE(rows.size() == 2u);
                        ARIADNE_TESTING_PROVE(rows.front().dynamically_selected);
                        const auto& conserved = rows.back();
                        ARIADNE_TESTING_PROVE(!conserved.dynamically_selected);
                        ARIADNE_TESTING_EXPECT_EQUAL(conserved.direction[0u][0u], one);
                        ARIADNE_TESTING_EXPECT_EQUAL(conserved.direction[0u][1u], one);
                        const auto* endpoint = dynamic_cast<const Scalar*>(conserved.evolve_model.raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), step.evolve_model().domain());
                        ARIADNE_TESTING_EXPECT_EQUAL(conserved.reach_models.size(), step.reach_models().size());
                        for (SizeType i = 0u; i != conserved.reach_models.size(); ++i) {
                            const auto* reach = dynamic_cast<const Scalar*>(conserved.reach_models[i].raw_pointer());
                            ARIADNE_TESTING_REQUIRE(reach != nullptr);
                            ARIADNE_TESTING_EXPECT_EQUAL(reach->precision(), precision);
                            ARIADNE_TESTING_EXPECT_EQUAL(reach->domain(), step.reach_models()[i].domain());
                        }
                        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, step.directional_continuations());
                    };
                    const auto first = solver.step_native(request, limit);
                    check(first);
                    const auto& first_row = first.native_directional_continuations<FloatMP>().back();
                    const auto* before = dynamic_cast<const Scalar*>(first_row.evolve_model.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(before != nullptr);
                    const Vector<B> sample(2u, zero);
                    ARIADNE_TESTING_PROVE(refines(B(radius), (*before)(sample)));
                    ARIADNE_TESTING_PROVE(refines(-B(radius), (*before)(sample)));
                    CoordinatedIntegrationControllerMP controller(settings, limit);
                    const ValidatedIntegrationRequest next(field, first, suggest(h));
                    const auto accepted = controller.step_reconditioned(solver, next, enabled, {true, true});
                    ARIADNE_TESTING_PROVE(accepted.decision.status == ReconditioningDecisionStatus::Ready);
                    ARIADNE_TESTING_REQUIRE(accepted.step && accepted.decision.plan);
                    check(*accepted.step);
                    const auto target = accepted.decision.plan->target_domain();
                    ARIADNE_TESTING_PROVE(target.dimension() > chart.dimension());
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->evolve_model().domain(), target);
                    const auto third = controller.step(solver, ValidatedIntegrationRequest(field, *accepted.step, suggest(h)));
                    check(third);
                    const auto report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    const auto& third_row = third.native_directional_continuations<FloatMP>().back();
                    const auto* after = dynamic_cast<const Scalar*>(third_row.evolve_model.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(after != nullptr);
                    Vector<B> fibre(target.dimension(), B(-1, 1, precision));
                    fibre[0u] = zero;
                    fibre[1u] = zero;
                    ARIADNE_TESTING_PROVE(refines(B(radius), (*after)(fibre)));
                    ARIADNE_TESTING_PROVE(refines(-B(radius), (*after)(fibre)));
                    ARIADNE_TESTING_EXPECT_EQUAL(before->domain(), chart);
                    const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        solver.step_native(next, FloatMP(0.125_x, other)));
                }
            }
        }
    }

    //! \brief Exercise directional continuation across all seven production equation methods.
    void test_native_mp_directional_continuation() {
        TaylorPicardIntegrator picard(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_native_mp_directional_continuation(picard);
        Ariadne::Testing::for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr)
                check_native_mp_directional_continuation(prototype);
        });
    }

    //! \brief Force one temporal retry with a known native scalar radius.
    void test_interval_duration_controller() {
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType maximum(0.125_x), cap(0.03125_x);
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const CoordinatedAccuracyConfiguration settings{
            {},
            0u,
            false,
            CoordinatedDurationConfiguration{cap, 2u}
        };
        const AdaptiveReconditioningPolicy disabled({FloatDP(0.001953125_x, dp), std::nullopt, false});
        for (const bool affine: {false, true}) {
            TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
            solver.set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
            if (affine)
                solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-5));
            CoordinatedIntegrationController controller(settings);
            const auto first = controller.step(solver, ValidatedIntegrationRequest(field, domain, suggest(maximum)));
            const auto summary = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(summary.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.dispatched_duration.value(), cap);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), cap);
            ARIADNE_TESTING_PROVE(first.symbolic_continuation() == nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(first.has_affine_continuation(), affine);
            const auto continued = controller.step_reconditioned(
                solver, ValidatedIntegrationRequest(field, first, suggest(maximum)), disabled);
            ARIADNE_TESTING_REQUIRE(continued.step.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.decision.status, ReconditioningDecisionStatus::Disabled);
            const auto& second = *continued.step;
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), cap);
            ARIADNE_TESTING_PROVE(second.symbolic_continuation() == nullptr);
            const auto& rows = second.directional_continuations();
            ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
            const auto value = rows.front().evolve_model(Vector<X>(1u, X(0u, dp)));
            ARIADNE_TESTING_PROVE(refines(X(cap + cap, dp), value));
            const auto accepted = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(accepted.accepted);
            ARIADNE_TESTING_PROVE(accepted.reaches.empty());
            ARIADNE_TESTING_PROVE(!accepted.endpoint.has_value());
        }

        // An endpoint-only target still requests a composition certificate.
        const FloatDP target(0x1p-10_x, dp);
        auto endpoint_only = settings;
        endpoint_only.targets.endpoint = std::vector<FloatDP>{target};
        CoordinatedIntegrationController controller(endpoint_only);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0x1p-30_x, dp));
        const TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, graded, lipschitz_tolerance = 0.5_x, order = 8);
        const auto patch = ValidatedVectorMultivariateTaylorFunctionModelDP::identity(domain, graded);
        const ValidatedVectorMultivariateFunctionPatch mapping(patch);
        const auto step = controller.step(solver, ValidatedIntegrationRequest(field, mapping, suggest(maximum)));
        const auto summary = controller.last_attempt_summary();
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), cap);
        ARIADNE_TESTING_PROVE(summary.accepted && summary.reaches.empty());
        ARIADNE_TESTING_REQUIRE(summary.endpoint && summary.endpoint->complete);
        ARIADNE_TESTING_REQUIRE(summary.endpoint->certified_physical_errors.size() == 1u);
        ARIADNE_TESTING_PROVE(summary.endpoint->certified_physical_errors[0u] <= target);
    }

    void test_interval_local_accuracy_controller() {
        check_interval_accuracy_controller(false);
    }

    void test_interval_composition_accuracy_controller() {
        check_interval_accuracy_controller(true);
    }

    void check_interval_accuracy_controller(bool composition) {
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        class RadiusSolver : public TaylorSeriesIntegrator {
          public:
            RadiusSolver() : TaylorSeriesIntegrator(StepMaximumError(0.125), Order(8u)) {}
            RadiusSolver* clone() const override { return new RadiusSolver(*this); }

          protected:
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
                const auto duration = request.time_step();
                const auto domain = product(request.initial(), IntervalDomainType(0u, duration));
                const auto coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
                P patch({coordinates[0u] + coordinates[1u]});
                patch.model(0u).set_error(P::ErrorType((X(duration, dp) / X(4u, dp)).upper_raw()));
                return validated_integration_step(FlowStepModelType{ValidatedVectorMultivariateFunctionPatch(patch)},
                                                  Interval<StepSizeType>(StepSizeType(0u), duration), request.initial_time());
            }
        };
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType h(0.125_x);
        const FloatDP limit(0.0234375_x, dp);
        const Sweeper<FloatDP> carried = composition
                                           ? Sweeper<FloatDP>(GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold,
                                                                                           FloatDP(0.00000095367431640625_x, dp)))
                                           : Sweeper<FloatDP>(TrivialSweeper<FloatDP>(dp));
        auto initial = P::identity(domain, carried);
        initial.model(0u).set_error(P::ErrorType(FloatDP(0.0625_x, dp)));
        const ValidatedVectorMultivariateFunctionPatch mapping(initial);
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const std::vector<FloatDP> targets{limit};
        const CoordinatedAccuracyConfiguration settings{
            composition ? CoordinatedAccuracyTargets{targets, targets}
                        : CoordinatedAccuracyTargets{},
            1u, composition, CoordinatedDurationConfiguration{h, 2u},
            composition ? std::nullopt : std::optional(CoordinatedLocalAccuracyConfiguration{limit, 0u, true, std::nullopt, false}
              ),
            composition
        };
        const auto check_certificate = [&](const CoordinatedAccuracyAttemptSummary& summary,
                                           const ValidatedIntegrationStep& step) {
            ARIADNE_TESTING_EXPECT_EQUAL(summary.reaches.size(), composition ? step.reach_models().size() : 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.endpoint.has_value(), composition);
            if (composition) {
                ARIADNE_TESTING_REQUIRE(summary.endpoint.has_value());
                for (const auto& branch: summary.reaches) {
                    ARIADNE_TESTING_PROVE(branch.complete);
                    ARIADNE_TESTING_REQUIRE(branch.certified_physical_errors.size() == 1u);
                    ARIADNE_TESTING_PROVE(branch.certified_physical_errors[0u] <= limit);
                }
                ARIADNE_TESTING_PROVE(summary.endpoint->complete);
                ARIADNE_TESTING_REQUIRE(summary.endpoint->certified_physical_errors.size() == 1u);
                ARIADNE_TESTING_PROVE(summary.endpoint->certified_physical_errors[0u] <= limit);
            }
        };
        for (const bool affine: {false, true}) {
            RadiusSolver solver;
            solver.set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
            if (affine)
                solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.125));
            CoordinatedIntegrationController controller(settings);
            const auto first = controller.step(solver, ValidatedIntegrationRequest(field, mapping, suggest(h)));
            const auto summary = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(summary.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.rejected_attempt_count, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), hlf(h));
            ARIADNE_TESTING_PROVE(first.symbolic_continuation() == nullptr);
            const auto* native_endpoint = dynamic_cast<const P*>(first.evolve_model().raw_pointer());
            ARIADNE_TESTING_REQUIRE(native_endpoint != nullptr);
            ARIADNE_TESTING_PROVE(native_endpoint->model(0u).error().raw() > limit);
            check_certificate(summary, first);
            const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
            const auto accepted = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(accepted.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.rejected_attempt_count, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), hlf(h));
            ARIADNE_TESTING_PROVE(second.symbolic_continuation() == nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(second.has_affine_continuation(), affine);
            const auto value = second.evolve_model()(Vector<X>(1u, X(0u, dp)));
            ARIADNE_TESTING_PROVE(refines(X(h, dp), value[0u]));
            ARIADNE_TESTING_REQUIRE(second.directional_continuations().size() == 1u);
            check_certificate(accepted, second);
            if (composition) {
                const UpperBoxType bound{
                    {-1, 1}
                };
                bool rejected = false;
                try {
                    (void)controller.step(solver, ValidatedIntegrationRequest(field, second, h, bound));
                } catch (const CompositionAccuracyExceeded& failure) {
                    rejected = failure.reason() == CompositionAccuracyFailure::LocalError;
                }
                ARIADNE_TESTING_PROVE(rejected);
                const auto failed = controller.last_attempt_summary();
                ARIADNE_TESTING_PROVE(!failed.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(failed.rejected_attempt_count, 0u);
                ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            }
        }
    }

    void test_public_controller() {
        check_public_controller(false);
    }

    void test_directional_controller_retry() {
        check_public_controller(true);
    }

    void check_public_controller(bool directional) {
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        class RadiusSolver : public TaylorSeriesIntegrator {
          public:
            RadiusSolver() : TaylorSeriesIntegrator(StepMaximumError(0.125), Order(8u)) {}
            RadiusSolver* clone() const override { return new RadiusSolver(*this); }

          protected:
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
                const auto duration = request.time_step();
                const auto domain = product(request.initial(), IntervalDomainType(0u, duration));
                const auto coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
                P patch({coordinates[0u] + coordinates[2u], coordinates[1u] + coordinates[2u]});
                const FloatDP radius = (X(duration, dp) / X(4u, dp)).upper_raw();
                patch.model(0u).set_error(P::ErrorType(radius));
                return validated_integration_step(FlowStepModelType{ValidatedVectorMultivariateFunctionPatch(patch)},
                                                  Interval<StepSizeType>(StepSizeType(0u), duration), request.initial_time());
            }
        };
        const FloatDP budget(0.0234375_x, dp), threshold(0.00000095367431640625_x, dp);
        const StepSizeType h(0.125_x), start(0.5_x);
        const ExactBoxType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(16u);
        const auto state = SymbolicTaylorState::identity(domain, sweeper, policy);
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(2u, 1),
            EffectiveScalarMultivariateFunction::constant(2u, 1)};
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const std::vector<FloatDP> targets{budget, budget};
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::nullopt, targets},
            2u, true,
            CoordinatedDurationConfiguration{           h,      2u}
        };

        for (const bool affine: {false, true}) {
            RadiusSolver solver;
            solver.set_remainder_policy(policy);
            if (directional) {
                Matrix<X> direction(1u, 2u, X(1u, dp));
                direction[0u][1u] = X(-1, dp);
                solver.set_directional_directions(direction);
            }
            if (affine) {
                solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.25));
            }
            CoordinatedIntegrationController controller(settings);
            const auto initial_summary = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(!initial_summary.accepted);
            ARIADNE_TESTING_PROVE(!initial_summary.requested_duration.has_value());
            const ValidatedIntegrationRequest request(field, state, suggest(h), start);
            const auto result = controller.step(solver, request);
            const auto summary = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(summary.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), hlf(h));
            ARIADNE_TESTING_EXPECT_EQUAL(summary.requested_duration.value(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.dispatched_duration.value(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.local_duration.value(), hlf(h));
            ARIADNE_TESTING_EXPECT_EQUAL(summary.rejected_attempt_count, 1u);
            ARIADNE_TESTING_PROVE(summary.reaches.empty());
            ARIADNE_TESTING_REQUIRE(summary.endpoint.has_value());
            ARIADNE_TESTING_PROVE(summary.endpoint->complete);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.endpoint->physical_targets.size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(summary.endpoint->certified_physical_errors.size(), 2u);
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(summary.endpoint->physical_targets[i] == budget);
                ARIADNE_TESTING_PROVE(summary.endpoint->certified_physical_errors[i] <= budget);
            }
            ARIADNE_TESTING_PROVE(summary.reach_input_approximation_errors.empty());
            ARIADNE_TESTING_PROVE(summary.endpoint_input_approximation_errors.empty());
            const auto end = result.evolve_model()(Vector<X>(2u, X(0u, dp)));
            ARIADNE_TESTING_PROVE(refines(X(hlf(h), dp), end[0u]));
            ARIADNE_TESTING_PROVE(refines(X(hlf(h), dp), end[1u]));
            ARIADNE_TESTING_PROVE(result.has_affine_continuation() == affine);
            if (directional) {
                const auto& rows = result.directional_continuations();
                ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(rows.front().evolve_model.domain(), result.evolve_model().domain());
                const auto value = rows.front().evolve_model(Vector<X>(2u, X(0u, dp)));
                ARIADNE_TESTING_PROVE(refines(X(0u, dp), value));
                ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() < FloatDP(0.0009765625_x, dp));
            }

            auto fork = controller;
            fork.reset_history();
            ARIADNE_TESTING_PROVE(fork.propose_maximum_duration(h) == h);
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            const auto reset_summary = fork.last_attempt_summary();
            ARIADNE_TESTING_PROVE(reset_summary.accepted);
            fork = controller;
            ARIADNE_TESTING_PROVE(fork.propose_maximum_duration(h) == hlf(h));

            // Self-copy through a const reference preserves the retry history and certificate.
            const auto& alias = fork;
            auto& assigned = (fork = alias);
            ARIADNE_TESTING_PROVE(&assigned == &fork);
            ARIADNE_TESTING_EXPECT_EQUAL(fork.propose_maximum_duration(h), hlf(h));
            const auto self_assigned = fork.last_attempt_summary();
            ARIADNE_TESTING_PROVE(self_assigned.accepted);
            ARIADNE_TESTING_REQUIRE(self_assigned.endpoint.has_value());
            ARIADNE_TESTING_PROVE(self_assigned.endpoint->complete);

            // No temporal retry is permitted for a prescribed step.
            bool failed = false;
            try {
                (void)controller.step(solver, ValidatedIntegrationRequest(field, state, h, bound, start));
            } catch (const CompositionAccuracyExceeded& failure) {
                failed = failure.reason() == CompositionAccuracyFailure::LocalError;
            }
            ARIADNE_TESTING_PROVE(failed);
            const auto rejection = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(!rejection.accepted);
            ARIADNE_TESTING_REQUIRE(rejection.endpoint.has_value());
            ARIADNE_TESTING_PROVE(!rejection.endpoint->complete);
            ARIADNE_TESTING_EXPECT_EQUAL(rejection.endpoint->physical_targets.size(), 2u);
            ARIADNE_TESTING_PROVE(rejection.endpoint->certified_physical_errors.empty());
            ARIADNE_TESTING_EXPECT_EQUAL(rejection.rejected_attempt_count, 0u);
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            const auto fork_summary = fork.last_attempt_summary();
            ARIADNE_TESTING_PROVE(fork_summary.accepted);
            ARIADNE_TESTING_PROVE(summary.accepted && summary.endpoint->complete);

            const AdaptiveReconditioningPolicy disabled({budget, std::nullopt, false});
            const auto continued = controller.step_reconditioned(solver,
                                                                 ValidatedIntegrationRequest(field, result, suggest(h)), disabled);
            ARIADNE_TESTING_REQUIRE(continued.step.has_value());
            ARIADNE_TESTING_PROVE(continued.decision.status == ReconditioningDecisionStatus::Disabled);
            ARIADNE_TESTING_PROVE(!continued.initial_state.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.step->initial_time(), result.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.step->time_step(), hlf(h));
            const auto continued_summary = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(continued_summary.accepted);
            if (directional) {
                const auto& rows = continued.step->directional_continuations();
                ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
                const auto value = rows.front().evolve_model(Vector<X>(2u, X(0u, dp)));
                ARIADNE_TESTING_PROVE(refines(X(0u, dp), value));
                ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() < FloatDP(0.0009765625_x, dp));
            }
        }
    }

    //! \brief Consume a correlated inclusion across active reconditioning and three steps.
    //! \brief The same carried inclusion kernels work without a controller.
    void test_standalone_reconditioning() {
        using P = ReconditioningPlan::VectorPatch;
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0x1p-30_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        auto native = P::identity(domain, sweeper);
        native.model(0u).set_error(ErrorType(FloatDP(0.015625_x, dp)));
        const ValidatedVectorMultivariateFunctionPatch initial(native);
        const auto coordinate = factory.create_coordinate(domain, 0u);
        const auto clock = coordinate + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinate;
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field{time + parameter};
        const StepSizeType h(0.03125_x);
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        const AdaptiveReconditioningPolicy blocked({FloatDP(0.001953125_x, dp), 1u});
        for (const bool symbolic: {false, true}) {
            TaylorSeriesIntegrator solver(step_maximum_error = 1e-8, order = 8);
            solver.set_function_factory(factory);
            if (symbolic)
                solver.set_remainder_policy(SymbolicRemainderPolicy(32u));
            solver.set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
            for (const bool affine: {false, true}) {
                if (affine)
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                else
                    solver.clear_affine_preconditioning();
                const auto request = ValidatedIntegrationRequest::with_conditioning(field, initial, clock, parameters, suggest(h));
                const auto rejected = solver.step_reconditioned(request, blocked);
                ARIADNE_TESTING_PROVE(!rejected.step);
                ARIADNE_TESTING_EXPECT_EQUAL(rejected.decision.status, ReconditioningDecisionStatus::ParameterLimitBlocked);
                const auto accepted = solver.step_reconditioned(request, enabled);
                ARIADNE_TESTING_REQUIRE(accepted.step && accepted.initial_state && accepted.initial_clock && accepted.parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.decision.status, ReconditioningDecisionStatus::Ready);
                const auto& step = *accepted.step;
                const auto& rows = step.directional_continuations();
                ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(rows.front().evolve_model.domain(), step.evolve_model().domain());
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_state->domain(), accepted.initial_clock->domain());
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_state->domain(), accepted.parameters->domain());
                ARIADNE_TESTING_PROVE(accepted.initial_state->argument_size() > domain.dimension());
                ARIADNE_TESTING_PROVE((step.symbolic_continuation() != nullptr) == symbolic);
                ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), affine);
                const auto next_clock = step.endpoint_clock_map(*accepted.initial_clock);
                const auto next_parameters = step.lift_map_to_endpoint_domain(*accepted.parameters);
                const auto next = solver.step(ValidatedIntegrationRequest::with_conditioning(
                    field, step, next_clock, next_parameters, suggest(h)));
                Vector<X> sample(next.evolve_model().argument_size(), X(0u, dp));
                sample[0u] = X(0.125_x, dp);
                const X elapsed(step.time_step() + next.time_step(), dp);
                const auto value = next.evolve_model()(sample);
                ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp) + 3 * elapsed + sqr(elapsed) / 2, value[0u]));
                ARIADNE_TESTING_EXPECT_EQUAL(initial.domain(), domain);
            }
        }
    }

    //! \brief Coordinated reconditioning rejects a caller-supplied affine local bound.
    void test_coordinated_reconditioning_affine_bound_rejection() {
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-8, order = 8);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        const StepSizeType h(0.03125_x);
        const CoordinatedAccuracyConfiguration settings{
            {},
            0u,
            false,
            CoordinatedDurationConfiguration{StepSizeType(0.015625_x), 2u}
        };
        CoordinatedIntegrationController controller(settings);
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        auto bounded = ValidatedIntegrationRequest(field, initial, h, bound);
        bounded.set_affine_local_bound(bound);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      controller.step_reconditioned(solver, bounded, enabled));
    }

    //! \brief Malformed reconditioning requests are rejected up front.
    void test_reconditioning_contract_violations() {
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-8, order = 8);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        const auto request = ValidatedIntegrationRequest(field, initial, StepSizeType(0.03125_x), bound);
        // A protection mask with the wrong dimension is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step_reconditioned(request, enabled, {true, false}));
        // A caller-supplied affine local bound is rejected.
        auto bounded = request;
        bounded.set_affine_local_bound(bound);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_reconditioned(bounded, enabled));
        // A symbolic initial map without the symbolic remainder policy is rejected.
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto state = SymbolicTaylorState::identity(initial, sweeper, SymbolicRemainderPolicy(16u));
        const auto symbolic_request = ValidatedIntegrationRequest(field, state, StepSizeType(0.03125_x), bound);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_reconditioned(symbolic_request, enabled));
    }

    void test_standalone_symbolic_directional_inclusion() {
        using P = ReconditioningPlan::VectorPatch;
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0x1p-30_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        const ValidatedVectorMultivariateFunctionPatch initial(P::identity(domain, graded));
        const auto coordinate = factory.create_coordinate(domain, 0u);
        const auto clock = coordinate + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinate;
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            BoxDomainType{{-4, 4}}, IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{
            {-2, 2}
        };
        TaylorMultifunctionIntegrator first_order;
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        for (auto* solver: {static_cast<IntegratorBase*>(&first_order), static_cast<IntegratorBase*>(&high_order)}) {
            solver->set_function_factory(factory);
            solver->set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
            for (const bool symbolic: {false, true}) {
                if (symbolic)
                    solver->set_remainder_policy(SymbolicRemainderPolicy(32u));
                else
                    solver->set_remainder_policy(IntervalRemainderPolicy{});
                for (const bool affine: {false, true}) {
                    if (affine)
                        solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                    else
                        solver->clear_affine_preconditioning();
                    const auto first = solver->step(ValidatedIntegrationRequest::with_conditioning(
                        field_ref, initial, clock, parameters, h, bound));
                    const auto second = solver->step(ValidatedIntegrationRequest::with_conditioning(
                        field_ref, first, first.endpoint_clock_map(clock),
                        first.lift_map_to_endpoint_domain(parameters), h, bound));
                    ARIADNE_TESTING_PROVE((second.symbolic_continuation() != nullptr) == symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.has_affine_continuation(), affine);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
                    for (const auto* step: {&first, &second}) {
                        const auto& rows = step->directional_continuations();
                        ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
                        ARIADNE_TESTING_EXPECT_EQUAL(rows.front().evolve_model.domain(), step->evolve_model().domain());
                        ARIADNE_TESTING_EXPECT_EQUAL(rows.front().reach_models.size(), step->reach_models().size());
                        for (SizeType i = 0u; i != rows.front().reach_models.size(); ++i)
                            ARIADNE_TESTING_EXPECT_EQUAL(rows.front().reach_models[i].domain(), step->reach_models()[i].domain());
                    }
                    const auto end = second.evolve_model().domain();
                    Vector<X> sample(end.dimension(), X(0u, dp));
                    for (SizeType i = 0u; i != end.dimension(); ++i)
                        sample[i] = cast_singleton(end[i]);
                    sample[0u] = X(0.125_x, dp);
                    const X elapsed(h + h, dp);
                    const X centre = sample[0u] + 3 * elapsed + sqr(elapsed) / 2;
                    const X radius = X(0.125_x, dp) * elapsed;
                    const auto value = second.directional_continuations().front().evolve_model(sample);
                    ARIADNE_TESTING_PROVE(refines(centre - radius, value));
                    ARIADNE_TESTING_PROVE(refines(centre + radius, value));
                }
            }
        }
    }

    //! \brief Interval budgets exclude inherited and high-order intrinsic input errors.
    void test_interval_inclusion_composition_accuracy() {
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const FloatDP inherited(0.015625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        auto native_initial = P::identity(domain, graded);
        native_initial.model(0u).set_error(P::ErrorType(inherited));
        const ValidatedVectorMultivariateFunctionPatch initial(native_initial);
        const auto coordinate = factory.create_coordinate(domain, 0u);
        const auto clock = coordinate + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinate;
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ExactBoxType fixed{
            {0.5_x, 1.5_x}
        };
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                time + parameter + input
        }),
            BoxDomainType{{-4, 4}}, IntervalDomainType(1, 4), fixed,
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorMultifunctionIntegrator first_order;
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        const std::vector<FloatDP> budgets{target};
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{budgets, budgets},
            0u, true, std::nullopt,
            std::nullopt, true
        };
        const AdaptiveReconditioningPolicy disabled({FloatDP(0.001953125_x, dp), std::nullopt, false});
        for (auto* solver: {static_cast<IntegratorBase*>(&first_order), static_cast<IntegratorBase*>(&high_order)}) {
            const bool high = solver == &high_order;
            solver->set_function_factory(factory);
            solver->set_remainder_policy(IntervalRemainderPolicy{});
            solver->set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
            for (const bool affine: {false, true}) {
                if (affine)
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-5));
                else
                    solver->clear_affine_preconditioning();
                CoordinatedIntegrationController controller(settings);
                const auto check_step = [&](const ValidatedIntegrationStep& step) {
                    const auto summary = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(summary.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                    ARIADNE_TESTING_PROVE(step.symbolic_continuation() == nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), affine);
                    ARIADNE_TESTING_EXPECT_EQUAL(summary.reaches.size(), step.reach_models().size());
                    ARIADNE_TESTING_REQUIRE(summary.endpoint.has_value());
                    ARIADNE_TESTING_PROVE(summary.endpoint->complete);
                    ARIADNE_TESTING_REQUIRE(summary.endpoint->certified_physical_errors.size() == 1u);
                    ARIADNE_TESTING_PROVE(summary.endpoint->certified_physical_errors[0u] <= target);
                    for (const auto& branch: summary.reaches) {
                        ARIADNE_TESTING_PROVE(branch.complete);
                        ARIADNE_TESTING_REQUIRE(branch.certified_physical_errors.size() == 1u);
                        ARIADNE_TESTING_PROVE(branch.certified_physical_errors[0u] <= target);
                    }
                    if (high) {
                        ARIADNE_TESTING_REQUIRE(summary.reach_input_approximation_errors.size() == 1u);
                        ARIADNE_TESTING_REQUIRE(summary.endpoint_input_approximation_errors.size() == 1u);
                        ARIADNE_TESTING_PROVE(summary.reach_input_approximation_errors[0u] > target);
                    } else {
                        ARIADNE_TESTING_PROVE(summary.reach_input_approximation_errors.empty());
                        ARIADNE_TESTING_PROVE(summary.endpoint_input_approximation_errors.empty());
                    }
                    ARIADNE_TESTING_REQUIRE(step.directional_continuations().size() == 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.directional_continuations().front().evolve_model.domain(),
                                                 step.evolve_model().domain());
                };
                const auto first = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, initial, clock, parameters, h, bound));
                check_step(first);
                const auto* native = dynamic_cast<const P*>(first.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_PROVE(native->model(0u).error().raw() > target);
                const auto second = controller.step_reconditioned(*solver, ValidatedIntegrationRequest::with_conditioning(field_ref, first, first.endpoint_clock_map(clock), first.lift_map_to_endpoint_domain(parameters), h, bound), disabled);
                ARIADNE_TESTING_REQUIRE(second.step.has_value());
                check_step(*second.step);
                const X elapsed(h + h, dp);
                const X displacement = X(3u, dp) * elapsed + sqr(elapsed) / 2;
                const X radius = X(0.125_x, dp) * elapsed + X(inherited);
                const auto range = cast_singleton(second.step->evolve()[0u]);
                ARIADNE_TESTING_PROVE(refines(displacement - radius, range));
                ARIADNE_TESTING_PROVE(refines(displacement + radius, range));
                ARIADNE_TESTING_PROVE(second.step->evolve_model().argument_size() >= first.evolve_model().argument_size());

                // Active and blocked reconditioning use the same accepted
                // source chart, including the correlated clock and parameters.
                const auto carried = first.evolve_model().domain();
                const auto continuation = ValidatedIntegrationRequest::with_conditioning(
                    field_ref, first, first.endpoint_clock_map(clock),
                    first.lift_map_to_endpoint_domain(parameters), h, bound);
                const AdaptiveReconditioningPolicy blocked_policy({FloatDP(0.001953125_x, dp), 1u});
                const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
                const auto fork = controller;
                const auto blocked = controller.step_reconditioned(*solver, continuation, blocked_policy);
                ARIADNE_TESTING_PROVE(blocked.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
                ARIADNE_TESTING_PROVE(!blocked.step && !blocked.initial_state);
                const auto failed = controller.last_attempt_summary();
                ARIADNE_TESTING_PROVE(!failed.accepted && failed.reaches.empty() && !failed.endpoint);
                const auto fork_report = fork.last_attempt_summary();
                ARIADNE_TESTING_PROVE(fork_report.accepted);
                const auto ready = controller.step_reconditioned(*solver, continuation, enabled);
                ARIADNE_TESTING_PROVE(ready.decision.status == ReconditioningDecisionStatus::Ready);
                ARIADNE_TESTING_REQUIRE(ready.step && ready.initial_state && ready.initial_clock && ready.parameters && ready.decision.plan);
                check_step(*ready.step);
                const auto changed = ready.decision.plan->target_domain();
                ARIADNE_TESTING_EXPECT_EQUAL(ready.initial_state->domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(ready.initial_clock->domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(ready.parameters->domain(), changed);
                const auto expected = ready.decision.plan->apply(*native, ready.decision.state_error_slots);
                Vector<X> sample(changed.dimension(), X(0u, dp));
                for (SizeType i = 0u; i != changed.dimension(); ++i)
                    sample[i] = cast_singleton(changed[i]);
                ARIADNE_TESTING_PROVE(refines(expected(sample)[0u], (*ready.initial_state)(sample)[0u]));
                ARIADNE_TESTING_PROVE(refines((*ready.initial_state)(sample)[0u], expected(sample)[0u]));
                const auto ready_range = cast_singleton(ready.step->evolve()[0u]);
                ARIADNE_TESTING_PROVE(refines(displacement - radius, ready_range));
                ARIADNE_TESTING_PROVE(refines(displacement + radius, ready_range));
                const auto third = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, *ready.step, ready.step->endpoint_clock_map(*ready.initial_clock),
                                                                ready.step->lift_map_to_endpoint_domain(*ready.parameters), h, bound));
                check_step(third);
                const X third_elapsed(h + h + h, dp);
                const X third_displacement = X(3u, dp) * third_elapsed + sqr(third_elapsed) / 2;
                const X third_radius = X(0.125_x, dp) * third_elapsed + X(inherited);
                const auto third_range = cast_singleton(third.evolve()[0u]);
                ARIADNE_TESTING_PROVE(refines(third_displacement - third_radius, third_range));
                ARIADNE_TESTING_PROVE(refines(third_displacement + third_radius, third_range));
                ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), carried);

                // Fresh timed requests use the same controller, retaining fixed
                // parameter coordinates without treating them as new input axes.
                controller.reset_history();
                const auto timed_first = controller.step(*solver, ValidatedIntegrationRequest(
                                                                      field_ref, domain, StepSizeType(2u), h, fixed, bound));
                check_step(timed_first);
                const auto timed_second = controller.step(*solver, ValidatedIntegrationRequest(
                                                                       field_ref, timed_first, h, bound));
                check_step(timed_second);
                ARIADNE_TESTING_EXPECT_EQUAL(timed_second.initial_time(), timed_first.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(timed_second.constant_parameter_domain(), fixed);

                // An absent numerical target is not an absent intrinsic
                // certificate. Prescribed duration bypasses the proposed cap.
                const CoordinatedAccuracyConfiguration duration_settings{
                    {},
                    0u,
                    false,
                    CoordinatedDurationConfiguration{hlf(h), 2u}
                };
                CoordinatedIntegrationController duration_only(duration_settings);
                const auto unbudgeted = duration_only.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                        field_ref, initial, clock, parameters, h, bound));
                const auto evidence = duration_only.last_attempt_summary();
                ARIADNE_TESTING_PROVE(evidence.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(unbudgeted.time_step(), h);
                ARIADNE_TESTING_PROVE(evidence.reaches.empty() && !evidence.endpoint);
                if (high) {
                    ARIADNE_TESTING_REQUIRE(evidence.reach_input_approximation_errors.size() == 1u);
                    ARIADNE_TESTING_REQUIRE(evidence.endpoint_input_approximation_errors.size() == 1u);
                    ARIADNE_TESTING_PROVE(evidence.reach_input_approximation_errors[0u] > target);
                } else {
                    ARIADNE_TESTING_PROVE(evidence.reach_input_approximation_errors.empty());
                    ARIADNE_TESTING_PROVE(evidence.endpoint_input_approximation_errors.empty());
                }
                ARIADNE_TESTING_REQUIRE(unbudgeted.directional_continuations().size() == 1u);
            }
        }
    }

    void test_public_conditioned_inclusion_continuation() {
        check_public_conditioned_inclusion_continuation(false);
    }

    void test_directional_conditioned_inclusion_reconditioning() {
        check_public_conditioned_inclusion_continuation(true);
    }

    void check_public_conditioned_inclusion_continuation(bool directional) {
        using P = ReconditioningPlan::VectorPatch;
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-4, 4}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const FloatDP inherited(0.015625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        auto native_initial = P::identity(domain, graded);
        native_initial.model(0u).set_error(ErrorType(inherited));
        const ValidatedVectorMultivariateFunctionPatch initial(native_initial);
        const auto coordinate = factory.create_coordinate(domain, 0u);
        const auto clock = coordinate + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinate;
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            states,
            IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorMultifunctionIntegrator first_order;
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        const AdaptiveReconditioningPolicy blocked_policy({FloatDP(0.001953125_x, dp), 1u});
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}},
            2u, false, std::nullopt
        };
        for (auto* solver: {static_cast<IntegratorBase*>(&first_order), static_cast<IntegratorBase*>(&high_order)}) {
            const SizeType fresh = solver == &high_order ? 1u : 0u;
            solver->set_function_factory(factory);
            solver->set_remainder_policy(SymbolicRemainderPolicy(32u));
            if (directional)
                solver->set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
            for (const bool affine: {false, true}) {
                if (affine) {
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                } else {
                    solver->clear_affine_preconditioning();
                }
                CoordinatedIntegrationController controller(settings);
                const auto check_summary = [&](const ValidatedIntegrationStep& step) {
                    const auto report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_REQUIRE(report.local_duration.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(report.local_duration.value(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.rejected_attempt_count, 0u);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.reaches.size(), step.reach_models().size());
                    ARIADNE_TESTING_REQUIRE(report.endpoint.has_value());
                    const auto check_branch = [&](const CoordinatedBranchCertificate& branch) {
                        ARIADNE_TESTING_PROVE(branch.complete);
                        ARIADNE_TESTING_REQUIRE(branch.physical_targets.size() == 1u);
                        ARIADNE_TESTING_REQUIRE(branch.certified_physical_errors.size() == 1u);
                        ARIADNE_TESTING_PROVE(branch.physical_targets[0u] == target);
                        ARIADNE_TESTING_PROVE(branch.certified_physical_errors[0u] <= target);
                    };
                    for (const auto& branch: report.reaches) {
                        check_branch(branch);
                    }
                    check_branch(*report.endpoint);
                    if (fresh != 0u) {
                        ARIADNE_TESTING_REQUIRE(report.reach_input_approximation_errors.size() == 1u);
                        ARIADNE_TESTING_REQUIRE(report.endpoint_input_approximation_errors.size() == 1u);
                        ARIADNE_TESTING_PROVE(report.reach_input_approximation_errors[0u] > target);
                    } else {
                        ARIADNE_TESTING_PROVE(report.reach_input_approximation_errors.empty());
                        ARIADNE_TESTING_PROVE(report.endpoint_input_approximation_errors.empty());
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), affine);
                    if (directional) {
                        const auto& rows = step.directional_continuations();
                        ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
                        const auto& row = rows.front();
                        ARIADNE_TESTING_EXPECT_EQUAL(row.evolve_model.domain(), step.evolve_model().domain());
                        ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models.size(), step.reach_models().size());
                        for (SizeType i = 0u; i != row.reach_models.size(); ++i)
                            ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models[i].domain(), step.reach_models()[i].domain());
                        ARIADNE_TESTING_PROVE(refines(X(1u, dp), row.direction[0u][0u]));
                    }
                };
                const auto first = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, initial, clock, parameters, h, bound));
                check_summary(first);
                const auto carried = first.evolve_model().domain();
                const auto next_clock = first.endpoint_clock_map(clock);
                const auto next_parameters = first.lift_map_to_endpoint_domain(parameters);
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field_ref, first, next_clock, next_parameters, h, bound);
                const auto fork = controller;
                const auto auxiliary_map = P::identity(carried, graded).get(0u);
                const std::vector<ReconditioningAuxiliaryMap> auxiliary{
                    {auxiliary_map, false}
                };
                const auto blocked = controller.step_reconditioned(*solver, request, blocked_policy, {}, auxiliary);
                ARIADNE_TESTING_PROVE(blocked.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
                ARIADNE_TESTING_PROVE(!blocked.step && !blocked.initial_clock && !blocked.parameters && !blocked.initial_state);
                ARIADNE_TESTING_PROVE(blocked.auxiliary.empty());
                const auto blocked_report = controller.last_attempt_summary();
                ARIADNE_TESTING_PROVE(!blocked_report.accepted && !blocked_report.local_duration.has_value());
                ARIADNE_TESTING_PROVE(blocked_report.reaches.empty() && !blocked_report.endpoint.has_value());
                const auto fork_report = fork.last_attempt_summary();
                ARIADNE_TESTING_PROVE(fork_report.accepted);

                const auto accepted = controller.step_reconditioned(*solver, request, enabled, {}, auxiliary);
                ARIADNE_TESTING_PROVE(accepted.decision.status == ReconditioningDecisionStatus::Ready);
                ARIADNE_TESTING_REQUIRE(accepted.step.has_value());
                ARIADNE_TESTING_REQUIRE(accepted.initial_clock.has_value());
                ARIADNE_TESTING_REQUIRE(accepted.parameters.has_value());
                ARIADNE_TESTING_REQUIRE(accepted.initial_state.has_value());
                ARIADNE_TESTING_REQUIRE(accepted.decision.plan.has_value());
                ARIADNE_TESTING_REQUIRE(accepted.auxiliary.size() == 1u);
                const auto& step = *accepted.step;
                check_summary(step);
                const auto changed = accepted.decision.plan->target_domain();
                ARIADNE_TESTING_PROVE(changed.dimension() > carried.dimension());
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_clock->domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameters->domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_state->domain(), changed);
                const auto expected_source = accepted.decision.plan->apply_symbolic(
                                                                       first.symbolic_continuation()->evolve_model())
                                                 .materialize();
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_state->result_size(), expected_source.result_size());
                // Source queries must see the actual exposed symbolic
                // directions, not an independently abstracted scalar error.
                Vector<X> source_sample(changed.dimension(), X(0u, dp));
                for (SizeType i = 0u; i != changed.dimension(); ++i) {
                    source_sample[i] = cast_singleton(changed[i]);
                }
                const auto check_start = [&]() {
                    const auto actual_start = (*accepted.initial_state)(source_sample);
                    const auto expected_start = expected_source(source_sample);
                    for (SizeType i = 0u; i != actual_start.size(); ++i) {
                        ARIADNE_TESTING_PROVE(refines(actual_start[i], expected_start[i]));
                        ARIADNE_TESTING_PROVE(refines(expected_start[i], actual_start[i]));
                    }
                };
                check_start();
                for (SizeType i = accepted.decision.plan->retained_axes().size(); i != changed.dimension(); ++i) {
                    source_sample[i] = X(-1, dp);
                    check_start();
                    source_sample[i] = X(1, dp);
                    check_start();
                    source_sample[i] = X(0, dp);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.auxiliary[0u].domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_parameter_domain(0u), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(step.endpoint_added_parameter_domain(changed).dimension(), fresh);
                ARIADNE_TESTING_REQUIRE(step.reach_models().size() == 1u);
                const auto& reach = step.reach_models()[0u];
                const auto reach_clock = step.reach_clock_map(0u, *accepted.initial_clock);
                const auto reach_parameters = step.lift_map_to_reach_domain(0u, *accepted.parameters);
                const ValidatedScalarMultivariateFunctionPatch transformed_auxiliary(accepted.auxiliary[0u]);
                const auto reach_auxiliary = step.lift_map_to_reach_domain(0u, transformed_auxiliary);
                const auto elapsed_map = step.reach_elapsed_time_map(0u);
                ARIADNE_TESTING_EXPECT_EQUAL(reach_clock.domain(), reach.domain());
                ARIADNE_TESTING_EXPECT_EQUAL(reach_parameters.domain(), reach.domain());
                ARIADNE_TESTING_EXPECT_EQUAL(reach_auxiliary.domain(), reach.domain());
                const auto endpoint_clock = step.endpoint_clock_map(*accepted.initial_clock);
                const auto endpoint_parameters = step.lift_map_to_endpoint_domain(*accepted.parameters);
                const auto endpoint_auxiliary = step.lift_map_to_endpoint_domain(transformed_auxiliary);
                const auto endpoint_domain = step.evolve_model().domain();
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint_clock.domain(), endpoint_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint_parameters.domain(), endpoint_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint_auxiliary.domain(), endpoint_domain);
                const SizeType time = step.reach_time_index().value();
                ARIADNE_TESTING_EXPECT_EQUAL(time, changed.dimension());
                for (const X& x0: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                    Vector<X> sample(reach.argument_size(), X(0u, dp));
                    const auto reach_domain = reach.domain();
                    for (SizeType i = 0u; i != reach_domain.dimension(); ++i) {
                        sample[i] = cast_singleton(reach_domain[i]);
                    }
                    sample[0u] = x0;
                    sample[time] = X(step.initial_time() + hlf(h) - step.reach_time_offset(), dp);
                    const X elapsed(h + hlf(h), dp);
                    const auto joint = reach_clock(sample) + reach_parameters(sample)[0u];
                    ARIADNE_TESTING_PROVE(refines(X(3u, dp) + elapsed, joint));
                    ARIADNE_TESTING_PROVE(joint.upper_raw() - joint.lower_raw() < target);
                    ARIADNE_TESTING_PROVE(refines(X(hlf(h), dp), elapsed_map(sample)));
                    ARIADNE_TESTING_PROVE(refines(x0, reach_auxiliary(sample)));
                    const X centre = x0 + 3 * elapsed + sqr(elapsed) / 2;
                    const X radius = X(inherited) + X(0.125_x, dp) * elapsed;
                    const auto value = reach(sample)[0u];
                    ARIADNE_TESTING_PROVE(refines(centre - radius, value) && refines(centre + radius, value));

                    Vector<X> endpoint_sample(endpoint_domain.dimension(), X(0u, dp));
                    for (SizeType i = 0u; i != endpoint_domain.dimension(); ++i) {
                        endpoint_sample[i] = cast_singleton(endpoint_domain[i]);
                    }
                    endpoint_sample[0u] = x0;
                    const auto endpoint_joint = endpoint_clock(endpoint_sample) + endpoint_parameters(endpoint_sample)[0u];
                    ARIADNE_TESTING_PROVE(refines(X(3u, dp) + X(h + h, dp), endpoint_joint));
                    ARIADNE_TESTING_PROVE(endpoint_joint.upper_raw() - endpoint_joint.lower_raw() < target);
                    ARIADNE_TESTING_PROVE(refines(x0, endpoint_auxiliary(endpoint_sample)));
                }

                const auto third = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, step, endpoint_clock, endpoint_parameters, h, bound));
                check_summary(third);
                ARIADNE_TESTING_EXPECT_EQUAL(third.endpoint_added_parameter_domain(endpoint_domain).dimension(), fresh);
                ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), carried);
                ARIADNE_TESTING_EXPECT_EQUAL(clock.domain(), domain);
            }
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    // Each CTest invocation registers a complete one-case suite, rather
    // than treating a filtered (partial) Testing run as a full success.
    std::string selected;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && std::string_view(argv[1]) == "--case") {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << "--case requires an exact controller test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_coordinated_integration_controller"
        : "test_coordinated_integration_controller." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define COORDINATED_CONTROLLER_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestCoordinatedIntegrationController, method);    \
        ++registered;                                                            \
    }
#include "coordinated_integration_controller_cases.inc"
#undef COORDINATED_CONTROLLER_CASE
    if (registered == 0u) {
        std::cerr << "Unknown controller test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
