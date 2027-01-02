/***************************************************************************
 *            tests/test_composition_accuracy.cpp
 *
 *  Copyright  2026  Luca Geretti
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

/** @file tests/test_composition_accuracy.cpp
 *  @brief Common composition accuracy, error budgets and recovery regressions.
 */

#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../src/coordinated_accuracy_controller.hpp"
#include "../src/native_parameter_step.hpp"
#include "../src/native_interval_affine_frame.hpp"
#include "../src/native_affine_completion.hpp"
#include "../src/step_orchestration.hpp"
#include "../src/numerical_producer.hpp"
#include "../src/affine_step_profile.hpp"
#include "../src/bounding_search_context.hpp"
#include "../src/posterior_flow_evidence.hpp"
#include "../src/series_flow_evidence.hpp"
#include "../src/picard_flow_evidence.hpp"
#include "function/formula.hpp"
#include "function/taylor_function.hpp"
#include "integration/posterior_correction.hpp"
#include "integration/coordinated_integration_controller.hpp"
#include "ariadne-integration.hpp"
#include "ariadne-testing.hpp"
#include "logging/test_runner.hpp"
#include "common_equation_producers.hpp"
#include "native_parameter_test_support.hpp"
#include "native_proof_test_fixture.hpp"
#include "step_orchestration_test_support.hpp"

using namespace Ariadne;

namespace {

using Ariadne::Testing::for_each_common_equation_producer;

using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPBounds;
using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPModel;
using Ariadne::Testing::NativeParameterSupport::native_test_error;
using Ariadne::Testing::NativeParameterSupport::BoundingCandidate;

using IntegrationDetail::NativeParameterStepTrial;
using IntegrationDetail::certify_native_parameter_step;

using Ariadne::Testing::NativeParameterSupport::NativeProofFixture;

using Ariadne::Testing::NativeParameterSupport::AlternativeProducerFixture;
using Ariadne::Testing::NativeParameterSupport::Candidate;
using Ariadne::Testing::NativeParameterSupport::make_candidate;
using Ariadne::Testing::NativeParameterSupport::certify_correction;

class TestCompositionAccuracy : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Real mapped numerical producer with independent controlled branches.
    void check_prepared_interval_composition_budget(const IntegratorBase& prototype, bool check_unsupported) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        // The carried map owns the Horner policy, independently of the
        // native numerical producer's sweeper. Function's budgeted
        // composition requires a graded threshold with a hard degree cap.
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        auto polynomial = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const FloatDP radius(0.03125_x, dp), reach_budget(0.0009765625_x, dp),
                      endpoint_budget(0.00048828125_x, dp);
        polynomial.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(polynomial);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, Real(1))});
        const StepSizeType h(0.03125_x);
        const auto request = ValidatedIntegrationRequest(field, mapping, suggest(h));

        // Unsupported carried properties are an explicit contract error,
        // not an accuracy rejection that may consume a numerical retry.
        // Keep this case separate from the valid composition regression.
        if (check_unsupported) {
            auto unsupported = NativeParameterTestDPModel::identity(chart, sweeper);
            unsupported.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
            const ValidatedVectorMultivariateFunctionPatch unsupported_mapping(unsupported);
            TaylorSeriesIntegrator unsupported_solver(StepMaximumError(0.01), sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
            NumericalProducerTestAccess::enable(unsupported_solver, 1u, ParameterPartitionPolicy::STATIC);
            const CoordinatedAccuracyConfiguration unsupported_settings{
                {std::nullopt, std::vector<FloatDP>{endpoint_budget}}, 1u, false, std::nullopt,
                CoordinatedLocalAccuracyConfiguration{reach_budget, 1u, false, std::nullopt, false}};
            CoordinatedAccuracyController unsupported_controller(unsupported_settings);
            ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                unsupported_controller.step(unsupported_solver,
                    ValidatedIntegrationRequest(field, unsupported_mapping, suggest(h))),
                "Composition budget requires a carried sweeper supporting graded threshold trials");
            ARIADNE_TESTING_PROVE(!unsupported_controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(unsupported_controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_PROVE(!unsupported.properties().supports_graded_threshold_trials());
        }

        for (const bool control_reach : {false, true}) {
            for (const bool control_endpoint : {false, true}) {
                if (!control_reach && !control_endpoint) continue;
                std::unique_ptr<IntegratorBase> local(prototype.clone());
                auto& solver = *local;
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.local_accuracy_settings();
                ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                const CoordinatedAccuracyConfiguration settings{
                    {control_reach ? std::optional(std::vector<FloatDP>{reach_budget}) : std::nullopt,
                     control_endpoint ? std::optional(std::vector<FloatDP>{endpoint_budget}) : std::nullopt},
                    0u, false, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{reach_budget, 0u, false, std::nullopt, false}};
                CoordinatedAccuracyController controller(settings);
                const auto accepted = controller.step(solver, request);
                const auto& report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(report.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
                ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint.has_value(), control_endpoint);
                ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(),
                    control_reach ? accepted.reach_models().size() : SizeType(0u));
                const auto check = [&](const auto& record, const FloatDP& budget) {
                    ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                    ARIADNE_TESTING_REQUIRE(record.certified_scalar_errors.size() == 1u);
                    ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] <= budget);
                    ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] < radius);
                    ARIADNE_TESTING_REQUIRE(record.composition.attempts.size() == 1u);
                    ARIADNE_TESTING_PROVE(!record.composition.attempts[0u].empty());
                };
                for (const auto& reach : report.record.reaches) check(reach, reach_budget);
                if (report.record.endpoint) check(*report.record.endpoint, endpoint_budget);
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    const auto value = accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                    ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(h, dp) - NativeParameterTestDPBounds(radius), value));
                    ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(h, dp) + NativeParameterTestDPBounds(radius), value));
                    for (const auto& reach : accepted.reach_sections(hlf(h))) {
                        const auto mid = reach(Vector<NativeParameterTestDPBounds>{sample})[0u];
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(hlf(h), dp) - NativeParameterTestDPBounds(radius), mid));
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(hlf(h), dp) + NativeParameterTestDPBounds(radius), mid));
                    }
                }
                ARIADNE_TESTING_PROVE(native_test_error(accepted.evolve_model()) >= radius);
                ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                const auto* carried = dynamic_cast<const NativeParameterTestDPModel*>(accepted.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(carried != nullptr);
                ARIADNE_TESTING_PROVE(carried->properties().supports_graded_threshold_trials());
                ARIADNE_TESTING_REQUIRE(carried->properties().absolute_sweep_threshold().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().absolute_sweep_threshold(), threshold);
                ARIADNE_TESTING_REQUIRE(carried->properties().hard_degree_cap().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().hard_degree_cap(), DegreeType(4u));
            }
        }
    }

    void test_prepared_interval_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_interval_composition_budget(solver, true);
    }

    //! \brief Box-only controlled steps prepare the original chart once,
    //! using the baseline carried policy rather than the retuned producer.
    void check_prepared_implicit_composition_chart(bool symbolic) {
        using namespace IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{0.25_x, 0.5_x}};
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{-2, 2}};
        const FloatDP budget(0.0009765625_x, dp);
        const CoordinatedAccuracyConfiguration settings{
            {std::vector<FloatDP>{budget}, std::vector<FloatDP>{budget}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp),
                0u, false, 1024u, false}};
        for (bool timed : {false, true}) {
            const auto one = EffectiveScalarMultivariateFunction::constant(1u, Real(1));
            const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
            const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
            const ValidatedVectorMultivariateFunction field(timed
                ? EffectiveVectorMultivariateFunction{time + a}
                : EffectiveVectorMultivariateFunction{one});
            const auto fixed_parameters = timed ? parameters : ExactBoxType(0u);
            const auto chart = product(initial, fixed_parameters);
            for (bool affine : {false, true}) {
                for (bool adaptive : {false, true}) {
                    TaylorSeriesIntegrator solver(StepMaximumError(0.01), graded,
                        DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
                    if (symbolic)
                        solver.set_remainder_policy(SymbolicRemainderPolicy(32u));
                    if (affine)
                        solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                    NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                    const auto baseline = solver.step_maximum_error();
                    const auto request = timed
                        ? (adaptive ? ValidatedIntegrationRequest(field, initial, start, suggest(h), parameters)
                                    : ValidatedIntegrationRequest(field, initial, start, h, parameters, bound))
                        : (adaptive ? ValidatedIntegrationRequest(field, initial, suggest(h), start)
                                    : ValidatedIntegrationRequest(field, initial, h, bound, start));
                    ARIADNE_TESTING_PROVE(!request.has_initial_mapping());
                    CoordinatedAccuracyController controller(settings);
                    const auto check_step = [&](const ValidatedIntegrationStep& step) {
                        const auto& report = controller.last_attempt();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain(), fixed_parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.has_explicit_time(), timed);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), affine);
                        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.symbolic_continuation() != nullptr, symbolic);
                        if (symbolic) {
                            const auto& state = step.symbolic_continuation()->evolve_model();
                            ARIADNE_TESTING_EXPECT_EQUAL(state.domain(), chart);
                            ARIADNE_TESTING_EXPECT_EQUAL(state.remainder_policy().max_generators, 32u);
                            ARIADNE_TESTING_PROVE(state.properties().supports_graded_threshold_trials());
                        }
                        const auto* carried = dynamic_cast<const NativeParameterTestDPModel*>(step.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(carried != nullptr);
                        ARIADNE_TESTING_PROVE(carried->properties().supports_graded_threshold_trials());
                        ARIADNE_TESTING_REQUIRE(carried->properties().absolute_sweep_threshold().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().absolute_sweep_threshold(), threshold);
                        ARIADNE_TESTING_REQUIRE(carried->properties().hard_degree_cap().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().hard_degree_cap(), DegreeType(4u));
                        if (affine) {
                            ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                            const auto& physical = *report.affine_record;
                            ARIADNE_TESTING_REQUIRE(physical.endpoint.has_value());
                            ARIADNE_TESTING_PROVE(composition_certificate(*physical.endpoint).complete());
                            ARIADNE_TESTING_PROVE(physical.endpoint->composition.physical_total_error[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(physical.reaches.size(), step.reach_models().size());
                            for (const auto& reach : physical.reaches) {
                                ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                                ARIADNE_TESTING_PROVE(reach.composition.physical_total_error[0u] <= budget);
                            }
                        } else {
                            ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                            ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
                            ARIADNE_TESTING_PROVE(report.record.endpoint->certified_scalar_errors[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(), step.reach_models().size());
                            for (const auto& reach : report.record.reaches) {
                                ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                                ARIADNE_TESTING_PROVE(reach.certified_scalar_errors[0u] <= budget);
                            }
                        }
                        const auto middle = step.initial_time() + hlf(h);
                        const auto sections = step.reach_sections(middle);
                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                        for (const NativeParameterTestDPBounds& x : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                            for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp)}) {
                                const auto sample = timed ? Vector<NativeParameterTestDPBounds>{x, p} : Vector<NativeParameterTestDPBounds>{x};
                                const auto exact = [&](const StepSizeType& instant) {
                                    const NativeParameterTestDPBounds elapsed(instant - start, dp);
                                    return timed ? x + (NativeParameterTestDPBounds(start, dp) + p) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp)
                                                 : x + elapsed;
                                };
                                ARIADNE_TESTING_PROVE(refines(exact(step.final_time()), step.evolve_model()(sample)[0u]));
                                for (const auto& section : sections)
                                    ARIADNE_TESTING_PROVE(refines(exact(middle), section(sample)[0u]));
                            }
                        }
                        ARIADNE_TESTING_EXPECT_EQUAL(solver.step_maximum_error(), baseline);
                    };
                    const auto first = controller.step(solver, request);
                    ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                    check_step(first);
                    const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    check_step(second);
                    ARIADNE_TESTING_PROVE(!request.has_initial_mapping());
                }
            }
        }

        // The implicit projection must not silently invent a graded policy.
        TaylorSeriesIntegrator unsupported(StepMaximumError(0.01), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        if (symbolic)
            unsupported.set_remainder_policy(SymbolicRemainderPolicy(32u));
        NumericalProducerTestAccess::enable(unsupported, 1u, ParameterPartitionPolicy::STATIC);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, Real(1))});
        CoordinatedAccuracyController controller(settings);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
            controller.step(unsupported, ValidatedIntegrationRequest(field, initial, suggest(h))),
            "Composition budget requires a carried sweeper supporting graded threshold trials");
        ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
    }

    void test_prepared_implicit_composition_chart() {
        check_prepared_implicit_composition_chart(false);
    }

    //! \brief Identical implicit projection and controller contract for symbolic continuation.
    void test_prepared_implicit_symbolic_composition_chart() {
        check_prepared_implicit_composition_chart(true);
    }

    //! \brief Real mandatory Horner tails reject the coarsened and restored
    //! coverings before the common transaction reduces the time cap.
    void test_prepared_horner_rollback_retry() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x), smaller(0.125_x);
        const FloatDP zero(0u, dp), budget(0.0029296875_x, dp);
        const Sweeper<FloatDP> native_sweeper = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 1u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried_sweeper));
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction zero_field(EffectiveVectorMultivariateFunction{stationary, stationary});
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});

        // An exact-polynomial producer fixture isolates the common driver
        // from bounder/order heuristics. The controlled candidate is the
        // analytical flow (x+t*y^2,y), not a manufactured rejection.
        struct ExactCandidate {
            StepSizeType duration;
            StepSizeType start;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps points;
            std::shared_ptr<const NativeParameterAdditiveComposition> operands;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        bool seed = true;
        std::vector<StepSizeType> generations;
        std::vector<ExactBoxType> proofs;
        std::vector<SizeType> covering_sizes;
        const auto generate = [&](const FixedNumericalRequest& request) {
            const auto dt = request.time_step();
            if (!seed) generations.push_back(dt);
            const auto time = ExactIntervalType(0u, dt);
            const auto coordinates = NativeParameterTestDPModel::identity(chart, native_sweeper);
            const auto tube_coordinates = NativeParameterTestDPModel::identity(product(chart, ExactBoxType{time}), native_sweeper);
            const auto p = coordinates.get(0u), q = coordinates.get(1u);
            const auto u = tube_coordinates.get(0u), v = tube_coordinates.get(1u), t = tube_coordinates.get(2u);
            const NativeParameterTestDPModel endpoint({seed ? p : p + sqr(q) * NativeParameterTestDPBounds(dt, dp), q});
            const NativeParameterTestDPModel reach({seed ? u : u + t * sqr(v), v});
            const auto& carried = request.initial_mapping();
            auto operands = std::make_shared<const NativeParameterAdditiveComposition>(
                NativeParameterAdditiveComposition{{native_additive_branch(reach, carried,
                    ExactBoxType(0u), 2u, time)}, native_additive_branch(endpoint, carried,
                    ExactBoxType(0u), std::nullopt, std::nullopt)});
            return std::optional(ExactCandidate{dt, request.initial_time(), carried,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands)});
        };
        const auto certify = [&](const ExactCandidate&, const ExactBoxType& leaf)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            if (!seed) proofs.push_back(leaf);
            // Seed geometry with a deliberately conservative root proof
            // of the exact identity, but exact child proofs. In the actual
            // Horner experiment every local polynomial is exact.
            const auto radius = seed && definitely(leaf == chart) ? FloatDP(0.25_x, dp) : zero;
            return NativeParameterErrorProof<SizeType>{0u, {{{radius, zero}}, {radius, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            if (!seed) covering_sizes.push_back(covering.size());
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands);
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 1u, ParameterPartitionPolicy::STATIC);
        const auto initial = NumericalProducerTestAccess::accept_prepared(fixture,
            PreparedNumericalStep(ValidatedIntegrationRequest(zero_field, mapping, suggest(smaller))));
        ARIADNE_TESTING_REQUIRE(initial.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(initial.parameter_partition()->maximum_depth(), 1u);
        const auto original_leaves = initial.parameter_partition()->subdomains();
        seed = false;
        NumericalProducerTestAccess::enable(fixture, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        const auto request = ValidatedIntegrationRequest(field, initial, suggest(h));
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{budget, zero}}, 1u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.125_x, dp), 1u, false, std::nullopt, false}};
        CoordinatedAccuracyController controller(settings);
        const auto check_result = [&](const ValidatedIntegrationStep& result, const auto& report) {
            ARIADNE_TESTING_PROVE(report.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), smaller);
            ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
            ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
            const auto& rejected = report.rejected_steps.front();
            ARIADNE_TESTING_PROVE(rejected.reason == CompositionAccuracyFailure::HornerError);
            ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::ShorterDuration);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.output, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, smaller);
            ARIADNE_TESTING_REQUIRE(rejected.record.endpoint.has_value());
            const auto& failed = *rejected.record.endpoint;
            ARIADNE_TESTING_PROVE(!failed.accepted);
            ARIADNE_TESTING_REQUIRE(failed.composition.failed_output.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(*failed.composition.failed_output, 0u);
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts.empty());
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts[0u].empty());
            ARIADNE_TESTING_PROVE(failed.composition.attempts[0u].back().raw() > failed.allocation.horner_targets[0u]);
            ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
            ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
            ARIADNE_TESTING_PROVE(report.record.endpoint->certified_scalar_errors[0u] <= budget);
            ARIADNE_TESTING_PROVE(report.record.reaches.empty());
            for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& q : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    const auto value = result.evolve_model()(Vector<NativeParameterTestDPBounds>{p, q});
                    ARIADNE_TESTING_PROVE(refines(p + NativeParameterTestDPBounds(smaller, dp) * sqr(q), value[0u]));
                    ARIADNE_TESTING_PROVE(refines(q, value[1u]));
                }
            }
        };
        const auto result = controller.step(fixture, request);
        check_result(result, controller.last_attempt());
        ARIADNE_TESTING_REQUIRE(generations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[1u], smaller);
        ARIADNE_TESTING_REQUIRE(covering_sizes.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(covering_sizes[0u], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(covering_sizes[1u], 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(covering_sizes[2u], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 6u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(initial.parameter_partition()->subdomains().size(), original_leaves.size());
        for (SizeType i = 0u; i != original_leaves.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(initial.parameter_partition()->subdomains()[i], original_leaves[i]);

        // Exercise the same physical equation through an actual numerical
        // producer; the inherited geometry and hard degree cap are identical.
        TaylorSeriesIntegrator solver(StepMaximumError(0.01), native_sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        auto native_settings = settings;
        native_settings.local->retry_limit = 0u;
        CoordinatedAccuracyController native_controller(native_settings);
        const auto actual = native_controller.step(solver, request);
        check_result(actual, native_controller.last_attempt());
        ARIADNE_TESTING_EXPECT_EQUAL(actual.parameter_partition()->maximum_depth(), 0u);
    }

    //! \brief Exercise a real mandatory Horner tail through every equation producer.
    //! \details For x'=y^2, y'=0 on [-1/8,1/8]^2, a degree-one carried
    //! chart discards the quadratic endpoint term. Its radius is h/64:
    //! the target 3/1024 lies strictly between the full and half-step tails.
    //! No producer, proof or completion callback is replaced.
    template<class Raw>
    void check_common_horner_temporal_retry(const IntegratorBase& prototype, const Raw& limit) {
        using namespace IntegrationDetail;
        using B = Bounds<Raw>;
        using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        const auto precision = limit.precision();
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x), smaller(0.125_x);
        const Raw budget(0.0029296875_x, precision), zero(0u, precision);
        const Sweeper<Raw> carried = GradedPolicySweeper<Raw>(
            precision, 1u, GradedSweepMode::Threshold, Raw(0x1p-20_x, precision));
        const auto initial = Model::identity(chart, carried);
        const ValidatedVectorMultivariateFunctionPatch mapping(initial);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});
        const std::unique_ptr<IntegratorBase> owned(prototype.clone());
        auto& solver = *owned;
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        solver.set_remainder_policy(IntervalRemainderPolicy{});
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            const Sweeper<Raw> native = GradedPolicySweeper<Raw>(
                precision, 6u, GradedSweepMode::Threshold, Raw(0x1p-30_x, precision));
            solver.set_native_mp_sweeper(native);
        }
        const TypedCoordinatedAccuracyConfiguration<Raw> settings{
            {std::nullopt, std::vector<Raw>{budget, budget}}, 1u, false,
            CoordinatedDurationConfiguration{h, 2u},
            TypedCoordinatedLocalAccuracyConfiguration<Raw>{limit, 0u, false, std::nullopt, false}};
        const ValidatedIntegrationRequest request(field, mapping, suggest(h));
        const auto check = [&](auto& controller) {
            const auto verify = [&](const ValidatedIntegrationStep& result, const StepSizeType& elapsed) {
                const auto& report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(report.accepted);
                ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                const auto& record = *report.record.endpoint;
                ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                ARIADNE_TESTING_REQUIRE(record.certified_scalar_errors.size() == 2u);
                for (const auto& error : record.certified_scalar_errors) {
                    ARIADNE_TESTING_EXPECT_EQUAL(error.precision(), precision);
                    ARIADNE_TESTING_PROVE(error <= budget);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                for (const B& p : {B(-0.125_x, precision), B(0.125_x, precision)}) {
                    for (const B& q : {B(-0.125_x, precision), B(0u, precision), B(0.125_x, precision)}) {
                        const auto value = (*endpoint)(Vector<B>{p, q});
                        ARIADNE_TESTING_PROVE(refines(p + B(elapsed, precision) * sqr(q), value[0u]));
                        ARIADNE_TESTING_PROVE(refines(q, value[1u]));
                    }
                }
            };
            const auto first = controller.step(solver, request);
            verify(first, smaller);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), smaller);
            const auto accepted = controller.last_attempt();
            ARIADNE_TESTING_REQUIRE(accepted.rejected_steps.size() == 1u);
            const auto& rejected = accepted.rejected_steps.front();
            ARIADNE_TESTING_PROVE(rejected.reason == CompositionAccuracyFailure::HornerError);
            ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::ShorterDuration);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.output, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, smaller);
            ARIADNE_TESTING_REQUIRE(rejected.record.endpoint.has_value());
            const auto& failed = *rejected.record.endpoint;
            ARIADNE_TESTING_PROVE(!failed.accepted);
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts.empty());
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts[0u].empty());
            const auto tail = failed.composition.attempts[0u].back().raw();
            ARIADNE_TESTING_EXPECT_EQUAL(tail.precision(), precision);
            ARIADNE_TESTING_PROVE(tail > failed.allocation.horner_targets[0u]);

            // A prescribed duration may not use the adaptive retry allowance.
            // Failed trials cannot replace the accepted duration history.
            const auto proposal = controller.propose_maximum_duration(h);
            ARIADNE_TESTING_EXPECT_EQUAL(proposal, smaller);
            auto fork = controller;
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded, controller.step(solver, fixed));
            ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_EXPECT_EQUAL(controller.propose_maximum_duration(h), proposal);
            ARIADNE_TESTING_PROVE(fork.last_attempt().accepted);
            const auto next = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
            verify(next, first.time_step() + next.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), smaller);
            ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_EXPECT_EQUAL(initial.model(0u).error().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(initial.model(1u).error().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(mapping.domain(), chart);
        };
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            CoordinatedAccuracyController controller(settings);
            check(controller);
        } else {
            NativeMPCoordinatedAccuracyController controller(settings, limit);
            check(controller);
        }
    }

    //! \brief Qualify actual endpoint composition rejection and adaptive recovery in DP and MP.
    void test_common_horner_temporal_retry() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_common_horner_temporal_retry(prototype, FloatDP(0.125_x, dp));
            // Functional policy coverage uses one representative MP precision.
            // Bit-sensitive arithmetic and mixed-precision rejection have separate regressions.
            check_common_horner_temporal_retry(prototype, FloatMP(0.125_x, MultiplePrecision(128_bits)));
        });
    }

    //! \brief Certify fresh composition while retaining a shared inherited direction.
    void check_prepared_symbolic_composition_budget(const IntegratorBase& prototype,
                                                    bool predict, bool recover = false) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const FloatDP reach_budget(0.0009765625_x, dp), endpoint_budget(0.00048828125_x, dp);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const SymbolicRemainderPolicy policy(16u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, carried_sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{one, one});
        const StepSizeType h(0.03125_x), start(0.5_x);
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const Vector<FloatDP> sum{FloatDP(1u, dp), FloatDP(1u, dp)};
        for (bool control_reach : {false, true}) {
            for (bool control_endpoint : {false, true}) {
                if (!control_reach && !control_endpoint) continue;
                std::unique_ptr<IntegratorBase> local(prototype.clone());
                auto& solver = *local;
                solver.set_remainder_policy(policy);
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.local_accuracy_settings();
                ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                const CoordinatedAccuracyConfiguration settings{
                    {control_reach ? std::optional(std::vector<FloatDP>(2u, reach_budget)) : std::nullopt,
                     control_endpoint ? std::optional(std::vector<FloatDP>(2u, endpoint_budget)) : std::nullopt},
                    0u, predict, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{reach_budget, 0u, predict, std::nullopt, recover}};
                CoordinatedAccuracyController controller(settings);
                const auto check_step = [&](const ValidatedIntegrationStep& step, const StepSizeType& elapsed) {
                    const auto& report = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                    ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                    const auto* symbolic = step.symbolic_continuation();
                    ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint.has_value(), control_endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(),
                        control_reach ? step.reach_models().size() : SizeType(0u));
                    const auto check_record = [&](const auto& record, const FloatDP& budget) {
                        ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                        ARIADNE_TESTING_REQUIRE(record.certified_scalar_errors.size() == 2u);
                        for (const auto& error : record.certified_scalar_errors)
                            ARIADNE_TESTING_PROVE(error <= budget);
                    };
                    for (const auto& reach : report.record.reaches) check_record(reach, reach_budget);
                    if (report.record.endpoint) check_record(*report.record.endpoint, endpoint_budget);
                    const auto check_branch = [&](const SymbolicTaylorState& branch, const StepSizeType& drift) {
                        ARIADNE_TESTING_PROVE(branch.properties().supports_graded_threshold_trials());
                        const auto& remainder = branch.symbolic_remainder();
                        // A coordinate hull would destroy the cancellation
                        // of the shared inherited generator in this direction.
                        ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < reach_budget);
                        ARIADNE_TESTING_PROVE(remainder.support(sum).raw() >= FloatDP(0.0625_x, dp));
                        const Vector<NativeParameterTestDPBounds> sample{NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)};
                        const auto enclosure = branch(sample);
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(refines(sample[i] + NativeParameterTestDPBounds(drift, dp) - NativeParameterTestDPBounds(radius), enclosure[i]));
                            ARIADNE_TESTING_PROVE(refines(sample[i] + NativeParameterTestDPBounds(drift, dp) + NativeParameterTestDPBounds(radius), enclosure[i]));
                        }
                    };
                    check_branch(symbolic->evolve_model(), elapsed);
                    const auto sections = symbolic->reach_sections(step.initial_time() + hlf(h));
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const auto& section : sections) check_branch(section, elapsed - hlf(h));
                    ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.local_suggestion().has_value(), predict);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(),
                        predict && control_reach ? SizeType(2u) : SizeType(0u));
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(),
                        predict && control_endpoint ? SizeType(2u) : SizeType(0u));
                };
                const auto first = controller.step(solver, ValidatedIntegrationRequest(field, initial, suggest(h), start));
                check_step(first, h);
                const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
                check_step(second, h + h);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            }
        }
    }

    //! \brief Retain the nonpredictive cases and exercise accepted history on the same symbolic paths.
    void test_prepared_symbolic_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_symbolic_composition_budget(solver, false);
        check_prepared_symbolic_composition_budget(solver, true);
        check_prepared_symbolic_composition_budget(solver, true, true);
    }

    //! \brief Seven methods, two remainder policies and three target selections.
    void test_common_producer_composition_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& solver) {
            check_prepared_interval_composition_budget(solver, false);
            check_prepared_symbolic_composition_budget(solver, false);
        });
    }

    //! \brief Physical composition targets are certified in the prepared
    //! affine completion, including exact stationary-row restoration.
    void check_prepared_affine_interval_composition_budget(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const auto coordinates = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const auto p = coordinates.get(0u), q = coordinates.get(1u);
        auto polynomial = NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), q + NativeParameterTestDPBounds(3u, dp)});
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        polynomial.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(polynomial);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(2u, Real(1)),
            EffectiveScalarMultivariateFunction::constant(2u, Real(0))});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const FloatDP reach_budget(0.0009765625_x, dp), endpoint_budget(0.00048828125_x, dp);
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            for (bool control_reach : {false, true}) {
                for (bool control_endpoint : {false, true}) {
                    if (!control_reach && !control_endpoint) continue;
                    std::unique_ptr<IntegratorBase> local(prototype.clone());
                    auto& solver = *local;
                    solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
                    NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                    const auto baseline = solver.local_accuracy_settings();
                    ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                    const CoordinatedAccuracyConfiguration settings{
                        {control_reach ? std::optional(std::vector<FloatDP>{reach_budget, zero}) : std::nullopt,
                         control_endpoint ? std::optional(std::vector<FloatDP>{endpoint_budget, zero}) : std::nullopt},
                        0u, false, std::nullopt,
                        CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp), 0u, false, std::nullopt, false}};
                    CoordinatedAccuracyController controller(settings);
                    const auto check_step = [&](const ValidatedIntegrationStep& step) {
                        const auto& report = controller.last_attempt();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                        const auto& next = step.affine_continuation()->state;
                        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                        ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                        ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                        ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                        const auto& physical = *report.affine_record;
                        ARIADNE_TESTING_EXPECT_EQUAL(physical.reaches.size(),
                            control_reach ? step.reach_models().size() : SizeType(0u));
                        ARIADNE_TESTING_EXPECT_EQUAL(physical.endpoint.has_value(), control_endpoint);
                        const auto check = [&](const auto& record, const FloatDP& budget) {
                            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                            ARIADNE_TESTING_REQUIRE(record.composition.physical_total_error.size() == 2u);
                            ARIADNE_TESTING_PROVE(record.composition.physical_total_error[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_total_error[1u], zero);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[1u], zero);
                        };
                        for (const auto& record : physical.reaches) check(record, reach_budget);
                        if (physical.endpoint) check(*physical.endpoint, endpoint_budget);
                        const auto middle = step.initial_time() + hlf(h);
                        const auto sections = step.reach_sections(middle);
                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                        for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                            for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                                const Vector<NativeParameterTestDPBounds> sample{u, v};
                                const auto check_map = [&](const auto& map, const StepSizeType& time) {
                                    const auto actual = map(sample);
                                    const auto nominal = u + v + NativeParameterTestDPBounds(2u, dp) + NativeParameterTestDPBounds(time - start, dp);
                                    const auto stationary = v + NativeParameterTestDPBounds(3u, dp);
                                    ARIADNE_TESTING_PROVE(refines(nominal - NativeParameterTestDPBounds(radius), actual[0u]));
                                    ARIADNE_TESTING_PROVE(refines(nominal + NativeParameterTestDPBounds(radius), actual[0u]));
                                    ARIADNE_TESTING_PROVE(refines(actual[1u], stationary));
                                    ARIADNE_TESTING_PROVE(refines(stationary, actual[1u]));
                                };
                                check_map(step.evolve_model(), step.final_time());
                                check_map(next.physical_mapping(), step.final_time());
                                for (const auto& section : sections) check_map(section, middle);
                            }
                        }
                        ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                    };
                    const auto first = controller.step(solver, ValidatedIntegrationRequest(field, mapping, suggest(h), start));
                    check_step(first);
                    const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, h, bound));
                    check_step(second);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    // An impossible physical bound still prevents acceptance
                    // after successful composition, without changing history.
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        controller.step(solver, ValidatedIntegrationRequest(field, first, h, first.evolve())));
                    ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
                }
            }
        }
    }

    void test_prepared_affine_interval_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_affine_interval_composition_budget(solver);
    }

    //! \brief Physical symbolic budgets with and without stationary rows.
    void check_prepared_affine_symbolic_composition_budget(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const auto coordinates = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const auto p = coordinates.get(0u), q = coordinates.get(1u);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(64u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)}),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const FloatDP reach_budget(0.0009765625_x, dp), endpoint_budget(0.00048828125_x, dp);
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const Vector<FloatDP> sum{FloatDP(1u, dp), FloatDP(1u, dp)};
        for (bool stationary : {false, true}) {
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
                EffectiveScalarMultivariateFunction::constant(2u, Real(1)),
                EffectiveScalarMultivariateFunction::constant(2u, Real(stationary ? 0 : 1))});
            for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                for (bool control_reach : {false, true}) {
                    for (bool control_endpoint : {false, true}) {
                        if (!control_reach && !control_endpoint) continue;
                        std::unique_ptr<IntegratorBase> local(prototype.clone());
                        auto& solver = *local;
                        solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
                        solver.set_remainder_policy(policy);
                        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                        const auto baseline = solver.local_accuracy_settings();
                        ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                        const CoordinatedAccuracyConfiguration settings{
                            {control_reach ? std::optional(std::vector<FloatDP>{reach_budget, stationary ? zero : reach_budget}) : std::nullopt,
                             control_endpoint ? std::optional(std::vector<FloatDP>{endpoint_budget, stationary ? zero : endpoint_budget}) : std::nullopt},
                            0u, false, std::nullopt,
                            CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp), 0u, false, std::nullopt, false}};
                        CoordinatedAccuracyController controller(settings);
                        const auto check_step = [&](const ValidatedIntegrationStep& step) {
                            const auto& report = controller.last_attempt();
                            ARIADNE_TESTING_PROVE(report.accepted);
                            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                            ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                            const auto& next = step.affine_continuation()->state;
                            ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                            ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
                            ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                            ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                            ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                            const auto& physical = *report.affine_record;
                            ARIADNE_TESTING_EXPECT_EQUAL(physical.reaches.size(),
                                control_reach ? step.reach_models().size() : SizeType(0u));
                            ARIADNE_TESTING_EXPECT_EQUAL(physical.endpoint.has_value(), control_endpoint);
                            const auto check_record = [&](const auto& record, const FloatDP& budget) {
                                ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                                ARIADNE_TESTING_REQUIRE(record.composition.physical_total_error.size() == 2u);
                                ARIADNE_TESTING_PROVE(record.composition.physical_total_error[0u] <= budget);
                                ARIADNE_TESTING_PROVE(record.composition.physical_total_error[1u] <= (stationary ? zero : budget));
                                if (stationary)
                                    ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[1u], zero);
                            };
                            for (const auto& record : physical.reaches) check_record(record, reach_budget);
                            if (physical.endpoint) check_record(*physical.endpoint, endpoint_budget);
                            const auto* symbolic = step.symbolic_continuation();
                            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
                            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
                            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
                            const auto check_branch = [&](const SymbolicTaylorState& branch, const StepSizeType& time) {
                                const auto& remainder = branch.symbolic_remainder();
                                ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < reach_budget);
                                ARIADNE_TESTING_PROVE(remainder.support(sum).raw() >= FloatDP(0.0625_x, dp));
                                ARIADNE_TESTING_PROVE(branch.properties().supports_graded_threshold_trials());
                                const NativeParameterTestDPBounds elapsed(time - start, dp);
                                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                                    for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                                        const Vector<NativeParameterTestDPBounds> sample{u, v};
                                        const Vector<NativeParameterTestDPBounds> exact{u + v + NativeParameterTestDPBounds(2u, dp) + elapsed,
                                            u - v + NativeParameterTestDPBounds(3u, dp) + (stationary ? NativeParameterTestDPBounds(zero) : elapsed)};
                                        const auto actual = branch(sample);
                                        for (SizeType i = 0u; i != 2u; ++i) {
                                            ARIADNE_TESTING_PROVE(refines(exact[i] - NativeParameterTestDPBounds(radius), actual[i]));
                                            ARIADNE_TESTING_PROVE(refines(exact[i] + NativeParameterTestDPBounds(radius), actual[i]));
                                        }
                                    }
                                }
                            };
                            check_branch(symbolic->evolve_model(), step.final_time());
                            const auto middle = step.initial_time() + hlf(h);
                            const auto sections = symbolic->reach_sections(middle);
                            ARIADNE_TESTING_REQUIRE(!sections.empty());
                            for (const auto& section : sections) check_branch(section, middle);
                            const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
                            ARIADNE_TESTING_PROVE(next_physical.symbolic_remainder().support(difference).raw() < reach_budget);
                            ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                        };
                        const auto first = controller.step(solver, ValidatedIntegrationRequest(field, initial, h, bound, start));
                        check_step(first);
                        const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, h, bound));
                        check_step(second);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    }
                }
            }
        }
    }

    void test_prepared_affine_symbolic_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_affine_symbolic_composition_budget(solver);
    }

    //! \brief All seven methods use the same physical composition certificates.
    //! \details Both orientations and all three target selections; the
    //! symbolic fixture exercises moving and stationary physical rows.
    void test_common_producer_affine_composition_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& solver) {
            check_prepared_affine_interval_composition_budget(solver);
            check_prepared_affine_symbolic_composition_budget(solver);
        });
    }

    //! \brief Original Procedure uses the same coordinated physical composition certificates.
    void test_prepared_original_affine_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(3u), MaximumTemporalOrder(4u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        check_prepared_affine_interval_composition_budget(solver);
        check_prepared_affine_symbolic_composition_budget(solver);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        for (auto construction : {GradedTaylorSeriesCandidate::DIRECT,
                                  GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                  GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
            solver.set_candidate_construction(construction);
            check_prepared_affine_interval_composition_budget(solver);
            check_prepared_affine_symbolic_composition_budget(solver);
        }
    }

    //! \brief Controlled external clock and parameter maps retain their original chart.
    void check_prepared_correlated_composition_budget(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const auto coordinates = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const auto p = coordinates.get(0u), q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - q}));
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(NativeParameterTestDPModel({p + q}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a});
        const FloatDP budget(0.0009765625_x, dp);
        for (bool symbolic : {false, true}) {
            for (bool affine : {false, true}) {
                std::unique_ptr<IntegratorBase> local(prototype.clone());
                auto& solver = *local;
                if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(32u));
                if (affine) solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const CoordinatedAccuracyConfiguration settings{
                    {std::vector<FloatDP>{budget}, std::vector<FloatDP>{budget}}, 0u, false, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp), 0u, false, std::nullopt, false}};
                CoordinatedAccuracyController controller(settings);
                const auto baseline = solver.local_accuracy_settings();
                ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field, mapping, clock, parameters, suggest(h));
                const auto check = [&](const ValidatedIntegrationStep& result, const StepSizeType& offset) {
                    const auto& report = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_REQUIRE(report.local.has_value());
                    ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 1u);
                    ARIADNE_TESTING_PROVE(report.local->endpoint[0u] <= settings.local->maximum_error);
                    ARIADNE_TESTING_REQUIRE(report.local->reaches.size() == result.reach_models().size());
                    for (const auto& radii : report.local->reaches) {
                        ARIADNE_TESTING_REQUIRE(radii.size() == 1u);
                        ARIADNE_TESTING_PROVE(radii[0u] <= settings.local->maximum_error);
                    }
                    ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error ==
                                          baseline->step_maximum_error);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(!result.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain().dimension(), 0u);
                    ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                    ARIADNE_TESTING_PROVE((result.symbolic_continuation() != nullptr) == symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.has_affine_continuation(), affine);
                    if (affine) {
                        ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                        const auto& record = *report.affine_record;
                        ARIADNE_TESTING_REQUIRE(record.endpoint.has_value());
                        ARIADNE_TESTING_PROVE(composition_certificate(*record.endpoint).complete());
                        ARIADNE_TESTING_PROVE(record.endpoint->composition.physical_total_error[0u] <= budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), result.reach_models().size());
                        for (const auto& reach : record.reaches) {
                            ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                            ARIADNE_TESTING_PROVE(reach.composition.physical_total_error[0u] <= budget);
                        }
                    } else {
                        ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                        ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
                        ARIADNE_TESTING_PROVE(report.record.endpoint->certified_scalar_errors[0u] <= budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(), result.reach_models().size());
                        for (const auto& reach : report.record.reaches) {
                            ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                            ARIADNE_TESTING_PROVE(reach.certified_scalar_errors[0u] <= budget);
                        }
                    }
                    const auto sections = result.reach_sections(hlf(h));
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                        for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                            const auto exact = [&](const NativeParameterTestDPBounds& elapsed) {
                                return u - v + (NativeParameterTestDPBounds(1u, dp) + u + u + v) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp);
                            };
                            ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + h, dp)), result.evolve_model()(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                            for (const auto& section : sections)
                                ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + hlf(h), dp)), section(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                        }
                    }
                };
                const auto first = controller.step(solver, request);
                check(first, StepSizeType(0u));
                const auto next_clock = first.endpoint_clock_map(clock);
                ARIADNE_TESTING_EXPECT_EQUAL(next_clock.domain(), chart);
                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{u, NativeParameterTestDPBounds(0u, dp)};
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(1u, dp) + u + NativeParameterTestDPBounds(h, dp), next_clock(sample)));
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(1u, dp) + u, clock(sample)));
                }
                const auto second = controller.step(solver, ValidatedIntegrationRequest::with_conditioning(
                    field, first, next_clock, parameters, suggest(h)));
                check(second, h);
            }
        }
    }

    void test_prepared_correlated_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_correlated_composition_budget(solver);
    }

    //! \brief All seven methods use the identical correlated-chart contract.
    void test_common_producer_correlated_composition_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& solver) {
            check_prepared_correlated_composition_budget(solver);
        });
    }

    //! \brief Exercise the production compression option on affine and conditioned charts.
    //! \details Use the already qualified analytic fixtures, with all their
    //! certificate, stationary-row, shared-generator and continuation checks.
    //! These flows need not contain a coefficient eligible for sweeping:
    //! the exact compression transaction regression separately forces a
    //! nonzero sweep and verifies both acceptance and rejection.
    void test_prepared_exponential_compression_configurations() {
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY,
            0u, true);
        check_prepared_affine_interval_composition_budget(solver);
        check_prepared_affine_symbolic_composition_budget(solver);
        check_prepared_correlated_composition_budget(solver);
    }

    //! \brief Distinct slabs and endpoint keep their pre-existing errors.
    void test_common_additive_budget() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = NativeParameterTestDPModel::identity(chart, sweeper);
        auto first = embed(identity, ExactIntervalType(0.0_x, 0.25_x));
        auto second = embed(identity, ExactIntervalType(0.25_x, 0.5_x));
        auto endpoint = identity;
        first.model(0u).set_error(FloatDPError(FloatDP(0.03125_x, dp)));
        second.model(0u).set_error(FloatDPError(FloatDP(0.0625_x, dp)));
        endpoint.model(0u).set_error(FloatDPError(FloatDP(0.125_x, dp)));
        const NativeParameterAdditiveMaps maps{{first, second}, endpoint};
        const NativeParameterErrorEnvelope errors{{{FloatDP(0.125_x, dp)}, {FloatDP(0.0625_x, dp)}}, {FloatDP(0.125_x, dp)}};
        ARIADNE_TESTING_PROVE(!native_additive_errors_fit(maps, errors, FloatDP(0.1875_x, dp)));
        ARIADNE_TESTING_PROVE(native_additive_errors_fit(maps, errors, FloatDP(0.25_x, dp)));
        const auto corrected = assemble_native_additive_maps(maps, errors,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        ARIADNE_TESTING_EXPECT_EQUAL(corrected.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(native_test_error(corrected.reaches[0u]) == FloatDP(0.15625_x, dp));
        ARIADNE_TESTING_PROVE(native_test_error(corrected.reaches[1u]) == FloatDP(0.125_x, dp));
        ARIADNE_TESTING_PROVE(native_test_error(corrected.endpoint) == FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(maps.endpoint.error().raw() == FloatDP(0.125_x, dp));
        ARIADNE_TESTING_PROVE(maps.reaches[0u].error().raw() == FloatDP(0.03125_x, dp));
        ARIADNE_TESTING_PROVE(maps.reaches[1u].error().raw() == FloatDP(0.0625_x, dp));
        for (SizeType i = 0u; i != maps.reaches.size(); ++i) {
            const auto* model = dynamic_cast<const NativeParameterTestDPModel*>(corrected.reaches[i].raw_pointer());
            ARIADNE_TESTING_REQUIRE(model != nullptr);
            ARIADNE_TESTING_PROVE(model->domain() == maps.reaches[i].domain());
            ARIADNE_TESTING_PROVE(same(model->model(0u).expansion(), maps.reaches[i].model(0u).expansion()));
        }
        const auto* corrected_endpoint = dynamic_cast<const NativeParameterTestDPModel*>(corrected.endpoint.raw_pointer());
        ARIADNE_TESTING_REQUIRE(corrected_endpoint != nullptr);
        ARIADNE_TESTING_PROVE(corrected_endpoint->domain() == maps.endpoint.domain());
        ARIADNE_TESTING_PROVE(same(corrected_endpoint->model(0u).expansion(), maps.endpoint.model(0u).expansion()));
        const NativeParameterErrorEnvelope malformed{{{FloatDP(0.125_x, dp)}}, {FloatDP(0.125_x, dp)}};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            native_additive_errors_fit(maps, malformed, FloatDP(1u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            assemble_native_additive_maps(maps, malformed, StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u)));
        const auto shared_points = std::make_shared<const NativeParameterAdditiveMaps>(maps);
        const auto retained = retain_native_fresh_evidence(corrected, shared_points, errors);
        ARIADNE_TESTING_REQUIRE(retained.fresh != nullptr);
        ARIADNE_TESTING_PROVE(retained.fresh->points == shared_points);
        ARIADNE_TESTING_PROVE(retained.fresh->points->endpoint.error().raw() == maps.endpoint.error().raw());
    }

    //! \brief Certify ordinary interval and symbolic MP composition on real producer coverings.
    void test_mp_picard_coordinated_composition() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType duration(0.03125_x);
        const auto one = EffectiveScalarMultivariateFunction::constant(1u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{one});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), inherited(0.03125_x, precision);
            const FloatMP limit(0.125_x, precision), reach_budget(0.015625_x, precision),
                endpoint_budget(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedThresholdSweeper<FloatMP>(
                precision, 4u, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto polynomial = M::identity(chart, sweeper);
            const SymbolicRemainderPolicy policy(16u);
            const State state(polynomial, State::Remainder(Vector<FloatMP>(1u, zero),
                Matrix<FloatMP>(1u, 1u, inherited), Vector<FloatMP>(1u, zero)), policy);
            const ValidatedVectorMultivariateFunctionPatch mapping(state.materialize());
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
            graded.set_maximum_error_refinement_iterations(2u);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                           static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                for (bool symbolic : {false, true}) {
                    if (symbolic) solver->set_remainder_policy(policy);
                    else solver->set_remainder_policy(IntervalRemainderPolicy{});
                    const auto fixed = NumericalProducerTestAccess::fixed_request(
                        ValidatedIntegrationRequest(field, symbolic
                            ? native_symbolic_flow_domain(state) : cast_exact_box(UpperBoxType(mapping.range())),
                            suggest(duration)));
                    const PreparedNumericalStep prepared(fixed, chart, std::nullopt, mapping,
                        nullptr, nullptr, symbolic ? &state : nullptr);
                    for (bool target_reach : {false, true}) {
                        const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                            {target_reach ? std::optional<std::vector<FloatMP>>(std::vector<FloatMP>{reach_budget}) : std::nullopt,
                             std::vector<FloatMP>{endpoint_budget}}, 0u, false, std::nullopt,
                            TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, std::nullopt}};
                        const TypedCoordinatedAccuracyHistory<FloatMP> history;
                        TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                        TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                        const auto result = NumericalProducerTestAccess::accept_mp_prepared(
                            *solver, prepared, limit, {}, nullptr, &candidate);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                        const auto check = [&](const auto& record, const FloatMP& target) {
                            const auto certificate = composition_certificate(record);
                            ARIADNE_TESTING_PROVE(certificate.complete());
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_targets[0u], target);
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                            ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= target);
                        };
                        check(*report.record.endpoint, endpoint_budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(),
                            target_reach ? result.reach_models().size() : 0u);
                        for (const auto& branch : report.record.reaches) check(branch, reach_budget);
                        const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto value = (*endpoint)(Vector<B>{B(zero)})[0u];
                        ARIADNE_TESTING_PROVE(refines(B(duration, precision) - B(inherited), value));
                        ARIADNE_TESTING_PROVE(refines(B(duration, precision) + B(inherited), value));
                        ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                    }
                }
            }
        }
    }

    //! \brief MP evidence attaches native radii, reporting only an outward DP budget.
    void test_typed_mp_additive_budget() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto identity = MPModel::identity(chart, sweeper);
        auto reach = embed(identity, ExactIntervalType(0.0_x, 0.25_x));
        auto endpoint = identity;
        const FloatMP tiny(0x1p-70_x, precision);
        const FloatMP a(0.125_x, precision), b(0.25_x, precision);
        const FloatMP reach_radius = add(up, a, tiny);
        const FloatMP endpoint_radius = add(up, b, tiny);
        reach.model(0u).set_error(FloatMPError(tiny));
        endpoint.model(0u).set_error(FloatMPError(tiny));
        const TypedNativeParameterAdditiveMaps<MPModel> points{{reach}, endpoint};
        const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{reach_radius}}, {endpoint_radius}};
        const auto budget = typed_native_additive_error_envelope(points, correction);
        ARIADNE_TESTING_REQUIRE(budget.has_value());
        const auto expected_reach = add(up, reach_radius, tiny);
        const auto expected_endpoint = add(up, endpoint_radius, tiny);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->reach[0u][0u], expected_reach);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->endpoint[0u], expected_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->reach[0u][0u].precision(), precision);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->endpoint[0u].precision(), precision);
        // Outward projection to DP would reject an otherwise valid native budget.
        const FloatDP projected(expected_endpoint, up, dp);
        ARIADNE_TESTING_PROVE(Dyadic(projected) > Dyadic(expected_endpoint));
        ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(*budget, b));
        ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(*budget, expected_endpoint));
        ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(*budget, expected_endpoint, true));
        ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(*budget, add(up, expected_endpoint, tiny), true));
        using Proof = NativeParameterErrorProof<int, FloatMP>;
        const std::optional<Proof> proof(Proof{1, *budget, *budget});
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, b) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, expected_endpoint) == NativeParameterProofStatus::Certified);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, expected_endpoint, true) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, std::nullopt) == NativeParameterProofStatus::Certified);
        const std::optional<Proof> missing;
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(missing, expected_endpoint) == NativeParameterProofStatus::Inconclusive);
        const auto feedback = NativeParameterStepDetail::proposal_errors(proof);
        ARIADNE_TESTING_REQUIRE(feedback.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(feedback->endpoint[0u], expected_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(feedback->endpoint[0u].precision(), precision);
        const auto assembled = assemble_typed_native_additive_maps(points, correction,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        const auto* native_reach = dynamic_cast<const MPModel*>(assembled.reaches[0u].raw_pointer());
        const auto* native_endpoint = dynamic_cast<const MPModel*>(assembled.endpoint.raw_pointer());
        ARIADNE_TESTING_REQUIRE(native_reach != nullptr);
        ARIADNE_TESTING_REQUIRE(native_endpoint != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(native_reach->model(0u).error().raw(), expected_reach);
        ARIADNE_TESTING_EXPECT_EQUAL(native_endpoint->model(0u).error().raw(), expected_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), tiny);
        ARIADNE_TESTING_EXPECT_EQUAL(points.reaches[0u].model(0u).error().raw(), tiny);
        ARIADNE_TESTING_PROVE(native_reach->domain() == points.reaches[0u].domain());
        ARIADNE_TESTING_PROVE(native_endpoint->domain() == points.endpoint.domain());
        ARIADNE_TESTING_PROVE(native_reach->precision() == precision);
        ARIADNE_TESTING_PROVE(native_endpoint->precision() == precision);
        ARIADNE_TESTING_PROVE(same(native_reach->model(0u).expansion(), points.reaches[0u].model(0u).expansion()));
        ARIADNE_TESTING_PROVE(same(native_endpoint->model(0u).expansion(), points.endpoint.model(0u).expansion()));
        using B = FloatMPBounds;
        const B sample(0.5_x, precision);
        const auto value = assembled.endpoint(Vector<B>{sample})[0u];
        ARIADNE_TESTING_PROVE(refines(sample + B(endpoint_radius), value));
        ARIADNE_TESTING_PROVE(refines(sample - B(endpoint_radius), value));
        auto malformed = correction;
        malformed.endpoint.clear();
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, typed_native_additive_error_envelope(points, malformed));
        auto negative = correction;
        negative.endpoint[0u] = FloatMP(-1, precision);
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, typed_native_additive_error_envelope(points, negative));
        auto mixed = correction;
        mixed.reach[0u][0u] = FloatMP(0u, MultiplePrecision(256_bits));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, typed_native_additive_error_envelope(points, mixed));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            assemble_typed_native_additive_maps(points, mixed, StepSizeType(0u),
                1u, false, ExactBoxType(0u), StepSizeType(0u)));
    }

    //! \brief Recovery must use accepted covering and Horner certificates.
    void test_prepared_composition_recovery() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x);
        const FloatDP zero(0u, dp), budget(0.005859375_x, dp);
        const FloatDP initial_goal(0.0029296875_x, dp), tight_goal(0.00146484375_x, dp);
        const FloatDP recovered_goal(0.0018310546875_x, dp);
        const FloatDP small_radius(0.000244140625_x, dp), larger_radius(0.0009765625_x, dp);
        const FloatDP mandatory_tail(0.00390625_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 1u, GradedSweepMode::Threshold, zero);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried));
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});
        struct ExactCandidate {
            StepSizeType duration;
            StepSizeType start;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps points;
            std::shared_ptr<const NativeParameterAdditiveComposition> operands;
            FloatDP radius;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        std::vector<FloatDP> proposals;
        SizeType proofs = 0u, assemblies = 0u;
        const auto generate = [&](const FixedNumericalRequest& request, const FloatDP& tolerance) {
            proposals.push_back(tolerance);
            const auto dt = request.time_step();
            const auto slab = ExactIntervalType(0u, dt);
            const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
            const auto tube = NativeParameterTestDPModel::identity(product(chart, ExactBoxType{slab}), exact);
            const NativeParameterTestDPModel endpoint({coordinates[0u] + sqr(coordinates[1u]) * NativeParameterTestDPBounds(dt, dp), coordinates[1u]});
            const NativeParameterTestDPModel reach({tube[0u] + tube[2u] * sqr(tube[1u]), tube[1u]});
            const auto& initial = request.initial_mapping();
            auto operands = std::make_shared<const NativeParameterAdditiveComposition>(
                NativeParameterAdditiveComposition{{native_additive_branch(reach, initial,
                    ExactBoxType(0u), 2u, slab)}, native_additive_branch(endpoint, initial,
                    ExactBoxType(0u), std::nullopt, std::nullopt)});
            // The analytic point is exact. Each nonnegative conservative
            // correction is sound; its size models tolerance-dependent
            // native proof quality, without inventing a failed certificate.
            const auto radius = tolerance >= initial_goal ? initial_goal
                : tolerance <= tight_goal ? small_radius : larger_radius;
            return std::optional(ExactCandidate{dt, request.initial_time(), initial,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands), radius});
        };
        const auto certify = [&](const ExactCandidate& candidate, const ExactBoxType&)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            ++proofs;
            return NativeParameterErrorProof<SizeType>{0u, {{{candidate.radius, zero}}, {candidate.radius, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            ++assemblies;
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands);
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 0u, ParameterPartitionPolicy::STATIC);
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{budget, zero}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.125_x, dp), 1u, true, std::nullopt, true}};
        CoordinatedAccuracyController controller(settings);
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, mapping, suggest(h)));
        // Repeat the same prescribed problem to isolate proposal recovery
        // from changes in the chart, duration or polynomial complexity.
        const auto check_step = [&](CoordinatedAccuracyController& active, const FloatDP& goal,
                                    const FloatDP& radius, SizeType rejected) {
            const auto step = active.step(fixture, request);
            const auto& report = active.last_attempt();
            ARIADNE_TESTING_PROVE(report.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(report.rejected_steps.size(), rejected);
            ARIADNE_TESTING_REQUIRE(report.local && report.record.endpoint);
            ARIADNE_TESTING_REQUIRE(report.local->proposal.step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*report.local->proposal.step_maximum_error, dp), goal);
            ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u], radius);
            ARIADNE_TESTING_REQUIRE(active.local_suggestion() && active.local_suggestion()->step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*active.local_suggestion()->step_maximum_error, dp), goal);
            const auto& record = *report.record.endpoint;
            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
            ARIADNE_TESTING_EXPECT_EQUAL(record.allocation.local_errors[0u], radius);
            ARIADNE_TESTING_EXPECT_EQUAL(record.composition.attempts[0u].back().raw(), mandatory_tail);
            ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[0u],
                (NativeParameterTestDPBounds(radius) + NativeParameterTestDPBounds(mandatory_tail)).upper_raw());
            ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] <= budget);
            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                const auto value = step.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
                ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
            }
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*fixture.local_accuracy_settings()->step_maximum_error, dp),
                FloatDP(0.125_x, dp));
        };
        check_step(controller, tight_goal, small_radius, 1u);
        const auto rejected = controller.last_attempt().rejected_steps.front();
        ARIADNE_TESTING_PROVE(rejected.reason == CompositionAccuracyFailure::HornerError);
        ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::LocalRetuning);
        ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, h);
        ARIADNE_TESTING_REQUIRE(rejected.record.endpoint);
        ARIADNE_TESTING_PROVE(rejected.record.endpoint->composition.attempts[0u].back().raw() >
            rejected.record.endpoint->allocation.horner_targets[0u]);
        // The rejected first attempt suppresses immediate relaxation.
        check_step(controller, tight_goal, small_radius, 0u);
        auto fork = controller;
        // The clean, low-error step permits a 25% relaxation. The new
        // physical total exceeds 3/4 of its budget, though still valid.
        check_step(controller, recovered_goal, larger_radius, 0u);
        check_step(controller, recovered_goal, larger_radius, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*fork.local_suggestion()->step_maximum_error, dp), tight_goal);
        check_step(fork, recovered_goal, larger_radius, 0u);
        controller.reset_history();
        ARIADNE_TESTING_PROVE(!controller.local_suggestion());
        check_step(controller, tight_goal, small_radius, 1u);
        const std::vector<FloatDP> expected{initial_goal, tight_goal, tight_goal,
            recovered_goal, recovered_goal, recovered_goal, initial_goal, tight_goal};
        ARIADNE_TESTING_EXPECT_EQUAL(proposals.size(), expected.size());
        for (SizeType i = 0u; i != std::min(proposals.size(), expected.size()); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i], expected[i]);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, expected.size());
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, expected.size());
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
            std::cerr << "--case requires an exact composition accuracy test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_composition_accuracy"
        : "test_composition_accuracy." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define COMPOSITION_ACCURACY_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestCompositionAccuracy, method);    \
        ++registered;                                                            \
    }
#include "composition_accuracy_cases.inc"
#undef COMPOSITION_ACCURACY_CASE
    if (registered == 0u) {
        std::cerr << "Unknown composition accuracy test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
