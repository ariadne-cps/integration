/***************************************************************************
 *            tests/test_numerical_request.cpp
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

/** @file tests/test_numerical_request.cpp
 *  @brief Numerical request charts, external factories, observations and materialization.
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

class TestNumericalRequest : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief The same native producer can serve timed equations and surrogate subproblems.
    void test_timed_additive_producers() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{-0.25_x, 0.25_x}};
        const UpperBoxType bound{{-2, 2}};
        const UpperBoxType insufficient{{-0.125_x, 0.125_x}};
        const StepSizeType start(1u), h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{clock + input});
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        const ValidatedIntegrationRequest request(field, initial, start, h, parameters, bound);
        const auto chart = product(initial, parameters);
        const auto expected = [](const NativeParameterTestDPBounds& x0, const NativeParameterTestDPBounds& a, const NativeParameterTestDPBounds& time) {
            const NativeParameterTestDPBounds elapsed = time - NativeParameterTestDPBounds(1u, dp);
            return x0 + a * elapsed + (sqr(time) - NativeParameterTestDPBounds(1u, dp)) / NativeParameterTestDPBounds(2u, dp);
        };
        const auto check_public = [&](IntegratorBase* solver, const StepSizeType& offset) {
            NumericalProducerTestAccess::enable(*solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto first = solver->step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_offset(), offset);
            ARIADNE_TESTING_PROVE(first.has_explicit_time());
            ARIADNE_TESTING_EXPECT_EQUAL(first.constant_parameter_domain(), parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_parameter_domain(0u), chart);
            const auto second = solver->step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), chart);
            for (const NativeParameterTestDPBounds& x0 : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const auto sections = first.reach_sections(start + hlf(h));
                    ARIADNE_TESTING_REQUIRE(sections.size() != 0u);
                    for (const auto& section : sections) {
                        const auto reach = section(Vector<NativeParameterTestDPBounds>{x0, a});
                        ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + hlf(h), dp)), reach[0u]));
                    }
                    const auto endpoint = first.evolve_model()(Vector<NativeParameterTestDPBounds>{x0, a});
                    const auto continued = second.evolve_model()(Vector<NativeParameterTestDPBounds>{x0, a});
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + h, dp)), endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + h + h, dp)), continued[0u]));
                }
            }
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver->step(ValidatedIntegrationRequest(field, initial, start, h, parameters, insufficient)));

        };

        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        ExponentialSeriesIntegrator interpolated(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&posterior),
                                      static_cast<IntegratorBase*>(&exponential), static_cast<IntegratorBase*>(&interpolated)}) {
            check_public(solver, start);
            const auto producer = NumericalProducerTestAccess::producer(*solver);
            const SizeType slot = solver == &interpolated ? 1u : 0u;
            std::optional<NativeProposalFeedback> previous;
            if (slot != 0u) {
                const auto baseline = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
                ARIADNE_TESTING_REQUIRE(baseline != nullptr);
                const auto proof = producer->certify(*baseline, chart);
                ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, producer->maximum_error()) != NativeParameterProofStatus::Certified);
                previous = NativeProposalFeedback{true, native_parameter_proof_status(proof, producer->maximum_error()),
                    proof ? std::optional<NativeParameterErrorEnvelope>(proof->errors) : std::nullopt};
            }
            const auto candidate = producer->generate(FixedNumericalRequest(request), slot, previous);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto halves = chart.split(1u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            const auto maps = producer->assemble(*candidate, NumericalCovering{{halves.first, *left}, {halves.second, *right}});
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.constant_parameters, parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.time_index, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.time_offset, start);
            for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(expected(NativeParameterTestDPBounds(0u, dp), a, NativeParameterTestDPBounds(start + h, dp)),
                    maps.endpoint(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), a})[0u]));
            }
        }

        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&classical), static_cast<IntegratorBase*>(&graded),
                                      static_cast<IntegratorBase*>(&picard), static_cast<IntegratorBase*>(&graded_picard)}) {
            check_public(solver, StepSizeType(0u));
            // In a nested numerical subproblem the native parameter axes
            // are fresh inputs, not coordinates of the outer partition.
            // Observe both state leaves on the SAME global candidate.
            const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(initial, sweeper));
            const auto producer = NumericalProducerTestAccess::producer(*solver);
            const auto candidate = producer->generate(FixedNumericalRequest(request, mapping), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(candidate->splitting_map().domain(), initial);
            const auto halves = initial.split(0u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            const NumericalCovering covering{{halves.first, *left}, {halves.second, *right}};
            const auto maps = producer->assemble(*candidate, covering);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.time_index, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.constant_parameters.dimension(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), chart);
            ARIADNE_TESTING_REQUIRE(maps.reaches.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.reaches[0u].domain()[2u], parameters[0u]);
            for (const NativeParameterTestDPBounds& x0 : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const auto endpoint = maps.endpoint(Vector<NativeParameterTestDPBounds>{x0, a});
                    const auto reach = maps.reaches[0u](Vector<NativeParameterTestDPBounds>{x0, NativeParameterTestDPBounds(start + hlf(h), dp), a});
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + h, dp)), endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + hlf(h), dp)), reach[0u]));
                }
            }
        }
    }

    //! \brief Explicit factories are accepted by their actual patch representation.
    void test_common_external_patch_factory() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> external_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, threshold);
        const ValidatedFunctionPatchFactory external_factory(make_taylor_function_patch_factory(external_sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1});
        const ValidatedIntegrationRequest fixed(field, chart, h, bound, start);
        const auto projection = checked_native_factory_projection(external_factory, chart, 1u);
        const PreparedNumericalStep prepared(fixed);
        const auto numerical = prepared.fixed(fixed, std::nullopt, &projection);
        ARIADNE_TESTING_PROVE(!numerical.has_initial_mapping());
        const auto mapping = native_initial_mapping(numerical);
        const auto* native = dynamic_cast<const NativeParameterTestDPModel*>(mapping.raw_pointer());
        ARIADNE_TESTING_REQUIRE(native != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
        ARIADNE_TESTING_REQUIRE(native->properties().absolute_sweep_threshold().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(*native->properties().absolute_sweep_threshold(), threshold);
        ARIADNE_TESTING_PROVE(native->properties().supports_graded_threshold_trials());

        // The factory is externally configured even though it produces
        // compatible native DP patches. Keep its ownership and policy.
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            std::unique_ptr<IntegratorBase> owned(prototype.clone());
            auto& solver = *owned;
            solver.set_function_factory(external_factory);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_PROVE(!solver.local_accuracy_settings().has_value());
            for (bool affine : {false, true}) {
                if (affine)
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                const auto first = solver.step(fixed);
                const auto next = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
                for (const auto* result : {&first, &next}) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                    ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->has_affine_continuation(), affine);
                    for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)})
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(result->final_time() - start, dp),
                            result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                }
            }
        });

        // A genuine multiple-precision factory must not be silently
        // replaced by the built-in DP representation.
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> mp_sweeper = TrivialSweeper<FloatMP>(precision);
        const ValidatedFunctionPatchFactory mp_factory(
            new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(mp_sweeper));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            checked_native_factory_projection(mp_factory, chart, 1u));
        TaylorSeriesIntegrator incompatible(StepMaximumError(1e-6), external_sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        incompatible.set_function_factory(mp_factory);
        NumericalProducerTestAccess::enable(incompatible, 0u, ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, incompatible.step(fixed));
    }

    //! \brief Establish the non-DP compatibility baseline before retiring legacy dispatch.
    //! \details Picard actually constructs its recurrence using the configured factory.
    //! Ordinary direct SERIES instead constructs its own DP coefficient model.
    //! Preserve that distinction: an ignored factory is not a precision capability.
    void test_legacy_external_factory_representation_baseline() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> mp_sweeper = TrivialSweeper<FloatMP>(precision);
        const ValidatedFunctionPatchFactory mp_factory(
            new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(mp_sweeper));
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const ValidatedIntegrationRequest fixed(field, chart, h, bound, start);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator picard(StepMaximumError(1e-6), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(8u), MaximumTemporalOrder(8u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(8u));
        graded.set_maximum_error_refinement_iterations(1u);
        TaylorSeriesIntegrator series(StepMaximumError(1e-6), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));

        const auto check = [&](IntegratorBase& solver, bool expect_mp, const char* method) {
            solver.set_function_factory(mp_factory);
            ARIADNE_TESTING_PROVE(!solver.local_accuracy_settings().has_value());
            // Explicit DP selection cannot inherit the historical implicit
            // representation behaviour, even before legacy dispatch is retired.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_at_precision(fixed, IntegrationStepSelection(dp)));
            // The common-dispatch flag is deliberately left at its current
            // legacy default: this is a compatibility baseline, not a new
            // implementation of multiple-precision common evidence.
            const auto run = [&](const ValidatedIntegrationRequest& request, const char* stage) {
                try {
                    return solver.step(request);
                } catch (const std::exception&) {
                    throw;
                } catch (...) {
                    throw std::runtime_error(std::string(method) + " " + stage + ": non-standard exception");
                }
            };
            const auto first = run(fixed, "first step");
            const auto next = run(ValidatedIntegrationRequest(field, first, h, bound), "continuation");
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
            for (const auto* result : {&first, &next}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->reach_models().size(), 1u);
                ARIADNE_TESTING_PROVE(!result->parameter_partition().has_value());
                const auto check_representation = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
                    if (expect_mp) {
                        ARIADNE_TESTING_REQUIRE(dynamic_cast<const MPModel*>(patch.raw_pointer()) != nullptr);
                    } else {
                        ARIADNE_TESTING_REQUIRE(dynamic_cast<const NativeParameterTestDPModel*>(patch.raw_pointer()) != nullptr);
                    }
                };
                check_representation(result->evolve_model());
                check_representation(result->reach_models()[0u]);
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                // Evaluate each concrete representation in its own arithmetic.
                // The type-erased patch does not implicitly convert DP
                // arguments to MP, and the analytic reference must use
                // the same precision as the evaluated enclosure.
                const auto check_fibres = [&](auto pr) {
                    using Bounds = FloatBounds<decltype(pr)>;
                    for (const Bounds& sample : {Bounds(0.125_x, pr), Bounds(0.1875_x, pr), Bounds(0.25_x, pr)}) {
                        ARIADNE_TESTING_PROVE(refines(sample * exp(Bounds(result->final_time() - start, pr)),
                            result->evolve_model()(Vector<Bounds>{sample})[0u]));
                        for (const auto& section : sections) {
                            check_representation(section);
                            ARIADNE_TESTING_PROVE(refines(sample * exp(Bounds(middle - start, pr)),
                                section(Vector<Bounds>{sample})[0u]));
                        }
                    }
                };
                if (expect_mp) check_fibres(precision);
                else check_fibres(dp);
            }

            // The present common evidence adapter must reject rather than
            // silently convert or ignore an incompatible representation.
            NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step(fixed));
        };
        check(picard, true, "Taylor Picard");
        check(graded, true, "Graded Taylor Picard");
        // Preserve the one-refinement baseline and also execute the
        // improvement-selection operation at the original MP precision.
        GradedTaylorPicardIntegrator graded_refined(StepMaximumError(1e-6), Order(8u));
        graded_refined.set_maximum_error_refinement_iterations(2u);
        check(graded_refined, true, "Graded Taylor Picard with improvement selection");
        check(series, false, "Taylor SERIES");
    }

    //! \brief Correlated clock and parameter maps share the original chart.
    void test_prepared_correlated_equation() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - q}));
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(NativeParameterTestDPModel({p + q}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a});

        const auto conditioning = join(clock, parameters);
        const auto native_parameters = cast_exact_box(UpperBoxType(conditioning.range()));
        const auto leaf = chart.split(0u).first;
        const auto observed = carried_conditioning_observation(conditioning, native_parameters, chart, leaf);
        ARIADNE_TESTING_PROVE(observed[0u] == ExactIntervalType(0.875_x, 1.0_x));
        ARIADNE_TESTING_PROVE(observed[1u] == ExactIntervalType(-0.375_x, 0.25_x));

        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&classical), static_cast<IntegratorBase*>(&graded),
                                      static_cast<IntegratorBase*>(&picard), static_cast<IntegratorBase*>(&graded_picard),
                                      static_cast<IntegratorBase*>(&posterior), static_cast<IntegratorBase*>(&exponential)}) {
            NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver->step(ValidatedIntegrationRequest::with_conditioning(
                field, mapping, clock, parameters, suggest(h)));
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            const auto next_clock = first.endpoint_clock_map(clock);
            const auto second = solver->step(ValidatedIntegrationRequest::with_conditioning(
                field, first, next_clock, parameters, suggest(h)));
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                for (SizeType slab = 0u; slab != result->reach_models().size(); ++slab)
                    ARIADNE_TESTING_EXPECT_EQUAL(result->reach_parameter_domain(slab), chart);
                const auto sections = result->reach_sections(hlf(h));
                ARIADNE_TESTING_REQUIRE(sections.size() != 0u);
                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const auto exact = [&](const NativeParameterTestDPBounds& elapsed) {
                            return u - v + (NativeParameterTestDPBounds(1u, dp) + u + u + v) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp);
                        };
                        const StepSizeType offset = result == &first ? StepSizeType(0u) : h;
                        ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + h, dp)), result->evolve_model()(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                        for (const auto& section : sections)
                            ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + hlf(h), dp)), section(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                    }
                }
            }
        }
    }

    //! \brief Production branch lifting and numerical observations agree.
    //! \details Exercise the original chart, a fixed parameter, an interior
    //! native clock, fresh independent input and separately conditioned
    //! endpoint. Only the original coordinates are narrowed on a leaf.
    void test_common_carried_argument_observation() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}};
        const ExactBoxType parameters{{2.0_x, 3.0_x}};
        const ExactBoxType leaf{{0.0_x, 0.5_x}, {2.0_x, 2.5_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - sqr(p)}));
        const ExactBoxType native_reach{{0.0_x, 0.5_x}, {0.25_x, 0.5_x},
                                       {2.0_x, 3.0_x}, {-1.0_x, 1.0_x}};
        const auto args = carried_flow_arguments(mapping, native_reach, parameters, 1u);
        const auto full = carried_argument_observation(args, chart, chart);
        const auto observed = carried_argument_observation(args, chart, leaf);
        ARIADNE_TESTING_EXPECT_EQUAL(args.domain(),
            (ExactBoxType{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}, {0.25_x, 0.5_x}, {-1.0_x, 1.0_x}}));
        ARIADNE_TESTING_PROVE(full[0u] == ExactIntervalType(0.0_x, 0.5_x));
        ARIADNE_TESTING_PROVE(observed[0u] == ExactIntervalType(0.0_x, 0.25_x));
        ARIADNE_TESTING_PROVE(observed[1u] == native_reach[1u]);
        ARIADNE_TESTING_PROVE(observed[2u] == leaf[1u]);
        ARIADNE_TESTING_PROVE(observed[3u] == native_reach[3u]);

        // Conditioning is an explicit map, not a new independent axis.
        const ValidatedVectorMultivariateFunctionPatch conditioning(NativeParameterTestDPModel({coordinates.get(1u)}));
        const ExactBoxType native_endpoint{{0.0_x, 0.5_x}, {2.0_x, 3.0_x}, {0.0_x, 1.0_x}};
        const auto endpoint = carried_flow_arguments(mapping, native_endpoint, parameters,
            std::nullopt, &conditioning);
        const auto endpoint_observation = carried_argument_observation(endpoint, chart, leaf);
        ARIADNE_TESTING_EXPECT_EQUAL(endpoint.domain(),
            (ExactBoxType{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}, {0.0_x, 1.0_x}}));
        ARIADNE_TESTING_PROVE(endpoint_observation[0u] == observed[0u]);
        ARIADNE_TESTING_PROVE(endpoint_observation[1u] == observed[2u]);
        ARIADNE_TESTING_PROVE(endpoint_observation[2u] == native_endpoint[2u]);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            carried_argument_observation(args, chart, ExactBoxType{{0.0_x, 1.0_x}}));
        const ExactBoxType wrong_chart{{0.0_x, 0.5_x}, {2.0_x, 3.0_x}};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            carried_argument_observation(args, wrong_chart, leaf));

        // A common native branch may have a larger auxiliary time interval.
        // Test a nonzero starting time with fixed parameters and a time
        // axis following those parameters.
        const ExactBoxType auxiliary{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}, {0.0_x, 2.0_x}};
        const auto point = NativeParameterTestDPModel::projection(auxiliary, range(0u, 1u), sweeper);
        const ExactIntervalType forward(1.0_x, 1.5_x);
        const auto branch = native_additive_branch(point, mapping, parameters, 2u, forward);
        ARIADNE_TESTING_EXPECT_EQUAL(branch.point.domain(), auxiliary);
        ARIADNE_TESTING_PROVE(branch.arguments.domain()[2u] == forward);
        ARIADNE_TESTING_PROVE(compose_native_parameter_branch(branch).domain()[2u] == forward);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_additive_branch(point, mapping, parameters, 2u, std::nullopt));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_additive_branch(point, mapping, parameters, 2u, ExactIntervalType(1.0_x, 3.0_x)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_additive_branch(point, mapping, parameters, std::nullopt, forward));
    }

    //! \brief Retain exact structural operands on rounded independent axes.
    void test_native_additive_structural_coordinates() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), threshold(0.00000095367431640625_x, dp);
        const FloatDP budget(0.0000152587890625_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, threshold);
        const StepSizeType start(FloatDP(ExactDouble(0.5302289774309308), dp));
        const StepSizeType finish(FloatDP(ExactDouble(0.5453434661463962), dp));
        const ExactIntervalType clock(start, finish);
        const ExactBoxType states{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{
            IntervalDomainType(FloatDP(0.5_x, dp), FloatDP(ExactDouble(0.7500000000000001), dp))};
        const auto chart = product(states, parameters);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::projection(chart, range(0u, 1u), carried));
        const auto check = [&](const NativeParameterAdditiveBranch& branch, const auto& original,
                               bool reach, const ExactBoxType& domain) {
            ARIADNE_TESTING_EXPECT_EQUAL(branch.arguments.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(branch.point.model(0u).error().raw(), original.model(0u).error().raw());
            const auto ordinary = compose_native_parameter_branch(branch);
            CompositionAccuracyRecord record;
            const auto controlled = compose_with_scoped_accuracy(branch.point, branch.arguments,
                std::vector<FloatDP>{threshold}, std::vector<FloatDP>{budget}, record,
                [](NativeParameterTestDPModel result, const std::vector<FloatDP>& correction) {
                    result.model(0u).error() += NativeParameterTestDPModel::ErrorType(correction[0u]);
                    return result;
                });
            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
            ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] <= budget);
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(controlled.domain(), domain);
            for (const NativeParameterTestDPBounds& x : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(FloatDP(ExactDouble(0.7500000000000001), dp))}) {
                    for (const auto& instant : {start, finish}) {
                        const Vector<NativeParameterTestDPBounds> sample = reach ? Vector<NativeParameterTestDPBounds>{x, p, NativeParameterTestDPBounds(instant, dp)} : Vector<NativeParameterTestDPBounds>{x, p};
                        const NativeParameterTestDPBounds expected = x + NativeParameterTestDPBounds((reach ? instant : finish) - start, dp) * p;
                        ARIADNE_TESTING_PROVE(refines(expected, ordinary(sample)[0u]));
                        ARIADNE_TESTING_PROVE(refines(expected, controlled(sample)[0u]));
                    }
                }
            }
        };
        // Full matching time and fixed-parameter intervals require exact
        // unit coordinates; their physical projections round outwards.
        const auto native_chart = product(product(states, clock), parameters);
        const auto coordinates = NativeParameterTestDPModel::identity(native_chart, exact);
        ARIADNE_TESTING_PROVE(coordinates.model(1u).error().raw() > zero);
        ARIADNE_TESTING_PROVE(coordinates.model(2u).error().raw() > zero);
        const NativeParameterTestDPModel point({coordinates[0u] + (coordinates[1u] - NativeParameterTestDPBounds(start, dp)) * coordinates[2u]});
        const auto reach = native_additive_branch(point, mapping, parameters, 1u, clock);
        ARIADNE_TESTING_PROVE(reach.point.domain()[1u] == ExactIntervalType(-1, 1));
        ARIADNE_TESTING_PROVE(reach.point.domain()[2u] == ExactIntervalType(-1, 1));
        ARIADNE_TESTING_PROVE(reach.arguments.model(1u).error().raw() == zero);
        ARIADNE_TESTING_PROVE(reach.arguments.model(2u).error().raw() == zero);
        ARIADNE_TESTING_EXPECT_EQUAL(point.domain(), native_chart);
        check(reach, point, true, product(chart, clock));

        const auto endpoint_coordinates = NativeParameterTestDPModel::identity(chart, exact);
        const NativeParameterTestDPModel endpoint({endpoint_coordinates[0u] + NativeParameterTestDPBounds(finish - start, dp) * endpoint_coordinates[1u]});
        const auto end = native_additive_branch(endpoint, mapping, parameters, std::nullopt, std::nullopt);
        ARIADNE_TESTING_PROVE(end.point.domain()[1u] == ExactIntervalType(-1, 1));
        check(end, endpoint, false, chart);

        // A proper forward subinterval must NOT reinterpret the original
        // time scaling. Only the matching parameter axis is normalized.
        const auto wider_chart = product(product(states, ExactIntervalType(0u, 1u)), parameters);
        const auto wider = NativeParameterTestDPModel::identity(wider_chart, exact);
        const NativeParameterTestDPModel wider_point({wider[0u] + (wider[1u] - NativeParameterTestDPBounds(start, dp)) * wider[2u]});
        const auto restricted = native_additive_branch(wider_point, mapping, parameters, 1u, clock);
        ARIADNE_TESTING_PROVE(restricted.point.domain()[1u] == wider_chart[1u]);
        ARIADNE_TESTING_PROVE(restricted.point.domain()[2u] == ExactIntervalType(-1, 1));
        check(restricted, wider_point, true, product(chart, clock));

        // An explicitly conditioned parameter is a physical map, even
        // when its domain coincides with the native parameter interval.
        const auto conditioned = ValidatedVectorMultivariateFunctionPatch(
            NativeParameterTestDPModel({endpoint_coordinates[0u] * NativeParameterTestDPBounds(zero) + NativeParameterTestDPBounds(0.625_x, dp)}));
        const auto fixed = native_additive_branch(endpoint, mapping, parameters, std::nullopt, std::nullopt, &conditioned);
        ARIADNE_TESTING_EXPECT_EQUAL(fixed.point.domain(), endpoint.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(compose_native_parameter_branch(fixed).domain(), chart);
    }

    //! \brief Native MP composition retains the carried chart, clock and fixed parameters.
    void test_mp_native_additive_coordinates() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType states{{0.125_x, 0.25_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto chart = product(states, parameters);
        const ExactIntervalType clock(0.5_x, 0.625_x);
        const ExactIntervalType auxiliary(0.375_x, 0.625_x);
        const auto wide = product(states, auxiliary, parameters);
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::projection(chart, range(0u, 1u), sweeper));
            const auto coordinates = MPModel::identity(wide, sweeper);
            const MPModel point({coordinates[0u] + (coordinates[1u] - B(0.5_x, precision)) * coordinates[2u]});
            const auto endpoint_coordinates = MPModel::identity(chart, sweeper);
            const MPModel endpoint({endpoint_coordinates[0u] + B(0.125_x, precision) * endpoint_coordinates[1u]});
            const auto reach = native_additive_branch(point, mapping, parameters, 1u, clock);
            const auto end = native_additive_branch(endpoint, mapping, parameters, std::nullopt, std::nullopt);
            ARIADNE_TESTING_EXPECT_EQUAL(reach.point.domain(), wide);
            const TypedNativeParameterAdditiveComposition<MPModel> composition{{reach}, end};
            const auto maps = prepare_native_additive_maps(composition);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.reaches[0u].domain(), product(chart, clock));
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.reaches[0u].precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.precision(), precision);
            for (const B& x : {B(0.125_x, precision), B(0.25_x, precision)}) {
                for (const B& p : {B(0.5_x, precision), B(0.75_x, precision)}) {
                    for (const B& time : {B(0.5_x, precision), B(0.5625_x, precision), B(0.625_x, precision)}) {
                        ARIADNE_TESTING_PROVE(refines(x + (time - B(0.5_x, precision)) * p,
                            maps.reaches[0u](Vector<B>{x, p, time})[0u]));
                    }
                    ARIADNE_TESTING_PROVE(refines(x + B(0.125_x, precision) * p,
                        maps.endpoint(Vector<B>{x, p})[0u]));
                }
            }
            const auto other = precision == MultiplePrecision(128_bits) ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other);
            const ValidatedVectorMultivariateFunctionPatch mixed(MPModel::projection(chart, range(0u, 1u), other_sweeper));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                native_additive_branch(point, mixed, parameters, 1u, clock));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                native_additive_branch(point, mapping, parameters, 1u, clock, &mixed));
        }
    }

    //! \brief Native observations preserve sub-DP differences and independent axes.
    void test_native_mp_carried_argument_range() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const ExactIntervalType clock(0.5_x, 0.625_x);
        const ExactBoxType fresh{{-0.25_x, 0.25_x}};
        const auto domain = product(chart, clock, fresh);
        const auto leaf = chart.split(0u).first;
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(domain, sweeper);
            // The MP128/256 shift is smaller than one DP ulp of either
            // state endpoint, but exactly representable in native MP.
            const B shift = precision.bits() == 53u ? B(0x1p-50_x, precision) : B(0x1p-70_x, precision);
            const MPModel arguments({coordinates[0u] + shift, coordinates[1u], coordinates[2u], coordinates[3u]});
            const auto check = [&](const ExactBoxType& observed_leaf) {
                const auto result = carried_argument_range(arguments, chart, observed_leaf);
                ARIADNE_TESTING_REQUIRE(result.dimension() == 4u);
                const auto lower = B(Dyadic(observed_leaf[0u].lower_bound()), precision) + shift;
                const auto upper = B(Dyadic(observed_leaf[0u].upper_bound()), precision) + shift;
                ARIADNE_TESTING_EXPECT_EQUAL(result[0u].lower_bound().raw(), lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(result[0u].upper_bound().raw(), upper.upper_raw());
                ARIADNE_TESTING_PROVE(Dyadic(result[0u].lower_bound().raw()) > Dyadic(observed_leaf[0u].lower_bound()));
                const auto expected = product(observed_leaf, clock, fresh);
                for (SizeType i = 0u; i != result.dimension(); ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result[i].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(result[i].upper_bound().raw().precision(), precision);
                    if (i != 0u) {
                        ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(result[i].lower_bound().raw()), Dyadic(expected[i].lower_bound()));
                        ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(result[i].upper_bound().raw()), Dyadic(expected[i].upper_bound()));
                    }
                }
            };
            check(chart);
            check(leaf);
            check(chart.split(0u).second);
            ARIADNE_TESTING_EXPECT_EQUAL(arguments.domain(), domain);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_argument_range(arguments, chart, ExactBoxType{{0.0_x, 0.25_x}, {0.5_x, 0.75_x}}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_argument_range(arguments, leaf, leaf));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_argument_range(arguments, chart, ExactBoxType{{0.125_x, 0.25_x}}));
        }
    }

    //! \brief Conditioning retains native precision and the full independent suffix.
    void test_native_mp_conditioning_range() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const ExactBoxType parameters{{0.375_x, 0.875_x}};
        const ExactBoxType fresh{{-0.25_x, 0.25_x}};
        const auto all_parameters = product(parameters, fresh);
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B shift = precision.bits() == 53u ? B(0x1p-50_x, precision) : B(0x1p-70_x, precision);
            const MPModel conditioning({coordinates[1u] + shift});
            const auto halves = chart.split(1u);
            for (const auto& leaf : {chart, halves.first, halves.second}) {
                const auto observed = carried_conditioning_range(conditioning, parameters, chart, leaf);
                const auto with_suffix = carried_conditioning_with_suffix_range(conditioning, all_parameters, chart, leaf);
                ARIADNE_TESTING_REQUIRE(observed.dimension() == 1u);
                ARIADNE_TESTING_REQUIRE(with_suffix.dimension() == 2u);
                const B lower = B(Dyadic(leaf[1u].lower_bound()), precision) + shift;
                const B upper = B(Dyadic(leaf[1u].upper_bound()), precision) + shift;
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].lower_bound().raw(), lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].upper_bound().raw(), upper.upper_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[0u].lower_bound().raw(), lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[0u].upper_bound().raw(), upper.upper_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(with_suffix[1u].lower_bound().raw()), Dyadic(fresh[0u].lower_bound()));
                ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(with_suffix[1u].upper_bound().raw()), Dyadic(fresh[0u].upper_bound()));
                for (SizeType j = 0u; j != with_suffix.dimension(); ++j) {
                    ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[j].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[j].upper_bound().raw().precision(), precision);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].upper_bound().raw().precision(), precision);
            }
            // The shift violates this hard DP parameter limit, even if it
            // would be invisible in a nearest-rounded DP conversion.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_range(conditioning, ExactBoxType{{0.5_x, 0.75_x}}, chart, chart));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_with_suffix_range(conditioning, ExactBoxType(0u), chart, chart));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_range(conditioning, parameters, chart, ExactBoxType{{0.125_x, 0.25_x}}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_range(conditioning, parameters, halves.first, halves.first));
        }
    }

    //! \brief State and parameter observations share a leaf and native precision.
    void test_native_mp_state_parameter_range() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const ExactBoxType fixed{{0.5_x, 0.75_x}};
        const ExactBoxType conditioned{{0.375_x, 0.875_x}};
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B shift = precision.bits() == 53u ? B(0x1p-50_x, precision) : B(0x1p-70_x, precision);
            const MPModel mapping({coordinates[0u] + coordinates[1u] + shift});
            const MPModel conditioning({coordinates[1u] - shift});
            const auto state_halves = chart.split(0u);
            const auto parameter_halves = chart.split(1u);
            for (const auto& leaf : {chart, state_halves.first, state_halves.second,
                                     parameter_halves.first, parameter_halves.second}) {
                const auto independent = carried_state_parameter_range(mapping, fixed, leaf);
                const auto correlated = carried_state_parameter_range(mapping, conditioned, leaf, &conditioning);
                const auto state_only = carried_state_parameter_range(mapping, ExactBoxType(0u), leaf);
                ARIADNE_TESTING_REQUIRE(independent.dimension() == 2u);
                ARIADNE_TESTING_REQUIRE(correlated.dimension() == 2u);
                ARIADNE_TESTING_REQUIRE(state_only.dimension() == 1u);
                const B x_lower(Dyadic(leaf[0u].lower_bound()), precision);
                const B x_upper(Dyadic(leaf[0u].upper_bound()), precision);
                const B p_lower(Dyadic(leaf[1u].lower_bound()), precision);
                const B p_upper(Dyadic(leaf[1u].upper_bound()), precision);
                const B state_lower = x_lower + p_lower + shift;
                const B state_upper = x_upper + p_upper + shift;
                for (const auto* enclosure : {&independent, &correlated, &state_only}) {
                    ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[0u].lower_bound().raw(), state_lower.lower_raw());
                    ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[0u].upper_bound().raw(), state_upper.upper_raw());
                    for (SizeType j = 0u; j != enclosure->dimension(); ++j) {
                        ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[j].lower_bound().raw().precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[j].upper_bound().raw().precision(), precision);
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(independent[1u].lower_bound().raw(), p_lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(independent[1u].upper_bound().raw(), p_upper.upper_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(correlated[1u].lower_bound().raw(), (p_lower - shift).lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(correlated[1u].upper_bound().raw(), (p_upper - shift).upper_raw());
            }
            const auto other = precision == MultiplePrecision(128_bits) ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other);
            const MPModel mixed({MPModel::identity(chart, other_sweeper)[1u]});
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, conditioned, chart, &mixed));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, conditioned, chart));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, fixed, chart, &conditioning));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, fixed, ExactBoxType{{0.0_x, 0.25_x}, {0.5_x, 0.75_x}}));
            ARIADNE_TESTING_EXPECT_EQUAL(mapping.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(conditioning.domain(), chart);
        }
    }

    //! \brief Materialization keeps distinct native slabs and endpoint enclosures.
    void test_mp_native_materialized_bounds() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType h(0.25_x);
        const auto full = product(chart, ExactIntervalType(0u, h));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(full, sweeper);
            const B shift(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const MPModel flow({coordinates[0u] + coordinates[1u] + shift});
            const auto halves = full.split(1u);
            const auto left = restriction(flow, halves.first);
            const auto right = restriction(flow, halves.second);
            const auto endpoint = partial_evaluate(flow, 1u, h);
            TypedNativeParameterStepMaps<FloatMP> maps{
                {ValidatedVectorMultivariateFunctionPatch(left), ValidatedVectorMultivariateFunctionPatch(right)},
                ValidatedVectorMultivariateFunctionPatch(endpoint), StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u)};
            const auto lo = left.range()[0u].lower_bound().raw();
            const auto hi = right.range()[0u].upper_bound().raw();
            const auto expected_endpoint = endpoint.range();
            auto mixed = maps;
            const auto other = precision == MultiplePrecision(128_bits) ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other);
            const auto other_coordinates = MPModel::identity(full, other_sweeper);
            const MPModel other_flow({other_coordinates[0u] + other_coordinates[1u]});
            mixed.reaches[1u] = ValidatedVectorMultivariateFunctionPatch(restriction(other_flow, halves.second));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, native_step_map_bounds(mixed));
            const auto step = materialize_native_step_maps(h, maps);
            ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_reach<FloatMP>()[0u].lower_bound().raw(), lo);
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_reach<FloatMP>()[0u].upper_bound().raw(), hi);
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_evolve<FloatMP>()[0u].lower_bound().raw(), expected_endpoint[0u].lower_bound().raw());
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_evolve<FloatMP>()[0u].upper_bound().raw(), expected_endpoint[0u].upper_bound().raw());
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
            ARIADNE_TESTING_PROVE(step.native_reach<FloatMP>()[0u].lower_bound().raw() <
                step.native_evolve<FloatMP>()[0u].lower_bound().raw());
            ARIADNE_TESTING_PROVE(Dyadic(step.reach()[0u].upper_bound().raw()) >= Dyadic(hi));
        }
        const UpperBoxType box{{0.125_x, 0.25_x}};
        const ValidatedIntegrationStep legacy(h, box, box);
        ARIADNE_TESTING_EXPECT_EQUAL(legacy.native_reach<FloatDP>()[0u].lower_bound().raw(), box[0u].lower_bound().raw());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, legacy.native_evolve<FloatMP>());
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
            std::cerr << "--case requires an exact numerical-request test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_numerical_request"
        : "test_numerical_request." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define NUMERICAL_REQUEST_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestNumericalRequest, method);    \
        ++registered;                                                            \
    }
#include "numerical_request_cases.inc"
#undef NUMERICAL_REQUEST_CASE
    if (registered == 0u) {
        std::cerr << "Unknown numerical-request test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
