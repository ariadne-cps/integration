/***************************************************************************
 *            tests/test_native_parameter_step.cpp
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

/** @file tests/test_native_parameter_step.cpp
 *  @brief Requested numerical duration takes precedence over temporal reduction.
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

class TestNativeParameterStep : public Ariadne::Testing::ContextFixture {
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















    //! \brief External compute-only bounders cannot select the transaction duration.
    void test_legacy_bounder_fixed_adapter() {
        using namespace Ariadne::IntegrationDetail;
        class LegacyBounder final : public BounderInterface {
            EulerBounder _native;
          public:
            enum class Mode { EXACT, SHORT, INCONCLUSIVE, INVALID };
            Mode mode = Mode::EXACT;
            mutable SizeType calls = 0u;
            mutable SizeType convention = 0u;
            LegacyBounder* clone() const override { return new LegacyBounder(*this); }
            Void _write(OutputStream& os) const override { os << "LegacyBounder"; }
            Pair<StepSizeType, UpperBoxType> dispatch(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const StepSizeType& start, const BoxDomainType& parameters,
                const Suggestion<StepSizeType>& cap, SizeType kind) const {
                ++calls;
                convention = kind;
                const auto h = static_cast<const StepSizeType&>(cap);
                if (mode == Mode::INCONCLUSIVE) throw BoundingNotFoundException("External proof failed");
                if (mode == Mode::INVALID) return {h + h, UpperBoxType(initial)};
                const auto trial = mode == Mode::SHORT ? hlf(h) : h;
                const bool timed = kind == 1u || kind == 3u;
                auto bound = _native.try_compute_fixed(field, initial, start, parameters, timed, trial);
                if (!bound) throw BoundingNotFoundException("Fixture proof failed");
                return {trial, std::move(*bound)};
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, StepSizeType(0u), BoxDomainType(0u), cap, 0u);
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const StepSizeType& start,
                const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, start, BoxDomainType(0u), cap, 1u);
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const BoxDomainType& parameters,
                const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, StepSizeType(0u), parameters, cap, 2u);
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const StepSizeType& start, const BoxDomainType& parameters,
                const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, start, parameters, cap, 3u);
            }
        };
        LegacyBounder legacy;
        const ExactBoxType chart{{0.125_x, 0.25_x}}, parameters{{0.0_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        for (bool timed : {false, true}) {
            for (bool parametric : {false, true}) {
                const auto n = 1u + (timed ? 1u : 0u) + (parametric ? 1u : 0u);
                const auto x = EffectiveScalarMultivariateFunction::coordinate(n, 0u);
                const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
                const auto fixed_parameters = parametric ? parameters : ExactBoxType(0u);
                const auto before = legacy.calls;
                const auto exact = legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h);
                ARIADNE_TESTING_REQUIRE(exact.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(legacy.calls, before + 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(legacy.convention, (timed ? 1u : 0u) + (parametric ? 2u : 0u));
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.25_x, dp) * exp(NativeParameterTestDPBounds(h, dp)), cast_singleton((*exact)[0u])));
                legacy.mode = LegacyBounder::Mode::SHORT;
                ARIADNE_TESTING_PROVE(!legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h).has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(legacy.calls, before + 2u);
                legacy.mode = LegacyBounder::Mode::INCONCLUSIVE;
                ARIADNE_TESTING_PROVE(!legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h).has_value());
                legacy.mode = LegacyBounder::Mode::INVALID;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h));
                legacy.mode = LegacyBounder::Mode::EXACT;
            }
        }

        // Exercise the configured custom bounder through the actual common
        // SERIES producer, not only the interface adapter.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(StepMaximumError(1e-6), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        solver.set_bounder(legacy);
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h), start));
        const auto result = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.25_x, dp) * exp(NativeParameterTestDPBounds(h, dp)),
            result.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0.25_x, dp)})[0u]));
        legacy.mode = LegacyBounder::Mode::SHORT;
        solver.set_bounder(legacy);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
    }

    //! \brief The actual Euler bounding step limit is subject to the common partition policy.
    //! \details For x'=-x^2, x(0)=p(1-p), p in [0,1], the Bernstein root
    //! state box has upper endpoint 1/2, while both half boxes have upper
    //! endpoint 1/4. The unchanged Lipschitz step cap is therefore 1/2
    //! on the root and 1 on each half. At h=3/4 the actual bounder proof
    //! must try the two parameter halves before reducing time.
    void test_fixed_duration_bounding() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.75_x), smaller(0.375_x), floor_duration(0.0625_x);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
        const auto parameter = coordinates.get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({parameter - sqr(parameter)}));
        const auto state_coordinate = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{-sqr(state_coordinate)});
        const EulerBounder euler;
        const BounderInterface& bounder = euler;
        const ExactBoxType fixed_parameters(0u);
        const StepSizeType start(0u);
        const auto prepare = [&](const StepSizeType& duration) {
            return BoundingCandidate{duration, mapping};
        };
        const auto prove_bound = [&](const BoundingCandidate& candidate, const ExactBoxType& leaf_domain) {
            const ExactBoxType initial = cast_exact_box(UpperBoxType(
                candidate.mapping.range(leaf_domain, BoundingMethod::Bernstein, 0u)));
            return bounder.try_compute_fixed(field, initial, start, fixed_parameters, true, candidate.duration);
        };
        const auto root_only = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u}, prepare, prove_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        const auto partitioned = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 1u}, prepare, prove_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.duration, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.temporal_retries, 0u);
        ARIADNE_TESTING_REQUIRE(partitioned.certificates.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);
        for (const auto& proof : partitioned.certificates) {
            ARIADNE_TESTING_PROVE(definitely(is_bounded(proof.evidence)));
            // Every half contains a parameter giving x(0)=1/4 and one
            // giving x(0)=0. The whole certified tube includes these.
            ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.0_x, 0.25_x}}, proof.evidence));
        }

        // Both built-in bounders expose the same fixed-h proof operation.
        // On a case where the ordinary adaptive entry point accepts exactly
        // h, the proof result must equal its bound, including forwarding.
        const ExponentialBounder exponential;
        const ExactBoxType small_initial{{0.0_x, 0.125_x}};
        const StepSizeType short_duration(0.125_x);
        for (const BounderInterface* configured : {static_cast<const BounderInterface*>(&euler),
                                                 static_cast<const BounderInterface*>(&exponential)}) {
            const auto adaptive = configured->compute(field, small_initial, start, fixed_parameters, suggest(short_duration));
            ARIADNE_TESTING_EXPECT_EQUAL(adaptive.first, short_duration);
            const BounderHandle handle(*configured);
            const auto exact = handle.try_compute_fixed(field, small_initial, start, fixed_parameters, true, short_duration);
            ARIADNE_TESTING_REQUIRE(exact.has_value());
            ARIADNE_TESTING_PROVE(refines(*exact, adaptive.second));
            ARIADNE_TESTING_PROVE(refines(adaptive.second, *exact));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                handle.try_compute_fixed(field, small_initial, start, fixed_parameters, false, short_duration));
        }
    }


    //! \brief Carry a successful search across actual integration steps.
    void test_bounding_search_optional_candidate() {
        using IntegrationDetail::ScopedBoundingSearch;
        const std::optional<BoundingPartitionHistory> inherited;
        const ExactBoxType domain{{0.0_x, 1.0_x}};
        const StepSizeType baseline(0.25_x), bounded(0.375_x), larger(0.5_x);
        ScopedBoundingSearch search(inherited, false);
        // No bound search has run: the ordinary disabled-splitting path
        // must never read a disengaged optional's Dyadic members.
        ARIADNE_TESTING_PROVE(!search.accepted(baseline).has_value());
        search.record(BoundingPartitionHistory{ParameterPartition(domain), 1u, baseline, bounded});
        ARIADNE_TESTING_PROVE(!search.accepted(larger).has_value());
        const auto accepted = search.accepted(bounded);
        ARIADNE_TESTING_REQUIRE(accepted.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted->ascent_level, 1u);
        const auto shortened = search.accepted(baseline);
        ARIADNE_TESTING_REQUIRE(shortened.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(shortened->ascent_level, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted->ascent_level, 1u);

        // A new proposal may have no global proof. It must not publish
        // the prior rejected proposal's hint, even at the same duration.
        {
            ScopedBoundingSearch::FixedProposal proposal;
            ARIADNE_TESTING_PROVE(search.fixed_proposal_active());
            ARIADNE_TESTING_PROVE(!search.accepted(bounded).has_value());
            search.record(BoundingPartitionHistory{ParameterPartition(domain), 0u, bounded, bounded});
        }
        ARIADNE_TESTING_PROVE(!search.fixed_proposal_active());
        ARIADNE_TESTING_REQUIRE(search.accepted(bounded).has_value());
        {
            ScopedBoundingSearch::FixedProposal proposal;
            ARIADNE_TESTING_PROVE(!search.accepted(bounded).has_value());
        }
        ARIADNE_TESTING_PROVE(!search.fixed_proposal_active());
        ARIADNE_TESTING_PROVE(!search.accepted(baseline).has_value());
    }

    void test_bounding_search_continuation() {
        using namespace IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{zero, x * sqr(1 - x)});
        const ExactBoxType initial{{0.0_x, 1.0_x}, {-0.25_x, 0.25_x}};
        TaylorSeriesIntegrator solver(TrivialSweeper<FloatDP>(dp), DEFAULT_LIPSCHITZ_TOLERANCE, Order(3u));
        solver.set_bounding_partition_depth(1u);
        const StepSizeType half(0.5_x), three_eighths(0.375_x), excessive(0.75_x);
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), half);
        ARIADNE_TESTING_REQUIRE(first.bounding_partition_history().has_value());
        const auto& hint = *first.bounding_partition_history();
        ARIADNE_TESTING_EXPECT_EQUAL(hint.ascent_level, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(hint.partition.maximum_depth(), 1u);
        const ValidatedIntegrationRequest continuation(field, first, suggest(excessive));
        ARIADNE_TESTING_REQUIRE(continuation.inherited_bounding_partition_history().has_value());
        AffineStepProfile profile;
        const auto second = [&] {
            const ScopedAffineStepProfile scope(&profile);
            return solver.step(continuation);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), three_eighths);
        ARIADNE_TESTING_REQUIRE(second.bounding_partition_history().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.bounding_partition_history()->ascent_level, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.bounding_partition_history()->partition.maximum_depth(), 1u);
        const auto count = [&](AffineProfileEvent event) { return profile.events[static_cast<std::size_t>(event)]; };
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringWarmStart), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringBacktrack), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringGeometryReplayed), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(hint.ascent_level, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(hint.partition.domain(), initial);
        // A fresh request on the same solver cannot inherit the prior
        // trajectory's predictor, even on the same thread.
        AffineStepProfile fresh_profile;
        {
            const ScopedAffineStepProfile scope(&fresh_profile);
            const auto fresh = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.time_step(), half);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(fresh_profile.events[static_cast<std::size_t>(AffineProfileEvent::CoveringWarmStart)], 0u);

        // Common acceptance starts at the requested cap, not the legacy
        // bounder's adaptive baseline/ascent ladder. Carry the rectangular
        // proof geometry from the accepted fixed proposal without
        // inventing an ascent level or a second duration search.
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto prepared_first = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_first.time_step(), half);
        ARIADNE_TESTING_REQUIRE(prepared_first.bounding_partition_history().has_value());
        const auto& prepared_hint = *prepared_first.bounding_partition_history();
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.ascent_level, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.baseline_duration, half);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.bounded_duration, half);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(prepared_first.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_first.parameter_partition()->maximum_depth(), 0u);
        AffineStepProfile prepared_profile;
        const auto prepared_second = [&] {
            const ScopedAffineStepProfile scope(&prepared_profile);
            return solver.step(ValidatedIntegrationRequest(field, prepared_first, suggest(excessive)));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_second.time_step(), three_eighths);
        ARIADNE_TESTING_REQUIRE(prepared_second.bounding_partition_history().has_value());
        const auto& next_hint = *prepared_second.bounding_partition_history();
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.ascent_level, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.baseline_duration, three_eighths);
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.bounded_duration, three_eighths);
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.bounded_duration, half);
        const auto prepared_count = [&](AffineProfileEvent event) {
            return prepared_profile.events[static_cast<std::size_t>(event)];
        };
        ARIADNE_TESTING_PROVE(prepared_count(AffineProfileEvent::CoveringGeometryReplayed) > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_count(AffineProfileEvent::CoveringAscentAttempt), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_count(AffineProfileEvent::EulerAdaptiveCalls), 0u);
        ARIADNE_TESTING_PROVE(prepared_count(AffineProfileEvent::CoveringRejected) > 0u);
        ARIADNE_TESTING_PROVE(prepared_count(AffineProfileEvent::CoveringAccepted) > 0u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds y(0.125_x, dp);
            const auto endpoint = prepared_second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
            ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(half + three_eighths, dp) * sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample), endpoint[1u]));
        }
        AffineStepProfile prepared_fresh_profile;
        {
            const ScopedAffineStepProfile scope(&prepared_fresh_profile);
            const auto fresh = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.time_step(), half);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_fresh_profile.events[static_cast<std::size_t>(AffineProfileEvent::CoveringGeometryReplayed)], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_fresh_profile.events[static_cast<std::size_t>(AffineProfileEvent::CoveringGeometryReused)], 0u);
    }























    //! \brief Internal existence evidence cannot silently replace a caller's constraint.
    void test_certified_equation_tube_provenance() {
        using namespace IntegrationDetail;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{parameter});
        const EulerBounder bounder;
        const auto tube = bounder.try_compute_fixed(field, initial, start, parameters, true, h);
        ARIADNE_TESTING_REQUIRE(tube.has_value());
        const ValidatedIntegrationRequest adaptive(field, initial, start, suggest(h), parameters);
        const auto internal = CertifiedFlowBoundAccess::fixed(adaptive, *tube);
        const ValidatedIntegrationRequest external(field, initial, start, h, parameters, *tube);
        const ValidatedIntegrationRequest impossible(field, initial, start, h, parameters, UpperBoxType(initial));
        ARIADNE_TESTING_PROVE(internal.has_bounding_box());
        ARIADNE_TESTING_PROVE(!internal.has_state_bound_constraint());
        ARIADNE_TESTING_PROVE(!internal.step_size_is_maximum());
        ARIADNE_TESTING_PROVE(external.has_state_bound_constraint());
        ARIADNE_TESTING_PROVE(!FixedNumericalRequest(internal).has_state_bound_constraint());
        ARIADNE_TESTING_PROVE(FixedNumericalRequest(external).has_state_bound_constraint());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, CertifiedFlowBoundAccess::fixed(external, *tube));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, CertifiedFlowBoundAccess::fixed(adaptive, UpperBoxType(ExactBoxType{{0, 0}})));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        for (IntegratorBase* solver : std::vector<IntegratorBase*>{&exponential, &posterior}) {
            for (const bool common : {false, true}) {
                if (common)
                    NumericalProducerTestAccess::enable(*solver, 0u, ParameterPartitionPolicy::STATIC);
                const auto result = solver->step(internal);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), product(initial, parameters));
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)})
                    for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp)})
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(h, dp)*p,
                            result.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, p})[0u]));
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver->step(impossible));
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





    //! \brief Identical two-step symbolic continuation fixture for each native backend.
    void check_prepared_symbolic_equation(IntegratorBase* solver) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto polynomial = NativeParameterTestDPModel::identity(chart, sweeper);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicTaylorState initial(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
            SymbolicRemainderPolicy(32u));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1, y - y + 1});
        const StepSizeType start(0.5_x), h(0.125_x);
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        const Vector<NativeParameterTestDPBounds> sample(2u, NativeParameterTestDPBounds(0u, dp));
        solver->set_remainder_policy(initial.remainder_policy());
        NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
        const auto first = [&]() {
            try {
                return solver->step(ValidatedIntegrationRequest(field, initial, suggest(h), start));
            } catch (const std::bad_alloc&) {
                throw std::runtime_error("Prepared symbolic equation: allocation failure during first public step");
            }
        }();
        ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
        const auto second = [&]() {
            try {
                return solver->step(ValidatedIntegrationRequest(field, first, suggest(h)));
            } catch (const std::bad_alloc&) {
                throw std::runtime_error("Prepared symbolic equation: allocation failure during second public step");
            }
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
        for (const auto* result : {&first, &second}) {
            // A suggestion is an upper bound, not a prescribed duration.
            // Keep the requested-duration-first obligation: if a step
            // shortened, every larger dyadic trial must fail with the
            // same symbolic input, native settings and inherited tree.
            ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(result->time_step() <= h);
            const auto& prior = result == &first ? initial : first.symbolic_continuation()->evolve_model();
            const auto inherited = result == &first ? std::optional<ParameterPartition>{} : first.parameter_partition();
            const ValidatedVectorMultivariateFunctionPatch observation(prior.materialize());
            auto trial_duration = h;
            while (trial_duration > result->time_step()) {
                const auto fixed = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, symbolic_flow_domain(prior),
                        suggest(trial_duration), result->initial_time()));
                const PreparedNumericalStep prepared(fixed, chart, inherited,
                    observation, nullptr, nullptr, &prior);
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    NumericalProducerTestAccess::accept_prepared(*solver, prepared));
                trial_duration = hlf(trial_duration);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(trial_duration, result->time_step());
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            const auto* symbolic = result->symbolic_continuation();
            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), result->initial_time());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result->time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->final_time(), result->final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
            const auto& remainder = symbolic->evolve_model().symbolic_remainder();
            ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < FloatDP(0.0009765625_x, dp));
            const auto value = symbolic->evolve_model()(sample);
            const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
            for (SizeType j = 0u; j != 2u; ++j) {
                ARIADNE_TESTING_PROVE(refines(elapsed - NativeParameterTestDPBounds(radius), value[j]));
                ARIADNE_TESTING_PROVE(refines(elapsed + NativeParameterTestDPBounds(radius), value[j]));
            }
            const auto middle_time = result->initial_time() + hlf(result->time_step());
            const auto sections = symbolic->reach_sections(middle_time);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            const NativeParameterTestDPBounds middle_elapsed(middle_time - start, dp);
            for (const auto& middle : sections) {
                ARIADNE_TESTING_PROVE(middle.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto middle_value = middle(sample);
                for (SizeType j = 0u; j != 2u; ++j) {
                    ARIADNE_TESTING_PROVE(refines(middle_elapsed - NativeParameterTestDPBounds(radius), middle_value[j]));
                    ARIADNE_TESTING_PROVE(refines(middle_elapsed + NativeParameterTestDPBounds(radius), middle_value[j]));
                }
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
    }

    void test_prepared_symbolic_classical() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_symbolic_equation(&classical);
    }

    void test_prepared_symbolic_graded() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        check_prepared_symbolic_equation(&graded);
    }

    void test_prepared_symbolic_picard() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_prepared_symbolic_equation(&picard);
    }

    void test_prepared_symbolic_graded_picard() {
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        check_prepared_symbolic_equation(&graded_picard);
    }

    void test_prepared_symbolic_posterior() {
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_symbolic_equation(&posterior);
    }

    void test_prepared_symbolic_exponential() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_symbolic_equation(&exponential);
    }

    //! \brief The production compression offer must preserve inherited generators.
    void test_prepared_symbolic_exponential_compression() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY,
            0u, true);
        check_prepared_symbolic_equation(&exponential);
    }

    //! \brief Localize the two-dimensional constant-drift proof without a carried composition.
    //! \details The native posterior and exponential methods must be tested separately
    //! from the new symbolic path. Reuse exactly its domain, field and configuration.
    void check_prepared_symbolic_native_stages(IntegratorBase& solver) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
            SymbolicRemainderPolicy(32u));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1, y - y + 1});
        const StepSizeType start(0.5_x), h(0.125_x);
        const ValidatedVectorMultivariateFunctionPatch observation(initial.materialize());
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), suggest(h), start));
        const PreparedNumericalStep prepared(fixed, chart, std::nullopt, observation, nullptr, nullptr, &initial);
        // Keep the diagnostic stages separate. A failed native proof is not
        // evidence of an allocation problem; it must never be assembled.
        const auto probe = [&](const FixedNumericalRequest& numerical, bool symbolic) {
            auto producer = NumericalProducerTestAccess::producer(solver);
            ARIADNE_TESTING_REQUIRE(producer != nullptr);
            const auto stage = [&](const char* message, auto operation) {
                try {
                    return operation();
                } catch (const std::bad_alloc&) {
                    throw std::runtime_error(message);
                }
            };
            const auto candidate = stage(symbolic
                ? "Allocation failure in symbolic native Generate"
                : "Allocation failure in ordinary native Generate",
                [&]() { return producer->generate(numerical, 0u, std::nullopt); });
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto domain = candidate->splitting_map().domain();
            const auto proof = stage(symbolic
                ? "Allocation failure in symbolic native Certify"
                : "Allocation failure in ordinary native Certify",
                [&]() { return producer->certify(*candidate, domain); });
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            // Symbolic composition occurs only at assembly. The certificate
            // must preserve the absence of an interval carried envelope.
            ARIADNE_TESTING_EXPECT_EQUAL(proof->carried_errors.has_value(), !symbolic);
            ARIADNE_TESTING_REQUIRE(native_parameter_proof_status(proof, producer->maximum_error(),
                producer->strict_maximum_error()) == NativeParameterProofStatus::Certified);
            const auto maps = stage(symbolic
                ? "Allocation failure in symbolic native Assemble"
                : "Allocation failure in ordinary native Assemble",
                [&]() { return producer->assemble(*candidate, NumericalCovering{{domain, *proof}}); });
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(static_cast<bool>(maps.symbolic), symbolic);
            const Vector<NativeParameterTestDPBounds> sample(2u, NativeParameterTestDPBounds(0u, dp));
            const auto value = maps.endpoint(sample);
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp), value[i]));
                if (symbolic) {
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) - NativeParameterTestDPBounds(radius), value[i]));
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) + NativeParameterTestDPBounds(radius), value[i]));
                }
            }
        };
        probe(FixedNumericalRequest(fixed), false);
        probe(prepared.fixed(fixed), true);
    }

    void test_prepared_symbolic_posterior_native_stages() {
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_symbolic_native_stages(posterior);
    }

    void test_prepared_symbolic_exponential_native_stages() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_symbolic_native_stages(exponential);
    }

    //! \brief The actual production posterior kernel supplies the native
    //! proposal and contraction proof, with the same common transaction.
    void test_native_posterior_kernel() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}}, native_initial{{0.0_x, 0.5_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const NativeParameterTestDPModel carried({p - sqr(p)});
        const ValidatedVectorMultivariateFunctionPatch mapping(carried);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const FloatDP limit(0.25_x, dp);
        struct KernelCandidate {
            PosteriorFlowEvidence native;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps composed;
            const StepSizeType& time_step() const { return native.duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        SizeType preparations = 0u;
        const auto prepare_on = [&](const ValidatedVectorMultivariateFunction& equation,
                                    const ExactBoxType& initial,
                                    const ValidatedVectorMultivariateFunctionPatch& carried_mapping,
                                    const StepSizeType& start, const StepSizeType& duration) {
            ++preparations;
            auto native = prepare_posterior_flow_evidence(equation, initial, duration,
                start, ExactBoxType(0u), false, limit, 1u, 1u);
            auto composed = prepare_native_additive_maps(
                {native_additive_branch(native.point, carried_mapping, ExactBoxType(0u), 1u,
                    ExactIntervalType(0u, duration))},
                native_additive_branch(partial_evaluate(native.point, 1u, duration),
                    carried_mapping, ExactBoxType(0u), std::nullopt, std::nullopt));
            return KernelCandidate{std::move(native), carried_mapping, std::move(composed)};
        };
        const auto prepare = [&](const StepSizeType& duration) {
            return prepare_on(field, native_initial, mapping, StepSizeType(0u), duration);
        };
        const auto prove = [&](const KernelCandidate& candidate, const ExactBoxType& leaf) -> std::optional<FloatDP> {
            const auto observation = carried_argument_observation(candidate.mapping, chart, leaf);
            const auto radius = posterior_flow_radius(candidate.native, observation);
            if (!radius) return std::nullopt;
            // Keep the independent endpoint evaluation and all already
            // incurred global composition arithmetic within the test budget.
            if (!native_additive_errors_fit(candidate.composed, NativeParameterErrorEnvelope{{{*radius}}, {*radius}}, limit))
                return std::nullopt;
            return radius;
        };
        const auto assemble = [&](const KernelCandidate& candidate, const auto& certificates) {
            const auto errors = covering_parameter_errors(certificates, [](const FloatDP& radius) {
                return NativeParameterErrorEnvelope{{{radius}}, {radius}};
            });
            return assemble_native_additive_maps(candidate.composed, errors,
                candidate.native.initial_time, 1u, false, ExactBoxType(0u), candidate.native.initial_time);
        };

        // For x'=x the actual order-one point is x0*(1+s).
        // With x0=p(1-p), the root Bernstein upper bound of x0 is
        // 1/2, but each half bounds it by 1/4. At h=1/2 the original
        // correction theorem has Q=1/2 and root B=1/8 versus leaf
        // B=1/16. Only the leaves pass the unchanged trial radius 3/16.
        const PosteriorTaylorIntegrator ordinary(StepMaximumError(0.25), SpacialOrder(1u), TemporalOrder(1u));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, ordinary.step(field, native_initial, requested));
        const auto native_small = ordinary.step(field, native_initial, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(native_small.time_step(), smaller);
        const auto root_only = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u}, prepare, prove, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 2u);
        preparations = 0u;
        const auto partitioned = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, false, 1u}, prepare, prove, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.temporal_retries, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.step.reach_parameter_domain(0u), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.step.evolve_model().domain(), chart);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample * (NativeParameterTestDPBounds(1u, dp) - sample);
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(smaller, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const NativeParameterTestDPBounds exact = initial * exp(elapsed);
                const auto actual = partitioned.step.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(exact, actual[0u]));
            }
            const NativeParameterTestDPBounds exact = initial * exp(NativeParameterTestDPBounds(requested, dp));
            const auto actual = partitioned.step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(exact, actual[0u]));
        }
        const auto recombined = certify_and_assemble_native_step(chart, partitioned.partition,
            NativeParameterStepTrial{smaller, floor_duration, false, 1u}, prepare, prove, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);

        // A genuine continuation consumes the accepted endpoint map (with
        // its inherited arithmetic/error) and clock, not the original
        // initial polynomial again. Only the common dispatch sees the tree.
        const auto prepare_from_request = [&](const ValidatedIntegrationRequest& fixed) {
            ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
            ARIADNE_TESTING_PROVE(!fixed.inherited_parameter_partition().has_value());
            // This analytic fixture is defined only on its original chart.
            // Any replacement chart must construct an appropriate new
            // numerical proof. The generic production dispatch does not
            // reject chart changes or inspect the fixture's proof method.
            if (!fixed.has_initial_mapping() ||
                !definitely(fixed.initial_mapping().domain() == chart)) {
                throw std::invalid_argument("Native proof fixture requires its analytic chart");
            }
            ARIADNE_TESTING_REQUIRE(fixed.field_as<ValidatedVectorMultivariateFunction>() != nullptr);
            const auto& map = fixed.initial_mapping();
            const auto initial = hull(cast_exact_box(UpperBoxType(map.range())),
                                      carried_argument_observation(map, chart, chart));
            return prepare_on(*fixed.field_as<ValidatedVectorMultivariateFunction>(), initial,
                map, fixed.initial_time(), fixed.time_step());
        };
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
        const auto run = [&](const ValidatedIntegrationRequest& input, SizeType depth, ParameterPartitionPolicy policy) {
            const NativeProofFixture producer(floor_duration, depth, policy, prepare_from_request, prove, assemble);
            return producer.step(input);
        };
        // Exercise the real PosteriorTaylorIntegrator, not only the fixture.
        // The internal qualification gate leaves the ordinary default intact.
        PosteriorTaylorIntegrator native_producer(StepMaximumError(0.25), SpacialOrder(1u),
            TemporalOrder(1u), MinimumStepSize(0.0625_x));
        NumericalProducerTestAccess::enable(native_producer, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto native_unsplit = native_producer.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(native_unsplit.time_step(), smaller);
        PosteriorTaylorIntegrator floor_producer(StepMaximumError(0.25), SpacialOrder(1u),
            TemporalOrder(1u), MinimumStepSize(0.5_x));
        NumericalProducerTestAccess::enable(floor_producer, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, floor_producer.step(request));
        NumericalProducerTestAccess::enable(native_producer, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto native_split = native_producer.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(native_split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(native_split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(native_split.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample * (NativeParameterTestDPBounds(1u, dp) - sample);
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(smaller, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const auto actual = native_split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(initial * exp(elapsed), actual[0u]));
            }
            const auto actual = native_split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(initial * exp(NativeParameterTestDPBounds(requested, dp)), actual[0u]));
        }
        const ValidatedIntegrationRequest native_next(field, native_split, suggest(floor_duration));
        const auto native_recombined = native_producer.step(native_next);
        ARIADNE_TESTING_REQUIRE(native_recombined.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(native_recombined.time_step(), floor_duration);
        ARIADNE_TESTING_EXPECT_EQUAL(native_recombined.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(native_recombined.initial_time(), native_split.final_time());

        const auto unsplit = run(request, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_EQUAL(unsplit.time_step(), smaller);
        const auto first = run(request, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
        const ValidatedIntegrationRequest next(field, first, suggest(floor_duration));
        ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.inherited_parameter_partition()->maximum_depth(), 1u);
        const auto second = run(next, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), floor_duration);
        ARIADNE_TESTING_REQUIRE(second.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), chart);
        const auto retained = run(next, 1u, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        ARIADNE_TESTING_REQUIRE(retained.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(retained.parameter_partition()->maximum_depth(), 1u);

        // A duration-only controller submits the same numerical program
        // at its proposed cap, not at the caller's larger maximum. The
        // ordinary numerical acceptance test still decides whether that
        // cap needs splitting or temporal reduction.
        const StepSizeType maximum(1u);
        const ValidatedIntegrationRequest capped_input(field, mapping, suggest(maximum));
        const auto make_producer = [&](SizeType depth,
                                       const StepSizeType& minimum = StepSizeType(0.0625_x)) {
            return NativeProofFixture(minimum, depth, DEFAULT_PARAMETER_PARTITION_POLICY,
                prepare_from_request, prove, assemble);
        };
        const CoordinatedAccuracyConfiguration settings{
            {}, 0u, false, CoordinatedDurationConfiguration{requested, 2u}};
        CoordinatedIntegrationController unsplit_controller(settings);
        const auto before_unsplit = preparations;
        const auto reduced = unsplit_controller.step(make_producer(0u), capped_input);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations - before_unsplit, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(unsplit_controller.propose_maximum_duration(maximum), smaller);
        const auto reduced_summary = unsplit_controller.last_attempt_summary();
        ARIADNE_TESTING_PROVE(reduced_summary.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced_summary.requested_duration.value(), maximum);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced_summary.dispatched_duration.value(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced_summary.local_duration.value(), smaller);

        CoordinatedIntegrationController split_controller(settings);
        const auto before_split = preparations;
        const auto controlled = split_controller.step(make_producer(1u), capped_input);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations - before_split, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(controlled.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split_controller.propose_maximum_duration(maximum), requested);
        const auto controlled_summary = split_controller.last_attempt_summary();
        ARIADNE_TESTING_PROVE(controlled_summary.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled_summary.dispatched_duration.value(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled_summary.local_duration.value(), requested);
        ARIADNE_TESTING_PROVE(controlled_summary.reaches.empty());
        ARIADNE_TESTING_PROVE(!controlled_summary.endpoint.has_value());

        // The unchanged chart can use the existing program even through
        // the reconditioning API. A shorter accepted continuation updates
        // the controller only after publishing the recombined partition.
        const AdaptiveReconditioningPolicy disabled({FloatDP(0.001953125_x, dp), std::nullopt, false});
        const ValidatedIntegrationRequest controlled_next(field, controlled, suggest(floor_duration));
        const auto continued = split_controller.step_reconditioned(
            make_producer(1u), controlled_next, disabled);
        ARIADNE_TESTING_EXPECT_EQUAL(continued.decision.status, ReconditioningDecisionStatus::Disabled);
        ARIADNE_TESTING_REQUIRE(continued.step.has_value());
        ARIADNE_TESTING_REQUIRE(continued.step->parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(continued.step->parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(continued.step->initial_time(), controlled.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(continued.step->time_step(), floor_duration);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.parameter_partition()->maximum_depth(), 1u);
        const auto history_before_failure = split_controller.propose_maximum_duration(maximum);

        // Fail a real native proof with no admissible shorter duration.
        // Neither the controller nor any previously returned geometry is
        // mutated; the latest attempt is independently marked rejected.
        CoordinatedIntegrationController failed_controller(settings);
        const auto failing = make_producer(0u, requested);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            failed_controller.step(failing, capped_input));
        ARIADNE_TESTING_PROVE(!failed_controller.last_attempt_summary().accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(failed_controller.propose_maximum_duration(maximum), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.parameter_partition()->maximum_depth(), 1u);

        // A true chart replacement cannot reuse the analytic fixture's
        // original chart. A blocked decision starts no numerical proof;
        // otherwise the ordinary numerical producer sees the new chart and
        // rejects it at its own precondition, not in common dispatch.
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        const AdaptiveReconditioningPolicy blocked({FloatDP(0.001953125_x, dp), 1u});
        const auto before_blocked = preparations;
        const auto blocked_result = split_controller.step_reconditioned(
            make_producer(1u), controlled_next, blocked, {true});
        ARIADNE_TESTING_EXPECT_EQUAL(blocked_result.decision.status, ReconditioningDecisionStatus::ParameterLimitBlocked);
        ARIADNE_TESTING_PROVE(!blocked_result.step.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, before_blocked);
        ARIADNE_TESTING_EXPECT_EQUAL(split_controller.propose_maximum_duration(maximum), history_before_failure);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            split_controller.step_reconditioned(make_producer(1u), controlled_next, enabled));
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, before_blocked);
        ARIADNE_TESTING_EXPECT_EQUAL(split_controller.propose_maximum_duration(maximum), history_before_failure);

        // Additional accuracy targets must enter the ordinary local-proof
        // path, not silently turn into duration proposals. That path asks
        // the producer for a local numerical chart; this analytic fixture
        // rejects that different chart at its own precondition.
        auto target_settings = settings;
        target_settings.targets.endpoint = std::vector<FloatDP>{limit};
        CoordinatedIntegrationController target_controller(target_settings);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            target_controller.step(make_producer(1u), capped_input));
        ARIADNE_TESTING_PROVE(!target_controller.last_attempt_summary().accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, before_blocked);

        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample * (NativeParameterTestDPBounds(1u, dp) - sample);
            const NativeParameterTestDPBounds exact = initial * exp(NativeParameterTestDPBounds(second.final_time(), dp));
            ARIADNE_TESTING_PROVE(refines(exact, second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }

        // An independent endpoint suffix extends geometry, not certificates.
        // Here the additional coordinate is redundant for this equation,
        // so the original numerical proof covers its entire interval.
        const ExactBoxType suffix{{-1.0_x, 1.0_x}};
        const auto with_suffix = [&](const KernelCandidate& candidate, const auto& certificates) {
            auto maps = assemble(candidate, certificates);
            maps.endpoint = embed(maps.endpoint, suffix);
            return maps;
        };
        const NativeProofFixture suffix_producer(floor_duration, 1u,
            DEFAULT_PARAMETER_PARTITION_POLICY, prepare_from_request, prove, with_suffix);
        const auto extended = suffix_producer.step(request);
        ARIADNE_TESTING_REQUIRE(extended.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(extended.parameter_partition()->domain(), product(chart, suffix));
        ARIADNE_TESTING_EXPECT_EQUAL(extended.parameter_partition()->maximum_depth(), 1u);
        const auto leaves = first.parameter_partition()->subdomains();
        const auto lifted = extended.parameter_partition()->subdomains();
        ARIADNE_TESTING_REQUIRE(lifted.size() == leaves.size());
        for (SizeType i = 0u; i != leaves.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(lifted[i], product(leaves[i], suffix));
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->domain(), chart);
        const ValidatedIntegrationRequest extended_next(field, extended, suggest(floor_duration));
        ARIADNE_TESTING_REQUIRE(extended_next.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(extended_next.inherited_parameter_partition()->domain(), product(chart, suffix));
        // A lifted accepted tree remains frozen under STATIC. The first
        // failed proof must not refine even with spare depth; use a
        // deliberately failing predicate to test geometry alone.
        SizeType static_proofs = 0u;
        const auto frozen_failure = extended.parameter_partition()->certify(
            extended.evolve_model(), 2u, [&](const ExactBoxType&) {
                ++static_proofs;
                return false;
            }, ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_PROVE(!frozen_failure.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(static_proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(extended.parameter_partition()->maximum_depth(), 1u);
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



















    //! \brief Exercise the common affine transaction through public MP dispatch.
    //! \brief Public native affine symbolic dispatch, both endpoint policies.
    //! \brief Prescribed native symbolic tubes remain hard constraints after composition.
    void check_mp_public_symbolic_prescribed_tube(const IntegratorBase& prototype) {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const State initial(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            const auto request = ValidatedIntegrationRequest(field, initial, suggest(h), start);
            const Vector<B> wide{B(-1, 1, precision), B(-1, 1, precision)};
            const auto bounded = request.with_native_mp_bounding_box(wide);
            ARIADNE_TESTING_PROVE(!bounded.step_size_is_maximum());
            ARIADNE_TESTING_PROVE(bounded.has_state_bound_constraint());
            ARIADNE_TESTING_REQUIRE(bounded.native_symbolic_initial_mapping<FloatMP>() != nullptr);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, request.with_native_mp_bounding_box(
                Vector<B>{B(-1, 1, other), B(-1, 1, other)}));
            const Vector<B> excludes_initial{B(zero), B(-1, 1, precision)};
            // The first row admits all initial values but cannot contain
            // the exact endpoint of the positive constant derivative.
            const Vector<B> excludes_future{B(-0.15625_x, 0.15625_x, precision),
                                            B(-1, 1, precision)};
            const FloatMP limit(0.0009765625_x, precision);
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            solver->set_remainder_policy(policy);
            for (const bool affine : {false, true}) {
                if (affine)
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.0009765625));
                else
                    solver->clear_affine_preconditioning();
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(bounded));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(request.with_native_mp_bounding_box(excludes_initial), limit));
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver->step_native(request.with_native_mp_bounding_box(excludes_future), limit));
                const auto first = solver->step_native(bounded, limit);
                const auto continuation = ValidatedIntegrationRequest(field, first, suggest(h));
                // The exact maximum at the second endpoint is 7/32.
                // This hard physical bound contains the entire first endpoint,
                // but excludes that future value by a native dyadic increment.
                const Dyadic delta(FloatMP(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision));
                const Vector<B> excludes_second{B(Dyadic(-1), Dyadic(0.21875_x)-delta, precision),
                                                B(-1, 1, precision)};
                const auto* original = first.evolve_model().raw_pointer();
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver->step_native(continuation.with_native_mp_bounding_box(excludes_second), limit));
                ARIADNE_TESTING_PROVE(first.evolve_model().raw_pointer() == original);
                const auto second = solver->step_native(continuation.with_native_mp_bounding_box(wide), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                for (const auto* result : {&first, &second}) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                    const auto* flow = result->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->evolve_model().domain(), chart);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(refines(cast_singleton(result->native_reach<FloatMP>()[i]), wide[i]));
                        ARIADNE_TESTING_PROVE(refines(cast_singleton(result->native_evolve<FloatMP>()[i]), wide[i]));
                    }
                    const B elapsed(result->final_time()-start, precision);
                    for (const B& sample : {B(-0.125_x, precision), B(0.125_x, precision)}) {
                        const auto value = result->evolve_model()(Vector<B>{sample, sample});
                        for (const B& sign : {B(-1, precision), B(1u, precision)}) {
                            const B physical = sample + sign * B(radius);
                            ARIADNE_TESTING_PROVE(refines(physical + elapsed, value[0u]));
                            ARIADNE_TESTING_PROVE(refines(physical, value[1u]));
                        }
                    }
                }
            }
        }
    }

    //! \brief Check caller-imposed symbolic state tubes across all seven equation methods.
    void test_mp_public_symbolic_prescribed_tube() {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_public_symbolic_prescribed_tube(ordinary);
        check_mp_public_symbolic_prescribed_tube(graded);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_public_symbolic_prescribed_tube(prototype);
        });
    }














    //! \brief Run both actual Picard methods through the shared native producer.
    //! \brief Run both actual Picard producers on a prepared native symbolic chart.
    //! \brief Actual MP producers receive a retuned factory and native limit.
    void test_mp_picard_native_producer_retuning() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using Proposal = TypedNativeLocalAccuracyProposal<FloatMP>;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision), initial_sweep(0x1p-12_x, precision);
            const FloatMP limit(0x1p-10_x, precision), tighter(0x1p-11_x, precision);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            for (bool threshold : {false, true}) {
                const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(precision, 4u,
                    threshold ? GradedSweepMode::Threshold : GradedSweepMode::ErrorBudget, initial_sweep);
                const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
                const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
                const ValidatedVectorMultivariateFunctionPatch mapping(M::identity(chart, exact));
                const auto fixed = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, mapping, suggest(duration)));
                const PreparedNumericalStep prepared(fixed);
                TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                    DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
                GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
                graded.set_maximum_error_refinement_iterations(2u);
                for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                               static_cast<IntegratorBase*>(&graded)}) {
                    solver->set_function_factory(factory);
                    const auto baseline = native_mp_local_accuracy_baseline(*solver, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*baseline.step_maximum_error, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*(threshold ? baseline.absolute_sweep_threshold
                        : baseline.ordinary_sweep_budget), initial_sweep);
                    const Proposal proposal{tighter, threshold ? std::optional<FloatMP>(tiny) : std::nullopt,
                        threshold ? std::nullopt : std::optional<FloatMP>(tiny)};
                    const auto trial = retune_native_mp_producer(*solver, limit, proposal);
                    ARIADNE_TESTING_REQUIRE(trial.solver != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(trial.limit, tighter);
                    const auto retuned = native_mp_local_accuracy_baseline(*trial.solver, trial.limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*(threshold ? retuned.absolute_sweep_threshold
                        : retuned.ordinary_sweep_budget), tiny);
                    const Proposal tolerance_only{tiny, std::nullopt, std::nullopt};
                    const auto tolerance_trial = retune_native_mp_producer(*solver, limit, tolerance_only);
                    ARIADNE_TESTING_PROVE(!tolerance_trial.solver);
                    ARIADNE_TESTING_EXPECT_EQUAL(tolerance_trial.limit, tiny);
                    const Proposal wrong{FloatMP(1u, other), std::nullopt, std::nullopt};
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        retune_native_mp_producer(*solver, limit, wrong));
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        native_mp_local_accuracy_baseline(*solver, FloatMP(1u, other)));
                    SizeType completions = 0u;
                    const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                        [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>& fresh) {
                            ++completions;
                            const auto properties = fresh.points->endpoint.properties();
                            ARIADNE_TESTING_EXPECT_EQUAL(properties.precision(), precision);
                            const auto parameter = threshold ? properties.absolute_sweep_threshold()
                                : properties.ordinary_sweep_budget();
                            ARIADNE_TESTING_REQUIRE(parameter.has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(*parameter, tiny);
                            return true;
                        }, &proposal);
                    ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                    const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                    const B sample(0.125_x, precision);
                    ARIADNE_TESTING_PROVE(refines(sample + B(duration, precision),
                        (*endpoint)(Vector<B>{sample})[0u]));
                    const auto unchanged = native_mp_local_accuracy_baseline(*solver, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*(threshold ? unchanged.absolute_sweep_threshold
                        : unchanged.ordinary_sweep_budget), initial_sweep);
                    ARIADNE_TESTING_EXPECT_EQUAL(*unchanged.step_maximum_error, limit);
                }
            }
        }
    }

    //! \brief Actual MP producers retry at the certified completion boundary.
    //! \details The callback supplies a deliberate typed rejection to exercise
    //! replacement; it does not pretend to be a physical Horner certificate.
    void test_mp_picard_coordinated_prepared_retry() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.1875_x}};
        const StepSizeType duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.125_x, precision), tight(0.0625_x, precision), zero(0u, precision);
            const FloatMP sweep(0x1p-12_x, precision), tight_sweep(0x1p-13_x, precision);
            const Sweeper<FloatMP> sweeper = GradedThresholdSweeper<FloatMP>(precision, 6u, sweep);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(M::identity(chart, exact));
            const auto fixed = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, mapping, suggest(duration)));
            const PreparedNumericalStep prepared(fixed);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
            graded.set_maximum_error_refinement_iterations(2u);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                           static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                    {}, 2u, false, std::nullopt,
                    TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 1u, true, std::nullopt}};
                const TypedCoordinatedAccuracyHistory<FloatMP> history;
                TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                SizeType completions = 0u;
                const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>&) {
                        ++completions;
                        ARIADNE_TESTING_EXPECT_EQUAL(tentative.time_step(), duration);
                        ARIADNE_TESTING_REQUIRE(report.local.has_value());
                        ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 1u);
                        ARIADNE_TESTING_PROVE(report.local->endpoint[0u] > zero);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u].precision(), precision);
                        if (completions == 1u) {
                            ARIADNE_TESTING_EXPECT_EQUAL(*report.local->proposal.step_maximum_error, limit);
                            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, 0u);
                        }
                        ARIADNE_TESTING_EXPECT_EQUAL(*report.local->proposal.step_maximum_error, tight);
                        ARIADNE_TESTING_EXPECT_EQUAL(*report.local->proposal.absolute_sweep_threshold, tight_sweep);
                        return true;
                    }, nullptr, &candidate);
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
                const auto& rejected = report.rejected_steps.front();
                ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::LocalRetuning);
                ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, duration);
                ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, duration);
                ARIADNE_TESTING_REQUIRE(rejected.local.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(*rejected.local->proposal.step_maximum_error, limit);
                ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                const B sample(0.125_x, precision);
                ARIADNE_TESTING_PROVE(refines(sample * exp(B(duration, precision)),
                    (*endpoint)(Vector<B>{sample})[0u]));
                ARIADNE_TESTING_EXPECT_EQUAL(*native_mp_local_accuracy_baseline(*solver, limit).absolute_sweep_threshold, sweep);

                // A fixed request cannot use its configured temporal retry
                // allowance after exhausting its one permitted local retry.
                report = TypedCoordinatedAccuracyAttemptReport<FloatMP>{};
                completions = 0u;
                ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                    NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                        [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>&) -> bool {
                            ++completions;
                            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, 0u);
                        }, nullptr, &candidate));
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
                ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
                ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                // A composition target needs actual retained carried operands.
                const auto unmapped = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, chart, suggest(duration)));
                const PreparedNumericalStep unprepared(unmapped);
                auto unsupported = configuration;
                unsupported.targets.endpoint = std::vector<FloatMP>{limit};
                TypedNativeCoordinatedAccuracyCandidate<FloatMP> targeted{unsupported, history, report};
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    NumericalProducerTestAccess::accept_mp_prepared(*solver, unprepared, limit, {}, nullptr, &targeted));
            }
        }
    }


    void test_mp_picard_prepared_symbolic_producer() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u]-x[0u]+1, x[1u]-x[1u]+1});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(16u));
            const ValidatedVectorMultivariateFunctionPatch observation(initial.materialize());
            const auto domain = native_symbolic_flow_domain(initial);
            const auto fixed = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, domain, suggest(duration), start));
            const PreparedNumericalStep prepared(fixed, chart, std::nullopt, observation,
                nullptr, nullptr, &initial);
            ARIADNE_TESTING_REQUIRE(prepared.native_symbolic_state<FloatMP>() != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.native_symbolic_state<FloatMP>()->precision(), precision);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, prepared.symbolic_state());
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0x1p-10_x, precision);
            for (const IntegratorBase* solver : {static_cast<const IntegratorBase*>(&ordinary),
                                                static_cast<const IntegratorBase*>(&graded)}) {
                SizeType completions = 0u;
                const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>& evidence) {
                        ++completions;
                        ARIADNE_TESTING_PROVE(tentative.has_symbolic_continuation());
                        ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.precision(), precision);
                        ARIADNE_TESTING_PROVE(evidence.symbolic_native_time_index.has_value());
                        ARIADNE_TESTING_PROVE(!evidence.interval_composition);
                        return true;
                    });
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                const auto* flow = result.native_symbolic_continuation<FloatMP>();
                ARIADNE_TESTING_REQUIRE(flow != nullptr);
                const auto check = [&](const State& branch, const StepSizeType& elapsed) {
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                    const Vector<B> sample(2u, B(zero));
                    const B exact(elapsed, precision);
                    const auto value = branch(sample);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(refines(exact - B(radius), value[i]));
                        ARIADNE_TESTING_PROVE(refines(exact + B(radius), value[i]));
                    }
                    const Vector<FloatMP> difference{one, -one};
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < radius);
                };
                check(flow->reach_section(start + hlf(duration)), hlf(duration));
                check(flow->evolve_model(), duration);
            }
        }
    }

    //! \brief Exercise the ordinary native Picard producer transaction.
    //! \brief Public native symbolic dispatch shares the qualified producer transaction.
    void test_mp_public_symbolic_picard() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]+1});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0x1p-10_x, precision);
            const ValidatedIntegrationRequest request(field, initial, suggest(duration), start);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                          static_cast<IntegratorBase*>(&graded)}) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_remainder_policy(policy);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(request));
                const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(request, FloatMP(0x1p-10_x, other)));
                const auto first = solver->step_native(request, limit);
                const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(duration)), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                for (const auto* step : {&first, &second}) {
                    ARIADNE_TESTING_PROVE(step->time_step() > StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(step->time_step() <= duration);
                    ARIADNE_TESTING_REQUIRE(step->parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(step->parameter_partition()->domain(), chart);
                    const auto* flow = step->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    const auto check = [&](const State& branch, const StepSizeType& instant) {
                        ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                        const B elapsed(instant - start, precision);
                        const auto value = branch(Vector<B>(2u, B(zero)));
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(refines(elapsed - B(radius), value[i]));
                            ARIADNE_TESTING_PROVE(refines(elapsed + B(radius), value[i]));
                        }
                        ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one, -one}).raw() < radius);
                    };
                    const auto midpoint = step->initial_time() + hlf(step->time_step());
                    check(flow->reach_section(midpoint), midpoint);
                    check(flow->evolve_model(), step->final_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(step->native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                }
                const auto fresh = solver->step_native(ValidatedIntegrationRequest(field, chart,
                    suggest(duration), start), limit);
                ARIADNE_TESTING_REQUIRE(fresh.native_symbolic_continuation<FloatMP>() != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh.evolve_model().domain(), chart);
            }
        }
    }

    //! \brief Exercise the ordinary native Picard producer transaction.
    //! \brief Classical SERIES uses native jets and one retained reference through public continuation.
    //! \brief Retain native original physical Procedure provenance through affine continuation.
    //! \brief Native Gronwall evidence, materialized proposals and ordered fallback.
    //! \brief Native exponential proposal order and independent multi-slab continuation.
    //! \brief The absolute equation clock is not a DP function-domain coordinate.
    //! \details The elapsed-last posterior and exponential polynomial domains
    //! represent [0,h], while t0 is a non-binary64-representable exact dyadic.
    void test_mp_elapsed_last_exact_clock() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}};
        const StepSizeType start = StepSizeType(1u) + StepSizeType(0x1p-70_x);
        const StepSizeType h(0.0625_x);
        ARIADNE_TESTING_PROVE(Dyadic(FloatDP(start, down, dp)) != start);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(2u,1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time});
        for (const auto& precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const FloatMP limit(0x1p-85_x, precision);
            PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
            ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(2u),
                TemporalOrder(4u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
                ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, initial, start, suggest(h), ExactBoxType(0u)));
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&posterior),
                                          static_cast<IntegratorBase*>(&exponential)}) {
                solver->set_function_factory(factory);
                const auto first = solver->step_native(request, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_offset(), start);
                const B x0(0.15625_x, precision);
                const auto verify = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& elapsed) {
                    const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(native != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), initial);
                    const B t(elapsed, precision);
                    const B exact = x0 + t*B(start,precision) + hlf(t*t);
                    const B narrowed = x0 + t + hlf(t*t);
                    const auto value = (*native)(Vector<B>{x0})[0u];
                    ARIADNE_TESTING_PROVE(refines(exact,value));
                    ARIADNE_TESTING_PROVE(narrowed.upper_raw() < value.lower_raw() ||
                                          value.upper_raw() < narrowed.lower_raw());
                    ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
                };
                verify(first.evolve_model(),h);
                const auto sections = first.reach_sections(start+hlf(h));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections) verify(section,hlf(h));
            }
        }
    }

    void test_mp_exponential_series_native() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}}, parameters{{0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.0625_x);
        const auto args = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{args[1u]+args[2u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const FloatMP limit(0x1p-15_x, precision);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(timed, initial, start, suggest(h), parameters));
            const Vector<B> wide{B(Dyadic(-1), Dyadic(2), precision)};
            const auto fixed = request.with_native_mp_bounding_box(wide);
            // Constant forcing omits the time slope: it cannot meet the
            // prescribed tolerance at this duration, although the exact
            // linear-in-time forcing can.
            ExponentialSeriesIntegrator baseline(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(4u));
            baseline.set_function_factory(factory);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, baseline.step_native(fixed, limit));

            for (auto construction : {ExponentialResidualConstruction::INTERPOLATION, ExponentialResidualConstruction::GRADED}) {
                for (auto policy : {ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY}) {
                    if (construction == ExponentialResidualConstruction::INTERPOLATION &&
                        policy == ExponentialGradedCandidatePolicy::GRADED_ONLY) continue;
                    ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(4u),
                        4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u, construction, policy, 0u, true);
                    solver.set_function_factory(factory);
                    const auto first = solver.step_native(fixed, limit);
                    const auto next = solver.step_native(NumericalProducerTestAccess::fixed_request(
                        ValidatedIntegrationRequest(timed, first, suggest(h))), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
                    const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& time) {
                        const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), product(initial, parameters));
                        const B elapsed(time-start, precision), x0(0.15625_x, precision), p(0.625_x, precision);
                        const B exact = x0+elapsed*(B(start, precision)+p)+hlf(elapsed*elapsed);
                        ARIADNE_TESTING_PROVE(refines(exact, (*native)(Vector<B>{x0,p})[0u]));
                    };
                    for (const auto* result : {&first, &next}) {
                        check(result->evolve_model(), result->final_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain(), parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                        const auto middle = result->initial_time()+hlf(h);
                        const auto sections = result->reach_sections(middle);
                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                        for (const auto& section : sections) check(section, middle);
                    }
                    const Vector<B> tight{B(Dyadic(0.125_x), Dyadic(0.1875_x), precision)};
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(request.with_native_mp_bounding_box(tight), limit));
                    const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(fixed, FloatMP(0x1p-15_x, other)));
                }
            }

            // Force temporal subdivision with a low-degree representation
            // of a genuinely non-polynomial reference. The endpoint must
            // be independent of the last slab and preserve native bounds.
            const auto x = EffectiveScalarMultivariateFunction::coordinate(1u,0u);
            const ValidatedVectorMultivariateFunction decay(EffectiveVectorMultivariateFunction{-x});
            const ExactBoxType positive{{1.0_x,1.125_x}};
            const StepSizeType duration(0.25_x);
            ExponentialSeriesIntegrator multislab(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
            multislab.set_function_factory(factory);
            const auto result = multislab.step_native(NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(decay, positive, suggest(duration))), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
            ARIADNE_TESTING_REQUIRE(result.reach_models().size()>1u);
            StepSizeType left(0u);
            for (const auto& patch : result.reach_models()) {
                const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(StepSizeType(native->domain()[1u].lower_bound()), left);
                left = StepSizeType(native->domain()[1u].upper_bound());
                ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(left, duration);
            const auto endpoint = result.evolve_model();
            const auto* native = dynamic_cast<const M*>(endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
            const B sample(1.0625_x, precision);
            const B analytic = sample*exp(-B(duration,precision));
            const B evaluated = (*native)(Vector<B>{sample})[0u];
            ARIADNE_TESTING_PROVE(analytic.lower_raw() <= evaluated.upper_raw() &&
                                  evaluated.lower_raw() <= analytic.upper_raw());
            ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
        }
    }

    void test_mp_posterior_taylor_native() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}}, parameters{{0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto args = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{args[1u]+args[2u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            PosteriorTaylorIntegrator solver(StepMaximumError(1e-6), SpacialOrder(2u), TemporalOrder(2u));
            solver.set_function_factory(ValidatedFunctionPatchFactory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
            const FloatMP limit(0x1p-10_x, precision);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, initial, start, suggest(h), parameters));
            const Vector<B> wide{B(Dyadic(-1), Dyadic(2), precision)};
            const auto first = solver.step_native(request.with_native_mp_bounding_box(wide), limit);
            const auto next = solver.step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
            for (const auto* result : {&first, &next}) {
                const auto endpoint = result->evolve_model();
                const auto* native = dynamic_cast<const M*>(endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), product(initial, parameters));
                const B elapsed(result->final_time()-start, precision);
                const B x(0.15625_x, precision), p(0.625_x, precision);
                ARIADNE_TESTING_PROVE(refines(x+elapsed*(B(start, precision)+p)+hlf(elapsed*elapsed), (*native)(Vector<B>{x,p})[0u]));
            }
            const auto evidence = prepare_posterior_flow_evidence(field, initial, h, start, parameters, true, limit, 2u, 2u);
            const auto radius = posterior_flow_radius(evidence, product(initial, parameters));
            ARIADNE_TESTING_REQUIRE(radius.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(radius->precision(), precision);
            const Vector<B> tight{B(Dyadic(0.125_x), Dyadic(0.1875_x), precision)};
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(request.with_native_mp_bounding_box(tight), limit));
            const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
            const ValidatedVectorMultivariateFunction stiff(EffectiveVectorMultivariateFunction{64*x});
            const auto fixed = NumericalProducerTestAccess::fixed_request(ValidatedIntegrationRequest(stiff, initial, suggest(h)));
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(request, FloatMP(0x1p-10_x, other)));
            const TypedPosteriorCorrectionBounds<FloatMP> bad{FloatMP(0u, other), FloatMP(0u, precision)};
            ARIADNE_TESTING_PROVE(!certify_contractive_correction<FloatMP>({{bad,bad}}, limit).has_value());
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



    //! \brief Replay compressed interval operands without projecting an MP range to DP.
    //! \brief Replay compressed symbolic operands using the original correlated state.
    void test_mp_compressed_symbolic_maps() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const ExactBoxType local{{-1, 1}, {-1, 1}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u]-x[0u], x[1u]-x[1u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP zero(0u, precision), one(1u, precision), inherited(0.0625_x, precision);
            const FloatMP small(0.0078125_x, precision), threshold(0.015625_x, precision);
            const FloatMP limit(0.03125_x, precision);
            const State previous(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, inherited),
                    Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(16u));
            const auto coordinates = M::identity(local, exact);
            const M point({coordinates[0u] + sqr(coordinates[0u]) * B(small), coordinates[1u]});
            const TypedNativeParameterAdditiveMaps<M> points{{embed(point, slab)}, point};
            // For a stationary ODE the small quadratic perturbation is
            // bounded by small everywhere on the reference rectangle.
            const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{small, zero}}, {small, zero}};
            auto maps = PreparedSymbolicComposition::assemble_native<FloatMP>(points, correction,
                previous, nullptr, start, h, 2u, false, ExactBoxType(0u), start,
                TypedNativeParameterOutputCompression<FloatMP>{threshold, limit});
            const auto fresh = maps.fresh;
            const auto original = materialize_native_step_maps(h, maps);
            const ValidatedIntegrationRequest numerical(field, native_symbolic_flow_domain(previous),
                suggest(h), start);
            auto compressed = compressed_native_output_maps(original, *fresh, numerical, &previous, nullptr);
            ARIADNE_TESTING_REQUIRE(compressed.has_value());
            ARIADNE_TESTING_REQUIRE(compressed->symbolic != nullptr && compressed->fresh != nullptr);
            ARIADNE_TESTING_PROVE(!compressed->fresh->interval_composition);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->correction.endpoint[0u], small);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->points->endpoint.model(0u).number_of_terms(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh->points->endpoint.model(0u).number_of_terms(), 2u);
            const auto result = materialize_native_step_maps(h, *compressed);
            const auto* flow = result.native_symbolic_continuation<FloatMP>();
            ARIADNE_TESTING_REQUIRE(flow != nullptr);
            const Vector<FloatMP> direction{one, -one};
            const auto check = [&](const State& branch) {
                ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                const auto value = branch(Vector<B>(2u, B(zero)));
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_PROVE(refines(B(-inherited), value[i]));
                    ARIADNE_TESTING_PROVE(refines(B(inherited), value[i]));
                }
                ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(direction).raw() < inherited);
            };
            check(flow->reach_section(start + hlf(h)));
            check(flow->evolve_model());
            auto tentative = original;
            SizeType trials = 0u, fallbacks = 0u, completions = 0u;
            const auto accepted = complete_with_optional_native_compression<FloatMP>(
                tentative, fresh.get(), fresh.get(), numerical, false,
                [&](const auto& step, const auto& evidence) {
                    return compressed_native_output_maps(step, evidence, numerical, &previous, nullptr);
                },
                [&](auto&, const auto& evidence) {
                    ++trials;
                    ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.model(0u).number_of_terms(), 1u);
                },
                [&](bool attempted) {
                    ARIADNE_TESTING_PROVE(attempted);
                    ++fallbacks;
                },
                [&](auto&, const auto* evidence) {
                    ++completions;
                    return evidence == fresh.get();
                });
            ARIADNE_TESTING_PROVE(accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(trials, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fallbacks, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
            ARIADNE_TESTING_PROVE(tentative.native_symbolic_continuation<FloatMP>() ==
                original.native_symbolic_continuation<FloatMP>());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.native_evolve<FloatMP>()[0u].upper_bound().raw(),
                original.native_evolve<FloatMP>()[0u].upper_bound().raw());
        }
    }

    //! \brief Replay compressed interval operands without projecting an MP range to DP.
    void test_mp_compressed_interval_maps() {
        using namespace IntegrationDetail;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const auto coordinates = Model::identity(chart, exact);
        const FloatMP small(0.0078125_x, precision), radius(0.015625_x, precision);
        const FloatMP zero(0u, precision), threshold(0.015625_x, precision);
        const FloatMP limit(0.03125_x, precision);
        const Model point({coordinates[0u] + sqr(coordinates[0u]) * B(small)});
        const auto reach = embed(point, slab);
        const Model inner({coordinates[0u] * B(0.5_x, precision)});
        const ValidatedVectorMultivariateFunctionPatch mapping(inner);
        const TypedNativeParameterAdditiveMaps<Model> points{{reach}, point};
        const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{radius}}, {radius}};
        using Composition = TypedNativeParameterAdditiveComposition<Model>;
        auto operands = std::make_shared<const Composition>(Composition{
            {native_additive_branch(reach, mapping, ExactBoxType(0u), 1u, slab)},
            native_additive_branch(point, mapping, ExactBoxType(0u), std::nullopt, std::nullopt)});
        auto maps = assemble_typed_native_additive_maps(prepare_native_additive_maps(*operands), correction,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        maps = retain_native_fresh_evidence(std::move(maps), points, correction, std::nullopt,
            operands, TypedNativeParameterOutputCompression<FloatMP>{threshold, limit});
        const auto fresh = maps.fresh;
        const auto original = materialize_native_step_maps(h, maps);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const ValidatedIntegrationRequest numerical(field, chart, suggest(h));
        auto compressed = compressed_native_output_maps(original, *fresh, numerical, nullptr, nullptr);
        ARIADNE_TESTING_REQUIRE(compressed.has_value());
        ARIADNE_TESTING_REQUIRE(compressed->fresh != nullptr);
        ARIADNE_TESTING_REQUIRE(compressed->fresh->interval_composition != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->points->endpoint.model(0u).number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fresh->points->endpoint.model(0u).number_of_terms(), 2u);
        const auto result = materialize_native_step_maps(h, *compressed);
        // Reject the actual compressed operands at downstream completion.
        // Retry the untouched original representation, not a new covering.
        auto tentative = original;
        SizeType builds = 0u, trials = 0u, fallbacks = 0u, completions = 0u;
        const auto accepted = complete_with_optional_native_compression<FloatMP>(
            tentative, fresh.get(), fresh.get(), numerical, false,
            [&](const auto& step, const auto& evidence) {
                ++builds;
                return compressed_native_output_maps(step, evidence, numerical, nullptr, nullptr);
            },
            [&](auto&, const auto& evidence) {
                ++trials;
                ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.model(0u).number_of_terms(), 1u);
            },
            [&](bool attempted) {
                ARIADNE_TESTING_PROVE(attempted);
                ++fallbacks;
            },
            [&](auto&, const auto* evidence) {
                ++completions;
                return evidence == fresh.get();
            });
        ARIADNE_TESTING_PROVE(accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(builds, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fallbacks, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(tentative.native_evolve<FloatMP>()[0u].upper_bound().raw(),
            original.native_evolve<FloatMP>()[0u].upper_bound().raw());
        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
        for (const auto& sample : {B(-1, precision), B(0u, precision), B(1u, precision)}) {
            const auto arg = sample * B(0.5_x, precision);
            const auto actual = arg + sqr(arg) * B(small);
            const auto value = result.evolve_model()(Vector<B>{sample})[0u];
            ARIADNE_TESTING_PROVE(refines(actual - B(radius), value));
            ARIADNE_TESTING_PROVE(refines(actual + B(radius), value));
        }
        // A tight supplied MP tube can refuse the optional representation.
        const auto tight = numerical.with_native_mp_bounding_box(Vector<B>{B(-1, 1, precision)});
        ARIADNE_TESTING_PROVE(!compressed_native_output_maps(original, *fresh, tight, nullptr, nullptr).has_value());
        // Direct bound check distinguishes a native endpoint just beyond
        // the constraint even when both share the same outward DP view.
        const FloatMP tiny(0x1p-80_x, precision);
        const FloatMP one(1u, precision);
        const auto shifted = add(up, one, tiny);
        const FloatMPUpperBox box(1u, [&](SizeType) {
            return make_interval(B(zero, shifted));
        });
        const auto wider = numerical.with_native_mp_bounding_box(Vector<B>{B(zero, shifted)});
        const auto narrower = numerical.with_native_mp_bounding_box(Vector<B>{B(zero, one)});
        ARIADNE_TESTING_PROVE(native_compression_box_fits<FloatMP>(box, precision, wider));
        ARIADNE_TESTING_PROVE(!native_compression_box_fits<FloatMP>(box, precision, narrower));
    }

    //! \brief Exercise an opt-in MP producer through the real public transaction.
    //! \details For x'=0 the point x+small*x^2 differs from the exact
    //! stationary flow by at most small on the entire chart. The separate
    //! correction therefore certifies both reach and endpoint, independent
    //! of whether the optional sweep is accepted.
    void test_mp_optional_compression_transaction() {
        using namespace IntegrationDetail;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using Points = TypedNativeParameterAdditiveMaps<Model>;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        struct Fixture final : IntegratorBase {
            struct Candidate {
                StepSizeType duration;
                ValidatedVectorMultivariateFunctionPatch mapping;
                Points points;
                FloatMP radius;
                const StepSizeType& time_step() const { return duration; }
                const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
            };
            mutable SizeType generations = 0u, proofs = 0u, assemblies = 0u;
            Fixture* clone() const override { return new Fixture(*this); }
            OutputStream& _write(OutputStream& os) const override { return os << "MPCompressionFixture"; }
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
                throw std::logic_error("Expected native MP dispatch");
            }
            std::unique_ptr<NumericalProducerInterface<FloatMP>> _mp_numerical_producer(const FloatMP& limit) const override {
                const auto precision = limit.precision();
                const auto generate = [this, precision](const FixedNumericalRequest& request) {
                    ++generations;
                    const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
                    const auto identity = Model::identity(request.initial(), exact);
                    const FloatMP small(0.0078125_x, precision);
                    const Model point({identity[0u] + sqr(identity[0u]) * B(small)});
                    const auto reach = embed(point, ExactIntervalType(0u, request.time_step()));
                    return std::optional(Candidate{request.time_step(),
                        ValidatedVectorMultivariateFunctionPatch(identity), Points{{reach}, point},
                        FloatMP(0.015625_x, precision)});
                };
                const auto certify = [this](const Candidate& candidate, const ExactBoxType&)
                    -> std::optional<Proof> {
                    ++proofs;
                    const TypedNativeParameterErrorEnvelope<FloatMP> correction{
                        {{candidate.radius}}, {candidate.radius}};
                    const auto errors = typed_native_additive_error_envelope(candidate.points, correction);
                    if (!errors) return std::nullopt;
                    return Proof{candidate.radius, *errors, *errors};
                };
                const auto assemble = [this, limit](const Candidate& candidate,
                    const std::vector<NativeParameterLeafCertificate<Proof>>& covering) {
                    ++assemblies;
                    const auto correction = covering_parameter_errors(covering, [](const Proof& proof) {
                        return TypedNativeParameterErrorEnvelope<FloatMP>{{{proof.native}}, {proof.native}};
                    });
                    auto maps = assemble_typed_native_additive_maps(candidate.points, correction,
                        StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
                    return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                        std::nullopt, nullptr, TypedNativeParameterOutputCompression<FloatMP>{
                            FloatMP(0.015625_x, limit.precision()), limit});
                };
                return make_numerical_producer<Candidate, FloatMP, FloatMP>(
                    StepSizeType(0.0625_x), limit, SizeType(0u), generate, certify, assemble);
            }
        };
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h)));
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            for (const bool compress : {false, true}) {
                Fixture fixture;
                const FloatMP limit(compress ? 0.03125_x : 0.015625_x, precision);
                const auto result = fixture.step_native(request, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.generations, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.proofs, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.assemblies, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), compress ? 1u : 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).error().raw(),
                    FloatMP(compress ? 0.0234375_x : 0.015625_x, precision));
                for (const auto& sample : {B(-1, precision), B(0u, precision), B(1u, precision)}) {
                    ARIADNE_TESTING_PROVE(refines(sample, result.evolve_model()(Vector<B>{sample})[0u]));
                    ARIADNE_TESTING_PROVE(refines(sample, result.reach_models()[0u](
                        Vector<B>{sample, B(h, precision)})[0u]));
                }
            }

            // The real MP dispatcher must pass the fresh representation
            // being tried, not the original proof with compressed maps.
            for (const bool reject_compressed : {false, true}) {
                Fixture fixture;
                const FloatMP limit(0.03125_x, precision);
                SizeType completions = 0u;
                const auto accepted = NumericalProducerTestAccess::accept_mp_prepared(
                    fixture, PreparedNumericalStep(request), limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>& evidence) {
                        ++completions;
                        const auto* endpoint = dynamic_cast<const Model*>(tentative.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto terms = evidence.points->endpoint.model(0u).number_of_terms();
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), terms);
                        ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.precision(), precision);
                        ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(terms, completions == 1u ? 1u : 2u);
                        return !reject_compressed || terms == 2u;
                    });
                ARIADNE_TESTING_EXPECT_EQUAL(completions, reject_compressed ? 2u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.generations, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.proofs, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.assemblies, 1u);
                const auto* endpoint = dynamic_cast<const Model*>(accepted.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), reject_compressed ? 2u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
            }
            Fixture rejected;
            SizeType refusals = 0u;
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                NumericalProducerTestAccess::accept_mp_prepared(rejected,
                    PreparedNumericalStep(request), FloatMP(0.03125_x, precision),
                    [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>&) {
                        ++refusals;
                        return false;
                    }));
            ARIADNE_TESTING_EXPECT_EQUAL(refusals, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.generations, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.proofs, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.assemblies, 1u);
        }
    }



    //! \brief Native MP compression must distinguish budgets below binary64 resolution.
    void test_mp_scoped_output_compression() {
        using namespace IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType chart{{-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP small(0.0078125_x, precision), original_error(0.00390625_x, precision);
            const FloatMP threshold(0.015625_x, precision), limit(0.02734375_x, precision);
            const FloatMP correction(0.015625_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-60_x : 0x1p-80_x, precision);
            const FloatMP expected(0.01171875_x, precision);
            const auto coordinates = MPModel::identity(chart, exact);
            auto endpoint = MPModel({coordinates[0u] + sqr(coordinates[0u]) * FloatMPBounds(small)});
            endpoint.model(0u).set_error(FloatMPError(original_error));
            const auto reach = embed(endpoint, ExactIntervalType(0u, 1u));
            const TypedNativeParameterAdditiveMaps<MPModel> points{{reach}, endpoint};
            const TypedNativeParameterErrorEnvelope<FloatMP> radii{{{correction}}, {correction}};
            const auto below = sub(down, limit, delta);
            ARIADNE_TESTING_PROVE(below < limit);
            ARIADNE_TESTING_PROVE(!compress_native_additive_points(points, radii, threshold, below).has_value());
            const auto compressed = compress_native_additive_points(points, radii, threshold, limit);
            ARIADNE_TESTING_REQUIRE(compressed.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).number_of_terms(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).error().raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->reaches[0u].model(0u).error().raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), original_error);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).number_of_terms(), 2u);
            ARIADNE_TESTING_PROVE(native_additive_errors_fit(*compressed, radii, limit));
            ARIADNE_TESTING_PROVE(!native_additive_errors_fit(*compressed, radii, below));
            if (precision.bits() > 53u)
                ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(below, up, dp), FloatDP(limit, up, dp));
            const auto assembled = assemble_typed_native_additive_maps(*compressed, radii,
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const MPModel*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), limit);
            for (const auto& sample : {FloatMPBounds(-1, precision), FloatMPBounds(0u, precision),
                                       FloatMPBounds(1u, precision)}) {
                const auto actual = sample + sqr(sample) * FloatMPBounds(small);
                const auto enclosure = assembled.endpoint(Vector<FloatMPBounds>{sample})[0u];
                ARIADNE_TESTING_PROVE(refines(actual - FloatMPBounds(correction), enclosure));
                ARIADNE_TESTING_PROVE(refines(actual + FloatMPBounds(correction), enclosure));
            }
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                compress_native_additive_points(points, radii, FloatMP(1u, other), limit));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                compress_native_additive_points(points, radii, threshold, FloatMP(1u, other)));
            auto malformed = radii;
            malformed.endpoint[0u] = FloatMP(0u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                compress_native_additive_points(points, malformed, threshold, limit));
        }
    }

    //! \brief Optional point compression reserves, but does not absorb, fibre correction.
    void test_scoped_output_compression() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-1, 1}};
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.0009765625_x, dp));
        const FloatDP small(0.0078125_x, dp), original_error(0.00390625_x, dp);
        const FloatDP correction(0.015625_x, dp), limit(0.02734375_x, dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
        auto endpoint = NativeParameterTestDPModel({coordinates[0u] + sqr(coordinates[0u]) * NativeParameterTestDPBounds(small)});
        endpoint.model(0u).set_error(NativeParameterTestDPModel::ErrorType(original_error));
        const auto reach = embed(endpoint, ExactIntervalType(0u, 1u));
        const NativeParameterAdditiveMaps points{{reach}, endpoint};
        const NativeParameterErrorEnvelope radii{{{correction}}, {correction}};
        const FloatDP threshold(0.015625_x, dp);
        ARIADNE_TESTING_PROVE(!compress_native_additive_points(points, radii, threshold,
            FloatDP(0.0234375_x, dp)).has_value());
        const auto compressed = compress_native_additive_points(points, radii, threshold, limit);
        ARIADNE_TESTING_REQUIRE(compressed.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).error().raw(), FloatDP(0.01171875_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), original_error);
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).number_of_terms(), 2u);
        ARIADNE_TESTING_PROVE(native_additive_errors_fit(*compressed, radii, limit));
        auto inner = NativeParameterTestDPModel::identity(chart, carried);
        // Keep the carried map inside the point domain, even with inherited error.
        inner = NativeParameterTestDPModel({inner[0u] * NativeParameterTestDPBounds(0.5_x, dp)});
        inner.model(0u).set_error(NativeParameterTestDPModel::ErrorType(FloatDP(0.125_x, dp)));
        CompositionAccuracyRecord record;
        const auto result = compose_with_scoped_accuracy(compressed->endpoint, inner,
            radii.endpoint, std::vector<FloatDP>{limit}, record,
            [](NativeParameterTestDPModel composed, const std::vector<FloatDP>& extra) {
                composed.model(0u).error() += NativeParameterTestDPModel::ErrorType(extra[0u]);
                return composed;
            });
        ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
        ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[0u], limit);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const auto nominal = sample * NativeParameterTestDPBounds(0.5_x, dp);
            const auto enclosure = result(Vector<NativeParameterTestDPBounds>{sample})[0u];
            for (const NativeParameterTestDPBounds& sign : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                const auto actual = nominal + sign * NativeParameterTestDPBounds(0.125_x, dp);
                const auto value = actual + sqr(actual) * NativeParameterTestDPBounds(small);
                ARIADNE_TESTING_PROVE(refines(value - NativeParameterTestDPBounds(correction), enclosure));
                ARIADNE_TESTING_PROVE(refines(value + NativeParameterTestDPBounds(correction), enclosure));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(inner.model(0u).error().raw(), FloatDP(0.125_x, dp));
    }

    //! \brief Reject an actual optional sweep at completion, not the numerical proof.
    void check_prepared_compression_fallback(bool symbolic) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x);
        const FloatDP zero(0u, dp), threshold(0.015625_x, dp), limit(0.125_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, zero);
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
            std::shared_ptr<const SymbolicTaylorState> symbolic;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        SizeType generations = 0u, proofs = 0u, assemblies = 0u;
        const auto generate = [&](const FixedNumericalRequest& request) {
            ++generations;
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
            return std::optional(ExactCandidate{dt, request.initial_time(), initial,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands), request.symbolic_state()});
        };
        const auto certify = [&](const ExactCandidate&, const ExactBoxType&)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            ++proofs;
            // Exact flow x+t*y^2, y on a dyadic chart.
            return NativeParameterErrorProof<SizeType>{0u, {{{zero, zero}}, {zero, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            ++assemblies;
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            if (candidate.symbolic)
                return PreparedSymbolicComposition::assemble(candidate.points, correction, *candidate.symbolic,
                    nullptr, candidate.start, candidate.duration, 2u, false, ExactBoxType(0u),
                    candidate.start, NativeParameterOutputCompression{threshold, limit});
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands, NativeParameterOutputCompression{threshold, limit});
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 0u, ParameterPartitionPolicy::STATIC);
        if (symbolic) fixture.set_remainder_policy(SymbolicRemainderPolicy(16u));
        // Zero endpoint target: the exact unswept polynomial fits, but
        // removal of its nonzero dyadic y^2 term necessarily exceeds it.
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{zero, zero}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{limit, 0u, false, std::nullopt, false}};
        CoordinatedAccuracyController controller(settings);
        const auto result = controller.step(fixture, ValidatedIntegrationRequest(field, mapping, suggest(h)));
        const auto& report = controller.last_attempt();
        ARIADNE_TESTING_PROVE(report.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(report.output_compression_trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_PROVE(report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.symbolic_continuation() != nullptr, symbolic);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(report.record.endpoint && report.local);
        ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
        ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint->certified_scalar_errors[0u], zero);
        ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u], zero);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            const auto value = result.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
        }

        // The very same optional sweep must be retained when the actual
        // composition allowance permits it, with its increased fresh error.
        generations = proofs = assemblies = 0u;
        auto permissive = settings;
        permissive.targets.endpoint = std::vector<FloatDP>{limit, limit};
        CoordinatedAccuracyController permissive_controller(permissive);
        const auto sparse = permissive_controller.step(fixture,
            ValidatedIntegrationRequest(field, mapping, suggest(h)));
        const auto& accepted = permissive_controller.last_attempt();
        ARIADNE_TESTING_PROVE(accepted.accepted && accepted.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.output_compression_trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.output_compression_fallbacks, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse.symbolic_continuation() != nullptr, symbolic);
        ARIADNE_TESTING_REQUIRE(accepted.record.endpoint && accepted.local);
        ARIADNE_TESTING_PROVE(composition_certificate(*accepted.record.endpoint).complete());
        ARIADNE_TESTING_PROVE(accepted.local->endpoint[0u] > zero);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.record.endpoint->allocation.local_errors[0u],
            accepted.local->endpoint[0u]);
        ARIADNE_TESTING_PROVE(accepted.record.endpoint->certified_scalar_errors[0u] <= limit);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            const auto value = sparse.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
        }

        if (symbolic) {
            ARIADNE_TESTING_EXPECT_EQUAL(sparse.symbolic_continuation()->evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result.symbolic_continuation()->evolve_model().domain(), chart);
            return;
        }

        // Prediction must consume only the accepted UNSWEPT completion.
        // The carried cap removes the exact quadratic term in the first
        // Horner trial; a zero target requires the degree-only fallback.
        const Sweeper<FloatDP> predictive_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        const ValidatedVectorMultivariateFunctionPatch predictive_mapping(
            NativeParameterTestDPModel::identity(chart, predictive_sweeper));
        auto predictive_settings = settings;
        predictive_settings.predict_thresholds = true;
        predictive_settings.local->predict = true;
        CoordinatedAccuracyController predictive(predictive_settings);
        const auto predictive_request = ValidatedIntegrationRequest(field, predictive_mapping, suggest(h));
        generations = proofs = assemblies = 0u;
        const auto first_prediction = predictive.step(fixture, predictive_request);
        const auto first_report = predictive.last_attempt();
        ARIADNE_TESTING_PROVE(first_report.accepted && first_report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(first_report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_REQUIRE(first_report.record.endpoint && first_report.local);
        const auto& first_endpoint = *first_report.record.endpoint;
        ARIADNE_TESTING_PROVE(composition_certificate(first_endpoint).complete());
        ARIADNE_TESTING_REQUIRE(first_endpoint.composition.thresholds[0u].size() > 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(first_endpoint.composition.thresholds[0u].front(), threshold);
        ARIADNE_TESTING_EXPECT_EQUAL(first_endpoint.composition.thresholds[0u].back(), zero);
        ARIADNE_TESTING_REQUIRE(predictive.suggestions().endpoint.size() == 2u);
        const auto suggestion = predictive.suggestions().endpoint[0u];
        ARIADNE_TESTING_EXPECT_EQUAL(suggestion, (NativeParameterTestDPBounds(threshold) * NativeParameterTestDPBounds(0.5_x, dp)).lower_raw());
        ARIADNE_TESTING_REQUIRE(predictive.local_suggestion().has_value());
        const auto previous_tolerance = predictive.local_suggestion()->step_maximum_error;
        auto fork = predictive;
        const auto second_prediction = predictive.step(fixture, predictive_request);
        const auto& second_report = predictive.last_attempt();
        ARIADNE_TESTING_PROVE(second_report.accepted && second_report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(second_report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_REQUIRE(second_report.record.endpoint && second_report.local);
        const auto& second_endpoint = *second_report.record.endpoint;
        ARIADNE_TESTING_PROVE(composition_certificate(second_endpoint).complete());
        ARIADNE_TESTING_PROVE(second_endpoint.composition.suggested_start[0u]);
        ARIADNE_TESTING_EXPECT_EQUAL(second_endpoint.composition.thresholds[0u].front(), suggestion);
        ARIADNE_TESTING_PROVE(second_report.local->proposal.step_maximum_error == previous_tolerance);
        ARIADNE_TESTING_EXPECT_EQUAL(fork.suggestions().endpoint[0u], suggestion);
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        for (const auto* step : {&first_prediction, &second_prediction}) {
            ARIADNE_TESTING_EXPECT_EQUAL(step->time_step(), h);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                const auto value = step->evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
                ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
            }
        }
        predictive.reset_history();
        ARIADNE_TESTING_PROVE(predictive.suggestions().endpoint.empty());
        ARIADNE_TESTING_PROVE(!predictive.local_suggestion());
        ARIADNE_TESTING_EXPECT_EQUAL(fork.suggestions().endpoint[0u], suggestion);
    }

    void test_prepared_compression_fallback() {
        check_prepared_compression_fallback(false);
    }

    //! \brief The same optional sweep and fallback on the retained symbolic chart.
    void test_prepared_symbolic_compression_fallback() {
        check_prepared_compression_fallback(true);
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
            std::cerr << "--case requires an exact native parameter test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_native_parameter_step"
        : "test_native_parameter_step." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define NATIVE_PARAMETER_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, method);    \
        ++registered;                                                            \
    }
#include "native_parameter_step_cases.inc"
#undef NATIVE_PARAMETER_CASE
    if (registered == 0u) {
        std::cerr << "Unknown native parameter test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
