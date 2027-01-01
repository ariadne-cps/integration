/***************************************************************************
 *            tests/test_numerical_bounding.cpp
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

/** @file tests/test_numerical_bounding.cpp
 *  @brief Fixed duration bounds, bound search history and existence evidence provenance.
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

class TestNumericalBounding : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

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
            std::cerr << "--case requires an exact numerical-bounding test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_numerical_bounding"
        : "test_numerical_bounding." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define NUMERICAL_BOUNDING_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestNumericalBounding, method);    \
        ++registered;                                                            \
    }
#include "numerical_bounding_cases.inc"
#undef NUMERICAL_BOUNDING_CASE
    if (registered == 0u) {
        std::cerr << "Unknown numerical-bounding test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
