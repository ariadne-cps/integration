/***************************************************************************
 *            tests/test_posterior_exponential_evidence.cpp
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

/** @file tests/test_posterior_exponential_evidence.cpp
 *  @brief Posterior and exponential numerical evidence, native continuation and exact elapsed-last time.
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

class TestPosteriorExponentialEvidence : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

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
            std::cerr << "--case requires an exact posterior-exponential-evidence test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_posterior_exponential_evidence"
        : "test_posterior_exponential_evidence." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define POSTERIOR_EXPONENTIAL_EVIDENCE_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestPosteriorExponentialEvidence, method);    \
        ++registered;                                                            \
    }
#include "posterior_exponential_evidence_cases.inc"
#undef POSTERIOR_EXPONENTIAL_EVIDENCE_CASE
    if (registered == 0u) {
        std::cerr << "Unknown posterior-exponential-evidence test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
