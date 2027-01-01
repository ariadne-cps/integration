/***************************************************************************
 *            tests/test_step_orchestration.cpp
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

/** @file tests/test_step_orchestration.cpp
 *  @brief Common step orchestration, acceptance, retry and transaction regressions.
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
#include "native_parameter_test_support.hpp"
#include "step_orchestration_test_support.hpp"

using namespace Ariadne;

namespace {

using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPBounds;
using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPModel;
using Ariadne::Testing::NativeParameterSupport::native_test_error;
using Ariadne::Testing::NativeParameterSupport::BoundingCandidate;
using IntegrationDetail::NativeParameterStepTrial;
using IntegrationDetail::certify_native_parameter_step;
using Ariadne::Testing::NativeParameterSupport::AlternativeProducerFixture;
using Ariadne::Testing::NativeParameterSupport::Candidate;
using Ariadne::Testing::NativeParameterSupport::make_candidate;
using Ariadne::Testing::NativeParameterSupport::certify_correction;

class TestStepOrchestration : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief An exact adaptive cap need not itself be a binary64 domain endpoint.
    void test_adaptive_nonrepresentable_relative_time() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        const auto cap = h+delta;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const auto check = [&](const auto& run, const auto& check_endpoint) {
            // The first step reaches a physical time which is not an exact
            // binary64 value. The local elapsed-time axis remains binary64.
            const ValidatedIntegrationRequest request(field, initial, suggest(cap), delta);
            const auto first = run(request);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(first.final_time(), h+delta);
            const ValidatedIntegrationRequest continuation(field, first, suggest(cap));
            const auto second = run(continuation);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), h+delta);
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), h+h+delta);
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, run(fixed));
            check_endpoint(second);
        };
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6));
        NumericalProducerTestAccess::enable(ordinary, 0u, ParameterPartitionPolicy::STATIC);
        check([&](const auto& request) { return ordinary.step(request); }, [&](const auto& second) {
            const NativeParameterTestDPBounds sample(0.125_x, dp), elapsed(h+h, dp);
            ARIADNE_TESTING_PROVE(refines(sample + elapsed,
                second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        });
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            TaylorPicardIntegrator native_solver(StepMaximumError(1e-6));
            native_solver.set_function_factory(factory);
            const FloatMP limit(0.125_x, precision);
            check([&](const auto& request) { return native_solver.step_native(request, limit); },
                [&](const auto& second) {
                    const auto* endpoint = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelMP*>(
                        second.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                    const FloatMPBounds sample(0.125_x, precision), elapsed(h+h, precision);
                    ARIADNE_TESTING_PROVE(refines(sample + elapsed, (*endpoint)(Vector<FloatMPBounds>{sample})[0u]));
                });
        }
    }

    //! \brief Root proof fails at h=1/2, but both halves certify that SAME h.
    void test_refine_before_halving() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        std::vector<StepSizeType> prepared;
        const auto prepare = [&](const StepSizeType& duration) {
            prepared.push_back(duration);
            return make_candidate(duration, chart);
        };
        std::vector<ExactBoxType> checked;
        const auto certify_domain = [&](const Candidate& candidate, const ExactBoxType& leaf_domain) {
            checked.push_back(leaf_domain);
            return certify_correction(candidate, leaf_domain);
        };

        // For h=1/2, the root Bernstein defect is 1/4, and the two
        // half-box defects are 1/8; only the latter meet the trial radius.
        // For h=1/4, the root itself meets the same numerical tolerance.
        const auto root_only = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u}, prepare, certify_domain);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        ARIADNE_TESTING_REQUIRE(prepared.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared[0u], requested);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared[1u], smaller);
        ARIADNE_TESTING_REQUIRE(root_only.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.certificates[0u].domain, chart);
        ARIADNE_TESTING_PROVE(root_only.certificates[0u].evidence == FloatDP(0.125_x, dp));

        const auto halves = chart.split(0u);
        for (const auto partition_policy: {ParameterPartitionPolicy::STATIC,
                 ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                 ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
            prepared.clear();
            checked.clear();
            const auto accepted = certify_native_parameter_step(chart, std::nullopt,
                NativeParameterStepTrial{requested, floor_duration, true, 1u, partition_policy},
                prepare, certify_domain);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, requested);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 0u);
            ARIADNE_TESTING_REQUIRE(prepared.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared[0u], requested);
            ARIADNE_TESTING_REQUIRE(checked.size() == 3u);
            ARIADNE_TESTING_EXPECT_EQUAL(checked[0u], chart);
            ARIADNE_TESTING_EXPECT_EQUAL(checked[1u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(checked[2u], halves.second);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.partition.maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.candidate.splitting_map().domain(), chart);
            ARIADNE_TESTING_REQUIRE(accepted.certificates.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates[0u].domain, halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates[1u].domain, halves.second);
            // The one uniform radius obtained from the two final proofs
            // encloses the exact correction on the whole parameter domain.
            for (const auto& proof: accepted.certificates) {
                ARIADNE_TESTING_PROVE(proof.evidence == FloatDP(0.125_x, dp));
            }
        }
        // Exact requested durations can benefit from refinement, but must
        // not be silently reduced when the permitted partition fails.
        const auto prescribed = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, false, 1u}, prepare, certify_domain);
        ARIADNE_TESTING_EXPECT_EQUAL(prescribed.duration, requested);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt,
                (NativeParameterStepTrial{requested, floor_duration, false, 0u}), prepare, certify_domain));
    }

    //! \brief Every proposal has its own proofs, even at the same duration.
    void test_common_duration_ladder() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType cap(0.75_x), half_cap(0.375_x), quarter_cap(0.1875_x);
        const StepSizeType floor(0.125_x), below_floor(0.0625_x);
        std::vector<StepSizeType> attempts;
        const auto prepare = [&](const StepSizeType& duration) {
            attempts.push_back(duration);
            return make_candidate(duration, chart);
        };
        bool accept = false;
        const auto certify = [&](const Candidate& candidate, const ExactBoxType& leaf)
            -> std::optional<FloatDP> {
            if (!accept) return std::nullopt;
            return certify_correction(candidate, leaf);
        };
        NativeParameterStepTrial trial{cap, floor, true, 0u,
            ParameterPartitionPolicy::STATIC, std::nullopt, std::nullopt};
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify));
        ARIADNE_TESTING_REQUIRE(attempts.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[1u], half_cap);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[2u], quarter_cap);

        // A retry limit bounds reductions, not the initial attempt.
        attempts.clear();
        trial.maximum_temporal_retries = 1u;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify));
        ARIADNE_TESTING_REQUIRE(attempts.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[1u], half_cap);

        // Prescribed duration is attempted once, without any halving.
        attempts.clear();
        trial.adaptive = false;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify));
        ARIADNE_TESTING_REQUIRE(attempts.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);

        // A small requested step remains legal: the floor limits retries.
        for (const bool adaptive : {false, true}) {
            attempts.clear();
            trial.adaptive = adaptive;
            trial.requested_duration = below_floor;
            accept = true;
            const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify);
            ARIADNE_TESTING_EXPECT_EQUAL(result.duration, below_floor);
            ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, 0u);
            ARIADNE_TESTING_REQUIRE(attempts.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], below_floor);
        }
    }

    //! \brief The common member transaction uses exact method-independent retry floors.
    void test_exact_common_retry_floor() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType cap(0.25_x), accepted(0.125_x), method_floor(0.0625_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x0-x0});
        const auto check = [&](const auto& endpoint, const auto& limit) {
            using Raw = std::decay_t<decltype(limit)>;
            using NativeFloorModel = std::decay_t<decltype(endpoint)>;
            using Proof = NativeParameterErrorProof<Raw, Raw>;
            using Points = TypedNativeParameterAdditiveMaps<NativeFloorModel>;
            const Raw zero(0u, limit.precision());
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(2u));
            std::vector<StepSizeType> attempts;
            const auto prepare = [&](const ValidatedIntegrationRequest& fixed) {
                attempts.push_back(fixed.time_step());
                return BoundingCandidate{fixed.time_step(), ValidatedVectorMultivariateFunctionPatch(endpoint)};
            };
            const auto prove = [&](const BoundingCandidate& candidate, const ExactBoxType&) -> std::optional<Proof> {
                if (candidate.duration > accepted) return std::nullopt;
                return Proof{zero, {{{zero}}, {zero}}};
            };
            const auto assemble = [&](const BoundingCandidate& candidate, const auto& covering) {
                const Points points{{embed(endpoint, ExactIntervalType(0u, candidate.duration))}, endpoint};
                const auto errors = covering_parameter_errors(covering, [](const Proof& proof) { return proof.errors; });
                return assemble_typed_native_additive_maps(points, errors,
                    StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            };
            const auto run = [&](const IntegratorBase& configured, const ValidatedIntegrationRequest& request) {
                return NumericalProducerTestAccess::certify_native<Raw>(configured, request, chart,
                    method_floor, prepare, prove, assemble, std::optional<Raw>(limit));
            };
            const ValidatedIntegrationRequest request(field, chart, suggest(cap));
            for (const StepSizeType& floor : {accepted-delta, accepted}) {
                NumericalProducerTestAccess::set_retry_floor(solver, floor);
                attempts.clear();
                const auto result = run(solver, request);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), accepted);
                ARIADNE_TESTING_REQUIRE(attempts.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);
                ARIADNE_TESTING_EXPECT_EQUAL(attempts[1u], accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(result.template native_evolve<Raw>()[0u].lower_bound().raw().precision(),
                    limit.precision());
            }
            NumericalProducerTestAccess::set_retry_floor(solver, accepted+delta);
            std::unique_ptr<IntegratorBase> cloned(solver.clone());
            attempts.clear();
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, run(*cloned, request));
            ARIADNE_TESTING_REQUIRE(attempts.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);

            // A successful initial proposal below the floor is still legal,
            // including an explicitly prescribed final step.
            const ValidatedIntegrationRequest short_request(field, chart, suggest(accepted));
            attempts.clear();
            ARIADNE_TESTING_EXPECT_EQUAL(run(*cloned, short_request).time_step(), accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts.size(), 1u);
            const auto fixed_request = NumericalProducerTestAccess::fixed_request(short_request);
            attempts.clear();
            ARIADNE_TESTING_EXPECT_EQUAL(run(*cloned, fixed_request).time_step(), accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts.size(), 1u);
            NumericalProducerTestAccess::set_retry_floor(solver, std::nullopt);
            ARIADNE_TESTING_EXPECT_EQUAL(run(solver, request).time_step(), accepted);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                NumericalProducerTestAccess::set_retry_floor(solver, StepSizeType(0u)));
        };
        check(NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp)), FloatDP(1u, dp));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            check(ValidatedVectorMultivariateTaylorFunctionModelMP::identity(chart, TrivialSweeper<FloatMP>(precision)),
                FloatMP(1u, precision));
        }
    }

    void test_same_duration_alternatives() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto halves = chart.split(0u);
        struct Alternative {
            BoundingCandidate native;
            SizeType proposal_index;
            const StepSizeType& time_step() const { return native.duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return native.mapping; }
        };
        const auto mapping = ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp)));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        std::vector<std::pair<StepSizeType, SizeType>> proposals;
        std::vector<std::pair<SizeType, ExactBoxType>> observations;
        SizeType assemblies = 0u;
        bool allow_alternative = true;
        bool expect_root = true;
        bool inconclusive_root = false;
        const auto generate = [&](const StepSizeType& duration, SizeType proposal_index,
                                  const std::optional<NativeProposalFeedback>& previous) -> std::optional<Alternative> {
            if (proposal_index == 0u) {
                if (previous) throw std::logic_error("Feedback survived a duration restart");
            } else {
                if (!previous) throw std::logic_error("Missing previous slot feedback");
                if (proposal_index == 1u) {
                    if (previous->generated || previous->root_status || previous->root_errors)
                        throw std::logic_error("Unavailable slot has numerical evidence");
                } else {
                    if (!previous->generated) throw std::logic_error("Missing rejected candidate");
                    if (!expect_root) {
                        if (previous->root_status || previous->root_errors)
                            throw std::logic_error("Unvisited root has fabricated evidence");
                    } else if (inconclusive_root && proposal_index == 2u) {
                        if (previous->root_status != NativeParameterProofStatus::Inconclusive || previous->root_errors)
                            throw std::logic_error("Inconclusive root has a finite error");
                    } else {
                        if (previous->root_status != NativeParameterProofStatus::AboveTolerance ||
                            !previous->root_errors ||
                            previous->root_errors->endpoint[0u] != FloatDP(0.25_x, dp))
                            throw std::logic_error("Rejected root error was lost");
                    }
                }
            }
            proposals.emplace_back(duration, proposal_index);
            if (proposal_index == 0u) return std::nullopt;
            return Alternative{{duration, mapping}, proposal_index};
        };
        const auto certify = [&](const Alternative& candidate, const ExactBoxType& domain)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            observations.emplace_back(candidate.proposal_index, domain);
            // The analytic field is zero. Every nonnegative radius is a
            // sound bound for the identity flow; deliberately conservative
            // bounds exercise AboveTolerance and stale-proof invalidation.
            const bool small_duration = definitely(candidate.time_step() == smaller);
            const bool left = definitely(domain == halves.first);
            const bool root = definitely(domain == chart);
            if (inconclusive_root && root && candidate.proposal_index == 1u && !small_duration)
                return std::nullopt;
            const bool fits = small_duration || (candidate.proposal_index == 1u && left) ||
                (allow_alternative && candidate.proposal_index == 2u && !root);
            const FloatDP radius(fits ? 0.0625_x : 0.25_x, dp);
            return NativeParameterErrorProof<SizeType>{candidate.proposal_index, {{{radius}}, {radius}}};
        };
        const auto assemble = [&](const Alternative& candidate, const auto& certificates) {
            ++assemblies;
            for (const auto& certificate : certificates) {
                if (certificate.evidence.native != candidate.proposal_index)
                    throw std::logic_error("Certificate belongs to a rejected numerical proposal");
            }
            const auto errors = covering_parameter_errors(certificates, [](const auto& proof) { return proof.errors; });
            const auto identity = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
            const NativeParameterAdditiveMaps maps{{embed(identity, ExactIntervalType(0u, candidate.time_step()))}, identity};
            return assemble_native_additive_maps(maps, errors, StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u));
        };
        const auto fixed_generate = [&](const FixedNumericalRequest& request, SizeType proposal_index,
                                        const std::optional<NativeProposalFeedback>& previous) {
            return generate(request.time_step(), proposal_index, previous);
        };
        const AlternativeProducerFixture<Alternative, decltype(fixed_generate), decltype(certify), decltype(assemble)>
            solver(fixed_generate, certify, assemble, 4u);
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
        const auto result = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_REQUIRE(proposals.size() == 3u);
        for (SizeType i = 0u; i != proposals.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].first, requested);
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].second, i);
        }
        // The rejected proposal certified the left leaf but not the right.
        // The next proposal starts at the root and must prove both leaves.
        ARIADNE_TESTING_REQUIRE(observations.size() == 6u);
        for (SizeType i = 0u; i != 3u; ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i].first, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i + 3u].first, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i].second, observations[i + 3u].second);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(observations[3u].second, chart);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[4u].second, halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[5u].second, halves.second);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            ARIADNE_TESTING_PROVE(refines(sample, result.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, result.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, NativeParameterTestDPBounds(requested, dp)})[0u]));
        }

        // Exhaust every proposal before reducing h, then restart the
        // proposal sequence at slot zero and the original published tree.
        proposals.clear();
        observations.clear();
        allow_alternative = false;
        const NativeParameterStepTrial adaptive{requested, floor_duration, true, 1u,
            DEFAULT_PARAMETER_PARTITION_POLICY, FloatDP(0.125_x, dp), 1u, 4u};
        const auto reduced = certify_native_parameter_step(chart, std::nullopt, adaptive, generate, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.candidate.proposal_index, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(proposals.size() == 6u);
        for (SizeType i = 0u; i != 4u; ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].first, requested);
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].second, i);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[4u].first, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[4u].second, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[5u].first, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[5u].second, 1u);

        proposals.clear();
        auto prescribed = adaptive;
        prescribed.adaptive = false;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, prescribed, generate, certify));
        ARIADNE_TESTING_EXPECT_EQUAL(proposals.size(), 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);

        // A frozen inherited partition does not visit the root. Do not
        // force an additional proof or turn a missing observation into zero.
        allow_alternative = true;
        expect_root = false;
        auto frozen = prescribed;
        frozen.policy = ParameterPartitionPolicy::STATIC;
        const auto retained = certify_native_parameter_step(chart, result.parameter_partition(), frozen, generate, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.candidate.proposal_index, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.partition.maximum_depth(), 1u);

        expect_root = true;
        inconclusive_root = true;
        const auto from_inconclusive = certify_native_parameter_step(chart, std::nullopt, prescribed, generate, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(from_inconclusive.candidate.proposal_index, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(from_inconclusive.proof_counts.inconclusive, 1u);
    }

    //! \brief The same complete transaction consumes posterior proof data.
    //! \details Use the exact correction theorem, not a SERIES error
    //! estimate or a range guard on an already validated flow. This
    //! analytic candidate deliberately isolates the shared transaction.
    void test_common_posterior_assembly() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        SizeType assemblies = 0u;
        const auto assemble = [&](const Candidate& candidate, const auto& certificates) {
            ++assemblies;
            const auto errors = covering_parameter_errors(certificates, [](const FloatDP& radius) {
                return NativeParameterErrorEnvelope{{{radius}}, {radius}};
            });
            // The analytic constant-in-time point x=p is the same on every
            // leaf. Attach its independently proved correction only once.
            const auto p = NativeParameterTestDPModel::identity(chart, sweeper);
            auto reach = embed(p, ExactIntervalType(0u, candidate.duration));
            auto endpoint = p;
            reach.model(0u).set_error(reach.model(0u).error() + FloatDPError(errors.reach[0u][0u]));
            endpoint.model(0u).set_error(endpoint.model(0u).error() + FloatDPError(errors.endpoint[0u]));
            List<ValidatedVectorMultivariateFunctionPatch> reaches;
            reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
            return NativeParameterStepMaps{std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint),
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u)};
        };
        const auto complete = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, false, 1u}, prepare, certify_correction, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.step.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.step.reach_parameter_domain(0u), chart);
        const ExactBoxType middle{{0.5_x, 0.5_x}};
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.5_x, 0.625_x}}, complete.step.reach_range(0u, middle)));
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.625_x, 0.625_x}}, complete.step.endpoint_range(middle)));

        const auto recombined = certify_and_assemble_native_step(chart, complete.partition,
            NativeParameterStepTrial{smaller, floor_duration, false, 1u}, prepare, certify_correction, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, std::nullopt,
                (NativeParameterStepTrial{requested, floor_duration, false, 0u}), prepare, certify_correction, assemble));
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        const auto broken_assembly = [](const Candidate&, const auto&) -> NativeParameterStepMaps {
            throw std::runtime_error("Assembly failed");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            certify_and_assemble_native_step(chart, complete.partition,
                (NativeParameterStepTrial{smaller, floor_duration, false, 1u}), prepare, certify_correction, broken_assembly));
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);

        // A downstream rejection is not a failed leaf proof. Discard
        // the tentative covering and try the next duration from the
        // original geometry, even under the STATIC policy.
        std::vector<ExactBoxType> observations;
        std::vector<StepSizeType> completions;
        const auto observe = [&](const Candidate& candidate, const ExactBoxType& leaf) {
            observations.push_back(leaf);
            return certify_correction(candidate, leaf);
        };
        const auto finish = [&](CompletedNativeParameterStep& tentative) {
            completions.push_back(tentative.step.time_step());
            return tentative.step.time_step() == smaller;
        };
        const auto finished = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 1u, ParameterPartitionPolicy::STATIC},
            prepare, observe, assemble, finish);
        ARIADNE_TESTING_EXPECT_EQUAL(finished.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(finished.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(finished.temporal_retries, 1u);
        ARIADNE_TESTING_REQUIRE(completions.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[0u], requested);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[1u], smaller);
        ARIADNE_TESTING_REQUIRE(observations.size() == 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[0u], chart);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[1u], chart.split(0u).first);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[2u], chart.split(0u).second);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[3u], chart);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 4u);
        completions.clear();
        observations.clear();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, complete.partition,
                (NativeParameterStepTrial{requested, floor_duration, false, 1u}),
                prepare, observe, assemble, finish));
        ARIADNE_TESTING_EXPECT_EQUAL(completions.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);

        // Independent endpoint and multiple reach branches are necessary
        // for exponential/slab methods. The reducer must not conflate them.
        const std::vector<NativeParameterLeafCertificate<NativeParameterErrorEnvelope>> separate{
            {chart.split(0u).first, {{{FloatDP(0.125_x, dp)}, {FloatDP(0.25_x, dp)}}, {FloatDP(0.0625_x, dp)}}},
            {chart.split(0u).second, {{{FloatDP(0.25_x, dp)}, {FloatDP(0.125_x, dp)}}, {FloatDP(0.125_x, dp)}}}
        };
        const auto combined = covering_parameter_errors(separate, [](const auto& proof) { return proof; });
        ARIADNE_TESTING_PROVE(combined.reach[0u][0u] == FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(combined.reach[1u][0u] == FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(combined.endpoint[0u] == FloatDP(0.125_x, dp));
        const auto invalid = std::vector<NativeParameterLeafCertificate<NativeParameterErrorEnvelope>>{
            {chart, {{{FloatDP(-0.125_x, dp)}}, {FloatDP(0.125_x, dp)}}}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            covering_parameter_errors(invalid, [](const auto& proof) { return proof; }));

        // A certified parent may consume too much of a later shared
        // accuracy allowance. Use real posterior certificates and an
        // illustrative downstream scalar budget with a fixed reserved
        // composition charge; this is not a Horner-error regression.
        // Recover the certified children before changing the candidate.
        const FloatDP total(0.125_x, dp), reserved(0.03125_x, dp);
        const auto root_radius = certify_correction(make_candidate(smaller, chart), chart);
        ARIADNE_TESTING_REQUIRE(root_radius.has_value());
        ARIADNE_TESTING_PROVE(NativeParameterTestDPBounds(*root_radius) + NativeParameterTestDPBounds(reserved) > NativeParameterTestDPBounds(total));
        for (const auto& leaf : complete.partition.subdomains()) {
            const auto leaf_radius = certify_correction(make_candidate(smaller, chart), leaf);
            ARIADNE_TESTING_REQUIRE(leaf_radius.has_value());
            ARIADNE_TESTING_PROVE(NativeParameterTestDPBounds(*leaf_radius) + NativeParameterTestDPBounds(reserved) <= NativeParameterTestDPBounds(total));
        }
        observations.clear();
        SizeType preparations = 0u;
        std::vector<SizeType> completion_depths;
        const auto counted_prepare = [&](const StepSizeType& duration) {
            ++preparations;
            return make_candidate(duration, chart);
        };
        const auto budget_finish = [&](CompletedNativeParameterStep& tentative) {
            completion_depths.push_back(tentative.partition.maximum_depth());
            return definitely(NativeParameterTestDPBounds(native_test_error(tentative.step.evolve_model())) + NativeParameterTestDPBounds(reserved) <= NativeParameterTestDPBounds(total));
        };
        const NativeParameterRestartPolicy unexpected_restart{1u,
            [](const StepSizeType&, bool) -> std::optional<NativeParameterRestartPlan> {
                throw std::logic_error("Recombination rollback must precede restart");
            }};
        NativeParameterStepTrial budget_trial{smaller, floor_duration, false, 1u};
        budget_trial.restart_policy = &unexpected_restart;
        const SizeType previous_assemblies = assemblies;
        const auto retained = certify_and_assemble_native_step(chart, complete.partition, budget_trial,
            counted_prepare, observe, assemble, budget_finish);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, previous_assemblies + 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.temporal_retries, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(completion_depths.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths[1u], 1u);
        ARIADNE_TESTING_REQUIRE(observations.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[0u], chart.split(0u).first);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[1u], chart.split(0u).second);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[2u], chart);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.5625_x, 0.5625_x}},
            retained.step.endpoint_range(middle)));

        // If neither covering completes, propagate the normal prescribed
        // step rejection. Unexpected completion exceptions do not permit
        // a fallback. The accepted inherited partition is immutable.
        budget_trial.restart_policy = nullptr;
        observations.clear();
        completion_depths.clear();
        const auto reject_both = [&](CompletedNativeParameterStep& tentative) {
            completion_depths.push_back(tentative.partition.maximum_depth());
            return false;
        };
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, complete.partition, budget_trial,
                counted_prepare, observe, assemble, reject_both));
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(observations.size(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        completion_depths.clear();
        const auto broken_completion = [&](CompletedNativeParameterStep& tentative) -> bool {
            completion_depths.push_back(tentative.partition.maximum_depth());
            throw std::runtime_error("Unexpected completion failure");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            certify_and_assemble_native_step(chart, complete.partition, budget_trial,
                counted_prepare, observe, assemble, broken_completion));
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
    }

    //! \brief Enforce exact temporal limits at the completion restart boundary.
    void test_exact_completion_restart_floor() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), half(0.125_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        const auto check = [&](const auto& mapping, const auto& radius) {
            using Raw = std::decay_t<decltype(radius)>;
            using Proof = NativeParameterErrorProof<Raw, Raw>;
            using Plan = TypedNativeParameterRestartPlan<Raw>;
            SizeType generations = 0u, restarts = 0u;
            const auto prepare = [&](const StepSizeType& duration, SizeType) {
                ++generations;
                return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(mapping)};
            };
            const auto prove = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
                return Proof{radius, {{{radius}}, {radius}}};
            };
            const auto complete = [&](const auto&) { return restarts != 0u; };
            // At or below the floor, same-duration retuning is still legal.
            // Above it, even a sub-binary64 reduction may be allowed.
            for (const StepSizeType& floor : {h-delta, h, h+delta, half+delta}) {
                generations = 0u;
                restarts = 0u;
                const TypedNativeParameterRestartPolicy<Raw> restart{1u,
                    [&](const StepSizeType& duration, bool may_shorten) -> std::optional<Plan> {
                        ++restarts;
                        ARIADNE_TESTING_EXPECT_EQUAL(may_shorten, static_cast<bool>(floor < h));
                        return Plan{may_shorten ? floor : duration, radius, 1u, false};
                    }};
                TypedNativeParameterStepTrial<Raw> trial{h, floor, true, 0u,
                    ParameterPartitionPolicy::STATIC, radius};
                trial.restart_policy = &restart;
                trial.maximum_temporal_retries = 1u;
                const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete);
                ARIADNE_TESTING_EXPECT_EQUAL(result.duration, floor < h ? floor : h);
                ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, floor < h ? 1u : 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(restarts, 1u);
            }
            // A callback cannot bypass the floor even when some shorter
            // duration would be legal.
            generations = 0u;
            restarts = 0u;
            const TypedNativeParameterRestartPolicy<Raw> illegal{1u,
                [&](const StepSizeType&, bool may_shorten) -> std::optional<Plan> {
                    ++restarts;
                    ARIADNE_TESTING_PROVE(may_shorten);
                    return Plan{half, radius, 1u, false};
                }};
            TypedNativeParameterStepTrial<Raw> trial{h, half+delta, true, 0u,
                ParameterPartitionPolicy::STATIC, radius};
            trial.restart_policy = &illegal;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete));
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);

            // A depleted temporal budget does not prevent retuning in place.
            generations = 0u;
            restarts = 0u;
            const TypedNativeParameterRestartPolicy<Raw> retune{1u,
                [&](const StepSizeType& duration, bool may_shorten) -> std::optional<Plan> {
                    ++restarts;
                    ARIADNE_TESTING_PROVE(!may_shorten);
                    return Plan{duration, radius, 1u, false};
                }};
            trial.maximum_temporal_retries = 0u;
            trial.restart_policy = &retune;
            const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete);
            ARIADNE_TESTING_EXPECT_EQUAL(result.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        };
        check(NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp)), FloatDP(0u, dp));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            check(ValidatedVectorMultivariateTaylorFunctionModelMP::identity(chart, TrivialSweeper<FloatMP>(precision)),
                FloatMP(0u, precision));
        }
    }

    //! \brief Retune or shorten an exhausted transaction without reusing its proofs.
    void test_common_completion_restart() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto limit = FloatDP(0.1875_x, dp);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        SizeType epoch = 0u;
        std::vector<std::pair<SizeType, SizeType>> slots;
        std::vector<ExactBoxType> observations;
        std::vector<StepSizeType> completions;
        const auto prepare = [&](const StepSizeType& duration, SizeType slot,
                                 const std::optional<NativeProposalFeedback>& feedback) -> std::optional<Candidate> {
            slots.emplace_back(epoch, slot);
            ARIADNE_TESTING_EXPECT_EQUAL(feedback.has_value(), slot != 0u);
            if (epoch == 1u && slot == 0u) return std::nullopt;
            return make_candidate(duration, chart);
        };
        const auto prove = [&](const Candidate& candidate, const ExactBoxType& leaf)
            -> std::optional<NativeParameterErrorProof<FloatDP>> {
            observations.push_back(leaf);
            const auto radius = certify_correction(candidate, leaf);
            if (!radius) return std::nullopt;
            return NativeParameterErrorProof<FloatDP>{*radius, {{{*radius}}, {*radius}}};
        };
        const auto assemble = [&](const Candidate& candidate, const auto& certificates) {
            const auto errors = covering_parameter_errors(certificates, [](const auto& proof) { return proof.errors; });
            auto endpoint = NativeParameterTestDPModel::identity(chart, sweeper);
            auto reach = embed(endpoint, ExactIntervalType(0u, candidate.duration));
            reach.model(0u).set_error(reach.model(0u).error() + FloatDPError(errors.reach[0u][0u]));
            endpoint.model(0u).set_error(endpoint.model(0u).error() + FloatDPError(errors.endpoint[0u]));
            List<ValidatedVectorMultivariateFunctionPatch> reaches;
            reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
            return NativeParameterStepMaps{std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint),
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u)};
        };
        const auto finish = [&](CompletedNativeParameterStep& tentative) {
            completions.push_back(tentative.step.time_step());
            return epoch == 2u;
        };
        const NativeParameterRestartPolicy restart{2u, [&](const StepSizeType& duration, bool)
            -> std::optional<NativeParameterRestartPlan> {
            ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
            ++epoch;
            return NativeParameterRestartPlan{epoch == 1u ? h : smaller, limit,
                epoch == 1u ? SizeType(2u) : SizeType(1u), true};
        }};
        NativeParameterStepTrial trial{h, floor_duration, true, 1u, ParameterPartitionPolicy::STATIC};
        trial.restart_policy = &restart;
        trial.maximum_temporal_retries = 1u;
        const auto accepted = certify_and_assemble_native_step(chart, std::nullopt, trial, prepare, prove, assemble, finish);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(epoch, 2u);
        ARIADNE_TESTING_REQUIRE(slots.size() == 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[0u].first, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[1u].second, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[2u].second, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[3u].second, 0u);
        ARIADNE_TESTING_REQUIRE(completions.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[1u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[2u], smaller);
        // Both long trials must certify from the original root, and the
        // shorter one must not inherit either tentative refined covering.
        ARIADNE_TESTING_REQUIRE(observations.size() == 7u);
        for (SizeType i : {0u, 3u, 6u})
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i], chart);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.5625_x, 0.5625_x}},
            accepted.step.endpoint_range(ExactBoxType{{0.5_x, 0.5_x}})));

        // A prescribed duration may restart in place but cannot shorten.
        epoch = 0u;
        trial.adaptive = false;
        const auto accept_retuned = [&](CompletedNativeParameterStep&) { return epoch == 1u; };
        const auto prescribed = certify_and_assemble_native_step(chart, std::nullopt, trial,
            prepare, prove, assemble, accept_retuned);
        ARIADNE_TESTING_EXPECT_EQUAL(prescribed.step.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(prescribed.temporal_retries, 0u);
        epoch = 0u;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_and_assemble_native_step(chart, std::nullopt, trial, prepare, prove, assemble, finish));

        // The restart budget is independent of the native proposal count.
        epoch = 0u;
        const NativeParameterRestartPolicy exhausted{0u, restart.restart};
        trial.restart_policy = &exhausted;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, std::nullopt, trial, prepare, prove, assemble, finish));
    }

    //! \brief Exercise the actual prepared controller/restart adapter with a
    //! conservative identity-flow certificate and explicit completion rejection.
    void test_prepared_coordinated_restart() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), smaller(0.125_x);
        const FloatDP root_radius(0.0625_x, dp), leaf_radius(0.03125_x, dp);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = NativeParameterTestDPModel::identity(chart, sweeper);
        const ValidatedVectorMultivariateFunctionPatch mapping(identity);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        std::vector<StepSizeType> generations;
        std::vector<ExactBoxType> proofs;
        const auto generate = [&](const FixedNumericalRequest& request) {
            generations.push_back(request.time_step());
            return std::optional(BoundingCandidate{request.time_step(), mapping});
        };
        const auto prove = [&](const BoundingCandidate&, const ExactBoxType& leaf)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            proofs.push_back(leaf);
            // The exact flow is the identity; both radii are sound
            // conservative certificates on their respective domains.
            const auto radius = definitely(leaf == chart) ? root_radius : leaf_radius;
            return NativeParameterErrorProof<SizeType>{0u, {{{radius}}, {radius}}};
        };
        const auto assemble = [&](const BoundingCandidate& candidate, const auto& covering) {
            const auto errors = covering_parameter_errors(covering, [](const auto& proof) { return proof.errors; });
            const NativeParameterAdditiveMaps maps{{embed(identity, ExactIntervalType(0u, candidate.time_step()))}, identity};
            return assemble_native_additive_maps(maps, errors, StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u));
        };
        AlternativeProducerFixture<BoundingCandidate, decltype(generate), decltype(prove), decltype(assemble)>
            solver(generate, prove, assemble, 1u);
        const auto baseline = solver.local_accuracy_settings()->step_maximum_error;
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto adaptive = ValidatedIntegrationRequest(field, chart, suggest(h));
        const auto prescribed = NumericalProducerTestAccess::fixed_request(adaptive);
        const PreparedNumericalStep fixed(prescribed);
        const PreparedNumericalStep variable(adaptive);
        CoordinatedAccuracyConfiguration settings{{}, 1u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.125_x, dp), 1u, false, std::nullopt, false}};
        const CoordinatedAccuracyHistory history;
        CoordinatedAccuracyAttemptReport attempt;
        CoordinatedAccuracyCandidate coordinated{settings, history, attempt};
        SizeType completions = 0u;
        const auto reject_once = [&](ValidatedIntegrationStep& tentative) {
            ++completions;
            ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
            ARIADNE_TESTING_REQUIRE(attempt.local->endpoint.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(attempt.local->endpoint[0u], root_radius);
            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
            ARIADNE_TESTING_PROVE(!attempt.accepted);
            if (completions == 1u) {
                attempt.reach_input_approximation_errors.push_back(root_radius);
                throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, 0u);
            }
            ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->maximum_depth(), 0u);
            return true;
        };
        const auto retained = NumericalProducerTestAccess::accept_prepared(solver, fixed, reject_once, {}, &coordinated);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
        ARIADNE_TESTING_REQUIRE(generations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[1u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 2u);
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(attempt.rejected_steps[0u].retry == CoordinatedAccuracyRetry::LocalRetuning);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].next_cap, h);
        ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
        ARIADNE_TESTING_REQUIRE(attempt.local->proposal.step_maximum_error.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*attempt.local->proposal.step_maximum_error, dp), root_radius);
        ARIADNE_TESTING_PROVE(!history.local.has_value());
        ARIADNE_TESTING_PROVE(!attempt.accepted);
        ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.5_x, dp), retained.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0.5_x, dp)})[0u]));

        // Without local retuning, the same common boundary may shorten an
        // adaptive step. A prescribed step or an exhausted counter may not.
        settings.local->retry_limit = 0u;
        attempt = CoordinatedAccuracyAttemptReport{};
        generations.clear();
        proofs.clear();
        completions = 0u;
        const auto reduced = NumericalProducerTestAccess::accept_prepared(solver, variable, reject_once, {}, &coordinated);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), smaller);
        ARIADNE_TESTING_REQUIRE(generations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[1u], smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 2u);
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(attempt.rejected_steps[0u].retry == CoordinatedAccuracyRetry::ShorterDuration);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].next_cap, smaller);
        const auto reject = [](ValidatedIntegrationStep&) -> bool {
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, 0u);
        };
        attempt = CoordinatedAccuracyAttemptReport{};
        ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
            NumericalProducerTestAccess::accept_prepared(solver, fixed, reject, {}, &coordinated));
        ARIADNE_TESTING_PROVE(attempt.rejected_steps.empty());
        attempt = CoordinatedAccuracyAttemptReport{};
        settings.retry_limit = 2u; // the producer has only one temporal retry
        ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
            NumericalProducerTestAccess::accept_prepared(solver, variable, reject, {}, &coordinated));
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(!attempt.accepted);

        // A coarsened covering can fail the completion allowance while
        // its original children fit. Restore them before spending a retry.
        const auto inherited = ParameterPartition(chart).certify(mapping, 1u,
            [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
            ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_REQUIRE(inherited.has_value());
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        const PreparedNumericalStep partitioned(prescribed, chart, inherited, mapping);
        settings.local->retry_limit = 1u;
        attempt = CoordinatedAccuracyAttemptReport{};
        generations.clear();
        proofs.clear();
        std::vector<SizeType> depths;
        const auto budget_finish = [&](ValidatedIntegrationStep& tentative) {
            ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
            depths.push_back(tentative.parameter_partition()->maximum_depth());
            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
            ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
            if (attempt.local->endpoint[0u] > leaf_radius) {
                attempt.reach_input_approximation_errors.push_back(root_radius);
                throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, 0u);
            }
            return true;
        };
        const auto restored = NumericalProducerTestAccess::accept_prepared(solver, partitioned, budget_finish, {}, &coordinated);
        ARIADNE_TESTING_EXPECT_EQUAL(restored.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 3u);
        ARIADNE_TESTING_REQUIRE(depths.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(depths[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(depths[1u], 1u);
        ARIADNE_TESTING_REQUIRE(restored.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(restored.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.local->endpoint[0u], leaf_radius);
        ARIADNE_TESTING_PROVE(attempt.rejected_steps.empty());
        ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
        ARIADNE_TESTING_PROVE(!attempt.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(solver.local_accuracy_settings()->step_maximum_error.value(), dp), FloatDP(baseline.value(), dp));
    }

    //! \brief Directional completion uses the same ordinary dispatch for native producers.
    void test_native_directional_completion() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-1, 1}};
        const StepSizeType h(0.125_x), start(0.5_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        solver.set_directional_directions(Matrix<NativeParameterTestDPBounds>(1u, 1u, NativeParameterTestDPBounds(1u, dp)));
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* step : {&first, &second}) {
            ARIADNE_TESTING_REQUIRE(step->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step->parameter_partition()->domain(), initial);
            const auto& rows = step->directional_continuations();
            ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
            const auto& row = rows.front();
            ARIADNE_TESTING_EXPECT_EQUAL(row.evolve_model.domain(), step->evolve_model().domain());
            ARIADNE_TESTING_REQUIRE(row.reach_models.size() == step->reach_models().size());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample, row.evolve_model(Vector<NativeParameterTestDPBounds>{sample})));
                ARIADNE_TESTING_PROVE(refines(sample,
                    row.reach_models[0u](Vector<NativeParameterTestDPBounds>{sample, NativeParameterTestDPBounds(hlf(h), dp)})));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
    }

    //! \brief The prepared local equation and original carried chart need not coincide.
    void test_prepared_numerical_coordinates() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType native_box{{-1, 1}};
        const UpperBoxType bound{{-2, 2}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p + p + q}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const ValidatedIntegrationRequest numerical(field, native_box, h, bound);

        // A geometry-only fixture for an already partitioned predecessor.
        // The real posterior producer must prove every leaf afresh.
        const auto inherited = ParameterPartition(chart).certify(mapping, 1u,
            [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
            ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_REQUIRE(inherited.has_value());
        const auto leaves = inherited->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
        const PreparedNumericalStep prepared(numerical, chart, inherited, mapping);
        ARIADNE_TESTING_PROVE(!numerical.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_PROVE(!numerical.has_initial_mapping());
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
        SizeType completions = 0u;
        const auto result = NumericalProducerTestAccess::accept_prepared(solver, prepared,
            [&](ValidatedIntegrationStep& tentative) {
                ++completions;
                ARIADNE_TESTING_EXPECT_EQUAL(tentative.evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->maximum_depth(), 1u);
                return true;
            });
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        const auto accepted_leaves = result.parameter_partition()->subdomains();
        ARIADNE_TESTING_REQUIRE(accepted_leaves.size() == leaves.size());
        for (SizeType i = 0u; i != leaves.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(accepted_leaves[i], leaves[i]);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_parameter_domain(0u), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
        for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            for (const NativeParameterTestDPBounds& b : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                const auto expected = a + a + b;
                ARIADNE_TESTING_PROVE(refines(expected, result.evolve_model()(Vector<NativeParameterTestDPBounds>{a, b})[0u]));
                ARIADNE_TESTING_PROVE(refines(expected, result.reach_models()[0u](Vector<NativeParameterTestDPBounds>{a, b, NativeParameterTestDPBounds(hlf(h), dp)})[0u]));
            }
        }

        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            NumericalProducerTestAccess::accept_prepared(solver, prepared,
                [](ValidatedIntegrationStep&) { return false; }));
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            (PreparedNumericalStep(numerical, native_box, inherited, mapping)));

        // A successful numerical proof does not authorize completion to
        // discard the original axes and publish the local rectangle.
        const auto rectangular = solver.step(numerical);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            NumericalProducerTestAccess::accept_prepared(solver, prepared,
                [&](ValidatedIntegrationStep& tentative) {
                    tentative = rectangular;
                    return true;
                }));
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
    }

    //! \brief Physical error completion consumes only the accepted fresh evidence.
    //! \brief The common controller consumes final covering evidence, not carried errors.
    //! \brief Every permanent equation producer honors the same immutable tolerance contract.
    void test_common_producer_retuning_contract() {
        using namespace IntegrationDetail;
        const StepMaximumError tolerance(0.125);
        const FloatDP target(0.0009765625_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator series(tolerance, exact, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        TaylorSeriesBounderIntegrator bounder(tolerance, exact, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(tolerance, exact,
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumSpacialOrder(2u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(tolerance, exact, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded_picard(tolerance, Order(4u));
        PosteriorTaylorIntegrator posterior(tolerance, SpacialOrder(2u), TemporalOrder(2u));
        ExponentialSeriesIntegrator exponential(tolerance, SpacialOrder(4u));
        for (const IntegratorBase* solver : std::vector<const IntegratorBase*>{
                 &series, &bounder, &graded, &picard, &graded_picard, &posterior, &exponential}) {
            const auto before = solver->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(before && before->step_maximum_error);
            const auto original = NumericalProducerTestAccess::producer(*solver);
            ARIADNE_TESTING_REQUIRE(original != nullptr);
            ARIADNE_TESTING_REQUIRE(original->maximum_error().has_value());
            const auto original_limit = *original->maximum_error();
            ARIADNE_TESTING_EXPECT_EQUAL(original_limit, FloatDP(0.125_x, dp));
            LocalAccuracyProposal proposal;
            proposal.step_maximum_error = ExactDouble(target.get_d());
            const auto trial = solver->with_local_accuracy(proposal);
            const auto after = trial->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(after && after->step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*after->step_maximum_error, dp), target);
            const auto producer = NumericalProducerTestAccess::producer(*trial);
            ARIADNE_TESTING_REQUIRE(producer != nullptr && producer->maximum_error().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(*producer->maximum_error(), target);
            ARIADNE_TESTING_EXPECT_EQUAL(producer->minimum_duration(), original->minimum_duration());
            ARIADNE_TESTING_PROVE(producer->maximum_temporal_retries() == original->maximum_temporal_retries());
            ARIADNE_TESTING_EXPECT_EQUAL(producer->strict_maximum_error(), original->strict_maximum_error());
            ARIADNE_TESTING_PROVE(after->sweeper.hard_degree_cap() == before->sweeper.hard_degree_cap());
            ARIADNE_TESTING_PROVE(after->sweeper.absolute_sweep_threshold().has_value() ==
                                  before->sweeper.absolute_sweep_threshold().has_value());
            ARIADNE_TESTING_PROVE(after->sweeper.ordinary_sweep_budget().has_value() ==
                                  before->sweeper.ordinary_sweep_budget().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*solver->local_accuracy_settings()->step_maximum_error, dp), original_limit);
        }
        // Fixed arithmetic policies may not be silently replaced by the
        // local controller, even though their scalar tolerance is retunable.
        for (const IntegratorBase* solver : std::vector<const IntegratorBase*>{&posterior, &exponential}) {
            LocalAccuracyProposal unsupported;
            unsupported.absolute_sweep_threshold = target;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->with_local_accuracy(unsupported));
            unsupported.absolute_sweep_threshold.reset();
            unsupported.ordinary_sweep_budget = target;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->with_local_accuracy(unsupported));
        }
    }

    void test_prepared_local_accuracy_controller() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        auto polynomial = NativeParameterTestDPModel::identity(chart, sweeper);
        const FloatDP radius(0.03125_x, dp), limit(0.0009765625_x, dp), zero(0u, dp);
        const SymbolicRemainderPolicy policy(16u);
        const SymbolicTaylorState symbolic(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero),
                Matrix<FloatDP>(1u, 1u, radius), Vector<FloatDP>(1u, zero)), policy);
        polynomial.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(polynomial);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, Real(1))});
        const StepSizeType h(0.03125_x), maximum(0.125_x);
        const CoordinatedAccuracyConfiguration settings{{}, 0u, false,
            CoordinatedDurationConfiguration{h, 4u},
            CoordinatedLocalAccuracyConfiguration{limit, 0u, true, std::nullopt, false}};
        for (const bool affine : {false, true}) {
            for (const bool joint : {false, true}) {
                TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
                if (affine)
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-5));
                if (joint) solver.set_remainder_policy(policy);
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.step_maximum_error();
                CoordinatedAccuracyController controller(settings);
                const auto first = controller.step(solver, joint
                    ? ValidatedIntegrationRequest(field, symbolic, suggest(maximum), StepSizeType(0u))
                    : ValidatedIntegrationRequest(field, mapping, suggest(maximum)));
                const auto check = [&](const ValidatedIntegrationStep& accepted, const StepSizeType& elapsed) {
                    const auto& report = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.requested_duration.value(), maximum);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.dispatched_duration.value(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.local_duration.value(), accepted.time_step());
                    ARIADNE_TESTING_REQUIRE(report.local.has_value());
                    ARIADNE_TESTING_PROVE(report.local->proposal.step_maximum_error.has_value());
                    ARIADNE_TESTING_REQUIRE(!report.local->reaches.empty());
                    ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 1u);
                    for (const auto& slab : report.local->reaches) {
                        ARIADNE_TESTING_REQUIRE(slab.size() == 1u);
                        ARIADNE_TESTING_PROVE(slab[0u] <= limit);
                    }
                    ARIADNE_TESTING_PROVE(report.local->endpoint[0u] <= limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.has_affine_continuation(), affine);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.symbolic_continuation() != nullptr, joint);
                    ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_PROVE(native_test_error(accepted.evolve_model()) >= radius);
                    for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                        const auto value = accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(elapsed, dp) - NativeParameterTestDPBounds(radius), value));
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(elapsed, dp) + NativeParameterTestDPBounds(radius), value));
                    }
                };
                check(first, h);
                const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(maximum)));
                check(second, h + h);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(solver.step_maximum_error(), baseline);
                const auto leaves = first.parameter_partition()->subdomains();
                const auto continued = second.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(leaves.size() == continued.size());
                for (SizeType i = 0u; i != leaves.size(); ++i)
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[i], continued[i]);
            }
        }
    }

    //! \brief Distinguish an unavailable global candidate from a leaf failure.
    //! \details The preparation failure is an explicit test fixture, not a
    //! proposed numerical splitting criterion. The subsequent proof uses
    //! the actual correction theorem from the shared regression.
    void test_inconclusive_preparation() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(1u), next(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto seed = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{smaller, floor_duration, false, 1u},
            [&](const StepSizeType& h) { return make_candidate(h, chart); }, certify_correction);
        std::vector<StepSizeType> preparations;
        std::vector<StepSizeType> proofs;
        const auto prepare = [&](const StepSizeType& h) -> std::optional<Candidate> {
            preparations.push_back(h);
            if (h == requested) return std::nullopt;
            return make_candidate(h, chart);
        };
        const auto prove = [&](const Candidate& candidate, const ExactBoxType& leaf) {
            proofs.push_back(candidate.duration);
            return certify_correction(candidate, leaf);
        };
        const auto accepted = certify_native_parameter_step(chart, seed.partition,
            NativeParameterStepTrial{requested, floor_duration, true, 1u}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, next);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(seed.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(preparations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations[0u], requested);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations[1u], next);
        ARIADNE_TESTING_REQUIRE(proofs.size() == 3u);
        for (const auto& h : proofs) ARIADNE_TESTING_EXPECT_EQUAL(h, next);

        preparations.clear();
        proofs.clear();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, seed.partition,
                (NativeParameterStepTrial{requested, floor_duration, false, 1u}), prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(preparations.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 0u);
        preparations.clear();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, seed.partition,
                (NativeParameterStepTrial{requested, requested, true, 1u}), prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(preparations.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 0u);

        const auto broken = [](const StepSizeType&) -> std::optional<Candidate> {
            throw std::invalid_argument("Unexpected preparation failure");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, seed.partition,
                (NativeParameterStepTrial{requested, floor_duration, true, 1u}), broken, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(seed.partition.maximum_depth(), 0u);
    }

    //! \brief Exercise the same covering, proposal feedback and restart driver in MP.
    void test_mp_native_trial_feedback_restart() {
        using namespace Ariadne::IntegrationDetail;
        using Feedback = TypedNativeProposalFeedback<FloatMP>;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using Plan = TypedNativeParameterRestartPlan<FloatMP>;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP base(0.125_x, precision), tiny(0x1p-70_x, precision);
            const auto limit = add(up, base, tiny);
            const auto above = add(up, limit, tiny);
            SizeType epoch = 0u, generations = 0u, proofs = 0u, completions = 0u;
            const auto prepare = [&](const StepSizeType& duration, SizeType slot,
                                     const std::optional<Feedback>& feedback) {
                ++generations;
                ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                ARIADNE_TESTING_EXPECT_EQUAL(feedback.has_value(), slot != 0u);
                if (slot != 0u) {
                    ARIADNE_TESTING_REQUIRE(feedback.has_value());
                    ARIADNE_TESTING_PROVE(feedback->generated);
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_status.value(), NativeParameterProofStatus::AboveTolerance);
                    ARIADNE_TESTING_REQUIRE(feedback->root_errors.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u], above);
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u].precision(), precision);
                }
                const auto mapping = ValidatedVectorMultivariateTaylorFunctionModelMP::identity(
                    chart, TrivialSweeper<FloatMP>(precision));
                return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(mapping)};
            };
            const auto prove = [&](const BoundingCandidate&, const ExactBoxType& leaf) -> std::optional<Proof> {
                ++proofs;
                ARIADNE_TESTING_EXPECT_EQUAL(leaf, chart);
                const auto radius = (generations % 2u == 1u) ? above : limit;
                return Proof{radius, {{{radius}}, {radius}}};
            };
            const auto complete = [&](const auto& certified) {
                ++completions;
                ARIADNE_TESTING_REQUIRE(certified.certificates.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(certified.certificates[0u].evidence.errors.endpoint[0u], limit);
                return epoch == 1u;
            };
            const TypedNativeParameterRestartPolicy<FloatMP> restart{1u,
                [&](const StepSizeType& duration, bool may_shorten) -> std::optional<Plan> {
                    ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                    ARIADNE_TESTING_PROVE(!may_shorten);
                    ++epoch;
                    // At equality this new strict limit still rejects the
                    // first proposal, but accepts the second one.
                    return Plan{h, above, 2u, true};
                }};
            TypedNativeParameterStepTrial<FloatMP> trial{h, floor_duration, false, 0u,
                ParameterPartitionPolicy::STATIC, limit};
            trial.candidate_count = 2u;
            trial.restart_policy = &restart;
            const auto accepted = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.proof_counts.above_tolerance, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.proof_counts.inconclusive, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 4u);
            ARIADNE_TESTING_EXPECT_EQUAL(proofs, 4u);
            ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(epoch, 1u);
            const auto radii = covering_parameter_errors(accepted.certificates,
                [](const Proof& proof) { return proof.errors; });
            ARIADNE_TESTING_EXPECT_EQUAL(radii.endpoint[0u], limit);
            ARIADNE_TESTING_EXPECT_EQUAL(radii.endpoint[0u].precision(), precision);
        }
    }

    //! \brief A retry must retain the actual MP precision even without a budget.
    void test_mp_native_transaction_precision() {
        using namespace Ariadne::IntegrationDetail;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using Plan = TypedNativeParameterRestartPlan<FloatMP>;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        const FloatMP radius(0.125_x, MultiplePrecision(128_bits));
        const FloatMP other(0.125_x, MultiplePrecision(256_bits));
        SizeType generations = 0u;
        const auto prepare = [&](const StepSizeType& duration, SizeType) {
            ++generations;
            const auto mapping = ValidatedVectorMultivariateTaylorFunctionModelMP::identity(
                chart, TrivialSweeper<FloatMP>(radius.precision()));
            return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(mapping)};
        };
        const auto prove = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            return Proof{radius, {{{radius}}, {radius}}};
        };
        const auto reject = [](const auto&) { return false; };
        TypedNativeParameterStepTrial<FloatMP> trial{h, floor_duration, false, 0u,
            ParameterPartitionPolicy::STATIC, radius};
        const TypedNativeParameterRestartPolicy<FloatMP> mismatched{1u,
            [&](const StepSizeType&, bool) -> std::optional<Plan> {
                return Plan{h, other, 1u, false};
            }};
        trial.restart_policy = &mismatched;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);

        // A missing initial tolerance must not leave the restart unbound.
        // Selection is explicit before generation, not inferred from proof.
        generations = 0u;
        trial.maximum_error.reset();
        trial.selected_precision = radius.precision();
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);

        // Removing the tolerance does not allow the next proof to change bits.
        const TypedNativeParameterRestartPolicy<FloatMP> remove_limit{1u,
            [&](const StepSizeType&, bool) -> std::optional<Plan> {
                return Plan{h, std::nullopt, 1u, false};
            }};
        trial.restart_policy = &remove_limit;
        trial.maximum_error = radius;
        generations = 0u;
        const auto change_proof = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            const auto& error = generations == 1u ? radius : other;
            return Proof{error, {{{error}}, {error}}};
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, change_proof, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);

        // A rejected covering may expose another proposal, but not another
        // precision, even if neither proposal has an accuracy limit.
        trial.restart_policy = nullptr;
        trial.maximum_error.reset();
        trial.candidate_count = 2u;
        generations = 0u;
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, change_proof, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);

        // Carried arithmetic evidence is not charged to the local budget,
        // but must use the same arithmetic as the local certificate.
        trial.candidate_count = 1u;
        const auto mixed = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            Proof proof{radius, {{{radius}}, {radius}}};
            proof.carried_errors = TypedNativeParameterErrorEnvelope<FloatMP>{{{other}}, {other}};
            return proof;
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, mixed));
    }

    //! \brief Select native precision even if the first proposal has no proof.
    void test_mp_precision_before_generation() {
        using namespace Ariadne::IntegrationDetail;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        const MultiplePrecision selected(128_bits), other_precision(256_bits);
        const FloatMP radius(0.125_x, selected);
        const auto mapping = MPModel::identity(chart, TrivialSweeper<FloatMP>(selected));
        const auto other_mapping = MPModel::identity(chart, TrivialSweeper<FloatMP>(other_precision));
        SizeType generations = 0u, proofs = 0u;
        const auto prepare = [&](const StepSizeType& duration, SizeType slot) {
            ++generations;
            return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(
                slot == 0u ? mapping : other_mapping)};
        };
        const auto prove = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            ++proofs;
            return std::nullopt;
        };
        TypedNativeParameterStepTrial<FloatMP> trial{h, floor_duration, false, 0u,
            ParameterPartitionPolicy::STATIC};
        trial.candidate_count = 2u;
        // An unconfigured MP transaction is invalid even before a generator
        // or a proof (possibly inconclusive) has run.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 0u);
        trial.selected_precision = selected;
        trial.maximum_error = FloatMP(0.125_x, other_precision);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 0u);
        trial.maximum_error.reset();
        // An inconclusive proof cannot authorize changing the candidate's
        // arithmetic; reject the second candidate before scoring its chart.
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);

        // A selected but untoleranced trial can still certify a native step.
        trial.candidate_count = 1u;
        const auto certify = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            return Proof{radius, {{{radius}}, {radius}}};
        };
        const auto accepted = certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates[0u].evidence.errors.endpoint[0u].precision(), selected);
    }

    //! \brief Erase the method evidence but not the native error arithmetic.
    void test_mp_numerical_producer_erasure() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using Feedback = TypedNativeProposalFeedback<FloatMP>;
        using Points = TypedNativeParameterAdditiveMaps<MPModel>;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h)));
        struct NativeCandidate {
            StepSizeType duration;
            ValidatedVectorMultivariateFunctionPatch mapping;
            Points points;
            FloatMP radius;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto endpoint = MPModel::identity(chart, sweeper);
            const auto reach = embed(endpoint, ExactIntervalType(0u, h));
            const FloatMP base(0.125_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const auto limit = add(up, base, delta);
            const auto above = add(up, limit, delta);
            SizeType generations = 0u, proofs = 0u, assemblies = 0u;
            const auto generate = [&](const FixedNumericalRequest& fixed, SizeType slot,
                                      const std::optional<Feedback>& feedback) -> std::optional<NativeCandidate> {
                ++generations;
                ARIADNE_TESTING_EXPECT_EQUAL(fixed.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(feedback.has_value(), slot != 0u);
                if (slot != 0u) {
                    ARIADNE_TESTING_REQUIRE(feedback.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_status.value(), NativeParameterProofStatus::AboveTolerance);
                    ARIADNE_TESTING_REQUIRE(feedback->root_errors.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u], above);
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u].precision(), precision);
                }
                return NativeCandidate{fixed.time_step(), ValidatedVectorMultivariateFunctionPatch(endpoint),
                    Points{{reach}, endpoint}, slot == 0u ? above : limit};
            };
            const auto certify = [&](const NativeCandidate& candidate, const ExactBoxType& leaf) -> std::optional<Proof> {
                ++proofs;
                ARIADNE_TESTING_EXPECT_EQUAL(leaf, chart);
                const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{candidate.radius}}, {candidate.radius}};
                const auto errors = typed_native_additive_error_envelope(candidate.points, correction);
                if (!errors) return std::nullopt;
                return Proof{candidate.radius, *errors, *errors};
            };
            const auto assemble = [&](const NativeCandidate& candidate,
                                      const std::vector<NativeParameterLeafCertificate<Proof>>& covering) {
                ++assemblies;
                ARIADNE_TESTING_REQUIRE(covering.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(covering[0u].evidence.native, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(covering[0u].evidence.errors.endpoint[0u], limit);
                ARIADNE_TESTING_REQUIRE(covering[0u].evidence.carried_errors.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(covering[0u].evidence.carried_errors->endpoint[0u], limit);
                const auto correction = covering_parameter_errors(covering, [](const Proof& proof) {
                    return TypedNativeParameterErrorEnvelope<FloatMP>{{{proof.native}}, {proof.native}};
                });
                return assemble_typed_native_additive_maps(candidate.points, correction,
                    StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            };
            auto producer = make_numerical_producer<NativeCandidate, FloatMP, FloatMP>(
                floor_duration, limit, SizeType(0u), generate, certify, assemble, 2u);
            const auto prepare = [&](const StepSizeType& duration, SizeType slot, const std::optional<Feedback>& feedback) {
                ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                return NumericalCandidateHandle{producer->generate(FixedNumericalRequest(request), slot, feedback)};
            };
            const auto prove = [&](const NumericalCandidateHandle& candidate, const ExactBoxType& leaf) {
                return producer->certify(*candidate.value, leaf);
            };
            TypedNativeParameterStepTrial<FloatMP> trial{h, producer->minimum_duration(), false, 0u,
                ParameterPartitionPolicy::STATIC, producer->maximum_error(), producer->maximum_temporal_retries(),
                producer->candidate_count(), producer->strict_maximum_error()};
            const auto accepted = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.proof_counts.above_tolerance, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(proofs, 2u);
            const auto maps = producer->assemble(*accepted.candidate.value, accepted.certificates);
            ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
            const auto* native = dynamic_cast<const MPModel*>(maps.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
            using B = FloatMPBounds;
            const B sample(0.1875_x, precision);
            ARIADNE_TESTING_PROVE(refines(sample, maps.endpoint(Vector<B>{sample})[0u]));
            ARIADNE_TESTING_EXPECT_EQUAL(endpoint.model(0u).error().raw(), FloatMP(0u, precision));
        }
    }

    //! \brief No implicit adaptive backend call or exhausted retry can publish a partition.
    void test_native_error_proof_status() {
        using namespace IntegrationDetail;
        using Proof = NativeParameterErrorProof<int>;
        const FloatDP limit(0.125_x, dp);
        const std::optional<Proof> absent;
        const std::optional<Proof> at_limit(Proof{0, {{{limit}, {limit}}, {limit}}});
        const std::optional<Proof> endpoint_above(Proof{0, {{{limit}, {limit}}, {FloatDP(0.25_x, dp)}}});
        const std::optional<Proof> reach_above(Proof{0, {{{limit}, {FloatDP(0.25_x, dp)}}, {limit}}});
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(absent, limit) == NativeParameterProofStatus::Inconclusive);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(at_limit, limit) == NativeParameterProofStatus::Certified);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(at_limit, limit, true) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(at_limit, std::nullopt, true) == NativeParameterProofStatus::Certified);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(endpoint_above, limit) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(reach_above, limit) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(endpoint_above, std::nullopt) == NativeParameterProofStatus::Certified);
        const std::optional<Proof> malformed(Proof{0, {{{limit}}, {FloatDP(-0.125_x, dp)}}});
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, native_parameter_proof_status(malformed, limit));
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(endpoint_above->errors, std::nullopt, true));
        const std::optional<FloatDP> no_limit;
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(endpoint_above->errors, no_limit));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, native_parameter_errors_fit(malformed->errors, std::nullopt));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, native_parameter_errors_fit(malformed->errors, no_limit));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_parameter_errors_fit(at_limit->errors, FloatDP(-0.125_x, dp)));
    }

    //! \brief Select sufficient numerical evidence before changing geometry or duration.
    void test_budget_aware_certificate_selection() {
        using namespace IntegrationDetail;
        using Proof = NativeParameterErrorProof<int>;
        const FloatDP radius(0.125_x, dp), large(0.25_x, dp), small(0.0625_x, dp);
        const std::optional<FloatDP> limit(radius);
        const std::optional<Proof> preferred(Proof{1, {{{radius}}, {radius}}});
        const std::optional<Proof> tighter(Proof{2, {{{small}}, {small}}});
        const std::optional<Proof> too_wide(Proof{3, {{{large}}, {radius}}});
        SizeType fallback_calls = 0u;
        const auto fallback = [&]() { ++fallback_calls; return tighter; };
        const auto fitting = prefer_native_parameter_proof(preferred, fallback, limit, false);
        ARIADNE_TESTING_REQUIRE(fitting.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(fitting->native, 1);
        ARIADNE_TESTING_EXPECT_EQUAL(fallback_calls, 0u);
        const auto strict = prefer_native_parameter_proof(preferred, fallback, limit, true);
        ARIADNE_TESTING_REQUIRE(strict.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(strict->native, 2);
        const auto recovered = prefer_native_parameter_proof(too_wide, fallback, limit, false);
        ARIADNE_TESTING_REQUIRE(recovered.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(recovered->native, 2);
        const auto retained = prefer_native_parameter_proof(too_wide,
            []() -> std::optional<Proof> { return std::nullopt; }, limit, false);
        ARIADNE_TESTING_REQUIRE(retained.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(retained->native, 3);
        const auto absent = prefer_native_parameter_proof(std::optional<Proof>{}, fallback, limit, false);
        ARIADNE_TESTING_REQUIRE(absent.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(absent->native, 2);
        ARIADNE_TESTING_EXPECT_EQUAL(fallback_calls, 3u);

        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.5_x);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        const auto certify = [&](const Candidate&, const ExactBoxType& domain,
                                 const std::optional<FloatDP>& active_limit, bool active_strict) {
            ARIADNE_TESTING_PROVE(definitely(domain == chart));
            ARIADNE_TESTING_REQUIRE(active_limit.has_value());
            ARIADNE_TESTING_PROVE(*active_limit == radius);
            ARIADNE_TESTING_PROVE(active_strict);
            return prefer_native_parameter_proof(preferred, fallback, active_limit, active_strict);
        };
        NativeParameterStepTrial trial{h, h, false, 0u};
        trial.maximum_error = limit;
        trial.strict_maximum_error = true;
        const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(result.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, 0u);
        ARIADNE_TESTING_REQUIRE(result.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.certificates.front().evidence.native, 2);
        ARIADNE_TESTING_EXPECT_EQUAL(fallback_calls, 4u);
    }

    void test_failure_contract() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x);
        const ParameterPartition inherited(chart);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        const auto shortened = [&](const StepSizeType&) { return make_candidate(smaller, chart); };
        SizeType proof_calls = 0u;
        const auto proof = [&](const Candidate& candidate, const ExactBoxType& leaf_domain) {
            ++proof_calls;
            return certify_correction(candidate, leaf_domain);
        };
        const NativeParameterStepTrial adaptive{requested, requested, true, 0u};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, inherited, adaptive, shortened, proof));
        ARIADNE_TESTING_EXPECT_EQUAL(proof_calls, 0u);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, inherited, adaptive, prepare, proof));
        ARIADNE_TESTING_EXPECT_EQUAL(proof_calls, 1u);
        const auto broken_proof = [](const Candidate&, const ExactBoxType&) -> std::optional<FloatDP> {
            throw std::runtime_error("Unexpected certificate failure");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            certify_native_parameter_step(chart, inherited, adaptive, prepare, broken_proof));
        ARIADNE_TESTING_EXPECT_EQUAL(inherited.maximum_depth(), 0u);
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
            std::cerr << "--case requires an exact step orchestration test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_step_orchestration"
        : "test_step_orchestration." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define STEP_ORCHESTRATION_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestStepOrchestration, method);    \
        ++registered;                                                            \
    }
#include "step_orchestration_cases.inc"
#undef STEP_ORCHESTRATION_CASE
    if (registered == 0u) {
        std::cerr << "Unknown step orchestration test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
