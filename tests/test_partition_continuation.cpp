/***************************************************************************
 *            tests/test_partition_continuation.cpp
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

/** @file tests/test_partition_continuation.cpp
 *  @brief Bounded partition geometry, recertification and covering regressions.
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

class TestPartitionContinuation : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Transfer the original Evolution bound subdivision into the
    //! actual bounded base, with no numerical proof supplied by the test.
    void test_bounded_base_partition() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{zero, x * sqr(1 - x)});
        const ExactBoxType initial{{0.0_x, 1.0_x}, {-0.25_x, 0.25_x}}, parameters(0u);
        const StepSizeType requested(0.375_x), start(0u);
        const EulerBounder native;
        const auto halves = initial.split(0u);
        // A triangular polynomial field: x is constant and y is affine
        // in time. Interval evaluation of (1-x)^2-2*x*(1-x) gives
        // [-2,1] on the root and magnitude at most 1 on each half.
        // Thus the native Lipschitz limit discriminates at h=3/8;
        // the wider x axis is also the identity partition's split axis.
        // Both half-boxes must still pass the actual Euler swept proof.
        ARIADNE_TESTING_PROVE(!native.try_compute_fixed(field, initial, start, parameters, false, requested));
        const auto left = native.try_compute_fixed(field, halves.first, start, parameters, false, requested);
        const auto right = native.try_compute_fixed(field, halves.second, start, parameters, false, requested);
        ARIADNE_TESTING_REQUIRE(left.has_value());
        ARIADNE_TESTING_REQUIRE(right.has_value());
        const auto expected = hull(*left, *right);

        // Use the ordinary no-local-tolerance constructor to isolate the
        // bounding condition from the independent native SERIES remainder.
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(3u));
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::AffineStepProfile;
        using IntegrationDetail::ScopedAffineStepProfile;
        const auto count = [](const AffineStepProfile& profile, AffineProfileEvent event) {
            return profile.events[static_cast<std::size_t>(event)];
        };
        AffineStepProfile ordinary_profile;
        const auto ordinary = [&] {
            const ScopedAffineStepProfile scope(&ordinary_profile);
            return solver.flow_bounds(field, initial, suggest(requested));
        }();
        ARIADNE_TESTING_PROVE(ordinary.first < requested);
        // This triangular field has native Lipschitz cap 1/4.
        ARIADNE_TESTING_EXPECT_EQUAL(ordinary.first, StepSizeType(0.25_x));
        ARIADNE_TESTING_EXPECT_EQUAL(count(ordinary_profile, AffineProfileEvent::BoundedBoundCalls), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(ordinary_profile, AffineProfileEvent::BoundedBoundReduced), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(ordinary_profile, AffineProfileEvent::EulerAdaptiveLipschitzReduced), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.bounding_partition_depth(), 0u);
        solver.set_bounding_partition_depth(1u);
        AffineStepProfile split_profile;
        const auto split = [&] {
            const ScopedAffineStepProfile scope(&split_profile);
            return solver.flow_bounds(field, initial, suggest(requested));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(split.first, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringRootRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringRegionCalls), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringFallback), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringBaselineAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringAscentAttempt), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringAscentAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringBudgetReached), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::BoundedBoundReduced), 0u);
        ARIADNE_TESTING_PROVE(refines(expected, split.second));
        ARIADNE_TESTING_PROVE(refines(split.second, expected));
        // The common timed/affine path obtains the same configured bounder.
        const auto configured = solver.affine_bounder().try_compute_fixed(
            field, initial, start, parameters, false, requested);
        ARIADNE_TESTING_REQUIRE(configured.has_value());
        ARIADNE_TESTING_PROVE(refines(expected, *configured));
        ARIADNE_TESTING_PROVE(refines(*configured, expected));

        // Actual native step() uses the transferred operation and returns
        // one global flow, not two local integrations.
        const auto step = solver.step(ValidatedIntegrationRequest(field, initial, suggest(requested)));
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            for (const NativeParameterTestDPBounds& y : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                const NativeParameterTestDPBounds exact = y + NativeParameterTestDPBounds(requested, dp) * sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample);
                const auto endpoint = step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
                ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
                ARIADNE_TESTING_PROVE(refines(exact, endpoint[1u]));
            }
        }

        // Full fixed parameter and time domains survive subdivision.
        const auto xt = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
        const auto zt = EffectiveScalarMultivariateFunction::constant(4u, Real(0));
        const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{zt, xt * sqr(1 - xt)});
        const ExactBoxType A{{-0.125_x, 0.125_x}};
        const StepSizeType clock(0.25_x);
        const auto timed_split = solver.flow_bounds(timed, initial, clock, A, suggest(requested));
        ARIADNE_TESTING_EXPECT_EQUAL(timed_split.first, requested);
        ARIADNE_TESTING_PROVE(refines(expected, timed_split.second));
        ARIADNE_TESTING_PROVE(refines(timed_split.second, expected));

        // Ascend from the native root's accepted duration. The first
        // proposal 3/8 certifies at depth one, exactly the budget. This
        // success must not stop the next trial at 9/16, which fails:
        // the leftmost leaf contains x=0 with derivative magnitude one.
        const StepSizeType excessive(0.75_x);
        ARIADNE_TESTING_PROVE(!native.try_compute_fixed(field, initial, start, parameters, false, excessive));
        ARIADNE_TESTING_PROVE(!native.try_compute_fixed(field, halves.first, start, parameters, false, excessive));
        AffineStepProfile retry_profile;
        const auto retried = [&] {
            const ScopedAffineStepProfile scope(&retry_profile);
            return solver.flow_bounds(field, initial, suggest(excessive));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(retried.first, requested);
        ARIADNE_TESTING_PROVE(refines(expected, retried.second));
        ARIADNE_TESTING_PROVE(refines(retried.second, expected));
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringRootRejected), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringTemporalRetry), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringFallback), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::EulerAdaptiveCalls), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringAscentAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringBudgetReached), 1u);
        const auto unsplit_excessive = native.compute(field, initial, suggest(excessive));
        ARIADNE_TESTING_PROVE(unsplit_excessive.first < retried.first);

        const auto timed_retried = solver.flow_bounds(timed, initial, clock, A, suggest(excessive));
        ARIADNE_TESTING_EXPECT_EQUAL(timed_retried.first, requested);
        ARIADNE_TESTING_PROVE(refines(expected, timed_retried.second));
        ARIADNE_TESTING_PROVE(refines(timed_retried.second, expected));

        const auto retried_step = solver.step(ValidatedIntegrationRequest(field, initial, suggest(excessive)));
        ARIADNE_TESTING_EXPECT_EQUAL(retried_step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(retried_step.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(retried_step.reach_models().size(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds y(0.125_x, dp);
            const auto endpoint = retried_step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
            ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(requested, dp) * sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample), endpoint[1u]));
        }

        // At budget one, two successive increases can both use exactly
        // the maximum depth. The second proposal is clipped to h=1/2
        // and both halves certify it. A larger budget must not be needed
        // merely to permit this second ascent.
        const StepSizeType half_cap(0.5_x);
        const auto half_left = native.try_compute_fixed(field, halves.first, start, parameters, false, half_cap);
        const auto half_right = native.try_compute_fixed(field, halves.second, start, parameters, false, half_cap);
        ARIADNE_TESTING_REQUIRE(half_left.has_value());
        ARIADNE_TESTING_REQUIRE(half_right.has_value());
        AffineStepProfile growing_profile;
        const auto grown = [&] {
            const ScopedAffineStepProfile scope(&growing_profile);
            return solver.flow_bounds(field, initial, suggest(half_cap));
        }();
        const auto half_expected = hull(*half_left, *half_right);
        ARIADNE_TESTING_EXPECT_EQUAL(grown.first, half_cap);
        ARIADNE_TESTING_PROVE(refines(grown.second, half_expected));
        ARIADNE_TESTING_PROVE(refines(half_expected, grown.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringAscentAccepted), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringBudgetReached), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringRejected), 0u);

        // A larger budget permits the same successful ascent. When the
        // next trial fails, preserve the complete prior certificate.
        solver.set_bounding_partition_depth(2u);
        AffineStepProfile roomy_profile;
        const auto roomy = [&] {
            const ScopedAffineStepProfile scope(&roomy_profile);
            return solver.flow_bounds(field, initial, suggest(half_cap));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(roomy.first, half_cap);
        ARIADNE_TESTING_PROVE(refines(roomy.second, half_expected));
        ARIADNE_TESTING_PROVE(refines(half_expected, roomy.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(roomy_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(roomy_profile, AffineProfileEvent::CoveringAscentAccepted), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(roomy_profile, AffineProfileEvent::CoveringBudgetReached), 0u);

        AffineStepProfile stopped_profile;
        const auto stopped = [&] {
            const ScopedAffineStepProfile scope(&stopped_profile);
            return solver.flow_bounds(field, initial, suggest(excessive));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(stopped.first, requested);
        ARIADNE_TESTING_PROVE(refines(stopped.second, expected));
        ARIADNE_TESTING_PROVE(refines(expected, stopped.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringAscentAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringBudgetReached), 0u);
        solver.set_bounding_partition_depth(1u);

        // If subdivision cannot improve the certificate, retain the
        // certified native baseline. No second descent or opaque fallback.
        // For x'=x the Lipschitz limit applies to every leaf.
        const ValidatedVectorMultivariateFunction linear(EffectiveVectorMultivariateFunction{x, zero});
        const StepSizeType large(1u);
        AffineStepProfile fallback_profile;
        const auto fallback = [&] {
            const ScopedAffineStepProfile scope(&fallback_profile);
            return solver.flow_bounds(linear, initial, suggest(large));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringTemporalRetry), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringRootAccepted), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringFallback), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::EulerAdaptiveCalls), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringBaselineAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringAscentAttempt), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringAscentAccepted), 0u);
        const auto original = native.compute(linear, initial, suggest(large));
        ARIADNE_TESTING_EXPECT_EQUAL(fallback.first, original.first);
        ARIADNE_TESTING_PROVE(refines(fallback.second, original.second));
        ARIADNE_TESTING_PROVE(refines(original.second, fallback.second));

        // Compare the limited configuration against the SAME native floor,
        // not against the earlier unrestricted result. That result alone
        // does not establish that the native first cap certifies.
        const EulerBounder limited(DEFAULT_LIPSCHITZ_TOLERANCE, MinimumStepSize(0.875_x));
        solver.set_bounder(limited);
        const auto limited_reference = [&]() -> std::optional<Pair<StepSizeType, UpperBoxType>> {
            try {
                return limited.compute(linear, initial, suggest(large));
            } catch (const BoundingNotFoundException&) {
                return std::nullopt;
            }
        }();
        if (limited_reference) {
            const auto limited_result = solver.flow_bounds(linear, initial, suggest(large));
            ARIADNE_TESTING_EXPECT_EQUAL(limited_result.first, limited_reference->first);
            ARIADNE_TESTING_PROVE(refines(limited_result.second, limited_reference->second));
            ARIADNE_TESTING_PROVE(refines(limited_reference->second, limited_result.second));
        } else {
            ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                solver.flow_bounds(linear, initial, suggest(large)));
        }

        // A below-floor initial request is still valid if certified by
        // the native bounder. No covering is needed at an accepted cap.
        const ValidatedVectorMultivariateFunction shear(EffectiveVectorMultivariateFunction{zero, x});
        const StepSizeType short_cap(0.125_x);
        const auto native_short = limited.compute(shear, initial, suggest(short_cap));
        ARIADNE_TESTING_EXPECT_EQUAL(native_short.first, short_cap);
        const auto short_proof = limited.try_compute_fixed(shear, initial, start, parameters, false, short_cap);
        ARIADNE_TESTING_REQUIRE(short_proof.has_value());
        AffineStepProfile limited_profile;
        const auto covered_short = [&] {
            const ScopedAffineStepProfile scope(&limited_profile);
            return solver.flow_bounds(shear, initial, suggest(short_cap));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(covered_short.first, native_short.first);
        ARIADNE_TESTING_PROVE(refines(covered_short.second, native_short.second));
        ARIADNE_TESTING_PROVE(refines(native_short.second, covered_short.second));
        ARIADNE_TESTING_PROVE(refines(covered_short.second, *short_proof));
        ARIADNE_TESTING_PROVE(refines(*short_proof, covered_short.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(limited_profile, AffineProfileEvent::CoveringBaselineAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(limited_profile, AffineProfileEvent::CoveringAscentAttempt), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(limited_profile, AffineProfileEvent::CoveringFallback), 0u);
        solver.set_bounder(native);

        // Independent negative test: x'=x^2 on [1,9/8] has finite-time
        // blow-up before h=1 for part of the domain. The native search
        // cannot find a baseline before the floor; there must be no ascent.
        const auto scalar = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction blowup(EffectiveVectorMultivariateFunction{sqr(scalar)});
        const ExactBoxType blowup_initial{{1.0_x, 1.125_x}};
        const StepSizeType blowup_cap(2u);
        const ExponentialBounder exp_limited(DEFAULT_LIPSCHITZ_TOLERANCE, MinimumStepSize(1.0_x));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
            exp_limited.compute(blowup, blowup_initial, suggest(blowup_cap)));
        solver.set_bounder(exp_limited);
        AffineStepProfile exhausted_profile;
        {
            const ScopedAffineStepProfile scope(&exhausted_profile);
            ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                solver.flow_bounds(blowup, blowup_initial, suggest(blowup_cap)));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringTemporalRetry), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringBaselineAccepted), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringAscentAttempt), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringFallback), 0u);

        const ExponentialBounder exponential;
        solver.set_bounder(exponential);
        const StepSizeType exponential_cap(0.125_x);
        const auto exp_native = exponential.compute(linear, initial, suggest(exponential_cap));
        const auto exp_split = solver.flow_bounds(linear, initial, suggest(exponential_cap));
        ARIADNE_TESTING_EXPECT_EQUAL(exp_native.first, exponential_cap);
        ARIADNE_TESTING_EXPECT_EQUAL(exp_split.first, exp_native.first);
        ARIADNE_TESTING_PROVE(refines(exp_split.second, exp_native.second));
        ARIADNE_TESTING_PROVE(refines(exp_native.second, exp_split.second));
        solver.set_bounder(native);

        // Clone and bounder replacement retain policy; disabling restores
        // the original operation without changing the configured bounder.
        std::unique_ptr<TaylorSeriesIntegrator> copy(solver.clone());
        ARIADNE_TESTING_EXPECT_EQUAL(copy->bounding_partition_depth(), 1u);
        copy->set_bounder(native);
        ARIADNE_TESTING_EXPECT_EQUAL(copy->flow_bounds(field, initial, suggest(requested)).first, requested);
        solver.set_bounding_partition_depth(0u);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.flow_bounds(field, initial, suggest(requested)).first, ordinary.first);
        ARIADNE_TESTING_EXPECT_EQUAL(copy->flow_bounds(field, initial, suggest(requested)).first, requested);

        // The common numerical transaction may use the very same fixed
        // rectangular bounder, independently of its carried-chart budget.
        // No adaptive bounding call, ascent, or second numerical solve
        // may be used to pass this prescribed-duration test.
        using namespace IntegrationDetail;
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, initial, suggest(requested)));
        const StepMaximumError tolerance(1e-6);
        TaylorSeriesIntegrator classical(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(4u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(4u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        for (auto* prototype : std::vector<BoundedIntegratorBase*>{&classical, &graded, &picard}) {
            NumericalProducerTestAccess::enable(*prototype, 0u, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, prototype->step(fixed));
            prototype->set_bounding_partition_depth(1u);
            AffineStepProfile prepared_profile;
            const auto prepared = [&] {
                const ScopedAffineStepProfile scope(&prepared_profile);
                return prototype->step(fixed);
            }();
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.time_step(), requested);
            ARIADNE_TESTING_REQUIRE(prepared.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.parameter_partition()->domain(), initial);
            ARIADNE_TESTING_EXPECT_EQUAL(count(prepared_profile, AffineProfileEvent::EulerAdaptiveCalls), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(count(prepared_profile, AffineProfileEvent::CoveringAscentAttempt), 0u);
            ARIADNE_TESTING_PROVE(count(prepared_profile, AffineProfileEvent::CoveringRootRejected) > 0u);
            ARIADNE_TESTING_PROVE(count(prepared_profile, AffineProfileEvent::CoveringAccepted) > 0u);
            const auto sections = prepared.reach_sections(hlf(requested));
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
                for (const NativeParameterTestDPBounds& y : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const auto velocity = sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample);
                    const auto endpoint = prepared.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
                    ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(requested, dp) * velocity, endpoint[1u]));
                    for (const auto& section : sections) {
                        const auto value = section(Vector<NativeParameterTestDPBounds>{sample, y});
                        ARIADNE_TESTING_PROVE(refines(sample, value[0u]));
                        ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(hlf(requested), dp) * velocity, value[1u]));
                    }
                }
            }
        }
    }

    //! \brief Static freezing and reactive recombination use only current proofs.
    void test_inherited_geometry() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        const auto first = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{smaller, floor_duration, true, 2u, ParameterPartitionPolicy::STATIC},
            prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(first.partition.maximum_depth(), 0u);
        const auto frozen = certify_native_parameter_step(chart, first.partition,
            NativeParameterStepTrial{requested, floor_duration, true, 2u, ParameterPartitionPolicy::STATIC},
            prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.partition.maximum_depth(), 0u);

        const auto refined = certify_native_parameter_step(chart, first.partition,
            NativeParameterStepTrial{requested, floor_duration, true, 2u}, prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.duration, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.temporal_retries, 0u);
        const auto retained = certify_native_parameter_step(chart, refined.partition,
            NativeParameterStepTrial{smaller, floor_duration, true, 2u, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY},
            prepare, certify_correction);
        ARIADNE_TESTING_REQUIRE(retained.certificates.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.partition.maximum_depth(), 1u);
        // Children now prove radius 1/16, but a successfully recombined
        // parent proves radius 1/8. Only the parent's CURRENT evidence
        // may be used for final assembly, not the pruned children.
        const auto recombined = certify_native_parameter_step(chart, refined.partition,
            NativeParameterStepTrial{smaller, floor_duration, true, 2u}, prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(recombined.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.certificates[0u].domain, chart);
        ARIADNE_TESTING_PROVE(recombined.certificates[0u].evidence == FloatDP(0.125_x, dp));
        for (const auto& proof: retained.certificates) {
            ARIADNE_TESTING_PROVE(proof.evidence == FloatDP(0.0625_x, dp));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(refined.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(first.partition.maximum_depth(), 0u);
    }

    //! \brief Every equation producer must recertify inherited partition geometry.
    //! \details Seed two leaves using a supplemental geometric certificate on
    //! an already validated result. This deliberately does not claim that all
    //! numerical methods need a fresh split on the same equation or duration.
    template<class Raw>
    void check_common_partition_continuation(const IntegratorBase& prototype, const Raw& limit) {
        using B = Bounds<Raw>;
        using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        const auto precision = limit.precision();
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const auto halves = chart.split(0u);
        const StepSizeType h(0.03125_x);
        const Raw radius(0.0009765625_x, precision);
        const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(precision);
        const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModel<Raw>>(sweeper));
        auto initial = Model::identity(chart, sweeper);
        initial.model(0u).set_error(Error<Raw>(radius));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const ValidatedIntegrationRequest request(field, ValidatedVectorMultivariateFunctionPatch(initial), suggest(h));
        const auto advance = [&](const IntegratorBase& solver, const ValidatedIntegrationRequest& input) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return solver.step(input);
            else
                return solver.step_native(input, limit);
        };
        const auto check_result = [&](const ValidatedIntegrationStep& result, bool symbolic) {
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result.template native_evolve<Raw>()[0u].lower_bound().raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(result.template native_reach<Raw>()[0u].upper_bound().raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
            const auto check_map = [&](const ValidatedVectorMultivariateFunctionPatch& map, const StepSizeType& elapsed) {
                const auto* concrete = dynamic_cast<const Model*>(map.raw_pointer());
                ARIADNE_TESTING_REQUIRE(concrete != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(concrete->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(concrete->domain(), chart);
                for (const B& sample : {B(-0.125_x, precision), B(0u, precision), B(0.125_x, precision)}) {
                    const auto enclosure = (*concrete)(Vector<B>{sample})[0u];
                    const B expected = sample + B(elapsed, precision);
                    ARIADNE_TESTING_PROVE(refines(expected - B(radius), enclosure));
                    ARIADNE_TESTING_PROVE(refines(expected + B(radius), enclosure));
                }
            };
            check_map(result.evolve_model(), result.final_time());
            const auto middle = result.initial_time() + hlf(h);
            const auto sections = result.reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section : sections) check_map(section, middle);
        };

        for (bool symbolic : {false, true}) {
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            if (symbolic) solver->set_remainder_policy(SymbolicRemainderPolicy(16u));
            else solver->set_remainder_policy(IntervalRemainderPolicy{});
            IntegrationDetail::NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
            auto first = advance(*solver, request);
            check_result(first, symbolic);
            const auto* original_endpoint = first.evolve_model().raw_pointer();
            const auto& original_reaches = first.reach_models();
            ARIADNE_TESTING_REQUIRE(!original_reaches.empty());
            const auto* original_reach = original_reaches[0u].raw_pointer();
            // The caller demands half-chart leaves. This is only a geometry
            // seed; subsequent numerical acceptance must prove every leaf.
            const auto certificate = [&](const ExactBoxType& leaf) {
                return definitely(leaf == halves.first) || definitely(leaf == halves.second);
            };
            ARIADNE_TESTING_PROVE(!first.certify_parameter_partition(std::nullopt, 0u, certificate));
            ARIADNE_TESTING_PROVE(first.certify_parameter_partition(std::nullopt, 1u, certificate,
                ParameterPartitionPolicy::STATIC));
            ARIADNE_TESTING_PROVE(first.evolve_model().raw_pointer() == original_endpoint);
            ARIADNE_TESTING_PROVE(first.reach_models()[0u].raw_pointer() == original_reach);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            const auto original_leaves = first.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(original_leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(original_leaves[0u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(original_leaves[1u], halves.second);
            const ValidatedIntegrationRequest next(field, first, suggest(h));
            ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());

            for (const auto partition_policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                    ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
                const std::unique_ptr<IntegratorBase> trial(solver->clone());
                IntegrationDetail::NumericalProducerTestAccess::enable(*trial, 1u, partition_policy);
                const auto continued = advance(*trial, next);
                check_result(continued, symbolic);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), first.final_time());
                ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->domain(), chart);
                const auto leaves = continued.parameter_partition()->subdomains();
                if (partition_policy == ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION) {
                    ARIADNE_TESTING_REQUIRE(leaves.size() == 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 0u);
                } else {
                    ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 1u);
                }
                // Independent trial histories must not mutate the accepted seed.
                ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
                const auto retained = first.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(retained.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(retained[0u], original_leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(retained[1u], original_leaves[1u]);
            }
        }
    }

    //! \brief Qualify common partition retention and recombination in DP and MP.
    void test_common_partition_continuation_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_common_partition_continuation(prototype, FloatDP(0.125_x, dp));
            // Functional policy coverage uses one representative MP precision.
            // Bit-sensitive arithmetic and mixed-precision rejection have separate regressions.
            check_common_partition_continuation(prototype, FloatMP(0.125_x, MultiplePrecision(128_bits)));
        });
    }

    //! \brief Splitting decisions preserve native MP column scores and singleton axes.
    void test_mp_partition_native_scores() {
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}, {0.5_x, 0.5_x}};
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B tiny(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const B coefficient = B(1u, precision) + tiny;
            const MPModel mapping({coordinates[0u] + coefficient * coordinates[1u]});
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const auto split = ParameterPartition(chart).certify(erased, 1u,
                [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
                ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_REQUIRE(split.has_value());
            const auto leaves = split->subdomains();
            const auto expected = chart.split(1u);
            ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], expected.first);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], expected.second);
            const MPModel constant({coordinates[0u] - coordinates[0u]});
            const auto unsplittable = ParameterPartition(chart).certify(
                ValidatedVectorMultivariateFunctionPatch(constant), 1u,
                [](const ExactBoxType&) { return false; }, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_PROVE(!unsplittable.has_value());
        }
    }

    //! \brief Force fresh native MP partition refinement by the posterior contraction proof.
    //! \details Preserve the analytic DP discriminator in test_native_posterior_kernel:
    //! x'=x with x(0)=p(1-p). The root Bernstein observation is [0,1/2],
    //! whereas each half gives [0,1/4]. No partition is seeded and no
    //! proof is replaced. Only the permitted subdivision depth is changed.
    void test_mp_posterior_fresh_partition() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.25_x, precision), zero(0u, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = M::identity(chart, sweeper);
            const auto p = coordinates.get(0u);
            const M carried({p - sqr(p)});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_PROVE(!request.inherited_parameter_partition().has_value());
            ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            PosteriorTaylorIntegrator solver(StepMaximumError(0.25), SpacialOrder(1u),
                TemporalOrder(1u), MinimumStepSize(0.0625_x));
            solver.set_function_factory(factory);
            NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
            const auto reduced = solver.step_native(request, limit);
            ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), smaller);
            ARIADNE_TESTING_REQUIRE(reduced.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(reduced.parameter_partition()->maximum_depth(), 0u);

            NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto split = solver.step_native(fixed, limit);
            ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
            ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
            const auto leaves = split.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
            const auto continued = solver.step_native(
                ValidatedIntegrationRequest(field, split, suggest(floor_duration)), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), split.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.time_step(), floor_duration);
            ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->subdomains()[0u], leaves[0u]);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->subdomains()[1u], leaves[1u]);

            const auto verify_result = [&](const ValidatedIntegrationStep* result) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                const auto* endpoint = dynamic_cast<const M*>(result->evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                const auto middle = result->initial_time() + hlf(result->time_step());
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const B& sample : {B(0u, precision), B(0.25_x, precision), B(0.5_x, precision),
                                        B(0.75_x, precision), B(1u, precision)}) {
                    const B initial = sample * (B(1u, precision)-sample);
                    ARIADNE_TESTING_PROVE(refines(initial * exp(B(result->final_time(), precision)),
                        (*endpoint)(Vector<B>{sample})[0u]));
                    for (const auto& section : sections) {
                        const auto* native = dynamic_cast<const M*>(section.raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                        ARIADNE_TESTING_PROVE(refines(initial * exp(B(middle, precision)),
                            (*native)(Vector<B>{sample})[0u]));
                    }
                }
            };
            verify_result(&reduced);
            verify_result(&split);
            verify_result(&continued);

            // The original two leaves were necessary for the numerical
            // certificate. Both retaining policies must preserve them.
            const ValidatedIntegrationRequest inherited(field, split, suggest(floor_duration));
            ARIADNE_TESTING_REQUIRE(inherited.inherited_parameter_partition().has_value());
            const auto* original_endpoint = split.evolve_model().raw_pointer();
            for (const auto policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY}) {
                const std::unique_ptr<IntegratorBase> branch(solver.clone());
                NumericalProducerTestAccess::enable(*branch, 1u, policy);
                const auto retained = branch->step_native(inherited, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(retained.initial_time(), split.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.time_step(), floor_duration);
                ARIADNE_TESTING_REQUIRE(retained.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.parameter_partition()->maximum_depth(), 1u);
                const auto current = retained.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(current.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(current[0u], leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(current[1u], leaves[1u]);
                verify_result(&retained);
                ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                const auto original = split.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(original.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(original[0u], leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(original[1u], leaves[1u]);
                ARIADNE_TESTING_PROVE(split.evolve_model().raw_pointer() == original_endpoint);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(carried.model(0u).error().raw(), zero);
        }
    }

    //! \brief Solver families sharing the odd-cubic fresh partition fixture.
    enum class OddCubicPartitionFamily { Series, Picard, SelfBounding, Gronwall };

    //! \brief Distinguish genuine MP leaf accuracy from global candidate availability.
    //! \details Use the odd cubic carried chart of the existing DP regressions.
    //! Measure actual root and half-chart certificates at native precision,
    //! then fix a tolerance strictly between them. No synthetic leaf predicate.
    void check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily family) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        struct ClassicalProbe : TaylorSeriesIntegrator {
            using TaylorSeriesIntegrator::TaylorSeriesIntegrator;
            using TaylorSeriesIntegrator::_mp_numerical_producer;
        };
        struct GradedProbe : GradedTaylorSeriesIntegrator {
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
            using GradedTaylorSeriesIntegrator::_mp_numerical_producer;
        };
        struct PicardProbe : TaylorPicardIntegrator {
            using TaylorPicardIntegrator::TaylorPicardIntegrator;
            using TaylorPicardIntegrator::_mp_numerical_producer;
        };
        struct GradedPicardProbe : GradedTaylorPicardIntegrator {
            using GradedTaylorPicardIntegrator::GradedTaylorPicardIntegrator;
            using GradedTaylorPicardIntegrator::_mp_numerical_producer;
        };
        struct SelfBoundingProbe : TaylorSeriesBounderIntegrator {
            using TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator;
            using TaylorSeriesBounderIntegrator::_mp_numerical_producer;
        };
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        const StepSizeType requested(0.125_x), start(0.5_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP broad(1u, precision), zero(0u, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = M::identity(chart, sweeper);
            const auto p = coordinates.get(0u);
            const M carried({(p-sqr(p))*(p+p-B(1u, precision))});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            const auto check = [&](auto& solver) {
                solver.set_function_factory(factory);
                NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
                auto producer = solver._mp_numerical_producer(broad);
                ARIADNE_TESTING_REQUIRE(producer != nullptr);
                const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                ARIADNE_TESTING_REQUIRE(candidate != nullptr);
                const auto root = producer->certify(*candidate, chart);
                const auto left = producer->certify(*candidate, halves.first);
                const auto right = producer->certify(*candidate, halves.second);
                ARIADNE_TESTING_REQUIRE(root.has_value());
                ARIADNE_TESTING_REQUIRE(left.has_value());
                ARIADNE_TESTING_REQUIRE(right.has_value());
                const auto maximum = [&](const TypedNumericalCertificate<FloatMP>& proof) {
                    FloatMP error(0u, precision);
                    for (const auto& row : proof.errors.reach)
                        for (const auto& radius : row) error = max(error, radius);
                    for (const auto& radius : proof.errors.endpoint) error = max(error, radius);
                    return error;
                };
                auto root_error = maximum(*root);
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(solver)>, GradedPicardProbe>) {
                    // Both root certificates must fail the discriminating
                    // budget, not just the preferred broad-budget proof.
                    const auto fallback_root = producer->certify_with_budget(*candidate, chart,
                        std::optional<FloatMP>(zero), true);
                    ARIADNE_TESTING_REQUIRE(fallback_root.has_value());
                    root_error = min(root_error, maximum(*fallback_root));
                }
                const auto leaf_error = max(maximum(*left), maximum(*right));
                ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
                const FloatMP limit = hlf(B(leaf_error)+B(root_error)).value();
                ARIADNE_TESTING_EXPECT_EQUAL(limit.precision(), precision);
                ARIADNE_TESTING_REQUIRE(leaf_error < limit && limit < root_error);

                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(solver)>, SelfBoundingProbe>) {
                    // The self-inclusion theorem is independent of auxiliary
                    // Euler partition geometry, and its tolerance is strict.
                    ARIADNE_TESTING_PROVE(producer->strict_maximum_error());
                    solver.set_bounding_partition_depth(1u);
                    auto auxiliary = solver._mp_numerical_producer(broad);
                    const auto auxiliary_candidate = auxiliary->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                    ARIADNE_TESTING_REQUIRE(auxiliary_candidate != nullptr);
                    const auto auxiliary_root = auxiliary->certify(*auxiliary_candidate, chart);
                    ARIADNE_TESTING_REQUIRE(auxiliary_root.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(maximum(*auxiliary_root), root_error);
                    solver.set_bounding_partition_depth(0u);
                    auto equality = solver._mp_numerical_producer(root_error);
                    const auto equality_candidate = equality->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                    ARIADNE_TESTING_REQUIRE(equality_candidate != nullptr);
                    const auto equality_proof = equality->certify(*equality_candidate, chart);
                    ARIADNE_TESTING_REQUIRE(equality_proof.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(maximum(*equality_proof), root_error);
                    ARIADNE_TESTING_PROVE(native_parameter_proof_status(equality_proof,
                        equality->maximum_error(), equality->strict_maximum_error()) == NativeParameterProofStatus::AboveTolerance);
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, root_error));
                }

                // Recreate the actual producer at the selected tolerance.
                // Ensure the discrimination survives its configured limit.
                auto restricted = solver._mp_numerical_producer(limit);
                const auto trial = restricted->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                ARIADNE_TESTING_REQUIRE(trial != nullptr);
                ARIADNE_TESTING_PROVE(native_parameter_proof_status(restricted->certify(*trial, chart),
                    restricted->maximum_error(), restricted->strict_maximum_error()) == NativeParameterProofStatus::AboveTolerance);
                for (const auto& leaf : {halves.first, halves.second}) {
                    ARIADNE_TESTING_PROVE(native_parameter_proof_status(restricted->certify(*trial, leaf),
                        restricted->maximum_error(), restricted->strict_maximum_error()) == NativeParameterProofStatus::Certified);
                }
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
                const auto reduced = solver.step_native(request, limit);
                ARIADNE_TESTING_PROVE(reduced.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(reduced.time_step() < requested);
                ARIADNE_TESTING_REQUIRE(reduced.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(reduced.parameter_partition()->maximum_depth(), 0u);
                NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
                const auto split = solver.step_native(fixed, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
                ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                const auto leaves = split.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
                ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
                const auto verify_result = [&](const ValidatedIntegrationStep& result) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                    const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                    const auto middle = result.initial_time() + hlf(result.time_step());
                    const auto sections = result.reach_sections(middle);
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const B& sample : {B(0u, precision), B(0.25_x, precision), B(0.5_x, precision),
                                            B(0.75_x, precision), B(1u, precision)}) {
                        const B initial = sample*(B(1u, precision)-sample)*(sample+sample-B(1u, precision));
                        ARIADNE_TESTING_PROVE(refines(initial*exp(B(result.final_time()-start, precision)),
                            (*endpoint)(Vector<B>{sample})[0u]));
                        for (const auto& section : sections) {
                            const auto* native = dynamic_cast<const M*>(section.raw_pointer());
                            ARIADNE_TESTING_REQUIRE(native != nullptr);
                            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                            ARIADNE_TESTING_PROVE(refines(initial*exp(B(middle-start, precision)),
                                (*native)(Vector<B>{sample})[0u]));
                        }
                    }
                };
                ARIADNE_TESTING_EXPECT_EQUAL(reduced.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
                verify_result(reduced);
                verify_result(split);

                // Unlike the geometry-seeded continuation matrix, this
                // tree was necessary for the actual preceding numerical proof.
                // All branches start from exactly the same accepted step.
                const StepSizeType short_step(0.0009765625_x);
                const ValidatedIntegrationRequest next(field, split, suggest(short_step));
                ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());
                const auto* original_endpoint = split.evolve_model().raw_pointer();
                for (const auto policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                    ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
                    const std::unique_ptr<IntegratorBase> continuation(solver.clone());
                    NumericalProducerTestAccess::enable(*continuation, 1u, policy);
                    const auto continued = continuation->step_native(next, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), split.final_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.time_step(), short_step);
                    ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
                    const auto current_leaves = continued.parameter_partition()->subdomains();
                    if (policy == ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION) {
                        ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 0u);
                        ARIADNE_TESTING_REQUIRE(current_leaves.size() == 1u);
                        ARIADNE_TESTING_EXPECT_EQUAL(current_leaves[0u], chart);
                    } else {
                        ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 1u);
                        ARIADNE_TESTING_REQUIRE(current_leaves.size() == 2u);
                        ARIADNE_TESTING_EXPECT_EQUAL(current_leaves[0u], leaves[0u]);
                        ARIADNE_TESTING_EXPECT_EQUAL(current_leaves[1u], leaves[1u]);
                    }
                    verify_result(continued);
                    ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                    const auto retained = split.parameter_partition()->subdomains();
                    ARIADNE_TESTING_REQUIRE(retained.size() == 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(retained[0u], leaves[0u]);
                    ARIADNE_TESTING_EXPECT_EQUAL(retained[1u], leaves[1u]);
                    ARIADNE_TESTING_PROVE(split.evolve_model().raw_pointer() == original_endpoint);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(carried.model(0u).error().raw(), zero);
            };
            if (family == OddCubicPartitionFamily::SelfBounding) {
                SelfBoundingProbe self_bounding(StepMaximumError(1.0), TrivialSweeper<FloatDP>(dp),
                    DEFAULT_LIPSCHITZ_TOLERANCE, Order(1u));
                // This external Euler tolerance would reject h=1/8 for x'=x.
                // The producer must establish existence by self-inclusion.
                self_bounding.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
                check(self_bounding);
            } else if (family == OddCubicPartitionFamily::Picard) {
                PicardProbe ordinary(StepMaximumError(1.0), TrivialSweeper<FloatDP>(dp),
                    DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(2u), MaximumTemporalOrder(2u));
                GradedPicardProbe graded(StepMaximumError(1.0), Order(2u));
                graded.set_maximum_error_refinement_iterations(1u);
                check(ordinary);
                check(graded);
            } else {
                if (family == OddCubicPartitionFamily::Series) {
                    ClassicalProbe classical(StepMaximumError(1.0), Order(1u));
                    check(classical);
                }
                GradedProbe graded(StepMaximumError(1.0));
                graded.set_minimum_spacial_order(1u);
                graded.set_maximum_spacial_order(1u);
                graded.set_minimum_temporal_order(1u);
                graded.set_maximum_temporal_order(1u);
                if (family == OddCubicPartitionFamily::Gronwall) {
                    graded.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
                    graded.set_gronwall_residual_evaluation_degree(3u);
                }
                check(graded);
            }
        }
    }

    //! \brief Classical and direct graded SERIES: fixed first-order coefficients.
    void test_mp_series_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::Series);
    }

    //! \brief Ordinary and graded Picard: fixed recurrence and refinement settings.
    void test_mp_picard_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::Picard);
    }

    //! \brief Self-bounding SERIES: genuine self-inclusion and strict accuracy.
    void test_mp_self_bounding_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::SelfBounding);
    }

    //! \brief Direct Gronwall: fresh subdivision driven by the actual defect certificate.
    void test_mp_graded_gronwall_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::Gronwall);
    }

    //! \brief Reduce independent reach slabs and endpoint without narrowing MP evidence.
    void test_typed_mp_covering_errors() {
        using namespace Ariadne::IntegrationDetail;
        using Envelope = TypedNativeParameterErrorEnvelope<FloatMP>;
        using Certificate = NativeParameterLeafCertificate<Envelope>;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision);
            const FloatMP a(0.125_x, precision), b(0.25_x, precision);
            const FloatMP delta(0x1p-70_x, precision);
            const FloatMP a_high = add(up, a, delta), b_high = add(up, b, delta);
            const std::vector<Certificate> certificates{
                {halves.first, {{{a_high, zero}, {b, a}}, {a, b_high}}},
                {halves.second, {{{a, b}, {b_high, zero}}, {a_high, b}}}
            };
            const auto project = [](const Envelope& proof) { return proof; };
            const auto combined = covering_parameter_errors(certificates, project);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach.size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[0u][0u], a_high);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[0u][1u], b);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[1u][0u], b_high);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[1u][1u], a);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.endpoint[0u], a_high);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.endpoint[1u], b_high);
            for (const auto& slab : combined.reach)
                for (const auto& radius : slab)
                    ARIADNE_TESTING_EXPECT_EQUAL(radius.precision(), precision);
            for (const auto& radius : combined.endpoint)
                ARIADNE_TESTING_EXPECT_EQUAL(radius.precision(), precision);
            ARIADNE_TESTING_PROVE(Dyadic(b_high) > Dyadic(b));
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, std::nullopt));
            const std::optional<FloatMP> no_limit;
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, no_limit, true));
            ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(combined, b));
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, b_high));
            ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(combined, b_high, true));
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, add(up, b_high, delta), true));
            const auto other = precision == MultiplePrecision(128_bits)
                ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            auto malformed = certificates;
            malformed[1u].evidence.reach[0u][0u] = FloatMP(0u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            malformed = certificates;
            malformed[1u].evidence = Envelope{
                {{FloatMP(0u, other), FloatMP(0u, other)}, {FloatMP(0u, other), FloatMP(0u, other)}},
                {FloatMP(0u, other), FloatMP(0u, other)}};
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            malformed = certificates;
            malformed[1u].evidence.endpoint[0u] = -a;
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                typed_native_parameter_errors_fit(malformed[1u].evidence, std::nullopt));
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                typed_native_parameter_errors_fit(malformed[1u].evidence, no_limit));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                typed_native_parameter_errors_fit(combined, -a));
            malformed = certificates;
            malformed[1u].evidence.reach.pop_back();
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                typed_native_parameter_errors_fit(combined, FloatMP(1u, other)));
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
            std::cerr << "--case requires an exact partition continuation test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_partition_continuation"
        : "test_partition_continuation." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define PARTITION_CONTINUATION_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestPartitionContinuation, method);    \
        ++registered;                                                            \
    }
#include "partition_continuation_cases.inc"
#undef PARTITION_CONTINUATION_CASE
    if (registered == 0u) {
        std::cerr << "Unknown partition continuation test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
