/***************************************************************************
 *            tests/test_picard_evidence.cpp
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

/** @file tests/test_picard_evidence.cpp
 *  @brief Picard proposal, induction, refinement and native precision regressions.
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

using namespace Ariadne;

namespace {

using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPBounds;
using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPModel;
using Ariadne::Testing::NativeParameterSupport::native_test_error;
using Ariadne::Testing::NativeParameterSupport::BoundingCandidate;

using IntegrationDetail::certify_native_parameter_step;

class TestPicardEvidence : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Fixed-count native Picard: one recurrence, local induction certificates.
    void test_taylor_picard_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = NativeParameterTestDPModel::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({(p - sqr(p)) * (p + p - NativeParameterTestDPBounds(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.125_x), start(0.5_x);
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
        const auto fixed = NumericalProducerTestAccess::fixed_request(request);
        const auto make_solver = [&](double tolerance) {
            return TaylorPicardIntegrator(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumTemporalOrder(2u), MaximumTemporalOrder(2u));
        };
        auto probe = make_solver(1.0);
        auto producer = NumericalProducerTestAccess::producer(probe);
        ARIADNE_TESTING_REQUIRE(producer != nullptr);
        const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto halves = chart.split(0u);
        const auto root = producer->certify(*candidate, chart);
        const auto left = producer->certify(*candidate, halves.first);
        const auto right = producer->certify(*candidate, halves.second);
        ARIADNE_TESTING_REQUIRE(root.has_value());
        ARIADNE_TESTING_REQUIRE(left.has_value());
        ARIADNE_TESTING_REQUIRE(right.has_value());
        const auto maximum = [](const NumericalCertificate& proof) {
            return max(proof.errors.reach[0u][0u], proof.errors.endpoint[0u]);
        };
        const FloatDP root_error = maximum(*root);
        const FloatDP leaf_error = max(maximum(*left), maximum(*right));
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);
        auto solver = make_solver(tolerance);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        const auto reduced = solver.step(request);
        ARIADNE_TESTING_PROVE(reduced.time_step() < requested);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_time_offset(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_parameter_domain(0u), chart);
        const StepSizeType short_step(0.0009765625_x);
        const auto next = solver.step(ValidatedIntegrationRequest(field, split, suggest(short_step)));
        ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                    split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
            }
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested + short_step, dp)),
                next.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }

        // Without any existence certificate the point recurrence is only
        // a proposal, even when the requested accuracy is very loose.
        auto loose = make_solver(100.0);
        loose.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
        auto unbounded = NumericalProducerTestAccess::producer(loose);
        const auto proposal = unbounded->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(proposal != nullptr);
        ARIADNE_TESTING_PROVE(!unbounded->certify(*proposal, chart).has_value());
        NumericalProducerTestAccess::enable(loose, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, loose.step(fixed));

        // The adaptive configuration must also recover this duration by
        // splitting, not merely support a loose early-stop example.
        solver.set_minimum_temporal_order(0u);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto adaptive_split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(adaptive_split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(adaptive_split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(adaptive_split.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                adaptive_split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }
    }

    //! \brief Adaptive Picard selects the same global point as the legacy loop.
    void test_taylor_picard_adaptive_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{1.0_x, 1.015625_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType duration(0.125_x);
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, initial, suggest(duration)));
        const auto make_solver = [&](double tolerance, DegreeType minimum, DegreeType maximum) {
            return TaylorPicardIntegrator(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumTemporalOrder(minimum), MaximumTemporalOrder(maximum));
        };
        auto probe = make_solver(1.0, 0u, 4u);
        const auto bound = probe.bounder().try_compute_fixed(field, initial,
            StepSizeType(0u), ExactBoxType(0u), false, duration);
        ARIADNE_TESTING_REQUIRE(bound.has_value());
        const auto wide_domain = product(initial,
            ExactIntervalType(StepSizeType(0u) - duration, duration), ExactBoxType(0u));
        const auto seed = probe.function_factory().create_constants(wide_domain, cast_singleton(*bound));
        const auto seed_error = native_test_error(seed);
        ARIADNE_TESTING_PROVE(seed_error > FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(seed_error < FloatDP(1u, dp));

        // Inspect only the selected point, not its attached uniform error.
        // This distinguishes iteration counts even when both validated
        // enclosures contain the exact solution.
        const auto point_value = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
            const auto* native = dynamic_cast<const NativeParameterTestDPModel*>(patch.raw_pointer());
            if (native == nullptr) throw std::logic_error("Expected native Picard point");
            auto point = *native;
            point.model(0u).set_error(0u);
            return point(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(1.015625_x, dp), NativeParameterTestDPBounds(duration, dp)})[0u];
        };
        const auto check = [&](double tolerance, DegreeType minimum,
                               DegreeType expected_count, DegreeType other_count) {
            auto adaptive = make_solver(tolerance, minimum, 4u);
            const auto legacy = adaptive.flow_step(field, initial, duration, *bound);
            auto fixed = make_solver(tolerance, expected_count, expected_count);
            const auto expected = fixed.flow_step(field, initial, duration, *bound);
            auto other = make_solver(tolerance, other_count, other_count);
            const auto different = other.flow_step(field, initial, duration, *bound);
            const auto expected_point = point_value(expected);
            const auto other_point = point_value(different);
            ARIADNE_TESTING_PROVE(expected_point.upper_raw() < other_point.lower_raw() ||
                                  other_point.upper_raw() < expected_point.lower_raw());
            const auto legacy_point = point_value(legacy);
            ARIADNE_TESTING_PROVE(refines(legacy_point, expected_point));
            ARIADNE_TESTING_PROVE(refines(expected_point, legacy_point));

            NumericalProducerTestAccess::enable(adaptive, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto step = adaptive.step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
            const auto selected_point = point_value(step.reach_models()[0u]);
            ARIADNE_TESTING_PROVE(refines(selected_point, expected_point));
            ARIADNE_TESTING_PROVE(refines(expected_point, selected_point));
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(1u, dp), NativeParameterTestDPBounds(1.0078125_x, dp), NativeParameterTestDPBounds(1.015625_x, dp)}) {
                for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(duration, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(elapsed),
                        step.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
                }
                ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(duration, dp)),
                    step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }
        };
        // A seed already below tolerance still requires one update.
        check(1.0, 0u, 1u, 2u);
        // Equality does not trigger the strict previous-error stop.
        // The first update improves the seed, then the second is required.
        check(seed_error.get_d(), 0u, 2u, 1u);
        // The minimum is a zero-based iteration index in the legacy loop.
        check(1.0, 2u, 3u, 2u);
    }

    //! \brief Real graded Picard: invariant tube and accuracy without a bounder.
    void test_graded_picard_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = NativeParameterTestDPModel::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({(p - sqr(p)) * (p + p - NativeParameterTestDPBounds(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.125_x), start(0.5_x);
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
        const auto fixed = NumericalProducerTestAccess::fixed_request(request);
        const auto make_solver = [](double tolerance, Nat refinements) {
            GradedTaylorPicardIntegrator solver(StepMaximumError(tolerance), Order(2u));
            solver.set_maximum_error_refinement_iterations(refinements);
            return solver;
        };
        auto probe = make_solver(1.0, 1u);
        auto producer = NumericalProducerTestAccess::producer(probe);
        ARIADNE_TESTING_REQUIRE(producer != nullptr);
        const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto halves = chart.split(0u);
        const auto root = producer->certify(*candidate, chart);
        const auto left = producer->certify(*candidate, halves.first);
        const auto right = producer->certify(*candidate, halves.second);
        ARIADNE_TESTING_REQUIRE(root.has_value());
        ARIADNE_TESTING_REQUIRE(left.has_value());
        ARIADNE_TESTING_REQUIRE(right.has_value());
        const auto maximum = [](const NumericalCertificate& proof) {
            return max(proof.errors.reach[0u][0u], proof.errors.endpoint[0u]);
        };
        // A broad budget may select the cheap certificate while a tight
        // budget triggers the defect certificate. Probe both on the same
        // proposal: strict zero cannot accept any nonnegative error.
        const auto fallback_root = producer->certify_with_budget(*candidate, chart,
            std::optional<FloatDP>(FloatDP(0u, dp)), true);
        ARIADNE_TESTING_REQUIRE(fallback_root.has_value());
        const FloatDP root_error = min(maximum(*root), maximum(*fallback_root));
        const FloatDP leaf_error = max(maximum(*left), maximum(*right));
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);

        auto solver = make_solver(tolerance, 1u);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        const auto reduced = solver.step(request);
        ARIADNE_TESTING_PROVE(reduced.time_step() < requested);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_time_offset(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_parameter_domain(0u), chart);

        const StepSizeType short_step(0.0009765625_x);
        const auto next = solver.step(ValidatedIntegrationRequest(field, split, suggest(short_step)));
        ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);

        // Also exercise the historical unlimited refinement mode, which
        // stops according to the native relative-improvement criterion.
        auto unlimited = make_solver(1.0, 0u);
        NumericalProducerTestAccess::enable(unlimited, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto refined = unlimited.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.time_step(), requested);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                    split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                    refined.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
            }
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                refined.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested + short_step, dp)),
                next.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }

        // Independently cloned solvers must preserve proposal, proof and
        // completion for both bounded and unlimited native refinement.
        for (const Nat refinements : {Nat(1u), Nat(0u)}) {
            auto refinement_solver = make_solver(1.0, refinements);
            NumericalProducerTestAccess::enable(refinement_solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            std::unique_ptr<GradedTaylorPicardIntegrator> cloned(refinement_solver.clone());
            const auto baseline = refinement_solver.step(fixed);
            const auto observed = cloned->step(fixed);
            ARIADNE_TESTING_EXPECT_EQUAL(baseline.time_step(), requested);
            ARIADNE_TESTING_EXPECT_EQUAL(observed.time_step(), baseline.time_step());
            ARIADNE_TESTING_REQUIRE(baseline.parameter_partition().has_value());
            ARIADNE_TESTING_REQUIRE(observed.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(observed.parameter_partition()->maximum_depth(),
                baseline.parameter_partition()->maximum_depth());
            ARIADNE_TESTING_EXPECT_EQUAL(observed.parameter_partition()->domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(observed.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(observed.reach_models().size(), baseline.reach_models().size());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
                const auto initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
                for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                    const auto a = baseline.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u];
                    const auto b = observed.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u];
                    ARIADNE_TESTING_PROVE(refines(a, b));
                    ARIADNE_TESTING_PROVE(refines(b, a));
                    ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed), b));
                }
                const auto a = baseline.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                const auto b = observed.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                ARIADNE_TESTING_PROVE(refines(a, b));
                ARIADNE_TESTING_PROVE(refines(b, a));
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)), b));
            }
        }

        // A narrow positive chart and a first-order trial tube cannot
        // absorb the quadratic time defect at h=1/2. A loose accuracy
        // target must not turn this failed inclusion into a certificate.
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const auto impossible = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, narrow, suggest(StepSizeType(0.5_x))));
        GradedTaylorPicardIntegrator loose(StepMaximumError(100.0), Order(1u));
        loose.set_maximum_error_refinement_iterations(1u);
        auto unvalidated = NumericalProducerTestAccess::producer(loose);
        const auto proposal = unvalidated->generate(FixedNumericalRequest(impossible), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(proposal != nullptr);
        ARIADNE_TESTING_PROVE(!unvalidated->certify(*proposal, narrow).has_value());
        NumericalProducerTestAccess::enable(loose, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, loose.step(impossible));
    }

    //! \brief Both Picard variants retain global proposal data at factory precision.
    void test_mp_picard_retained_proposals() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
        const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), bound};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const auto identity = MPModel::identity(initial, sweeper);
        const ValidatedVectorMultivariateFunctionPatch mapping(identity);
        const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator ordinary_solver(StepMaximumError(1e-6), dp_sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        ordinary_solver.set_function_factory(factory);
        const auto finite = prepare_mp_taylor_picard_candidate(ordinary_solver, field, mapping, chart);
        ARIADNE_TESTING_EXPECT_EQUAL(finite.updates.size(), 4u);
        GradedTaylorPicardIntegrator graded_solver(StepMaximumError(1e-6), Order(4u));
        graded_solver.set_function_factory(factory);
        graded_solver.set_maximum_error_refinement_iterations(2u);
        const auto graded = prepare_mp_graded_picard_candidate(graded_solver, field, mapping, chart);
        ARIADNE_TESTING_REQUIRE(graded.defects().updates.size() >= 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(graded.trial_radii.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(graded.trial_radii[0u].precision(), precision);
        const ExactBoxType reference = product(initial, ExactIntervalType(-h, h), ExactBoxType(0u));
        const auto check_point = [&](const MPModel& point) {
            ARIADNE_TESTING_EXPECT_EQUAL(point.domain(), reference);
            ARIADNE_TESTING_EXPECT_EQUAL(point.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(point.model(0u).error().raw(), FloatMP(0u, precision));
        };
        const auto check_update = [&](const auto& update) {
            check_point(update.previous);
            ARIADNE_TESTING_EXPECT_EQUAL(update.defect.domain(), reference);
            ARIADNE_TESTING_EXPECT_EQUAL(update.defect.precision(), precision);
            ARIADNE_TESTING_PROVE(is_finite(update.defect.model(0u).error().raw()));
        };
        check_point(finite.point);
        check_point(graded.point());
        check_update(graded.defects().inclusion);
        for (const auto& update : finite.updates) check_update(update);
        for (const auto& update : graded.defects().updates) check_update(update);

        // At t=0 every integral update is the exact initial coordinate.
        // Its difference from the next retained point must be enclosed by
        // the retained defect, with no numerical proof inferred from this.
        const auto check_defects = [&](const auto& candidate) {
            using B = FloatMPBounds;
            for (SizeType k = 0u; k != candidate.updates.size(); ++k) {
                const auto& next = k + 1u == candidate.updates.size()
                    ? candidate.point : candidate.updates[k + 1u].previous;
                for (const B& sample : {B(0.125_x, precision), B(0.25_x, precision)}) {
                    const Vector<B> arguments{sample, B(0u, precision)};
                    ARIADNE_TESTING_PROVE(refines(sample - next(arguments)[0u],
                        candidate.updates[k].defect(arguments)[0u]));
                }
            }
        };
        check_defects(finite);
        // Use the identical retained evidence interface for the lazy
        // graded defects and the eager ordinary Picard defects.
        struct GradedDefectView {
            const std::vector<TypedPicardUpdateEvidence<MPModel>>& updates;
            const MPModel& point;
        };
        check_defects(GradedDefectView{graded.defects().updates, graded.point()});
    }

    //! \brief Finite Picard induction certifies the original MP point on exact observed rectangles.
    void test_mp_picard_induction() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), bound};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::identity(initial, sweeper));
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator solver(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            solver.set_function_factory(factory);
            const auto candidate = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart);
            const auto halves = initial.split(0u);
            for (const auto& observed : {initial, halves.first, halves.second}) {
                const auto proof = evaluate_mp_taylor_picard_observation(solver.bounder(), candidate, observed);
                ARIADNE_TESTING_REQUIRE(proof.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii.size(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii[0u].precision(), precision);
                ARIADNE_TESTING_PROVE(proof->radii[0u] > FloatMP(0u, precision));
                ARIADNE_TESTING_PROVE(is_finite(proof->radii[0u]));
                auto point = candidate.point;
                point.model(0u).set_error(FloatMPError(proof->radii[0u]));
                using B = FloatMPBounds;
                for (const auto& coordinate : {observed[0u].lower_bound(), observed[0u].upper_bound()}) {
                    const B sample(Dyadic(coordinate), precision);
                    for (const B& elapsed : {B(0u, precision), B(Dyadic(hlf(h)), precision), B(Dyadic(h), precision)}) {
                        ARIADNE_TESTING_PROVE(refines(sample * exp(elapsed),
                            point(Vector<B>{sample, elapsed})[0u]));
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(candidate.point.model(0u).error().raw(), FloatMP(0u, precision));
            }
            const ExactBoxType outside{{0.0_x, 0.25_x}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(solver.bounder(), candidate, outside));
        }
    }

    //! \brief Native supplied hard tubes retain sub-binary64 endpoints.
    void test_mp_supplied_flow_tube() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0, 0}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{64*time});
        const EulerBounder euler;
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Dyadic delta(FloatMP(0x1p-80_x, precision));
            const Dyadic edge(0.0625_x);
            const Vector<B> states{B(0u, precision)};
            const Vector<B> parameters(0u, precision);
            SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u)};
            // h*64 exceeds the Euler Lipschitz cap. The supplied tube
            // independently proves strict inclusion of [0,1/16].
            ARIADNE_TESTING_PROVE(!euler.try_compute_fixed_mp(field, states, StepSizeType(0u),
                parameters, true, h, precision).has_value());
            chart.supplied_mp_bound = Vector<B>{B(Dyadic(-1), edge + delta, precision)};
            const auto proof = try_native_solution_bound(euler, field, chart, states, parameters, precision);
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL((*proof)[0u].upper_raw(), FloatMP(edge + delta, precision));
            ARIADNE_TESTING_EXPECT_EQUAL((*proof)[0u].upper_raw().precision(), precision);
            const auto seed = picard_supplied_seed<MPModel>(chart, precision);
            ARIADNE_TESTING_REQUIRE(seed.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL((*seed)[0u].upper_bound().raw(), (*proof)[0u].upper_raw());

            chart.supplied_mp_bound = Vector<B>{B(Dyadic(-1), edge - delta, precision)};
            ARIADNE_TESTING_PROVE(!try_native_solution_bound(euler, field, chart, states, parameters, precision).has_value());
            // A DP proof must not silently ignore the native constraint.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                try_native_solution_bound(euler, field, chart, initial));
            chart.supplied_bound = UpperBoxType{{-1, 1}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                try_native_solution_bound(euler, field, chart, states, parameters, precision));
            chart.supplied_bound.reset();
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            chart.supplied_mp_bound = Vector<B>{B(Dyadic(-1), edge + delta, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                try_native_solution_bound(euler, field, chart, states, parameters, precision));
        }
    }

    //! \brief Inspect stored polynomials from the actual graded producer recurrence.
    template<class Raw, class Model>
    void check_graded_picard_stabilisation(typename Raw::PrecisionType precision) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
        const auto generate = [&](const ValidatedVectorMultivariateFunction& vf,
                                  const SeriesFlowChart& local_chart, const Raw& threshold,
                                  DegreeType graded_order = 2u) {
            const Sweeper<Raw> sweeper = GradedThresholdSweeper<Raw>(precision, 2u, threshold);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(Model::identity(local_chart.initial, sweeper));
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(graded_order));
            solver.set_function_factory(factory);
            solver.set_maximum_error_refinement_iterations(1u);
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return prepare_dp_graded_picard_candidate(solver, vf, mapping, local_chart);
            else {
                return prepare_mp_graded_picard_candidate(solver, vf, mapping, local_chart);
            }
        };
        const auto equal_point = [](const Model& a, const Model& b) {
            if (a.precision() != b.precision() || !definitely(a.domain() == b.domain()) ||
                a.result_size() != b.result_size())
                return false;
            for (SizeType i = 0u; i != a.result_size(); ++i)
                if (!same(a.model(i).expansion(), b.model(i).expansion())) return false;
            return true;
        };
        const auto check_stationary = [&](const auto& candidate) {
            ARIADNE_TESTING_REQUIRE(candidate.previous().size() == 2u);
            ARIADNE_TESTING_PROVE(equal_point(candidate.previous()[0u], candidate.previous()[1u]));
            ARIADNE_TESTING_PROVE(equal_point(candidate.previous()[1u], candidate.point()));
        };
        const Raw zero(0u, precision);
        // Linear dyadic field, matching seed centre, hard degree two and
        // zero threshold: all retained coefficients are exactly representable.
        AffineStepProfile changing_radius_profile;
        const auto candidate = [&]() {
            ScopedAffineStepProfile scope(&changing_radius_profile);
            return generate(field, chart, zero);
        }();
        check_stationary(candidate);
        // Equal centres alone are not a licence to reuse the swept image.
        ARIADNE_TESTING_PROVE(candidate.native_trial_radii[0u] != candidate.native_update_radii.front()[0u]);
        const auto recurrence_stage = static_cast<std::size_t>(AffineProfileStage::SeriesRecurrence);
        ARIADNE_TESTING_EXPECT_EQUAL(changing_radius_profile.measurements[recurrence_stage].calls, 4u);

        // G4 comparison: prepare a bounded integral-image replay for the
        // actual stationary linear point, but do not replace the primary
        // swept recurrence. The cached defect is T(P)-P on the wide chart.
        // Every input radius must stay inside the state rectangle used for
        // the Jacobian. Compare with the real retained native updates.
        {
            using B = typename Model::ValidatedNumericType;
            const auto& point = candidate.point();
            const Sweeper<Raw> defect_sweeper = GradedThresholdSweeper<Raw>(precision, 2u, zero);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(defect_sweeper));
            const auto identity = factory.create_projection(point.domain(), range(0u, point.result_size()));
            const auto suffix = factory.create_projection(point.domain(), picard_argument_suffix(field, chart));
            const TypedGradedPicardRecurrence<Model> swept_recurrence(field,
                native_picard_model<Model>(identity), native_picard_model<Model>(suffix),
                std::vector<Model>{point}, point, defect_sweeper);
            const auto& swept = swept_recurrence.defects().inclusion;
            const auto& unswept = candidate.defects().inclusion;
            ARIADNE_TESTING_PROVE(same_picard_model(swept.previous, unswept.previous));
            // The order-two primary point has a genuine cubic time tail
            // in its integral image. The auxiliary policy must retain its
            // enclosure as a positive remainder rather than dropping it.
            ARIADNE_TESTING_PROVE(swept.defect.model(0u).error().raw() > zero);
            for (const auto& term : swept.defect.model(0u).expansion())
                ARIADNE_TESTING_PROVE(term.index().degree() <= 2u);
            const Raw replay_duration(Dyadic(h), precision);
            const std::vector<Raw> cap{Raw(0.125_x, precision)};
            for (const bool use_swept_defect : {false, true}) {
                const auto& inclusion = use_swept_defect ? swept : unswept;
                for (const auto defect_method : {BoundingMethod::Bernstein, BoundingMethod::Taylor}) {
                    if (use_swept_defect && defect_method == BoundingMethod::Bernstein) continue;
                    AffineStepProfile replay_profile;
                    auto replay = [&]() {
                        ScopedAffineStepProfile scope(&replay_profile);
                        return prepare_picard_bounded_image_replay(field, inclusion, replay_duration, cap, defect_method);
                    }();
                    ARIADNE_TESTING_REQUIRE(replay.has_value());
                    ARIADNE_TESTING_PROVE(!replay->apply({Raw(0.25_x, precision)}).has_value());
                    ARIADNE_TESTING_PROVE(!prepare_picard_bounded_image_replay(field, inclusion,
                        Raw(0.015625_x, precision), cap, defect_method).has_value());
                    const auto* input = &candidate.native_trial_radii;
                    for (SizeType k = 0u; k != candidate.native_update_radii.size(); ++k) {
                        std::optional<std::vector<Raw>> image;
                        {
                            ScopedAffineStepProfile scope(&replay_profile);
                            image = replay->apply(*input);
                        }
                        ARIADNE_TESTING_REQUIRE(image.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL((*image)[0u].precision(), precision);
                        // Analytic image for a continuous input P plus a constant
                        // perturbation of either sign. Test both sides of the
                        // integration anchor on the complete native chart.
                        auto enclosed = inclusion.previous;
                        enclosed.model(0u).set_error(Error<Raw>((*image)[0u]));
                        const B initial_value(0.1875_x, precision);
                        for (const B& elapsed : {B(-0.015625_x, precision), B(0.015625_x, precision)}) {
                            for (const B& perturbation : {B(-(*input)[0u]), B((*input)[0u])}) {
                                const B expected = initial_value * (B(1u, precision) + elapsed +
                                    sqr(elapsed) / B(2u, precision) +
                                    sqr(elapsed) * elapsed / B(6u, precision)) + perturbation * elapsed;
                                ARIADNE_TESTING_PROVE(refines(expected, enclosed(Vector<B>{initial_value, elapsed})[0u]));
                            }
                        }
                        ARIADNE_TESTING_NOTE("Picard fixed-centre replay: precision=" << precision
                            << " update=" << k << " replay=" << (*image)[0u]
                            << " native=" << candidate.native_update_radii[k][0u]);
                        input = &candidate.native_update_radii[k];
                    }
                    const auto point_stage = static_cast<std::size_t>(AffineProfileStage::PicardPointRange);
                    const auto jacobian_stage = static_cast<std::size_t>(AffineProfileStage::PicardJacobian);
                    const auto defect_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectRange);
                    ARIADNE_TESTING_EXPECT_EQUAL(replay_profile.measurements[point_stage].calls, 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(replay_profile.measurements[jacobian_stage].calls, 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(replay_profile.measurements[defect_stage].calls, 1u);
                }
            }
            // An analytic field on a point independent of time exercises
            // approximation and sweeping together, with an independent
            // exact integral formula on both sides of the time anchor.
            const ValidatedVectorMultivariateFunction analytic(EffectiveVectorMultivariateFunction{sin(x)});
            const auto& fixed = native_picard_model<Model>(identity);
            const TypedGradedPicardRecurrence<Model> analytic_recurrence(analytic,
                fixed, native_picard_model<Model>(suffix), std::vector<Model>{fixed}, fixed, defect_sweeper);
            const auto analytic_replay = prepare_picard_bounded_image_replay(analytic,
                analytic_recurrence.defects().inclusion, replay_duration, cap, BoundingMethod::Taylor);
            ARIADNE_TESTING_REQUIRE(analytic_replay.has_value());
            const auto analytic_radii = analytic_replay->apply(cap);
            ARIADNE_TESTING_REQUIRE(analytic_radii.has_value());
            auto analytic_image = fixed;
            analytic_image.model(0u).set_error(Error<Raw>((*analytic_radii)[0u]));
            const B initial_value(0.1875_x, precision);
            for (const B& elapsed : {B(-0.03125_x, precision), B(0.03125_x, precision)}) {
                for (const B& perturbation : {B(-cap[0u]), B(cap[0u])}) {
                    const B expected = initial_value + elapsed * sin(initial_value + perturbation);
                    ARIADNE_TESTING_PROVE(refines(expected, analytic_image(Vector<B>{initial_value, elapsed})[0u]));
                }
            }
        }
        // A constant field has an exact stationary integral image, so the
        // full-chart existence certificate must succeed even at zero radius.
        const ValidatedVectorMultivariateFunction constant_field(EffectiveVectorMultivariateFunction{x * 0u + 0.125_x});
        const auto exact_candidate = generate(constant_field, chart, zero);
        // Increasing the requested order must not force repeated evaluations
        // of an already fixed tube. The mandatory validation is still actual.
        AffineStepProfile higher_order_profile;
        const auto higher_order = [&]() {
            ScopedAffineStepProfile scope(&higher_order_profile);
            return generate(constant_field, chart, zero, 5u);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(higher_order_profile.measurements[recurrence_stage].calls, 3u);
        const auto check_exact_recurrence = [&](const auto& actual, const auto& expected) {
            ARIADNE_TESTING_PROVE(same_picard_model(actual.point(), expected.point()));
            ARIADNE_TESTING_REQUIRE(actual.previous().size() == expected.previous().size());
            ARIADNE_TESTING_REQUIRE(actual.native_trial_radii.size() == expected.native_trial_radii.size());
            ARIADNE_TESTING_REQUIRE(actual.native_update_radii.size() == expected.native_update_radii.size());
            for (SizeType i = 0u; i != actual.native_trial_radii.size(); ++i)
                ARIADNE_TESTING_PROVE(actual.native_trial_radii[i] == expected.native_trial_radii[i]);
            for (SizeType k = 0u; k != actual.previous().size(); ++k) {
                ARIADNE_TESTING_PROVE(same_picard_model(actual.previous()[k], expected.previous()[k]));
                ARIADNE_TESTING_REQUIRE(actual.native_update_radii[k].size() == expected.native_update_radii[k].size());
                for (SizeType i = 0u; i != actual.native_update_radii[k].size(); ++i)
                    ARIADNE_TESTING_PROVE(actual.native_update_radii[k][i] == expected.native_update_radii[k][i]);
            }
        };
        check_exact_recurrence(higher_order, exact_candidate);
        AffineStepProfile longer_order_profile;
        const auto longer_order = [&]() {
            ScopedAffineStepProfile scope(&longer_order_profile);
            return generate(constant_field, chart, zero, 8u);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(longer_order_profile.measurements[recurrence_stage].calls, 3u);
        check_exact_recurrence(longer_order, exact_candidate);
        const auto direct = [](const auto& proposal) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return evaluate_dp_graded_picard_direct(proposal);
            else
                return evaluate_mp_graded_picard_direct(proposal);
        };
        const auto proof = direct(exact_candidate);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        using B = typename Model::ValidatedNumericType;
        auto certified = exact_candidate.point();
        certified.model(0u).set_error(Error<Raw>(proof->radii[0u]));
        for (const auto& endpoint : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
            const B sample(Dyadic(endpoint), precision);
            for (const B& elapsed : {B(0u, precision), B(Dyadic(h), precision)}) {
                const auto expected = sample + B(0.125_x, precision) * elapsed;
                ARIADNE_TESTING_PROVE(refines(expected, certified(Vector<B>{sample, elapsed})[0u]));
                ARIADNE_TESTING_PROVE(refines(expected, cast_singleton(proof->solution_bound[0u])));
            }
        }
        // Exercise the real type-erased producer, including the complete
        // additive envelope and the active transaction budget. No fallback
        // defect ranges are needed for this exact full-chart certificate.
        {
            const Sweeper<Raw> sweeper = GradedThresholdSweeper<Raw>(precision, 2u, zero);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(sweeper));
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(2u));
            solver.set_function_factory(factory);
            solver.set_maximum_error_refinement_iterations(1u);
            const Raw limit(0x1p-20_x, precision);
            const auto producer = [&]() {
                if constexpr (std::is_same_v<Raw, FloatDP>)
                    return NumericalProducerTestAccess::producer(solver);
                else
                    return NumericalProducerTestAccess::producer(solver, limit);
            }();
            const ValidatedIntegrationRequest request(constant_field, exact_candidate.mapping, suggest(h));
            AffineStepProfile generation_profile;
            const auto prepared = [&]() {
                ScopedAffineStepProfile scope(&generation_profile);
                return producer->generate(
                    FixedNumericalRequest(NumericalProducerTestAccess::fixed_request(request)), 0u, std::nullopt);
            }();
            const auto auxiliary_stage = static_cast<std::size_t>(AffineProfileStage::PicardAuxiliary);
            ARIADNE_TESTING_EXPECT_EQUAL(generation_profile.measurements[auxiliary_stage].calls, 0u);
            // Two configured graded iterations, one actual validation
            // image, and one logical refinement reusing the exact image.
            ARIADNE_TESTING_EXPECT_EQUAL(generation_profile.measurements[recurrence_stage].calls, 3u);
            ARIADNE_TESTING_EXPECT_EQUAL(exact_candidate.previous().size(), 2u);
            ARIADNE_TESTING_PROVE(exact_candidate.native_trial_radii[0u] ==
                                  exact_candidate.native_update_radii.front()[0u]);
            ARIADNE_TESTING_REQUIRE(prepared != nullptr);
            const auto certify_profiled = [&](const ExactBoxType& domain, const std::optional<Raw>& budget,
                                               bool strict, AffineStepProfile& profile) {
                ScopedAffineStepProfile scope(&profile);
                return producer->certify_with_budget(*prepared, domain, budget, strict);
            };
            const auto defect_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectRange);
            const auto construction_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectConstruction);
            AffineStepProfile root_profile;
            const auto root = certify_profiled(initial, std::optional<Raw>(limit), false, root_profile);
            ARIADNE_TESTING_PROVE(native_parameter_proof_status(root, std::optional<Raw>(limit)) ==
                                  NativeParameterProofStatus::Certified);
            ARIADNE_TESTING_EXPECT_EQUAL(root_profile.measurements[defect_stage].calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(root_profile.measurements[auxiliary_stage].calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(root_profile.measurements[construction_stage].calls, 0u);

            // Strict zero is deliberately impossible: even a valid direct
            // proof must try the fallback on the same candidate and domain.
            AffineStepProfile strict_profile;
            const auto strict_proof = certify_profiled(initial, std::optional<Raw>(zero), true, strict_profile);
            ARIADNE_TESTING_PROVE(native_parameter_proof_status(strict_proof, std::optional<Raw>(zero), true) ==
                                  NativeParameterProofStatus::AboveTolerance);
            ARIADNE_TESTING_PROVE(strict_profile.measurements[defect_stage].calls > 0u);
            // The constant-field points and defects are identical: one
            // auxiliary integral and one observed kernel suffice for every
            // remainder update, including the initial self-inclusion.
            ARIADNE_TESTING_EXPECT_EQUAL(strict_profile.measurements[auxiliary_stage].calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(strict_profile.measurements[defect_stage].calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(strict_profile.measurements[construction_stage].calls, 1u);

            AffineStepProfile leaf_profile;
            const auto leaf = certify_profiled(initial.split(0u).first, std::optional<Raw>(limit), false, leaf_profile);
            ARIADNE_TESTING_PROVE(native_parameter_proof_status(leaf, std::optional<Raw>(limit)) ==
                                  NativeParameterProofStatus::Certified);
            ARIADNE_TESTING_PROVE(leaf_profile.measurements[defect_stage].calls > 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaf_profile.measurements[auxiliary_stage].calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaf_profile.measurements[construction_stage].calls, 0u);
        }

        const auto& stationary_defects = exact_candidate.defects();
        ARIADNE_TESTING_EXPECT_EQUAL(stationary_defects.updates.size(), exact_candidate.previous().size());
        for (const auto& evidence : stationary_defects.updates) {
            ARIADNE_TESTING_PROVE(same_picard_model(evidence.previous, stationary_defects.inclusion.previous));
            ARIADNE_TESTING_PROVE(same_picard_model(evidence.defect, stationary_defects.inclusion.defect));
        }

        auto inadmissible = exact_candidate;
        inadmissible.reference_chart.supplied_bound = UpperBoxType(initial);
        ARIADNE_TESTING_PROVE(!direct(inadmissible).has_value());
        auto mismatched_trial = exact_candidate;
        mismatched_trial.trial_radii[0u] = Raw(0.125_x, precision);
        ARIADNE_TESTING_PROVE(!direct(mismatched_trial).has_value());
        auto insufficient_image = exact_candidate;
        insufficient_image.native_update_radii[0u][0u] = Raw(0.125_x, precision);
        ARIADNE_TESTING_PROVE(!direct(insufficient_image).has_value());

        ARIADNE_TESTING_REQUIRE(candidate.native_update_radii.size() == candidate.previous().size());
        for (const auto& radii : candidate.native_update_radii) {
            ARIADNE_TESTING_REQUIRE(radii.size() == 1u);
            ARIADNE_TESTING_PROVE(radii[0u].precision() == precision);
            ARIADNE_TESTING_PROVE(is_finite(radii[0u]));
            ARIADNE_TESTING_PROVE(radii[0u] >= zero);
        }
        // A degree/term-count match alone would not detect a changed coefficient.
        auto shifted = candidate.point();
        const MultiIndex constant_index(shifted.argument_size());
        auto& expansion = shifted.model(0u).expansion();
        expansion.set(constant_index, Raw(0.5_x, precision));
        ARIADNE_TESTING_PROVE(!equal_point(candidate.point(), shifted));
        ARIADNE_TESTING_PROVE(same_picard_model(candidate.point(), candidate.point()));
        ARIADNE_TESTING_PROVE(!same_picard_model(candidate.point(), shifted));
        auto different_error = candidate.point();
        different_error.model(0u).set_error(Error<Raw>(Raw(0.03125_x, precision)));
        ARIADNE_TESTING_PROVE(!same_picard_model(candidate.point(), different_error));

        // A non-centred supplied seed delays stationarity: the order-two
        // time-squared coefficient still depends on the seed's centre.
        auto offset_chart = chart;
        offset_chart.supplied_bound = UpperBoxType{{0.0_x, 0.5_x}};
        const auto offset = generate(field, offset_chart, zero);
        ARIADNE_TESTING_REQUIRE(offset.previous().size() == 2u);
        ARIADNE_TESTING_PROVE(!equal_point(offset.previous()[0u], offset.previous()[1u]));
        ARIADNE_TESTING_PROVE(equal_point(offset.previous()[1u], offset.point()));
        // The first update changes the target despite sharing the initial
        // integral. The second changes the integral despite a fixed target.
        // Neither may reuse the preceding complete defect.
        AffineStepProfile offset_defect_profile;
        {
            ScopedAffineStepProfile scope(&offset_defect_profile);
            const auto& evidence = offset.defects();
            ARIADNE_TESTING_REQUIRE(evidence.updates.size() == offset.previous().size());
            for (SizeType k = 0u; k != evidence.updates.size(); ++k)
                ARIADNE_TESTING_PROVE(same_picard_model(evidence.updates[k].previous, offset.previous()[k]));
        }
        const auto auxiliary_stage = static_cast<std::size_t>(AffineProfileStage::PicardAuxiliary);
        const auto construction_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectConstruction);
        ARIADNE_TESTING_EXPECT_EQUAL(offset_defect_profile.measurements[auxiliary_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(offset_defect_profile.measurements[construction_stage].calls, 3u);

        // The self-inclusion and first update share the point but not the
        // defect. The next update changes the point: rebuild its Jacobian.
        // Compare every retained kernel against independent full preparation
        // on the same observation, including its upward radius application.
        const auto& offset_evidence = offset.defects();
        const auto observation_tube = product(initial, chart.time, chart.parameters);
        const typename Model::RangeType observation_states(*offset_chart.supplied_bound, precision);
        const Raw duration(Dyadic(h), precision);
        const std::vector<Raw> input_radii{Raw(0.125_x, precision)};
        AffineStepProfile kernel_profile;
        auto kernel = [&]() {
            ScopedAffineStepProfile scope(&kernel_profile);
            return prepare_picard_radius_kernel(field, offset_evidence.inclusion,
                observation_tube, observation_states, duration);
        }();
        ARIADNE_TESTING_REQUIRE(kernel.has_value());
        const auto* previous_evidence = &offset_evidence.inclusion;
        for (const auto& update : offset_evidence.updates) {
            {
                ScopedAffineStepProfile scope(&kernel_profile);
                ARIADNE_TESTING_REQUIRE(refresh_picard_radius_kernel(*kernel, field, *previous_evidence,
                    update, observation_tube, observation_states, duration));
            }
            const auto fresh = prepare_picard_radius_kernel(field, update,
                observation_tube, observation_states, duration);
            ARIADNE_TESTING_REQUIRE(fresh.has_value());
            ARIADNE_TESTING_REQUIRE(kernel->derivatives.size() == fresh->derivatives.size());
            ARIADNE_TESTING_REQUIRE(kernel->defects.size() == fresh->defects.size());
            for (SizeType j = 0u; j != fresh->derivatives.size(); ++j)
                ARIADNE_TESTING_PROVE(kernel->derivatives[j] == fresh->derivatives[j]);
            for (SizeType j = 0u; j != fresh->defects.size(); ++j)
                ARIADNE_TESTING_PROVE(kernel->defects[j] == fresh->defects[j]);
            const auto reused_radii = kernel->apply(input_radii);
            const auto fresh_radii = fresh->apply(input_radii);
            ARIADNE_TESTING_REQUIRE(reused_radii.has_value() && fresh_radii.has_value());
            ARIADNE_TESTING_REQUIRE(reused_radii->size() == fresh_radii->size());
            for (SizeType j = 0u; j != fresh_radii->size(); ++j)
                ARIADNE_TESTING_PROVE((*reused_radii)[j] == (*fresh_radii)[j]);
            previous_evidence = &update;
        }
        const auto point_range_stage = static_cast<std::size_t>(AffineProfileStage::PicardPointRange);
        const auto jacobian_stage = static_cast<std::size_t>(AffineProfileStage::PicardJacobian);
        const auto defect_range_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectRange);
        ARIADNE_TESTING_EXPECT_EQUAL(kernel_profile.measurements[point_range_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(kernel_profile.measurements[jacobian_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(kernel_profile.measurements[defect_range_stage].calls, 3u);

        // Different retained points can induce the same represented state hull.
        // Compare cached and fresh propagation, including a changed hull.
        const typename Model::RangeType broad(UpperBoxType{{-2, 2}}, precision);
        const typename Model::RangeType wider(UpperBoxType{{-3, 3}}, precision);
        std::optional<TypedPicardJacobianEvidence<Model>> retained;
        AffineStepProfile reuse_profile;
        for (const auto& update : offset_evidence.updates) {
            const typename Model::RangeType point_range(update.previous.range(
                observation_tube, BoundingMethod::Bernstein, 0u));
            const auto fresh = picard_propagate(field, update, observation_tube,
                broad, duration, input_radii);
            std::optional<std::vector<Raw>> reused;
            {
                ScopedAffineStepProfile scope(&reuse_profile);
                reused = picard_propagate(field, update, observation_tube, broad,
                    duration, input_radii, nullptr, &retained, &point_range);
            }
            ARIADNE_TESTING_REQUIRE(fresh.has_value() && reused.has_value());
            ARIADNE_TESTING_PROVE((*fresh)[0u] == (*reused)[0u]);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(reuse_profile.measurements[jacobian_stage].calls, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reuse_profile.measurements[point_range_stage].calls, 0u);
        const auto& last_update = offset_evidence.updates.back();
        const auto fresh_wider = picard_propagate(field, last_update, observation_tube,
            wider, duration, input_radii);
        std::optional<std::vector<Raw>> reused_wider;
        {
            ScopedAffineStepProfile scope(&reuse_profile);
            reused_wider = picard_propagate(field, last_update, observation_tube,
                wider, duration, input_radii, nullptr, &retained);
        }
        ARIADNE_TESTING_REQUIRE(fresh_wider.has_value() && reused_wider.has_value());
        ARIADNE_TESTING_PROVE((*fresh_wider)[0u] == (*reused_wider)[0u]);
        ARIADNE_TESTING_EXPECT_EQUAL(reuse_profile.measurements[jacobian_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(reuse_profile.measurements[defect_range_stage].calls,
            offset_evidence.updates.size() + 1u);

        // A positive absolute threshold actually removes a retained term.
        // Test the observed centre equality independently of the zero-threshold run.
        const auto thresholded = generate(field, chart, Raw(0x1p-12_x, precision));
        check_stationary(thresholded);
        ARIADNE_TESTING_PROVE(!equal_point(candidate.point(), thresholded.point()));
        ARIADNE_TESTING_PROVE(thresholded.point().model(0u).number_of_terms() <
                              candidate.point().model(0u).number_of_terms());

        // Test every output component of a coupled nonlinear polynomial.
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto v = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction coupled(EffectiveVectorMultivariateFunction{sqr(u), u + v});
        const SeriesFlowChart coupled_chart{ExactBoxType{{0.125_x, 0.25_x}, {0.25_x, 0.375_x}},
                                            ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
        const auto nonlinear = generate(coupled, coupled_chart, zero);
        check_stationary(nonlinear);
        auto changed_second = nonlinear.point();
        const MultiIndex second_constant(changed_second.argument_size());
        changed_second.model(1u).expansion().set(second_constant, Raw(0.5_x, precision));
        ARIADNE_TESTING_PROVE(!equal_point(nonlinear.point(), changed_second));

        // Direct inclusion must distinguish a changed centre from a
        // smaller radius. Use exactly representable differences on the
        // actual candidate's normalised chart.
        const std::vector<Raw> narrow{Raw(0.03125_x, precision)};
        const std::vector<Raw> wide{Raw(0.125_x, precision)};
        const std::vector<Raw> equal{Raw(0.0625_x, precision)};
        ARIADNE_TESTING_PROVE(picard_tube_refines(candidate.point(), narrow, candidate.point(), wide));
        ARIADNE_TESTING_PROVE(picard_tube_refines(candidate.point(), equal, candidate.point(), equal));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(candidate.point(), wide, candidate.point(), narrow));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(shifted, narrow, candidate.point(), wide));

        auto slightly_shifted = candidate.point();
        ARIADNE_TESTING_PROVE(candidate.point().model(0u).expansion().get(constant_index) == Raw(0.1875_x, precision));
        slightly_shifted.model(0u).expansion().set(constant_index, Raw(0.21875_x, precision));
        ARIADNE_TESTING_PROVE(!equal_point(candidate.point(), slightly_shifted));
        ARIADNE_TESTING_PROVE(picard_tube_refines(slightly_shifted, narrow, candidate.point(), wide));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(slightly_shifted, equal, candidate.point(), equal));
        auto nonpoint = candidate.point();
        nonpoint.model(0u).set_error(Error<Raw>(narrow[0u]));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(nonpoint, narrow, candidate.point(), wide));
        const std::vector<Raw> missing;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            picard_tube_refines(candidate.point(), missing, candidate.point(), wide));

        // Analytic composition can depend on the input remainder through
        // approximation choices. Observe actual centre equality, without
        // imposing the polynomial-case hypothesis on this field.
        const ValidatedVectorMultivariateFunction analytic(EffectiveVectorMultivariateFunction{sin(x)});
        const auto analytic_candidate = generate(analytic, chart, zero);
        ARIADNE_TESTING_REQUIRE(analytic_candidate.previous().size() == 2u);
        ARIADNE_TESTING_REQUIRE(analytic_candidate.native_update_radii.size() == 2u);
        const bool stationary = equal_point(analytic_candidate.previous()[0u],
                                            analytic_candidate.previous()[1u]);
        const bool inclusion = picard_tube_refines(analytic_candidate.previous()[1u],
            analytic_candidate.native_update_radii[0u], analytic_candidate.previous()[0u],
            analytic_candidate.trial_radii);
        ARIADNE_TESTING_NOTE("Analytic graded Picard: precision=" << precision
            << " stationary=" << stationary << " direct inclusion=" << inclusion);
        if (stationary) {
            ARIADNE_TESTING_EXPECT_EQUAL(inclusion,
                definitely(analytic_candidate.native_update_radii[0u][0u] <= analytic_candidate.trial_radii[0u]));
        }

    }

    void test_graded_picard_stabilisation() {
        check_graded_picard_stabilisation<FloatDP, ValidatedVectorMultivariateTaylorFunctionModelDP>(dp);
        check_graded_picard_stabilisation<FloatMP, ValidatedVectorMultivariateTaylorFunctionModelMP>(MultiplePrecision(128_bits));
    }

    //! \brief Native graded Picard proves its own invariant tube and refinement.
    void test_mp_graded_picard_induction() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::identity(initial, sweeper));
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(2u));
            solver.set_function_factory(factory);
            solver.set_maximum_error_refinement_iterations(2u);
            const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
            const auto candidate = prepare_mp_graded_picard_candidate(solver, field, mapping, chart);
            const auto halves = initial.split(0u);
            for (const auto& observed : {initial, halves.first, halves.second}) {
                const auto proof = evaluate_mp_graded_picard_observation(candidate, observed);
                ARIADNE_TESTING_REQUIRE(proof.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii.size(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii[0u].precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->solution_bound[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->solution_bound[0u].upper_bound().raw().precision(), precision);
                ARIADNE_TESTING_PROVE(is_finite(proof->radii[0u]));
                ARIADNE_TESTING_PROVE(proof->radii[0u] > FloatMP(0u, precision));
                auto point = candidate.point();
                point.model(0u).set_error(FloatMPError(proof->radii[0u]));
                using B = FloatMPBounds;
                for (const auto& coordinate : {observed[0u].lower_bound(), observed[0u].upper_bound()}) {
                    const B sample(Dyadic(coordinate), precision);
                    for (const B& elapsed : {B(0u, precision), B(Dyadic(hlf(h)), precision), B(Dyadic(h), precision)}) {
                        const B expected = sample * exp(elapsed);
                        ARIADNE_TESTING_PROVE(refines(expected, point(Vector<B>{sample, elapsed})[0u]));
                        ARIADNE_TESTING_PROVE(refines(expected, cast_singleton(proof->solution_bound[0u])));
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(candidate.point().model(0u).error().raw(), FloatMP(0u, precision));
            }
            const ExactBoxType outside{{0.0_x, 0.25_x}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_graded_picard_observation(candidate, outside));
            auto inadmissible = candidate;
            inadmissible.reference_chart.supplied_bound = UpperBoxType(initial);
            ARIADNE_TESTING_EXPECT_EQUAL(evaluate_mp_graded_picard_observation(inadmissible, initial).has_value(), false);
            // Change only the hard tube, retaining the actual generated
            // invariant tube and recurrence. Distinguish exact equality
            // from a sub-binary64 tightening of the upper endpoint.
            const auto root_proof = evaluate_mp_graded_picard_observation(candidate, initial);
            ARIADNE_TESTING_REQUIRE(root_proof.has_value());
            const auto lower = Dyadic(root_proof->solution_bound[0u].lower_bound().raw());
            const auto upper = Dyadic(root_proof->solution_bound[0u].upper_bound().raw());
            const Dyadic delta(FloatMP(0x1p-80_x, precision));
            auto native_limited = candidate;
            native_limited.reference_chart.supplied_mp_bound = Vector<FloatMPBounds>{
                FloatMPBounds(lower, upper, precision)};
            ARIADNE_TESTING_PROVE(evaluate_mp_graded_picard_observation(native_limited, initial).has_value());
            native_limited.reference_chart.supplied_mp_bound = Vector<FloatMPBounds>{
                FloatMPBounds(lower, upper - delta, precision)};
            ARIADNE_TESTING_PROVE(!evaluate_mp_graded_picard_observation(native_limited, initial).has_value());
            auto insufficient = candidate;
            insufficient.trial_radii[0u] = FloatMP(0u, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(evaluate_mp_graded_picard_observation(insufficient, initial).has_value(), false);
        }
    }

    //! \brief Distinguish the DP Taylor subdomain from the native Picard observation.
    void test_mp_picard_native_observation() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using RangeBox = MPModel::RangeType;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const ExactBoxType carried{{0.125_x, 0.1875_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto domain = product(carried, parameters);
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto q = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*q});
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), parameters, std::nullopt};
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = MPModel::identity(domain, sweeper);
            const B shift(0x1p-70_x, precision);
            const MPModel mapping({coordinates[0u] + shift});
            const MPModel conditioning({coordinates[1u]});
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const auto a = prepare_mp_taylor_picard_candidate(ordinary, field, erased, chart);
            const auto b = prepare_mp_graded_picard_candidate(graded, field, erased, chart);
            // A malformed global error must never tighten the native proof,
            // even if the arithmetic of all generated maps is correct.
            ARIADNE_TESTING_REQUIRE(a.global_errors.has_value());
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            auto malformed = a;
            malformed.global_errors = std::vector<FloatMP>{FloatMP(0u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(ordinary.bounder(), malformed, initial));
            malformed.global_errors = std::vector<FloatMP>{FloatMP(-1, precision)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(ordinary.bounder(), malformed, initial));
            malformed.global_errors = std::vector<FloatMP>{};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(ordinary.bounder(), malformed, initial));

            auto malformed_graded = b;
            malformed_graded.trial_radii = std::vector<FloatMP>{FloatMP(0u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_graded_picard_observation(malformed_graded, initial));
            const auto halves = domain.split(0u);
            for (const auto& leaf : {domain, halves.first, halves.second}) {
                const auto states = carried_argument_range(mapping, domain, leaf);
                const auto params = carried_conditioning_range(conditioning, parameters, domain, leaf);
                const auto enclosing = enclosing_function_chart(states, initial, precision);
                ARIADNE_TESTING_PROVE(Dyadic(enclosing[0u].lower_bound()) < Dyadic(states[0u].lower_bound().raw()));
                ARIADNE_TESTING_PROVE(Dyadic(enclosing[0u].upper_bound()) > Dyadic(states[0u].upper_bound().raw()));
                const auto ap = evaluate_mp_taylor_picard_native_observation(ordinary.bounder(), a, states, params);
                const auto bp = evaluate_mp_graded_picard_native_observation(b, states, params);
                ARIADNE_TESTING_REQUIRE(ap.has_value());
                ARIADNE_TESTING_REQUIRE(bp.has_value());
                // The existence proof must use the actual native carried
                // rectangle, not the outward DP subdomain of the Taylor model.
                const auto direct = ordinary.bounder().try_compute_fixed_mp(field,
                    cast_singleton(states), StepSizeType(0u), cast_singleton(params), false, h, precision);
                ARIADNE_TESTING_REQUIRE(direct.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(ap->solution_bound.dimension(), direct->size());
                for (SizeType i = 0u; i != direct->size(); ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(ap->solution_bound[i].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(ap->solution_bound[i].upper_bound().raw().precision(), precision);
                    ARIADNE_TESTING_PROVE(refines(cast_singleton(ap->solution_bound[i]), (*direct)[i]));
                    ARIADNE_TESTING_PROVE(refines((*direct)[i], cast_singleton(ap->solution_bound[i])));
                }
                auto pa = a.point;
                auto pb = b.point();
                pa.model(0u).set_error(FloatMPError(ap->radii[0u]));
                pb.model(0u).set_error(FloatMPError(bp->radii[0u]));
                ARIADNE_TESTING_EXPECT_EQUAL(ap->radii[0u].precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(bp->radii[0u].precision(), precision);
                for (const auto& endpoint : {leaf[0u].lower_bound(), leaf[0u].upper_bound()}) {
                    const B sample = B(Dyadic(endpoint), precision) + shift;
                    for (const auto& parameter : {leaf[1u].lower_bound(), leaf[1u].upper_bound()}) {
                        const B param(Dyadic(parameter), precision);
                        const B elapsed(Dyadic(h), precision);
                        const B expected = sample * exp(param * elapsed);
                        ARIADNE_TESTING_PROVE(refines(expected, pa(Vector<B>{sample, elapsed, param})[0u]));
                        ARIADNE_TESTING_PROVE(refines(expected, pb(Vector<B>{sample, elapsed, param})[0u]));
                    }
                }
            }
            const RangeBox outside(UpperBoxType(ExactBoxType{{0.0_x, 0.25_x}}), precision);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                enclosing_function_chart(outside, initial, precision));
        }
    }

    //! \brief Reject mixed precision before the shared Picard Jacobian arithmetic.
    void test_mp_picard_propagation_precision() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using RangeBox = MPModel::RangeType;
        const ExactBoxType initial{{0.125_x, 0.25_x}}, parameters{{0.5_x, 0.75_x}};
        const StepSizeType h(0.03125_x);
        const auto tube = product(initial, ExactIntervalType(0u, h), parameters);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*p});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto coordinates = MPModel::identity(tube, TrivialSweeper<FloatMP>(precision));
            const MPModel point({coordinates[0u]});
            const MPModel defect({coordinates[0u] - coordinates[0u]});
            const TypedPicardUpdateEvidence<MPModel> update{point, defect};
            const RangeBox states(UpperBoxType(initial), precision);
            const RangeBox params(UpperBoxType(parameters), precision);
            const RangeBox wrong_states(UpperBoxType(initial), other);
            const RangeBox wrong_params(UpperBoxType(parameters), other);
            const FloatMP duration(Dyadic(h), precision), radius(0.125_x, precision);
            const std::vector<FloatMP> errors{radius};
            const auto next = picard_propagate(field, update, tube, states, duration, errors, &params);
            ARIADNE_TESTING_REQUIRE(next.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(next->size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL((*next)[0u].precision(), precision);
            // The defect is zero and the state derivative is p in [1/2,3/4].
            ARIADNE_TESTING_PROVE((*next)[0u] >= FloatMP(0.0029296875_x, precision));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, wrong_states, duration, errors, &params));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, states, duration, errors, &wrong_params));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, states, FloatMP(Dyadic(h), other), errors, &params));
            const std::vector<FloatMP> wrong_errors{FloatMP(0.125_x, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, states, duration, wrong_errors, &params));
            const auto wrong_coordinates = MPModel::identity(tube, TrivialSweeper<FloatMP>(other));
            const TypedPicardUpdateEvidence<MPModel> wrong_update{point,
                MPModel({wrong_coordinates[0u] - wrong_coordinates[0u]})};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, wrong_update, tube, states, duration, errors, &params));
        }
    }

    //! \brief Shared native order/refinement decision boundaries.
    void test_shared_picard_native_selection() {
        using namespace Ariadne::IntegrationDetail;
        const auto check = [&]<class Raw>(const Raw& threshold, const Raw& delta) {
            const auto pr = threshold.precision();
            const Raw zero(0u, pr), one(1u, pr);
            const auto low = sub(Raw::ROUND_DOWNWARD, threshold, delta);
            const auto high = add(Raw::ROUND_UPWARD, threshold, delta);
            ARIADNE_TESTING_PROVE(picard_order_budget_met(std::vector<Raw>{low, zero}, threshold, 2u, 2u));
            ARIADNE_TESTING_PROVE(!picard_order_budget_met(std::vector<Raw>{low, zero}, threshold, 1u, 2u));
            ARIADNE_TESTING_PROVE(!picard_order_budget_met(std::vector<Raw>{low, threshold}, threshold, 2u, 2u));
            ARIADNE_TESTING_PROVE(!picard_order_budget_met(std::vector<Raw>{high, zero}, threshold, 2u, 2u));
            // Exact fractional improvement of 1/2 is inclusive. A radius
            // just above the halfway point fails, even below DP resolution.
            ARIADNE_TESTING_PROVE(picard_refinement_improved(std::vector<Raw>{one},
                std::vector<Raw>{threshold}, 0.5_x));
            ARIADNE_TESTING_PROVE(!picard_refinement_improved(std::vector<Raw>{one},
                std::vector<Raw>{high}, 0.5_x));
            ARIADNE_TESTING_PROVE(picard_refinement_improved(std::vector<Raw>{zero, one},
                std::vector<Raw>{zero, low}, 0.5_x));
            ARIADNE_TESTING_PROVE(!picard_refinement_improved(std::vector<Raw>{zero},
                std::vector<Raw>{zero}, 0.5_x));
        };
        // A replay tail must use its own outputs and the production stopping
        // rule. A zero defect and a half-contraction give exact dyadic radii.
        const auto check_tail = [this]<class Raw>(const Raw& one) {
            const auto pr = one.precision();
            const Raw zero(0u, pr), half(0.5_x, pr);
            const TypedPicardBoundedImageReplay<Raw> contraction(
                TypedPicardRadiusKernel<Raw>{one, {half}, {zero}}, {one});
            const auto tail = picard_replay_refinement_tail(contraction, {one}, 2u, 4u, 0.25_x);
            ARIADNE_TESTING_REQUIRE(tail.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(tail->updates, 3u);
            ARIADNE_TESTING_PROVE(tail->radii[0u] == Raw(0.125_x, pr));
            const auto stopped = picard_replay_refinement_tail(contraction, {one}, 1u, 0u, 0.75_x);
            ARIADNE_TESTING_REQUIRE(stopped.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(stopped->updates, 1u);
            ARIADNE_TESTING_PROVE(stopped->radii[0u] == half);
            const TypedPicardBoundedImageReplay<Raw> outside(
                TypedPicardRadiusKernel<Raw>{one, {half, zero, zero, one}, {zero, one}}, {one, one});
            // First component improves, second exceeds the cap: the second
            // application must refuse this new input rather than reuse a native one.
            ARIADNE_TESTING_PROVE(!picard_replay_refinement_tail(outside, {one, one}, 1u, 4u, 0.25_x).has_value());
            ARIADNE_TESTING_PROVE(picard_refinement_should_continue(std::vector<Raw>{one},
                std::vector<Raw>{one}, 0u, 1u, 0.25_x));
        };
        check_tail(FloatDP(1u, dp));
        check_tail(FloatMP(1u, MultiplePrecision(128_bits)));
        check(FloatDP(0.5_x, dp), FloatDP(0x1p-52_x, dp));
        for (const MultiplePrecision pr : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP delta(pr.bits() == 53u ? 0x1p-52_x :
                pr.bits() == 128u ? 0x1p-80_x : 0x1p-160_x, pr);
            check(FloatMP(0.5_x, pr), delta);
        }
        const MultiplePrecision p(128_bits), q(256_bits);
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            picard_order_budget_met(std::vector<FloatMP>{FloatMP(0u, q)}, FloatMP(1u, p), 1u, 0u));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            picard_refinement_improved(std::vector<FloatMP>{FloatMP(1u, p)},
                std::vector<FloatMP>{FloatMP(0u, q)}, 0.5_x));
    }

    //! \brief The native MP tolerance, not the legacy DP configuration,
    //! selects the retained finite Picard update sequence.
    void test_mp_picard_native_order_tolerance() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), bound};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::identity(initial, sweeper));
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator solver(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(0u), MaximumTemporalOrder(4u));
            solver.set_function_factory(factory);
            const auto broad = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart,
                FloatMP(2u, precision));
            const auto strict = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart,
                FloatMP(0x1p-70_x, precision));
            ARIADNE_TESTING_REQUIRE(broad.global_bound.has_value());
            ARIADNE_TESTING_REQUIRE(strict.global_bound.has_value());
            // x-x is identically zero as a mathematical function, but
            // subtracting two Taylor enclosures need not cancel their
            // independent uniform remainders. Observe the actual arithmetic
            // separately from the producer's order-selection operation.
            const auto wide_domain = product(initial,
                ExactIntervalType(StepSizeType(0u) - h, h), ExactBoxType(0u));
            const FlowStepModelType projection = factory.create_projection(wide_domain, range(0u, 1u));
            const FlowStepModelType arguments = factory.create_projection(wide_domain, range(2u, 2u));
            FlowStepModelType enclosure = factory.create_constants(wide_domain, cast_singleton(bound));
            std::vector<FloatMP> previous_radii;
            for (SizeType iteration = 0u; iteration != 4u; ++iteration) {
                const auto* concrete = dynamic_cast<const MPModel*>(enclosure.raw_pointer());
                ARIADNE_TESTING_REQUIRE(concrete != nullptr);
                previous_radii.push_back(concrete->model(0u).error().raw());
                enclosure = antiderivative(compose(field, join(enclosure, arguments)), 1u) + projection;
            }
            const auto expected_updates = [&](const FloatMP& tolerance) {
                for (SizeType i = 0u; i != previous_radii.size(); ++i)
                    if (previous_radii[i] < tolerance) return i + 1u;
                return SizeType(previous_radii.size());
            };
            const FloatMP broad_limit(2u, precision), strict_limit(0x1p-70_x, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(broad.updates.size(), expected_updates(broad_limit));
            ARIADNE_TESTING_EXPECT_EQUAL(strict.updates.size(), expected_updates(strict_limit));
            ARIADNE_TESTING_EXPECT_EQUAL(broad.updates.size(), 1u);
            ARIADNE_TESTING_PROVE(strict.updates.size() > broad.updates.size());
            // Equality at the previous radius must not terminate the loop.
            const auto equality = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart,
                previous_radii.front());
            ARIADNE_TESTING_EXPECT_EQUAL(equality.updates.size(), expected_updates(previous_radii.front()));
            ARIADNE_TESTING_PROVE(equality.updates.size() > 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(strict.point.precision(), precision);
        }
    }

    void test_mp_picard_common_producer() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using Feedback = TypedNativeProposalFeedback<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto chart = product(initial, parameters);
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*p});
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B shift(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const MPModel mapping({coordinates[0u] + shift});
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, erased, StepSizeType(0u), suggest(h), parameters));
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.125_x, precision);
            auto first = make_mp_picard_producer(ordinary, limit);
            auto second = make_mp_picard_producer(graded, limit);
            // Public native dispatch: fresh projection and adaptive continuation.
            // These calls do not use the internal qualification switch.
            for (const IntegratorBase* solver : {static_cast<const IntegratorBase*>(&ordinary),
                                                static_cast<const IntegratorBase*>(&graded)}) {
                const ValidatedIntegrationRequest fresh_request(field, initial, StepSizeType(0u), suggest(h), parameters);
                const auto fresh = solver->step_native(fresh_request, limit);
                const auto* fresh_endpoint = dynamic_cast<const MPModel*>(fresh.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(fresh_endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh_endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh_endpoint->domain(), chart);
                ARIADNE_TESTING_PROVE(fresh.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(fresh.time_step() <= h);
                // The public native tube is per-request, not inherited
                // numerical history. Keep its MP-only endpoint and the
                // exact prescribed duration through fixed preparation.
                const Dyadic delta(FloatMP(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision));
                const Vector<B> supplied{B(Dyadic(-1), Dyadic(2u) + delta, precision)};
                const auto bounded = fresh_request.with_native_mp_bounding_box(supplied);
                ARIADNE_TESTING_PROVE(!bounded.step_size_is_maximum());
                ARIADNE_TESTING_PROVE(!bounded.has_bounding_box());
                ARIADNE_TESTING_PROVE(bounded.has_native_mp_bounding_box());
                ARIADNE_TESTING_PROVE(bounded.has_state_bound_constraint());
                const FixedNumericalRequest fixed_bounded(bounded);
                ARIADNE_TESTING_EXPECT_EQUAL(fixed_bounded.native_mp_bounding_box()[0u].upper_raw(),
                    supplied[0u].upper_raw());
                const auto bounded_step = solver->step_native(bounded, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_step.time_step(), h);
                ARIADNE_TESTING_PROVE(refines(cast_singleton(bounded_step.native_reach<FloatMP>()[0u]), supplied[0u]));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(bounded));
                const MultiplePrecision wrong_pr(precision.bits() == 53u ? 128_bits : 53_bits);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(bounded, FloatMP(0.125_x, wrong_pr)));
                const ValidatedIntegrationRequest continuation(field, fresh, suggest(h));
                const auto bounded_continuation = continuation.with_native_mp_bounding_box(supplied);
                const auto bounded_next = solver->step_native(bounded_continuation, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_next.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_next.initial_time(), fresh.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_next.evolve_model().domain(), chart);
                ARIADNE_TESTING_PROVE(refines(cast_singleton(bounded_next.native_reach<FloatMP>()[0u]), supplied[0u]));
                const auto next = solver->step_native(continuation, limit);
                const auto* endpoint = dynamic_cast<const MPModel*>(next.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), fresh.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(next.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_PROVE(next.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(next.time_step() <= h);
                for (const auto& a : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
                        const B elapsed(Dyadic(next.final_time()), precision);
                        ARIADNE_TESTING_PROVE(refines(state * exp(parameter * elapsed),
                            (*endpoint)(Vector<B>{state, parameter})[0u]));
                    }
                }
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(fresh_request, FloatMP(0u, precision)));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(continuation, FloatMP(0.125_x,
                        MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits))));
            }
            // Reject mixed bit counts rather than silently rounding either
            // the carried model or the configured native tolerance.
            const MultiplePrecision other_precision(precision.bits() == 53u ? 128_bits : 53_bits);
            const FloatMP mismatched_limit(0.125_x, other_precision);
            for (auto* incompatible : {first.get(), second.get()}) {
                const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other_precision);
                // The chart has two arguments, but only its first
                // coordinate is a physical state; the second is a fixed
                // parameter. Preserve that distinction at the other precision.
                const auto other_coordinates = MPModel::identity(chart, other_sweeper);
                const MPModel other_native({other_coordinates[0u]});
                const ValidatedVectorMultivariateFunctionPatch other_mapping(other_native);
                const auto other_request = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, other_mapping, StepSizeType(0u), suggest(h), parameters));
                ARIADNE_TESTING_EXPECT_EQUAL(other_request.initial().dimension(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(other_request.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    incompatible->generate(FixedNumericalRequest(other_request), 0u, std::nullopt));
            }
            auto wrong_first = make_mp_picard_producer(ordinary, mismatched_limit);
            auto wrong_second = make_mp_picard_producer(graded, mismatched_limit);
            for (auto* incompatible : {wrong_first.get(), wrong_second.get()}) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    incompatible->generate(FixedNumericalRequest(request), 0u, std::nullopt));
            }
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                make_mp_picard_producer(ordinary, FloatMP(0u, precision)));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                make_mp_picard_producer(graded, FloatMP(0u, precision)));
            NumericalProducerTestAccess::enable(ordinary, 1u, ParameterPartitionPolicy::STATIC);
            NumericalProducerTestAccess::enable(graded, 1u, ParameterPartitionPolicy::STATIC);
            for (auto* producer : {first.get(), second.get()}) {
                const IntegratorBase& solver = producer == first.get()
                    ? static_cast<const IntegratorBase&>(ordinary)
                    : static_cast<const IntegratorBase&>(graded);
                const auto seed = ParameterPartition(chart).certify(erased, 1u,
                    [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
                    ParameterPartitionPolicy::STATIC);
                ARIADNE_TESTING_REQUIRE(seed.has_value());
                const auto prepare = [&](const StepSizeType& duration, SizeType slot, const std::optional<Feedback>& feedback) {
                    ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                    auto candidate = producer->generate(FixedNumericalRequest(request), slot, feedback);
                    ARIADNE_TESTING_REQUIRE(candidate != nullptr);
                    return NumericalCandidateHandle{std::move(candidate)};
                };
                const auto prove = [&](const NumericalCandidateHandle& candidate, const ExactBoxType& leaf) {
                    return producer->certify(*candidate.value, leaf);
                };
                TypedNativeParameterStepTrial<FloatMP> trial{h, producer->minimum_duration(), false, 1u,
                    ParameterPartitionPolicy::STATIC, limit};
                const auto accepted = certify_native_parameter_step(chart, seed, trial, prepare, prove);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates.size(), 2u);
                for (const auto& leaf : accepted.certificates) {
                    ARIADNE_TESTING_EXPECT_EQUAL(leaf.evidence.errors.endpoint[0u].precision(), precision);
                    ARIADNE_TESTING_REQUIRE(leaf.evidence.carried_errors.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(leaf.evidence.carried_errors->endpoint[0u].precision(), precision);
                }
                const auto maps = producer->assemble(*accepted.candidate.value, accepted.certificates);
                ARIADNE_TESTING_REQUIRE(maps.fresh != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(maps.fresh->points->endpoint.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(maps.fresh->correction.endpoint[0u].precision(), precision);
                ARIADNE_TESTING_REQUIRE(maps.fresh->interval_composition != nullptr);
                const auto& operands = *maps.fresh->interval_composition;
                ARIADNE_TESTING_EXPECT_EQUAL(operands.endpoint.point.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(operands.endpoint.arguments.precision(), precision);
                ARIADNE_TESTING_REQUIRE(!maps.fresh->symbolic_native_time_index.has_value());
                ARIADNE_TESTING_REQUIRE(!maps.fresh->output_compression.has_value());
                const auto replay = assemble_typed_native_additive_maps(
                    prepare_native_additive_maps(operands), maps.fresh->correction,
                    maps.initial_time, maps.time_index, maps.has_explicit_time,
                    maps.constant_parameters, maps.time_offset);
                const auto* replay_endpoint = dynamic_cast<const MPModel*>(replay.endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(replay_endpoint != nullptr);
                const auto* endpoint = dynamic_cast<const MPModel*>(maps.endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).error().raw(), replay_endpoint->model(0u).error().raw());
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), chart);
                ARIADNE_TESTING_REQUIRE(maps.reaches.size() == 1u);
                const auto* reach = dynamic_cast<const MPModel*>(maps.reaches[0u].raw_pointer());
                ARIADNE_TESTING_REQUIRE(reach != nullptr);
                // All assembled branches may agree with each other while
                // disagreeing with the certified precision. Reject before
                // range materialization or completion.
                const auto wrong_precision = precision == MultiplePrecision(128_bits)
                    ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
                const Sweeper<FloatMP> wrong_sweeper = TrivialSweeper<FloatMP>(wrong_precision);
                // Direct assembly must reject malformed evidence before
                // invoking any producer arithmetic on its operands.
                auto invalid_certificates = accepted.certificates;
                invalid_certificates.front().evidence.carried_errors =
                    TypedNativeParameterErrorEnvelope<FloatMP>{{{FloatMP(0u, wrong_precision)}},
                                                               {FloatMP(0u, wrong_precision)}};
                // Borrow the immutable candidate's splitting map without
                // copying its unique ownership.
                using AssemblyEvidence = std::decay_t<decltype(accepted.certificates.front().evidence)>;
                const CertifiedNativeParameterStep<BoundingCandidate, AssemblyEvidence> invalid_covering{
                    accepted.duration, BoundingCandidate{accepted.duration, accepted.candidate.splitting_map()},
                    accepted.partition, std::move(invalid_certificates),
                    accepted.temporal_retries, accepted.proof_counts};
                SizeType invalid_assembly_calls = 0u;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(invalid_covering,
                        [&](const auto&, const auto&) {
                            ++invalid_assembly_calls;
                            return maps;
                        }));
                ARIADNE_TESTING_EXPECT_EQUAL(invalid_assembly_calls, 0u);
                auto wrong_maps = maps;
                const auto wrong_coordinates = MPModel::identity(chart, wrong_sweeper);
                const MPModel wrong_endpoint({wrong_coordinates[0u]});
                wrong_maps.endpoint = ValidatedVectorMultivariateFunctionPatch(wrong_endpoint);
                wrong_maps.reaches[0u] = ValidatedVectorMultivariateFunctionPatch(
                    embed(wrong_endpoint, ExactIntervalType(0u, h)));
                wrong_maps.fresh.reset();
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_maps; }));

                auto wrong_fresh = maps;
                auto mutated_evidence = std::make_shared<TypedNativeParameterFreshEvidence<FloatMP>>(*maps.fresh);
                const FloatMP wrong_radius(0u, wrong_precision);
                mutated_evidence->correction = TypedNativeParameterErrorEnvelope<FloatMP>{{{wrong_radius}}, {wrong_radius}};
                wrong_fresh.fresh = mutated_evidence;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_fresh; }));
                mutated_evidence = std::make_shared<TypedNativeParameterFreshEvidence<FloatMP>>(*maps.fresh);
                auto mutated_points = std::make_shared<TypedNativeParameterAdditiveMaps<MPModel>>(*mutated_evidence->points);
                mutated_points->endpoint = MPModel::identity(mutated_points->endpoint.domain(), wrong_sweeper);
                mutated_evidence->points = std::move(mutated_points);
                wrong_fresh.fresh = mutated_evidence;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_fresh; }));

                mutated_evidence = std::make_shared<TypedNativeParameterFreshEvidence<FloatMP>>(*maps.fresh);
                auto replay_operands = std::make_shared<TypedNativeParameterAdditiveComposition<MPModel>>(
                    *mutated_evidence->interval_composition);
                replay_operands->endpoint.arguments = MPModel::identity(
                    replay_operands->endpoint.arguments.domain(), wrong_sweeper);
                mutated_evidence->interval_composition = replay_operands;
                wrong_fresh.fresh = mutated_evidence;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_fresh; }));

                const auto completed = assemble_certified_native_step<FloatMP>(accepted,
                    [&](const auto&, const auto&) { return maps; });
                const auto& step = completed.step;
                ARIADNE_TESTING_REQUIRE(completed.fresh != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(completed.partition.domain(), chart);
                const auto expected_tube = reach->range();
                const auto expected_end = endpoint->range();
                const auto check_bounds = [&](const auto& actual, const auto& expected, const UpperBoxType& view) {
                    ARIADNE_TESTING_REQUIRE(actual.dimension() == expected.dimension());
                    for (SizeType j = 0u; j != actual.dimension(); ++j) {
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].lower_bound().raw(), expected[j].lower_bound().raw());
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].upper_bound().raw(), expected[j].upper_bound().raw());
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].lower_bound().raw().precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].upper_bound().raw().precision(), precision);
                        ARIADNE_TESTING_PROVE(Dyadic(view[j].lower_bound().raw()) <= Dyadic(actual[j].lower_bound().raw()));
                        ARIADNE_TESTING_PROVE(Dyadic(view[j].upper_bound().raw()) >= Dyadic(actual[j].upper_bound().raw()));
                    }
                };
                check_bounds(step.native_reach<FloatMP>(), expected_tube, step.reach());
                check_bounds(step.native_evolve<FloatMP>(), expected_end, step.evolve());
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, step.native_reach<FloatDP>());
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, step.native_evolve<FloatDP>());
                // Exercise the common IntegratorBase transaction with
                // actual native evidence and inherited partition geometry.
                SizeType completions = 0u;
                const PreparedNumericalStep prepared(request);
                const auto generate_fixed = [&](const ValidatedIntegrationRequest& fixed, SizeType slot,
                                                const std::optional<Feedback>& feedback)
                    -> std::optional<NumericalCandidateHandle> {
                    ARIADNE_TESTING_EXPECT_EQUAL(fixed.time_step(), h);
                    ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
                    ARIADNE_TESTING_PROVE(!fixed.inherited_parameter_partition().has_value());
                    return generate_prepared_numerical_candidate(*producer, prepared, fixed, slot, feedback);
                };
                const auto before_assembly = [] {};
                const auto after_assembly = [](const auto&, const auto&) {};
                const auto complete = [&](ValidatedIntegrationStep& tentative,
                                           const TypedNativeParameterFreshEvidence<FloatMP>& fresh) {
                    ++completions;
                    ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->subdomains().size(), 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(fresh.correction.endpoint[0u].precision(), precision);
                    check_bounds(tentative.native_evolve<FloatMP>(), expected_end, tentative.evolve());
                    return true;
                };
                // Completion must not replace the structured maps with
                // another precision even if its native box metadata still
                // advertises the original bit count. The replacement keeps
                // the same state dimension, chart, duration and time index.
                const std::function<bool(ValidatedIntegrationStep&)> change_maps =
                    [&](ValidatedIntegrationStep& tentative) {
                        auto replacement_maps = wrong_maps;
                        auto replacement = materialize_native_step_maps(h, replacement_maps);
                        wrong_maps.retain_native_bounds(replacement,
                            {tentative.native_reach<FloatMP>(), tentative.native_evolve<FloatMP>()});
                        tentative = std::move(replacement);
                        return true;
                    };
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                        solver, prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                        generate_fixed, before_assembly, after_assembly, change_maps, &seed));

                // Conversely the native boxes may not silently change bits
                // while leaving all structured maps at the correct precision.
                const std::function<bool(ValidatedIntegrationStep&)> change_bounds =
                    [&](ValidatedIntegrationStep& tentative) {
                        maps.retain_native_bounds(tentative, native_step_map_bounds(wrong_maps));
                        return true;
                    };
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                        solver, prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                        generate_fixed, before_assembly, after_assembly, change_bounds, &seed));

                const auto committed = NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                    solver, prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                    generate_fixed, before_assembly, after_assembly, std::function<bool(ValidatedIntegrationStep&)>{},
                    &seed, complete);
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                ARIADNE_TESTING_REQUIRE(committed.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(committed.parameter_partition()->subdomains().size(), 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(committed.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(committed.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(committed.time_step(), h);
                check_bounds(committed.native_reach<FloatMP>(), expected_tube, committed.reach());
                check_bounds(committed.native_evolve<FloatMP>(), expected_end, committed.evolve());

                // Continue through the public request constructor, not a
                // reconstructed box or manually lifted parameter chart.
                const ValidatedIntegrationRequest next_request(field, committed, suggest(h));
                ARIADNE_TESTING_PROVE(next_request.has_initial_mapping());
                ARIADNE_TESTING_REQUIRE(next_request.inherited_parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(next_request.initial_mapping().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(next_request.initial_time(), h);
                const auto* inherited_model = dynamic_cast<const MPModel*>(next_request.initial_mapping().raw_pointer());
                ARIADNE_TESTING_REQUIRE(inherited_model != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(inherited_model->precision(), precision);
                const PreparedNumericalStep next_prepared(next_request);
                const auto generate_next = [&](const ValidatedIntegrationRequest& fixed, SizeType slot,
                                               const std::optional<Feedback>& feedback) {
                    return generate_prepared_numerical_candidate(*producer, next_prepared, fixed, slot, feedback);
                };
                const auto continued = NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                    solver, next_prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                    generate_next, before_assembly, after_assembly);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), h);
                ARIADNE_TESTING_PROVE(continued.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(continued.time_step() <= h);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->subdomains().size(), 2u);
                const auto* continued_endpoint = dynamic_cast<const MPModel*>(continued.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(continued_endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(continued_endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(continued_endpoint->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                for (const auto& a : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
                        const B elapsed(Dyadic(h), precision), middle(Dyadic(hlf(h)), precision);
                        ARIADNE_TESTING_PROVE(refines((state + shift) * exp(parameter * elapsed),
                            (*endpoint)(Vector<B>{state, parameter})[0u]));
                        ARIADNE_TESTING_PROVE(refines((state + shift) * exp(parameter * middle),
                            maps.reaches[0u](Vector<B>{state, parameter, middle})[0u]));
                        const B total(Dyadic(continued.final_time()), precision);
                        ARIADNE_TESTING_PROVE(refines((state + shift) * exp(parameter * total),
                            (*continued_endpoint)(Vector<B>{state, parameter})[0u]));
                    }
                }
            }
        }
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
};

} // namespace

int main(int argc, char** argv) {
    // Default CTest execution registers the entire suite; --case selects
    // one exact named regression for local diagnosis.
    std::string selected;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && std::string_view(argv[1]) == "--case") {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << "--case requires an exact Picard evidence test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_picard_evidence"
        : "test_picard_evidence." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define PICARD_EVIDENCE_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestPicardEvidence, method);    \
        ++registered;                                                            \
    }
#include "picard_evidence_cases.inc"
#undef PICARD_EVIDENCE_CASE
    if (registered == 0u) {
        std::cerr << "Unknown Picard evidence test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
