/***************************************************************************
 *            tests/test_coordinated_integration_controller.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file tests/test_coordinated_integration_controller.cpp
 *  @brief Exercise the public continuation controller without private headers.
 */

#include "ariadne-integration.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

using X = FloatDPBounds;

//! \brief Public numerical configuration, certificates and transactional history.
class TestCoordinatedIntegrationController : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Force one temporal retry with a known native scalar radius.
    void test_public_controller() {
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
        const ExactBoxType domain{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(16u);
        const auto state = SymbolicTaylorState::identity(domain, sweeper, policy);
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(2u, 1),
            EffectiveScalarMultivariateFunction::constant(2u, 1)};
        const UpperBoxType bound{{-1, 1}, {-1, 1}};
        const std::vector<FloatDP> targets{budget, budget};
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::nullopt, targets}, 2u, true,
            CoordinatedDurationConfiguration{h, 2u}};

        for (const bool affine: {false, true}) {
            RadiusSolver solver;
            solver.set_remainder_policy(policy);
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

            auto fork = controller;
            fork.reset_history();
            ARIADNE_TESTING_PROVE(fork.propose_maximum_duration(h) == h);
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            const auto reset_summary = fork.last_attempt_summary();
            ARIADNE_TESTING_PROVE(reset_summary.accepted);
            fork = controller;
            ARIADNE_TESTING_PROVE(fork.propose_maximum_duration(h) == hlf(h));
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
            ARIADNE_TESTING_EXPECT_EQUAL(continued.step->initial_time(), result.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.step->time_step(), hlf(h));
            const auto continued_summary = controller.last_attempt_summary();
            ARIADNE_TESTING_PROVE(continued_summary.accepted);
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_coordinated_integration_controller");
    ARIADNE_TESTING_ADD_TEST(TestCoordinatedIntegrationController, test_public_controller);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
