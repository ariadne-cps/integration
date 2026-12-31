/***************************************************************************
 *            tests/test_posterior_taylor_integrator.cpp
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

/** @file tests/test_posterior_taylor_integrator.cpp
 *  @brief Analytic tests of the independent classical posterior backend.
 */

#include <string_view>

#include "function/taylor_function.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;

//! \brief Evaluate a native local or composed map without discarding dependencies.
X evaluate_point(const ValidatedVectorMultivariateFunctionPatch& patch, const Vector<X>& input) {
    const auto* native = dynamic_cast<const P*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Expected a native posterior Taylor patch");
    }
    return (*native)(input)[0u];
}

//! \brief Analytic enclosures, correction, time layout and failure semantics.
class TestPosteriorTaylorIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Genuinely nonlinear differential defect, not an affine exact solve.
    void test_nonlinear() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType h(0.25_x);
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-6), SpacialOrder(6u), TemporalOrder(4u));
        const auto result = solver.step(field, domain, h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_models().size(), 1u);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == domain);
        for (const X& initial: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
            const Vector<X> point(1u, initial);
            for (const StepSizeType& elapsed: {StepSizeType(0u), StepSizeType(0.125_x), h}) {
                const X exact = initial / (X(1u, dp) - initial * X(elapsed, dp));
                const auto sections = result.reach_sections(elapsed);
                ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 1u);
                for (const auto& section: sections) {
                    const X actual = evaluate_point(section, point);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
                }
            }
            const X exact = initial / (X(1u, dp) - initial * X(h, dp));
            const X actual = evaluate_point(result.evolve_model(), point);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
        }
        const auto* native = dynamic_cast<const P*>(result.evolve_model().raw_pointer());
        ARIADNE_TESTING_PROVE(native != nullptr);
        if (native != nullptr) {
            ARIADNE_TESTING_PROVE(native->error().raw() > FloatDP(0u, dp));
            ARIADNE_TESTING_PROVE(native->error().raw() <= (X(1u, dp) / X(1000000u, dp)).upper_raw());
        }
    }

    //! \brief Two ordinary timed steps retain the original fixed parameter.
    void test_timed_continuation() {
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {time + parameter};
        const ExactBoxType initial{
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const StepSizeType start(0.5_x);
        const StepSizeType h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        };
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, start, h, parameters, bound));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == product(initial, parameters));
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), start + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), start + h + h);
        for (const X& fixed: {X(0.25_x, dp), X(0.5_x, dp)}) {
            const Vector<X> point({X(0.125_x, dp), fixed});
            for (const StepSizeType& elapsed: {h, h + StepSizeType(0.0625_x), h + h}) {
                const X t(elapsed, dp);
                const X exact = point[0u] + t * (X(start, dp) + fixed) + sqr(t) / X(2u, dp);
                const auto sections = second.reach_sections(start + elapsed);
                ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 1u);
                for (const auto& section: sections) {
                    const X actual = evaluate_point(section, point);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
                    ARIADNE_TESTING_PROVE(sub(up, actual.upper_raw(), actual.lower_raw()) <
                                          (X(1u, dp) / X(1000000u, dp)).lower_raw());
                }
            }
            const X t(h + h, dp);
            const X exact = point[0u] + t * (X(start, dp) + fixed) + sqr(t) / X(2u, dp);
            const X actual = evaluate_point(second.evolve_model(), point);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
        }
    }

    //! \brief The same solver can propagate a nonzero carried symbolic remainder.
    void test_symbolic_continuation() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ExactBoxType domain{
            {-0.125_x, 0.125_x},
            {  0.25_x,   0.5_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const P coordinates = P::identity(domain, sweeper);
        const FloatDP nil(0u, dp);
        const FloatDP radius(0.015625_x, dp);
        const SymbolicTaylorState initial(P({coordinates[0u]}),
                                          SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, nil), Matrix<FloatDP>(1u, 1u, radius),
                                                                         Vector<FloatDP>(1u, nil)),
                                          SymbolicRemainderPolicy(32u));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {time + parameter};
        const StepSizeType start(0.5_x);
        const StepSizeType h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        };
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        const IntegratorInterface& common = solver;
        const auto first = symbolic_flow_step(common, field, initial, start, h, parameters, bound);
        const auto second = symbolic_flow_step(common, field, first.evolve_model(), first.final_time(), h, parameters, bound);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.75_x));
        const auto low = second.evolve_model()(Vector<X>({X(0u, dp), X(0.25_x, dp)}));
        const auto high = second.evolve_model()(Vector<X>({X(0u, dp), X(0.5_x, dp)}));
        ARIADNE_TESTING_PROVE(low[0u].lower_raw() <= FloatDP(0.203125_x, dp));
        ARIADNE_TESTING_PROVE(low[0u].upper_raw() >= FloatDP(0.234375_x, dp));
        ARIADNE_TESTING_PROVE(high[0u].lower_raw() <= FloatDP(0.265625_x, dp));
        ARIADNE_TESTING_PROVE(high[0u].upper_raw() >= FloatDP(0.296875_x, dp));
        ARIADNE_TESTING_PROVE(low[0u].upper_raw() < high[0u].lower_raw());
        const auto support = second.evolve_model().symbolic_remainder().support(Vector<FloatDP>(1u, FloatDP(1u, dp)));
        ARIADNE_TESTING_PROVE(support.raw() >= radius);
        ARIADNE_TESTING_PROVE(support.raw() < FloatDP(0.03125_x, dp));
    }

    //! \brief Reject a step past blowup and reduce an adaptive maximum step.
    void test_rejection_and_retry() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType initial{
            {1, 1.125_x}
        };
        const StepSizeType h(2u);
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-5));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(field, initial, h));
        const auto result = solver.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
        ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
        ARIADNE_TESTING_PROVE(result.time_step() < StepSizeType(0.5_x));
        const X x0(1.125_x, dp);
        const X exact = x0 / (X(1u, dp) - x0 * X(result.time_step(), dp));
        const X actual = evaluate_point(result.evolve_model(), Vector<X>(1u, x0));
        ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
        ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
        ARIADNE_TESTING_EXPECT_EXCEPTION(solver.step(field, initial, StepSizeType(0u)));
    }

    //! \brief A timed adaptive step whose duration underflows to zero is rejected.
    void test_timed_duration_underflow() {
        const EffectiveVectorMultivariateFunction timed_field{
            EffectiveScalarMultivariateFunction::coordinate(2u, 0u)};
        const ExactBoxType initial{
            {0.0_x, 1.0_x}
        };
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-3));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.step(ValidatedIntegrationRequest(timed_field, initial, StepSizeType(0u),
                                                                              suggest(StepSizeType(1, 1200u)),
                                                                              ExactBoxType(0u))));
    }

    //! \brief Fixed steps require exact DP representations of both h and h/2.
    void test_unrepresentable_fixed_duration() {
        const EffectiveVectorMultivariateFunction field{EffectiveScalarMultivariateFunction::constant(1u, 0u)};
        const ExactBoxType initial{
            {0, 0}
        };
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-3));
        const StepSizeType inexact = StepSizeType(1u) + StepSizeType(1, 54u);
        const StepSizeType inexact_half(3, 1074u);
        const StepSizeType vanishing_half(1, 1074u);
        for (const auto& duration: {inexact, inexact_half, vanishing_half}) {
            ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
                FlowTimeStepException, solver.step(field, initial, duration), "Taylor posterior step or radius is not representable");
        }
        const PosteriorTaylorIntegrator vanishing_radius{StepMaximumError(std::numeric_limits<double>::denorm_min())};
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, vanishing_radius.step(field, initial, StepSizeType(1u)),
            "Taylor posterior step or radius is not representable");
    }

    //! \brief Nonfinite intermediate enclosure bounds cannot certify a step.
    void test_nonfinite_correction_bounds() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const FloatDP largest = FloatDP::max(dp);
        const ExactBoxType zero{
            {0, 0}
        };
        const ExactBoxType maximal_point(1u, IntervalDomainType(largest, largest));
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-3));

        // At the largest finite state, either the candidate range is already
        // nonfinite or the outward expansion by the positive trial radius
        // overflows. Both are legitimate rejection points; a successful step
        // or a failure of an unrelated certificate check is not expected.
        const EffectiveVectorMultivariateFunction stationary{EffectiveScalarMultivariateFunction::constant(1u, 0u)};
        bool rejected_at_range_boundary = false;
        try {
            (void)solver.step(stationary, maximal_point, StepSizeType(1u));
        } catch (const FlowTimeStepException& error) {
            const std::string_view diagnostic(error.what());
            ARIADNE_TESTING_PROVE(diagnostic == "Nonfinite Taylor posterior patch range" ||
                                  diagnostic == "Nonfinite Taylor posterior trial domain");
            rejected_at_range_boundary = true;
        }
        ARIADNE_TESTING_PROVE(rejected_at_range_boundary);

        // The residual at zero is exact but its trial enclosure intersects the pole at one.
        const EffectiveVectorMultivariateFunction singular{x / (1 - x)};
        const PosteriorTaylorIntegrator wide_trial(StepMaximumError(2.0));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, wide_trial.step(singular, zero, StepSizeType(0.125_x)), "Inconclusive Taylor posterior Jacobian");

        // The stationary solution has zero defect, but the long horizon times the finite Jacobian overflows.
        const EffectiveVectorMultivariateFunction steep{8 * x};
        const PosteriorTaylorIntegrator linear_solver(StepMaximumError(1e-3), SpacialOrder(1u), TemporalOrder(1u));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, linear_solver.step(steep, zero, StepSizeType(0x1p1022_x)),
            "Nonfinite Taylor posterior correction bounds");

        // The linear drift stays finite at the endpoint. Enlarging the tube by the trial radius overflows.
        const EffectiveVectorMultivariateFunction drift{EffectiveScalarMultivariateFunction::constant(1u, 1.75_x)};
        const PosteriorTaylorIntegrator wide_radius(StepMaximumError(0x1p1022), SpacialOrder(1u), TemporalOrder(1u));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, wide_radius.step(drift, zero, StepSizeType(0x1p1023_x)),
            "Nonfinite Taylor posterior trial domain");

        // The uncertain drift has a finite rate enclosure, but integrating it gives an infinite candidate error.
        const FloatDP large_radius(0x1p1022_x, dp);
        const ValidatedVectorMultivariateFunction uncertain{
            ValidatedScalarMultivariateFunction::constant(1u, X(-large_radius, large_radius))};
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, linear_solver.step(uncertain, zero, StepSizeType(4u)), "Nonfinite Taylor candidate coefficients");
    }

    //! \brief Retrying stops at the iteration cap even while the minimum step is smaller.
    void test_correction_retry_cap() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction stiff{x * ExactDouble(0x1p100)};
        const ExactBoxType zero{
            {0, 0}
        };
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-3), SpacialOrder(1u), TemporalOrder(1u),
                                               MinimumStepSize(0x1p-100_x));
        const ValidatedIntegrationRequest request(stiff, zero, suggest(StepSizeType(1u)));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, solver.step(request), "Taylor posterior residual does not certify the requested step");
    }

    //! \brief Endpoint evaluation roundoff must fit the budget after path correction.
    void test_endpoint_roundoff_budget() {
        const EffectiveVectorMultivariateFunction drift{EffectiveScalarMultivariateFunction::constant(1u, 1u)};
        const ExactBoxType initial{
            {1, 1}
        };
        const StepSizeType duration(1, 52u);
        // The rounded midpoint introduces a path correction of 2^-53.
        // Endpoint evaluation contributes another 2^-53.
        const PosteriorTaylorIntegrator tight(StepMaximumError(0x1.8p-53), SpacialOrder(1u), TemporalOrder(1u));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            FlowTimeStepException, tight.step(drift, initial, duration), "Taylor posterior flow exceeds requested accuracy");

        const PosteriorTaylorIntegrator enough(StepMaximumError(0x1p-52), SpacialOrder(1u), TemporalOrder(1u));
        const auto step = enough.step(drift, initial, duration);
        const auto value = evaluate_point(step.evolve_model(), Vector<X>{X(1u, dp)});
        ARIADNE_TESTING_PROVE(refines(X(StepSizeType(1u) + duration, dp), value));
    }

    //! \brief An extreme initial state overflows the correction certificate.
    void test_extreme_state_overflow() {
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, ([&] {
                                          const auto sx = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
                                          const EffectiveVectorMultivariateFunction blowup = {sqr(sx)};
                                          const ExactBoxType huge_initial{
                                              {1e150_x, 1e150_x}
                                          };
                                          const PosteriorTaylorIntegrator solver(StepMaximumError(1e-3));
                                          return solver.step(blowup, huge_initial, StepSizeType(2u));
                                      }()));
    }

    //! \brief Malformed solver configuration and requests are rejected.
    void test_contract_violations() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType initial{
            {0.0_x, 1.0_x}
        };
        const StepSizeType h(0.125_x);
        // Invalid solver configuration is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, PosteriorTaylorIntegrator(StepMaximumError(0)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PosteriorTaylorIntegrator(StepMaximumError(1e-8), SpacialOrder(0u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PosteriorTaylorIntegrator(StepMaximumError(1e-8), SpacialOrder(6u), TemporalOrder(10u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PosteriorTaylorIntegrator(StepMaximumError(1e-3), SpacialOrder(6u),
                                                                TemporalOrder(6u), MinimumStepSize(0)));
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-3));
        // The timed, parameterised step overload is exercised.
        const EffectiveVectorMultivariateFunction timed_field{
            EffectiveScalarMultivariateFunction::coordinate(2u, 0u)};
        const auto timed = solver.step(timed_field, initial, StepSizeType(0u), h, ExactBoxType(0u));
        ARIADNE_TESTING_PROVE(timed.time_step() == h);
        ARIADNE_TESTING_PROVE(timed.has_explicit_time());

        // The direct step overload validates state, result and argument dimensions independently.
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, solver.step(field, ExactBoxType(0u), h), "field does not match state, time and parameters");
        const ExactBoxType two_states{
            {0, 1},
            {0, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, solver.step(timed_field, two_states, h), "field does not match state, time and parameters");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, solver.step(timed_field, initial, h), "field does not match state, time and parameters");
        const ExactBoxType unbounded(1u, IntervalDomainType(FloatDP(0u, dp), FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, solver.step(field, unbounded, h), "Nonfinite Taylor posterior argument domain");

        // An initial domain outside the supplied bound is rejected.
        const UpperBoxType tight{
            {0.5_x, 0.75_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(field, initial, h, tight)));
        // A flow exceeding the supplied bound is rejected.
        const UpperBoxType narrow{
            {-0.0625_x, 0.125_x}
        };
        const ExactBoxType small_initial{
            {0.0_x, 0.125_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.step(ValidatedIntegrationRequest(field, small_initial, h, narrow)));
        // A non-finite duration is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.step(field, initial, StepSizeType(FloatDP::inf(dp))));
        // Overflowing coefficients are rejected as non-finite.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const EffectiveVectorMultivariateFunction huge({x * dbl_max});
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, solver.step(huge, initial, h));
        // A multifunction field is rejected.
        BoxDomainType mf_domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using VectorModel = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        const VectorModel model({Scalar::coordinate(mf_domain, 0u, sweeper)});
        const ValidatedIntervalTaylorBoxMultifunctionDP multifunction(model);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(std::cref(multifunction), initial, h,
                                                                              UpperBoxType({
                                                                                  {-1, 1}
        }))));
        // An over-tight tolerance is rejected.
        const PosteriorTaylorIntegrator strict(StepMaximumError(1e-300));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, strict.step(field, initial, h));
        // A retry that would go below the minimum step is rejected.
        const auto sx = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction stiff = {sqr(sx)};
        const PosteriorTaylorIntegrator limited(StepMaximumError(1e-5), SpacialOrder(6u), TemporalOrder(6u),
                                                MinimumStepSize(0.5_x));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      limited.step(ValidatedIntegrationRequest(stiff, ExactBoxType({
                                                                                          {1, 1.125_x}
        }),
                                                                               suggest(StepSizeType(2u)))));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_posterior_taylor_integrator");
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_nonlinear);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_timed_continuation);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_symbolic_continuation);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_rejection_and_retry);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_timed_duration_underflow);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_unrepresentable_fixed_duration);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_nonfinite_correction_bounds);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_correction_retry_cap);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_endpoint_roundoff_budget);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_extreme_state_overflow);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorTaylorIntegrator, test_contract_violations);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
