/***************************************************************************
 *            tests/test_exponential_bounder.cpp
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

/** @file tests/test_exponential_bounder.cpp
 *  @brief Analytic and adaptive tests of residual-based exponential bounds.
 */

#include <limits>
#include <sstream>

#include "integration/exponential_bounder.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

using X = FloatDPBounds;

//! \brief Verify the bounder without relying on the nonlinear integrator.
class TestExponentialBounder : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief A rotated stiff linear field needs no full-Jacobian step restriction.
    void test_rotated_stiff() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction f = {
            -512.5_x * x + 511.5_x * y, 511.5_x * x - 512.5_x * y};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const StepSizeType requested(1u);
        const ExponentialBounder bounder;
        const auto computed = bounder.compute(f, domain, suggest(requested));
        ARIADNE_TESTING_EXPECT_EQUAL(computed.first, requested);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(domain), computed.second));
        ARIADNE_TESTING_PROVE(refines(computed.second, UpperBoxType({
                                                           {-0.25_x, 0.25_x},
                                                           {-0.25_x, 0.25_x}
        })));
        const auto linear = exponential_linear_part(f, domain);
        ARIADNE_TESTING_PROVE(linear[0u][0u].lower_raw() == FloatDP(-512.5_x, dp));
        ARIADNE_TESTING_PROVE(linear[0u][1u].upper_raw() == FloatDP(511.5_x, dp));
        const auto comparison = EulerBounder().compute(f, domain, suggest(requested));
        ARIADNE_TESTING_PROVE(comparison.first < requested);
    }

    //! \brief Certify a genuine nonlinear stiff scalar equation at h=1.
    //! \details For x'=-128*x+x*x, the exact solution at x0 is
    //! 128*x0*exp(-128*t)/(128-x0*(1-exp(-128*t))).
    void test_nonlinear_stiff() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction f = {-128 * x + sqr(x)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType requested(1u);
        const auto computed = ExponentialBounder().compute(f, domain, suggest(requested));
        ARIADNE_TESTING_EXPECT_EQUAL(computed.first, requested);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(domain), computed.second));
        ARIADNE_TESTING_PROVE(refines(computed.second, UpperBoxType({
                                                           {-0.25_x, 0.25_x}
        })));
        const X bound = cast_singleton(computed.second[0u]);
        const X one(1u, dp);
        const X stiffness(128u, dp);
        for (const X& initial: {X(-0.125_x, dp), X(0.125_x, dp)}) {
            for (const X& elapsed: {X(0u, dp), X(0.0078125_x, dp), X(0.125_x, dp), one}) {
                const X decay = exp(-stiffness * elapsed);
                const X reference = stiffness * initial * decay / (stiffness - initial * (one - decay));
                ARIADNE_TESTING_PROVE(bound.lower_raw() <= reference.upper_raw());
                ARIADNE_TESTING_PROVE(bound.upper_raw() >= reference.lower_raw());
            }
        }
        ARIADNE_TESTING_PROVE(EulerBounder().compute(f, domain, suggest(requested)).first < requested);
    }

    //! \brief Check time and parameter coordinates, including forwarding through BounderHandle.
    void test_timed_parametric() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction f = {-128 * x + t + a};
        const ExactBoxType domain{
            {0, 0}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const StepSizeType initial_time(0.5_x);
        const StepSizeType requested(1u);
        const BounderHandle bounder{ExponentialBounder()};
        const auto computed = bounder.compute(f, domain, initial_time, parameters, suggest(requested));
        ARIADNE_TESTING_EXPECT_EQUAL(computed.first, requested);
        const X bound = cast_singleton(computed.second[0u]);
        ARIADNE_TESTING_PROVE(bound.lower_raw() <= FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(bound.upper_raw() >= FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(bound.upper_raw() < FloatDP(0.03125_x, dp));
        const X stiffness(128u, dp);
        const X elapsed(1u, dp);
        const X decay = exp(-stiffness * elapsed);
        for (const X& parameter: {X(0.25_x, dp), X(0.5_x, dp)}) {
            const X reference = (X(initial_time, dp) + parameter + elapsed) / stiffness - X(1u, dp) / sqr(stiffness) - decay * ((X(initial_time, dp) + parameter) / stiffness - X(1u, dp) / sqr(stiffness));
            ARIADNE_TESTING_PROVE(bound.lower_raw() <= reference.upper_raw());
            ARIADNE_TESTING_PROVE(bound.upper_raw() >= reference.lower_raw());
        }
        const auto p = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction with_parameter = {-128 * u + p};
        const EffectiveVectorMultivariateFunction with_time = {-128 * u + p};
        ARIADNE_TESTING_EXPECT_EQUAL(bounder.compute(with_parameter, domain, parameters, suggest(requested)).first, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(bounder.compute(with_time, domain, initial_time, suggest(requested)).first, requested);
    }

    //! \brief Reject excessive steps rather than claiming a bound through finite-time blowup.
    void test_retry_and_invalid() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction f = {sqr(x)};
        const ExactBoxType domain{
            {1, 1.125_x}
        };
        const StepSizeType requested(2u);
        const ExponentialBounder bounder;
        const auto computed = bounder.compute(f, domain, suggest(requested));
        ARIADNE_TESTING_PROVE(computed.first > StepSizeType(0u));
        ARIADNE_TESTING_PROVE(computed.first < StepSizeType(1u));
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(domain), computed.second));
        const ExponentialBounder limited(LipschitzTolerance(0.5_x), MinimumStepSize(1.0_x));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, limited.compute(f, domain, suggest(requested)));
        const StepSizeType zero(0u);
        ARIADNE_TESTING_EXPECT_EXCEPTION(bounder.compute(f, domain, suggest(zero)));
        ARIADNE_TESTING_EXPECT_EXCEPTION(bounder.compute(f, ExactBoxType(0u), suggest(requested)));
        ARIADNE_TESTING_EXPECT_EXCEPTION(ExponentialBounder(LipschitzTolerance(1.0_x)));
    }

    //! \brief Validate the exponential bounder and its public linearization input.
    void test_linearization_contract() {
        const ExponentialBounder bounder;
        std::ostringstream description;
        description << static_cast<const BounderInterface&>(bounder);
        ARIADNE_TESTING_EXPECT_EQUAL(description.str(), "ExponentialBounder");
        const ExactDouble unbounded_tolerance(std::numeric_limits<double>::infinity());
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, ExponentialBounder(LipschitzTolerance(unbounded_tolerance)), "Invalid exponential bounder tolerances");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, ExponentialBounder(LipschitzTolerance(0.5_x), MinimumStepSize(unbounded_tolerance)),
            "Invalid exponential bounder tolerances");

        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction f{x}, two_outputs{x, x};
        const auto empty = EffectiveVectorMultivariateFunction::zeros(0u, 1u);
        const ExactBoxType domain{
            {-1, 1}
        },
            two_states{{-1, 1}, {-1, 1}};
        const ExactBoxType unbounded(1u, IntervalDomainType(FloatDP(0u, dp), FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, exponential_linear_part(empty, domain), "Invalid exponential linearization domain");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, exponential_linear_part(two_outputs, domain), "Invalid exponential linearization domain");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, exponential_linear_part(f, two_states), "Invalid exponential linearization domain");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, exponential_linear_part(f, unbounded), "Invalid exponential linearization domain");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, bounder.compute(f, two_states, suggest(StepSizeType(0.125_x))),
            "Invalid exponential bounder domain or step");
    }

    //! \brief The centre of a finite state box remains finite when its endpoint sum overflows.
    void test_large_finite_state_midpoint() {
        const ExactDouble large(0x1.8p1023);
        const FloatDP point(large, dp);
        const ExactBoxType initial(1u, IntervalDomainType(point, point));
        const EffectiveVectorMultivariateFunction stationary{EffectiveScalarMultivariateFunction::constant(1u, 0u)};
        const ExponentialBounder bounder;
        const StepSizeType duration(0.125_x);
        const auto result = bounder.compute(stationary, initial, suggest(duration));
        ARIADNE_TESTING_EXPECT_EQUAL(result.first, duration);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(initial), result.second));
    }

    //! \brief Only finite suggested durations can be reduced by halving.
    void test_unbounded_step_suggestion() {
        const EffectiveVectorMultivariateFunction stationary{EffectiveScalarMultivariateFunction::constant(1u, 0u)};
        const ExactBoxType zero{
            {0, 0}
        };
        const FloatDP largest = FloatDP::max(dp);
        const StepSizeType limit(largest);
        const ExponentialBounder bounder(LipschitzTolerance(0.5_x), MinimumStepSize(ExactDouble(largest.get_d())));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, bounder.compute(stationary, zero, suggest(StepSizeType::inf())),
            "Invalid exponential bounder domain or step");

        // This dyadic is finite although its DP enclosure is not. A single halving makes it representable.
        const auto result = bounder.compute(stationary, zero, suggest(limit + limit));
        ARIADNE_TESTING_EXPECT_EQUAL(result.first, limit);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(zero), result.second));
    }

    //! \brief Distinguish overflows in the semigroup and successive trial calculations.
    void test_nonfinite_trial_calculations() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ExactBoxType zero{
            {0, 0}
        };
        const ExactDouble long_step(0x1.8p1023);
        const auto long_suggestion = suggest(StepSizeType(long_step));
        const ExponentialBounder long_trial(LipschitzTolerance(0.5_x), MinimumStepSize(long_step));

        // The homogeneous bound is finite, but its integral over the long step overflows.
        const EffectiveVectorMultivariateFunction slow{x * ExactDouble(0x1p-1023)};
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, long_trial.compute(slow, zero, long_suggestion));

        // With zero linearization, the forcing integral overflows only after scaling it by the forcing.
        const EffectiveVectorMultivariateFunction triple{EffectiveScalarMultivariateFunction::constant(1u, 3u)};
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, long_trial.compute(triple, zero, long_suggestion));

        // Unit forcing leaves that product finite, but the proposed radius contains twice that amount.
        const EffectiveVectorMultivariateFunction unit{EffectiveScalarMultivariateFunction::constant(1u, 1u)};
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, long_trial.compute(unit, zero, long_suggestion));

        // The initial clock is representable, but its upper time at the end of the slab is not.
        const EffectiveVectorMultivariateFunction timed{EffectiveScalarMultivariateFunction::constant(2u, 0u)};
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      long_trial.compute(timed, zero, StepSizeType(long_step), ExactBoxType(0u), long_suggestion));

        // A finite trial radius can give a nonfinite box when added to a large centre.
        const FloatDP large_state(0x1p1023_x, dp);
        const ExactBoxType far(1u, IntervalDomainType(large_state, large_state));
        const EffectiveVectorMultivariateFunction drift{EffectiveScalarMultivariateFunction::constant(1u, 0x1.2p1022_x)};
        const ExponentialBounder unit_trial(LipschitzTolerance(0.9375_x), MinimumStepSize(1.0_x));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, unit_trial.compute(drift, far, suggest(StepSizeType(1u))));

        // The trial box and contraction are finite, but their contribution to the image overflows.
        const FloatDP wide_radius(0x1.cp1022_x, dp);
        const ExactBoxType wide(1u, IntervalDomainType(-wide_radius, wide_radius));
        const EffectiveVectorMultivariateFunction quadratic{x * (x * ExactDouble(0x1p-1025))};
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, unit_trial.compute(quadratic, wide, suggest(StepSizeType(1u))));
    }

    //! \brief The centre Jacobian and the Jacobian on the trial tube are checked separately.
    void test_nonfinite_jacobian_bounds() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ExactBoxType zero{
            {0, 0}
        };
        const ExactDouble large_slope(0x1p1023);
        const EffectiveVectorMultivariateFunction overflowing_derivative{x * large_slope + x * large_slope};
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            BoundingNotFoundException, exponential_linear_part(overflowing_derivative, zero), "Nonfinite exponential linearization");

        // Every point Jacobian entry is finite, but its four-entry row norm overflows.
        auto row = EffectiveScalarMultivariateFunction::constant(4u, 0u);
        for (SizeType i = 0u; i != 4u; ++i) {
            row = row + EffectiveScalarMultivariateFunction::coordinate(4u, i) * ExactDouble(0x1p1022);
        }
        const EffectiveVectorMultivariateFunction large_norm{row, row, row, row};
        const ExactBoxType origin(4u, IntervalDomainType(0, 0));
        const ExponentialBounder bounder;
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            BoundingNotFoundException, bounder.compute(large_norm, origin, suggest(StepSizeType(0.125_x))),
            "Nonfinite exponential logarithmic norm");

        // The centre and initial box are regular. The proposed tube contains the pole.
        const EffectiveVectorMultivariateFunction singular{x / (0.375_x - x)};
        const ExactBoxType initial{
            {-0.25_x, 0.25_x}
        };
        const ExponentialBounder one_trial(LipschitzTolerance(0.5_x), MinimumStepSize(0.03125_x));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      one_trial.compute(singular, initial, suggest(StepSizeType(0.03125_x))));
    }

    //! \brief Adversarial fields fail distinct stages of the a priori certificate.
    void test_certificate_failure_stages() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ExponentialBounder bounder;
        // A wildly nonlinear field fails the contraction certificate.
        const EffectiveVectorMultivariateFunction stiff = {1e6_x * sqr(x)};
        const ExactBoxType stiff_domain{
            {1, 1.125_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      bounder.compute(stiff, stiff_domain, suggest(StepSizeType(2u))));
        // A field that is nonfinite at the domain centre fails the forcing bound.
        const auto one = EffectiveScalarMultivariateFunction::constant(1u, 1u);
        const EffectiveVectorMultivariateFunction singular({one / (x - 0.5_x)});
        const ExactBoxType point_domain{
            {0.5_x, 0.5_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      bounder.compute(singular, point_domain, suggest(StepSizeType(0.125_x))));
        // A finite but contraction-heavy step exceeds a tiny contraction limit.
        const EffectiveVectorMultivariateFunction sqr_field = {sqr(x)};
        const ExactBoxType sqr_domain{
            {1, 1.125_x}
        };
        const ExponentialBounder tight(LipschitzTolerance(0.0009765625_x), MinimumStepSize(1.0_x));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      tight.compute(sqr_field, sqr_domain, suggest(StepSizeType(2u))));
    }

    //! \brief Non-finite linearizations and initial times are rejected.
    void test_nonfinite_rejections() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const EffectiveVectorMultivariateFunction huge({x * dbl_max + y * dbl_max, x * dbl_max + y * dbl_max});
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const ExponentialBounder bounder;
        // The logarithmic norm of a maximal Jacobian overflows.
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      bounder.compute(huge, domain, suggest(StepSizeType(0.125_x))));
        // A singular Jacobian at the domain centre is nonfinite.
        const auto u = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const auto one = EffectiveScalarMultivariateFunction::constant(1u, 1u);
        const auto half = EffectiveScalarMultivariateFunction::constant(1u, 0.5_x);
        const EffectiveVectorMultivariateFunction singular({one / (u - half)});
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                                      bounder.compute(singular, ExactBoxType{
                                                                    {0.25_x, 0.75_x}
        },
                                                      suggest(StepSizeType(0.125_x))));
        // A nonfinite initial time invalidates the linearization domain.
        const EffectiveVectorMultivariateFunction f = {u};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      bounder.compute(f, ExactBoxType{
                                                             {-1, 1}
        },
                                                      StepSizeType(FloatDP::inf(dp)), suggest(StepSizeType(0.125_x))));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_exponential_bounder");
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_rotated_stiff);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_nonlinear_stiff);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_timed_parametric);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_retry_and_invalid);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_linearization_contract);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_large_finite_state_midpoint);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_unbounded_step_suggestion);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_nonfinite_trial_calculations);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_nonfinite_jacobian_bounds);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_certificate_failure_stages);
    ARIADNE_TESTING_ADD_TEST(TestExponentialBounder, test_nonfinite_rejections);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
