/***************************************************************************
 *            tests/test_affine_exponential_step.cpp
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

/** @file tests/test_affine_exponential_step.cpp
 *  @brief Analytic checks of the affine exponential tube and endpoint.
 */

#include "function/taylor_function.hpp"
#include "integration/affine_exponential_step.hpp"
#include "integration/exponential_polynomial_step.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

//! \brief Evaluate a native patch without losing the underlying bounds type.
Vector<FloatDPBounds> evaluate_native(const ValidatedVectorMultivariateFunctionPatch& patch,
                                      const Vector<FloatDPBounds>& argument) {
    const auto* concrete = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP*>(patch.raw_pointer());
    if (concrete == nullptr) {
        throw std::runtime_error("Expected native affine exponential Taylor patch");
    }
    return (*concrete)(argument);
}

//! \brief Compare exact references by inclusion and rounded analytic references by overlap.
class TestAffineExponentialStep : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Singular nonnormal affine matrix: x'=2*y+1, y'=1.
    //! \details For x0=1/8, y0=-1/8, x(t)=1/8+3*t/4+t*t.
    void test_nilpotent_affine() {
        const FloatDPBounds zero(0u, dp);
        Matrix<FloatDPBounds> linear(2u, 2u, zero);
        linear[0u][1u] = FloatDPBounds(2u, dp);
        const Vector<FloatDPBounds> offset(2u, FloatDPBounds(1u, dp));
        const ExactBoxType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const StepSizeType start(0.25_x);
        const StepSizeType duration(0.5_x);
        const auto step = affine_exponential_step(linear, offset, domain, duration,
                                                  StepMaximumError(1e-8), TemporalOrder(4u), 16u, start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), StepSizeType(0.75_x));
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), 2u);
        ARIADNE_TESTING_PROVE(step.evolve_model().domain() == domain);
        const Vector<FloatDPBounds> initial({FloatDPBounds(0.125_x, dp), FloatDPBounds(-0.125_x, dp)});
        const auto end = evaluate_native(step.evolve_model(), initial);
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() <= FloatDP(0.75_x, dp));
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() >= FloatDP(0.75_x, dp));
        ARIADNE_TESTING_PROVE(end[1u].lower_raw() <= FloatDP(0.375_x, dp));
        ARIADNE_TESTING_PROVE(end[1u].upper_raw() >= FloatDP(0.375_x, dp));
        const auto sections = step.reach_sections(StepSizeType(0.5_x));
        ARIADNE_TESTING_PROVE(!sections.empty());
        for (const auto& section: sections) {
            const auto value = evaluate_native(section, initial);
            ARIADNE_TESTING_PROVE(value[0u].lower_raw() <= FloatDP(0.375_x, dp));
            ARIADNE_TESTING_PROVE(value[0u].upper_raw() >= FloatDP(0.375_x, dp));
            ARIADNE_TESTING_PROVE(value[1u].lower_raw() <= FloatDP(0.125_x, dp));
            ARIADNE_TESTING_PROVE(value[1u].upper_raw() >= FloatDP(0.125_x, dp));
        }
    }

    //! \brief Large stiff step with a fast and a slow decaying mode.
    //! \details Check the whole temporal representation at multiple times;
    //! the direct endpoint must not inherit its slab's truncation error.
    void test_stiff_diagonal() {
        const FloatDPBounds zero(0u, dp);
        Matrix<FloatDPBounds> linear(2u, 2u, zero);
        linear[0u][0u] = FloatDPBounds(-128, dp);
        linear[1u][1u] = FloatDPBounds(-1, dp);
        const Vector<FloatDPBounds> offset(2u, zero);
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType duration(1u);
        const auto step = affine_exponential_step(linear, offset, domain, duration,
                                                  StepMaximumError(1e-7), TemporalOrder(8u));
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
        ARIADNE_TESTING_PROVE(step.reach_models().size() > 1u);
        const Vector<FloatDPBounds> initial(2u, FloatDPBounds(1u, dp));
        // Use the lower endpoints of rigorous rational bounds, not non-dyadic _x literals.
        const FloatDP tube_width_limit = (FloatDPBounds(1u, dp) / FloatDPBounds(1000000u, dp)).lower_raw();
        const FloatDP endpoint_width_limit = (FloatDPBounds(1u, dp) / FloatDPBounds(1000000000000ULL, dp)).lower_raw();
        for (const StepSizeType& time: {StepSizeType(0u), StepSizeType(0.0078125_x),
                                        StepSizeType(0.125_x), StepSizeType(0.5_x), duration}) {
            const FloatDPBounds elapsed(time, dp);
            const Vector<FloatDPBounds> expected({exp(FloatDPBounds(-128, dp) * elapsed), exp(-elapsed)});
            for (const auto& section: step.reach_sections(time)) {
                const auto actual = evaluate_native(section, initial);
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_PROVE(actual[i].lower_raw() <= expected[i].upper_raw());
                    ARIADNE_TESTING_PROVE(actual[i].upper_raw() >= expected[i].lower_raw());
                    ARIADNE_TESTING_PROVE(sub(up, actual[i].upper_raw(), actual[i].lower_raw()) < tube_width_limit);
                }
            }
        }
        const auto direct = affine_exponential_endpoint(linear, offset, domain, duration, StepMaximumError(1e-7));
        const auto end = evaluate_native(step.evolve_model(), initial);
        const auto direct_values = evaluate_native(direct, initial);
        ARIADNE_TESTING_PROVE(direct.domain() == domain);
        for (SizeType i = 0u; i != 2u; ++i) {
            ARIADNE_TESTING_PROVE(direct_values[i].lower_raw() == end[i].lower_raw());
            ARIADNE_TESTING_PROVE(direct_values[i].upper_raw() == end[i].upper_raw());
        }
        ARIADNE_TESTING_EXPECT_EXCEPTION(affine_exponential_endpoint(linear, offset, domain, StepSizeType(0u)));
        const FloatDPBounds expected = exp(FloatDPBounds(-128, dp));
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() <= expected.upper_raw());
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() >= expected.lower_raw());
        ARIADNE_TESTING_PROVE(sub(up, end[0u].upper_raw(), end[0u].lower_raw()) < endpoint_width_limit);
        ARIADNE_TESTING_EXPECT_EXCEPTION(affine_exponential_step(linear, offset, domain, duration,
                                                                 StepMaximumError(1e-7), TemporalOrder(8u), 1u));
    }

    //! \brief Dense symmetric matrix with rotated fast and slow directions.
    void test_rotated_modes() {
        Matrix<FloatDPBounds> linear(2u, 2u, FloatDPBounds(7.5_x, dp));
        linear[0u][0u] = linear[1u][1u] = FloatDPBounds(-8.5_x, dp);
        const Vector<FloatDPBounds> offset(2u, FloatDPBounds(0u, dp));
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType duration(0.5_x);
        const auto step = affine_exponential_step(linear, offset, domain, duration,
                                                  StepMaximumError(1e-7), TemporalOrder(8u));
        const Vector<FloatDPBounds> slow(2u, FloatDPBounds(1u, dp));
        const Vector<FloatDPBounds> fast({FloatDPBounds(1u, dp), FloatDPBounds(-1, dp)});
        const auto slow_end = evaluate_native(step.evolve_model(), slow);
        const auto fast_end = evaluate_native(step.evolve_model(), fast);
        const FloatDPBounds slow_reference = exp(FloatDPBounds(-0.5_x, dp));
        const FloatDPBounds fast_reference = exp(FloatDPBounds(-8, dp));
        ARIADNE_TESTING_PROVE(slow_end[0u].lower_raw() <= slow_reference.upper_raw());
        ARIADNE_TESTING_PROVE(slow_end[0u].upper_raw() >= slow_reference.lower_raw());
        ARIADNE_TESTING_PROVE(fast_end[0u].lower_raw() <= fast_reference.upper_raw());
        ARIADNE_TESTING_PROVE(fast_end[0u].upper_raw() >= fast_reference.lower_raw());
        ARIADNE_TESTING_PROVE(fast_end[1u].lower_raw() <= (-fast_reference).upper_raw());
        ARIADNE_TESTING_PROVE(fast_end[1u].upper_raw() >= (-fast_reference).lower_raw());
    }

    //! \brief Malformed affine exponential steps are rejected.
    //! \brief Non-DP-representable durations and malformed polynomial references are rejected.
    void test_representability_and_polynomial_contracts() {
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        using X = FloatDPBounds;
        const X zero(0u, dp);
        const Matrix<X> linear(1u, 1u, X(1u, dp));
        const Vector<X> offset(1u, X(1u, dp));
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        // Polynomial exponential reference contracts.
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType chart{
            {-0.125_x, 0.125_x}
        };
        const std::vector<P> forcing{P::constant(chart, Vector<X>(1u, X(1u, dp)), sweeper)};
        // A reference domain inconsistent with the state and parameter dimensions is rejected.
        const BoxDomainType wide_chart{
            {-0.125_x, 0.125_x},
            {      -1,       1}
        };
        const std::vector<P> wide_forcing{P::constant(wide_chart, Vector<X>(1u, X(1u, dp)), sweeper)};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      exponential_polynomial_step(linear, wide_forcing, StepSizeType(0.125_x)));
        // A fixed parameter domain that does not match the reference tail is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      exponential_polynomial_step(linear, wide_forcing, StepSizeType(0.125_x),
                                                                  StepMaximumError(1e-8), TemporalOrder(8u), 4096u,
                                                                  StepSizeType(0u), ExactBoxType({
                                                                                        {2, 3}
        })));
        // The reference matrix must be a point matrix.
        const Matrix<X> interval_linear(1u, 1u, X(0.5_x, 1.0_x, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      exponential_polynomial_step(interval_linear, forcing, StepSizeType(0.125_x)));
        // A nonfinite logarithmic norm is rejected.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const Matrix<X> huge(1u, 1u, X(FloatDP(dbl_max, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      exponential_polynomial_step(huge, forcing, StepSizeType(0.125_x)));
        (void)zero;
    }

    void test_contract_violations() {
        const FloatDPBounds zero(0u, dp);
        const Matrix<FloatDPBounds> linear(1u, 1u, FloatDPBounds(1u, dp));
        const Vector<FloatDPBounds> offset(1u, FloatDPBounds(1u, dp));
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        // Invalid configuration and dimensions are rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      affine_exponential_step(linear, offset, domain, StepSizeType(0u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      affine_exponential_step(linear, offset, domain, StepSizeType(0.5_x),
                                                              StepMaximumError(1e-8), TemporalOrder(0u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      affine_exponential_step(linear, offset, domain, StepSizeType(0.5_x),
                                                              StepMaximumError(1e-8), TemporalOrder(8u), 0u));
        const Matrix<FloatDPBounds> rectangular(1u, 2u, zero);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      affine_exponential_step(rectangular, offset, domain, StepSizeType(0.5_x)));
        // Non-finite offset and matrix entries are rejected.
        const Vector<FloatDPBounds> inf_offset(1u, FloatDPBounds(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      affine_exponential_step(linear, inf_offset, domain, StepSizeType(0.5_x)));
        const Matrix<FloatDPBounds> inf_linear(1u, 1u, FloatDPBounds(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      affine_exponential_step(inf_linear, offset, domain, StepSizeType(0.5_x)));
        // An inconclusive matrix function is rejected.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const Matrix<FloatDPBounds> huge(1u, 1u, FloatDPBounds(FloatDP(dbl_max, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
                                      affine_exponential_step(huge, offset, domain, StepSizeType(0.5_x)));
        // An over-tight tolerance is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      affine_exponential_step(linear, offset, domain, StepSizeType(0.5_x),
                                                              StepMaximumError(1e-300)));
        // A time slab with no representable interior split is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      affine_exponential_step(linear, offset, domain, StepSizeType(0.5_x),
                                                              StepMaximumError(1e-300), TemporalOrder(1u), 1u));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_affine_exponential_step");
    ARIADNE_TESTING_ADD_TEST(TestAffineExponentialStep, test_nilpotent_affine);
    ARIADNE_TESTING_ADD_TEST(TestAffineExponentialStep, test_stiff_diagonal);
    ARIADNE_TESTING_ADD_TEST(TestAffineExponentialStep, test_rotated_modes);
    ARIADNE_TESTING_ADD_TEST(TestAffineExponentialStep, test_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestAffineExponentialStep, test_representability_and_polynomial_contracts);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
