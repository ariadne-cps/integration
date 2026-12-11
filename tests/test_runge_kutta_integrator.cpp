/***************************************************************************
 *            test_runge_kutta_integrator.cpp
 *
 *  Copyright  2008-20  Pieter Collins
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

/** @file tests/test_runge_kutta_integrator.cpp
 *  @brief Test runge kutta integrator behavior.
 */

#include "integration/runge_kutta_integrator.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {
class TestRungeKuttaIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    Void test_classical_fourth_order_step() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ApproximateVectorMultivariateFunction f = EffectiveVectorMultivariateFunction({x});
        FloatDPApproximationVector initial({FloatDPApproximation(1, dp)});
        RungeKutta4Integrator integrator(0.5);
        auto next = integrator.step(f, initial, FloatDPApproximation(0.5, dp));
        // For x'=x the fourth-order Taylor polynomial at h=1/2 is 211/128.
        ARIADNE_TESTING_EXPECT_WITHIN(next[0u].get_d(), 211.0 / 128.0, 1e-14);
        ARIADNE_TESTING_EXPECT_EQUAL(initial[0u].get_d(), 1.0);
    }

    Void test_external_time_at_each_stage() {
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ApproximateVectorMultivariateFunction field(EffectiveVectorMultivariateFunction({sqr(clock)}));
        const FloatDPApproximationVector initial({FloatDPApproximation(0, dp)});
        RungeKutta4Integrator integrator(0.5);
        const auto endpoint = integrator.step(field, initial, FloatDPApproximation(2, dp), FloatDPApproximation(0.5_x, dp));
        // Integral of t^2 from 2 to 5/2 is 61/24. Freezing time gives 2.
        ARIADNE_TESTING_EXPECT_WITHIN(endpoint[0u].get_d(), 61.0 / 24.0, 1e-14);
        ARIADNE_TESTING_EXPECT_EQUAL(endpoint.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(initial[0u].get_d(), 0.0);
    }

    //! \brief The timed step requires the field to depend on exactly the state plus clock.
    Void test_timed_step_rejects_mismatched_function() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ApproximateVectorMultivariateFunction autonomous = EffectiveVectorMultivariateFunction({x});
        FloatDPApproximationVector initial({FloatDPApproximation(1, dp)});
        RungeKutta4Integrator integrator(0.5);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
                                      integrator.step(autonomous, initial, FloatDPApproximation(0, dp), FloatDPApproximation(0.5_x, dp)));
        // Matching argument count but mismatched result count is also rejected.
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ApproximateVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({clock, clock});
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
                                      integrator.step(wrong_result, initial, FloatDPApproximation(0, dp), FloatDPApproximation(0.5_x, dp)));
    }

    Void test_evolution_uses_each_instance_step() {
        auto one = EffectiveScalarMultivariateFunction::constant(1u, 1);
        ApproximateVectorMultivariateFunction f = EffectiveVectorMultivariateFunction({one});
        FloatDPApproximationVector initial({FloatDPApproximation(2, dp)});
        RungeKutta4Integrator coarse(0.25);
        RungeKutta4Integrator fine(0.125);
        auto coarse_path = coarse.evolve(f, initial, FloatDPApproximation(0.5, dp));
        auto fine_path = fine.evolve(f, initial, FloatDPApproximation(0.5, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(coarse_path.size(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(fine_path.size(), 5u);
        ARIADNE_TESTING_EXPECT_EQUAL(coarse_path[1u].first.get_d(), 0.25);
        ARIADNE_TESTING_EXPECT_EQUAL(fine_path[1u].first.get_d(), 0.125);
        ARIADNE_TESTING_EXPECT_EQUAL(coarse_path.back().second[0u].get_d(), 2.5);
        ARIADNE_TESTING_EXPECT_EQUAL(fine_path.back().second[0u].get_d(), 2.5);
        auto zero_path = fine.evolve(f, initial, FloatDPApproximation(0, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(zero_path.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(zero_path[0u].second[0u].get_d(), 2.0);
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_runge_kutta_integrator");
    ARIADNE_TESTING_ADD_TEST(TestRungeKuttaIntegrator, test_classical_fourth_order_step);
    ARIADNE_TESTING_ADD_TEST(TestRungeKuttaIntegrator, test_external_time_at_each_stage);
    ARIADNE_TESTING_ADD_TEST(TestRungeKuttaIntegrator, test_timed_step_rejects_mismatched_function);
    ARIADNE_TESTING_ADD_TEST(TestRungeKuttaIntegrator, test_evolution_uses_each_instance_step);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
