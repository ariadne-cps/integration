/***************************************************************************
 *            test_symbolic_flow_step.cpp
 *
 *  Copyright  2026  Luca Geretti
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file test_symbolic_flow_step.cpp
 *  @brief Check ordinary Taylor integration with persistent symbolic errors.
 */
#include "integration/symbolic_flow_step.hpp"
#include "logging/test_runner.hpp"
#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;
using R = SymbolicTaylorState::Remainder;

//! \brief Check carried correlations, independent endpoint composition and metadata.
class TestSymbolicFlowStep : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief A shared initial error in both state coordinates.
    static SymbolicTaylorState initial_state() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const P polynomial = P::identity(domain, sweeper);
        const FloatDP zero(0u, dp);
        const FloatDP radius(0.03125_x, dp);
        return SymbolicTaylorState(polynomial,
            R(Vector<FloatDP>(2u, zero), Matrix<FloatDP>(2u, 1u, radius),
              Vector<FloatDP>(2u, zero)), SymbolicRemainderPolicy(32u));
    }

    //! \brief Exact flow maps retain shared error and original parameters across steps.
    void test_composition() {
        const auto initial = initial_state();
        const Sweeper<FloatDP> sweeper = initial.properties();
        const StepSizeType h(0.125_x);
        const StepSizeType t0(0.5_x);
        const BoxDomainType local_domain{{-1, 1}, {-1, 1}, {0, 0.125_x}};
        const P coordinates = P::identity(local_domain, sweeper);
        const auto x = coordinates[0u];
        const auto y = coordinates[1u];
        const auto time = coordinates[2u];
        const P patch({x + time, y - time});
        const FlowStepModelType flow{ValidatedVectorMultivariateFunctionPatch(patch)};
        const auto local = validated_integration_step(flow,
            Interval<StepSizeType>(StepSizeType(0u), h), t0);
        const auto first = compose_symbolic_flow_step(local, initial);
        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), t0);
        ARIADNE_TESTING_EXPECT_EQUAL(first.final_time(), t0 + h);
        ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_index(), 2u);
        ARIADNE_TESTING_PROVE(first.evolve_model().domain() == initial.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(first.reach_model().argument_size(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().argument_size(), 2u);
        const Vector<X> centre(2u, X(0u, dp));
        const auto halfway = first.reach_section(t0 + StepSizeType(0.0625_x))(centre);
        ARIADNE_TESTING_PROVE(halfway[0u].lower_raw() == FloatDP(0.03125_x, dp));
        ARIADNE_TESTING_PROVE(halfway[0u].upper_raw() == FloatDP(0.09375_x, dp));
        const auto end = first.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() == FloatDP(0.09375_x, dp));
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() == FloatDP(0.15625_x, dp));
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        ARIADNE_TESTING_PROVE(first.evolve_model().symbolic_remainder().support(difference).raw() == FloatDP(0u, dp));
        const auto local2 = validated_integration_step(flow,
            Interval<StepSizeType>(StepSizeType(0u), h), first.final_time());
        const auto second = compose_symbolic_flow_step(local2, first.evolve_model());
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == initial.domain());
        ARIADNE_TESTING_PROVE(second.evolve_model().symbolic_remainder().support(difference).raw() == FloatDP(0u, dp));
        const auto common = second.materialize();
        ARIADNE_TESTING_PROVE(common.has_reach_models() && common.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(common.final_time(), t0 + h + h);
        ARIADNE_TESTING_EXPECT_EQUAL(common.reach_time_index().value(), 2u);
        ARIADNE_TESTING_PROVE(second.evolve_model().symbolic_remainder().support(difference).raw() == FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EXCEPTION(second.reach_section(t0));
    }

    //! \brief Exercise the existing integrator, not a synthetic local patch.
    void test_native_solver() {
        const auto initial = initial_state();
        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(2u, 1),
            EffectiveScalarMultivariateFunction::constant(2u, -1)};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{-1, 1}, {-1, 1}};
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto first = symbolic_flow_step(solver, field, initial, h, bound);
        const auto second = symbolic_flow_step(solver, field, first.evolve_model(), h, bound, first.final_time());
        const Vector<X> centre(2u, X(0u, dp));
        const auto end = second.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() <= FloatDP(0.03125_x, dp));
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() >= FloatDP(0.09375_x, dp));
        ARIADNE_TESTING_PROVE(end[1u].lower_raw() <= FloatDP(-0.09375_x, dp));
        ARIADNE_TESTING_PROVE(end[1u].upper_raw() >= FloatDP(-0.03125_x, dp));
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == initial.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), h + h);
        const auto adaptive = symbolic_flow_step(solver, field, second.evolve_model(), suggest(h), second.final_time());
        ARIADNE_TESTING_PROVE(adaptive.time_step() > StepSizeType(0u));
        ARIADNE_TESTING_PROVE(adaptive.time_step() <= h);
        ARIADNE_TESTING_EXPECT_EQUAL(adaptive.initial_time(), second.final_time());
        ARIADNE_TESTING_PROVE(adaptive.evolve_model().domain() == initial.domain());
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_symbolic_flow_step");
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_composition);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_solver);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
