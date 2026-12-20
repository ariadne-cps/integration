/***************************************************************************
 *            test_fixed_order_graded_integrator.cpp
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

/** @file tests/test_fixed_order_graded_integrator.cpp
 *  @brief Test fixed-order graded SERIES integration.
 */

#include <memory>
#include <sstream>

#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {
class TestFixedOrderGradedIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    // These fixtures exercise enclosure validity at fixed orders, not a
    // tight accuracy target. The removed solver had no maximum-error cap.
    static GradedTaylorSeriesIntegrator fixed_order(DegreeType temporal) {
        return GradedTaylorSeriesIntegrator(step_maximum_error = 1.0, Sweeper<FloatDP>(),
            lipschitz_tolerance = 0.5_x, MinimumSpacialOrder(1u), MinimumTemporalOrder(temporal),
            MaximumSpacialOrder(1u), MaximumTemporalOrder(temporal));
    }

    Void test_linear_flow() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        ExactBoxType domain = {
            {0.125_x, 0.375_x}
        };
        UpperBoxType bound = {
            {0.0_x, 0.5_x}
        };
        StepSizeType h(0.125_x);
        auto integrator = fixed_order(6u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.minimum_spacial_order(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.maximum_spacial_order(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.minimum_temporal_order(), 6u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.maximum_temporal_order(), 6u);
        std::unique_ptr<SingleFlowIntegratorBase> clone(integrator.clone());
        std::ostringstream text;
        text << *clone;
        ARIADNE_TESTING_PROVE(text.str().find("GradedTaylorSeriesIntegrator") != std::string::npos);
        auto flow = clone->flow_step(field, domain, h, bound);
        Vector<FloatDPBounds> point({FloatDPBounds(0.25_x, dp), FloatDPBounds(h, dp)});
        auto expected = FloatDPBounds(0.25_x, dp) * exp(FloatDPBounds(h, dp));
        ARIADNE_TESTING_PROVE(refines(expected, flow(point)[0u]));
    }

    Void test_nonlinear_flow_enclosure() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({sqr(x)});
        ExactBoxType domain = {
            {0.125_x, 0.375_x}
        };
        UpperBoxType bound = {
            {0.0_x, 0.5_x}
        };
        StepSizeType h(0.125_x);
        auto integrator = fixed_order(6u);
        auto flow = integrator.flow_step(field, domain, h, bound);
        // x'=x^2 has solution x0/(1-x0*t). Check initial, interior and
        // endpoint times at both spatial endpoints and at the centre.
        for (ExactDouble initial: {0.125_x, 0.25_x, 0.375_x}) {
            for (ExactDouble time: {0.0_x, 0.0625_x, 0.125_x}) {
                FloatDPBounds x0(initial, dp), t(time, dp);
                Vector<FloatDPBounds> point({x0, t});
                auto expected = x0 / (1 - x0 * t);
                ARIADNE_TESTING_PROVE(refines(expected, flow(point)[0u]));
            }
        }
        ARIADNE_TESTING_PROVE(flow.error().get(dp).raw() > FloatDP(0, dp));
    }

    Void test_time_and_parameter_flow() {
        auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({t + a});
        ExactBoxType domain = {
            {0.125_x, 0.375_x}
        };
        ExactBoxType parameters = {
            {-0.125_x, 0.125_x}
        };
        Interval<StepSizeType> time(StepSizeType(1), StepSizeType(1.125_x));
        UpperBoxType bound = {
            {0.0_x, 1.0_x}
        };
        auto integrator = fixed_order(6u);
        auto flow = integrator.flow_step(field, domain, time, parameters, bound);
        for (ExactDouble initial: {0.125_x, 0.375_x}) {
            for (ExactDouble parameter: {-0.125_x, 0.125_x}) {
                Vector<FloatDPBounds> point({FloatDPBounds(initial, dp), FloatDPBounds(1.125_x, dp), FloatDPBounds(parameter, dp)});
                auto expected = FloatDPBounds(initial, dp) + FloatDPBounds(parameter, dp) * FloatDPBounds(0.125_x, dp) + (sqr(FloatDPBounds(1.125_x, dp)) - 1) / 2;
                ARIADNE_TESTING_PROVE(refines(expected, flow(point)[0u]));
            }
        }
    }

    Void test_autonomous_parameter_flow() {
        auto a = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({a});
        ExactBoxType domain = {
            {-0.125_x, 0.125_x}
        };
        ExactBoxType parameters = {
            {-0.25_x, 0.25_x}
        };
        Interval<StepSizeType> time(StepSizeType(1), StepSizeType(1.125_x));
        UpperBoxType bound = {
            {-1.0_x, 1.0_x}
        };
        auto fixed = fixed_order(4u);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-6);
        for (const SingleFlowIntegratorBase *integrator: {static_cast<const SingleFlowIntegratorBase *>(&fixed), static_cast<const SingleFlowIntegratorBase *>(&graded)}) {
            auto flow = integrator->flow_step(field, domain, time, parameters, bound);
            for (ExactDouble t: {1.0_x, 1.125_x}) {
                FloatDPBounds elapsed = FloatDPBounds(t, dp) - 1;
                Vector<FloatDPBounds> point({FloatDPBounds(0.0625_x, dp), FloatDPBounds(t, dp), FloatDPBounds(0.25_x, dp)});
                ARIADNE_TESTING_PROVE(refines(FloatDPBounds(0.0625_x, dp) + FloatDPBounds(0.25_x, dp) * elapsed, flow(point)[0u]));
            }
        }
    }
};

} // namespace

int main(int argc, char **argv) {
    ARIADNE_TESTING_SUITE("test_fixed_order_graded_integrator");
    ARIADNE_TESTING_ADD_TEST(TestFixedOrderGradedIntegrator, test_linear_flow);
    ARIADNE_TESTING_ADD_TEST(TestFixedOrderGradedIntegrator, test_nonlinear_flow_enclosure);
    ARIADNE_TESTING_ADD_TEST(TestFixedOrderGradedIntegrator, test_time_and_parameter_flow);
    ARIADNE_TESTING_ADD_TEST(TestFixedOrderGradedIntegrator, test_autonomous_parameter_flow);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
