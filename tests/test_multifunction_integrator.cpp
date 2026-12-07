/***************************************************************************
 *            test_multifunction_integrator.cpp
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

/** @file tests/test_multifunction_integrator.cpp
 *  @brief Tests for validated box integration of differential inclusions.
 */

#include <stdexcept>

#include "function/taylor_multifunction.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "integration/validated_integration_request.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

class TestMultifunctionIntegrator : public Ariadne::Testing::ContextFixture {
    using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
    using VectorModel = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
    using Ivl = Interval<FloatDPUpperBound>;

  public:
    using ContextFixture::ContextFixture;

    //! \brief Exact affine transformation with a non-dyadic inverse.
    Void test_preconditioned_multifunction_fields() {
        using X = FloatDPBounds;
        const Vector<FloatDP> centre({FloatDP(1u, dp), FloatDP(2u, dp)});
        const Matrix<FloatDP> map({
            {FloatDP(2u, dp), FloatDP(1u, dp)},
            {FloatDP(1u, dp), FloatDP(2u, dp)}
        });
        const BoxDomainType physical{
            {-10, 10},
            {-10, 10}
        };
        const BoxDomainType local{
            {-1, 1},
            {-1, 1}
        };
        const BoxDomainType inputs{
            {-1, 1}
        };
        const auto c = EffectiveScalarMultivariateFunction::coordinates(3u);
        // At y=(1,-1), x=(2,1); u=1 gives f=(3,0).
        const EffectiveVectorMultivariateFunction f({c[0u] + c[2u], c[1u] - c[2u]});
        const ValidatedInputFieldBoxAdapterDP field(f, inputs, physical);
        const PreconditionedBoxMultifunction transformed(field, centre, map, local);
        const auto data = transformed.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(data.inputs, inputs);
        const auto v = data.field(Vector<X>({X(1, dp), X(-1, dp), X(1, dp)}));
        ARIADNE_TESTING_PROVE(refines(X(2, dp), v[0u]));
        ARIADNE_TESTING_PROVE(refines(X(-1, dp), v[1u]));
        const UpperBoxType point{
            { 1,  1},
            {-1, -1}
        };
        const auto box = transformed.evaluate(point);
        ARIADNE_TESTING_PROVE(refines(X(2, dp), cast_singleton(box[0u])));
        ARIADNE_TESTING_PROVE(refines(X(-1, dp), cast_singleton(box[1u])));

        const auto q = EffectiveScalarMultivariateFunction::coordinates(5u);
        // f=(x0+t+p+u,x1-u), at x=(2,1),t=2,p=1,u=1:
        // f=(6,0), A^{-1}f=(4,-2).
        const EffectiveVectorMultivariateFunction timed_f({q[0u] + q[2u] + q[3u] + q[4u], q[1u] - q[4u]});
        const IntervalDomainType times(0, 4);
        const BoxDomainType parameters{
            {0, 2}
        };
        const ValidatedTimedInputFieldBoxAdapterDP timed(timed_f, physical, times, parameters, inputs);
        const PreconditionedTimedBoxMultifunction timed_local(timed, centre, map, local);
        ARIADNE_TESTING_EXPECT_EQUAL(timed_local.time_domain(), times);
        ARIADNE_TESTING_EXPECT_EQUAL(timed_local.parameter_domain(), parameters);
        const auto timed_data = timed_local.timed_inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(timed_data.inputs, inputs);
        const auto tv = timed_data.field(Vector<X>({X(1, dp), X(-1, dp), X(2, dp), X(1, dp), X(1, dp)}));
        ARIADNE_TESTING_PROVE(refines(X(4, dp), tv[0u]));
        ARIADNE_TESTING_PROVE(refines(X(-2, dp), tv[1u]));
        const auto tb = timed_local.evaluate(point, UpperIntervalType(2, 2), UpperBoxType{
                                                                                 {1, 1}
        });
        ARIADNE_TESTING_PROVE(refines(X(4, dp), cast_singleton(tb[0u])));
        ARIADNE_TESTING_PROVE(refines(X(-2, dp), cast_singleton(tb[1u])));
        const BoxDomainType too_wide{
            {-10, 10},
            {-10, 10}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, centre, map, too_wide));
        const Matrix<FloatDP> singular(2u, 2u, FloatDP(1u, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, centre, singular, local));
    }

    Void test_constant_inclusion() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        TaylorMultifunctionIntegrator integrator;
        const IntegratorInterface& polymorphic = integrator;

        ExactBoxType initial({
            {0, 0}
        });
        UpperBoxType bound({
            {-1, 1}
        });
        StepSizeType h(0.25_x);
        const auto step = polymorphic.step(ValidatedIntegrationRequest(field, initial, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                    {-0.25_x, 0.25_x}
        }),
                                                cast_exact_box(step.reach()))));
        ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                    {-0.25_x, 0.25_x}
        }),
                                                cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(inside(step.reach(), cast_exact_box(bound))));
    }

    Void test_time_varying_selection() {
        // x' = u(t), y' = x, u(t) in [-1,1]. A switching input with
        // u=+1 then -1 produces (x(1/2),y(1/2))=(0,1/16).
        BoxDomainType domain({
            {-1, 1},
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar x = Scalar::coordinate(domain, 0u, sweeper);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain, x});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        TaylorMultifunctionIntegrator integrator;
        ExactBoxType initial({
            {0, 0},
            {0, 0}
        });
        UpperBoxType bound({
            {-1, 1},
            {-1, 1}
        });

        const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, StepSizeType(0.5_x), bound));
        const ExactBoxType switching_endpoint({
            {       0,        0},
            {0.0625_x, 0.0625_x}
        });
        ARIADNE_TESTING_PROVE(definitely(subset(switching_endpoint, cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(subset(switching_endpoint, cast_exact_box(step.reach()))));
    }

    Void test_reject_uncertified_bound() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        TaylorMultifunctionIntegrator integrator;
        ExactBoxType initial({
            {0, 0}
        });

        // The reach candidate cannot fit inside this state bound.
        UpperBoxType insufficient({
            {-0.125_x, 0.125_x}
        });
        ARIADNE_TESTING_EXPECT_THROWS(FlowBoundsException, integrator.step(ValidatedIntegrationRequest(field, initial, StepSizeType(0.5_x), insufficient)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, integrator.step(ValidatedIntegrationRequest(field, initial, StepSizeType(0u), UpperBoxType({
                                                                                                                                               {-1, 1}
        }))));

        // A box extension must not be evaluated beyond the model domain.
        UpperBoxType outside_domain({
            {-2, 2}
        });
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, field.evaluate(outside_domain));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, integrator.step(ValidatedIntegrationRequest(field, initial, StepSizeType(0.5_x), outside_domain)));
    }

    // An interior bound must certify the very same constant inclusion.
    // This isolates the continuation test from domain-boundary handling.
    Void test_interior_valid_step() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        TaylorMultifunctionIntegrator integrator;
        ExactBoxType initial({
            {0, 0}
        });
        UpperBoxType interior({
            {-0.5_x, 0.5_x}
        });
        const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, StepSizeType(0.25_x), interior));
        ARIADNE_TESTING_PROVE(definitely(inside(step.reach(), cast_exact_box(interior))));
        ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                    {-0.25_x, 0.25_x}
        }),
                                                cast_exact_box(step.evolve()))));
    }

    // The equality case is legitimate: the bounding box may coincide with
    // the (closed) domain of the Taylor model.
    Void test_boundary_domain_check() {
        BoxDomainType domain({
            {-1, 1}
        });
        UpperBoxType same_bound({
            {-1, 1}
        });
        ARIADNE_TESTING_PROVE(definitely(subset(same_bound, domain)));
    }

    Void test_boundary_box_evaluation() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        UpperBoxType same_bound({
            {-1, 1}
        });
        const auto values = field.evaluate(same_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(values.dimension(), 1u);
        ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                    {-1, 1}
        }),
                                                cast_exact_box(values))));
    }

    Void test_reject_dimension_mismatch() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar x = Scalar::coordinate(domain, 0u, sweeper);
        VectorModel model({x, x});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        TaylorMultifunctionIntegrator integrator;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, integrator.step(ValidatedIntegrationRequest(field, ExactBoxType({
                                                                                                                    {0, 0}
        }),
                                                                                                         StepSizeType(0.25_x), UpperBoxType({{-1, 1}}))));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_multifunction_integrator");
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_preconditioned_multifunction_fields);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_constant_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_time_varying_selection);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_reject_uncertified_bound);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_reject_dimension_mismatch);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_interior_valid_step);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_boundary_domain_check);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_boundary_box_evaluation);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
