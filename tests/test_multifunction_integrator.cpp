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

#include "../src/coordinated_accuracy_controller.hpp"
#include "../src/numerical_producer.hpp"
#include "function/taylor_multifunction.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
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
        // Evaluation outside the local domain or with the wrong dimension is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      transformed.evaluate(UpperBoxType({
                                          {-2, 2},
                                          {-2, 2}
        })));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      transformed.evaluate(UpperBoxType({
                                          {-1, 1}
        })));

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
        // A nonfinite linear entry is rejected by the exact inverse.
        Matrix<FloatDP> nonfinite_map = map;
        nonfinite_map[0u][0u] = FloatDP::inf(dp);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, centre, nonfinite_map, local));
        // A nonfinite centre is rejected before any inversion.
        Vector<FloatDP> nonfinite_centre = centre;
        nonfinite_centre[0u] = FloatDP::inf(dp);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, nonfinite_centre, map, local));
        // Incompatible state dimension between centre and local domain.
        const BoxDomainType wrong_local{
            {-1, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, centre, map, wrong_local));
    }

    Void test_constant_inclusion() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain});
        ValidatedIntervalTaylorBoxMultifunctionDP field(model);
        // A constant model has no input coordinates; the structural
        // representation still keeps a degenerate input axis.
        ARIADNE_TESTING_EXPECT_EQUAL(field.inclusion_integrator_field().inputs.dimension(), 1u);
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

    //! \brief Intrinsic velocity uncertainty is not a fresh Taylor error.
    Void test_coordinated_first_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const BoxDomainType domain{
            {-2, 2}
        };
        const ExactBoxType initial{
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1, 1}
        };
        const StepSizeType h(0.125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        const Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        const ValidatedIntervalTaylorBoxMultifunctionDP field(VectorModel({uncertain}));
        TaylorMultifunctionIntegrator integrator;
        integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
        const CoordinatedAccuracyTargets targets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}};
        CoordinatedAccuracyController controller(targets, 2u);
        // The default threshold-only factory cannot certify graded Horner
        // trials. Keep that unsupported configuration explicit.
        ARIADNE_TESTING_EXPECT_EXCEPTION(controller.step(integrator,
                                                         ValidatedIntegrationRequest(field, initial, h, bound)));
        ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        integrator.set_function_factory(ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(graded)));
        for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                   std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                   std::optional{AffinePreconditioningStrategy::QR}}) {
            if (strategy) {
                integrator.set_affine_preconditioning(*strategy, ExactDouble(1e-5));
            } else {
                integrator.clear_affine_preconditioning();
            }
            controller.reset_history();
            const auto first = controller.step(integrator, ValidatedIntegrationRequest(field, initial, h, bound));
            const auto check = [&](const ValidatedIntegrationStep& step) {
                const auto& attempt = controller.last_attempt();
                ARIADNE_TESTING_PROVE(attempt.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_PROVE(!attempt.local.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(attempt.affine_record.has_value(), strategy.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps.size(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), initial);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().front().argument_size(), 2u);
                ARIADNE_TESTING_PROVE(step.symbolic_continuation() != nullptr);
                if (strategy) {
                    const auto check_physical = [&](const auto& record) {
                        ARIADNE_TESTING_PROVE(record.accepted && record.composition.physical_certified);
                        ARIADNE_TESTING_PROVE(record.composition.physical_total_error.at(0u) <= target);
                    };
                    for (const auto& record: attempt.affine_record->reaches) {
                        check_physical(record);
                    }
                    check_physical(attempt.affine_record->endpoint.value());
                } else {
                    ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(0u) <= target);
                    for (const auto& record: attempt.record.reaches) {
                        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) <= target);
                    }
                }
                const auto& endpoint = step.symbolic_continuation()->evolve_model();
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint.argument_size(), 1u);
            };
            check(first);
            const auto second = controller.step(integrator, ValidatedIntegrationRequest(field, first, h, bound));
            check(second);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            const auto& symbolic = *second.symbolic_continuation();
            const auto section = symbolic.reach_section(second.initial_time() + hlf(h));
            ARIADNE_TESTING_PROVE(section.domain() == symbolic.evolve_model().domain());
            for (const X& x0: {X(-0.125_x, dp), X(0.0625_x, dp), X(0.125_x, dp)}) {
                const Vector<X> point({x0});
                const auto endpoint = symbolic.evolve_model()(point)[0u];
                const auto middle = section(point)[0u];
                for (const X& v1: {X(-1, dp), X(1, dp)}) {
                    for (const X& v2: {X(-1, dp), X(1, dp)}) {
                        ARIADNE_TESTING_PROVE(refines(x0 + X(h, dp) * (v1 + v2), endpoint));
                        ARIADNE_TESTING_PROVE(refines(x0 + X(h, dp) * v1 + X(hlf(h), dp) * v2, middle));
                    }
                }
                // Independent choices survive in the enclosure, but not as
                // extra parameters. Reach has a uniform slab remainder.
                const X max_width = 4 * X(h, dp) + X(0.0009765625_x, dp);
                ARIADNE_TESTING_PROVE(endpoint.upper_raw() - endpoint.lower_raw() < max_width.upper_raw());
                ARIADNE_TESTING_PROVE(middle.upper_raw() - middle.lower_raw() < max_width.upper_raw());
            }
            // The input width is far larger than either numerical budget.
            ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                        {-0.375_x, 0.375_x}
            }),
                                                    cast_exact_box(second.evolve()))));
        }
        integrator.clear_affine_preconditioning();
        auto unsupported_settings = controller.configuration();
        unsupported_settings.local = CoordinatedLocalAccuracyConfiguration{target, 1u, false};
        CoordinatedAccuracyController unsupported(unsupported_settings);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      unsupported.step(integrator, ValidatedIntegrationRequest(field, initial, h, bound)));
        ARIADNE_TESTING_PROVE(!unsupported.last_attempt().accepted);
    }

    //! \brief Correlated maps are carried without new first-order input parameters.
    Void test_coordinated_correlated_first_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-4, 4}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        const auto initial = factory.create_identity(domain);
        const auto coordinate = initial.get(0u);
        const auto clock = coordinate + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinate;
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            states,
            IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        TaylorMultifunctionIntegrator integrator;
        integrator.set_function_factory(factory);
        integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
        const CoordinatedAccuracyTargets targets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}};
        for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                   std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                   std::optional{AffinePreconditioningStrategy::QR}}) {
            if (strategy) {
                integrator.set_affine_preconditioning(*strategy, ExactDouble(1e-5));
            } else {
                integrator.clear_affine_preconditioning();
            }
            CoordinatedAccuracyController controller(targets, 2u);
            const auto first = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                               std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field)),
                                                               initial, clock, parameters, h, bound));
            const auto check = [&](const ValidatedIntegrationStep& step, const StepSizeType& before) {
                const auto& attempt = controller.last_attempt();
                ARIADNE_TESTING_PROVE(attempt.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_PROVE(!step.has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                ARIADNE_TESTING_PROVE(!attempt.local.has_value() && attempt.rejected_steps.empty());
                if (strategy) {
                    const auto certify = [&](const auto& record) {
                        ARIADNE_TESTING_PROVE(record.accepted && record.composition.physical_certified);
                        ARIADNE_TESTING_PROVE(record.composition.physical_total_error.at(0u) <= target);
                    };
                    for (const auto& record: attempt.affine_record->reaches) {
                        certify(record);
                    }
                    certify(attempt.affine_record->endpoint.value());
                } else {
                    ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(0u) <= target);
                    for (const auto& record: attempt.record.reaches) {
                        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) <= target);
                    }
                }
                const auto& symbolic = *step.symbolic_continuation();
                const auto check_section = [&](const SymbolicTaylorState& map, const StepSizeType& time) {
                    ARIADNE_TESTING_EXPECT_EQUAL(map.domain(), domain);
                    const X elapsed(before + time, dp);
                    for (const X& x0: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                        const Vector<X> sample({x0});
                        const X centre = x0 + 3 * elapsed + sqr(elapsed) / 2;
                        const X uncertainty = X(0.125_x, dp) * elapsed;
                        const auto value = map(sample)[0u];
                        ARIADNE_TESTING_PROVE(refines(centre - uncertainty, value) && refines(centre + uncertainty, value));
                        // First order boxes t and p independently over the
                        // step; do not require exact cancellation in that box.
                        ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() < FloatDP(0.0625_x, dp));
                    }
                };
                check_section(symbolic.evolve_model(), h);
                check_section(symbolic.reach_section(hlf(h)), hlf(h));
            };
            check(first, StepSizeType(0u));
            const auto second = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                                std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field)),
                                                                first, clock + first.time_step(), parameters, h, bound));
            check(second, first.time_step());
        }
    }

    //! \brief Exercise a genuinely rotated frame, correlated timed maps and shared input.
    Void test_coordinated_rotated_first_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const FloatDP zero(0u, dp);
        const FloatDP reach_limit(0.000030517578125_x, dp), endpoint_limit(0.0000152587890625_x, dp);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-8, 8},
            {-8, 8}
        };
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        const auto coordinates = factory.create_identity(domain);
        auto initial = coordinates;
        initial[1u] = coordinates.get(1u) + X(0.5_x, dp) * coordinates.get(0u);
        const auto clock = coordinates.get(0u) + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinates.get(0u);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u, -t - p - u
        }),
            states,
            IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorMultifunctionIntegrator integrator;
        integrator.set_function_factory(factory);
        integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
        CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{reach_limit, endpoint_limit},
                                       std::vector<FloatDP>{endpoint_limit, reach_limit}},
            2u, true, std::nullopt
        };
        settings.predict_compatible_affine = true;
        for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                   std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                   std::optional{AffinePreconditioningStrategy::QR}}) {
            if (strategy) {
                integrator.set_affine_preconditioning(*strategy, ExactDouble(1e-5));
            } else {
                integrator.clear_affine_preconditioning();
            }
            CoordinatedAccuracyController controller(settings);
            const auto first = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                               field_ref, initial, clock, parameters, h, bound));
            if (strategy == AffinePreconditioningStrategy::QR) {
                const auto& input_frame = controller.last_attempt().affine_input_frame;
                ARIADNE_TESTING_REQUIRE(input_frame.has_value());
                ARIADNE_TESTING_PROVE(input_frame->linear[1u][0u] != zero);
            }
            const auto check_step = [&](const ValidatedIntegrationStep& step, const StepSizeType& before) {
                const auto& attempt = controller.last_attempt();
                ARIADNE_TESTING_PROVE(attempt.accepted && !attempt.local.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_PROVE(!step.has_explicit_time() && !attempt.reused_affine_prediction);
                ARIADNE_TESTING_PROVE(!attempt.published_affine_prediction && attempt.rejected_steps.empty());
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                if (strategy) {
                    ARIADNE_TESTING_REQUIRE(attempt.affine_record.has_value());
                    ARIADNE_TESTING_REQUIRE(attempt.affine_input_frame.has_value());
                    const auto& A = attempt.affine_input_frame->linear;
                    const auto certify = [&](const auto& record, const std::vector<FloatDP>& limits) {
                        ARIADNE_TESTING_PROVE(record.accepted && record.composition.physical_certified);
                        for (SizeType i = 0u; i != 2u; ++i) {
                            X mapped(zero);
                            for (SizeType j = 0u; j != 2u; ++j) {
                                mapped += abs(X(A[i][j])) * X(record.native_local_errors.at(j));
                            }
                            ARIADNE_TESTING_PROVE(mapped.upper_raw() == record.mapped_local_errors.at(i));
                            ARIADNE_TESTING_PROVE(record.composition.physical_total_error.at(i) <= limits.at(i));
                        }
                    };
                    for (const auto& record: attempt.affine_record->reaches) {
                        certify(record, *settings.targets.reach);
                    }
                    certify(attempt.affine_record->endpoint.value(), *settings.targets.endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain(), domain);
                } else {
                    for (const auto& record: attempt.record.reaches) {
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(i) <= settings.targets.reach->at(i));
                        }
                    }
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(i) <= settings.targets.endpoint->at(i));
                    }
                }
                ARIADNE_TESTING_REQUIRE(step.symbolic_continuation() != nullptr);
                const auto& symbolic = *step.symbolic_continuation();
                const auto check_section = [&](const SymbolicTaylorState& map, const StepSizeType& time) {
                    ARIADNE_TESTING_EXPECT_EQUAL(map.domain(), domain);
                    const X elapsed(before + time, dp);
                    const X drift = 3 * elapsed + sqr(elapsed) / 2;
                    for (const X& s0: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                        for (const X& s1: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                            const Vector<X> sample({s0, s1});
                            const auto value = map(sample);
                            for (const X& a: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                for (const X& b: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                    const X increment = drift + a * X(before, dp) + b * X(time, dp);
                                    ARIADNE_TESTING_PROVE(refines(s0 + increment, value[0u]));
                                    ARIADNE_TESTING_PROVE(refines(s1 + X(0.5_x, dp) * s0 - increment, value[1u]));
                                }
                            }
                            // The rotated box need not preserve exact cancellation,
                            // but reboxing the initial state would lose this width.
                            for (SizeType i = 0u; i != 2u; ++i) {
                                ARIADNE_TESTING_PROVE(value[i].upper_raw() - value[i].lower_raw() < FloatDP(0.125_x, dp));
                            }
                        }
                    }
                };
                check_section(symbolic.evolve_model(), h);
                check_section(symbolic.reach_section(hlf(h)), hlf(h));
            };
            check_step(first, StepSizeType(0u));
            const auto second = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, first, clock + first.time_step(), parameters, h, bound));
            check_step(second, first.time_step());
        }
    }

    //! \brief Physical row budgets and intrinsic input error under a rotated frame.
    Void test_coordinated_rotated_high_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const FloatDP zero(0u, dp);
        const FloatDP reach_limit(0.000030517578125_x, dp), endpoint_limit(0.0000152587890625_x, dp);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-8, 8},
            {-8, 8}
        };
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        const auto coordinates = factory.create_identity(domain);
        auto initial = coordinates;
        initial[1u] = coordinates.get(1u) + X(0.5_x, dp) * coordinates.get(0u);
        const auto clock = coordinates.get(0u) + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - coordinates.get(0u);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u, -t - p - u
        }),
            states,
            IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        // Zero retains no input axes and makes the intrinsic input
        // error nonzero, including in the genuinely rotated frame.
        SelectedParametricMultifunctionIntegrator integrator(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ZeroApproximation()));
        integrator.set_function_factory(factory);
        integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
        CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{reach_limit, endpoint_limit},
                                       std::vector<FloatDP>{endpoint_limit, reach_limit}},
            2u, true, std::nullopt
        };
        settings.predict_compatible_affine = true;
        for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                   std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                   std::optional{AffinePreconditioningStrategy::QR}}) {
            if (strategy) {
                integrator.set_affine_preconditioning(*strategy, ExactDouble(1e-5));
            } else {
                integrator.clear_affine_preconditioning();
            }
            CoordinatedAccuracyController controller(settings);
            const auto first = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                               field_ref, initial, clock, parameters, h, bound));
            if (strategy == AffinePreconditioningStrategy::QR) {
                const auto& input_frame = controller.last_attempt().affine_input_frame;
                ARIADNE_TESTING_REQUIRE(input_frame.has_value());
                ARIADNE_TESTING_PROVE(input_frame->linear[1u][0u] != zero);
            }
            const auto check_step = [&](const ValidatedIntegrationStep& step, const StepSizeType& before) {
                const auto& attempt = controller.last_attempt();
                ARIADNE_TESTING_PROVE(attempt.accepted && !attempt.local.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_PROVE(!step.has_explicit_time() && !attempt.reused_affine_prediction);
                ARIADNE_TESTING_PROVE(!attempt.published_affine_prediction && attempt.rejected_steps.empty());
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                if (strategy) {
                    ARIADNE_TESTING_REQUIRE(attempt.affine_record.has_value());
                    ARIADNE_TESTING_REQUIRE(attempt.affine_input_frame.has_value());
                    const auto& A = attempt.affine_input_frame->linear;
                    const auto certify = [&](const auto& record, const std::vector<FloatDP>& limits) {
                        ARIADNE_TESTING_PROVE(record.accepted && record.composition.physical_certified);
                        for (SizeType i = 0u; i != 2u; ++i) {
                            X mapped(zero);
                            for (SizeType j = 0u; j != 2u; ++j) {
                                mapped += abs(X(A[i][j])) * X(record.native_local_errors.at(j));
                            }
                            ARIADNE_TESTING_PROVE(mapped.upper_raw() == record.mapped_local_errors.at(i));
                            ARIADNE_TESTING_PROVE(record.composition.physical_total_error.at(i) <= limits.at(i));
                        }
                    };
                    for (const auto& record: attempt.affine_record->reaches) {
                        certify(record, *settings.targets.reach);
                    }
                    certify(attempt.affine_record->endpoint.value(), *settings.targets.endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain(), domain);
                } else {
                    for (const auto& record: attempt.record.reaches) {
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(i) <= settings.targets.reach->at(i));
                        }
                    }
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(i) <= settings.targets.endpoint->at(i));
                    }
                }
                ARIADNE_TESTING_REQUIRE(attempt.reach_input_approximation_errors.size() == 2u);
                ARIADNE_TESTING_REQUIRE(attempt.endpoint_input_approximation_errors.size() == 2u);
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors[i] > reach_limit);
                    ARIADNE_TESTING_PROVE(attempt.endpoint_input_approximation_errors[i] > endpoint_limit);
                }
                ARIADNE_TESTING_REQUIRE(step.symbolic_continuation() != nullptr);
                const auto& symbolic = *step.symbolic_continuation();
                const auto check_section = [&](const SymbolicTaylorState& map, const StepSizeType& time) {
                    ARIADNE_TESTING_EXPECT_EQUAL(map.domain(), domain);
                    const X elapsed(before + time, dp);
                    const X drift = 3 * elapsed + sqr(elapsed) / 2;
                    for (const X& s0: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                        for (const X& s1: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                            const Vector<X> sample({s0, s1});
                            const auto value = map(sample);
                            for (const X& a: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                for (const X& b: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                    const X increment = drift + a * X(before, dp) + b * X(time, dp);
                                    ARIADNE_TESTING_PROVE(refines(s0 + increment, value[0u]));
                                    ARIADNE_TESTING_PROVE(refines(s1 + X(0.5_x, dp) * s0 - increment, value[1u]));
                                }
                            }
                            // Intrinsic input approximation is outside the numerical
                            // budget; preserve the carried pointwise dependence.
                            for (SizeType i = 0u; i != 2u; ++i) {
                                ARIADNE_TESTING_PROVE(value[i].upper_raw() - value[i].lower_raw() < FloatDP(0.125_x, dp));
                            }
                        }
                    }
                };
                check_section(symbolic.evolve_model(), h);
                check_section(symbolic.reach_section(hlf(h)), hlf(h));
            };
            check_step(first, StepSizeType(0u));
            const auto second = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, first, clock + first.time_step(), parameters, h, bound));
            check_step(second, first.time_step());
        }
    }

    //! \brief Independent high-order reach/endpoint charts and numerical budgets.
    Void test_coordinated_high_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const BoxDomainType states{
            {-2, 2}
        };
        const ExactBoxType initial{
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                u
        }),
            BoxDomainType{{-0.125_x, 0.125_x}}, states);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        for (const auto& reach: {InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation())}) {
            for (const auto& endpoint: {InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()), InputApproximation(AffineApproximation())}) {
                SelectedParametricMultifunctionIntegrator integrator(base, reach, endpoint);
                integrator.set_function_factory(ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(graded)));
                integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
                CoordinatedAccuracyController controller(
                    CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}}, 2u);
                const auto check = [&](const ValidatedIntegrationStep& step, SizeType carried, const StepSizeType& before) {
                    const auto& attempt = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(attempt.accepted && attempt.rejected_steps.empty());
                    ARIADNE_TESTING_REQUIRE(attempt.record.endpoint.has_value());
                    ARIADNE_TESTING_REQUIRE(attempt.record.reaches.size() == 1u);
                    ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(0u) <= target);
                    ARIADNE_TESTING_PROVE(attempt.record.reaches.front().certified_scalar_errors.at(0u) <= target);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), before);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), carried + reach.reference().index());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), carried + (endpoint.reference().index() == 0u ? 0u : (endpoint.reference().index() == 1u ? 1u : 2u)));
                    ARIADNE_TESTING_REQUIRE(step.symbolic_continuation() != nullptr);
                    const auto& symbolic = *step.symbolic_continuation();
                    const auto middle = symbolic.reach_section(before + hlf(h));
                    ARIADNE_TESTING_EXPECT_EQUAL(middle.argument_size(), carried + reach.reference().index());
                    const X end_radius = X(0.125_x, dp) + X(0.125_x, dp) * X(before + h, dp);
                    const X mid_radius = X(0.125_x, dp) + X(0.125_x, dp) * X(before + hlf(h), dp);
                    const auto end_range = cast_singleton(symbolic.evolve_model().range()[0u]);
                    const auto mid_range = cast_singleton(middle.range()[0u]);
                    ARIADNE_TESTING_PROVE(refines(end_radius, end_range) && refines(-end_radius, end_range));
                    ARIADNE_TESTING_PROVE(refines(mid_radius, mid_range) && refines(-mid_radius, mid_range));
                    ARIADNE_TESTING_REQUIRE(attempt.reach_input_approximation_errors.size() == 1u);
                    ARIADNE_TESTING_REQUIRE(attempt.endpoint_input_approximation_errors.size() == 1u);
                    if (reach.reference().index() == 0u) {
                        ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors[0u] > target);
                    }
                };
                const auto first = controller.step(integrator, ValidatedIntegrationRequest(field, initial, h, bound));
                check(first, 1u, StepSizeType(0u));
                const auto second = controller.step(integrator, ValidatedIntegrationRequest(
                                                                    std::cref(static_cast<const ValidatedBoxMultifunctionInterface&>(field)), first, h, bound));
                check(second, first.evolve_model().argument_size(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain()[range(0u, first.evolve_model().argument_size())],
                                             first.evolve_model().domain());
            }
        }
    }

    //! \brief Preserve completed input-error evidence when a later branch fails.
    //! \details A degree-one carried map cannot represent the endpoint's
    //! quadratic dependence. Reach is uncontrolled, not uncertified.
    Void test_high_order_input_evidence_transaction() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp);
        const BoxDomainType states{
            {-2, 2},
            {-2, 2}
        };
        const ExactBoxType initial{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType h(0.125_x);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                sqr(y) + u,
                EffectiveScalarMultivariateFunction::constant(3u, 0)
        }),
            BoxDomainType{{-0.125_x, 0.125_x}}, states);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 1u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        SelectedParametricMultifunctionIntegrator integrator(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ZeroApproximation()));
        integrator.set_function_factory(ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(graded)));
        integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
        CoordinatedAccuracyController controller(
            CoordinatedAccuracyTargets{
                std::nullopt, std::vector<FloatDP>{zero, zero}
        },
            2u, true);
        const ValidatedIntegrationRequest request(field, initial, h, bound);
        for (unsigned trial = 0u; trial != 2u; ++trial) {
            bool failed = false;
            try {
                (void)controller.step(integrator, request);
            } catch (const CompositionAccuracyExceeded& failure) {
                failed = failure.output() == 0u &&
                         (failure.reason() == CompositionAccuracyFailure::LocalError ||
                          failure.reason() == CompositionAccuracyFailure::HornerError);
            }
            ARIADNE_TESTING_REQUIRE(failed);
            const auto& attempt = controller.last_attempt();
            ARIADNE_TESTING_PROVE(!attempt.accepted && attempt.rejected_steps.empty());
            ARIADNE_TESTING_PROVE(attempt.record.reaches.empty());
            ARIADNE_TESTING_REQUIRE(attempt.record.endpoint.has_value());
            ARIADNE_TESTING_PROVE(!composition_certificate(*attempt.record.endpoint).complete());
            ARIADNE_TESTING_REQUIRE(attempt.reach_input_approximation_errors.size() == 2u);
            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors[0u] > zero);
            ARIADNE_TESTING_PROVE(attempt.endpoint_input_approximation_errors.empty());
            ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty());
            ARIADNE_TESTING_PROVE(controller.suggestions().endpoint.empty());
        }

        // Exercise the common rejection transaction directly on the real
        // partial report. Prescribed inclusions still never retry.
        auto attempt = controller.last_attempt();
        const auto reach_radius = attempt.reach_input_approximation_errors[0u];
        const CoordinatedAccuracyHistory history;
        CoordinatedAccuracyCandidate candidate{controller.configuration(), history, attempt};
        const CompositionAccuracyExceeded failure(CompositionAccuracyFailure::HornerError, 0u);
        candidate.reject_step(h, hlf(h), failure);
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        const auto& rejected = attempt.rejected_steps.front();
        ARIADNE_TESTING_REQUIRE(rejected.reach_input_approximation_errors.size() == 2u);
        ARIADNE_TESTING_PROVE(rejected.reach_input_approximation_errors[0u] == reach_radius);
        ARIADNE_TESTING_PROVE(rejected.endpoint_input_approximation_errors.empty());
        ARIADNE_TESTING_PROVE(rejected.record.endpoint.has_value());
        ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
        ARIADNE_TESTING_PROVE(attempt.endpoint_input_approximation_errors.empty());
        ARIADNE_TESTING_PROVE(!attempt.record.endpoint.has_value());
        ARIADNE_TESTING_PROVE(!attempt.local_duration.has_value());

        // A later rejection after both branches have been assembled must
        // archive even an exact zero vector, rather than treating it as absent.
        attempt.reach_input_approximation_errors = {zero, zero};
        attempt.endpoint_input_approximation_errors = {reach_radius, zero};
        candidate.reject_step(hlf(h), hlf(hlf(h)), failure);
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 2u);
        const auto& first = attempt.rejected_steps.front();
        const auto& second = attempt.rejected_steps.back();
        ARIADNE_TESTING_PROVE(first.reach_input_approximation_errors.at(0u) == reach_radius);
        ARIADNE_TESTING_PROVE(first.endpoint_input_approximation_errors.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_input_approximation_errors.size(), 2u);
        ARIADNE_TESTING_PROVE(second.reach_input_approximation_errors.at(0u) == zero);
        ARIADNE_TESTING_EXPECT_EQUAL(second.endpoint_input_approximation_errors.size(), 2u);
        ARIADNE_TESTING_PROVE(second.endpoint_input_approximation_errors.at(0u) == reach_radius);
        ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
        ARIADNE_TESTING_PROVE(attempt.endpoint_input_approximation_errors.empty());
    }

    //! \brief Retain fixed parameters separately from new input axes in timed inclusions.
    Void test_coordinated_timed_high_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const ExactBoxType initial{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-4, 4}
        };
        const BoxDomainType parameters{
            {0.875_x, 1.125_x}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType start(2u), h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            states,
            IntervalDomainType(1, 4), parameters, BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        for (const auto& endpoint: {InputApproximation(ConstantApproximation()), InputApproximation(AffineApproximation())}) {
            SelectedParametricMultifunctionIntegrator integrator(base, InputApproximation(ZeroApproximation()), endpoint);
            integrator.set_function_factory(ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(graded)));
            integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
            CoordinatedAccuracyController controller(
                CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}}, 2u);
            const SizeType fresh = endpoint.reference().index() == 1u ? 1u : 2u;
            const auto check = [&](const ValidatedIntegrationStep& step, SizeType carried, const StepSizeType& before) {
                const auto& attempt = controller.last_attempt();
                ARIADNE_TESTING_PROVE(attempt.accepted);
                ARIADNE_TESTING_PROVE(step.has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), before);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), carried);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), carried + fresh);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain()[1u], parameters[0u]);
                ARIADNE_TESTING_REQUIRE(attempt.record.endpoint.has_value());
                ARIADNE_TESTING_REQUIRE(attempt.record.reaches.size() == 1u);
                ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(0u) <= target);
                ARIADNE_TESTING_PROVE(attempt.record.reaches.front().certified_scalar_errors.at(0u) <= target);
                ARIADNE_TESTING_REQUIRE(attempt.reach_input_approximation_errors.size() == 1u);
                ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors[0u] > target);
                ARIADNE_TESTING_REQUIRE(step.symbolic_continuation() != nullptr);
                const auto middle = step.symbolic_continuation()->reach_section(before + hlf(h));
                ARIADNE_TESTING_EXPECT_EQUAL(middle.argument_size(), carried);
                const auto duration = X(before + h - start, dp);
                const auto mid_duration = X(before + hlf(h) - start, dp);
                const auto end_range = cast_singleton(step.evolve()[0u]);
                const auto mid_range = cast_singleton(middle.range()[0u]);
                const auto check_enclosure = [&](const X& elapsed, const X& enclosure) {
                    ARIADNE_TESTING_PROVE(refines(X(-0.125_x, dp) + X(2.75_x, dp) * elapsed + X(0.5_x, dp) * elapsed * elapsed, enclosure));
                    ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp) + X(3.25_x, dp) * elapsed + X(0.5_x, dp) * elapsed * elapsed, enclosure));
                };
                check_enclosure(duration, end_range);
                check_enclosure(mid_duration, mid_range);
                // Vary the persistent parameter at zero surrogate inputs.
                // The physical nominal endpoint must remain pointwise valid.
                for (const auto& parameter: {X(0.875_x, dp), X(1.125_x, dp)}) {
                    Vector<X> sample(step.evolve_model().argument_size(), X(0u, dp));
                    sample[1u] = parameter;
                    const auto expected = (X(2u, dp) + parameter) * duration + X(0.5_x, dp) * duration * duration;
                    ARIADNE_TESTING_PROVE(refines(expected, step.evolve_model()(sample)[0u]));
                }
            };
            const auto first = controller.step(integrator,
                                               ValidatedIntegrationRequest(field_ref, initial, start, h, parameters, bound));
            check(first, 2u, start);
            const auto second = controller.step(integrator,
                                                ValidatedIntegrationRequest(field_ref, first, h, bound));
            check(second, first.evolve_model().argument_size(), start + h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain()[range(0u, first.evolve_model().argument_size())],
                                         first.evolve_model().domain());
        }
    }

    //! \brief Correlated clock/parameter cancellation with fresh high-order input axes.
    Void test_coordinated_correlated_high_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-4, 4}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        const auto initial = factory.create_identity(domain);
        const auto clock = initial.get(0u) + X(2u, dp);
        auto parameters = factory.create_zeros(1u, domain);
        parameters[0u] = X(1u, dp) - initial.get(0u);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            states,
            IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        for (const auto& endpoint: {InputApproximation(ConstantApproximation()), InputApproximation(AffineApproximation())}) {
            SelectedParametricMultifunctionIntegrator integrator(base, InputApproximation(ZeroApproximation()), endpoint);
            integrator.set_function_factory(factory);
            integrator.set_remainder_policy(SymbolicRemainderPolicy(32u));
            CoordinatedAccuracyController controller(
                CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}}, 2u);
            const SizeType fresh = endpoint.reference().index() == 1u ? 1u : 2u;
            const auto check = [&](const ValidatedIntegrationStep& step, const StepSizeType& before, SizeType carried) {
                const auto& attempt = controller.last_attempt();
                ARIADNE_TESTING_PROVE(attempt.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_PROVE(!step.has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), carried);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), carried + fresh);
                ARIADNE_TESTING_REQUIRE(attempt.record.endpoint.has_value());
                ARIADNE_TESTING_REQUIRE(attempt.record.reaches.size() == 1u);
                ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(0u) <= target);
                ARIADNE_TESTING_PROVE(attempt.record.reaches.front().certified_scalar_errors.at(0u) <= target);
                ARIADNE_TESTING_REQUIRE(attempt.reach_input_approximation_errors.size() == 1u);
                ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors[0u] > target);
                ARIADNE_TESTING_REQUIRE(step.symbolic_continuation() != nullptr);
                const auto& symbolic = *step.symbolic_continuation();
                const auto middle = symbolic.reach_section(hlf(h));
                ARIADNE_TESTING_EXPECT_EQUAL(middle.argument_size(), carried);
                for (const X& x0: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                    for (const X& input: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                        Vector<X> sample(carried + fresh, input);
                        sample[0u] = x0;
                        const X elapsed(before + h, dp);
                        const X expected = x0 + (3 + input) * elapsed + sqr(elapsed) / 2;
                        ARIADNE_TESTING_PROVE(refines(expected, symbolic.evolve_model()(sample)[0u]));
                        Vector<X> reach_sample(carried, input);
                        reach_sample[0u] = x0;
                        const X middle_elapsed(before + hlf(h), dp);
                        const X centre = x0 + 3 * middle_elapsed + sqr(middle_elapsed) / 2 + input * X(before, dp);
                        const X radius = X(0.125_x, dp) * X(hlf(h), dp);
                        const auto value = middle(reach_sample)[0u];
                        ARIADNE_TESTING_PROVE(refines(centre - radius, value) && refines(centre + radius, value));
                        // Conditioning preserves t0+p=3 pointwise. Only
                        // the current step's input uncertainty is free here.
                        ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() < FloatDP(0.03125_x, dp));
                    }
                }
            };
            const auto first = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                               field_ref, initial, clock, parameters, h, bound));
            check(first, StepSizeType(0u), 1u);
            const auto carried_domain = first.evolve_model().domain();
            const auto next_clock = first.endpoint_clock_map(clock);
            const auto next_parameters = first.lift_map_to_endpoint_domain(parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(next_clock.domain(), carried_domain);
            ARIADNE_TESTING_EXPECT_EQUAL(next_parameters.domain(), carried_domain);
            // The prepared carried state, not just its original argument
            // domain, must be enclosed by the supplied physical bound.
            const UpperBoxType too_small{
                {-0.125_x, 0.125_x}
            };
            bool bound_failed = false;
            try {
                (void)controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                      field_ref, first, next_clock, next_parameters, h, too_small));
            } catch (const FlowBoundsException&) {
                bound_failed = true;
            }
            ARIADNE_TESTING_REQUIRE(bound_failed);
            const auto& failed = controller.last_attempt();
            ARIADNE_TESTING_PROVE(!failed.accepted && !failed.local_duration.has_value());
            ARIADNE_TESTING_PROVE(failed.record.reaches.empty() && !failed.record.endpoint.has_value());
            ARIADNE_TESTING_PROVE(failed.reach_input_approximation_errors.empty());
            ARIADNE_TESTING_PROVE(failed.endpoint_input_approximation_errors.empty());
            const auto second = controller.step(integrator, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, first, next_clock, next_parameters, h, bound));
            check(second, h, 1u + fresh);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain()[range(0u, 1u + fresh)], carried_domain);
        }
    }

    //! \brief Common transactional reconditioning for both inclusion backends.
    Void test_coordinated_inclusion_reconditioning() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        using P = ReconditioningPlan::VectorPatch;
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-4, 4}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const FloatDP inherited(0.015625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        auto native_initial = P::identity(domain, graded);
        native_initial.model(0u).set_error(ErrorType(inherited));
        const ValidatedVectorMultivariateFunctionPatch initial(native_initial);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            states,
            IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}},
            BoxDomainType{{-0.125_x, 0.125_x}});
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorMultifunctionIntegrator first_order;
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        const AdaptiveReconditioningPolicy blocked_policy({FloatDP(0.001953125_x, dp), 1u});
        const AdaptiveReconditioningPolicy disabled({FloatDP(0.001953125_x, dp), std::nullopt, false});
        for (auto* solver: {static_cast<IntegratorBase*>(&first_order), static_cast<IntegratorBase*>(&high_order)}) {
            const SizeType fresh = solver == &high_order ? 1u : 0u;
            solver->set_function_factory(factory);
            solver->set_remainder_policy(SymbolicRemainderPolicy(32u));
            for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                       std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                       std::optional{AffinePreconditioningStrategy::QR}}) {
                if (strategy) {
                    solver->set_affine_preconditioning(*strategy, ExactDouble(1e-5));
                } else {
                    solver->clear_affine_preconditioning();
                }
                CoordinatedAccuracyController controller(
                    CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}}, 2u);
                const auto coordinate = factory.create_coordinate(domain, 0u);
                const auto clock = coordinate + X(2u, dp);
                auto parameters = factory.create_zeros(1u, domain);
                parameters[0u] = X(1u, dp) - coordinate;
                const auto first = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, initial, clock, parameters, h, bound));
                const auto carried = first.evolve_model().domain();
                const auto next_clock = first.endpoint_clock_map(clock);
                const auto next_parameters = first.lift_map_to_endpoint_domain(parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(next_clock.domain(), carried);
                ARIADNE_TESTING_EXPECT_EQUAL(next_parameters.domain(), carried);
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field_ref, first, next_clock, next_parameters, h, bound);
                const auto blocked = controller.step_reconditioned(*solver, request, blocked_policy);
                ARIADNE_TESTING_PROVE(blocked.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
                ARIADNE_TESTING_PROVE(!blocked.step && !blocked.initial_clock && !blocked.parameters);
                ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
                auto fork = controller;
                const auto inactive = fork.step_reconditioned(*solver, request, disabled);
                ARIADNE_TESTING_PROVE(inactive.decision.status == ReconditioningDecisionStatus::Disabled);
                ARIADNE_TESTING_REQUIRE(inactive.step.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(inactive.step->evolve_model().argument_size(), carried.dimension() + fresh);
                const auto accepted = controller.step_reconditioned(*solver, request, enabled);
                ARIADNE_TESTING_PROVE(accepted.decision.status == ReconditioningDecisionStatus::Ready);
                ARIADNE_TESTING_REQUIRE(accepted.step.has_value() && accepted.initial_clock.has_value() && accepted.parameters.has_value());
                ARIADNE_TESTING_PROVE(controller.last_attempt().accepted);
                const auto& step = *accepted.step;
                const auto changed = accepted.decision.plan->target_domain();
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.initial_clock->domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameters->domain(), changed);
                ARIADNE_TESTING_EXPECT_EQUAL(changed[0u], domain[0u]);
                ARIADNE_TESTING_PROVE(changed.dimension() > carried.dimension());
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), changed.dimension() + fresh);
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain()[range(0u, changed.dimension())], changed);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), changed.dimension());
                ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), carried);
                const auto endpoint_clock = step.endpoint_clock_map(*accepted.initial_clock);
                const auto endpoint_parameters = step.lift_map_to_endpoint_domain(*accepted.parameters);
                const auto endpoint_domain = step.evolve_model().domain();
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint_clock.domain(), endpoint_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint_parameters.domain(), endpoint_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(step.endpoint_added_parameter_domain(changed).dimension(), fresh);
                const auto middle = step.symbolic_continuation()->reach_section(hlf(h));
                for (const X& x0: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                    Vector<X> sample(changed.dimension(), X(-1, 1, dp));
                    for (SizeType i = 0u; i != changed.dimension(); ++i) {
                        sample[i] = cast_singleton(changed[i]);
                    }
                    sample[0u] = x0;
                    const auto joint = (*accepted.initial_clock)(sample) + (*accepted.parameters)(sample)[0u];
                    ARIADNE_TESTING_PROVE(refines(X(3u, dp) + X(h, dp), joint));
                    ARIADNE_TESTING_PROVE(joint.upper_raw() - joint.lower_raw() < target);
                    const X elapsed(h + hlf(h), dp);
                    const X centre = x0 + 3 * elapsed + sqr(elapsed) / 2;
                    const X radius = X(inherited) + X(0.125_x, dp) * elapsed;
                    const auto value = middle(sample)[0u];
                    ARIADNE_TESTING_PROVE(refines(centre - radius, value) && refines(centre + radius, value));
                    Vector<X> endpoint_sample(endpoint_domain.dimension(), X(0u, dp));
                    for (SizeType i = 0u; i != endpoint_domain.dimension(); ++i) {
                        endpoint_sample[i] = i < changed.dimension() ? sample[i] : cast_singleton(endpoint_domain[i]);
                    }
                    const auto advanced_joint = endpoint_clock(endpoint_sample) + endpoint_parameters(endpoint_sample)[0u];
                    ARIADNE_TESTING_PROVE(refines(X(3u, dp) + X(h + h, dp), advanced_joint));
                    ARIADNE_TESTING_PROVE(advanced_joint.upper_raw() - advanced_joint.lower_raw() < target);
                }
                // Continue directly with the transformed, lifted maps and the
                // retained symbolic/affine result, without rebuilding charts.
                const auto third = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field_ref, step, endpoint_clock, endpoint_parameters, h, bound));
                ARIADNE_TESTING_PROVE(controller.last_attempt().accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(third.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(third.evolve_model().domain()[range(0u, endpoint_domain.dimension())],
                                             endpoint_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(third.has_affine_continuation(), strategy.has_value());
            }
        }
    }

    //! \brief The same physical inclusion in lifted, timed and conditioned charts.
    Void test_coordinated_inclusion_representation_equivalence() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const ExactBoxType initial{
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType lifted_initial{
            {-0.125_x, 0.125_x},
            { 2.875_x, 3.125_x}
        };
        const ExactBoxType fixed{
            {0.875_x, 1.125_x}
        };
        const BoxDomainType inputs{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType states{
            {-8, 8}
        };
        const BoxDomainType lifted_states{
            {-8, 8},
            {-8, 8}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const UpperBoxType lifted_bound{
            {-2, 2},
            { 2, 4}
        };
        const StepSizeType start(2u), h(0.03125_x);
        const FloatDP target(0.0000152587890625_x, dp);
        const auto q = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedInputFieldBoxAdapterDP autonomous(
            EffectiveVectorMultivariateFunction({q[1u] + q[2u],
                                                 EffectiveScalarMultivariateFunction::constant(3u, 1_z)}),
            inputs, lifted_states);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP timed(
            EffectiveVectorMultivariateFunction({t + p + u}), states,
            IntervalDomainType(1, 4), fixed, inputs);
        const auto autonomous_ref = std::cref(static_cast<const ValidatedBoxMultifunctionInterface&>(autonomous));
        const auto timed_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(timed));
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(graded));
        const auto original = product(initial, fixed);
        const auto original_state = factory.create_projection(original, range(0u, 1u));
        TaylorMultifunctionIntegrator first_order;
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        for (auto* solver: {static_cast<IntegratorBase*>(&first_order), static_cast<IntegratorBase*>(&high_order)}) {
            const SizeType fresh = solver == &high_order ? 1u : 0u;
            solver->set_function_factory(factory);
            solver->set_remainder_policy(SymbolicRemainderPolicy(32u));
            for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                       std::optional{AffinePreconditioningStrategy::QR}}) {
                if (strategy) {
                    solver->set_affine_preconditioning(*strategy, ExactDouble(1e-5));
                } else {
                    solver->clear_affine_preconditioning();
                }
                const auto make_controller = [&](SizeType n) {
                    return CoordinatedAccuracyController(CoordinatedAccuracyTargets{
                                                             std::vector<FloatDP>(n, target), std::vector<FloatDP>(n, target)},
                                                         2u);
                };
                auto lifted_controller = make_controller(2u);
                auto timed_controller = make_controller(1u);
                auto conditioned_controller = make_controller(1u);
                std::optional<ValidatedIntegrationStep> lifted_previous, timed_previous, conditioned_previous;
                for (SizeType k = 0u; k != 2u; ++k) {
                    const StepSizeType before = k == 0u ? StepSizeType(0u) : h;
                    const auto lifted = lifted_controller.step(*solver, lifted_previous
                                                                            ? ValidatedIntegrationRequest(autonomous_ref, *lifted_previous, h, lifted_bound)
                                                                            : ValidatedIntegrationRequest(autonomous_ref, lifted_initial, h, lifted_bound, start));
                    const auto explicit_time = timed_controller.step(*solver, timed_previous
                                                                                  ? ValidatedIntegrationRequest(timed_ref, *timed_previous, h, bound)
                                                                                  : ValidatedIntegrationRequest(timed_ref, initial, start, h, fixed, bound));
                    const auto chart = conditioned_previous ? conditioned_previous->evolve_model().domain() : original;
                    const auto clock = factory.create_constant(chart, X(start + before, dp));
                    auto parameters = factory.create_zeros(1u, chart);
                    parameters[0u] = factory.create_coordinate(chart, 1u);
                    if (conditioned_previous) {
                        // Reject a clock whose elapsed interval exceeds the
                        // original time domain, and a parameter outside its
                        // declared range, before solving either inclusion.
                        const auto bad_clock = factory.create_constant(chart, X(4u, dp));
                        auto bad_parameters = factory.create_zeros(1u, chart);
                        bad_parameters[0u] = factory.create_constant(chart, X(2u, dp));
                        const auto reject = [&](const ValidatedScalarMultivariateFunctionPatch& clock_map,
                                                const ValidatedVectorMultivariateFunctionPatch& parameter_map) {
                            bool failed = false;
                            try {
                                (void)conditioned_controller.step(*solver,
                                                                  ValidatedIntegrationRequest::with_conditioning(
                                                                      timed_ref, *conditioned_previous, clock_map, parameter_map, h, bound));
                            } catch (const std::invalid_argument&) {
                                failed = true;
                            }
                            ARIADNE_TESTING_REQUIRE(failed);
                            const auto& attempt = conditioned_controller.last_attempt();
                            ARIADNE_TESTING_PROVE(!attempt.accepted && !attempt.local_duration.has_value());
                            ARIADNE_TESTING_PROVE(attempt.record.reaches.empty() && !attempt.record.endpoint.has_value());
                            ARIADNE_TESTING_PROVE(attempt.rejected_steps.empty());
                            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
                            ARIADNE_TESTING_PROVE(attempt.endpoint_input_approximation_errors.empty());
                        };
                        reject(bad_clock, parameters);
                        reject(clock, bad_parameters);
                    }
                    const auto conditioned = conditioned_controller.step(*solver, conditioned_previous
                                                                                      ? ValidatedIntegrationRequest::with_conditioning(timed_ref, *conditioned_previous, clock, parameters, h, bound)
                                                                                      : ValidatedIntegrationRequest::with_conditioning(timed_ref, original_state, clock, parameters, h, bound));
                    ARIADNE_TESTING_EXPECT_EQUAL(lifted.initial_time(), start + before);
                    ARIADNE_TESTING_EXPECT_EQUAL(explicit_time.initial_time(), start + before);
                    ARIADNE_TESTING_EXPECT_EQUAL(conditioned.initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(!lifted.has_explicit_time() && explicit_time.has_explicit_time() && !conditioned.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(explicit_time.constant_parameter_domain(), fixed);
                    ARIADNE_TESTING_EXPECT_EQUAL(conditioned.constant_parameter_domain().dimension(), 0u);
                    const SizeType carried = 2u + k * fresh;
                    const auto check = [&](const ValidatedIntegrationStep& step,
                                           const CoordinatedAccuracyController& controller, bool lifted_clock) {
                        const auto& attempt = controller.last_attempt();
                        ARIADNE_TESTING_PROVE(attempt.accepted && attempt.rejected_steps.empty());
                        ARIADNE_TESTING_REQUIRE(attempt.local_duration.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(attempt.local_duration.value(), h);
                        ARIADNE_TESTING_PROVE(!attempt.local.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), carried);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), carried + fresh);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                        const SizeType rows = lifted_clock ? 2u : 1u;
                        if (fresh != 0u) {
                            ARIADNE_TESTING_REQUIRE(attempt.reach_input_approximation_errors.size() == rows);
                            ARIADNE_TESTING_REQUIRE(attempt.endpoint_input_approximation_errors.size() == rows);
                            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors[0u] > target);
                        } else {
                            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
                            ARIADNE_TESTING_PROVE(attempt.endpoint_input_approximation_errors.empty());
                        }
                        if (strategy) {
                            ARIADNE_TESTING_REQUIRE(attempt.affine_record.has_value());
                            const auto& record = *attempt.affine_record;
                            ARIADNE_TESTING_REQUIRE(record.reaches.size() == 1u && record.endpoint.has_value());
                            for (SizeType i = 0u; i != rows; ++i) {
                                ARIADNE_TESTING_PROVE(record.reaches.front().composition.physical_total_error.at(i) <= target);
                                ARIADNE_TESTING_PROVE(record.endpoint->composition.physical_total_error.at(i) <= target);
                            }
                        } else {
                            ARIADNE_TESTING_REQUIRE(attempt.record.reaches.size() == 1u && attempt.record.endpoint.has_value());
                            for (SizeType i = 0u; i != rows; ++i) {
                                ARIADNE_TESTING_PROVE(attempt.record.reaches.front().certified_scalar_errors.at(i) <= target);
                                ARIADNE_TESTING_PROVE(attempt.record.endpoint->certified_scalar_errors.at(i) <= target);
                            }
                        }
                        ARIADNE_TESTING_REQUIRE(step.symbolic_continuation() != nullptr);
                        const auto& symbolic = *step.symbolic_continuation();
                        const auto materialized = symbolic.materialize();
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.time_step(), step.time_step());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.initial_time(), step.initial_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.reach_time_offset(), step.reach_time_offset());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.has_explicit_time(), step.has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.constant_parameter_domain(), step.constant_parameter_domain());
                        ARIADNE_TESTING_REQUIRE(materialized.reach_time_index().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.reach_time_index().value(), step.reach_time_index().value());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.reach_models().size(), step.reach_models().size());
                        ARIADNE_TESTING_EXPECT_EQUAL(materialized.evolve_model().domain(), step.evolve_model().domain());
                        const auto compare_ranges = [&](const UpperBoxType& a, const UpperBoxType& b) {
                            ARIADNE_TESTING_REQUIRE(a.dimension() == b.dimension());
                            for (SizeType i = 0u; i != a.dimension(); ++i) {
                                const X lhs = cast_singleton(a[i]);
                                const X rhs = cast_singleton(b[i]);
                                ARIADNE_TESTING_PROVE(lhs.lower_raw() == rhs.lower_raw());
                                ARIADNE_TESTING_PROVE(lhs.upper_raw() == rhs.upper_raw());
                            }
                        };
                        compare_ranges(materialized.reach(), step.reach());
                        compare_ranges(materialized.evolve(), step.evolve());
                        if (strategy) {
                            const auto& frame = step.affine_continuation()->state;
                            ARIADNE_TESTING_REQUIRE(frame.symbolic_mapping() != nullptr);
                            ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), symbolic.evolve_model().domain());
                            ARIADNE_TESTING_REQUIRE(frame.has_physical_mapping());
                            compare_ranges(UpperBoxType(frame.physical_mapping().range()), step.evolve());
                        }
                        const auto check_map = [&](const SymbolicTaylorState& map, const StepSizeType& dt) {
                            const X elapsed(before + dt, dp);
                            for (const X& x0: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                for (const X& parameter: {X(0.875_x, dp), X(1.125_x, dp)}) {
                                    Vector<X> sample(map.argument_size(), X(0u, dp));
                                    for (SizeType i = 0u; i != map.argument_size(); ++i) {
                                        sample[i] = cast_singleton(map.domain()[i]);
                                    }
                                    sample[0u] = x0;
                                    sample[1u] = lifted_clock ? X(start, dp) + parameter : parameter;
                                    const auto value = map(sample);
                                    const X centre = x0 + (X(start, dp) + parameter) * elapsed + sqr(elapsed) / 2;
                                    const X radius = X(0.125_x, dp) * elapsed;
                                    // All measurable bounded inputs have integrals in this
                                    // interval; constant extreme inputs attain its endpoints.
                                    ARIADNE_TESTING_PROVE(refines(centre - radius, value[0u]) &&
                                                          refines(centre + radius, value[0u]));
                                    if (lifted_clock) {
                                        ARIADNE_TESTING_PROVE(refines(X(start, dp) + parameter + elapsed, value[1u]));
                                    }
                                }
                            }
                        };
                        check_map(symbolic.evolve_model(), h);
                        check_map(symbolic.reach_section(step.initial_time() + hlf(h)), hlf(h));
                    };
                    check(lifted, lifted_controller, true);
                    check(explicit_time, timed_controller, false);
                    check(conditioned, conditioned_controller, false);
                    lifted_previous = lifted;
                    timed_previous = explicit_time;
                    conditioned_previous = conditioned;
                }
            }
        }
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

    //! \brief Fixed-duration inclusion on one shared carried chart.
    //! \brief Common interval inclusion acceptance retains correlated clock/parameter maps.
    void test_native_correlated_interval_inclusions() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}}, states{{-4, 4}};
        const ExactBoxType inputs{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}};
        const StepSizeType h(0.03125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        const auto initial = factory.create_identity(chart);
        const auto clock = initial.get(0u) + X(2u, dp);
        auto parameters = factory.create_zeros(1u, chart);
        parameters[0u] = X(1u, dp) - initial.get(0u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto fixed = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction{time + fixed + input},
            states, IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}}, inputs);
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        TaylorMultifunctionIntegrator first_order;
        SelectedParametricMultifunctionIntegrator constant(base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        SelectedParametricMultifunctionIntegrator affine(base, InputApproximation(ZeroApproximation()), InputApproximation(AffineApproximation()));
        const auto check = [&](IntegratorBase& solver, bool mean_velocity, SizeType fresh) {
            solver.set_function_factory(factory);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field_ref, initial, clock, parameters, h, bound));
            const auto next_clock = first.endpoint_clock_map(clock);
            const auto next_parameters = first.lift_map_to_endpoint_domain(parameters);
            const auto second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field_ref, first, next_clock, next_parameters, h, bound));
            for (const auto* result : {&first, &second}) {
                const bool continued = result == &second;
                const auto carried = continued ? first.evolve_model().domain() : chart;
                const SizeType m = carried.dimension();
                const StepSizeType before = continued ? h : StepSizeType(0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result->reach_time_index().value(), m);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().argument_size(), m + fresh);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), result->evolve_model().domain());
                ARIADNE_TESTING_EXPECT_EQUAL(result->endpoint_added_parameter_domain(carried).dimension(), fresh);
                ARIADNE_TESTING_EXPECT_EQUAL(result->reach_added_parameter_domain(0u, carried).dimension(), mean_velocity ? 1u : 0u);
                const auto sections = result->reach_sections(hlf(h));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const X& x0 : {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                    for (const X& u : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                        const X w = -u;
                        const X old_elapsed(before, dp), elapsed(h, dp), middle(hlf(h), dp);
                        const X prior = x0 + (X(3u, dp) + u) * old_elapsed + sqr(old_elapsed) / X(2u, dp);
                        const X drift = X(3u, dp) + old_elapsed + w;
                        Vector<X> sample(m + fresh, X(0u, dp));
                        sample[0u] = x0;
                        if (continued) sample[1u] = mean_velocity ? X(3u, dp) + u + elapsed / X(2u, dp) : u;
                        sample[m] = mean_velocity ? drift + elapsed / X(2u, dp) : w;
                        const X exact = prior + drift * elapsed + sqr(elapsed) / X(2u, dp);
                        ARIADNE_TESTING_PROVE(refines(exact, result->evolve_model()(sample)[0u]));
                        Vector<X> reach_sample(m + (mean_velocity ? 1u : 0u), X(0u, dp));
                        for (SizeType j = 0u; j != m; ++j) reach_sample[j] = sample[j];
                        if (mean_velocity) reach_sample[m] = drift + middle / X(2u, dp);
                        const X exact_middle = prior + drift * middle + sqr(middle) / X(2u, dp);
                        for (const auto& section : sections)
                            ARIADNE_TESTING_PROVE(refines(exact_middle, section(reach_sample)[0u]));
                    }
                }
            }
            const auto leaves = first.parameter_partition()->subdomains();
            const auto continued = second.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(continued.size() == leaves.size());
            const auto suffix = second.endpoint_added_parameter_domain(first.evolve_model().domain());
            for (SizeType j = 0u; j != leaves.size(); ++j)
                ARIADNE_TESTING_EXPECT_EQUAL(continued[j], product(leaves[j], suffix));
        };
        check(first_order, true, 1u);
        check(constant, false, 1u);
        check(affine, false, 2u);
    }

    //! \brief First-order correlated inclusion retains a joint inherited symbolic remainder.
    void test_native_correlated_symbolic_first_order_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const ExactBoxType states{{-4, 4}, {-4, 4}}, inputs{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}, {-2, 2}};
        const StepSizeType h(0.03125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        const auto initial = Model::identity(chart, sweeper);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState symbolic_initial(initial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        // Produce an ordinary public symbolic continuation with a shared
        // generator before entering the inclusion solver.
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction stationary_field(
            EffectiveVectorMultivariateFunction{stationary, stationary});
        TaylorSeriesIntegrator seed_solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        seed_solver.set_remainder_policy(policy);
        NumericalProducerTestAccess::enable(seed_solver, 1u, ParameterPartitionPolicy::STATIC);
        const auto seed = seed_solver.step(ValidatedIntegrationRequest(
            stationary_field, symbolic_initial, h, bound, StepSizeType(0u)));
        ARIADNE_TESTING_REQUIRE(seed.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_REQUIRE(seed.parameter_partition().has_value());

        const ValidatedScalarMultivariateFunctionPatch clock(initial.get(0u) + X(2u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(Model({X(1u, dp) - initial.get(0u)}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
        const auto fixed = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
        const auto frozen = EffectiveScalarMultivariateFunction::constant(5u, Real(0));
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction{time + fixed + input, frozen},
            states, IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}}, inputs);
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        TaylorMultifunctionIntegrator solver;
        solver.set_function_factory(factory);
        solver.set_remainder_policy(policy);
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
        const auto first = solver.step(ValidatedIntegrationRequest::with_conditioning(
            field_ref, seed, clock, parameters, h, bound));
        const auto second = solver.step(ValidatedIntegrationRequest::with_conditioning(
            field_ref, first, first.endpoint_clock_map(clock), first.lift_map_to_endpoint_domain(parameters), h, bound));
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const auto leaves = seed.parameter_partition()->subdomains();
        for (const auto* result : {&first, &second}) {
            ARIADNE_TESTING_REQUIRE(result->symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
            ARIADNE_TESTING_PROVE(!result->has_explicit_time());
            ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain().dimension(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result->reach_time_index().value(), chart.dimension());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            const auto continued = result->parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(continued.size() == leaves.size());
            for (SizeType j = 0u; j != leaves.size(); ++j)
                ARIADNE_TESTING_EXPECT_EQUAL(continued[j], leaves[j]);
            const auto& symbolic = *result->symbolic_continuation();
            const auto check_branch = [&](const SymbolicTaylorState& branch, const StepSizeType& time_in_step) {
                ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(branch.remainder_policy().max_generators, policy.max_generators);
                // Boxing the inherited generator alone would give a width
                // of twice radius in either difference direction.
                ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < radius);
                ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(-difference).raw() < radius);
                const X elapsed((result == &second ? h : StepSizeType(0u)) + time_in_step, dp);
                for (const X& x0 : {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                    for (const X& y0 : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                        const Vector<X> sample{x0, y0};
                        const auto value = branch(sample);
                        for (const X& sign : {X(-1, dp), X(1u, dp)}) {
                            for (const X& u : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                const X exact = x0 + sign * X(radius) + (X(3u, dp) + u) * elapsed + sqr(elapsed) / X(2u, dp);
                                ARIADNE_TESTING_PROVE(refines(exact, value[0u]));
                                ARIADNE_TESTING_PROVE(refines(y0 + sign * X(radius), value[1u]));
                            }
                        }
                    }
                }
            };
            check_branch(symbolic.evolve_model(), h);
            const auto sections = symbolic.reach_sections(hlf(h));
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section : sections) check_branch(section, hlf(h));
        }
    }

    //! \brief Selected correlated inclusion retains symbolic history and distinct fresh input suffixes.
    void test_native_correlated_symbolic_selected_inclusion() {
        using namespace IntegrationDetail;
        using X = FloatDPBounds;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const ExactBoxType states{{-4, 4}, {-4, 4}}, inputs{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}, {-2, 2}};
        const StepSizeType h(0.03125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        const auto initial = Model::identity(chart, sweeper);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState symbolic_initial(initial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        // Produce an ordinary public symbolic continuation with a shared
        // generator before entering the inclusion solver.
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction stationary_field(
            EffectiveVectorMultivariateFunction{stationary, stationary});
        TaylorSeriesIntegrator seed_solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        seed_solver.set_remainder_policy(policy);
        NumericalProducerTestAccess::enable(seed_solver, 1u, ParameterPartitionPolicy::STATIC);
        const auto seed = seed_solver.step(ValidatedIntegrationRequest(
            stationary_field, symbolic_initial, h, bound, StepSizeType(0u)));
        ARIADNE_TESTING_REQUIRE(seed.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_REQUIRE(seed.parameter_partition().has_value());

        const ValidatedScalarMultivariateFunctionPatch clock(initial.get(0u) + X(2u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(Model({X(1u, dp) - initial.get(0u)}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
        const auto fixed = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
        const auto frozen = EffectiveScalarMultivariateFunction::constant(5u, Real(0));
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction{time + fixed + input, frozen},
            states, IntervalDomainType(1, 4), BoxDomainType{{0.5_x, 1.5_x}}, inputs);
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        for (const auto& approximation : {InputApproximation(ZeroApproximation()),
                                          InputApproximation(ConstantApproximation()),
                                          InputApproximation(AffineApproximation())}) {
            SelectedParametricMultifunctionIntegrator solver(seed_solver,
                InputApproximation(ZeroApproximation()), approximation);
            solver.set_function_factory(factory);
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const SizeType fresh = approximation.handles(ZeroApproximation()) ? 0u
                : (approximation.handles(ConstantApproximation()) ? 1u : 2u);
            const auto first = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field_ref, seed, clock, parameters, h, bound));
            const auto second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field_ref, first, first.endpoint_clock_map(clock), first.lift_map_to_endpoint_domain(parameters), h, bound));
            const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
            for (const auto* result : {&first, &second}) {
                const auto& prior = result == &first ? seed : first;
                const auto carried = prior.evolve_model().domain();
                const SizeType m = carried.dimension();
                ARIADNE_TESTING_REQUIRE(result->symbolic_continuation() != nullptr);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result->reach_time_index().value(), m);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().argument_size(), m + fresh);
                ARIADNE_TESTING_EXPECT_EQUAL(result->reach_added_parameter_domain(0u, carried).dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), result->evolve_model().domain());
                const auto suffix = result->endpoint_added_parameter_domain(carried);
                const auto leaves = prior.parameter_partition()->subdomains();
                const auto continued = result->parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(continued.size() == leaves.size());
                for (SizeType j = 0u; j != leaves.size(); ++j)
                    ARIADNE_TESTING_EXPECT_EQUAL(continued[j], product(leaves[j], suffix));
                const auto& symbolic = *result->symbolic_continuation();
                const auto check_branch = [&](const SymbolicTaylorState& branch, const StepSizeType& time_in_step, bool endpoint) {
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), endpoint ? result->evolve_model().domain() : carried);
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.remainder_policy().max_generators, policy.max_generators);
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < radius);
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(-difference).raw() < radius);
                    const X before(result == &second ? h : StepSizeType(0u), dp);
                    const X elapsed(time_in_step, dp);
                    for (const X& x0 : {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                        for (const X& y0 : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                            for (const X& u : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                                // Different constant inputs on successive steps;
                                // Affine's slope coordinate remains zero.
                                Vector<X> sample(branch.argument_size(), X(0u, dp));
                                sample[0u] = x0; sample[1u] = y0;
                                if (result == &second && fresh != 0u) sample[2u] = u;
                                if (endpoint && fresh != 0u) sample[m] = -u;
                                const auto value = branch(sample);
                                for (const X& sign : {X(-1, dp), X(1u, dp)}) {
                                    const X exact = x0 + sign * X(radius) +
                                        (X(3u, dp) + u) * before + sqr(before) / X(2u, dp) +
                                        (X(3u, dp) + before - u) * elapsed + sqr(elapsed) / X(2u, dp);
                                    ARIADNE_TESTING_PROVE(refines(exact, value[0u]));
                                    ARIADNE_TESTING_PROVE(refines(y0 + sign * X(radius), value[1u]));
                                }
                            }
                        }
                    }
                };
                check_branch(symbolic.evolve_model(), h, true);
                const auto sections = symbolic.reach_sections(hlf(h));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections) check_branch(section, hlf(h), false);
            }
        }
    }

    Void test_native_first_order_inclusion() {
        using namespace Ariadne::IntegrationDetail;
        using X = FloatDPBounds;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = Model::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(Model({(p - sqr(p)) * (p + p - X(1u, dp))}));
        const UpperBoxType initial_range(mapping.range());
        const StepSizeType h(0.125_x);
        // Synthetic prior endpoint, retaining a nonlinear carried chart.
        const ValidatedIntegrationStep previous(h, initial_range, initial_range, {}, {}, mapping);
        const BoxDomainType domain{{-1.0_x, 1.0_x}};
        const ThresholdSweeper<FloatDP> interval_sweeper(dp, 1e-10);
        const ValidatedIntervalTaylorBoxMultifunctionDP field(VectorModel({
            Scalar::constant(domain, Ivl(-0.125_x, 0.125_x, dp), interval_sweeper)}));
        const UpperBoxType bound{{-0.25_x, 0.25_x}};
        const ValidatedIntegrationRequest request(field, previous, h, bound);
        TaylorMultifunctionIntegrator solver;
        auto producer = NumericalProducerTestAccess::producer(solver);
        ARIADNE_TESTING_REQUIRE(producer != nullptr);
        ARIADNE_TESTING_PROVE(!producer->maximum_error().has_value());
        const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto halves = chart.split(0u);
        ARIADNE_TESTING_PROVE(!producer->certify(*candidate, chart).has_value());
        ARIADNE_TESTING_REQUIRE(producer->certify(*candidate, halves.first).has_value());
        ARIADNE_TESTING_REQUIRE(producer->certify(*candidate, halves.second).has_value());
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(request));
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto step = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), previous.final_time());
        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), 2u);
        for (const X& sample : {X(0u, dp), X(0.125_x, dp), X(0.5_x, dp), X(0.875_x, dp), X(1u, dp)}) {
            const X initial = sample * (X(1u, dp) - sample) * (sample + sample - X(1u, dp));
            for (const X& velocity : {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(initial + X(h, dp) * velocity,
                    step.evolve_model()(Vector<X>{sample, velocity})[0u]));
                ARIADNE_TESTING_PROVE(refines(initial + X(0.0625_x, dp) * velocity,
                    step.reach_models()[0u](Vector<X>{sample, X(0.0625_x, dp), velocity})[0u]));
            }
        }
        // A genuinely insufficient bound cannot be repaired by splitting.
        const UpperBoxType insufficient{{-0.0078125_x, 0.0078125_x}};
        const ExactBoxType zero{{0.0_x, 0.0_x}};
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            solver.step(ValidatedIntegrationRequest(field, zero, h, insufficient)));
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

    //! \brief Valid box evaluation and remaining adapter/preconditioner rejections.
    Void test_adapter_and_preconditioner_contracts() {
        BoxDomainType domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        Scalar uncertain = Scalar::constant(domain, Ivl(-1, 1, dp), sweeper);
        VectorModel model({uncertain});
        ValidatedIntervalTaylorBoxMultifunctionDP mfield(model);
        // A valid in-domain box evaluation.
        const auto out = mfield.evaluate(UpperBoxType{
            {-0.5_x, 0.5_x}
        });
        ARIADNE_TESTING_PROVE(out.dimension() == 1u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, mfield.evaluate(UpperBoxType(0u)));
        // A timed adapter with mismatched field arity is rejected.
        const auto q = EffectiveScalarMultivariateFunction::coordinates(4u);
        const EffectiveVectorMultivariateFunction short_timed({q[0u] + q[2u], q[1u]});
        const BoxDomainType physical{
            {-10, 10},
            {-10, 10}
        };
        const IntervalDomainType times(0, 4);
        const BoxDomainType parameters{
            {0, 2}
        };
        const BoxDomainType inputs{
            {-1, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedTimedInputFieldBoxAdapterDP(short_timed, physical, times, parameters, inputs));
        // A timed adapter evaluation outside its domain is rejected.
        const auto p = EffectiveScalarMultivariateFunction::coordinates(5u);
        const EffectiveVectorMultivariateFunction timed_f({p[0u] + p[2u] + p[3u] + p[4u], p[1u] - p[4u]});
        const EffectiveVectorMultivariateFunction scalar_timed({p[0u]});
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedTimedInputFieldBoxAdapterDP(scalar_timed, physical, times, parameters, inputs));
        const ValidatedTimedInputFieldBoxAdapterDP timed(timed_f, physical, times, parameters, inputs);
        const UpperBoxType point{
            {1, 1},
            {1, 1}
        };
        const UpperBoxType params{
            {1, 1}
        };
        const UpperBoxType outside_states{
            {11, 11},
            { 1,  1}
        };
        const UpperBoxType outside_parameters{
            {3, 3}
        };
        const UpperIntervalType instant(1, 1);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      timed.evaluate(point, UpperIntervalType(5, 5), params));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed.evaluate(UpperBoxType(0u), instant, params));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed.evaluate(point, instant, UpperBoxType(0u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed.evaluate(outside_states, instant, params));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed.evaluate(point, instant, outside_parameters));
        const Vector<FloatDP> centre({FloatDP(1u, dp), FloatDP(2u, dp)});
        const Matrix<FloatDP> map({
            {FloatDP(2u, dp), FloatDP(1u, dp)},
            {FloatDP(1u, dp), FloatDP(2u, dp)}
        });
        const BoxDomainType local{
            {-1, 1},
            {-1, 1}
        };
        const PreconditionedTimedBoxMultifunction timed_local(timed, centre, map, local);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      timed_local.evaluate(point, UpperIntervalType(5, 5), params));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed_local.evaluate(UpperBoxType(0u), instant, params));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed_local.evaluate(point, instant, UpperBoxType(0u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed_local.evaluate(outside_states, instant, params));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed_local.evaluate(point, instant, outside_parameters));
    }

    Void test_incompatible_affine_geometry() {
        class SizedMultifunction final : public ValidatedBoxMultifunctionInterface {
          public:
            SizedMultifunction(SizeType arguments, SizeType results, const BoxDomainType& domain)
                : _arguments(arguments), _results(results), _domain(domain) {}
            SizeType argument_size() const override { return _arguments; }
            SizeType result_size() const override { return _results; }
            BoxDomainType domain() const override { return _domain; }
            UpperBoxType evaluate(const UpperBoxType&) const override { return UpperBoxType(_results); }

          private:
            SizeType _arguments, _results;
            BoxDomainType _domain;
        };
        const BoxDomainType physical{
            {-2, 2}
        };
        const BoxDomainType local{
            {-1, 1}
        };
        const FloatDP zero(0u, dp), one(1u, dp);
        const Vector<FloatDP> centre({zero});
        const Matrix<FloatDP> identity({{one}});
        const SizedMultifunction field(1u, 1u, physical);
        const SizedMultifunction wrong_arguments(2u, 1u, physical);
        const SizedMultifunction wrong_results(1u, 2u, physical);
        const SizedMultifunction wrong_domain(1u, 1u, BoxDomainType(0u));
        const Matrix<FloatDP> wrong_rows(2u, 1u, one);
        const Matrix<FloatDP> wrong_columns(1u, 2u, one);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, Vector<FloatDP>(0u, dp), identity, local));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(wrong_arguments, centre, identity, local));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(wrong_results, centre, identity, local));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(wrong_domain, centre, identity, local));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, centre, wrong_rows, local));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      PreconditionedBoxMultifunction(field, centre, wrong_columns, local));
    }

    Void test_stationary_singleton_velocity() {
        const BoxDomainType domain{
            {-1, 1}
        };
        const ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        const Scalar stationary = Scalar::zero(domain, sweeper);
        const ValidatedIntervalTaylorBoxMultifunctionDP field(VectorModel({stationary}));
        const auto data = field.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(data.inputs, BoxDomainType({
                                                      {0, 0}
        }));
        using X = FloatDPBounds;
        const auto values = data.field(Vector<X>({X(0.5_x, dp), X(0u, dp)}));
        ARIADNE_TESTING_PROVE(refines(values[0u], X(0u, dp)));

        const ExactBoxType initial{
            {0.25_x, 0.5_x}
        };
        const auto step = TaylorMultifunctionIntegrator().step(
            ValidatedIntegrationRequest(field, initial, StepSizeType(0.25_x), UpperBoxType(domain)));
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(cast_exact_box(step.evolve()), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(cast_exact_box(step.reach()), initial);
    }

    Void test_zero_result_field_data() {
        const BoxDomainType domain{
            {-1, 1}
        };
        const ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        const ValidatedIntervalTaylorBoxMultifunctionDP field(VectorModel(0u, domain, sweeper));
        const auto data = field.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(data.inputs, BoxDomainType({
                                                      {0, 0}
        }));
        ARIADNE_TESTING_EXPECT_EQUAL(data.field.argument_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(data.field.result_size(), 0u);
    }

    Void test_invalid_multifunction_provider_data() {
        class InvalidProvider final : public ValidatedBoxMultifunctionInterface,
                                      public InclusionIntegratorFieldProvider {
          public:
            explicit InvalidProvider(const InclusionIntegratorFieldData& data) : _data(data) {}
            SizeType argument_size() const override { return 1u; }
            SizeType result_size() const override { return 1u; }
            BoxDomainType domain() const override { return BoxDomainType({
                {-1, 1}
 }); }
            UpperBoxType evaluate(const UpperBoxType&) const override { return UpperBoxType({
                {0, 0}
 }); }
            InclusionIntegratorFieldData inclusion_integrator_field() const override { return _data; }

          private:
            InclusionIntegratorFieldData _data;
        };
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const BoxDomainType local{
            {-1, 1}
        };
        const Vector<FloatDP> centre({FloatDP(0u, dp)});
        const Matrix<FloatDP> identity({{FloatDP(1u, dp)}});
        const InvalidProvider wrong_results({EffectiveVectorMultivariateFunction({x, x}), BoxDomainType(0u)});
        const InvalidProvider missing_input({
            EffectiveVectorMultivariateFunction({      x}
            ), BoxDomainType({{-1, 1}}
            )
        });
        const PreconditionedBoxMultifunction first(wrong_results, centre, identity, local);
        const PreconditionedBoxMultifunction second(missing_input, centre, identity, local);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument, first.inclusion_integrator_field(),
                                              "Incompatible structured inclusion field data");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument, second.inclusion_integrator_field(),
                                              "Incompatible structured inclusion field data");
    }

    Void test_first_order_multifunction_step_contracts() {
        class WrongVelocityDimension final : public ValidatedBoxMultifunctionInterface {
          public:
            SizeType argument_size() const override { return 1u; }
            SizeType result_size() const override { return 1u; }
            BoxDomainType domain() const override { return BoxDomainType({
                {-1, 1}
 }); }
            UpperBoxType evaluate(const UpperBoxType&) const override { return UpperBoxType(0u); }
        };
        class WrongTimedResultDimension final : public ValidatedTimedBoxMultifunctionInterface {
          public:
            SizeType argument_size() const override { return 1u; }
            SizeType result_size() const override { return 2u; }
            BoxDomainType domain() const override { return BoxDomainType({
                {-1, 1}
 }); }
            IntervalDomainType time_domain() const override { return IntervalDomainType(0, 1); }
            BoxDomainType parameter_domain() const override { return BoxDomainType(0u); }
            UpperBoxType evaluate(const UpperBoxType&, const UpperIntervalType&, const UpperBoxType&) const override {
                return UpperBoxType({
                    {0, 0},
                    {0, 0}
                });
            }
        };
        const ExactBoxType initial{
            {0, 0}
        };
        const BoxDomainType domain{
            {-1, 1}
        };
        const UpperBoxType bound(domain);
        const UpperBoxType outside_bound{
            {-2, 2}
        };
        const BoxDomainType no_parameters(0u);
        const BoxDomainType parameter_domain{
            {0, 1}
        };
        const IntervalDomainType time_domain(0, 1);
        const StepSizeType start(0u), duration(0.25_x);
        const TaylorMultifunctionIntegrator integrator;
        const WrongVelocityDimension wrong_velocity;
        const WrongTimedResultDimension wrong_timed_results;
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(wrong_velocity, initial, duration, bound)),
                                              "Invalid first-order inclusion velocity enclosure");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(wrong_timed_results, initial, start, duration, no_parameters, bound)),
                                              "Invalid timed first-order inclusion dimensions or duration");

        const EffectiveVectorMultivariateFunction timed_zero({EffectiveScalarMultivariateFunction::constant(2u, 0u)});
        const EffectiveVectorMultivariateFunction parameterized_zero({EffectiveScalarMultivariateFunction::constant(3u, 0u)});
        const ValidatedTimedInputFieldBoxAdapterDP timed(timed_zero, domain, time_domain, no_parameters, no_parameters);
        const ValidatedTimedInputFieldBoxAdapterDP parameterized(parameterized_zero, domain, time_domain, parameter_domain, no_parameters);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(timed, initial, start, duration, no_parameters, outside_bound)),
                                              "Timed multifunction step is outside its numerical field domain");

        const ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        const ValidatedIntervalTaylorBoxMultifunctionDP autonomous(VectorModel({Scalar::zero(domain, sweeper)}));
        const ExactBoxType wide_initial{
            {0, 0},
            {0, 0}
        };
        const UpperBoxType wide_bound{
            {-1, 1},
            {-1, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(autonomous, wide_initial, duration, wide_bound)),
                                              "Invalid first-order inclusion dimensions or duration");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(timed, wide_initial, start, duration, no_parameters, wide_bound)),
                                              "Invalid timed first-order inclusion dimensions or duration");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(parameterized, initial, start, duration, no_parameters, bound)),
                                              "Invalid timed first-order inclusion dimensions or duration");
        const auto timed_step = integrator.step(ValidatedIntegrationRequest(timed, initial, start, duration, no_parameters, bound));
        const auto parameterized_step = integrator.step(ValidatedIntegrationRequest(parameterized, initial, start, duration, parameter_domain, bound));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(autonomous, timed_step, duration, bound)),
                                              "Autonomous inclusion cannot consume timed conditioning");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                                              integrator.step(ValidatedIntegrationRequest(autonomous, parameterized_step, duration, bound)),
                                              "Autonomous inclusion cannot consume timed conditioning");
    }

    //! \brief Non-provider multifunctions cannot supply structured inclusion data.
    Void test_non_provider_multifunctions() {
        class PlainBoxMultifunction final : public ValidatedBoxMultifunctionInterface {
          public:
            explicit PlainBoxMultifunction(const BoxDomainType& domain) : _domain(domain) {}
            SizeType argument_size() const override { return _domain.dimension(); }
            SizeType result_size() const override { return _domain.dimension(); }
            BoxDomainType domain() const override { return _domain; }
            UpperBoxType evaluate(const UpperBoxType&) const override { return UpperBoxType(_domain.dimension()); }

          private:
            BoxDomainType _domain;
        };
        class PlainTimedMultifunction final : public ValidatedTimedBoxMultifunctionInterface {
          public:
            explicit PlainTimedMultifunction(const BoxDomainType& domain) : _domain(domain) {}
            SizeType argument_size() const override { return _domain.dimension(); }
            SizeType result_size() const override { return _domain.dimension(); }
            BoxDomainType domain() const override { return _domain; }
            IntervalDomainType time_domain() const override { return IntervalDomainType(0, 1); }
            BoxDomainType parameter_domain() const override { return BoxDomainType(0u); }
            UpperBoxType evaluate(const UpperBoxType&, const UpperIntervalType&,
                                  const UpperBoxType&) const override { return UpperBoxType(_domain.dimension()); }

          private:
            BoxDomainType _domain;
        };
        const BoxDomainType local{
            {-1, 1},
            {-1, 1}
        };
        const BoxDomainType physical{
            {-10, 10},
            {-10, 10}
        };
        const PlainBoxMultifunction plain(physical);
        const Vector<FloatDP> centre({FloatDP(1u, dp), FloatDP(2u, dp)});
        Matrix<FloatDP> map({
            {FloatDP(2u, dp), FloatDP(1u, dp)},
            {FloatDP(1u, dp), FloatDP(2u, dp)}
        });
        const PreconditionedBoxMultifunction outer(plain, centre, map, local);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, outer.inclusion_integrator_field());
        const PlainTimedMultifunction plain_timed(physical);
        const PreconditionedTimedBoxMultifunction timed_outer(plain_timed, centre, map, local);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, timed_outer.timed_inclusion_integrator_field());
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_multifunction_integrator");
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_preconditioned_multifunction_fields);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_constant_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_first_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_correlated_first_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_rotated_first_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_rotated_high_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_high_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_high_order_input_evidence_transaction);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_timed_high_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_correlated_high_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_inclusion_reconditioning);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_coordinated_inclusion_representation_equivalence);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_time_varying_selection);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_native_first_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_native_correlated_interval_inclusions);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_native_correlated_symbolic_first_order_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_native_correlated_symbolic_selected_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_reject_uncertified_bound);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_reject_dimension_mismatch);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_adapter_and_preconditioner_contracts);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_incompatible_affine_geometry);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_stationary_singleton_velocity);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_zero_result_field_data);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_invalid_multifunction_provider_data);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_first_order_multifunction_step_contracts);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_non_provider_multifunctions);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_interior_valid_step);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_boundary_domain_check);
    ARIADNE_TESTING_ADD_TEST(TestMultifunctionIntegrator, test_boundary_box_evaluation);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
