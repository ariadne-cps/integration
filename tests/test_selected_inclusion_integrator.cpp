/***************************************************************************
 *            test_selected_inclusion_integrator.cpp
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

/** @file tests/test_selected_inclusion_integrator.cpp
 *  @brief Verify fixed and independent reach/evolve input approximations.
 */

#include <stdexcept>

#include "function/formula.tpl.hpp"
#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "integration/validated_integration_request.hpp"
#include "../src/numerical_producer.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

class TestSelectedInclusionIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    EffectiveVectorMultivariateFunction field() {
        auto x = EffectiveFormula::coordinate(0u);
        auto u = EffectiveFormula::coordinate(1u);
        return EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{x + u});
    }

    BoxDomainType inputs() { return BoxDomainType({
        {-0.125_x, 0.125_x}
 }); }

    //! \brief An initial mapping whose image exceeds the certified state bound is rejected.
    Void test_initial_mapping_bound_rejection() {
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        InclusionIntegratorFactory factory(base);
        const auto f = field();
        const auto U = inputs();
        SelectedInclusionIntegrator selected(factory, f, U,
                                             InputApproximation(ZeroApproximation()),
                                             InputApproximation(ZeroApproximation()));
        const BoxDomainType state_domain({
            {-1, 1}
        });
        const auto mapping = ValidatedVectorMultivariateFunctionPatch(
            P::identity(state_domain, TrivialSweeper<FloatDP>(dp)));
        const UpperBoxType tight{
            {-0.5_x, 0.5_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      selected.step(state_domain, mapping, tight, StepSizeType(0u), StepSizeType(0.125_x)));
    }

    Void test_valid_and_invalid_strategy_pairs() {
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        InclusionIntegratorFactory factory(base);
        auto f = field();
        auto U = inputs();
        for (const auto& reach: {InputApproximation(ZeroApproximation()),
                                 InputApproximation(ConstantApproximation())}) {
            for (const auto& evolve: {InputApproximation(ZeroApproximation()),
                                      InputApproximation(ConstantApproximation()),
                                      InputApproximation(AffineApproximation()),
                                      InputApproximation(SinusoidalApproximation())}) {
                SelectedInclusionIntegrator selected(factory, f, U, reach, evolve);
                ARIADNE_TESTING_EXPECT_EQUAL(selected.reach_index(), reach.reference().index());
                ARIADNE_TESTING_EXPECT_EQUAL(selected.evolve_index(), evolve.reference().index());
            }
        }
        for (const auto& invalid_reach: {InputApproximation(AffineApproximation()),
                                         InputApproximation(SinusoidalApproximation())}) {
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          SelectedInclusionIntegrator(factory, f, U, invalid_reach, InputApproximation(ZeroApproximation())));
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      SelectedInclusionIntegrator(factory, f, BoxDomainType(0u),
                                                                  InputApproximation(ZeroApproximation()),
                                                                  InputApproximation(ZeroApproximation())));
    }

    Void test_distinct_approximations_and_endpoint() {
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        SelectedInclusionIntegrator integrator(factory, field(), inputs(),
                                               InputApproximation(ZeroApproximation()),
                                               InputApproximation(AffineApproximation()));
        BoxDomainType domain({
            {0.0_x, 0.125_x}
        });
        UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        auto initial = base.function_factory().create_identity(domain);
        StepSizeType h(0.03125_x);
        auto step = integrator.step(domain, initial, bound, TimeStepType(0u), h);

        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models[0u].result_size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models[0u].argument_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model.result_size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model.argument_size(), 3u);
        auto expected = FloatDPBounds(0.0625_x, dp) * exp(FloatDPBounds(h, dp));
        UpperIntervalType expected_interval(expected.lower(), expected.upper());
        ARIADNE_TESTING_PROVE(refines(expected_interval, step.evolve_model.range()[0u]));
        const auto boxes = step.bounding_step();
        ARIADNE_TESTING_EXPECT_EQUAL(boxes.time_step, h);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(boxes.reach)));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(boxes.evolve)));
        // A structured step without reach models cannot produce interval bounds.
        const SelectedInclusionStep no_reach{h, {}, step.evolve_model};
        ARIADNE_TESTING_EXPECT_THROWS(FlowBoundsException, no_reach.bounding_step());
        // Multiple reach patches are hulled together.
        const SelectedInclusionStep multi{
            h, {step.reach_models[0u], step.reach_models[0u]},
             step.evolve_model
        };
        ARIADNE_TESTING_PROVE(definitely(is_bounded(multi.bounding_step().reach)));
    }

    Void test_same_method_and_nonrigorous_endpoint_strategy() {
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        BoxDomainType domain({
            {0.0_x, 0.125_x}
        });
        UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        auto initial = base.function_factory().create_identity(domain);
        StepSizeType h(0.03125_x);
        for (const auto& approximation: {InputApproximation(ZeroApproximation()),
                                         InputApproximation(ConstantApproximation())}) {
            SelectedInclusionIntegrator selected(factory, field(), inputs(), approximation, approximation);
            auto step = selected.step(domain, initial, bound, TimeStepType(0u), h);
            ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models.size(), 1u);
            ARIADNE_TESTING_PROVE(definitely(is_bounded(step.bounding_step().reach)));
            ARIADNE_TESTING_PROVE(definitely(is_bounded(step.bounding_step().evolve)));
        }
        for (const auto& approximation: {InputApproximation(SinusoidalApproximation())}) {
            SelectedInclusionIntegrator selected(factory, field(), inputs(),
                                                 InputApproximation(ZeroApproximation()), approximation);
            auto step = selected.step(domain, initial, bound, TimeStepType(0u), h);
            ARIADNE_TESTING_PROVE(not approximation.is_reach_rigorous());
            ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models.size(), 1u);
            ARIADNE_TESTING_PROVE(definitely(is_bounded(step.evolve_model.range())));
        }
    }

    Void test_every_endpoint_strategy_encloses_full_input_range() {
        // x' = u(t), u(t) in [-1,1], x(0) in [-1/8,1/8].
        // For any measurable input, the entire endpoint set at h=1/32 is
        // [-5/32,5/32]. No evolve strategy may freeze or discard inputs.
        auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        const BoxDomainType U({
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType initial_domain({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        const ExactBoxType analytical_endpoint({
            {-0.15625_x, 0.15625_x}
        });

        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        const auto initial = base.function_factory().create_identity(initial_domain);
        const InputApproximation rigorous_reach{ZeroApproximation()};
        for (const auto& endpoint: {InputApproximation(ZeroApproximation()),
                                    InputApproximation(ConstantApproximation()),
                                    InputApproximation(AffineApproximation()),
                                    InputApproximation(SinusoidalApproximation())}) {
            SelectedInclusionIntegrator selected(
                factory, f, U, rigorous_reach, endpoint);
            ARIADNE_TESTING_EXPECT_EQUAL(selected.reach_index(), rigorous_reach.reference().index());
            ARIADNE_TESTING_EXPECT_EQUAL(selected.evolve_index(), endpoint.reference().index());
            const auto step = selected.step(
                initial_domain, initial, bound, TimeStepType(0u), h);
            const auto boxes = step.bounding_step();
            ARIADNE_TESTING_PROVE(definitely(subset(
                analytical_endpoint, cast_exact_box(boxes.evolve))));
            ARIADNE_TESTING_PROVE(definitely(subset(
                analytical_endpoint, cast_exact_box(boxes.reach))));
        }
    }

    Void test_two_steps_preserve_independent_input_choices() {
        // Each step admits an independently chosen measurable input:
        // x' = u(t), |u(t)| <= 1, X0 = [-1/8,1/8].
        // At 2h (h=1/32) the exact reachable interval is [-3/16,3/16].
        // Passing the first endpoint patch to the second step must not
        // inadvertently freeze its input coefficients or reuse new ones.
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        const BoxDomainType U({
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType initial_domain({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        const ExactBoxType one_step({
            {-0.15625_x, 0.15625_x}
        });
        const ExactBoxType two_steps({
            {-0.1875_x, 0.1875_x}
        });

        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        const auto identity = base.function_factory().create_identity(initial_domain);
        const InputApproximation reach{ZeroApproximation()};

        for (const auto& evolve: {InputApproximation(ZeroApproximation()),
                                  InputApproximation(ConstantApproximation()),
                                  InputApproximation(AffineApproximation()),
                                  InputApproximation(SinusoidalApproximation())}) {
            SelectedInclusionIntegrator selected(factory, f, U, reach, evolve);
            const auto first = selected.step(
                initial_domain, identity, bound, TimeStepType(0u), h);
            const auto first_boxes = first.bounding_step();
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step, h);
            ARIADNE_TESTING_EXPECT_EQUAL(first_boxes.time_step, h);
            ARIADNE_TESTING_PROVE(definitely(subset(
                one_step, cast_exact_box(first_boxes.evolve))));

            // The second step begins at the previous absolute endpoint
            // and uses the validated endpoint mapping as its initial map.
            const auto second = selected.step(
                initial_domain, first.evolve_model, bound,
                TimeStepType(0.03125_x), h);
            const auto second_boxes = second.bounding_step();
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step, h);
            ARIADNE_TESTING_EXPECT_EQUAL(second_boxes.time_step, h);
            // A second step appends its input parameters; it cannot replace
            // the initial-state coordinates or the first step's parameters.
            ARIADNE_TESTING_EXPECT_EQUAL(
                first.evolve_model.domain()[range(0u, initial_domain.dimension())],
                initial_domain);
            ARIADNE_TESTING_PROVE(
                second.evolve_model.argument_size() >= first.evolve_model.argument_size());
            ARIADNE_TESTING_EXPECT_EQUAL(
                second.evolve_model.domain()[range(0u, first.evolve_model.argument_size())],
                first.evolve_model.domain());
            if (evolve.reference().index() != ZeroApproximation().index()) {
                ARIADNE_TESTING_PROVE(
                    second.evolve_model.argument_size() > first.evolve_model.argument_size());
            }
            for (const auto& reach_patch: second.reach_models) {
                ARIADNE_TESTING_EXPECT_EQUAL(
                    reach_patch.domain()[range(0u, initial_domain.dimension())],
                    initial_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(
                    reach_patch.domain()[initial_domain.dimension()],
                    IntervalDomainType(0.03125_x, 0.0625_x));
            }
            ARIADNE_TESTING_PROVE(definitely(subset(
                two_steps, cast_exact_box(second_boxes.evolve))));
            ARIADNE_TESTING_PROVE(definitely(subset(
                one_step, cast_exact_box(second_boxes.reach))));
            ARIADNE_TESTING_PROVE(definitely(subset(
                two_steps, cast_exact_box(second_boxes.reach))));
        }
    }

    Void test_unequal_step_durations_remain_bound_to_results() {
        // Two consecutive steps have different lengths. The endpoint map
        // retains the first-step inputs, and the box result keeps its own
        // validated duration rather than accepting a caller-supplied label.
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{u});
        const BoxDomainType U({
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType X({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType B({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        SelectedInclusionIntegrator selected(
            factory, f, U, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const auto identity = base.function_factory().create_identity(X);
        const auto first = selected.step(X, identity, B, TimeStepType(0u), h1);
        const auto second = selected.step(X, first.evolve_model, B,
                                          TimeStepType(0.03125_x), h2);
        const auto first_box = first.bounding_step();
        const auto second_box = second.bounding_step();
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step, h1);
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step, h2);
        ARIADNE_TESTING_EXPECT_EQUAL(first_box.time_step, h1);
        ARIADNE_TESTING_EXPECT_EQUAL(second_box.time_step, h2);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.15625_x, 0.15625_x}
        }),
            cast_exact_box(first_box.evolve))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.171875_x, 0.171875_x}
        }),
            cast_exact_box(second_box.evolve))));
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model.domain()[range(0u, first.evolve_model.argument_size())],
            first.evolve_model.domain());
        for (const auto& reach_patch: second.reach_models) {
            ARIADNE_TESTING_EXPECT_EQUAL(
                reach_patch.domain()[X.dimension()],
                IntervalDomainType(0.03125_x, 0.046875_x));
        }
    }

    Void test_reject_incompatible_step_mapping_domains() {
        // An earlier endpoint patch is a mapping of the ORIGINAL initial
        // state coordinates and accumulated parameters, not of an arbitrary
        // current-state box. Reject mismatched coordinate domains early.
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        const BoxDomainType U({
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType initial_domain({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        SelectedInclusionIntegrator selected(
            factory, f, U, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));

        const auto incompatible_domain = base.function_factory().create_identity(
            BoxDomainType({
                {-0.25_x, 0.25_x}
        }));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      selected.step(initial_domain, incompatible_domain, bound,
                                                    TimeStepType(0u), h));

        const auto incompatible_dimension = base.function_factory().create_identity(
            BoxDomainType({
                {-0.125_x, 0.125_x},
                {-0.125_x, 0.125_x}
        }));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      selected.step(initial_domain, incompatible_dimension, bound,
                                                    TimeStepType(0u), h));

        const auto identity = base.function_factory().create_identity(initial_domain);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      selected.step(initial_domain, identity,
                                                    UpperBoxType({
                                                        {-1.0_x, 1.0_x},
                                                        {-1.0_x, 1.0_x}
        }),
                                                    TimeStepType(0u), h));
        const auto valid = selected.step(
            initial_domain, identity, bound, TimeStepType(0u), h);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(valid.bounding_step().evolve)));
    }

    Void test_parametric_box_extension_and_low_order_bridge() {
        BoxDomainType state_domain({
            {-1.0_x, 1.0_x}
        });
        // The owned structural representation outlives these temporaries.
        ValidatedInputFieldBoxAdapterDP field_view(field(), inputs(), state_domain);
        UpperBoxType evaluation_box({
            {0.0_x, 0.125_x}
        });
        auto range = field_view.evaluate(evaluation_box);
        ARIADNE_TESTING_EXPECT_EQUAL(range.dimension(), 1u);
        ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                    {-0.125_x, 0.25_x}
        }),
                                                cast_exact_box(range))));

        TaylorMultifunctionIntegrator low_order;
        const IntegratorInterface& common = low_order;
        auto box_step = common.step(ValidatedIntegrationRequest(field_view, ExactBoxType({
                                                                                {0.0_x, 0.125_x}
        }),
                                                                StepSizeType(0.03125_x), UpperBoxType({{-1.0_x, 1.0_x}})));
        ARIADNE_TESTING_EXPECT_EQUAL(box_step.time_step(), StepSizeType(0.03125_x));
        ARIADNE_TESTING_PROVE(definitely(inside(box_step.reach(), ExactBoxType({
                                                                      {-1.0_x, 1.0_x}
        }))));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(box_step.evolve())));

        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      field_view.evaluate(UpperBoxType({
                                          {-2.0_x, 2.0_x}
        })));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedInputFieldBoxAdapterDP(field(), BoxDomainType(0u), state_domain));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedInputFieldBoxAdapterDP(field(), inputs(), BoxDomainType({
                                                                                             {-1.0_x, 1.0_x},
                                                                                             {-1.0_x, 1.0_x}
        })));
    }


    //! \brief Both selected sources use native leaf certificates, not legacy local solves.
    Void test_native_selected_single_stage_producer() {
        using namespace Ariadne::IntegrationDetail;
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{u});
        const ExactBoxType domain{{-1, 1}}, initial{{-0.125_x, 0.125_x}}, inputs_box{{-1, 1}};
        const UpperBoxType bound{{-1, 1}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const ValidatedInputFieldBoxAdapterDP structural(f, inputs_box, domain);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(4u), MinimumTemporalOrder(6u), MaximumSpacialOrder(4u), MaximumTemporalOrder(6u));
        const ValidatedIntegrationRequest request(structural, initial, h, bound, start);
        const ExactBoxType one_step{{-0.15625_x, 0.15625_x}}, two_steps{{-0.1875_x, 0.1875_x}};
        for (const SingleFlowIntegratorBase* backend : {static_cast<const SingleFlowIntegratorBase*>(&classical),
                                                       static_cast<const SingleFlowIntegratorBase*>(&graded)}) {
            SelectedParametricMultifunctionIntegrator selected(*backend,
                InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
            NumericalProducerTestAccess::enable(selected, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto producer = NumericalProducerTestAccess::producer(selected);
            const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(candidate->splitting_map().domain(), initial);
            const auto halves = initial.split(0u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            ARIADNE_TESTING_REQUIRE(left->carried_errors.has_value());
            ARIADNE_TESTING_PROVE(left->carried_errors->reach[0u][0u] >= FloatDP(h, dp));
            ARIADNE_TESTING_PROVE(left->errors.reach[0u][0u] < FloatDP(h, dp));
            const auto assembled = producer->assemble(*candidate, NumericalCovering{{halves.first, *left}, {halves.second, *right}});
            ARIADNE_TESTING_REQUIRE(assembled.reaches.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(assembled.reaches[0u].argument_size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(assembled.endpoint.domain(), product(initial, inputs_box));
            ARIADNE_TESTING_PROVE(definitely(subset(one_step, cast_exact_box(UpperBoxType(assembled.endpoint.range())))));

            const auto first = selected.step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
            ARIADNE_TESTING_PROVE(!first.has_explicit_time());
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_offset(), StepSizeType(0u));
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_parameter_domain(0u), initial);
            ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), product(initial, inputs_box));
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_PROVE(definitely(subset(one_step, cast_exact_box(first.reach()))));
            ARIADNE_TESTING_PROVE(definitely(subset(one_step, cast_exact_box(first.evolve()))));
            const auto second = selected.step(ValidatedIntegrationRequest(structural, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), product(initial, inputs_box, inputs_box));
            ARIADNE_TESTING_PROVE(definitely(subset(two_steps, cast_exact_box(second.evolve()))));
            // The input tube proof is required even if a surrogate polynomial
            // could be generated on an insufficient supplied tube.
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                selected.step(ValidatedIntegrationRequest(structural, initial, h, UpperBoxType(initial), start)));
        }

        // A non-tube-rigorous affine approximation is valid for an independent
        // endpoint, but its surrogate reach must not replace the rigorous reach.
        SelectedParametricMultifunctionIntegrator affine_endpoint(classical,
            InputApproximation(ZeroApproximation()), InputApproximation(AffineApproximation()));
        NumericalProducerTestAccess::enable(affine_endpoint, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto affine_producer = NumericalProducerTestAccess::producer(affine_endpoint);
        const auto affine_candidate = affine_producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(affine_candidate != nullptr);
        const auto affine_certificate = affine_producer->certify(*affine_candidate, initial);
        ARIADNE_TESTING_REQUIRE(affine_certificate.has_value());
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(affine_certificate->errors, affine_producer->maximum_error()));
        const auto affine = affine_endpoint.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(affine.reach_parameter_domain(0u), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(affine.evolve_model().domain(), product(initial, inputs_box, inputs_box));
        ARIADNE_TESTING_PROVE(definitely(subset(one_step, cast_exact_box(affine.evolve()))));

        SelectedParametricMultifunctionIntegrator same(classical,
            InputApproximation(ConstantApproximation()), InputApproximation(ConstantApproximation()));
        NumericalProducerTestAccess::enable(same, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto shared = same.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(shared.reach_parameter_domain(0u), shared.evolve_model().domain());
        ARIADNE_TESTING_PROVE(definitely(subset(one_step, cast_exact_box(shared.evolve()))));
    }

    //! \brief A finite native surrogate error above its cap is not inconclusiveness.
    Void test_native_selected_above_tolerance() {
        using namespace Ariadne::IntegrationDetail;
        TaylorSeriesIntegrator backend(step_maximum_error = 1e-12, order = 1u);
        SelectedParametricMultifunctionIntegrator selected(backend,
            InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        NumericalProducerTestAccess::enable(selected, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const ExactBoxType domain{{-2, 2}}, initial{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}};
        const ValidatedInputFieldBoxAdapterDP structural(field(), inputs(), domain);
        const ValidatedIntegrationRequest request(structural, initial, StepSizeType(0.125_x), bound);
        const auto producer = NumericalProducerTestAccess::producer(selected);
        const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto proof = producer->certify(*candidate, initial);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        ARIADNE_TESTING_PROVE(!native_parameter_errors_fit(proof->errors, producer->maximum_error()));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, selected.step(request));
    }

    //! \brief Real native finite error drives splitting, then fresh proof permits recombination.
    Void test_native_selected_partition() {
        using namespace Ariadne::IntegrationDetail;
        using X = FloatDPBounds;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType chart{{0, 1}}, domain{{-2, 2}};
        const ExactBoxType input_domain{{-0.0009765625_x, 0.0009765625_x}};
        const UpperBoxType bound{{-2, 2}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = Model::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(Model({(p - sqr(p)) * (p + p - X(1u, dp))}));
        // An independently constructed incoming endpoint fixture supplies
        // a nonlinear carried map. Every numerical proof of the next
        // inclusion comes from the actual configured native producers.
        const UpperBoxType image(mapping.range());
        const ValidatedIntegrationStep previous(StepSizeType(0.5_x), image, image, {}, {}, mapping);
        const ValidatedInputFieldBoxAdapterDP structural(field(), input_domain, domain);
        const StepSizeType h(0.125_x), shorter(0.0009765625_x);
        const ValidatedIntegrationRequest request(structural, previous, h, bound);
        const auto make_backend = [&](double tolerance) {
            return TaylorSeriesIntegrator(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(1u));
        };
        const auto reach = InputApproximation(ZeroApproximation());
        const auto endpoint = InputApproximation(ConstantApproximation());
        auto probe_backend = make_backend(1.0);
        SelectedParametricMultifunctionIntegrator probe(probe_backend, reach, endpoint);
        const auto producer = NumericalProducerTestAccess::producer(probe);
        const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(candidate->splitting_map().domain(), chart);
        const auto halves = chart.split(0u);
        const auto root = producer->certify(*candidate, chart);
        const auto left = producer->certify(*candidate, halves.first);
        const auto right = producer->certify(*candidate, halves.second);
        ARIADNE_TESTING_REQUIRE(root.has_value() && left.has_value() && right.has_value());
        const auto maximum = [](const NumericalCertificate& certificate) {
            return max(certificate.errors.reach[0u][0u], certificate.errors.endpoint[0u]);
        };
        const FloatDP root_error = maximum(*root);
        const FloatDP leaf_error = max(maximum(*left), maximum(*right));
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);
        auto backend = make_backend(tolerance);
        SelectedParametricMultifunctionIntegrator selected(backend, reach, endpoint);
        NumericalProducerTestAccess::enable(selected, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, selected.step(request));

        NumericalProducerTestAccess::enable(selected, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto first = selected.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
        ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->domain(), product(chart, input_domain));
        ARIADNE_TESTING_EXPECT_EQUAL(first.reach_parameter_domain(0u), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), product(chart, input_domain));
        const auto leaves = first.parameter_partition()->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], product(halves.first, input_domain));
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], product(halves.second, input_domain));

        const ValidatedIntegrationRequest next(structural, first, shorter, bound);
        ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.inherited_parameter_partition()->maximum_depth(), 1u);
        const auto second = selected.step(next);
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), shorter);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        ARIADNE_TESTING_REQUIRE(second.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->domain(), product(chart, input_domain, input_domain));
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
        NumericalProducerTestAccess::enable(selected, 1u, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        const auto retained = selected.step(next);
        ARIADNE_TESTING_REQUIRE(retained.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(retained.parameter_partition()->maximum_depth(), 1u);

        // Independent constant input trajectories belong to the inclusion.
        // Check the original chart fibres and two independently chosen
        // inputs, not merely the hull of the assembled global patches.
        const auto exact = [](const X& x0, const X& u, const X& elapsed) {
            return (x0 + u) * exp(elapsed) - u;
        };
        for (const X& sample : {X(0u, dp), X(0.25_x, dp), X(0.5_x, dp), X(0.75_x, dp), X(1u, dp)}) {
            const X x0 = sample * (X(1u, dp) - sample) * (sample + sample - X(1u, dp));
            for (const X& u : {X(-0.0009765625_x, dp), X(0.0009765625_x, dp)}) {
                for (const X& elapsed : {X(0u, dp), X(0.0625_x, dp), X(h, dp)}) {
                    const auto value = first.reach_models()[0u](Vector<X>{sample, X(first.initial_time(), dp) + elapsed});
                    ARIADNE_TESTING_PROVE(refines(exact(x0, u, elapsed), value[0u]));
                }
                const X x1 = exact(x0, u, X(h, dp));
                ARIADNE_TESTING_PROVE(refines(x1, first.evolve_model()(Vector<X>{sample, u})[0u]));
                for (const X& v : {X(-0.0009765625_x, dp), X(0.0009765625_x, dp)}) {
                    const X x2 = exact(x1, v, X(shorter, dp));
                    ARIADNE_TESTING_PROVE(refines(x2, second.evolve_model()(Vector<X>{sample, u, v})[0u]));
                    ARIADNE_TESTING_PROVE(refines(x2, retained.evolve_model()(Vector<X>{sample, u, v})[0u]));
                }
            }
        }
    }

    //! \brief Coincident selected methods preserve the native adaptive order sequence.
    Void test_native_selected_shared_alternatives() {
        using namespace Ariadne::IntegrationDetail;
        using X = FloatDPBounds;
        const ExactBoxType domain{{-2, 2}}, initial{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator backend(step_maximum_error = 1e-6, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(1u), MaximumSpacialOrder(2u), MaximumTemporalOrder(6u));
        const InputApproximation constant(ConstantApproximation{});
        const ValidatedInputFieldBoxAdapterDP structural(field(), inputs(), domain);
        const ValidatedIntegrationRequest request(structural, initial, h, bound, start);
        SelectedParametricMultifunctionIntegrator selected(backend, constant, constant);
        NumericalProducerTestAccess::enable(selected, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto producer = NumericalProducerTestAccess::producer(selected);
        ARIADNE_TESTING_EXPECT_EQUAL(producer->candidate_count(), 6u);
        const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto proof = producer->certify(*candidate, initial);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        ARIADNE_TESTING_PROVE(!native_parameter_errors_fit(proof->errors, producer->maximum_error()));

        const NativeProposalFeedback feedback{true, NativeParameterProofStatus::AboveTolerance, proof->errors};
        const auto alternative = producer->generate(FixedNumericalRequest(request), 1u, feedback);
        ARIADNE_TESTING_REQUIRE(alternative != nullptr);
        const auto alternative_proof = producer->certify(*alternative, initial);
        ARIADNE_TESTING_REQUIRE(alternative_proof.has_value());
        ARIADNE_TESTING_PROVE(alternative_proof->errors.endpoint[0u] < proof->errors.endpoint[0u]);

        // Public acceptance must exhaust neither duration nor partition
        // budget prematurely; another native order suffices at the same h.
        const auto step = selected.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), product(initial, inputs()));
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_parameter_domain(0u), step.evolve_model().domain());
        for (const X& x0 : {X(-0.125_x, dp), X(0.125_x, dp)}) {
            for (const X& u : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                for (const X& elapsed : {X(0u, dp), X(0.0625_x, dp), X(h, dp)}) {
                    const X exact = (x0 + u) * exp(elapsed) - u;
                    const auto value = step.reach_models()[0u](Vector<X>{x0, X(start, dp) + elapsed, u});
                    ARIADNE_TESTING_PROVE(refines(exact, value[0u]));
                }
                const X exact = (x0 + u) * exp(X(h, dp)) - u;
                ARIADNE_TESTING_PROVE(refines(exact, step.evolve_model()(Vector<X>{x0, u})[0u]));
            }
        }

    }

    //! \brief Distinct selected sources keep independent native proposal cursors.
    Void test_native_selected_distinct_alternatives() {
        using namespace Ariadne::IntegrationDetail;
        using X = FloatDPBounds;
        const ExactBoxType domain{{-2, 2}}, initial{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator backend(step_maximum_error = 1e-6, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(1u), MaximumSpacialOrder(2u), MaximumTemporalOrder(6u));
        const ValidatedInputFieldBoxAdapterDP structural(field(), inputs(), domain);
        const ValidatedIntegrationRequest request(structural, initial, h, bound, start);
        SelectedParametricMultifunctionIntegrator distinct(backend,
            InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        NumericalProducerTestAccess::enable(distinct, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto producer = NumericalProducerTestAccess::producer(distinct);
        ARIADNE_TESTING_EXPECT_EQUAL(producer->candidate_count(), 36u);
        std::optional<NativeProposalFeedback> feedback;
        std::optional<NativeParameterErrorEnvelope> first_errors;
        // The first row holds the reach proposal fixed while independently
        // advancing the endpoint; row two restarts the endpoint sequence.
        for (SizeType slot = 0u; slot != 7u; ++slot) {
            const auto candidate = producer->generate(FixedNumericalRequest(request), slot, feedback);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto proof = producer->certify(*candidate, initial);
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            if (slot == 0u) {
                first_errors = proof->errors;
                ARIADNE_TESTING_PROVE(!native_parameter_errors_fit(proof->errors, producer->maximum_error()));
            } else if (slot < 6u) {
                ARIADNE_TESTING_PROVE(proof->errors.reach[0u][0u] == first_errors->reach[0u][0u]);
                if (slot == 1u)
                    ARIADNE_TESTING_PROVE(proof->errors.endpoint[0u] < first_errors->endpoint[0u]);
            } else {
                ARIADNE_TESTING_PROVE(proof->errors.reach[0u][0u] < first_errors->reach[0u][0u]);
                ARIADNE_TESTING_PROVE(proof->errors.endpoint[0u] == first_errors->endpoint[0u]);
            }
            // The common transaction rejected this pair. Only actual native
            // branch feedback may steer the respective next proposal.
            feedback = NativeProposalFeedback{true,
                native_parameter_proof_status(proof, producer->maximum_error()), proof->errors};
        }
        const auto step = distinct.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_parameter_domain(0u), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), product(initial, inputs()));
        for (const X& x0 : {X(-0.125_x, dp), X(0.125_x, dp)}) {
            for (const X& u : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                for (const X& elapsed : {X(0u, dp), X(0.0625_x, dp), X(h, dp)}) {
                    const X exact = (x0 + u) * exp(elapsed) - u;
                    const auto value = step.reach_models()[0u](Vector<X>{x0, X(start, dp) + elapsed});
                    ARIADNE_TESTING_PROVE(refines(exact, value[0u]));
                }
                const X exact = (x0 + u) * exp(X(h, dp)) - u;
                ARIADNE_TESTING_PROVE(refines(exact, step.evolve_model()(Vector<X>{x0, u})[0u]));
            }
        }
    }

    //! \brief Timed selected sources retain persistent and independent axes on one chart.
    Void test_native_selected_timed_producer() {
        using namespace Ariadne::IntegrationDetail;
        using X = FloatDPBounds;
        const ExactBoxType initial{{-0.125_x, 0.125_x}}, parameters{{0.875_x, 1.125_x}};
        const ExactBoxType domain{{-4, 4}}, input_domain{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-2, 2}};
        const StepSizeType start(2u), h(0.03125_x);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction{clock + parameter + input},
            domain, IntervalDomainType(1, 4), parameters, input_domain);
        const auto field_ref = std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(field));
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        const auto chart = product(initial, parameters);
        const ValidatedIntegrationRequest request(field_ref, initial, start, h, parameters, bound);
        for (const auto& endpoint : {InputApproximation(ConstantApproximation()), InputApproximation(AffineApproximation())}) {
            SelectedParametricMultifunctionIntegrator selected(base, InputApproximation(ZeroApproximation()), endpoint);
            NumericalProducerTestAccess::enable(selected, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto producer = NumericalProducerTestAccess::producer(selected);
            const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(candidate->splitting_map().domain(), chart);
            const auto halves = chart.split(1u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            const auto maps = producer->assemble(*candidate, NumericalCovering{{halves.first, *left}, {halves.second, *right}});
            const auto suffix = endpoint.handles(ConstantApproximation()) ? input_domain : product(input_domain, input_domain);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), product(chart, suffix));
            ARIADNE_TESTING_EXPECT_EQUAL(maps.constant_parameters, parameters);
            const auto first = selected.step(request);
            const auto second = selected.step(ValidatedIntegrationRequest(field_ref, first, h, bound));
            ARIADNE_TESTING_PROVE(first.has_explicit_time() && second.has_explicit_time());
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_index().value(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u + suffix.dimension());
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), product(chart, suffix));
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), product(chart, suffix, suffix));
            ARIADNE_TESTING_REQUIRE(second.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->domain(), second.evolve_model().domain());
            for (const X& x0 : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                for (const X& fixed : {X(0.875_x, dp), X(1.125_x, dp)}) {
                    for (const X& u : {X(-0.125_x, dp), X(0.125_x, dp)}) {
                        const X elapsed(hlf(h), dp);
                        const X middle = x0 + (X(start, dp) + fixed + u) * elapsed + sqr(elapsed) / X(2u, dp);
                        const auto value = first.reach_models()[0u](Vector<X>{x0, fixed, X(start, dp) + elapsed});
                        ARIADNE_TESTING_PROVE(refines(middle, value[0u]));
                        const X x1 = x0 + (X(start, dp) + fixed + u) * X(h, dp) + sqr(X(h, dp)) / X(2u, dp);
                        Vector<X> args(2u + suffix.dimension(), X(0u, dp));
                        args[0u] = x0; args[1u] = fixed; args[2u] = u;
                        ARIADNE_TESTING_PROVE(refines(x1, first.evolve_model()(args)[0u]));
                        const X v = -u;
                        const X x2 = x1 + (X(start + h, dp) + fixed + v) * X(h, dp) + sqr(X(h, dp)) / X(2u, dp);
                        Vector<X> continued(2u + 2u * suffix.dimension(), X(0u, dp));
                        for (SizeType j = 0u; j != args.size(); ++j) continued[j] = args[j];
                        continued[args.size()] = v;
                        ARIADNE_TESTING_PROVE(refines(x2, second.evolve_model()(continued)[0u]));
                    }
                }
            }
        }
    }

    Void test_high_order_common_integrator_bridge() {
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(base,
                                                             InputApproximation(ZeroApproximation()),
                                                             InputApproximation(AffineApproximation()));
        ARIADNE_TESTING_EXPECT_EQUAL(high_order.reach_index(), ZeroApproximation().index());
        ARIADNE_TESTING_EXPECT_EQUAL(high_order.evolve_index(), AffineApproximation().index());

        // A component-list function has a generic vector wrapper. The
        // backend must materialise formulas without burdening its callers.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction generic = {x + u};
        ValidatedInputFieldBoxAdapterDP structural(generic, inputs(), BoxDomainType({
                                                                          {-1.0_x, 1.0_x}
        }));
        ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        StepSizeType h(0.03125_x);
        const IntegratorInterface& common = high_order;
        const auto box_step = common.step(ValidatedIntegrationRequest(structural, initial, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(box_step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(box_step.reach())));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(box_step.evolve())));
        const auto patch_step = high_order.structured_step(structural, initial, h, bound);
        ARIADNE_TESTING_EXPECT_EQUAL(patch_step.reach_models.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(patch_step.evolve_model.argument_size(), 3u);
        ARIADNE_TESTING_PROVE(same(cast_exact_box(patch_step.bounding_step().reach),
                                   cast_exact_box(box_step.reach())));

        const auto expected = FloatDPBounds(0.0625_x, dp) * exp(FloatDPBounds(h, dp));
        UpperIntervalType nominal(expected.lower(), expected.upper());
        ARIADNE_TESTING_PROVE(refines(nominal, box_step.evolve()[0u]));

        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      high_order.structured_step(structural, initial, h, UpperBoxType({
                                                                                             {-2.0_x, 2.0_x}
        })));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      SelectedParametricMultifunctionIntegrator(base,
                                                                                InputApproximation(AffineApproximation()),
                                                                                InputApproximation(ConstantApproximation())));
    }

    Void test_high_order_interval_taylor_via_parametric_conversion() {
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(base,
                                                             InputApproximation(ConstantApproximation()), InputApproximation(ConstantApproximation()));
        BoxDomainType domain({
            {-1.0_x, 1.0_x}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using Model = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        Scalar uncertain = Scalar::constant(domain, Interval<FloatDPUpperBound>(-1, 1, dp), sweeper);
        ValidatedIntervalTaylorBoxMultifunctionDP unstructured(Model({uncertain}));
        const IntegratorInterface& common = high_order;
        const auto representation = unstructured.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(representation.field.result_size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(representation.field.argument_size(),
                                     1u + representation.inputs.dimension());
        ARIADNE_TESTING_PROVE(representation.inputs.dimension() > 0u);

        // The same high-order integrator now accepts the interval Taylor
        // model through the capability interface rather than concrete RTTI.
        auto step = common.step(ValidatedIntegrationRequest(unstructured, ExactBoxType({
                                                                              {0.0_x, 0.125_x}
        }),
                                                            StepSizeType(0.03125_x), UpperBoxType({{-1.0_x, 1.0_x}})));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.reach())));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.evolve())));
    }

    Void test_interval_taylor_conversion_of_state_dependent_input() {
        // x' = x*u(t), u(t) in [-1,1] as an interval-coefficient Taylor model.
        BoxDomainType domain({
            {0.5_x, 1.5_x}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using Model = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        Scalar x = Scalar::coordinate(domain, 0u, sweeper);
        Scalar field = Interval<FloatDPUpperBound>(-1, 1, dp) * x;
        ValidatedIntervalTaylorBoxMultifunctionDP vector_field(Model({field}));

        // Check model evaluation before any conversion is requested.
        Vector<FloatDPBounds> scalar_argument({FloatDPBounds(1.0_x, dp)});
        const auto scalar_image = field(scalar_argument);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(scalar_image)));
        const UpperBoxType early_states({
            {0.875_x, 1.125_x}
        });
        const auto early_image = vector_field.evaluate(early_states);
        ARIADNE_TESTING_EXPECT_EQUAL(early_image.dimension(), 1u);

        const auto form = vector_field.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(form.field.result_size(), 1u);
        ARIADNE_TESTING_PROVE(form.inputs.dimension() > 0u);

        // For all x and all uncertain coefficients, the converted field
        // must contain the original interval Taylor field value.
        const UpperBoxType states({
            {0.875_x, 1.125_x}
        });
        const auto interval_image = vector_field.evaluate(states);
        ARIADNE_TESTING_EXPECT_EQUAL(interval_image.dimension(), 1u);
        const Vector<FloatDPBounds> arguments(
            1u + form.inputs.dimension(), [&](SizeType j) {
                if (j == 0u) {
                    return FloatDPBounds(states[0u].lower_bound(), states[0u].upper_bound());
                }
                const auto& input = form.inputs[j - 1u];
                return FloatDPBounds(input.lower_bound(), input.upper_bound());
            });
        const Vector<FloatDPBounds> expanded_image = form.field(arguments);
        ARIADNE_TESTING_EXPECT_EQUAL(expanded_image.size(), 1u);
        const UpperBoxType expanded(
            expanded_image.size(), [&](SizeType j) {
                return UpperIntervalType(expanded_image[j].lower(), expanded_image[j].upper());
            });
        ARIADNE_TESTING_PROVE(definitely(subset(interval_image, cast_exact_box(expanded))));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(expanded)));

        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator integrator(base,
                                                             InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.reach_index(), ZeroApproximation().index());
        const auto step = integrator.step(ValidatedIntegrationRequest(vector_field, ExactBoxType({
                                                                                        {1.0_x, 1.0_x}
        }),
                                                                      StepSizeType(0.03125_x), UpperBoxType({{0.5_x, 1.5_x}})));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.reach())));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.evolve())));
        ARIADNE_TESTING_PROVE(definitely(subset(ExactBoxType({
                                                    {1.0_x, 1.0_x}
        }),
                                                cast_exact_box(step.reach()))));
        // x(t) = exp(integral_0^t u(s) ds), |u(s)| <= 1:
        // all endpoints in [exp(-h), exp(h)] must be enclosed, not just x(0).
        const FloatDPBounds h_bounds(StepSizeType(0.03125_x), dp);
        const FloatDPBounds minimum = exp(-h_bounds);
        const FloatDPBounds maximum = exp(h_bounds);
        const UpperIntervalType exact_endpoint_hull(minimum.lower(), maximum.upper());
        ARIADNE_TESTING_PROVE(refines(exact_endpoint_hull, step.evolve()[0u]));
        ARIADNE_TESTING_PROVE(refines(exact_endpoint_hull, step.reach()[0u]));
    }

    Void test_interval_taylor_conversion_preserves_switching_endpoints() {
        // x' = u(t), y' = x with u(t) in [-1,1].
        // Switching u=+1 on [0,h/2] and u=-1 on [h/2,h]
        // reaches x(h)=0, y(h)=h*h/4. A frozen coefficient cannot do this.
        BoxDomainType domain({
            {-1.0_x, 1.0_x},
            {-1.0_x, 1.0_x}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using Model = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        Scalar uncertain = Scalar::constant(domain, Interval<FloatDPUpperBound>(-1, 1, dp), sweeper);
        Scalar x = Scalar::coordinate(domain, 0u, sweeper);
        ValidatedIntervalTaylorBoxMultifunctionDP field(Model({uncertain, x}));

        const auto form = field.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(form.field.result_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(form.field.argument_size(), 2u + form.inputs.dimension());

        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator integrator(base,
                                                             InputApproximation(ZeroApproximation()), InputApproximation(AffineApproximation()));
        const StepSizeType h(0.03125_x);
        const auto step = integrator.step(ValidatedIntegrationRequest(field,
                                                                      ExactBoxType({
                                                                          {0.0_x, 0.0_x},
                                                                          {0.0_x, 0.0_x}
        }),
                                                                      h,
                                                                      UpperBoxType({{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}})));

        const ExactBoxType positive_constant_input({
            {      0.03125_x,       0.03125_x},
            {0.00048828125_x, 0.00048828125_x}
        });
        const ExactBoxType negative_constant_input({
            {      -0.03125_x,       -0.03125_x},
            {-0.00048828125_x, -0.00048828125_x}
        });
        const ExactBoxType switching_input({
            {           0.0_x,            0.0_x},
            {0.000244140625_x, 0.000244140625_x}
        });

        ARIADNE_TESTING_PROVE(definitely(subset(positive_constant_input, cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(subset(negative_constant_input, cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(subset(switching_input, cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(subset(switching_input, cast_exact_box(step.reach()))));
    }

    Void test_multidimensional_interval_taylor_conversion() {
        // The converted parametric field must enclose the interval Taylor
        // model on boxes with both signs and mixed state dependencies.
        BoxDomainType domain({
            {-1.0_x, 1.0_x},
            {-1.0_x, 1.0_x}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using Model = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        Scalar x = Scalar::coordinate(domain, 0u, sweeper);
        Scalar y = Scalar::coordinate(domain, 1u, sweeper);
        Scalar first = Interval<FloatDPUpperBound>(-1, 1, dp) * x +
                       Interval<FloatDPUpperBound>(0, 2, dp) * y;
        Scalar second = Interval<FloatDPUpperBound>(-1, 1, dp) * y - x;
        ValidatedIntervalTaylorBoxMultifunctionDP field(Model({first, second}));
        const auto form = field.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(form.field.result_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(form.field.argument_size(),
                                     2u + form.inputs.dimension());

        for (const auto& states: {
                 UpperBoxType({  {0.5_x, 0.75_x},   {0.25_x, 0.5_x}}
                 ),
                 UpperBoxType({{-0.75_x, -0.5_x}, {-0.5_x, -0.25_x}}
                 ),
                 UpperBoxType({  {-0.5_x, 0.5_x},   {-0.5_x, 0.5_x}}
                 ),
                 UpperBoxType({   {0.0_x, 0.0_x},    {0.0_x, 0.0_x}}
                 )
        }) {
            const auto original = field.evaluate(states);
            const Vector<FloatDPBounds> arguments(
                2u + form.inputs.dimension(), [&](SizeType j) {
                    if (j < 2u) {
                        return FloatDPBounds(states[j].lower_bound(), states[j].upper_bound());
                    }
                    const auto& input = form.inputs[j - 2u];
                    return FloatDPBounds(input.lower_bound(), input.upper_bound());
                });
            const Vector<FloatDPBounds> expanded_values = form.field(arguments);
            const UpperBoxType expanded(expanded_values.size(), [&](SizeType j) {
                return UpperIntervalType(expanded_values[j].lower(), expanded_values[j].upper());
            });
            ARIADNE_TESTING_EXPECT_EQUAL(original.dimension(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(expanded.dimension(), 2u);
            ARIADNE_TESTING_PROVE(definitely(subset(original, cast_exact_box(expanded))));
        }
    }

    Void test_shared_input_correlation_is_explicit() {
        // The structured field (u,-u) has ONE shared time-varying input.
        // A pair of interval Taylor coefficient ranges alone cannot encode
        // this anticorrelation; conversion must conservatively keep the
        // component coefficients independent instead of inventing a link.
        const BoxDomainType domain({
            {-1.0_x, 1.0_x},
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType input_domain({
            {-1.0_x, 1.0_x}
        });
        const auto u = EffectiveFormula::coordinate(2u);
        const EffectiveVectorMultivariateFunction correlated =
            EffectiveVectorMultivariateFormulaFunction(
                3u, Vector<EffectiveFormula>{u, -u});
        ValidatedInputFieldBoxAdapterDP structured(correlated, input_domain, domain);
        const auto shared = structured.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(shared.inputs.dimension(), 1u);
        const Vector<FloatDPBounds> same_input({FloatDPBounds(0.0_x, dp),
                                                FloatDPBounds(0.0_x, dp),
                                                FloatDPBounds(1.0_x, dp)});
        const Vector<FloatDPBounds> correlated_values = shared.field(same_input);
        const UpperBoxType correlated_image(correlated_values.size(), [&](SizeType j) {
            return UpperIntervalType(correlated_values[j].lower(), correlated_values[j].upper());
        });
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                { 1.0_x,  1.0_x},
                {-1.0_x, -1.0_x}
        }),
            cast_exact_box(correlated_image))));

        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using Model = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        Scalar uncertain = Scalar::constant(
            domain, Interval<FloatDPUpperBound>(-1, 1, dp), sweeper);
        ValidatedIntervalTaylorBoxMultifunctionDP uncorrelated(Model({uncertain, uncertain}));
        const auto independent = uncorrelated.inclusion_integrator_field();
        ARIADNE_TESTING_EXPECT_EQUAL(independent.field.result_size(), 2u);
        ARIADNE_TESTING_PROVE(independent.inputs.dimension() >= 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(independent.field.argument_size(),
                                     2u + independent.inputs.dimension());
        const UpperBoxType state({
            {0.0_x, 0.0_x},
            {0.0_x, 0.0_x}
        });
        const auto original = uncorrelated.evaluate(state);
        const Vector<FloatDPBounds> arguments(
            2u + independent.inputs.dimension(), [&](SizeType j) {
                if (j < 2u) {
                    return FloatDPBounds(0.0_x, dp);
                }
                const auto& input = independent.inputs[j - 2u];
                return FloatDPBounds(input.lower_bound(), input.upper_bound());
            });
        const auto expanded_values = independent.field(arguments);
        const UpperBoxType expanded(expanded_values.size(), [&](SizeType j) {
            return UpperIntervalType(expanded_values[j].lower(), expanded_values[j].upper());
        });
        ARIADNE_TESTING_PROVE(definitely(subset(original, cast_exact_box(expanded))));
        // (1,1) is allowed by the independent interval-coefficient box,
        // whereas the shared-input representation (u,-u) forbids it.
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {1.0_x, 1.0_x},
                {1.0_x, 1.0_x}
        }),
            cast_exact_box(expanded))));
    }

    Void test_box_only_capability_does_not_select_solver() {
        // Both numerical solvers receive exactly the same box field.
        // The high-order solver must reject missing structured data, not
        // guess a model or silently dispatch to a different algorithm.
        class BoxOnlyAdapter : public ValidatedBoxMultifunctionInterface {
            ValidatedInputFieldBoxAdapterDP _wrapped;

          public:
            BoxOnlyAdapter(const EffectiveVectorMultivariateFunction& f,
                           const BoxDomainType& U, const BoxDomainType& domain)
                : _wrapped(f, U, domain) {}
            SizeType argument_size() const override { return _wrapped.argument_size(); }
            SizeType result_size() const override { return _wrapped.result_size(); }
            BoxDomainType domain() const override { return _wrapped.domain(); }
            UpperBoxType evaluate(const UpperBoxType& box) const override {
                return _wrapped.evaluate(box);
            }
        };

        BoxOnlyAdapter field_view(field(), inputs(), BoxDomainType({
                                                         {-1.0_x, 1.0_x}
        }));
        ARIADNE_TESTING_PROVE(
            dynamic_cast<const InclusionIntegratorFieldProvider*>(&field_view) == nullptr);
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorMultifunctionIntegrator first_order;
        const IntegratorInterface& low = first_order;
        const auto boxes = low.step(ValidatedIntegrationRequest(field_view, initial, h, bound));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(boxes.reach())));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(boxes.evolve())));

        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(
            base, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& high = high_order;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      high.step(ValidatedIntegrationRequest(field_view, initial, h, bound)));
    }

    Void test_invalid_time_step() {
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        InclusionIntegratorFactory factory(base);
        SelectedInclusionIntegrator selected(factory, field(), inputs(),
                                             InputApproximation(ZeroApproximation()),
                                             InputApproximation(ConstantApproximation()));
        BoxDomainType domain({
            {0.0_x, 0.125_x}
        });
        auto initial = base.function_factory().create_identity(domain);
        UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      selected.step(domain, initial, bound, TimeStepType(0u), StepSizeType(0u)));
    }

    //! \brief Adapter accessors are exposed and non-provider fields are rejected by high-order inclusion.
    Void test_adapter_accessors_and_nonprovider_rejection() {
        class PlainBox final : public ValidatedBoxMultifunctionInterface {
          public:
            explicit PlainBox(const BoxDomainType& domain) : _domain(domain) {}
            SizeType argument_size() const override { return _domain.dimension(); }
            SizeType result_size() const override { return _domain.dimension(); }
            BoxDomainType domain() const override { return _domain; }
            UpperBoxType evaluate(const UpperBoxType&) const override { return UpperBoxType(_domain.dimension()); }

          private:
            BoxDomainType _domain;
        };
        BoxDomainType state_domain({
            {-1.0_x, 1.0_x}
        });
        const ValidatedInputFieldBoxAdapterDP adapter(field(), inputs(), state_domain);
        ARIADNE_TESTING_EXPECT_EQUAL(adapter.vector_field().result_size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(adapter.inputs(), inputs());
        ARIADNE_TESTING_EXPECT_EQUAL(adapter.domain(), state_domain);
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        SelectedParametricMultifunctionIntegrator high_order(base,
                                                             InputApproximation(ZeroApproximation()),
                                                             InputApproximation(AffineApproximation()));
        const PlainBox plain(state_domain);
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const IntegratorInterface& common = high_order;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      common.step(ValidatedIntegrationRequest(std::cref(plain), initial,
                                                                              StepSizeType(0.03125_x), bound)));
        // An equation field cannot drive high-order inclusion.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction equation = {x};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      common.step(ValidatedIntegrationRequest(equation, initial,
                                                                              StepSizeType(0.03125_x), bound)));
        // An initial domain outside the supplied bound is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      common.step(ValidatedIntegrationRequest(std::cref(adapter), initial,
                                                                              StepSizeType(0.03125_x),
                                                                              UpperBoxType({
                                                                                  {0.5_x, 1.0_x}
        }))));
        // A state dimension mismatched with the field is rejected.
        const ExactBoxType wide_initial{
            {0.0_x, 0.125_x},
            {0.0_x, 0.125_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      high_order.structured_step(adapter, wide_initial, StepSizeType(0.03125_x), bound));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_selected_inclusion_integrator");
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_valid_and_invalid_strategy_pairs);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_initial_mapping_bound_rejection);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_distinct_approximations_and_endpoint);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_same_method_and_nonrigorous_endpoint_strategy);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_every_endpoint_strategy_encloses_full_input_range);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_two_steps_preserve_independent_input_choices);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_unequal_step_durations_remain_bound_to_results);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_reject_incompatible_step_mapping_domains);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_invalid_time_step);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_adapter_accessors_and_nonprovider_rejection);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_parametric_box_extension_and_low_order_bridge);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_high_order_common_integrator_bridge);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_native_selected_single_stage_producer);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_native_selected_above_tolerance);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_native_selected_partition);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_native_selected_shared_alternatives);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_native_selected_distinct_alternatives);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_native_selected_timed_producer);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_high_order_interval_taylor_via_parametric_conversion);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_interval_taylor_conversion_of_state_dependent_input);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_interval_taylor_conversion_preserves_switching_endpoints);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_multidimensional_interval_taylor_conversion);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_shared_input_correlation_is_explicit);
    ARIADNE_TESTING_ADD_TEST(TestSelectedInclusionIntegrator, test_box_only_capability_does_not_select_solver);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
