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
#include <string_view>

#include "../src/coordinated_accuracy_allocation.hpp"
#include "../src/native_symbolic_flow.hpp"
#include "../src/native_parameter_step.hpp"
#include "../src/coordinated_accuracy_controller.hpp"
#include "../src/coordinated_composition.hpp"
#include "../src/directional_flow.hpp"
#include "../src/flow_argument_coordinates.hpp"
#include "../src/sweeping_step_profile.hpp"
#include "integration/affine_exponential_step.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

//! \brief Check carried correlations, independent endpoint composition and metadata.
class TestSymbolicFlowStep : public Ariadne::Testing::ContextFixture {
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using X = FloatDPBounds;

  public:
    using ContextFixture::ContextFixture;

    //! \brief A shared initial error in both state coordinates.
    static SymbolicTaylorState initial_state() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const P polynomial = P::identity(domain, sweeper);
        const FloatDP zero(0u, dp);
        const FloatDP radius(0.03125_x, dp);
        return SymbolicTaylorState(polynomial,
                                   SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero), Matrix<FloatDP>(2u, 1u, radius),
                                                                  Vector<FloatDP>(2u, zero)),
                                   SymbolicRemainderPolicy(32u));
    }

    //! \brief Appending time preserves the exact stored state enclosure and generator budget.
    void test_structural_argument_padding() {
        const auto initial = initial_state();
        const auto sweeper = initial.properties();
        const FloatDP zero(0u, dp);
        const FloatDP residual_radius(0.0009765625_x, dp);
        const FloatDP generator_radius(0.03125_x, dp);
        const auto polynomial = initial.polynomial_part();
        const SymbolicTaylorState carried(polynomial,
                                          SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                                                                         Matrix<FloatDP>(2u, 1u, generator_radius),
                                                                         Vector<FloatDP>(2u, residual_radius)),
                                          SymbolicRemainderPolicy(1u));
        // The carried remainder needs a polynomial output for each state coordinate.
        const P truncated({polynomial[0u]});
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::runtime_error, IntegrationDetail::pad_symbolic_flow_arguments(truncated, carried), "count >= n");

        const IntervalDomainType time(0u, 0.125_x);
        auto extended = embed(carried.polynomial_part(), time);
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelDP;
        extended = join(extended, Scalar::coordinate(extended.domain(), 2u, sweeper));
        extended.model(2u).set_error(P::ErrorType(residual_radius));
        const auto lifted = IntegrationDetail::pad_symbolic_flow_arguments(extended, carried);
        const auto& remainder = lifted.symbolic_remainder();
        ARIADNE_TESTING_EXPECT_EQUAL(remainder.number_of_generators(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(remainder.error()[2u], residual_radius);
        ARIADNE_TESTING_EXPECT_EQUAL(remainder.generators()[2u][0u], zero);
        ARIADNE_TESTING_EXPECT_EQUAL(lifted.polynomial_part().model(2u).error().raw(), zero);
        const auto original_domain = symbolic_flow_domain(carried);
        const auto lifted_domain = symbolic_flow_domain(lifted);
        for (SizeType i = 0u; i != 2u; ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(remainder.centre()[i], carried.symbolic_remainder().centre()[i]);
            ARIADNE_TESTING_EXPECT_EQUAL(remainder.error()[i], residual_radius);
            ARIADNE_TESTING_EXPECT_EQUAL(remainder.generators()[i][0u], generator_radius);
            ARIADNE_TESTING_PROVE(lifted_domain[i] == original_domain[i]);
        }

        // Compose a local identity flow on the tight certified state domain.
        // Unlike the direct helper exercise, time now has exactly zero error.
        const BoxDomainType local_domain{original_domain[0u], original_domain[1u], time};
        const P coordinates = P::identity(local_domain, sweeper);
        const P patch({coordinates[0u], coordinates[1u]});
        const FlowStepModelType flow{ValidatedVectorMultivariateFunctionPatch(patch)};
        const auto local = validated_integration_step(flow,
                                                      Interval<StepSizeType>(StepSizeType(0u), StepSizeType(0.125_x)), StepSizeType(0u));
        const auto result = compose_symbolic_flow_step(local, carried);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == carried.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_model().argument_size(), 3u);
    }

    //! \brief Coordinated controller step rejects mismatched directions and local bounds.
    void test_coordinated_step_entry_contracts() {
        using namespace IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        const StepSizeType h(0.125_x);
        const CoordinatedAccuracyConfiguration config{};
        CoordinatedAccuracyController controller(config);
        // Explicit directional rows must match the physical state dimension.
        TaylorSeriesIntegrator wrong_direction(step_maximum_error = 1e-6, order = 8);
        wrong_direction.set_directional_directions(Matrix<X>(1u, 2u, X(1u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      controller.step(wrong_direction,
                                                      ValidatedIntegrationRequest(field, initial, suggest(h))));
        // A caller-supplied affine local bound is rejected.
        TaylorSeriesIntegrator plain(step_maximum_error = 1e-6, order = 8);
        auto bounded = ValidatedIntegrationRequest(field, initial, h, bound);
        bounded.set_affine_local_bound(bound);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, controller.step(plain, bounded));
    }

    //! \brief Directional reach-slab integration rejects bad parameters and non-finite derivatives.
    void test_directional_slab_rejection() {
        using IntegrationDetail::integrate_directional_reach_slabs;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const StepSizeType h(0.125_x);
        const BoxDomainType local_domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x},
            IntervalDomainType(0u, 0.125_x)
        };
        const P coordinates = P::identity(local_domain, sweeper);
        const P patch({coordinates[0u], coordinates[1u]});
        const FlowStepModelType flow{ValidatedVectorMultivariateFunctionPatch(patch)};
        const auto step = validated_integration_step(flow, Interval<StepSizeType>(StepSizeType(0u), h));
        const auto unit = [](const UpperBoxType&, const StepSizeType&, const StepSizeType&) -> X {
            return X(1u, dp);
        };
        const auto nonfinite = [](const UpperBoxType&, const StepSizeType&, const StepSizeType&) -> X {
            return X(FloatDP::inf(dp));
        };
        // The ordinary projection succeeds.
        ARIADNE_TESTING_PROVE(integrate_directional_reach_slabs(step, nullptr, unit).has_value());
        // A mismatched common parameter domain is rejected.
        const BoxDomainType wrong_params{
            {-1, 1}
        };
        ARIADNE_TESTING_PROVE(!integrate_directional_reach_slabs(step, &wrong_params, unit).has_value());
        // A non-finite derivative is rejected.
        ARIADNE_TESTING_PROVE(!integrate_directional_reach_slabs(step, nullptr, nonfinite).has_value());
    }

    //! \brief A local step whose fixed parameters the carried state does not carry is rejected.
    void test_symbolic_parameter_mismatch() {
        const auto carried = initial_state();
        const Sweeper<FloatDP> sweeper = carried.properties();
        const StepSizeType h(0.125_x);
        const BoxDomainType state_domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType parameters{
            {0, 1}
        };
        // Local chart: [state, parameter, time].
        const BoxDomainType local_domain{state_domain[0u], state_domain[1u], BoxDomainType(parameters)[0u],
                                         IntervalDomainType(StepSizeType(0u), h)};
        const P coordinates = P::identity(local_domain, sweeper);
        const P patch({coordinates[0u], coordinates[1u]});
        const BoxDomainType endpoint_domain{state_domain[0u], state_domain[1u], BoxDomainType(parameters)[0u]};
        const P endpoint_coordinates = P::projection(endpoint_domain, range(0u, 2u), sweeper);
        const P endpoint_patch({endpoint_coordinates[0u], endpoint_coordinates[1u]});
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        reaches.append(ValidatedVectorMultivariateFunctionPatch(patch));
        const ValidatedIntegrationStep local(h, UpperBoxType(patch.range()), UpperBoxType(endpoint_patch.range()), {},
                                             std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint_patch),
                                             StepSizeType(0u), 3u, false, parameters, StepSizeType(0u));
        // The carried state has no parameter axis.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, compose_symbolic_flow_step(local, carried));
        // A carried state whose parameter axis differs from the local parameters is rejected.
        const BoxDomainType carried_domain{state_domain[0u], state_domain[1u],
                                           IntervalDomainType(2, 3)};
        const P carried_coordinates = P::projection(carried_domain, range(0u, 2u), sweeper);
        const SymbolicTaylorState extended(carried_coordinates, carried.symbolic_remainder(), carried.remainder_policy());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, compose_symbolic_flow_step(local, extended));
    }

    //! \brief Malformed local steps are rejected by symbolic composition.
    void test_continuation_contract_violations() {
        const auto carried = initial_state();
        const Sweeper<FloatDP> sweeper = carried.properties();
        const StepSizeType h(0.125_x);
        const BoxDomainType state_domain{
            {0.0_x, 0.125_x},
            {0.0_x, 0.125_x}
        };
        const BoxDomainType local_domain{state_domain[0u], state_domain[1u], IntervalDomainType(0u, 0.125_x)};
        const P coordinates = P::identity(local_domain, sweeper);
        const P patch({coordinates[0u], coordinates[1u]});
        const FlowStepModelType flow{ValidatedVectorMultivariateFunctionPatch(patch)};
        const auto native = validated_integration_step(flow, Interval<StepSizeType>(StepSizeType(0u), h));
        // A box-only local step cannot be composed symbolically.
        const ValidatedIntegrationStep box_only(h, UpperBoxType(state_domain), UpperBoxType(state_domain));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, compose_symbolic_flow_step(box_only, carried));
        // A time index pointing at a state coordinate is rejected.
        const ValidatedIntegrationStep wrong_time(h, native.reach(), native.evolve(), {}, native.reach_models(),
                                                  native.evolve_model(), StepSizeType(0u), 0u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, compose_symbolic_flow_step(wrong_time, carried));
        // A composition domain mismatch is reported with stage context.
        const BoxDomainType shifted_domain{
            {-0.0625_x, 0.0625_x},
            {-0.0625_x, 0.0625_x},
            IntervalDomainType(0u, 0.125_x)
        };
        const P shifted_coordinates = P::identity(shifted_domain, sweeper);
        const P shifted_patch({shifted_coordinates[0u], shifted_coordinates[1u]});
        const FlowStepModelType shifted_flow{ValidatedVectorMultivariateFunctionPatch(shifted_patch)};
        const auto shifted_local = validated_integration_step(
            shifted_flow, Interval<StepSizeType>(StepSizeType(0u), h));
        ARIADNE_TESTING_EXPECT_THROWS(DomainException, compose_symbolic_flow_step(shifted_local, carried));
        // Affine symbolic composition requires a native symbolic state.
        Matrix<FloatDP> identity(2u, 2u, FloatDP(0u, dp));
        identity[0u][0u] = FloatDP(1u, dp);
        identity[1u][1u] = FloatDP(1u, dp);
        const PreconditionedState plain_frame(Vector<FloatDP>(2u, FloatDP(0u, dp)), identity,
                                              ExactBoxType(state_domain),
                                              ValidatedVectorMultivariateFunctionPatch(patch));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      compose_affine_symbolic_flow_step(native, plain_frame,
                                                                        AffineEndpointEvaluation::NATIVE_ENDPOINT));
        // A conditioning patch with a mismatched parameter domain is rejected.
        const BoxDomainType wide_domain{
            {-2, 2},
            {-2, 2}
        };
        const P wide_patch = P::identity(wide_domain, sweeper);
        const ValidatedVectorMultivariateFunctionPatch conditioning(wide_patch);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      compose_symbolic_flow_step(native, carried, &conditioning));
    }

    //! \brief Exact flow maps retain shared error and original parameters across steps.
    void test_composition() {
        const auto initial = initial_state();
        const Sweeper<FloatDP> sweeper = initial.properties();
        const StepSizeType h(0.125_x);
        const StepSizeType t0(0.5_x);
        const BoxDomainType local_domain{
            {-1,       1},
            {-1,       1},
            { 0, 0.125_x}
        };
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

    //! \brief The budget is scoped, endpoint-only and preserves the reach enclosure.
    void test_coordinated_endpoint_only() {
        check_coordinated_endpoint_only(false);
        check_coordinated_endpoint_only(true);
    }

    void check_coordinated_endpoint_only(bool unified) {
        using namespace IntegrationDetail;
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        const FloatDP threshold(0.0009765625_x, dp);
        if (unified) {
            polynomial.set_properties(GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold));
        } else {
            polynomial.set_properties(GradedThresholdSweeper<FloatDP>(dp, 6u, threshold));
        }
        const SymbolicTaylorState state(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const BoxDomainType local_domain{
            {-1,       1},
            {-1,       1},
            { 0, 0.125_x}
        };
        const P coordinates = P::identity(local_domain, TrivialSweeper<FloatDP>(dp));
        const P patch({coordinates[0u] + coordinates[2u], coordinates[1u] - coordinates[2u]});
        const FlowStepModelType flow{ValidatedVectorMultivariateFunctionPatch(patch)};
        const StepSizeType h(0.125_x), t0(0.5_x);
        const auto local = validated_integration_step(flow, Interval<StepSizeType>(StepSizeType(0u), h), t0);
        const auto ordinary = compose_symbolic_flow_step(local, state);
        CoordinatedAccuracyStepRecord record;
        const auto budgeted = CoordinatedSymbolicComposition::compose(
            local, state, CoordinatedAccuracyTargets{
                              std::nullopt, std::vector<FloatDP>{threshold, threshold}
        },
            record);
        ARIADNE_TESTING_PROVE(record.reaches.empty());
        ARIADNE_TESTING_PROVE(record.endpoint.has_value());
        const auto& endpoint_record = record.endpoint.value();
        const auto& report = endpoint_record.composition;
        ARIADNE_TESTING_PROVE(!report.failed_output.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(report.attempts.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(report.thresholds.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(report.terms.size(), 2u);
        for (std::size_t i = 0u; i != report.attempts.size(); ++i) {
            // The analytic local flow has zero fresh error; the new total
            // allowance is therefore exactly the original Horner allowance.
            ARIADNE_TESTING_PROVE(endpoint_record.allocation.local_errors.at(i) == FloatDP(0u, dp));
            ARIADNE_TESTING_PROVE(endpoint_record.allocation.horner_targets.at(i) == threshold);
            ARIADNE_TESTING_EXPECT_EQUAL(report.attempts.at(i).size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(report.thresholds.at(i).size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(report.terms.at(i).size(), 1u);
            ARIADNE_TESTING_PROVE(!report.suggested_start.at(i));
            ARIADNE_TESTING_PROVE(report.thresholds.at(i).at(0u) == threshold);
            ARIADNE_TESTING_EXPECT_EQUAL(report.terms.at(i).at(0u), budgeted.evolve_model().polynomial_part().model(i).number_of_terms());
        }
        ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(budgeted.reach_model().materialize().range())) ==
                              cast_exact_box(UpperBoxType(ordinary.reach_model().materialize().range())));
        const Vector<X> centre(2u, X(0u, dp));
        const auto endpoint = budgeted.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(endpoint[0u].lower_raw() == FloatDP(0.09375_x, dp));
        ARIADNE_TESTING_PROVE(endpoint[0u].upper_raw() == FloatDP(0.15625_x, dp));
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        ARIADNE_TESTING_PROVE(budgeted.evolve_model().symbolic_remainder().support(difference).raw() == FloatDP(0u, dp));
    }

    //! \brief Allocate native MP budgets without rounding through binary64.
    void test_native_mp_composition_allocation() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision);
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision);
            auto patch = M::identity(chart, TrivialSweeper<FloatMP>(precision));
            patch.model(0u).set_error(M::ErrorType(tiny));
            ARIADNE_TESTING_PROVE(tiny > zero);
            const std::vector<FloatMP> targets{tiny};
            const auto exact = allocate_composition_accuracy(patch, targets);
            ARIADNE_TESTING_EXPECT_EQUAL(exact.local_errors[0u], tiny);
            ARIADNE_TESTING_EXPECT_EQUAL(exact.horner_targets[0u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(exact.horner_targets[0u].precision(), precision);
            const auto unit_budget_allocation = allocate_composition_accuracy(patch, std::vector<FloatMP>{one});
            ARIADNE_TESTING_PROVE(unit_budget_allocation.horner_targets[0u] < one);
            ARIADNE_TESTING_PROVE((B(unit_budget_allocation.horner_targets[0u]) + B(tiny)).upper_raw() <= one);
            const auto local = composition_local_errors(patch, &targets);
            ARIADNE_TESTING_EXPECT_EQUAL(local[0u], add(up, tiny, tiny));
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                allocate_composition_accuracy_from_radii(local, targets));
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const std::vector<FloatMP> mixed{FloatMP(1u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                allocate_composition_accuracy(patch, mixed));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                composition_local_errors(patch, &mixed));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                validate_composition_accuracy_targets(2u, std::vector<FloatMP>{one, mixed[0u]}));
        }
    }

    //! \brief Reserve native physical row allowances before attaching a fibre correction.
    void test_native_mp_affine_composition_allocation() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision);
            auto patch = M::identity(chart, TrivialSweeper<FloatMP>(precision));
            patch.model(0u).set_error(M::ErrorType(tiny));
            Matrix<B> output(2u, 2u, B(zero));
            output[0u][0u] = B(two);
            output[0u][1u] = B(-one);
            output[1u][1u] = B(one);
            const std::vector<FloatMP> correction{tiny, tiny};
            const auto twice = add(up, tiny, tiny);
            const auto three = add(up, twice, tiny);
            const auto five = add(up, three, twice);
            const std::vector<FloatMP> targets{five, twice};
            TypedAffineCompositionAccuracyRecord<FloatMP> record;
            const auto mapped = allocate_affine_composition_accuracy(output, patch, targets, record, &correction);
            ARIADNE_TESTING_REQUIRE(mapped.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(mapped->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(record.native_local_errors[0u], twice);
            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[0u], three);
            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[1u], tiny);
            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_local_errors[0u], five);
            ARIADNE_TESTING_EXPECT_EQUAL(record.native_horner_targets[0u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(record.native_horner_targets[1u], zero);
            ARIADNE_TESTING_PROVE(!record.accepted);

            const auto candidate = [&](const auto& allowances, auto& report) {
                ARIADNE_TESTING_EXPECT_EQUAL(allowances[0u], zero);
                report.physical_local_error = {twice, zero};
                report.physical_mapped_scalar_error = {twice, zero};
                report.physical_total_error = {twice, zero};
                report.physical_certified = true;
                return 7;
            };
            const auto attach = [&](int result, const auto& remainder, const auto& radii) {
                ARIADNE_TESTING_REQUIRE(remainder.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(radii[0u], three);
                ARIADNE_TESTING_EXPECT_EQUAL(radii[0u].precision(), precision);
                return result;
            };
            ARIADNE_TESTING_EXPECT_EQUAL(certify_affine_composition(output, patch, targets, record,
                candidate, &correction, attach), 7);
            ARIADNE_TESTING_PROVE(record.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_total_error[0u], five);
            ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_total_error[1u], tiny);
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                allocate_affine_composition_accuracy(output, patch,
                    std::vector<FloatMP>{twice, twice}, record, &correction));
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const std::vector<FloatMP> wrong{FloatMP(1u, other), FloatMP(1u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                allocate_affine_composition_accuracy(output, patch, wrong, record));
            const Matrix<B> wrong_output(2u, 2u, B(1u, other));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                allocate_affine_composition_accuracy(wrong_output, patch, targets, record));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                allocate_affine_composition_accuracy(output, patch, targets, record, &wrong));
            record.composition.physical_certified = true;
            record.composition.physical_total_error = wrong;
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                check_allocated_affine_certificate(targets, record));
        }
    }

    //! \brief Run actual interval and symbolic Horner composition with native MP certificates.
    void test_native_mp_allocated_composition() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType outer_domain{{-1, 1}, {-1, 1}};
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision);
            const FloatMP radius(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const FloatMP inherited(0.03125_x, precision);
            const FloatMP twice = add(up, radius, radius);
            const FloatMP budget = add(up, twice, twice);
            const Sweeper<FloatMP> graded = GradedPolicySweeper<FloatMP>(
                precision, 2u, GradedSweepMode::Threshold, radius);
            const SymbolicRemainderPolicy policy(32u);
            const auto polynomial = M::identity(chart, graded);
            const S state(polynomial, S::Remainder(Vector<FloatMP>(2u, zero),
                Matrix<FloatMP>(2u, 1u, inherited), Vector<FloatMP>(2u, zero)), policy);
            const auto interval = state.materialize();
            auto point = M::identity(outer_domain, TrivialSweeper<FloatMP>(precision));
            point.model(0u).set_error(M::ErrorType(radius));
            const std::vector<FloatMP> correction{radius, zero};
            const std::vector<FloatMP> budgets{budget, budget};
            const Vector<B> centre(2u, B(zero));
            TypedCompositionAccuracyRecord<FloatMP> ordinary;
            const auto attach_interval = [](M result, const auto& radii) {
                for (SizeType i = 0u; i != result.result_size(); ++i)
                    result.model(i).error() += M::ErrorType(radii[i]);
                return result;
            };
            const auto attach_symbolic = [&](S result, const auto& radii) {
                const S::Remainder extra(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 0u, zero),
                    Vector<FloatMP>(2u, [&](SizeType i) { return radii[i]; }, precision));
                return S(result.polynomial_part(), result.symbolic_remainder().minkowski_sum(extra), policy);
            };
            const auto check_ordinary = [&](const auto& result) {
                const auto certificate = composition_certificate(ordinary);
                ARIADNE_TESTING_PROVE(certificate.complete());
                ARIADNE_TESTING_EXPECT_EQUAL(certificate.native_local_errors[0u], twice);
                ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] >= twice);
                ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= budget);
                ARIADNE_TESTING_EXPECT_EQUAL(result.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result.precision(), precision);
                const auto value = result(centre);
                ARIADNE_TESTING_PROVE(refines(B(-inherited, inherited), value[1u]));
            };
            check_ordinary(compose_with_scoped_accuracy(point, interval, correction, budgets, ordinary, attach_interval));
            check_ordinary(compose_with_scoped_accuracy(point, state, correction, budgets, ordinary, attach_symbolic));
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                compose_with_scoped_accuracy(point, interval, correction,
                    std::vector<FloatMP>{radius, budget}, ordinary, attach_interval));
            ARIADNE_TESTING_PROVE(!ordinary.accepted);
            ARIADNE_TESTING_PROVE(ordinary.composition.attempts.empty());

            // A signed physical map cancels the shared inherited direction
            // in row zero, but retains independent fresh error in that row.
            Matrix<B> output(2u, 2u, B(zero));
            output[0u][0u] = B(one);
            output[0u][1u] = B(-one);
            output[1u][1u] = B(one);
            const Vector<FloatMP> offset(2u, zero);
            TypedAffineCompositionAccuracyRecord<FloatMP> affine;
            const auto boxed = compose_affine_with_scoped_accuracy(
                output, offset, point, interval, correction, budgets, affine);
            ARIADNE_TESTING_PROVE(composition_certificate(affine).complete());
            ARIADNE_TESTING_PROVE(refines(B(-inherited, inherited), boxed(centre)[0u]));
            const auto joint = compose_affine_with_scoped_accuracy(
                output, offset, point, state, policy, correction, budgets, affine);
            const auto certificate = composition_certificate(affine);
            ARIADNE_TESTING_PROVE(certificate.complete());
            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(affine.mapped_scoped_correction[0u], radius);
            ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] >= twice);
            ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= budget);
            ARIADNE_TESTING_EXPECT_EQUAL(joint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(joint.precision(), precision);
            const auto value = joint(centre);
            ARIADNE_TESTING_PROVE(refines(B(-twice, twice), value[0u]));
            ARIADNE_TESTING_PROVE(refines(B(-inherited, inherited), value[1u]));
            const Vector<FloatMP> direction{one, zero};
            ARIADNE_TESTING_PROVE(joint.symbolic_remainder().support(direction).raw() < inherited);
            ARIADNE_TESTING_EXPECT_EQUAL(point.model(0u).error().raw(), radius);
            ARIADNE_TESTING_EXPECT_EQUAL(state.symbolic_remainder().generators()[0u][0u], inherited);
        }
    }

    //! \brief Symbolic segment bounds and reach sections retain native MP data.
    void test_native_mp_symbolic_flow_geometry() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const ExactBoxType reach_chart{{-0.125_x, 0.125_x}, {0, 1}};
        const ExactBoxType early_chart{{-0.125_x, 0.125_x}, {0, 0.5_x}};
        const ExactBoxType late_chart{{-0.125_x, 0.125_x}, {0.5_x, 1}};
        const StepSizeType start(0.5_x), duration(1u), middle(0.5_x);
        const SymbolicRemainderPolicy policy(8u);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto polynomial = M::constant(chart, Vector<B>(1u, B(one)), sweeper);
            // A positive remainder centre requires the whole segment from
            // the polynomial to its perturbed image, not just the image.
            const S shifted(polynomial, S::Remainder(Vector<FloatMP>(1u, delta),
                Matrix<FloatMP>(1u, 0u, zero), Vector<FloatMP>(1u, zero)), policy);
            const auto native = native_symbolic_segment_bounds(shifted);
            ARIADNE_TESTING_EXPECT_EQUAL(native[0u].precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(native[0u].lower_raw(), one);
            ARIADNE_TESTING_EXPECT_EQUAL(native[0u].upper_raw(), add(up, one, delta));
            const auto domain = native_symbolic_flow_domain(shifted);
            ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(domain[0u].lower_bound()), Dyadic(one));
            ARIADNE_TESTING_PROVE(Dyadic(domain[0u].upper_bound()) >= Dyadic(native[0u].upper_raw()));
            ARIADNE_TESTING_PROVE(Dyadic(domain[0u].upper_bound()) > Dyadic(one));

            const auto coordinates = M::identity(reach_chart, sweeper);
            const M reach({coordinates.get(1u), coordinates.get(1u)});
            const FloatMP radius(0.03125_x, precision);
            const S full(reach, S::Remainder(Vector<FloatMP>(2u, zero),
                Matrix<FloatMP>(2u, 1u, radius), Vector<FloatMP>(2u, zero)), policy);
            const std::vector<S> slabs{full.restriction(early_chart), full.restriction(late_chart)};
            const auto boundary = native_symbolic_reach_sections(slabs, 1u, start, duration, start, start + middle);
            ARIADNE_TESTING_EXPECT_EQUAL(boundary.size(), 2u);
            const auto first = native_symbolic_reach_sections(slabs, 1u, start, duration, start, start + middle, true);
            ARIADNE_TESTING_EXPECT_EQUAL(first.size(), 1u);
            const StepSizeType instant = middle + Dyadic(delta);
            const auto sections = native_symbolic_reach_sections(slabs, 1u, start, duration, start, start + instant);
            ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 1u);
            const auto& section = sections.front();
            ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(section.precision(), precision);
            const Vector<B> sample(1u, B(zero));
            const B exact(instant, precision);
            const auto centre = section.polynomial_part()(sample);
            ARIADNE_TESTING_PROVE(refines(exact, centre[0u]));
            ARIADNE_TESTING_PROVE(centre[0u].lower_raw() > FloatMP(0.5_x, precision));
            const auto values = section(sample);
            ARIADNE_TESTING_PROVE(refines(exact - B(radius), values[0u]));
            ARIADNE_TESTING_PROVE(refines(exact + B(radius), values[1u]));
            const Vector<FloatMP> difference{one, -one};
            ARIADNE_TESTING_EXPECT_EQUAL(section.symbolic_remainder().support(difference).raw(), zero);
            ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range,
                native_symbolic_reach_sections(slabs, 1u, start, duration, start, start - middle));
            ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range,
                native_symbolic_reach_sections(std::vector<S>{slabs.front()}, 1u,
                    start, duration, start, start + instant));
        }
    }

    //! \brief Materialize native symbolic branches without narrowing their certified range.
    void test_native_mp_symbolic_flow_result() {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        using Flow = TypedSymbolicTaylorFlowStep<FloatMP>;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const ExactBoxType reach_chart{{-0.125_x, 0.125_x}, {0, 1}};
        const StepSizeType start(0.5_x), duration(1u);
        const SymbolicRemainderPolicy policy(8u);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const FloatMP radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinate = M::identity(reach_chart, sweeper).get(1u);
            const M reach({coordinate + B(delta), coordinate + B(delta)});
            const S::Remainder remainder(Vector<FloatMP>(2u, zero),
                Matrix<FloatMP>(2u, 1u, radius), Vector<FloatMP>(2u, zero));
            const S tube(reach, remainder, policy);
            // The independently certified endpoint is deliberately supplied
            // separately from the reach and remains on the original chart.
            const S endpoint(M::constant(chart, Vector<B>(2u, B(one) + B(delta)), sweeper),
                remainder, policy);
            const std::vector<S> slabs{tube.restriction(ExactBoxType{{-0.125_x, 0.125_x}, {0, 0.5_x}}),
                tube.restriction(ExactBoxType{{-0.125_x, 0.125_x}, {0.5_x, 1}})};
            const auto flow = Flow::from_certified_branches(slabs, endpoint, start, duration,
                start, false, ExactBoxType(0u));
            ARIADNE_TESTING_EXPECT_EQUAL(flow.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(flow.final_time(), start + duration);
            ARIADNE_TESTING_EXPECT_EQUAL(flow.reach_sections(start + hlf(duration)).size(), 2u);
            const auto ordinary = flow.materialize();
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.reach_models().size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.reach_time_offset(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.evolve_model().domain(), chart);
            const auto* native = dynamic_cast<const M*>(ordinary.evolve_model().raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
            const auto native_endpoint = native->range();
            for (SizeType i = 0u; i != 2u; ++i) {
                const auto& retained = ordinary.native_evolve<FloatMP>()[i];
                ARIADNE_TESTING_EXPECT_EQUAL(retained.lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(retained.lower_bound().raw(), native_endpoint[i].lower_bound().raw());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.upper_bound().raw(), native_endpoint[i].upper_bound().raw());
                ARIADNE_TESTING_EXPECT_EQUAL(ordinary.native_reach<FloatMP>()[i].upper_bound().raw().precision(), precision);
            }
            const Vector<FloatMP> difference{one, -one};
            ARIADNE_TESTING_EXPECT_EQUAL(flow.evolve_model().symbolic_remainder().support(difference).raw(), zero);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, ordinary.native_evolve<FloatDP>());

            // Retain the authoritative object rather than reconstructing
            // symbolic correlations from the boxed compatibility maps.
            auto owner = std::make_shared<const Flow>(flow);
            const auto* identity = owner.get();
            const auto retained = retain_native_symbolic_continuation<FloatMP>(owner);
            owner.reset();
            ARIADNE_TESTING_PROVE(retained.has_symbolic_continuation());
            const auto* source = retained.native_symbolic_continuation<FloatMP>();
            ARIADNE_TESTING_REQUIRE(source != nullptr);
            ARIADNE_TESTING_PROVE(source == identity);
            ARIADNE_TESTING_EXPECT_EQUAL(source->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(source->evolve_model().symbolic_remainder().support(difference).raw(), zero);
            ARIADNE_TESTING_PROVE(retained.native_symbolic_continuation<FloatDP>() == nullptr);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, retained.symbolic_continuation());
            ARIADNE_TESTING_PROVE(!ordinary.has_symbolic_continuation());
            const auto copied = retained;
            ARIADNE_TESTING_PROVE(copied.native_symbolic_continuation<FloatMP>() == identity);
            // The common request owns the same symbolic endpoint, not
            // an independently boxed reconstruction of its generators.
            const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u], x[1u]});
            const auto maximum = suggest(StepSizeType(0.125_x));
            const ValidatedIntegrationRequest request(field, retained, maximum);
            ARIADNE_TESTING_PROVE(request.has_symbolic_initial_mapping());
            const auto* carried = request.native_symbolic_initial_mapping<FloatMP>();
            ARIADNE_TESTING_REQUIRE(carried != nullptr);
            ARIADNE_TESTING_PROVE(carried == &source->evolve_model());
            ARIADNE_TESTING_EXPECT_EQUAL(carried->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(carried->domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(request.initial_time(), flow.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(carried->symbolic_remainder().support(difference).raw(), zero);
            ARIADNE_TESTING_PROVE(request.native_symbolic_initial_mapping<FloatDP>() == nullptr);
            const auto request_copy = request;
            ARIADNE_TESTING_PROVE(request_copy.native_symbolic_initial_mapping<FloatMP>() == carried);
            const ValidatedIntegrationRequest fresh(field, endpoint, maximum, start);
            ARIADNE_TESTING_REQUIRE(fresh.native_symbolic_initial_mapping<FloatMP>() != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.native_symbolic_initial_mapping<FloatMP>()->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.initial(), IntegrationDetail::native_symbolic_flow_domain(endpoint));
            // A mismatched policy or arithmetic must not consume only
            // the materialized compatibility box.
            TaylorPicardIntegrator solver(StepMaximumError(1e-6));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step(request));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_native(request, FloatMP(0x1p-20_x, precision)));
            solver.set_remainder_policy(policy);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step(fresh));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_native(fresh, FloatMP(0x1p-20_x,
                    MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits))));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Flow::from_certified_branches({}, endpoint, start, duration, start, false, ExactBoxType(0u)));
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const S incompatible = S::identity(reach_chart, TrivialSweeper<FloatMP>(other), policy);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Flow::from_certified_branches({incompatible}, endpoint, start, duration, start, false, ExactBoxType(0u)));
        }
    }

    //! \brief Assemble native symbolic branches from certified additive point evidence.
    void test_native_mp_prepared_symbolic_assembly() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{-0.125_x, 0.125_x}};
        const ExactBoxType local_chart{{-1, 1}, {-1, 1}, {0, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.125_x);
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision);
            const FloatMP radius(0.03125_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto original = M::identity(chart, sweeper);
            const M polynomial({original.get(0u), original.get(1u)});
            const State previous(polynomial, State::Remainder(Vector<FloatMP>(2u, zero),
                Matrix<FloatMP>(2u, 1u, radius), Vector<FloatMP>(2u, zero)), policy);
            const auto x = M::identity(local_chart, sweeper);
            // x_i(t) = x_i(0) + t + parameter is an exact point map here.
            const M point({x.get(0u) + x.get(2u) + x.get(3u),
                           x.get(1u) + x.get(2u) + x.get(3u)});
            const M endpoint = partial_evaluate(point, 2u, B(duration, precision));
            const TypedNativeParameterAdditiveMaps<M> points{{point}, endpoint};
            const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{delta, zero}}, {delta, zero}};
            auto maps = PreparedSymbolicComposition::assemble_native<FloatMP>(
                points, correction, previous, nullptr, start, duration, 2u, true, parameters, start);
            ARIADNE_TESTING_REQUIRE(maps.symbolic != nullptr);
            ARIADNE_TESTING_REQUIRE(maps.fresh != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.fresh->correction.endpoint[0u], delta);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.fresh->symbolic_native_time_index.value(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.symbolic->reach_time_index(), 3u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.symbolic->evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.symbolic->constant_parameter_domain(), parameters);
            const auto check = [&](const State& branch, const FloatMP& instant) {
                ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                const Vector<B> sample(3u, B(zero));
                const auto values = branch(sample);
                const B centre(instant);
                ARIADNE_TESTING_PROVE(refines(centre + B(radius) + B(delta), values[0u]));
                ARIADNE_TESTING_PROVE(refines(centre - B(radius) - B(delta), values[0u]));
                ARIADNE_TESTING_PROVE(refines(centre + B(radius), values[1u]));
                const Vector<FloatMP> difference{one, -one};
                ARIADNE_TESTING_EXPECT_EQUAL(branch.symbolic_remainder().support(difference).raw(), delta);
            };
            check(maps.symbolic->reach_section(start + hlf(duration)), FloatMP(hlf(duration), precision));
            check(maps.symbolic->evolve_model(), FloatMP(duration, precision));
            const auto result = materialize_native_step_maps(duration, maps);
            ARIADNE_TESTING_PROVE(result.has_symbolic_continuation());
            ARIADNE_TESTING_REQUIRE(result.native_symbolic_continuation<FloatMP>() != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain(), parameters);
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const TypedNativeParameterErrorEnvelope<FloatMP> wrong{{{FloatMP(0u, other), zero}}, {delta, zero}};
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                PreparedSymbolicComposition::assemble_native<FloatMP>(
                    points, wrong, previous, nullptr, start, duration, 2u, true, parameters, start));
        }
    }

    //! \brief Transform and reconstruct a correlated native MP state in a non-diagonal frame.
    void test_native_mp_symbolic_affine_frame() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using Flow = TypedSymbolicTaylorFlowStep<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const SymbolicRemainderPolicy policy(4u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            const FloatMP radius(0.03125_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto identity = M::identity(chart, sweeper);
            const M polynomial({identity.get(0u) + B(delta), identity.get(1u) + B(delta)});
            const State physical(polynomial, State::Remainder(Vector<FloatMP>(2u, zero),
                Matrix<FloatMP>(2u, 1u, radius), Vector<FloatMP>(2u, zero)), policy);
            // Exact triangular orientation with a nontrivial inverse.
            Matrix<FloatMP> matrix(2u, 2u, zero);
            matrix[0u][0u] = one;
            matrix[0u][1u] = one;
            matrix[1u][1u] = two;
            const Vector<FloatMP> centre{delta, delta};
            const PreconditionedState frame(centre, matrix, physical);
            ARIADNE_TESTING_PROVE(frame.uses_native_mp());
            ARIADNE_TESTING_PROVE(frame.has_symbolic_mapping());
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, frame.symbolic_mapping());
            const auto* native = frame.native_symbolic_mapping<FloatMP>();
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->local.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(native->local.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(native->physical_policy.max_generators, policy.max_generators);
            ARIADNE_TESTING_PROVE(definitely(subset(native_symbolic_flow_domain(native->local), frame.local_domain())));
            ARIADNE_TESTING_EXPECT_EQUAL(frame.native_centre<FloatMP>()[0u], delta);
            // The stationary local flow is exact: keep its correlated remainder
            // and append only the independent time coordinate to the polynomial.
            const State reach(embed(native->local.polynomial_part(), ExactIntervalType(0u, h)),
                native->local.symbolic_remainder(), native->local.remainder_policy());
            const auto local = Flow::from_certified_branches({reach}, native->local,
                start, h, start, false, ExactBoxType(0u));
            const auto result = PreparedSymbolicComposition::reconstruct_physical_native(local, frame);
            const auto check = [&](const State& branch) {
                ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(branch.remainder_policy().max_generators, policy.max_generators);
                const Vector<B> sample(2u, B(zero));
                const auto expected = physical(sample);
                const auto value = branch(sample);
                for (SizeType i = 0u; i != 2u; ++i)
                    ARIADNE_TESTING_PROVE(refines(expected[i], value[i]));
                ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one, -one}).raw() < radius);
            };
            check(result.evolve_model());
            check(result.reach_section(start + hlf(h)));
            const auto materialized = retain_native_symbolic_continuation<FloatMP>(
                std::make_shared<const Flow>(result));
            ARIADNE_TESTING_EXPECT_EQUAL(materialized.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                PreconditionedState(Vector<FloatMP>(2u, FloatMP(0u, other)), matrix, physical));
        }
    }

    //! \brief Expose and jointly abstract stationary reconstruction axes at native precision.
    void test_native_mp_stationary_symbolic_preparation() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const SymbolicRemainderPolicy policy(8u);
            const State original(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>{tiny, zero}), policy);
            Matrix<FloatMP> matrix = Matrix<FloatMP>::identity(2u, precision);
            matrix[0u][1u] = one;
            const PreconditionedState frame(Vector<FloatMP>(2u, zero), matrix, original);
            const auto preparation = PreparedSymbolicComposition::prepare_stationary_physical_native<FloatMP>(
                frame, original);
            const auto& exposed = preparation.exposed;
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.argument_size(), 4u);
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.symbolic_remainder().number_of_generators(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.symbolic_remainder().error()[0u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.symbolic_remainder().error()[1u], zero);
            ARIADNE_TESTING_PROVE(definitely(subset(frame.local_domain(), preparation.numerical_domain)));
            ARIADNE_TESTING_PROVE(definitely(subset(native_symbolic_flow_domain(preparation.normalized),
                preparation.numerical_domain)));
            // Remove only the two temporary axes. Joint monomial abstraction
            // must retain the shared generator instead of boxing each row.
            const ReconditioningPlan projection(exposed.domain(), {2u, 3u}, 0u);
            const auto restored = projection.abstract_symbolic(exposed);
            ARIADNE_TESTING_EXPECT_EQUAL(restored.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(restored.precision(), precision);
            ARIADNE_TESTING_PROVE(tiny > zero);
            const Vector<FloatMP> difference{one, -one};
            const auto support = restored.symbolic_remainder().support(difference).raw();
            ARIADNE_TESTING_PROVE(support >= tiny);
            ARIADNE_TESTING_PROVE(support < radius);
            const Vector<B> sample(2u, B(zero));
            const auto actual = restored(sample);
            const auto expected = original(sample);
            for (SizeType i = 0u; i != 2u; ++i)
                ARIADNE_TESTING_PROVE(refines(expected[i], actual[i]));
            ARIADNE_TESTING_EXPECT_EQUAL(ReconditioningPlan::symbolic_error_axes(original), 2u);
        }
    }

    //! \brief Restore a stationary physical row jointly with a moving correlated row.
    void test_native_mp_stationary_symbolic_restoration() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            const FloatMP radius(0.03125_x, precision), fresh_radius(0.0009765625_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const State original(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            // x = A*y, A = [1 1; 0 2]. For x'=(1,0) the exact
            // local solution is (y0+t,y1); independent positive
            // corrections are conservative on every carried fibre.
            Matrix<FloatMP> matrix(2u, 2u, zero);
            matrix[0u][0u] = one;
            matrix[0u][1u] = one;
            matrix[1u][1u] = two;
            const PreconditionedState frame(Vector<FloatMP>(2u, zero), matrix, original);
            const auto preparation = PreparedSymbolicComposition::prepare_stationary_physical_native<FloatMP>(
                frame, original);
            const auto coordinates = M::identity(product(preparation.numerical_domain, ExactBoxType{slab}), sweeper);
            const M reach({coordinates.get(0u)+coordinates.get(2u), coordinates.get(1u)});
            const M endpoint = partial_evaluate(reach, 2u, B(h, precision));
            const TypedNativeParameterAdditiveMaps<M> points{{reach}, endpoint};
            const TypedNativeParameterErrorEnvelope<FloatMP> correction{
                {{fresh_radius, fresh_radius}}, {fresh_radius, fresh_radius}};
            const auto maps = PreparedSymbolicComposition::assemble_native<FloatMP>(
                points, correction, frame.native_symbolic_mapping<FloatMP>()->local,
                nullptr, start, h, 2u, false, ExactBoxType(0u), start);
            ARIADNE_TESTING_REQUIRE(maps.symbolic != nullptr && maps.fresh != nullptr);
            const Vector<Bool> stationary{false, true};
            // Reconstruct the physical point before section composition;
            // the reach correction still belongs to the numerical frame.
            const M physical_section({endpoint.get(0u)+endpoint.get(1u), endpoint.get(1u)*B(two)});
            const auto check = [&](const auto& flow) {
                ARIADNE_TESTING_EXPECT_EQUAL(flow.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(flow.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(flow.final_time(), start+h);
                const auto verify = [&](const State& branch, const StepSizeType& elapsed) {
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.remainder_policy().max_generators, policy.max_generators);
                    const Vector<B> sample(2u, B(zero));
                    const auto value = branch(sample);
                    const B exact(elapsed, precision);
                    ARIADNE_TESTING_PROVE(refines(exact-B(radius), value[0u]));
                    ARIADNE_TESTING_PROVE(refines(exact+B(radius), value[0u]));
                    const auto initial_value = original(sample);
                    ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), initial_value[1u].lower_raw());
                    ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), initial_value[1u].upper_raw());
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one,-one}).raw() < radius);
                };
                verify(flow.reach_section(start+hlf(h)), hlf(h));
                verify(flow.evolve_model(), h);
            };
            check(PreparedSymbolicComposition::restore_stationary_physical_native<FloatMP>(
                *maps.symbolic, frame, original, preparation, stationary, *maps.fresh,
                ExactBoxType(0u), nullptr));
            check(PreparedSymbolicComposition::restore_stationary_physical_native<FloatMP>(
                *maps.symbolic, frame, original, preparation, stationary, *maps.fresh,
                ExactBoxType(0u), nullptr, nullptr, &physical_section));
        }
    }

    //! \brief Allocate each independent local radius before bounded Horner composition.
    void test_coordinated_accuracy_allocation() {
        check_coordinated_accuracy_allocation(false);
        check_coordinated_accuracy_allocation(true);
    }

    void check_coordinated_accuracy_allocation(bool unified) {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), one(1u, dp);
        const FloatDP threshold(0.0009765625_x, dp);
        const FloatDP first_radius(0.015625_x, dp), second_radius(0.00390625_x, dp);
        const FloatDP second_budget(0.0078125_x, dp);
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        const auto properties = [&](DegreeType maximum_degree) -> Sweeper<FloatDP> {
            if (unified) {
                return GradedPolicySweeper<FloatDP>(dp, maximum_degree, GradedSweepMode::Threshold, threshold);
            }
            return GradedThresholdSweeper<FloatDP>(dp, maximum_degree, threshold);
        };
        polynomial.set_properties(properties(2u));
        const SymbolicTaylorState state(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const BoxDomainType domain{
            {-1, 1},
            {-1, 1}
        };
        const P coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        P outer({coordinates[0u], coordinates[1u]});
        outer.model(0u).set_error(P::ErrorType(first_radius));
        outer.model(1u).set_error(P::ErrorType(second_radius));
        const std::vector<FloatDP> budgets{first_radius, second_budget};
        CompositionAccuracyRecord record;
        const auto result = compose_with_allocated_accuracy(outer, state, budgets, record);
        ARIADNE_TESTING_PROVE(record.allocation.local_errors.at(0u) == first_radius);
        ARIADNE_TESTING_PROVE(record.allocation.local_errors.at(1u) == second_radius);
        ARIADNE_TESTING_PROVE(record.allocation.horner_targets.at(0u) == zero);
        ARIADNE_TESTING_PROVE(record.allocation.horner_targets.at(1u) == second_radius);
        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) == first_radius);
        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(1u) == second_radius);
        // Existing shared uncertainty exceeds both new-error targets.
        // It must be retained, rather than rejected or charged again.
        const Vector<X> centre(2u, X(0u, dp));
        const auto enclosed = result(centre);
        const FloatDP history_radius(0.03125_x, dp);
        ARIADNE_TESTING_PROVE(enclosed[0u].upper_raw() >= (X(history_radius) + X(first_radius)).upper_raw());
        ARIADNE_TESTING_PROVE(enclosed[1u].lower_raw() <= -(X(history_radius) + X(second_radius)).upper_raw());

        bool local_failure = false;
        try {
            (void)compose_with_allocated_accuracy(outer, state, std::vector<FloatDP>{zero, second_budget}, record);
        } catch (const CompositionAccuracyExceeded& failure) {
            local_failure = failure.reason() == CompositionAccuracyFailure::LocalError && failure.output() == 0u;
        }
        ARIADNE_TESTING_PROVE(local_failure);
        ARIADNE_TESTING_PROVE(record.composition.attempts.empty());
        ARIADNE_TESTING_EXPECT_EXCEPTION(allocate_composition_accuracy(outer, std::vector<FloatDP>{one}));
        ARIADNE_TESTING_EXPECT_EXCEPTION(allocate_composition_accuracy(outer, std::vector<FloatDP>{one, FloatDP(-1, dp)}));

        // 1 - 2^-54 is not representable in DP: round the allowance down.
        const FloatDP tiny = (X(one) / X(134217728u, dp) / X(134217728u, dp)).upper_raw();
        outer.model(0u).set_error(P::ErrorType(tiny));
        const auto rounded_allocation = allocate_composition_accuracy(outer, std::vector<FloatDP>{one, one});
        ARIADNE_TESTING_PROVE(rounded_allocation.horner_targets.at(0u) < one);
        ARIADNE_TESTING_PROVE((X(rounded_allocation.horner_targets.at(0u)) + X(tiny)).upper_raw() <= one);

        // A mandatory degree tail is not recoverable by threshold reduction.
        polynomial.set_properties(properties(1u));
        const SymbolicTaylorState capped(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const P quadratic({sqr(coordinates[0u])});
        bool horner_failure = false;
        try {
            (void)compose_with_allocated_accuracy(quadratic, capped, std::vector<FloatDP>{zero}, record);
        } catch (const CompositionAccuracyExceeded& failure) {
            horner_failure = failure.reason() == CompositionAccuracyFailure::HornerError && failure.output() == 0u;
        }
        ARIADNE_TESTING_PROVE(horner_failure);
        ARIADNE_TESTING_PROVE(record.composition.failed_output.has_value());
        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.empty());
    }

    //! \brief Reserve a covering-scoped correction without changing the
    //! rectangular point or charging inherited uncertainty.
    void test_scoped_composition_accuracy() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), one(1u, dp);
        const FloatDP point_radius(0.00390625_x, dp);
        const FloatDP correction_radius(0.0078125_x, dp);
        const FloatDP total(0.01171875_x, dp);
        const FloatDP inherited_radius(0.03125_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(dp, 2u,
            GradedSweepMode::Threshold, FloatDP(0.0009765625_x, dp));
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        polynomial.set_properties(graded);
        const SymbolicTaylorState state(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const auto interval = state.materialize();
        const BoxDomainType domain{{-1, 1}, {-1, 1}};
        auto point = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        point.model(0u).set_error(P::ErrorType(point_radius));
        const std::vector<FloatDP> correction{correction_radius, zero};
        const std::vector<FloatDP> budgets{total, zero};
        const Vector<X> centre(2u, X(0u, dp));
        SizeType attachments = 0u;
        const auto attach_interval = [&](P result, const std::vector<FloatDP>& radii) {
            ++attachments;
            for (SizeType i = 0u; i != result.result_size(); ++i)
                result.model(i).error() += P::ErrorType(radii[i]);
            return result;
        };
        const auto attach_symbolic = [&](SymbolicTaylorState result, const std::vector<FloatDP>& radii) {
            ++attachments;
            const SizeType n = result.result_size();
            const SymbolicTaylorState::Remainder extra(Vector<FloatDP>(n, zero),
                Matrix<FloatDP>(n, 0u, zero), Vector<FloatDP>(n, [&](SizeType i) { return radii[i]; }));
            return SymbolicTaylorState(result.polynomial_part(), result.symbolic_remainder().minkowski_sum(extra),
                                       result.remainder_policy());
        };
        CompositionAccuracyRecord record;
        const auto check = [&](const auto& result) {
            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
            ARIADNE_TESTING_EXPECT_EQUAL(record.allocation.local_errors[0u], total);
            ARIADNE_TESTING_EXPECT_EQUAL(record.allocation.local_errors[1u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(record.allocation.horner_targets[0u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[0u], total);
            ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[1u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(result.domain(), state.domain());
            const auto enclosure = result(centre);
            const auto expected = (X(inherited_radius) + X(total)).upper_raw();
            ARIADNE_TESTING_PROVE(enclosure[0u].lower_raw() <= -expected);
            ARIADNE_TESTING_PROVE(enclosure[0u].upper_raw() >= expected);
            ARIADNE_TESTING_PROVE(enclosure[1u].lower_raw() <= -inherited_radius);
            ARIADNE_TESTING_PROVE(enclosure[1u].upper_raw() >= inherited_radius);
        };
        check(compose_with_scoped_accuracy(point, interval, correction, budgets, record, attach_interval));
        check(compose_with_scoped_accuracy(point, state, correction, budgets, record, attach_symbolic));
        ARIADNE_TESTING_EXPECT_EQUAL(attachments, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(point.model(0u).error().raw(), point_radius);
        ARIADNE_TESTING_EXPECT_EQUAL(point.model(1u).error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(state.symbolic_remainder().generators()[0u][0u], inherited_radius);

        // A local failure is detected before running Horner or attaching.
        ARIADNE_TESTING_EXPECT_THROWS_PAYLOAD(CompositionAccuracyExceeded,
            compose_with_scoped_accuracy(point, state, correction, (std::vector<FloatDP>{correction_radius, zero}),
                                         record, attach_symbolic),
            [](const CompositionAccuracyExceeded& failure) {
                return failure.reason() == CompositionAccuracyFailure::LocalError && failure.output() == 0u;
            }, true);
        ARIADNE_TESTING_PROVE(!record.accepted);
        ARIADNE_TESTING_PROVE(record.composition.attempts.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(attachments, 2u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            compose_with_scoped_accuracy(point, interval, (std::vector<FloatDP>{one}), budgets, record, attach_interval));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            compose_with_scoped_accuracy(point, interval, (std::vector<FloatDP>{-one, zero}),
                                         budgets, record, attach_interval));
        ARIADNE_TESTING_PROVE(!record.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(attachments, 2u);

        // A mandatory degree tail fails the remaining (zero) Horner
        // allowance. It is not a local-error or attachment rejection.
        polynomial.set_properties(GradedPolicySweeper<FloatDP>(dp, 1u,
            GradedSweepMode::Threshold, FloatDP(0.0009765625_x, dp)));
        const SymbolicTaylorState capped(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const auto coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        const P quadratic({sqr(coordinates[0u])});
        ARIADNE_TESTING_EXPECT_THROWS_PAYLOAD(CompositionAccuracyExceeded,
            compose_with_scoped_accuracy(quadratic, capped, (std::vector<FloatDP>{zero}),
                                         (std::vector<FloatDP>{zero}), record, attach_symbolic),
            [](const CompositionAccuracyExceeded& failure) {
                return failure.reason() == CompositionAccuracyFailure::HornerError && failure.output() == 0u;
            }, true);
        ARIADNE_TESTING_PROVE(!record.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(attachments, 2u);

        // Even a successful Horner attempt cannot mark a result accepted
        // if the representation attachment itself fails.
        const auto broken_attachment = [](P, const std::vector<FloatDP>&) -> P {
            throw std::logic_error("Scoped attachment failed");
        };
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::logic_error,
            compose_with_scoped_accuracy(point, interval, correction, budgets, record, broken_attachment),
            "Scoped attachment failed");
        ARIADNE_TESTING_PROVE(!record.accepted);
        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.empty());
    }

    //! \brief Charge a mapped covering correction and actual output arithmetic
    //! without losing the joint inherited or fresh symbolic directions.
    void test_scoped_affine_composition_accuracy() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), one(1u, dp);
        const FloatDP point_radius(0.00390625_x, dp), correction_radius(0.0078125_x, dp);
        const FloatDP local_total(0.01171875_x, dp), inherited_radius(0.03125_x, dp);
        const BoxDomainType domain{{-1, 1}, {-1, 1}};
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(dp, 2u,
            GradedSweepMode::Threshold, FloatDP(0.0009765625_x, dp));
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        polynomial.set_properties(graded);
        const SymbolicTaylorState state(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const auto interval = state.materialize();
        auto point = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        point.model(0u).set_error(P::ErrorType(point_radius));
        const std::vector<FloatDP> correction{correction_radius, zero};
        // Both physical rows depend on the first native component; the
        // signs differ. The second native component remains independent.
        Matrix<X> output(2u, 2u, X(zero));
        output[0u][0u] = X(2u, dp);
        output[0u][1u] = X(1u, dp);
        output[1u][0u] = X(-4, dp);
        output[1u][1u] = X(1u, dp);
        const Vector<FloatDP> offset{one, -one};
        const std::vector<FloatDP> budgets{FloatDP(0.0234375_x, dp), FloatDP(0.046875_x, dp)};
        const Vector<X> centre(2u, X(zero));
        AffineCompositionAccuracyRecord record;
        const auto check = [&](const auto& result) {
            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
            ARIADNE_TESTING_EXPECT_EQUAL(record.native_local_errors[0u], local_total);
            ARIADNE_TESTING_EXPECT_EQUAL(record.native_local_errors[1u], zero);
            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[0u], FloatDP(0.015625_x, dp));
            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[1u], FloatDP(0.03125_x, dp));
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_local_errors[i], budgets[i]);
                ARIADNE_TESTING_EXPECT_EQUAL(record.native_horner_targets[i], zero);
                ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_local_error[i], budgets[i]);
                ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_total_error[i], budgets[i]);
                ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_output_arithmetic[i], zero);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(result.domain(), state.domain());
            // Use an actual admissible inherited state, rather than a
            // fictitious combination of independent component extrema.
            const auto nominal = polynomial(centre);
            const auto enclosure = result(centre);
            for (const X& sign : {X(-1, dp), X(1u, dp)}) {
                const Vector<X> sample{nominal[0u] + sign * X(inherited_radius),
                                       nominal[1u] + sign * X(inherited_radius)};
                const auto physical = output * sample;
                for (SizeType i = 0u; i != 2u; ++i) {
                    const auto value = physical[i] + X(offset[i]);
                    ARIADNE_TESTING_PROVE(refines(value - X(budgets[i]), enclosure[i]));
                    ARIADNE_TESTING_PROVE(refines(value + X(budgets[i]), enclosure[i]));
                }
            }
        };
        check(compose_affine_with_scoped_accuracy(output, offset, point, interval, correction, budgets, record));
        const auto joint = compose_affine_with_scoped_accuracy(output, offset, point, state,
            state.remainder_policy(), correction, budgets, record);
        check(joint);
        ARIADNE_TESTING_EXPECT_EQUAL(point.model(0u).error().raw(), point_radius);
        ARIADNE_TESTING_EXPECT_EQUAL(state.symbolic_remainder().generators()[0u][0u], inherited_radius);
        // The fresh direction (2,-4) cancels in the observable (2,1).
        // The original shared inherited direction maps to (3,-3).
        const Vector<FloatDP> direction{FloatDP(2u, dp), one};
        ARIADNE_TESTING_EXPECT_EQUAL(joint.symbolic_remainder().support(direction).raw(), FloatDP(0.09375_x, dp));

        const std::vector<FloatDP> insufficient{FloatDP(0.015625_x, dp), budgets[1u]};
        ARIADNE_TESTING_EXPECT_THROWS_PAYLOAD(CompositionAccuracyExceeded,
            compose_affine_with_scoped_accuracy(output, offset, point, interval, correction, insufficient, record),
            [](const CompositionAccuracyExceeded& failure) {
                return failure.reason() == CompositionAccuracyFailure::LocalError &&
                       failure.coordinates() == CompositionAccuracyCoordinates::Physical && failure.output() == 0u;
            }, true);
        ARIADNE_TESTING_PROVE(!record.accepted);
        ARIADNE_TESTING_PROVE(record.composition.local.attempts.empty());

        // The local correction fits exactly, but the physical translation
        // of a constant by 2^53 incurs a separate arithmetic charge.
        const auto coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        const P constant({coordinates[0u] * X(zero) + X(one), coordinates[1u] * X(zero)});
        const Matrix<X> identity(Matrix<FloatDP>::identity(2u, dp));
        const Vector<FloatDP> large_offset{FloatDP(9007199254740992.0_x, dp), zero};
        const std::vector<FloatDP> exact_budget{correction_radius, zero};
        ARIADNE_TESTING_EXPECT_THROWS_PAYLOAD(CompositionAccuracyExceeded,
            compose_affine_with_scoped_accuracy(identity, large_offset, constant, state,
                state.remainder_policy(), correction, exact_budget, record),
            [](const CompositionAccuracyExceeded& failure) {
                return failure.reason() == CompositionAccuracyFailure::PhysicalError &&
                       failure.coordinates() == CompositionAccuracyCoordinates::Physical && failure.output() == 0u;
            }, true);
        ARIADNE_TESTING_PROVE(!record.accepted);
        ARIADNE_TESTING_PROVE(record.composition.physical_certified);
        ARIADNE_TESTING_PROVE(record.composition.physical_output_arithmetic[0u] > zero);
        ARIADNE_TESTING_PROVE(record.composition.physical_total_error[0u] > correction_radius);
    }

    //! \brief Common outer trial state preserves adaptive and prescribed semantics.
    void test_coordinated_native_trial_state() {
        using namespace IntegrationDetail;
        const TaylorSeriesIntegrator solver(StepMaximumError(1e-6), Order(8u));
        const FloatDP target(0.001953125_x, dp);
        const StepSizeType h(0.125_x), minimum(0.03125_x);
        const CompositionAccuracyExceeded failure(CompositionAccuracyFailure::HornerError, 0u);
        const CoordinatedAccuracyConfiguration configuration{
            CoordinatedAccuracyTargets{std::nullopt, std::vector<FloatDP>{target}},
            1u, false, std::nullopt
        };
        const CoordinatedAccuracyHistory history;
        CoordinatedAccuracyAttemptReport report;
        CoordinatedAccuracyCandidate candidate{configuration, history, report};

        CoordinatedNativeTrials adaptive(solver, &candidate, true, minimum);
        adaptive.record_proposal();
        ARIADNE_TESTING_PROVE(!report.local.has_value());
        ARIADNE_TESTING_PROVE(adaptive.retuned_clone(solver) == nullptr);
        auto cap = h;
        report.local_duration = h;
        ARIADNE_TESTING_PROVE(adaptive.retry(failure, cap));
        ARIADNE_TESTING_PROVE(cap == hlf(h));
        ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(report.rejected_steps.front().duration == h);
        ARIADNE_TESTING_PROVE(report.rejected_steps.front().next_cap == cap);
        report.local_duration = cap;
        // A second halving would still meet the minimum, but the limit
        // belongs to the whole requested step and has been exhausted.
        ARIADNE_TESTING_PROVE(!adaptive.retry(failure, cap));
        ARIADNE_TESTING_PROVE(cap == hlf(h));
        ARIADNE_TESTING_EXPECT_EQUAL(report.rejected_steps.size(), 1u);

        report = CoordinatedAccuracyAttemptReport{};
        cap = h;
        report.local_duration = h;
        CoordinatedNativeTrials prescribed(solver, &candidate, false, minimum);
        ARIADNE_TESTING_PROVE(!prescribed.retry(failure, cap));
        ARIADNE_TESTING_PROVE(cap == h);
        ARIADNE_TESTING_PROVE(report.rejected_steps.empty());
        CoordinatedNativeTrials below_minimum(solver, &candidate, true, h);
        ARIADNE_TESTING_PROVE(!below_minimum.retry(failure, cap));
        ARIADNE_TESTING_PROVE(cap == h);
        ARIADNE_TESTING_PROVE(report.rejected_steps.empty());

        CoordinatedNativeTrials uncontrolled(solver, nullptr, true, minimum);
        uncontrolled.record_proposal();
        ARIADNE_TESTING_PROVE(uncontrolled.retuned_clone(solver) == nullptr);
        ARIADNE_TESTING_PROVE(!uncontrolled.retry(failure, cap));
        ARIADNE_TESTING_PROVE(cap == h);
    }

    //! \brief Exercise the public symbolic step with an analytic local backend.
    //! \details x'=y^2,y'=0. A degree-one carried polynomial has a mandatory
    //! quadratic tail h/64 on [-1/8,1/8]^2. The budget 3/2048 lies
    //! between that tail for h=1/8 and h=1/16.
    void test_endpoint_temporal_retry() {
        check_endpoint_temporal_retry(false);
        check_endpoint_temporal_retry(true);
    }

    void check_endpoint_temporal_retry(bool unified) {
        using namespace IntegrationDetail;
        class ExactQuadraticFlowSolver : public TaylorSeriesIntegrator {
          public:
            bool inject_local_error;
            explicit ExactQuadraticFlowSolver(bool inject = false)
                : TaylorSeriesIntegrator(StepMaximumError(inject ? 0.125 : 1e-6), Order(8u)),
                  inject_local_error(inject) {}
            ExactQuadraticFlowSolver* clone() const override { return new ExactQuadraticFlowSolver(*this); }

          protected:
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
                const auto duration = request.time_step();
                const auto domain = product(request.initial(), IntervalDomainType(0u, duration));
                const auto coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
                P patch({coordinates[0u] + coordinates[2u] * sqr(coordinates[1u]), coordinates[1u]});
                if (inject_local_error) {
                    // Deliberately return a conservative radius larger than
                    // the native tolerance proposal: only inspected patches
                    // can establish the controller's local acceptance.
                    const FloatDP radius = (X(FloatDP(step_maximum_error(), dp)) * X(1.5_x, dp)).upper_raw();
                    patch.model(0u).set_error(P::ErrorType(radius));
                }
                const FlowStepModelType flow{ValidatedVectorMultivariateFunctionPatch(patch)};
                return validated_integration_step(flow, Interval<StepSizeType>(StepSizeType(0u), duration),
                                                  request.initial_time());
            }
        };
        ExactQuadraticFlowSolver solver;
        const SymbolicRemainderPolicy policy(8u);
        solver.set_remainder_policy(policy);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const FloatDP budget(0.00146484375_x, dp);
        const Sweeper<FloatDP> properties = unified
                                              ? Sweeper<FloatDP>(GradedPolicySweeper<FloatDP>(dp, 1u, GradedSweepMode::Threshold, threshold))
                                              : Sweeper<FloatDP>(GradedThresholdSweeper<FloatDP>(dp, 1u, threshold));
        const P polynomial = P::identity(domain, properties);
        const auto state = make_taylor_function_with_remainder(polynomial, policy);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {sqr(y), EffectiveScalarMultivariateFunction::constant(2u, 0)};
        const StepSizeType h(0.125_x), start(2u);
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const ValidatedIntegrationRequest request(field, state, suggest(h), start);
        // With zero local error, the mandatory-tail oracle has exactly
        // the same allowance under the explicit total-error controller.
        const std::vector<FloatDP> total_targets{budget, budget};
        CoordinatedAccuracyController no_retry(CoordinatedAccuracyTargets{std::nullopt, total_targets});
        bool failed = false;
        try {
            (void)no_retry.step(solver, request);
        } catch (const CompositionAccuracyExceeded& failure) {
            failed = failure.reason() == CompositionAccuracyFailure::HornerError;
        }
        ARIADNE_TESTING_PROVE(failed);
        ARIADNE_TESTING_PROVE(!no_retry.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(no_retry.last_attempt().rejected_steps.empty());
        ARIADNE_TESTING_PROVE(no_retry.suggestions().endpoint.empty());
        for (const auto& targets: {
                 CoordinatedAccuracyTargets{ std::nullopt, total_targets},
                 CoordinatedAccuracyTargets{total_targets,  std::nullopt},
                 CoordinatedAccuracyTargets{total_targets, total_targets}
        }) {
            CoordinatedAccuracyController controller(targets, 2u, true);
            const auto accepted = controller.step(solver, request);
            ARIADNE_TESTING_PROVE(accepted.time_step() == hlf(h));
            ARIADNE_TESTING_PROVE(controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(controller.last_attempt().requested_duration.value() == h);
            ARIADNE_TESTING_PROVE(controller.last_attempt().dispatched_duration.value() == h);
            ARIADNE_TESTING_PROVE(accepted.initial_time() == start);
            ARIADNE_TESTING_EXPECT_EQUAL(controller.last_attempt().rejected_steps.size(), 1u);
            const auto& rejection = controller.last_attempt().rejected_steps.at(0u);
            ARIADNE_TESTING_PROVE(rejection.duration == h && rejection.next_cap == hlf(h));
            ARIADNE_TESTING_PROVE(rejection.reason == CompositionAccuracyFailure::HornerError);
            ARIADNE_TESTING_EXPECT_EQUAL(rejection.output, 0u);
            ARIADNE_TESTING_PROVE(controller.last_attempt().local_duration.value() == hlf(h));
            ARIADNE_TESTING_EXPECT_EQUAL(controller.last_attempt().record.reaches.size(), targets.reach ? 1u : 0u);
            ARIADNE_TESTING_PROVE(controller.last_attempt().record.endpoint.has_value() == targets.endpoint.has_value());
            if (targets.reach) {
                ARIADNE_TESTING_PROVE(!rejection.record.endpoint.has_value());
                ARIADNE_TESTING_PROVE(controller.last_attempt().record.reaches.at(0u).certified_scalar_errors.at(0u) <= budget);
            }
            if (targets.endpoint) {
                ARIADNE_TESTING_PROVE(controller.last_attempt().record.endpoint.value().certified_scalar_errors.at(0u) <= budget);
            }
            const Vector<X> point({X(0u, dp), X(0.125_x, dp)});
            const auto enclosed = accepted.evolve_model()(point);
            const FloatDP expected(0.0009765625_x, dp);
            ARIADNE_TESTING_PROVE(enclosed[0u].lower_raw() <= expected && enclosed[0u].upper_raw() >= expected);
            ARIADNE_TESTING_PROVE(request.time_step() == h);
            ARIADNE_TESTING_PROVE(accepted.evolve_model().domain() == domain);
            const auto prior_suggestions = controller.suggestions();
            ARIADNE_TESTING_EXPECT_EQUAL(prior_suggestions.reach.size(), targets.reach ? 2u : 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(prior_suggestions.endpoint.size(), targets.endpoint ? 2u : 0u);
            ARIADNE_TESTING_EXPECT_EXCEPTION(controller.step(
                solver, ValidatedIntegrationRequest(field, state, h, bound, start)));
            ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(), prior_suggestions.reach.size());
            ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(), prior_suggestions.endpoint.size());
            for (std::size_t i = 0u; i != prior_suggestions.reach.size(); ++i) {
                ARIADNE_TESTING_PROVE(controller.suggestions().reach.at(i) == prior_suggestions.reach.at(i));
            }
            for (std::size_t i = 0u; i != prior_suggestions.endpoint.size(); ++i) {
                ARIADNE_TESTING_PROVE(controller.suggestions().endpoint.at(i) == prior_suggestions.endpoint.at(i));
            }
            controller.reset_history();
            ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty() && controller.suggestions().endpoint.empty());
            ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_PROVE(controller.last_attempt().local_duration.value() == h);
        }
        const FloatDP tight(0.000244140625_x, dp);
        CoordinatedAccuracyController exhausted(
            CoordinatedAccuracyTargets{
                std::nullopt, std::vector<FloatDP>{tight, tight}
        },
            1u);
        ARIADNE_TESTING_EXPECT_EXCEPTION(exhausted.step(solver, request));
        ARIADNE_TESTING_PROVE(!exhausted.last_attempt().accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(exhausted.last_attempt().rejected_steps.size(), 1u);
        ARIADNE_TESTING_PROVE(exhausted.last_attempt().record.endpoint.value().composition.failed_output.has_value());
        CoordinatedAccuracyController disabled(CoordinatedAccuracyTargets{});
        const auto ordinary = disabled.step(solver, request);
        ARIADNE_TESTING_PROVE(ordinary.time_step() == h);
        ARIADNE_TESTING_PROVE(disabled.last_attempt().record.reaches.empty() && !disabled.last_attempt().record.endpoint.has_value());

        // Duration and threshold proposals share a transaction boundary.
        // Reuse the analytic request above to isolate the history policy
        // from the changing state along a real trajectory.
        const CoordinatedAccuracyConfiguration configuration{
            CoordinatedAccuracyTargets{total_targets, total_targets},
            2u, true,
            CoordinatedDurationConfiguration{            h,            2u}
        };
        CoordinatedAccuracyController adaptive(configuration);
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == h);
        const auto shortened = adaptive.step(solver, request);
        ARIADNE_TESTING_PROVE(shortened.time_step() == hlf(h));
        ARIADNE_TESTING_PROVE(adaptive.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == hlf(h));

        // A fork can reset or grow its proposals without affecting its parent.
        auto fork = adaptive;
        fork.reset_history();
        ARIADNE_TESTING_PROVE(fork.propose_maximum_duration(h) == h);
        ARIADNE_TESTING_PROVE(fork.suggestions().reach.empty());
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == hlf(h));
        ARIADNE_TESTING_PROVE(!adaptive.suggestions().reach.empty());
        const auto next = adaptive.step(solver, request);
        ARIADNE_TESTING_PROVE(next.time_step() == hlf(h));
        ARIADNE_TESTING_PROVE(adaptive.last_attempt().dispatched_duration.value() == hlf(h));
        ARIADNE_TESTING_PROVE(adaptive.last_attempt().rejected_steps.empty());
        ARIADNE_TESTING_PROVE(request.time_step() == h);

        // A prescribed duration bypasses the heuristic, including failure:
        // it must not be silently dispatched at the previously accepted cap.
        ARIADNE_TESTING_EXPECT_EXCEPTION(adaptive.step(
            solver, ValidatedIntegrationRequest(field, state, h, bound, start)));
        ARIADNE_TESTING_PROVE(!adaptive.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(adaptive.last_attempt().dispatched_duration.value() == h);
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == hlf(h));
        const auto prescribed = adaptive.step(
            solver, ValidatedIntegrationRequest(field, state, hlf(h), bound, start));
        ARIADNE_TESTING_PROVE(prescribed.time_step() == hlf(h));
        ARIADNE_TESTING_PROVE(adaptive.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == hlf(h));

        // The second full maximum-duration proposal now triggers growth.
        const auto full = adaptive.step(solver, request);
        ARIADNE_TESTING_PROVE(full.time_step() == hlf(h));
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == h);
        ARIADNE_TESTING_PROVE(fork.propose_maximum_duration(h) == h);
        adaptive.reset_history();
        ARIADNE_TESTING_PROVE(adaptive.suggestions().reach.empty());
        ARIADNE_TESTING_PROVE(adaptive.propose_maximum_duration(h) == h);
        ARIADNE_TESTING_PROVE(adaptive.last_attempt().accepted);

        // Explicit duration adaptation can be used without scalar targets.
        CoordinatedAccuracyController duration_only(CoordinatedAccuracyConfiguration{
            CoordinatedAccuracyTargets{},
            0u, false, CoordinatedDurationConfiguration{hlf(h), 2u}
        });
        ARIADNE_TESTING_PROVE(duration_only.step(solver, request).time_step() == hlf(h));
        ARIADNE_TESTING_PROVE(duration_only.last_attempt().record.reaches.empty());
        ARIADNE_TESTING_PROVE(!duration_only.last_attempt().record.endpoint.has_value());
        ARIADNE_TESTING_EXPECT_EXCEPTION(CoordinatedAccuracyController(CoordinatedAccuracyConfiguration{
            CoordinatedAccuracyTargets{},
            0u, false, CoordinatedDurationConfiguration{h, 0u}
        }));

        // The native proposal is not itself a certificate. A rejected
        // actual local radius causes retuning at the same prescribed time.
        ExactQuadraticFlowSolver inaccurate(true);
        inaccurate.set_remainder_policy(policy);
        const FloatDP local_limit(0.00390625_x, dp);
        const CoordinatedAccuracyConfiguration local_configuration{
            CoordinatedAccuracyTargets{},
            0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{local_limit, 1u, true}
        };
        CoordinatedAccuracyController local_control(local_configuration);
        const auto fixed_request = ValidatedIntegrationRequest(field, state, h, bound, start);
        const auto local_result = local_control.step(inaccurate, fixed_request);
        ARIADNE_TESTING_PROVE(local_result.time_step() == h);
        ARIADNE_TESTING_PROVE(local_control.last_attempt().accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(local_control.last_attempt().rejected_steps.size(), 1u);
        const auto& local_rejection = local_control.last_attempt().rejected_steps.front();
        ARIADNE_TESTING_PROVE(local_rejection.retry == CoordinatedAccuracyRetry::LocalRetuning);
        ARIADNE_TESTING_PROVE(local_rejection.reason == CompositionAccuracyFailure::LocalError);
        ARIADNE_TESTING_PROVE(local_rejection.duration == h && local_rejection.next_cap == h);
        ARIADNE_TESTING_PROVE(local_rejection.local->reaches.front().front() > local_limit);
        ARIADNE_TESTING_PROVE(local_control.last_attempt().local->reaches.front().front() <= local_limit);
        ARIADNE_TESTING_PROVE(local_control.last_attempt().local->endpoint.front() <= local_limit);
        ARIADNE_TESTING_PROVE(local_control.local_suggestion()->step_maximum_error.value() == ExactDouble(0.001953125));
        ARIADNE_TESTING_PROVE(inaccurate.step_maximum_error() == ExactDouble(0.125));
        const auto predicted = local_control.step(inaccurate, fixed_request);
        ARIADNE_TESTING_PROVE(predicted.time_step() == h);
        ARIADNE_TESTING_PROVE(local_control.last_attempt().rejected_steps.empty());
        local_control.reset_history();
        ARIADNE_TESTING_PROVE(!local_control.local_suggestion().has_value());
        CoordinatedAccuracyController no_retune(CoordinatedAccuracyConfiguration{
            CoordinatedAccuracyTargets{},
            0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{local_limit, 0u, true}
        });
        ARIADNE_TESTING_EXPECT_EXCEPTION(no_retune.step(inaccurate, fixed_request));
        ARIADNE_TESTING_PROVE(!no_retune.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(!no_retune.local_suggestion().has_value());
        ARIADNE_TESTING_PROVE(no_retune.last_attempt().local->reaches.front().front() > local_limit);

        // A native initial sweep parameter is still eligible for retuning;
        // it does not disable independent local certificate checks.
        const auto baseline_sweeper = inaccurate.local_accuracy_settings()->sweeper;
        for (const auto& divisor: {std::optional<unsigned>(32u), std::optional<unsigned>(128u), std::optional<unsigned>{}}) {
            auto config = local_configuration;
            config.local->initial_sweep_divisor = divisor;
            CoordinatedAccuracyController controlled(config);
            const auto result = controlled.step(inaccurate, fixed_request);
            ARIADNE_TESTING_PROVE(result.time_step() == h);
            ARIADNE_TESTING_EXPECT_EQUAL(controlled.last_attempt().rejected_steps.size(), 1u);
            const auto& initial_proposal = controlled.last_attempt().rejected_steps.front().local->proposal;
            if (const auto baseline = baseline_sweeper.absolute_sweep_threshold()) {
                auto expected = *baseline;
                if (divisor) {
                    const auto cap = (X(local_limit) / X(*divisor, dp)).lower_raw();
                    if (cap < expected) {
                        expected = cap;
                    }
                }
                ARIADNE_TESTING_PROVE(initial_proposal.absolute_sweep_threshold.value() == expected);
                ARIADNE_TESTING_PROVE(controlled.last_attempt().local->proposal.absolute_sweep_threshold.value() ==
                                      (X(expected) * X(0.5_x, dp)).lower_raw());
            }
            ARIADNE_TESTING_PROVE(controlled.last_attempt().local->endpoint.front() <= local_limit);
        }
        // Recovery uses accepted evidence, not the rejected candidate.
        // The injected radius is exactly 3/2 of the proposed tolerance.
        auto recovery_config = local_configuration;
        recovery_config.local->recover = true;
        CoordinatedAccuracyController recovery(recovery_config);
        const auto check_recovery_step = [&](CoordinatedAccuracyController& controller, double tolerance,
                                             std::size_t rejected) {
            const auto result = controller.step(inaccurate, fixed_request);
            ARIADNE_TESTING_PROVE(result.time_step() == h);
            ARIADNE_TESTING_PROVE(controller.last_attempt().accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(controller.last_attempt().rejected_steps.size(), rejected);
            ARIADNE_TESTING_PROVE(controller.local_suggestion()->step_maximum_error.value() == ExactDouble(tolerance));
            ARIADNE_TESTING_PROVE(controller.last_attempt().local->reaches.front().front() <= local_limit);
            ARIADNE_TESTING_PROVE(controller.last_attempt().local->endpoint.front() <= local_limit);
        };
        check_recovery_step(recovery, 0.001953125, 1u);
        check_recovery_step(recovery, 0.001953125, 0u);
        auto recovery_fork = recovery;
        check_recovery_step(recovery, 0.00244140625, 0u);
        // 15/16 of the local allowance: no further recovery.
        check_recovery_step(recovery, 0.00244140625, 0u);
        ARIADNE_TESTING_PROVE(recovery_fork.local_suggestion()->step_maximum_error.value() == ExactDouble(0.001953125));
        check_recovery_step(recovery_fork, 0.00244140625, 0u);
        recovery.reset_history();
        check_recovery_step(recovery, 0.001953125, 1u);
        auto invalid = local_configuration;
        invalid.local->initial_sweep_divisor = 0u;
        ARIADNE_TESTING_EXPECT_EXCEPTION((void)CoordinatedAccuracyController(invalid));
        invalid = recovery_config;
        invalid.local->predict = false;
        ARIADNE_TESTING_EXPECT_EXCEPTION((void)CoordinatedAccuracyController(invalid));
    }

    //! \brief Exercise all three accuracy limits on the actual native Taylor solvers.
    //! \details x'=y^2,y'=0. The carried degree-two policy forces a cubic
    //! reach tail (time times y squared), whereas the endpoint can retain
    //! the quadratic term. A shared inherited remainder is larger than
    //! either fresh budget and must not be charged as new scalar error.
    void test_coordinated_native_solvers() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const FloatDP local_limit(0.0000152587890625_x, dp);
        const FloatDP reach_limit(0.001953125_x, dp), endpoint_limit(0.0009765625_x, dp);
        const FloatDP native_threshold(0.000244140625_x, dp);
        const FloatDP carried_threshold(0.00000095367431640625_x, dp);
        const StepSizeType h(0.0625_x), start(2u);
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        polynomial.set_properties(GradedPolicySweeper<FloatDP>(dp, 2u, GradedSweepMode::Threshold, carried_threshold));
        const SymbolicTaylorState carried(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {
            sqr(y), EffectiveScalarMultivariateFunction::constant(2u, 0)};
        const StepMaximumError native_error(0.0009765625);
        const Sweeper<FloatDP> native = GradedPolicySweeper<FloatDP>(dp, 8u, GradedSweepMode::Threshold, native_threshold);
        TaylorPicardIntegrator picard(native_error, native, lipschitz_tolerance = 0.5_x,
                                      minimum_temporal_order = 0, maximum_temporal_order = 16);
        GradedTaylorPicardIntegrator graded_picard(native_error, Order(8u), StepSweepThreshold(0.000244140625));
        TaylorSeriesIntegrator series(native_error, native, lipschitz_tolerance = 0.5_x, Order(8u));
        TaylorSeriesBounderIntegrator bounder(native_error, native, lipschitz_tolerance = 0.5_x, Order(8u));
        GradedTaylorSeriesIntegrator graded_series(native_error, native);
        const std::vector<IntegratorBase*> solvers{&picard, &graded_picard, &series, &bounder, &graded_series};
        const CoordinatedAccuracyTargets targets{
            std::vector<FloatDP>{   reach_limit,    reach_limit},
            std::vector<FloatDP>{endpoint_limit, endpoint_limit}
        };
        const CoordinatedAccuracyConfiguration configuration{
            targets, 2u, true, CoordinatedDurationConfiguration{h, 2u},
            CoordinatedLocalAccuracyConfiguration{local_limit, 2u, true}
        };

        // Cross-check each certificate with the independently inspected
        // native radius and directed-rounding allocation. Check every slab,
        // not an aggregate radius or the final endpoint alone.
        const auto check_record = [&](const CompositionAccuracyRecord& record,
                                      const std::vector<FloatDP>& radii, const FloatDP& budget) {
            ARIADNE_TESTING_EXPECT_EQUAL(radii.size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors.size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(record.allocation.total_targets.size(), 2u);
            bool positive_horner = false;
            for (SizeType i = 0u; i != 2u; ++i) {
                const auto local_radius = radii.at(i);
                const auto horner = record.composition.attempts.at(i).back().raw();
                ARIADNE_TESTING_PROVE(local_radius <= local_limit);
                ARIADNE_TESTING_PROVE(record.allocation.local_errors.at(i) == local_radius);
                ARIADNE_TESTING_PROVE(record.allocation.total_targets.at(i) == budget);
                ARIADNE_TESTING_PROVE(record.allocation.horner_targets.at(i) == (X(budget) - X(local_radius)).lower_raw());
                ARIADNE_TESTING_PROVE(horner <= record.allocation.horner_targets.at(i));
                ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(i) == (X(local_radius) + X(horner)).upper_raw());
                ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(i) <= budget);
                if (horner > zero) {
                    positive_horner = true;
                }
            }
            return positive_horner;
        };
        const auto check_attempt = [&](const CoordinatedAccuracyController& controller,
                                       const ValidatedIntegrationStep& step) {
            const auto& attempt = controller.last_attempt();
            ARIADNE_TESTING_PROVE(attempt.accepted);
            ARIADNE_TESTING_PROVE(attempt.local_duration.value() == step.time_step());
            const auto& local = attempt.local.value();
            ARIADNE_TESTING_EXPECT_EQUAL(local.reaches.size(), step.reach_models().size());
            ARIADNE_TESTING_EXPECT_EQUAL(attempt.record.reaches.size(), local.reaches.size());
            bool reach_horner = false;
            for (std::size_t k = 0u; k != local.reaches.size(); ++k) {
                if (check_record(attempt.record.reaches.at(k), local.reaches.at(k), reach_limit)) {
                    reach_horner = true;
                }
            }
            (void)check_record(attempt.record.endpoint.value(), local.endpoint, endpoint_limit);
            ARIADNE_TESTING_PROVE(FloatDP(local.proposal.step_maximum_error.value(), dp) <= local_limit);
            ARIADNE_TESTING_PROVE(local.proposal.absolute_sweep_threshold.value() < native_threshold);
            ARIADNE_TESTING_PROVE(controller.local_suggestion().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(), 2u);
            return reach_horner;
        };

        // Analytic samples from the original centre with either extreme
        // of the shared inherited generator: (r+t*r^2,r) for r=+/-1/32.
        const auto check_section = [&](const SymbolicTaylorState& section, const StepSizeType& elapsed) {
            const auto value = section(Vector<X>(2u, X(zero)));
            for (const auto& r: {neg(radius), radius}) {
                const X exact_x = X(r) + X(elapsed, dp) * sqr(X(r));
                ARIADNE_TESTING_PROVE(value[0u].lower_raw() <= exact_x.lower_raw());
                ARIADNE_TESTING_PROVE(value[0u].upper_raw() >= exact_x.upper_raw());
                ARIADNE_TESTING_PROVE(value[1u].lower_raw() <= r);
                ARIADNE_TESTING_PROVE(value[1u].upper_raw() >= r);
            }
            ARIADNE_TESTING_PROVE(section.domain() == carried.domain());
        };

        for (auto* solver: solvers) {
            solver->set_remainder_policy(carried.remainder_policy());
            const auto baseline = solver->local_accuracy_settings().value();
            CoordinatedAccuracyController controller(configuration);
            const ValidatedIntegrationRequest fixed_request(field, carried, h, bound, start);
            const auto first = controller.step(*solver, fixed_request);
            ARIADNE_TESTING_PROVE(first.time_step() == h);
            ARIADNE_TESTING_PROVE(first.initial_time() == start);
            ARIADNE_TESTING_PROVE(check_attempt(controller, first));
            const auto* symbolic = first.symbolic_continuation();
            ARIADNE_TESTING_PROVE(symbolic != nullptr);
            if (symbolic == nullptr) {
                continue;
            }
            check_section(symbolic->reach_section(start + hlf(h)), hlf(h));
            check_section(symbolic->evolve_model(), h);
            ARIADNE_TESTING_PROVE(symbolic->evolve_model().properties().hard_degree_cap().value() == DegreeType{2u});
            ARIADNE_TESTING_PROVE(symbolic->evolve_model().properties().absolute_sweep_threshold().value() == carried_threshold);

            // Continue from the native symbolic endpoint, not a boxed restart.
            const ValidatedIntegrationRequest adaptive_request(field, symbolic->evolve_model(), suggest(h), first.final_time());
            const auto second = controller.step(*solver, adaptive_request);
            ARIADNE_TESTING_PROVE(second.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_PROVE(second.time_step() <= h);
            ARIADNE_TESTING_PROVE(second.initial_time() == first.final_time());
            (void)check_attempt(controller, second);
            const auto* next = second.symbolic_continuation();
            ARIADNE_TESTING_PROVE(next != nullptr);
            if (next != nullptr) {
                check_section(next->reach_section(second.initial_time() + hlf(second.time_step())),
                              h + hlf(second.time_step()));
                check_section(next->evolve_model(), h + second.time_step());
            }
            ARIADNE_TESTING_PROVE(solver->local_accuracy_settings()->step_maximum_error.value() == baseline.step_maximum_error.value());
            ARIADNE_TESTING_PROVE(solver->local_accuracy_settings()->sweeper.absolute_sweep_threshold().value() == native_threshold);
            ARIADNE_TESTING_PROVE(solver->local_accuracy_settings()->sweeper.hard_degree_cap().value() == DegreeType{8u});
            ARIADNE_TESTING_PROVE(fixed_request.time_step() == h);
            ARIADNE_TESTING_PROVE(adaptive_request.time_step() == h);
        }
    }

    //! \brief Separate residual allowances drive proposals, including the reach minimum.
    //! \brief Nonfinite certificates and mismatched affine geometry are rejected at allocation.
    void test_allocation_contract_violations() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ExactBoxType domain{
            {-1, 1}
        };
        auto patch = P::identity(domain, sweeper);
        patch.model(0u).set_error(P::ErrorType(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      allocate_composition_accuracy(patch, std::vector<FloatDP>{FloatDP(1u, dp)}));
        const Matrix<X> output(2u, 2u, X(1u, dp));
        AffineCompositionAccuracyRecord record;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      allocate_affine_composition_accuracy(
                                          output, patch, {FloatDP(1u, dp), FloatDP(1u, dp)}, record));
        // A non-finite native local error is rejected at affine allocation.
        auto inf_patch = P::identity(domain, sweeper);
        inf_patch.model(0u).set_error(P::ErrorType(FloatDP::inf(dp)));
        const Matrix<X> unit(1u, 1u, X(1u, dp));
        AffineCompositionAccuracyRecord inf_record;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      allocate_affine_composition_accuracy(
                                          unit, inf_patch, {FloatDP(1u, dp)}, inf_record));
        // A non-finite accuracy matrix entry is rejected.
        auto good = P::identity(domain, sweeper);
        const FloatDP one(1u, dp), zero(0u, dp);
        const Matrix<X> no_rows(0u, 1u, X(zero));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, allocate_affine_composition_accuracy(no_rows, good, {}, record),
            "Invalid affine accuracy output dimensions");
        const Matrix<X> bad_entry(1u, 1u, X(FloatDP::inf(dp)));
        AffineCompositionAccuracyRecord bad_record;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      allocate_affine_composition_accuracy(
                                          bad_entry, good, {FloatDP(1u, dp)}, bad_record));
        const Matrix<X> unbounded_above(1u, 1u, X(zero, FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, allocate_affine_composition_accuracy(unbounded_above, good, {one}, bad_record),
            "Invalid affine accuracy matrix entry");
        // An overflowing accuracy row norm is rejected.
        const ExactBoxType domain2{
            {-1, 1},
            {-1, 1}
        };
        auto good2 = P::identity(domain2, sweeper);
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const Matrix<X> huge_row(1u, 2u, X(FloatDP(dbl_max, dp)));
        AffineCompositionAccuracyRecord huge_record;
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      allocate_affine_composition_accuracy(
                                          huge_row, good2, {FloatDP(1u, dp)}, huge_record));
        // A throwing composition candidate is rethrown, with or without a failed output index.
        auto throw_plain = [](const std::vector<FloatDP>&, auto&) -> int {
            throw std::runtime_error("boom");
        };
        AffineCompositionAccuracyRecord plain_record;
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
                                      certify_allocated_affine_composition(
                                          unit, good, {FloatDP(1u, dp)}, plain_record, throw_plain));
        auto throw_indexed = [](const std::vector<FloatDP>&, auto& report) -> int {
            report.local.failed_output = 0u;
            throw std::runtime_error("boom");
        };
        AffineCompositionAccuracyRecord indexed_record;
        ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                                      certify_allocated_affine_composition(
                                          unit, good, {FloatDP(1u, dp)}, indexed_record, throw_indexed));
        // A candidate that skips the physical certificate is rejected.
        auto skip_certificate = [](const std::vector<FloatDP>&, auto&) -> int { return 0; };
        AffineCompositionAccuracyRecord skip_record;
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                                      certify_allocated_affine_composition(
                                          unit, good, {FloatDP(1u, dp)}, skip_record, skip_certificate));

        // A claimed physical certificate still needs one finite in-budget total per row.
        const auto report_totals = [&](const std::vector<FloatDP>& totals) {
            return certify_allocated_affine_composition(unit, good, {one}, record,
                                                        [&](const auto&, auto& report) {
                                                            report.physical_certified = true;
                                                            report.physical_total_error = totals;
                                                            return 7;
                                                        });
        };
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::logic_error, report_totals({}), "Incomplete affine physical accuracy certificate");
        for (const auto& invalid_total: {FloatDP(2u, dp), FloatDP::inf(dp)}) {
            ARIADNE_TESTING_EXPECT_THROWS_PAYLOAD(
                CompositionAccuracyExceeded, report_totals({invalid_total}),
                [](const CompositionAccuracyExceeded& failure) {
                    return failure.reason() == CompositionAccuracyFailure::PhysicalError &&
                           failure.coordinates() == CompositionAccuracyCoordinates::Physical && failure.output() == 0u;
                },
                true);
            ARIADNE_TESTING_PROVE(!record.accepted);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(report_totals({one}), 7);
        ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
        record.composition.physical_total_error.clear();
        ARIADNE_TESTING_PROVE(!composition_certificate(record).complete());
        record.composition.physical_certified = false;
        ARIADNE_TESTING_PROVE(!composition_certificate(record).accepted);
    }

    //! \brief Ordinary allocated composition rejects domain mismatch and over-budget certificates.
    void test_allocated_composition_contract_violations() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType d1{
            {-1, 1}
        };
        const BoxDomainType d2{
            {-2, 2}
        };
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(dp, 4u, GradedSweepMode::Threshold,
                                                                     FloatDP(0.0625_x, dp));
        auto outer = P::identity(d1, graded);
        outer.model(0u).set_error(P::ErrorType(FloatDP(1u, dp)));
        // A domain mismatch in the inner map is rethrown.
        const auto inner_wrong = P::identity(d2, sweeper);
        CompositionAccuracyRecord rec;
        ARIADNE_TESTING_EXPECT_EXCEPTION(
            compose_with_allocated_accuracy(outer, inner_wrong, {FloatDP(1u, dp)}, rec));
        // A certified error above the total budget is rejected.
        auto inner = P::constant(d1, Vector<X>(1u, X(0u, dp)), graded);
        inner.model(0u).set_error(P::ErrorType(FloatDP(1u, dp)));
        CompositionAccuracyRecord rec2;
        ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                                      compose_with_allocated_accuracy(outer, inner,
                                                                      {FloatDP(0.0625_x, dp)}, rec2));
    }

    //! \brief Invalid coordinated controller configurations are rejected up front.
    void test_coordinated_controller_configuration_contract() {
        using namespace IntegrationDetail;
        // Retries require a target and a limit of at most 16.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      CoordinatedAccuracyController(
                                          CoordinatedAccuracyConfiguration{{}, 17u, false, std::nullopt}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      CoordinatedAccuracyController(
                                          CoordinatedAccuracyConfiguration{{}, 1u, false, std::nullopt}));
        // Threshold prediction requires a reach or endpoint target.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      CoordinatedAccuracyController(
                                          CoordinatedAccuracyConfiguration{{}, 0u, true, std::nullopt}));
        // Affine scalar prediction requires local accuracy prediction.
        const CoordinatedLocalAccuracyConfiguration no_predict{FloatDP(0.0009765625_x, dp), 2u, false};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      CoordinatedAccuracyController(
                                          CoordinatedAccuracyConfiguration{
                                              {}, 0u, false, std::nullopt, no_predict, false, true}));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument,
            CoordinatedAccuracyController(CoordinatedAccuracyConfiguration{
                {}, 0u, false, std::nullopt, std::nullopt, false, true}),
            "Affine scalar prediction requires local accuracy prediction");
        // Duration proposals require a positive remaining duration.
        const CoordinatedAccuracyController controller(CoordinatedAccuracyConfiguration{});
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      controller.propose_maximum_duration(StepSizeType(0u)));
        // Frames with different carried thresholds are not the same context.
        const Matrix<FloatDP> id(1u, 1u, FloatDP(1u, dp));
        const ExactBoxType dom{
            {-1, 1}
        };
        const AffinePredictionFrame base{AffinePreconditioningStrategy::TRANSLATE, id, dom, 0u,
                                         FloatDP(0.5_x, dp), false, false};
        const AffinePredictionFrame other_threshold{AffinePreconditioningStrategy::TRANSLATE, id, dom, 0u,
                                                    FloatDP(0.25_x, dp), false, false};
        const AffinePredictionFrame same{AffinePreconditioningStrategy::TRANSLATE, id, dom, 0u,
                                         FloatDP(0.5_x, dp), false, false};
        ARIADNE_TESTING_PROVE(base.same_context(same));
        ARIADNE_TESTING_PROVE(!base.same_context(other_threshold));
        auto no_threshold = base;
        no_threshold.carried_threshold.reset();
        ARIADNE_TESTING_PROVE(no_threshold.same_context(no_threshold));
        ARIADNE_TESTING_PROVE(!base.same_context(no_threshold));

        // A higher-precision Taylor patch is not a native double-precision frame.
        const auto higher_precision = ValidatedVectorMultivariateTaylorFunctionModelMP::identity(
            dom, TrivialSweeper<FloatMP>(MultiplePrecision(128u)));
        const PreconditionedState unsupported(Vector<FloatDP>(1u, FloatDP(0u, dp)), id, dom,
                                              ValidatedVectorMultivariateFunctionPatch(higher_precision));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, AffinePredictionFrame::from(AffinePreconditioningStrategy::TRANSLATE, unsupported),
            "Affine prediction requires a native Taylor frame");
    }

    //! \brief Predict native thresholds from independent accepted scalar certificates.
    //! \brief Local tolerance proposals, retuning and recovery stay in native arithmetic.
    void test_native_mp_coordinated_local_proposal() {
        using namespace IntegrationDetail;
        using Proposal = TypedNativeLocalAccuracyProposal<FloatMP>;
        using Evidence = TypedCoordinatedLocalAccuracyEvidence<FloatMP>;
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision);
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const auto radius = [&](unsigned multiplier) {
                return FloatMP(exact_tiny * Dyadic(multiplier), precision);
            };
            const FloatMP tiny = radius(1u);
            const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                {std::vector<FloatMP>{radius(8u)}, std::vector<FloatMP>{zero}}, 2u, true,
                std::nullopt, TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{
                    radius(16u), 2u, true, 2u, true}};
            const Proposal baseline{radius(12u), radius(8u), std::nullopt};
            const std::optional<Proposal> no_history;
            const auto first = initial_native_local_accuracy(configuration, baseline, no_history, false, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(*first.step_maximum_error, radius(4u));
            ARIADNE_TESTING_EXPECT_EQUAL(*first.absolute_sweep_threshold, radius(2u));
            const auto tighter = tighten_native_local_accuracy(first, precision);
            ARIADNE_TESTING_REQUIRE(tighter.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(*tighter->step_maximum_error, radius(2u));
            ARIADNE_TESTING_EXPECT_EQUAL(*tighter->absolute_sweep_threshold, tiny);
            const auto unchanged = initial_native_local_accuracy(configuration, baseline, tighter, false, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(*unchanged.step_maximum_error, radius(2u));
            const auto recovered = initial_native_local_accuracy(configuration, baseline, tighter, true, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(*recovered.step_maximum_error, FloatMP(hlf(exact_tiny * Dyadic(5u)), precision));
            ARIADNE_TESTING_EXPECT_EQUAL(*recovered.absolute_sweep_threshold, FloatMP(hlf(hlf(exact_tiny * Dyadic(5u))), precision));
            ARIADNE_TESTING_EXPECT_EQUAL(recovered.step_maximum_error->precision(), precision);
            ARIADNE_TESTING_PROVE(*recovered.step_maximum_error > zero);
            const Proposal ordinary{radius(12u), std::nullopt, radius(8u)};
            const auto ordinary_trial = initial_native_local_accuracy(configuration, ordinary, no_history, false, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(*ordinary_trial.ordinary_sweep_budget, radius(2u));
            ARIADNE_TESTING_PROVE(!ordinary_trial.absolute_sweep_threshold);
            const Proposal exhausted{std::nullopt, zero, std::nullopt};
            ARIADNE_TESTING_PROVE(!tighten_native_local_accuracy(exhausted, precision));
            std::optional<Evidence> local{Evidence{first, {{tiny}}, {radius(2u)}}};
            certify_native_local_accuracy(radius(4u), *local);
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded, certify_native_local_accuracy(tiny, *local));
            TypedCoordinatedAccuracyStepRecord<FloatMP> record;
            auto& branch = record.reaches.emplace_back();
            branch.allocation.total_targets = {radius(4u)};
            branch.certified_scalar_errors = {radius(3u)};
            branch.accepted = true;
            const std::optional<TypedCoordinatedAffineAccuracyStepRecord<FloatMP>> affine;
            ARIADNE_TESTING_PROVE(native_local_recovery_margin(local, record, affine, false, radius(4u)));
            ARIADNE_TESTING_PROVE(!native_local_recovery_margin(local, record, affine, true, radius(4u)));
            branch.certified_scalar_errors = {radius(4u)};
            ARIADNE_TESTING_PROVE(!native_local_recovery_margin(local, record, affine, false, radius(4u)));
            branch.accepted = false;
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                native_local_recovery_margin(local, record, affine, false, radius(4u)));
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            const Proposal wrong{FloatMP(1u, other), std::nullopt, std::nullopt};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                initial_native_local_accuracy(configuration, wrong, no_history, false, precision));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, tighten_native_local_accuracy(wrong, precision));
        }
    }

    //! \brief Retain native history and rejected evidence across bounded retries.
    void test_native_mp_coordinated_retry_history() {
        using namespace IntegrationDetail;
        using Proposal = TypedNativeLocalAccuracyProposal<FloatMP>;
        using Evidence = TypedCoordinatedLocalAccuracyEvidence<FloatMP>;
        using Report = TypedCoordinatedAccuracyAttemptReport<FloatMP>;
        using History = TypedCoordinatedAccuracyHistory<FloatMP>;
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision);
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision), twice(exact_tiny * Dyadic(2u), precision);
            const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                {}, 1u, false, std::nullopt,
                TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{twice, 1u, true}};
            std::optional<Proposal> proposal{Proposal{twice, tiny, std::nullopt}};
            History history;
            history.local = proposal;
            history.local_recovery_margin = true;
            const auto snapshot = history;
            Report attempt;
            const StepSizeType full(0.5_x), half(0.25_x), floor(0.125_x);
            StepSizeType cap = full;
            unsigned retries = 0u, local_retries = 0u;
            const CompositionAccuracyExceeded failure(CompositionAccuracyFailure::HornerError, 0u);
            const auto tighten = [&](const Proposal& prior) {
                return tighten_native_local_accuracy(prior, precision);
            };
            const auto reject = [&](const StepSizeType& duration, const StepSizeType& next,
                                    const CompositionAccuracyExceeded& reason, CoordinatedAccuracyRetry retry) {
                attempt.archive_rejection(duration, next, reason, retry);
                attempt.clear_completion_evidence();
            };
            const auto prepare = [&](const FloatMP& radius) {
                attempt.local_duration = cap;
                attempt.local.emplace(Evidence{*proposal, {{radius}}, {radius}});
            };
            prepare(tiny);
            ARIADNE_TESTING_PROVE(retry_coordinated_accuracy(configuration, attempt, failure, cap,
                floor, 0u, retries, local_retries, proposal, tighten, reject));
            ARIADNE_TESTING_EXPECT_EQUAL(cap, full);
            ARIADNE_TESTING_EXPECT_EQUAL(*proposal->step_maximum_error, tiny);
            ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
            ARIADNE_TESTING_PROVE(attempt.rejected_steps[0u].retry == CoordinatedAccuracyRetry::LocalRetuning);
            ARIADNE_TESTING_REQUIRE(attempt.rejected_steps[0u].local);
            ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].local->endpoint[0u], tiny);
            ARIADNE_TESTING_PROVE(!attempt.local && !attempt.local_duration);
            prepare(zero);
            ARIADNE_TESTING_PROVE(!retry_coordinated_accuracy(configuration, attempt, failure, cap,
                floor, 0u, retries, local_retries, proposal, tighten, reject));
            ARIADNE_TESTING_PROVE(retry_coordinated_accuracy(configuration, attempt, failure, cap,
                floor, 1u, retries, local_retries, proposal, tighten, reject));
            ARIADNE_TESTING_EXPECT_EQUAL(cap, half);
            ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 2u);
            ARIADNE_TESTING_PROVE(attempt.rejected_steps[1u].retry == CoordinatedAccuracyRetry::ShorterDuration);
            prepare(tiny);
            ARIADNE_TESTING_PROVE(!retry_coordinated_accuracy(configuration, attempt, failure, cap,
                floor, 1u, retries, local_retries, proposal, tighten, reject));
            ARIADNE_TESTING_EXPECT_EQUAL(retries, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(local_retries, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(*history.local->step_maximum_error, twice);
            history.clear_native_predictions();
            ARIADNE_TESTING_PROVE(!history.local && !history.local_recovery_margin);
            ARIADNE_TESTING_EXPECT_EQUAL(*snapshot.local->step_maximum_error, twice);
            ARIADNE_TESTING_EXPECT_EQUAL(snapshot.local->step_maximum_error->precision(), precision);
        }
    }

    void test_native_mp_coordinated_threshold_prediction() {
        using namespace IntegrationDetail;
        using E = FloatError<FloatMP::PrecisionType>;
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), cap(1u, precision);
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision);
            const FloatMP twice = add(up, tiny, tiny);
            const FloatMP four = add(up, twice, twice);
            const auto evidence = [&](const FloatMP& allowance, const FloatMP& error,
                                      const std::vector<FloatMP>& thresholds) {
                TypedCompositionAccuracyRecord<FloatMP> entry;
                entry.allocation.total_targets = {allowance};
                entry.allocation.local_errors = {zero};
                entry.allocation.horner_targets = {allowance};
                entry.certified_scalar_errors = {error};
                entry.accepted = true;
                entry.composition.thresholds = {thresholds};
                entry.composition.attempts = {std::vector<E>(thresholds.size(), E(error))};
                return entry;
            };
            ARIADNE_TESTING_PROVE(tiny > zero);
            const auto exact = evidence(four, zero, {tiny});
            const auto constrained = evidence(tiny, tiny, {twice, zero});
            const auto baseline = evidence(four, zero, {cap});
            TypedCoordinatedAccuracyStepRecord<FloatMP> step;
            step.reaches = {baseline, exact, constrained};
            step.endpoint = exact;
            const auto next = predict_coordinated_thresholds(step, cap);
            ARIADNE_TESTING_EXPECT_EQUAL(next.reach[0u], tiny);
            ARIADNE_TESTING_EXPECT_EQUAL(next.endpoint[0u], twice);
            ARIADNE_TESTING_EXPECT_EQUAL(next.endpoint[0u].precision(), precision);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            auto invalid = exact;
            invalid.composition.thresholds = {{FloatMP(0u, other)}};
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(invalid, cap));
            invalid = exact;
            invalid.certified_scalar_errors = {FloatMP(0u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(invalid, cap));
            invalid = exact;
            invalid.accepted = false;
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(invalid, cap));
            const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                {std::vector<FloatMP>{tiny}, std::vector<FloatMP>{zero}},
                2u, true, std::nullopt,
                TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{tiny, 2u, true, 1024u, true}};
            validate_coordinated_accuracy_precision(configuration, precision);
            auto bad = configuration;
            bad.targets.endpoint = std::vector<FloatMP>{FloatMP(0u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                validate_coordinated_accuracy_precision(bad, precision));
            bad = configuration;
            bad.local->maximum_error = zero;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                validate_coordinated_accuracy_precision(bad, precision));
            bad = configuration;
            bad.local = TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{FloatMP(1u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                validate_coordinated_accuracy_precision(bad, precision));
        }
    }

    void test_coordinated_threshold_prediction() {
        using namespace IntegrationDetail;
        using E = FloatError<FloatDP::PrecisionType>;
        const FloatDP zero(0u, dp), cap(1u, dp), half(0.5_x, dp), quarter(0.25_x, dp);
        const FloatDP eighth(0.125_x, dp), sixteenth(0.0625_x, dp);
        const auto evidence = [&](const FloatDP& allowance, const FloatDP& error,
                                  const std::vector<FloatDP>& thresholds) {
            CompositionAccuracyRecord entry;
            entry.allocation.total_targets = {allowance};
            entry.allocation.local_errors = {zero};
            entry.allocation.horner_targets = {allowance};
            entry.certified_scalar_errors = {error};
            entry.accepted = true;
            entry.composition.thresholds = {thresholds};
            entry.composition.attempts = {std::vector<E>(thresholds.size(), E(error))};
            return entry;
        };
        // At the carried cap the ordinary start is retained. For the same
        // accepted threshold/error, a smaller residual forces a smaller proposal.
        const auto ordinary = evidence(half, eighth, {cap});
        const auto loose = evidence(half, sixteenth, {quarter});
        const auto restrictive = evidence(eighth, eighth, {quarter});
        ARIADNE_TESTING_PROVE(predict_composition_thresholds(ordinary, cap).at(0u) == zero);
        ARIADNE_TESTING_PROVE(predict_composition_thresholds(loose, cap).at(0u) == half);
        const auto proposal = predict_composition_thresholds(restrictive, cap).at(0u);
        ARIADNE_TESTING_PROVE(proposal > eighth && proposal < quarter);
        // A zero accepted Horner radius permits bounded growth.
        const auto exact = evidence(half, zero, {eighth});
        ARIADNE_TESTING_PROVE(predict_composition_thresholds(exact, cap).at(0u) == quarter);
        const auto fallback = evidence(eighth, eighth, {cap, quarter, zero});
        ARIADNE_TESTING_PROVE(predict_composition_thresholds(fallback, cap).at(0u) == eighth);
        // A degree-only history has no positive threshold to halve.
        const auto degree_only = evidence(half, zero, {zero});
        ARIADNE_TESTING_EXPECT_EQUAL(predict_composition_thresholds(degree_only, cap).at(0u), zero);
        // Growth back to the carried cap selects the ordinary start sentinel.
        const auto reaches_cap = evidence(half, zero, {half});
        ARIADNE_TESTING_EXPECT_EQUAL(predict_composition_thresholds(reaches_cap, cap).at(0u), zero);

        // Validate the two independent histories, including alignment within a row.
        auto missing_attempts = exact.composition;
        missing_attempts.attempts.clear();
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::logic_error, predict_horner_thresholds({half}, missing_attempts, cap),
            "incomplete composition accuracy evidence");
        auto missing_thresholds = exact.composition;
        missing_thresholds.thresholds.clear();
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::logic_error, predict_horner_thresholds({half}, missing_thresholds, cap),
            "incomplete composition accuracy evidence");
        auto unmatched_attempt = exact.composition;
        unmatched_attempt.attempts[0u].push_back(E(zero));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::logic_error, predict_horner_thresholds({half}, unmatched_attempt, cap),
            "Incomplete scalar threshold history");

        auto partial = exact;
        partial.accepted = false;
        ARIADNE_TESTING_EXPECT_EXCEPTION(predict_composition_thresholds(partial, cap));
        partial.accepted = true;
        partial.certified_scalar_errors[0u] = cap;
        ARIADNE_TESTING_EXPECT_EXCEPTION(predict_composition_thresholds(partial, cap));
        CoordinatedAccuracyStepRecord accepted;
        // A later slab using the ordinary start must retain the tighter positive proposal.
        accepted.reaches = {ordinary, loose, restrictive, ordinary};
        accepted.endpoint = fallback;
        const auto next = predict_coordinated_thresholds(accepted, cap);
        ARIADNE_TESTING_PROVE(next.reach.at(0u) == proposal);
        ARIADNE_TESTING_PROVE(next.endpoint.at(0u) == eighth);
        accepted.reaches.clear();
        ARIADNE_TESTING_PROVE(predict_coordinated_thresholds(accepted, cap).reach.empty());
        accepted.endpoint->composition.failed_output = 0u;
        ARIADNE_TESTING_EXPECT_EXCEPTION(predict_coordinated_thresholds(accepted, cap));

        // An empty scalar threshold history is rejected.
        auto empty_history = exact;
        empty_history.composition.thresholds = {{}};
        empty_history.composition.attempts = {{}};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(empty_history, cap));
        // A certified error above the allowance is rejected.
        auto over_budget = exact;
        over_budget.allocation.total_targets = {eighth};
        over_budget.allocation.horner_targets = {eighth};
        over_budget.certified_scalar_errors = {cap};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(over_budget, cap));
        // A Horner error above its own allowance is rejected even when the
        // physical row totals are certified.
        auto horner_over = exact;
        horner_over.allocation.total_targets = {cap};
        horner_over.certified_scalar_errors = {cap};
        horner_over.allocation.horner_targets = {eighth};
        horner_over.composition.attempts = {std::vector<E>(1u, E(cap))};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(horner_over, cap));
        // A non-finite Horner error is rejected.
        auto horner_nonfinite = exact;
        horner_nonfinite.allocation.horner_targets = {half};
        horner_nonfinite.composition.attempts = {std::vector<E>(1u, E(FloatDP::inf(dp)))};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_composition_thresholds(horner_nonfinite, cap));
        // A denormal allowance rounds the scaled goal to zero, clamping the
        // growth factor to one half.
        const FloatDP denorm(ExactDouble(std::numeric_limits<double>::denorm_min()), dp);
        const auto denormal = evidence(denorm, denorm, {quarter});
        ARIADNE_TESTING_PROVE(predict_composition_thresholds(denormal, cap).at(0u) > zero);
        ARIADNE_TESTING_PROVE(predict_composition_thresholds(denormal, cap).at(0u) <= eighth);
        // Reach slabs with different output counts cannot be merged.
        auto wide = exact;
        wide.allocation.total_targets = {half, half};
        wide.allocation.local_errors = {zero, zero};
        wide.allocation.horner_targets = {half, half};
        wide.certified_scalar_errors = {eighth, eighth};
        wide.composition.thresholds = {{cap}, {cap}};
        wide.composition.attempts = {{E(eighth)}, {E(eighth)}};
        CoordinatedAccuracyStepRecord mixed;
        mixed.reaches = {exact, wide};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, predict_coordinated_thresholds(mixed, cap));

        // A physical row certificate can have a different size and
        // allowance from the native Horner columns. Predict only columns.
        AffineCompositionAccuracyRecord affine;
        affine.accepted = true;
        affine.physical_targets = {half, half};
        affine.native_local_errors = {zero};
        affine.native_horner_targets = {eighth};
        affine.composition.physical_certified = true;
        affine.composition.physical_total_error = {quarter, quarter};
        affine.composition.local = restrictive.composition;
        const auto affine_evidence = composition_certificate(affine);
        ARIADNE_TESTING_PROVE(affine_evidence.complete());
        ARIADNE_TESTING_EXPECT_EQUAL(affine_evidence.physical_targets.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(affine_evidence.native_horner_targets.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(affine_evidence.native_local_errors.size(), 1u);
        auto affine_ordinary = affine;
        affine_ordinary.composition.local = ordinary.composition;
        CoordinatedAffineAccuracyStepRecord affine_step;
        affine_step.reaches = {affine, affine_ordinary};
        affine_step.endpoint = affine;
        const auto affine_next = predict_coordinated_thresholds(affine_step, cap);
        ARIADNE_TESTING_EXPECT_EQUAL(affine_next.reach.size(), 1u);
        ARIADNE_TESTING_PROVE(affine_next.reach.at(0u) == proposal && affine_next.endpoint.at(0u) == proposal);
        affine_step.endpoint->accepted = false;
        ARIADNE_TESTING_EXPECT_EXCEPTION(predict_coordinated_thresholds(affine_step, cap));
        affine_step.endpoint->accepted = true;
        affine_step.endpoint->composition.physical_total_error[1u] = cap;
        ARIADNE_TESTING_EXPECT_EXCEPTION(predict_coordinated_thresholds(affine_step, cap));
    }

    //! \brief Compose two exact local time slabs of the same flow, with overlap at their boundary.
    //! \details x'=1,y'=-1. Both slabs refer to the original initial state.
    //! A sequential restart at the second slab would shift the analytic value.
    void test_piecewise_composition() {
        const auto initial = initial_state();
        const auto sweeper = initial.properties();
        const StepSizeType start(0.5_x);
        const StepSizeType duration(0.125_x);
        const StepSizeType middle(0.0625_x);
        const ExactBoxType state_domain{
            {-1, 1},
            {-1, 1}
        };
        const P coordinates = P::identity(state_domain, sweeper);
        const P endpoint({coordinates[0u] + X(duration, dp), coordinates[1u] - X(duration, dp)});
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        for (const auto& times: {IntervalDomainType(StepSizeType(0u), middle),
                                 IntervalDomainType(middle, duration)}) {
            const P local_coordinates = P::identity(product(state_domain, times), sweeper);
            const auto time = local_coordinates[2u];
            const P patch({local_coordinates[0u] + time, local_coordinates[1u] - time});
            reaches.append(ValidatedVectorMultivariateFunctionPatch(patch));
        }
        const UpperBoxType reach_box = hull(UpperBoxType(reaches[0u].range()),
                                            UpperBoxType(reaches[1u].range()));
        const ValidatedVectorMultivariateFunctionPatch end_patch(endpoint);
        const ValidatedIntegrationStep local(duration, reach_box, UpperBoxType(end_patch.range()),
                                             {}, reaches, end_patch, start, 2u, false,
                                             ExactBoxType(0u), start);
        const auto propagated = compose_symbolic_flow_step(local, initial);
        ARIADNE_TESTING_EXPECT_EQUAL(propagated.reach_models().size(), 2u);
        ARIADNE_TESTING_EXPECT_EXCEPTION(propagated.reach_model());
        ARIADNE_TESTING_EXPECT_EQUAL(propagated.reach_time_offset(), start);
        ARIADNE_TESTING_PROVE(propagated.evolve_model().domain() == initial.domain());
        const auto boundary = propagated.reach_sections(start + middle);
        ARIADNE_TESTING_EXPECT_EQUAL(boundary.size(), 2u);
        const Vector<X> centre(2u, X(0u, dp));
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        for (const auto& section: boundary) {
            const auto value = section(centre);
            ARIADNE_TESTING_PROVE(value[0u].lower_raw() == FloatDP(0.03125_x, dp));
            ARIADNE_TESTING_PROVE(value[0u].upper_raw() == FloatDP(0.09375_x, dp));
            ARIADNE_TESTING_PROVE(section.symbolic_remainder().support(difference).raw() == FloatDP(0u, dp));
        }
        const auto late = propagated.reach_section(start + StepSizeType(0.09375_x))(centre);
        ARIADNE_TESTING_PROVE(late[0u].lower_raw() == FloatDP(0.0625_x, dp));
        ARIADNE_TESTING_PROVE(late[0u].upper_raw() == FloatDP(0.125_x, dp));
        const auto end = propagated.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() == FloatDP(0.09375_x, dp));
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() == FloatDP(0.15625_x, dp));
        ARIADNE_TESTING_PROVE(propagated.evolve_model().symbolic_remainder().support(difference).raw() == FloatDP(0u, dp));
        const auto common = propagated.materialize();
        ARIADNE_TESTING_EXPECT_EQUAL(common.reach_models().size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(common.reach_sections(start + middle).size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(common.final_time(), start + duration);
        ARIADNE_TESTING_EXPECT_EXCEPTION(propagated.reach_sections(start - middle));
    }

    //! \brief Certify independent reach slabs and an independent physical endpoint.
    //! \brief Physical row budgets, independent slab certificates and inherited transport.
    void test_coordinated_affine_composition() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), threshold(0.0009765625_x, dp);
        const FloatDP first_radius(0.015625_x, dp), second_radius(0.03125_x, dp);
        const FloatDP end_radius(0.00390625_x, dp);
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        polynomial.set_properties(GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold));
        const SymbolicTaylorState carried(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        Matrix<FloatDP> output = Matrix<FloatDP>::identity(2u, dp);
        output[0u][0u] = FloatDP(2u, dp);
        const Vector<FloatDP> offset({FloatDP(0.5_x, dp), zero});
        const PreconditionedState frame(offset, output, carried);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const ExactBoxType state_domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType start(0.5_x), duration(0.125_x), middle(0.0625_x);
        const P coordinates = P::identity(state_domain, exact);
        P endpoint({coordinates[0u] + X(duration, dp), coordinates[1u] - X(duration, dp)});
        endpoint.model(0u).set_error(P::ErrorType(end_radius));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        for (const auto& times: {IntervalDomainType(StepSizeType(0u), middle),
                                 IntervalDomainType(middle, duration)}) {
            const P local_coordinates = P::identity(product(state_domain, times), exact);
            const auto time = local_coordinates[2u];
            P patch({local_coordinates[0u] + time, local_coordinates[1u] - time});
            patch.model(0u).set_error(P::ErrorType(reaches.size() == 0u ? first_radius : second_radius));
            reaches.append(ValidatedVectorMultivariateFunctionPatch(patch));
        }
        const UpperBoxType reach_box = hull(UpperBoxType(reaches[0u].range()), UpperBoxType(reaches[1u].range()));
        const ValidatedVectorMultivariateFunctionPatch end_patch(endpoint);
        const ValidatedIntegrationStep local(duration, reach_box, UpperBoxType(end_patch.range()),
                                             {}, reaches, end_patch, start, 2u, false, ExactBoxType(0u), start);
        const CoordinatedAccuracyTargets targets{
            std::vector<FloatDP>{   FloatDP(0.0625_x, dp), zero},
            std::vector<FloatDP>{FloatDP(0.0078125_x, dp), zero}
        };
        CoordinatedAffineAccuracyStepRecord record;
        const auto result = CoordinatedSymbolicComposition::compose_affine(local, frame, targets, record);
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(record.endpoint.has_value() && record.endpoint->accepted);
        for (const auto& slab: record.reaches) {
            ARIADNE_TESTING_PROVE(slab.accepted && slab.composition.physical_certified);
            ARIADNE_TESTING_PROVE(slab.composition.physical_total_error[0u] <= slab.physical_targets[0u]);
            ARIADNE_TESTING_EXPECT_EQUAL(slab.composition.physical_total_error[1u], zero);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches[0u].mapped_local_errors[0u], second_radius);
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches[1u].mapped_local_errors[0u], FloatDP(0.0625_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches[0u].native_horner_targets[0u], FloatDP(0.0078125_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches[1u].native_horner_targets[0u], zero);
        ARIADNE_TESTING_EXPECT_EQUAL(record.endpoint->composition.physical_total_error[0u], FloatDP(0.0078125_x, dp));
        ARIADNE_TESTING_PROVE(record.endpoint->composition.transported[0u].upper_raw() >= second_radius);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == carried.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(result.final_time(), start + duration);
        const Vector<X> centre(2u, X(0u, dp));
        const auto sections = result.reach_sections(start + middle);
        ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 2u);
        for (const auto& section: sections) {
            const auto value = section(centre);
            ARIADNE_TESTING_PROVE(refines(X(0.09375_x, 0.15625_x, dp), value[0u]));
            ARIADNE_TESTING_PROVE(refines(X(-0.09375_x, -0.03125_x, dp), value[1u]));
        }
        const auto end = result.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(refines(X(0.21875_x, 0.28125_x, dp), end[0u]));
        ARIADNE_TESTING_PROVE(refines(X(-0.15625_x, -0.09375_x, dp), end[1u]));

        // The second slab passes the native-radius limit but fails the
        // physical limit. The independent endpoint is not attempted.
        bool rejected = false;
        try {
            (void)CoordinatedSymbolicComposition::compose_affine(local, frame,
                                                                 CoordinatedAccuracyTargets{
                                                                     std::vector<FloatDP>{second_radius, zero},
                                                                     targets.endpoint
            },
                                                                 record);
        } catch (const CompositionAccuracyExceeded& failure) {
            rejected = failure.reason() == CompositionAccuracyFailure::LocalError && failure.output() == 0u &&
                       failure.coordinates() == CompositionAccuracyCoordinates::Physical;
        }
        ARIADNE_TESTING_PROVE(rejected);
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(record.reaches[0u].accepted && !record.reaches[1u].accepted && !record.endpoint);
        ARIADNE_TESTING_PROVE(record.reaches[1u].composition.local.attempts.empty());
        ARIADNE_TESTING_PROVE(composition_certificate(record.reaches[0u]).complete());
        ARIADNE_TESTING_PROVE(!composition_certificate(record.reaches[1u]).complete());

        const auto endpoint_only = CoordinatedSymbolicComposition::compose_affine(local, frame,
                                                                                  CoordinatedAccuracyTargets{std::nullopt, targets.endpoint}, record);
        ARIADNE_TESTING_PROVE(record.reaches.empty() && record.endpoint->accepted);
        const auto uncontrolled = compose_affine_symbolic_flow_step(local, frame, AffineEndpointEvaluation::NATIVE_ENDPOINT);
        const auto old_value = uncontrolled.reach_section(start + middle)(centre);
        const auto new_value = endpoint_only.reach_section(start + middle)(centre);
        for (SizeType i = 0u; i != 2u; ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(old_value[i].lower_raw(), new_value[i].lower_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(old_value[i].upper_raw(), new_value[i].upper_raw());
        }

        // An exact local constant can still incur physical translation
        // error. The physical certificate must reject a zero total.
        const P constant({coordinates[0u] * X(0u, dp) + X(1u, dp),
                          coordinates[1u] * X(0u, dp)});
        const Matrix<X> identity(Matrix<FloatDP>::identity(2u, dp));
        const Vector<FloatDP> large_offset({FloatDP(9007199254740992.0_x, dp), zero});
        AffineCompositionAccuracyRecord arithmetic;
        bool arithmetic_failure = false;
        try {
            (void)compose_affine_with_allocated_accuracy(identity, large_offset, constant,
                                                         carried, carried.remainder_policy(), std::vector<FloatDP>{zero, zero}, arithmetic);
        } catch (const CompositionAccuracyExceeded& failure) {
            arithmetic_failure = failure.reason() == CompositionAccuracyFailure::PhysicalError && failure.output() == 0u &&
                                 failure.coordinates() == CompositionAccuracyCoordinates::Physical;
        }
        ARIADNE_TESTING_PROVE(arithmetic_failure && !arithmetic.accepted && arithmetic.composition.physical_certified);
        ARIADNE_TESTING_PROVE(!composition_certificate(arithmetic).complete());
        ARIADNE_TESTING_PROVE(arithmetic.composition.physical_output_arithmetic[0u] > zero);
    }

    //! \brief Common native affine dispatch and bounded accuracy retries.
    void test_coordinated_affine_controller() {
        using namespace IntegrationDetail;
        class RadiusFlowSolver : public TaylorSeriesIntegrator {
          public:
            bool retune;
            explicit RadiusFlowSolver(bool local_retuning)
                : TaylorSeriesIntegrator(StepMaximumError(0.125), Order(8u)), retune(local_retuning) {}
            RadiusFlowSolver* clone() const override { return new RadiusFlowSolver(*this); }

          protected:
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
                const auto duration = request.time_step();
                const auto domain = product(request.initial(), IntervalDomainType(0u, duration));
                const auto coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
                P patch({coordinates[0u] + coordinates[2u], coordinates[1u] + coordinates[2u]});
                const FloatDP radius = retune
                                         ? (X(FloatDP(step_maximum_error(), dp)) * X(1.5_x, dp)).upper_raw()
                                         : (X(duration, dp) / X(4u, dp)).upper_raw();
                patch.model(0u).set_error(P::ErrorType(radius));
                return validated_integration_step(FlowStepModelType{ValidatedVectorMultivariateFunctionPatch(patch)},
                                                  Interval<StepSizeType>(StepSizeType(0u), duration), request.initial_time());
            }
        };
        const FloatDP zero(0u, dp), budget(0.0234375_x, dp), threshold(0.00000095367431640625_x, dp);
        const StepSizeType h(0.125_x), start(0.5_x);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(16u);
        const auto state = SymbolicTaylorState::identity(domain, carried, policy);
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(2u, 1),
            EffectiveScalarMultivariateFunction::constant(2u, 1)};
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        RadiusFlowSolver solver(false);
        solver.set_remainder_policy(policy);
        solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.25));
        const CoordinatedAccuracyTargets targets{
            std::nullopt, std::vector<FloatDP>{budget, budget}
        };
        CoordinatedAccuracyController controller(CoordinatedAccuracyConfiguration{
            targets, 2u, true, CoordinatedDurationConfiguration{h, 2u}
        });
        const ValidatedIntegrationRequest request(field, state, suggest(h), start);
        const auto result = controller.step(solver, request);
        ARIADNE_TESTING_PROVE(result.has_affine_continuation() && result.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), hlf(h));
        ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
        const auto& attempt = controller.last_attempt();
        ARIADNE_TESTING_PROVE(attempt.accepted && attempt.affine_record && attempt.affine_record->endpoint->accepted);
        ARIADNE_TESTING_PROVE(attempt.record.reaches.empty() && !attempt.record.endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps.size(), 1u);
        const auto& rejection = attempt.rejected_steps.front();
        ARIADNE_TESTING_PROVE(rejection.coordinates == CompositionAccuracyCoordinates::Physical &&
                              rejection.reason == CompositionAccuracyFailure::LocalError &&
                              rejection.retry == CoordinatedAccuracyRetry::ShorterDuration);
        ARIADNE_TESTING_PROVE(rejection.affine_record && !rejection.affine_record->endpoint->accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(rejection.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(rejection.next_cap, hlf(h));
        ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
        ARIADNE_TESTING_PROVE(controller.suggestions().endpoint.empty());
        const auto end = result.evolve_model()(Vector<X>(2u, X(zero)));
        ARIADNE_TESTING_PROVE(refines(X(hlf(h), dp), end[0u]) && refines(X(hlf(h), dp), end[1u]));
        ARIADNE_TESTING_EXPECT_EXCEPTION(controller.step(
            solver, ValidatedIntegrationRequest(field, state, h, bound, start)));
        ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
        ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));

        // A certified native patch may exceed the legacy intermediate
        // physical radius cap while satisfying the actual fresh physical
        // target. Only explicitly controlled branches bypass that cap.
        RadiusFlowSolver guarded(false);
        guarded.set_remainder_policy(policy);
        guarded.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.015625));
        const FloatDP loose(0.0625_x, dp);
        const std::vector<FloatDP> loose_rows{loose, loose};
        const std::vector<FloatDP> tight_rows{budget, budget};
        const auto prescribed = ValidatedIntegrationRequest(field, state, h, bound, start);
        CoordinatedAccuracyController controlled(CoordinatedAccuracyTargets{loose_rows, loose_rows});
        const auto accepted = controlled.step(guarded, prescribed);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
        ARIADNE_TESTING_PROVE(controlled.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(controlled.last_attempt().affine_record->endpoint->accepted);
        ARIADNE_TESTING_PROVE(controlled.last_attempt().affine_record->reaches.front().accepted);
        ARIADNE_TESTING_PROVE(controlled.last_attempt().affine_record->endpoint->composition.physical_total_error[0u] > FloatDP(0.015625_x, dp));
        const auto accepted_value = accepted.evolve_model()(Vector<X>(2u, X(zero)));
        ARIADNE_TESTING_PROVE(refines(X(h, dp), accepted_value[0u]) && refines(X(h, dp), accepted_value[1u]));
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.last_attempt().rejected_steps.size(), 0u);
        CoordinatedAccuracyController reach_only(CoordinatedAccuracyTargets{loose_rows, std::nullopt});
        CoordinatedAccuracyController endpoint_only(CoordinatedAccuracyTargets{std::nullopt, loose_rows});
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, reach_only.step(guarded, prescribed));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, endpoint_only.step(guarded, prescribed));
        ARIADNE_TESTING_PROVE(!reach_only.last_attempt().accepted && !endpoint_only.last_attempt().accepted);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, guarded.step(prescribed));
        CoordinatedAccuracyController tight(CoordinatedAccuracyTargets{tight_rows, loose_rows});
        ARIADNE_TESTING_EXPECT_EXCEPTION(tight.step(guarded, prescribed));
        ARIADNE_TESTING_PROVE(!tight.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(tight.last_attempt().affine_record.has_value());
        ARIADNE_TESTING_PROVE(!tight.last_attempt().affine_record->reaches.front().accepted);

        RadiusFlowSolver inaccurate(true);
        inaccurate.set_remainder_policy(policy);
        inaccurate.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.25));
        CoordinatedAccuracyController local_control(CoordinatedAccuracyConfiguration{
            CoordinatedAccuracyTargets{},
            0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.00390625_x, dp), 1u, true}
        });
        const auto fixed = local_control.step(inaccurate, ValidatedIntegrationRequest(field, state, h, bound, start));
        ARIADNE_TESTING_EXPECT_EQUAL(fixed.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(local_control.last_attempt().rejected_steps.size(), 1u);
        const auto& retuned = local_control.last_attempt().rejected_steps.front();
        ARIADNE_TESTING_PROVE(retuned.coordinates == CompositionAccuracyCoordinates::Native &&
                              retuned.retry == CoordinatedAccuracyRetry::LocalRetuning &&
                              retuned.duration == h && retuned.next_cap == h);
        ARIADNE_TESTING_PROVE(!local_control.local_suggestion());
        ARIADNE_TESTING_PROVE(inaccurate.step_maximum_error() == ExactDouble(0.125));

        // Opt-in native prediction on the unchanged identity linear map.
        // The centre changes under the constant vector field, but not the
        // native component ordering. Retuning should be needed only once.
        auto predictive_settings = local_control.configuration();
        predictive_settings.predict_compatible_affine = true;
        predictive_settings.targets = CoordinatedAccuracyTargets{
            std::vector<FloatDP>{budget, budget},
            std::vector<FloatDP>{budget, budget}
        };
        predictive_settings.predict_thresholds = true;
        CoordinatedAccuracyController predictive(predictive_settings);
        const auto predicted_first = predictive.step(inaccurate, ValidatedIntegrationRequest(field, state, h, bound, start));
        ARIADNE_TESTING_PROVE(predictive.last_attempt().published_affine_prediction);
        ARIADNE_TESTING_PROVE(!predictive.last_attempt().reused_affine_prediction);
        ARIADNE_TESTING_EXPECT_EQUAL(predictive.last_attempt().rejected_steps.size(), 1u);
        ARIADNE_TESTING_PROVE(predictive.local_suggestion().has_value());
        const auto prior = predictive.local_suggestion().value();
        ARIADNE_TESTING_EXPECT_EQUAL(predictive.suggestions().reach.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(predictive.suggestions().endpoint.size(), 2u);
        auto fork = predictive;
        const auto predicted_second = predictive.step(inaccurate,
                                                      ValidatedIntegrationRequest(field, predicted_first, h, bound));
        ARIADNE_TESTING_PROVE(predictive.last_attempt().reused_affine_prediction &&
                              predictive.last_attempt().published_affine_prediction);
        ARIADNE_TESTING_EXPECT_EQUAL(predictive.last_attempt().rejected_steps.size(), 0u);
        ARIADNE_TESTING_PROVE(predictive.last_attempt().local->proposal.step_maximum_error == prior.step_maximum_error);
        ARIADNE_TESTING_PROVE(predicted_second.initial_time() == predicted_first.final_time());
        ARIADNE_TESTING_PROVE(predictive.last_attempt().affine_record->endpoint->accepted);
        // A fresh request at the same clock is not a carried frame.
        const auto restarted = fork.step(inaccurate, ValidatedIntegrationRequest(
                                                         field, predicted_first.symbolic_continuation()->evolve_model(), h, bound, predicted_first.final_time()));
        ARIADNE_TESTING_PROVE(restarted.initial_time() == predicted_first.final_time());
        ARIADNE_TESTING_PROVE(!fork.last_attempt().reused_affine_prediction);
        ARIADNE_TESTING_EXPECT_EQUAL(fork.last_attempt().rejected_steps.size(), 1u);
        // Exact matrix and chart checks reject even a small orientation
        // change, a sign flip, a changed parameter domain or strategy.
        const auto key = AffinePredictionFrame::from(AffinePreconditioningStrategy::TRANSLATE,
                                                     predicted_first.affine_continuation()->state);
        auto different = key;
        different.linear[0u][1u] = FloatDP(0.0009765625_x, dp);
        ARIADNE_TESTING_PROVE(!key.compatible(different));
        ARIADNE_TESTING_PROVE(key.same_context(different));
        different = key;
        different.linear[0u][0u] = FloatDP(-1, dp);
        ARIADNE_TESTING_PROVE(!key.compatible(different));
        different = key;
        different.strategy = AffinePreconditioningStrategy::QR;
        ARIADNE_TESTING_PROVE(!key.compatible(different));
        different = key;
        different.domain = BoxDomainType{
            {-1, 1},
            {-1, 1}
        };
        ARIADNE_TESTING_PROVE(!key.compatible(different));
        ARIADNE_TESTING_PROVE(!key.same_context(different));
        different = key;
        ++different.max_generators;
        ARIADNE_TESTING_PROVE(!key.compatible(different));
        ARIADNE_TESTING_PROVE(key.compatible(key));

        // Scalar-only mode retains the accepted solver tolerance, but
        // neither the per-column Horner predictions nor the sweep setting.
        auto scalar_settings = predictive_settings;
        scalar_settings.predict_compatible_affine = false;
        scalar_settings.predict_affine_scalar = true;
        CoordinatedAccuracyController scalar(scalar_settings);
        const auto scalar_first = scalar.step(inaccurate, prescribed);
        ARIADNE_TESTING_PROVE(scalar.last_attempt().published_affine_scalar);
        ARIADNE_TESTING_PROVE(!scalar.last_attempt().reused_affine_scalar);
        ARIADNE_TESTING_PROVE(!scalar.last_attempt().published_affine_prediction);
        ARIADNE_TESTING_PROVE(scalar.suggestions().reach.empty() && scalar.suggestions().endpoint.empty());
        ARIADNE_TESTING_PROVE(scalar.local_suggestion().has_value());
        ARIADNE_TESTING_PROVE(!scalar.local_suggestion()->absolute_sweep_threshold &&
                              !scalar.local_suggestion()->ordinary_sweep_budget);
        auto scalar_fork = scalar;
        const auto scalar_second = scalar.step(inaccurate,
                                               ValidatedIntegrationRequest(field, scalar_first, h, bound));
        ARIADNE_TESTING_PROVE(scalar_second.initial_time() == scalar_first.final_time());
        ARIADNE_TESTING_PROVE(scalar.last_attempt().reused_affine_scalar);
        ARIADNE_TESTING_EXPECT_EQUAL(scalar.last_attempt().rejected_steps.size(), 0u);
        ARIADNE_TESTING_PROVE(scalar.last_attempt().affine_record->endpoint->accepted);
        const auto scalar_restart = scalar_fork.step(inaccurate, ValidatedIntegrationRequest(
                                                                     field, scalar_first.symbolic_continuation()->evolve_model(), h, bound, scalar_first.final_time()));
        ARIADNE_TESTING_PROVE(scalar_restart.initial_time() == scalar_first.final_time());
        ARIADNE_TESTING_PROVE(!scalar_fork.last_attempt().reused_affine_scalar);
        ARIADNE_TESTING_EXPECT_EQUAL(scalar_fork.last_attempt().rejected_steps.size(), 1u);
        scalar.reset_history();
        ARIADNE_TESTING_PROVE(!scalar.local_suggestion());

        TaylorSeriesIntegrator series(step_maximum_error = 1e-8, order = 8);
        series.set_remainder_policy(policy);
        series.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction coupled{-x, x};
        const FloatDP physical_budget(0.0009765625_x, dp);
        const CoordinatedAccuracyTargets qr_targets{
            std::vector<FloatDP>{physical_budget, physical_budget},
            std::vector<FloatDP>{physical_budget, physical_budget}
        };
        CoordinatedAccuracyController qr(qr_targets, 2u, true);
        const auto first = qr.step(series, ValidatedIntegrationRequest(coupled, state, suggest(h), start));
        const auto second = qr.step(series, ValidatedIntegrationRequest(coupled, first, suggest(h)));
        ARIADNE_TESTING_PROVE(second.has_affine_continuation() && second.initial_time() == first.final_time());
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(qr.last_attempt().affine_record->endpoint->accepted);
        for (const auto& reach: qr.last_attempt().affine_record->reaches) {
            ARIADNE_TESTING_PROVE(reach.accepted && reach.composition.physical_certified);
        }
        ARIADNE_TESTING_PROVE(qr.suggestions().reach.empty() && qr.suggestions().endpoint.empty());
        const Vector<X> sample({X(0.125_x, dp), X(0u, dp)});
        const auto value = second.evolve_model()(sample);
        const auto decay = X(0.125_x, dp) * exp(-X(second.final_time() - start, dp));
        ARIADNE_TESTING_PROVE(refines(decay, value[0u]) && refines(X(0.125_x, dp) - decay, value[1u]));

        // Exercise scalar transfer across a genuinely rotated frame on an
        // independently implemented numerical backend and analytic system.
        CoordinatedAccuracyConfiguration rotating_settings{
            qr_targets, 2u, true, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(ExactDouble(1e-6), dp), 2u, true}
        };
        rotating_settings.predict_affine_scalar = true;
        CoordinatedAccuracyController rotating(rotating_settings);
        const auto rotating_first = rotating.step(series, ValidatedIntegrationRequest(coupled, state, suggest(h), start));
        const auto& rotating_attempt = rotating.last_attempt();
        ARIADNE_TESTING_PROVE(rotating_attempt.published_affine_scalar && !rotating_attempt.published_affine_prediction);
        const auto rotating_frame = AffinePredictionFrame::from(AffinePreconditioningStrategy::QR,
                                                                rotating_first.affine_continuation()->state);
        ARIADNE_TESTING_PROVE(rotating_attempt.affine_input_frame->same_context(rotating_frame));
        ARIADNE_TESTING_PROVE(!rotating_attempt.affine_input_frame->compatible(rotating_frame));
        const auto rotating_second = rotating.step(series, ValidatedIntegrationRequest(coupled, rotating_first, suggest(h)));
        ARIADNE_TESTING_PROVE(rotating.last_attempt().reused_affine_scalar);
        ARIADNE_TESTING_PROVE(!rotating.last_attempt().reused_affine_prediction);
        ARIADNE_TESTING_PROVE(rotating.last_attempt().affine_record->endpoint->accepted);
        for (const auto& reach: rotating.last_attempt().affine_record->reaches) {
            ARIADNE_TESTING_PROVE(reach.accepted && reach.composition.physical_certified);
        }
        const auto rotating_decay = X(0.125_x, dp) * exp(-X(rotating_second.final_time() - start, dp));
        const auto rotating_value = rotating_second.evolve_model()(sample);
        ARIADNE_TESTING_PROVE(refines(rotating_decay, rotating_value[0u]) &&
                              refines(X(0.125_x, dp) - rotating_decay, rotating_value[1u]));

        GradedTaylorSeriesIntegrator original(step_maximum_error = 1e-7);
        original.set_minimum_spacial_order(5u);
        original.set_maximum_spacial_order(5u);
        original.set_minimum_temporal_order(5u);
        original.set_maximum_temporal_order(5u);
        original.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        original.set_remainder_policy(policy);
        original.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
        CoordinatedAccuracyController original_controller(qr_targets, 2u, true);
        const auto original_first = original_controller.step(original,
                                                             ValidatedIntegrationRequest(coupled, state, suggest(h), start));
        const auto original_second = original_controller.step(original,
                                                              ValidatedIntegrationRequest(coupled, original_first, suggest(h)));
        ARIADNE_TESTING_PROVE(original_second.has_affine_continuation() &&
                              !original_second.has_explicit_time() &&
                              original_second.initial_time() == original_first.final_time());
        ARIADNE_TESTING_PROVE(original_controller.last_attempt().affine_record->endpoint->accepted);
        const auto original_value = original_second.evolve_model()(sample);
        const auto original_decay = X(0.125_x, dp) * exp(-X(original_second.final_time() - start, dp));
        ARIADNE_TESTING_PROVE(refines(original_decay, original_value[0u]) &&
                              refines(X(0.125_x, dp) - original_decay, original_value[1u]));
    }

    void test_coordinated_symbolic_composition() {
        check_coordinated_symbolic_composition(false);
        check_coordinated_symbolic_composition(true);
    }

    void check_coordinated_symbolic_composition(bool unified) {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), threshold(0.0009765625_x, dp);
        const FloatDP first_radius(0.015625_x, dp), second_radius(0.03125_x, dp);
        const FloatDP end_radius(0.00390625_x, dp);
        const auto initial = initial_state();
        auto polynomial = initial.polynomial_part();
        if (unified) {
            polynomial.set_properties(GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold));
        } else {
            polynomial.set_properties(GradedThresholdSweeper<FloatDP>(dp, 6u, threshold));
        }
        const SymbolicTaylorState carried(polynomial, initial.symbolic_remainder(), initial.remainder_policy());
        const auto exact = initial.properties();
        const ExactBoxType state_domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType start(0.5_x), duration(0.125_x), middle(0.0625_x);
        const P coordinates = P::identity(state_domain, exact);
        P endpoint({coordinates[0u] + X(duration, dp), coordinates[1u] - X(duration, dp)});
        endpoint.model(0u).set_error(P::ErrorType(end_radius));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        for (const auto& times: {IntervalDomainType(StepSizeType(0u), middle),
                                 IntervalDomainType(middle, duration)}) {
            const P local_coordinates = P::identity(product(state_domain, times), exact);
            const auto time = local_coordinates[2u];
            P patch({local_coordinates[0u] + time, local_coordinates[1u] - time});
            patch.model(0u).set_error(P::ErrorType(reaches.size() == 0u ? first_radius : second_radius));
            reaches.append(ValidatedVectorMultivariateFunctionPatch(patch));
        }
        const UpperBoxType reach_box = hull(UpperBoxType(reaches[0u].range()), UpperBoxType(reaches[1u].range()));
        const ValidatedVectorMultivariateFunctionPatch end_patch(endpoint);
        const ValidatedIntegrationStep local(duration, reach_box, UpperBoxType(end_patch.range()),
                                             {}, reaches, end_patch, start, 2u, false, ExactBoxType(0u), start);
        const CoordinatedAccuracyTargets targets{
            std::vector<FloatDP>{second_radius, zero},
            std::vector<FloatDP>{   end_radius, zero}
        };
        CoordinatedAccuracyStepRecord record;
        const auto result = CoordinatedSymbolicComposition::compose(local, carried, targets, record);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_models().size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(record.endpoint.has_value());
        ARIADNE_TESTING_PROVE(record.reaches.at(0u).allocation.local_errors.at(0u) == first_radius);
        ARIADNE_TESTING_PROVE(record.reaches.at(0u).allocation.horner_targets.at(0u) == first_radius);
        ARIADNE_TESTING_PROVE(record.reaches.at(1u).allocation.local_errors.at(0u) == second_radius);
        ARIADNE_TESTING_PROVE(record.reaches.at(1u).allocation.horner_targets.at(0u) == zero);
        ARIADNE_TESTING_PROVE(record.endpoint.value().allocation.local_errors.at(0u) == end_radius);
        ARIADNE_TESTING_PROVE(record.endpoint.value().allocation.horner_targets.at(0u) == zero);
        ARIADNE_TESTING_PROVE(record.endpoint.value().certified_scalar_errors.at(0u) == end_radius);
        ARIADNE_TESTING_EXPECT_EQUAL(result.final_time(), start + duration);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == carried.domain());
        const Vector<X> centre(2u, X(0u, dp));
        const auto boundary = result.reach_sections(start + middle);
        ARIADNE_TESTING_EXPECT_EQUAL(boundary.size(), 2u);
        for (const auto& section: boundary) {
            const auto value = section(centre);
            ARIADNE_TESTING_PROVE(value[0u].lower_raw() <= FloatDP(0.03125_x, dp));
            ARIADNE_TESTING_PROVE(value[0u].upper_raw() >= FloatDP(0.09375_x, dp));
        }
        const auto late = result.reach_section(start + StepSizeType(0.09375_x))(centre);
        ARIADNE_TESTING_PROVE(late[0u].lower_raw() <= FloatDP(0.0625_x, dp));
        ARIADNE_TESTING_PROVE(late[0u].upper_raw() >= FloatDP(0.125_x, dp));
        const auto end = result.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() == FloatDP(0.08984375_x, dp));
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() == FloatDP(0.16015625_x, dp));

        // Explicit proposals are passed to Function independently for every
        // controlled slab and the endpoint, without changing their budgets.
        const FloatDP proposed = (X(threshold) / X(2u, dp)).lower_raw();
        (void)CoordinatedSymbolicComposition::compose(
            local, carried, targets, record,
            CoordinatedThresholdSuggestions{
                {proposed,     zero},
                {    zero, proposed}
        });
        for (const auto& slab: record.reaches) {
            ARIADNE_TESTING_PROVE(slab.composition.suggested_start.at(0u));
            ARIADNE_TESTING_PROVE(!slab.composition.suggested_start.at(1u));
        }
        ARIADNE_TESTING_PROVE(!record.endpoint.value().composition.suggested_start.at(0u));
        ARIADNE_TESTING_PROVE(record.endpoint.value().composition.suggested_start.at(1u));

        // Disabled branches use precisely the ordinary validated composition,
        // even when their local radii would violate the other branch's budget.
        const auto ordinary = compose_symbolic_flow_step(local, carried);
        const auto same_value = [&](const SymbolicTaylorState& lhs, const SymbolicTaylorState& rhs,
                                    const Vector<X>& point) {
            const auto a = lhs(point);
            const auto b = rhs(point);
            for (SizeType i = 0u; i != lhs.result_size(); ++i) {
                ARIADNE_TESTING_PROVE(a[i].lower_raw() == b[i].lower_raw());
                ARIADNE_TESTING_PROVE(a[i].upper_raw() == b[i].upper_raw());
            }
        };
        const auto check_reaches = [&](const SymbolicTaylorFlowStep& lhs, const SymbolicTaylorFlowStep& rhs) {
            ARIADNE_TESTING_EXPECT_EQUAL(lhs.reach_models().size(), rhs.reach_models().size());
            for (const auto& instant: {start, start + middle, start + duration}) {
                const auto a = lhs.reach_sections(instant);
                const auto b = rhs.reach_sections(instant);
                ARIADNE_TESTING_EXPECT_EQUAL(a.size(), b.size());
                for (std::size_t k = 0u; k != a.size(); ++k) {
                    same_value(a.at(k), b.at(k), centre);
                }
            }
        };
        const auto endpoint_only = CoordinatedSymbolicComposition::compose(
            local, carried, CoordinatedAccuracyTargets{std::nullopt, targets.endpoint}, record);
        ARIADNE_TESTING_PROVE(record.reaches.empty() && record.endpoint.has_value());
        check_reaches(endpoint_only, ordinary);
        same_value(endpoint_only.evolve_model(), result.evolve_model(), centre);
        const auto reach_only = CoordinatedSymbolicComposition::compose(
            local, carried, CoordinatedAccuracyTargets{targets.reach, std::nullopt}, record);
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(!record.endpoint.has_value());
        check_reaches(reach_only, result);
        same_value(reach_only.evolve_model(), ordinary.evolve_model(), centre);
        const auto uncontrolled = CoordinatedSymbolicComposition::compose(
            local, carried, CoordinatedAccuracyTargets{}, record);
        ARIADNE_TESTING_PROVE(record.reaches.empty() && !record.endpoint.has_value());
        check_reaches(uncontrolled, ordinary);
        same_value(uncontrolled.evolve_model(), ordinary.evolve_model(), centre);

        // A later reach slab may exhaust its allowance without attempting
        // the endpoint. The same record is reset for each new candidate.
        ARIADNE_TESTING_EXPECT_EXCEPTION(CoordinatedSymbolicComposition::compose(
            local, carried, CoordinatedAccuracyTargets{
                                std::vector<FloatDP>{first_radius, zero},
                                targets.endpoint
        },
            record));
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(!record.endpoint.has_value());
        ARIADNE_TESTING_PROVE(!record.reaches.at(0u).certified_scalar_errors.empty());
        ARIADNE_TESTING_PROVE(record.reaches.at(1u).composition.attempts.empty());
        ARIADNE_TESTING_PROVE(composition_certificate(record.reaches.at(0u)).complete());
        ARIADNE_TESTING_PROVE(!composition_certificate(record.reaches.at(1u)).complete());
        ARIADNE_TESTING_EXPECT_EXCEPTION(CoordinatedSymbolicComposition::compose(
            local, carried, CoordinatedAccuracyTargets{
                                targets.reach, std::vector<FloatDP>{zero, zero}
        },
            record));
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(record.endpoint.has_value());
        ARIADNE_TESTING_PROVE(record.endpoint.value().composition.attempts.empty());
        ARIADNE_TESTING_PROVE(composition_certificate(record.reaches.at(0u)).complete());
        ARIADNE_TESTING_PROVE(composition_certificate(record.reaches.at(1u)).complete());
        ARIADNE_TESTING_PROVE(!composition_certificate(record.endpoint.value()).complete());
        ARIADNE_TESTING_EXPECT_EXCEPTION(CoordinatedSymbolicComposition::compose(
            local, carried, CoordinatedAccuracyTargets{targets.reach, std::vector<FloatDP>{zero}}, record));
        ARIADNE_TESTING_PROVE(record.reaches.empty() && !record.endpoint.has_value());
    }

    //! \brief Continue actual certified affine exponential steps with a correlated initial remainder.
    //! \details x'=-16*x,y'=-16*y, h=1/8. A low temporal degree forces
    //! multiple slabs; the direct endpoint is carried into a second step.
    void test_piecewise_exponential() {
        const auto initial = initial_state();
        Matrix<X> linear(2u, 2u, X(0u, dp));
        linear[0u][0u] = linear[1u][1u] = X(-16, dp);
        const Vector<X> offset(2u, X(0u, dp));
        const StepSizeType start(0.5_x);
        const StepSizeType duration(0.125_x);
        const auto first_local = affine_exponential_step(linear, offset, symbolic_flow_domain(initial),
                                                         duration, StepMaximumError(1e-7),
                                                         TemporalOrder(4u), 4096u, start);
        ARIADNE_TESTING_PROVE(first_local.reach_models().size() > 1u);
        const auto first = compose_symbolic_flow_step(first_local, initial);
        const auto second_local = affine_exponential_step(linear, offset, symbolic_flow_domain(first.evolve_model()),
                                                          duration, StepMaximumError(1e-7),
                                                          TemporalOrder(4u), 4096u, first.final_time());
        const auto second = compose_symbolic_flow_step(second_local, first.evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_models().size(), second_local.reach_models().size());
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), start + duration + duration);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == initial.domain());
        const Vector<X> centre(2u, X(0u, dp));
        const auto end = second.evolve_model()(centre);
        const X reference = exp(X(-4, dp)) * X(0.03125_x, dp);
        for (SizeType i = 0u; i != 2u; ++i) {
            ARIADNE_TESTING_PROVE(end[i].lower_raw() <= (-reference).upper_raw());
            ARIADNE_TESTING_PROVE(end[i].upper_raw() >= reference.lower_raw());
            ARIADNE_TESTING_PROVE(end[i].upper_raw() < FloatDP(0.001953125_x, dp));
        }
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        const FloatDP difference_limit = (X(1u, dp) / X(1000000u, dp)).lower_raw();
        ARIADNE_TESTING_PROVE(second.evolve_model().symbolic_remainder().support(difference).raw() < difference_limit);
        const auto common = second.materialize();
        ARIADNE_TESTING_EXPECT_EQUAL(common.reach_models().size(), second.reach_models().size());
        ARIADNE_TESTING_PROVE(common.has_evolve_model());
        ARIADNE_TESTING_PROVE(!common.reach_sections(second.initial_time() + StepSizeType(0.0625_x)).empty());
    }

    //! \brief Exercise the existing integrator, not a synthetic local patch.
    void test_native_solver() {
        const auto initial = initial_state();
        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(2u, 1),
            EffectiveScalarMultivariateFunction::constant(2u, -1)};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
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

        const ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
                                                      TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        const IntegratorInterface& common = exponential;
        const StepSizeType origin(2u);
        const auto fixed = symbolic_flow_step(common, field, initial, h, bound, origin);
        ARIADNE_TESTING_EXPECT_EQUAL(fixed.initial_time(), origin);
        ARIADNE_TESTING_EXPECT_EQUAL(fixed.final_time(), origin + h);
        ARIADNE_TESTING_PROVE(not fixed.has_explicit_time());
        ARIADNE_TESTING_PROVE(fixed.evolve_model().domain() == initial.domain());
        const auto fixed_end = fixed.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(fixed_end[0u].lower_raw() <= FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(fixed_end[0u].upper_raw() >= FloatDP(0.0625_x, dp));
        ARIADNE_TESTING_PROVE(fixed_end[1u].lower_raw() <= FloatDP(-0.0625_x, dp));
        ARIADNE_TESTING_PROVE(fixed_end[1u].upper_raw() >= FloatDP(0u, dp));
    }
    void test_directional_symbolic_continuation() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction conservative = {-x, x};
        const EffectiveVectorMultivariateFunction drifting = {-x, x + 1};
        const EffectiveVectorMultivariateFunction shear = {0 * x, x};
        const BoxDomainType domain{
            {1.0_x, 1.125_x},
            {0.0_x, 0.125_x}
        };
        const StepSizeType h(0.125_x), start(2u);
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        Matrix<FloatDP> generators(2u, 1u, radius);
        generators[1u][0u] = -radius;
        const SymbolicRemainderPolicy policy(16u);
        const SymbolicTaylorState state(
            P::identity(domain, TrivialSweeper<FloatDP>(dp)),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero), generators, Vector<FloatDP>(2u, zero)),
            policy);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        solver.set_remainder_policy(policy);
        solver.set_dynamic_directional_continuation(true);

        const auto first = solver.step(ValidatedIntegrationRequest(conservative, state, h, bound, start));
        const auto& first_directional_rows = first.directional_continuations();
        ARIADNE_TESTING_PROVE(first_directional_rows.size() <= 1u);
        const auto* first_directional = first_directional_rows.empty() ? nullptr : &first_directional_rows.front();
        ARIADNE_TESTING_PROVE(first.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_PROVE(first_directional != nullptr);
        if (first_directional == nullptr) {
            return;
        }
        const Vector<X> point({X(1u, dp), X(0u, dp)});
        const auto carried_mass = first_directional->evolve_model(point);
        ARIADNE_TESTING_PROVE(refines(X(1u, dp), carried_mass));
        const FloatDP maximum_width(Dyadic(1, 17u), dp);
        ARIADNE_TESTING_PROVE((carried_mass.upper_raw() - carried_mass.lower_raw()) < maximum_width);

        const auto second = solver.step(ValidatedIntegrationRequest(drifting, first, h, bound));
        const auto& second_directional_rows = second.directional_continuations();
        ARIADNE_TESTING_PROVE(second_directional_rows.size() <= 1u);
        const auto* second_directional = second_directional_rows.empty() ? nullptr : &second_directional_rows.front();
        ARIADNE_TESTING_PROVE(second.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_PROVE(second_directional != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        if (second_directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(second_directional->evolve_model.domain() == domain);
        ARIADNE_TESTING_EXPECT_EQUAL(second_directional->reach_models.size(), second.reach_models().size());
        ARIADNE_TESTING_PROVE(second_directional->reach_models.front().domain() == second.reach_models().front().domain());
        const auto mass = second_directional->evolve_model(point);
        const auto physical = second.evolve_model()(point);
        const auto boxed_mass = physical[0u] + physical[1u];
        ARIADNE_TESTING_PROVE(refines(X(1.125_x, dp), mass));
        ARIADNE_TESTING_PROVE(mass.lower_raw() > boxed_mass.lower_raw());
        ARIADNE_TESTING_PROVE(mass.upper_raw() < boxed_mass.upper_raw());

        // With a varying l*f, the direct symbolic projection is tighter than
        // applying a uniform integral over the full physical reach box.
        const auto variant = solver.step(ValidatedIntegrationRequest(shear, first, h, bound));
        const auto& variant_directional_rows = variant.directional_continuations();
        ARIADNE_TESTING_PROVE(variant_directional_rows.size() <= 1u);
        const auto* variant_directional = variant_directional_rows.empty() ? nullptr : &variant_directional_rows.front();
        const auto* variant_symbolic = variant.symbolic_continuation();
        ARIADNE_TESTING_PROVE(variant_directional != nullptr && variant_symbolic != nullptr);
        if (variant_directional != nullptr && variant_symbolic != nullptr) {
            const auto value = variant_directional->evolve_model(point);
            const auto projected = variant_symbolic->evolve_model()
                                       .linear_image(first_directional->direction)
                                       .materialize()(point)[0u];
            ARIADNE_TESTING_PROVE(refines(projected, value));
            ARIADNE_TESTING_PROVE(refines(value, projected));
        }
    }

    void test_qr_symbolic_continuation() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction conservative = {-x, x};
        const EffectiveVectorMultivariateFunction drifting = {-x, x + 1};
        const BoxDomainType domain{
            {1.0_x, 1.125_x},
            {0.0_x, 0.125_x}
        };
        const StepSizeType h(0.125_x), start(2u);
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        Matrix<FloatDP> generators(2u, 1u, radius);
        generators[1u][0u] = -radius;
        const SymbolicRemainderPolicy policy(16u);
        const auto identity = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        const auto polynomial = join(identity.get(0u),
                                     identity.get(1u) + X(0.5_x, dp) * (identity.get(0u) - X(1u, dp)));
        const SymbolicTaylorState state(
            polynomial, SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero), generators, Vector<FloatDP>(2u, zero)),
            policy);
        const Vector<X> point({X(1u, dp), X(0u, dp)});
        const Matrix<X> sum(1u, 2u, X(1u, dp));
        const FloatDP maximum_width(Dyadic(1, 17u), dp);

        for (const bool directional_enabled: {false, true}) {
            TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
            solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
            solver.set_remainder_policy(policy);
            solver.set_dynamic_directional_continuation(directional_enabled);

            const auto first = solver.step(ValidatedIntegrationRequest(conservative, state, h, bound, start));
            const auto* frame = first.affine_continuation();
            ARIADNE_TESTING_PROVE(frame != nullptr);
            ARIADNE_TESTING_PROVE((first.directional_continuations().size() == 1u) == directional_enabled);
            if (frame == nullptr) {
                continue;
            }
            ARIADNE_TESTING_PROVE(frame->strategy == AffinePreconditioningStrategy::QR);
            ARIADNE_TESTING_PROVE(frame->state.linear_map()[1u][0u] != zero);
            ARIADNE_TESTING_PROVE(frame->state.parameter_domain() == domain);

            const auto second = solver.step(ValidatedIntegrationRequest(drifting, first, h, bound));
            const auto* symbolic = second.symbolic_continuation();
            const auto& directional_rows = second.directional_continuations();
            ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
            const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
            ARIADNE_TESTING_PROVE(second.has_affine_continuation());
            ARIADNE_TESTING_PROVE(symbolic != nullptr);
            ARIADNE_TESTING_PROVE((directional != nullptr) == directional_enabled);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
            if (symbolic != nullptr) {
                const auto& endpoint = symbolic->evolve_model();
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint.remainder_policy().max_generators, policy.max_generators);
                const auto projected = endpoint.linear_image(sum)(point)[0u];
                ARIADNE_TESTING_PROVE(refines(X(1.125_x, dp), projected));
                ARIADNE_TESTING_PROVE((projected.upper_raw() - projected.lower_raw()) < maximum_width);
                const Vector<FloatDP> x_row({FloatDP(1u, dp), zero});
                ARIADNE_TESTING_PROVE(endpoint.symbolic_remainder().support(x_row).raw() > FloatDP(0.015625_x, dp));
            }
            if (directional != nullptr) {
                const auto observable = directional->evolve_model(point);
                ARIADNE_TESTING_PROVE(refines(X(1.125_x, dp), observable));
                ARIADNE_TESTING_PROVE((observable.upper_raw() - observable.lower_raw()) < maximum_width);
                ARIADNE_TESTING_PROVE(directional->evolve_model.domain() == domain);
                ARIADNE_TESTING_EXPECT_EQUAL(directional->reach_models.size(), second.reach_models().size());
                ARIADNE_TESTING_PROVE(directional->reach_models.front().domain() == second.reach_models().front().domain());
            }
        }
    }

    //! \brief Keep the shared clock, parameter and state dependence across two steps.
    void test_externally_conditioned_equation() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction field{-x, x + t + p};
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const P coordinates = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(coordinates);
        const ValidatedScalarMultivariateFunctionPatch clock(coordinates.get(0u) + X(2u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(P({X(1u, dp) - coordinates.get(0u)}));
        const FloatDP zero(0u, dp), one(1u, dp);
        const FloatDP radius(0.03125_x, dp);
        const Matrix<FloatDP> generators(2u, 1u, [&](SizeType i, SizeType) { return i == 0u ? radius : -radius; });
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState state(coordinates,
                                        SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero), generators,
                                                                       Vector<FloatDP>(2u, zero)),
                                        policy);
        const Matrix<FloatDP> sum(1u, 2u, one);
        const StepSizeType h(0.03125_x);

        for (const bool qr: {false, true}) {
            for (const bool symbolic: {false, true}) {
                for (const bool directional: {false, true}) {
                    TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
                    if (qr) {
                        solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                    }
                    if (symbolic) {
                        solver.set_remainder_policy(policy);
                    }
                    solver.set_dynamic_directional_continuation(directional);
                    const auto request = symbolic
                                           ? ValidatedIntegrationRequest::with_conditioning(field, state, clock, parameters, suggest(h))
                                           : ValidatedIntegrationRequest::with_conditioning(field, mapping, clock, parameters, suggest(h));
                    const auto first = solver.step(request);
                    const auto second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                        field, first, clock + first.time_step(), parameters, suggest(h)));
                    for (const auto* step: {&first, &second}) {
                        ARIADNE_TESTING_PROVE(step->has_affine_continuation() == qr);
                        ARIADNE_TESTING_PROVE((step->symbolic_continuation() != nullptr) == symbolic);
                        ARIADNE_TESTING_PROVE((step->directional_continuations().size() == 1u) == directional);
                        ARIADNE_TESTING_EXPECT_EQUAL(step->initial_time(), StepSizeType(0u));
                        ARIADNE_TESTING_EXPECT_LESS_EQUAL(step->time_step(), h);
                        ARIADNE_TESTING_PROVE(!step->has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(step->constant_parameter_domain().dimension(), 0u);
                        ARIADNE_TESTING_EXPECT_EQUAL(step->reach_time_index().value(), 2u);
                        ARIADNE_TESTING_PROVE(step->evolve_model().domain() == domain);
                    }

                    // x+y has derivative clock(s)+p(s)+elapsed = 3+elapsed.
                    const X before(first.time_step(), dp);
                    const X elapsed(first.time_step() + second.time_step(), dp);
                    const X middle(first.time_step() + hlf(second.time_step()), dp);
                    for (const X& s: {X(0u, dp), X(0.125_x, dp)}) {
                        const Vector<X> point({s, X(zero)});
                        const auto expected = s + 3 * elapsed + sqr(elapsed) / 2;
                        const auto ordinary = second.evolve_model()(point);
                        ARIADNE_TESTING_PROVE(refines(expected, ordinary[0u] + ordinary[1u]));
                        if (const auto* remainder = second.symbolic_continuation()) {
                            const auto projected = remainder->evolve_model().linear_image(sum)(point)[0u];
                            ARIADNE_TESTING_PROVE(refines(expected, projected));
                            ARIADNE_TESTING_PROVE(projected.upper_raw() - projected.lower_raw() < FloatDP(0.00390625_x, dp));
                            const auto uncertainty = remainder->evolve_model().symbolic_remainder().support(Vector<FloatDP>({one, zero}));
                            ARIADNE_TESTING_PROVE(uncertainty.raw() > FloatDP(0.015625_x, dp));
                        }
                        for (const auto& certificate_value: second.directional_continuations()) {
                            const auto* certificate = &certificate_value;
                            const auto endpoint = certificate->evolve_model(point);
                            ARIADNE_TESTING_PROVE(refines(expected, endpoint));
                            ARIADNE_TESTING_PROVE(endpoint.upper_raw() - endpoint.lower_raw() < FloatDP(0.00390625_x, dp));
                            const auto section = certificate->reach_models.front()(Vector<X>({s, X(zero), middle - before}));
                            ARIADNE_TESTING_PROVE(refines(s + 3 * middle + sqr(middle) / 2, section));
                        }
                    }
                }
            }
        }
    }

    //! \brief Shared clock/parameter dependence and inherited map errors survive coordinated composition.
    void test_coordinated_correlated_initial_data() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), radius(0.015625_x, dp);
        const FloatDP target(0.0000152587890625_x, dp);
        const FloatDP threshold(0.000000000931322574615478515625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(32u);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const P coordinates = P::identity(domain, carried);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field{t + p};
        const StepSizeType h(0.03125_x);
        CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}},
            2u, true, CoordinatedDurationConfiguration{h, 2u},
            CoordinatedLocalAccuracyConfiguration{target, 2u, true}
        };
        settings.predict_compatible_affine = true;
        settings.predict_affine_scalar = true;
        TaylorSeriesIntegrator series(step_maximum_error = 1e-8, order = 8);
        TaylorPicardIntegrator picard(step_maximum_error = 1e-8);
        for (auto* solver: std::vector<IntegratorBase*>{&series, &picard}) {
            solver->set_remainder_policy(policy);
            for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                       std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                       std::optional{AffinePreconditioningStrategy::QR}}) {
                if (strategy) {
                    solver->set_affine_preconditioning(*strategy, ExactDouble(1e-5));
                } else {
                    solver->clear_affine_preconditioning();
                }
                for (const bool uncertain: {false, true}) {
                    auto clock = coordinates.get(0u) + X(2u, dp);
                    auto parameter = X(1u, dp) - coordinates.get(0u);
                    if (uncertain) {
                        clock.model().set_error(P::ErrorType(radius));
                        parameter.model().set_error(P::ErrorType(radius));
                    }
                    const ValidatedVectorMultivariateFunctionPatch parameters(P({parameter}));
                    const auto initial = make_taylor_function_with_remainder(coordinates, policy);
                    CoordinatedAccuracyController controller(settings);
                    const auto first = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                    field, initial, clock, parameters, suggest(h)));
                    const auto check_step = [&](const ValidatedIntegrationStep& step, const StepSizeType& before, unsigned step_count) {
                        const auto& attempt = controller.last_attempt();
                        ARIADNE_TESTING_PROVE(attempt.accepted);
                        ARIADNE_TESTING_PROVE(attempt.local.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(attempt.affine_record.has_value(), strategy.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), strategy.has_value());
                        ARIADNE_TESTING_PROVE(!attempt.reused_affine_prediction && !attempt.reused_affine_scalar);
                        ARIADNE_TESTING_PROVE(!attempt.published_affine_prediction && !attempt.published_affine_scalar);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                        ARIADNE_TESTING_PROVE(!step.has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain().dimension(), 0u);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), 1u);
                        ARIADNE_TESTING_PROVE(step.evolve_model().domain() == domain);
                        if (strategy) {
                            const auto& affine = attempt.affine_record.value();
                            ARIADNE_TESTING_EXPECT_EQUAL(affine.reaches.size(), step.reach_models().size());
                            const auto check_physical = [&](const auto& record) {
                                ARIADNE_TESTING_PROVE(record.accepted && record.composition.physical_certified);
                                ARIADNE_TESTING_PROVE(record.composition.physical_total_error.at(0u) <= target);
                            };
                            for (const auto& record: affine.reaches) {
                                check_physical(record);
                            }
                            check_physical(affine.endpoint.value());
                        } else {
                            ARIADNE_TESTING_EXPECT_EQUAL(attempt.record.reaches.size(), step.reach_models().size());
                            const auto check_record = [&](const CompositionAccuracyRecord& record) {
                                ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) <= target);
                                ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) ==
                                                      (X(record.allocation.local_errors.at(0u)) + X(record.composition.attempts.at(0u).back().raw())).upper_raw());
                            };
                            for (const auto& record: attempt.record.reaches) {
                                check_record(record);
                            }
                            check_record(attempt.record.endpoint.value());
                        }
                        const auto check_section = [&](const SymbolicTaylorState& section, const StepSizeType& elapsed,
                                                       const StepSizeType& uncertainty_horizon) {
                            const X duration(elapsed, dp);
                            const X inherited = uncertain ? 2 * X(radius) * duration : X(zero);
                            // A reach section retains the slab's uniform symbolic remainder.
                            // Bound it using the end of the step, not the section time.
                            const X uniform = uncertain ? 2 * X(radius) * X(uncertainty_horizon, dp) : X(zero);
                            // Here d(flow)/dx = 1: allow one fresh radius per step,
                            // plus one test-only allowance for section/sample arithmetic.
                            const X fresh = X(target) * (step_count + 1u);
                            for (const X& sample: {X(-0.125_x, dp), X(zero), X(0.125_x, dp)}) {
                                const X expected = sample + 3 * duration + sqr(duration) / 2;
                                const auto value = section(Vector<X>({sample}))[0u];
                                ARIADNE_TESTING_PROVE(value.lower_raw() <= (expected - inherited).lower_raw());
                                ARIADNE_TESTING_PROVE(value.upper_raw() >= (expected + inherited).upper_raw());
                                // Even the uniform bound excludes box-resampling the cancelling clock and parameter polynomials.
                                ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() <
                                                      (2 * (uniform + fresh)).upper_raw());
                            }
                        };
                        const auto& symbolic = *step.symbolic_continuation();
                        const auto finish = before + step.time_step();
                        check_section(symbolic.evolve_model(), finish, finish);
                        check_section(symbolic.reach_section(hlf(step.time_step())), before + hlf(step.time_step()), finish);
                    };
                    check_step(first, StepSizeType(0u), 1u);
                    const auto second = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                     field, first, clock + first.time_step(), parameters, suggest(h)));
                    check_step(second, first.time_step(), 2u);
                }
            }
        }
    }

    //! \brief Transactional reconditioning of an accepted timed continuation.
    void test_coordinated_reconditioning_transaction() {
        using namespace IntegrationDetail;
        using Scalar = ReconditioningPlan::ScalarPatch;
        const FloatDP zero(0u, dp), radius(0.015625_x, dp);
        const FloatDP limit(0.0078125_x, dp), budget(0.0009765625_x, dp);
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(32u);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {  0.25_x,   0.5_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const P coordinates = P::identity(domain, carried);
        const P polynomial({coordinates[0u] + coordinates[1u] - X(0.375_x, dp)});
        const SymbolicTaylorState state(polynomial,
                                        SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero), Matrix<FloatDP>(1u, 1u, radius),
                                                                       Vector<FloatDP>(1u, zero)),
                                        policy);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field{parameter};
        const StepSizeType start(0.5_x), h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        },
            insufficient_bound{{0, 0}};
        auto clock = Scalar::coordinate(domain, 0u, carried) + X(start, dp);
        clock.model().set_error(Scalar::ErrorType(radius));
        const auto fixed_parameter = Scalar::coordinate(domain, 1u, carried);
        const std::vector<ReconditioningAuxiliaryMap> auxiliary{
            {          clock,  true},
            {fixed_parameter, false}
        };
        const AdaptiveReconditioningPolicy enabled({limit});
        const AdaptiveReconditioningPolicy blocked_policy({limit, 2u});
        const AdaptiveReconditioningPolicy disabled({limit, std::nullopt, false});
        const AdaptiveReconditioningPolicy quiet({FloatDP(1u, dp)});
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{budget}, std::vector<FloatDP>{budget}},
            2u, true, CoordinatedDurationConfiguration{h, 4u},
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.0000152587890625_x, dp), 2u, true}
        };

        for (const bool affine: {false, true}) {
            TaylorSeriesIntegrator solver(step_maximum_error = 1e-8, order = 8);
            solver.set_remainder_policy(policy);
            if (affine) {
                solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
            }
            CoordinatedAccuracyController controller(settings);
            const auto first = controller.step(solver, ValidatedIntegrationRequest(field, state, start, suggest(hlf(h)), parameters));
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), hlf(h));
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            const auto prior_suggestions = controller.suggestions();
            const auto prior_local = controller.local_suggestion();
            const ValidatedIntegrationRequest next(field, first, suggest(h));

            const auto blocked = controller.step_reconditioned(solver, next, blocked_policy, {}, auxiliary);
            ARIADNE_TESTING_PROVE(blocked.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
            ARIADNE_TESTING_PROVE(!blocked.step && blocked.auxiliary.empty() && !controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(!controller.last_attempt().dispatched_duration);
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            ARIADNE_TESTING_PROVE(controller.local_suggestion().has_value() == prior_local.has_value());

            // Both inactive paths use the old chart and its duration proposal.
            for (const auto* inactive_policy: {&disabled, &quiet}) {
                auto fork = controller;
                const auto inactive = fork.step_reconditioned(solver, next, *inactive_policy, {}, auxiliary);
                ARIADNE_TESTING_PROVE(inactive.step.has_value());
                ARIADNE_TESTING_PROVE(inactive.decision.status == (inactive_policy == &disabled
                                                                       ? ReconditioningDecisionStatus::Disabled
                                                                       : ReconditioningDecisionStatus::NotRequired));
                ARIADNE_TESTING_PROVE(inactive.step->evolve_model().domain() == domain);
                ARIADNE_TESTING_EXPECT_EQUAL(inactive.step->time_step(), hlf(h));
                ARIADNE_TESTING_EXPECT_EQUAL(inactive.auxiliary[0u].model().error().raw(), radius);
            }

            // Preparation succeeds but the subsequent prescribed physical
            // step cannot accept the supplied bound. Old history survives.
            ARIADNE_TESTING_EXPECT_EXCEPTION(controller.step_reconditioned(solver,
                                                                           ValidatedIntegrationRequest(field, first, h, insufficient_bound), enabled, {}, auxiliary));
            ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == hlf(h));
            ARIADNE_TESTING_PROVE(controller.local_suggestion().has_value() == prior_local.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(), prior_suggestions.reach.size());
            for (SizeType i = 0u; i != prior_suggestions.reach.size(); ++i) {
                ARIADNE_TESTING_PROVE(controller.suggestions().reach[i] == prior_suggestions.reach[i]);
            }
            for (SizeType i = 0u; i != prior_suggestions.endpoint.size(); ++i) {
                ARIADNE_TESTING_PROVE(controller.suggestions().endpoint[i] == prior_suggestions.endpoint[i]);
            }
            if (prior_local) {
                ARIADNE_TESTING_PROVE(controller.local_suggestion()->step_maximum_error.value() == prior_local->step_maximum_error.value());
            }

            const auto accepted = controller.step_reconditioned(solver, next, enabled, {}, auxiliary);
            ARIADNE_TESTING_PROVE(accepted.step && accepted.decision.status == ReconditioningDecisionStatus::Ready);
            ARIADNE_TESTING_PROVE(controller.last_attempt().accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(controller.last_attempt().dispatched_duration.value(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->initial_time(), first.final_time());
            ARIADNE_TESTING_PROVE(accepted.step->constant_parameter_domain() == parameters);
            ARIADNE_TESTING_PROVE(accepted.step->has_affine_continuation() == affine);
            const auto& new_domain = accepted.step->evolve_model().domain();
            ARIADNE_TESTING_PROVE(new_domain == accepted.decision.plan->target_domain());
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.decision.plan->retained_axes().size(), 2u);
            ARIADNE_TESTING_PROVE(new_domain.dimension() >= 4u);
            ARIADNE_TESTING_PROVE(new_domain[0u] == domain[0u] && new_domain[1u] == domain[1u]);
            ARIADNE_TESTING_PROVE(accepted.auxiliary[0u].domain() == new_domain && accepted.auxiliary[1u].domain() == new_domain);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.auxiliary[0u].model().error().raw(), zero);
            ARIADNE_TESTING_PROVE(first.evolve_model().domain() == domain);
            ARIADNE_TESTING_EXPECT_EQUAL(clock.model().error().raw(), radius);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->reach_time_index().value(), new_domain.dimension());
            Vector<X> sample(new_domain.dimension(), X(-1, 1, dp));
            sample[0u] = X(zero);
            sample[1u] = X(0.5_x, dp);
            const auto value = accepted.step->evolve_model()(sample);
            const X expected = X(0.125_x, dp) + X(0.5_x, dp) * X(accepted.step->final_time() - start, dp);
            ARIADNE_TESTING_PROVE(refines(expected - X(radius), value[0u]) &&
                                  refines(expected + X(radius), value[0u]));
            ARIADNE_TESTING_PROVE(refines(X(0.5_x, dp), accepted.auxiliary[1u](sample)));
            ARIADNE_TESTING_PROVE(refines(X(start, dp) - X(radius), accepted.auxiliary[0u](sample)) &&
                                  refines(X(start, dp) + X(radius), accepted.auxiliary[0u](sample)));
            // A successful restart publishes new duration history, not
            // the previously accepted shorter cap.
            ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == h);
        }
    }

    //! \brief Recondition correlated maps and reuse them on the new carried domain.
    void test_coordinated_correlated_reconditioning() {
        using namespace IntegrationDetail;
        using Scalar = ReconditioningPlan::ScalarPatch;
        const FloatDP zero(0u, dp), radius(0.015625_x, dp);
        const FloatDP target(0.0000152587890625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0.000000000931322574615478515625_x, dp));
        const SymbolicRemainderPolicy policy(32u);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const auto coordinate = Scalar::coordinate(domain, 0u, carried);
        const P polynomial({coordinate});
        const SymbolicTaylorState state(polynomial,
                                        SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero), Matrix<FloatDP>(1u, 1u, radius),
                                                                       Vector<FloatDP>(1u, zero)),
                                        policy);
        auto clock = coordinate + X(2u, dp);
        auto parameter = X(1u, dp) - coordinate;
        clock.model().set_error(Scalar::ErrorType(radius));
        parameter.model().set_error(Scalar::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch parameters(P({parameter}));
        const auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field{t + p};
        const StepSizeType h(0.03125_x);
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.0078125_x, dp)});
        const AdaptiveReconditioningPolicy blocked_policy({FloatDP(0.0078125_x, dp), 0u});
        const AdaptiveReconditioningPolicy disabled({FloatDP(0.0078125_x, dp), std::nullopt, false});
        const AdaptiveReconditioningPolicy quiet({FloatDP(1u, dp)});
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{target}, std::vector<FloatDP>{target}},
            2u, true, CoordinatedDurationConfiguration{h, 4u},
            CoordinatedLocalAccuracyConfiguration{target, 2u, true}
        };
        TaylorSeriesIntegrator series(step_maximum_error = 1e-8, order = 8);
        TaylorPicardIntegrator picard(step_maximum_error = 1e-8);
        for (auto* solver: std::vector<IntegratorBase*>{&series, &picard}) {
            solver->set_remainder_policy(policy);
            for (const auto strategy: {std::optional<AffinePreconditioningStrategy>{},
                                       std::optional{AffinePreconditioningStrategy::TRANSLATE},
                                       std::optional{AffinePreconditioningStrategy::QR}}) {
                if (strategy) {
                    solver->set_affine_preconditioning(*strategy, ExactDouble(1e-5));
                } else {
                    solver->clear_affine_preconditioning();
                }
                CoordinatedAccuracyController controller(settings);
                const auto first = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field, state, clock, parameters, suggest(hlf(h))));
                const auto next_clock = clock + first.time_step();
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field, first, next_clock, parameters, suggest(h));
                const auto prior_cap = controller.propose_maximum_duration(h);
                const auto blocked = controller.step_reconditioned(*solver, request, blocked_policy);
                ARIADNE_TESTING_PROVE(blocked.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
                ARIADNE_TESTING_PROVE(!blocked.step && !blocked.initial_clock && !blocked.parameters);
                ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(controller.propose_maximum_duration(h), prior_cap);
                for (const auto* inactive_policy: {&disabled, &quiet}) {
                    auto fork = controller;
                    const auto inactive = fork.step_reconditioned(*solver, request, *inactive_policy);
                    ARIADNE_TESTING_PROVE(inactive.step.has_value());
                    ARIADNE_TESTING_PROVE(inactive.initial_clock.has_value() && inactive.parameters.has_value());
                    ARIADNE_TESTING_PROVE(inactive.decision.status == (inactive_policy == &disabled
                                                                           ? ReconditioningDecisionStatus::Disabled
                                                                           : ReconditioningDecisionStatus::NotRequired));
                    ARIADNE_TESTING_PROVE(inactive.step->evolve_model().domain() == domain);
                    ARIADNE_TESTING_PROVE(inactive.initial_clock->domain() == domain);
                    ARIADNE_TESTING_PROVE(inactive.parameters->domain() == domain);
                    ARIADNE_TESTING_EXPECT_EQUAL(inactive.step->time_step(), prior_cap);
                }

                const auto accepted = controller.step_reconditioned(*solver, request, enabled);
                ARIADNE_TESTING_PROVE(accepted.step.has_value() && accepted.initial_clock.has_value() && accepted.parameters.has_value());
                ARIADNE_TESTING_PROVE(accepted.decision.status == ReconditioningDecisionStatus::Ready);
                ARIADNE_TESTING_PROVE(controller.last_attempt().accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(controller.last_attempt().dispatched_duration.value(), h);
                const auto& new_domain = accepted.step->evolve_model().domain();
                const auto& plan = *accepted.decision.plan;
                ARIADNE_TESTING_PROVE(new_domain == plan.target_domain());
                ARIADNE_TESTING_EXPECT_EQUAL(plan.retained_axes().size(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(plan.retained_axes().at(0u), 0u);
                ARIADNE_TESTING_PROVE(new_domain.dimension() >= 4u);
                ARIADNE_TESTING_PROVE(accepted.initial_clock->domain() == new_domain && accepted.parameters->domain() == new_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.decision.auxiliary_error_slots.size(), 2u);
                const auto clock_slot = accepted.decision.auxiliary_error_slots.at(0u).value();
                const auto parameter_slot = accepted.decision.auxiliary_error_slots.at(1u).value();
                ARIADNE_TESTING_PROVE(clock_slot != parameter_slot);
                ARIADNE_TESTING_PROVE(clock_slot >= accepted.decision.state_error_axes);
                ARIADNE_TESTING_PROVE(parameter_slot >= accepted.decision.state_error_axes);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->has_affine_continuation(), strategy.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.step->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_PROVE(!accepted.step->has_explicit_time());

                // Use both transformed maps on the next step, not the original maps.
                const auto third = controller.step(*solver, ValidatedIntegrationRequest::with_conditioning(
                                                                field, *accepted.step, *accepted.initial_clock + accepted.step->time_step(),
                                                                *accepted.parameters, suggest(h)));
                ARIADNE_TESTING_PROVE(third.evolve_model().domain() == new_domain);
                ARIADNE_TESTING_EXPECT_EQUAL(third.has_affine_continuation(), strategy.has_value());
                const X before(first.time_step(), dp);
                const X elapsed(first.time_step() + accepted.step->time_step() + third.time_step(), dp);
                for (const X& sample: {X(-0.125_x, dp), X(zero), X(0.125_x, dp)}) {
                    Vector<X> point(new_domain.dimension(), X(-1, 1, dp));
                    point[0u] = sample;
                    const X centre = sample + 3 * elapsed + sqr(elapsed) / 2;
                    const X uncertainty = X(radius) + 2 * X(radius) * elapsed;
                    const auto value = third.symbolic_continuation()->evolve_model()(point)[0u];
                    ARIADNE_TESTING_PROVE(refines(centre - uncertainty, value) && refines(centre + uncertainty, value));
                    // Even with the inherited independent radii, a resampled
                    // clock/parameter polynomial would add a spurious width.
                    ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() <
                                          (2 * uncertainty + X(0.0009765625_x, dp)).upper_raw());
                    const X start_clock = X(2u, dp) + sample + before;
                    const X fixed_parameter = X(1u, dp) - sample;
                    point[1u + clock_slot] = X(1u, dp);
                    point[1u + parameter_slot] = X(-1, dp);
                    ARIADNE_TESTING_PROVE(refines(start_clock + X(radius), (*accepted.initial_clock)(point)));
                    ARIADNE_TESTING_PROVE(refines(fixed_parameter - X(radius), (*accepted.parameters)(point)[0u]));
                }
                ARIADNE_TESTING_PROVE(first.evolve_model().domain() == domain);
                ARIADNE_TESTING_EXPECT_EQUAL(clock.model().error().raw(), radius);
                ARIADNE_TESTING_EXPECT_EQUAL(parameter.model().error().raw(), radius);
            }
        }
    }

    void test_reparameterized_symbolic_request() {
        const BoxDomainType domain{
            {-1, 1}
        };
        const P identity = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        const auto coordinate = identity.get(0u);
        const SymbolicRemainderPolicy policy(8u);
        const auto state = SymbolicTaylorState::from_taylor_function(join(coordinate, -coordinate), policy);
        const auto reconditioned = expose_remainder(discard_terms(state, {MultiIndex{1u}}), 0u);

        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, 0);
        const EffectiveVectorMultivariateFunction field{zero, zero};
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType h(0.125_x), start(2u);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& common = solver;
        const ValidatedIntegrationRequest request(field, reconditioned, suggest(h), start);
        ARIADNE_TESTING_EXPECT_EXCEPTION(common.step(request));

        solver.set_remainder_policy(policy);
        const auto first = common.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
        ARIADNE_TESTING_PROVE(first.evolve_model().domain() == domain);
        const auto next = common.step(ValidatedIntegrationRequest(field, first, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
        ARIADNE_TESTING_PROVE(next.evolve_model().domain() == domain);
        const auto* symbolic = next.symbolic_continuation();
        ARIADNE_TESTING_PROVE(symbolic != nullptr);
        if (symbolic != nullptr) {
            const auto& remainder = symbolic->evolve_model().symbolic_remainder();
            const Vector<FloatDP> sum(2u, FloatDP(1u, dp));
            const Vector<FloatDP> x_row({FloatDP(1u, dp), FloatDP(0u, dp)});
            ARIADNE_TESTING_PROVE(remainder.support(sum).raw() < FloatDP(0.0009765625_x, dp));
            ARIADNE_TESTING_PROVE(remainder.support(x_row).raw() >= FloatDP(1u, dp));
        }

        solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
        const auto rotated = common.step(ValidatedIntegrationRequest(field, next, h, bound));
        ARIADNE_TESTING_PROVE(rotated.has_affine_continuation());
        ARIADNE_TESTING_PROVE(rotated.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_PROVE(rotated.evolve_model().domain() == domain);
    }

    //! \brief Transport the same uncertain x through two shears via the common result.
    void test_configured_symbolic_remainder() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction field = {0 * x, x};
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const FloatDP radius(0.03125_x, dp);
        auto initial = P::identity(domain, TrivialSweeper<FloatDP>(dp));
        initial.model(0u).set_error(P::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(initial);
        const StepSizeType h(0.125_x), start(2u);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& common = solver;
        const ValidatedIntegrationRequest request(field, mapping, suggest(h), start);
        ARIADNE_TESTING_PROVE(std::holds_alternative<IntervalRemainderPolicy>(solver.remainder_policy()));
        ARIADNE_TESTING_PROVE(common.step(request).symbolic_continuation() == nullptr);

        solver.set_remainder_policy(SymbolicRemainderPolicy(8u));
        const auto first = common.step(request);
        IntegrationDetail::SweepingStepProfile profile;
        profile.enable_symbolic_samples();
        const auto diagnosed = [&] {
            const IntegrationDetail::ScopedSweepingStepProfile scope(&profile);
            return common.step(request);
        }();
        using IntegrationDetail::SweepingStage;
        ARIADNE_TESTING_PROVE(profile.entries[static_cast<std::size_t>(SweepingStage::LocalFlow)] > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.entries[static_cast<std::size_t>(SweepingStage::Reach)], first.reach_models().size());
        ARIADNE_TESTING_EXPECT_EQUAL(profile.entries[static_cast<std::size_t>(SweepingStage::Endpoint)], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.entries[static_cast<std::size_t>(SweepingStage::IntervalComposition)], 0u);
        ARIADNE_TESTING_PROVE(IntegrationDetail::ScopedSweepingStepProfile::current() == nullptr);
        ARIADNE_TESTING_PROVE(TaylorCompositionDetail::active<FloatDP::PrecisionType> == nullptr);
        ARIADNE_TESTING_PROVE(profile.composition(SweepingStage::Reach).compositions > 0u);
        ARIADNE_TESTING_PROVE(profile.composition(SweepingStage::Endpoint).compositions > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.composition(SweepingStage::IntervalComposition).compositions, 0u);
        const auto& reach_samples = profile.composition(SweepingStage::Reach).symbolic_samples;
        const auto& endpoint_samples = profile.composition(SweepingStage::Endpoint).symbolic_samples;
        ARIADNE_TESTING_EXPECT_EQUAL(reach_samples.size(), first.reach_models().size());
        ARIADNE_TESTING_EXPECT_EQUAL(endpoint_samples.size(), 1u);
        ARIADNE_TESTING_PROVE(profile.composition(SweepingStage::LocalFlow).symbolic_samples.empty());
        if (endpoint_samples.size() == 1u && first.symbolic_continuation() != nullptr) {
            const auto& sample = endpoint_samples.front();
            const auto& endpoint = first.symbolic_continuation()->evolve_model();
            ARIADNE_TESTING_EXPECT_EQUAL(sample.scalars.size(), endpoint.result_size());
            ARIADNE_TESTING_EXPECT_EQUAL(sample.terms.size(), endpoint.result_size());
            if (sample.terms.size() == endpoint.result_size()) {
                for (SizeType i = 0u; i != endpoint.result_size(); ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(sample.terms[i], endpoint.polynomial_part().model(i).number_of_terms());
                }
            }
        }
        for (const auto& composition: profile.compositions) {
            ARIADNE_TESTING_EXPECT_EQUAL(composition.precision_mismatches, 0u);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(diagnosed.time_step(), first.time_step());
        ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(diagnosed.evolve_model().range())) ==
                              cast_exact_box(UpperBoxType(first.evolve_model().range())));
        ARIADNE_TESTING_PROVE(first.symbolic_continuation() != nullptr);
        std::unique_ptr<IntegratorBase> continued(solver.clone());
        ARIADNE_TESTING_PROVE(std::holds_alternative<SymbolicRemainderPolicy>(continued->remainder_policy()));
        const auto second = continued->step(ValidatedIntegrationRequest(field, first, h, bound));
        const auto* symbolic = second.symbolic_continuation();
        ARIADNE_TESTING_PROVE(symbolic != nullptr);
        if (symbolic == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(second.directional_continuations().empty());
        ARIADNE_TESTING_PROVE(!second.has_affine_continuation());
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(symbolic->reach_models().size(), second.reach_models().size());
        ARIADNE_TESTING_PROVE(symbolic->evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(!symbolic->reach_sections(second.initial_time() + hlf(h)).empty());
        ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, 8u);

        const auto elapsed = FloatDP(first.time_step() + second.time_step(), dp);
        const Vector<FloatDP> difference({-elapsed, FloatDP(1u, dp)});
        const auto& remainder = symbolic->evolve_model().symbolic_remainder();
        ARIADNE_TESTING_PROVE(remainder.number_of_generators() > 0u);
        const Vector<FloatDP> x_row({FloatDP(1u, dp), FloatDP(0u, dp)});
        ARIADNE_TESTING_PROVE(remainder.support(x_row).raw() >= radius);
        const auto difference_support = remainder.support(difference);
        ARIADNE_TESTING_PROVE(difference_support.raw() < FloatDP(0.0009765625_x, dp));
        const auto boxed_endpoint = second.evolve_model()(Vector<X>(2u, X(0u, dp)));
        const auto boxed_difference = boxed_endpoint[1u] - X(elapsed) * boxed_endpoint[0u];
        ARIADNE_TESTING_PROVE(boxed_difference.upper_raw() > FloatDP(0.0009765625_x, dp));

        continued->set_remainder_policy(SymbolicRemainderPolicy(0u));
        const auto reduced = continued->step(ValidatedIntegrationRequest(field, second, h, bound));
        const auto* reduced_symbolic = reduced.symbolic_continuation();
        ARIADNE_TESTING_PROVE(reduced_symbolic != nullptr);
        if (reduced_symbolic != nullptr) {
            ARIADNE_TESTING_EXPECT_EQUAL(reduced_symbolic->evolve_model().symbolic_remainder().number_of_generators(), 0u);
        }
        continued->set_remainder_policy(IntervalRemainderPolicy{});
        const auto ordinary = continued->step(ValidatedIntegrationRequest(field, second, h, bound));
        ARIADNE_TESTING_PROVE(ordinary.symbolic_continuation() == nullptr);
        ARIADNE_TESTING_PROVE(ordinary.evolve_model().domain() == domain);

        // The explicit helper keeps its caller's budget even on a configured solver.
        const auto explicit_step = symbolic_flow_step(solver, field, initial_state(), h, bound);
        ARIADNE_TESTING_EXPECT_EQUAL(explicit_step.evolve_model().remainder_policy().max_generators, 32u);
    }

    //! \brief Test nonlinear continuation against x'=y^2, y'=0 with a shared initial error.
    //! \details At the centre of the original polynomial domain, initial states
    //! (r,r) evolve to (r+t*r^2,r). The projected error must cover these
    //! values while retaining a substantially tighter difference than a box.
    //! \brief A null profile disables diagnostics but still restores the enclosing scope.
    void test_sweeping_profile_null_scope() {
        using IntegrationDetail::ScopedSweepingStepProfile;
        using IntegrationDetail::SweepingStepProfile;
        ARIADNE_TESTING_PROVE(ScopedSweepingStepProfile::current() == nullptr);
        SweepingStepProfile profile;
        {
            const ScopedSweepingStepProfile outer(&profile);
            ARIADNE_TESTING_PROVE(ScopedSweepingStepProfile::current() == &profile);
            {
                const ScopedSweepingStepProfile disabled(nullptr);
                ARIADNE_TESTING_PROVE(ScopedSweepingStepProfile::current() == nullptr);
            }
            ARIADNE_TESTING_PROVE(ScopedSweepingStepProfile::current() == &profile);
        }
        ARIADNE_TESTING_PROVE(ScopedSweepingStepProfile::current() == nullptr);
    }

    //! \brief Sweeping stage names identify the disjoint benchmark counters.
    void test_sweeping_profile_stage_names() {
        using IntegrationDetail::sweeping_stage_name;
        using IntegrationDetail::SweepingStage;
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::Other)), "other");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::LocalFlow)), "local-flow");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::Reach)), "reach");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::Endpoint)), "endpoint");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::IntervalComposition)), "interval-composition");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::Assembly)), "assembly");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(sweeping_stage_name(SweepingStage::Count)), "unknown");
    }

    //! \brief A degenerate source interval is lifted as-is, without the [-1,1] chart change.
    void test_structural_flow_coordinate_degenerate_interval() {
        using IntegrationDetail::structural_flow_coordinate;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{{IntervalDomainType(0.25_x, 0.5_x)}};
        BoxDomainType outer = domain;
        const auto lifted = structural_flow_coordinate(domain, 0u, 0u, outer, sweeper);
        ARIADNE_TESTING_PROVE(outer == domain);
        ARIADNE_TESTING_PROVE(lifted.domain() == domain);
        const BoxDomainType degenerate{{IntervalDomainType(0.5_x, 0.5_x)}};
        BoxDomainType outer_degenerate = degenerate;
        const auto point = structural_flow_coordinate(degenerate, 0u, 0u, outer_degenerate, sweeper);
        ARIADNE_TESTING_PROVE(outer_degenerate == degenerate);
        ARIADNE_TESTING_PROVE(point.domain() == degenerate);
    }

    //! \brief The batched native argument construction retains the exact
    //! stored operands of the former sequence of scalar joins.
    template<class Raw>
    void check_batched_native_flow_arguments(typename Raw::PrecisionType precision) {
        using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        using IntegrationDetail::carried_flow_arguments;
        using IntegrationDetail::structural_flow_coordinate;
        const Raw threshold(0x1p-40_x, precision);
        const Sweeper<Raw> sweeper = GradedPolicySweeper<Raw>(
            precision, 6u, GradedSweepMode::Threshold, threshold);
        const ExactBoxType states{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{
            IntervalDomainType(FloatDP(0.5_x, dp), FloatDP(ExactDouble(0.7500000000000001), dp))};
        const auto domain = product(states, parameters);
        auto state = Model::projection(domain, range(0u, 1u), sweeper);
        state.model(0u).set_error(Error<Raw>(Raw(0x1p-20_x, precision)));
        const ValidatedVectorMultivariateFunctionPatch previous(state);
        const IntervalDomainType clock(
            FloatDP(ExactDouble(0.5302289774309308), dp),
            FloatDP(ExactDouble(0.5453434661463962), dp));
        const ExactBoxType inputs{{-1, 1}};
        const auto compare = [&](const ExactBoxType& local, std::optional<SizeType> time,
                                 const ExactBoxType& appended, const std::vector<SizeType>& coordinates) {
            auto expected_chart = local;
            auto expected = appended.dimension() ? embed(previous, appended) : previous;
            for (SizeType i = 0u; i != coordinates.size(); ++i) {
                const auto* native = dynamic_cast<const Model*>(expected.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                const auto value = structural_flow_coordinate(
                    native->domain(), coordinates[i], i + 1u, expected_chart, native->properties());
                expected = join(expected, ValidatedScalarMultivariateFunctionPatch(value));
            }
            auto actual_chart = local;
            const auto actual = carried_flow_arguments<Model>(previous, local, parameters, time, nullptr, &actual_chart);
            ARIADNE_TESTING_PROVE(actual_chart == expected_chart);
            const auto* reference = dynamic_cast<const Model*>(expected.raw_pointer());
            const auto* result = dynamic_cast<const Model*>(actual.raw_pointer());
            ARIADNE_TESTING_REQUIRE(reference != nullptr && result != nullptr);
            auto concrete_chart = local;
            const auto concrete = carried_flow_arguments<Model, true>(
                previous, local, parameters, time, nullptr, &concrete_chart);
            ARIADNE_TESTING_PROVE(concrete_chart == expected_chart);
            ARIADNE_TESTING_PROVE(concrete.domain() == reference->domain());
            ARIADNE_TESTING_PROVE(concrete.precision() == precision);
            ARIADNE_TESTING_REQUIRE(concrete.result_size() == reference->result_size());
            ARIADNE_TESTING_PROVE(result->domain() == reference->domain());
            ARIADNE_TESTING_PROVE(result->precision() == precision);
            ARIADNE_TESTING_REQUIRE(result->result_size() == reference->result_size());
            for (SizeType i = 0u; i != result->result_size(); ++i) {
                ARIADNE_TESTING_PROVE(same(concrete.model(i).expansion(), reference->model(i).expansion()));
                ARIADNE_TESTING_PROVE(concrete.model(i).error().raw() == reference->model(i).error().raw());
                ARIADNE_TESTING_PROVE(concrete.model(i).sweeper().hard_degree_cap() ==
                                      reference->model(i).sweeper().hard_degree_cap());
                ARIADNE_TESTING_PROVE(concrete.model(i).sweeper().absolute_sweep_threshold() ==
                                      reference->model(i).sweeper().absolute_sweep_threshold());
                ARIADNE_TESTING_PROVE(same(result->model(i).expansion(), reference->model(i).expansion()));
                ARIADNE_TESTING_PROVE(result->model(i).error().raw() == reference->model(i).error().raw());
                ARIADNE_TESTING_PROVE(result->model(i).sweeper().hard_degree_cap() ==
                                      reference->model(i).sweeper().hard_degree_cap());
                ARIADNE_TESTING_PROVE(result->model(i).sweeper().absolute_sweep_threshold() ==
                                      reference->model(i).sweeper().absolute_sweep_threshold());
            }
        };
        // Time before and after the persistent parameter, plus a fresh
        // input suffix and the independent endpoint without elapsed time.
        const auto appended = product(ExactBoxType{clock}, inputs);
        compare(product(product(product(states, clock), parameters), inputs), 1u, appended, {2u, 1u, 3u});
        compare(product(product(product(states, parameters), clock), inputs), 2u, appended, {1u, 2u, 3u});
        compare(domain, std::nullopt, ExactBoxType(0u), {1u});
        // With no explicit parameter or time outputs, the carried chart
        // may still contain independent uncertainty coordinates.
        auto endpoint_chart = states;
        const auto endpoint = carried_flow_arguments<Model, true>(
            previous, states, ExactBoxType(0u), std::nullopt, nullptr, &endpoint_chart);
        ARIADNE_TESTING_PROVE(endpoint_chart == states);
        ARIADNE_TESTING_PROVE(endpoint.domain() == state.domain());
        ARIADNE_TESTING_PROVE(endpoint.precision() == precision);
        ARIADNE_TESTING_REQUIRE(endpoint.result_size() == state.result_size());
        ARIADNE_TESTING_PROVE(same(endpoint.model(0u).expansion(), state.model(0u).expansion()));
        ARIADNE_TESTING_PROVE(endpoint.model(0u).error().raw() == state.model(0u).error().raw());
        ARIADNE_TESTING_PROVE(endpoint.model(0u).sweeper().hard_degree_cap() ==
                              state.model(0u).sweeper().hard_degree_cap());
        ARIADNE_TESTING_PROVE(endpoint.model(0u).sweeper().absolute_sweep_threshold() ==
                              state.model(0u).sweeper().absolute_sweep_threshold());
    }

    void test_batched_native_flow_arguments() {
        check_batched_native_flow_arguments<FloatDP>(dp);
        check_batched_native_flow_arguments<FloatMP>(MultiplePrecision(128_bits));
    }

    //! \brief Retain only the exact full-chart state observation, never its
    //! proposal hull or a replacement for a proper subleaf.
    template<class Raw>
    void check_retained_carried_state_observation(typename Raw::PrecisionType precision) {
        using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        using RangeBox = typename Model::RangeType;
        using namespace IntegrationDetail;
        const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(precision);
        const ExactBoxType states{{-1, 1}};
        const ExactBoxType parameters{{0, 1}};
        const auto chart = product(states, parameters);
        auto mapping = Model::projection(chart, range(0u, 1u), sweeper);
        mapping.model(0u).set_error(Error<Raw>(Raw(0x1p-10_x, precision)));
        const auto leaf = chart.split(0u).first;
        const std::optional<RangeBox> retained(carried_argument_range(mapping, chart, chart));
        SizeType evaluations = 0u;
        const auto observe = [&](const ExactBoxType& domain, const std::optional<RangeBox>& evidence) {
            return carried_state_observation_for_leaf(chart, domain, evidence, [&]() {
                ++evaluations;
                return carried_argument_range(mapping, chart, domain);
            });
        };
        const auto full = observe(chart, retained);
        ARIADNE_TESTING_PROVE(evaluations == 0u);
        const auto restricted = observe(leaf, retained);
        ARIADNE_TESTING_PROVE(evaluations == 1u);
        const auto fresh = observe(chart, std::nullopt);
        ARIADNE_TESTING_PROVE(evaluations == 2u);
        ARIADNE_TESTING_PROVE(full[0u].lower_bound().raw() == fresh[0u].lower_bound().raw());
        ARIADNE_TESTING_PROVE(full[0u].upper_bound().raw() == fresh[0u].upper_bound().raw());
        ARIADNE_TESTING_PROVE(restricted[0u].upper_bound().raw() < full[0u].upper_bound().raw());
        for (const auto& domain : {chart, leaf}) {
            const auto expected = carried_state_parameter_range(mapping, parameters, domain);
            const auto actual = carried_state_parameter_range(mapping, parameters, domain, nullptr, retained);
            ARIADNE_TESTING_REQUIRE(actual.dimension() == expected.dimension());
            for (SizeType i = 0u; i != actual.dimension(); ++i) {
                ARIADNE_TESTING_PROVE(actual[i].lower_bound().raw().precision() == precision);
                ARIADNE_TESTING_PROVE(actual[i].upper_bound().raw().precision() == precision);
                ARIADNE_TESTING_PROVE(actual[i].lower_bound().raw() == expected[i].lower_bound().raw());
                ARIADNE_TESTING_PROVE(actual[i].upper_bound().raw() == expected[i].upper_bound().raw());
            }
        }
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const std::optional<ExactBoxType> evidence(carried_argument_observation(erased, chart, chart));
            for (const auto& domain : {chart, leaf}) {
                const auto direct = carried_argument_observation(erased, chart, domain);
                const auto reused = carried_state_observation_for_leaf(chart, domain, evidence,
                    [&]() { return carried_argument_observation(erased, chart, domain); });
                ARIADNE_TESTING_PROVE(reused == direct);
                const CarriedStateObservation observation{reused, domain};
                const auto combined = carried_state_parameter_observation_with_parameters(
                    erased, parameters, observation, nullptr);
                ARIADNE_TESTING_PROVE(combined == carried_state_parameter_observation(erased, parameters, domain));
                const auto conditioned = parameters.split(0u).first;
                const auto combined_conditioned = carried_state_parameter_observation_with_parameters(
                    erased, parameters, observation, &conditioned);
                ARIADNE_TESTING_PROVE(combined_conditioned == product(direct, conditioned));
            }
            // A conditioned state chart may have no persistent parameter axis.
            const ValidatedVectorMultivariateFunctionPatch state_only(Model::identity(states, sweeper));
            const auto state_range = carried_argument_observation(state_only, states, states);
            const CarriedStateObservation state_observation{state_range, states};
            const auto conditioned = parameters.split(0u).first;
            ARIADNE_TESTING_PROVE(carried_state_parameter_observation_with_parameters(
                state_only, parameters, state_observation, &conditioned) == product(state_range, conditioned));
            // Fixed parameters must follow a split of their own axis as well.
            const auto parameter_leaf = chart.split(1u).first;
            const CarriedStateObservation parameter_observation{
                carried_argument_observation(erased, chart, parameter_leaf), parameter_leaf};
            ARIADNE_TESTING_PROVE(carried_state_parameter_observation_with_parameters(
                erased, parameters, parameter_observation, nullptr) ==
                carried_state_parameter_observation(erased, parameters, parameter_leaf));
        }
    }

    void test_retained_carried_state_observation() {
        check_retained_carried_state_observation<FloatDP>(dp);
        check_retained_carried_state_observation<FloatMP>(MultiplePrecision(128_bits));
    }

    void test_nonlinear_solver() {
        const auto initial = initial_state();
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {
            sqr(y), EffectiveScalarMultivariateFunction::constant(2u, 0)};
        const StepSizeType h(0.125_x);
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto first = symbolic_flow_step(solver, field, initial, h, bound);
        const auto second = symbolic_flow_step(solver, field, first.evolve_model(), h, bound, first.final_time());
        const Vector<X> centre(2u, X(0u, dp));
        const auto end = second.evolve_model()(centre);
        ARIADNE_TESTING_PROVE(end[0u].lower_raw() <= FloatDP(-0.031005859375_x, dp));
        ARIADNE_TESTING_PROVE(end[0u].upper_raw() >= FloatDP(0.031494140625_x, dp));
        ARIADNE_TESTING_PROVE(end[1u].lower_raw() <= FloatDP(-0.03125_x, dp));
        ARIADNE_TESTING_PROVE(end[1u].upper_raw() >= FloatDP(0.03125_x, dp));
        Matrix<FloatDP> difference(1u, 2u, FloatDP(1u, dp));
        difference[0u][1u] = FloatDP(-1, dp);
        const auto projected = second.evolve_model().linear_image(difference)(centre);
        ARIADNE_TESTING_PROVE(projected[0u].lower_raw() <= FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(projected[0u].upper_raw() >= FloatDP(0.000244140625_x, dp));
        ARIADNE_TESTING_PROVE(projected[0u].upper_raw() < FloatDP(0.015625_x, dp));
        ARIADNE_TESTING_PROVE(projected[0u].lower_raw() > FloatDP(-0.015625_x, dp));
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == initial.domain());
    }

    //! \brief Preserve the same parameter and absolute-time coordinate over two steps.
    //! \details For x'=t+a, x(t)=x0+(t-t0)*a+(t*t-t0*t0)/2.
    void test_timed_solver() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {  0.25_x,   0.5_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const P coordinates = P::identity(domain, sweeper);
        const auto initial = make_taylor_function_with_remainder(
            P({coordinates[0u]}), SymbolicRemainderPolicy(32u));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {time + parameter};
        const StepSizeType start(0.5_x);
        const StepSizeType h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        };
        const TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto first = symbolic_flow_step(solver, field, initial, start, h, parameters, bound);
        const auto second = symbolic_flow_step(solver, field, first.evolve_model(),
                                               first.final_time(), h, parameters, bound);
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), StepSizeType(0u));
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.75_x));
        const Vector<X> low({X(0u, dp), X(0.25_x, dp)});
        const Vector<X> high({X(0u, dp), X(0.5_x, dp)});
        const auto end_low = second.evolve_model()(low);
        const auto end_high = second.evolve_model()(high);
        ARIADNE_TESTING_PROVE(end_low[0u].lower_raw() <= FloatDP(0.21875_x, dp));
        ARIADNE_TESTING_PROVE(end_low[0u].upper_raw() >= FloatDP(0.21875_x, dp));
        ARIADNE_TESTING_PROVE(end_high[0u].lower_raw() <= FloatDP(0.28125_x, dp));
        ARIADNE_TESTING_PROVE(end_high[0u].upper_raw() >= FloatDP(0.28125_x, dp));
        ARIADNE_TESTING_PROVE(end_low[0u].upper_raw() < end_high[0u].lower_raw());
        const auto section = second.reach_section(StepSizeType(0.6875_x))(low);
        ARIADNE_TESTING_PROVE(section[0u].lower_raw() <= FloatDP(0.158203125_x, dp));
        ARIADNE_TESTING_PROVE(section[0u].upper_raw() >= FloatDP(0.158203125_x, dp));
        const auto common = second.materialize();
        ARIADNE_TESTING_PROVE(common.has_explicit_time());
        ARIADNE_TESTING_PROVE(common.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(common.reach_time_index().value(), 2u);

        TaylorSeriesIntegrator configured(solver);
        configured.set_remainder_policy(SymbolicRemainderPolicy(32u));
        const ExactBoxType states{
            {-0.125_x, 0.125_x}
        };
        const auto first_configured = configured.step(
            ValidatedIntegrationRequest(field, states, start, h, parameters, bound));
        const auto second_configured = configured.step(
            ValidatedIntegrationRequest(field, first_configured, h, bound));
        const auto embedded = embed(first.evolve_model(), BoxDomainType{
                                                              {-1, 1}
        });
        const auto restarted = configured.step(
            ValidatedIntegrationRequest(field, embedded, first.final_time(), h, parameters, bound));
        ARIADNE_TESTING_PROVE(restarted.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(restarted.evolve_model().domain() == embedded.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(restarted.final_time(), second_configured.final_time());

        configured.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
        const auto rotated = configured.step(
            ValidatedIntegrationRequest(field, first.evolve_model(), first.final_time(), h, parameters, bound));
        ARIADNE_TESTING_PROVE(rotated.has_affine_continuation());
        ARIADNE_TESTING_PROVE(rotated.symbolic_continuation() != nullptr);
        ARIADNE_TESTING_PROVE(rotated.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(rotated.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(refines(X(0.21875_x, dp), rotated.evolve_model()(low)[0u]));

        ARIADNE_TESTING_PROVE(second_configured.has_explicit_time());
        ARIADNE_TESTING_PROVE(second_configured.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(second_configured.final_time(), StepSizeType(0.75_x));
        const auto* symbolic = second_configured.symbolic_continuation();
        ARIADNE_TESTING_PROVE(symbolic != nullptr);
        if (symbolic != nullptr) {
            ARIADNE_TESTING_PROVE(symbolic->evolve_model().domain() == domain);
            ARIADNE_TESTING_PROVE(refines(X(0.21875_x, dp), symbolic->evolve_model()(low)[0u]));
            ARIADNE_TESTING_PROVE(refines(X(0.28125_x, dp), symbolic->evolve_model()(high)[0u]));
        }
    }

    //! \brief Timed equations with or without fixed parameters share the explicit controller.
    void test_coordinated_timed_solver() {
        check_coordinated_timed_solver(std::nullopt);
    }

    //! \brief Run the same analytic matrix on both native affine orientations.
    void test_coordinated_affine_timed_solvers() {
        for (auto orientation: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            check_coordinated_timed_solver(orientation);
        }
    }

    void check_coordinated_timed_solver(std::optional<AffinePreconditioningStrategy> orientation) {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), radius(0.015625_x, dp);
        const FloatDP local_limit(0.0000152587890625_x, dp);
        const FloatDP reach_limit(0.001953125_x, dp), endpoint_limit(0.0009765625_x, dp);
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const BoxDomainType parametric_domain{
            {-0.125_x, 0.125_x},
            {  0.25_x,   0.5_x}
        };
        const BoxDomainType state_domain{
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType fixed_parameters{
            {0.25_x, 0.5_x}
        };
        const ExactBoxType no_parameters(0u);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 4u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(32u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const auto second_argument = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const StepSizeType start(0.5_x), h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        };
        const Sweeper<FloatDP> native = GradedPolicySweeper<FloatDP>(dp, 8u, GradedSweepMode::Threshold, threshold);
        const StepMaximumError native_error(0.0009765625);
        TaylorPicardIntegrator picard(native_error, native, lipschitz_tolerance = 0.5_x,
                                      minimum_temporal_order = 0, maximum_temporal_order = 16);
        GradedTaylorPicardIntegrator graded_picard(native_error, Order(8u), StepSweepThreshold(threshold.get_d()));
        TaylorSeriesIntegrator series(native_error, native, lipschitz_tolerance = 0.5_x, Order(8u));
        TaylorSeriesBounderIntegrator bounder(native_error, native, lipschitz_tolerance = 0.5_x, Order(8u));
        GradedTaylorSeriesIntegrator graded_series(native_error, native);
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
                                                TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        auto original_series = graded_series;
        original_series.set_minimum_spacial_order(5u);
        original_series.set_maximum_spacial_order(5u);
        original_series.set_minimum_temporal_order(5u);
        original_series.set_maximum_temporal_order(5u);
        original_series.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        std::vector<IntegratorBase*> solvers{&picard, &graded_picard, &series, &bounder, &graded_series,
                                             &exponential, &posterior};
        if (orientation) {
            solvers.push_back(&original_series);
        }
        const CoordinatedAccuracyConfiguration configuration{
            CoordinatedAccuracyTargets{std::vector<FloatDP>{reach_limit}, std::vector<FloatDP>{endpoint_limit}},
            2u, true, CoordinatedDurationConfiguration{h, 2u},
            CoordinatedLocalAccuracyConfiguration{local_limit, 2u, true}
        };
        for (auto* solver: solvers) {
            solver->set_remainder_policy(policy);
            if (orientation) {
                solver->set_affine_preconditioning(*orientation, ExactDouble(1e-5));
            }
            const bool elapsed_chart = solver == &exponential || solver == &posterior;
            const auto baseline = solver->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(baseline.has_value());
            CoordinatedAccuracyController controller(configuration);
            for (const unsigned scenario: {0u, 1u, 2u}) {
                // Preserve both existing parameterized cases and exercise a
                // third field with an explicit clock but no fixed parameters.
                const bool timed = scenario != 1u;
                const bool parametric = scenario != 2u;
                const auto& domain = parametric ? parametric_domain : state_domain;
                const auto& parameters = parametric ? fixed_parameters : no_parameters;
                const P coordinates = P::identity(domain, carried);
                const P polynomial = parametric ? P({coordinates[0u] + coordinates[1u] - X(0.375_x, dp)})
                                                : P({coordinates[0u]});
                const SymbolicTaylorState initial(polynomial,
                                                  SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero), Matrix<FloatDP>(1u, 1u, radius),
                                                                                 Vector<FloatDP>(1u, zero)),
                                                  policy);
                // Changing the field or parameter domain requires an explicit history reset.
                controller.reset_history();
                ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty());
                ARIADNE_TESTING_PROVE(!controller.local_suggestion().has_value());
                ARIADNE_TESTING_PROVE(controller.propose_maximum_duration(h) == h);
                const EffectiveVectorMultivariateFunction field = {timed && parametric ? time + parameter : second_argument};
                const auto check_section = [&](const SymbolicTaylorState& section, const StepSizeType& instant) {
                    ARIADNE_TESTING_PROVE(section.domain() == domain);
                    if (!parametric) {
                        // x'=t: x(t)=x0+(t^2-t0^2)/2, with the original
                        // inherited symbolic radius and no parameter axis.
                        const X integral = (sqr(X(instant, dp)) - sqr(X(start, dp))) * X(0.5_x, dp);
                        const X left(-0.125_x, dp), right(0.125_x, dp);
                        const auto left_value = section(Vector<X>({left}));
                        const auto right_value = section(Vector<X>({right}));
                        ARIADNE_TESTING_PROVE(left_value[0u].upper_raw() < right_value[0u].lower_raw());
                        for (const auto& x0: {left, X(zero), right}) {
                            const auto value = section(Vector<X>({x0}));
                            const X exact = x0 + integral;
                            ARIADNE_TESTING_PROVE(value[0u].lower_raw() <= (exact - X(radius)).lower_raw());
                            ARIADNE_TESTING_PROVE(value[0u].upper_raw() >= (exact + X(radius)).upper_raw());
                        }
                        return;
                    }
                    const X elapsed(instant - start, dp);
                    const auto low = section(Vector<X>({X(zero), X(0.25_x, dp)}));
                    const auto high = section(Vector<X>({X(zero), X(0.5_x, dp)}));
                    ARIADNE_TESTING_PROVE(low[0u].upper_raw() < high[0u].lower_raw());
                    for (const auto& a: {X(0.25_x, dp), X(0.5_x, dp)}) {
                        X exact = a - X(0.375_x, dp) + a * elapsed;
                        if (timed) {
                            exact = exact + (sqr(X(instant, dp)) - sqr(X(start, dp))) * X(0.5_x, dp);
                        }
                        const auto value = section(Vector<X>({X(zero), a}));
                        ARIADNE_TESTING_PROVE(value[0u].lower_raw() <= (exact - X(radius)).lower_raw());
                        ARIADNE_TESTING_PROVE(value[0u].upper_raw() >= (exact + X(radius)).upper_raw());
                    }
                };
                const auto check_step = [&](const ValidatedIntegrationStep& step) {
                    const auto& attempt = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(attempt.accepted);
                    ARIADNE_TESTING_PROVE(step.has_explicit_time());
                    ARIADNE_TESTING_PROVE(step.constant_parameter_domain() == parameters);
                    ARIADNE_TESTING_PROVE(step.reach_time_offset() == (elapsed_chart ? step.initial_time() : StepSizeType(0u)));
                    ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_index().value(), domain.dimension());
                    ARIADNE_TESTING_PROVE(step.evolve_model().domain() == domain);
                    ARIADNE_TESTING_PROVE(attempt.local_duration.value() == step.time_step());
                    ARIADNE_TESTING_PROVE(step.has_affine_continuation() == orientation.has_value());
                    ARIADNE_TESTING_PROVE(attempt.affine_record.has_value() == orientation.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(attempt.record.reaches.size(), orientation ? 0u : step.reach_models().size());
                    ARIADNE_TESTING_PROVE(attempt.local.has_value());
                    const auto check_record = [&](const CompositionAccuracyRecord& record, const FloatDP& limit) {
                        const auto native_radius = record.allocation.local_errors.at(0u);
                        const auto horner = record.composition.attempts.at(0u).back().raw();
                        ARIADNE_TESTING_PROVE(is_finite(native_radius) && native_radius >= zero);
                        ARIADNE_TESTING_PROVE(record.allocation.total_targets.at(0u) == limit);
                        ARIADNE_TESTING_PROVE(record.allocation.horner_targets.at(0u) == (X(limit) - X(native_radius)).lower_raw());
                        ARIADNE_TESTING_PROVE(horner <= record.allocation.horner_targets.at(0u));
                        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) == (X(native_radius) + X(horner)).upper_raw());
                        ARIADNE_TESTING_PROVE(record.certified_scalar_errors.at(0u) <= limit);
                    };
                    if (orientation) {
                        const auto& affine = attempt.affine_record.value();
                        ARIADNE_TESTING_PROVE(!attempt.record.endpoint);
                        ARIADNE_TESTING_EXPECT_EQUAL(affine.reaches.size(), step.reach_models().size());
                        ARIADNE_TESTING_PROVE(step.affine_continuation()->strategy == *orientation);
                        ARIADNE_TESTING_PROVE(step.affine_continuation()->state.parameter_domain() == domain);
                        ARIADNE_TESTING_PROVE(step.affine_continuation()->state.symbolic_mapping() != nullptr);
                        const auto check_affine_record = [&](const AffineCompositionAccuracyRecord& record,
                                                             const FloatDP& limit,
                                                             const std::vector<FloatDP>* inspected) {
                            const auto& certificate = record.composition;
                            ARIADNE_TESTING_PROVE(record.accepted && certificate.physical_certified);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.physical_targets.size(), 1u);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.native_local_errors.size(), 1u);
                            ARIADNE_TESTING_PROVE(record.physical_targets.at(0u) == limit);
                            ARIADNE_TESTING_PROVE(certificate.local.attempts.at(0u).back().raw() <= record.native_horner_targets.at(0u));
                            ARIADNE_TESTING_PROVE(certificate.physical_local_error.at(0u) == record.mapped_local_errors.at(0u));
                            ARIADNE_TESTING_PROVE(certificate.physical_conditioning_error.at(0u) == zero);
                            ARIADNE_TESTING_PROVE(certificate.physical_total_error.at(0u) ==
                                                  (X(certificate.physical_mapped_scalar_error.at(0u)) +
                                                   X(certificate.physical_output_arithmetic.at(0u)))
                                                      .upper_raw());
                            ARIADNE_TESTING_PROVE(certificate.physical_total_error.at(0u) <= limit);
                            if (inspected != nullptr) {
                                ARIADNE_TESTING_PROVE(inspected->at(0u) <= local_limit &&
                                                      inspected->at(0u) == record.native_local_errors.at(0u));
                            }
                        };
                        for (SizeType i = 0u; i != step.reach_models().size(); ++i) {
                            check_affine_record(affine.reaches.at(i), reach_limit,
                                                attempt.local ? &attempt.local->reaches.at(i) : nullptr);
                        }
                        check_affine_record(affine.endpoint.value(), endpoint_limit,
                                            attempt.local ? &attempt.local->endpoint : nullptr);
                    } else {
                        for (SizeType i = 0u; i != step.reach_models().size(); ++i) {
                            const auto& record = attempt.record.reaches.at(i);
                            check_record(record, reach_limit);
                            if (attempt.local) {
                                const auto native_radius = attempt.local->reaches.at(i).at(0u);
                                ARIADNE_TESTING_PROVE(native_radius <= local_limit && native_radius == record.allocation.local_errors.at(0u));
                            }
                        }
                        const auto& endpoint = attempt.record.endpoint.value();
                        check_record(endpoint, endpoint_limit);
                        if (attempt.local) {
                            const auto native_radius = attempt.local->endpoint.at(0u);
                            ARIADNE_TESTING_PROVE(native_radius <= local_limit && native_radius == endpoint.allocation.local_errors.at(0u));
                        }
                    }
                    const auto* symbolic = step.symbolic_continuation();
                    ARIADNE_TESTING_PROVE(symbolic != nullptr);
                    if (symbolic != nullptr) {
                        check_section(symbolic->reach_section(step.initial_time() + hlf(step.time_step())),
                                      step.initial_time() + hlf(step.time_step()));
                        check_section(symbolic->evolve_model(), step.final_time());
                    }
                    ARIADNE_TESTING_PROVE(controller.local_suggestion().has_value() == !orientation);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(), orientation ? 0u : 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(), orientation ? 0u : 1u);
                };
                const ValidatedIntegrationRequest fixed(field, initial, start, h, parameters, bound);
                const auto first = controller.step(*solver, fixed);
                ARIADNE_TESTING_PROVE(first.time_step() == h && first.initial_time() == start);
                check_step(first);
                // Also exercise the generic result-based continuation constructor
                // for the zero-parameter timed chart.
                // Affine continuation must carry the actual accepted frame,
                // including for the parameter-only lifted timed signature.
                const auto adaptive = parametric && !orientation
                                        ? ValidatedIntegrationRequest(field, first.symbolic_continuation()->evolve_model(),
                                                                      first.final_time(), suggest(h), parameters)
                                        : ValidatedIntegrationRequest(field, first, suggest(h));
                ARIADNE_TESTING_PROVE(adaptive.has_explicit_time());
                ARIADNE_TESTING_PROVE(adaptive.constant_parameter_domain() == parameters);
                const auto second = controller.step(*solver, adaptive);
                ARIADNE_TESTING_PROVE(second.time_step() > StepSizeType(0u) && second.time_step() <= h);
                ARIADNE_TESTING_PROVE(second.initial_time() == first.final_time());
                check_step(second);
                if (baseline) {
                    const auto after = solver->local_accuracy_settings().value();
                    ARIADNE_TESTING_PROVE(after.step_maximum_error.value() == baseline->step_maximum_error.value());
                    const auto before_threshold = baseline->sweeper.absolute_sweep_threshold();
                    const auto after_threshold = after.sweeper.absolute_sweep_threshold();
                    ARIADNE_TESTING_PROVE(after_threshold.has_value() == before_threshold.has_value());
                    if (before_threshold && after_threshold) {
                        ARIADNE_TESTING_PROVE(*after_threshold == *before_threshold);
                    }
                    const auto before_budget = baseline->sweeper.ordinary_sweep_budget();
                    const auto after_budget = after.sweeper.ordinary_sweep_budget();
                    ARIADNE_TESTING_PROVE(after_budget.has_value() == before_budget.has_value());
                    if (before_budget && after_budget) {
                        ARIADNE_TESTING_PROVE(*after_budget == *before_budget);
                    }
                    ARIADNE_TESTING_PROVE(after.sweeper.hard_degree_cap() == baseline->sweeper.hard_degree_cap());
                }
            }
        }
    }

    //! \brief A non-diagonal timed QR frame mixes native errors into physical rows.
    void test_coordinated_rotated_timed_flow() {
        check_coordinated_rotated_timed_flow(false);
        check_coordinated_rotated_timed_flow(true);
    }

    void check_coordinated_rotated_timed_flow(bool original_procedure) {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), radius(0.015625_x, dp);
        const FloatDP reach_limit(0.001953125_x, dp), endpoint_limit(0.0009765625_x, dp);
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(32u);
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        const P coordinates = P::identity(domain, carried);
        const P polynomial({coordinates[0u], coordinates[1u] + X(0.5_x, dp) * coordinates[0u]});
        Matrix<FloatDP> generators(2u, 1u, radius);
        generators[1u][0u] = -radius;
        const SymbolicTaylorState state(polynomial,
                                        SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero), generators, Vector<FloatDP>(2u, zero)), policy);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field{time, -time};
        const ExactBoxType parameters(0u);
        const StepSizeType start(0.5_x), h(0.125_x);
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        TaylorSeriesIntegrator transformed_solver(step_maximum_error = 1e-8, order = 8);
        GradedTaylorSeriesIntegrator original_solver(step_maximum_error = 1e-8);
        original_solver.set_minimum_spacial_order(5u);
        original_solver.set_maximum_spacial_order(5u);
        original_solver.set_minimum_temporal_order(5u);
        original_solver.set_maximum_temporal_order(5u);
        original_solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        IntegratorBase& solver = original_procedure ? static_cast<IntegratorBase&>(original_solver)
                                                    : static_cast<IntegratorBase&>(transformed_solver);
        solver.set_remainder_policy(policy);
        solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
        const CoordinatedAccuracyTargets targets{
            std::vector<FloatDP>{   reach_limit,    reach_limit},
            std::vector<FloatDP>{endpoint_limit, endpoint_limit}
        };
        CoordinatedAccuracyController controller(targets, 2u, true);
        const auto initial_frame = precondition_state(state.polynomial_part(), solver.function_factory(), AffinePreconditioningStrategy::QR);
        ARIADNE_TESTING_PROVE(initial_frame.linear_map()[1u][0u] != zero);
        const auto first = controller.step(solver, ValidatedIntegrationRequest(field, state, start, h, parameters, bound));
        const auto& first_record = controller.last_attempt().affine_record->endpoint.value();
        for (SizeType i = 0u; i != 2u; ++i) {
            X mapped(zero);
            for (SizeType j = 0u; j != 2u; ++j) {
                mapped += abs(X(initial_frame.linear_map()[i][j])) * X(first_record.native_local_errors.at(j));
            }
            ARIADNE_TESTING_PROVE(mapped.upper_raw() == first_record.mapped_local_errors.at(i));
            ARIADNE_TESTING_PROVE(first_record.composition.physical_total_error.at(i) <= endpoint_limit);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
        ARIADNE_TESTING_PROVE(first.has_affine_continuation());
        const auto& frame = first.affine_continuation()->state;
        // The freshly factored endpoint of this translation may have a
        // different orientation from the initial sheared state. Audit the
        // second-step mapping against exactly the frame it consumes.
        const auto check_section = [&](const SymbolicTaylorState& section, const StepSizeType& instant) {
            ARIADNE_TESTING_PROVE(section.domain() == domain);
            const Vector<X> point({X(0.0625_x, dp), X(-0.03125_x, dp)});
            const X integral = (sqr(X(instant, dp)) - sqr(X(start, dp))) * X(0.5_x, dp);
            const auto value = section(point);
            for (const auto& perturbation: {X(-radius), X(radius)}) {
                ARIADNE_TESTING_PROVE(refines(point[0u] + integral + perturbation, value[0u]));
                ARIADNE_TESTING_PROVE(refines(point[1u] + X(0.5_x, dp) * point[0u] - integral - perturbation, value[1u]));
            }
        };
        check_section(first.symbolic_continuation()->evolve_model(), first.final_time());
        const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
        ARIADNE_TESTING_PROVE(second.has_affine_continuation() && second.has_explicit_time() &&
                              second.initial_time() == first.final_time());
        ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u);
        const auto& attempt = controller.last_attempt();
        ARIADNE_TESTING_PROVE(attempt.accepted && attempt.affine_record);
        const auto check_record = [&](const AffineCompositionAccuracyRecord& record, const FloatDP& limit) {
            ARIADNE_TESTING_PROVE(record.accepted && record.composition.physical_certified);
            for (SizeType i = 0u; i != 2u; ++i) {
                X mapped(zero);
                for (SizeType j = 0u; j != 2u; ++j) {
                    mapped += abs(X(frame.linear_map()[i][j])) * X(record.native_local_errors.at(j));
                    ARIADNE_TESTING_PROVE(record.composition.local.attempts.at(j).back().raw() <= record.native_horner_targets.at(j));
                }
                ARIADNE_TESTING_PROVE(mapped.upper_raw() == record.mapped_local_errors.at(i));
                ARIADNE_TESTING_PROVE(record.composition.physical_total_error.at(i) <= limit);
            }
        };
        for (const auto& reach: attempt.affine_record->reaches) {
            check_record(reach, reach_limit);
        }
        check_record(attempt.affine_record->endpoint.value(), endpoint_limit);
        check_section(second.symbolic_continuation()->reach_section(second.initial_time() + hlf(second.time_step())),
                      second.initial_time() + hlf(second.time_step()));
        check_section(second.symbolic_continuation()->evolve_model(), second.final_time());
    }

    //! \brief Independent absolute/elapsed timed slabs and fixed-duration failure.
    void test_coordinated_timed_slabs() {
        using namespace IntegrationDetail;
        class SlabSolver : public TaylorSeriesIntegrator {
          public:
            bool elapsed;
            explicit SlabSolver(bool relative) : TaylorSeriesIntegrator(StepMaximumError(1e-6), Order(8u)), elapsed(relative) {}
            SlabSolver* clone() const override { return new SlabSolver(*this); }

          protected:
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
                const auto h = request.time_step();
                const auto start = request.initial_time();
                const auto origin = elapsed ? StepSizeType(0u) : start;
                const auto parameters = request.constant_parameter_domain();
                const auto endpoint_domain = product(request.initial(), parameters);
                const auto exact = TrivialSweeper<FloatDP>(dp);
                const auto coords = P::identity(endpoint_domain, exact);
                P endpoint({coords[0u] + X(h, dp) * coords[1u]});
                endpoint.model(0u).set_error(P::ErrorType((X(h, dp) * X(0.0625_x, dp)).upper_raw()));
                List<ValidatedVectorMultivariateFunctionPatch> reaches;
                for (const auto& time: {IntervalDomainType(origin, origin + hlf(h)),
                                        IntervalDomainType(origin + hlf(h), origin + h)}) {
                    const auto local_domain = elapsed ? product(endpoint_domain, time) : product(product(request.initial(), time), parameters);
                    const auto xy = P::identity(local_domain, exact);
                    const auto tau = xy[elapsed ? 2u : 1u] - X(origin, dp);
                    P patch({xy[0u] + tau * xy[elapsed ? 1u : 2u]});
                    const X factor(reaches.size() == 0u ? 0.125_x : 0.25_x, dp);
                    patch.model(0u).set_error(P::ErrorType((X(h, dp) * factor).upper_raw()));
                    reaches.append(ValidatedVectorMultivariateFunctionPatch(patch));
                }
                const UpperBoxType reach_box = hull(UpperBoxType(reaches[0u].range()), UpperBoxType(reaches[1u].range()));
                const ValidatedVectorMultivariateFunctionPatch end_patch(endpoint);
                return ValidatedIntegrationStep(h, reach_box, UpperBoxType(end_patch.range()), {}, reaches, end_patch,
                                                start, elapsed ? 2u : 1u, true, parameters,
                                                elapsed ? start : StepSizeType(0u));
            }
        };
        const BoxDomainType domain{
            {-0.125_x, 0.125_x},
            {  0.25_x,   0.5_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        // Controlled composition requires a carried graded threshold sweeper.
        // Keep the synthetic local flow maps exact and independent of it.
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const auto coords = P::identity(domain, carried);
        const auto state = make_taylor_function_with_remainder(P({coords[0u]}), SymbolicRemainderPolicy(8u));
        const auto a = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {a};
        const StepSizeType start(2u), h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        };
        const FloatDP reach_limit(0.0234375_x, dp), endpoint_limit(0.0078125_x, dp);
        const CoordinatedAccuracyTargets targets{std::vector<FloatDP>{reach_limit}, std::vector<FloatDP>{endpoint_limit}};
        for (bool elapsed: {false, true}) {
            SlabSolver solver(elapsed);
            solver.set_remainder_policy(state.remainder_policy());
            CoordinatedAccuracyController controller(targets, 1u);
            const auto result = controller.step(solver, ValidatedIntegrationRequest(field, state, start, suggest(h), parameters));
            ARIADNE_TESTING_PROVE(result.time_step() == hlf(h));
            ARIADNE_TESTING_PROVE(result.has_explicit_time() && result.constant_parameter_domain() == parameters);
            ARIADNE_TESTING_PROVE(result.initial_time() == start);
            ARIADNE_TESTING_PROVE(result.reach_time_offset() == (elapsed ? start : StepSizeType(0u)));
            ARIADNE_TESTING_EXPECT_EQUAL(result.reach_time_index().value(), 2u);
            const auto& attempt = controller.last_attempt();
            ARIADNE_TESTING_PROVE(attempt.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps.size(), 1u);
            const auto& rejection = attempt.rejected_steps.at(0u);
            ARIADNE_TESTING_PROVE(rejection.reason == CompositionAccuracyFailure::LocalError);
            ARIADNE_TESTING_PROVE(rejection.retry == CoordinatedAccuracyRetry::ShorterDuration);
            ARIADNE_TESTING_PROVE(rejection.duration == h && rejection.next_cap == hlf(h));
            ARIADNE_TESTING_EXPECT_EQUAL(rejection.record.reaches.size(), 2u);
            ARIADNE_TESTING_PROVE(!rejection.record.endpoint.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(attempt.record.reaches.size(), 2u);
            ARIADNE_TESTING_PROVE(attempt.record.reaches.at(0u).allocation.local_errors.at(0u) == FloatDP(0.0078125_x, dp));
            ARIADNE_TESTING_PROVE(attempt.record.reaches.at(1u).allocation.local_errors.at(0u) == FloatDP(0.015625_x, dp));
            ARIADNE_TESTING_PROVE(attempt.record.endpoint.value().allocation.local_errors.at(0u) == FloatDP(0.00390625_x, dp));
            const auto* symbolic = result.symbolic_continuation();
            ARIADNE_TESTING_PROVE(symbolic != nullptr);
            if (symbolic != nullptr) {
                const Vector<X> point({X(0u, dp), X(0.5_x, dp)});
                const auto sections = symbolic->reach_sections(start + hlf(result.time_step()));
                ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 2u);
                for (const auto& section: sections) {
                    ARIADNE_TESTING_PROVE(section.domain() == domain);
                    ARIADNE_TESTING_PROVE(refines(X(0.015625_x, dp), section(point)[0u]));
                }
                ARIADNE_TESTING_PROVE(refines(X(0.03125_x, dp), symbolic->evolve_model()(point)[0u]));
            }
            bool fixed_failed = false;
            try {
                (void)controller.step(solver, ValidatedIntegrationRequest(field, state, start, h, parameters, bound));
            } catch (const CompositionAccuracyExceeded& failure) {
                fixed_failed = failure.reason() == CompositionAccuracyFailure::LocalError && failure.output() == 0u;
            }
            ARIADNE_TESTING_PROVE(fixed_failed);
            ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_PROVE(controller.last_attempt().local_duration.value() == h);
        }
    }

    //! \brief Exact independent clock and parameter charts with rounded DP midpoints.
    void test_coordinated_rounded_structural_coordinates() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp);
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const FloatDP limit(0.0000152587890625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(dp, 6u, GradedSweepMode::Threshold, threshold);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        // Binary64 endpoints from the failed second LALO20 timed step.
        const StepSizeType start(FloatDP(ExactDouble(0.5302289774309308), dp));
        const StepSizeType finish(FloatDP(ExactDouble(0.5453434661463962), dp));
        const auto h = finish - start;
        const IntervalDomainType clock(start, finish);
        const ExactBoxType states{
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType parameters{
            IntervalDomainType(FloatDP(0.5_x, dp), FloatDP(ExactDouble(0.7500000000000001), dp))};
        const auto domain = product(states, parameters);
        const auto initial = P::identity(domain, carried);
        const auto state = make_taylor_function_with_remainder(P({initial[0u]}), SymbolicRemainderPolicy(8u));
        const auto local_domain = product(product(states, clock), parameters);
        const auto coordinates = P::identity(local_domain, exact);
        // Both independently reconstructed physical coordinates have a
        // nonzero rounding radius, but their true values are exact axes.
        ARIADNE_TESTING_PROVE(coordinates.model(1u).error().raw() > zero);
        ARIADNE_TESTING_PROVE(coordinates.model(2u).error().raw() > zero);
        const P reach({coordinates[0u] + (coordinates[1u] - X(start, dp)) * coordinates[2u]});
        const auto endpoint_coordinates = P::identity(domain, exact);
        const P endpoint({endpoint_coordinates[0u] + X(h, dp) * endpoint_coordinates[1u]});
        const ValidatedVectorMultivariateFunctionPatch reach_patch(reach), endpoint_patch(endpoint);
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        reaches.append(reach_patch);
        const ValidatedIntegrationStep local(h, UpperBoxType(reach_patch.range()), UpperBoxType(endpoint_patch.range()),
                                             {}, reaches, endpoint_patch, start, 1u, true, parameters, StepSizeType(0u));
        const CoordinatedAccuracyTargets targets{std::vector<FloatDP>{limit}, std::vector<FloatDP>{limit}};
        CoordinatedAccuracyStepRecord record;
        const auto controlled = CoordinatedSymbolicComposition::compose(local, state, targets, record);
        const auto ordinary = compose_symbolic_flow_step(local, state);
        // Exercise the identical rounded chart through native interval
        // controller dispatch, not a symbolic conversion of its result.
        class FixedLocalSolver : public TaylorSeriesIntegrator {
            ValidatedIntegrationStep _local;

          public:
            explicit FixedLocalSolver(const ValidatedIntegrationStep& local)
                : TaylorSeriesIntegrator(StepMaximumError(1e-6), Order(8u)), _local(local) {}
            FixedLocalSolver* clone() const override { return new FixedLocalSolver(*this); }

          protected:
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
                return _local;
            }
        };
        FixedLocalSolver solver(local);
        solver.set_remainder_policy(IntervalRemainderPolicy{});
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::coordinate(2u, 1u)};
        const ValidatedVectorMultivariateFunctionPatch mapping(P({initial[0u]}));
        CoordinatedAccuracyController interval_controller(targets, 0u, true);
        const auto interval = interval_controller.step(
            solver, ValidatedIntegrationRequest(field, mapping, start, suggest(h), parameters));
        const auto& interval_attempt = interval_controller.last_attempt();
        ARIADNE_TESTING_PROVE(interval_attempt.accepted);
        ARIADNE_TESTING_PROVE(interval.symbolic_continuation() == nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(interval_attempt.record.reaches.size(), 1u);
        ARIADNE_TESTING_REQUIRE(interval_attempt.record.endpoint.has_value());
        ARIADNE_TESTING_PROVE(interval_attempt.record.reaches.at(0u).certified_scalar_errors.at(0u) <= limit);
        ARIADNE_TESTING_PROVE(interval_attempt.record.endpoint->certified_scalar_errors.at(0u) <= limit);
        ARIADNE_TESTING_EXPECT_EQUAL(interval.evolve_model().domain(), domain);
        ARIADNE_TESTING_EXPECT_EQUAL(interval.reach_time_index().value(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(interval.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_PROVE(interval.has_explicit_time());
        for (const auto& instant: {start, finish}) {
            const auto sections = interval.reach_sections(instant);
            ARIADNE_TESTING_REQUIRE(sections.size() == 1u);
            const auto& section = sections[0u];
            ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), domain);
            for (const auto& parameter_value: {X(0.5_x, dp), X(0.75_x, dp)}) {
                const Vector<X> point({X(zero), parameter_value});
                const X value = X(instant - start, dp) * parameter_value;
                ARIADNE_TESTING_PROVE(refines(value, section(point)[0u]));
                if (instant == finish)
                    ARIADNE_TESTING_PROVE(refines(value, interval.evolve_model()(point)[0u]));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), 1u);
        ARIADNE_TESTING_PROVE(record.reaches.at(0u).certified_scalar_errors.at(0u) <= limit);
        ARIADNE_TESTING_PROVE(record.endpoint.value().certified_scalar_errors.at(0u) <= limit);
        for (const auto* result: {&controlled, &ordinary}) {
            ARIADNE_TESTING_PROVE(result->has_explicit_time());
            ARIADNE_TESTING_PROVE(result->constant_parameter_domain() == parameters);
            ARIADNE_TESTING_PROVE(result->evolve_model().domain() == domain);
            ARIADNE_TESTING_EXPECT_EQUAL(result->reach_time_index(), 2u);
            for (const auto& instant: {start, finish}) {
                const auto section = result->reach_section(instant);
                for (const auto& parameter_value: {X(0.5_x, dp), X(0.75_x, dp)}) {
                    const Vector<X> point({X(zero), parameter_value});
                    const X value = X(instant - start, dp) * parameter_value;
                    ARIADNE_TESTING_PROVE(refines(value, section(point)[0u]));
                    if (instant == finish) {
                        ARIADNE_TESTING_PROVE(refines(value, result->evolve_model()(point)[0u]));
                    }
                }
            }
        }
    }

    //! \brief Exercise Chen continuation through the common solver interface.
    //! \details The exponential local patches put time after parameters,
    //! unlike the existing Taylor test. A nonzero carried symbolic error
    //! remains attached to the original coordinates.
    void test_timed_exponential_solver() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ExactBoxType domain{
            {-0.125_x, 0.125_x},
            {  0.25_x,   0.5_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const P coordinates = P::identity(domain, sweeper);
        const FloatDP zero(0u, dp);
        const FloatDP radius(0.015625_x, dp);
        const SymbolicTaylorState initial(P({coordinates[0u]}),
                                          SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero), Matrix<FloatDP>(1u, 1u, radius),
                                                                         Vector<FloatDP>(1u, zero)),
                                          SymbolicRemainderPolicy(32u));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {time + parameter};
        const StepSizeType start(0.5_x);
        const StepSizeType h(0.125_x);
        const UpperBoxType bound{
            {-1, 1}
        };
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(4u),
                                                 TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        const IntegratorInterface& common_solver = solver;
        const auto first = symbolic_flow_step(common_solver, field, initial, start, h, parameters, bound);
        const auto second = symbolic_flow_step(common_solver, field, first.evolve_model(),
                                               first.final_time(), h, parameters, bound);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), start + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), start + h + h);
        const Vector<X> low({X(0u, dp), X(0.25_x, dp)});
        const Vector<X> high({X(0u, dp), X(0.5_x, dp)});
        const auto end_low = second.evolve_model()(low);
        const auto end_high = second.evolve_model()(high);
        // Analytic centres 7/32 and 9/32, with the original +/-1/64.
        ARIADNE_TESTING_PROVE(end_low[0u].lower_raw() <= FloatDP(0.203125_x, dp));
        ARIADNE_TESTING_PROVE(end_low[0u].upper_raw() >= FloatDP(0.234375_x, dp));
        ARIADNE_TESTING_PROVE(end_high[0u].lower_raw() <= FloatDP(0.265625_x, dp));
        ARIADNE_TESTING_PROVE(end_high[0u].upper_raw() >= FloatDP(0.296875_x, dp));
        ARIADNE_TESTING_PROVE(end_low[0u].upper_raw() < end_high[0u].lower_raw());
        const auto section = second.reach_section(StepSizeType(0.6875_x))(low);
        ARIADNE_TESTING_PROVE(section[0u].lower_raw() <= FloatDP(0.142578125_x, dp));
        ARIADNE_TESTING_PROVE(section[0u].upper_raw() >= FloatDP(0.173828125_x, dp));
        const auto support = second.evolve_model().symbolic_remainder().support(Vector<FloatDP>(1u, FloatDP(1u, dp)));
        ARIADNE_TESTING_PROVE(support.raw() >= radius);
        ARIADNE_TESTING_PROVE(support.raw() < FloatDP(0.03125_x, dp));
        const auto common = second.materialize();
        ARIADNE_TESTING_PROVE(common.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(common.reach_time_index().value(), 2u);
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_symbolic_flow_step");
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_structural_argument_padding);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_continuation_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_symbolic_parameter_mismatch);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_directional_slab_rejection);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_step_entry_contracts);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_composition);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_endpoint_only);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_composition_allocation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_affine_composition_allocation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_allocated_composition);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_symbolic_flow_geometry);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_symbolic_flow_result);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_prepared_symbolic_assembly);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_symbolic_affine_frame);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_stationary_symbolic_preparation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_stationary_symbolic_restoration);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_accuracy_allocation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_scoped_composition_accuracy);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_scoped_affine_composition_accuracy);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_native_trial_state);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_endpoint_temporal_retry);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_native_solvers);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_threshold_prediction);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_coordinated_threshold_prediction);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_coordinated_local_proposal);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_mp_coordinated_retry_history);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_allocation_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_controller_configuration_contract);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_allocated_composition_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_piecewise_composition);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_symbolic_composition);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_affine_composition);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_affine_controller);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_piecewise_exponential);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_native_solver);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_directional_symbolic_continuation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_qr_symbolic_continuation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_externally_conditioned_equation);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_correlated_initial_data);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_reparameterized_symbolic_request);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_reconditioning_transaction);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_correlated_reconditioning);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_configured_symbolic_remainder);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_nonlinear_solver);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_timed_solver);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_timed_solver);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_affine_timed_solvers);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_rotated_timed_flow);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_timed_slabs);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_coordinated_rounded_structural_coordinates);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_timed_exponential_solver);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_sweeping_profile_null_scope);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_sweeping_profile_stage_names);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_structural_flow_coordinate_degenerate_interval);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_batched_native_flow_arguments);
    ARIADNE_TESTING_ADD_TEST(TestSymbolicFlowStep, test_retained_carried_state_observation);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
