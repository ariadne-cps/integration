/***************************************************************************
 *            test_preconditioned_integrator.cpp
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

/** @file tests/test_preconditioned_integrator.cpp
 *  @brief Test preconditioned integrator behavior.
 */

#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <string_view>

#include "../src/affine_step_profile.hpp"
#include "../src/native_interval_affine_frame.hpp"
#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "integration/reconditioning.hpp"
#include "integration/validated_integration_request.hpp"
#include "logging/logging.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {
class TestPreconditionedIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    Void check_factorisation(const PreconditionedState& state,
                             const ValidatedVectorMultivariateFunctionPatch& original,
                             const Vector<FloatDPBounds>& point) {
        auto expected = original(point);
        auto local = state.normalised_mapping()(point);
        ARIADNE_TESTING_EXPECT_EQUAL(state.parameter_domain().dimension(), original.argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(state.local_domain().dimension(), original.result_size());
        for (SizeType i = 0u; i < expected.size(); ++i) {
            FloatDPBounds reconstructed(state.centre()[i]);
            for (SizeType j = 0u; j < local.size(); ++j) {
                reconstructed += FloatDPBounds(state.linear_map()[i][j]) * local[j];
            }
            ARIADNE_TESTING_PROVE(refines(expected[i], reconstructed));
        }
    }

    //! \brief The original affine Procedure SERIES kernel rejects bad charts and durations.
    Void test_original_affine_series_contracts() {
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-8);
        solver.set_minimum_spacial_order(DegreeType(8u));
        solver.set_maximum_spacial_order(DegreeType(8u));
        solver.set_minimum_temporal_order(DegreeType(8u));
        solver.set_maximum_temporal_order(DegreeType(8u));
        TaylorPicardIntegrator plain(step_maximum_error = 1e-8);
        const ExactBoxType domain1{
            {0.0_x, 1.0_x}
        };
        auto state = precondition_state(plain.function_factory().create_identity(domain1),
                                        plain.function_factory(), AffinePreconditioningStrategy::QR);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction f1 = {x};
        const auto y2 = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto z2 = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction f2 = {y2, z2};
        const UpperBoxType local_bound{
            {-1.0_x, 1.0_x}
        };
        const UpperBoxType physical_bound{
            {-2.0_x, 2.0_x}
        };
        // A field whose dimension mismatches the chart is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.original_affine_series_step(f2, state, StepSizeType(0.0625_x),
                                                                         local_bound, physical_bound, StepSizeType(0u),
                                                                         false, ExactBoxType(0u)));
        // A non-positive duration is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(FlowBoundsException,
                                      solver.original_affine_series_step(f1, state, StepSizeType(0u),
                                                                         local_bound, physical_bound, StepSizeType(0u),
                                                                         false, ExactBoxType(0u)));
    }

    //! \brief Invalid affine setter values and physical bounding on timed fields are rejected.
    Void test_affine_setter_contracts() {
        TaylorPicardIntegrator integrator(step_maximum_error = 1e-8);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      integrator.set_affine_bounding_coordinates(static_cast<AffineBoundingCoordinates>(99)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      integrator.set_affine_endpoint_evaluation(static_cast<AffineEndpointEvaluation>(99)));
        // Physical affine bounding requires an autonomous equation.
        integrator.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
        integrator.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-6));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction timed = {x};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      integrator.step(ValidatedIntegrationRequest(timed, initial, StepSizeType(0u),
                                                                                  StepSizeType(0.125_x), ExactBoxType(0u), bound)));
        // A non-positive explicit affine cap is rejected.
        TaylorPicardIntegrator plain(step_maximum_error = 1e-8);
        const ExactBoxType domain1{
            {0.0_x, 1.0_x}
        };
        const auto x1 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction f1 = {x1};
        auto state1 = precondition_state(plain.function_factory().create_identity(domain1),
                                         plain.function_factory(), AffinePreconditioningStrategy::QR);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      preconditioned_flow_step(plain, f1, state1, suggest(StepSizeType(0u)),
                                                               AffinePreconditioningStrategy::QR, ExactDouble(1e-6)));
    }

    //! \brief Physical reconditioning is independent of the affine orientation.
    //! \brief Native reconditioning decisions preserve bit count and shared directions.
    Void test_native_mp_reconditioning_policy() {
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType domain{{-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP zero(0u, precision), threshold(1u, precision);
            const FloatMP radius = add(up, threshold, FloatMP(
                precision.bits() == 53u ? 0x1p-45_x : 0x1p-80_x, precision));
            const auto x = Scalar::coordinate(domain, 0u, exact);
            const Patch polynomial({x, x});
            auto ordinary = polynomial;
            ordinary.model(1u).set_error(FloatMPError(radius));
            const TypedAdaptiveReconditioningPolicy<FloatMP> policy({threshold});
            const auto decision = policy.decide(ordinary, {true});
            ARIADNE_TESTING_PROVE(decision.status == ReconditioningDecisionStatus::Ready);
            ARIADNE_TESTING_REQUIRE(decision.plan.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(decision.state_error_axes, 1u);
            const auto replacement = decision.plan->apply_native_vector(ordinary, decision.state_error_slots);
            ARIADNE_TESTING_EXPECT_EQUAL(replacement.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(replacement.argument_size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(replacement.model(1u).error().raw(), zero);
            const Vector<B> sample{B(0.5_x, precision), B(1u, precision)};
            ARIADNE_TESTING_PROVE(refines(B(0.5_x, precision)+B(radius), replacement(sample)[1u]));
            const TypedAdaptiveReconditioningPolicy<FloatMP> quiet({radius});
            ARIADNE_TESTING_PROVE(quiet.decide(ordinary).status == ReconditioningDecisionStatus::NotRequired);
            const TypedAdaptiveReconditioningPolicy<FloatMP> capped({threshold, 1u});
            ARIADNE_TESTING_PROVE(capped.decide(ordinary, {true}).status ==
                ReconditioningDecisionStatus::ParameterLimitBlocked);

            Matrix<FloatMP> generators(2u, 1u, radius);
            generators[1u][0u] = -radius;
            const State symbolic(polynomial, State::Remainder(Vector<FloatMP>(2u, zero),
                generators, Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(2u));
            auto auxiliary = x;
            auxiliary.model().set_error(FloatMPError(radius));
            const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>> auxiliary_maps{
                {auxiliary, true, threshold}};
            const auto shared = policy.decide(symbolic, {true}, auxiliary_maps);
            ARIADNE_TESTING_PROVE(shared.status == ReconditioningDecisionStatus::Ready && shared.auxiliary_pressure);
            ARIADNE_TESTING_REQUIRE(shared.plan.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(shared.state_error_axes, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(shared.auxiliary_error_slots[0u].value(), 1u);
            const auto exposed = shared.plan->apply_symbolic(symbolic);
            const auto clock = shared.plan->apply_native_scalar(auxiliary, shared.auxiliary_error_slots[0u]);
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(clock.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.domain(), clock.domain());
            ARIADNE_TESTING_EXPECT_EQUAL(exposed.argument_size(), 3u);
            const Vector<B> joint{B(0.5_x, precision), B(1u, precision), B(-1, precision)};
            const auto values = exposed(joint);
            ARIADNE_TESTING_PROVE(refines(B(0.5_x, precision)+B(radius), values[0u]));
            ARIADNE_TESTING_PROVE(refines(B(0.5_x, precision)-B(radius), values[1u]));
            ARIADNE_TESTING_PROVE(refines(B(0.5_x, precision)-B(radius), clock(joint)));
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            const TypedAdaptiveReconditioningPolicy<FloatMP> mismatched({FloatMP(1u, other)});
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, mismatched.decide(ordinary));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, mismatched.decide(symbolic));
            const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>> wrong_trigger{
                {auxiliary, true, FloatMP(1u, other)}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, policy.decide(symbolic, {}, wrong_trigger));
        }
    }

    //! \brief Prepare a new physical MP chart and optionally refactor its affine frame.
    Void test_native_mp_reconditioning_preparation() {
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType domain{{-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP zero(0u, precision), radius(0.125_x, precision), limit(0.0625_x, precision);
            const FloatMP shift = add(up, FloatMP(1u, precision),
                FloatMP(precision.bits()==53u ? 0x1p-45_x : 0x1p-80_x, precision));
            const auto x = Scalar::coordinate(domain, 0u, exact);
            const Patch polynomial({x+B(shift), x});
            auto ordinary = polynomial;
            ordinary.model(1u).set_error(FloatMPError(radius));
            Matrix<FloatMP> generators(2u, 1u, radius);
            generators[1u][0u] = -radius;
            const State symbolic(polynomial, State::Remainder(Vector<FloatMP>(2u, zero),
                generators, Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(2u));
            const TypedAdaptiveReconditioningPolicy<FloatMP> policy({limit});
            const auto plain = prepare_reconditioning(policy, ordinary, factory);
            const auto shared = prepare_reconditioning(policy, symbolic, factory);
            ARIADNE_TESTING_REQUIRE(plain.physical.has_value() && shared.physical.has_value());
            ARIADNE_TESTING_PROVE(!plain.affine && !shared.affine);
            ARIADNE_TESTING_EXPECT_EQUAL(plain.physical->argument_size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(shared.physical->domain(), plain.physical->domain());

            const Vector<B> sample{B(0.5_x, precision), B(1u, precision)};
            const auto check_frame = [&](const PreconditionedState& frame, const Vector<B>& expected) {
                ARIADNE_TESTING_PROVE(frame.uses_native_mp());
                ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), plain.physical->domain());
                const auto& centre = frame.native_centre<FloatMP>();
                const auto& linear = frame.native_linear_map<FloatMP>();
                ARIADNE_TESTING_EXPECT_EQUAL(centre[0u], shift);
                const auto* local = dynamic_cast<const Patch*>(frame.normalised_mapping().raw_pointer());
                ARIADNE_TESTING_REQUIRE(local != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(local->precision(), precision);
                const auto values = (*local)(sample);
                for (SizeType i = 0u; i != 2u; ++i) {
                    B reconstructed(centre[i]);
                    for (SizeType j = 0u; j != 2u; ++j) {
                        ARIADNE_TESTING_EXPECT_EQUAL(linear[i][j].precision(), precision);
                        reconstructed += B(linear[i][j])*values[j];
                    }
                    ARIADNE_TESTING_PROVE(refines(expected[i], reconstructed));
                }
            };
            for (const auto orientation : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const auto prepared = prepare_reconditioning(policy, ordinary, factory, orientation);
                const auto retained = prepare_reconditioning(policy, symbolic, factory, orientation);
                ARIADNE_TESTING_REQUIRE(prepared.physical.has_value() && prepared.affine.has_value());
                ARIADNE_TESTING_REQUIRE(retained.physical.has_value() && retained.affine.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(prepared.affine->strategy, orientation);
                ARIADNE_TESTING_EXPECT_EQUAL(retained.affine->strategy, orientation);
                ARIADNE_TESTING_PROVE(!prepared.affine->state.has_symbolic_mapping());
                ARIADNE_TESTING_REQUIRE(retained.affine->state.native_symbolic_mapping<FloatMP>() != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(retained.physical->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(prepared.physical->precision(), precision);
                check_frame(prepared.affine->state, Vector<B>{B(shift)+sample[0u], sample[0u]+B(radius)});
                check_frame(retained.affine->state, Vector<B>{B(shift)+sample[0u]+B(radius), sample[0u]-B(radius)});
            }

            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            const ValidatedFunctionPatchFactory wrong(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(
                TrivialSweeper<FloatMP>(other)));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                prepare_reconditioning(policy, ordinary, wrong, AffinePreconditioningStrategy::QR));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                prepare_reconditioning(policy, symbolic, wrong, AffinePreconditioningStrategy::QR));
            const TypedAdaptiveReconditioningPolicy<FloatMP> capped({limit, 1u});
            const auto blocked = prepare_reconditioning(capped, symbolic, wrong, AffinePreconditioningStrategy::QR, {true});
            ARIADNE_TESTING_PROVE(blocked.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
            ARIADNE_TESTING_PROVE(!blocked.physical && !blocked.affine);
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.model(1u).error().raw(), radius);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic.symbolic_remainder().number_of_generators(), 1u);
        }
    }

    Void test_reconditioned_affine_restart() {
        using Scalar = ReconditioningPlan::ScalarPatch;
        using Patch = ReconditioningPlan::VectorPatch;
        using State = ReconditioningPlan::SymbolicState;
        using X = FloatDPBounds;
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(exact));
        const BoxDomainType domain{
            {-1, 1}
        };
        const auto x = Scalar::coordinate(domain, 0u, exact);
        const Patch polynomial({x, x});
        const FloatDP zero(0u, dp), radius(0.125_x, dp), limit(0.0625_x, dp);
        auto ordinary = polynomial;
        ordinary.model(1u).set_error(Scalar::ErrorType(radius));
        Matrix<FloatDP> generators(2u, 1u, radius);
        generators[1u][0u] = -radius;
        const State symbolic(polynomial, State::Remainder(Vector<FloatDP>(2u, zero), generators, Vector<FloatDP>(2u, zero)), SymbolicRemainderPolicy(2u));
        const AdaptiveReconditioningPolicy policy({limit});
        const auto unframed = prepare_reconditioning(policy, symbolic, factory);
        ARIADNE_TESTING_PROVE(unframed.physical.has_value() && !unframed.affine);
        ARIADNE_TESTING_EXPECT_EQUAL(unframed.physical->argument_size(), 2u);
        const AdaptiveReconditioningPolicy disabled({limit, std::nullopt, false});
        const auto inactive = prepare_reconditioning(disabled, symbolic, factory, AffinePreconditioningStrategy::QR);
        ARIADNE_TESTING_PROVE(inactive.decision.status == ReconditioningDecisionStatus::Disabled &&
                              !inactive.physical && !inactive.affine);
        const AdaptiveReconditioningPolicy quiet({FloatDP(0.25_x, dp)});
        const auto not_required = prepare_reconditioning(quiet, ordinary, factory, AffinePreconditioningStrategy::QR);
        ARIADNE_TESTING_PROVE(not_required.decision.status == ReconditioningDecisionStatus::NotRequired &&
                              !not_required.physical && !not_required.affine);

        TaylorPicardIntegrator solver(step_maximum_error = 1e-8);
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(2u, 1),
            EffectiveScalarMultivariateFunction::constant(2u, -1)};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const Vector<X> point({X(0.5_x, dp), X(1u, dp)});
        for (auto orientation: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            const auto prepared = prepare_reconditioning(policy, ordinary, factory, orientation);
            ARIADNE_TESTING_PROVE(prepared.decision.spatial_pressure && prepared.physical && prepared.affine);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.physical->argument_size(), 2u);
            ARIADNE_TESTING_PROVE(prepared.affine->strategy == orientation &&
                                  prepared.affine->state.parameter_domain() == prepared.physical->domain());
            check_factorisation(prepared.affine->state, *prepared.physical, point);
            const auto ordinary_step = preconditioned_flow_step(solver, field, prepared.affine->state,
                                                                suggest(h), orientation, ExactDouble(1e-6), start);
            ARIADNE_TESTING_PROVE(ordinary_step.physical.initial_time() == start);
            const auto ordinary_value = ordinary_step.physical.evolve_model()(point);
            const X ordinary_elapsed(ordinary_step.physical.time_step(), dp);
            ARIADNE_TESTING_PROVE(refines(X(0.5_x, dp) + ordinary_elapsed, ordinary_value[0u]));
            ARIADNE_TESTING_PROVE(refines(X(0.625_x, dp) - ordinary_elapsed, ordinary_value[1u]));

            const auto native = prepare_reconditioning(policy, symbolic, factory, orientation);
            ARIADNE_TESTING_PROVE(native.decision.spatial_pressure && native.physical && native.affine);
            ARIADNE_TESTING_PROVE(native.physical->domain() == unframed.physical->domain() &&
                                  native.affine->state.parameter_domain() == native.physical->domain());
            ARIADNE_TESTING_PROVE(native.affine->state.symbolic_mapping() != nullptr);
            const auto native_value = (*native.physical)(point);
            const auto unframed_value = (*unframed.physical)(point);
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(refines(unframed_value[i], native_value[i]) &&
                                      refines(native_value[i], unframed_value[i]));
            }
            const auto symbolic_step = preconditioned_flow_step(solver, field, native.affine->state,
                                                                suggest(h), orientation, ExactDouble(1e-6), start);
            ARIADNE_TESTING_PROVE(symbolic_step.physical.initial_time() == start &&
                                  symbolic_step.physical.symbolic_continuation() != nullptr);
            const auto endpoint = symbolic_step.physical.evolve_model()(point);
            const X elapsed(symbolic_step.physical.time_step(), dp);
            ARIADNE_TESTING_PROVE(refines(X(0.625_x, dp) + elapsed, endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(X(0.375_x, dp) - elapsed, endpoint[1u]));
            ARIADNE_TESTING_PROVE(symbolic_step.next.parameter_domain() == native.physical->domain());
        }
        ARIADNE_TESTING_EXPECT_EQUAL(ordinary.model(1u).error().raw(), radius);
        ARIADNE_TESTING_EXPECT_EQUAL(symbolic.symbolic_remainder().number_of_generators(), 1u);
    }

    //! \brief Common preconditioning without invoking a graded solver.
    //! \brief Native affine frames preserve MP coefficients and the DP chart.
    Void test_native_mp_affine_frame() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto id = M::identity(chart, sweeper);
            const FloatMP tiny(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, FloatMP(1u, precision), tiny);
            const M state({id[0u] + id[1u] * B(3, precision) + B(shift),
                           id[0u] * B(2, precision) + id[1u] * B(0.5_x, precision)});
            const ValidatedVectorMultivariateFunctionPatch erased(state);
            for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const auto frame = factor_native_interval_state<FloatMP>(erased, factory, strategy);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.centre[0u], shift);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.normalised_mapping.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.physical_mapping.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.normalised_mapping.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.physical_mapping.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.local_domain.dimension(), 2u);
                const auto range = frame.normalised_mapping.range();
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(frame.centre[i].precision(), precision);
                    ARIADNE_TESTING_PROVE(Dyadic(frame.local_domain[i].lower_bound()) <= Dyadic(range[i].lower_bound().raw()));
                    ARIADNE_TESTING_PROVE(Dyadic(range[i].upper_bound().raw()) <= Dyadic(frame.local_domain[i].upper_bound()));
                    for (SizeType j = 0u; j != 2u; ++j) {
                        ARIADNE_TESTING_EXPECT_EQUAL(frame.linear_map[i][j].precision(), precision);
                        if (strategy == AffinePreconditioningStrategy::TRANSLATE)
                            ARIADNE_TESTING_EXPECT_EQUAL(frame.linear_map[i][j], FloatMP(i == j ? 1u : 0u, precision));
                    }
                }
                if (strategy == AffinePreconditioningStrategy::QR)
                    ARIADNE_TESTING_PROVE(frame.linear_map[1u][0u] != FloatMP(0u, precision));
                for (const auto& sample : {Vector<B>{B(0u, precision), B(0u, precision)},
                                           Vector<B>{B(1u, precision), B(-1, precision)}}) {
                    const auto expected = state(sample);
                    const auto local = frame.normalised_mapping(sample);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        B reconstructed(frame.centre[i]);
                        for (SizeType j = 0u; j != 2u; ++j)
                            reconstructed += B(frame.linear_map[i][j]) * local[j];
                        ARIADNE_TESTING_PROVE(refines(expected[i], reconstructed));
                    }
                }
            }

            // A rectangular state has no square QR orientation. A certified
            // constant stays exactly zero after centring, while a nonzero
            // native remainder must never be treated as an exact constant.
            const auto constant = id[0u].create_constant(B(shift));
            M rectangular({constant});
            const auto zero_frame = factor_native_interval_state<FloatMP>(
                ValidatedVectorMultivariateFunctionPatch(rectangular), factory, AffinePreconditioningStrategy::QR);
            ARIADNE_TESTING_EXPECT_EQUAL(zero_frame.linear_map[0u][0u], FloatMP(1u, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(zero_frame.normalised_mapping.model(0u).error().raw(), FloatMP(0u, precision));
            rectangular.model(0u).set_error(FloatMPError(tiny));
            const auto uncertain_frame = factor_native_interval_state<FloatMP>(
                ValidatedVectorMultivariateFunctionPatch(rectangular), factory, AffinePreconditioningStrategy::TRANSLATE);
            ARIADNE_TESTING_PROVE(uncertain_frame.normalised_mapping.model(0u).error().raw() >= tiny);
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const ValidatedFunctionPatchFactory wrong(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(
                TrivialSweeper<FloatMP>(other)));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                factor_native_interval_state<FloatMP>(erased, wrong, AffinePreconditioningStrategy::QR));
        }
    }

    //! \brief Retain the native inverse and coefficient constants in the actual field.
    Void test_native_mp_affine_field() {
        using namespace IntegrationDetail;
        using B = FloatMPBounds;
        const auto v = EffectiveScalarMultivariateFunction::coordinates(4u);
        const ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({v[0u] + v[2u] + v[3u], v[1u] - v[3u]});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const FloatMP shift = add(up, one, delta);
            const Vector<FloatMP> centre{shift, two};
            auto map = Matrix<FloatMP>::identity(2u, precision);
            map[0u][1u] = shift;
            const auto inverse = native_affine_inverse<FloatMP>(map);
            ARIADNE_TESTING_EXPECT_EQUAL(inverse[0u][1u].precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(inverse[0u][1u].lower_raw(), -shift);
            ARIADNE_TESTING_EXPECT_EQUAL(inverse[0u][1u].upper_raw(), -shift);
            const auto transformed = precondition_native_vector_field<FloatMP>(field, centre, map);
            ARIADNE_TESTING_EXPECT_EQUAL(transformed.argument_size(), 4u);
            const auto result = transformed(Vector<B>{B(zero), B(zero), B(zero), B(zero)});
            // g(0,0,0,0) = (-(1+delta), 2), exactly representable in MP.
            // Containment alone would not detect a silent outward DP conversion.
            ARIADNE_TESTING_EXPECT_EQUAL(result[0u].lower_raw(), -shift);
            ARIADNE_TESTING_EXPECT_EQUAL(result[0u].upper_raw(), -shift);
            ARIADNE_TESTING_EXPECT_EQUAL(result[1u].lower_raw(), two);
            ARIADNE_TESTING_EXPECT_EQUAL(result[1u].upper_raw(), two);
            ARIADNE_TESTING_EXPECT_EQUAL(result[0u].precision(), precision);
            const auto timed = transformed(Vector<B>{B(zero), B(zero), B(one), B(one)});
            // g(0,0,1,1) = (2,1); both trailing arguments matter.
            ARIADNE_TESTING_PROVE(refines(B(two), timed[0u]));
            ARIADNE_TESTING_PROVE(refines(B(one), timed[1u]));
            const auto extended = precondition_native_vector_field<FloatMP>(field, centre, map, true);
            ARIADNE_TESTING_EXPECT_EQUAL(extended.argument_size(), 5u);
            const auto extended_result = extended(Vector<B>{B(zero), B(zero), B(7, precision), B(one), B(one)});
            ARIADNE_TESTING_EXPECT_EQUAL(extended_result[0u].lower_raw(), timed[0u].lower_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(extended_result[0u].upper_raw(), timed[0u].upper_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(extended_result[1u].lower_raw(), timed[1u].lower_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(extended_result[1u].upper_raw(), timed[1u].upper_raw());

            // A physical enclosure whose endpoint differs from the centre
            // by a native-only amount. The inverse box is not a function domain.
            const auto physical_shift = add(up, shift, delta);
            const Box<Interval<UpperBound<FloatMP>>> physical{
                make_interval(B(physical_shift)), make_interval(B(two))};
            const auto local = precondition_native_state_box<FloatMP>(physical, centre, map);
            ARIADNE_TESTING_EXPECT_EQUAL(local[0u].lower_bound().raw(), delta);
            ARIADNE_TESTING_EXPECT_EQUAL(local[0u].upper_bound().raw(), delta);
            ARIADNE_TESTING_EXPECT_EQUAL(local[1u].lower_bound().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(local[1u].upper_bound().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(local[0u].upper_bound().raw().precision(), precision);

            // Non-dyadic inverse: 1/3 must remain a validated native
            // interval, not a midpoint or an outward DP approximation.
            const Vector<FloatMP> origin{zero, zero};
            auto scaled = Matrix<FloatMP>::identity(2u, precision);
            scaled[1u][1u] = FloatMP(3u, precision);
            const auto bounded_inverse = native_affine_inverse<FloatMP>(scaled);
            ARIADNE_TESTING_PROVE(bounded_inverse[1u][1u].lower_raw() < bounded_inverse[1u][1u].upper_raw());
            ARIADNE_TESTING_PROVE(refines(B(one), bounded_inverse[1u][1u] * B(3, precision)));
            const auto scaled_field = precondition_native_vector_field<FloatMP>(field, origin, scaled);
            const auto scaled_value = scaled_field(Vector<B>{B(zero), B(one), B(zero), B(zero)});
            ARIADNE_TESTING_PROVE(refines(B(one), scaled_value[1u]));
            ARIADNE_TESTING_EXPECT_EQUAL(scaled_value[1u].precision(), precision);
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto wrong = Matrix<FloatMP>::identity(2u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                precondition_native_vector_field<FloatMP>(field, centre, wrong));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                precondition_native_state_box<FloatMP>(physical, centre, wrong));
        }
    }

    //! \brief Stationary restoration must use the native physical certificate.
    Void test_native_mp_stationary_restoration() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}};
        const ExactBoxType trailing{{0, 0.125_x}, {1, 2}};
        const auto reach_chart = product(chart, ExactBoxType{{0, 0.125_x}});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, one, delta);
            const auto x = ValidatedScalarMultivariateFunction::coordinates(4u);
            List<ValidatedScalarMultivariateFunction> components;
            components.append(x[0u] - ValidatedNumber(B(shift)));
            components.append(x[2u] + x[3u]);
            const ValidatedVectorMultivariateFunction field(components);
            const Box<Interval<UpperBound<FloatMP>>> tube{
                make_interval(B(shift)), make_interval(B(-1, 1, precision))};
            const auto stationary = native_stationary_physical_components<FloatMP>(
                field, tube, trailing, precision);
            ARIADNE_TESTING_PROVE(stationary[0u]);
            ARIADNE_TESTING_PROVE(!stationary[1u]);
            const Box<Interval<UpperBound<FloatMP>>> wider{
                make_interval(B(one, shift)), make_interval(B(-1, 1, precision))};
            const auto not_stationary = native_stationary_physical_components<FloatMP>(
                field, wider, trailing, precision);
            ARIADNE_TESTING_PROVE(!not_stationary[0u]);
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                native_stationary_physical_components<FloatMP>(field, tube, trailing, other));

            const Vector<FloatMP> centre{shift, two};
            auto matrix = Matrix<FloatMP>::identity(2u, precision);
            matrix[0u][0u] = FloatMP(-2, precision);
            matrix[0u][1u] = one;
            const auto rid = M::identity(reach_chart, exact);
            auto physical = ValidatedVectorMultivariateFunctionPatch(M({rid.get(2u), rid.get(1u) + rid.get(2u)}));
            const auto sample = Vector<B>{B(one), B(zero), B(0.125_x, precision)};
            const auto old_dynamic = physical(sample)[1u];
            restore_native_local_stationary_components<FloatMP>(physical, stationary, centre, matrix, factory);
            const auto restored = physical(sample);
            const auto expected = (B(shift) - B(two));
            ARIADNE_TESTING_EXPECT_EQUAL(restored[0u].lower_raw(), expected.lower_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored[0u].upper_raw(), expected.upper_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored[1u].lower_raw(), old_dynamic.lower_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored[1u].upper_raw(), old_dynamic.upper_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(physical.domain(), reach_chart);

            const auto id = M::identity(chart, exact);
            M carried({id.get(0u) - id.get(1u) + B(shift), id.get(1u)});
            carried.model(0u).set_error(FloatMPError(delta));
            const ValidatedVectorMultivariateFunctionPatch original(carried);
            restore_native_carried_stationary_components<FloatMP>(physical, stationary, original);
            const auto* restored_model = dynamic_cast<const M*>(physical.raw_pointer());
            ARIADNE_TESTING_REQUIRE(restored_model != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_model->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_model->model(0u).error().raw(), delta);
            const auto carried_value = carried(Vector<B>{B(one), B(zero)});
            const auto restored_value = physical(sample);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_value[0u].lower_raw(), carried_value[0u].lower_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored_value[0u].upper_raw(), carried_value[0u].upper_raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored_value[1u].lower_raw(), old_dynamic.lower_raw());

            // Constant polynomial with nonzero remainder is not a singleton.
            // Specialize only the first of these two certified stationary rows.
            const auto constant = id.get(0u).create_constant(B(shift));
            M constants({constant, constant});
            constants.model(1u).set_error(FloatMPError(delta));
            auto seed = ValidatedVectorMultivariateFunctionPatch(id);
            specialize_native_carried_constants<FloatMP>(seed, Vector<Bool>(2u, true),
                ValidatedVectorMultivariateFunctionPatch(constants), factory);
            const auto seeded = seed(Vector<B>{B(zero), B(one)});
            ARIADNE_TESTING_EXPECT_EQUAL(seeded[0u].lower_raw(), shift);
            ARIADNE_TESTING_EXPECT_EQUAL(seeded[0u].upper_raw(), shift);
            ARIADNE_TESTING_EXPECT_EQUAL(seeded[1u].lower_raw(), one);
            ARIADNE_TESTING_EXPECT_EQUAL(seeded[1u].upper_raw(), one);
            ARIADNE_TESTING_PROVE(!exact_constant_taylor_model_component<FloatMP>(
                constants.model(1u), shift));
        }
    }

    //! \brief Orientation selection never discards parameters or carried error.
    Void test_native_mp_affine_continuation_frame() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}, {-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const FloatMP shift = add(up, FloatMP(1u, precision), delta);
            const auto id = M::identity(chart, exact);
            M carried({id.get(0u) + id.get(1u) + id.get(2u) * B(2, precision) + B(shift),
                       id.get(0u) * B(2, precision) - id.get(1u)});
            carried.model(0u).set_error(FloatMPError(delta));
            const ValidatedVectorMultivariateFunctionPatch original(carried);
            for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const auto frame = factor_native_conditioned_endpoint<FloatMP>(original, factory, strategy);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.normalised_mapping.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.physical_mapping.domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.normalised_mapping.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(frame.physical_mapping.model(0u).error().raw(), delta);
                const auto next = carry_native_interval_endpoint_in_frame<FloatMP>(
                    original, ValidatedVectorMultivariateFunctionPatch(frame.normalised_mapping),
                    frame.centre, frame.linear_map);
                const auto rebuilt = reconstruct_native_affine_patch<FloatMP>(
                    ValidatedVectorMultivariateFunctionPatch(next.normalised_mapping),
                    next.centre, next.linear_map, factory);
                const auto range = next.normalised_mapping.range();
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_PROVE(Dyadic(next.local_domain[i].lower_bound()) <= Dyadic(range[i].lower_bound().raw()));
                    ARIADNE_TESTING_PROVE(Dyadic(range[i].upper_bound().raw()) <= Dyadic(next.local_domain[i].upper_bound()));
                }
                for (const auto& sample : {Vector<B>{B(0u, precision), B(0u, precision), B(-1, precision)},
                                           Vector<B>{B(0u, precision), B(0u, precision), B(1u, precision)}}) {
                    const auto expected = carried(sample);
                    const auto actual = rebuilt(sample);
                    for (SizeType i = 0u; i != 2u; ++i)
                        ARIADNE_TESTING_PROVE(refines(expected[i], actual[i]));
                }
            }
        }
    }

    //! \brief Independent native physical budgets retain sub-binary64 bits.
    Void test_native_mp_affine_budget() {
        const auto precision = MultiplePrecision(128_bits);
        const auto other = MultiplePrecision(53_bits);
        const FloatMP base(0.125_x, precision), delta(0x1p-80_x, precision);
        const FloatMP budget = add(up, base, delta);
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const ValidatedIntegrationRequest request(field, chart, suggest(StepSizeType(0.03125_x)));
        TaylorPicardIntegrator solver(StepMaximumError(1e-6));
        solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.125));
        const auto embedded = solver.native_affine_physical_maximum_error(precision);
        ARIADNE_TESTING_EXPECT_EQUAL(embedded, base);
        solver.set_native_mp_sweeper(TrivialSweeper<FloatMP>(precision));
        solver.set_native_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, budget);
        const auto retained = solver.native_affine_physical_maximum_error(precision);
        ARIADNE_TESTING_EXPECT_EQUAL(retained, budget);
        ARIADNE_TESTING_PROVE(retained > base);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.affine_physical_maximum_error());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.native_affine_physical_maximum_error(other));
        const auto step = solver.step_native(request, base);
        ARIADNE_TESTING_PROVE(step.has_affine_continuation());
        const auto result_precision = step.native_precision();
        ARIADNE_TESTING_EXPECT_EQUAL(std::get<MultiplePrecision>(result_precision), precision);
        solver.set_native_mp_sweeper(TrivialSweeper<FloatMP>(other));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(request, FloatMP(0.125_x, other)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_at_precision(request, IntegrationStepSelection(dp)));
        solver.clear_affine_preconditioning();
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, solver.native_affine_physical_maximum_error(precision));
    }

    //! \brief Retain DP and MP geometry in the same continuation object.
    Void test_native_affine_continuation_storage() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}};
        const ValidatedFunctionPatchFactory dp_factory(make_taylor_function_patch_factory(TrivialSweeper<FloatDP>(dp)));
        const auto dp_state = precondition_state(dp_factory.create_identity(chart), dp_factory,
            AffinePreconditioningStrategy::TRANSLATE);
        ARIADNE_TESTING_PROVE(!dp_state.uses_native_mp());
        ARIADNE_TESTING_EXPECT_EQUAL(dp_state.centre()[0u], dp_state.native_centre<FloatDP>()[0u]);
        ARIADNE_TESTING_EXPECT_EQUAL(dp_state.linear_map()[0u][0u], dp_state.native_linear_map<FloatDP>()[0u][0u]);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, dp_state.native_centre<FloatMP>());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, dp_state.native_linear_map<FloatMP>());
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, FloatMP(1u, precision), delta);
            const auto id = M::identity(chart, exact);
            const M carried({id.get(0u) + id.get(1u) + B(shift), id.get(0u) * B(2, precision) - id.get(1u)});
            const ValidatedVectorMultivariateFunctionPatch original(carried);
            for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const auto frame = factor_native_interval_state<FloatMP>(original, factory, strategy);
                const AffineContinuation continuation{strategy, retain_native_interval_frame(frame)};
                const auto& state = continuation.state;
                ARIADNE_TESTING_PROVE(state.uses_native_mp());
                ARIADNE_TESTING_PROVE(state.has_physical_mapping());
                ARIADNE_TESTING_EXPECT_EQUAL(state.native_centre<FloatMP>()[0u], shift);
                ARIADNE_TESTING_EXPECT_EQUAL(state.native_centre<FloatMP>()[0u].precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(state.native_linear_map<FloatMP>()[0u][1u], frame.linear_map[0u][1u]);
                ARIADNE_TESTING_EXPECT_EQUAL(state.native_linear_map<FloatMP>()[0u][1u].precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(state.parameter_domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(state.local_domain(), frame.local_domain);
                const auto* physical = dynamic_cast<const M*>(state.physical_mapping().raw_pointer());
                const auto* normalized = dynamic_cast<const M*>(state.normalised_mapping().raw_pointer());
                ARIADNE_TESTING_REQUIRE(physical != nullptr);
                ARIADNE_TESTING_REQUIRE(normalized != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(physical->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(normalized->precision(), precision);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, state.centre());
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, state.linear_map());
                const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    PreconditionedState(frame.centre, Matrix<FloatMP>::identity(2u, other),
                        frame.local_domain, state.normalised_mapping(), original));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    PreconditionedState(frame.centre, frame.linear_map, ExactBoxType({{0, 0}, {0, 0}}),
                        state.normalised_mapping(), original));
            }
        }
    }

    Void test_solver_independent_preconditioning() {
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(TrivialSweeper<FloatDP>(dp)));
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const auto id = factory.create_identity(domain);
        auto state = factory.create_zeros(2u, domain);
        state[0u] = id[0u] + FloatDPBounds(3, dp) * id[1u];
        state[1u] = FloatDPBounds(2, dp) * id[0u] + hlf(id[1u]);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            const auto factored = precondition_state(state, factory, mode);
            check_factorisation(factored, state, Vector<FloatDPBounds>({0, 0}, dp));
            check_factorisation(factored, state, Vector<FloatDPBounds>({1, -1}, dp));
        }

        // A nonorthogonal but exactly invertible affine chart.
        // x=(1+y0+y1, 2+y1), f=(x0+t+p, x1-p).
        // g=(x0-x1+t+2*p, x1-p).
        using X = FloatDPBounds;
        const Vector<FloatDP> centre({FloatDP(1, dp), FloatDP(2, dp)});
        Matrix<FloatDP> map = Matrix<FloatDP>::identity(2u, dp);
        map[0u][1u] = FloatDP(1, dp);
        const auto local = precondition_state_box(UpperBoxType{
                                                      {0, 2},
                                                      {1, 3}
        },
                                                  centre, map);
        // Check containment in the actual outer enclosure, not a
        // validated comparison against unknown one-sided endpoints.
        ARIADNE_TESTING_PROVE(refines(X(-2, 2, dp), cast_singleton(local[0u])));
        ARIADNE_TESTING_PROVE(refines(X(-1, 1, dp), cast_singleton(local[1u])));

        const auto v = EffectiveScalarMultivariateFunction::coordinates(4u);
        const ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({v[0u] + v[2u] + v[3u], v[1u] - v[3u]});
        const auto transformed = precondition_vector_field(field, centre, map);
        ARIADNE_TESTING_EXPECT_EQUAL(transformed.argument_size(), 4u);
        const auto values = transformed(Vector<X>({X(1, dp), X(-1, dp), X(3, dp), X(2, dp)}));
        ARIADNE_TESTING_PROVE(refines(X(7, dp), values[0u]));
        ARIADNE_TESTING_PROVE(refines(X(-1, dp), values[1u]));

        // A genuinely nonlinear timed/parametric field: test the identity
        // translation and the exact signed sparse orientation independently.
        const ValidatedVectorMultivariateFunction nonlinear =
            EffectiveVectorMultivariateFunction({v[0u] * v[1u] + v[2u] * v[3u],
                                                 v[0u] * v[0u] - v[3u]});
        const auto identity = Matrix<FloatDP>::identity(2u, dp);
        const auto translated_field = precondition_vector_field(nonlinear, centre, identity);
        Matrix<FloatDP> signed_map = identity;
        signed_map[0u][0u] = FloatDP(-1, dp);
        const auto reflected = precondition_vector_field(nonlinear, centre, signed_map);
        const Vector<X> sample({X(1, dp), X(2, dp), X(3, dp), X(2, dp)});
        const auto translated_values = translated_field(sample);
        const auto reflected_values = reflected(sample);
        ARIADNE_TESTING_EXPECT_EQUAL(translated_field.argument_size(), 4u);
        ARIADNE_TESTING_PROVE(refines(X(14, dp), translated_values[0u]));
        ARIADNE_TESTING_PROVE(refines(X(2, dp), translated_values[1u]));
        ARIADNE_TESTING_PROVE(refines(X(-6, dp), reflected_values[0u]));
        ARIADNE_TESTING_PROVE(refines(X(-2, dp), reflected_values[1u]));
        const Vector<FloatDP> zero_centre(2u, FloatDP(0u, dp));
        const auto unchanged = precondition_vector_field(nonlinear, zero_centre, identity);
        const auto expected = nonlinear(sample);
        const auto actual = unchanged(sample);
        for (SizeType i = 0u; i != actual.size(); ++i) {
            ARIADNE_TESTING_PROVE(refines(expected[i], actual[i]));
            ARIADNE_TESTING_PROVE(refines(actual[i], expected[i]));
        }

        // A parameter-only field may be lifted to a legacy timed signature,
        // with no change in its dependence on the parameter.
        const auto p = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction parameter_field =
            EffectiveVectorMultivariateFunction({p[0u] + p[2u], p[1u] - p[2u]});
        const auto lifted = precondition_vector_field(parameter_field, centre, map, true);
        ARIADNE_TESTING_EXPECT_EQUAL(lifted.argument_size(), 4u);
        for (const int time: {-3, 5}) {
            const auto result = lifted(Vector<X>({X(1, dp), X(-1, dp), X(time, dp), X(2, dp)}));
            ARIADNE_TESTING_PROVE(refines(X(4, dp), result[0u]));
            ARIADNE_TESTING_PROVE(refines(X(-1, dp), result[1u]));
        }
    }

    //! \brief The same carried QR pipeline uses two independent ODE solvers.
    //! \brief Public configuration preserves exactly the carried-frame path.
    Void test_configured_affine_continuation() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{
            {  0.5_x,  1.0_x},
            {-0.25_x, 0.25_x}
        };
        const StepSizeType origin(1u), h(0.03125_x);
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const ExactDouble tolerance(1e-6);
        const GradedTaylorSeriesIntegrator plain(step_maximum_error = 1e-8);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            GradedTaylorSeriesIntegrator configured(plain);
            ARIADNE_TESTING_PROVE(!configured.affine_preconditioning().has_value());
            configured.set_affine_preconditioning(mode, tolerance);
            std::unique_ptr<GradedTaylorSeriesIntegrator> owned(configured.clone());
            ARIADNE_TESTING_PROVE(owned->affine_preconditioning().value() == mode);
            ARIADNE_TESTING_EXPECT_EQUAL(owned->affine_physical_maximum_error(), tolerance);
            const IntegratorInterface& solver = *owned;
            auto state = precondition_state(plain.function_factory().create_identity(domain),
                                            plain.function_factory(), mode);
            const auto reference1 = preconditioned_flow_step(plain, field, state, suggest(h),
                                                             mode, tolerance, origin);
            const auto initial_map = plain.function_factory().create_identity(domain);
            const auto first = solver.step(ValidatedIntegrationRequest(field, initial_map, suggest(h), origin));
            ARIADNE_TESTING_PROVE(first.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), reference1.physical.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), domain);
            ARIADNE_TESTING_PROVE(cast_exact_box(first.evolve()) == cast_exact_box(reference1.physical.evolve()));
            const auto reference2 = preconditioned_flow_step(plain, field, reference1.next, suggest(h),
                                                             mode, tolerance, first.final_time());
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, suggest(h)));
            ARIADNE_TESTING_PROVE(second.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), reference2.physical.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), domain);
            ARIADNE_TESTING_PROVE(cast_exact_box(second.evolve()) == cast_exact_box(reference2.physical.evolve()));
            ARIADNE_TESTING_PROVE(cast_exact_box(second.reach()) == cast_exact_box(reference2.physical.reach()));
            ARIADNE_TESTING_PROVE(second.affine_continuation()->strategy == mode);
            const auto& carried = second.affine_continuation()->state;
            ARIADNE_TESTING_EXPECT_EQUAL(carried.local_domain(), reference2.next.local_domain());
            ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(carried.normalised_mapping().range())) ==
                                  cast_exact_box(UpperBoxType(reference2.next.normalised_mapping().range())));
            const Vector<X> point({X(0.75_x, dp), X(0, dp)});
            const X elapsed(second.final_time() - origin, dp);
            const auto endpoint = second.evolve_model()(point);
            ARIADNE_TESTING_PROVE(refines(point[0u] * cos(elapsed), endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(point[0u] * sin(elapsed), endpoint[1u]));
            const auto fixed = solver.step(ValidatedIntegrationRequest(field, domain, h, bound, origin));
            ARIADNE_TESTING_EXPECT_EQUAL(fixed.time_step(), h);
            ARIADNE_TESTING_PROVE(fixed.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          owned->set_affine_preconditioning(mode, ExactDouble(0u)));
            ARIADNE_TESTING_PROVE(owned->affine_preconditioning().value() == mode);
            owned->clear_affine_preconditioning();
            const auto ordinary = solver.step(ValidatedIntegrationRequest(field, second, suggest(h)));
            ARIADNE_TESTING_PROVE(!ordinary.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.evolve_model().domain(), domain);
            // Start from a non-identity parameterization, rather than a box restart.
            owned->set_affine_preconditioning(mode, tolerance);
            const auto restarted = solver.step(ValidatedIntegrationRequest(field,
                                                                           second.evolve_model(), suggest(h), second.final_time()));
            ARIADNE_TESTING_PROVE(restarted.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_EQUAL(restarted.evolve_model().domain(), domain);
            const X restarted_elapsed(restarted.final_time() - origin, dp);
            const auto restarted_endpoint = restarted.evolve_model()(point);
            ARIADNE_TESTING_PROVE(refines(point[0u] * cos(restarted_elapsed), restarted_endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(point[0u] * sin(restarted_elapsed), restarted_endpoint[1u]));
        }
    }

    //! \brief Nested same-stage profiling counts the enclosing interval only.
    Void test_nested_affine_profile() {
        using namespace IntegrationDetail;
        AffineStepProfile profile;
        {
            const ScopedAffineStepProfile scope(&profile);
            AffineProfileTimer enclosing(AffineProfileStage::LocalAttempt);
            {
                AffineProfileTimer nested(AffineProfileStage::LocalAttempt);
                nested.switch_to(AffineProfileStage::SeriesRecurrence);
            }
            enclosing.stop();
            AffineProfileTimer separate(AffineProfileStage::LocalAttempt);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(profile.measurements[static_cast<std::size_t>(AffineProfileStage::LocalAttempt)].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.measurements[static_cast<std::size_t>(AffineProfileStage::SeriesRecurrence)].calls, 1u);
        for (const auto depth: profile.active_depth) {
            ARIADNE_TESTING_EXPECT_EQUAL(depth, 0u);
        }
    }

    //! \brief Affine benchmarks report stable timing and outcome labels.
    Void test_affine_profile_labels() {
        using namespace IntegrationDetail;
        constexpr auto stages = std::to_array<std::string_view>({
            "bounds", "field-preparation", "local-attempt", "procedure-preparation",
            "series-recurrence", "centre-proposal", "gronwall-certificate", "flow-assembly",
            "reconstruction", "composition", "transition", "proposal-preparation",
            "step", "producer-generation", "producer-certification", "producer-assembly",
            "producer-completion", "producer-local-generation", "producer-local-map-preparation",
            "producer-argument-preparation", "producer-carried-map-assembly", "producer-local-certification",
            "composition-kernel", "picard-auxiliary-integral", "picard-point-range",
            "picard-jacobian", "picard-defect-range", "picard-defect-construction",
            "producer-local-forward-restriction", "producer-local-endpoint-section",
            "producer-initial-default-range", "producer-initial-bernstein-observation"});
        static_assert(stages.size() == AffineStepProfile::stage_count);
        for (std::size_t i = 0u; i != stages.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(affine_profile_stage_name(static_cast<AffineProfileStage>(i))), stages[i]);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(affine_profile_stage_name(AffineProfileStage::Count)), "unknown");
        ARIADNE_TESTING_EXPECT_EQUAL(
            std::string_view(affine_profile_stage_name(static_cast<AffineProfileStage>(stages.size() + 1u))), "unknown");

        constexpr auto events = std::to_array<std::string_view>({
            "gronwall-uncertified", "gronwall-local-rejected", "gronwall-local-accepted", "physical-reach-rejected",
            "physical-endpoint-rejected", "timed-bound-call", "timed-bound-reduced", "timed-clock-rounded",
            "timed-native-step-rejected", "timed-attempt-halved",
            "euler-adaptive-calls", "euler-adaptive-root-accepted", "euler-adaptive-lipschitz-reduced",
            "euler-adaptive-contraction-rejected", "euler-fixed-calls", "euler-fixed-lipschitz-rejected",
            "euler-fixed-contraction-rejected", "covering-root-accepted", "covering-root-rejected",
            "covering-region-calls", "covering-region-rejected", "covering-accepted", "covering-rejected",
            "covering-fallback", "bounded-bound-calls", "bounded-bound-reduced", "bounded-flow-attempts",
            "bounded-flow-rejected", "affine-autonomous-retry", "covering-temporal-retry",
            "covering-baseline-accepted", "covering-ascent-attempt", "covering-ascent-accepted",
            "covering-budget-reached", "covering-warm-start", "covering-backtrack",
            "covering-geometry-reused", "covering-geometry-replayed",
            "euler-field-evaluations", "euler-expansion-attempts", "euler-refinement-attempts"});
        static_assert(events.size() == AffineStepProfile::event_count);
        for (std::size_t i = 0u; i != events.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(affine_profile_event_name(static_cast<AffineProfileEvent>(i))), events[i]);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(std::string_view(affine_profile_event_name(AffineProfileEvent::Count)), "unknown");
        ARIADNE_TESTING_EXPECT_EQUAL(
            std::string_view(affine_profile_event_name(static_cast<AffineProfileEvent>(events.size() + 1u))), "unknown");
    }

    //! \brief Preserve an explicit carried sweeper independently of the local solver.
    Void test_configured_carried_sweeper() {
        using X = FloatDPBounds;
        using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{
            {  0.5_x,  1.0_x},
            {-0.25_x, 0.25_x}
        };
        const StepSizeType h(0.03125_x);
        const ValidatedFunctionPatchFactory carried_factory(
            make_taylor_function_patch_factory(GradedThresholdSweeper<FloatDP>(dp, 6u, FloatDP(ExactDouble(1.25e-8), dp))));
        const auto initial = carried_factory.create_identity(domain);
        const auto properties_text = [](const ValidatedVectorMultivariateFunctionPatch& patch) {
            const auto& model = dynamic_cast<const Native&>(patch.reference());
            std::ostringstream stream;
            stream << model.properties();
            return stream.str();
        };
        const auto expected_properties = properties_text(initial);
        for (const bool symbolic_enabled: {false, true}) {
            GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-8);
            solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-6));
            if (symbolic_enabled) {
                solver.set_remainder_policy(SymbolicRemainderPolicy(32u));
            }
            const auto first = solver.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, suggest(h)));
            for (const auto* step: {&first, &second}) {
                ARIADNE_TESTING_PROVE(step->has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(step->evolve_model().domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(properties_text(step->evolve_model()), expected_properties);
                ARIADNE_TESTING_EXPECT_EQUAL(properties_text(step->affine_continuation()->state.normalised_mapping()), expected_properties);
                ARIADNE_TESTING_PROVE((step->symbolic_continuation() != nullptr) == symbolic_enabled);
                const Vector<X> point({X(0.75_x, dp), X(0, dp)});
                const X elapsed(step->final_time(), dp);
                const auto endpoint = step->evolve_model()(point);
                ARIADNE_TESTING_PROVE(refines(point[0u] * cos(elapsed), endpoint[0u]));
                ARIADNE_TESTING_PROVE(refines(point[0u] * sin(elapsed), endpoint[1u]));
            }
        }
    }

    //! \brief Check fixed-order original-field evaluation through common requests.
    Void test_configured_original_affine_procedure() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        GradedTaylorSeriesIntegrator configured(step_maximum_error = 1e-7);
        configured.set_minimum_spacial_order(5u);
        configured.set_maximum_spacial_order(5u);
        configured.set_minimum_temporal_order(5u);
        configured.set_maximum_temporal_order(5u);
        const auto& factory = configured.function_factory();
        const auto id = factory.create_identity(domain);
        auto initial = factory.create_zeros(2u, domain);
        initial[0u] = X(1, dp) + X(0.125_x, dp) * id[0u] + X(0.25_x, dp) * id[1u];
        initial[1u] = X(1, dp) + X(0.25_x, dp) * id[0u] + X(0.125_x, dp) * id[1u];
        const Vector<X> point({X(1, dp), X(-1, dp)});
        const auto value = initial(point);
        for (const auto orientation: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            configured.set_affine_preconditioning(orientation, ExactDouble(1e-7));
            for (const auto bounding: {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                configured.set_affine_bounding_coordinates(bounding);
                for (const auto evaluation: {GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION,
                                             GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE}) {
                    for (const auto endpoint_evaluation: {AffineEndpointEvaluation::NATIVE_ENDPOINT,
                                                          AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION}) {
                        configured.set_affine_endpoint_evaluation(endpoint_evaluation);
                        configured.set_affine_evaluation(evaluation);
                        std::unique_ptr<GradedTaylorSeriesIntegrator> owned(configured.clone());
                        ARIADNE_TESTING_PROVE(owned->affine_bounding_coordinates() == bounding);
                        ARIADNE_TESTING_PROVE(owned->affine_evaluation() == evaluation);
                        ARIADNE_TESTING_PROVE(owned->affine_endpoint_evaluation() == endpoint_evaluation);
                        const IntegratorInterface& solver = *owned;
                        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
                        const auto second = solver.step(ValidatedIntegrationRequest(field, first, suggest(h)));
                        ARIADNE_TESTING_PROVE(first.has_affine_continuation());
                        ARIADNE_TESTING_PROVE(second.has_affine_continuation());
                        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), domain);
                        const X elapsed(second.final_time(), dp);
                        const auto endpoint = second.evolve_model()(point);
                        ARIADNE_TESTING_PROVE(refines(value[0u] * cos(elapsed) - value[1u] * sin(elapsed), endpoint[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u] * sin(elapsed) + value[1u] * cos(elapsed), endpoint[1u]));
                        const auto reach = second.reach_models()[0u](Vector<X>({point[0u], point[1u], X(0, dp)}));
                        const X start(second.initial_time(), dp);
                        ARIADNE_TESTING_PROVE(refines(value[0u] * cos(start) - value[1u] * sin(start), reach[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u] * sin(start) + value[1u] * cos(start), reach[1u]));
                        const auto final_sections = second.reach_sections(second.final_time());
                        ARIADNE_TESTING_PROVE(final_sections.size() == 1u);
                        const auto final_section = final_sections[0u](point);
                        ARIADNE_TESTING_PROVE(refines(value[0u] * cos(elapsed) - value[1u] * sin(elapsed), final_section[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u] * sin(elapsed) + value[1u] * cos(elapsed), final_section[1u]));
                    }
                }
            }
        }
        configured.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      configured.step(ValidatedIntegrationRequest(field, initial, suggest(h))));
        // The hybrid configuration uses the original Procedure only for
        // SERIES fallback, while certifying the proposal on the true field.
        configured.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        for (const auto construction: {GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                       GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
            configured.set_candidate_construction(construction);
            std::unique_ptr<GradedTaylorSeriesIntegrator> hybrid(configured.clone());
            ARIADNE_TESTING_PROVE(hybrid->candidate_construction() == construction);
            ARIADNE_TESTING_PROVE(hybrid->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
            const auto first = hybrid->step(ValidatedIntegrationRequest(field, initial, suggest(h)));
            const auto second = hybrid->step(ValidatedIntegrationRequest(field, first, suggest(h)));
            ARIADNE_TESTING_PROVE(second.has_affine_continuation());
            const X elapsed(second.final_time(), dp);
            const auto endpoint = second.evolve_model()(point);
            ARIADNE_TESTING_PROVE(refines(value[0u] * cos(elapsed) - value[1u] * sin(elapsed), endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(value[0u] * sin(elapsed) + value[1u] * cos(elapsed), endpoint[1u]));
        }
        // A separate residual degree must survive cloning in the explicit
        // affine path, without changing the configured candidate orders.
        configured.set_gronwall_residual_evaluation_degree(15u);
        std::unique_ptr<GradedTaylorSeriesIntegrator> high_degree(configured.clone());
        ARIADNE_TESTING_EXPECT_EQUAL(high_degree->gronwall_residual_evaluation_degree(), 15u);
        const auto high_first = high_degree->step(ValidatedIntegrationRequest(field, initial, suggest(h)));
        const auto high_second = high_degree->step(ValidatedIntegrationRequest(field, high_first, suggest(h)));
        ARIADNE_TESTING_PROVE(high_second.has_affine_continuation());
        const X high_elapsed(high_second.final_time(), dp);
        const auto high_endpoint = high_second.evolve_model()(point);
        ARIADNE_TESTING_PROVE(refines(value[0u] * cos(high_elapsed) - value[1u] * sin(high_elapsed), high_endpoint[0u]));
        ARIADNE_TESTING_PROVE(refines(value[0u] * sin(high_elapsed) + value[1u] * cos(high_elapsed), high_endpoint[1u]));
        configured.set_gronwall_residual_evaluation_degree(0u);

        // The physical proposal must not silently become an ordinary patch.
        configured.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      configured.step(ValidatedIntegrationRequest(field, initial, suggest(h))));

        // The new section option must not be silently applied to timed
        // requests or to backends certifying their endpoints independently.
        configured.set_correction(GradedTaylorSeriesCorrection::SERIES);
        configured.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
        configured.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION);
        configured.set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
        const auto tx = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto ty = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const ValidatedVectorMultivariateFunction timed = EffectiveVectorMultivariateFunction({-ty, tx});
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      configured.step(ValidatedIntegrationRequest(timed, domain, StepSizeType(0u), h, ExactBoxType(0u), bound)));
    }

    Void test_generic_preconditioned_flow() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        const StepSizeType origin(1u);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8);
        GradedTaylorSeriesIntegrator gronwall(step_maximum_error = 1e-8);
        gronwall.set_minimum_spacial_order(5u);
        gronwall.set_maximum_spacial_order(5u);
        gronwall.set_minimum_temporal_order(5u);
        gronwall.set_maximum_temporal_order(5u);
        gronwall.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        TaylorPicardIntegrator picard(step_maximum_error = 1e-8);
        using X = FloatDPBounds;
        const Vector<X> point({X(1, dp), X(-1, dp)});
        for (const IntegratorInterface* backend: {
                 static_cast<const IntegratorInterface*>(&graded),
                 static_cast<const IntegratorInterface*>(&gronwall),
                 static_cast<const IntegratorInterface*>(&picard)}) {
            const auto& factory = backend->function_factory();
            const auto id = factory.create_identity(domain);
            auto mapping = factory.create_zeros(2u, domain);
            mapping[0u] = X(1, dp) + X(0.125_x, dp) * id[0u] + X(0.25_x, dp) * id[1u];
            mapping[1u] = X(1, dp) + X(0.25_x, dp) * id[0u] + X(0.125_x, dp) * id[1u];
            const auto initial = mapping(point);
            for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                auto state = precondition_state(mapping, factory, mode);
                StepSizeType elapsed(0u);
                for (SizeType k = 0u; k != 2u; ++k) {
                    const auto step = preconditioned_flow_step(*backend, field, state,
                                                               suggest(h), mode, ExactDouble(1e-6), origin + elapsed);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.physical.initial_time(), origin + elapsed);
                    ARIADNE_TESTING_EXPECT_GREATER(step.physical.time_step(), StepSizeType(0u));
                    ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.physical.time_step(), h);
                    const X before(elapsed, dp);
                    const auto section = step.physical.reach_sections(origin + elapsed);
                    const auto reach = section[0u](point);
                    ARIADNE_TESTING_PROVE(refines(initial[0u] * cos(before) - initial[1u] * sin(before), reach[0u]));
                    ARIADNE_TESTING_PROVE(refines(initial[0u] * sin(before) + initial[1u] * cos(before), reach[1u]));
                    elapsed += step.physical.time_step();
                    const X time(elapsed, dp);
                    const auto endpoint = step.physical.evolve_model()(point);
                    ARIADNE_TESTING_PROVE(refines(initial[0u] * cos(time) - initial[1u] * sin(time), endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(initial[0u] * sin(time) + initial[1u] * cos(time), endpoint[1u]));
                    ARIADNE_TESTING_PROVE(step.next.parameter_domain() == domain);
                    state = step.next;
                }
            }
        }
    }

    //! \brief Timed generic step preserves an original fixed parameter.
    Void test_generic_preconditioned_timed_flow() {
        using X = FloatDPBounds;
        TaylorPicardIntegrator integrator(step_maximum_error = 1e-8);
        const EulerBounder bounder;
        const auto coordinates = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({coordinates[1u] + coordinates[2u]});
        const ExactBoxType domain{
            {0, 1},
            {2, 3}
        };
        const ExactBoxType parameters{
            {2, 3}
        };
        integrator.set_affine_bounder(bounder);
        integrator.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-6));
        const StepSizeType start(1u), h(0.015625_x);
        const Vector<X> point({X(0.5_x, dp), X(2.5_x, dp)});
        const ExactBoxType initial{
            {0, 1}
        };
        const UpperBoxType bound{
            {-1, 2}
        };
        const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, start, h, parameters, bound));
        ARIADNE_TESTING_PROVE(step.has_affine_continuation());
        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(step.has_explicit_time());
        ARIADNE_TESTING_PROVE(step.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(step.affine_continuation()->state.parameter_domain() == domain);
        const X duration(h, dp);
        const X expected = point[0u] + (X(start, dp) + point[1u]) * duration + hlf(sqr(duration));
        ARIADNE_TESTING_PROVE(refines(expected, step.evolve_model()(point)[0u]));
    }

    //! \brief Retain the original rotation scenario with the common carried API.
    Void test_rotating_flow_and_carried_state() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain(2u, ExactIntervalType(0.875_x, 1.125_x));
        const StepSizeType h(0.03125_x);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-6);
            solver.set_minimum_spacial_order(5u);
            solver.set_maximum_spacial_order(5u);
            solver.set_minimum_temporal_order(5u);
            solver.set_maximum_temporal_order(5u);
            solver.set_affine_preconditioning(mode, ExactDouble(1e-6));
            const auto initial = solver.function_factory().create_identity(domain);
            std::optional<ValidatedIntegrationStep> previous;
            StepSizeType elapsed(0u);
            for (SizeType k = 0u; k != 2u; ++k) {
                const auto request = previous
                                       ? ValidatedIntegrationRequest(field, *previous, suggest(h))
                                       : ValidatedIntegrationRequest(field, initial, suggest(h));
                const auto step = solver.step(request);
                ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.time_step(), h);
                elapsed += step.time_step();
                const FloatDPBounds t(elapsed, dp);
                const Vector<FloatDPBounds> point({1, 1}, dp);
                const auto value = step.evolve_model()(point);
                ARIADNE_TESTING_PROVE(refines(cos(t) - sin(t), value[0u]));
                ARIADNE_TESTING_PROVE(refines(sin(t) + cos(t), value[1u]));
                ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.centre().size(), 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain(), domain);
                ARIADNE_TESTING_PROVE(definitely(is_bounded(step.reach())));
                previous = step;
            }
        }
    }

    Void test_generic_correlated_external_clock_and_constant_parameters() {
        const auto c = EffectiveScalarMultivariateFunction::coordinates(5u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[3u] * c[2u] + c[4u], 0 * c[0u]});
        const ExactBoxType domain(2u, ExactIntervalType(-1, 1));
        const StepSizeType maximum(0.03125_x);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-7);
        TaylorPicardIntegrator picard(step_maximum_error = 1e-7);
        const EulerBounder bounder;
        for (const IntegratorInterface* backend: {
                 static_cast<const IntegratorInterface*>(&graded),
                 static_cast<const IntegratorInterface*>(&picard)}) {
            for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const auto& factory = backend->function_factory();
                const auto id = factory.create_identity(domain);
                auto initial = factory.create_zeros(2u, domain);
                initial[0u] = 1 + id[0u] + 2 * id[1u];
                initial[1u] = 3 - id[0u] + id[1u];
                const auto origin = 2 + id[0u] / 8;
                auto parameters = factory.create_zeros(2u, domain);
                parameters[0u] = 1 + id[1u] / 4;
                parameters[1u] = -1 + id[0u] / 8;
                std::unique_ptr<IntegratorBase> configured(dynamic_cast<const IntegratorBase&>(*backend).clone());
                configured->set_affine_preconditioning(mode, ExactDouble(1e-6));
                configured->set_affine_bounder(bounder);
                std::optional<ValidatedIntegrationStep> previous;
                StepSizeType total(0u);
                for (Nat tick = 0u; tick != 3u; ++tick) {
                    const auto request = previous
                                           ? ValidatedIntegrationRequest::with_conditioning(field, *previous, origin + total, parameters, suggest(maximum))
                                           : ValidatedIntegrationRequest::with_conditioning(field, initial, origin + total, parameters, suggest(maximum));
                    const auto result = configured->step(request);
                    ARIADNE_TESTING_PROVE(result.has_affine_continuation());
                    ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(result.time_step() <= maximum);
                    const auto next_time = total + result.time_step();
                    const auto expected = initial[0u] + parameters[0u] * (origin * FloatDPBounds(next_time, dp) + FloatDPBounds(next_time * next_time / 2, dp)) + parameters[1u] * FloatDPBounds(next_time, dp);
                    const auto residual = result.evolve_model()[0u] - expected;
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()), ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), domain);
                    for (int first: {-1, 1})
                        for (int second: {-1, 1}) {
                            const Vector<FloatDPBounds> point({first, second}, dp);
                            const FloatDPBounds duration(next_time, dp);
                            const FloatDPBounds clock = FloatDPBounds(2, dp) + FloatDPBounds(first, dp) / 8;
                            const FloatDPBounds p0 = FloatDPBounds(1, dp) + FloatDPBounds(second, dp) / 4;
                            const FloatDPBounds p1 = FloatDPBounds(-1, dp) + FloatDPBounds(first, dp) / 8;
                            const auto exact = FloatDPBounds(1 + first + 2 * second, dp) + p0 * (clock * duration + duration * duration / 2) + p1 * duration;
                            ARIADNE_TESTING_PROVE(refines(exact, result.evolve_model()(point)[0u]));
                        }
                    ARIADNE_TESTING_EXPECT_EQUAL(result.affine_continuation()->state.centre().size(), 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.affine_continuation()->state.parameter_domain(), domain);
                    check_stationary_parameterised_component(result.evolve_model(), initial);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.reach_models().size(), 1u);
                    ARIADNE_TESTING_PROVE(!result.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain().dimension(), 0u);
                    const auto& tube = result.reach_models()[0u];
                    ARIADNE_TESTING_EXPECT_EQUAL(tube.domain(), product(domain, ExactIntervalType(0, result.time_step())));
                    const auto elapsed = factory.create_coordinate(tube.domain(), domain.dimension()) + total;
                    const ExactIntervalType step_time(0, result.time_step());
                    const auto expected_tube = embed(initial.get(0u), step_time) + embed(parameters.get(0u), step_time) * (embed(origin, step_time) * elapsed + elapsed * elapsed / 2) + embed(parameters.get(1u), step_time) * elapsed;
                    const auto tube_residual = tube[0u] - expected_tube;
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(tube_residual.range()), ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                    previous = result;
                    total = next_time;
                }
                ARIADNE_TESTING_EXPECT_EQUAL(parameters.domain(), domain);
            }
        }
    }

    // Check the structural Taylor invariant, not merely set inclusion.
    Void check_stationary_component(
        const ValidatedVectorMultivariateFunctionPatch& mapping,
        const FloatDP& constant_value) {
        const auto& taylor =
            dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(
                mapping.reference());
        const auto& model = taylor.model(0u);
        ARIADNE_TESTING_EXPECT_EQUAL(model.value().raw(), constant_value);
        ARIADNE_TESTING_EXPECT_EQUAL(
            model.error().raw(), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(model.number_of_nonzeros(), 1u);
    }

    // A component with zero derivative and a constant initial Taylor model
    // must remain structurally constant while another component evolves.
    Void test_stationary_constant_component_in_coupled_flow() {
        auto zero = EffectiveScalarMultivariateFunction::constant(2u, 0);
        auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({zero, y});
        ExactBoxType parameter_domain(2u, ExactIntervalType(-0.5_x, 0.5_x));
        const FloatDP constant_value(1.25_x, dp);
        const StepSizeType h(0.03125_x);

        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE,
                         AffinePreconditioningStrategy::QR}) {
            ARIADNE_TESTING_NOTE(
                "Constant component with preconditioning="
                << (mode == AffinePreconditioningStrategy::QR ? "QR" : "TRANSLATE"));
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(5u);
            integrator.set_maximum_spacial_order(5u);
            integrator.set_minimum_temporal_order(5u);
            integrator.set_maximum_temporal_order(5u);
            integrator.set_affine_preconditioning(mode, ExactDouble(1e-6));

            const auto& factory = integrator.function_factory();
            auto initial = factory.create_zeros(2u, parameter_domain);
            initial[0u] = factory.create_constant(
                parameter_domain, FloatDPBounds(constant_value));
            initial[1u] = factory.create_coordinate(parameter_domain, 1u);
            check_stationary_component(initial, constant_value);

            const auto state = precondition_state(initial, factory, mode);
            ARIADNE_TESTING_EXPECT_EQUAL(state.centre()[0u], constant_value);
            std::optional<ValidatedIntegrationStep> previous;
            for (SizeType k = 0u; k != 3u; ++k) {
                const auto request = previous
                                       ? ValidatedIntegrationRequest(field, *previous, suggest(h))
                                       : ValidatedIntegrationRequest(field, initial, suggest(h));
                const auto step = integrator.step(request);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                for (const auto& reach: step.reach_models()) {
                    check_stationary_component(reach, constant_value);
                }
                check_stationary_component(step.evolve_model(), constant_value);
                ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.centre()[0u], constant_value);
                previous = step;
            }
        }
    }

    // A stationary component may be a nonconstant function of the initial
    // parameters.  It must keep the *same* Taylor model through repeated
    // integration, including all coefficients and its validated remainder.
    Void check_stationary_parameterised_component(
        const ValidatedVectorMultivariateFunctionPatch& actual,
        const ValidatedVectorMultivariateFunctionPatch& expected) {
        const auto& actual_taylor =
            dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(
                actual.reference());
        const auto& expected_taylor =
            dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(
                expected.reference());
        const auto& actual_model = actual_taylor.model(1u);
        const auto& expected_model = expected_taylor.model(1u);
        ARIADNE_TESTING_EXPECT_EQUAL(actual_model.value().raw(),
                                     expected_model.value().raw());
        ARIADNE_TESTING_EXPECT_EQUAL(actual_model.error().raw(),
                                     expected_model.error().raw());
        ARIADNE_TESTING_EXPECT_EQUAL(actual_model.number_of_nonzeros(),
                                     expected_model.number_of_nonzeros());
        for (auto it = expected_model.expansion().begin();
             it != expected_model.expansion().end(); ++it) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual_model[it->index()],
                                         it->coefficient());
        }
    }

    Void test_stationary_parameterised_component() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        auto b = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        auto zero = EffectiveScalarMultivariateFunction::constant(2u, 0);
        ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({x + b, zero});
        ExactBoxType parameter_domain = {
            {0.875_x, 1.125_x},
            { 1.25_x,  1.75_x}
        };
        const StepSizeType h(0.03125_x);

        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE,
                         AffinePreconditioningStrategy::QR}) {
            ARIADNE_TESTING_NOTE(
                "Stationary parameterised component, mode="
                << (mode == AffinePreconditioningStrategy::QR ? "QR" : "TRANSLATE"));
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(5u);
            integrator.set_maximum_spacial_order(5u);
            integrator.set_minimum_temporal_order(5u);
            integrator.set_maximum_temporal_order(5u);
            integrator.set_affine_preconditioning(mode, ExactDouble(1e-6));
            const auto initial =
                integrator.function_factory().create_identity(parameter_domain);
            std::optional<ValidatedIntegrationStep> previous;
            for (SizeType k = 0u; k != 3u; ++k) {
                const auto request = previous
                                       ? ValidatedIntegrationRequest(field, *previous, suggest(h))
                                       : ValidatedIntegrationRequest(field, initial, suggest(h));
                const auto step = integrator.step(request);
                ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0u));
                check_stationary_parameterised_component(step.evolve_model(), initial);
                for (const auto& reach: step.reach_models()) {
                    check_stationary_parameterised_component(reach,
                                                             embed(initial, ExactIntervalType(0, step.time_step())));
                }
                previous = step;
            }
        }
    }

    //! \brief Retain stationary correlated physical maps with independent solvers.
    Void test_generic_stationary_component() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto b = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, 0);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x + b, zero});
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8);
        TaylorPicardIntegrator picard(step_maximum_error = 1e-8);
        const Vector<X> point({X(1, dp), X(-1, dp)});
        for (const IntegratorInterface* backend: {
                 static_cast<const IntegratorInterface*>(&graded),
                 static_cast<const IntegratorInterface*>(&picard)}) {
            const auto& factory = backend->function_factory();
            const auto id = factory.create_identity(domain);
            auto initial = factory.create_zeros(2u, domain);
            initial[0u] = X(1, dp) + X(0.125_x, dp) * id[0u] + X(0.25_x, dp) * id[1u];
            initial[1u] = X(2, dp) + X(0.25_x, dp) * id[0u] + X(0.125_x, dp) * id[1u];
            const auto values = initial(point);
            for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                auto state = precondition_state(initial, factory, mode);
                StepSizeType elapsed(0u);
                for (SizeType k = 0u; k != 3u; ++k) {
                    const auto step = preconditioned_flow_step(*backend, field, state,
                                                               suggest(h), mode, ExactDouble(1e-6), elapsed);
                    check_stationary_parameterised_component(step.physical.evolve_model(), initial);
                    check_stationary_parameterised_component(step.next.physical_mapping(), initial);
                    for (const auto& reach: step.physical.reach_models()) {
                        const auto time = reach.domain()[*step.physical.reach_time_index()];
                        check_stationary_parameterised_component(reach, embed(initial, time));
                    }
                    elapsed = step.physical.final_time();
                    const auto endpoint = step.physical.evolve_model()(point);
                    ARIADNE_TESTING_PROVE(refines(
                        (values[0u] + values[1u]) * exp(X(elapsed, dp)) - values[1u], endpoint[0u]));
                    state = step.next;
                }
            }
        }
    }

    //! \brief A singleton stays exact even if the local box is widened.
    Void test_generic_stationary_constant() {
        using X = FloatDPBounds;
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, 0);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({zero, y});
        const ExactBoxType domain(2u, ExactIntervalType(-0.5_x, 0.5_x));
        const FloatDP constant(1.25_x, dp);
        const StepSizeType h(0.03125_x);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8);
        TaylorPicardIntegrator picard(step_maximum_error = 1e-8);
        const Vector<X> point({X(0, dp), X(0.25_x, dp)});
        for (const IntegratorInterface* backend: {
                 static_cast<const IntegratorInterface*>(&graded),
                 static_cast<const IntegratorInterface*>(&picard)}) {
            const auto& factory = backend->function_factory();
            auto initial = factory.create_zeros(2u, domain);
            initial[0u] = factory.create_constant(domain, constant);
            initial[1u] = factory.create_coordinate(domain, 1u);
            for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                auto state = precondition_state(initial, factory, mode);
                StepSizeType elapsed(0u);
                for (SizeType k = 0u; k != 3u; ++k) {
                    const auto step = preconditioned_flow_step(*backend, field, state,
                                                               suggest(h), mode, ExactDouble(1e-6), elapsed);
                    check_stationary_component(step.physical.evolve_model(), constant);
                    for (const auto& reach: step.physical.reach_models()) {
                        check_stationary_component(reach, constant);
                    }
                    check_stationary_component(step.next.physical_mapping(), constant);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.next.centre()[0u], constant);
                    elapsed = step.physical.final_time();
                    const auto endpoint = step.physical.evolve_model()(point);
                    ARIADNE_TESTING_PROVE(refines(point[1u] * exp(X(elapsed, dp)), endpoint[1u]));
                    state = step.next;
                }
            }
        }
    }

    //! \brief Unattainable fixed-step certificates must terminate rather than halve forever.
    Void test_gronwall_candidate_outside_solution_bound() {
        // x'=-x, x(0) in [1,9/8]. The true solution for 0<=t<=1/4
        // is in [99/128,9/8], but the degree-one time polynomial
        // x(1-t) takes the value 3/4, outside that certified box.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-x});
        const ExactBoxType initial{
            {1.0_x, 1.125_x}
        };
        const UpperBoxType bound{
            {0.7734375_x, 1.125_x}
        };
        const StepSizeType h(0.25_x);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 0.125);
        solver.set_sweeper(GradedSweeper<FloatDP>(dp, 6u));
        solver.set_minimum_spacial_order(1u);
        solver.set_maximum_spacial_order(1u);
        solver.set_minimum_temporal_order(1u);
        solver.set_maximum_temporal_order(1u);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        ARIADNE_TESTING_PROVE(refines(exp(FloatDPBounds(-0.25_x, dp)), FloatDPBounds(0.7734375_x, 1.125_x, dp)));
        const Vector<FloatDPBounds> check_point({FloatDPBounds(1.0625_x, dp), FloatDPBounds(0.25_x, dp)});
        ARIADNE_TESTING_PROVE(solver.candidate_construction() == GradedTaylorSeriesCandidate::DIRECT);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.gronwall_residual_evaluation_degree(), 0u);
        solver.set_gronwall_residual_evaluation_degree(15u);
        std::unique_ptr<GradedTaylorSeriesIntegrator> high_degree(solver.clone());
        ARIADNE_TESTING_EXPECT_EQUAL(high_degree->gronwall_residual_evaluation_degree(), 15u);
        const auto higher_flow = high_degree->flow_step(field, initial, h, bound);
        ARIADNE_TESTING_PROVE(definitely(higher_flow.error() <= solver.step_maximum_error()));
        ARIADNE_TESTING_PROVE(refines(check_point[0u] * exp(-check_point[1u]), higher_flow(check_point)[0u]));
        solver.set_gronwall_residual_evaluation_degree(0u);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.gronwall_residual_evaluation_degree(), 0u);
        for (const auto construction: {GradedTaylorSeriesCandidate::DIRECT, GradedTaylorSeriesCandidate::TAYLOR_PATCH}) {
            solver.set_candidate_construction(construction);
            std::unique_ptr<GradedTaylorSeriesIntegrator> owned(solver.clone());
            ARIADNE_TESTING_PROVE(owned->candidate_construction() == construction);
            const auto flow = owned->flow_step(field, initial, h, bound);
            ARIADNE_TESTING_PROVE(definitely(flow.error() <= solver.step_maximum_error()));
            for (const auto& t: {0.0_x, 0.125_x, 0.25_x}) {
                for (const auto& u: {1.0_x, 1.0625_x, 1.125_x}) {
                    const Vector<FloatDPBounds> point({FloatDPBounds(u, dp), FloatDPBounds(t, dp)});
                    ARIADNE_TESTING_PROVE(refines(point[0u] * exp(-point[1u]), flow(point)[0u]));
                }
            }
            // Exercise the configured public continuation, not a separate
            // preconditioned solver or a direct call to the proposal helper.
            for (const auto geometry: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                owned->set_affine_preconditioning(geometry, ExactDouble(0.125));
                const IntegratorInterface& configured = *owned;
                const auto first = configured.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
                const auto second = configured.step(ValidatedIntegrationRequest(field, first, suggest(h)));
                ARIADNE_TESTING_PROVE(first.has_affine_continuation());
                ARIADNE_TESTING_PROVE(second.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), initial);
                const Vector<FloatDPBounds> point({FloatDPBounds(1.0625_x, dp)});
                const FloatDPBounds elapsed(second.final_time(), dp);
                ARIADNE_TESTING_PROVE(refines(point[0u] * exp(-elapsed), second.evolve_model()(point)[0u]));
            }
        }
        solver.set_correction(GradedTaylorSeriesCorrection::SERIES);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.flow_step(field, initial, h, bound));

        // The degree-one SERIES bound uses the supplied solution box;
        // the Gronwall defect uses the retained polynomial. Choose a
        // budget between their expected bounds to force a same-h fallback.
        GradedTaylorSeriesIntegrator hybrid(step_maximum_error = 0.0625);
        hybrid.set_sweeper(GradedSweeper<FloatDP>(dp, 6u));
        hybrid.set_minimum_spacial_order(1u);
        hybrid.set_maximum_spacial_order(1u);
        hybrid.set_minimum_temporal_order(1u);
        hybrid.set_maximum_temporal_order(1u);
        const auto series = hybrid.flow_step(field, initial, h, bound);
        ARIADNE_TESTING_PROVE(definitely(series.error() <= hybrid.step_maximum_error()));
        hybrid.set_candidate_construction(GradedTaylorSeriesCandidate::TAYLOR_PATCH);
        hybrid.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, hybrid.flow_step(field, initial, h, bound));
        hybrid.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        std::unique_ptr<GradedTaylorSeriesIntegrator> owned(hybrid.clone());
        ARIADNE_TESTING_PROVE(owned->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        IntegrationDetail::AffineStepProfile profile;
        const auto fallback = [&] {
            const IntegrationDetail::ScopedAffineStepProfile scope(&profile);
            return owned->flow_step(field, initial, h, bound);
        }();
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::AffineProfileStage;
        ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallLocalRejected)], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallUncertified)], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.measurements[static_cast<std::size_t>(AffineProfileStage::SeriesRecurrence)].calls, 1u);
        ARIADNE_TESTING_PROVE(definitely(fallback.error() <= hybrid.step_maximum_error()));
        for (const auto& t: {0.0_x, 0.125_x, 0.25_x}) {
            const Vector<FloatDPBounds> point({FloatDPBounds(1.0625_x, dp), FloatDPBounds(t, dp)});
            ARIADNE_TESTING_PROVE(refines(point[0u] * exp(-point[1u]), fallback(point)[0u]));
        }
    }

    Void test_bounded_adaptive_rejection_terminates() {
        class RejectingIntegrator final : public GradedTaylorSeriesIntegrator {
          public:
            using GradedTaylorSeriesIntegrator::flow_step;
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
            mutable SizeType attempts = 0u;
            FlowStepModelType flow_step(const ValidatedVectorMultivariateFunction&,
                                        const ExactBoxType&, const StepSizeType&, const UpperBoxType&) const override {
                ++attempts;
                throw FlowTimeStepException("Deliberately rejected certificate");
            }
        };
        RejectingIntegrator solver(step_maximum_error = 1e-6);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        const ExactBoxType domain{
            {-1, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.flow_step(field, domain, suggest(StepSizeType(0.03125_x))));
        ARIADNE_TESTING_EXPECT_EQUAL(solver.attempts, 64u);
    }

    //! \brief Retain geometry edge cases independently of the specialized solver.
    Void test_common_preconditioning_geometry_contracts() {
        const GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        const auto& factory = integrator.function_factory();
        const ExactBoxType domain(2u, ExactIntervalType(-1, 1));
        const auto id = factory.create_identity(domain);
        auto mapping = factory.create_zeros(2u, domain);
        mapping[0u] = FloatDPBounds(1, dp) + id[0u] + FloatDPBounds(3, dp) * id[1u];
        mapping[1u] = FloatDPBounds(2, dp) + FloatDPBounds(2, dp) * id[0u] + hlf(id[1u]);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            const auto state = precondition_state(mapping, factory, mode);
            check_factorisation(state, mapping, Vector<FloatDPBounds>({1, -1}, dp));
            check_factorisation(state, mapping, Vector<FloatDPBounds>({0, 0}, dp));
            for (SizeType i = 0u; i != 2u; ++i) {
                for (SizeType j = 0u; j != 2u; ++j) {
                    double dot = 0.0;
                    for (SizeType k = 0u; k != 2u; ++k) {
                        dot += state.linear_map()[k][i].get_d() * state.linear_map()[k][j].get_d();
                    }
                    ARIADNE_TESTING_EXPECT_WITHIN(dot, (i == j ? 1.0 : 0.0), 1e-12);
                }
            }
        }

        const ExactBoxType parameter_domain(3u, ExactIntervalType(-1, 1));
        const auto parameters = factory.create_identity(parameter_domain);
        auto rectangular = factory.create_zeros(2u, parameter_domain);
        rectangular[0u] = parameters[0u] + parameters[2u];
        rectangular[1u] = parameters[1u];
        const auto rectangular_state = precondition_state(rectangular, factory, AffinePreconditioningStrategy::QR);
        check_factorisation(rectangular_state, rectangular, Vector<FloatDPBounds>({1, -1, 1}, dp));
        for (SizeType i = 0u; i != 2u; ++i) {
            for (SizeType j = 0u; j != 2u; ++j) {
                ARIADNE_TESTING_EXPECT_EQUAL(rectangular_state.linear_map()[i][j],
                                             FloatDP(i == j ? 1u : 0u, dp));
            }
        }

        auto constant = factory.create_zeros(2u, domain);
        constant[0u] = factory.create_constant(domain, 1);
        constant[1u] = factory.create_constant(domain, 2);
        const auto rank_deficient = precondition_state(constant, factory, AffinePreconditioningStrategy::QR);
        check_factorisation(rank_deficient, constant, Vector<FloatDPBounds>({0, 0}, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(rank_deficient.linear_map()[0u][0u], FloatDP(1, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(rank_deficient.linear_map()[1u][1u], FloatDP(1, dp));

        const ExactBoxType large_domain{
            {-1, 1}
        };
        auto large = factory.create_identity(large_domain);
        large[0u] = large[0u] * FloatDPBounds(0x1p1020_x, dp);
        const auto large_state = precondition_state(large, factory, AffinePreconditioningStrategy::QR);
        ARIADNE_TESTING_EXPECT_EQUAL(large_state.linear_map()[0u][0u], FloatDP(1, dp));
        check_factorisation(large_state, large, Vector<FloatDPBounds>({FloatDPBounds(1, dp)}));
    }

    //! \brief Reject malformed supplied frames before calling the numerical backend.
    Void test_common_affine_dimension_contracts() {
        const GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        const ExactBoxType domain{
            {-1, 1}
        };
        const auto& factory = integrator.function_factory();
        const auto mapping = factory.create_identity(domain);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        const ValidatedVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({x, x});
        const ValidatedVectorMultivariateFunction wrong_arguments = EffectiveVectorMultivariateFunction({y});
        const auto mode = AffinePreconditioningStrategy::QR;
        const auto state = precondition_state(mapping, factory, mode);
        const auto h = suggest(StepSizeType(0.03125_x));
        const ExactDouble tolerance(1e-6);
        const auto advance = [&](const ValidatedVectorMultivariateFunction& f, const PreconditionedState& frame) {
            return preconditioned_flow_step(integrator, f, frame, h, mode, tolerance);
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(wrong_result, state));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(wrong_arguments, state));
        const Vector<FloatDP> centre({FloatDP(0, dp)});
        const PreconditionedState wrong_rows(centre, Matrix<FloatDP>(0u, 1u, dp), domain, mapping);
        const PreconditionedState wrong_columns(centre, Matrix<FloatDP>(1u, 0u, dp), domain, mapping);
        const PreconditionedState wrong_domain(centre, Matrix<FloatDP>::identity(1u, dp), ExactBoxType(), mapping);
        const PreconditionedState wrong_image(centre, Matrix<FloatDP>::identity(1u, dp), domain,
                                              factory.create_zeros(2u, domain));
        const PreconditionedState outside(centre, Matrix<FloatDP>::identity(1u, dp),
                                          ExactBoxType{
                                              {-0.5_x, 0.5_x}
        },
                                          mapping);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(field, wrong_rows));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(field, wrong_columns));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(field, wrong_domain));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(field, wrong_image));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, advance(field, outside));
    }

    //! \brief A zero-order stationary flow must still work with common continuation.
    Void test_common_affine_stationary_zero_order() {
        const auto zero = EffectiveScalarMultivariateFunction::constant(1u, 0);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({zero});
        const ExactBoxType domain{
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(0u);
            integrator.set_maximum_spacial_order(0u);
            integrator.set_minimum_temporal_order(0u);
            integrator.set_maximum_temporal_order(0u);
            integrator.set_affine_preconditioning(mode, ExactDouble(1e-6));
            const auto initial = integrator.function_factory().create_constants(domain,
                                                                                Vector<FloatDPBounds>({FloatDPBounds(1, dp)}));
            const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
            ARIADNE_TESTING_PROVE(step.has_affine_continuation());
            const auto value = step.evolve_model()(Vector<FloatDPBounds>({FloatDPBounds(0, dp)}));
            ARIADNE_TESTING_PROVE(refines(FloatDPBounds(1, dp), value[0u]));
            ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.evolve_model().error(), 1e-6_pr);
            check_stationary_component(step.evolve_model(), FloatDP(1, dp));
            for (const auto& reach: step.reach_models()) {
                check_stationary_component(reach, FloatDP(1, dp));
            }
        }
    }

    //! \brief Preserve the adaptive order ranges and rejection of an excessive step.
    Void test_common_affine_adaptive_orders_and_step_rejection() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        const ExactBoxType domain{
            {-1, 1}
        };
        const StepSizeType h(0.125_x);
        for (unsigned configuration: {0u, 1u, 2u}) {
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(1u);
            integrator.set_maximum_spacial_order(configuration == 1u ? 2u : 1u);
            integrator.set_minimum_temporal_order(1u);
            integrator.set_maximum_temporal_order(configuration == 2u ? 2u : 1u);
            integrator.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-6));
            const auto initial = integrator.function_factory().create_identity(domain);
            const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
            ARIADNE_TESTING_PROVE(step.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0));
            ARIADNE_TESTING_EXPECT_LESS(step.time_step(), h);
            ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.evolve_model().error(), 1e-6_pr);
            const auto value = step.evolve_model()(Vector<FloatDPBounds>({FloatDPBounds(0.5_x, dp)}));
            ARIADNE_TESTING_PROVE(refines(FloatDPBounds(0.5_x, dp) * exp(FloatDPBounds(step.time_step(), dp)), value[0u]));
        }
    }

    //! \brief Prescribed parameter-only and timed equations on the common chart.
    //! \details Retain the legacy field cases, singleton initial states and
    //! analytic reach/endpoint checks; do not identify chart time with a parameter.
    Void test_common_prescribed_time_and_parameter_fields() {
        using X = FloatDPBounds;
        const StepSizeType origin(2u), h(0.125_x);
        const UpperBoxType bound{
            {-4, 4}
        };
        // EulerBounder uses the full state/time/parameter Jacobian.
        // For f(x,t,p)=t*p, its norm reaches 5.25 over the two
        // prescribed steps, so 0.125 exceeds the default Lipschitz cap.
        // Keep the original duration and field; configure only the bounder.
        const EulerBounder bounder(LipschitzTolerance(1.0_x));
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
            integrator.set_minimum_spacial_order(5u);
            integrator.set_maximum_spacial_order(5u);
            integrator.set_minimum_temporal_order(5u);
            integrator.set_maximum_temporal_order(5u);
            integrator.set_affine_bounder(bounder);
            for (bool affine: {false, true}) {
                if (affine) {
                    integrator.set_affine_preconditioning(mode, ExactDouble(1e-7));
                } else {
                    integrator.clear_affine_preconditioning();
                }
                for (Nat kind: {0u, 1u, 2u}) {
                    const bool timed = kind != 0u, parameterised = kind != 1u;
                    const SizeType arity = 1u + (timed ? 1u : 0u) + (parameterised ? 1u : 0u);
                    const auto c = EffectiveScalarMultivariateFunction::coordinates(arity);
                    const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction(
                        {timed && parameterised ? c[1u] * c[2u] : c[1u]});
                    const ExactBoxType parameters = parameterised ? ExactBoxType{
                                                                        {-2, 3}
                    }
                                                                  : ExactBoxType(0u);
                    for (const auto& initial: {ExactBoxType{{-1, 1}}, ExactBoxType{{0, 0}}}) {
                        ARIADNE_TESTING_NOTE("Prescribed equation kind=" << kind
                                                                         << ", affine=" << affine
                                                                         << ", orientation=" << (mode == AffinePreconditioningStrategy::QR ? "QR" : "TRANSLATE")
                                                                         << ", initial=" << initial);
                        const auto original = product(initial, parameters);
                        const ValidatedIntegrationRequest request(field, initial, origin, h, parameters, bound);
                        ARIADNE_TESTING_PROVE(request.has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(request.constant_parameter_domain(), parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(request.field_as<ValidatedVectorMultivariateFunction>()->argument_size(),
                                                     2u + parameters.dimension());
                        const auto first = integrator.step(request);
                        const auto second = integrator.step(ValidatedIntegrationRequest(field, first, h, bound));
                        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), origin + h);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), origin + 2 * h);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.has_affine_continuation(), affine);
                        ARIADNE_TESTING_PROVE(second.has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), original);
                        const auto id = integrator.function_factory().create_identity(original);
                        const auto& factory = integrator.function_factory();
                        for (const auto& time: {origin, origin + hlf(h), origin + h, origin + h + hlf(h), origin + 2 * h}) {
                            const auto& step = time <= origin + h ? first : second;
                            const X integral = timed ? (sqr(X(time, dp)) - 4) / 2 : X(time - origin, dp);
                            const auto expected = id[0u] + integral * (parameterised ? id[1u] : factory.create_constant(original, 1));
                            const auto sections = step.reach_sections(time);
                            ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 1u);
                            for (const auto& map: sections) {
                                ARIADNE_TESTING_EXPECT_EQUAL(map.domain(), original);
                                const auto residual = map[0u] - expected;
                                ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                                             ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                                for (int sign: {-1, 1}) {
                                    const X x0(initial[0u].midpoint(), dp);
                                    Vector<X> point(original.dimension(), X(0, dp));
                                    point[0u] = x0;
                                    const X p0(sign < 0 ? -2 : 3, dp);
                                    if (parameterised) {
                                        point[1u] = p0;
                                    }
                                    ARIADNE_TESTING_PROVE(refines(x0 + integral * (parameterised ? p0 : X(1, dp)), map(point)[0u]));
                                }
                            }
                        }
                        const X integral = timed ? (sqr(X(second.final_time(), dp)) - 4) / 2 : X(2 * h, dp);
                        const auto expected = id[0u] + integral * (parameterised ? id[1u] : factory.create_constant(original, 1));
                        const auto residual = second.evolve_model()[0u] - expected;
                        ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                                     ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                    }
                }
            }
        }
    }

    //! \brief A prescribed step must reject a shorter certified bound.
    Void test_common_prescribed_bounder_cap() {
        const auto c = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[1u] * c[2u]});
        const ExactBoxType initial{
            {-1, 1}
        },
            parameters{{-2, 3}};
        const UpperBoxType bound{
            {-4, 4}
        };
        const StepSizeType origin(2u), h(0.125_x);
        const EulerBounder bounder;
        const auto bounded = bounder.compute(field, initial, origin, parameters, suggest(h));
        ARIADNE_TESTING_EXPECT_GREATER(bounded.first, StepSizeType(0u));
        ARIADNE_TESTING_EXPECT_LESS(bounded.first, h);

        GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
        integrator.set_minimum_spacial_order(5u);
        integrator.set_maximum_spacial_order(5u);
        integrator.set_minimum_temporal_order(5u);
        integrator.set_maximum_temporal_order(5u);
        integrator.set_affine_bounder(bounder);
        integrator.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-7));
        const ValidatedIntegrationRequest request(field, initial, origin, h, parameters, bound);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, integrator.step(request));

        // The wider Lipschitz budget certifies the original duration.
        // Cloning retains that override even if the source is reset.
        {
            const EulerBounder permissive(LipschitzTolerance(1.0_x));
            integrator.set_affine_bounder(permissive);
        }
        std::unique_ptr<GradedTaylorSeriesIntegrator> clone(integrator.clone());
        integrator.clear_affine_bounder();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, integrator.step(request));
        const auto step = clone->step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), origin + h);
        ARIADNE_TESTING_PROVE(step.has_affine_continuation());
        const auto id = clone->function_factory().create_identity(product(initial, parameters));
        const FloatDPBounds integral = (sqr(FloatDPBounds(origin + h, dp)) - sqr(FloatDPBounds(origin, dp))) / 2;
        const auto residual = step.evolve_model()[0u] - (id[0u] + integral * id[1u]);
        ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                     ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
    }

    //! \brief Preserve parameter-only and time-only correlated continuation.
    Void test_common_carried_time_only_and_parameter_only_fields() {
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            for (bool timed: {false, true}) {
                GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
                integrator.set_affine_preconditioning(mode, ExactDouble(1e-7));
                const ExactBoxType domain{
                    {-1, 1}
                };
                const auto& factory = integrator.function_factory();
                const auto coordinate = factory.create_coordinate(domain, 0u);
                auto parameters = factory.create_zeros(timed ? 0u : 1u, domain);
                if (!timed) {
                    parameters[0u] = 1 + coordinate / 4;
                }
                const auto origin = 2 + coordinate / 8;
                const auto argument = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
                const ValidatedVectorMultivariateFunction field =
                    EffectiveVectorMultivariateFunction({timed ? sin(argument) : argument});
                const auto initial = factory.create_zeros(1u, domain);
                std::optional<ValidatedIntegrationStep> previous;
                StepSizeType total(0u);
                const StepSizeType maximum(0.03125_x);
                for (Nat tick = 0u; tick != 2u; ++tick) {
                    const auto request = previous
                                           ? ValidatedIntegrationRequest::with_conditioning(field, *previous, origin + total, parameters, suggest(maximum))
                                           : ValidatedIntegrationRequest::with_conditioning(field, initial, origin + total, parameters, suggest(maximum));
                    const auto result = integrator.step(request);
                    ARIADNE_TESTING_PROVE(result.has_affine_continuation());
                    ARIADNE_TESTING_PROVE(!result.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain().dimension(), 0u);
                    ARIADNE_TESTING_EXPECT_GREATER(result.time_step(), StepSizeType(0u));
                    ARIADNE_TESTING_EXPECT_LESS_EQUAL(result.time_step(), maximum);
                    total += result.time_step();
                    const auto expected = timed ? cos(origin) - cos(origin + total)
                                                : parameters[0u] * FloatDPBounds(total, dp);
                    const auto residual = result.evolve_model()[0u] - expected;
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                                 ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), domain);
                    previous = result;
                }
            }
        }
    }

    //! \brief Common replacement of the legacy physical autonomous flow contract.
    Void test_common_prescribed_physical_autonomous_flow() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        const UpperBoxType bound{
            {0.5_x, 2.0_x}
        };
        const StepSizeType h(0.03125_x);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(5u);
            integrator.set_maximum_spacial_order(5u);
            integrator.set_minimum_temporal_order(5u);
            integrator.set_maximum_temporal_order(5u);
            integrator.set_affine_preconditioning(mode, ExactDouble(1e-6));
            const IntegratorInterface& solver = integrator;
            for (const auto& domain: {ExactBoxType{{0.875_x, 1.125_x}}, ExactBoxType{{1.0_x, 1.0_x}}}) {
                const auto step = solver.step(ValidatedIntegrationRequest(field, domain, h, bound));
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_PROVE(step.has_affine_continuation());
                ARIADNE_TESTING_REQUIRE(step.reach_models().size() == 1u);
                ARIADNE_TESTING_REQUIRE(step.reach_time_index() == std::optional<SizeType>(1u));
                const auto& flow = step.reach_models()[0u];
                ARIADNE_TESTING_EXPECT_EQUAL(flow.domain(), product(domain, ExactIntervalType(0, h)));
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), domain);
                for (auto time: {StepSizeType(0u), h}) {
                    const Vector<FloatDPBounds> point({FloatDPBounds(1, dp), FloatDPBounds(time, dp)});
                    ARIADNE_TESTING_PROVE(refines(exp(FloatDPBounds(time, dp)), flow(point)[0u]));
                }
                const Vector<FloatDPBounds> point({FloatDPBounds(1, dp)});
                ARIADNE_TESTING_PROVE(refines(exp(FloatDPBounds(h, dp)), step.evolve_model()(point)[0u]));
            }

            const ExactBoxType domain{
                {0.875_x, 1.125_x}
            };
            integrator.set_minimum_spacial_order(1u);
            integrator.set_maximum_spacial_order(1u);
            integrator.set_minimum_temporal_order(1u);
            integrator.set_maximum_temporal_order(1u);
            integrator.set_step_maximum_error(1e-16);
            integrator.set_affine_preconditioning(mode, ExactDouble(1e-16));
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                          solver.step(ValidatedIntegrationRequest(field, domain, h, bound)));
            const ValidatedVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({x, x});
            const auto extra = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
            const ValidatedVectorMultivariateFunction wrong_arguments = EffectiveVectorMultivariateFunction({extra});
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          solver.step(ValidatedIntegrationRequest(wrong_result, domain, h, bound)));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          solver.step(ValidatedIntegrationRequest(wrong_arguments, domain, h, bound)));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          solver.step(ValidatedIntegrationRequest(field, domain, h, UpperBoxType(0u))));
        }
    }

    //! \brief Whole physical tube, not only time sections, for prescribed equations.
    Void test_common_prescribed_physical_timed_tube() {
        using X = FloatDPBounds;
        const StepSizeType origin(2u), h(0.125_x);
        const UpperBoxType bound{
            {-4, 4}
        };
        const EulerBounder bounder(LipschitzTolerance(1.0_x));
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
            integrator.set_minimum_spacial_order(5u);
            integrator.set_maximum_spacial_order(5u);
            integrator.set_minimum_temporal_order(5u);
            integrator.set_maximum_temporal_order(5u);
            integrator.set_affine_bounder(bounder);
            integrator.set_affine_preconditioning(mode, ExactDouble(1e-7));
            const IntegratorInterface& solver = integrator;
            const auto& factory = integrator.function_factory();
            for (Nat kind: {0u, 1u, 2u}) {
                const bool timed = kind != 0u, parameterised = kind != 1u;
                const SizeType arity = 1u + (timed ? 1u : 0u) + (parameterised ? 1u : 0u);
                const auto c = EffectiveScalarMultivariateFunction::coordinates(arity);
                const ValidatedVectorMultivariateFunction field =
                    EffectiveVectorMultivariateFunction({timed && parameterised ? c[1u] * c[2u] : c[1u]});
                const ExactBoxType parameters = parameterised ? ExactBoxType{
                                                                    {-2, 3}
                }
                                                              : ExactBoxType(0u);
                for (const auto& initial: {ExactBoxType{{-1, 1}}, ExactBoxType{{0, 0}}}) {
                    ARIADNE_TESTING_NOTE("Whole prescribed tube kind=" << kind << ", initial=" << initial);
                    const auto step = solver.step(ValidatedIntegrationRequest(field, initial, origin, h, parameters, bound));
                    ARIADNE_TESTING_PROVE(step.has_affine_continuation());
                    ARIADNE_TESTING_PROVE(step.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain(), parameters);
                    const auto original = product(initial, parameters);
                    ARIADNE_TESTING_REQUIRE(step.reach_time_index() == std::optional<SizeType>(original.dimension()));
                    ARIADNE_TESTING_REQUIRE(step.reach_models().size() == 1u);
                    const auto& flow = step.reach_models()[0u];
                    const auto offset = step.reach_time_offset();
                    ARIADNE_TESTING_EXPECT_EQUAL(flow.domain(),
                                                 product(original, ExactIntervalType(origin - offset, origin + h - offset)));
                    ARIADNE_TESTING_EXPECT_EQUAL(flow.result_size(), 1u);
                    const auto id = factory.create_identity(flow.domain());
                    const auto time = id[original.dimension()] + offset;
                    const auto integral = timed ? (sqr(time) - 4) / 2 : time - 2;
                    const auto expected = id[0u] + integral * (parameterised ? id[1u] : factory.create_constant(flow.domain(), 1));
                    const auto residual = flow[0u] - expected;
                    // Retain the original whole-tube residual and error checks.
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                                 ExactIntervalType(-0x1p-24_x, 0x1p-24_x)));
                    ARIADNE_TESTING_PROVE(flow.error() <= integrator.step_maximum_error());
                    for (int sign: {-1, 1}) {
                        const X x0(initial[0u].midpoint(), dp);
                        const X p0(sign < 0 ? -2 : 3, dp);
                        for (const auto& absolute_time: {origin, origin + hlf(h), origin + h}) {
                            Vector<X> point(flow.argument_size(), X(0, dp));
                            point[0u] = x0;
                            if (parameterised) {
                                point[1u] = p0;
                            }
                            point[original.dimension()] = X(absolute_time - offset, dp);
                            const X exact_integral = timed ? (sqr(X(absolute_time, dp)) - 4) / 2 : X(absolute_time - origin, dp);
                            ARIADNE_TESTING_PROVE(refines(x0 + exact_integral * (parameterised ? p0 : X(1, dp)),
                                                          flow(point)[0u]));
                        }
                    }
                }
            }
        }
    }

    //! \brief Preserve the timed adapter's polymorphism and rejection contracts.
    Void test_common_timed_adapter_validation() {
        GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
        integrator.set_minimum_spacial_order(5u);
        integrator.set_maximum_spacial_order(5u);
        integrator.set_minimum_temporal_order(5u);
        integrator.set_maximum_temporal_order(5u);
        integrator.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-7));
        const auto c = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[1u] + c[2u]});
        const ExactBoxType initial{
            {0, 0.125_x}
        },
            parameters{{-1, 1}};
        const UpperBoxType bound{
            {-1, 2}
        };
        const StepSizeType h(0.0625_x), origin(2u);
        const auto request = ValidatedIntegrationRequest(field, initial, origin, h, parameters, bound);
        const auto first = integrator.step(request);
        const IntegratorInterface& solver = integrator;
        const auto adapted = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), adapted.time_step());
        ARIADNE_TESTING_PROVE(cast_exact_box(first.reach()) == cast_exact_box(adapted.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(first.evolve()) == cast_exact_box(adapted.evolve()));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        ARIADNE_TESTING_PROVE(second.has_affine_continuation());
        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), origin + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), origin + 2 * h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), product(initial, parameters));
        const auto& factory = integrator.function_factory();
        const auto id = factory.create_identity(second.evolve_model().domain());
        const auto expected = id[0u] + 2 * origin * h + 2 * h * h + 2 * h * id[1u];
        const auto residual = second.evolve_model()[0u] - expected;
        ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                     ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
        const auto mapping = factory.create_identity(initial);
        const auto clock = factory.create_constant(initial, 2);
        auto p = factory.create_zeros(1u, initial);
        p[0u] = factory.create_constant(initial, 1);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest::with_conditioning(field, mapping, clock, p, suggest(StepSizeType(0u)))));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest::with_conditioning(field, mapping,
                                                                                                 factory.create_constant(ExactBoxType(0u), 2), p, suggest(h))));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest::with_conditioning(field, mapping, clock,
                                                                                                 factory.create_zeros(3u, initial), suggest(h))));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(field, initial, origin, StepSizeType(0u), parameters, bound)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(field, initial, origin, h, parameters, UpperBoxType(0u))));
        integrator.set_minimum_spacial_order(1u);
        integrator.set_maximum_spacial_order(1u);
        integrator.set_minimum_temporal_order(1u);
        integrator.set_maximum_temporal_order(1u);
        integrator.set_step_maximum_error(1e-16);
        integrator.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-16));
        const ValidatedVectorMultivariateFunction nonlinear =
            EffectiveVectorMultivariateFunction({c[0u] * c[0u] + c[1u] * c[2u]});
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.step(ValidatedIntegrationRequest(nonlinear, initial, origin, h, parameters, bound)));
    }

    //! \brief Changing orientation must refactor the physical endpoint.
    Void test_affine_orientation_switch() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType origin(1u), h(0.03125_x);
        const ExactDouble tolerance(1e-6), minimum(0.0009765625);
        GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
        integrator.set_minimum_spacial_order(5u);
        integrator.set_maximum_spacial_order(5u);
        integrator.set_minimum_temporal_order(5u);
        integrator.set_maximum_temporal_order(5u);
        const auto& factory = integrator.function_factory();
        const auto id = factory.create_identity(domain);
        auto initial = factory.create_zeros(2u, domain);
        initial[0u] = X(1, dp) + X(0.125_x, dp) * id[0u] + X(0.25_x, dp) * id[1u];
        initial[1u] = X(1, dp) + X(0.25_x, dp) * id[0u] + X(0.125_x, dp) * id[1u];
        for (auto orientation: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            integrator.set_affine_preconditioning(orientation, tolerance, MinimumStepSize(minimum));
            const auto first = integrator.step(ValidatedIntegrationRequest(field, initial, suggest(h), origin));
            ARIADNE_TESTING_REQUIRE(first.has_affine_continuation());
            const auto other = orientation == AffinePreconditioningStrategy::QR
                                 ? AffinePreconditioningStrategy::TRANSLATE
                                 : AffinePreconditioningStrategy::QR;
            integrator.set_affine_preconditioning(other, tolerance, MinimumStepSize(minimum));
            std::unique_ptr<GradedTaylorSeriesIntegrator> clone(integrator.clone());
            ARIADNE_TESTING_EXPECT_EQUAL(clone->affine_minimum_step(), minimum);
            ARIADNE_TESTING_EXPECT_EQUAL(clone->affine_physical_maximum_error(), tolerance);
            integrator.clear_affine_preconditioning();
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, integrator.affine_minimum_step());
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, integrator.affine_physical_maximum_error());
            const IntegratorInterface& solver = *clone;
            const auto switched = solver.step(ValidatedIntegrationRequest(field, first, suggest(h)));
            const auto restarted = solver.step(ValidatedIntegrationRequest(field, first.evolve_model(),
                                                                           suggest(h), first.final_time()));
            ARIADNE_TESTING_REQUIRE(switched.has_affine_continuation());
            ARIADNE_TESTING_PROVE(switched.affine_continuation()->strategy == other);
            ARIADNE_TESTING_PROVE(first.affine_continuation()->strategy == orientation);
            ARIADNE_TESTING_EXPECT_EQUAL(switched.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(switched.time_step(), restarted.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(switched.evolve_model().domain(), domain);
            ARIADNE_TESTING_PROVE(cast_exact_box(switched.reach()) == cast_exact_box(restarted.reach()));
            ARIADNE_TESTING_PROVE(cast_exact_box(switched.evolve()) == cast_exact_box(restarted.evolve()));
            for (const Vector<X>& point: {Vector<X>({X(1, dp), X(-1, dp)}),
                                          Vector<X>({X(-1, dp), X(1, dp)})}) {
                const auto value = initial(point);
                for (const auto& time: {switched.initial_time(), switched.final_time()}) {
                    const X elapsed(time - origin, dp);
                    const auto sections = switched.reach_sections(time);
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const auto& section: sections) {
                        ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), domain);
                        const auto image = section(point);
                        ARIADNE_TESTING_PROVE(refines(value[0u] * cos(elapsed) - value[1u] * sin(elapsed), image[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u] * sin(elapsed) + value[1u] * cos(elapsed), image[1u]));
                    }
                }
                const X elapsed(switched.final_time() - origin, dp);
                const auto endpoint = switched.evolve_model()(point);
                ARIADNE_TESTING_PROVE(refines(value[0u] * cos(elapsed) - value[1u] * sin(elapsed), endpoint[0u]));
                ARIADNE_TESTING_PROVE(refines(value[0u] * sin(elapsed) + value[1u] * cos(elapsed), endpoint[1u]));
            }
        }
    }

    //! \brief A caller's physical bound remains a contract, not a hint.
    Void test_affine_prescribed_physical_bound() {
        const auto one = EffectiveScalarMultivariateFunction::constant(1u, 1);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({one});
        const ExactBoxType domain{
            {0, 0.125_x}
        };
        const UpperBoxType wide{
            {-1, 1}
        },
            too_narrow{{0, 0.125_x}}, excludes_initial{{0, 0.0625_x}};
        const StepSizeType h(0.03125_x);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-6);
        solver.set_minimum_spacial_order(5u);
        solver.set_maximum_spacial_order(5u);
        solver.set_minimum_temporal_order(5u);
        solver.set_maximum_temporal_order(5u);
        for (auto strategy: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            for (auto coordinates: {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                solver.set_affine_bounding_coordinates(coordinates);
                const auto step = solver.step(ValidatedIntegrationRequest(field, domain, h, wide));
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                const Vector<FloatDPBounds> point({FloatDPBounds(0.125_x, dp)});
                ARIADNE_TESTING_PROVE(refines(FloatDPBounds(0.15625_x, dp), step.evolve_model()(point)[0u]));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                              solver.step(ValidatedIntegrationRequest(field, domain, h, excludes_initial)));
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                              solver.step(ValidatedIntegrationRequest(field, domain, h, too_narrow)));
            }
        }
    }

    //! \brief The original-Procedure production kernel must fall back at the same duration.
    Void test_original_affine_series_fallback() {
        class ExplicitKernel final : public GradedTaylorSeriesIntegrator {
          public:
            using GradedTaylorSeriesIntegrator::_affine_bounded_local_step;
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
        };
        ExplicitKernel solver(step_maximum_error = 0.0625);
        solver.set_sweeper(GradedSweeper<FloatDP>(dp, 6u));
        solver.set_minimum_spacial_order(1u);
        solver.set_maximum_spacial_order(1u);
        solver.set_minimum_temporal_order(1u);
        solver.set_maximum_temporal_order(1u);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        solver.set_candidate_construction(GradedTaylorSeriesCandidate::TAYLOR_PATCH);
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-x});
        const ExactBoxType initial{
            {1.0_x, 1.125_x}
        };
        const UpperBoxType bound{
            {0.7734375_x, 1.125_x}
        };
        const StepSizeType h(0.25_x);
        const auto mapping = solver.function_factory().create_identity(initial);
        const Vector<FloatDP> centre({FloatDP(0u, dp)});
        const PreconditionedState state(centre, Matrix<FloatDP>::identity(1u, dp), initial, mapping);
        const auto advance = [&] {
            return solver._affine_bounded_local_step(field, field, state,
                                                     h, bound, bound, ExactDouble(1.0), StepSizeType(0u));
        };
        const auto quiet = advance();
        IntegrationDetail::AffineStepProfile profile;
        const auto result = [&] {
            const IntegrationDetail::ScopedAffineStepProfile scope(&profile);
            return advance();
        }();
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::AffineProfileStage;
        ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallLocalRejected)], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallUncertified)], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallLocalAccepted)], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.measurements[static_cast<std::size_t>(AffineProfileStage::GronwallCertificate)].calls, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(profile.measurements[static_cast<std::size_t>(AffineProfileStage::SeriesRecurrence)].calls, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(quiet.time_step(), h);
        ARIADNE_TESTING_PROVE(cast_exact_box(result.reach()) == cast_exact_box(quiet.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(result.evolve()) == cast_exact_box(quiet.evolve()));
        const Vector<FloatDPBounds> point({FloatDPBounds(1.0625_x, dp)});
        for (const auto& time: {StepSizeType(0u), hlf(h), h}) {
            const auto sections = result.reach_sections(time);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section: sections) {
                ARIADNE_TESTING_PROVE(refines(point[0u] * exp(-FloatDPBounds(time, dp)), section(point)[0u]));
            }
        }
        ARIADNE_TESTING_PROVE(refines(point[0u] * exp(-FloatDPBounds(h, dp)), result.evolve_model()(point)[0u]));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_preconditioned_integrator");
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_solver_independent_preconditioning);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_affine_frame);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_affine_field);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_stationary_restoration);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_affine_continuation_frame);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_affine_budget);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_affine_continuation_storage);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_reconditioned_affine_restart);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_reconditioning_policy);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_native_mp_reconditioning_preparation);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_affine_setter_contracts);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_original_affine_series_contracts);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_configured_affine_continuation);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_configured_carried_sweeper);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_nested_affine_profile);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_affine_profile_labels);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_configured_original_affine_procedure);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_preconditioned_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_preconditioned_timed_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_stationary_component);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_stationary_constant);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_rotating_flow_and_carried_state);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_stationary_constant_component_in_coupled_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_stationary_parameterised_component);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_gronwall_candidate_outside_solution_bound);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_bounded_adaptive_rejection_terminates);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_correlated_external_clock_and_constant_parameters);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_preconditioning_geometry_contracts);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_affine_dimension_contracts);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_affine_stationary_zero_order);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_affine_adaptive_orders_and_step_rejection);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_prescribed_time_and_parameter_fields);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_prescribed_bounder_cap);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_carried_time_only_and_parameter_only_fields);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_prescribed_physical_autonomous_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_prescribed_physical_timed_tube);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_common_timed_adapter_validation);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_affine_orientation_switch);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_affine_prescribed_physical_bound);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_original_affine_series_fallback);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
