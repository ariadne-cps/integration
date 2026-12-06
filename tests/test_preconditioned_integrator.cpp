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

#include <cmath>
#include <memory>
#include <sstream>

#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "integration/validated_step_integrator.hpp"
#include "../src/graded_flow_candidate.hpp"
#include "../src/affine_step_profile.hpp"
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

    Void test_preconditioning_geometry() {
        PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        ExactBoxType domain = {
            {-1.0_x, 1.0_x},
            {-1.0_x, 1.0_x}
        };
        const auto& factory = integrator.function_factory();
        auto id = factory.create_identity(domain);
        auto mapping = factory.create_zeros(2u, domain);
        mapping[0u] = FloatDPBounds(1, dp) + id[0u] + FloatDPBounds(3, dp) * id[1u];
        mapping[1u] = FloatDPBounds(2, dp) + FloatDPBounds(2, dp) * id[0u] + hlf(id[1u]);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
            integrator.set_preconditioning(mode);
            auto state = integrator.precondition(mapping);
            check_factorisation(state, mapping, Vector<FloatDPBounds>({1, -1}, dp));
            check_factorisation(state, mapping, Vector<FloatDPBounds>({0, 0}, dp));
            for (SizeType i = 0u; i < 2u; ++i) {
                for (SizeType j = 0u; j < 2u; ++j) {
                    double dot = 0.0;
                    for (SizeType k = 0u; k < 2u; ++k) {
                        dot += state.linear_map()[k][i].get_d() * state.linear_map()[k][j].get_d();
                    }
                    ARIADNE_TESTING_EXPECT_WITHIN(dot, (i == j ? 1.0 : 0.0), 1e-12);
                }
            }
            std::ostringstream text;
            text << static_cast<const IntegratorInterface&>(integrator);
            ARIADNE_TESTING_PROVE(text.str().find(mode == AffinePreconditioning::QR ? "QR" : "IDENTITY") != std::string::npos);
            std::unique_ptr<PreconditionedGradedTaylorSeriesIntegrator> copy(integrator.clone());
            ARIADNE_TESTING_PROVE(copy->preconditioning() == mode);
        }
        // Extra enclosure parameters intentionally retain identity orientation.
        ExactBoxType parameter_domain(3u, ExactIntervalType(-1.0_x, 1.0_x));
        auto parameters = factory.create_identity(parameter_domain);
        auto rectangular = factory.create_zeros(2u, parameter_domain);
        rectangular[0u] = parameters[0u] + parameters[2u];
        rectangular[1u] = parameters[1u];
        check_factorisation(integrator.precondition(rectangular), rectangular,
                            Vector<FloatDPBounds>({1, -1, 1}, dp));
    }

    //! \brief Common preconditioning without invoking a graded solver.
    Void test_solver_independent_preconditioning() {
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(TrivialSweeper<FloatDP>(dp)));
        const ExactBoxType domain{{-1, 1}, {-1, 1}};
        const auto id = factory.create_identity(domain);
        auto state = factory.create_zeros(2u, domain);
        state[0u] = id[0u] + FloatDPBounds(3, dp)*id[1u];
        state[1u] = FloatDPBounds(2, dp)*id[0u] + hlf(id[1u]);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
        const auto local = precondition_state_box(UpperBoxType{{0, 2}, {1, 3}}, centre, map);
        // Check containment in the actual outer enclosure, not a
        // validated comparison against unknown one-sided endpoints.
        ARIADNE_TESTING_PROVE(refines(X(-2, 2, dp), cast_singleton(local[0u])));
        ARIADNE_TESTING_PROVE(refines(X(-1, 1, dp), cast_singleton(local[1u])));

        const auto v = EffectiveScalarMultivariateFunction::coordinates(4u);
        const ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({v[0u]+v[2u]+v[3u], v[1u]-v[3u]});
        const auto transformed = precondition_vector_field(field, centre, map);
        ARIADNE_TESTING_EXPECT_EQUAL(transformed.argument_size(), 4u);
        const auto values = transformed(Vector<X>({X(1,dp), X(-1,dp), X(3,dp), X(2,dp)}));
        ARIADNE_TESTING_PROVE(refines(X(7,dp), values[0u]));
        ARIADNE_TESTING_PROVE(refines(X(-1,dp), values[1u]));

        // A parameter-only field may be lifted to a legacy timed signature,
        // with no change in its dependence on the parameter.
        const auto p = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction parameter_field =
            EffectiveVectorMultivariateFunction({p[0u]+p[2u], p[1u]-p[2u]});
        const auto lifted = precondition_vector_field(parameter_field, centre, map, true);
        ARIADNE_TESTING_EXPECT_EQUAL(lifted.argument_size(), 4u);
        for (const int time: {-3, 5}) {
            const auto result = lifted(Vector<X>({X(1,dp), X(-1,dp), X(time,dp), X(2,dp)}));
            ARIADNE_TESTING_PROVE(refines(X(4,dp), result[0u]));
            ARIADNE_TESTING_PROVE(refines(X(-1,dp), result[1u]));
        }
    }

    //! \brief The same carried QR pipeline uses two independent ODE solvers.
    //! \brief Public configuration preserves exactly the carried-frame path.
    Void test_configured_affine_continuation() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{{0.5_x, 1.0_x}, {-0.25_x, 0.25_x}};
        const StepSizeType origin(1u), h(0.03125_x);
        const UpperBoxType bound{{-2, 2}, {-2, 2}};
        const ExactDouble tolerance(1e-6);
        const GradedTaylorSeriesIntegrator plain(step_maximum_error = 1e-8);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
            const X elapsed(second.final_time()-origin, dp);
            const auto endpoint = second.evolve_model()(point);
            ARIADNE_TESTING_PROVE(refines(point[0u]*cos(elapsed), endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(point[0u]*sin(elapsed), endpoint[1u]));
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
            const X restarted_elapsed(restarted.final_time()-origin, dp);
            const auto restarted_endpoint = restarted.evolve_model()(point);
            ARIADNE_TESTING_PROVE(refines(point[0u]*cos(restarted_elapsed), restarted_endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(point[0u]*sin(restarted_elapsed), restarted_endpoint[1u]));
        }
    }

    //! \brief Check fixed-order original-field evaluation through common requests.
    Void test_configured_original_affine_procedure() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{{-1, 1}, {-1, 1}};
        const StepSizeType h(0.03125_x);
        GradedTaylorSeriesIntegrator configured(step_maximum_error = 1e-7);
        configured.set_minimum_spacial_order(5u);
        configured.set_maximum_spacial_order(5u);
        configured.set_minimum_temporal_order(5u);
        configured.set_maximum_temporal_order(5u);
        const auto& factory = configured.function_factory();
        const auto id = factory.create_identity(domain);
        auto initial = factory.create_zeros(2u, domain);
        initial[0u] = X(1, dp) + X(0.125_x, dp)*id[0u] + X(0.25_x, dp)*id[1u];
        initial[1u] = X(1, dp) + X(0.25_x, dp)*id[0u] + X(0.125_x, dp)*id[1u];
        const Vector<X> point({X(1, dp), X(-1, dp)});
        const auto value = initial(point);
        for (const auto orientation: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
                        ARIADNE_TESTING_PROVE(refines(value[0u]*cos(elapsed)-value[1u]*sin(elapsed), endpoint[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u]*sin(elapsed)+value[1u]*cos(elapsed), endpoint[1u]));
                        const auto reach = second.reach_models()[0u](Vector<X>({point[0u], point[1u], X(0, dp)}));
                        const X start(second.initial_time(), dp);
                        ARIADNE_TESTING_PROVE(refines(value[0u]*cos(start)-value[1u]*sin(start), reach[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u]*sin(start)+value[1u]*cos(start), reach[1u]));
                        const auto final_sections = second.reach_sections(second.final_time());
                        ARIADNE_TESTING_PROVE(final_sections.size() == 1u);
                        const auto final_section = final_sections[0u](point);
                        ARIADNE_TESTING_PROVE(refines(value[0u]*cos(elapsed)-value[1u]*sin(elapsed), final_section[0u]));
                        ARIADNE_TESTING_PROVE(refines(value[0u]*sin(elapsed)+value[1u]*cos(elapsed), final_section[1u]));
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
            ARIADNE_TESTING_PROVE(refines(value[0u]*cos(elapsed)-value[1u]*sin(elapsed), endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(value[0u]*sin(elapsed)+value[1u]*cos(elapsed), endpoint[1u]));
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
        ARIADNE_TESTING_PROVE(refines(value[0u]*cos(high_elapsed)-value[1u]*sin(high_elapsed), high_endpoint[0u]));
        ARIADNE_TESTING_PROVE(refines(value[0u]*sin(high_elapsed)+value[1u]*cos(high_elapsed), high_endpoint[1u]));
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
        const UpperBoxType bound{{-2, 2}, {-2, 2}};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            configured.step(ValidatedIntegrationRequest(timed, domain, StepSizeType(0u), h, ExactBoxType(0u), bound)));
    }

    Void test_generic_preconditioned_flow() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        const ExactBoxType domain{{-1, 1}, {-1, 1}};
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
            mapping[0u] = X(1, dp) + X(0.125_x, dp)*id[0u] + X(0.25_x, dp)*id[1u];
            mapping[1u] = X(1, dp) + X(0.25_x, dp)*id[0u] + X(0.125_x, dp)*id[1u];
            const auto initial = mapping(point);
            for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
                    ARIADNE_TESTING_PROVE(refines(initial[0u]*cos(before)-initial[1u]*sin(before), reach[0u]));
                    ARIADNE_TESTING_PROVE(refines(initial[0u]*sin(before)+initial[1u]*cos(before), reach[1u]));
                    elapsed += step.physical.time_step();
                    const X time(elapsed, dp);
                    const auto endpoint = step.physical.evolve_model()(point);
                    ARIADNE_TESTING_PROVE(refines(initial[0u]*cos(time)-initial[1u]*sin(time), endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(initial[0u]*sin(time)+initial[1u]*cos(time), endpoint[1u]));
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
            EffectiveVectorMultivariateFunction({coordinates[1u]+coordinates[2u]});
        const ExactBoxType domain{{0, 1}, {2, 3}};
        const ExactBoxType parameters{{2, 3}};
        integrator.set_affine_bounder(bounder);
        integrator.set_affine_preconditioning(AffinePreconditioning::QR, ExactDouble(1e-6));
        const StepSizeType start(1u), h(0.015625_x);
        const Vector<X> point({X(0.5_x, dp), X(2.5_x, dp)});
        const ExactBoxType initial{{0, 1}};
        const UpperBoxType bound{{-1, 2}};
        const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, start, h, parameters, bound));
        ARIADNE_TESTING_PROVE(step.has_affine_continuation());
        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(step.has_explicit_time());
        ARIADNE_TESTING_PROVE(step.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(step.affine_continuation()->state.parameter_domain() == domain);
        const X duration(h, dp);
        const X expected = point[0u] + (X(start, dp)+point[1u])*duration + hlf(sqr(duration));
        ARIADNE_TESTING_PROVE(refines(expected, step.evolve_model()(point)[0u]));
    }

    Void test_rank_deficient_geometry() {
        PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        ExactBoxType domain(2u, ExactIntervalType(-1.0_x, 1.0_x));
        const auto& factory = integrator.function_factory();
        auto constant = factory.create_zeros(2u, domain);
        constant[0u] = factory.create_constant(domain, 1);
        constant[1u] = factory.create_constant(domain, 2);
        auto state = integrator.precondition(constant);
        check_factorisation(state, constant, Vector<FloatDPBounds>({0, 0}, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(state.linear_map()[0u][0u], FloatDP(1, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(state.linear_map()[1u][1u], FloatDP(1, dp));
        // The coefficients are finite, but forming a squared norm can overflow.
        // The preconditioner must retain a usable identity orientation.
        ExactBoxType large_domain = {
            {-1.0_x, 1.0_x}
        };
        auto large = factory.create_identity(large_domain);
        large[0u] = large[0u] * FloatDPBounds(0x1p1020_x, dp);
        auto large_state = integrator.precondition(large);
        ARIADNE_TESTING_EXPECT_EQUAL(large_state.linear_map()[0u][0u], FloatDP(1, dp));
        check_factorisation(large_state, large, Vector<FloatDPBounds>({FloatDPBounds(1, dp)}));
    }

    Void check_rotation_endpoint(const PreconditionedTaylorSeriesStep& step, const StepSizeType& elapsed) {
        Vector<FloatDPBounds> point({1, 1}, dp);
        auto value = step.evolved_mapping()(point);
        FloatDPBounds t(elapsed, dp);
        Vector<FloatDPBounds> expected({cos(t) - sin(t), sin(t) + cos(t)});
        for (SizeType i = 0u; i < 2u; ++i) {
            ARIADNE_TESTING_PROVE(refines(expected[i], value[i]));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_state().centre().size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_state().parameter_domain().dimension(), 2u);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.flowpipe_mapping().range())));
    }

    Void test_rotating_flow_and_carried_state() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-y, x});
        ExactBoxType domain(2u, ExactIntervalType(0.875_x, 1.125_x));
        StepSizeType h(0.03125_x);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
            for (Bool diagnostics: {false, true}) {
                ARIADNE_TESTING_NOTE("Two rotation steps, mode " << (mode == AffinePreconditioning::QR ? "QR" : "IDENTITY") << ", diagnostics " << diagnostics);
                PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
                integrator.set_preconditioning(mode);
                integrator.set_diagnostics(diagnostics);
                integrator.set_carried_expansion_diagnostics(diagnostics);
                ARIADNE_TESTING_EXPECT_EQUAL(integrator.diagnostics(), diagnostics);
                ARIADNE_TESTING_EXPECT_EQUAL(integrator.carried_expansion_diagnostics(), diagnostics);
                auto initial = integrator.function_factory().create_identity(domain);
                auto first = integrator.preconditioned_step(field, integrator.precondition(initial), suggest(h));
                ARIADNE_TESTING_EXPECT_GREATER(first.time_step(), StepSizeType(0));
                ARIADNE_TESTING_EXPECT_LESS_EQUAL(first.time_step(), h);
                check_rotation_endpoint(first, first.time_step());
                auto second = integrator.preconditioned_step(field, first.final_state(), suggest(h));
                check_rotation_endpoint(second, first.time_step() + second.time_step());
            }
        }
    }

    Void test_physical_flow_step() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        UpperBoxType bound = {
            {0.5_x, 2.0_x}
        };
        StepSizeType h(0.03125_x);
        PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        // The point domain exercises the zero-radius fallback; the interval
        // exercises normalisation and conversion back to physical coordinates.
        for (auto domain: {ExactBoxType{{0.875_x, 1.125_x}}, ExactBoxType{{1.0_x, 1.0_x}}}) {
            auto flow = integrator.flow_step(field, domain, h, bound);
            ARIADNE_TESTING_EXPECT_EQUAL(flow.domain(), product(domain, ExactIntervalType(0, h)));
            for (auto time: {StepSizeType(0), h}) {
                Vector<FloatDPBounds> point({FloatDPBounds(1, dp), FloatDPBounds(time, dp)});
                ARIADNE_TESTING_PROVE(refines(exp(FloatDPBounds(time, dp)), flow(point)[0u]));
            }
        }
        ExactBoxType domain = {
            {0.875_x, 1.125_x}
        };
        integrator.set_minimum_spacial_order(1u);
        integrator.set_maximum_spacial_order(1u);
        integrator.set_minimum_temporal_order(1u);
        integrator.set_maximum_temporal_order(1u);
        integrator.set_step_maximum_error(1e-16);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, integrator.flow_step(field, domain, h, bound));
        ValidatedVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({x, x});
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.flow_step(wrong_result, domain, h, bound));
        auto extra = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction wrong_arguments = EffectiveVectorMultivariateFunction({extra});
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.flow_step(wrong_arguments, domain, h, bound));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.flow_step(field, domain, h, UpperBoxType(0u)));
    }

    Void test_physical_time_and_parameter_fields() {
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
            PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
            integrator.set_preconditioning(mode);
            const SingleFlowIntegratorBase& erased = integrator;
            for (Nat kind: {0u, 1u, 2u}) {
                const bool timed = kind != 0u, parameterised = kind != 1u;
                const SizeType arguments = 1u + (timed ? 1u : 0u) + (parameterised ? 1u : 0u);
                const auto coordinate = EffectiveScalarMultivariateFunction::coordinates(arguments);
                const auto value = timed && parameterised ? coordinate[1u] * coordinate[2u] : coordinate[1u];
                const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({value});
                const ExactBoxType parameters = parameterised ? ExactBoxType({
                                                                    {-2, 3}
                })
                                                              : ExactBoxType(0u);
                const Interval<StepSizeType> time(StepSizeType(2u), StepSizeType(2.125_x));
                for (const auto& initial: {
                         ExactBoxType({{-1, 1}}
                         ), ExactBoxType({ {0, 0}}
                         )
                }) {
                    const auto flow = erased.flow_step(field, initial, time, parameters, UpperBoxType({
                                                                                             {-4, 4}
                    }));
                    ARIADNE_TESTING_EXPECT_EQUAL(flow.domain(), product(product(initial, ExactIntervalType(time)), parameters));
                    ARIADNE_TESTING_EXPECT_EQUAL(flow.result_size(), 1u);
                    const auto id = integrator.function_factory().create_identity(flow.domain());
                    const auto elapsed = id[1u] - 2;
                    const auto integral_time = (id[1u] * id[1u] - 4) / 2;
                    const auto expected = id[0u] + (timed ? integral_time : elapsed) *
                                                       (parameterised ? id[2u] : integrator.function_factory().create_constant(flow.domain(), 1));
                    const auto residual = flow[0u] - expected;
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()), ExactIntervalType(-0x1p-24_x, 0x1p-24_x)));
                    ARIADNE_TESTING_PROVE(flow.error() <= integrator.step_maximum_error());
                    for (int sign: {-1, 1}) {
                        const FloatDPBounds x0(initial[0u].midpoint(), dp);
                        for (const auto& t: {StepSizeType(2u), StepSizeType(2.0625_x), StepSizeType(2.125_x)}) {
                            Vector<FloatDPBounds> point(2u + (parameterised ? 1u : 0u), FloatDPBounds(0, dp));
                            point[0u] = x0;
                            point[1u] = FloatDPBounds(t, dp);
                            const FloatDPBounds p(sign < 0 ? -2 : 3, dp);
                            if (parameterised)
                                point[2u] = p;
                            const auto integral = timed ? (sqr(FloatDPBounds(t, dp)) - 4) / 2 : FloatDPBounds(t - StepSizeType(2u), dp);
                            ARIADNE_TESTING_PROVE(refines(x0 + integral * (parameterised ? p : FloatDPBounds(1, dp)), flow(point)[0u]));
                        }
                    }
                }
            }
        }
    }

    Void test_correlated_external_clock_and_constant_parameters() {
        const auto c = EffectiveScalarMultivariateFunction::coordinates(5u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[3u] * c[2u] + c[4u], 0 * c[0u]});
        const ExactBoxType domain(2u, ExactIntervalType(-1, 1));
        const StepSizeType maximum(0.03125_x);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
            PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
            integrator.set_preconditioning(mode);
            const auto& factory = integrator.function_factory();
            const auto id = factory.create_identity(domain);
            auto initial = factory.create_zeros(2u, domain);
            initial[0u] = 1 + id[0u] + 2 * id[1u];
            initial[1u] = 3 - id[0u] + id[1u];
            const auto origin = 2 + id[0u] / 8;
            auto parameters = factory.create_zeros(2u, domain);
            parameters[0u] = 1 + id[1u] / 4;
            parameters[1u] = -1 + id[0u] / 8;
            auto state = integrator.precondition(initial);
            StepSizeType total(0u);
            for (Nat tick = 0u; tick != 3u; ++tick) {
                const auto result = integrator.preconditioned_step(field, state, origin + total, parameters, suggest(maximum));
                ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(result.time_step() <= maximum);
                const auto next_time = total + result.time_step();
                const auto expected = initial[0u] + parameters[0u] * (origin * FloatDPBounds(next_time, dp) + FloatDPBounds(next_time * next_time / 2, dp)) + parameters[1u] * FloatDPBounds(next_time, dp);
                const auto residual = result.evolved_mapping()[0u] - expected;
                ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()), ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolved_mapping().domain(), domain);
                for (int first: {-1, 1})
                    for (int second: {-1, 1}) {
                        const Vector<FloatDPBounds> point({first, second}, dp);
                        const FloatDPBounds duration(next_time, dp);
                        const FloatDPBounds clock = FloatDPBounds(2, dp) + FloatDPBounds(first, dp) / 8;
                        const FloatDPBounds p0 = FloatDPBounds(1, dp) + FloatDPBounds(second, dp) / 4;
                        const FloatDPBounds p1 = FloatDPBounds(-1, dp) + FloatDPBounds(first, dp) / 8;
                        const auto exact = FloatDPBounds(1 + first + 2 * second, dp) + p0 * (clock * duration + duration * duration / 2) + p1 * duration;
                        ARIADNE_TESTING_PROVE(refines(exact, result.evolved_mapping()(point)[0u]));
                    }
                ARIADNE_TESTING_EXPECT_EQUAL(result.final_state().centre().size(), 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.final_state().parameter_domain(), domain);
                check_stationary_parameterised_component(result.evolved_mapping(), initial);
                const auto& tube = result.flowpipe_mapping();
                ARIADNE_TESTING_EXPECT_EQUAL(tube.domain(), product(domain, ExactIntervalType(0, result.time_step())));
                const auto elapsed = factory.create_coordinate(tube.domain(), domain.dimension()) + total;
                const ExactIntervalType step_time(0, result.time_step());
                const auto expected_tube = embed(initial.get(0u), step_time) + embed(parameters.get(0u), step_time) * (embed(origin, step_time) * elapsed + elapsed * elapsed / 2) + embed(parameters.get(1u), step_time) * elapsed;
                const auto tube_residual = tube[0u] - expected_tube;
                ARIADNE_TESTING_PROVE(subset(cast_exact_interval(tube_residual.range()), ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                state = result.final_state();
                total = next_time;
            }
            ARIADNE_TESTING_EXPECT_EQUAL(parameters.domain(), domain);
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
          for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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

    Void test_carried_time_only_and_parameter_only_fields() {
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR})
            for (bool timed: {false, true}) {
                PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
                integrator.set_preconditioning(mode);
                const ExactBoxType domain({
                    {-1, 1}
                });
                const auto& factory = integrator.function_factory();
                const auto coordinate = factory.create_coordinate(domain, 0u);
                auto parameters = factory.create_zeros(timed ? 0u : 1u, domain);
                if (!timed)
                    parameters[0u] = 1 + coordinate / 4;
                const auto origin = 2 + coordinate / 8;
                const auto argument = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
                const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({timed ? sin(argument) : argument});
                auto state = integrator.precondition(factory.create_zeros(1u, domain));
                StepSizeType total(0u);
                for (Nat tick = 0u; tick != 2u; ++tick) {
                    const auto result = integrator.preconditioned_step(field, state, origin + total, parameters, suggest(StepSizeType(0.03125_x)));
                    total += result.time_step();
                    const auto expected = timed ? cos(origin) - cos(origin + total) : parameters[0u] * FloatDPBounds(total, dp);
                    const auto residual = result.evolved_mapping()[0u] - expected;
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()), ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolved_mapping().domain(), domain);
                    state = result.final_state();
                }
            }
    }

    Void test_timed_common_adapter_continuation_and_validation() {
        PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
        const auto c = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[1u] + c[2u]});
        const ExactBoxType initial({
            {0, 0.125_x}
        }),
            parameters({{-1, 1}});
        const UpperBoxType bound({
            {-1, 2}
        });
        const StepSizeType h(0.0625_x), origin(2u);
        const auto request = ValidatedIntegrationRequest(field, initial, origin, h, parameters, bound);
        const auto first = integrator.step(request);
        const auto adapted = static_cast<const IntegratorInterface&>(integrator).step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), adapted.time_step());
        // Compare the exact dyadic bounds, not the uncertain interval values.
        ARIADNE_TESTING_PROVE(cast_exact_box(first.reach()) == cast_exact_box(adapted.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(first.evolve()) == cast_exact_box(adapted.evolve()));
        const auto second = integrator.step(ValidatedIntegrationRequest(field, first, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), origin + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), origin + 2 * h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), product(initial, parameters));
        const auto& factory = integrator.function_factory();
        const auto id = factory.create_identity(second.evolve_model().domain());
        const auto expected = id[0u] + 2 * origin * h + 2 * h * h + 2 * h * id[1u];
        const auto residual = second.evolve_model()[0u] - expected;
        ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()), ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
        const auto state = integrator.precondition(factory.create_identity(initial));
        const auto clock = factory.create_constant(initial, 2);
        auto p = factory.create_zeros(1u, initial);
        p[0u] = factory.create_constant(initial, 1);
        ARIADNE_TESTING_EXPECT_EXCEPTION(integrator.preconditioned_step(field, state, clock, p, suggest(StepSizeType(0u))));
        ARIADNE_TESTING_EXPECT_EXCEPTION(integrator.preconditioned_step(field, state,
                                                         factory.create_constant(ExactBoxType(0u), 2), p, suggest(h)));
        ARIADNE_TESTING_EXPECT_EXCEPTION(integrator.preconditioned_step(field, state, clock,
                                                         factory.create_zeros(3u, initial), suggest(h)));
        ARIADNE_TESTING_EXPECT_EXCEPTION(integrator.flow_step(field, initial,
                                                              Interval<StepSizeType>(origin, origin), parameters, bound));
        ARIADNE_TESTING_EXPECT_EXCEPTION(integrator.flow_step(field, initial,
                                                              Interval<StepSizeType>(origin, origin + h), parameters, UpperBoxType(0u)));
        integrator.set_minimum_spacial_order(1u);
        integrator.set_maximum_spacial_order(1u);
        integrator.set_minimum_temporal_order(1u);
        integrator.set_maximum_temporal_order(1u);
        integrator.set_step_maximum_error(1e-16);
        const ValidatedVectorMultivariateFunction nonlinear = EffectiveVectorMultivariateFunction({c[0u] * c[0u] + c[1u] * c[2u]});
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, integrator.flow_step(nonlinear, initial,
                                                                                  Interval<StepSizeType>(origin, origin + h), parameters, bound));
    }

    Void test_step_dimension_contracts() {
        PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        ExactBoxType domain = {
            {-1.0_x, 1.0_x}
        };
        auto mapping = integrator.function_factory().create_identity(domain);
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        ValidatedVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({x, x});
        auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction wrong_arguments = EffectiveVectorMultivariateFunction({y});
        auto state = integrator.precondition(mapping);
        auto h = suggest(StepSizeType(0.03125_x));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.preconditioned_step(wrong_result, state, h));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.preconditioned_step(wrong_arguments, state, h));
        Vector<FloatDP> centre({FloatDP(0, dp)});
        PreconditionedState wrong_rows(centre, Matrix<FloatDP>(0u, 1u, dp), domain, mapping);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.preconditioned_step(field, wrong_rows, h));
        PreconditionedState wrong_columns(centre, Matrix<FloatDP>(1u, 0u, dp), domain, mapping);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.preconditioned_step(field, wrong_columns, h));
        PreconditionedState wrong_domain(centre, Matrix<FloatDP>::identity(1u, dp), ExactBoxType(), mapping);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.preconditioned_step(field, wrong_domain, h));
        auto wrong_mapping = integrator.function_factory().create_zeros(2u, domain);
        PreconditionedState wrong_image(centre, Matrix<FloatDP>::identity(1u, dp), domain, wrong_mapping);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.preconditioned_step(field, wrong_image, h));
    }

    Void test_stationary_zero_order_step() {
        auto zero = EffectiveScalarMultivariateFunction::constant(1u, 0);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({zero});
        for (Bool diagnostics: {false, true}) {
            PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(0u);
            integrator.set_maximum_spacial_order(0u);
            integrator.set_minimum_temporal_order(0u);
            integrator.set_maximum_temporal_order(0u);
            integrator.set_diagnostics(diagnostics);
            ExactBoxType domain = {
                {-1.0_x, 1.0_x}
            };
            auto initial = integrator.function_factory().create_constants(domain, Vector<FloatDPBounds>({FloatDPBounds(1, dp)}));
            auto h = StepSizeType(0.03125_x);
            auto step = integrator.preconditioned_step(field, integrator.precondition(initial), suggest(h));
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
            auto value = step.evolved_mapping()(Vector<FloatDPBounds>({FloatDPBounds(0, dp)}));
            ARIADNE_TESTING_PROVE(refines(FloatDPBounds(1, dp), value[0u]));
            ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.evolved_mapping().error(), 1e-6_pr);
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

        for (auto mode: {AffinePreconditioning::IDENTITY,
                         AffinePreconditioning::QR}) {
            ARIADNE_TESTING_NOTE(
                "Constant component with preconditioning="
                << (mode == AffinePreconditioning::QR ? "QR" : "IDENTITY"));
            PreconditionedGradedTaylorSeriesIntegrator integrator(
                step_maximum_error = 1e-6);
            integrator.set_preconditioning(mode);

            const auto& factory = integrator.function_factory();
            auto initial = factory.create_zeros(2u, parameter_domain);
            initial[0u] = factory.create_constant(
                parameter_domain, FloatDPBounds(constant_value));
            initial[1u] = factory.create_coordinate(parameter_domain, 1u);
            check_stationary_component(initial, constant_value);

            auto state = integrator.precondition(initial);
            ARIADNE_TESTING_EXPECT_EQUAL(state.centre()[0u], constant_value);

            auto first = integrator.preconditioned_step(field, state, suggest(h));
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            check_stationary_component(first.flowpipe_mapping(), constant_value);
            check_stationary_component(first.evolved_mapping(), constant_value);
            ARIADNE_TESTING_EXPECT_EQUAL(
                first.final_state().centre()[0u], constant_value);

            auto second = integrator.preconditioned_step(field, first.final_state(), suggest(h));
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            check_stationary_component(second.flowpipe_mapping(), constant_value);
            check_stationary_component(second.evolved_mapping(), constant_value);
            ARIADNE_TESTING_EXPECT_EQUAL(
                second.final_state().centre()[0u], constant_value);

            auto third = integrator.preconditioned_step(field, second.final_state(), suggest(h));
            ARIADNE_TESTING_EXPECT_EQUAL(third.time_step(), h);
            check_stationary_component(third.flowpipe_mapping(), constant_value);
            check_stationary_component(third.evolved_mapping(), constant_value);
            ARIADNE_TESTING_EXPECT_EQUAL(
                third.final_state().centre()[0u], constant_value);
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

        for (auto mode: {AffinePreconditioning::IDENTITY,
                         AffinePreconditioning::QR}) {
            ARIADNE_TESTING_NOTE(
                "Stationary parameterised component, mode="
                << (mode == AffinePreconditioning::QR ? "QR" : "IDENTITY"));
            PreconditionedGradedTaylorSeriesIntegrator integrator(
                step_maximum_error = 1e-6);
            integrator.set_preconditioning(mode);
            const auto initial =
                integrator.function_factory().create_identity(parameter_domain);
            auto state = integrator.precondition(initial);
            for (SizeType k = 0u; k != 3u; ++k) {
                ARIADNE_TESTING_NOTE("Step " << k);
                auto step = integrator.preconditioned_step(field, state, suggest(h));
                ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0));
                check_stationary_parameterised_component(
                    step.evolved_mapping(), initial);
                check_stationary_parameterised_component(
                    step.flowpipe_mapping(),
                    embed(initial, ExactIntervalType(0, step.time_step())));
                state = step.final_state();
            }
        }
    }

    //! \brief Retain stationary correlated physical maps with independent solvers.
    Void test_generic_stationary_component() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto b = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, 0);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x+b, zero});
        const ExactBoxType domain{{-1, 1}, {-1, 1}};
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
            initial[0u] = X(1, dp) + X(0.125_x, dp)*id[0u] + X(0.25_x, dp)*id[1u];
            initial[1u] = X(2, dp) + X(0.25_x, dp)*id[0u] + X(0.125_x, dp)*id[1u];
            const auto values = initial(point);
            for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
                        (values[0u]+values[1u])*exp(X(elapsed, dp))-values[1u], endpoint[0u]));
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
            for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
                    ARIADNE_TESTING_PROVE(refines(point[1u]*exp(X(elapsed, dp)), endpoint[1u]));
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
        const ExactBoxType initial{{1.0_x, 1.125_x}};
        const UpperBoxType bound{{0.7734375_x, 1.125_x}};
        const StepSizeType h(0.25_x);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 0.125);
        solver.set_sweeper(GradedSweeper<FloatDP>(dp, 6u));
        solver.set_minimum_spacial_order(1u);
        solver.set_maximum_spacial_order(1u);
        solver.set_minimum_temporal_order(1u);
        solver.set_maximum_temporal_order(1u);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        ARIADNE_TESTING_PROVE(refines(exp(FloatDPBounds(-0.25_x, dp)), FloatDPBounds(0.7734375_x, 1.125_x, dp)));
        const auto strict = IntegrationDetail::probe_graded_gronwall(solver, field, initial, h, bound);
        ARIADNE_TESTING_PROVE(!strict.candidate.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(std::string(strict.status), std::string("polynomial-outside-bound"));
        const auto extended = IntegrationDetail::probe_graded_gronwall(solver, field, initial, h, bound, true);
        ARIADNE_TESTING_PROVE(extended.candidate.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(std::string(extended.status), std::string("certified-expanded-jacobian"));
        const auto identity = solver.function_factory().create_identity(initial);
        const Vector<FloatDP> centre({FloatDP(0u, dp)});
        const PreconditionedState frame(centre, Matrix<FloatDP>::identity(1u, dp), initial, identity);
        const auto pair = IntegrationDetail::probe_graded_gronwall_certificate_pair(solver, field, field, frame, h, bound);
        ARIADNE_TESTING_PROVE(pair.rigorous.candidate.has_value());
        ARIADNE_TESTING_PROVE(!pair.historical.candidate.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(std::string(pair.historical.status), std::string("polynomial-outside-bound"));
        ARIADNE_TESTING_PROVE(pair.componentwise_candidate.has_value());
        ARIADNE_TESTING_PROVE(pair.componentwise_candidate->error().raw() <= pair.rigorous.candidate->error().raw());
        const Vector<FloatDPBounds> check_point({FloatDPBounds(1.0625_x, dp), FloatDPBounds(0.25_x, dp)});
        ARIADNE_TESTING_PROVE(refines(check_point[0u]*exp(-check_point[1u]), (*pair.componentwise_candidate)(check_point)[0u]));
        ARIADNE_TESTING_PROVE(solver.candidate_construction() == GradedTaylorSeriesCandidate::DIRECT);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.gronwall_residual_evaluation_degree(), 0u);
        solver.set_gronwall_residual_evaluation_degree(15u);
        std::unique_ptr<GradedTaylorSeriesIntegrator> high_degree(solver.clone());
        ARIADNE_TESTING_EXPECT_EQUAL(high_degree->gronwall_residual_evaluation_degree(), 15u);
        const auto higher_flow = high_degree->flow_step(field, initial, h, bound);
        ARIADNE_TESTING_PROVE(definitely(higher_flow.error() <= solver.step_maximum_error()));
        ARIADNE_TESTING_PROVE(refines(check_point[0u]*exp(-check_point[1u]), higher_flow(check_point)[0u]));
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
                    ARIADNE_TESTING_PROVE(refines(point[0u]*exp(-point[1u]), flow(point)[0u]));
                }
            }
            // Exercise the configured public continuation, not a separate
            // preconditioned solver or a direct call to the proposal helper.
            for (const auto geometry: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
                owned->set_affine_preconditioning(geometry, ExactDouble(0.125));
                const IntegratorInterface& configured = *owned;
                const auto first = configured.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
                const auto second = configured.step(ValidatedIntegrationRequest(field, first, suggest(h)));
                ARIADNE_TESTING_PROVE(first.has_affine_continuation());
                ARIADNE_TESTING_PROVE(second.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), initial);
                const Vector<FloatDPBounds> point({FloatDPBounds(1.0625_x, dp)});
                const FloatDPBounds elapsed(second.final_time(), dp);
                ARIADNE_TESTING_PROVE(refines(point[0u]*exp(-elapsed), second.evolve_model()(point)[0u]));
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
            ARIADNE_TESTING_PROVE(refines(point[0u]*exp(-point[1u]), fallback(point)[0u]));
        }
    }

    Void test_affine_rejected_candidate_profile_budget() {
        // Exercise the protected explicit-bound kernel on the same analytic
        // scalar decay as the strict/fallback test, with a known identity
        // affine frame. The actual dispatcher disables affine configuration
        // on its local clone; the diagnostic must use the passed budget.
        class ExplicitKernel final : public GradedTaylorSeriesIntegrator {
          public:
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
            using GradedTaylorSeriesIntegrator::_affine_bounded_local_step;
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
        solver.clear_affine_preconditioning();
        ARIADNE_TESTING_PROVE(!solver.affine_preconditioning().has_value());
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({-x});
        const ExactBoxType initial{{1.0_x, 1.125_x}};
        const UpperBoxType bound{{0.7734375_x, 1.125_x}};
        const StepSizeType h(0.25_x);
        const auto mapping = solver.function_factory().create_identity(initial);
        const Vector<FloatDP> centre({FloatDP(0u, dp)});
        const PreconditionedState state(centre, Matrix<FloatDP>::identity(1u, dp), initial, mapping);
        using IntegrationDetail::AffineProfileEvent;
        for (const auto& budget: {ExactDouble(1.0), ExactDouble(1e-12)}) {
            IntegrationDetail::AffineStepProfile profile;
            profile.compare_rejected_residuals = true;
            const auto result = [&] {
                const IntegrationDetail::ScopedAffineStepProfile scope(&profile);
                return solver._affine_bounded_local_step(field, field, state,
                    h, bound, bound, budget, StepSizeType(0u));
            }();
            ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallLocalRejected)], 1u);
            const auto expected = budget == ExactDouble(1.0)
                ? AffineProfileEvent::RejectedCandidateRawPhysicalReachPass
                : AffineProfileEvent::RejectedCandidateRawPhysicalReachFail;
            ARIADNE_TESTING_EXPECT_EQUAL(profile.events[static_cast<std::size_t>(expected)], 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(profile.residual_samples.size(), 1u);
            for (const auto& observation: profile.residual_samples.front().observations) {
                ARIADNE_TESTING_PROVE(std::string(observation.status) == "certified-expanded-jacobian" ||
                                      std::string(observation.status) == "certified");
                ARIADNE_TESTING_PROVE(observation.local_error > 0.0);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(profile.measurements[static_cast<std::size_t>(
                IntegrationDetail::AffineProfileStage::GronwallCertificate)].calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
            const Vector<FloatDPBounds> point({FloatDPBounds(1.0625_x, dp)});
            ARIADNE_TESTING_PROVE(refines(point[0u]*exp(FloatDPBounds(-0.25_x, dp)),
                result.evolve_model()(point)[0u]));
        }
    }

    Void test_bounded_adaptive_rejection_terminates() {
        class RejectingIntegrator final : public GradedTaylorSeriesIntegrator {
          public:
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
            using GradedTaylorSeriesIntegrator::flow_step;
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
        const ExactBoxType domain{{-1, 1}};
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            solver.flow_step(field, domain, suggest(StepSizeType(0.03125_x))));
        ARIADNE_TESTING_EXPECT_EQUAL(solver.attempts, 64u);
    }

    Void test_adaptive_orders_and_step_rejection() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        ExactBoxType domain = {
            {-1.0_x, 1.0_x}
        };
        StepSizeType h(0.125_x);
        for (unsigned verbosity: {0u, 12u}) {
            Logger::instance().configuration().set_verbosity(verbosity);
            for (unsigned configuration: {0u, 1u, 2u}) {
                for (Bool diagnostics: {false, true}) {
                    PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
                    integrator.set_diagnostics(diagnostics);
                    integrator.set_minimum_spacial_order(1u);
                    integrator.set_maximum_spacial_order(configuration == 1u ? 2u : 1u);
                    integrator.set_minimum_temporal_order(1u);
                    integrator.set_maximum_temporal_order(configuration == 2u ? 2u : 1u);
                    auto initial = integrator.function_factory().create_identity(domain);
                    auto step = integrator.preconditioned_step(field, integrator.precondition(initial), suggest(h));
                    ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0));
                    ARIADNE_TESTING_EXPECT_LESS(step.time_step(), h);
                    ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.evolved_mapping().error(), 1e-6_pr);
                    auto value = step.evolved_mapping()(Vector<FloatDPBounds>({FloatDPBounds(0.5_x, dp)}));
                    ARIADNE_TESTING_PROVE(refines(FloatDPBounds(0.5_x, dp) * exp(FloatDPBounds(step.time_step(), dp)), value[0u]));
                }
            }
        }
    }

    //! \brief Retain geometry edge cases independently of the specialized solver.
    Void test_common_preconditioning_geometry_contracts() {
        const GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        const auto& factory = integrator.function_factory();
        const ExactBoxType domain(2u, ExactIntervalType(-1, 1));
        const auto id = factory.create_identity(domain);
        auto mapping = factory.create_zeros(2u, domain);
        mapping[0u] = FloatDPBounds(1, dp) + id[0u] + FloatDPBounds(3, dp)*id[1u];
        mapping[1u] = FloatDPBounds(2, dp) + FloatDPBounds(2, dp)*id[0u] + hlf(id[1u]);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
            const auto state = precondition_state(mapping, factory, mode);
            check_factorisation(state, mapping, Vector<FloatDPBounds>({1, -1}, dp));
            check_factorisation(state, mapping, Vector<FloatDPBounds>({0, 0}, dp));
            for (SizeType i = 0u; i != 2u; ++i) {
                for (SizeType j = 0u; j != 2u; ++j) {
                    double dot = 0.0;
                    for (SizeType k = 0u; k != 2u; ++k) {
                        dot += state.linear_map()[k][i].get_d()*state.linear_map()[k][j].get_d();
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
        const auto rectangular_state = precondition_state(rectangular, factory, AffinePreconditioning::QR);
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
        const auto rank_deficient = precondition_state(constant, factory, AffinePreconditioning::QR);
        check_factorisation(rank_deficient, constant, Vector<FloatDPBounds>({0, 0}, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(rank_deficient.linear_map()[0u][0u], FloatDP(1, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(rank_deficient.linear_map()[1u][1u], FloatDP(1, dp));

        const ExactBoxType large_domain{{-1, 1}};
        auto large = factory.create_identity(large_domain);
        large[0u] = large[0u]*FloatDPBounds(0x1p1020_x, dp);
        const auto large_state = precondition_state(large, factory, AffinePreconditioning::QR);
        ARIADNE_TESTING_EXPECT_EQUAL(large_state.linear_map()[0u][0u], FloatDP(1, dp));
        check_factorisation(large_state, large, Vector<FloatDPBounds>({FloatDPBounds(1, dp)}));
    }

    //! \brief Reject malformed supplied frames before calling the numerical backend.
    Void test_common_affine_dimension_contracts() {
        const GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
        const ExactBoxType domain{{-1, 1}};
        const auto& factory = integrator.function_factory();
        const auto mapping = factory.create_identity(domain);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        const ValidatedVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({x, x});
        const ValidatedVectorMultivariateFunction wrong_arguments = EffectiveVectorMultivariateFunction({y});
        const auto mode = AffinePreconditioning::QR;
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
            ExactBoxType{{-0.5_x, 0.5_x}}, mapping);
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
        const ExactBoxType domain{{-1, 1}};
        const StepSizeType h(0.03125_x);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
        const ExactBoxType domain{{-1, 1}};
        const StepSizeType h(0.125_x);
        for (unsigned configuration: {0u, 1u, 2u}) {
            GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
            integrator.set_minimum_spacial_order(1u);
            integrator.set_maximum_spacial_order(configuration == 1u ? 2u : 1u);
            integrator.set_minimum_temporal_order(1u);
            integrator.set_maximum_temporal_order(configuration == 2u ? 2u : 1u);
            integrator.set_affine_preconditioning(AffinePreconditioning::QR, ExactDouble(1e-6));
            const auto initial = integrator.function_factory().create_identity(domain);
            const auto step = integrator.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
            ARIADNE_TESTING_PROVE(step.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0));
            ARIADNE_TESTING_EXPECT_LESS(step.time_step(), h);
            ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.evolve_model().error(), 1e-6_pr);
            const auto value = step.evolve_model()(Vector<FloatDPBounds>({FloatDPBounds(0.5_x, dp)}));
            ARIADNE_TESTING_PROVE(refines(FloatDPBounds(0.5_x, dp)*exp(FloatDPBounds(step.time_step(), dp)), value[0u]));
        }
    }


    //! \brief Prescribed parameter-only and timed equations on the common chart.
    //! \details Retain the legacy field cases, singleton initial states and
    //! analytic reach/endpoint checks; do not identify chart time with a parameter.
    Void test_common_prescribed_time_and_parameter_fields() {
        using X = FloatDPBounds;
        const StepSizeType origin(2u), h(0.125_x);
        const UpperBoxType bound{{-4, 4}};
        // EulerBounder uses the full state/time/parameter Jacobian.
        // For f(x,t,p)=t*p, its norm reaches 5.25 over the two
        // prescribed steps, so 0.125 exceeds the default Lipschitz cap.
        // Keep the original duration and field; configure only the bounder.
        const EulerBounder bounder(LipschitzTolerance(1.0_x));
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
                    const SizeType arity = 1u+(timed ? 1u : 0u)+(parameterised ? 1u : 0u);
                    const auto c = EffectiveScalarMultivariateFunction::coordinates(arity);
                    const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction(
                        {timed && parameterised ? c[1u]*c[2u] : c[1u]});
                    const ExactBoxType parameters = parameterised ? ExactBoxType{{-2, 3}} : ExactBoxType(0u);
                    for (const auto& initial: {ExactBoxType{{-1, 1}}, ExactBoxType{{0, 0}}}) {
                        ARIADNE_TESTING_NOTE("Prescribed equation kind=" << kind
                            << ", affine=" << affine
                            << ", orientation=" << (mode == AffinePreconditioning::QR ? "QR" : "IDENTITY")
                            << ", initial=" << initial);
                        const auto original = product(initial, parameters);
                        const ValidatedIntegrationRequest request(field, initial, origin, h, parameters, bound);
                        ARIADNE_TESTING_PROVE(request.has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(request.constant_parameter_domain(), parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(request.field_as<ValidatedVectorMultivariateFunction>()->argument_size(),
                            2u+parameters.dimension());
                        const auto first = integrator.step(request);
                        const auto second = integrator.step(ValidatedIntegrationRequest(field, first, h, bound));
                        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), origin+h);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), origin+2*h);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.has_affine_continuation(), affine);
                        ARIADNE_TESTING_PROVE(second.has_explicit_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), original);
                        const auto id = integrator.function_factory().create_identity(original);
                        const auto& factory = integrator.function_factory();
                        for (const auto& time: {origin, origin+hlf(h), origin+h, origin+h+hlf(h), origin+2*h}) {
                            const auto& step = time <= origin+h ? first : second;
                            const X integral = timed ? (sqr(X(time, dp))-4)/2 : X(time-origin, dp);
                            const auto expected = id[0u]+integral*(parameterised ? id[1u] :
                                factory.create_constant(original, 1));
                            const auto sections = step.reach_sections(time);
                            ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 1u);
                            for (const auto& map: sections) {
                                ARIADNE_TESTING_EXPECT_EQUAL(map.domain(), original);
                                const auto residual = map[0u]-expected;
                                ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                                    ExactIntervalType(-0x1p-20_x, 0x1p-20_x)));
                                for (int sign: {-1, 1}) {
                                    const X x0(initial[0u].midpoint(), dp);
                                    Vector<X> point(original.dimension(), X(0, dp));
                                    point[0u] = x0;
                                    const X p0(sign < 0 ? -2 : 3, dp);
                                    if (parameterised) { point[1u] = p0; }
                                    ARIADNE_TESTING_PROVE(refines(x0+integral*(parameterised ? p0 : X(1, dp)), map(point)[0u]));
                                }
                            }
                        }
                        const X integral = timed ? (sqr(X(second.final_time(), dp))-4)/2 : X(2*h, dp);
                        const auto expected = id[0u]+integral*(parameterised ? id[1u] :
                            factory.create_constant(original, 1));
                        const auto residual = second.evolve_model()[0u]-expected;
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
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[1u]*c[2u]});
        const ExactBoxType initial{{-1, 1}}, parameters{{-2, 3}};
        const UpperBoxType bound{{-4, 4}};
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
        integrator.set_affine_preconditioning(AffinePreconditioning::IDENTITY, ExactDouble(1e-7));
        const ValidatedIntegrationRequest request(field, initial, origin, h, parameters, bound);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, integrator.step(request));
    }

    //! \brief Preserve parameter-only and time-only correlated continuation.
    Void test_common_carried_time_only_and_parameter_only_fields() {
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
            for (bool timed: {false, true}) {
                GradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-7);
                integrator.set_affine_preconditioning(mode, ExactDouble(1e-7));
                const ExactBoxType domain{{-1, 1}};
                const auto& factory = integrator.function_factory();
                const auto coordinate = factory.create_coordinate(domain, 0u);
                auto parameters = factory.create_zeros(timed ? 0u : 1u, domain);
                if (!timed) { parameters[0u] = 1+coordinate/4; }
                const auto origin = 2+coordinate/8;
                const auto argument = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
                const ValidatedVectorMultivariateFunction field =
                    EffectiveVectorMultivariateFunction({timed ? sin(argument) : argument});
                const auto initial = factory.create_zeros(1u, domain);
                std::optional<ValidatedIntegrationStep> previous;
                StepSizeType total(0u);
                const StepSizeType maximum(0.03125_x);
                for (Nat tick = 0u; tick != 2u; ++tick) {
                    const auto request = previous
                        ? ValidatedIntegrationRequest::with_conditioning(field, *previous, origin+total, parameters, suggest(maximum))
                        : ValidatedIntegrationRequest::with_conditioning(field, initial, origin+total, parameters, suggest(maximum));
                    const auto result = integrator.step(request);
                    ARIADNE_TESTING_PROVE(result.has_affine_continuation());
                    ARIADNE_TESTING_PROVE(!result.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain().dimension(), 0u);
                    ARIADNE_TESTING_EXPECT_GREATER(result.time_step(), StepSizeType(0u));
                    ARIADNE_TESTING_EXPECT_LESS_EQUAL(result.time_step(), maximum);
                    total += result.time_step();
                    const auto expected = timed ? cos(origin)-cos(origin+total)
                                                : parameters[0u]*FloatDPBounds(total, dp);
                    const auto residual = result.evolve_model()[0u]-expected;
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
        const UpperBoxType bound{{0.5_x, 2.0_x}};
        const StepSizeType h(0.03125_x);
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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

            const ExactBoxType domain{{0.875_x, 1.125_x}};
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
        const UpperBoxType bound{{-4, 4}};
        const EulerBounder bounder(LipschitzTolerance(1.0_x));
        for (auto mode: {AffinePreconditioning::IDENTITY, AffinePreconditioning::QR}) {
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
                const SizeType arity = 1u+(timed ? 1u : 0u)+(parameterised ? 1u : 0u);
                const auto c = EffectiveScalarMultivariateFunction::coordinates(arity);
                const ValidatedVectorMultivariateFunction field =
                    EffectiveVectorMultivariateFunction({timed && parameterised ? c[1u]*c[2u] : c[1u]});
                const ExactBoxType parameters = parameterised ? ExactBoxType{{-2, 3}} : ExactBoxType(0u);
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
                        product(original, ExactIntervalType(origin-offset, origin+h-offset)));
                    ARIADNE_TESTING_EXPECT_EQUAL(flow.result_size(), 1u);
                    const auto id = factory.create_identity(flow.domain());
                    const auto time = id[original.dimension()]+offset;
                    const auto integral = timed ? (sqr(time)-4)/2 : time-2;
                    const auto expected = id[0u]+integral*(parameterised ? id[1u] :
                        factory.create_constant(flow.domain(), 1));
                    const auto residual = flow[0u]-expected;
                    // Retain the original whole-tube residual and error checks.
                    ARIADNE_TESTING_PROVE(subset(cast_exact_interval(residual.range()),
                        ExactIntervalType(-0x1p-24_x, 0x1p-24_x)));
                    ARIADNE_TESTING_PROVE(flow.error() <= integrator.step_maximum_error());
                    for (int sign: {-1, 1}) {
                        const X x0(initial[0u].midpoint(), dp);
                        const X p0(sign < 0 ? -2 : 3, dp);
                        for (const auto& absolute_time: {origin, origin+hlf(h), origin+h}) {
                            Vector<X> point(flow.argument_size(), X(0, dp));
                            point[0u] = x0;
                            if (parameterised) { point[1u] = p0; }
                            point[original.dimension()] = X(absolute_time-offset, dp);
                            const X exact_integral = timed ? (sqr(X(absolute_time, dp))-4)/2 :
                                X(absolute_time-origin, dp);
                            ARIADNE_TESTING_PROVE(refines(x0+exact_integral*(parameterised ? p0 : X(1, dp)),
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
        integrator.set_affine_preconditioning(AffinePreconditioning::QR, ExactDouble(1e-7));
        const auto c = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({c[1u]+c[2u]});
        const ExactBoxType initial{{0, 0.125_x}}, parameters{{-1, 1}};
        const UpperBoxType bound{{-1, 2}};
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
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), origin+h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), origin+2*h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), product(initial, parameters));
        const auto& factory = integrator.function_factory();
        const auto id = factory.create_identity(second.evolve_model().domain());
        const auto expected = id[0u]+2*origin*h+2*h*h+2*h*id[1u];
        const auto residual = second.evolve_model()[0u]-expected;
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
        integrator.set_affine_preconditioning(AffinePreconditioning::QR, ExactDouble(1e-16));
        const ValidatedVectorMultivariateFunction nonlinear =
            EffectiveVectorMultivariateFunction({c[0u]*c[0u]+c[1u]*c[2u]});
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            solver.step(ValidatedIntegrationRequest(nonlinear, initial, origin, h, parameters, bound)));
    }

};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_preconditioned_integrator");
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_preconditioning_geometry);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_solver_independent_preconditioning);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_configured_affine_continuation);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_configured_original_affine_procedure);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_preconditioned_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_preconditioned_timed_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_stationary_component);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_stationary_constant);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_rank_deficient_geometry);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_rotating_flow_and_carried_state);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_physical_flow_step);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_step_dimension_contracts);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_stationary_zero_order_step);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_stationary_constant_component_in_coupled_flow);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_stationary_parameterised_component);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_gronwall_candidate_outside_solution_bound);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_affine_rejected_candidate_profile_budget);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_bounded_adaptive_rejection_terminates);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_adaptive_orders_and_step_rejection);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_physical_time_and_parameter_fields);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_correlated_external_clock_and_constant_parameters);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_generic_correlated_external_clock_and_constant_parameters);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_timed_common_adapter_continuation_and_validation);
    ARIADNE_TESTING_ADD_TEST(TestPreconditionedIntegrator, test_carried_time_only_and_parameter_only_fields);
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
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
