/***************************************************************************
 *            test_integrator_configuration.cpp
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

/** @file tests/test_integrator_configuration.cpp
 *  @brief Test integrator configuration behavior.
 */

#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "integration/reconditioning.hpp"
#include "integration/validated_integration_request.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

//! \brief Minimal direct implementation exposing the documented interface defaults.
class MinimalIntegratorInterface : public IntegratorInterface {
    ValidatedFunctionPatchFactory _factory;

  public:
    MinimalIntegratorInterface()
        : _factory(make_taylor_function_patch_factory(TrivialSweeper<FloatDP>(dp))) {}
    IntegratorInterface* clone() const override { return new MinimalIntegratorInterface(*this); }
    ValidatedIntegrationStep step(const ValidatedIntegrationRequest&) const override {
        throw std::logic_error("MinimalIntegratorInterface has no numerical step");
    }
    const ValidatedFunctionPatchFactory& function_factory() const override { return _factory; }
    OutputStream& _write(OutputStream& os) const override { return os << "MinimalIntegratorInterface"; }
};

//! \brief Minimal backend keeping the base-class capability defaults.
class MinimalIntegratorBase : public IntegratorBase {
  public:
    using IntegratorBase::_supports_affine_flow_section_endpoint;
    MinimalIntegratorBase() = default;
    IntegratorBase* clone() const override { return new MinimalIntegratorBase(*this); }
    OutputStream& _write(OutputStream& os) const override { return os << "MinimalIntegratorBase"; }

  protected:
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
        throw std::logic_error("MinimalIntegratorBase has no numerical step");
    }
};

//! \brief Backend that reports local accuracy settings but cannot retune itself.
class SettingsOnlyIntegratorBase : public MinimalIntegratorBase {
  protected:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override {
        return LocalAccuracySettings{std::nullopt, TrivialSweeper<FloatDP>(dp)};
    }
};

class TestIntegratorConfiguration : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    Void check_constant_flow(const SingleFlowIntegratorBase& integrator) {
        auto one = EffectiveScalarMultivariateFunction::constant(1u, 1);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({one});
        ExactBoxType domain = {
            {-0.125_x, 0.125_x}
        };
        StepSizeType h(0.03125_x);
        auto flow = integrator.flow_step(field, domain, suggest(h));
        auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        auto t = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        EffectiveVectorMultivariateFunction expected = {x + t};
        ARIADNE_TESTING_EXPECT_LESS(norm(flow - expected), 1e-6_pr);
        std::ostringstream text;
        text << integrator;
        ARIADNE_TESTING_PROVE(not text.str().empty());
    }

    Void test_reconditioning_strategy_selection() {
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 6);
        const IntegratorInterface& interface = solver;
        ARIADNE_TESTING_PROVE(interface.reconditioning_strategy() == ReconditioningStrategy::KUHN);

        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        const ValidatedIntegrationRequest request(field, domain, StepSizeType(0.03125_x), bound);
        const auto ordinary = interface.step(request);

        solver.set_reconditioning_strategy(ReconditioningStrategy::KUHN);
        std::unique_ptr<IntegratorInterface> copy(interface.clone());
        ARIADNE_TESTING_PROVE(copy->reconditioning_strategy() == ReconditioningStrategy::KUHN);

        const auto selected = copy->step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(selected.time_step(), ordinary.time_step());
        ARIADNE_TESTING_PROVE(selected.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(cast_exact_box(selected.evolve()) == cast_exact_box(ordinary.evolve()));
        ARIADNE_TESTING_PROVE(cast_exact_box(selected.reach()) == cast_exact_box(ordinary.reach()));
    }

    //! \brief The interface and base class provide documented capability defaults.
    Void test_interface_default_capabilities() {
        const MinimalIntegratorInterface interface;
        ARIADNE_TESTING_PROVE(interface.reconditioning_strategy() == DEFAULT_RECONDITIONING_STRATEGY);
        const MinimalIntegratorBase base;
        ARIADNE_TESTING_PROVE(!base._supports_affine_flow_section_endpoint());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, base.with_local_accuracy({}));
        const SettingsOnlyIntegratorBase settings_only;
        ARIADNE_TESTING_PROVE(settings_only.local_accuracy_settings().has_value());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, settings_only.with_local_accuracy({}));
    }

    //! \brief Shared abstraction of state, clock and protected parameter maps.
    Void test_reconditioning_parameter_plan() {
        using Scalar = ReconditioningPlan::ScalarPatch;
        using Patch = ReconditioningPlan::VectorPatch;
        using X = FloatDPBounds;
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{
            {    -1,     1},
            {    -1,     1},
            {0.25_x, 0.5_x}
        };
        const auto x = Scalar::coordinate(domain, 0u, exact);
        const auto y = Scalar::coordinate(domain, 1u, exact);
        const auto parameter = Scalar::coordinate(domain, 2u, exact);
        const Patch state({x + y + parameter, x - y + parameter});
        const auto clock = x + y * X(0.5_x, dp) + parameter;
        const ReconditioningPlan plan(domain, {1u}, 2u, {false, false, true});
        const BoxDomainType target{
            {    -1,     1},
            {0.25_x, 0.5_x},
            {    -1,     1},
            {    -1,     1}
        };
        ARIADNE_TESTING_PROVE(plan.target_domain() == target);
        ARIADNE_TESTING_PROVE(plan.source_domain() == domain);
        ARIADNE_TESTING_EXPECT_EQUAL(plan.retained_axes().size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(plan.retained_axes()[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(plan.retained_axes()[1u], 2u);
        const auto reduced = plan.transform_domain(BoxDomainType{
            { -0.5_x,  0.5_x},
            {-0.25_x, 0.25_x},
            {0.375_x,  0.5_x}
        });
        ARIADNE_TESTING_PROVE(reduced == BoxDomainType({
                                             { -0.5_x, 0.5_x},
                                             {0.375_x, 0.5_x},
                                             {     -1,     1},
                                             {     -1,     1}
        }));
        // A domain of the wrong dimension or outside the source domain is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.transform_domain(BoxDomainType({
                                                                 {-1, 1}
        })));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      plan.transform_domain(BoxDomainType({
                                          {    -2,     2},
                                          {    -1,     1},
                                          {0.25_x, 0.5_x}
        })));

        const auto new_state = plan.apply(state, {0u, 1u});
        const auto new_clock = plan.apply(clock);
        const auto new_parameter = plan.apply(parameter);
        ARIADNE_TESTING_PROVE(new_state.domain() == target);
        ARIADNE_TESTING_PROVE(new_clock.domain() == target);
        ARIADNE_TESTING_PROVE(new_parameter.domain() == target);
        const FloatDP zero(0u, dp);
        ARIADNE_TESTING_EXPECT_EQUAL(new_state.model(0u).error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(new_state.model(1u).error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(new_clock.model().error().raw(), FloatDP(0.5_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(new_parameter.model().error().raw(), zero);
        for (const auto& initial: {X(-0.5_x, dp), X(0.5_x, dp)}) {
            for (const auto& removed: {X(-1, dp), X(0, dp), X(1, dp)}) {
                for (const auto& fixed: {X(0.25_x, dp), X(0.5_x, dp)}) {
                    const Vector<X> original({initial, removed, fixed});
                    const Vector<X> transformed({initial, fixed, removed, -removed});
                    const auto old_value = state(original);
                    const auto new_value = new_state(transformed);
                    for (SizeType i = 0u; i != state.result_size(); ++i) {
                        ARIADNE_TESTING_PROVE(refines(old_value[i], new_value[i]));
                    }
                    ARIADNE_TESTING_PROVE(refines(clock(original), new_clock(transformed)));
                    ARIADNE_TESTING_PROVE(refines(fixed, new_parameter(transformed)));
                }
            }
        }
        // Uniform exposure alone must preserve the old parameter axes.
        const ReconditioningPlan exposure(domain, {}, 1u);
        auto uncertain = state.model(0u);
        uncertain.set_error(Scalar::ErrorType(FloatDP(0.125_x, dp)));
        const auto exposed = exposure.apply(Scalar(domain, uncertain), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(exposed.model().error().raw(), zero);
        const Vector<X> point({X(0, dp), X(0, dp), X(0.375_x, dp), X(1, dp)});
        ARIADNE_TESTING_PROVE(refines(X(0.5_x, dp), exposed(point)));
        const ReconditioningPlan identity(domain, {}, 0u);
        ARIADNE_TESTING_PROVE(identity.apply(state).domain() == domain);
        ARIADNE_TESTING_EXPECT_EQUAL(identity.apply(Scalar(domain, uncertain)).model().error().raw(), uncertain.error().raw());

        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, ReconditioningPlan(domain, {2u}, 1u, {false, false, true}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, ReconditioningPlan(domain, {1u, 0u}, 1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, ReconditioningPlan(domain, {1u, 1u}, 1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, ReconditioningPlan(domain, {3u}, 1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, ReconditioningPlan(domain, {}, 1u, {false}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ReconditioningPlan(domain, {0u}, std::numeric_limits<SizeType>::max()));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.apply(parameter, 2u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.apply(state, {0u, 0u}));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, plan.apply(state, {2u, 0u}), "output error slots must be distinct and valid");
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.apply(state, {0u}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.apply(new_state));
        // A scalar patch on the transformed domain is not in the source domain.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.apply(Scalar::coordinate(target, 0u, exact)));
    }

    //! \brief Spatial and structural triggers are independent of step tolerances.
    Void test_adaptive_reconditioning_policy() {
        using Scalar = ReconditioningPlan::ScalarPatch;
        using Patch = ReconditioningPlan::VectorPatch;
        using X = FloatDPBounds;
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{
            {    -1,     1},
            {    -1,     1},
            {    -1,     1},
            {0.25_x, 0.5_x}
        };
        const auto x = Scalar::coordinate(domain, 0u, exact);
        const auto y = Scalar::coordinate(domain, 1u, exact);
        const auto z = Scalar::coordinate(domain, 2u, exact);
        const auto fixed_parameter = Scalar::coordinate(domain, 3u, exact);
        const Patch state({x + y * X(0.125_x, dp) + fixed_parameter, x + z * X(0.25_x, dp)});
        const FloatDP zero(0u, dp), limit(0.0625_x, dp);
        const std::vector<bool> protected_axes{false, false, false, true};

        const AdaptiveReconditioningPolicy no_cap({limit});
        const auto quiet = no_cap.decide(state, protected_axes);
        ARIADNE_TESTING_PROVE(quiet.status == ReconditioningDecisionStatus::NotRequired);
        ARIADNE_TESTING_PROVE(!quiet.spatial_pressure && !quiet.parameter_pressure && !quiet.plan);
        auto uncertain = state;
        uncertain.model(0u).set_error(Scalar::ErrorType(limit));
        ARIADNE_TESTING_PROVE(no_cap.decide(uncertain).status == ReconditioningDecisionStatus::NotRequired);
        uncertain.model(0u).set_error(Scalar::ErrorType(FloatDP(0.125_x, dp)));
        const auto expose = no_cap.decide(uncertain, protected_axes);
        ARIADNE_TESTING_PROVE(expose.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_PROVE(expose.spatial_pressure && !expose.parameter_pressure);
        ARIADNE_TESTING_EXPECT_EQUAL(expose.plan->retained_axes().size(), 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(expose.plan->error_axes(), 1u);
        ARIADNE_TESTING_PROVE(expose.state_error_slots[0u] == 0u && !expose.state_error_slots[1u]);
        const auto exposed = expose.plan->apply(uncertain, expose.state_error_slots);
        ARIADNE_TESTING_EXPECT_EQUAL(exposed.model(0u).error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(uncertain.model(0u).error().raw(), FloatDP(0.125_x, dp));

        // With a cap of three, dropping y and z creates two new error
        // axes, so a third unprotected axis must also be abstracted.
        const AdaptiveReconditioningPolicy capped({limit, 3u});
        const auto reduced = capped.decide(state, protected_axes);
        ARIADNE_TESTING_PROVE(reduced.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_PROVE(!reduced.spatial_pressure && reduced.parameter_pressure);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->retained_axes().size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->retained_axes()[0u], 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->error_axes(), 2u);
        const auto transformed = reduced.plan->apply(state, reduced.state_error_slots);
        const auto parameter_map = reduced.plan->apply(fixed_parameter);
        ARIADNE_TESTING_PROVE(transformed.domain() == parameter_map.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(transformed.domain().dimension(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(transformed.model(0u).error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(transformed.model(1u).error().raw(), zero);
        const auto value = transformed(Vector<X>({X(0.375_x, dp), X(-1, dp), X(1, dp)}));
        ARIADNE_TESTING_PROVE(refines(X(-0.75_x, dp), value[0u]));
        ARIADNE_TESTING_PROVE(refines(X(1.25_x, dp), value[1u]));
        ARIADNE_TESTING_PROVE(refines(X(0.375_x, dp), parameter_map(Vector<X>({X(0.375_x, dp), X(-1, dp), X(1, dp)}))));
        ARIADNE_TESTING_PROVE(capped.decide(transformed, {true, false, false}).status == ReconditioningDecisionStatus::NotRequired);

        // A cap counts the slots, not merely the surviving source axes.
        const AdaptiveReconditioningPolicy impossible({limit, 2u});
        const auto blocked = impossible.decide(uncertain, protected_axes);
        ARIADNE_TESTING_PROVE(blocked.status == ReconditioningDecisionStatus::ParameterLimitBlocked);
        ARIADNE_TESTING_PROVE(blocked.spatial_pressure && blocked.parameter_pressure && !blocked.plan);
        const AdaptiveReconditioningPolicy disabled({limit, 2u, false});
        const auto inactive = disabled.decide(uncertain, protected_axes);
        ARIADNE_TESTING_PROVE(inactive.status == ReconditioningDecisionStatus::Disabled && !inactive.plan);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, no_cap.decide(state, {true}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, AdaptiveReconditioningPolicy({FloatDP(-1, dp)}));
        ARIADNE_TESTING_PROVE(no_cap.configuration().maximum_spacial_error == limit);
        // A non-finite certified error is rejected before any decision.
        auto corrupted = state;
        corrupted.model(0u).set_error(Scalar::ErrorType(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, no_cap.decide(corrupted));
        // An auxiliary trigger that is not usable for exposure is rejected.
        const auto aux_map = Scalar::coordinate(domain, 3u, exact);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      no_cap.decide(state, protected_axes,
                                                    {
                                                        ReconditioningAuxiliaryMap{aux_map, false, FloatDP(-1, dp)}
        }));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      no_cap.decide(state, protected_axes,
                                                    {
                                                        ReconditioningAuxiliaryMap{aux_map, false, limit}
        }));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      no_cap.decide(state, protected_axes,
                                                    {
                                                        ReconditioningAuxiliaryMap{aux_map, true, FloatDP::inf(dp)}
        }));
        // An empty protection mask still ranks every axis when the cap applies.
        const auto unmasked = capped.decide(state);
        ARIADNE_TESTING_PROVE(unmasked.status == ReconditioningDecisionStatus::Ready);

        // Zero-dependency removal needs no error slot and retains the
        // more influential axes. Equal scores use the source index.
        const Patch sparse({x + fixed_parameter, x});
        const auto sparse_decision = capped.decide(sparse, protected_axes);
        ARIADNE_TESTING_PROVE(sparse_decision.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse_decision.plan->error_axes(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse_decision.plan->retained_axes().size(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse_decision.plan->retained_axes()[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse_decision.plan->retained_axes()[1u], 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse_decision.plan->retained_axes()[2u], 3u);
    }

    //! \brief Symbolic abstraction/exposure preserves shared directions.
    Void test_symbolic_reconditioning_policy() {
        using Scalar = ReconditioningPlan::ScalarPatch;
        using Patch = ReconditioningPlan::VectorPatch;
        using State = ReconditioningPlan::SymbolicState;
        using X = FloatDPBounds;
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{
            {    -1,     1},
            {    -1,     1},
            {0.25_x, 0.5_x}
        };
        const auto x = Scalar::coordinate(domain, 0u, exact);
        const auto y = Scalar::coordinate(domain, 1u, exact);
        const auto fixed_parameter = Scalar::coordinate(domain, 2u, exact);
        const Patch polynomial({x + y + fixed_parameter, x + y + fixed_parameter});
        const FloatDP zero(0u, dp), radius(0.125_x, dp);
        // The shared inherited generator and the discarded monomial are
        // both in direction (1,1); the original generator budget is one.
        const State state(polynomial, State::Remainder(Vector<FloatDP>(2u, zero), Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
                          SymbolicRemainderPolicy(1u));
        const AdaptiveReconditioningPolicy policy({FloatDP(0.0625_x, dp)});
        const auto decision = policy.decide(state, {false, false, true});
        ARIADNE_TESTING_PROVE(decision.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_PROVE(decision.spatial_pressure && decision.state_error_slots.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(decision.plan->error_axes(), 1u);
        const auto exposed = decision.plan->apply_symbolic(state);
        ARIADNE_TESTING_EXPECT_EQUAL(exposed.argument_size(), 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(exposed.remainder_policy().max_generators, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(exposed.symbolic_remainder().number_of_generators(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(state.symbolic_remainder().number_of_generators(), 1u);
        const auto difference = exposed.polynomial_part()[0u] - exposed.polynomial_part()[1u];
        ARIADNE_TESTING_PROVE(refines(X(0u, dp), cast_singleton(difference.range())));
        ARIADNE_TESTING_EXPECT_EQUAL(cast_singleton(difference.range()).lower_raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(cast_singleton(difference.range()).upper_raw(), zero);
        ARIADNE_TESTING_PROVE(policy.decide(exposed).status == ReconditioningDecisionStatus::NotRequired);

        // A zero generator uses no slot, while a generator with a leading
        // zero row still gets a shared slot for its nonzero second output.
        Matrix<FloatDP> generators(2u, 2u, zero);
        generators[1u][1u] = radius;
        const State sparse(polynomial,
                           State::Remainder(Vector<FloatDP>(2u, zero), generators, Vector<FloatDP>(2u, zero)),
                           SymbolicRemainderPolicy(2u));
        const auto sparse_decision = policy.decide(sparse);
        ARIADNE_TESTING_REQUIRE(sparse_decision.status == ReconditioningDecisionStatus::Ready && sparse_decision.plan);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse_decision.plan->error_axes(), 1u);
        const auto sparse_exposed = sparse_decision.plan->apply_symbolic(sparse);
        ARIADNE_TESTING_REQUIRE(sparse_exposed.argument_size() == 4u);
        const X baseline(0.875_x, dp);
        for (const X& direction: {X(-1, dp), X(1u, dp)}) {
            const auto value = sparse_exposed(Vector<X>{X(0.5_x, dp), X(0u, dp), X(0.375_x, dp), direction});
            ARIADNE_TESTING_PROVE(refines(baseline, value[0u]) && refines(value[0u], baseline));
            ARIADNE_TESTING_PROVE(refines(baseline + direction * X(radius), value[1u]));
        }

        // A shared discarded monomial becomes one direction, not two
        // independent errors, even when the intermediate exceeds the cap.
        const ReconditioningPlan plan(domain, {1u}, 2u, {false, false, true});
        const auto reduced = plan.apply_symbolic(state);
        const auto parameter_map = plan.apply(fixed_parameter);
        ARIADNE_TESTING_PROVE(reduced.domain() == parameter_map.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.remainder_policy().max_generators, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.symbolic_remainder().number_of_generators(), 0u);
        const auto reduced_difference = reduced.polynomial_part()[0u] - reduced.polynomial_part()[1u];
        ARIADNE_TESTING_EXPECT_EQUAL(cast_singleton(reduced_difference.range()).lower_raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(cast_singleton(reduced_difference.range()).upper_raw(), zero);
        for (const auto& old_y: {X(-1, dp), X(0, dp), X(1, dp)}) {
            for (const auto& generator: {X(-1, dp), X(1, dp)}) {
                const Vector<X> arguments({X(0.5_x, dp), X(0.375_x, dp), generator, old_y});
                const auto value = reduced(arguments);
                const X expected = X(0.875_x, dp) + old_y + generator * X(radius);
                ARIADNE_TESTING_PROVE(refines(expected, value[0u]) && refines(expected, value[1u]));
                ARIADNE_TESTING_PROVE(refines(X(0.375_x, dp), parameter_map(arguments)));
            }
        }
        const ReconditioningPlan insufficient(domain, {1u}, 1u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, insufficient.apply_symbolic(state));
        // A symbolic state on a different domain is rejected before abstraction.
        const BoxDomainType shifted_domain{
            {    -2,     2},
            {    -1,     1},
            {0.25_x, 0.5_x}
        };
        const auto a = Scalar::coordinate(shifted_domain, 0u, exact);
        const auto b = Scalar::coordinate(shifted_domain, 1u, exact);
        const auto c = Scalar::coordinate(shifted_domain, 2u, exact);
        const Patch shifted_polynomial({a + b + c, a + b + c});
        const State foreign(shifted_polynomial,
                            State::Remainder(Vector<FloatDP>(2u, zero), Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
                            SymbolicRemainderPolicy(1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, plan.abstract_symbolic(foreign));
        // A finite maximal error plus a finite maximal generator overflows to infinity.
        const FloatDP huge = FloatDP::max(dp);
        const State overflowing(polynomial,
                                State::Remainder(Vector<FloatDP>(2u, zero), Matrix<FloatDP>(2u, 1u, huge), Vector<FloatDP>(2u, huge)),
                                SymbolicRemainderPolicy(1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, policy.decide(overflowing, {false, false, true}));
        const AdaptiveReconditioningPolicy capped({FloatDP(0.0625_x, dp), 3u});
        const auto blocked = capped.decide(state, {true, true, true});
        ARIADNE_TESTING_PROVE(blocked.status == ReconditioningDecisionStatus::ParameterLimitBlocked && !blocked.plan);

        // A deterministic centre is not an uncertainty or a trigger.
        const State shifted(polynomial, State::Remainder(Vector<FloatDP>(2u, radius), Matrix<FloatDP>(2u, 0u, zero), Vector<FloatDP>(2u, zero)),
                            SymbolicRemainderPolicy(1u));
        ARIADNE_TESTING_PROVE(policy.decide(shifted).status == ReconditioningDecisionStatus::NotRequired);
    }

    //! \brief Enclosure-wide slots and independent auxiliary error criteria.
    Void test_enclosure_reconditioning_policy() {
        using Scalar = ReconditioningPlan::ScalarPatch;
        using Patch = ReconditioningPlan::VectorPatch;
        using State = ReconditioningPlan::SymbolicState;
        using X = FloatDPBounds;
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const BoxDomainType domain{
            {    -1,     1},
            {    -1,     1},
            {0.25_x, 0.5_x}
        };
        const auto x = Scalar::coordinate(domain, 0u, exact);
        const auto y = Scalar::coordinate(domain, 1u, exact);
        const auto parameter = Scalar::coordinate(domain, 2u, exact);
        const FloatDP zero(0u, dp), radius(0.125_x, dp), limit(0.0625_x, dp);
        const Patch state({x + parameter, x + parameter});
        auto clock = x + y;
        clock.model().set_error(Scalar::ErrorType(radius));
        auto dwell = x;
        dwell.model().set_error(Scalar::ErrorType(radius));
        const auto constraint = y * X(0.5_x, dp);
        const std::vector<ReconditioningAuxiliaryMap> auxiliary{
            {clock, true, limit},
            {dwell, true},
            {parameter, true},
            {constraint, false}
        };
        const std::vector<bool> protection{true, false, true};

        const AdaptiveReconditioningPolicy policy({FloatDP(1u, dp)});
        const auto decision = policy.decide(state, protection, auxiliary);
        ARIADNE_TESTING_PROVE(decision.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_PROVE(!decision.spatial_pressure && !decision.parameter_pressure && decision.auxiliary_pressure);
        ARIADNE_TESTING_EXPECT_EQUAL(decision.state_error_axes, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(decision.plan->error_axes(), 2u);
        ARIADNE_TESTING_PROVE(decision.auxiliary_error_slots[0u] == 0u && decision.auxiliary_error_slots[1u] == 1u);
        ARIADNE_TESTING_PROVE(!decision.auxiliary_error_slots[2u] && !decision.auxiliary_error_slots[3u]);

        // Count slots after abstraction, not just inherited errors.
        // Dropping y adds a clock radius but not an extra clock slot.
        const AdaptiveReconditioningPolicy capped({FloatDP(1u, dp), 4u});
        const auto reduced = capped.decide(state, protection, auxiliary);
        ARIADNE_TESTING_PROVE(reduced.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->retained_axes().size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->retained_axes()[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->retained_axes()[1u], 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.plan->target_domain().dimension(), 4u);
        const auto new_state = reduced.plan->apply(state, reduced.state_error_slots);
        const auto new_clock = reduced.plan->apply(clock, reduced.auxiliary_error_slots[0u]);
        const auto new_dwell = reduced.plan->apply(dwell, reduced.auxiliary_error_slots[1u]);
        const auto new_parameter = reduced.plan->apply(parameter, reduced.auxiliary_error_slots[2u]);
        const auto new_constraint = reduced.plan->apply(constraint, reduced.auxiliary_error_slots[3u]);
        ARIADNE_TESTING_PROVE(new_state.domain() == new_clock.domain() && new_clock.domain() == new_dwell.domain() &&
                              new_dwell.domain() == new_parameter.domain() && new_parameter.domain() == new_constraint.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(new_clock.model().error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(new_dwell.model().error().raw(), zero);
        ARIADNE_TESTING_EXPECT_EQUAL(new_constraint.model().error().raw(), FloatDP(0.5_x, dp));
        const Vector<X> point({X(0.5_x, dp), X(0.375_x, dp), X(1u, dp), X(-1, dp)});
        ARIADNE_TESTING_PROVE(refines(X(1.625_x, dp), new_clock(point)));
        ARIADNE_TESTING_PROVE(refines(X(0.375_x, dp), new_dwell(point)));
        ARIADNE_TESTING_PROVE(refines(X(0.375_x, dp), new_parameter(point)));
        ARIADNE_TESTING_PROVE(refines(X(0.5_x, dp), new_constraint(point)));
        ARIADNE_TESTING_EXPECT_EQUAL(clock.model().error().raw(), radius);
        const AdaptiveReconditioningPolicy impossible({FloatDP(1u, dp), 3u});
        const auto blocked = impossible.decide(state, protection, auxiliary);
        ARIADNE_TESTING_PROVE(blocked.status == ReconditioningDecisionStatus::ParameterLimitBlocked && !blocked.plan);

        // A shared generator occupies the first axis; clock and dwell
        // must never alias that generator or one another.
        const State symbolic(state, State::Remainder(Vector<FloatDP>(2u, zero), Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
                             SymbolicRemainderPolicy(1u));
        const auto symbolic_decision = policy.decide(symbolic, protection, auxiliary);
        ARIADNE_TESTING_PROVE(symbolic_decision.status == ReconditioningDecisionStatus::Ready);
        ARIADNE_TESTING_EXPECT_EQUAL(symbolic_decision.state_error_axes, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(symbolic_decision.plan->error_axes(), 3u);
        ARIADNE_TESTING_PROVE(symbolic_decision.auxiliary_error_slots[0u] == 1u &&
                              symbolic_decision.auxiliary_error_slots[1u] == 2u);
        const auto new_symbolic = symbolic_decision.plan->apply_symbolic(symbolic);
        const auto symbolic_clock = symbolic_decision.plan->apply(clock, symbolic_decision.auxiliary_error_slots[0u]);
        const auto symbolic_dwell = symbolic_decision.plan->apply(dwell, symbolic_decision.auxiliary_error_slots[1u]);
        const Vector<X> symbolic_point({X(0.5_x, dp), X(0u, dp), X(0.375_x, dp), X(-1, dp), X(1u, dp), X(0u, dp)});
        const auto value = new_symbolic(symbolic_point);
        ARIADNE_TESTING_PROVE(refines(X(0.75_x, dp), value[0u]) && refines(X(0.75_x, dp), value[1u]));
        ARIADNE_TESTING_PROVE(refines(X(0.625_x, dp), symbolic_clock(symbolic_point)));
        ARIADNE_TESTING_PROVE(refines(X(0.5_x, dp), symbolic_dwell(symbolic_point)));
        ARIADNE_TESTING_PROVE(new_symbolic.domain() == symbolic_clock.domain() && new_symbolic.domain() == symbolic_dwell.domain());

        const std::vector<ReconditioningAuxiliaryMap> equality{
            {clock, true, radius}
        };
        ARIADNE_TESTING_PROVE(policy.decide(state, protection, equality).status == ReconditioningDecisionStatus::NotRequired);
        const std::vector<ReconditioningAuxiliaryMap> invalid{
            {clock, false, limit}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, policy.decide(state, protection, invalid));
        const std::vector<ReconditioningAuxiliaryMap> wrong_domain{
            {new_clock, true}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, policy.decide(state, protection, wrong_domain));
        const AdaptiveReconditioningPolicy disabled({FloatDP(1u, dp), std::nullopt, false});
        const auto inactive = disabled.decide(state, protection, auxiliary);
        ARIADNE_TESTING_PROVE(inactive.status == ReconditioningDecisionStatus::Disabled && inactive.auxiliary_pressure && !inactive.plan);

        // Discarding the only unprotected axis adds a finite coefficient to
        // the inherited error and can overflow the newly exposed slot.
        const FloatDP huge(0x1p1023_x, dp);
        Scalar::ModelType huge_model(domain.dimension(), exact);
        huge_model._append(MultiIndex{0u, 1u, 0u}, huge);
        huge_model.set_error(Scalar::ErrorType(huge));
        const Scalar overflowing(domain, huge_model);
        const AdaptiveReconditioningPolicy tight({FloatDP(1u, dp), 3u});
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, tight.decide(state, protection, {
                                                                       {overflowing, true, limit}
        }),
            "Invalid abstracted auxiliary reconditioning error");
    }

    Void test_picard_configuration() {
        TaylorPicardIntegrator integrator(StepMaximumError(1e-6));
        integrator.set_minimum_temporal_order(2u);
        integrator.set_maximum_temporal_order(10u);
        integrator.set_step_maximum_error(ApproximateDouble(1e-7));
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.minimum_temporal_order(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.maximum_temporal_order(), 10u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.step_maximum_error(), cast_exact(ApproximateDouble(1e-7)));
        Nat too_large = static_cast<Nat>(std::numeric_limits<DegreeType>::max()) + 1u;
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.set_minimum_temporal_order(too_large));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.set_maximum_temporal_order(too_large));
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.minimum_temporal_order(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.maximum_temporal_order(), 10u);
        std::unique_ptr<SingleFlowIntegratorBase> copy(integrator.clone());
        check_constant_flow(*copy);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, TaylorPicardIntegrator(step_maximum_error = 1e-6,
                                                                                 ThresholdSweeper<FloatDP>(dp, 1e-10), lipschitz_tolerance = 0.0_x,
                                                                                 minimum_temporal_order = 2, maximum_temporal_order = 8));
    }

    Void test_graded_picard_configuration() {
        GradedTaylorPicardIntegrator integrator(step_maximum_error = 1e-6, order = 6);
        integrator.set_order(8u);
        integrator.set_step_maximum_error(ApproximateDouble(1e-7));
        integrator.set_error_refinement_minimum_improvement_percentage(ApproximateDouble(25.0));
        integrator.set_maximum_error_refinement_iterations(2u);
        integrator.set_diagnostics(true);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.order(), 8u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.step_maximum_error(), cast_exact(ApproximateDouble(1e-7)));
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.error_refinement_minimum_improvement_percentage(), 25.0_x);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.maximum_error_refinement_iterations(), 2u);
        Nat too_large = static_cast<Nat>(std::numeric_limits<DegreeType>::max()) + 1u;
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.set_order(too_large));
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.order(), 8u);
        check_constant_flow(integrator);
        GradedTaylorPicardIntegrator swept(StepMaximumError(ApproximateDouble(1e-6)),
                                           Order(6u), StepSweepThreshold(ApproximateDouble(1e-12)));
        check_constant_flow(swept);
    }

    Void test_series_configuration() {
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        TaylorSeriesIntegrator integrator(sweeper, lipschitz_tolerance = 0.5_x, order = 4);
        ARIADNE_TESTING_PROVE(not integrator.has_step_maximum_error());
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator.step_maximum_error());
        integrator.set_order(6u);
        integrator.set_sweeper(ThresholdSweeper<FloatDP>(dp, 1e-12));
        check_constant_flow(integrator);
        integrator.set_step_maximum_error(ApproximateDouble(1e-7));
        ARIADNE_TESTING_PROVE(integrator.has_step_maximum_error());
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.order(), 6u);
        ARIADNE_TESTING_EXPECT_EQUAL(integrator.step_maximum_error(), cast_exact(ApproximateDouble(1e-7)));
        check_constant_flow(integrator);
        TaylorSeriesBounderIntegrator bounder_integrator(step_maximum_error = 1e-6, order = 6);
        check_constant_flow(bounder_integrator);
    }

    Void test_graded_series_constructors_and_configuration() {
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        GradedTaylorSeriesIntegrator defaults(step_maximum_error = 1e-6);
        GradedTaylorSeriesIntegrator with_sweeper(step_maximum_error = 1e-6, sweeper);
        GradedTaylorSeriesIntegrator with_lipschitz(step_maximum_error = 1e-6, sweeper, lipschitz_tolerance = 0.5_x);
        GradedTaylorSeriesIntegrator with_order(step_maximum_error = 1e-6, sweeper, lipschitz_tolerance = 0.5_x, maximum_temporal_order = 8);
        with_order.set_minimum_spacial_order(1u);
        with_order.set_maximum_spacial_order(3u);
        with_order.set_minimum_temporal_order(2u);
        with_order.set_maximum_temporal_order(8u);
        with_order.set_sweeper(ThresholdSweeper<FloatDP>(dp, 1e-12));
        with_order.set_step_maximum_error(ApproximateDouble(1e-7));
        ARIADNE_TESTING_EXPECT_EQUAL(with_order.minimum_spacial_order(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(with_order.maximum_spacial_order(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(with_order.minimum_temporal_order(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(with_order.maximum_temporal_order(), 8u);
        ARIADNE_TESTING_EXPECT_EQUAL(with_order.step_maximum_error(), cast_exact(ApproximateDouble(1e-7)));
        check_constant_flow(defaults);
        check_constant_flow(with_sweeper);
        check_constant_flow(with_lipschitz);
        check_constant_flow(with_order);
    }

    //! \brief Retuning one accuracy setting retains the other setting in the clone.
    Void test_partial_local_accuracy_proposals() {
        const FloatDP original_threshold(0x1p-20_x, dp), new_threshold(0x1p-24_x, dp);
        const ExactDouble new_tolerance(0x1p-25_x);
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, original_threshold);
        const TaylorPicardIntegrator picard(step_maximum_error = 1e-6, sweeper, lipschitz_tolerance = 0.5_x,
                                            minimum_temporal_order = 2, maximum_temporal_order = 8);
        const GradedTaylorPicardIntegrator graded_picard(step_maximum_error = 1e-6, order = 6,
                                                         step_sweep_threshold = 0x1p-20_x);
        const TaylorSeriesIntegrator series(sweeper, lipschitz_tolerance = 0.5_x, order = 6);
        const GradedTaylorSeriesIntegrator graded_series(step_maximum_error = 1e-6, sweeper);
        const IntegratorBase* solvers[] = {&picard, &graded_picard, &series, &graded_series};
        for (const auto* solver: solvers) {
            const auto original = solver->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(original.has_value());
            const auto check_original_tolerance = [&](const std::optional<ExactDouble>& tolerance) {
                ARIADNE_TESTING_EXPECT_EQUAL(tolerance.has_value(), original->step_maximum_error.has_value());
                if (original->step_maximum_error.has_value()) {
                    ARIADNE_TESTING_REQUIRE(tolerance.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(tolerance.value(), original->step_maximum_error.value());
                }
            };

            const auto tolerance_only = solver->with_local_accuracy({new_tolerance, std::nullopt, std::nullopt});
            const auto tolerance_settings = tolerance_only->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(tolerance_settings && tolerance_settings->step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(*tolerance_settings->step_maximum_error, new_tolerance);
            ARIADNE_TESTING_PROVE(tolerance_settings->sweeper.raw_const_pointer() == original->sweeper.raw_const_pointer());

            const auto threshold_only = solver->with_local_accuracy({std::nullopt, new_threshold, std::nullopt});
            const auto threshold_settings = threshold_only->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(threshold_settings.has_value());
            check_original_tolerance(threshold_settings->step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(threshold_settings->sweeper.absolute_sweep_threshold().value(), new_threshold);

            const auto current = solver->local_accuracy_settings().value();
            check_original_tolerance(current.step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(current.sweeper.absolute_sweep_threshold().value(), original_threshold);
        }
    }

    Void test_common_bounder_and_factory_interfaces() {
        TaylorSeriesIntegrator integrator(step_maximum_error = 1e-6, order = 6);
        EulerBounder bounder;
        integrator.set_bounder(bounder);
        std::ostringstream text;
        text << integrator.bounder();
        ARIADNE_TESTING_EXPECT_EQUAL(text.str(), "EulerBounder");
        ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(ThresholdSweeper<FloatDP>(dp, 1e-12)));
        integrator.set_function_factory(factory);
        ExactBoxType domain = {
            {-0.125_x, 0.125_x}
        };
        ExactBoxType parameters = {
            {-0.125_x, 0.125_x}
        };
        auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        auto a = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction parameterised = EffectiveVectorMultivariateFunction({x + a});
        auto xp = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        ValidatedVectorMultivariateFunction timed = EffectiveVectorMultivariateFunction({xp + t + p});
        StepSizeType h(0.03125_x);
        auto first = integrator.flow_bounds(parameterised, domain, parameters, suggest(h));
        auto second = integrator.flow_bounds(timed, domain, StepSizeType(0), parameters, suggest(h));
        for (const auto& result_bounds: {first, second}) {
            ARIADNE_TESTING_EXPECT_LESS_EQUAL(result_bounds.first, h);
            ARIADNE_TESTING_PROVE(definitely(is_bounded(result_bounds.second)));
        }
        auto zero = EffectiveScalarMultivariateFunction::constant(1u, 0);
        ValidatedVectorMultivariateFunction stationary = EffectiveVectorMultivariateFunction({zero});
        const SingleFlowIntegratorBase& interface = integrator;
        auto automatic = interface.flow_step(stationary, domain);
        ARIADNE_TESTING_EXPECT_EQUAL(automatic.argument_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(automatic.domain()[1u].upper_bound(), 1.0_x);
        check_constant_flow(integrator);
    }

    Void test_partial_flow_payload_and_flow_tube_printing() {
        TaylorPicardIntegrator integrator(step_maximum_error = 1e-6);
        ExactBoxType domain = {
            {-0.125_x, 0.125_x}
        };
        auto zero = EffectiveScalarMultivariateFunction::constant(1u, 0);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({zero});
        StepSizeType h(0.03125_x);
        auto flow = integrator.flow_step(field, domain, suggest(h));
        FlowBoundsException unavailable("bounds unavailable");
        ARIADNE_TESTING_EXPECT_EQUAL(std::string(unavailable.what()), "bounds unavailable");
        IncompleteFlowException partial("partial flow", flow);
        IncompleteFlowException copied(partial);
        ARIADNE_TESTING_EXPECT_EQUAL(std::string(copied.what()), "partial flow");
        ARIADNE_TESTING_EXPECT_EQUAL(copied.computed_model().argument_size(), flow.argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(copied.computed_model().result_size(), flow.result_size());
        ARIADNE_TESTING_EXPECT_LESS(norm(copied.computed_model() - flow), 1e-6_pr);
        FlowModelType tube;
        std::ostringstream empty;
        empty << tube;
        ARIADNE_TESTING_EXPECT_EQUAL(empty.str(), "[  ]");
        tube.append(flow);
        tube.append(flow);
        std::ostringstream two_steps;
        two_steps << tube;
        ARIADNE_TESTING_PROVE(two_steps.str().find(",\n") != std::string::npos);
    }

    Void test_flow_dimension_contracts() {
        auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        auto extra = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({x});
        ValidatedVectorMultivariateFunction wrong_result = EffectiveVectorMultivariateFunction({x, x});
        ValidatedVectorMultivariateFunction wrong_arguments = EffectiveVectorMultivariateFunction({extra});
        ExactBoxType domain = {
            {-0.125_x, 0.125_x}
        };
        UpperBoxType bound = {
            {-1.0_x, 1.0_x}
        };
        StepSizeType h(0.03125_x);
        Interval<StepSizeType> time(0, h);
        std::vector<std::unique_ptr<SingleFlowIntegratorBase>> integrators;
        integrators.push_back(std::make_unique<TaylorPicardIntegrator>(step_maximum_error = 1e-6));
        integrators.push_back(std::make_unique<GradedTaylorPicardIntegrator>(step_maximum_error = 1e-6, order = 4));
        integrators.push_back(std::make_unique<TaylorSeriesIntegrator>(step_maximum_error = 1e-6, order = 4));
        integrators.push_back(std::make_unique<GradedTaylorSeriesIntegrator>(step_maximum_error = 1e-6));
        integrators.push_back(std::make_unique<AffineIntegrator>(SpacialOrder(1), TemporalOrder(4)));
        for (const auto& integrator: integrators) {
            ARIADNE_TESTING_NOTE(*integrator << " dimension contracts");
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator->flow_step(wrong_result, domain, h, bound));
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator->flow_step(wrong_arguments, domain, h, bound));
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator->flow_step(wrong_result, domain, time, ExactBoxType(), bound));
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrator->flow_step(wrong_arguments, domain, time, ExactBoxType(), bound));
        }
        auto t = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        ValidatedVectorMultivariateFunction timed = EffectiveVectorMultivariateFunction({t});
        UpperBoxType wrong_bound(0u);
        for (SizeType i = 0u; i < integrators.size(); ++i) {
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrators[i]->flow_step(field, domain, h, wrong_bound));
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, integrators[i]->flow_step(timed, domain, time, ExactBoxType(), wrong_bound));
        }
        TaylorSeriesBounderIntegrator bounder(step_maximum_error = 1e-6, order = 4);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, bounder.flow_step(wrong_result, domain, suggest(h)));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, bounder.flow_step(wrong_arguments, domain, suggest(h)));
    }

    Void test_stationary_point_flow() {
        auto zero = EffectiveScalarMultivariateFunction::constant(1u, 0);
        ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction({zero});
        TaylorSeriesIntegrator integrator(step_maximum_error = 1e-6, order = 2);
        ExactBoxType domain = {
            {0.0_x, 0.0_x}
        };
        UpperBoxType bound = {
            {0.0_x, 0.0_x}
        };
        StepSizeType h(0.125_x);
        auto flow = integrator.flow_step(field, domain, h, bound);
        auto value = flow(Vector<FloatDPBounds>({FloatDPBounds(0, dp), FloatDPBounds(h, dp)}));
        ARIADNE_TESTING_PROVE(refines(FloatDPBounds(0, dp), value[0u]));
        ARIADNE_TESTING_EXPECT_LESS_EQUAL(flow.error(), 1e-6_pr);
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_integrator_configuration");
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_reconditioning_strategy_selection);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_interface_default_capabilities);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_reconditioning_parameter_plan);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_adaptive_reconditioning_policy);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_symbolic_reconditioning_policy);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_enclosure_reconditioning_policy);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_picard_configuration);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_graded_picard_configuration);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_series_configuration);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_graded_series_constructors_and_configuration);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_partial_local_accuracy_proposals);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_common_bounder_and_factory_interfaces);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_partial_flow_payload_and_flow_tube_printing);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_flow_dimension_contracts);
    ARIADNE_TESTING_ADD_TEST(TestIntegratorConfiguration, test_stationary_point_flow);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
