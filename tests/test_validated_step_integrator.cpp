/***************************************************************************
 *            test_validated_step_integrator.cpp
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

/** @file test_validated_step_integrator.cpp
 *  @brief Exercise one polymorphic integration interface with distinct fields.
 */

// Check that the standalone history header supplies its own type definitions.
#include <memory>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "../src/affine_step_profile.hpp"
#include "../src/directional_flow.hpp"
#include "function/symbolic_function.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/flow_composition_profile.hpp"
// Compile the shared step contract through the public module entry point.
#include "logging/test_runner.hpp"

#include "ariadne-integration.hpp"
#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

// Borrowed polymorphic objects must be named lvalues. Ordinary function
// handles, including implicit Effective -> Validated conversions, are owned.
static_assert(std::is_constructible_v<ValidatedIntegrationRequest,
                                      const ValidatedInputFieldBoxAdapterDP&, const ExactBoxType&, const StepSizeType&, const UpperBoxType&>);
static_assert(not std::is_constructible_v<ValidatedIntegrationRequest,
                                          ValidatedInputFieldBoxAdapterDP&&, const ExactBoxType&, const StepSizeType&, const UpperBoxType&>);
static_assert(not std::is_constructible_v<ValidatedIntegrationRequest,
                                          const ValidatedInputFieldBoxAdapterDP&&, const ValidatedIntegrationStep&, const StepSizeType&, const UpperBoxType&>);
static_assert(not std::is_constructible_v<ValidatedIntegrationRequest,
                                          ValidatedTimedInputFieldBoxAdapterDP&&, const ExactBoxType&, const StepSizeType&, const StepSizeType&, const ExactBoxType&, const UpperBoxType&>);
static_assert(not std::is_constructible_v<ValidatedIntegrationRequest,
                                          ValidatedTimedInputFieldBoxAdapterDP&&, const ValidatedIntegrationStep&, const StepSizeType&, const UpperBoxType&>);
static_assert(std::is_abstract_v<IntegratorInterface>);
static_assert(std::is_abstract_v<IntegratorBase>);
static_assert(std::is_abstract_v<SingleFlowIntegratorBase>);
static_assert(std::is_base_of_v<IntegratorBase, TaylorSeriesIntegrator>);
static_assert(std::is_base_of_v<IntegratorBase, ExponentialSeriesIntegrator>);
static_assert(std::is_base_of_v<IntegratorBase, PosteriorTaylorIntegrator>);
static_assert(std::is_base_of_v<IntegratorBase, TaylorMultifunctionIntegrator>);
static_assert(std::is_base_of_v<IntegratorBase, SelectedParametricMultifunctionIntegrator>);
static_assert(not std::is_base_of_v<SingleFlowIntegratorBase, ExponentialSeriesIntegrator>);
static_assert(not std::is_base_of_v<SingleFlowIntegratorBase, PosteriorTaylorIntegrator>);
static_assert(std::is_base_of_v<IntegratorInterface, TaylorSeriesIntegrator>);
static_assert(std::is_base_of_v<IntegratorInterface, ExponentialSeriesIntegrator>);
static_assert(std::is_base_of_v<IntegratorInterface, PosteriorTaylorIntegrator>);
static_assert(std::is_base_of_v<IntegratorInterface, TaylorMultifunctionIntegrator>);
static_assert(std::is_base_of_v<IntegratorInterface, SelectedParametricMultifunctionIntegrator>);

// Exercise both sides of the legacy suggestion contract deterministically.
class ControlledStepIntegrator : public TaylorPicardIntegrator {
    StepSizeType _factor;

  public:
    mutable SizeType calls = 0u;
    explicit ControlledStepIntegrator(const StepSizeType& factor)
        : TaylorPicardIntegrator(StepMaximumError(1e-6)), _factor(factor) {}
    using TaylorPicardIntegrator::flow_step;
    FlowStepModelType flow_step(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& domain, const Suggestion<StepSizeType>& suggestion) const override {
        ++calls;
        if (_factor == StepSizeType(0u)) {
            throw FlowTimeStepException("Selected solver failed");
        }
        return TaylorPicardIntegrator::flow_step(field, domain,
                                                 static_cast<const StepSizeType&>(suggestion) * _factor,
                                                 UpperBoxType({
                                                     {-4.0_x, 4.0_x}
        }));
    }
};

// Force one timed native rejection without changing the certified accepted flow.
class ControlledTimedStepIntegrator : public TaylorPicardIntegrator {
  public:
    ControlledTimedStepIntegrator() : TaylorPicardIntegrator(StepMaximumError(1e-6)) {}
    ControlledTimedStepIntegrator* clone() const override { return new ControlledTimedStepIntegrator(*this); }
    using TaylorPicardIntegrator::flow_step;
    FlowStepModelType flow_step(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& domain, const Interval<StepSizeType>& time,
                                const ExactBoxType& parameters, const UpperBoxType& bound) const override {
        if (time.upper_bound() - time.lower_bound() > StepSizeType(0.0625_x)) {
            throw FlowTimeStepException("Controlled timed rejection");
        }
        return TaylorPicardIntegrator::flow_step(field, domain, time, parameters, bound);
    }
};

// A box-only solver: directional continuation attaches nothing without structured maps.
class BoxOnlyIntegrator final : public IntegratorBase {
  public:
    BoxOnlyIntegrator() : IntegratorBase() {}
    BoxOnlyIntegrator* clone() const override { return new BoxOnlyIntegrator(*this); }

  private:
    OutputStream& _write(OutputStream& os) const override { return os; }

  protected:
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
        const SizeType n = request.initial().dimension();
        return ValidatedIntegrationStep(request.time_step(),
                                        UpperBoxType(n, [](SizeType) { return UpperIntervalType(0, 1); }),
                                        UpperBoxType(n, [](SizeType) { return UpperIntervalType(0, 1); }));
    }
};

// Return alternative time slabs of one certified flow through the normal step entry point.
class OverlappingFlowIntegrator : public TaylorPicardIntegrator {
  public:
    OverlappingFlowIntegrator() : TaylorPicardIntegrator(StepMaximumError(1e-6)) {}
    OverlappingFlowIntegrator* clone() const override { return new OverlappingFlowIntegrator(*this); }

  protected:
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
        const auto full = TaylorPicardIntegrator::_unconditioned_step(request);
        const auto time_index = full.reach_time_index().value();
        const auto& reach = full.reach_models().front();
        const auto duration = full.time_step();
        const auto origin = full.initial_time() - full.reach_time_offset();
        const auto quarter = hlf(hlf(duration));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        auto tube = full.reach();
        for (const auto& interval: {IntervalDomainType(origin, origin + duration - quarter),
                                    IntervalDomainType(origin + quarter, origin + duration)}) {
            auto domain = reach.domain();
            domain[time_index] = interval;
            auto slab = restriction(reach, domain);
            tube = hull(tube, UpperBoxType(slab.range()));
            reaches.append(std::move(slab));
        }
        return ValidatedIntegrationStep(duration, tube, full.evolve(), {}, std::move(reaches),
                                        full.evolve_model(), full.initial_time(), time_index,
                                        full.has_explicit_time(), full.constant_parameter_domain(), full.reach_time_offset());
    }
};

// Re-express a certified first-order inclusion on two overlapping time
// slabs. The second uses two independent mean velocities whose average
// spans the same original velocity interval. Keep the native endpoint.
class HeterogeneousInclusionIntegrator : public TaylorMultifunctionIntegrator {
  public:
    HeterogeneousInclusionIntegrator* clone() const override { return new HeterogeneousInclusionIntegrator(*this); }

  protected:
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
        TaylorMultifunctionIntegrator native;
        native.set_function_factory(this->function_factory());
        const auto full = native.step(request);
        const auto time = full.reach_time_index().value();
        const auto& reach = full.reach_models().front();
        const auto origin = full.initial_time() - full.reach_time_offset();
        const auto h = full.time_step(), quarter = hlf(hlf(h));
        auto first_domain = reach.domain();
        first_domain[time] = IntervalDomainType(origin, origin + h - quarter);
        auto second_domain = reach.domain();
        second_domain[time] = IntervalDomainType(origin + quarter, origin + h);
        const auto first = restriction(reach, first_domain);
        const auto second = restriction(reach, second_domain);
        const SizeType velocity = second.argument_size() - 1u;
        const auto domain = product(second_domain, BoxDomainType(1u, second_domain[velocity]));
        const auto& factory = this->function_factory();
        auto arguments = factory.create_projection(domain, range(0u, second.argument_size()));
        arguments.set(velocity, (arguments.get(velocity) +
                                 factory.create_coordinate(domain, velocity + 1u)) *
                                    FloatDPBounds(0.5_x, dp));
        const ValidatedVectorMultivariateFunctionPatch alternative(compose(second, arguments));
        const auto tube = hull(hull(full.reach(), UpperBoxType(first.range())), UpperBoxType(alternative.range()));
        return ValidatedIntegrationStep(h, tube, full.evolve(), {}, {first, alternative},
                                        full.evolve_model(), full.initial_time(), time,
                                        full.has_explicit_time(), full.constant_parameter_domain(), full.reach_time_offset());
    }
};

class TestValidatedStepIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Retain shortened steps, grow after success, and respect exact caps.
    Void test_adaptive_step_proposal() {
        const StepSizeType cap(1u), remaining(2u), small(0.125_x);
        AdaptiveStepProposal history(cap, 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(history.propose(remaining), cap);
        history.accept(cap, small);
        ARIADNE_TESTING_EXPECT_EQUAL(history.propose(remaining), small);
        for (unsigned i = 0u; i != 3u; ++i) {
            history.accept(small, small);
            ARIADNE_TESTING_EXPECT_EQUAL(history.propose(remaining), small);
        }
        history.accept(small, small);
        const StepSizeType larger(0.25_x);
        ARIADNE_TESTING_EXPECT_EQUAL(history.propose(remaining), larger);
        history.accept(larger, small);
        history.accept(small, small);
        ARIADNE_TESTING_EXPECT_EQUAL(history.propose(remaining), small);
        const StepSizeType tail = StepSizeType(1, 70u);
        ARIADNE_TESTING_EXPECT_EQUAL(history.propose(tail), tail);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, history.accept(small, larger));
        ARIADNE_TESTING_EXPECT_EQUAL(history.propose(remaining), small);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, history.accept(larger, small));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, history.propose(StepSizeType(0u)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, AdaptiveStepProposal(cap, 0u));
        AdaptiveStepProposal fresh(cap, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fresh.propose(remaining), cap);
        fresh.accept(cap, cap);
        ARIADNE_TESTING_EXPECT_EQUAL(fresh.propose(remaining), cap);
    }

    //! \brief Request accessors reject inconsistent or absent conditioning data.
    Void test_request_contract_violations() {
        const ValidatedVectorMultivariateFunction field = {ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const StepSizeType maximum(0.125_x), origin(2u);
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        auto request = ValidatedIntegrationRequest(field, initial, maximum, bound, origin);
        // An affine local bound must match the state dimension and be a finite nonempty box.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      request.set_affine_local_bound(UpperBoxType({
                                          {-1, 1},
                                          {-1, 1}
        })));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      request.set_affine_local_bound(UpperBoxType(0u)));
        // Without external conditioning there is no clock or parameter map.
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, request.initial_clock());
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, request.parameter_mapping());
        // A box-only request has no initial mapping.
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, request.initial_mapping());
        // A bounding box with the wrong dimension is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationRequest(field, initial, maximum,
                                                                  UpperBoxType({
                                                                      {-1, 1},
                                                                      {-1, 1}
        }),
                                                                  origin));
        // A timed request whose field arity mismatches the chart is rejected.
        const EffectiveVectorMultivariateFunction wide = {EffectiveScalarMultivariateFunction::coordinate(3u, 0u)};
        ControlledStepIntegrator native(StepSizeType(0.5_x));
        const IntegratorInterface& adapter = native;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      adapter.step(ValidatedIntegrationRequest(wide, initial, StepSizeType(0u),
                                                                               maximum, ExactBoxType(0u), bound)));
    }

    //! \brief Continuation mappings must carry the trajectory-constant parameter axes, and a physical state.
    Void test_request_continuation_parameter_domain() {
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const EffectiveVectorMultivariateFunction field = {EffectiveScalarMultivariateFunction::coordinate(3u, 0u)};
        const BoxDomainType state_chart{
            {-1, 1}
        };
        // The mapping carries state and parameter axes, but its parameter
        // domain differs from the request's trajectory-constant parameters.
        const auto chart = product(state_chart, BoxDomainType({
                                                    {0, 1}
        }));
        const P carried = P::projection(chart, range(0u, 1u), TrivialSweeper<FloatDP>(dp));
        const ExactBoxType parameters{
            {2, 3}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationRequest(field, ValidatedVectorMultivariateFunctionPatch(carried),
                                                                  StepSizeType(0u), suggest(StepSizeType(0.125_x)), parameters));
        // A mapping with no physical state is rejected.
        const P empty = P::projection(state_chart, range(0u, 0u), TrivialSweeper<FloatDP>(dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationRequest(field, ValidatedVectorMultivariateFunctionPatch(empty),
                                                                  suggest(StepSizeType(0.125_x))));
    }

    //! \brief Ordinary flow composition rejects a box-only local step.
    Void test_flow_composition_contract_violations() {
        const ValidatedVectorMultivariateFunction field = {EffectiveScalarMultivariateFunction::constant(1u, 1u)};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const StepSizeType h(0.125_x);
        ControlledStepIntegrator native(StepSizeType(0.5_x));
        const IntegratorInterface& adapter = native;
        const auto first = adapter.step(ValidatedIntegrationRequest(field, initial, suggest(h)));
        ARIADNE_TESTING_REQUIRE(first.has_evolve_model());
        const ValidatedIntegrationStep box_only(h, UpperBoxType(initial), UpperBoxType(initial));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      compose_validated_flow_step(box_only, first.evolve_model()));
    }

    //! \brief An installed profile measures the timed composition stages of a continuation.
    Void test_composition_profile_measurement() {
        const ValidatedVectorMultivariateFunction field = {ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const StepSizeType maximum(0.125_x), origin(2u);
        ControlledStepIntegrator native(StepSizeType(0.5_x));
        const IntegratorInterface& adapter = native;
        const auto first = adapter.step(ValidatedIntegrationRequest(field, initial, suggest(maximum), origin));
        ARIADNE_TESTING_REQUIRE(first.has_evolve_model() && first.has_reach_models());
        // The first local flow is not valid on its own translated endpoint.
        ARIADNE_TESTING_EXPECT_THROWS(DomainException,
            compose_validated_flow_step(first, first.evolve_model()));
        const auto next_domain = cast_exact_box(UpperBoxType(first.evolve_model().range()));
        const auto local = adapter.step(ValidatedIntegrationRequest(
            field, next_domain, suggest(maximum), first.final_time()));
        FlowCompositionProfile profile;
        {
            const ScopedFlowCompositionProfile scope(&profile);
            const auto second = compose_validated_flow_step(local, first.evolve_model());
            ARIADNE_TESTING_PROVE(second.time_step() == first.time_step());
        }
        ARIADNE_TESTING_PROVE(profile.reach.calls > 0u);
        ARIADNE_TESTING_PROVE(profile.endpoint.calls > 0u);
        ARIADNE_TESTING_PROVE(!profile.shapes.empty());
    }

    Void test_maximum_duration_and_correlated_continuation() {
        const ValidatedVectorMultivariateFunction field = {ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const StepSizeType maximum(0.125_x), origin(2u);
        for (const StepSizeType& factor: {StepSizeType(0.5_x), StepSizeType(2u)}) {
            ControlledStepIntegrator native(factor);
            const IntegratorInterface& adapter = native;
            const ValidatedIntegrationRequest request(field, initial, suggest(maximum), origin);
            ARIADNE_TESTING_PROVE(request.step_size_is_maximum());
            ARIADNE_TESTING_PROVE(!request.has_bounding_box());
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, request.bounding_box());
            const auto first = adapter.step(request);
            const StepSizeType actual = min(maximum, maximum * factor);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), actual);
            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), origin);
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_offset(), origin);
            const auto second = adapter.step(ValidatedIntegrationRequest(field, first, suggest(maximum)));
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), actual);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), initial);
            const Vector<FloatDPBounds> point({FloatDPBounds(0, dp)});
            ARIADNE_TESTING_PROVE(refines(FloatDPBounds(2 * actual, dp), second.evolve_model()(point)[0u]));
            ARIADNE_TESTING_EXPECT_EQUAL(native.calls, 2u);
        }
    }

    Void test_directional_interval_continuation() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction conservative = {-x, x};
        const EffectiveVectorMultivariateFunction drifting = {-x, x + 1};
        const EffectiveVectorMultivariateFunction full_rank = {-x, -y};
        const ExactBoxType initial{
            {1.0_x, 1.125_x},
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-2.0_x, 2.0_x},
            {-2.0_x, 2.0_x}
        };
        const StepSizeType h(0.125_x), start(2u);
        TaylorSeriesIntegrator native(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& solver = native;
        const ValidatedIntegrationRequest request(conservative, initial, h, bound, start);

        const auto ordinary = solver.step(request);
        ARIADNE_TESTING_PROVE(ordinary.directional_continuations().empty());
        native.set_dynamic_directional_continuation(true);
        const auto first = solver.step(request);
        const auto& first_directional_rows = first.directional_continuations();
        ARIADNE_TESTING_PROVE(first_directional_rows.size() <= 1u);
        const auto* first_directional = first_directional_rows.empty() ? nullptr : &first_directional_rows.front();
        ARIADNE_TESTING_PROVE(first_directional != nullptr);
        if (first_directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(!first.has_affine_continuation());
        ARIADNE_TESTING_PROVE(cast_exact_box(first.reach()) == cast_exact_box(ordinary.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(first.evolve()) == cast_exact_box(ordinary.evolve()));
        ARIADNE_TESTING_PROVE(first_directional->direction[0u][0u] == X(1u, dp));
        ARIADNE_TESTING_PROVE(first_directional->direction[0u][1u] == X(1u, dp));

        const Vector<X> point({X(1u, dp), X(0u, dp)});
        const auto physical = first.evolve_model()(point);
        const auto independent_sum = physical[0u] + physical[1u];
        ARIADNE_TESTING_PROVE(independent_sum.lower_raw() < FloatDP(1u, dp));
        ARIADNE_TESTING_PROVE(independent_sum.upper_raw() > FloatDP(1u, dp));
        const auto mass = first_directional->evolve_model(point);
        ARIADNE_TESTING_PROVE(refines(X(1u, dp), mass));
        ARIADNE_TESTING_PROVE(mass.lower_raw() > independent_sum.lower_raw());
        ARIADNE_TESTING_PROVE(mass.upper_raw() < independent_sum.upper_raw());

        // Pass the first result through a clone. Its separately certified
        // scalar endpoint must survive even when the next field has drift.
        std::unique_ptr<IntegratorBase> continued(native.clone());
        ARIADNE_TESTING_PROVE(continued->directional_continuation_enabled());
        const auto second = continued->step(ValidatedIntegrationRequest(drifting, first, h, bound));
        const auto& second_directional_rows = second.directional_continuations();
        ARIADNE_TESTING_PROVE(second_directional_rows.size() <= 1u);
        const auto* second_directional = second_directional_rows.empty() ? nullptr : &second_directional_rows.front();
        ARIADNE_TESTING_PROVE(second_directional != nullptr);
        if (second_directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(!second.has_affine_continuation());
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
        ARIADNE_TESTING_PROVE(second_directional->evolve_model.domain() == initial);
        const auto final_mass = second_directional->evolve_model(point);
        const auto final_physical = second.evolve_model()(point);
        const auto final_sum = final_physical[0u] + final_physical[1u];
        ARIADNE_TESTING_PROVE(refines(X(1.125_x, dp), final_mass));
        ARIADNE_TESTING_PROVE(final_mass.lower_raw() > final_sum.lower_raw());
        ARIADNE_TESTING_PROVE(final_mass.upper_raw() < final_sum.upper_raw());
        const auto restarted_sum = independent_sum + X(h, dp);
        ARIADNE_TESTING_PROVE(final_mass.lower_raw() > restarted_sum.lower_raw());
        ARIADNE_TESTING_PROVE(final_mass.upper_raw() < restarted_sum.upper_raw());
        ARIADNE_TESTING_EXPECT_EQUAL(second_directional->reach_models.size(), second.reach_models().size());
        ARIADNE_TESTING_PROVE(second.reach_time_index() == 2u);
        const Vector<X> mid_point({X(1u, dp), X(0u, dp),
                                   X(second.initial_time() + hlf(h) - second.reach_time_offset(), dp)});
        const auto middle_mass = second_directional->reach_models.front()(mid_point);
        ARIADNE_TESTING_PROVE(middle_mass.lower_raw() <= FloatDP(1.0625_x, dp));
        ARIADNE_TESTING_PROVE(middle_mass.upper_raw() >= FloatDP(1.0625_x, dp));

        const auto fallback = continued->step(ValidatedIntegrationRequest(full_rank, initial, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(fallback.time_step(), h);
        ARIADNE_TESTING_PROVE(fallback.has_evolve_model());
        ARIADNE_TESTING_PROVE(fallback.directional_continuations().empty());
    }

    //! \brief Equation and inclusion solvers reject mismatched field kinds.
    Void test_step_field_kind_contracts() {
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        BoxDomainType mf_domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using VectorModel = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        const VectorModel model({Scalar::coordinate(mf_domain, 0u, sweeper)});
        const ValidatedIntervalTaylorBoxMultifunctionDP multifunction(model);
        // An equation solver rejects a multifunction field.
        TaylorSeriesIntegrator equation_solver(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& eq = equation_solver;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      eq.step(ValidatedIntegrationRequest(std::cref(multifunction), initial,
                                                                          StepSizeType(0.125_x), bound)));
        // An inclusion solver rejects a single-valued equation field.
        TaylorMultifunctionIntegrator inclusion_solver;
        const IntegratorInterface& inc = inclusion_solver;
        const EffectiveVectorMultivariateFunction field = {EffectiveScalarMultivariateFunction::constant(1u, 1u)};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      inc.step(ValidatedIntegrationRequest(field, initial, StepSizeType(0.125_x), bound)));
        // A continuation endpoint outside the supplied bound is rejected.
        const StepSizeType maximum(0.125_x);
        ControlledStepIntegrator native2(StepSizeType(0.5_x));
        const IntegratorInterface& adapter2 = native2;
        const auto first = adapter2.step(ValidatedIntegrationRequest(field, initial, suggest(maximum)));
        const UpperBoxType narrow_bound{
            {-0.0625_x, 0.125_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      adapter2.step(ValidatedIntegrationRequest(field, first, maximum, narrow_bound)));
        // The symbolic remainder policy also rejects a multifunction field.
        equation_solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      eq.step(ValidatedIntegrationRequest(std::cref(multifunction), initial,
                                                                          StepSizeType(0.125_x), bound)));
    }

    //! \brief Malformed explicit directional rows are rejected.
    Void test_directional_row_contract_violations() {
        using X = FloatDPBounds;
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.set_directional_directions(Matrix<X>(0u, 1u, X(1u, dp))));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.set_directional_directions(Matrix<X>(1u, 0u, X(1u, dp))));
        const Matrix<X> nonfinite(1u, 1u, X(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.set_directional_directions(nonfinite));
        const Matrix<X> wide_entry(1u, 1u, X(FloatDP(0.5_x, dp), FloatDP(0.75_x, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.set_directional_directions(wide_entry));
        const Matrix<X> zero_row(1u, 2u, X(0u, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.set_directional_directions(zero_row));
    }

    Void test_explicit_directional_rows() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction full_rank = {-x, -y};
        const EffectiveVectorMultivariateFunction conservative = {-x, x};
        const ExactBoxType initial{
            {1.0_x, 1.125_x},
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-2.0_x, 2.0_x},
            {-2.0_x, 2.0_x}
        };
        const StepSizeType h(0.125_x);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        Matrix<X> directions(3u, 2u, X(0u, dp));
        directions[0u][0u] = X(1u, dp);
        directions[1u][1u] = X(1u, dp);
        directions[2u][0u] = X(1u, dp); // duplicate
        solver.set_directional_directions(directions);
        ARIADNE_TESTING_PROVE(solver.directional_continuation_enabled());
        ARIADNE_TESTING_PROVE(!solver.dynamic_directional_continuation_enabled());
        const auto first = solver.step(ValidatedIntegrationRequest(full_rank, initial, h, bound));
        const auto& rows = first.directional_continuations();
        ARIADNE_TESTING_EXPECT_EQUAL(rows.size(), 2u);
        if (rows.size() != 2u) {
            return;
        }
        const Vector<X> point({X(1u, dp), X(0u, dp)});
        const auto expected = exp(X(-0.125_x, dp));
        ARIADNE_TESTING_PROVE(refines(expected, rows[0u].evolve_model(point)));
        ARIADNE_TESTING_PROVE(refines(X(0u, dp), rows[1u].evolve_model(point)));
        for (const auto& row: rows) {
            ARIADNE_TESTING_PROVE(!row.dynamically_selected);
            ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models.size(), first.reach_models().size());
            ARIADNE_TESTING_PROVE(row.evolve_model.domain() == first.evolve_model().domain());
        }
        // Reorder the rows on a continuation. A scalar endpoint cannot
        // be reused for a different physical observable.
        Matrix<X> reordered(2u, 2u, X(0u, dp));
        reordered[0u][1u] = X(1u, dp);
        reordered[1u][0u] = X(1u, dp);
        solver.set_directional_directions(reordered);
        const auto second = solver.step(ValidatedIntegrationRequest(full_rank, first, h, bound));
        const auto& next = second.directional_continuations();
        ARIADNE_TESTING_EXPECT_EQUAL(next.size(), 2u);
        if (next.size() != 2u) {
            return;
        }
        ARIADNE_TESTING_PROVE(refines(X(0u, dp), next[0u].evolve_model(point)));
        ARIADNE_TESTING_PROVE(refines(exp(X(-0.25_x, dp)), next[1u].evolve_model(point)));

        solver.set_dynamic_directional_continuation(true);
        Matrix<X> combined(2u, 2u, X(1u, dp));
        combined[1u][1u] = X(0u, dp);
        solver.set_directional_directions(combined);
        const auto both = solver.step(ValidatedIntegrationRequest(conservative, initial, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(both.directional_continuations().size(), 2u);
        if (both.directional_continuations().size() == 2u) {
            ARIADNE_TESTING_PROVE(both.directional_continuations()[0u].dynamically_selected);
            ARIADNE_TESTING_PROVE(refines(X(1u, dp), both.directional_continuations()[0u].evolve_model(point)));
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.set_directional_directions(Matrix<X>(1u, 2u, X(0u, dp))));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.set_directional_directions(Matrix<X>(1u, 2u, X(0.0_x, 1.0_x, dp))));
        solver.set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step(ValidatedIntegrationRequest(full_rank, initial, h, bound)));
        solver.clear_directional_directions();
        solver.set_dynamic_directional_continuation(false);
        ARIADNE_TESTING_PROVE(!solver.directional_continuation_enabled());
    }

    Void test_directional_qr_continuation() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction conservative = {-x, x};
        const EffectiveVectorMultivariateFunction drifting = {-x, x + 1};
        const ExactBoxType initial{
            {1.0_x, 1.125_x},
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-2.0_x, 2.0_x},
            {-2.0_x, 2.0_x}
        };
        const StepSizeType h(0.125_x), start(2u);
        TaylorSeriesIntegrator native(step_maximum_error = 1e-6, order = 8);
        native.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
        const IntegratorInterface& solver = native;
        const ValidatedIntegrationRequest request(conservative, initial, h, bound, start);
        const auto qr_only = solver.step(request);
        ARIADNE_TESTING_PROVE(qr_only.directional_continuations().empty());

        native.set_dynamic_directional_continuation(true);
        const auto first = solver.step(request);
        const auto& first_directional_rows = first.directional_continuations();
        ARIADNE_TESTING_PROVE(first_directional_rows.size() <= 1u);
        const auto* first_directional = first_directional_rows.empty() ? nullptr : &first_directional_rows.front();
        ARIADNE_TESTING_PROVE(first.has_affine_continuation());
        ARIADNE_TESTING_PROVE(first_directional != nullptr);
        ARIADNE_TESTING_PROVE(cast_exact_box(first.reach()) == cast_exact_box(qr_only.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(first.evolve()) == cast_exact_box(qr_only.evolve()));
        if (first_directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(first_directional->direction[0u][0u] == X(1u, dp));
        ARIADNE_TESTING_PROVE(first_directional->direction[0u][1u] == X(1u, dp));

        const auto second = solver.step(ValidatedIntegrationRequest(drifting, first, h, bound));
        const auto& directional_rows = second.directional_continuations();
        ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
        const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
        ARIADNE_TESTING_PROVE(second.has_affine_continuation());
        ARIADNE_TESTING_PROVE(directional != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
        if (directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(directional->evolve_model.domain() == second.evolve_model().domain());
        ARIADNE_TESTING_PROVE(directional->evolve_model.domain() == initial);
        ARIADNE_TESTING_EXPECT_EQUAL(directional->reach_models.size(), second.reach_models().size());
        ARIADNE_TESTING_PROVE(directional->reach_models.front().domain() == second.reach_models().front().domain());
        const Vector<X> point({X(1u, dp), X(0u, dp)});
        const auto mass = directional->evolve_model(point);
        const auto physical = second.evolve_model()(point);
        const auto boxed_mass = physical[0u] + physical[1u];
        ARIADNE_TESTING_PROVE(refines(X(1.125_x, dp), mass));
        ARIADNE_TESTING_PROVE(mass.lower_raw() > boxed_mass.lower_raw());
        ARIADNE_TESTING_PROVE(mass.upper_raw() < boxed_mass.upper_raw());
        const Vector<X> mid_point({X(1u, dp), X(0u, dp),
                                   X(second.initial_time() + hlf(h) - second.reach_time_offset(), dp)});
        ARIADNE_TESTING_PROVE(refines(X(1.0625_x, dp), directional->reach_models.front()(mid_point)));
    }

    Void test_directional_timed_equation() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction conservative = {-x + time + parameter, x - time - parameter};
        const EffectiveVectorMultivariateFunction drifting = {-x, x + time + parameter};
        const auto original_x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto original_parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction parameter_only = {-original_x, original_x + original_parameter};
        const ExactBoxType initial{
            {0.125_x,  0.25_x},
            {  0.0_x, 0.125_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType h(0.125_x), start(2u);
        const Vector<X> low({X(0.125_x, dp), X(0u, dp), X(0.25_x, dp)});
        const Vector<X> high({X(0.125_x, dp), X(0u, dp), X(0.5_x, dp)});

        for (const bool qr: {false, true}) {
            for (const bool symbolic: {false, true}) {
                TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
                if (qr) {
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                }
                if (symbolic) {
                    solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
                }
                solver.set_dynamic_directional_continuation(true);
                const auto first = solver.step(
                    ValidatedIntegrationRequest(conservative, initial, start, h, parameters, bound));
                const auto& first_directional_rows = first.directional_continuations();
                ARIADNE_TESTING_PROVE(first_directional_rows.size() <= 1u);
                const auto* first_directional = first_directional_rows.empty() ? nullptr : &first_directional_rows.front();
                ARIADNE_TESTING_PROVE(first_directional != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_index().value(), qr || symbolic ? 3u : 2u);
                if (first_directional == nullptr) {
                    continue;
                }
                ARIADNE_TESTING_PROVE(first_directional->reach_models.front().domain() == first.reach_models().front().domain());
                ARIADNE_TESTING_PROVE(first_directional->evolve_model.domain() == product(initial, parameters));
                ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp), first_directional->evolve_model(low)));

                const auto second = solver.step(ValidatedIntegrationRequest(drifting, first, h, bound));
                const auto& directional_rows = second.directional_continuations();
                ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
                const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
                ARIADNE_TESTING_PROVE(directional != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
                ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 3u);
                if (directional == nullptr) {
                    continue;
                }
                ARIADNE_TESTING_PROVE(directional->evolve_model.domain() == first.evolve_model().domain());
                ARIADNE_TESTING_PROVE(directional->reach_models.front().domain() == second.reach_models().front().domain());
                ARIADNE_TESTING_PROVE(refines(X(0.4296875_x, dp), directional->evolve_model(low)));
                ARIADNE_TESTING_PROVE(refines(X(0.4609375_x, dp), directional->evolve_model(high)));
                const Vector<X> middle({low[0u], low[1u], low[2u],
                                        X(second.initial_time() + hlf(h) - second.reach_time_offset(), dp)});
                ARIADNE_TESTING_PROVE(refines(X(0.275390625_x, dp), directional->reach_models.front()(middle)));

                const auto parameter_step = solver.step(ValidatedIntegrationRequest(parameter_only, first, h, bound));
                const auto& parameter_directional_rows = parameter_step.directional_continuations();
                ARIADNE_TESTING_PROVE(parameter_directional_rows.size() <= 1u);
                const auto* parameter_directional = parameter_directional_rows.empty() ? nullptr : &parameter_directional_rows.front();
                ARIADNE_TESTING_PROVE(parameter_directional != nullptr);
                if (parameter_directional != nullptr) {
                    ARIADNE_TESTING_PROVE(refines(X(0.15625_x, dp), parameter_directional->evolve_model(low)));
                    ARIADNE_TESTING_PROVE(refines(X(0.1875_x, dp), parameter_directional->evolve_model(high)));
                }
            }
        }
    }

    Void test_timed_attempt_profile() {
        using namespace IntegrationDetail;
        const auto time = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {time};
        const ExactBoxType initial{
            {0.125_x, 0.25_x}
        };
        const StepSizeType start(2u), maximum(0.125_x);
        const ExactBoxType parameters(0u);
        ControlledTimedStepIntegrator solver;
        AffineStepProfile profile;
        const auto request = ValidatedIntegrationRequest(field, initial, start, suggest(maximum), parameters);
        const auto first = [&] {
            const ScopedAffineStepProfile scope(&profile);
            return solver.step(request);
        }();
        const auto count = [&](AffineProfileEvent event) {
            return profile.events[static_cast<std::size_t>(event)];
        };
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), StepSizeType(0.0625_x));
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::TimedBoundCall), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::TimedBoundReduced), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::TimedClockRounded), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::TimedNativeStepRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::TimedAttemptHalved), 1u);
        const auto unprofiled = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(unprofiled.time_step(), first.time_step());
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::TimedBoundCall), 2u);

        TaylorPicardIntegrator restricted(StepMaximumError(1e-6));
        restricted.set_bounder(EulerBounder(LipschitzTolerance(0.03125_x)));
        AffineStepProfile bound_profile;
        const auto second = [&] {
            const ScopedAffineStepProfile scope(&bound_profile);
            return restricted.step(request);
        }();
        ARIADNE_TESTING_PROVE(second.time_step() > StepSizeType(0u) && second.time_step() < maximum);
        ARIADNE_TESTING_PROVE(bound_profile.events[static_cast<std::size_t>(AffineProfileEvent::TimedBoundReduced)] > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(bound_profile.events[static_cast<std::size_t>(AffineProfileEvent::TimedNativeStepRejected)], 0u);
    }

    Void test_adaptive_timed_equation_continuation() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction field = {-x, x + time + parameter};
        const ExactBoxType initial{
            {0.125_x,  0.25_x},
            {  0.0_x, 0.125_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType maximum(0.125_x), start(2u);
        const EulerBounder restrictive(LipschitzTolerance(0.0625_x));
        const auto chart = product(initial, parameters);
        const P mapping = P::projection(chart, range(0u, 2u), TrivialSweeper<FloatDP>(dp));
        const Vector<X> point({X(0.125_x, dp), X(0u, dp), X(0.25_x, dp)});
        const SymbolicRemainderPolicy policy(16u);

        for (const bool qr: {false, true}) {
            for (const bool symbolic: {false, true}) {
                TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
                solver.set_bounder(restrictive);
                if (qr) {
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                    solver.set_affine_bounder(restrictive);
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                                  solver.step(ValidatedIntegrationRequest(field, initial, start, maximum, parameters, bound)));
                }
                if (symbolic) {
                    solver.set_remainder_policy(policy);
                }
                solver.set_dynamic_directional_continuation(true);
                const auto request = symbolic
                                       ? ValidatedIntegrationRequest(field, SymbolicTaylorState::from_taylor_function(mapping, policy),
                                                                     start, suggest(maximum), parameters)
                                       : ValidatedIntegrationRequest(field, ValidatedVectorMultivariateFunctionPatch(mapping),
                                                                     start, suggest(maximum), parameters);
                ARIADNE_TESTING_PROVE(request.step_size_is_maximum() && request.has_explicit_time());
                const auto first = solver.step(request);
                ARIADNE_TESTING_PROVE(first.time_step() > StepSizeType(0u) && first.time_step() < maximum);
                ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                ARIADNE_TESTING_PROVE(first.constant_parameter_domain() == parameters);

                const auto second = solver.step(ValidatedIntegrationRequest(field, first, suggest(maximum)));
                ARIADNE_TESTING_PROVE(second.time_step() > StepSizeType(0u) && second.time_step() < maximum);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                ARIADNE_TESTING_PROVE(second.evolve_model().domain() == chart);
                ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
                const auto& directional_rows = second.directional_continuations();
                ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
                const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
                ARIADNE_TESTING_PROVE(directional != nullptr);
                if (directional != nullptr) {
                    const auto elapsed = second.final_time() - start;
                    const X mass = X(0.125_x, dp) + X(elapsed, dp) * (X(start, dp) + X(0.25_x, dp) + X(hlf(elapsed), dp));
                    ARIADNE_TESTING_PROVE(refines(mass, directional->evolve_model(point)));
                }
            }
        }

        const StepSizeType small_cap = StepSizeType(0.015625_x) + StepSizeType(1, 70u);
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-6));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-6));
        for (auto* solver: {static_cast<IntegratorBase*>(&posterior), static_cast<IntegratorBase*>(&exponential)}) {
            solver->set_dynamic_directional_continuation(true);
            const auto result = solver->step(
                ValidatedIntegrationRequest(field, initial, start, suggest(small_cap), parameters));
            ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u) && result.time_step() < small_cap);
            ARIADNE_TESTING_PROVE(result.directional_continuations().size() == 1u);
        }
    }

    Void test_directional_increment_with_time_offset() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType initial{
            {0u, 1u},
            {0u, 1u}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const StepSizeType h(0.125_x), start(2u);
        const BoxDomainType chart = product(product(initial, IntervalDomainType(0u, h)), parameters);
        const P coordinates = P::identity(chart, TrivialSweeper<FloatDP>(dp));
        const auto elapsed = coordinates.get(2u);
        const P reach = join(coordinates.get(0u) +
                                 (X(start, dp) + X(0.5_x, dp) * elapsed + coordinates.get(3u)) * elapsed,
                             coordinates.get(1u));
        const auto endpoint = partial_evaluate(reach, 2u, X(h, dp));
        const ValidatedIntegrationStep result(
            h, UpperBoxType(reach.range()), UpperBoxType(endpoint.range()), {},
            {ValidatedVectorMultivariateFunctionPatch(reach)}, ValidatedVectorMultivariateFunctionPatch(endpoint),
            start, 2u, true, parameters, start);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction field = {time + parameter, 0 * time};
        Matrix<X> direction(1u, 2u, X(0u, dp));
        direction[0u][0u] = X(1u, dp);
        const auto increment = IntegrationDetail::integrate_directional_observable(field, result, direction);
        ARIADNE_TESTING_PROVE(increment.has_value());
        if (increment) {
            ARIADNE_TESTING_PROVE(increment->endpoint.lower_raw() == FloatDP(0.28125_x, dp));
            ARIADNE_TESTING_PROVE(increment->endpoint.upper_raw() == FloatDP(0.328125_x, dp));
        }
    }

    Void test_directional_increment_with_correlated_conditioning() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const auto coordinate = P::identity(domain, TrivialSweeper<FloatDP>(dp)).get(0u);
        const auto clock = X(2u, dp) + coordinate;
        const P parameters({X(1u, dp) - coordinate});
        const auto conditioning = join(clock, parameters);
        const P initial({coordinate, -coordinate});
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction field = {0 * time, time + parameter};
        const TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto request = ValidatedIntegrationRequest::with_conditioning(
            field, ValidatedVectorMultivariateFunctionPatch(initial), ValidatedScalarMultivariateFunctionPatch(clock),
            ValidatedVectorMultivariateFunctionPatch(parameters), suggest(StepSizeType(0.125_x)));
        const auto result = solver.step(request);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == domain);
        const auto increments = IntegrationDetail::integrate_directional_observable(
            field, result, Matrix<X>(1u, 2u, X(1u, dp)), 5u, &conditioning);
        ARIADNE_TESTING_PROVE(increments.has_value());
        if (increments) {
            const X h(result.time_step(), dp);
            // The common coordinate cancels in clock + parameter before taking the range.
            ARIADNE_TESTING_PROVE(increments->endpoint.lower_raw() == (3 * h).lower_raw());
            ARIADNE_TESTING_PROVE(increments->endpoint.upper_raw() == ((3 + h) * h).upper_raw());
        }
    }

    Void test_directional_overlapping_increments() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const StepSizeType duration(1u), start(2u);
        const auto chart = product(initial, IntervalDomainType(0u, 1u));
        const auto coordinates = P::identity(chart, TrivialSweeper<FloatDP>(dp));
        const auto elapsed = coordinates.get(1u);
        const P full({coordinates.get(0u) + (X(start, dp) + X(0.5_x, dp) * elapsed) * elapsed});
        const auto endpoint = partial_evaluate(full, 1u, X(duration, dp));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        UpperBoxType tube(full.range());
        for (const auto& interval: {IntervalDomainType(0u, 0.75_x), IntervalDomainType(0.25_x, 1u),
                                    IntervalDomainType(0.25_x, 1u), IntervalDomainType(0.5_x, 0.5_x)}) {
            auto domain = chart;
            domain[1u] = interval;
            auto slab = restriction(full, domain);
            tube = hull(tube, UpperBoxType(slab.range()));
            reaches.append(ValidatedVectorMultivariateFunctionPatch(std::move(slab)));
        }
        const ValidatedIntegrationStep step(
            duration, tube, UpperBoxType(endpoint.range()), {},
            std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint),
            start, 1u, true, ExactBoxType(0u), start);
        const EffectiveVectorMultivariateFunction field = {EffectiveScalarMultivariateFunction::coordinate(2u, 1u)};
        const auto increments = IntegrationDetail::integrate_directional_observable(field, step, Matrix<X>(1u, 1u, X(1u, dp)));
        ARIADNE_TESTING_PROVE(increments.has_value());
        if (!increments) {
            return;
        }
        ARIADNE_TESTING_EXPECT_EQUAL(increments->tube.size(), 4u);
        ARIADNE_TESTING_PROVE(increments->endpoint.lower_raw() == FloatDP(2.1875_x, dp));
        ARIADNE_TESTING_PROVE(increments->endpoint.upper_raw() == FloatDP(2.8125_x, dp));
        ARIADNE_TESTING_PROVE(increments->tube[0u].lower_raw() == FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(increments->tube[0u].upper_raw() == FloatDP(2.0625_x, dp));
        ARIADNE_TESTING_PROVE(increments->tube[1u].lower_raw() == FloatDP(0.5_x, dp));
        ARIADNE_TESTING_PROVE(increments->tube[1u].upper_raw() == FloatDP(2.8125_x, dp));
        ARIADNE_TESTING_PROVE(increments->tube[2u].lower_raw() == increments->tube[1u].lower_raw());
        ARIADNE_TESTING_PROVE(increments->tube[2u].upper_raw() == increments->tube[1u].upper_raw());
        ARIADNE_TESTING_PROVE(increments->tube[3u].lower_raw() == FloatDP(1.0625_x, dp));
        ARIADNE_TESTING_PROVE(increments->tube[3u].upper_raw() == FloatDP(1.375_x, dp));
    }

    //! \brief Malformed slab partitions and directions yield no directional certificate.
    Void test_directional_slab_rejections() {
        using X = FloatDPBounds;
        using IntegrationDetail::DirectionalDerivativeSlab;
        // Consecutive slabs integrate exactly.
        const std::vector<DirectionalDerivativeSlab> good{
            {StepSizeType(0u), StepSizeType(1u), X(1u, dp)},
            {StepSizeType(1u), StepSizeType(2u), X(2u, dp)}
        };
        ARIADNE_TESTING_PROVE(IntegrationDetail::integrate_directional_slabs(good, StepSizeType(0u), StepSizeType(2u)).has_value());
        // A slab exceeding the finish time is rejected.
        const std::vector<DirectionalDerivativeSlab> beyond{
            {StepSizeType(0u), StepSizeType(3u), X(1u, dp)}
        };
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_slabs(beyond, StepSizeType(0u), StepSizeType(2u)).has_value());
        // A gap between slabs leaves no active certificate.
        const std::vector<DirectionalDerivativeSlab> gap{
            {StepSizeType(0u), StepSizeType(1u), X(1u, dp)},
            {StepSizeType(2u), StepSizeType(3u), X(1u, dp)}
        };
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_slabs(gap, StepSizeType(0u), StepSizeType(3u)).has_value());
        // Overlapping slabs with disjoint derivative bounds cannot be intersected.
        const std::vector<DirectionalDerivativeSlab> disjoint{
            {StepSizeType(0u), StepSizeType(2u), X(FloatDP(-1, dp))},
            {StepSizeType(1u), StepSizeType(3u),         X(1u,  dp)}
        };
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_slabs(disjoint, StepSizeType(0u), StepSizeType(3u)).has_value());
        // A nonfinite derivative overflows the consecutive integration.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const std::vector<DirectionalDerivativeSlab> huge{
            {StepSizeType(0u), StepSizeType(2u), X(FloatDP(dbl_max, dp))}
        };
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_slabs(huge, StepSizeType(0u), StepSizeType(2u)).has_value());
    }

    //! \brief Native signed slab integration and overlapping certificate intersection.
    Void test_native_mp_directional_slabs() {
        using B = FloatMPBounds;
        using Slab = IntegrationDetail::TypedDirectionalDerivativeSlab<FloatMP>;
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision),
                three(3u, precision), five(5u, precision), seven(7u, precision);
            const auto integrate = [&](const std::vector<Slab>& slabs, unsigned finish) {
                return IntegrationDetail::integrate_directional_slabs<FloatMP>(
                    slabs, StepSizeType(0u), StepSizeType(finish), precision);
            };
            const FloatMP delta(precision.bits()==53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const FloatMP shifted = add(up, one, delta);
            const std::vector<Slab> signed_slabs{
                {StepSizeType(0u), StepSizeType(1u), B(shifted)},
                {StepSizeType(1u), StepSizeType(2u), B(-one)}
            };
            const auto signed_result = integrate(signed_slabs, 2u);
            ARIADNE_TESTING_REQUIRE(signed_result.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(signed_result->endpoint.lower_raw(), delta);
            ARIADNE_TESTING_EXPECT_EQUAL(signed_result->endpoint.upper_raw(), delta);
            ARIADNE_TESTING_EXPECT_EQUAL(signed_result->maximum_derivative, shifted);
            ARIADNE_TESTING_EXPECT_EQUAL(signed_result->endpoint.lower_raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(signed_result->tube[0u].lower_raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(signed_result->tube[1u].lower_raw(), delta);

            const std::vector<Slab> overlapping{
                {StepSizeType(0u), StepSizeType(2u), B(one, two)},
                {StepSizeType(1u), StepSizeType(3u), B(two, three)},
                {StepSizeType(1u), StepSizeType(1u), B(zero)}
            };
            const auto overlap = integrate(overlapping, 3u);
            ARIADNE_TESTING_REQUIRE(overlap.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(overlap->endpoint.lower_raw(), five);
            ARIADNE_TESTING_EXPECT_EQUAL(overlap->endpoint.upper_raw(), seven);
            ARIADNE_TESTING_EXPECT_EQUAL(overlap->maximum_derivative, three);
            ARIADNE_TESTING_EXPECT_EQUAL(overlap->tube[2u].lower_raw(), one);
            ARIADNE_TESTING_EXPECT_EQUAL(overlap->tube[2u].upper_raw(), two);
            for (const auto& bound : overlap->tube) {
                ARIADNE_TESTING_EXPECT_EQUAL(bound.lower_raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(bound.upper_raw().precision(), precision);
            }
            auto disjoint = overlapping;
            disjoint[1u].derivative = B(three);
            ARIADNE_TESTING_PROVE(!integrate(disjoint, 3u).has_value());
            const std::vector<Slab> gap{
                {StepSizeType(0u), StepSizeType(1u), B(one)},
                {StepSizeType(2u), StepSizeType(3u), B(one)}
            };
            ARIADNE_TESTING_PROVE(!integrate(gap, 3u).has_value());
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            auto mismatch = overlapping;
            mismatch[2u].derivative = B(0u, other);
            ARIADNE_TESTING_PROVE(!integrate(mismatch, 3u).has_value());
        }
    }

    //! \brief Explicit polymorphic arithmetic selection and native retuning.
    Void test_explicit_native_precision_selection() {
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const ValidatedIntegrationRequest request(field, chart, suggest(StepSizeType(0.03125_x)));
        TaylorPicardIntegrator solver(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        const IntegratorInterface& interface = solver;
        const auto ordinary = interface.step_at_precision(request, IntegrationStepSelection(dp));
        const auto ordinary_precision = ordinary.native_precision();
        ARIADNE_TESTING_PROVE(std::holds_alternative<DoublePrecision>(ordinary_precision));
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.125_x, precision), threshold(0x1p-15_x, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
                precision, 4u, GradedSweepMode::Threshold, threshold);
            solver.set_native_mp_sweeper(sweeper);
            const IntegrationStepSelection selection(limit);
            const auto first = interface.step_at_precision(request, selection);
            const auto actual = first.native_precision();
            ARIADNE_TESTING_REQUIRE(std::holds_alternative<MultiplePrecision>(actual));
            ARIADNE_TESTING_EXPECT_EQUAL(std::get<MultiplePrecision>(actual), precision);
            const auto baseline = solver.native_local_accuracy_settings(limit);
            ARIADNE_TESTING_REQUIRE(baseline.absolute_sweep_threshold);
            ARIADNE_TESTING_EXPECT_EQUAL(*baseline.absolute_sweep_threshold, threshold);
            const FloatMP tighter(0x1p-16_x, precision);
            const auto trial = solver.with_native_local_accuracy(limit,
                NativeMPLocalAccuracyProposal{limit, tighter, std::nullopt});
            const auto tuned = trial.solver->native_local_accuracy_settings(trial.limit);
            ARIADNE_TESTING_REQUIRE(tuned.absolute_sweep_threshold);
            ARIADNE_TESTING_EXPECT_EQUAL(*tuned.absolute_sweep_threshold, tighter);
            const auto unchanged = solver.native_local_accuracy_settings(limit);
            ARIADNE_TESTING_REQUIRE(unchanged.absolute_sweep_threshold);
            ARIADNE_TESTING_EXPECT_EQUAL(*unchanged.absolute_sweep_threshold, threshold);
            const ValidatedIntegrationRequest next(field, first, suggest(StepSizeType(0.03125_x)));
            const auto second = trial.solver->step_at_precision(next, IntegrationStepSelection(trial.limit));
            const auto next_precision = second.native_precision();
            ARIADNE_TESTING_EXPECT_EQUAL(std::get<MultiplePrecision>(next_precision), precision);
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                interface.step_at_precision(next, IntegrationStepSelection(FloatMP(0.125_x, other))));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, interface.step(next));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.with_native_local_accuracy(limit,
                    NativeMPLocalAccuracyProposal{FloatMP(0.125_x, other), std::nullopt, std::nullopt}));
        }
    }

    //! \brief Native field projection retains correlated cancellation in ordinary and timed fields.
    Void test_native_mp_directional_field_projection() {
        using B = FloatMPBounds;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{t+p});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            TaylorPicardIntegrator solver(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            solver.set_function_factory(factory);
            const FloatMP limit(0.0009765625_x, precision);
            const B one(1u, precision), two(2u, precision), three(3u, precision);
            const auto identity = M::identity(chart, sweeper);
            const auto u = identity.get(0u);
            const FloatMP delta(precision.bits()==53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto clock = u + two + B(delta);
            const M parameters({one-u});
            const auto conditioning = join(clock, parameters);
            const auto step = solver.step_native(ValidatedIntegrationRequest::with_conditioning(
                field, ValidatedVectorMultivariateFunctionPatch(identity), ValidatedScalarMultivariateFunctionPatch(clock),
                ValidatedVectorMultivariateFunctionPatch(parameters), suggest(h)), limit);
            const Matrix<B> direction(1u, 1u, one);
            const auto increments = IntegrationDetail::integrate_directional_observable<FloatMP>(
                field, step, direction, precision, 5u, &conditioning);
            ARIADNE_TESTING_REQUIRE(increments.has_value());
            const B duration(step.time_step(), precision);
            const auto lo = (three+B(delta))*duration;
            const auto hi = (three+B(delta)+duration)*duration;
            ARIADNE_TESTING_PROVE(refines(lo, increments->endpoint));
            ARIADNE_TESTING_PROVE(refines(hi, increments->endpoint));
            ARIADNE_TESTING_EXPECT_EQUAL(increments->endpoint.lower_raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(increments->endpoint.upper_raw().precision(), precision);
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            const Matrix<B> wrong(1u, 1u, B(1u, other));
            ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_observable<FloatMP>(
                field, step, wrong, precision, 5u, &conditioning).has_value());
        }
    }

    //! \brief Steps without structured maps and degenerate directions yield no observable increments.
    //! \brief Directional continuation attaches nothing to a box-only result.
    Void test_directional_continuation_box_only() {
        const EffectiveVectorMultivariateFunction field = {EffectiveScalarMultivariateFunction::constant(1u, 1u)};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        BoxOnlyIntegrator solver;
        solver.set_dynamic_directional_continuation(true);
        const auto result = solver.step(ValidatedIntegrationRequest(field, initial, suggest(StepSizeType(0.125_x))));
        ARIADNE_TESTING_PROVE(!result.has_evolve_model());
        ARIADNE_TESTING_PROVE(result.directional_continuations().empty());
    }

    Void test_directional_observable_rejections() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const EffectiveVectorMultivariateFunction field = {EffectiveScalarMultivariateFunction::coordinate(2u, 0u)};
        // A box-only step has no structured maps.
        const ValidatedIntegrationStep box_only(StepSizeType(1u), UpperBoxType({
                                                                      {-1, 1}
        }),
                                                UpperBoxType({{-1, 1}}));
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_observable(
                                   field, box_only, Matrix<X>(1u, 1u, X(1u, dp)))
                                   .has_value());
        // Build a structured step with a native endpoint and one reach slab.
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const StepSizeType duration(1u), start(2u);
        const auto chart = product(initial, IntervalDomainType(0u, 1u));
        const auto coordinates = P::identity(chart, TrivialSweeper<FloatDP>(dp));
        const auto elapsed = coordinates.get(1u);
        const P full({coordinates.get(0u) + (X(start, dp) + X(0.5_x, dp) * elapsed) * elapsed});
        const P& endpoint = full;
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        auto domain = chart;
        domain[1u] = IntervalDomainType(0u, 1u);
        reaches.append(ValidatedVectorMultivariateFunctionPatch(restriction(full, domain)));
        const ValidatedIntegrationStep step(
            duration, UpperBoxType(full.range()), UpperBoxType(endpoint.range()), {},
            std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint),
            start, 1u, true, ExactBoxType(0u), start);
        // A zero direction is degenerate.
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_observable(
                                   field, step, Matrix<X>(1u, 1u, X(0u, dp)))
                                   .has_value());
        // A non-point direction is rejected.
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_observable(
                                   field, step, Matrix<X>(1u, 1u, X(0.5_x, 1.0_x, dp)))
                                   .has_value());
        // A direction with the wrong width is rejected.
        ARIADNE_TESTING_PROVE(!IntegrationDetail::integrate_directional_observable(
                                   field, step, Matrix<X>(1u, 2u, X(1u, dp)))
                                   .has_value());
    }

    Void test_directional_overlapping_slabs_in_common_step() {
        using X = FloatDPBounds;
        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1, 1}
        };
        const StepSizeType h(0.125_x), start(2u);
        OverlappingFlowIntegrator solver;
        solver.set_dynamic_directional_continuation(true);
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        const auto& directional_rows = second.directional_continuations();
        ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
        const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
        ARIADNE_TESTING_PROVE(first.directional_continuations().size() == 1u);
        ARIADNE_TESTING_PROVE(directional != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        if (directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_EXPECT_EQUAL(directional->reach_models.size(), 2u);
        ARIADNE_TESTING_PROVE(directional->reach_models[0u].domain() == second.reach_models()[0u].domain());
        ARIADNE_TESTING_PROVE(directional->reach_models[1u].domain() == second.reach_models()[1u].domain());
        const auto first_slab = directional->reach_models[0u].domain();
        const auto second_slab = directional->reach_models[1u].domain();
        ARIADNE_TESTING_PROVE(first_slab[1u].lower_bound() < second_slab[1u].lower_bound());
        ARIADNE_TESTING_PROVE(first_slab[1u].upper_bound() > second_slab[1u].lower_bound());
        const Vector<X> middle({X(0u, dp), X(hlf(h), dp)});
        for (const auto& observable: directional->reach_models) {
            ARIADNE_TESTING_PROVE(refines(X(0.1875_x, dp), observable(middle)));
        }
        ARIADNE_TESTING_PROVE(refines(X(0.25_x, dp), directional->evolve_model(Vector<X>({X(0u, dp)}))));
    }

    Void test_directional_heterogeneous_inclusion_slabs() {
        using X = FloatDPBounds;
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction{
                u
        },
            BoxDomainType{{-1, 1}}, BoxDomainType{{-4, 4}});
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-2, 2}
        };
        const StepSizeType h(0.125_x), start(2u);
        HeterogeneousInclusionIntegrator solver;
        solver.set_directional_directions(Matrix<X>(1u, 1u, X(1u, dp)));
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* step: {&first, &second}) {
            ARIADNE_TESTING_REQUIRE(step->reach_models().size() == 2u);
            const auto& rows = step->directional_continuations();
            ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
            const auto& row = rows.front();
            ARIADNE_TESTING_REQUIRE(row.reach_models.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models[0u].domain(), step->reach_models()[0u].domain());
            ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models[1u].domain(), step->reach_models()[1u].domain());
            ARIADNE_TESTING_EXPECT_EQUAL(row.evolve_model.domain(), step->evolve_model().domain());
            ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models[1u].argument_size(), row.reach_models[0u].argument_size() + 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(row.reach_models[0u].argument_size(), row.evolve_model.argument_size() + 1u);
            const X elapsed(step->final_time() - start, dp);
            Vector<X> sample(row.evolve_model.argument_size(), X(0u, dp));
            sample[0u] = X(0.125_x, dp);
            const auto value = row.evolve_model(sample);
            ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp) - elapsed, value));
            ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp) + elapsed, value));
            for (const auto& map: row.reach_models) {
                Vector<X> point(map.argument_size(), X(0u, dp));
                point[0u] = sample[0u];
                point[*step->reach_time_index()] = X(hlf(h), dp);
                const X middle(step->initial_time() - start + hlf(h), dp);
                const auto observable = map(point);
                ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp) - middle, observable));
                ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp) + middle, observable));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
    }

    Void test_general_carried_chart() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-10);
        const auto a = P::identity(domain, sweeper).get(0u);
        const P initial({a, -a});
        const ValidatedVectorMultivariateFunctionPatch map(initial);
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType h(0.03125_x);
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, 1);
        const EffectiveVectorMultivariateFunction equation{one, -one};
        const auto u = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedInputFieldBoxAdapterDP inclusion(
            EffectiveVectorMultivariateFunction{
                u, -u
        },
            BoxDomainType{{-0.125_x, 0.125_x}}, BoxDomainType{{-2, 2}, {-2, 2}});
        const ValidatedIntegrationStep seed(h, UpperBoxType(map.range()), UpperBoxType(map.range()), {}, {}, map);
        TaylorSeriesIntegrator equation_solver(step_maximum_error = 1e-6, sweeper, lipschitz_tolerance = 0.5_x, order = 8);
        TaylorMultifunctionIntegrator first_order;
        SelectedParametricMultifunctionIntegrator high_order(
            equation_solver, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        for (const bool affine: {false, true}) {
            for (IntegratorBase* solver: {static_cast<IntegratorBase*>(&equation_solver),
                                          static_cast<IntegratorBase*>(&first_order),
                                          static_cast<IntegratorBase*>(&high_order)}) {
                if (affine)
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-5));
                else
                    solver->clear_affine_preconditioning();
                solver->set_directional_directions(Matrix<X>(1u, 2u, X(1u, dp)));
                const bool deterministic = solver == &equation_solver;
                const auto first = deterministic
                                     ? solver->step(ValidatedIntegrationRequest(equation, map, suggest(h)))
                                     : solver->step(ValidatedIntegrationRequest(inclusion, seed, h, bound));
                const auto second = deterministic
                                      ? solver->step(ValidatedIntegrationRequest(equation, first, suggest(h)))
                                      : solver->step(ValidatedIntegrationRequest(inclusion, first, h, bound));
                for (const auto* step: {&first, &second}) {
                    const auto carried_domain = step->evolve_model().domain();
                    ARIADNE_TESTING_EXPECT_EQUAL(carried_domain[range(0u, 1u)], domain);
                    const auto& rows = step->directional_continuations();
                    ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(rows.front().evolve_model.domain(), step->evolve_model().domain());
                    const auto& row = rows.front().evolve_model;
                    Vector<X> sample(row.argument_size(), X(0u, dp));
                    sample[0u] = X(0.125_x, dp);
                    ARIADNE_TESTING_PROVE(refines(X(0u, dp), row(sample)));
                }
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            }
        }
    }

    Void test_directional_multiple_reach_slabs() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction transfer = {-128 * x, 128 * x};
        const ExactBoxType initial{
            {0.125_x,  0.25_x},
            {  0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-2.0_x, 2.0_x},
            {-2.0_x, 2.0_x}
        };
        const StepSizeType h(0.03125_x), start(2u);
        ExponentialSeriesIntegrator solver(StepMaximumError(1e-6));
        solver.set_dynamic_directional_continuation(true);
        const auto result = solver.step(ValidatedIntegrationRequest(transfer, initial, h, bound, start));
        const auto& directional_rows = result.directional_continuations();
        ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
        const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
        ARIADNE_TESTING_PROVE(directional != nullptr);
        if (directional == nullptr) {
            return;
        }
        ARIADNE_TESTING_PROVE(result.reach_models().size() > 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(directional->reach_models.size(), result.reach_models().size());
        ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
        for (SizeType i = 0u; i != directional->reach_models.size(); ++i) {
            const auto& observable = directional->reach_models[i];
            const auto domain = observable.domain();
            ARIADNE_TESTING_PROVE(domain == result.reach_models()[i].domain());
            const auto time = hlf(StepSizeType(domain[2u].lower_bound()) + StepSizeType(domain[2u].upper_bound()));
            const Vector<X> point({X(0.125_x, dp), X(0u, dp), X(time, dp)});
            ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp), observable(point)));
        }
        const Vector<X> point({X(0.125_x, dp), X(0u, dp)});
        ARIADNE_TESTING_PROVE(refines(X(0.125_x, dp), directional->evolve_model(point)));
    }

    Void test_adaptive_failures_do_not_select_another_solver() {
        const ValidatedVectorMultivariateFunction field = {ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        ControlledStepIntegrator failing(StepSizeType(0u));
        const IntegratorInterface& adapter = failing;
        const ValidatedIntegrationRequest request(field, initial, suggest(StepSizeType(0.125_x)));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, adapter.step(request));
        ARIADNE_TESTING_EXPECT_EQUAL(failing.calls, 1u);
        TaylorMultifunctionIntegrator box_solver;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, box_solver.step(request));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationRequest(field, initial, suggest(StepSizeType(0u))));
    }

    Void test_common_polymorphic_step_for_both_field_capabilities() {
        const ValidatedVectorMultivariateFunction ordinary = {
            ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction input_field =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        ValidatedInputFieldBoxAdapterDP set_valued(input_field,
                                                   BoxDomainType({
                                                       {-1.0_x, 1.0_x}
        }),
                                                   BoxDomainType({{-1.0_x, 1.0_x}}));

        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        const ValidatedIntegrationRequest function_request(ordinary, initial, h, bound);
        const ValidatedIntegrationRequest multifunction_request(set_valued, initial, h, bound);

        TaylorSeriesIntegrator taylor(step_maximum_error = 1e-6, order = 8);
        TaylorMultifunctionIntegrator low_order;
        const IntegratorInterface& flow_solver = taylor;
        const IntegratorInterface& inclusion_solver = low_order;

        // The caller only depends on this one numerical step interface.
        const IntegratorInterface* const solvers[2] = {&flow_solver, &inclusion_solver};
        const auto ordinary_step = solvers[0]->step(function_request);
        const auto inclusion_step = solvers[1]->step(multifunction_request);
        const IntegratorInterface& direct_taylor = taylor;
        const IntegratorInterface& direct_box = low_order;
        const auto native_ordinary = direct_taylor.step(function_request);
        const auto native_box = direct_box.step(multifunction_request);
        ARIADNE_TESTING_PROVE(cast_exact_box(native_ordinary.reach()) == cast_exact_box(ordinary_step.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(native_ordinary.evolve()) == cast_exact_box(ordinary_step.evolve()));
        ARIADNE_TESTING_PROVE(native_box.has_reach_models());
        ARIADNE_TESTING_PROVE(native_box.has_evolve_model());
        ARIADNE_TESTING_PROVE(definitely(subset(cast_exact_box(inclusion_step.evolve()),
                                                cast_exact_box(native_box.evolve()))));
        const auto clone_box_adapter = []() {
            const TaylorMultifunctionIntegrator backend;
            return std::unique_ptr<IntegratorInterface>(backend.clone());
        }();
        const auto cloned_box = clone_box_adapter->step(multifunction_request);
        ARIADNE_TESTING_PROVE(cloned_box.has_evolve_model());
        ARIADNE_TESTING_PROVE(cast_exact_box(cloned_box.evolve()) == cast_exact_box(inclusion_step.evolve()));

        ARIADNE_TESTING_EXPECT_EQUAL(ordinary_step.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(inclusion_step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.03125_x, 0.15625_x}
        }),
            cast_exact_box(ordinary_step.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(inclusion_step.evolve()))));
        ARIADNE_TESTING_PROVE(ordinary_step.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(
            ordinary_step.evolve_model().argument_size(), initial.dimension());
        ARIADNE_TESTING_PROVE(ordinary_step.has_reach_models());
        ARIADNE_TESTING_PROVE(inclusion_step.has_evolve_model());
        ARIADNE_TESTING_PROVE(inclusion_step.has_reach_models());
        ARIADNE_TESTING_PROVE(
            ordinary_step.representation_as<FlowStepModelType>() != nullptr);
        ARIADNE_TESTING_PROVE(not inclusion_step.has_representation());

        // An unsuitable numerical input must not select another solver.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solvers[0]->step(multifunction_request));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solvers[1]->step(function_request));
    }

    //! \brief All equation solvers use the common type, including owned clones.
    //! \brief Coupled defects must propagate even into a row with zero direct residual.
    Void test_graded_gronwall_configuration_and_coupling() {
        const auto y = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto z = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field = {y, z,
                                                           EffectiveScalarMultivariateFunction::constant(3u, 1)};
        const ExactBoxType initial{
            {0, 0},
            {0, 0},
            {0, 0}
        };
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType h(0.0625_x);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 0.01);
        ARIADNE_TESTING_PROVE(solver.correction() == GradedTaylorSeriesCorrection::SERIES);
        solver.set_minimum_spacial_order(1u);
        solver.set_maximum_spacial_order(1u);
        solver.set_minimum_temporal_order(1u);
        solver.set_maximum_temporal_order(1u);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        const std::unique_ptr<GradedTaylorSeriesIntegrator> copy(solver.clone());
        ARIADNE_TESTING_PROVE(copy->correction() == GradedTaylorSeriesCorrection::GRONWALL);
        const IntegratorInterface& common = *copy;
        const auto result = common.step(ValidatedIntegrationRequest(field, initial, h, bound));
        ARIADNE_TESTING_PROVE(result.has_reach_models());
        ARIADNE_TESTING_PROVE(result.has_evolve_model());
        for (const auto& t: {StepSizeType(0.03125_x), h}) {
            const FloatDPBounds H(t, dp);
            const auto expected_x = H * H * H / 6;
            const auto expected_y = H * H / 2;
            for (const auto& section: result.reach_sections(t)) {
                const UpperBoxType image(section.range());
                ARIADNE_TESTING_PROVE(refines(expected_x, cast_singleton(image[0u])));
                ARIADNE_TESTING_PROVE(refines(expected_y, cast_singleton(image[1u])));
                ARIADNE_TESTING_PROVE(refines(H, cast_singleton(image[2u])));
            }
        }
        const FloatDPBounds H(h, dp);
        ARIADNE_TESTING_PROVE(refines(H * H * H / 6, cast_singleton(result.evolve()[0u])));
        ARIADNE_TESTING_PROVE(refines(H * H / 2, cast_singleton(result.evolve()[1u])));
        ARIADNE_TESTING_PROVE(refines(H, cast_singleton(result.evolve()[2u])));
        solver.set_maximum_temporal_order(2u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(field, initial, h, bound)));
    }

    Void test_native_equation_solvers_and_clone() {
        // Stream output must work at every static type of the hierarchy.
        const TaylorSeriesIntegrator printable(step_maximum_error = 1e-6, order = 8);
        const SingleFlowIntegratorBase& single_flow = printable;
        const IntegratorBase& printable_base = printable;
        const IntegratorInterface& interface = printable;
        std::ostringstream concrete_output, single_output, base_output, interface_output;
        concrete_output << printable << "!";
        single_output << single_flow << "!";
        base_output << printable_base << "!";
        interface_output << interface << "!";
        ARIADNE_TESTING_EXPECT_EQUAL(concrete_output.str(), interface_output.str());
        ARIADNE_TESTING_EXPECT_EQUAL(single_output.str(), interface_output.str());
        ARIADNE_TESTING_EXPECT_EQUAL(base_output.str(), interface_output.str());
        ARIADNE_TESTING_PROVE(interface_output.str().size() > 1u);
        const ValidatedVectorMultivariateFunction field = {
            ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial{
            {0.0_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1.0_x, 1.0_x}
        };
        const StepSizeType h(0.03125_x);
        const ValidatedIntegrationRequest request(field, initial, h, bound);
        // Clone before the configured solvers leave scope, then exercise the
        // clones after their destruction (including the common base configuration).
        std::vector<std::unique_ptr<IntegratorInterface>> solvers;
        {
            const TaylorSeriesIntegrator taylor(step_maximum_error = 1e-6, order = 8);
            const ExponentialSeriesIntegrator exponential(StepMaximumError(1e-6));
            const PosteriorTaylorIntegrator posterior(StepMaximumError(1e-6));
            for (const IntegratorInterface* solver:
                 {static_cast<const IntegratorInterface*>(&taylor),
                  static_cast<const IntegratorInterface*>(&exponential),
                  static_cast<const IntegratorInterface*>(&posterior)}) {
                solvers.emplace_back(solver->clone());
                const auto direct = solver->step(request);
                const auto copy = solvers.back()->step(request);
                ARIADNE_TESTING_PROVE(cast_exact_box(direct.reach()) == cast_exact_box(copy.reach()));
                ARIADNE_TESTING_PROVE(cast_exact_box(direct.evolve()) == cast_exact_box(copy.evolve()));
            }
        }
        for (const auto& solver: solvers) {
            const auto result = solver->step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
            ARIADNE_TESTING_PROVE(result.has_reach_models());
            ARIADNE_TESTING_PROVE(result.has_evolve_model());
            ARIADNE_TESTING_PROVE(definitely(subset(
                ExactBoxType{
                    {0.03125_x, 0.15625_x}
            },
                cast_exact_box(result.evolve()))));
            std::ostringstream configuration;
            configuration << *solver;
            ARIADNE_TESTING_PROVE(!configuration.str().empty());
        }
    }

    //! \brief Certify the same observable on reach and endpoint input extensions.
    Void test_directional_structured_inclusion() {
        using X = FloatDPBounds;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const auto timed_x = EffectiveScalarMultivariateFunction::coordinate(5u, 0u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
        const auto timed_u = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
        const BoxDomainType states{
            {-4, 4},
            {-4, 4}
        },
            inputs{{-0.125_x, 0.125_x}};
        const ValidatedInputFieldBoxAdapterDP autonomous(
            EffectiveVectorMultivariateFunction{-x + u, x - u}, inputs, states);
        const ValidatedTimedInputFieldBoxAdapterDP timed(
            EffectiveVectorMultivariateFunction{
                -timed_x + timed_u, timed_x - timed_u + time + parameter
        },
            states, IntervalDomainType(0u, 1u), BoxDomainType{{0, 1}}, inputs);
        const ExactBoxType initial{
            {0.0_x, 0.125_x},
            {0.0_x, 0.125_x}
        };
        const ExactBoxType parameters{
            {0.125_x, 0.25_x}
        };
        const UpperBoxType bound{
            {-2, 2},
            {-2, 2}
        },
            local_bound{{-1, 1}, {-1, 1}};
        const StepSizeType origin(0.5_x), h(0.03125_x);
        const TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        TaylorMultifunctionIntegrator first_order;
        SelectedParametricMultifunctionIntegrator selected(
            base, InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));

        for (auto* solver: {static_cast<IntegratorBase*>(&first_order), static_cast<IntegratorBase*>(&selected)}) {
            solver->set_dynamic_directional_continuation(true);
            for (const bool qr: {false, true}) {
                if (qr) {
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-6));
                } else {
                    solver->clear_affine_preconditioning();
                }
                for (const bool explicit_time: {false, true}) {
                    auto request = explicit_time
                                     ? ValidatedIntegrationRequest(timed, initial, origin, h, parameters, bound)
                                     : ValidatedIntegrationRequest(autonomous, initial, h, bound, origin);
                    if (qr) {
                        request.set_affine_local_bound(local_bound);
                        ARIADNE_TESTING_PROVE(request.has_affine_local_bound());
                        request.clear_affine_local_bound();
                        ARIADNE_TESTING_PROVE(!request.has_affine_local_bound());
                        request.set_affine_local_bound(local_bound);
                    }
                    const auto first = solver->step(request);
                    auto next = explicit_time ? ValidatedIntegrationRequest(timed, first, h, bound)
                                              : ValidatedIntegrationRequest(autonomous, first, h, bound);
                    if (qr) {
                        next.set_affine_local_bound(local_bound);
                    }
                    const auto second = solver->step(next);
                    const auto& certificate_rows = second.directional_continuations();
                    ARIADNE_TESTING_PROVE(certificate_rows.size() <= 1u);
                    const auto* certificate = certificate_rows.empty() ? nullptr : &certificate_rows.front();
                    ARIADNE_TESTING_PROVE(first.directional_continuations().size() == 1u);
                    ARIADNE_TESTING_PROVE(certificate != nullptr);
                    if (certificate == nullptr) {
                        continue;
                    }
                    ARIADNE_TESTING_PROVE(second.has_affine_continuation() == qr);
                    ARIADNE_TESTING_PROVE(certificate->evolve_model.domain() == second.evolve_model().domain());
                    const auto& slab = certificate->reach_models.front();
                    ARIADNE_TESTING_PROVE(slab.domain() == second.reach_models().front().domain());
                    ARIADNE_TESTING_PROVE(certificate->direction[0u][0u].lower_raw() == FloatDP(1u, dp));
                    ARIADNE_TESTING_PROVE(certificate->direction[0u][1u].lower_raw() == FloatDP(1u, dp));

                    const auto at_initial_point = [&](const ValidatedScalarMultivariateFunctionPatch& map) {
                        const auto slice = partial_evaluate(partial_evaluate(map, 1u, X(0u, dp)), 0u, X(0.125_x, dp));
                        return cast_singleton(explicit_time ? partial_evaluate(slice, 0u, X(0.125_x, dp)).range() : slice.range());
                    };
                    const auto check_observable = [&](const X& value, const StepSizeType& elapsed, const FloatDP& width_limit) {
                        const X H(elapsed, dp);
                        const X expected = X(0.125_x, dp) +
                                           (explicit_time ? H * (X(origin, dp) + X(0.125_x, dp) + hlf(H)) : X(0u, dp));
                        ARIADNE_TESTING_PROVE(refines(expected, value));
                        ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() < width_limit);
                    };
                    const auto middle = hlf(h);
                    const SizeType time_index = *second.reach_time_index();
                    const auto time_coordinate = second.initial_time() + middle - second.reach_time_offset();
                    const auto midsection = partial_evaluate(slab, time_index, X(time_coordinate, dp));
                    // The reach increment covers the whole slab, including its initial section.
                    const FloatDP reach_width(explicit_time ? 0.03125_x : 0.0009765625_x, dp);
                    const FloatDP endpoint_width(explicit_time ? 0.01171875_x : 0.0009765625_x, dp);
                    check_observable(at_initial_point(midsection), h + middle, reach_width);
                    check_observable(at_initial_point(certificate->evolve_model), 2 * h, endpoint_width);
                }
            }
        }
    }

    //! \brief Retain old and fresh input coordinates in affine continuation.
    Void test_preconditioned_structured_inclusion() {
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{u});
        const ValidatedInputFieldBoxAdapterDP field(f, BoxDomainType{
                                                           {-1, 1}
        },
                                                    BoxDomainType{{-4, 4}});
        const ExactBoxType initial{
            {0.875_x, 1.125_x}
        };
        const UpperBoxType local_bound{
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(base,
                                                           InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        const IntegratorInterface& common = selected;
        const auto& factory = common.function_factory();
        const auto original = factory.create_identity(initial);
        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            selected.set_affine_preconditioning(mode, ExactDouble(1e-6));
            std::optional<ValidatedIntegrationStep> previous;
            const UpperBoxType bound{
                {-3, 3}
            };
            StepSizeType time(0.5_x);
            for (SizeType k = 0u; k != 2u; ++k) {
                const auto old_domain = previous ? previous->evolve_model().domain() : original.domain();
                auto request = previous
                                 ? ValidatedIntegrationRequest(field, *previous, h, bound)
                                 : ValidatedIntegrationRequest(field, initial, h, bound, time);
                request.set_affine_local_bound(local_bound);
                const auto step = common.step(request);
                ARIADNE_TESTING_PROVE(step.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), time);
                ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), time + h);
                ARIADNE_TESTING_EXPECT_EQUAL(*step.reach_time_index(), old_domain.dimension());
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain(), step.evolve_model().domain());
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain().dimension(), old_domain.dimension() + 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain()[range(0u, old_domain.dimension())], old_domain);
                const auto sections = step.reach_sections(time + h);
                for (const auto& section: sections) {
                    // Zero reach approximation introduces no fresh input.
                    ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), old_domain);
                }
                const FloatDPBounds elapsed(StepSizeType(k + 1u) * h, dp);
                const FloatDPBounds lo = FloatDPBounds(0.875_x, dp) - elapsed;
                const FloatDPBounds hi = FloatDPBounds(1.125_x, dp) + elapsed;
                ARIADNE_TESTING_PROVE(refines(lo, cast_singleton(step.evolve()[0u])));
                ARIADNE_TESTING_PROVE(refines(hi, cast_singleton(step.evolve()[0u])));
                previous = step;
                time += h;
            }
        }
    }

    //! \brief Preserve absolute time, fixed parameters and successive input axes.
    Void test_preconditioned_timed_structured_inclusion() {
        // x'=t+p+u(t), |u|<=1/8, p fixed for the whole trajectory.
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction f = {t + p + u};
        const ValidatedTimedInputFieldBoxAdapterDP field(f, BoxDomainType{
                                                                {-4, 4}
        },
                                                         IntervalDomainType(0.0_x, 1.0_x), BoxDomainType{{0, 1}}, BoxDomainType{{-0.125_x, 0.125_x}});
        const ExactBoxType initial{
            {0.125_x, 0.25_x}
        };
        const ExactBoxType parameters{
            {0.125_x, 0.25_x}
        };
        const auto domain = product(initial, parameters);
        const UpperBoxType local_bound{
            {-1, 1}
        };
        const StepSizeType origin(0.5_x);
        const StepSizeType h1(0.03125_x), h2(0.015625_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(base,
                                                           InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        const IntegratorInterface& common = selected;
        const auto& factory = common.function_factory();
        const auto original = factory.create_projection(domain, range(0u, 1u));

        // Check both constant extreme selections for each fixed parameter
        // and original state value, not just the unconditioned range.
        const auto check_section = [&](const ValidatedVectorMultivariateFunctionPatch& map,
                                       const StepSizeType& elapsed) {
            const FloatDPBounds H(elapsed, dp), T(origin, dp);
            for (const auto& x0: {0.125_x, 0.25_x}) {
                for (const auto& fixed: {0.125_x, 0.25_x}) {
                    const auto slice = partial_evaluate(
                        partial_evaluate(map, 1u, fixed), 0u, x0);
                    const auto box = UpperBoxType(slice.range());
                    const FloatDPBounds centre = FloatDPBounds(x0, dp) + H * (T + FloatDPBounds(fixed, dp) + H * FloatDPBounds(0.5_x, dp));
                    const FloatDPBounds radius = H * FloatDPBounds(0.125_x, dp);
                    ARIADNE_TESTING_PROVE(refines(centre - radius, cast_singleton(box[0u])));
                    ARIADNE_TESTING_PROVE(refines(centre + radius, cast_singleton(box[0u])));
                }
            }
        };

        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            selected.set_affine_preconditioning(mode, ExactDouble(1e-6));
            std::optional<ValidatedIntegrationStep> previous;
            const UpperBoxType bound{
                {-3, 3}
            };
            auto time = origin;
            for (const auto& h: {h1, h2}) {
                const auto old_domain = previous ? previous->evolve_model().domain() : original.domain();
                auto request = previous
                                 ? ValidatedIntegrationRequest(field, *previous, h, bound)
                                 : ValidatedIntegrationRequest(field, initial, time, h, parameters, bound);
                request.set_affine_local_bound(local_bound);
                const auto step = common.step(request);
                ARIADNE_TESTING_PROVE(step.has_affine_continuation());
                ARIADNE_TESTING_PROVE(step.has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), time);
                ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), time + h);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_offset(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(*step.reach_time_index(), old_domain.dimension());
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain(), step.evolve_model().domain());
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain().dimension(), old_domain.dimension() + 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(step.affine_continuation()->state.parameter_domain()[range(0u, old_domain.dimension())], old_domain);

                for (const auto& patch: step.reach_models()) {
                    ARIADNE_TESTING_EXPECT_EQUAL(patch.domain()[range(0u, old_domain.dimension())], old_domain);
                    ARIADNE_TESTING_EXPECT_EQUAL(patch.domain()[old_domain.dimension()],
                                                 IntervalDomainType(time, time + h));
                }
                for (const StepSizeType& instant: {StepSizeType(time + hlf(h)), StepSizeType(time + h)}) {
                    const auto sections = step.reach_sections(instant);
                    ARIADNE_TESTING_PROVE(not sections.empty());
                    for (const auto& section: sections) {
                        // Zero reach approximation introduces no fresh input.
                        ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), old_domain);
                        check_section(section, instant - origin);
                    }
                }
                check_section(step.evolve_model(), time + h - origin);
                previous = step;
                time += h;
            }
            const auto& state = previous->affine_continuation()->state;
            selected.clear_affine_preconditioning();
            // A fixed parameter cannot be replaced by a different interval.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          preconditioned_flow_step(common, field, state, time, h2,
                                                                   ExactBoxType{
                                                                       {0.25_x, 0.5_x}
            },
                                                                   local_bound, mode));
            // An absolute time outside the field's domain must be rejected.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          preconditioned_flow_step(common, field, state, StepSizeType(1u), h2,
                                                                   parameters, local_bound, mode));
        }
    }

    //! \brief Preserve stationary physical rows, including correlated maps.
    Void test_preconditioned_stationary_inclusions() {
        using X = FloatDPBounds;
        const auto u = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(3u, 0);
        const EffectiveVectorMultivariateFunction f = {u, zero};
        const auto t = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
        const auto v = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
        const EffectiveVectorMultivariateFunction g = {
            t + p + v, EffectiveScalarMultivariateFunction::constant(5u, 0)};
        const BoxDomainType states{
            {-32, 32},
            {-32, 32}
        };
        const BoxDomainType inputs{
            {-0.125_x, 0.125_x}
        };
        const ValidatedInputFieldBoxAdapterDP autonomous(f, inputs, states);
        const ValidatedTimedInputFieldBoxAdapterDP timed_field(g, states,
                                                               IntervalDomainType(0, 1), BoxDomainType{
                                                                                             {0, 1}
        },
                                                               inputs);
        const ExactBoxType initial_domain{
            {-1, 1},
            {-1, 1}
        };
        const ExactBoxType parameters{
            {0.125_x, 0.25_x}
        };
        const UpperBoxType local_bound{
            {-2, 2},
            {-2, 2}
        };
        const StepSizeType origin(0.5_x), h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(base,
                                                           InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        const IntegratorInterface& common = selected;
        const auto& factory = common.function_factory();

        for (bool timed: {false, true}) {
            const ExactBoxType domain = timed ? product(initial_domain, parameters) : initial_domain;
            const auto id = factory.create_identity(domain);
            for (bool singleton: {false, true}) {
                auto original = factory.create_zeros(2u, domain);
                original[0u] = X(1, dp) + X(0.125_x, dp) * id[0u] + X(0.25_x, dp) * id[1u];
                original[1u] = factory.create_constant(domain, 2);
                if (!singleton) {
                    original[1u] = original[1u] + X(0.25_x, dp) * id[0u] + X(0.125_x, dp) * id[1u];
                }
                const auto check_stationary = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
                    const auto suffix = patch.domain()[range(domain.dimension(), patch.argument_size())];
                    const auto expected = suffix.dimension() ? embed(original, suffix) : original;
                    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
                    const auto& actual_model = dynamic_cast<const Native&>(patch.reference()).model(1u);
                    const auto& expected_model = dynamic_cast<const Native&>(expected.reference()).model(1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(actual_model.value().raw(), expected_model.value().raw());
                    ARIADNE_TESTING_EXPECT_EQUAL(actual_model.error().raw(), expected_model.error().raw());
                    ARIADNE_TESTING_EXPECT_EQUAL(actual_model.number_of_nonzeros(), expected_model.number_of_nonzeros());
                    for (auto it = expected_model.expansion().begin(); it != expected_model.expansion().end(); ++it) {
                        ARIADNE_TESTING_EXPECT_EQUAL(actual_model[it->index()], it->coefficient());
                    }
                };
                for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    auto state = precondition_state(original, factory, mode);
                    auto time = origin;
                    for (SizeType k = 0u; k != 2u; ++k) {
                        const auto step = timed
                                            ? preconditioned_flow_step(common, timed_field, state,
                                                                       time, h, parameters, local_bound, mode)
                                            : preconditioned_flow_step(common, autonomous, state,
                                                                       h, local_bound, mode, time);
                        check_stationary(step.physical.evolve_model());
                        check_stationary(step.next.physical_mapping());
                        for (const auto& reach: step.physical.reach_models()) {
                            check_stationary(reach);
                        }
                        if (singleton) {
                            ARIADNE_TESTING_EXPECT_EQUAL(step.next.centre()[1u], FloatDP(2, dp));
                        }
                        // The moving row must NOT be frozen merely because
                        // the midpoint input of the autonomous field is zero.
                        auto slice = partial_evaluate(partial_evaluate(
                                                          step.physical.evolve_model(), 1u, 0.0_x),
                                                      0u, 0.0_x);
                        if (timed) {
                            slice = partial_evaluate(slice, 0u, 0.125_x);
                        }
                        const X H(StepSizeType(k + 1u) * h, dp);
                        X centre(1, dp);
                        if (timed) {
                            centre = centre + H * (X(origin, dp) + X(0.125_x, dp) + hlf(H));
                        }
                        const X radius = H * X(0.125_x, dp);
                        const UpperBoxType box(slice.range());
                        ARIADNE_TESTING_PROVE(refines(centre - radius, cast_singleton(box[0u])));
                        ARIADNE_TESTING_PROVE(refines(centre + radius, cast_singleton(box[0u])));
                        state = step.next;
                        time += h;
                    }
                }
            }
        }
    }

    //! \brief Do not resample a clock and parameter correlated with the state.
    Void test_preconditioned_correlated_timed_inclusion() {
        using X = FloatDPBounds;
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction f = {t + p + u};
        const ValidatedTimedInputFieldBoxAdapterDP field(f, BoxDomainType{
                                                                {-4, 4}
        },
                                                         IntervalDomainType(0, 1), BoxDomainType{{0, 1}}, BoxDomainType{{-0.125_x, 0.125_x}});
        const ExactBoxType domain{
            {-1, 1}
        };
        const UpperBoxType local_bound{
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(base,
                                                           InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()));
        selected.set_dynamic_directional_continuation(true);
        const IntegratorInterface& common = selected;
        const auto& factory = common.function_factory();
        const auto id = factory.create_identity(domain);
        auto original = factory.create_zeros(1u, domain);
        original[0u] = X(0.125_x, dp) + X(0.0625_x, dp) * id[0u];
        const auto origin = X(0.5_x, dp) + X(0.125_x, dp) * id[0u];
        auto fixed = factory.create_zeros(1u, domain);
        fixed[0u] = X(0.25_x, dp) - X(0.125_x, dp) * id[0u];

        // The clock and fixed parameter cancel their dependence on the
        // original state parameter, but each varies over its own range.
        // Resampling either one would introduce spurious uncertainty.
        const auto check_section = [&](const ValidatedVectorMultivariateFunctionPatch& map,
                                       const StepSizeType& elapsed) {
            const X H(elapsed, dp), radius = H * X(0.125_x, dp);
            for (int sign: {-1, 1}) {
                const auto slice = partial_evaluate(map, 0u, X(sign, dp));
                const UpperBoxType box(slice.range());
                const X centre = X(0.125_x, dp) + X(sign, dp) * X(0.0625_x, dp) + H * (X(0.75_x, dp) + hlf(H));
                ARIADNE_TESTING_PROVE(refines(centre - radius, cast_singleton(box[0u])));
                ARIADNE_TESTING_PROVE(refines(centre + radius, cast_singleton(box[0u])));
            }
        };

        for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            selected.set_affine_preconditioning(mode, ExactDouble(1e-6));
            std::optional<ValidatedIntegrationStep> previous;
            const UpperBoxType bound{
                {-3, 3}
            };
            auto clock = origin;
            auto parameters = fixed;
            StepSizeType total(0u);
            for (SizeType k = 0u; k != 2u; ++k) {
                const auto old_domain = previous ? previous->evolve_model().domain() : original.domain();
                auto request = previous
                                 ? ValidatedIntegrationRequest::with_conditioning(field, *previous, clock, parameters, h, bound)
                                 : ValidatedIntegrationRequest::with_conditioning(field, original, clock, parameters, h, bound);
                request.set_affine_local_bound(local_bound);
                const auto step = common.step(request);
                ARIADNE_TESTING_PROVE(step.has_affine_continuation());
                ARIADNE_TESTING_PROVE(!step.has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_offset(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(*step.reach_time_index(), old_domain.dimension());
                const auto next_domain = step.affine_continuation()->state.parameter_domain();
                ARIADNE_TESTING_EXPECT_EQUAL(next_domain, step.evolve_model().domain());
                ARIADNE_TESTING_EXPECT_EQUAL(next_domain.dimension(), old_domain.dimension() + 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(next_domain[range(0u, old_domain.dimension())], old_domain);
                for (const StepSizeType& instant: {StepSizeType(hlf(h)), h}) {
                    const auto sections = step.reach_sections(instant);
                    ARIADNE_TESTING_PROVE(not sections.empty());
                    for (const auto& section: sections) {
                        ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), old_domain);
                        check_section(section, total + instant);
                    }
                }
                total += h;
                const auto& endpoint = step.evolve_model();
                check_section(endpoint, total);
                const auto& directional_rows = step.directional_continuations();
                ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
                const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
                ARIADNE_TESTING_PROVE(directional != nullptr);
                if (directional != nullptr) {
                    ARIADNE_TESTING_PROVE(directional->evolve_model.domain() == endpoint.domain());
                    ARIADNE_TESTING_PROVE(directional->reach_models.front().domain() == step.reach_models().front().domain());
                    const auto value = cast_singleton(partial_evaluate(directional->evolve_model, 0u, X(0u, dp)).range());
                    const X elapsed(total, dp);
                    const X centre = X(0.125_x, dp) + elapsed * (X(0.75_x, dp) + hlf(elapsed));
                    const X radius = elapsed * X(0.125_x, dp);
                    ARIADNE_TESTING_PROVE(refines(centre - radius, value));
                    ARIADNE_TESTING_PROVE(refines(centre + radius, value));
                    ARIADNE_TESTING_PROVE(value.upper_raw() - value.lower_raw() < FloatDP(0.375_x, dp) * FloatDP(total, dp));
                }
                const auto suffix = next_domain[range(domain.dimension(), next_domain.dimension())];
                const X H(total, dp);
                const auto expected = embed(original.get(0u), suffix) + H * (X(0.75_x, dp) + hlf(H));
                const auto residual = endpoint.get(0u) - expected;
                // The exact input radius is H/8. Allow an extra H/16
                // for arithmetic/approximation, not independent clock
                // and parameter resampling (each would add H/8).
                const ExactDouble tolerance(k == 0u ? 0.005859375 : 0.01171875);
                ARIADNE_TESTING_PROVE(definitely(subset(cast_exact_interval(residual.range()),
                                                        ExactIntervalType(-tolerance, tolerance))));
                const auto appended = next_domain[range(old_domain.dimension(), next_domain.dimension())];
                clock = embed(clock, appended) + h;
                parameters = embed(parameters, appended);
                previous = step;
            }
            const auto& state = previous->affine_continuation()->state;
            selected.clear_affine_preconditioning();
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          preconditioned_flow_step(common, field, state, origin,
                                                                   parameters, h, local_bound, mode));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          preconditioned_flow_step(common, field, state,
                                                                   factory.create_constant(state.parameter_domain(), 1), parameters,
                                                                   h, local_bound, mode));
        }
    }

    //! \brief Native and preconditioned Taylor inclusion preserve original and fresh axes.
    Void test_taylor_multifunction_continuation() {
        using X = FloatDPBounds;
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction f = {u};
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto v = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction g = {t + p + v};
        const BoxDomainType states{
            {-4, 4}
        },
            inputs{{-0.125_x, 0.125_x}};
        const ValidatedInputFieldBoxAdapterDP autonomous(f, inputs, states);
        const ValidatedTimedInputFieldBoxAdapterDP timed_field(g, states,
                                                               IntervalDomainType(0, 1), BoxDomainType{
                                                                                             {0, 1}
        },
                                                               inputs);
        const ExactBoxType initial{
            {0.125_x, 0.25_x}
        },
            parameters{{0.125_x, 0.25_x}};
        const UpperBoxType bound{
            {-2, 2}
        },
            local_bound{{-1, 1}};
        const StepSizeType origin(0.5_x), h(0.03125_x);
        TaylorMultifunctionIntegrator backend;
        const IntegratorInterface& common = backend;

        for (bool timed: {false, true}) {
            const auto domain = timed ? product(initial, parameters) : initial;
            for (bool conditioned: {false, true}) {
                for (auto mode: {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    if (conditioned) {
                        backend.set_affine_preconditioning(mode, ExactDouble(1e-6));
                    } else {
                        backend.clear_affine_preconditioning();
                    }
                    auto time = timed || conditioned ? origin : StepSizeType(0u);
                    std::optional<ValidatedIntegrationStep> previous;
                    auto old_domain = domain;
                    for (SizeType k = 0u; k != 2u; ++k) {
                        const auto result = [&]() {
                            auto request = previous
                                             ? (timed
                                                    ? ValidatedIntegrationRequest(timed_field, *previous, h, bound)
                                                    : ValidatedIntegrationRequest(autonomous, *previous, h, bound))
                                             : (timed
                                                    ? ValidatedIntegrationRequest(timed_field, initial, time, h, parameters, bound)
                                                    : ValidatedIntegrationRequest(autonomous, initial, h, bound, time));
                            if (conditioned) {
                                request.set_affine_local_bound(local_bound);
                            }
                            return common.step(request);
                        }();
                        ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), time);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.final_time(), time + h);
                        ARIADNE_TESTING_PROVE(result.has_affine_continuation() == conditioned);
                        ARIADNE_TESTING_PROVE(result.has_evolve_model());
                        ARIADNE_TESTING_PROVE(result.has_reach_models());
                        ARIADNE_TESTING_EXPECT_EQUAL(*result.reach_time_index(), old_domain.dimension());
                        const auto& endpoint = result.evolve_model();
                        const auto next_domain = endpoint.domain();
                        ARIADNE_TESTING_EXPECT_EQUAL(next_domain.dimension(), old_domain.dimension() + 1u);
                        ARIADNE_TESTING_EXPECT_EQUAL(next_domain[range(0u, old_domain.dimension())], old_domain);
                        const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch,
                                               const StepSizeType& elapsed) {
                            for (const auto& x0: {0.125_x, 0.25_x}) {
                                auto slice = partial_evaluate(patch, 0u, x0);
                                if (timed) {
                                    slice = partial_evaluate(slice, 0u, 0.125_x);
                                }
                                const X H(elapsed, dp);
                                X centre(x0, dp);
                                if (timed) {
                                    centre = centre + H * (X(origin, dp) + X(0.125_x, dp) + hlf(H));
                                }
                                const UpperBoxType box(slice.range());
                                ARIADNE_TESTING_PROVE(refines(centre - H * X(0.125_x, dp), cast_singleton(box[0u])));
                                ARIADNE_TESTING_PROVE(refines(centre + H * X(0.125_x, dp), cast_singleton(box[0u])));
                            }
                        };
                        const auto sections = result.reach_sections(time + hlf(h));
                        ARIADNE_TESTING_PROVE(not sections.empty());
                        for (const auto& section: sections) {
                            ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), next_domain);
                            check(section, StepSizeType(k) * h + hlf(h));
                        }
                        check(endpoint, StepSizeType(k + 1u) * h);
                        // The initial coordinate must survive, rather than only
                        // the total box covering all initial values.
                        const auto lo = partial_evaluate(endpoint, 0u, 0.125_x);
                        const auto hi = partial_evaluate(endpoint, 0u, 0.25_x);
                        const auto difference = hi - lo;
                        ARIADNE_TESTING_PROVE(definitely(subset(cast_exact_interval(difference.get(0u).range()),
                                                                ExactIntervalType(0x1.ffffp-4_x, 0x1.00008p-3_x))));
                        previous = result;
                        old_domain = next_domain;
                        time += h;
                    }
                }
            }
        }
    }

    Void test_taylor_multifunction_stationary_and_switching() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(3u, 0);
        const BoxDomainType states{
            {-2, 2},
            {-2, 2}
        },
            inputs{{-1, 1}};
        const ValidatedInputFieldBoxAdapterDP stationary(
            EffectiveVectorMultivariateFunction({u, zero}), inputs, states);
        const ValidatedInputFieldBoxAdapterDP switching(
            EffectiveVectorMultivariateFunction({u, x}), inputs, states);
        const ExactBoxType initial{
            {0, 0},
            {0, 0}
        };
        const UpperBoxType bound{
            {-1, 1},
            {-1, 1}
        };
        const StepSizeType h(0.5_x);
        TaylorMultifunctionIntegrator solver;
        const auto still = solver.step(ValidatedIntegrationRequest(stationary, initial, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(still.evolve_model().argument_size(), 3u);
        ARIADNE_TESTING_PROVE(definitely(subset(cast_exact_interval(still.evolve_model().get(1u).range()),
                                                ExactIntervalType(0, 0))));
        const auto motion = solver.step(ValidatedIntegrationRequest(switching, initial, h, bound));
        const ExactBoxType switched{
            {       0,        0},
            {0.0625_x, 0.0625_x}
        };
        ARIADNE_TESTING_PROVE(definitely(subset(switched, cast_exact_box(motion.evolve()))));
        ARIADNE_TESTING_EXPECT_EQUAL(motion.evolve_model().argument_size(), 4u);
        // At time zero every velocity axis must disappear from the value.
        for (const auto& section: motion.reach_sections(StepSizeType(0u))) {
            ARIADNE_TESTING_PROVE(definitely(subset(cast_exact_box(UpperBoxType(section.range())), initial)));
        }
    }

    Void test_structured_inclusion_retains_native_maps() {
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        ValidatedInputFieldBoxAdapterDP field(f,
                                              BoxDomainType({
                                                  {-1.0_x, 1.0_x}
        }),
                                              BoxDomainType({{-1.0_x, 1.0_x}}));
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(
            base, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& solver = selected;
        const IntegratorInterface& common = solver;
        const ValidatedIntegrationRequest request(field, initial, h, bound);
        const auto step = common.step(request);
        const IntegratorInterface& native = selected;
        const auto direct = native.step(request);
        const std::unique_ptr<IntegratorInterface> cloned(native.clone());
        const auto copied = cloned->step(request);
        ARIADNE_TESTING_PROVE(direct.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(direct.reach_models().size(), step.reach_models().size());
        ARIADNE_TESTING_PROVE(cast_exact_box(direct.reach()) == cast_exact_box(step.reach()));
        ARIADNE_TESTING_PROVE(cast_exact_box(direct.evolve()) == cast_exact_box(step.evolve()));
        ARIADNE_TESTING_PROVE(cast_exact_box(copied.evolve()) == cast_exact_box(step.evolve()));
        const auto cloned_adapter = [&]() {
            const auto backend = selected;
            const IntegratorInterface& adapter = backend;
            return std::unique_ptr<IntegratorInterface>(adapter.clone());
        }();
        const auto owned = cloned_adapter->step(request);
        ARIADNE_TESTING_PROVE(owned.has_evolve_model());
        ARIADNE_TESTING_PROVE(cast_exact_box(owned.evolve()) == cast_exact_box(step.evolve()));

        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.evolve()))));
        // The future evolver need not inspect the concrete solver result.
        ARIADNE_TESTING_PROVE(step.has_reach_models());
        ARIADNE_TESTING_PROVE(step.has_evolve_model());
        ARIADNE_TESTING_PROVE(step.reach_models().size() >= 1u);
        ARIADNE_TESTING_PROVE(step.evolve_model().argument_size() > initial.dimension());
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(UpperBoxType(step.evolve_model().range())))));
        // The original algorithm-specific result remains available, if needed.
        const auto* original = step.representation_as<SelectedInclusionStep>();
        ARIADNE_TESTING_PROVE(original != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(original->time_step, h);
    }

    Void test_structured_two_step_continuation_uses_common_result() {
        // x'=u(t), |u(t)|<=1. Each step must admit a fresh independent
        // input while preserving the coordinates and inputs of earlier steps.
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        ValidatedInputFieldBoxAdapterDP field(f,
                                              BoxDomainType({
                                                  {-1.0_x, 1.0_x}
        }),
                                              BoxDomainType({{-1.0_x, 1.0_x}}));
        const ExactBoxType initial({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(
            base, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& adapter = selected;
        const IntegratorInterface& solver = adapter;
        const auto first = solver.step(
            ValidatedIntegrationRequest(field, initial, h1, bound));
        const auto second = solver.step(
            ValidatedIntegrationRequest(field, first, h2, bound));

        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), StepSizeType(0u));
        ARIADNE_TESTING_EXPECT_EQUAL(first.final_time(), h1);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), h1);
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h2);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.046875_x));
        ARIADNE_TESTING_PROVE(first.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(
            second.evolve_model().argument_size() > first.evolve_model().argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().domain()[range(0u, first.evolve_model().argument_size())],
            first.evolve_model().domain());
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.171875_x, 0.171875_x}
        }),
            cast_exact_box(second.evolve()))));
        ARIADNE_TESTING_PROVE(second.has_reach_models());
        for (const auto& reach_model: second.reach_models()) {
            ARIADNE_TESTING_EXPECT_EQUAL(
                reach_model.domain()[initial.dimension()],
                IntervalDomainType(0.03125_x, 0.046875_x));
        }
    }

    Void test_taylor_continuation_keeps_hull_and_time() {
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        ValidatedInputFieldBoxAdapterDP field(f,
                                              BoxDomainType({
                                                  {-1.0_x, 1.0_x}
        }),
                                              BoxDomainType({{-1.0_x, 1.0_x}}));
        const ExactBoxType initial({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);
        TaylorMultifunctionIntegrator low;
        const IntegratorInterface& solver = low;
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h1, bound));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h2, bound));

        ARIADNE_TESTING_PROVE(first.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_reach_models());
        ARIADNE_TESTING_PROVE(!second.reach_sections(second.final_time()).empty());
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), h1);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.046875_x));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.171875_x, 0.171875_x}
        }),
            cast_exact_box(second.evolve()))));
    }

    Void test_no_implicit_loss_of_structured_continuation() {
        // A change of inclusion method must retain its accumulated input parameters.
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        ValidatedInputFieldBoxAdapterDP field(f,
                                              BoxDomainType({
                                                  {-1.0_x, 1.0_x}
        }),
                                              BoxDomainType({{-1.0_x, 1.0_x}}));
        const ExactBoxType initial({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator selected(
            base, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& high = selected;
        const auto first = high.step(ValidatedIntegrationRequest(field, initial, h, bound));
        TaylorMultifunctionIntegrator low;
        const auto second = low.step(ValidatedIntegrationRequest(field, first, h, bound));
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        const auto old_domain = first.evolve_model().domain();
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain()[range(0u, old_domain.dimension())],
                                     old_domain);

        // The concrete type of the preceding solver is not consulted.
        ARIADNE_TESTING_PROVE(first.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(
            ValidatedIntegrationRequest::continuation_domain(first), initial);
    }

    Void test_equation_continuation_preserves_validated_mapping() {
        // x'=x, two unequal steps: continuation must retain dependence on
        // the original initial coordinate, not replace the endpoint map by a box.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType initial({
            {0.875_x, 1.125_x}
        });
        const UpperBoxType bound({
            {0.5_x, 2.0_x}
        });
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);
        TaylorSeriesIntegrator taylor(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& adapter = taylor;
        const IntegratorInterface& solver = adapter;

        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h1, bound));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h2, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), h1);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.046875_x));
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_reach_models());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_models().size(), 1u);
        ARIADNE_TESTING_PROVE(second.reach_time_index().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), initial.dimension());
        // Autonomous flows keep a local [0,h] patch time although the
        // physical second step starts at h1.
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), h1);
        const auto local_sections = second.reach_sections(second.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(local_sections.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(
            local_sections[0u].domain(), second.evolve_model().domain());
        ARIADNE_TESTING_EXPECT_LESS(
            norm(local_sections[0u] - second.evolve_model()), 1e-8_pr);
        ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range,
                                      second.reach_sections(StepSizeType(0u)));
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().argument_size(), initial.dimension());
        // The second tube begins at t=h1, not t=0. For x'=x with
        // x0 in [7/8,9/8] the exact second-step reach is
        // [7/8*exp(h1), 9/8*exp(h1+h2)] =
        // approximately [0.90277548, 1.17898988]. Test a strict
        // interior enclosure using dyadic endpoints (exactly representable
        // as ExactDouble), without assuming rounded exp().
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.90283203125_x, 1.178955078125_x}
        }),
            cast_exact_box(second.reach()))));
        // Analytical endpoint x0*exp(h1+h2), with a tolerance accounting
        // for the validated Taylor-model remainder and outward rounding.
        const EffectiveVectorMultivariateFunction expected = {
            x * exp(Real(0.046875_x))};
        ARIADNE_TESTING_EXPECT_LESS(norm(second.evolve_model() - expected), 1e-4_pr);
    }

    Void test_equation_continuation_retains_prior_input_parameters() {
        // An equation solver receives a structured endpoint map from a
        // preceding inclusion. Every prior input parameter must survive.
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction varying_field =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        ValidatedInputFieldBoxAdapterDP inclusion_field(varying_field,
                                                        BoxDomainType({
                                                            {-1.0_x, 1.0_x}
        }),
                                                        BoxDomainType({{-1.0_x, 1.0_x}}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction equation_field = {x};
        const ExactBoxType initial({
            {-0.125_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);

        TaylorSeriesIntegrator taylor(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                      lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator inclusion(
            taylor, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& first_solver = inclusion;
        const IntegratorInterface& second_solver = taylor;
        const auto first = first_solver.step(
            ValidatedIntegrationRequest(inclusion_field, initial, h1, bound));
        const auto second = second_solver.step(
            ValidatedIntegrationRequest(equation_field, first, h2, bound));

        ARIADNE_TESTING_PROVE(first.has_evolve_model());
        ARIADNE_TESTING_PROVE(first.evolve_model().argument_size() > initial.dimension());
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().argument_size(), first.evolve_model().argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), first.evolve_model().domain());
        ARIADNE_TESTING_PROVE(second.reach_time_index().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.reach_time_index().value(), first.evolve_model().argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.046875_x));
        // The exact endpoint is [-5/32,5/32]*exp(1/64) =
        // approximately [-0.1587105795,0.1587105795].
        // The old [-0.1612,0.1612] expectation was wider than
        // the reachable set, and hence was not a valid lower bound.
        // Use dyadic endpoints so the _x ExactDouble literals are exact.
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.15869140625_x, 0.15869140625_x}
        }),
            cast_exact_box(second.evolve()))));
    }

    Void test_nonautonomous_equation_continuation_uses_absolute_time() {
        // x'=t, x0 in [0,1/8], first step begins at t=1/2.
        // Exact final map: x0 + ((19/32)^2-(1/2)^2)/2
        //                = x0 + 105/2048.
        const auto t = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {t};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType t0(0.5_x);
        const StepSizeType h1(0.0625_x);
        const StepSizeType h2(0.03125_x);
        TaylorSeriesIntegrator taylor(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& adapter = taylor;
        const IntegratorInterface& solver = adapter;
        const auto first = solver.step(ValidatedIntegrationRequest(
            field, initial, t0, h1, ExactBoxType(0u), bound));
        const auto second = solver.step(ValidatedIntegrationRequest(
            field, first, h2, bound));

        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction expected = {
            x0 + Real(0.05126953125_x)};
        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), t0);
        ARIADNE_TESTING_EXPECT_EQUAL(first.final_time(), StepSizeType(0.5625_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), StepSizeType(0.5625_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.59375_x));
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), StepSizeType(0u));
        const auto absolute_sections = second.reach_sections(second.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(absolute_sections.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(
            absolute_sections[0u].domain(), second.evolve_model().domain());
        ARIADNE_TESTING_EXPECT_LESS(
            norm(absolute_sections[0u] - second.evolve_model()), 1e-8_pr);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_LESS(norm(second.evolve_model() - expected), 1e-4_pr);
    }

    Void test_constant_equation_parameters_are_not_resampled() {
        // x'=t+p, t0=1/2, p in [1/2,3/4]. p is selected once,
        // not independently at each step. The final map must keep
        // the ORIGINAL parameter coordinate and its entire domain.
        const auto t = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {t + p};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const ExactBoxType parameters({
            {0.5_x, 0.75_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType t0(0.5_x);
        const StepSizeType h1(0.0625_x);
        const StepSizeType h2(0.03125_x);
        TaylorSeriesIntegrator taylor(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& adapter = taylor;
        const IntegratorInterface& solver = adapter;

        const auto first = solver.step(ValidatedIntegrationRequest(
            field, initial, t0, h1, parameters, bound));
        const auto second = solver.step(ValidatedIntegrationRequest(
            field, first, h2, bound));

        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto p0 = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction expected = {
            x0 + p0 * Real(0.09375_x) + Real(0.05126953125_x)};
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().argument_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().domain(), product(initial, parameters));
        ARIADNE_TESTING_PROVE(second.reach_time_index().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u);
        ARIADNE_TESTING_EXPECT_LESS(norm(second.evolve_model() - expected), 1e-4_pr);
    }

    Void test_nonautonomous_inclusion_fixed_parameters_and_switching_inputs() {
        // x'=t+p+u(t), p chosen once in [1/8,1/4] and
        // u(t) independently selectable from [-1/8,1/8].
        // From t=1/2 over h1=1/16,h2=1/32, exact final reachable set:
        // [105/2048,177/2048] = [0.05126953125,0.08642578125].
        // The box solver may be wider; it must enclose every trajectory.
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction field_function = {t + p + u};
        ValidatedTimedInputFieldBoxAdapterDP field(
            field_function, BoxDomainType({
                                {-1.0_x, 1.0_x}
        }),
            IntervalDomainType(0.5_x, 0.75_x),
            BoxDomainType({{0.125_x, 0.25_x}}),
            BoxDomainType({{-0.125_x, 0.125_x}}));
        const ExactBoxType initial({
            {0.0_x, 0.0_x}
        });
        const ExactBoxType parameters({
            {0.125_x, 0.25_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType t0(0.5_x);
        const StepSizeType h1(0.0625_x);
        const StepSizeType h2(0.03125_x);
        const TaylorMultifunctionIntegrator numerical_solver;
        const IntegratorInterface& solver = numerical_solver;

        const auto first = solver.step(ValidatedIntegrationRequest(
            field, initial, t0, h1, parameters, bound));
        const auto second = solver.step(ValidatedIntegrationRequest(
            field, first, h2, bound));

        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), t0);
        ARIADNE_TESTING_EXPECT_EQUAL(first.final_time(), StepSizeType(0.5625_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), StepSizeType(0.5625_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.59375_x));
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_reach_models());
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.05126953125_x, 0.08642578125_x}
        }),
            cast_exact_box(second.evolve()))));
    }

    Void test_timed_inclusion_rejects_unsupported_capabilities_and_domains() {
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        ValidatedTimedInputFieldBoxAdapterDP field(
            EffectiveVectorMultivariateFunction({
                t + p + u
        }),
            BoxDomainType({{-1.0_x, 1.0_x}}),
            IntervalDomainType(0.5_x, 0.75_x),
            BoxDomainType({{0.125_x, 0.25_x}}),
            BoxDomainType({{-0.125_x, 0.125_x}}));
        const ExactBoxType initial({
            {0.0_x, 0.0_x}
        });
        const ExactBoxType parameters({
            {0.125_x, 0.25_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        TaylorMultifunctionIntegrator first_order;
        const IntegratorInterface& first_order_adapter = first_order;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      first_order_adapter.step(ValidatedIntegrationRequest(
                                          field, initial, StepSizeType(0.71875_x),
                                          StepSizeType(0.0625_x), parameters, bound)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      first_order_adapter.step(ValidatedIntegrationRequest(
                                          field, initial, StepSizeType(0.5_x),
                                          StepSizeType(0.0625_x),
                                          ExactBoxType({
                                              {0.5_x, 0.75_x}
        }),
                                          bound)));
        ARIADNE_TESTING_EXPECT_THROWS(FlowBoundsException,
                                      first_order_adapter.step(ValidatedIntegrationRequest(
                                          field, initial, StepSizeType(0.5_x),
                                          StepSizeType(0.0625_x), parameters,
                                          UpperBoxType({
                                              {-0.0078125_x, 0.0078125_x}
        }))));

        // The high-order solver also rejects an out-of-domain clock.
        TaylorSeriesIntegrator taylor(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                      lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator high(
            taylor, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& unsupported = high;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      unsupported.step(ValidatedIntegrationRequest(
                                          field, initial, StepSizeType(0.71875_x),
                                          StepSizeType(0.0625_x), parameters, bound)));
    }

    Void test_timed_high_order_inclusion_preserves_constant_parameters_and_inputs() {
        // Lift (x,t,p)'=(t+p+u(t),1,0) to the historical autonomous
        // inclusion solver. After two steps, old input coefficients
        // and the fixed parameter p must retain their original domains.
        const auto t = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction f = {t + p + u};
        ValidatedTimedInputFieldBoxAdapterDP field(
            f, BoxDomainType({
                   {-1.0_x, 1.0_x}
        }),
            IntervalDomainType(0.0_x, 1.0_x),
            BoxDomainType({{0.0_x, 1.0_x}}),
            BoxDomainType({{-0.125_x, 0.125_x}}));
        const ExactBoxType initial({
            {0.0_x, 0.0_x}
        });
        const ExactBoxType parameters({
            {0.125_x, 0.25_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType t0(0.5_x);
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);

        TaylorSeriesIntegrator taylor(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                      lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator high(
            taylor, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& adapter = high;
        const IntegratorInterface& integrator = adapter;
        const auto first = integrator.step(ValidatedIntegrationRequest(
            field, initial, t0, h1, parameters, bound));
        const auto second = integrator.step(ValidatedIntegrationRequest(
            field, first, h2, bound));

        ARIADNE_TESTING_PROVE(first.has_evolve_model());
        ARIADNE_TESTING_PROVE(first.has_reach_models());
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_reach_models());
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), StepSizeType(0.53125_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.546875_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().domain()[range(0u, 2u)], product(initial, parameters));
        ARIADNE_TESTING_PROVE(
            second.evolve_model().argument_size() > first.evolve_model().argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().domain()[range(0u, first.evolve_model().argument_size())],
            first.evolve_model().domain());
        ARIADNE_TESTING_PROVE(second.reach_time_index().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u);
        for (const auto& reach_patch: second.reach_models()) {
            ARIADNE_TESTING_EXPECT_EQUAL(
                reach_patch.domain()[2u],
                IntervalDomainType(0.53125_x, 0.546875_x));
        }
        // The lifted inclusion solver already stores absolute time, even
        // when the time coordinate follows original fixed parameters.
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), StepSizeType(0u));
        const auto inclusion_sections = second.reach_sections(second.final_time());
        ARIADNE_TESTING_PROVE(not inclusion_sections.empty());
        for (const auto& section: inclusion_sections) {
            // Reach uses ZeroApproximation and evolve ConstantApproximation.
            // Their newly introduced input coordinates need not agree:
            // reach may carry no fresh input coordinate, while evolve
            // introduces one. Both must retain the ORIGINAL initial-state,
            // fixed-parameter and earlier input-uncertainty coordinates.
            const SizeType retained = first.evolve_model().argument_size();
            ARIADNE_TESTING_PROVE(section.argument_size() >= retained);
            ARIADNE_TESTING_EXPECT_EQUAL(
                section.domain()[range(0u, retained)],
                first.evolve_model().domain());
            ARIADNE_TESTING_EXPECT_EQUAL(
                section.domain()[range(0u, retained)],
                second.evolve_model().domain()[range(0u, retained)]);
        }

        // A fixed parameter is selected ONCE for the whole trajectory:
        // after H=1/32+1/64=3/64, changing p from 1/8 to 1/4
        // must change the endpoint by H*(1/4-1/8)=3/512.
        // Slice the SAME validated endpoint map while retaining all
        // original state and independently selected input coordinates.
        const auto fixed_low = partial_evaluate(second.evolve_model(), 1u, 0.125_x);
        const auto fixed_high = partial_evaluate(second.evolve_model(), 1u, 0.25_x);
        ARIADNE_TESTING_EXPECT_EQUAL(fixed_low.domain(), fixed_high.domain());
        const auto parameter_effect = fixed_high - fixed_low;
        ARIADNE_TESTING_NOTE("fixed-parameter endpoint difference="
                             << parameter_effect.range() << "; expected=" << 0.005859375_x);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.005859375_x, 0.005859375_x}
        }),
            cast_exact_box(UpperBoxType(parameter_effect.range())))));

        // Exact first endpoint: [33/2048,57/2048].
        // Exact second endpoint: [201/8192,345/8192].
        // Keep the full analytical enclosure assertion below; these
        // recorded values localize failures without weakening coverage.
        ARIADNE_TESTING_NOTE("timed high-order first endpoint box=" << first.evolve()
                                                                    << "; first model range=" << first.evolve_model().range());
        ARIADNE_TESTING_NOTE("timed high-order second endpoint box=" << second.evolve()
                                                                     << "; second model range=" << second.evolve_model().range());
        ARIADNE_TESTING_NOTE("time t0=" << t0 << "; first h=" << h1
                                        << "; second h=" << h2 << "; parameters=" << parameters);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.01611328125_x, 0.02783203125_x}
        }),
            cast_exact_box(first.evolve()))));
        // Check the two exact extrema separately to distinguish missing
        // low trajectories from missing high trajectories.
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0245361328125_x, 0.0245361328125_x}
        }),
            cast_exact_box(second.evolve()))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0421142578125_x, 0.0421142578125_x}
        }),
            cast_exact_box(second.evolve()))));
        // Exact endpoint x'=t+p+u(t), |u|<=1/8, p in[1/8,1/4]
        // after total H=3/64: [201/8192,345/8192].
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0245361328125_x, 0.0421142578125_x}
        }),
            cast_exact_box(second.evolve()))));
    }

    Void test_timed_high_order_rejects_missing_structural_capability() {
        // Box evaluation alone cannot justify a guessed high-order
        // representation or selecting a different integrator.
        class OnlyTimedBoxes final : public ValidatedTimedBoxMultifunctionInterface {
          public:
            SizeType argument_size() const override { return 1u; }
            SizeType result_size() const override { return 1u; }
            BoxDomainType domain() const override {
                return BoxDomainType({
                    {-1.0_x, 1.0_x}
                });
            }
            IntervalDomainType time_domain() const override {
                return IntervalDomainType(0.0_x, 1.0_x);
            }
            BoxDomainType parameter_domain() const override {
                return BoxDomainType({
                    {0.0_x, 1.0_x}
                });
            }
            UpperBoxType evaluate(const UpperBoxType&, const UpperIntervalType&,
                                  const UpperBoxType&) const override {
                return UpperBoxType({
                    {-1.0_x, 1.0_x}
                });
            }
        } field;
        TaylorSeriesIntegrator taylor(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                      lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator high(
            taylor, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const ValidatedIntegrationRequest request(
            field, ExactBoxType{
                       {0.0_x, 0.0_x}
        },
            StepSizeType(0.5_x), StepSizeType(0.03125_x), ExactBoxType{{0.125_x, 0.25_x}}, UpperBoxType{{-1.0_x, 1.0_x}});
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, high.step(request));

        TaylorMultifunctionIntegrator first_order;
        first_order.set_dynamic_directional_continuation(true);
        const auto step = first_order.step(request);
        const auto& directional_rows = step.directional_continuations();
        ARIADNE_TESTING_PROVE(directional_rows.size() <= 1u);
        const auto* directional = directional_rows.empty() ? nullptr : &directional_rows.front();
        ARIADNE_TESTING_PROVE(directional != nullptr);
        if (directional != nullptr) {
            const auto value = cast_singleton(directional->evolve_model.range());
            ARIADNE_TESTING_PROVE(value.lower_raw() == FloatDP(-0.03125_x, dp));
            ARIADNE_TESTING_PROVE(value.upper_raw() == FloatDP(0.03125_x, dp));
        }
    }

    Void test_equation_then_timed_inclusion_preserves_constant_parameter() {
        // First use a native nonautonomous equation solver for
        // x'=t+p. Then use the autonomous high-order inclusion solver
        // (internally lifted) for x'=t+p+u(t). The original p coordinate
        // must be shared across both solvers; only u(t) is a fresh input.
        const auto t_eq = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto p_eq = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction equation = {t_eq + p_eq};

        const auto t_inc = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
        const auto p_inc = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto u_inc = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const EffectiveVectorMultivariateFunction inclusion = {t_inc + p_inc + u_inc};
        ValidatedTimedInputFieldBoxAdapterDP set_valued(
            inclusion, BoxDomainType({
                           {-1.0_x, 1.0_x}
        }),
            IntervalDomainType(0.0_x, 1.0_x),
            BoxDomainType({{0.0_x, 1.0_x}}),
            BoxDomainType({{-0.125_x, 0.125_x}}));

        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const ExactBoxType parameters({
            {0.125_x, 0.25_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType t0(0.5_x);
        const StepSizeType h1(0.03125_x);
        const StepSizeType h2(0.015625_x);

        TaylorSeriesIntegrator equation_solver(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& equation_adapter = equation_solver;
        const IntegratorInterface& first_solver = equation_adapter;
        const auto first = first_solver.step(ValidatedIntegrationRequest(
            equation, initial, t0, h1, parameters, bound));

        TaylorSeriesIntegrator high_taylor(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                           lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator high_inclusion(
            high_taylor, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const IntegratorInterface& inclusion_adapter = high_inclusion;
        const IntegratorInterface& second_solver = inclusion_adapter;
        const auto second = second_solver.step(ValidatedIntegrationRequest(
            set_valued, first, h2, bound));

        ARIADNE_TESTING_PROVE(first.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_evolve_model());
        ARIADNE_TESTING_PROVE(second.has_reach_models());
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), StepSizeType(0.53125_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.546875_x));
        ARIADNE_TESTING_EXPECT_EQUAL(second.constant_parameter_domain(), parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().domain()[range(0u, 2u)], product(initial, parameters));
        ARIADNE_TESTING_PROVE(
            second.evolve_model().argument_size() > first.evolve_model().argument_size());
        ARIADNE_TESTING_EXPECT_EQUAL(
            second.evolve_model().domain()[range(0u, first.evolve_model().argument_size())],
            first.evolve_model().domain());
        ARIADNE_TESTING_PROVE(second.reach_time_index().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u);

        // The exact endpoint has H=3/64; u is active only during h2=1/64.
        // x0 in [0,1/8], p in [1/8,1/4], u(t) in [-1/8,1/8]:
        // [H*t0+H^2/2+H/8-h2/8,
        //  H*t0+H^2/2+H/4+h2/8+1/8]
        // = [233/8192, 1337/8192].
        ARIADNE_TESTING_NOTE("equation-to-inclusion first=" << first.evolve()
                                                            << "; second=" << second.evolve());
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0284423828125_x, 0.1632080078125_x}
        }),
            cast_exact_box(second.evolve()))));

        // Compare two slices of the SAME endpoint map. The difference
        // caused by p must be H*(1/4-1/8)=3/512 regardless of the
        // algorithm used in the first step.
        const auto low_p = partial_evaluate(second.evolve_model(), 1u, 0.125_x);
        const auto high_p = partial_evaluate(second.evolve_model(), 1u, 0.25_x);
        ARIADNE_TESTING_EXPECT_EQUAL(low_p.domain(), high_p.domain());
        const auto effect = high_p - low_p;
        ARIADNE_TESTING_NOTE("equation-to-inclusion parameter effect=" << effect.range());
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.005859375_x, 0.005859375_x}
        }),
            cast_exact_box(UpperBoxType(effect.range())))));
    }

    Void test_request_owns_converted_function_after_source_lifetime() {
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        const auto request = [&] {
            const EffectiveVectorMultivariateFunction field = {
                EffectiveScalarMultivariateFunction::constant(1u, 1)};
            // The implicit Validated conversion dies at this semicolon;
            // the named source and the original request die on return.
            const ValidatedIntegrationRequest original(field, initial, h, bound);
            return ValidatedIntegrationRequest(original);
        }();
        auto copy = request;
        const auto moved = std::move(copy);
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        const IntegratorInterface& solver = base;
        const auto step = solver.step(moved);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.evolve()))));
        const auto second = solver.step(ValidatedIntegrationRequest(
            *moved.field_as<ValidatedVectorMultivariateFunction>(), step, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), StepSizeType(0.0625_x));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0625_x, 0.1875_x}
        }),
            cast_exact_box(second.evolve()))));
    }

    Void test_reject_invalid_request() {
        const ValidatedVectorMultivariateFunction ordinary = {
            ValidatedScalarMultivariateFunction::constant(1u, 1)};
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationRequest(
                                          ordinary, ExactBoxType({
                                                        {0.0_x, 0.0_x}
        }),
                                          StepSizeType(0u), bound));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationRequest(
                                          ordinary, ExactBoxType({
                                                        {0.0_x, 0.0_x}
        }),
                                          StepSizeType(0.03125_x),
                                          UpperBoxType({{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}})));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_validated_step_integrator");
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_adaptive_step_proposal);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_maximum_duration_and_correlated_continuation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_request_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_request_continuation_parameter_domain);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_composition_profile_measurement);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_flow_composition_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_interval_continuation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_explicit_directional_rows);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_row_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_step_field_kind_contracts);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_qr_continuation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_timed_equation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_timed_attempt_profile);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_adaptive_timed_equation_continuation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_increment_with_time_offset);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_increment_with_correlated_conditioning);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_overlapping_increments);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_slab_rejections);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_native_mp_directional_slabs);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_native_mp_directional_field_projection);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_explicit_native_precision_selection);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_observable_rejections);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_continuation_box_only);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_overlapping_slabs_in_common_step);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_multiple_reach_slabs);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_heterogeneous_inclusion_slabs);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_general_carried_chart);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_adaptive_failures_do_not_select_another_solver);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_common_polymorphic_step_for_both_field_capabilities);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_native_equation_solvers_and_clone);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_graded_gronwall_configuration_and_coupling);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_directional_structured_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_preconditioned_structured_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_preconditioned_timed_structured_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_preconditioned_stationary_inclusions);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_preconditioned_correlated_timed_inclusion);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_taylor_multifunction_continuation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_taylor_multifunction_stationary_and_switching);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_structured_inclusion_retains_native_maps);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_structured_two_step_continuation_uses_common_result);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_taylor_continuation_keeps_hull_and_time);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_no_implicit_loss_of_structured_continuation);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_equation_continuation_preserves_validated_mapping);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_equation_continuation_retains_prior_input_parameters);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_nonautonomous_equation_continuation_uses_absolute_time);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_constant_equation_parameters_are_not_resampled);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_nonautonomous_inclusion_fixed_parameters_and_switching_inputs);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_timed_inclusion_rejects_unsupported_capabilities_and_domains);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_timed_high_order_inclusion_preserves_constant_parameters_and_inputs);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_timed_high_order_rejects_missing_structural_capability);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_equation_then_timed_inclusion_preserves_constant_parameter);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_request_owns_converted_function_after_source_lifetime);
    ARIADNE_TESTING_ADD_TEST(TestValidatedStepIntegrator, test_reject_invalid_request);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
