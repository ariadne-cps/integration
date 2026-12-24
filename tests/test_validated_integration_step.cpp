/***************************************************************************
 *            test_validated_integration_step.cpp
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

/** @file test_validated_integration_step.cpp
 *  @brief Verify one numerical result contract for ordinary and set-valued flows.
 */

#include <stdexcept>

#include "../src/native_parameter_step.hpp"
#include "function/symbolic_function.hpp"
#include "integration/integration_step_adapters.hpp"
#include "integration/validated_integration_request.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

class TestValidatedIntegrationStep : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    Void test_single_valued_flow_preserves_patch() {
        // x'=1, X0=[0,1/8], h=1/32. The entire tube and the
        // endpoint must be certified; the original time-dependent
        // flow patch must still be available after box projection.
        EffectiveVectorMultivariateFunction f = {
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto flow = solver.flow_step(f, initial, h, bound);
        const auto step = validated_integration_step(
            flow, Interval<StepSizeType>(StepSizeType(0u), h));

        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0_x, 0.15625_x}
        }),
            cast_exact_box(step.reach()))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(step.has_reach_models());
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models()[0u].domain(), flow.domain());
        ARIADNE_TESTING_PROVE(step.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), initial.dimension());
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.03125_x, 0.15625_x}
        }),
            cast_exact_box(UpperBoxType(step.evolve_model().range())))));
        ARIADNE_TESTING_PROVE(step.has_representation());
        const auto* restored = step.representation_as<FlowStepModelType>();
        ARIADNE_TESTING_PROVE(restored != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(restored->domain(), flow.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(restored->argument_size(), 2u);
        ARIADNE_TESTING_PROVE(step.representation_as<SelectedInclusionStep>() == nullptr);

        // The box enclosures and the structured certificates must agree.
        // An undersized reach bound cannot be advertised as the hull of a
        // certified full-time flow; likewise for the endpoint map.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(
                                          h, UpperBoxType({
                                                 {0.0625_x, 0.15625_x}
        }),
                                          step.evolve(),
                                          {}, step.reach_models(), step.evolve_model(), StepSizeType(0u), 1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(
                                          h, step.reach(), UpperBoxType({
                                                               {0.0625_x, 0.15625_x}
        }),
                                          {}, step.reach_models(), step.evolve_model(), StepSizeType(0u), 1u));

        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      validated_integration_step(
                                          flow, Interval<StepSizeType>(StepSizeType(0u), StepSizeType(0.0625_x))));
        // The autonomous model's [0,h] time is local. Nonautonomous models
        // must not falsely reinterpret that time domain as absolute.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      validated_integration_step(
                                          flow, Interval<StepSizeType>(StepSizeType(0u), h),
                                          StepSizeType(0.5_x), std::nullopt, true));
    }

    //! \brief Malformed structured certificates are rejected at construction.
    Void test_reject_inconsistent_structured_certificates() {
        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto flow = solver.flow_step(field, initial, h, bound);
        const auto native = validated_integration_step(
            flow, Interval<StepSizeType>(StepSizeType(0u), h));
        const ValidatedVectorMultivariateFunctionPatch full = flow;
        const UpperBoxType wide({
            {-1, 1},
            {-1, 1}
        });

        // A reach model whose result size differs from the reach box is rejected.
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument,
            ValidatedIntegrationStep(h, wide, wide, {}, native.reach_models(), std::nullopt, StepSizeType(0u), 1u),
            "incompatible state or time coordinates");
        // A time index beyond the model arguments is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(h, native.reach(), native.evolve(),
                                                               {}, native.reach_models(), native.evolve_model(),
                                                               StepSizeType(0u), 5u));
        // A gap between consecutive reach patches is rejected.
        const auto early = restriction(full, product(
                                                 BoxDomainType(initial), IntervalDomainType(0.0_x, 0.015625_x)));
        const auto late = restriction(full, product(
                                                BoxDomainType(initial), IntervalDomainType(0.0234375_x, 0.03125_x)));
        List<ValidatedVectorMultivariateFunctionPatch> gappy;
        gappy.append(early);
        gappy.append(late);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(h, native.reach(), native.evolve(),
                                                               {}, gappy, native.evolve_model(),
                                                               StepSizeType(0u), 1u));
        // An endpoint model with the wrong state dimension is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(h, wide, wide,
                                                               {}, {}, native.evolve_model(),
                                                               StepSizeType(0u), std::nullopt));
        // A box-only step has no structured reach sections.
        const ValidatedIntegrationStep box_only(h, native.reach(), native.evolve());
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, box_only.reach_sections(StepSizeType(0u)));
        // A section time outside the step is rejected.
        ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range, native.reach_sections(native.final_time() + h));
        // NaN is unordered and cannot belong to any certified reach interval.
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::out_of_range, native.reach_sections(StepSizeType::nan()),
            "No certified reach patch contains the requested time");
    }

    Void test_piecewise_reach_sections_cover_every_time() {
        // Two consecutive restrictions of one certified flow cover the
        // whole step and both certify the section at the shared boundary.
        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        const StepSizeType half(0.015625_x);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto flow = solver.flow_step(field, initial, h, bound);
        const auto native = validated_integration_step(
            flow, Interval<StepSizeType>(StepSizeType(0u), h));

        const ValidatedVectorMultivariateFunctionPatch full = flow;
        const auto first_half = restriction(full, product(
                                                      BoxDomainType(initial), IntervalDomainType(0.0_x, 0.015625_x)));
        const auto last_half = restriction(full, product(
                                                     BoxDomainType(initial), IntervalDomainType(0.015625_x, 0.03125_x)));

        List<ValidatedVectorMultivariateFunctionPatch> pieces;
        pieces.append(first_half);
        pieces.append(last_half);
        const ValidatedIntegrationStep step(
            h, native.reach(), native.evolve(), {}, pieces,
            native.evolve_model(), StepSizeType(0u), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_sections(StepSizeType(0u)).size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_sections(half).size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_sections(h).size(), 1u);

        const auto left = step.reach_sections(StepSizeType(0.0078125_x));
        const auto right = step.reach_sections(StepSizeType(0.0234375_x));
        ARIADNE_TESTING_EXPECT_EQUAL(left.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(right.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(left[0u].domain(), BoxDomainType(initial));
        ARIADNE_TESTING_EXPECT_EQUAL(right[0u].domain(), BoxDomainType(initial));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0078125_x, 0.1328125_x}
        }),
            cast_exact_box(UpperBoxType(left[0u].range())))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.0234375_x, 0.1484375_x}
        }),
            cast_exact_box(UpperBoxType(right[0u].range())))));

        // A partial tube must not pretend to provide certified time
        // sections for an entire step, even if its overall box is sound.
        List<ValidatedVectorMultivariateFunctionPatch> incomplete;
        incomplete.append(first_half);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(h, native.reach(), native.evolve(),
                                                               {}, incomplete, native.evolve_model(),
                                                               StepSizeType(0u), 1u));

        // The same local-time patch cannot be passed off as a reach
        // whose time coordinates are absolute around physical t=1/2.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(h, native.reach(), native.evolve(),
                                                               {}, pieces, native.evolve_model(),
                                                               StepSizeType(0.5_x), 1u));
    }

    Void test_overlapping_reach_patches_keep_independent_parameter_domains() {
        // The same certified flow restricted to overlapping time windows,
        // with an extra independent parameter in one patch. The parameter
        // is not a new system state and does not affect the field; embedding
        // solely exercises preservation of heterogeneous patch domains.
        const EffectiveVectorMultivariateFunction field = {
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        const StepSizeType t0(0.5_x);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto flow = solver.flow_step(field, initial, h, bound);
        const auto native = validated_integration_step(
            flow, Interval<StepSizeType>(StepSizeType(0u), h));
        const ValidatedVectorMultivariateFunctionPatch full = flow;

        const auto early = restriction(full, product(
                                                 BoxDomainType(initial), IntervalDomainType(0.0_x, 0.0234375_x)));
        const BoxDomainType new_parameters({
            {-0.125_x, 0.125_x}
        });
        const auto late = embed(restriction(full, product(
                                                      BoxDomainType(initial), IntervalDomainType(0.0078125_x, 0.03125_x))),
                                new_parameters);

        // Different argument counts and a shared time index (index 1)
        // despite the extra parameter placed after time in the later slab.
        List<ValidatedVectorMultivariateFunctionPatch> pieces;
        pieces.append(early);
        pieces.append(late);
        auto unordered = pieces;
        unordered.append(early);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(h, native.reach(), native.evolve(), {}, unordered,
                                                               native.evolve_model(), t0, 1u, false, ExactBoxType(0u), t0));
        const ValidatedIntegrationStep step(
            h, native.reach(), native.evolve(), {}, pieces,
            native.evolve_model(), t0, 1u, false, ExactBoxType(0u), t0);

        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), t0);
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), StepSizeType(0.53125_x));
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_time_offset(), t0);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_sections(t0).size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(
            step.reach_sections(StepSizeType(0.53125_x)).size(), 1u);

        const auto overlap = step.reach_sections(StepSizeType(0.515625_x));
        ARIADNE_TESTING_EXPECT_EQUAL(overlap.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(overlap[0u].argument_size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(overlap[1u].argument_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(overlap[0u].domain(), BoxDomainType(initial));
        ARIADNE_TESTING_EXPECT_EQUAL(
            overlap[1u].domain(), product(BoxDomainType(initial), new_parameters));
        for (const auto& section: overlap) {
            ARIADNE_TESTING_PROVE(definitely(subset(
                ExactBoxType({
                    {0.015625_x, 0.140625_x}
            }),
                cast_exact_box(UpperBoxType(section.range())))));
        }

        // Each slab's non-time domain is independent of the endpoint and
        // of the other slab. The late input axis follows numerical time.
        using X = FloatDPBounds;
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-10);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        const auto coordinate = factory.create_coordinate(initial, 0u);
        const auto clock = coordinate + X(t0, dp);
        auto parameters = factory.create_zeros(1u, initial);
        parameters[0u] = X(2u, dp) - coordinate;
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_parameter_domain(0u), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_parameter_domain(1u), product(initial, new_parameters));
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_added_parameter_domain(0u, initial).dimension(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_added_parameter_domain(1u, initial), new_parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(step.endpoint_added_parameter_domain(initial).dimension(), 0u);
        const auto early_clock = step.lift_map_to_reach_parameter_domain(0u, clock);
        const auto late_clock = step.lift_map_to_reach_parameter_domain(1u, clock);
        const auto early_parameters = step.lift_map_to_reach_parameter_domain(0u, parameters);
        const auto late_parameters = step.lift_map_to_reach_parameter_domain(1u, parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(early_clock.domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(early_parameters.domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(late_clock.domain(), overlap[1u].domain());
        ARIADNE_TESTING_EXPECT_EQUAL(late_parameters.domain(), overlap[1u].domain());
        for (const X& x: {X(0u, dp), X(0.125_x, dp)}) {
            const Vector<X> a(1u, x);
            for (const X& u: {X(-0.125_x, dp), X(0.125_x, dp)}) {
                const Vector<X> b({x, u});
                ARIADNE_TESTING_PROVE(refines(x + X(t0, dp), early_clock(a)));
                ARIADNE_TESTING_PROVE(refines(x + X(t0, dp), late_clock(b)));
                ARIADNE_TESTING_PROVE(refines(X(2u, dp) - x, early_parameters(a)[0u]));
                ARIADNE_TESTING_PROVE(refines(X(2u, dp) - x, late_parameters(b)[0u]));
                const auto sum = late_clock(b) + late_parameters(b)[0u];
                ARIADNE_TESTING_PROVE(refines(X(t0, dp) + X(2u, dp), sum));
                ARIADNE_TESTING_PROVE(sum.upper_raw() - sum.lower_raw() < FloatDP(ExactDouble(1e-8), dp));
            }
        }
        // The late chart is too large for the early slab, even though its
        // first interval matches exactly. Reject before indexing.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.reach_added_parameter_domain(0u, late_clock.domain()));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.lift_map_to_reach_parameter_domain(0u, late_clock));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.lift_map_to_reach_parameter_domain(0u, late_parameters));
        const ExactBoxType wrong{
            {-1, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.reach_added_parameter_domain(1u, wrong));
        ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range, step.reach_parameter_domain(2u));
        ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range,
                                      step.lift_map_to_reach_parameter_domain(2u, clock));
        const ValidatedIntegrationStep boxes(h, native.reach(), native.evolve());
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, boxes.reach_parameter_domain(0u));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                                      boxes.lift_map_to_reach_parameter_domain(0u, parameters));

        const auto early_elapsed = step.reach_elapsed_time_map(0u);
        const auto late_elapsed = step.reach_elapsed_time_map(1u);
        const auto early_physical_clock = step.reach_clock_map(0u, clock);
        const auto late_physical_clock = step.reach_clock_map(1u, clock);
        const auto full_parameters = step.lift_map_to_reach_domain(1u, parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(early_elapsed.domain(), early.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(late_elapsed.domain(), late.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(early_physical_clock.domain(), early.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(late_physical_clock.domain(), late.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(full_parameters.domain(), late.domain());
        const X elapsed(0.015625_x, dp);
        const X x(0.125_x, dp);
        const Vector<X> early_sample({x, elapsed});
        const Vector<X> late_sample({x, elapsed, X(-0.125_x, dp)});
        ARIADNE_TESTING_PROVE(refines(elapsed, early_elapsed(early_sample)));
        ARIADNE_TESTING_PROVE(refines(elapsed, late_elapsed(late_sample)));
        ARIADNE_TESTING_PROVE(refines(x + X(t0, dp) + elapsed, early_physical_clock(early_sample)));
        ARIADNE_TESTING_PROVE(refines(x + X(t0, dp) + elapsed, late_physical_clock(late_sample)));
        ARIADNE_TESTING_PROVE(refines(X(2u, dp) - x, full_parameters(late_sample)[0u]));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, step.reach_clock_map(0u, late_clock));
        ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range, step.reach_elapsed_time_map(2u));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, boxes.reach_clock_map(0u, clock));

        const auto early_only = step.reach_sections(StepSizeType(0.50390625_x));
        const auto late_only = step.reach_sections(StepSizeType(0.52734375_x));
        ARIADNE_TESTING_EXPECT_EQUAL(early_only.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(late_only.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(early_only[0u].domain(), BoxDomainType(initial));
        ARIADNE_TESTING_EXPECT_EQUAL(
            late_only[0u].domain(), product(BoxDomainType(initial), new_parameters));
    }

    //! \brief Full reach maps preserve interior and leading time coordinates.
    Void test_reach_clock_maps_time_coordinates() {
        using X = FloatDPBounds;
        const ExactBoxType carried{
            {-0.125_x, 0.125_x},
            {       1,       2}
        };
        const ExactBoxType fresh{
            {-1, 1}
        };
        const StepSizeType start(2u), h(0.125_x);
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-10);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        const auto endpoint = factory.create_projection(carried, range(0u, 1u));
        const UpperBoxType state_box(endpoint.range());
        const auto a = factory.create_coordinate(carried, 0u);
        const auto b = factory.create_coordinate(carried, 1u);
        // The physical clock is deliberately distinct from numerical start.
        const auto clock = a + b + X(5u, dp);
        auto parameters = factory.create_zeros(2u, carried);
        parameters[0u] = a - b;
        parameters[1u] = b;

        for (const StepSizeType& offset: {StepSizeType(0u), StepSizeType(0.5_x), start}) {
            for (SizeType time = 0u; time != 4u; ++time) {
                const auto non_time = product(carried, fresh);
                ExactBoxType domain(4u);
                for (SizeType i = 0u; i != non_time.dimension(); ++i) {
                    domain[i < time ? i : i + 1u] = non_time[i];
                }
                domain[time] = IntervalDomainType(start - offset, start + h - offset);
                const auto state = factory.create_projection(domain, time == 0u ? range(1u, 2u) : range(0u, 1u));
                const ValidatedIntegrationStep step(h, state_box, state_box, {},
                                                    List<ValidatedVectorMultivariateFunctionPatch>{state}, endpoint,
                                                    start, time, false, ExactBoxType(0u), offset);
                const auto elapsed = step.reach_elapsed_time_map(0u);
                const auto physical_clock = step.reach_clock_map(0u, clock);
                const auto lifted = step.lift_map_to_reach_domain(0u, parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(elapsed.domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(physical_clock.domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(lifted.domain(), domain);
                for (const StepSizeType& dt: {StepSizeType(0u), hlf(h), h}) {
                    for (const X& input: {X(-1, dp), X(1, dp)}) {
                        const Vector<X> values({X(0.125_x, dp), X(2u, dp), input});
                        Vector<X> sample(4u, X(0u, dp));
                        for (SizeType i = 0u; i != non_time.dimension(); ++i) {
                            sample[i < time ? i : i + 1u] = values[i];
                        }
                        sample[time] = X(start - offset + dt, dp);
                        ARIADNE_TESTING_PROVE(refines(X(dt, dp), elapsed(sample)));
                        ARIADNE_TESTING_PROVE(refines(values[0u] + values[1u] + X(5u, dp) + X(dt, dp),
                                                      physical_clock(sample)));
                        ARIADNE_TESTING_PROVE(refines(values[0u] - values[1u], lifted(sample)[0u]));
                        ARIADNE_TESTING_PROVE(refines(values[1u], lifted(sample)[1u]));
                        const auto joint = physical_clock(sample) - lifted(sample)[1u];
                        ARIADNE_TESTING_PROVE(refines(values[0u] + X(5u, dp) + X(dt, dp), joint));
                        ARIADNE_TESTING_PROVE(joint.upper_raw() - joint.lower_raw() < FloatDP(ExactDouble(1e-8), dp));
                        if (dt == h) {
                            const Vector<X> endpoint_sample({values[0u], values[1u]});
                            ARIADNE_TESTING_PROVE(refines(values[0u] + values[1u] + X(5u, dp) + X(h, dp),
                                                          step.endpoint_clock_map(clock)(endpoint_sample)));
                        }
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models()[0u].domain(), domain);
                ARIADNE_TESTING_EXPECT_EQUAL(clock.domain(), carried);
            }
        }
    }

    Void test_set_valued_taylor_step_retains_structure() {
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        const BoxDomainType states({
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType inputs({
            {-1.0_x, 1.0_x}
        });
        ValidatedInputFieldBoxAdapterDP field(f, inputs, states);
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorMultifunctionIntegrator solver;
        const auto step = solver.step(ValidatedIntegrationRequest(field, initial, h, bound));

        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.reach()))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(step.has_reach_models());
        ARIADNE_TESTING_PROVE(step.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().argument_size(), 2u);
        ARIADNE_TESTING_PROVE(not step.has_representation());
    }

    Void test_structured_inclusion_retains_parameter_maps() {
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction f =
            EffectiveVectorMultivariateFormulaFunction(
                2u, Vector<EffectiveFormula>{u});
        const BoxDomainType states({
            {-1.0_x, 1.0_x}
        });
        const BoxDomainType inputs({
            {-1.0_x, 1.0_x}
        });
        ValidatedInputFieldBoxAdapterDP field(f, inputs, states);
        const ExactBoxType initial({
            {0.0_x, 0.125_x}
        });
        const UpperBoxType bound({
            {-1.0_x, 1.0_x}
        });
        const StepSizeType h(0.03125_x);
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10),
                                    lipschitz_tolerance = 0.5_x, order = 8);
        SelectedParametricMultifunctionIntegrator solver(
            base, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()));
        const auto native = solver.structured_step(field, initial, h, bound);
        const auto step = validated_integration_step(native);

        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.reach()))));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {-0.03125_x, 0.15625_x}
        }),
            cast_exact_box(step.evolve()))));
        ARIADNE_TESTING_PROVE(step.has_reach_models());
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), native.reach_models.size());
        ARIADNE_TESTING_PROVE(step.has_evolve_model());
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), native.evolve_model.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(
            step.evolve_model().argument_size(), native.evolve_model.argument_size());
        const auto* restored = step.representation_as<SelectedInclusionStep>();
        ARIADNE_TESTING_PROVE(restored != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(restored->time_step, native.time_step);
        ARIADNE_TESTING_EXPECT_EQUAL(
            restored->evolve_model.domain(), native.evolve_model.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(
            restored->reach_models.size(), native.reach_models.size());
        ARIADNE_TESTING_PROVE(step.representation_as<FlowStepModelType>() == nullptr);
    }

    Void test_fixed_parameter_metadata_matches_structured_maps() {
        // x'=p, [x0,t,p] arguments: the fresh flow has time BEFORE p,
        // whereas its endpoint has [x0,p]. Both layouts must be checked.
        const auto p0 = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {p0};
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
        const StepSizeType h(0.03125_x);
        const Interval<StepSizeType> times(t0, t0 + h);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
        const auto flow = solver.flow_step(field, initial, times, parameters, bound);
        const auto native = validated_integration_step(flow, times, t0, 1u, true, parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(native.constant_parameter_domain(), parameters);
        const auto sections = native.reach_sections(t0 + h);
        ARIADNE_TESTING_EXPECT_EQUAL(sections.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(sections[0u].domain(), product(initial, parameters));
        ARIADNE_TESTING_PROVE(definitely(subset(
            ExactBoxType({
                {0.00390625_x, 0.1328125_x}
        }),
            cast_exact_box(native.evolve()))));

        // Even with enough total coordinates, time cannot occupy a state slot.
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument,
            ValidatedIntegrationStep(h, native.reach(), native.evolve(), {}, native.reach_models(),
                                     std::nullopt, t0, 0u, true, parameters),
            "too few state or fixed-parameter coordinates");

        const ExactBoxType changed({
            {0.125_x, 0.5_x}
        });
        const ExactBoxType missing_coordinate({
            {0.125_x, 0.25_x},
            {0.125_x, 0.25_x}
        });
        for (const auto& wrong: {changed, missing_coordinate}) {
            // Isolate reach and endpoint validation so one cannot mask a
            // missing check in the other. A box-only result may retain p
            // as metadata without pretending it has correlated maps.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          ValidatedIntegrationStep(h, native.reach(), native.evolve(),
                                                                   {}, native.reach_models(), std::nullopt, t0, 1u, true, wrong));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          ValidatedIntegrationStep(h, native.reach(), native.evolve(),
                                                                   {}, {}, native.evolve_model(), t0, std::nullopt, true, wrong));
        }
    }

    //! \brief Compare local result metadata with the actual dispatched numerical chart.
    Void test_local_step_metadata_contract() {
        using namespace IntegrationDetail;
        const StepSizeType start(2u), h(0.125_x);
        const UpperBoxType box{
            {-1, 1}
        };
        const ExactBoxType fixed{
            {1, 2}
        };
        const ExactBoxType wrong{
            {1, 3}
        };
        const auto result = [&](const StepSizeType& duration, const StepSizeType& origin,
                                bool explicit_time, const ExactBoxType& parameters) {
            return ValidatedIntegrationStep(duration, box, box, {}, {}, std::nullopt,
                                            origin, std::nullopt, explicit_time, parameters);
        };
        const auto check = [&](const ValidatedIntegrationStep& local, LocalDurationContract contract) {
            validate_local_step_metadata(local, start, h, contract, true, fixed, "Mismatched numerical chart");
        };
        // Exact and adaptive requests both accept the full duration.
        check(result(h, start, true, fixed), LocalDurationContract::Exact);
        check(result(h, start, true, fixed), LocalDurationContract::AtMost);
        check(result(hlf(h), start, true, fixed), LocalDurationContract::AtMost);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      check(result(hlf(h), start, true, fixed), LocalDurationContract::Exact));
        for (const auto contract: {LocalDurationContract::Exact, LocalDurationContract::AtMost}) {
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          check(result(h + h, start, true, fixed), contract));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          check(result(h, StepSizeType(0u), true, fixed), contract));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          check(result(h, start, false, fixed), contract));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          check(result(h, start, true, wrong), contract));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          check(result(h, start, true, ExactBoxType(0u)), contract));
        }

        // A numerical elapsed-time chart has origin zero even when its
        // fixed conditioning axes carry an absolute initial clock.
        const auto elapsed = result(h, StepSizeType(0u), true, fixed);
        validate_local_step_metadata(elapsed, StepSizeType(0u), h,
                                     LocalDurationContract::Exact, true, fixed, "Mismatched elapsed chart");
        // An autonomous numerical chart can still have a nonzero origin.
        const auto autonomous = result(h, start, false, ExactBoxType(0u));
        validate_local_step_metadata(autonomous, start, h,
                                     LocalDurationContract::Exact, false, ExactBoxType(0u), "Mismatched autonomous chart");
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      validate_local_step_metadata(autonomous, start, h,
                                                                   LocalDurationContract::Exact, true, ExactBoxType(0u), "Mismatched explicit-time flag"));
    }

    //! \brief Carry auxiliaries and the absolute clock over fresh endpoint axes.
    Void test_endpoint_continuation_maps() {
        using X = FloatDPBounds;
        const ExactBoxType carried{
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType extra{
            {-1, 1},
            { 2, 3}
        };
        const auto domain = product(carried, extra);
        const StepSizeType h(0.125_x), start(5u);
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-10);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));
        const auto endpoint = factory.create_projection(domain, range(0u, 1u));
        const auto state_box = UpperBoxType(endpoint.range());
        const ValidatedIntegrationStep step(h, state_box, state_box, {}, {}, endpoint, start);
        const auto coordinate = factory.create_coordinate(carried, 0u);
        const auto clock = coordinate + X(start, dp);
        auto parameters = factory.create_zeros(1u, carried);
        parameters[0u] = X(2u, dp) - coordinate;
        ARIADNE_TESTING_EXPECT_EQUAL(step.endpoint_added_parameter_domain(carried), extra);
        const auto advanced = step.endpoint_clock_map(clock);
        const auto lifted = step.lift_map_to_endpoint_domain(parameters);
        const auto repeated = step.endpoint_clock_map(clock);
        ARIADNE_TESTING_EXPECT_EQUAL(clock.domain(), carried);
        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(advanced.domain(), domain);
        ARIADNE_TESTING_EXPECT_EQUAL(lifted.domain(), domain);
        for (const X& x: {X(-0.125_x, dp), X(0.125_x, dp)}) {
            for (const X& u: {X(-1, dp), X(1, dp)}) {
                const Vector<X> sample({x, u, X(2u, dp)});
                ARIADNE_TESTING_PROVE(refines(x + X(start + h, dp), advanced(sample)));
                ARIADNE_TESTING_PROVE(refines(x + X(start + h, dp), repeated(sample)));
                ARIADNE_TESTING_PROVE(repeated(sample).upper_raw() == advanced(sample).upper_raw());
                ARIADNE_TESTING_PROVE(repeated(sample).lower_raw() == advanced(sample).lower_raw());
                const Vector<X> original_sample(1u, x);
                ARIADNE_TESTING_PROVE(refines(x + X(start, dp), clock(original_sample)));
                ARIADNE_TESTING_PROVE(refines(X(2u, dp) - x, lifted(sample)[0u]));
                const auto sum = advanced(sample) + lifted(sample)[0u];
                ARIADNE_TESTING_PROVE(refines(X(start + h, dp) + X(2u, dp), sum));
                ARIADNE_TESTING_PROVE(sum.upper_raw() - sum.lower_raw() < FloatDP(ExactDouble(1e-8), dp));
            }
        }
        const auto same = step.lift_map_to_endpoint_domain(advanced);
        ARIADNE_TESTING_EXPECT_EQUAL(same.domain(), domain);
        ARIADNE_TESTING_EXPECT_EQUAL(step.endpoint_added_parameter_domain(domain).dimension(), 0u);
        const ExactBoxType wrong{
            {-1, 1}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.endpoint_added_parameter_domain(wrong));
        const auto oversized = product(domain, carried);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.endpoint_added_parameter_domain(oversized));
        // A valid prefix followed by an extra coordinate must be rejected
        // before any out-of-bounds access, through every public entry point.
        const auto oversized_scalar = factory.create_coordinate(oversized, 0u);
        const auto oversized_vector = factory.create_projection(oversized, range(0u, 1u));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.lift_map_to_endpoint_domain(oversized_scalar));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.lift_map_to_endpoint_domain(oversized_vector));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.endpoint_clock_map(oversized_scalar));
        const ExactBoxType wrong_last{
            {-0.125_x, 0.125_x},
            {      -1,       1},
            {       2,       4}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.endpoint_added_parameter_domain(wrong_last));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      step.endpoint_clock_map(factory.create_coordinate(wrong, 0u)));
        const ValidatedIntegrationStep boxes(h, state_box, state_box);
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, boxes.endpoint_clock_map(clock));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, boxes.lift_map_to_endpoint_domain(parameters));
    }

    Void test_reject_inconsistent_basic_result() {
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(
                                          StepSizeType(0u), UpperBoxType({
                                                                {-1.0_x, 1.0_x}
        }),
                                          UpperBoxType({{-1.0_x, 1.0_x}})));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ValidatedIntegrationStep(
                                          StepSizeType(0.03125_x), UpperBoxType({
                                                                       {-1.0_x, 1.0_x}
        }),
                                          UpperBoxType({{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}})));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_validated_integration_step");
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_single_valued_flow_preserves_patch);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_piecewise_reach_sections_cover_every_time);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_overlapping_reach_patches_keep_independent_parameter_domains);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_reach_clock_maps_time_coordinates);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_set_valued_taylor_step_retains_structure);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_structured_inclusion_retains_parameter_maps);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_fixed_parameter_metadata_matches_structured_maps);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_local_step_metadata_contract);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_endpoint_continuation_maps);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_reject_inconsistent_basic_result);
    ARIADNE_TESTING_ADD_TEST(TestValidatedIntegrationStep, test_reject_inconsistent_structured_certificates);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
