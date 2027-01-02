/***************************************************************************
 *            tests/test_series_evidence.cpp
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

/** @file tests/test_series_evidence.cpp
 *  @brief Classical, self-bounding and graded SERIES evidence and continuation regressions.
 */

#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../src/coordinated_accuracy_controller.hpp"
#include "../src/native_parameter_step.hpp"
#include "../src/native_interval_affine_frame.hpp"
#include "../src/native_affine_completion.hpp"
#include "../src/step_orchestration.hpp"
#include "../src/numerical_producer.hpp"
#include "../src/affine_step_profile.hpp"
#include "../src/bounding_search_context.hpp"
#include "../src/posterior_flow_evidence.hpp"
#include "../src/series_flow_evidence.hpp"
#include "../src/picard_flow_evidence.hpp"
#include "function/formula.hpp"
#include "function/taylor_function.hpp"
#include "integration/posterior_correction.hpp"
#include "integration/coordinated_integration_controller.hpp"
#include "ariadne-integration.hpp"
#include "ariadne-testing.hpp"
#include "logging/test_runner.hpp"
#include "native_parameter_test_support.hpp"
#include "native_proof_test_fixture.hpp"

using namespace Ariadne;

namespace {

using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPBounds;
using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPModel;
using Ariadne::Testing::NativeParameterSupport::native_test_error;
using Ariadne::Testing::NativeParameterSupport::NativeProofFixture;
using IntegrationDetail::NativeParameterStepTrial;
using IntegrationDetail::certify_native_parameter_step;

//! \brief Shared reference polynomial and real classical centre derivatives.
//! \details The state chart of the SERIES polynomial is not the original
//! carried parameter chart. Only the original state mapping is split.
struct ClassicalSeriesCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    IntegrationDetail::SeriesDerivatives centre;
    NativeParameterTestDPModel point;
    IntegrationDetail::NativeParameterAdditiveMaps composed;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

class TestSeriesEvidence : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Both real SERIES recurrences expose centre and range evidence
    //! independently, using exactly the existing global assembly.
    void test_series_evidence() {
        using namespace Ariadne::IntegrationDetail;
        const auto coordinate = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(coordinate)});
        const ExactBoxType initial{{0.0_x, 0.125_x}};
        const StepSizeType duration(0.125_x);
        const ExactIntervalType time_interval(0u, duration);
        const SeriesFlowChart chart{initial, time_interval, ExactBoxType(0u)};
        const UpperBoxType global_bound{{-0.125_x, 0.25_x}};
        const UpperBoxType tighter_bound{{0.0_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const DegreeType spatial_degree = 3u;
        const DegreeType temporal_degree = 3u;
        const DegreeType truncation_degree = 3u;

        const auto centre = classical_series_centre_derivatives(field, chart, truncation_degree);
        const auto ranges = classical_series_range_derivatives(field, chart, global_bound, truncation_degree);
        const auto narrower_ranges = classical_series_range_derivatives(field, chart, tighter_bound, truncation_degree);
        // Both boxes enclose every needed forward trajectory for x'=x^2.
        // Narrower evidence is obtained without recomputing the centre jet.
        const MultiIndex time_index{0u, 3u};
        const NativeParameterTestDPBounds broad_coefficient = ranges[0u][time_index];
        const NativeParameterTestDPBounds narrow_coefficient = narrower_ranges[0u][time_index];
        ARIADNE_TESTING_PROVE(refines(narrow_coefficient, broad_coefficient));

        std::optional<SeriesAssemblyEvidence> classical_evidence;
        const auto assembled = assemble_classical_series(chart, centre, ranges, sweeper, &classical_evidence);
        ARIADNE_TESTING_REQUIRE(classical_evidence.has_value());
        const TaylorSeriesIntegrator taylor(sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(truncation_degree));
        const auto ordinary = taylor.flow_step(field, initial, duration, global_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(assembled.domain(), ordinary.domain());
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(assembled.range()), UpperBoxType(ordinary.range())));
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(ordinary.range()), UpperBoxType(assembled.range())));

        const Vector<Procedure<ValidatedNumber>> procedure(field);
        const auto graded_centre = graded_series_centre_derivatives(procedure, chart, spatial_degree, temporal_degree);
        const auto graded_ranges = graded_series_range_derivatives(procedure, chart, global_bound, spatial_degree, temporal_degree);
        std::optional<SeriesAssemblyEvidence> graded_evidence;
        const auto graded_model = assemble_graded_series(chart, graded_centre, graded_ranges, sweeper,
                                                         spatial_degree, temporal_degree, &graded_evidence);
        ARIADNE_TESTING_REQUIRE(graded_evidence.has_value());
        const GradedTaylorSeriesIntegrator graded(StepMaximumError(1.0), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(spatial_degree), MinimumTemporalOrder(temporal_degree),
            MaximumSpacialOrder(spatial_degree), MaximumTemporalOrder(temporal_degree));
        const auto ordinary_graded = graded.flow_step(field, initial, duration, global_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(graded_model.domain(), ordinary_graded.domain());
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(graded_model.range()), UpperBoxType(ordinary_graded.range())));
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(ordinary_graded.range()), UpperBoxType(graded_model.range())));

        // The native assembly's optional observer sees exactly the
        // coefficient evidence before cleanup and uniformization.
        const auto check_evidence = [&](const SeriesAssemblyEvidence& captured,
                                        const SeriesCoefficientEvidence& reevaluated) {
            ARIADNE_TESTING_EXPECT_EQUAL(captured.point.domain(), reevaluated.reference_domain);
            ARIADNE_TESTING_EXPECT_EQUAL(captured.coefficients.reference_domain, reevaluated.reference_domain);
            ARIADNE_TESTING_REQUIRE(captured.coefficients.coefficients.size() == reevaluated.coefficients.size());
            for (SizeType i = 0u; i != reevaluated.coefficients.size(); ++i) {
                const auto& observed = captured.coefficients.coefficients[i];
                const auto& expected = reevaluated.coefficients[i];
                ARIADNE_TESTING_REQUIRE(observed.size() == expected.size());
                for (SizeType j = 0u; j != expected.size(); ++j) {
                    ARIADNE_TESTING_PROVE(observed[j].first == expected[j].first);
                    ARIADNE_TESTING_PROVE(refines(observed[j].second, expected[j].second));
                    ARIADNE_TESTING_PROVE(refines(expected[j].second, observed[j].second));
                }
                ARIADNE_TESTING_PROVE(captured.point.model(i).error().raw() == FloatDP(0u, dp));
            }
        };
        check_evidence(*classical_evidence, classical_series_coefficients(chart, centre, ranges));
        check_evidence(*graded_evidence, graded_series_coefficients(chart, graded_centre, graded_ranges,
            spatial_degree, temporal_degree));

        // Independently check the same forward flow at a nonzero endpoint.
        const NativeParameterTestDPBounds exact = NativeParameterTestDPBounds(0.125_x, dp) / (NativeParameterTestDPBounds(1u, dp) - NativeParameterTestDPBounds(0.125_x, dp) * NativeParameterTestDPBounds(duration, dp));
        const Vector<NativeParameterTestDPBounds> argument{NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(duration, dp)};
        const NativeParameterTestDPBounds classical_value = assembled(argument)[0u];
        const NativeParameterTestDPBounds graded_value = graded_model(argument)[0u];
        ARIADNE_TESTING_PROVE(refines(exact, classical_value));
        ARIADNE_TESTING_PROVE(refines(exact, graded_value));
        for (const auto* captured : {&*classical_evidence, &*graded_evidence}) {
            const auto radii = series_polynomial_error(captured->point, captured->coefficients,
                product(initial, chart.time, chart.parameters));
            ARIADNE_TESTING_REQUIRE(radii.has_value());
            ARIADNE_TESTING_REQUIRE(radii->size() == 1u);
            const auto radius = (*radii)[0u];
            const NativeParameterTestDPBounds enclosure = captured->point(argument)[0u] + NativeParameterTestDPBounds(-radius, radius);
            ARIADNE_TESTING_PROVE(refines(exact, enclosure));
        }
    }

    //! \brief Real classical SERIES coefficient errors at the requested h.
    //! \details For x'=-x^2, x0=p(1-p), p in [0,1], every trajectory
    //! with initial value x0 in [0,u] remains in [0,u]. This supplies
    //! an independent analytic a priori bound, including the straight
    //! segments from the single global expansion centre x0=1/4.
    //! Use the legacy order-two polynomial selected with reference
    //! derivative bound [-1/2,1/2], held fixed throughout each trial.
    void test_classical_series_partition_proof() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto coordinates = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
        const auto parameter = coordinates.get(0u);
        const NativeParameterTestDPModel initial_map({parameter - sqr(parameter)});
        const ValidatedVectorMultivariateFunctionPatch mapping(initial_map);
        const auto coordinate = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{-sqr(coordinate)});
        const ExactBoxType reference_initial{{0.0_x, 0.5_x}};
        const UpperBoxType reference_bound{{-0.5_x, 0.5_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        // flow() integrates the field jet and increases its total degree
        // by one. A degree-one field jet is the intended degree-two flow
        // polynomial (including its second-order remainder coefficients).
        const DegreeType field_jet_degree = 1u;
        const StepSizeType requested(0.125_x), smaller(0.0625_x), floor_duration(0.03125_x);
        const FloatDP tolerance(0.03125_x, dp);
        SizeType preparations = 0u;
        const auto prepare = [&](const StepSizeType& duration) {
            ++preparations;
            const SeriesFlowChart reference_chart{reference_initial, ExactIntervalType(0u, duration), ExactBoxType(0u)};
            auto centre = classical_series_centre_derivatives(field, reference_chart, field_jet_degree);
            const auto ranges = classical_series_range_derivatives(field, reference_chart, reference_bound, field_jet_degree);
            ARIADNE_TESTING_EXPECT_EQUAL(centre.degree(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(ranges.degree(), 2u);
            auto point = classical_series_reference(reference_chart, centre, ranges, sweeper);
            const auto reach_branch = native_additive_branch(
                point, mapping, ExactBoxType(0u), 1u, reference_chart.time);
            // The native series is scaled on [-h,h], but its proof only
            // covers [0,h]. Composition must not enlarge the certified slab.
            ARIADNE_TESTING_EXPECT_EQUAL(reach_branch.point.domain(), point.domain());
            ARIADNE_TESTING_PROVE(point.domain()[1u].lower_bound() < 0);
            ARIADNE_TESTING_PROVE(reach_branch.arguments.domain()[1u] == reference_chart.time);
            auto composed = prepare_native_additive_maps(
                {reach_branch},
                native_additive_branch(partial_evaluate(point, 1u, duration),
                    mapping, ExactBoxType(0u), std::nullopt, std::nullopt));
            ARIADNE_TESTING_PROVE(composed.reaches[0u].domain()[1u] == reference_chart.time);
            return ClassicalSeriesCandidate{duration, mapping, reference_chart, std::move(centre), std::move(point),
                std::move(composed)};
        };
        const auto numerical_radii = [&](const ClassicalSeriesCandidate& candidate, const ExactBoxType& leaf_domain)
                -> std::optional<std::vector<FloatDP>> {
            const auto initial_box = carried_argument_observation(
                candidate.mapping, chart, leaf_domain);
            // Enclose the initial straight segments from the common centre.
            // For this ODE, [0,max(x0,1/4)] is forward invariant; thus the
            // derivative evidence also covers all interpolation trajectories.
            const auto interpolation_box = hull(initial_box, ExactBoxType{{0.25_x, 0.25_x}});
            const UpperBoxType flow_bound(interpolation_box);
            const auto ranges = classical_series_range_derivatives(
                field, candidate.reference_chart, flow_bound, field_jet_degree);
            const auto evidence = classical_series_coefficients(candidate.reference_chart, candidate.centre, ranges);
            return series_polynomial_error(candidate.point, evidence,
                product(initial_box, candidate.reference_chart.time, ExactBoxType(0u)));
        };
        const auto prove = [&](const ClassicalSeriesCandidate& candidate, const ExactBoxType& leaf_domain)
                -> std::optional<NativeParameterErrorProof<std::vector<FloatDP>>> {
            auto radii = numerical_radii(candidate, leaf_domain);
            if (!radii.has_value()) return std::nullopt;
            auto errors = native_additive_error_envelope(candidate.composed,
                NativeParameterErrorEnvelope{{*radii}, *radii});
            if (!errors.has_value()) return std::nullopt;
            return NativeParameterErrorProof<std::vector<FloatDP>>{std::move(*radii), std::move(*errors)};
        };

        // Establish the discriminating numerical conditions separately
        // from the adaptation driver, with the original error tolerance.
        // For the second-degree flow, the range terms include
        // -2*x*(x0-1/4)*t and x^3*t^2. The reference bound is symmetric;
        // the actual interpolation boxes are [0,1/2] and [0,1/4].
        // Root h=1/8 fails, both halves at h and the root at h/2 pass.
        const auto halves = chart.split(0u);
        {
            const auto candidate = prepare(requested);
            const auto root_radius = numerical_radii(candidate, chart);
            const auto left_radius = numerical_radii(candidate, halves.first);
            const auto right_radius = numerical_radii(candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(root_radius.has_value());
            ARIADNE_TESTING_REQUIRE(left_radius.has_value());
            ARIADNE_TESTING_REQUIRE(right_radius.has_value());
            ARIADNE_TESTING_NOTE("Requested duration root radius: " << (*root_radius)[0u]);
            ARIADNE_TESTING_NOTE("Requested duration half radii: " << (*left_radius)[0u] << ", " << (*right_radius)[0u]);
            ARIADNE_TESTING_PROVE((*root_radius)[0u] > tolerance);
            ARIADNE_TESTING_PROVE((*left_radius)[0u] <= tolerance);
            ARIADNE_TESTING_PROVE((*right_radius)[0u] <= tolerance);
        }
        {
            const auto candidate = prepare(smaller);
            const auto root_radius = numerical_radii(candidate, chart);
            ARIADNE_TESTING_REQUIRE(root_radius.has_value());
            ARIADNE_TESTING_NOTE("Reduced duration root radius: " << (*root_radius)[0u]);
            ARIADNE_TESTING_PROVE((*root_radius)[0u] <= tolerance);
        }
        preparations = 0u;
        const auto root_only = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u, DEFAULT_PARAMETER_PARTITION_POLICY, tolerance}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.proof_counts.above_tolerance, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.proof_counts.inconclusive, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 2u);
        preparations = 0u;
        const auto partitioned = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 1u, DEFAULT_PARAMETER_PARTITION_POLICY, tolerance}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.duration, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.temporal_retries, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.proof_counts.above_tolerance, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.proof_counts.inconclusive, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 1u);
        ARIADNE_TESTING_REQUIRE(partitioned.certificates.size() == 2u);
        const auto envelope = covering_parameter_errors(partitioned.certificates,
            [](const NativeParameterErrorProof<std::vector<FloatDP>>& proof) {
                return NativeParameterErrorEnvelope{{proof.native}, proof.native};
            });
        ARIADNE_TESTING_REQUIRE(envelope.endpoint.size() == 1u);
        const auto radius = envelope.reach[0u][0u];
        ARIADNE_TESTING_PROVE(radius <= tolerance);

        // Attach the covering proof on the carried chart, not on the
        // unproved remainder of the rectangular native reference chart.
        const auto completed = assemble_certified_native_step(partitioned,
            [&](const ClassicalSeriesCandidate& candidate, const auto&) {
                return assemble_native_additive_maps(candidate.composed, envelope,
                    StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            });
        ARIADNE_TESTING_EXPECT_EQUAL(completed.step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(completed.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(completed.step.reach_parameter_domain(0u), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(completed.step.evolve_model().domain(), chart);
        // Exercise the same native coefficient proof through the actual
        // public common dispatch, not through a SERIES-specific dispatcher.
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
        const NativeProofFixture producer(floor_duration, 1u, DEFAULT_PARAMETER_PARTITION_POLICY,
                [&](const ValidatedIntegrationRequest& fixed) {
                    ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
                    ARIADNE_TESTING_PROVE(!fixed.inherited_parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(fixed.initial_mapping().domain(), chart);
                    return prepare(fixed.time_step());
                }, prove, [&](const ClassicalSeriesCandidate& candidate, const auto& certificates) {
                    const auto errors = covering_parameter_errors(certificates,
                        [](const NativeParameterErrorProof<std::vector<FloatDP>>& proof) {
                            return NativeParameterErrorEnvelope{{proof.native}, proof.native};
                        });
                    return assemble_native_additive_maps(candidate.composed, errors,
                        StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
                }, ExactDouble(tolerance.get_d()));
        const auto public_step = producer.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(public_step.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(public_step.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(public_step.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(public_step.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(public_step.reach_parameter_domain(0u), chart);

        const auto& reach = completed.step.reach_models()[0u];
        const auto& endpoint = completed.step.evolve_model();
        ARIADNE_TESTING_PROVE(native_test_error(reach) <= tolerance);
        ARIADNE_TESTING_PROVE(native_test_error(endpoint) <= tolerance);
        for (const NativeParameterTestDPBounds& sample_parameter : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample_parameter * (NativeParameterTestDPBounds(1u, dp) - sample_parameter);
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(smaller, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const NativeParameterTestDPBounds exact = initial / (NativeParameterTestDPBounds(1u, dp) + initial * elapsed);
                const NativeParameterTestDPBounds value = reach(Vector<NativeParameterTestDPBounds>{sample_parameter, elapsed})[0u];
                ARIADNE_TESTING_PROVE(refines(exact, value));
            }
            const NativeParameterTestDPBounds exact = initial / (NativeParameterTestDPBounds(1u, dp) + initial * NativeParameterTestDPBounds(requested, dp));
            const NativeParameterTestDPBounds value = endpoint(Vector<NativeParameterTestDPBounds>{sample_parameter})[0u];
            ARIADNE_TESTING_PROVE(refines(exact, value));
            ARIADNE_TESTING_PROVE(refines(exact, public_step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample_parameter})[0u]));
        }
    }

    //! \brief A fixed-duration SERIES proof must include the global centre,
    //! even when the carried observation is far away from it.
    void test_series_interpolation_bound() {
        using namespace Ariadne::IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const ValidatedVectorMultivariateFunction timed_field(EffectiveVectorMultivariateFunction{-sqr(x)});
        const auto autonomous_x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{-sqr(autonomous_x)});
        const EulerBounder euler;
        const ExactBoxType parameters(0u);
        const ExactBoxType observation{{0.0_x, 0.125_x}};
        const StepSizeType start(0.25_x), duration(0.75_x);
        const ExactIntervalType time(start, start + duration);
        const SeriesFlowChart wide_chart{ExactBoxType{{0.0_x, 1.0_x}}, time, parameters};
        // The small observation alone admits h, but the path from the
        // global centre 1/2 does not pass the same Euler Lipschitz limit.
        const auto local_only = euler.try_compute_fixed(timed_field, observation, start, parameters, true, duration);
        ARIADNE_TESTING_REQUIRE(local_only.has_value());
        ARIADNE_TESTING_PROVE(!try_series_interpolation_bound(euler, timed_field, wide_chart, observation).has_value());
        ARIADNE_TESTING_PROVE(!try_series_interpolation_bound(euler, field, wide_chart, observation).has_value());

        const SeriesFlowChart chart{ExactBoxType{{0.0_x, 0.5_x}}, time, parameters};
        const ExactBoxType interpolation{{0.0_x, 0.25_x}};
        const auto direct = euler.try_compute_fixed(timed_field, interpolation, start, parameters, true, duration);
        const auto timed = try_series_interpolation_bound(euler, timed_field, chart, observation);
        const auto autonomous = try_series_interpolation_bound(euler, field, chart, observation);
        ARIADNE_TESTING_REQUIRE(direct.has_value());
        ARIADNE_TESTING_REQUIRE(timed.has_value());
        ARIADNE_TESTING_REQUIRE(autonomous.has_value());
        ARIADNE_TESTING_PROVE(refines(*timed, *direct));
        ARIADNE_TESTING_PROVE(refines(*direct, *timed));
        ARIADNE_TESTING_PROVE(refines(*autonomous, *direct));
        ARIADNE_TESTING_PROVE(refines(*direct, *autonomous));
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(interpolation), *timed));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            try_series_interpolation_bound(euler, field, chart, ExactBoxType{{0.0_x, 0.75_x}}));

        // Obtain the actual classical coefficient proof using the numerical
        // bound, not an analytically supplied invariant. A single fixed
        // reference is used; only its observed arguments are certified.
        const SeriesFlowChart short_chart{chart.initial, ExactIntervalType(0u, StepSizeType(0.125_x)), parameters};
        const auto bound = try_series_interpolation_bound(euler, field, short_chart, observation);
        ARIADNE_TESTING_REQUIRE(bound.has_value());
        const auto centre = classical_series_centre_derivatives(field, short_chart, 1u);
        const auto reference_ranges = classical_series_range_derivatives(
            field, short_chart, UpperBoxType{{-0.5_x, 0.5_x}}, 1u);
        const auto ranges = classical_series_range_derivatives(field, short_chart, *bound, 1u);
        auto point = classical_series_reference(short_chart, centre, reference_ranges, TrivialSweeper<FloatDP>(dp));
        const auto evidence = classical_series_coefficients(short_chart, centre, ranges);
        const auto radii = series_polynomial_error(point, evidence, product(observation, short_chart.time, parameters));
        ARIADNE_TESTING_REQUIRE(radii.has_value());
        ARIADNE_TESTING_REQUIRE(radii->size() == 1u);
        const NativeParameterTestDPBounds initial(0.125_x, dp);
        const NativeParameterTestDPBounds elapsed(0.125_x, dp);
        const NativeParameterTestDPBounds exact = initial / (NativeParameterTestDPBounds(1u, dp) + initial * elapsed);
        const NativeParameterTestDPBounds value = point(Vector<NativeParameterTestDPBounds>{initial, elapsed})[0u] +
            NativeParameterTestDPBounds(-(*radii)[0u], (*radii)[0u]);
        ARIADNE_TESTING_PROVE(refines(exact, value));
    }

    //! \brief Both bounding and SERIES error are proved on the same
    //! candidate, even when no global root bound is available at h.
    void test_classical_series_candidate() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - sqr(p)}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{-sqr(x)});
        const EulerBounder bounder;
        const StepSizeType requested(0.75_x), smaller(0.375_x), minimum(0.0625_x);
        // Isolate the actual bounding limit; the preceding SERIES
        // regression independently discriminates the numerical error limit.
        const FloatDP tolerance(1u, dp);
        SizeType preparations = 0u;
        const auto prepare = [&](const StepSizeType& duration) {
            ++preparations;
            return prepare_classical_series_candidate(bounder, field, mapping,
                SeriesFlowChart{ExactBoxType{{0.0_x, 0.5_x}}, ExactIntervalType(0u, duration), ExactBoxType(0u)},
                1u, sweeper, tolerance);
        };
        const auto prove = [&](const ClassicalSeriesStepCandidate& candidate, const ExactBoxType& leaf) {
            return certify_classical_series_leaf(bounder, candidate, leaf);
        };
        const auto root_only = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, minimum, true, 0u}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 2u);
        ARIADNE_TESTING_REQUIRE(root_only.candidate.global_bound.has_value());

        preparations = 0u;
        const auto partitioned = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, minimum, false, 1u}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.duration, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.temporal_retries, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 1u);
        ARIADNE_TESTING_PROVE(!partitioned.candidate.global_bound.has_value());
        ARIADNE_TESTING_REQUIRE(partitioned.certificates.size() == 2u);
        ARIADNE_TESTING_PROVE(!prove(partitioned.candidate, chart).has_value());
        for (const auto& certificate : partitioned.certificates) {
            const auto& evidence = certificate.evidence;
            ARIADNE_TESTING_REQUIRE(evidence.radii.size() == 1u);
            ARIADNE_TESTING_PROVE(evidence.radii[0u] <= tolerance);
            const auto radius = evidence.radii[0u];
            // Both halves of the original chart contain initial states
            // covering [0,1/4]. Use the SAME point and current leaf radius.
            for (const NativeParameterTestDPBounds& initial : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(smaller, dp), NativeParameterTestDPBounds(requested, dp)}) {
                    const NativeParameterTestDPBounds exact = initial / (NativeParameterTestDPBounds(1u, dp) + initial * elapsed);
                    const NativeParameterTestDPBounds value = partitioned.candidate.point(Vector<NativeParameterTestDPBounds>{initial, elapsed})[0u] + NativeParameterTestDPBounds(-radius, radius);
                    ARIADNE_TESTING_PROVE(refines(exact, value));
                }
            }
        }
        // The parent must prove the NEW duration before recombination.
        const auto recombined = certify_native_parameter_step(chart, partitioned.partition,
            NativeParameterStepTrial{smaller, minimum, false, 1u}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(recombined.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.certificates[0u].domain, chart);
        const auto retained = certify_native_parameter_step(chart, partitioned.partition,
            NativeParameterStepTrial{smaller, minimum, false, 1u, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY},
            prepare, prove);
        ARIADNE_TESTING_REQUIRE(retained.certificates.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);
    }

    //! \brief Real classical SERIES producer: finite native error drives refinement.
    void test_classical_series_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = NativeParameterTestDPModel::identity(chart, sweeper).get(0u);
        // The odd cubic has tighter Bernstein observations on both halves.
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({(p - sqr(p)) * (p + p - NativeParameterTestDPBounds(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.125_x), start(0.5_x);
        const auto initial = hull(cast_exact_box(UpperBoxType(mapping.range())),
                                  carried_argument_observation(mapping, chart, chart));
        const SeriesFlowChart reference_chart{initial, ExactIntervalType(0u, requested), ExactBoxType(0u)};
        const EulerBounder bounder;
        const auto reference = prepare_classical_series_candidate(bounder, field, mapping,
            reference_chart, 1u, sweeper, std::nullopt);
        auto forward_domain = reference.point.domain();
        forward_domain[1u] = reference_chart.time;
        const auto forward = restriction(reference.point, forward_domain);
        const NativeParameterAdditiveMaps local{{forward}, partial_evaluate(forward, 1u, requested)};
        const auto local_error = [&](const ExactBoxType& observation) {
            const auto proof = evaluate_classical_series_leaf(bounder, reference, observation);
            if (!proof) throw std::logic_error("Expected finite SERIES proof for tolerance regression");
            const auto error = native_additive_error_envelope(local, NativeParameterErrorEnvelope{{proof->radii}, proof->radii});
            if (!error) throw std::logic_error("Expected finite SERIES arithmetic");
            return max(error->reach[0u][0u], error->endpoint[0u]);
        };
        const auto halves = chart.split(0u);
        const FloatDP root_error = local_error(chart);
        const FloatDP leaf_error = max(local_error(halves.first), local_error(halves.second));
        // Select a test tolerance strictly between independently observed
        // certified errors; this is not a change to any solver default.
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);

        const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
        TaylorSeriesIntegrator unlimited(sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(1u));
        NumericalProducerTestAccess::enable(unlimited, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto root = unlimited.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(root.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(root.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(root.parameter_partition()->maximum_depth(), 0u);
        // Auxiliary bounding subdivision is now supported independently
        // of the carried-chart partition. On this root-certifiable case
        // enabling it must not shorten the step or change the chart.
        unlimited.set_bounding_partition_depth(1u);
        const auto auxiliary = unlimited.step(request);
        unlimited.set_bounding_partition_depth(0u);
        const auto restored = unlimited.step(request);
        for (const auto* result : {&auxiliary, &restored}) {
            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), requested);
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(result->reach_time_offset(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result->reach_parameter_domain(0u), chart);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
                const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
                for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                        result->reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
                }
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                    result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }
        }

        TaylorSeriesIntegrator solver(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(1u));
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto unsplit = solver.step(request);
        ARIADNE_TESTING_PROVE(unsplit.time_step() < requested);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_time_offset(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_parameter_domain(0u), chart);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const auto actual = split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed), actual[0u]));
            }
            const auto actual = split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)), actual[0u]));
        }

    }

    //! \brief Prescribed SERIES tubes do not impose an adaptive clock Lipschitz cap.
    void test_prescribed_series_steep_clock() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{-1, 1}};
        const UpperBoxType tube{{-1, 1}};
        const UpperBoxType insufficient(initial);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            64 * (clock - 0.5_x) + input});
        const EulerBounder euler;
        const ExactIntervalType time(start, start + h);
        const SeriesFlowChart ordinary{initial, time, parameters};
        const SeriesFlowChart supplied{initial, time, parameters, tube};
        const SeriesFlowChart too_small{initial, time, parameters, insufficient};

        // Even though the physical state derivative is independent of x,
        // the historical adaptive bounder uses the complete Jacobian.
        // Its clock derivative 64 makes h*64 = 2 exceed 1/2.
        ARIADNE_TESTING_PROVE(!euler.try_compute_fixed(field, initial, start, parameters, true, h).has_value());
        ARIADNE_TESTING_PROVE(!try_series_interpolation_bound(euler, field, ordinary, initial).has_value());
        const auto proof = try_series_interpolation_bound(euler, field, supplied, initial);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        ARIADNE_TESTING_PROVE(refines(*proof, tube));
        ARIADNE_TESTING_PROVE(!try_series_interpolation_bound(euler, field, too_small, initial).has_value());

        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        const ValidatedIntegrationRequest request(field, initial, start, h, parameters, tube);
        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&classical), static_cast<IntegratorBase*>(&graded)}) {
            NumericalProducerTestAccess::enable(*solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto step = solver->step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), product(initial, parameters));
            for (const NativeParameterTestDPBounds& x0 : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1, dp)}) {
                    for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.015625_x, dp), NativeParameterTestDPBounds(h, dp)}) {
                        const auto exact = x0 + NativeParameterTestDPBounds(32u, dp) * sqr(elapsed) + a * elapsed;
                        const auto value = step.reach_models()[0u](Vector<NativeParameterTestDPBounds>{x0, NativeParameterTestDPBounds(start, dp) + elapsed, a});
                        ARIADNE_TESTING_PROVE(refines(exact, value[0u]));
                    }
                    const NativeParameterTestDPBounds exact = x0 + NativeParameterTestDPBounds(32u, dp) * sqr(NativeParameterTestDPBounds(h, dp)) + a * NativeParameterTestDPBounds(h, dp);
                    ARIADNE_TESTING_PROVE(refines(exact, step.evolve_model()(Vector<NativeParameterTestDPBounds>{x0, a})[0u]));
                }
            }
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver->step(ValidatedIntegrationRequest(field, initial, start, h, parameters, insufficient)));
        }
    }

    //! \brief The proposal must be centred at the expansion clock even for point states.
    void test_self_bounding_series_proposal_clock() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType point{{1, 1}};
        const StepSizeType start(0.5_x), duration(0.125_x);
        const SeriesFlowChart chart{point, ExactIntervalType(start, start + duration), ExactBoxType(0u)};
        const auto proposal = self_bounding_series_proposal_domain(chart);
        ARIADNE_TESTING_EXPECT_EQUAL(proposal.dimension(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(proposal[0u], point[0u]);
        ARIADNE_TESTING_EXPECT_EQUAL(proposal[1u], ExactIntervalType(0.3125_x, 0.6875_x));

        const ExactBoxType parameters{{-1, 1}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedVectorMultivariateFunctionPatch mapping(
            NativeParameterTestDPModel::constant(parameters,
                Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(1u, dp)}, sweeper));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, 1)});
        TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(2u));
        for (bool common_path : {false, true}) {
            if (common_path)
                NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
            const auto result = solver.step(ValidatedIntegrationRequest(field, mapping, suggest(duration)));
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
            ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition().has_value(), common_path);
            const auto value = result.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp)});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(1.125_x, dp), value[0u]));
        }
    }

    //! \brief Real self-bounding SERIES: existence and strict accuracy are independent.
    void test_self_bounding_series_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = NativeParameterTestDPModel::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({(p - sqr(p)) * (p + p - NativeParameterTestDPBounds(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.125_x), start(0.5_x);
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
        const auto fixed = NumericalProducerTestAccess::fixed_request(request);
        const auto make_solver = [&](double tolerance) {
            TaylorSeriesBounderIntegrator solver(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(1u));
            // An external Euler proof would reject this duration even for
            // x'=x. The native self-bounding method must not call it.
            solver.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
            return solver;
        };
        auto probe = make_solver(1.0);
        auto producer = NumericalProducerTestAccess::producer(probe);
        ARIADNE_TESTING_REQUIRE(producer != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(producer->strict_maximum_error(), true);
        const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto halves = chart.split(0u);
        const auto root = producer->certify(*candidate, chart);
        const auto left = producer->certify(*candidate, halves.first);
        const auto right = producer->certify(*candidate, halves.second);
        ARIADNE_TESTING_REQUIRE(root.has_value());
        ARIADNE_TESTING_REQUIRE(left.has_value());
        ARIADNE_TESTING_REQUIRE(right.has_value());
        const auto maximum = [](const NumericalCertificate& proof) {
            return max(proof.errors.reach[0u][0u], proof.errors.endpoint[0u]);
        };
        const FloatDP root_error = maximum(*root);
        const FloatDP leaf_error = max(maximum(*left), maximum(*right));
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);

        // A self-bounding proof is unchanged by the auxiliary bounder
        // configuration: the method never consumes that external proof.
        auto auxiliary = make_solver(1.0);
        auxiliary.set_bounding_partition_depth(1u);
        auto auxiliary_producer = NumericalProducerTestAccess::producer(auxiliary);
        const auto auxiliary_candidate = auxiliary_producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(auxiliary_candidate != nullptr);
        const auto auxiliary_root = auxiliary_producer->certify(*auxiliary_candidate, chart);
        ARIADNE_TESTING_REQUIRE(auxiliary_root.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(maximum(*auxiliary_root), root_error);

        auto equality = make_solver(root_error.get_d());
        NumericalProducerTestAccess::enable(equality, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, equality.step(fixed));
        auto solver = make_solver(tolerance);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        const auto reduced = solver.step(request);
        ARIADNE_TESTING_PROVE(reduced.time_step() < requested);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        const StepSizeType short_step(0.0009765625_x);
        const auto next = solver.step(ValidatedIntegrationRequest(field, split, suggest(short_step)));
        ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                    split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
            }
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested + short_step, dp)),
                next.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }

        // A degree-one field differential produces a degree-two flow jet.
        // At h=4 the proposal time radius is 6. For x'=x its polynomial
        // is c + dx + c*t + dx*t + c*t*t/2, with c=129/128
        // and |dx|<=1/64 on the widened state chart. Its upper bound
        // is at most 25*c+7/64 < 26 < exp(4), the endpoint from x=1.
        // Establish the exclusion using the actual proposal as well.
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const StepSizeType impossible_duration(4u);
        const SeriesFlowChart impossible_chart{narrow, ExactIntervalType(0u, impossible_duration), ExactBoxType(0u)};
        const auto proposal = self_bounding_series_proposal(impossible_chart,
            classical_series_centre_derivatives(field, impossible_chart, 1u), sweeper);
        const auto proposal_range = proposal.range();
        ARIADNE_TESTING_REQUIRE(exp(NativeParameterTestDPBounds(impossible_duration, dp)).lower_raw() >
                                proposal_range[0u].upper_bound().raw());
        const auto impossible = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, narrow, suggest(impossible_duration)));
        auto loose = make_solver(100.0);
        auto loose_producer = NumericalProducerTestAccess::producer(loose);
        const auto invalid = loose_producer->generate(FixedNumericalRequest(impossible), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(invalid != nullptr);
        ARIADNE_TESTING_PROVE(!loose_producer->certify(*invalid, narrow).has_value());
        NumericalProducerTestAccess::enable(loose, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, loose.step(impossible));
    }

    //! \brief Native self-inclusion on timed and parameter-dependent charts.
    //! \brief Retained conditional full-range jets must reproduce fresh proof arithmetic.
    void test_self_bounding_series_retained_range_jet() {
        using namespace Ariadne::IntegrationDetail;
        const auto check = [&]<class Raw>(typename Raw::PrecisionType precision) {
            using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
            using RangeBox = typename Model::RangeType;
            const ExactBoxType initial{{0.125_x, 0.25_x}};
            const StepSizeType h(0.03125_x);
            const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u)};
            const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
            const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(precision);
            const ValidatedVectorMultivariateFunctionPatch mapping(Model::identity(initial, sweeper));
            const auto candidate = prepare_self_bounding_series_candidate(field, mapping, chart, 4u, sweeper);
            ARIADNE_TESTING_REQUIRE(candidate.full_proposal_evidence.has_value());
            auto fresh = candidate;
            fresh.full_proposal_evidence.reset();
            const auto evaluate = [&](const auto& proposal, const ExactBoxType& observed) {
                if constexpr (std::is_same_v<Raw, FloatDP>)
                    return evaluate_self_bounding_series_leaf(proposal,
                        CarriedStateObservation{observed, observed}, nullptr);
                else
                    return evaluate_self_bounding_series_leaf(proposal,
                        RangeBox(UpperBoxType(observed), precision),
                        RangeBox(UpperBoxType(chart.parameters), precision));
            };
            const auto bounds = [](const auto& proof) {
                if constexpr (std::is_same_v<Raw, FloatDP>)
                    return cast_singleton(proof.interpolation_bound);
                else
                    return proof.interpolation_bound;
            };
            const auto halves = initial.split(0u);
            for (const auto& observed : {initial, halves.first, halves.second}) {
                const auto retained = evaluate(candidate, observed);
                const auto recomputed = evaluate(fresh, observed);
                ARIADNE_TESTING_REQUIRE(retained.has_value() && recomputed.has_value());
                ARIADNE_TESTING_REQUIRE(retained->radii.size() == 1u && recomputed->radii.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(retained->radii[0u].precision(), precision);
                ARIADNE_TESTING_PROVE(retained->radii[0u] == recomputed->radii[0u]);
                const auto a = bounds(*retained), b = bounds(*recomputed);
                ARIADNE_TESTING_PROVE(a[0u].lower_raw() == b[0u].lower_raw());
                ARIADNE_TESTING_PROVE(a[0u].upper_raw() == b[0u].upper_raw());
                auto point = candidate.point;
                point.model(0u).set_error(Error<Raw>(retained->radii[0u]));
                using B = Bounds<Raw>;
                const B sample(Dyadic(observed[0u].midpoint()), precision);
                const B elapsed(Dyadic(h), precision);
                ARIADNE_TESTING_PROVE(refines(sample * exp(elapsed),
                    point(Vector<B>{sample, elapsed})[0u]));
            }
        };
        check.template operator()<FloatDP>(dp);
        check.template operator()<FloatMP>(MultiplePrecision(128_bits));
    }

    void test_self_bounding_series_extended_chart() {
        using namespace IntegrationDetail;
        const ExactBoxType states{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{0.25_x, 0.5_x}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const UpperBoxType bound{{-1, 1}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
        // Keep the full native parameter domain during interpolation.
        // Test an independent parameter as well as an explicit clock;
        // the correlated case uses the shared matrix below.
        for (bool timed : {false, true}) {
            const auto time = EffectiveScalarMultivariateFunction::coordinate(timed ? 3u : 2u, 1u);
            const auto parameter = EffectiveScalarMultivariateFunction::coordinate(timed ? 3u : 2u, timed ? 2u : 1u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
                timed ? time + parameter : parameter});
            const auto request = ValidatedIntegrationRequest(field, states, start, h, parameters, bound);
            const auto result = solver.step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain(), parameters);
            ARIADNE_TESTING_REQUIRE(result.parameter_partition());
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), product(states, parameters));
            ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), product(states, parameters));
            const auto middle = start + hlf(h);
            const auto sections = result.reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const NativeParameterTestDPBounds& x0 : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{x0, a};
                    const auto exact = [&](const StepSizeType& instant) {
                        NativeParameterTestDPBounds value = x0 + a * NativeParameterTestDPBounds(instant - start, dp);
                        if (timed)
                            value += (sqr(NativeParameterTestDPBounds(instant, dp)) - sqr(NativeParameterTestDPBounds(start, dp))) * NativeParameterTestDPBounds(0.5_x, dp);
                        return value;
                    };
                    ARIADNE_TESTING_PROVE(refines(exact(start + h), result.evolve_model()(sample)[0u]));
                    for (const auto& section : sections)
                        ARIADNE_TESTING_PROVE(refines(exact(middle), section(sample)[0u]));
                }
            }
            // The caller's bound contains the initial states but excludes
            // a trajectory endpoint. A good local polynomial cannot waive it.
            const UpperBoxType too_small{{-0.125_x, 0.125_x}};
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step(ValidatedIntegrationRequest(field, states, start, h, parameters, too_small)));
        }
    }

    //! \brief Graded evidence retains swept terms and uses the same fixed reference.
    void test_graded_series_polynomial_error() {
        using namespace Ariadne::IntegrationDetail;
        const auto coordinate = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(coordinate)});
        const Vector<Procedure<ValidatedNumber>> procedure(field);
        const ExactBoxType initial{{0.0_x, 0.125_x}};
        const StepSizeType duration(0.125_x);
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, duration), ExactBoxType(0u)};
        const UpperBoxType bound{{0.0_x, 0.25_x}};
        const DegreeType spatial_degree = 3u, temporal_degree = 3u;
        const auto centre = graded_series_centre_derivatives(procedure, chart, spatial_degree, temporal_degree);
        const auto ranges = graded_series_range_derivatives(procedure, chart, bound, spatial_degree, temporal_degree);
        const auto evidence = graded_series_coefficients(chart, centre, ranges, spatial_degree, temporal_degree);
        const auto observation = product(initial, chart.time, chart.parameters);
        // Force actual nonzero polynomial terms to be swept by the existing
        // sweeper. Evidence is not reconstructed from the swept expansion.
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 0.0625_x);
        auto point = graded_series_reference(chart, centre, ranges, sweeper, spatial_degree, temporal_degree);
        const auto radii = series_polynomial_error(point, evidence, observation);
        ARIADNE_TESTING_REQUIRE(radii.has_value());
        ARIADNE_TESTING_REQUIRE(radii->size() == 1u);
        ARIADNE_TESTING_PROVE((*radii)[0u] > FloatDP(0u, dp));
        const auto half_observation = product(ExactBoxType{{0.0_x, 0.0625_x}}, chart.time, chart.parameters);
        const auto half_radii = series_polynomial_error(point, evidence, half_observation);
        ARIADNE_TESTING_REQUIRE(half_radii.has_value());
        ARIADNE_TESTING_PROVE((*half_radii)[0u] <= (*radii)[0u]);
        point.model(0u).set_error(FloatDPError((*radii)[0u]));
        const NativeParameterTestDPBounds initial_value(0.125_x, dp);
        const NativeParameterTestDPBounds exact = initial_value / (NativeParameterTestDPBounds(1u, dp) - initial_value * NativeParameterTestDPBounds(duration, dp));
        const NativeParameterTestDPBounds value = point(Vector<NativeParameterTestDPBounds>{initial_value, NativeParameterTestDPBounds(duration, dp)})[0u];
        ARIADNE_TESTING_PROVE(refines(exact, value));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            series_polynomial_error(point, evidence, observation));
    }

    //! \brief Original Procedure jets supply the existing scoped coefficient proof.
    void test_graded_affine_series_polynomial_error() {
        using namespace Ariadne::IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const Vector<Procedure<ValidatedNumber>> procedure(field);
        // x = 2 - 4*y, hence y' = y - 1/2. For the entire initial
        // interval and forward slab, the exact exponential solution lies
        // inside both supplied rectangular tubes, including interpolation.
        const Vector<FloatDP> translation(1u, FloatDP(2u, dp));
        const Matrix<FloatDP> linear(1u, 1u, FloatDP(-4, dp));
        const Matrix<FloatDPBounds> inverse_linear(1u, 1u, NativeParameterTestDPBounds(-0.25_x, dp));
        const ExactBoxType initial{{0.0_x, 0.125_x}};
        const StepSizeType duration(0.125_x);
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, duration), ExactBoxType(0u)};
        const UpperBoxType local_bound{{-0.25_x, 0.25_x}};
        const UpperBoxType physical_bound{{1.0_x, 3.0_x}};
        const DegreeType so = 3u, to = 3u;
        const auto centre = graded_affine_series_centre_derivatives(
            procedure, chart, translation, linear, inverse_linear, so, to);
        const auto ranges = graded_affine_series_range_derivatives(
            procedure, chart, translation, linear, inverse_linear, local_bound, physical_bound, so, to);
        const auto evidence = graded_series_coefficients(chart, centre, ranges, so, to);
        for (const Sweeper<FloatDP>& sweeper : {
                 Sweeper<FloatDP>(TrivialSweeper<FloatDP>(dp)),
                 Sweeper<FloatDP>(ThresholdSweeper<FloatDP>(dp, 0.0625_x))}) {
            auto point = graded_series_reference(chart, centre, ranges, sweeper, so, to);
            const auto leaf = ExactBoxType{{0.0_x, 0.0625_x}};
            const auto radii = series_polynomial_error(point, evidence, product(leaf, chart.time, chart.parameters));
            const auto global = series_polynomial_error(point, evidence, product(initial, chart.time, chart.parameters));
            ARIADNE_TESTING_REQUIRE(radii.has_value());
            ARIADNE_TESTING_REQUIRE(global.has_value());
            ARIADNE_TESTING_PROVE((*radii)[0u] <= (*global)[0u]);
            point.model(0u).set_error(FloatDPError((*radii)[0u]));
            for (const NativeParameterTestDPBounds& y : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.03125_x, dp), NativeParameterTestDPBounds(0.0625_x, dp)}) {
                for (const NativeParameterTestDPBounds& t : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(duration, dp)}) {
                    const NativeParameterTestDPBounds exact = NativeParameterTestDPBounds(0.5_x, dp) + (y - NativeParameterTestDPBounds(0.5_x, dp)) * exp(t);
                    ARIADNE_TESTING_PROVE(refines(exact, point(Vector<NativeParameterTestDPBounds>{y, t})[0u]));
                }
            }
        }
    }

    //! \brief The directly certified tube is retained only on its original proof domain.
    void test_prepared_physical_series_tube() {
        using namespace Ariadne::IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const Vector<FloatDP> translation(1u, FloatDP(2u, dp));
        const Matrix<FloatDP> linear(1u, 1u, FloatDP(-4, dp));
        const auto transformed = precondition_vector_field(field, translation, linear);
        const ExactBoxType initial{{0.0_x, 0.125_x}}, outside{{0.0_x, 0.25_x}};
        const StepSizeType h(0.125_x);
        // x(t)=(2-4*y0)*exp(t) is in [1.5,2.5] over the full slab;
        // the wider local box also encloses all interpolation trajectories.
        const UpperBoxType direct{{1.5_x, 2.5_x}}, local_tube{{-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const GradedTaylorSeriesIntegrator solver(StepMaximumError(1.0), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(3u), MaximumSpacialOrder(3u), MaximumTemporalOrder(3u));
        const auto mapping = ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel::identity(initial, sweeper));
        const auto context = std::make_shared<const AffineNumericalContext>(AffineNumericalContext{
            field, translation, linear, inverse(linear), solver.function_factory()});
        const ValidatedIntegrationRequest fixed(transformed, initial, h, local_tube);
        const PreparedNumericalStep prepared(fixed, initial, std::nullopt, mapping,
            nullptr, nullptr, nullptr, context);
        const auto with_direct = prepared.fixed(fixed, direct);
        ARIADNE_TESTING_REQUIRE(with_direct.certified_physical_bound(initial).has_value());
        ARIADNE_TESTING_PROVE(!with_direct.certified_physical_bound(outside).has_value());
        ARIADNE_TESTING_PROVE(!prepared.fixed(fixed).certified_physical_bound(initial).has_value());
        SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), local_tube, context};
        const auto reboxed = graded_affine_series_physical_bound(chart, local_tube);
        ARIADNE_TESTING_PROVE(subset(cast_exact_box(direct), cast_exact_box(reboxed)));
        ARIADNE_TESTING_PROVE(!subset(cast_exact_box(reboxed), cast_exact_box(direct)));
        chart.certified_physical_bound = with_direct.certified_physical_bound(initial);
        const auto retained = graded_affine_series_physical_bound(chart, local_tube);
        ARIADNE_TESTING_EXPECT_EQUAL(cast_exact_box(retained), cast_exact_box(direct));
        const EulerBounder bounder;
        const auto candidate = prepare_graded_series_candidate(bounder, transformed, mapping, chart, 3u, 3u, sweeper);
        const auto proof = evaluate_graded_series_leaf(bounder, candidate, initial);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        auto point = candidate.point;
        point.model(0u).set_error(FloatDPError(proof->radii[0u]));
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(h, dp)}) {
                const NativeParameterTestDPBounds exact = NativeParameterTestDPBounds(0.5_x, dp) + (sample - NativeParameterTestDPBounds(0.5_x, dp)) * exp(elapsed);
                ARIADNE_TESTING_PROVE(refines(exact, point(Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
            }
        }
    }

    //! \brief Fixed-order graded SERIES through the genuine public step.
    void test_graded_series_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = NativeParameterTestDPModel::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({(p - sqr(p)) * (p + p - NativeParameterTestDPBounds(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.125_x), start(0.5_x);
        const auto initial = hull(cast_exact_box(UpperBoxType(mapping.range())),
                                  carried_argument_observation(mapping, chart, chart));
        const SeriesFlowChart reference_chart{initial, ExactIntervalType(0u, requested), ExactBoxType(0u)};
        const EulerBounder bounder;
        const auto reference = prepare_graded_series_candidate(bounder, field, mapping, reference_chart, 1u, 1u, sweeper);
        ARIADNE_TESTING_REQUIRE(reference.global_bound.has_value());
        auto forward_domain = reference.point.domain();
        forward_domain[1u] = reference_chart.time;
        const auto forward = restriction(reference.point, forward_domain);
        const NativeParameterAdditiveMaps local{{forward}, partial_evaluate(forward, 1u, requested)};
        const auto local_error = [&](const ExactBoxType& observation) {
            const auto proof = evaluate_graded_series_leaf(bounder, reference, observation);
            if (!proof) throw std::logic_error("Expected finite graded SERIES proof");
            const auto error = native_additive_error_envelope(local, NativeParameterErrorEnvelope{{proof->radii}, proof->radii});
            if (!error) throw std::logic_error("Expected finite graded SERIES arithmetic");
            return max(error->reach[0u][0u], error->endpoint[0u]);
        };
        const auto halves = chart.split(0u);
        const FloatDP root_error = local_error(chart);
        const FloatDP leaf_error = max(local_error(halves.first), local_error(halves.second));
        // Establish that refinement is driven by accuracy, not existence.
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(1u), MinimumTemporalOrder(1u), MaximumSpacialOrder(1u), MaximumTemporalOrder(1u));
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto unsplit = solver.step(request);
        ARIADNE_TESTING_PROVE(unsplit.time_step() < requested);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_time_offset(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_parameter_domain(0u), chart);

        const StepSizeType short_step(0.0009765625_x);
        const ValidatedIntegrationRequest next(field, split, suggest(short_step));
        const auto recombined = solver.step(next);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.initial_time(), split.final_time());
        ARIADNE_TESTING_REQUIRE(recombined.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.evolve_model().domain(), chart);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const auto actual = split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed), actual[0u]));
            }
            const auto actual = split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)), actual[0u]));
            const auto continued = recombined.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested + short_step, dp)), continued[0u]));
        }

        // The native error metric must be the same as the legacy graded
        // forward assembly, not the inherited map error or a leaf estimate.
        const auto scored = prepare_graded_series_candidate(bounder, field, mapping,
            reference_chart, 1u, 1u, sweeper, true);
        ARIADNE_TESTING_REQUIRE(scored.global_bound.has_value());
        ARIADNE_TESTING_REQUIRE(scored.native_order_error.has_value());
        const auto ranges = graded_series_range_derivatives(scored.procedure, reference_chart,
            *scored.global_bound, 1u, 1u);
        const auto legacy = assemble_graded_series(reference_chart, scored.centre, ranges, sweeper, 1u, 1u);
        ARIADNE_TESTING_PROVE(scored.native_order_error->raw() == legacy.error().raw());

        // With the initial candidate above tolerance and spatial order
        // fixed, the common driver must request a higher temporal order
        // at the SAME duration, not silently take the previous shorter step.
        solver.set_maximum_temporal_order(4u);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto adapted = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(adapted.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(adapted.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(adapted.parameter_partition()->maximum_depth(), 0u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(0.875_x, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const auto reach = adapted.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed), reach[0u]));
            }
            const auto actual = adapted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)), actual[0u]));
        }
        // A physical affine patch is not an ordinary local proposal.
        solver.set_maximum_temporal_order(1u);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        solver.set_candidate_construction(GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step(request));
    }

    //! \brief Real direct Gronwall defect proof, covering, and SERIES fallback.
    void test_graded_gronwall_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = NativeParameterTestDPModel::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({(p - sqr(p)) * (p + p - NativeParameterTestDPBounds(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.125_x), start(0.5_x);
        const auto make_solver = [&](double tolerance, GradedTaylorSeriesCorrection correction) {
            GradedTaylorSeriesIntegrator solver(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumSpacialOrder(1u), MinimumTemporalOrder(1u), MaximumSpacialOrder(1u), MaximumTemporalOrder(1u));
            solver.set_correction(correction);
            solver.set_gronwall_residual_evaluation_degree(3u);
            return solver;
        };
        const auto maximum = [](const NumericalCertificate& proof) {
            return max(proof.errors.reach[0u][0u], proof.errors.endpoint[0u]);
        };
        auto probe = make_solver(1.0, GradedTaylorSeriesCorrection::GRONWALL);
        auto producer = NumericalProducerTestAccess::producer(probe);
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
        const auto fixed = NumericalProducerTestAccess::fixed_request(request);
        const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(candidate != nullptr);
        const auto halves = chart.split(0u);
        const auto root = producer->certify(*candidate, chart);
        const auto left = producer->certify(*candidate, halves.first);
        const auto right = producer->certify(*candidate, halves.second);
        ARIADNE_TESTING_REQUIRE(root.has_value());
        ARIADNE_TESTING_REQUIRE(left.has_value());
        ARIADNE_TESTING_REQUIRE(right.has_value());
        const FloatDP root_error = maximum(*root);
        const FloatDP leaf_error = max(maximum(*left), maximum(*right));
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);
        auto solver = make_solver(tolerance, GradedTaylorSeriesCorrection::GRONWALL);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        const auto reduced = solver.step(request);
        ARIADNE_TESTING_PROVE(reduced.time_step() < requested);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const auto actual = split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed), actual[0u]));
            }
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }
        const StepSizeType short_step(0.0009765625_x);
        const auto next = solver.step(ValidatedIntegrationRequest(field, split, suggest(short_step)));
        ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        // Fallback must not replace a successful Gronwall covering.
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        const auto preferred = solver.step(fixed);
        ARIADNE_TESTING_REQUIRE(preferred.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(preferred.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_PROVE(native_test_error(preferred.evolve_model()) == native_test_error(split.evolve_model()));

        // On a narrow positive state chart the first-order SERIES proof
        // bounds the coefficient variation, whereas Gronwall pays for the
        // whole residual over the interval. Require the actual finite
        // certificates to separate the two at an identical duration.
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const auto narrow_request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, narrow, suggest(requested), start));
        auto fallback_probe = make_solver(1.0, GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        auto alternatives = NumericalProducerTestAccess::producer(fallback_probe);
        ARIADNE_TESTING_EXPECT_EQUAL(alternatives->candidate_count(), 2u);
        const auto gronwall = alternatives->generate(FixedNumericalRequest(narrow_request), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(gronwall != nullptr);
        const auto gronwall_proof = alternatives->certify(*gronwall, narrow);
        ARIADNE_TESTING_REQUIRE(gronwall_proof.has_value());
        const NativeProposalFeedback feedback{true, NativeParameterProofStatus::AboveTolerance, gronwall_proof->errors};
        const auto series = alternatives->generate(FixedNumericalRequest(narrow_request), 1u, feedback);
        ARIADNE_TESTING_REQUIRE(series != nullptr);
        const auto series_proof = alternatives->certify(*series, narrow);
        ARIADNE_TESTING_REQUIRE(series_proof.has_value());
        const FloatDP ge = maximum(*gronwall_proof), se = maximum(*series_proof);
        ARIADNE_TESTING_REQUIRE(se < ge);
        const double fallback_tolerance = (se.get_d() + ge.get_d()) / 2.0;
        const FloatDP fallback_limit(ExactDouble(fallback_tolerance), dp);
        ARIADNE_TESTING_PROVE(se < fallback_limit);
        ARIADNE_TESTING_PROVE(fallback_limit < ge);
        auto pure = make_solver(fallback_tolerance, GradedTaylorSeriesCorrection::GRONWALL);
        NumericalProducerTestAccess::enable(pure, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, pure.step(narrow_request));
        auto fallback = make_solver(fallback_tolerance, GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        NumericalProducerTestAccess::enable(fallback, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto accepted = fallback.step(narrow_request);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->maximum_depth(), 0u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(1u, dp), NativeParameterTestDPBounds(1.0078125_x, dp), NativeParameterTestDPBounds(1.015625_x, dp)}) {
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample * exp(elapsed),
                    accepted.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
            }
            ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(requested, dp)),
                accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }
    }

    //! \brief Ordinary materialized Gronwall proposals preserve the original-field proof.
    void test_graded_gronwall_materialized_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-0.5_x, 0.5_x}}, insufficient{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.0625_x), start(0.5_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedIntegrationRequest request(field, initial, h, bound, start);
        for (const auto construction : {GradedTaylorSeriesCandidate::DIRECT, GradedTaylorSeriesCandidate::TAYLOR_PATCH}) {
            GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-4), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumSpacialOrder(4u), MinimumTemporalOrder(4u), MaximumSpacialOrder(4u), MaximumTemporalOrder(4u));
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
            solver.set_candidate_construction(construction);
            solver.set_gronwall_residual_evaluation_degree(8u);
            NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto producer = NumericalProducerTestAccess::producer(solver);
            ARIADNE_TESTING_EXPECT_EQUAL(producer->candidate_count(), 1u);
            const auto candidate = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto halves = initial.split(0u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            const auto maps = producer->assemble(*candidate,
                NumericalCovering{{halves.first, *left}, {halves.second, *right}});
            const auto first = solver.step(request);
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), initial);
            ARIADNE_TESTING_REQUIRE(second.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->domain(), initial);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                const auto exact = [&](const StepSizeType& elapsed) {
                    return sample / (NativeParameterTestDPBounds(1u, dp) - sample * NativeParameterTestDPBounds(elapsed, dp));
                };
                ARIADNE_TESTING_PROVE(refines(exact(h), maps.endpoint(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                ARIADNE_TESTING_PROVE(refines(exact(hlf(h)),
                    maps.reaches[0u](Vector<NativeParameterTestDPBounds>{sample, NativeParameterTestDPBounds(hlf(h), dp)})[0u]));
                ARIADNE_TESTING_PROVE(refines(exact(h), first.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                ARIADNE_TESTING_PROVE(refines(exact(h + h), second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step(ValidatedIntegrationRequest(field, initial, h, insufficient, start)));
            // Without a supplied tube the native global bound provides the
            // materialization domain. No implicit switch to DIRECT.
            const auto unbounded = solver.step(NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, initial, suggest(h), start)));
            ARIADNE_TESTING_EXPECT_EQUAL(unbounded.time_step(), h);
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.125_x, dp) / (NativeParameterTestDPBounds(1u, dp) - NativeParameterTestDPBounds(0.125_x, dp) * NativeParameterTestDPBounds(h, dp)),
                unbounded.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0.125_x, dp)})[0u]));
        }
    }

    void test_mp_graded_gronwall_producer() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        // Expose the actual native producer, without substituting a fixture theorem.
        struct Probe : GradedTaylorSeriesIntegrator {
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
            using GradedTaylorSeriesIntegrator::_mp_numerical_producer;
        };
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const StepSizeType start(0.5_x), h(0.125_x), short_step(0.015625_x);
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, narrow, suggest(h), start));
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto make_solver = [&](DegreeType truncation_order, GradedTaylorSeriesCorrection correction) {
                Probe solver(StepMaximumError(1.0));
                solver.set_function_factory(factory);
                solver.set_minimum_spacial_order(truncation_order);
                solver.set_maximum_spacial_order(truncation_order);
                solver.set_minimum_temporal_order(truncation_order);
                solver.set_maximum_temporal_order(truncation_order);
                solver.set_correction(correction);
                solver.set_gronwall_residual_evaluation_degree(8u);
                NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
                return solver;
            };
            const auto verify = [&](const ValidatedIntegrationStep& result) {
                const auto endpoint = result.evolve_model();
                const auto* native = dynamic_cast<const M*>(endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), narrow);
                const B elapsed(result.final_time() - start, precision);
                for (const auto& a : {narrow[0u].lower_bound(), narrow[0u].upper_bound()}) {
                    const B sample(Dyadic(a), precision);
                    ARIADNE_TESTING_PROVE(refines(sample*exp(elapsed), (*native)(Vector<B>{sample})[0u]));
                }
            };
            const auto maximum = [](const TypedNumericalCertificate<FloatMP>& proof) {
                return max(proof.errors.reach[0u][0u], proof.errors.endpoint[0u]);
            };
            auto probe = make_solver(1u, GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
            auto alternatives = probe._mp_numerical_producer(FloatMP(1u, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(alternatives->candidate_count(), 2u);
            const auto gronwall = alternatives->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(gronwall != nullptr);
            const auto gp = alternatives->certify(*gronwall, narrow);
            ARIADNE_TESTING_REQUIRE(gp.has_value());
            const TypedNativeProposalFeedback<FloatMP> feedback{true, NativeParameterProofStatus::AboveTolerance, gp->errors};
            const auto series = alternatives->generate(FixedNumericalRequest(fixed), 1u, feedback);
            ARIADNE_TESTING_REQUIRE(series != nullptr);
            const auto sp = alternatives->certify(*series, narrow);
            ARIADNE_TESTING_REQUIRE(sp.has_value());
            const FloatMP ge = maximum(*gp), se = maximum(*sp);
            ARIADNE_TESTING_REQUIRE(se < ge);
            const FloatMP separated = hlf(B(ge)+B(se)).value();
            ARIADNE_TESTING_PROVE(se < separated);
            ARIADNE_TESTING_PROVE(separated < ge);
            auto pure = make_solver(1u, GradedTaylorSeriesCorrection::GRONWALL);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, pure.step_native(fixed, separated));
            const auto recovered = probe.step_native(fixed, separated);
            ARIADNE_TESTING_EXPECT_EQUAL(recovered.time_step(), h);
            verify(recovered);

            const FloatMP limit(0x1p-10_x, precision);
            const Vector<B> wide{B(Dyadic(0), Dyadic(2), precision)};
            for (auto construction : {GradedTaylorSeriesCandidate::DIRECT, GradedTaylorSeriesCandidate::TAYLOR_PATCH}) {
                auto solver = make_solver(4u, GradedTaylorSeriesCorrection::GRONWALL);
                solver.set_candidate_construction(construction);
                const auto first = solver.step_native(fixed.with_native_mp_bounding_box(wide), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                verify(first);
                const auto next = solver.step_native(
                    ValidatedIntegrationRequest(field, first, suggest(short_step)).with_native_mp_bounding_box(wide), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
                verify(next);
                const Vector<B> excludes_future{B(Dyadic(narrow[0u].lower_bound()), Dyadic(narrow[0u].upper_bound()), precision)};
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver.step_native(fixed.with_native_mp_bounding_box(excludes_future), limit));
            }

            // The physical-patch materialization and the fallback use the
            // original Procedure provenance; certification is on the actual
            // transformed field, not the surrogate patch.
            for (auto construction : {GradedTaylorSeriesCandidate::DIRECT, GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                      GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
                auto solver = make_solver(4u, GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
                solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
                solver.set_candidate_construction(construction);
                solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.0009765625));
                for (auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                    solver.set_affine_bounding_coordinates(coordinates);
                    const auto first = solver.step_native(
                        ValidatedIntegrationRequest(field, narrow, suggest(short_step), start), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), short_step);
                    ARIADNE_TESTING_REQUIRE(first.has_affine_continuation());
                    verify(first);
                    const auto next = solver.step_native(ValidatedIntegrationRequest(field, first, suggest(short_step)), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
                    ARIADNE_TESTING_REQUIRE(next.has_affine_continuation());
                    verify(next);
                }
            }
        }
    }

    void test_mp_original_affine_series_and_residual_coefficients() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.1875_x}, {0.25_x, 0.5_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[1u], x[1u]-x[1u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-6));
            solver.set_minimum_spacial_order(3u);
            solver.set_maximum_spacial_order(3u);
            solver.set_minimum_temporal_order(3u);
            solver.set_maximum_temporal_order(3u);
            solver.set_function_factory(ValidatedFunctionPatchFactory(
                new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
            solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
            const FloatMP limit(0x1p-10_x, precision);
            for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                solver.set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                for (auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                    solver.set_affine_bounding_coordinates(coordinates);
                    const auto first = solver.step_native(ValidatedIntegrationRequest(field, chart, suggest(h), start), limit);
                    const auto second = solver.step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    for (const auto* result : {&first, &second}) {
                        ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                        const auto endpoint = result->evolve_model();
                        const auto* native = dynamic_cast<const M*>(endpoint.raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                        const B elapsed(result->final_time() - start, precision);
                        for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                            for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                                const B x0(Dyadic(a), precision), y0(Dyadic(b), precision);
                                const auto value = (*native)(Vector<B>{x0, y0});
                                ARIADNE_TESTING_PROVE(refines(x0 + elapsed*y0, value[0u]));
                                ARIADNE_TESTING_PROVE(refines(y0, value[1u]));
                            }
                        }
                    }
                }
            }

            // For x'=x+t+p and L=1, the residual forcing is exactly t+p.
            // Its normalized divided-power coefficients are t0+p, h, 0.
            const auto args = EffectiveScalarMultivariateFunction::coordinates(3u);
            const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{args[0u]+args[1u]+args[2u]});
            const ExactBoxType initial{{0.125_x, 0.1875_x}}, parameters{{0.25_x, 0.5_x}};
            const Matrix<B> linear(1u, 1u, B(1u, precision));
            const auto forcing = graded_flow_residual_coefficients(timed, linear, initial, parameters,
                start, h, 2u, 2u, precision);
            ARIADNE_TESTING_REQUIRE(forcing.size() == 3u);
            for (const auto& coefficient : forcing) {
                ARIADNE_TESTING_EXPECT_EQUAL(coefficient.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(coefficient.domain(), product(initial, parameters));
            }
            const B p(0.375_x, precision);
            const Vector<B> sample{B(0.15625_x, precision), p};
            ARIADNE_TESTING_PROVE(refines(B(start, precision)+p, forcing[0u](sample)[0u]));
            ARIADNE_TESTING_PROVE(refines(B(h, precision), forcing[1u](sample)[0u]));
            ARIADNE_TESTING_PROVE(refines(B(0u, precision), forcing[2u](sample)[0u]));
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                graded_flow_residual_coefficients(timed, linear, initial, parameters, start, h, 2u, 2u, other));
        }
    }

    void test_mp_graded_series_public_continuation() {
        using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using NativeBounds = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto chart = product(initial, parameters);
        const StepSizeType start(0.5_x), duration(0.125_x);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{clock + parameter});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-6));
            solver.set_minimum_spacial_order(2u);
            solver.set_maximum_spacial_order(2u);
            solver.set_minimum_temporal_order(2u);
            solver.set_maximum_temporal_order(4u);
            solver.set_function_factory(ValidatedFunctionPatchFactory(
                new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
            const FloatMP limit(0x1p-10_x, precision);
            const ValidatedIntegrationRequest request(field, initial, start, suggest(duration), parameters);
            const Vector<NativeBounds> wide{NativeBounds(Dyadic(-1), Dyadic(2), precision)};
            const auto first = solver.step_native(request.with_native_mp_bounding_box(wide), limit);
            const auto second = solver.step_native(
                ValidatedIntegrationRequest(field, first, suggest(duration)).with_native_mp_bounding_box(wide), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), duration);
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), duration);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                const auto endpoint_model = result->evolve_model();
                const auto* endpoint = dynamic_cast<const NativePatch*>(endpoint_model.raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                const NativeBounds elapsed(result->final_time() - start, precision), initial_clock(start, precision);
                for (const auto& a : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const NativeBounds x(Dyadic(a), precision), p(Dyadic(b), precision);
                        const auto exact = x + elapsed * (p + initial_clock) + hlf(elapsed * elapsed);
                        ARIADNE_TESTING_PROVE(refines(exact, (*endpoint)(Vector<NativeBounds>{x, p})[0u]));
                    }
                }
            }
            // The first-order time polynomial cannot meet this tolerance
            // for x'=t+p on this duration. The shared order cursor must
            // advance at the same fixed duration rather than reducing h.
            auto fixed = IntegrationDetail::NumericalProducerTestAccess::fixed_request(request);
            solver.set_minimum_temporal_order(1u);
            solver.set_maximum_temporal_order(1u);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
            solver.set_maximum_temporal_order(3u);
            const auto higher_order = solver.step_native(fixed, limit);
            ARIADNE_TESTING_EXPECT_EQUAL(higher_order.time_step(), duration);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_native(request, FloatMP(0x1p-10_x, other)));
            const Vector<NativeBounds> excludes_future{NativeBounds(Dyadic(0), Dyadic(0.1875_x), precision)};
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step_native(request.with_native_mp_bounding_box(excludes_future), limit));
        }
    }

    void test_mp_classical_series_public_continuation() {
        using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using NativeBounds = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto chart = product(initial, parameters);
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{clock + parameter});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            TaylorSeriesIntegrator solver(StepMaximumError(1e-6), Order(4u));
            solver.set_function_factory(ValidatedFunctionPatchFactory(
                new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
            const FloatMP limit(0x1p-10_x, precision);
            const ValidatedIntegrationRequest request(field, initial, start, suggest(duration), parameters);
            const Vector<NativeBounds> wide{NativeBounds(Dyadic(-1), Dyadic(2), precision)};
            const auto first = solver.step_native(request.with_native_mp_bounding_box(wide), limit);
            const auto second = solver.step_native(
                ValidatedIntegrationRequest(field, first, suggest(duration)).with_native_mp_bounding_box(wide), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), duration);
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), duration);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                const auto* endpoint = dynamic_cast<const NativePatch*>(result->evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                const NativeBounds elapsed(result->final_time() - start, precision), initial_clock(start, precision);
                for (const auto& a : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const NativeBounds x(Dyadic(a), precision), p(Dyadic(b), precision);
                        const auto exact = x + elapsed * (p + initial_clock) + hlf(elapsed * elapsed);
                        ARIADNE_TESTING_PROVE(refines(exact, (*endpoint)(Vector<NativeBounds>{x, p})[0u]));
                    }
                }
            }
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_native(request, FloatMP(0x1p-10_x, other)));
            const Vector<NativeBounds> excludes_future{NativeBounds(Dyadic(0), Dyadic(0.1875_x), precision)};
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step_native(request.with_native_mp_bounding_box(excludes_future), limit));
        }
    }

    //! \brief Self-bounding MP SERIES must use its own inclusion proof, not an external Euler tube.
    void test_mp_self_bounding_series_public_continuation() {
        using namespace IntegrationDetail;
        using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using NativeBounds = FloatMPBounds;
        const ExactBoxType states{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{0.25_x, 0.5_x}};
        const auto chart = product(states, parameters);
        const StepSizeType start(0.5_x), duration(0.125_x);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{clock + parameter});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), Order(4u));
            solver.set_function_factory(factory);
            solver.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
            const FloatMP limit(0x1p-10_x, precision);
            const ValidatedIntegrationRequest request(field, states, start, suggest(duration), parameters);
            const Vector<NativeBounds> wide{NativeBounds(Dyadic(-2), Dyadic(2), precision)};
            const auto first = solver.step_native(request.with_native_mp_bounding_box(wide), limit);
            const auto second = solver.step_native(ValidatedIntegrationRequest(field, first, suggest(duration)), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), duration);
            ARIADNE_TESTING_PROVE(second.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_PROVE(second.time_step() <= duration);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                const auto endpoint = result->evolve_model();
                const auto* native = dynamic_cast<const NativePatch*>(endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                const NativeBounds elapsed(result->final_time() - start, precision), initial_clock(start, precision);
                for (const auto& a : {states[0u].lower_bound(), states[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const NativeBounds state(Dyadic(a), precision), param(Dyadic(b), precision);
                        const auto exact = state + elapsed * (param + initial_clock) + hlf(elapsed * elapsed);
                        ARIADNE_TESTING_PROVE(refines(exact, (*native)(Vector<NativeBounds>{state, param})[0u]));
                    }
                }
            }
            const Vector<NativeBounds> too_small{NativeBounds(Dyadic(-0.125_x), Dyadic(0.125_x), precision)};
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step_native(request.with_native_mp_bounding_box(too_small), limit));

            // The same analytic counterexample as in DP: at h=4,
            // exp(4) lies outside the centred degree-two flow proposal
            // produced from the degree-one field differential.
            // A loose tolerance must not bypass the existence test.
            TaylorSeriesBounderIntegrator loose(StepMaximumError(100.0), Order(1u));
            loose.set_function_factory(factory);
            const auto state_coordinate = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
            const ValidatedVectorMultivariateFunction exponential(EffectiveVectorMultivariateFunction{state_coordinate});
            const ExactBoxType narrow{{1.0_x, 1.015625_x}};
            const StepSizeType impossible_duration(4u);
            const auto bad = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(exponential, narrow, suggest(impossible_duration)));
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                loose.step_native(bad, FloatMP(100u, precision)));
            const auto adaptive = loose.step_native(
                ValidatedIntegrationRequest(exponential, narrow, suggest(impossible_duration)),
                FloatMP(100u, precision));
            ARIADNE_TESTING_PROVE(adaptive.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_PROVE(adaptive.time_step() < impossible_duration);
            ARIADNE_TESTING_PROVE(refines(exp(NativeBounds(adaptive.time_step(), precision)),
                cast_singleton(adaptive.native_evolve<FloatMP>()[0u])));
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    // Default CTest execution registers the entire suite; --case selects
    // one exact named regression for local diagnosis.
    std::string selected;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && std::string_view(argv[1]) == "--case") {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << "--case requires an exact SERIES evidence test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_series_evidence"
        : "test_series_evidence." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define SERIES_EVIDENCE_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestSeriesEvidence, method);    \
        ++registered;                                                            \
    }
#include "series_evidence_cases.inc"
#undef SERIES_EVIDENCE_CASE
    if (registered == 0u) {
        std::cerr << "Unknown SERIES evidence test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
