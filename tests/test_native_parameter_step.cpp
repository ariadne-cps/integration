/***************************************************************************
 *            tests/test_native_parameter_step.cpp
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

/** @file tests/test_native_parameter_step.cpp
 *  @brief Requested numerical duration takes precedence over temporal reduction.
 */

#include <new>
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
#include "common_equation_producers.hpp"

using namespace Ariadne;

namespace {

using Ariadne::Testing::for_each_common_equation_producer;

using NativeParameterTestDPBounds = FloatDPBounds;
using NativeParameterTestDPModel = ValidatedVectorMultivariateTaylorFunctionModelDP;

//! \brief Inspect the concrete DP error without assuming the type-erased error has raw().
FloatDP native_test_error(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const NativeParameterTestDPModel*>(patch.raw_pointer());
    if (native == nullptr) throw std::logic_error("Expected a native DP Taylor test patch");
    return native->error().raw();
}

using IntegrationDetail::NativeParameterStepTrial;
using IntegrationDetail::certify_native_parameter_step;

//! \brief Test producer using the ordinary numerical virtual interface.
//! \details Supply the existing native proof operations at their normal
//! numerical boundary, not by inserting a program into a request or
//! bypassing the actual IntegratorBase dispatch. This fixture deliberately
//! does not claim that every concrete production method already exposes
//! these operations separately from its validated result.
template<class Prepare, class Certify, class Assemble>
class NativeProofFixture final : public IntegratorBase {
    StepSizeType _minimum;
    Prepare _prepare;
    Certify _certify;
    Assemble _assemble;
    std::optional<ExactDouble> _maximum_error;

  public:
    NativeProofFixture(const StepSizeType& minimum, SizeType depth,
                       ParameterPartitionPolicy policy, Prepare prepare,
                       Certify certify, Assemble assemble,
                       std::optional<ExactDouble> maximum_error = std::nullopt)
        : _minimum(minimum), _prepare(std::move(prepare)),
          _certify(std::move(certify)), _assemble(std::move(assemble)),
          _maximum_error(maximum_error) {
        this->_set_numerical_partition_policy(depth, policy);
    }
    NativeProofFixture* clone() const override { return new NativeProofFixture(*this); }
    OutputStream& _write(OutputStream& os) const override { return os << "NativeProofFixture"; }

  protected:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override {
        if (!_maximum_error.has_value()) return std::nullopt;
        return LocalAccuracySettings{_maximum_error, TrivialSweeper<FloatDP>(dp)};
    }

    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
        const auto chart = request.has_initial_mapping()
            ? request.initial_mapping().domain()
            : product(request.initial(), request.constant_parameter_domain());
        return this->_certify_native_function(request, chart, _minimum, _prepare, _certify, _assemble);
    }
};

//! \brief A typed producer fixture that exercises the real common dispatch.
//! \details Synthetic candidates isolate the orchestration; this is not
//! qualification of an additional native numerical algorithm.
template<class CandidateType, class Generate, class Certify, class Assemble>
class AlternativeProducerFixture final : public IntegratorBase {
    Generate _generate;
    Certify _certify;
    Assemble _assemble;
    SizeType _count;
    ExactDouble _tolerance = ExactDouble(0.125);
  public:
    AlternativeProducerFixture(Generate generate, Certify certify, Assemble assemble, SizeType count)
        : _generate(std::move(generate)), _certify(std::move(certify)), _assemble(std::move(assemble)), _count(count) {
        IntegrationDetail::NumericalProducerTestAccess::enable(*this, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
    }
    AlternativeProducerFixture* clone() const override { return new AlternativeProducerFixture(*this); }
    OutputStream& _write(OutputStream& os) const override { return os << "AlternativeProducerFixture"; }
  protected:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override {
        return LocalAccuracySettings{_tolerance, TrivialSweeper<FloatDP>(dp)};
    }
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override {
        if (sweeper) throw std::logic_error("Unexpected fixture sweep retuning");
        if (tolerance) _tolerance = *tolerance;
    }
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override {
        using namespace IntegrationDetail;
        // A tolerance-dependent fixture can produce different certified
        // arithmetic on the actual retuned clone, not on a call counter.
        if constexpr (std::is_invocable_v<Generate&, const FixedNumericalRequest&, const FloatDP&>) {
            auto configured_generate = [operation = _generate, tolerance = FloatDP(_tolerance, dp)]
                                       (const FixedNumericalRequest& request) mutable {
                return operation(request, tolerance);
            };
            return make_numerical_producer<CandidateType, SizeType>(
                StepSizeType(0.0625_x), FloatDP(_tolerance, dp), SizeType(1u),
                std::move(configured_generate), _certify, _assemble, _count);
        } else {
            return make_numerical_producer<CandidateType, SizeType>(
                StepSizeType(0.0625_x), FloatDP(_tolerance, dp), SizeType(1u),
                _generate, _certify, _assemble, _count);
        }
    }
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
        throw std::logic_error("Alternative producer test must use common acceptance");
    }
};

//! \brief One global constant-in-time candidate p(a,t)=a for the exact
//! equation x'=a(1-a), x(0)=a, a in [0,1].
//! \details The polynomial is not declared to be the solution. The actual
//! correction operator is T(e)(t)=t*a(1-a); its state Lipschitz constant is
//! zero and its defect is bounded using the shared residual patch on each
//! parameter subdomain. The existing posterior correction theorem is used
//! in this test, not built into the common adaptation algorithm.
struct Candidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunctionPatch point;
    ValidatedVectorMultivariateFunctionPatch residual;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return point; }
};

Candidate make_candidate(const StepSizeType& duration, const ExactBoxType& chart) {
    const auto coordinates = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
    const auto parameter = coordinates.get(0u);
    return {duration, ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel({parameter})),
            ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel({parameter - sqr(parameter)}))};
}

//! \brief Real numerical local error proof before assigning a uniform radius.
std::optional<FloatDP> certify_correction(const Candidate& candidate, const ExactBoxType& leaf_domain) {
    const UpperBoxType residual_range(candidate.residual.range(leaf_domain, BoundingMethod::Bernstein, 0u));
    const FloatDP defect = (NativeParameterTestDPBounds(candidate.time_step(), dp) * NativeParameterTestDPBounds(mag(residual_range[0u]).raw())).upper_raw();
    const PosteriorCorrectionBounds bounds{defect, FloatDP(0u, dp)};
    return certify_contractive_correction({{bounds, bounds}}, FloatDP(0.1875_x, dp));
}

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

//! \brief One immutable initial chart used by a fixed-duration bounding trial.
//! \details Only ranges of the shared state map are evaluated on a leaf.
struct BoundingCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunctionPatch mapping;
    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

class TestNativeParameterStep : public Ariadne::Testing::ContextFixture {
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

    //! \brief The same native producer can serve timed equations and surrogate subproblems.
    void test_timed_additive_producers() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{-0.25_x, 0.25_x}};
        const UpperBoxType bound{{-2, 2}};
        const UpperBoxType insufficient{{-0.125_x, 0.125_x}};
        const StepSizeType start(1u), h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto input = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{clock + input});
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        const ValidatedIntegrationRequest request(field, initial, start, h, parameters, bound);
        const auto chart = product(initial, parameters);
        const auto expected = [](const NativeParameterTestDPBounds& x0, const NativeParameterTestDPBounds& a, const NativeParameterTestDPBounds& time) {
            const NativeParameterTestDPBounds elapsed = time - NativeParameterTestDPBounds(1u, dp);
            return x0 + a * elapsed + (sqr(time) - NativeParameterTestDPBounds(1u, dp)) / NativeParameterTestDPBounds(2u, dp);
        };
        const auto check_public = [&](IntegratorBase* solver, const StepSizeType& offset) {
            NumericalProducerTestAccess::enable(*solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto first = solver->step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_offset(), offset);
            ARIADNE_TESTING_PROVE(first.has_explicit_time());
            ARIADNE_TESTING_EXPECT_EQUAL(first.constant_parameter_domain(), parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(first.reach_parameter_domain(0u), chart);
            const auto second = solver->step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), chart);
            for (const NativeParameterTestDPBounds& x0 : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const auto sections = first.reach_sections(start + hlf(h));
                    ARIADNE_TESTING_REQUIRE(sections.size() != 0u);
                    for (const auto& section : sections) {
                        const auto reach = section(Vector<NativeParameterTestDPBounds>{x0, a});
                        ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + hlf(h), dp)), reach[0u]));
                    }
                    const auto endpoint = first.evolve_model()(Vector<NativeParameterTestDPBounds>{x0, a});
                    const auto continued = second.evolve_model()(Vector<NativeParameterTestDPBounds>{x0, a});
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + h, dp)), endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + h + h, dp)), continued[0u]));
                }
            }
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver->step(ValidatedIntegrationRequest(field, initial, start, h, parameters, insufficient)));

        };

        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        ExponentialSeriesIntegrator interpolated(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&posterior),
                                      static_cast<IntegratorBase*>(&exponential), static_cast<IntegratorBase*>(&interpolated)}) {
            check_public(solver, start);
            const auto producer = NumericalProducerTestAccess::producer(*solver);
            const SizeType slot = solver == &interpolated ? 1u : 0u;
            std::optional<NativeProposalFeedback> previous;
            if (slot != 0u) {
                const auto baseline = producer->generate(FixedNumericalRequest(request), 0u, std::nullopt);
                ARIADNE_TESTING_REQUIRE(baseline != nullptr);
                const auto proof = producer->certify(*baseline, chart);
                ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, producer->maximum_error()) != NativeParameterProofStatus::Certified);
                previous = NativeProposalFeedback{true, native_parameter_proof_status(proof, producer->maximum_error()),
                    proof ? std::optional<NativeParameterErrorEnvelope>(proof->errors) : std::nullopt};
            }
            const auto candidate = producer->generate(FixedNumericalRequest(request), slot, previous);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto halves = chart.split(1u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            const auto maps = producer->assemble(*candidate, NumericalCovering{{halves.first, *left}, {halves.second, *right}});
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.constant_parameters, parameters);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.time_index, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.time_offset, start);
            for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(expected(NativeParameterTestDPBounds(0u, dp), a, NativeParameterTestDPBounds(start + h, dp)),
                    maps.endpoint(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), a})[0u]));
            }
        }

        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&classical), static_cast<IntegratorBase*>(&graded),
                                      static_cast<IntegratorBase*>(&picard), static_cast<IntegratorBase*>(&graded_picard)}) {
            check_public(solver, StepSizeType(0u));
            // In a nested numerical subproblem the native parameter axes
            // are fresh inputs, not coordinates of the outer partition.
            // Observe both state leaves on the SAME global candidate.
            const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(initial, sweeper));
            const auto producer = NumericalProducerTestAccess::producer(*solver);
            const auto candidate = producer->generate(FixedNumericalRequest(request, mapping), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(candidate->splitting_map().domain(), initial);
            const auto halves = initial.split(0u);
            const auto left = producer->certify(*candidate, halves.first);
            const auto right = producer->certify(*candidate, halves.second);
            ARIADNE_TESTING_REQUIRE(left.has_value() && right.has_value());
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(left->errors, producer->maximum_error()));
            ARIADNE_TESTING_PROVE(native_parameter_errors_fit(right->errors, producer->maximum_error()));
            const NumericalCovering covering{{halves.first, *left}, {halves.second, *right}};
            const auto maps = producer->assemble(*candidate, covering);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.time_index, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.constant_parameters.dimension(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), chart);
            ARIADNE_TESTING_REQUIRE(maps.reaches.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.reaches[0u].domain()[2u], parameters[0u]);
            for (const NativeParameterTestDPBounds& x0 : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const auto endpoint = maps.endpoint(Vector<NativeParameterTestDPBounds>{x0, a});
                    const auto reach = maps.reaches[0u](Vector<NativeParameterTestDPBounds>{x0, NativeParameterTestDPBounds(start + hlf(h), dp), a});
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + h, dp)), endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(expected(x0, a, NativeParameterTestDPBounds(start + hlf(h), dp)), reach[0u]));
                }
            }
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

    //! \brief Fixed-count native Picard: one recurrence, local induction certificates.
    void test_taylor_picard_producer() {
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
            return TaylorPicardIntegrator(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumTemporalOrder(2u), MaximumTemporalOrder(2u));
        };
        auto probe = make_solver(1.0);
        auto producer = NumericalProducerTestAccess::producer(probe);
        ARIADNE_TESTING_REQUIRE(producer != nullptr);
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
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_time_offset(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_parameter_domain(0u), chart);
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

        // Without any existence certificate the point recurrence is only
        // a proposal, even when the requested accuracy is very loose.
        auto loose = make_solver(100.0);
        loose.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
        auto unbounded = NumericalProducerTestAccess::producer(loose);
        const auto proposal = unbounded->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(proposal != nullptr);
        ARIADNE_TESTING_PROVE(!unbounded->certify(*proposal, chart).has_value());
        NumericalProducerTestAccess::enable(loose, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, loose.step(fixed));

        // The adaptive configuration must also recover this duration by
        // splitting, not merely support a loose early-stop example.
        solver.set_minimum_temporal_order(0u);
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto adaptive_split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(adaptive_split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(adaptive_split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(adaptive_split.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                adaptive_split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }
    }

    //! \brief An exact adaptive cap need not itself be a binary64 domain endpoint.
    void test_adaptive_nonrepresentable_relative_time() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        const auto cap = h+delta;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const auto check = [&](const auto& run, const auto& check_endpoint) {
            // The first step reaches a physical time which is not an exact
            // binary64 value. The local elapsed-time axis remains binary64.
            const ValidatedIntegrationRequest request(field, initial, suggest(cap), delta);
            const auto first = run(request);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(first.final_time(), h+delta);
            const ValidatedIntegrationRequest continuation(field, first, suggest(cap));
            const auto second = run(continuation);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), h+delta);
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), h+h+delta);
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, run(fixed));
            check_endpoint(second);
        };
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6));
        NumericalProducerTestAccess::enable(ordinary, 0u, ParameterPartitionPolicy::STATIC);
        check([&](const auto& request) { return ordinary.step(request); }, [&](const auto& second) {
            const NativeParameterTestDPBounds sample(0.125_x, dp), elapsed(h+h, dp);
            ARIADNE_TESTING_PROVE(refines(sample + elapsed,
                second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        });
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            TaylorPicardIntegrator native_solver(StepMaximumError(1e-6));
            native_solver.set_function_factory(factory);
            const FloatMP limit(0.125_x, precision);
            check([&](const auto& request) { return native_solver.step_native(request, limit); },
                [&](const auto& second) {
                    const auto* endpoint = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelMP*>(
                        second.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                    const FloatMPBounds sample(0.125_x, precision), elapsed(h+h, precision);
                    ARIADNE_TESTING_PROVE(refines(sample + elapsed, (*endpoint)(Vector<FloatMPBounds>{sample})[0u]));
                });
        }
    }

    //! \brief Adaptive Picard selects the same global point as the legacy loop.
    void test_taylor_picard_adaptive_producer() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{1.0_x, 1.015625_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType duration(0.125_x);
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, initial, suggest(duration)));
        const auto make_solver = [&](double tolerance, DegreeType minimum, DegreeType maximum) {
            return TaylorPicardIntegrator(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumTemporalOrder(minimum), MaximumTemporalOrder(maximum));
        };
        auto probe = make_solver(1.0, 0u, 4u);
        const auto bound = probe.bounder().try_compute_fixed(field, initial,
            StepSizeType(0u), ExactBoxType(0u), false, duration);
        ARIADNE_TESTING_REQUIRE(bound.has_value());
        const auto wide_domain = product(initial,
            ExactIntervalType(StepSizeType(0u) - duration, duration), ExactBoxType(0u));
        const auto seed = probe.function_factory().create_constants(wide_domain, cast_singleton(*bound));
        const auto seed_error = native_test_error(seed);
        ARIADNE_TESTING_PROVE(seed_error > FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(seed_error < FloatDP(1u, dp));

        // Inspect only the selected point, not its attached uniform error.
        // This distinguishes iteration counts even when both validated
        // enclosures contain the exact solution.
        const auto point_value = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
            const auto* native = dynamic_cast<const NativeParameterTestDPModel*>(patch.raw_pointer());
            if (native == nullptr) throw std::logic_error("Expected native Picard point");
            auto point = *native;
            point.model(0u).set_error(0u);
            return point(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(1.015625_x, dp), NativeParameterTestDPBounds(duration, dp)})[0u];
        };
        const auto check = [&](double tolerance, DegreeType minimum,
                               DegreeType expected_count, DegreeType other_count) {
            auto adaptive = make_solver(tolerance, minimum, 4u);
            const auto legacy = adaptive.flow_step(field, initial, duration, *bound);
            auto fixed = make_solver(tolerance, expected_count, expected_count);
            const auto expected = fixed.flow_step(field, initial, duration, *bound);
            auto other = make_solver(tolerance, other_count, other_count);
            const auto different = other.flow_step(field, initial, duration, *bound);
            const auto expected_point = point_value(expected);
            const auto other_point = point_value(different);
            ARIADNE_TESTING_PROVE(expected_point.upper_raw() < other_point.lower_raw() ||
                                  other_point.upper_raw() < expected_point.lower_raw());
            const auto legacy_point = point_value(legacy);
            ARIADNE_TESTING_PROVE(refines(legacy_point, expected_point));
            ARIADNE_TESTING_PROVE(refines(expected_point, legacy_point));

            NumericalProducerTestAccess::enable(adaptive, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto step = adaptive.step(request);
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
            const auto selected_point = point_value(step.reach_models()[0u]);
            ARIADNE_TESTING_PROVE(refines(selected_point, expected_point));
            ARIADNE_TESTING_PROVE(refines(expected_point, selected_point));
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(1u, dp), NativeParameterTestDPBounds(1.0078125_x, dp), NativeParameterTestDPBounds(1.015625_x, dp)}) {
                for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(duration, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(elapsed),
                        step.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
                }
                ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(duration, dp)),
                    step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }
        };
        // A seed already below tolerance still requires one update.
        check(1.0, 0u, 1u, 2u);
        // Equality does not trigger the strict previous-error stop.
        // The first update improves the seed, then the second is required.
        check(seed_error.get_d(), 0u, 2u, 1u);
        // The minimum is a zero-based iteration index in the legacy loop.
        check(1.0, 2u, 3u, 2u);
    }

    //! \brief Real graded Picard: invariant tube and accuracy without a bounder.
    void test_graded_picard_producer() {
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
        const auto make_solver = [](double tolerance, Nat refinements) {
            GradedTaylorPicardIntegrator solver(StepMaximumError(tolerance), Order(2u));
            solver.set_maximum_error_refinement_iterations(refinements);
            return solver;
        };
        auto probe = make_solver(1.0, 1u);
        auto producer = NumericalProducerTestAccess::producer(probe);
        ARIADNE_TESTING_REQUIRE(producer != nullptr);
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
        // A broad budget may select the cheap certificate while a tight
        // budget triggers the defect certificate. Probe both on the same
        // proposal: strict zero cannot accept any nonnegative error.
        const auto fallback_root = producer->certify_with_budget(*candidate, chart,
            std::optional<FloatDP>(FloatDP(0u, dp)), true);
        ARIADNE_TESTING_REQUIRE(fallback_root.has_value());
        const FloatDP root_error = min(maximum(*root), maximum(*fallback_root));
        const FloatDP leaf_error = max(maximum(*left), maximum(*right));
        ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
        const double tolerance = (leaf_error.get_d() + root_error.get_d()) / 2.0;
        const FloatDP limit(ExactDouble(tolerance), dp);
        ARIADNE_TESTING_PROVE(leaf_error < limit);
        ARIADNE_TESTING_PROVE(limit < root_error);

        auto solver = make_solver(tolerance, 1u);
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
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_time_offset(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.reach_parameter_domain(0u), chart);

        const StepSizeType short_step(0.0009765625_x);
        const auto next = solver.step(ValidatedIntegrationRequest(field, split, suggest(short_step)));
        ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);

        // Also exercise the historical unlimited refinement mode, which
        // stops according to the native relative-improvement criterion.
        auto unlimited = make_solver(1.0, 0u);
        NumericalProducerTestAccess::enable(unlimited, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto refined = unlimited.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.time_step(), requested);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                    split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed),
                    refined.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u]));
            }
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)),
                refined.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested + short_step, dp)),
                next.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }

        // Independently cloned solvers must preserve proposal, proof and
        // completion for both bounded and unlimited native refinement.
        for (const Nat refinements : {Nat(1u), Nat(0u)}) {
            auto refinement_solver = make_solver(1.0, refinements);
            NumericalProducerTestAccess::enable(refinement_solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            std::unique_ptr<GradedTaylorPicardIntegrator> cloned(refinement_solver.clone());
            const auto baseline = refinement_solver.step(fixed);
            const auto observed = cloned->step(fixed);
            ARIADNE_TESTING_EXPECT_EQUAL(baseline.time_step(), requested);
            ARIADNE_TESTING_EXPECT_EQUAL(observed.time_step(), baseline.time_step());
            ARIADNE_TESTING_REQUIRE(baseline.parameter_partition().has_value());
            ARIADNE_TESTING_REQUIRE(observed.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(observed.parameter_partition()->maximum_depth(),
                baseline.parameter_partition()->maximum_depth());
            ARIADNE_TESTING_EXPECT_EQUAL(observed.parameter_partition()->domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(observed.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(observed.reach_models().size(), baseline.reach_models().size());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.875_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
                const auto initial_value = sample * (NativeParameterTestDPBounds(1u, dp) - sample) * (sample + sample - NativeParameterTestDPBounds(1u, dp));
                for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.0625_x, dp), NativeParameterTestDPBounds(requested, dp)}) {
                    const auto a = baseline.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u];
                    const auto b = observed.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed})[0u];
                    ARIADNE_TESTING_PROVE(refines(a, b));
                    ARIADNE_TESTING_PROVE(refines(b, a));
                    ARIADNE_TESTING_PROVE(refines(initial_value * exp(elapsed), b));
                }
                const auto a = baseline.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                const auto b = observed.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                ARIADNE_TESTING_PROVE(refines(a, b));
                ARIADNE_TESTING_PROVE(refines(b, a));
                ARIADNE_TESTING_PROVE(refines(initial_value * exp(NativeParameterTestDPBounds(requested, dp)), b));
            }
        }

        // A narrow positive chart and a first-order trial tube cannot
        // absorb the quadratic time defect at h=1/2. A loose accuracy
        // target must not turn this failed inclusion into a certificate.
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const auto impossible = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, narrow, suggest(StepSizeType(0.5_x))));
        GradedTaylorPicardIntegrator loose(StepMaximumError(100.0), Order(1u));
        loose.set_maximum_error_refinement_iterations(1u);
        auto unvalidated = NumericalProducerTestAccess::producer(loose);
        const auto proposal = unvalidated->generate(FixedNumericalRequest(impossible), 0u, std::nullopt);
        ARIADNE_TESTING_REQUIRE(proposal != nullptr);
        ARIADNE_TESTING_PROVE(!unvalidated->certify(*proposal, narrow).has_value());
        NumericalProducerTestAccess::enable(loose, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, loose.step(impossible));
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

    //! \brief External compute-only bounders cannot select the transaction duration.
    void test_legacy_bounder_fixed_adapter() {
        using namespace Ariadne::IntegrationDetail;
        class LegacyBounder final : public BounderInterface {
            EulerBounder _native;
          public:
            enum class Mode { EXACT, SHORT, INCONCLUSIVE, INVALID };
            Mode mode = Mode::EXACT;
            mutable SizeType calls = 0u;
            mutable SizeType convention = 0u;
            LegacyBounder* clone() const override { return new LegacyBounder(*this); }
            Void _write(OutputStream& os) const override { os << "LegacyBounder"; }
            Pair<StepSizeType, UpperBoxType> dispatch(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const StepSizeType& start, const BoxDomainType& parameters,
                const Suggestion<StepSizeType>& cap, SizeType kind) const {
                ++calls;
                convention = kind;
                const auto h = static_cast<const StepSizeType&>(cap);
                if (mode == Mode::INCONCLUSIVE) throw BoundingNotFoundException("External proof failed");
                if (mode == Mode::INVALID) return {h + h, UpperBoxType(initial)};
                const auto trial = mode == Mode::SHORT ? hlf(h) : h;
                const bool timed = kind == 1u || kind == 3u;
                auto bound = _native.try_compute_fixed(field, initial, start, parameters, timed, trial);
                if (!bound) throw BoundingNotFoundException("Fixture proof failed");
                return {trial, std::move(*bound)};
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, StepSizeType(0u), BoxDomainType(0u), cap, 0u);
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const StepSizeType& start,
                const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, start, BoxDomainType(0u), cap, 1u);
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const BoxDomainType& parameters,
                const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, StepSizeType(0u), parameters, cap, 2u);
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& field,
                const BoxDomainType& initial, const StepSizeType& start, const BoxDomainType& parameters,
                const Suggestion<StepSizeType>& cap) const override {
                return dispatch(field, initial, start, parameters, cap, 3u);
            }
        };
        LegacyBounder legacy;
        const ExactBoxType chart{{0.125_x, 0.25_x}}, parameters{{0.0_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        for (bool timed : {false, true}) {
            for (bool parametric : {false, true}) {
                const auto n = 1u + (timed ? 1u : 0u) + (parametric ? 1u : 0u);
                const auto x = EffectiveScalarMultivariateFunction::coordinate(n, 0u);
                const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
                const auto fixed_parameters = parametric ? parameters : ExactBoxType(0u);
                const auto before = legacy.calls;
                const auto exact = legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h);
                ARIADNE_TESTING_REQUIRE(exact.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(legacy.calls, before + 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(legacy.convention, (timed ? 1u : 0u) + (parametric ? 2u : 0u));
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.25_x, dp) * exp(NativeParameterTestDPBounds(h, dp)), cast_singleton((*exact)[0u])));
                legacy.mode = LegacyBounder::Mode::SHORT;
                ARIADNE_TESTING_PROVE(!legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h).has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(legacy.calls, before + 2u);
                legacy.mode = LegacyBounder::Mode::INCONCLUSIVE;
                ARIADNE_TESTING_PROVE(!legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h).has_value());
                legacy.mode = LegacyBounder::Mode::INVALID;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    legacy.try_compute_fixed(field, chart, start, fixed_parameters, timed, h));
                legacy.mode = LegacyBounder::Mode::EXACT;
            }
        }

        // Exercise the configured custom bounder through the actual common
        // SERIES producer, not only the interface adapter.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(StepMaximumError(1e-6), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        solver.set_bounder(legacy);
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h), start));
        const auto result = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.25_x, dp) * exp(NativeParameterTestDPBounds(h, dp)),
            result.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0.25_x, dp)})[0u]));
        legacy.mode = LegacyBounder::Mode::SHORT;
        solver.set_bounder(legacy);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
    }

    //! \brief The actual Euler bounding step limit is subject to the common partition policy.
    //! \details For x'=-x^2, x(0)=p(1-p), p in [0,1], the Bernstein root
    //! state box has upper endpoint 1/2, while both half boxes have upper
    //! endpoint 1/4. The unchanged Lipschitz step cap is therefore 1/2
    //! on the root and 1 on each half. At h=3/4 the actual bounder proof
    //! must try the two parameter halves before reducing time.
    void test_fixed_duration_bounding() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.75_x), smaller(0.375_x), floor_duration(0.0625_x);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
        const auto parameter = coordinates.get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({parameter - sqr(parameter)}));
        const auto state_coordinate = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{-sqr(state_coordinate)});
        const EulerBounder euler;
        const BounderInterface& bounder = euler;
        const ExactBoxType fixed_parameters(0u);
        const StepSizeType start(0u);
        const auto prepare = [&](const StepSizeType& duration) {
            return BoundingCandidate{duration, mapping};
        };
        const auto prove_bound = [&](const BoundingCandidate& candidate, const ExactBoxType& leaf_domain) {
            const ExactBoxType initial = cast_exact_box(UpperBoxType(
                candidate.mapping.range(leaf_domain, BoundingMethod::Bernstein, 0u)));
            return bounder.try_compute_fixed(field, initial, start, fixed_parameters, true, candidate.duration);
        };
        const auto root_only = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u}, prepare, prove_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        const auto partitioned = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 1u}, prepare, prove_bound);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.duration, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.temporal_retries, 0u);
        ARIADNE_TESTING_REQUIRE(partitioned.certificates.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);
        for (const auto& proof : partitioned.certificates) {
            ARIADNE_TESTING_PROVE(definitely(is_bounded(proof.evidence)));
            // Every half contains a parameter giving x(0)=1/4 and one
            // giving x(0)=0. The whole certified tube includes these.
            ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.0_x, 0.25_x}}, proof.evidence));
        }

        // Both built-in bounders expose the same fixed-h proof operation.
        // On a case where the ordinary adaptive entry point accepts exactly
        // h, the proof result must equal its bound, including forwarding.
        const ExponentialBounder exponential;
        const ExactBoxType small_initial{{0.0_x, 0.125_x}};
        const StepSizeType short_duration(0.125_x);
        for (const BounderInterface* configured : {static_cast<const BounderInterface*>(&euler),
                                                 static_cast<const BounderInterface*>(&exponential)}) {
            const auto adaptive = configured->compute(field, small_initial, start, fixed_parameters, suggest(short_duration));
            ARIADNE_TESTING_EXPECT_EQUAL(adaptive.first, short_duration);
            const BounderHandle handle(*configured);
            const auto exact = handle.try_compute_fixed(field, small_initial, start, fixed_parameters, true, short_duration);
            ARIADNE_TESTING_REQUIRE(exact.has_value());
            ARIADNE_TESTING_PROVE(refines(*exact, adaptive.second));
            ARIADNE_TESTING_PROVE(refines(adaptive.second, *exact));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                handle.try_compute_fixed(field, small_initial, start, fixed_parameters, false, short_duration));
        }
    }

    //! \brief Transfer the original Evolution bound subdivision into the
    //! actual bounded base, with no numerical proof supplied by the test.
    void test_bounded_base_partition() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{zero, x * sqr(1 - x)});
        const ExactBoxType initial{{0.0_x, 1.0_x}, {-0.25_x, 0.25_x}}, parameters(0u);
        const StepSizeType requested(0.375_x), start(0u);
        const EulerBounder native;
        const auto halves = initial.split(0u);
        // A triangular polynomial field: x is constant and y is affine
        // in time. Interval evaluation of (1-x)^2-2*x*(1-x) gives
        // [-2,1] on the root and magnitude at most 1 on each half.
        // Thus the native Lipschitz limit discriminates at h=3/8;
        // the wider x axis is also the identity partition's split axis.
        // Both half-boxes must still pass the actual Euler swept proof.
        ARIADNE_TESTING_PROVE(!native.try_compute_fixed(field, initial, start, parameters, false, requested));
        const auto left = native.try_compute_fixed(field, halves.first, start, parameters, false, requested);
        const auto right = native.try_compute_fixed(field, halves.second, start, parameters, false, requested);
        ARIADNE_TESTING_REQUIRE(left.has_value());
        ARIADNE_TESTING_REQUIRE(right.has_value());
        const auto expected = hull(*left, *right);

        // Use the ordinary no-local-tolerance constructor to isolate the
        // bounding condition from the independent native SERIES remainder.
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(3u));
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::AffineStepProfile;
        using IntegrationDetail::ScopedAffineStepProfile;
        const auto count = [](const AffineStepProfile& profile, AffineProfileEvent event) {
            return profile.events[static_cast<std::size_t>(event)];
        };
        AffineStepProfile ordinary_profile;
        const auto ordinary = [&] {
            const ScopedAffineStepProfile scope(&ordinary_profile);
            return solver.flow_bounds(field, initial, suggest(requested));
        }();
        ARIADNE_TESTING_PROVE(ordinary.first < requested);
        // This triangular field has native Lipschitz cap 1/4.
        ARIADNE_TESTING_EXPECT_EQUAL(ordinary.first, StepSizeType(0.25_x));
        ARIADNE_TESTING_EXPECT_EQUAL(count(ordinary_profile, AffineProfileEvent::BoundedBoundCalls), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(ordinary_profile, AffineProfileEvent::BoundedBoundReduced), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(ordinary_profile, AffineProfileEvent::EulerAdaptiveLipschitzReduced), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.bounding_partition_depth(), 0u);
        solver.set_bounding_partition_depth(1u);
        AffineStepProfile split_profile;
        const auto split = [&] {
            const ScopedAffineStepProfile scope(&split_profile);
            return solver.flow_bounds(field, initial, suggest(requested));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(split.first, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringRootRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringRegionCalls), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringFallback), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringBaselineAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringAscentAttempt), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringAscentAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::CoveringBudgetReached), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(split_profile, AffineProfileEvent::BoundedBoundReduced), 0u);
        ARIADNE_TESTING_PROVE(refines(expected, split.second));
        ARIADNE_TESTING_PROVE(refines(split.second, expected));
        // The common timed/affine path obtains the same configured bounder.
        const auto configured = solver.affine_bounder().try_compute_fixed(
            field, initial, start, parameters, false, requested);
        ARIADNE_TESTING_REQUIRE(configured.has_value());
        ARIADNE_TESTING_PROVE(refines(expected, *configured));
        ARIADNE_TESTING_PROVE(refines(*configured, expected));

        // Actual native step() uses the transferred operation and returns
        // one global flow, not two local integrations.
        const auto step = solver.step(ValidatedIntegrationRequest(field, initial, suggest(requested)));
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            for (const NativeParameterTestDPBounds& y : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                const NativeParameterTestDPBounds exact = y + NativeParameterTestDPBounds(requested, dp) * sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample);
                const auto endpoint = step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
                ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
                ARIADNE_TESTING_PROVE(refines(exact, endpoint[1u]));
            }
        }

        // Full fixed parameter and time domains survive subdivision.
        const auto xt = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
        const auto zt = EffectiveScalarMultivariateFunction::constant(4u, Real(0));
        const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{zt, xt * sqr(1 - xt)});
        const ExactBoxType A{{-0.125_x, 0.125_x}};
        const StepSizeType clock(0.25_x);
        const auto timed_split = solver.flow_bounds(timed, initial, clock, A, suggest(requested));
        ARIADNE_TESTING_EXPECT_EQUAL(timed_split.first, requested);
        ARIADNE_TESTING_PROVE(refines(expected, timed_split.second));
        ARIADNE_TESTING_PROVE(refines(timed_split.second, expected));

        // Ascend from the native root's accepted duration. The first
        // proposal 3/8 certifies at depth one, exactly the budget. This
        // success must not stop the next trial at 9/16, which fails:
        // the leftmost leaf contains x=0 with derivative magnitude one.
        const StepSizeType excessive(0.75_x);
        ARIADNE_TESTING_PROVE(!native.try_compute_fixed(field, initial, start, parameters, false, excessive));
        ARIADNE_TESTING_PROVE(!native.try_compute_fixed(field, halves.first, start, parameters, false, excessive));
        AffineStepProfile retry_profile;
        const auto retried = [&] {
            const ScopedAffineStepProfile scope(&retry_profile);
            return solver.flow_bounds(field, initial, suggest(excessive));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(retried.first, requested);
        ARIADNE_TESTING_PROVE(refines(expected, retried.second));
        ARIADNE_TESTING_PROVE(refines(retried.second, expected));
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringRootRejected), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringTemporalRetry), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringFallback), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::EulerAdaptiveCalls), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringAscentAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(retry_profile, AffineProfileEvent::CoveringBudgetReached), 1u);
        const auto unsplit_excessive = native.compute(field, initial, suggest(excessive));
        ARIADNE_TESTING_PROVE(unsplit_excessive.first < retried.first);

        const auto timed_retried = solver.flow_bounds(timed, initial, clock, A, suggest(excessive));
        ARIADNE_TESTING_EXPECT_EQUAL(timed_retried.first, requested);
        ARIADNE_TESTING_PROVE(refines(expected, timed_retried.second));
        ARIADNE_TESTING_PROVE(refines(timed_retried.second, expected));

        const auto retried_step = solver.step(ValidatedIntegrationRequest(field, initial, suggest(excessive)));
        ARIADNE_TESTING_EXPECT_EQUAL(retried_step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(retried_step.evolve_model().domain(), initial);
        ARIADNE_TESTING_EXPECT_EQUAL(retried_step.reach_models().size(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds y(0.125_x, dp);
            const auto endpoint = retried_step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
            ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(requested, dp) * sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample), endpoint[1u]));
        }

        // At budget one, two successive increases can both use exactly
        // the maximum depth. The second proposal is clipped to h=1/2
        // and both halves certify it. A larger budget must not be needed
        // merely to permit this second ascent.
        const StepSizeType half_cap(0.5_x);
        const auto half_left = native.try_compute_fixed(field, halves.first, start, parameters, false, half_cap);
        const auto half_right = native.try_compute_fixed(field, halves.second, start, parameters, false, half_cap);
        ARIADNE_TESTING_REQUIRE(half_left.has_value());
        ARIADNE_TESTING_REQUIRE(half_right.has_value());
        AffineStepProfile growing_profile;
        const auto grown = [&] {
            const ScopedAffineStepProfile scope(&growing_profile);
            return solver.flow_bounds(field, initial, suggest(half_cap));
        }();
        const auto half_expected = hull(*half_left, *half_right);
        ARIADNE_TESTING_EXPECT_EQUAL(grown.first, half_cap);
        ARIADNE_TESTING_PROVE(refines(grown.second, half_expected));
        ARIADNE_TESTING_PROVE(refines(half_expected, grown.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringAscentAccepted), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringBudgetReached), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(growing_profile, AffineProfileEvent::CoveringRejected), 0u);

        // A larger budget permits the same successful ascent. When the
        // next trial fails, preserve the complete prior certificate.
        solver.set_bounding_partition_depth(2u);
        AffineStepProfile roomy_profile;
        const auto roomy = [&] {
            const ScopedAffineStepProfile scope(&roomy_profile);
            return solver.flow_bounds(field, initial, suggest(half_cap));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(roomy.first, half_cap);
        ARIADNE_TESTING_PROVE(refines(roomy.second, half_expected));
        ARIADNE_TESTING_PROVE(refines(half_expected, roomy.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(roomy_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(roomy_profile, AffineProfileEvent::CoveringAscentAccepted), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(roomy_profile, AffineProfileEvent::CoveringBudgetReached), 0u);

        AffineStepProfile stopped_profile;
        const auto stopped = [&] {
            const ScopedAffineStepProfile scope(&stopped_profile);
            return solver.flow_bounds(field, initial, suggest(excessive));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(stopped.first, requested);
        ARIADNE_TESTING_PROVE(refines(stopped.second, expected));
        ARIADNE_TESTING_PROVE(refines(expected, stopped.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringAscentAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(stopped_profile, AffineProfileEvent::CoveringBudgetReached), 0u);
        solver.set_bounding_partition_depth(1u);

        // If subdivision cannot improve the certificate, retain the
        // certified native baseline. No second descent or opaque fallback.
        // For x'=x the Lipschitz limit applies to every leaf.
        const ValidatedVectorMultivariateFunction linear(EffectiveVectorMultivariateFunction{x, zero});
        const StepSizeType large(1u);
        AffineStepProfile fallback_profile;
        const auto fallback = [&] {
            const ScopedAffineStepProfile scope(&fallback_profile);
            return solver.flow_bounds(linear, initial, suggest(large));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringTemporalRetry), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringRootAccepted), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringFallback), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::EulerAdaptiveCalls), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringBaselineAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringAscentAttempt), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(fallback_profile, AffineProfileEvent::CoveringAscentAccepted), 0u);
        const auto original = native.compute(linear, initial, suggest(large));
        ARIADNE_TESTING_EXPECT_EQUAL(fallback.first, original.first);
        ARIADNE_TESTING_PROVE(refines(fallback.second, original.second));
        ARIADNE_TESTING_PROVE(refines(original.second, fallback.second));

        // Compare the limited configuration against the SAME native floor,
        // not against the earlier unrestricted result. That result alone
        // does not establish that the native first cap certifies.
        const EulerBounder limited(DEFAULT_LIPSCHITZ_TOLERANCE, MinimumStepSize(0.875_x));
        solver.set_bounder(limited);
        const auto limited_reference = [&]() -> std::optional<Pair<StepSizeType, UpperBoxType>> {
            try {
                return limited.compute(linear, initial, suggest(large));
            } catch (const BoundingNotFoundException&) {
                return std::nullopt;
            }
        }();
        if (limited_reference) {
            const auto limited_result = solver.flow_bounds(linear, initial, suggest(large));
            ARIADNE_TESTING_EXPECT_EQUAL(limited_result.first, limited_reference->first);
            ARIADNE_TESTING_PROVE(refines(limited_result.second, limited_reference->second));
            ARIADNE_TESTING_PROVE(refines(limited_reference->second, limited_result.second));
        } else {
            ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                solver.flow_bounds(linear, initial, suggest(large)));
        }

        // A below-floor initial request is still valid if certified by
        // the native bounder. No covering is needed at an accepted cap.
        const ValidatedVectorMultivariateFunction shear(EffectiveVectorMultivariateFunction{zero, x});
        const StepSizeType short_cap(0.125_x);
        const auto native_short = limited.compute(shear, initial, suggest(short_cap));
        ARIADNE_TESTING_EXPECT_EQUAL(native_short.first, short_cap);
        const auto short_proof = limited.try_compute_fixed(shear, initial, start, parameters, false, short_cap);
        ARIADNE_TESTING_REQUIRE(short_proof.has_value());
        AffineStepProfile limited_profile;
        const auto covered_short = [&] {
            const ScopedAffineStepProfile scope(&limited_profile);
            return solver.flow_bounds(shear, initial, suggest(short_cap));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(covered_short.first, native_short.first);
        ARIADNE_TESTING_PROVE(refines(covered_short.second, native_short.second));
        ARIADNE_TESTING_PROVE(refines(native_short.second, covered_short.second));
        ARIADNE_TESTING_PROVE(refines(covered_short.second, *short_proof));
        ARIADNE_TESTING_PROVE(refines(*short_proof, covered_short.second));
        ARIADNE_TESTING_EXPECT_EQUAL(count(limited_profile, AffineProfileEvent::CoveringBaselineAccepted), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(limited_profile, AffineProfileEvent::CoveringAscentAttempt), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(limited_profile, AffineProfileEvent::CoveringFallback), 0u);
        solver.set_bounder(native);

        // Independent negative test: x'=x^2 on [1,9/8] has finite-time
        // blow-up before h=1 for part of the domain. The native search
        // cannot find a baseline before the floor; there must be no ascent.
        const auto scalar = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction blowup(EffectiveVectorMultivariateFunction{sqr(scalar)});
        const ExactBoxType blowup_initial{{1.0_x, 1.125_x}};
        const StepSizeType blowup_cap(2u);
        const ExponentialBounder exp_limited(DEFAULT_LIPSCHITZ_TOLERANCE, MinimumStepSize(1.0_x));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
            exp_limited.compute(blowup, blowup_initial, suggest(blowup_cap)));
        solver.set_bounder(exp_limited);
        AffineStepProfile exhausted_profile;
        {
            const ScopedAffineStepProfile scope(&exhausted_profile);
            ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                solver.flow_bounds(blowup, blowup_initial, suggest(blowup_cap)));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringTemporalRetry), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringBaselineAccepted), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringAscentAttempt), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(exhausted_profile, AffineProfileEvent::CoveringFallback), 0u);

        const ExponentialBounder exponential;
        solver.set_bounder(exponential);
        const StepSizeType exponential_cap(0.125_x);
        const auto exp_native = exponential.compute(linear, initial, suggest(exponential_cap));
        const auto exp_split = solver.flow_bounds(linear, initial, suggest(exponential_cap));
        ARIADNE_TESTING_EXPECT_EQUAL(exp_native.first, exponential_cap);
        ARIADNE_TESTING_EXPECT_EQUAL(exp_split.first, exp_native.first);
        ARIADNE_TESTING_PROVE(refines(exp_split.second, exp_native.second));
        ARIADNE_TESTING_PROVE(refines(exp_native.second, exp_split.second));
        solver.set_bounder(native);

        // Clone and bounder replacement retain policy; disabling restores
        // the original operation without changing the configured bounder.
        std::unique_ptr<TaylorSeriesIntegrator> copy(solver.clone());
        ARIADNE_TESTING_EXPECT_EQUAL(copy->bounding_partition_depth(), 1u);
        copy->set_bounder(native);
        ARIADNE_TESTING_EXPECT_EQUAL(copy->flow_bounds(field, initial, suggest(requested)).first, requested);
        solver.set_bounding_partition_depth(0u);
        ARIADNE_TESTING_EXPECT_EQUAL(solver.flow_bounds(field, initial, suggest(requested)).first, ordinary.first);
        ARIADNE_TESTING_EXPECT_EQUAL(copy->flow_bounds(field, initial, suggest(requested)).first, requested);

        // The common numerical transaction may use the very same fixed
        // rectangular bounder, independently of its carried-chart budget.
        // No adaptive bounding call, ascent, or second numerical solve
        // may be used to pass this prescribed-duration test.
        using namespace IntegrationDetail;
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, initial, suggest(requested)));
        const StepMaximumError tolerance(1e-6);
        TaylorSeriesIntegrator classical(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(4u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(4u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        for (auto* prototype : std::vector<BoundedIntegratorBase*>{&classical, &graded, &picard}) {
            NumericalProducerTestAccess::enable(*prototype, 0u, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, prototype->step(fixed));
            prototype->set_bounding_partition_depth(1u);
            AffineStepProfile prepared_profile;
            const auto prepared = [&] {
                const ScopedAffineStepProfile scope(&prepared_profile);
                return prototype->step(fixed);
            }();
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.time_step(), requested);
            ARIADNE_TESTING_REQUIRE(prepared.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.parameter_partition()->domain(), initial);
            ARIADNE_TESTING_EXPECT_EQUAL(count(prepared_profile, AffineProfileEvent::EulerAdaptiveCalls), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(count(prepared_profile, AffineProfileEvent::CoveringAscentAttempt), 0u);
            ARIADNE_TESTING_PROVE(count(prepared_profile, AffineProfileEvent::CoveringRootRejected) > 0u);
            ARIADNE_TESTING_PROVE(count(prepared_profile, AffineProfileEvent::CoveringAccepted) > 0u);
            const auto sections = prepared.reach_sections(hlf(requested));
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
                for (const NativeParameterTestDPBounds& y : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const auto velocity = sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample);
                    const auto endpoint = prepared.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
                    ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
                    ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(requested, dp) * velocity, endpoint[1u]));
                    for (const auto& section : sections) {
                        const auto value = section(Vector<NativeParameterTestDPBounds>{sample, y});
                        ARIADNE_TESTING_PROVE(refines(sample, value[0u]));
                        ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(hlf(requested), dp) * velocity, value[1u]));
                    }
                }
            }
        }
    }

    //! \brief Carry a successful search across actual integration steps.
    void test_bounding_search_optional_candidate() {
        using IntegrationDetail::ScopedBoundingSearch;
        const std::optional<BoundingPartitionHistory> inherited;
        const ExactBoxType domain{{0.0_x, 1.0_x}};
        const StepSizeType baseline(0.25_x), bounded(0.375_x), larger(0.5_x);
        ScopedBoundingSearch search(inherited, false);
        // No bound search has run: the ordinary disabled-splitting path
        // must never read a disengaged optional's Dyadic members.
        ARIADNE_TESTING_PROVE(!search.accepted(baseline).has_value());
        search.record(BoundingPartitionHistory{ParameterPartition(domain), 1u, baseline, bounded});
        ARIADNE_TESTING_PROVE(!search.accepted(larger).has_value());
        const auto accepted = search.accepted(bounded);
        ARIADNE_TESTING_REQUIRE(accepted.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted->ascent_level, 1u);
        const auto shortened = search.accepted(baseline);
        ARIADNE_TESTING_REQUIRE(shortened.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(shortened->ascent_level, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted->ascent_level, 1u);

        // A new proposal may have no global proof. It must not publish
        // the prior rejected proposal's hint, even at the same duration.
        {
            ScopedBoundingSearch::FixedProposal proposal;
            ARIADNE_TESTING_PROVE(search.fixed_proposal_active());
            ARIADNE_TESTING_PROVE(!search.accepted(bounded).has_value());
            search.record(BoundingPartitionHistory{ParameterPartition(domain), 0u, bounded, bounded});
        }
        ARIADNE_TESTING_PROVE(!search.fixed_proposal_active());
        ARIADNE_TESTING_REQUIRE(search.accepted(bounded).has_value());
        {
            ScopedBoundingSearch::FixedProposal proposal;
            ARIADNE_TESTING_PROVE(!search.accepted(bounded).has_value());
        }
        ARIADNE_TESTING_PROVE(!search.fixed_proposal_active());
        ARIADNE_TESTING_PROVE(!search.accepted(baseline).has_value());
    }

    void test_bounding_search_continuation() {
        using namespace IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{zero, x * sqr(1 - x)});
        const ExactBoxType initial{{0.0_x, 1.0_x}, {-0.25_x, 0.25_x}};
        TaylorSeriesIntegrator solver(TrivialSweeper<FloatDP>(dp), DEFAULT_LIPSCHITZ_TOLERANCE, Order(3u));
        solver.set_bounding_partition_depth(1u);
        const StepSizeType half(0.5_x), three_eighths(0.375_x), excessive(0.75_x);
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), half);
        ARIADNE_TESTING_REQUIRE(first.bounding_partition_history().has_value());
        const auto& hint = *first.bounding_partition_history();
        ARIADNE_TESTING_EXPECT_EQUAL(hint.ascent_level, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(hint.partition.maximum_depth(), 1u);
        const ValidatedIntegrationRequest continuation(field, first, suggest(excessive));
        ARIADNE_TESTING_REQUIRE(continuation.inherited_bounding_partition_history().has_value());
        AffineStepProfile profile;
        const auto second = [&] {
            const ScopedAffineStepProfile scope(&profile);
            return solver.step(continuation);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), three_eighths);
        ARIADNE_TESTING_REQUIRE(second.bounding_partition_history().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.bounding_partition_history()->ascent_level, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.bounding_partition_history()->partition.maximum_depth(), 1u);
        const auto count = [&](AffineProfileEvent event) { return profile.events[static_cast<std::size_t>(event)]; };
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringWarmStart), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringBacktrack), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringAscentAttempt), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringGeometryReplayed), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(hint.ascent_level, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(hint.partition.domain(), initial);
        // A fresh request on the same solver cannot inherit the prior
        // trajectory's predictor, even on the same thread.
        AffineStepProfile fresh_profile;
        {
            const ScopedAffineStepProfile scope(&fresh_profile);
            const auto fresh = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.time_step(), half);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(fresh_profile.events[static_cast<std::size_t>(AffineProfileEvent::CoveringWarmStart)], 0u);

        // Common acceptance starts at the requested cap, not the legacy
        // bounder's adaptive baseline/ascent ladder. Carry the rectangular
        // proof geometry from the accepted fixed proposal without
        // inventing an ascent level or a second duration search.
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto prepared_first = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_first.time_step(), half);
        ARIADNE_TESTING_REQUIRE(prepared_first.bounding_partition_history().has_value());
        const auto& prepared_hint = *prepared_first.bounding_partition_history();
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.ascent_level, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.baseline_duration, half);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.bounded_duration, half);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(prepared_first.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_first.parameter_partition()->maximum_depth(), 0u);
        AffineStepProfile prepared_profile;
        const auto prepared_second = [&] {
            const ScopedAffineStepProfile scope(&prepared_profile);
            return solver.step(ValidatedIntegrationRequest(field, prepared_first, suggest(excessive)));
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_second.time_step(), three_eighths);
        ARIADNE_TESTING_REQUIRE(prepared_second.bounding_partition_history().has_value());
        const auto& next_hint = *prepared_second.bounding_partition_history();
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.ascent_level, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.baseline_duration, three_eighths);
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.bounded_duration, three_eighths);
        ARIADNE_TESTING_EXPECT_EQUAL(next_hint.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_hint.bounded_duration, half);
        const auto prepared_count = [&](AffineProfileEvent event) {
            return prepared_profile.events[static_cast<std::size_t>(event)];
        };
        ARIADNE_TESTING_PROVE(prepared_count(AffineProfileEvent::CoveringGeometryReplayed) > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_count(AffineProfileEvent::CoveringAscentAttempt), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_count(AffineProfileEvent::EulerAdaptiveCalls), 0u);
        ARIADNE_TESTING_PROVE(prepared_count(AffineProfileEvent::CoveringRejected) > 0u);
        ARIADNE_TESTING_PROVE(prepared_count(AffineProfileEvent::CoveringAccepted) > 0u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds y(0.125_x, dp);
            const auto endpoint = prepared_second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, y});
            ARIADNE_TESTING_PROVE(refines(sample, endpoint[0u]));
            ARIADNE_TESTING_PROVE(refines(y + NativeParameterTestDPBounds(half + three_eighths, dp) * sample * sqr(NativeParameterTestDPBounds(1u, dp) - sample), endpoint[1u]));
        }
        AffineStepProfile prepared_fresh_profile;
        {
            const ScopedAffineStepProfile scope(&prepared_fresh_profile);
            const auto fresh = solver.step(ValidatedIntegrationRequest(field, initial, suggest(half)));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.time_step(), half);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_fresh_profile.events[static_cast<std::size_t>(AffineProfileEvent::CoveringGeometryReplayed)], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared_fresh_profile.events[static_cast<std::size_t>(AffineProfileEvent::CoveringGeometryReused)], 0u);
    }

    //! \brief Root proof fails at h=1/2, but both halves certify that SAME h.
    void test_refine_before_halving() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        std::vector<StepSizeType> prepared;
        const auto prepare = [&](const StepSizeType& duration) {
            prepared.push_back(duration);
            return make_candidate(duration, chart);
        };
        std::vector<ExactBoxType> checked;
        const auto certify_domain = [&](const Candidate& candidate, const ExactBoxType& leaf_domain) {
            checked.push_back(leaf_domain);
            return certify_correction(candidate, leaf_domain);
        };

        // For h=1/2, the root Bernstein defect is 1/4, and the two
        // half-box defects are 1/8; only the latter meet the trial radius.
        // For h=1/4, the root itself meets the same numerical tolerance.
        const auto root_only = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u}, prepare, certify_domain);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        ARIADNE_TESTING_REQUIRE(prepared.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared[0u], requested);
        ARIADNE_TESTING_EXPECT_EQUAL(prepared[1u], smaller);
        ARIADNE_TESTING_REQUIRE(root_only.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.certificates[0u].domain, chart);
        ARIADNE_TESTING_PROVE(root_only.certificates[0u].evidence == FloatDP(0.125_x, dp));

        const auto halves = chart.split(0u);
        for (const auto partition_policy: {ParameterPartitionPolicy::STATIC,
                 ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                 ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
            prepared.clear();
            checked.clear();
            const auto accepted = certify_native_parameter_step(chart, std::nullopt,
                NativeParameterStepTrial{requested, floor_duration, true, 1u, partition_policy},
                prepare, certify_domain);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, requested);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 0u);
            ARIADNE_TESTING_REQUIRE(prepared.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared[0u], requested);
            ARIADNE_TESTING_REQUIRE(checked.size() == 3u);
            ARIADNE_TESTING_EXPECT_EQUAL(checked[0u], chart);
            ARIADNE_TESTING_EXPECT_EQUAL(checked[1u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(checked[2u], halves.second);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.partition.maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.candidate.splitting_map().domain(), chart);
            ARIADNE_TESTING_REQUIRE(accepted.certificates.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates[0u].domain, halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates[1u].domain, halves.second);
            // The one uniform radius obtained from the two final proofs
            // encloses the exact correction on the whole parameter domain.
            for (const auto& proof: accepted.certificates) {
                ARIADNE_TESTING_PROVE(proof.evidence == FloatDP(0.125_x, dp));
            }
        }
        // Exact requested durations can benefit from refinement, but must
        // not be silently reduced when the permitted partition fails.
        const auto prescribed = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, false, 1u}, prepare, certify_domain);
        ARIADNE_TESTING_EXPECT_EQUAL(prescribed.duration, requested);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt,
                (NativeParameterStepTrial{requested, floor_duration, false, 0u}), prepare, certify_domain));
    }

    //! \brief Every proposal has its own proofs, even at the same duration.
    void test_common_duration_ladder() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType cap(0.75_x), half_cap(0.375_x), quarter_cap(0.1875_x);
        const StepSizeType floor(0.125_x), below_floor(0.0625_x);
        std::vector<StepSizeType> attempts;
        const auto prepare = [&](const StepSizeType& duration) {
            attempts.push_back(duration);
            return make_candidate(duration, chart);
        };
        bool accept = false;
        const auto certify = [&](const Candidate& candidate, const ExactBoxType& leaf)
            -> std::optional<FloatDP> {
            if (!accept) return std::nullopt;
            return certify_correction(candidate, leaf);
        };
        NativeParameterStepTrial trial{cap, floor, true, 0u,
            ParameterPartitionPolicy::STATIC, std::nullopt, std::nullopt};
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify));
        ARIADNE_TESTING_REQUIRE(attempts.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[1u], half_cap);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[2u], quarter_cap);

        // A retry limit bounds reductions, not the initial attempt.
        attempts.clear();
        trial.maximum_temporal_retries = 1u;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify));
        ARIADNE_TESTING_REQUIRE(attempts.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[1u], half_cap);

        // Prescribed duration is attempted once, without any halving.
        attempts.clear();
        trial.adaptive = false;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify));
        ARIADNE_TESTING_REQUIRE(attempts.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);

        // A small requested step remains legal: the floor limits retries.
        for (const bool adaptive : {false, true}) {
            attempts.clear();
            trial.adaptive = adaptive;
            trial.requested_duration = below_floor;
            accept = true;
            const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify);
            ARIADNE_TESTING_EXPECT_EQUAL(result.duration, below_floor);
            ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, 0u);
            ARIADNE_TESTING_REQUIRE(attempts.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], below_floor);
        }
    }

    //! \brief The common member transaction uses exact method-independent retry floors.
    void test_exact_common_retry_floor() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType cap(0.25_x), accepted(0.125_x), method_floor(0.0625_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x0-x0});
        const auto check = [&](const auto& endpoint, const auto& limit) {
            using Raw = std::decay_t<decltype(limit)>;
            using NativeFloorModel = std::decay_t<decltype(endpoint)>;
            using Proof = NativeParameterErrorProof<Raw, Raw>;
            using Points = TypedNativeParameterAdditiveMaps<NativeFloorModel>;
            const Raw zero(0u, limit.precision());
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(2u));
            std::vector<StepSizeType> attempts;
            const auto prepare = [&](const ValidatedIntegrationRequest& fixed) {
                attempts.push_back(fixed.time_step());
                return BoundingCandidate{fixed.time_step(), ValidatedVectorMultivariateFunctionPatch(endpoint)};
            };
            const auto prove = [&](const BoundingCandidate& candidate, const ExactBoxType&) -> std::optional<Proof> {
                if (candidate.duration > accepted) return std::nullopt;
                return Proof{zero, {{{zero}}, {zero}}};
            };
            const auto assemble = [&](const BoundingCandidate& candidate, const auto& covering) {
                const Points points{{embed(endpoint, ExactIntervalType(0u, candidate.duration))}, endpoint};
                const auto errors = covering_parameter_errors(covering, [](const Proof& proof) { return proof.errors; });
                return assemble_typed_native_additive_maps(points, errors,
                    StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            };
            const auto run = [&](const IntegratorBase& configured, const ValidatedIntegrationRequest& request) {
                return NumericalProducerTestAccess::certify_native<Raw>(configured, request, chart,
                    method_floor, prepare, prove, assemble, std::optional<Raw>(limit));
            };
            const ValidatedIntegrationRequest request(field, chart, suggest(cap));
            for (const StepSizeType& floor : {accepted-delta, accepted}) {
                NumericalProducerTestAccess::set_retry_floor(solver, floor);
                attempts.clear();
                const auto result = run(solver, request);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), accepted);
                ARIADNE_TESTING_REQUIRE(attempts.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);
                ARIADNE_TESTING_EXPECT_EQUAL(attempts[1u], accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(result.template native_evolve<Raw>()[0u].lower_bound().raw().precision(),
                    limit.precision());
            }
            NumericalProducerTestAccess::set_retry_floor(solver, accepted+delta);
            std::unique_ptr<IntegratorBase> cloned(solver.clone());
            attempts.clear();
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, run(*cloned, request));
            ARIADNE_TESTING_REQUIRE(attempts.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts[0u], cap);

            // A successful initial proposal below the floor is still legal,
            // including an explicitly prescribed final step.
            const ValidatedIntegrationRequest short_request(field, chart, suggest(accepted));
            attempts.clear();
            ARIADNE_TESTING_EXPECT_EQUAL(run(*cloned, short_request).time_step(), accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts.size(), 1u);
            const auto fixed_request = NumericalProducerTestAccess::fixed_request(short_request);
            attempts.clear();
            ARIADNE_TESTING_EXPECT_EQUAL(run(*cloned, fixed_request).time_step(), accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(attempts.size(), 1u);
            NumericalProducerTestAccess::set_retry_floor(solver, std::nullopt);
            ARIADNE_TESTING_EXPECT_EQUAL(run(solver, request).time_step(), accepted);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                NumericalProducerTestAccess::set_retry_floor(solver, StepSizeType(0u)));
        };
        check(NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp)), FloatDP(1u, dp));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            check(ValidatedVectorMultivariateTaylorFunctionModelMP::identity(chart, TrivialSweeper<FloatMP>(precision)),
                FloatMP(1u, precision));
        }
    }

    void test_same_duration_alternatives() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto halves = chart.split(0u);
        struct Alternative {
            BoundingCandidate native;
            SizeType proposal_index;
            const StepSizeType& time_step() const { return native.duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return native.mapping; }
        };
        const auto mapping = ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp)));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        std::vector<std::pair<StepSizeType, SizeType>> proposals;
        std::vector<std::pair<SizeType, ExactBoxType>> observations;
        SizeType assemblies = 0u;
        bool allow_alternative = true;
        bool expect_root = true;
        bool inconclusive_root = false;
        const auto generate = [&](const StepSizeType& duration, SizeType proposal_index,
                                  const std::optional<NativeProposalFeedback>& previous) -> std::optional<Alternative> {
            if (proposal_index == 0u) {
                if (previous) throw std::logic_error("Feedback survived a duration restart");
            } else {
                if (!previous) throw std::logic_error("Missing previous slot feedback");
                if (proposal_index == 1u) {
                    if (previous->generated || previous->root_status || previous->root_errors)
                        throw std::logic_error("Unavailable slot has numerical evidence");
                } else {
                    if (!previous->generated) throw std::logic_error("Missing rejected candidate");
                    if (!expect_root) {
                        if (previous->root_status || previous->root_errors)
                            throw std::logic_error("Unvisited root has fabricated evidence");
                    } else if (inconclusive_root && proposal_index == 2u) {
                        if (previous->root_status != NativeParameterProofStatus::Inconclusive || previous->root_errors)
                            throw std::logic_error("Inconclusive root has a finite error");
                    } else {
                        if (previous->root_status != NativeParameterProofStatus::AboveTolerance ||
                            !previous->root_errors ||
                            previous->root_errors->endpoint[0u] != FloatDP(0.25_x, dp))
                            throw std::logic_error("Rejected root error was lost");
                    }
                }
            }
            proposals.emplace_back(duration, proposal_index);
            if (proposal_index == 0u) return std::nullopt;
            return Alternative{{duration, mapping}, proposal_index};
        };
        const auto certify = [&](const Alternative& candidate, const ExactBoxType& domain)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            observations.emplace_back(candidate.proposal_index, domain);
            // The analytic field is zero. Every nonnegative radius is a
            // sound bound for the identity flow; deliberately conservative
            // bounds exercise AboveTolerance and stale-proof invalidation.
            const bool small_duration = definitely(candidate.time_step() == smaller);
            const bool left = definitely(domain == halves.first);
            const bool root = definitely(domain == chart);
            if (inconclusive_root && root && candidate.proposal_index == 1u && !small_duration)
                return std::nullopt;
            const bool fits = small_duration || (candidate.proposal_index == 1u && left) ||
                (allow_alternative && candidate.proposal_index == 2u && !root);
            const FloatDP radius(fits ? 0.0625_x : 0.25_x, dp);
            return NativeParameterErrorProof<SizeType>{candidate.proposal_index, {{{radius}}, {radius}}};
        };
        const auto assemble = [&](const Alternative& candidate, const auto& certificates) {
            ++assemblies;
            for (const auto& certificate : certificates) {
                if (certificate.evidence.native != candidate.proposal_index)
                    throw std::logic_error("Certificate belongs to a rejected numerical proposal");
            }
            const auto errors = covering_parameter_errors(certificates, [](const auto& proof) { return proof.errors; });
            const auto identity = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
            const NativeParameterAdditiveMaps maps{{embed(identity, ExactIntervalType(0u, candidate.time_step()))}, identity};
            return assemble_native_additive_maps(maps, errors, StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u));
        };
        const auto fixed_generate = [&](const FixedNumericalRequest& request, SizeType proposal_index,
                                        const std::optional<NativeProposalFeedback>& previous) {
            return generate(request.time_step(), proposal_index, previous);
        };
        const AlternativeProducerFixture<Alternative, decltype(fixed_generate), decltype(certify), decltype(assemble)>
            solver(fixed_generate, certify, assemble, 4u);
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
        const auto result = solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_REQUIRE(proposals.size() == 3u);
        for (SizeType i = 0u; i != proposals.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].first, requested);
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].second, i);
        }
        // The rejected proposal certified the left leaf but not the right.
        // The next proposal starts at the root and must prove both leaves.
        ARIADNE_TESTING_REQUIRE(observations.size() == 6u);
        for (SizeType i = 0u; i != 3u; ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i].first, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i + 3u].first, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i].second, observations[i + 3u].second);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(observations[3u].second, chart);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[4u].second, halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[5u].second, halves.second);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            ARIADNE_TESTING_PROVE(refines(sample, result.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, result.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, NativeParameterTestDPBounds(requested, dp)})[0u]));
        }

        // Exhaust every proposal before reducing h, then restart the
        // proposal sequence at slot zero and the original published tree.
        proposals.clear();
        observations.clear();
        allow_alternative = false;
        const NativeParameterStepTrial adaptive{requested, floor_duration, true, 1u,
            DEFAULT_PARAMETER_PARTITION_POLICY, FloatDP(0.125_x, dp), 1u, 4u};
        const auto reduced = certify_native_parameter_step(chart, std::nullopt, adaptive, generate, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.candidate.proposal_index, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(proposals.size() == 6u);
        for (SizeType i = 0u; i != 4u; ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].first, requested);
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i].second, i);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[4u].first, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[4u].second, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[5u].first, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(proposals[5u].second, 1u);

        proposals.clear();
        auto prescribed = adaptive;
        prescribed.adaptive = false;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, std::nullopt, prescribed, generate, certify));
        ARIADNE_TESTING_EXPECT_EQUAL(proposals.size(), 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);

        // A frozen inherited partition does not visit the root. Do not
        // force an additional proof or turn a missing observation into zero.
        allow_alternative = true;
        expect_root = false;
        auto frozen = prescribed;
        frozen.policy = ParameterPartitionPolicy::STATIC;
        const auto retained = certify_native_parameter_step(chart, result.parameter_partition(), frozen, generate, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.candidate.proposal_index, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.partition.maximum_depth(), 1u);

        expect_root = true;
        inconclusive_root = true;
        const auto from_inconclusive = certify_native_parameter_step(chart, std::nullopt, prescribed, generate, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(from_inconclusive.candidate.proposal_index, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(from_inconclusive.proof_counts.inconclusive, 1u);
    }

    //! \brief The same complete transaction consumes posterior proof data.
    //! \details Use the exact correction theorem, not a SERIES error
    //! estimate or a range guard on an already validated flow. This
    //! analytic candidate deliberately isolates the shared transaction.
    void test_common_posterior_assembly() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        SizeType assemblies = 0u;
        const auto assemble = [&](const Candidate& candidate, const auto& certificates) {
            ++assemblies;
            const auto errors = covering_parameter_errors(certificates, [](const FloatDP& radius) {
                return NativeParameterErrorEnvelope{{{radius}}, {radius}};
            });
            // The analytic constant-in-time point x=p is the same on every
            // leaf. Attach its independently proved correction only once.
            const auto p = NativeParameterTestDPModel::identity(chart, sweeper);
            auto reach = embed(p, ExactIntervalType(0u, candidate.duration));
            auto endpoint = p;
            reach.model(0u).set_error(reach.model(0u).error() + FloatDPError(errors.reach[0u][0u]));
            endpoint.model(0u).set_error(endpoint.model(0u).error() + FloatDPError(errors.endpoint[0u]));
            List<ValidatedVectorMultivariateFunctionPatch> reaches;
            reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
            return NativeParameterStepMaps{std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint),
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u)};
        };
        const auto complete = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, false, 1u}, prepare, certify_correction, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.step.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.step.reach_parameter_domain(0u), chart);
        const ExactBoxType middle{{0.5_x, 0.5_x}};
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.5_x, 0.625_x}}, complete.step.reach_range(0u, middle)));
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.625_x, 0.625_x}}, complete.step.endpoint_range(middle)));

        const auto recombined = certify_and_assemble_native_step(chart, complete.partition,
            NativeParameterStepTrial{smaller, floor_duration, false, 1u}, prepare, certify_correction, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, std::nullopt,
                (NativeParameterStepTrial{requested, floor_duration, false, 0u}), prepare, certify_correction, assemble));
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        const auto broken_assembly = [](const Candidate&, const auto&) -> NativeParameterStepMaps {
            throw std::runtime_error("Assembly failed");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            certify_and_assemble_native_step(chart, complete.partition,
                (NativeParameterStepTrial{smaller, floor_duration, false, 1u}), prepare, certify_correction, broken_assembly));
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);

        // A downstream rejection is not a failed leaf proof. Discard
        // the tentative covering and try the next duration from the
        // original geometry, even under the STATIC policy.
        std::vector<ExactBoxType> observations;
        std::vector<StepSizeType> completions;
        const auto observe = [&](const Candidate& candidate, const ExactBoxType& leaf) {
            observations.push_back(leaf);
            return certify_correction(candidate, leaf);
        };
        const auto finish = [&](CompletedNativeParameterStep& tentative) {
            completions.push_back(tentative.step.time_step());
            return tentative.step.time_step() == smaller;
        };
        const auto finished = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 1u, ParameterPartitionPolicy::STATIC},
            prepare, observe, assemble, finish);
        ARIADNE_TESTING_EXPECT_EQUAL(finished.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(finished.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(finished.temporal_retries, 1u);
        ARIADNE_TESTING_REQUIRE(completions.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[0u], requested);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[1u], smaller);
        ARIADNE_TESTING_REQUIRE(observations.size() == 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[0u], chart);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[1u], chart.split(0u).first);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[2u], chart.split(0u).second);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[3u], chart);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 4u);
        completions.clear();
        observations.clear();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, complete.partition,
                (NativeParameterStepTrial{requested, floor_duration, false, 1u}),
                prepare, observe, assemble, finish));
        ARIADNE_TESTING_EXPECT_EQUAL(completions.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);

        // Independent endpoint and multiple reach branches are necessary
        // for exponential/slab methods. The reducer must not conflate them.
        const std::vector<NativeParameterLeafCertificate<NativeParameterErrorEnvelope>> separate{
            {chart.split(0u).first, {{{FloatDP(0.125_x, dp)}, {FloatDP(0.25_x, dp)}}, {FloatDP(0.0625_x, dp)}}},
            {chart.split(0u).second, {{{FloatDP(0.25_x, dp)}, {FloatDP(0.125_x, dp)}}, {FloatDP(0.125_x, dp)}}}
        };
        const auto combined = covering_parameter_errors(separate, [](const auto& proof) { return proof; });
        ARIADNE_TESTING_PROVE(combined.reach[0u][0u] == FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(combined.reach[1u][0u] == FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(combined.endpoint[0u] == FloatDP(0.125_x, dp));
        const auto invalid = std::vector<NativeParameterLeafCertificate<NativeParameterErrorEnvelope>>{
            {chart, {{{FloatDP(-0.125_x, dp)}}, {FloatDP(0.125_x, dp)}}}
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            covering_parameter_errors(invalid, [](const auto& proof) { return proof; }));

        // A certified parent may consume too much of a later shared
        // accuracy allowance. Use real posterior certificates and an
        // illustrative downstream scalar budget with a fixed reserved
        // composition charge; this is not a Horner-error regression.
        // Recover the certified children before changing the candidate.
        const FloatDP total(0.125_x, dp), reserved(0.03125_x, dp);
        const auto root_radius = certify_correction(make_candidate(smaller, chart), chart);
        ARIADNE_TESTING_REQUIRE(root_radius.has_value());
        ARIADNE_TESTING_PROVE(NativeParameterTestDPBounds(*root_radius) + NativeParameterTestDPBounds(reserved) > NativeParameterTestDPBounds(total));
        for (const auto& leaf : complete.partition.subdomains()) {
            const auto leaf_radius = certify_correction(make_candidate(smaller, chart), leaf);
            ARIADNE_TESTING_REQUIRE(leaf_radius.has_value());
            ARIADNE_TESTING_PROVE(NativeParameterTestDPBounds(*leaf_radius) + NativeParameterTestDPBounds(reserved) <= NativeParameterTestDPBounds(total));
        }
        observations.clear();
        SizeType preparations = 0u;
        std::vector<SizeType> completion_depths;
        const auto counted_prepare = [&](const StepSizeType& duration) {
            ++preparations;
            return make_candidate(duration, chart);
        };
        const auto budget_finish = [&](CompletedNativeParameterStep& tentative) {
            completion_depths.push_back(tentative.partition.maximum_depth());
            return definitely(NativeParameterTestDPBounds(native_test_error(tentative.step.evolve_model())) + NativeParameterTestDPBounds(reserved) <= NativeParameterTestDPBounds(total));
        };
        const NativeParameterRestartPolicy unexpected_restart{1u,
            [](const StepSizeType&, bool) -> std::optional<NativeParameterRestartPlan> {
                throw std::logic_error("Recombination rollback must precede restart");
            }};
        NativeParameterStepTrial budget_trial{smaller, floor_duration, false, 1u};
        budget_trial.restart_policy = &unexpected_restart;
        const SizeType previous_assemblies = assemblies;
        const auto retained = certify_and_assemble_native_step(chart, complete.partition, budget_trial,
            counted_prepare, observe, assemble, budget_finish);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, previous_assemblies + 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.temporal_retries, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(completion_depths.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths[1u], 1u);
        ARIADNE_TESTING_REQUIRE(observations.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[0u], chart.split(0u).first);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[1u], chart.split(0u).second);
        ARIADNE_TESTING_EXPECT_EQUAL(observations[2u], chart);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.5625_x, 0.5625_x}},
            retained.step.endpoint_range(middle)));

        // If neither covering completes, propagate the normal prescribed
        // step rejection. Unexpected completion exceptions do not permit
        // a fallback. The accepted inherited partition is immutable.
        budget_trial.restart_policy = nullptr;
        observations.clear();
        completion_depths.clear();
        const auto reject_both = [&](CompletedNativeParameterStep& tentative) {
            completion_depths.push_back(tentative.partition.maximum_depth());
            return false;
        };
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, complete.partition, budget_trial,
                counted_prepare, observe, assemble, reject_both));
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(observations.size(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
        completion_depths.clear();
        const auto broken_completion = [&](CompletedNativeParameterStep& tentative) -> bool {
            completion_depths.push_back(tentative.partition.maximum_depth());
            throw std::runtime_error("Unexpected completion failure");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            certify_and_assemble_native_step(chart, complete.partition, budget_trial,
                counted_prepare, observe, assemble, broken_completion));
        ARIADNE_TESTING_EXPECT_EQUAL(completion_depths.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(complete.partition.maximum_depth(), 1u);
    }

    //! \brief Enforce exact temporal limits at the completion restart boundary.
    void test_exact_completion_restart_floor() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), half(0.125_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        const auto check = [&](const auto& mapping, const auto& radius) {
            using Raw = std::decay_t<decltype(radius)>;
            using Proof = NativeParameterErrorProof<Raw, Raw>;
            using Plan = TypedNativeParameterRestartPlan<Raw>;
            SizeType generations = 0u, restarts = 0u;
            const auto prepare = [&](const StepSizeType& duration, SizeType) {
                ++generations;
                return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(mapping)};
            };
            const auto prove = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
                return Proof{radius, {{{radius}}, {radius}}};
            };
            const auto complete = [&](const auto&) { return restarts != 0u; };
            // At or below the floor, same-duration retuning is still legal.
            // Above it, even a sub-binary64 reduction may be allowed.
            for (const StepSizeType& floor : {h-delta, h, h+delta, half+delta}) {
                generations = 0u;
                restarts = 0u;
                const TypedNativeParameterRestartPolicy<Raw> restart{1u,
                    [&](const StepSizeType& duration, bool may_shorten) -> std::optional<Plan> {
                        ++restarts;
                        ARIADNE_TESTING_EXPECT_EQUAL(may_shorten, static_cast<bool>(floor < h));
                        return Plan{may_shorten ? floor : duration, radius, 1u, false};
                    }};
                TypedNativeParameterStepTrial<Raw> trial{h, floor, true, 0u,
                    ParameterPartitionPolicy::STATIC, radius};
                trial.restart_policy = &restart;
                trial.maximum_temporal_retries = 1u;
                const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete);
                ARIADNE_TESTING_EXPECT_EQUAL(result.duration, floor < h ? floor : h);
                ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, floor < h ? 1u : 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(restarts, 1u);
            }
            // A callback cannot bypass the floor even when some shorter
            // duration would be legal.
            generations = 0u;
            restarts = 0u;
            const TypedNativeParameterRestartPolicy<Raw> illegal{1u,
                [&](const StepSizeType&, bool may_shorten) -> std::optional<Plan> {
                    ++restarts;
                    ARIADNE_TESTING_PROVE(may_shorten);
                    return Plan{half, radius, 1u, false};
                }};
            TypedNativeParameterStepTrial<Raw> trial{h, half+delta, true, 0u,
                ParameterPartitionPolicy::STATIC, radius};
            trial.restart_policy = &illegal;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete));
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);

            // A depleted temporal budget does not prevent retuning in place.
            generations = 0u;
            restarts = 0u;
            const TypedNativeParameterRestartPolicy<Raw> retune{1u,
                [&](const StepSizeType& duration, bool may_shorten) -> std::optional<Plan> {
                    ++restarts;
                    ARIADNE_TESTING_PROVE(!may_shorten);
                    return Plan{duration, radius, 1u, false};
                }};
            trial.maximum_temporal_retries = 0u;
            trial.restart_policy = &retune;
            const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete);
            ARIADNE_TESTING_EXPECT_EQUAL(result.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        };
        check(NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp)), FloatDP(0u, dp));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            check(ValidatedVectorMultivariateTaylorFunctionModelMP::identity(chart, TrivialSweeper<FloatMP>(precision)),
                FloatMP(0u, precision));
        }
    }

    //! \brief Retune or shorten an exhausted transaction without reusing its proofs.
    void test_common_completion_restart() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto limit = FloatDP(0.1875_x, dp);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        SizeType epoch = 0u;
        std::vector<std::pair<SizeType, SizeType>> slots;
        std::vector<ExactBoxType> observations;
        std::vector<StepSizeType> completions;
        const auto prepare = [&](const StepSizeType& duration, SizeType slot,
                                 const std::optional<NativeProposalFeedback>& feedback) -> std::optional<Candidate> {
            slots.emplace_back(epoch, slot);
            ARIADNE_TESTING_EXPECT_EQUAL(feedback.has_value(), slot != 0u);
            if (epoch == 1u && slot == 0u) return std::nullopt;
            return make_candidate(duration, chart);
        };
        const auto prove = [&](const Candidate& candidate, const ExactBoxType& leaf)
            -> std::optional<NativeParameterErrorProof<FloatDP>> {
            observations.push_back(leaf);
            const auto radius = certify_correction(candidate, leaf);
            if (!radius) return std::nullopt;
            return NativeParameterErrorProof<FloatDP>{*radius, {{{*radius}}, {*radius}}};
        };
        const auto assemble = [&](const Candidate& candidate, const auto& certificates) {
            const auto errors = covering_parameter_errors(certificates, [](const auto& proof) { return proof.errors; });
            auto endpoint = NativeParameterTestDPModel::identity(chart, sweeper);
            auto reach = embed(endpoint, ExactIntervalType(0u, candidate.duration));
            reach.model(0u).set_error(reach.model(0u).error() + FloatDPError(errors.reach[0u][0u]));
            endpoint.model(0u).set_error(endpoint.model(0u).error() + FloatDPError(errors.endpoint[0u]));
            List<ValidatedVectorMultivariateFunctionPatch> reaches;
            reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
            return NativeParameterStepMaps{std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint),
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u)};
        };
        const auto finish = [&](CompletedNativeParameterStep& tentative) {
            completions.push_back(tentative.step.time_step());
            return epoch == 2u;
        };
        const NativeParameterRestartPolicy restart{2u, [&](const StepSizeType& duration, bool)
            -> std::optional<NativeParameterRestartPlan> {
            ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
            ++epoch;
            return NativeParameterRestartPlan{epoch == 1u ? h : smaller, limit,
                epoch == 1u ? SizeType(2u) : SizeType(1u), true};
        }};
        NativeParameterStepTrial trial{h, floor_duration, true, 1u, ParameterPartitionPolicy::STATIC};
        trial.restart_policy = &restart;
        trial.maximum_temporal_retries = 1u;
        const auto accepted = certify_and_assemble_native_step(chart, std::nullopt, trial, prepare, prove, assemble, finish);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(epoch, 2u);
        ARIADNE_TESTING_REQUIRE(slots.size() == 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[0u].first, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[1u].second, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[2u].second, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(slots[3u].second, 0u);
        ARIADNE_TESTING_REQUIRE(completions.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[1u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(completions[2u], smaller);
        // Both long trials must certify from the original root, and the
        // shorter one must not inherit either tentative refined covering.
        ARIADNE_TESTING_REQUIRE(observations.size() == 7u);
        for (SizeType i : {0u, 3u, 6u})
            ARIADNE_TESTING_EXPECT_EQUAL(observations[i], chart);
        ARIADNE_TESTING_PROVE(refines(UpperBoxType{{0.5625_x, 0.5625_x}},
            accepted.step.endpoint_range(ExactBoxType{{0.5_x, 0.5_x}})));

        // A prescribed duration may restart in place but cannot shorten.
        epoch = 0u;
        trial.adaptive = false;
        const auto accept_retuned = [&](CompletedNativeParameterStep&) { return epoch == 1u; };
        const auto prescribed = certify_and_assemble_native_step(chart, std::nullopt, trial,
            prepare, prove, assemble, accept_retuned);
        ARIADNE_TESTING_EXPECT_EQUAL(prescribed.step.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(prescribed.temporal_retries, 0u);
        epoch = 0u;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_and_assemble_native_step(chart, std::nullopt, trial, prepare, prove, assemble, finish));

        // The restart budget is independent of the native proposal count.
        epoch = 0u;
        const NativeParameterRestartPolicy exhausted{0u, restart.restart};
        trial.restart_policy = &exhausted;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_and_assemble_native_step(chart, std::nullopt, trial, prepare, prove, assemble, finish));
    }

    //! \brief Exercise the actual prepared controller/restart adapter with a
    //! conservative identity-flow certificate and explicit completion rejection.
    void test_prepared_coordinated_restart() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), smaller(0.125_x);
        const FloatDP root_radius(0.0625_x, dp), leaf_radius(0.03125_x, dp);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = NativeParameterTestDPModel::identity(chart, sweeper);
        const ValidatedVectorMultivariateFunctionPatch mapping(identity);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        std::vector<StepSizeType> generations;
        std::vector<ExactBoxType> proofs;
        const auto generate = [&](const FixedNumericalRequest& request) {
            generations.push_back(request.time_step());
            return std::optional(BoundingCandidate{request.time_step(), mapping});
        };
        const auto prove = [&](const BoundingCandidate&, const ExactBoxType& leaf)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            proofs.push_back(leaf);
            // The exact flow is the identity; both radii are sound
            // conservative certificates on their respective domains.
            const auto radius = definitely(leaf == chart) ? root_radius : leaf_radius;
            return NativeParameterErrorProof<SizeType>{0u, {{{radius}}, {radius}}};
        };
        const auto assemble = [&](const BoundingCandidate& candidate, const auto& covering) {
            const auto errors = covering_parameter_errors(covering, [](const auto& proof) { return proof.errors; });
            const NativeParameterAdditiveMaps maps{{embed(identity, ExactIntervalType(0u, candidate.time_step()))}, identity};
            return assemble_native_additive_maps(maps, errors, StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u));
        };
        AlternativeProducerFixture<BoundingCandidate, decltype(generate), decltype(prove), decltype(assemble)>
            solver(generate, prove, assemble, 1u);
        const auto baseline = solver.local_accuracy_settings()->step_maximum_error;
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto adaptive = ValidatedIntegrationRequest(field, chart, suggest(h));
        const auto prescribed = NumericalProducerTestAccess::fixed_request(adaptive);
        const PreparedNumericalStep fixed(prescribed);
        const PreparedNumericalStep variable(adaptive);
        CoordinatedAccuracyConfiguration settings{{}, 1u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.125_x, dp), 1u, false, std::nullopt, false}};
        const CoordinatedAccuracyHistory history;
        CoordinatedAccuracyAttemptReport attempt;
        CoordinatedAccuracyCandidate coordinated{settings, history, attempt};
        SizeType completions = 0u;
        const auto reject_once = [&](ValidatedIntegrationStep& tentative) {
            ++completions;
            ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
            ARIADNE_TESTING_REQUIRE(attempt.local->endpoint.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(attempt.local->endpoint[0u], root_radius);
            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
            ARIADNE_TESTING_PROVE(!attempt.accepted);
            if (completions == 1u) {
                attempt.reach_input_approximation_errors.push_back(root_radius);
                throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, 0u);
            }
            ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->maximum_depth(), 0u);
            return true;
        };
        const auto retained = NumericalProducerTestAccess::accept_prepared(solver, fixed, reject_once, {}, &coordinated);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
        ARIADNE_TESTING_REQUIRE(generations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[1u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 2u);
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(attempt.rejected_steps[0u].retry == CoordinatedAccuracyRetry::LocalRetuning);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].next_cap, h);
        ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
        ARIADNE_TESTING_REQUIRE(attempt.local->proposal.step_maximum_error.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*attempt.local->proposal.step_maximum_error, dp), root_radius);
        ARIADNE_TESTING_PROVE(!history.local.has_value());
        ARIADNE_TESTING_PROVE(!attempt.accepted);
        ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(0.5_x, dp), retained.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0.5_x, dp)})[0u]));

        // Without local retuning, the same common boundary may shorten an
        // adaptive step. A prescribed step or an exhausted counter may not.
        settings.local->retry_limit = 0u;
        attempt = CoordinatedAccuracyAttemptReport{};
        generations.clear();
        proofs.clear();
        completions = 0u;
        const auto reduced = NumericalProducerTestAccess::accept_prepared(solver, variable, reject_once, {}, &coordinated);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), smaller);
        ARIADNE_TESTING_REQUIRE(generations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[1u], smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 2u);
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(attempt.rejected_steps[0u].retry == CoordinatedAccuracyRetry::ShorterDuration);
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.rejected_steps[0u].next_cap, smaller);
        const auto reject = [](ValidatedIntegrationStep&) -> bool {
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, 0u);
        };
        attempt = CoordinatedAccuracyAttemptReport{};
        ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
            NumericalProducerTestAccess::accept_prepared(solver, fixed, reject, {}, &coordinated));
        ARIADNE_TESTING_PROVE(attempt.rejected_steps.empty());
        attempt = CoordinatedAccuracyAttemptReport{};
        settings.retry_limit = 2u; // the producer has only one temporal retry
        ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
            NumericalProducerTestAccess::accept_prepared(solver, variable, reject, {}, &coordinated));
        ARIADNE_TESTING_REQUIRE(attempt.rejected_steps.size() == 1u);
        ARIADNE_TESTING_PROVE(!attempt.accepted);

        // A coarsened covering can fail the completion allowance while
        // its original children fit. Restore them before spending a retry.
        const auto inherited = ParameterPartition(chart).certify(mapping, 1u,
            [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
            ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_REQUIRE(inherited.has_value());
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        const PreparedNumericalStep partitioned(prescribed, chart, inherited, mapping);
        settings.local->retry_limit = 1u;
        attempt = CoordinatedAccuracyAttemptReport{};
        generations.clear();
        proofs.clear();
        std::vector<SizeType> depths;
        const auto budget_finish = [&](ValidatedIntegrationStep& tentative) {
            ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
            depths.push_back(tentative.parameter_partition()->maximum_depth());
            ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
            ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
            if (attempt.local->endpoint[0u] > leaf_radius) {
                attempt.reach_input_approximation_errors.push_back(root_radius);
                throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, 0u);
            }
            return true;
        };
        const auto restored = NumericalProducerTestAccess::accept_prepared(solver, partitioned, budget_finish, {}, &coordinated);
        ARIADNE_TESTING_EXPECT_EQUAL(restored.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 3u);
        ARIADNE_TESTING_REQUIRE(depths.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(depths[0u], 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(depths[1u], 1u);
        ARIADNE_TESTING_REQUIRE(restored.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(restored.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(attempt.local.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(attempt.local->endpoint[0u], leaf_radius);
        ARIADNE_TESTING_PROVE(attempt.rejected_steps.empty());
        ARIADNE_TESTING_PROVE(attempt.reach_input_approximation_errors.empty());
        ARIADNE_TESTING_PROVE(!attempt.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(solver.local_accuracy_settings()->step_maximum_error.value(), dp), FloatDP(baseline.value(), dp));
    }

    //! \brief Directional completion uses the same ordinary dispatch for native producers.
    void test_native_directional_completion() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const UpperBoxType bound{{-1, 1}};
        const StepSizeType h(0.125_x), start(0.5_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        solver.set_directional_directions(Matrix<NativeParameterTestDPBounds>(1u, 1u, NativeParameterTestDPBounds(1u, dp)));
        const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* step : {&first, &second}) {
            ARIADNE_TESTING_REQUIRE(step->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step->parameter_partition()->domain(), initial);
            const auto& rows = step->directional_continuations();
            ARIADNE_TESTING_REQUIRE(rows.size() == 1u);
            const auto& row = rows.front();
            ARIADNE_TESTING_EXPECT_EQUAL(row.evolve_model.domain(), step->evolve_model().domain());
            ARIADNE_TESTING_REQUIRE(row.reach_models.size() == step->reach_models().size());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample, row.evolve_model(Vector<NativeParameterTestDPBounds>{sample})));
                ARIADNE_TESTING_PROVE(refines(sample,
                    row.reach_models[0u](Vector<NativeParameterTestDPBounds>{sample, NativeParameterTestDPBounds(hlf(h), dp)})));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
    }

    //! \brief The prepared local equation and original carried chart need not coincide.
    void test_prepared_numerical_coordinates() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType native_box{{-1, 1}};
        const UpperBoxType bound{{-2, 2}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p + p + q}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const ValidatedIntegrationRequest numerical(field, native_box, h, bound);

        // A geometry-only fixture for an already partitioned predecessor.
        // The real posterior producer must prove every leaf afresh.
        const auto inherited = ParameterPartition(chart).certify(mapping, 1u,
            [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
            ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_REQUIRE(inherited.has_value());
        const auto leaves = inherited->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
        const PreparedNumericalStep prepared(numerical, chart, inherited, mapping);
        ARIADNE_TESTING_PROVE(!numerical.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_PROVE(!numerical.has_initial_mapping());
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
        SizeType completions = 0u;
        const auto result = NumericalProducerTestAccess::accept_prepared(solver, prepared,
            [&](ValidatedIntegrationStep& tentative) {
                ++completions;
                ARIADNE_TESTING_EXPECT_EQUAL(tentative.evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->maximum_depth(), 1u);
                return true;
            });
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        const auto accepted_leaves = result.parameter_partition()->subdomains();
        ARIADNE_TESTING_REQUIRE(accepted_leaves.size() == leaves.size());
        for (SizeType i = 0u; i != leaves.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(accepted_leaves[i], leaves[i]);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_parameter_domain(0u), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
        for (const NativeParameterTestDPBounds& a : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            for (const NativeParameterTestDPBounds& b : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                const auto expected = a + a + b;
                ARIADNE_TESTING_PROVE(refines(expected, result.evolve_model()(Vector<NativeParameterTestDPBounds>{a, b})[0u]));
                ARIADNE_TESTING_PROVE(refines(expected, result.reach_models()[0u](Vector<NativeParameterTestDPBounds>{a, b, NativeParameterTestDPBounds(hlf(h), dp)})[0u]));
            }
        }

        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            NumericalProducerTestAccess::accept_prepared(solver, prepared,
                [](ValidatedIntegrationStep&) { return false; }));
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            (PreparedNumericalStep(numerical, native_box, inherited, mapping)));

        // A successful numerical proof does not authorize completion to
        // discard the original axes and publish the local rectangle.
        const auto rectangular = solver.step(numerical);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            NumericalProducerTestAccess::accept_prepared(solver, prepared,
                [&](ValidatedIntegrationStep& tentative) {
                    tentative = rectangular;
                    return true;
                }));
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
    }

    //! \brief Physical error completion consumes only the accepted fresh evidence.
    //! \brief The common controller consumes final covering evidence, not carried errors.
    //! \brief Every permanent equation producer honors the same immutable tolerance contract.
    void test_common_producer_retuning_contract() {
        using namespace IntegrationDetail;
        const StepMaximumError tolerance(0.125);
        const FloatDP target(0.0009765625_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator series(tolerance, exact, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        TaylorSeriesBounderIntegrator bounder(tolerance, exact, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(tolerance, exact,
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumSpacialOrder(2u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(tolerance, exact, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded_picard(tolerance, Order(4u));
        PosteriorTaylorIntegrator posterior(tolerance, SpacialOrder(2u), TemporalOrder(2u));
        ExponentialSeriesIntegrator exponential(tolerance, SpacialOrder(4u));
        for (const IntegratorBase* solver : std::vector<const IntegratorBase*>{
                 &series, &bounder, &graded, &picard, &graded_picard, &posterior, &exponential}) {
            const auto before = solver->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(before && before->step_maximum_error);
            const auto original = NumericalProducerTestAccess::producer(*solver);
            ARIADNE_TESTING_REQUIRE(original != nullptr);
            ARIADNE_TESTING_REQUIRE(original->maximum_error().has_value());
            const auto original_limit = *original->maximum_error();
            ARIADNE_TESTING_EXPECT_EQUAL(original_limit, FloatDP(0.125_x, dp));
            LocalAccuracyProposal proposal;
            proposal.step_maximum_error = ExactDouble(target.get_d());
            const auto trial = solver->with_local_accuracy(proposal);
            const auto after = trial->local_accuracy_settings();
            ARIADNE_TESTING_REQUIRE(after && after->step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*after->step_maximum_error, dp), target);
            const auto producer = NumericalProducerTestAccess::producer(*trial);
            ARIADNE_TESTING_REQUIRE(producer != nullptr && producer->maximum_error().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(*producer->maximum_error(), target);
            ARIADNE_TESTING_EXPECT_EQUAL(producer->minimum_duration(), original->minimum_duration());
            ARIADNE_TESTING_PROVE(producer->maximum_temporal_retries() == original->maximum_temporal_retries());
            ARIADNE_TESTING_EXPECT_EQUAL(producer->strict_maximum_error(), original->strict_maximum_error());
            ARIADNE_TESTING_PROVE(after->sweeper.hard_degree_cap() == before->sweeper.hard_degree_cap());
            ARIADNE_TESTING_PROVE(after->sweeper.absolute_sweep_threshold().has_value() ==
                                  before->sweeper.absolute_sweep_threshold().has_value());
            ARIADNE_TESTING_PROVE(after->sweeper.ordinary_sweep_budget().has_value() ==
                                  before->sweeper.ordinary_sweep_budget().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*solver->local_accuracy_settings()->step_maximum_error, dp), original_limit);
        }
        // Fixed arithmetic policies may not be silently replaced by the
        // local controller, even though their scalar tolerance is retunable.
        for (const IntegratorBase* solver : std::vector<const IntegratorBase*>{&posterior, &exponential}) {
            LocalAccuracyProposal unsupported;
            unsupported.absolute_sweep_threshold = target;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->with_local_accuracy(unsupported));
            unsupported.absolute_sweep_threshold.reset();
            unsupported.ordinary_sweep_budget = target;
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->with_local_accuracy(unsupported));
        }
    }

    void test_prepared_local_accuracy_controller() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        auto polynomial = NativeParameterTestDPModel::identity(chart, sweeper);
        const FloatDP radius(0.03125_x, dp), limit(0.0009765625_x, dp), zero(0u, dp);
        const SymbolicRemainderPolicy policy(16u);
        const SymbolicTaylorState symbolic(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero),
                Matrix<FloatDP>(1u, 1u, radius), Vector<FloatDP>(1u, zero)), policy);
        polynomial.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(polynomial);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, Real(1))});
        const StepSizeType h(0.03125_x), maximum(0.125_x);
        const CoordinatedAccuracyConfiguration settings{{}, 0u, false,
            CoordinatedDurationConfiguration{h, 4u},
            CoordinatedLocalAccuracyConfiguration{limit, 0u, true, std::nullopt, false}};
        for (const bool affine : {false, true}) {
            for (const bool joint : {false, true}) {
                TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
                if (affine)
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-5));
                if (joint) solver.set_remainder_policy(policy);
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.step_maximum_error();
                CoordinatedAccuracyController controller(settings);
                const auto first = controller.step(solver, joint
                    ? ValidatedIntegrationRequest(field, symbolic, suggest(maximum), StepSizeType(0u))
                    : ValidatedIntegrationRequest(field, mapping, suggest(maximum)));
                const auto check = [&](const ValidatedIntegrationStep& accepted, const StepSizeType& elapsed) {
                    const auto& report = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.requested_duration.value(), maximum);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.dispatched_duration.value(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.local_duration.value(), accepted.time_step());
                    ARIADNE_TESTING_REQUIRE(report.local.has_value());
                    ARIADNE_TESTING_PROVE(report.local->proposal.step_maximum_error.has_value());
                    ARIADNE_TESTING_REQUIRE(!report.local->reaches.empty());
                    ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 1u);
                    for (const auto& slab : report.local->reaches) {
                        ARIADNE_TESTING_REQUIRE(slab.size() == 1u);
                        ARIADNE_TESTING_PROVE(slab[0u] <= limit);
                    }
                    ARIADNE_TESTING_PROVE(report.local->endpoint[0u] <= limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.has_affine_continuation(), affine);
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.symbolic_continuation() != nullptr, joint);
                    ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_PROVE(native_test_error(accepted.evolve_model()) >= radius);
                    for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                        const auto value = accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(elapsed, dp) - NativeParameterTestDPBounds(radius), value));
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(elapsed, dp) + NativeParameterTestDPBounds(radius), value));
                    }
                };
                check(first, h);
                const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(maximum)));
                check(second, h + h);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(solver.step_maximum_error(), baseline);
                const auto leaves = first.parameter_partition()->subdomains();
                const auto continued = second.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(leaves.size() == continued.size());
                for (SizeType i = 0u; i != leaves.size(); ++i)
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[i], continued[i]);
            }
        }
    }

    //! \brief Real mapped numerical producer with independent controlled branches.
    void check_prepared_interval_composition_budget(const IntegratorBase& prototype, bool check_unsupported) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        // The carried map owns the Horner policy, independently of the
        // native numerical producer's sweeper. Function's budgeted
        // composition requires a graded threshold with a hard degree cap.
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        auto polynomial = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const FloatDP radius(0.03125_x, dp), reach_budget(0.0009765625_x, dp),
                      endpoint_budget(0.00048828125_x, dp);
        polynomial.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(polynomial);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, Real(1))});
        const StepSizeType h(0.03125_x);
        const auto request = ValidatedIntegrationRequest(field, mapping, suggest(h));

        // Unsupported carried properties are an explicit contract error,
        // not an accuracy rejection that may consume a numerical retry.
        // Keep this case separate from the valid composition regression.
        if (check_unsupported) {
            auto unsupported = NativeParameterTestDPModel::identity(chart, sweeper);
            unsupported.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
            const ValidatedVectorMultivariateFunctionPatch unsupported_mapping(unsupported);
            TaylorSeriesIntegrator unsupported_solver(StepMaximumError(0.01), sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
            NumericalProducerTestAccess::enable(unsupported_solver, 1u, ParameterPartitionPolicy::STATIC);
            const CoordinatedAccuracyConfiguration unsupported_settings{
                {std::nullopt, std::vector<FloatDP>{endpoint_budget}}, 1u, false, std::nullopt,
                CoordinatedLocalAccuracyConfiguration{reach_budget, 1u, false, std::nullopt, false}};
            CoordinatedAccuracyController unsupported_controller(unsupported_settings);
            ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
                unsupported_controller.step(unsupported_solver,
                    ValidatedIntegrationRequest(field, unsupported_mapping, suggest(h))),
                "Composition budget requires a carried sweeper supporting graded threshold trials");
            ARIADNE_TESTING_PROVE(!unsupported_controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(unsupported_controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_PROVE(!unsupported.properties().supports_graded_threshold_trials());
        }

        for (const bool control_reach : {false, true}) {
            for (const bool control_endpoint : {false, true}) {
                if (!control_reach && !control_endpoint) continue;
                std::unique_ptr<IntegratorBase> local(prototype.clone());
                auto& solver = *local;
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.local_accuracy_settings();
                ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                const CoordinatedAccuracyConfiguration settings{
                    {control_reach ? std::optional(std::vector<FloatDP>{reach_budget}) : std::nullopt,
                     control_endpoint ? std::optional(std::vector<FloatDP>{endpoint_budget}) : std::nullopt},
                    0u, false, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{reach_budget, 0u, false, std::nullopt, false}};
                CoordinatedAccuracyController controller(settings);
                const auto accepted = controller.step(solver, request);
                const auto& report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(report.accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
                ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint.has_value(), control_endpoint);
                ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(),
                    control_reach ? accepted.reach_models().size() : SizeType(0u));
                const auto check = [&](const auto& record, const FloatDP& budget) {
                    ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                    ARIADNE_TESTING_REQUIRE(record.certified_scalar_errors.size() == 1u);
                    ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] <= budget);
                    ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] < radius);
                    ARIADNE_TESTING_REQUIRE(record.composition.attempts.size() == 1u);
                    ARIADNE_TESTING_PROVE(!record.composition.attempts[0u].empty());
                };
                for (const auto& reach : report.record.reaches) check(reach, reach_budget);
                if (report.record.endpoint) check(*report.record.endpoint, endpoint_budget);
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    const auto value = accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u];
                    ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(h, dp) - NativeParameterTestDPBounds(radius), value));
                    ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(h, dp) + NativeParameterTestDPBounds(radius), value));
                    for (const auto& reach : accepted.reach_sections(hlf(h))) {
                        const auto mid = reach(Vector<NativeParameterTestDPBounds>{sample})[0u];
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(hlf(h), dp) - NativeParameterTestDPBounds(radius), mid));
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(hlf(h), dp) + NativeParameterTestDPBounds(radius), mid));
                    }
                }
                ARIADNE_TESTING_PROVE(native_test_error(accepted.evolve_model()) >= radius);
                ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                const auto* carried = dynamic_cast<const NativeParameterTestDPModel*>(accepted.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(carried != nullptr);
                ARIADNE_TESTING_PROVE(carried->properties().supports_graded_threshold_trials());
                ARIADNE_TESTING_REQUIRE(carried->properties().absolute_sweep_threshold().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().absolute_sweep_threshold(), threshold);
                ARIADNE_TESTING_REQUIRE(carried->properties().hard_degree_cap().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().hard_degree_cap(), DegreeType(4u));
            }
        }
    }

    void test_prepared_interval_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_interval_composition_budget(solver, true);
    }

    //! \brief Box-only controlled steps prepare the original chart once,
    //! using the baseline carried policy rather than the retuned producer.
    void check_prepared_implicit_composition_chart(bool symbolic) {
        using namespace IntegrationDetail;
        const ExactBoxType initial{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{{0.25_x, 0.5_x}};
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> graded = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{-2, 2}};
        const FloatDP budget(0.0009765625_x, dp);
        const CoordinatedAccuracyConfiguration settings{
            {std::vector<FloatDP>{budget}, std::vector<FloatDP>{budget}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp),
                0u, false, 1024u, false}};
        for (bool timed : {false, true}) {
            const auto one = EffectiveScalarMultivariateFunction::constant(1u, Real(1));
            const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
            const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
            const ValidatedVectorMultivariateFunction field(timed
                ? EffectiveVectorMultivariateFunction{time + a}
                : EffectiveVectorMultivariateFunction{one});
            const auto fixed_parameters = timed ? parameters : ExactBoxType(0u);
            const auto chart = product(initial, fixed_parameters);
            for (bool affine : {false, true}) {
                for (bool adaptive : {false, true}) {
                    TaylorSeriesIntegrator solver(StepMaximumError(0.01), graded,
                        DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
                    if (symbolic)
                        solver.set_remainder_policy(SymbolicRemainderPolicy(32u));
                    if (affine)
                        solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                    NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                    const auto baseline = solver.step_maximum_error();
                    const auto request = timed
                        ? (adaptive ? ValidatedIntegrationRequest(field, initial, start, suggest(h), parameters)
                                    : ValidatedIntegrationRequest(field, initial, start, h, parameters, bound))
                        : (adaptive ? ValidatedIntegrationRequest(field, initial, suggest(h), start)
                                    : ValidatedIntegrationRequest(field, initial, h, bound, start));
                    ARIADNE_TESTING_PROVE(!request.has_initial_mapping());
                    CoordinatedAccuracyController controller(settings);
                    const auto check_step = [&](const ValidatedIntegrationStep& step) {
                        const auto& report = controller.last_attempt();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.constant_parameter_domain(), fixed_parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.has_explicit_time(), timed);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), affine);
                        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.symbolic_continuation() != nullptr, symbolic);
                        if (symbolic) {
                            const auto& state = step.symbolic_continuation()->evolve_model();
                            ARIADNE_TESTING_EXPECT_EQUAL(state.domain(), chart);
                            ARIADNE_TESTING_EXPECT_EQUAL(state.remainder_policy().max_generators, 32u);
                            ARIADNE_TESTING_PROVE(state.properties().supports_graded_threshold_trials());
                        }
                        const auto* carried = dynamic_cast<const NativeParameterTestDPModel*>(step.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(carried != nullptr);
                        ARIADNE_TESTING_PROVE(carried->properties().supports_graded_threshold_trials());
                        ARIADNE_TESTING_REQUIRE(carried->properties().absolute_sweep_threshold().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().absolute_sweep_threshold(), threshold);
                        ARIADNE_TESTING_REQUIRE(carried->properties().hard_degree_cap().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(*carried->properties().hard_degree_cap(), DegreeType(4u));
                        if (affine) {
                            ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                            const auto& physical = *report.affine_record;
                            ARIADNE_TESTING_REQUIRE(physical.endpoint.has_value());
                            ARIADNE_TESTING_PROVE(composition_certificate(*physical.endpoint).complete());
                            ARIADNE_TESTING_PROVE(physical.endpoint->composition.physical_total_error[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(physical.reaches.size(), step.reach_models().size());
                            for (const auto& reach : physical.reaches) {
                                ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                                ARIADNE_TESTING_PROVE(reach.composition.physical_total_error[0u] <= budget);
                            }
                        } else {
                            ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                            ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
                            ARIADNE_TESTING_PROVE(report.record.endpoint->certified_scalar_errors[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(), step.reach_models().size());
                            for (const auto& reach : report.record.reaches) {
                                ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                                ARIADNE_TESTING_PROVE(reach.certified_scalar_errors[0u] <= budget);
                            }
                        }
                        const auto middle = step.initial_time() + hlf(h);
                        const auto sections = step.reach_sections(middle);
                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                        for (const NativeParameterTestDPBounds& x : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                            for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp)}) {
                                const auto sample = timed ? Vector<NativeParameterTestDPBounds>{x, p} : Vector<NativeParameterTestDPBounds>{x};
                                const auto exact = [&](const StepSizeType& instant) {
                                    const NativeParameterTestDPBounds elapsed(instant - start, dp);
                                    return timed ? x + (NativeParameterTestDPBounds(start, dp) + p) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp)
                                                 : x + elapsed;
                                };
                                ARIADNE_TESTING_PROVE(refines(exact(step.final_time()), step.evolve_model()(sample)[0u]));
                                for (const auto& section : sections)
                                    ARIADNE_TESTING_PROVE(refines(exact(middle), section(sample)[0u]));
                            }
                        }
                        ARIADNE_TESTING_EXPECT_EQUAL(solver.step_maximum_error(), baseline);
                    };
                    const auto first = controller.step(solver, request);
                    ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                    check_step(first);
                    const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    check_step(second);
                    ARIADNE_TESTING_PROVE(!request.has_initial_mapping());
                }
            }
        }

        // The implicit projection must not silently invent a graded policy.
        TaylorSeriesIntegrator unsupported(StepMaximumError(0.01), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        if (symbolic)
            unsupported.set_remainder_policy(SymbolicRemainderPolicy(32u));
        NumericalProducerTestAccess::enable(unsupported, 1u, ParameterPartitionPolicy::STATIC);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, Real(1))});
        CoordinatedAccuracyController controller(settings);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(std::invalid_argument,
            controller.step(unsupported, ValidatedIntegrationRequest(field, initial, suggest(h))),
            "Composition budget requires a carried sweeper supporting graded threshold trials");
        ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
        ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
    }

    void test_prepared_implicit_composition_chart() {
        check_prepared_implicit_composition_chart(false);
    }

    //! \brief Identical implicit projection and controller contract for symbolic continuation.
    void test_prepared_implicit_symbolic_composition_chart() {
        check_prepared_implicit_composition_chart(true);
    }

    //! \brief Real mandatory Horner tails reject the coarsened and restored
    //! coverings before the common transaction reduces the time cap.
    void test_prepared_horner_rollback_retry() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x), smaller(0.125_x);
        const FloatDP zero(0u, dp), budget(0.0029296875_x, dp);
        const Sweeper<FloatDP> native_sweeper = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 1u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried_sweeper));
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction zero_field(EffectiveVectorMultivariateFunction{stationary, stationary});
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});

        // An exact-polynomial producer fixture isolates the common driver
        // from bounder/order heuristics. The controlled candidate is the
        // analytical flow (x+t*y^2,y), not a manufactured rejection.
        struct ExactCandidate {
            StepSizeType duration;
            StepSizeType start;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps points;
            std::shared_ptr<const NativeParameterAdditiveComposition> operands;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        bool seed = true;
        std::vector<StepSizeType> generations;
        std::vector<ExactBoxType> proofs;
        std::vector<SizeType> covering_sizes;
        const auto generate = [&](const FixedNumericalRequest& request) {
            const auto dt = request.time_step();
            if (!seed) generations.push_back(dt);
            const auto time = ExactIntervalType(0u, dt);
            const auto coordinates = NativeParameterTestDPModel::identity(chart, native_sweeper);
            const auto tube_coordinates = NativeParameterTestDPModel::identity(product(chart, ExactBoxType{time}), native_sweeper);
            const auto p = coordinates.get(0u), q = coordinates.get(1u);
            const auto u = tube_coordinates.get(0u), v = tube_coordinates.get(1u), t = tube_coordinates.get(2u);
            const NativeParameterTestDPModel endpoint({seed ? p : p + sqr(q) * NativeParameterTestDPBounds(dt, dp), q});
            const NativeParameterTestDPModel reach({seed ? u : u + t * sqr(v), v});
            const auto& carried = request.initial_mapping();
            auto operands = std::make_shared<const NativeParameterAdditiveComposition>(
                NativeParameterAdditiveComposition{{native_additive_branch(reach, carried,
                    ExactBoxType(0u), 2u, time)}, native_additive_branch(endpoint, carried,
                    ExactBoxType(0u), std::nullopt, std::nullopt)});
            return std::optional(ExactCandidate{dt, request.initial_time(), carried,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands)});
        };
        const auto certify = [&](const ExactCandidate&, const ExactBoxType& leaf)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            if (!seed) proofs.push_back(leaf);
            // Seed geometry with a deliberately conservative root proof
            // of the exact identity, but exact child proofs. In the actual
            // Horner experiment every local polynomial is exact.
            const auto radius = seed && definitely(leaf == chart) ? FloatDP(0.25_x, dp) : zero;
            return NativeParameterErrorProof<SizeType>{0u, {{{radius, zero}}, {radius, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            if (!seed) covering_sizes.push_back(covering.size());
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands);
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 1u, ParameterPartitionPolicy::STATIC);
        const auto initial = NumericalProducerTestAccess::accept_prepared(fixture,
            PreparedNumericalStep(ValidatedIntegrationRequest(zero_field, mapping, suggest(smaller))));
        ARIADNE_TESTING_REQUIRE(initial.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(initial.parameter_partition()->maximum_depth(), 1u);
        const auto original_leaves = initial.parameter_partition()->subdomains();
        seed = false;
        NumericalProducerTestAccess::enable(fixture, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        const auto request = ValidatedIntegrationRequest(field, initial, suggest(h));
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{budget, zero}}, 1u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.125_x, dp), 1u, false, std::nullopt, false}};
        CoordinatedAccuracyController controller(settings);
        const auto check_result = [&](const ValidatedIntegrationStep& result, const auto& report) {
            ARIADNE_TESTING_PROVE(report.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), smaller);
            ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
            ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
            const auto& rejected = report.rejected_steps.front();
            ARIADNE_TESTING_PROVE(rejected.reason == CompositionAccuracyFailure::HornerError);
            ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::ShorterDuration);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.output, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, smaller);
            ARIADNE_TESTING_REQUIRE(rejected.record.endpoint.has_value());
            const auto& failed = *rejected.record.endpoint;
            ARIADNE_TESTING_PROVE(!failed.accepted);
            ARIADNE_TESTING_REQUIRE(failed.composition.failed_output.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(*failed.composition.failed_output, 0u);
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts.empty());
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts[0u].empty());
            ARIADNE_TESTING_PROVE(failed.composition.attempts[0u].back().raw() > failed.allocation.horner_targets[0u]);
            ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
            ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
            ARIADNE_TESTING_PROVE(report.record.endpoint->certified_scalar_errors[0u] <= budget);
            ARIADNE_TESTING_PROVE(report.record.reaches.empty());
            for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& q : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    const auto value = result.evolve_model()(Vector<NativeParameterTestDPBounds>{p, q});
                    ARIADNE_TESTING_PROVE(refines(p + NativeParameterTestDPBounds(smaller, dp) * sqr(q), value[0u]));
                    ARIADNE_TESTING_PROVE(refines(q, value[1u]));
                }
            }
        };
        const auto result = controller.step(fixture, request);
        check_result(result, controller.last_attempt());
        ARIADNE_TESTING_REQUIRE(generations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[0u], h);
        ARIADNE_TESTING_EXPECT_EQUAL(generations[1u], smaller);
        ARIADNE_TESTING_REQUIRE(covering_sizes.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(covering_sizes[0u], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(covering_sizes[1u], 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(covering_sizes[2u], 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 6u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(initial.parameter_partition()->subdomains().size(), original_leaves.size());
        for (SizeType i = 0u; i != original_leaves.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(initial.parameter_partition()->subdomains()[i], original_leaves[i]);

        // Exercise the same physical equation through an actual numerical
        // producer; the inherited geometry and hard degree cap are identical.
        TaylorSeriesIntegrator solver(StepMaximumError(0.01), native_sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        auto native_settings = settings;
        native_settings.local->retry_limit = 0u;
        CoordinatedAccuracyController native_controller(native_settings);
        const auto actual = native_controller.step(solver, request);
        check_result(actual, native_controller.last_attempt());
        ARIADNE_TESTING_EXPECT_EQUAL(actual.parameter_partition()->maximum_depth(), 0u);
    }

    //! \brief Exercise a real mandatory Horner tail through every equation producer.
    //! \details For x'=y^2, y'=0 on [-1/8,1/8]^2, a degree-one carried
    //! chart discards the quadratic endpoint term. Its radius is h/64:
    //! the target 3/1024 lies strictly between the full and half-step tails.
    //! No producer, proof or completion callback is replaced.
    template<class Raw>
    void check_common_horner_temporal_retry(const IntegratorBase& prototype, const Raw& limit) {
        using namespace IntegrationDetail;
        using B = Bounds<Raw>;
        using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        const auto precision = limit.precision();
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x), smaller(0.125_x);
        const Raw budget(0.0029296875_x, precision), zero(0u, precision);
        const Sweeper<Raw> carried = GradedPolicySweeper<Raw>(
            precision, 1u, GradedSweepMode::Threshold, Raw(0x1p-20_x, precision));
        const auto initial = Model::identity(chart, carried);
        const ValidatedVectorMultivariateFunctionPatch mapping(initial);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});
        const std::unique_ptr<IntegratorBase> owned(prototype.clone());
        auto& solver = *owned;
        NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        solver.set_remainder_policy(IntervalRemainderPolicy{});
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            const Sweeper<Raw> native = GradedPolicySweeper<Raw>(
                precision, 6u, GradedSweepMode::Threshold, Raw(0x1p-30_x, precision));
            solver.set_native_mp_sweeper(native);
        }
        const TypedCoordinatedAccuracyConfiguration<Raw> settings{
            {std::nullopt, std::vector<Raw>{budget, budget}}, 1u, false,
            CoordinatedDurationConfiguration{h, 2u},
            TypedCoordinatedLocalAccuracyConfiguration<Raw>{limit, 0u, false, std::nullopt, false}};
        const ValidatedIntegrationRequest request(field, mapping, suggest(h));
        const auto check = [&](auto& controller) {
            const auto verify = [&](const ValidatedIntegrationStep& result, const StepSizeType& elapsed) {
                const auto& report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(report.accepted);
                ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                const auto& record = *report.record.endpoint;
                ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                ARIADNE_TESTING_REQUIRE(record.certified_scalar_errors.size() == 2u);
                for (const auto& error : record.certified_scalar_errors) {
                    ARIADNE_TESTING_EXPECT_EQUAL(error.precision(), precision);
                    ARIADNE_TESTING_PROVE(error <= budget);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                for (const B& p : {B(-0.125_x, precision), B(0.125_x, precision)}) {
                    for (const B& q : {B(-0.125_x, precision), B(0u, precision), B(0.125_x, precision)}) {
                        const auto value = (*endpoint)(Vector<B>{p, q});
                        ARIADNE_TESTING_PROVE(refines(p + B(elapsed, precision) * sqr(q), value[0u]));
                        ARIADNE_TESTING_PROVE(refines(q, value[1u]));
                    }
                }
            };
            const auto first = controller.step(solver, request);
            verify(first, smaller);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), smaller);
            const auto accepted = controller.last_attempt();
            ARIADNE_TESTING_REQUIRE(accepted.rejected_steps.size() == 1u);
            const auto& rejected = accepted.rejected_steps.front();
            ARIADNE_TESTING_PROVE(rejected.reason == CompositionAccuracyFailure::HornerError);
            ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::ShorterDuration);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.output, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, smaller);
            ARIADNE_TESTING_REQUIRE(rejected.record.endpoint.has_value());
            const auto& failed = *rejected.record.endpoint;
            ARIADNE_TESTING_PROVE(!failed.accepted);
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts.empty());
            ARIADNE_TESTING_REQUIRE(!failed.composition.attempts[0u].empty());
            const auto tail = failed.composition.attempts[0u].back().raw();
            ARIADNE_TESTING_EXPECT_EQUAL(tail.precision(), precision);
            ARIADNE_TESTING_PROVE(tail > failed.allocation.horner_targets[0u]);

            // A prescribed duration may not use the adaptive retry allowance.
            // Failed trials cannot replace the accepted duration history.
            const auto proposal = controller.propose_maximum_duration(h);
            ARIADNE_TESTING_EXPECT_EQUAL(proposal, smaller);
            auto fork = controller;
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded, controller.step(solver, fixed));
            ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
            ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_EXPECT_EQUAL(controller.propose_maximum_duration(h), proposal);
            ARIADNE_TESTING_PROVE(fork.last_attempt().accepted);
            const auto next = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
            verify(next, first.time_step() + next.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), smaller);
            ARIADNE_TESTING_PROVE(controller.last_attempt().rejected_steps.empty());
            ARIADNE_TESTING_EXPECT_EQUAL(initial.model(0u).error().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(initial.model(1u).error().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(mapping.domain(), chart);
        };
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            CoordinatedAccuracyController controller(settings);
            check(controller);
        } else {
            NativeMPCoordinatedAccuracyController controller(settings, limit);
            check(controller);
        }
    }

    //! \brief Qualify actual endpoint composition rejection and adaptive recovery in DP and MP.
    void test_common_horner_temporal_retry() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_common_horner_temporal_retry(prototype, FloatDP(0.125_x, dp));
            for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                         MultiplePrecision(256_bits)})
                check_common_horner_temporal_retry(prototype, FloatMP(0.125_x, precision));
        });
    }

    //! \brief Certify fresh composition while retaining a shared inherited direction.
    void check_prepared_symbolic_composition_budget(const IntegratorBase& prototype,
                                                    bool predict, bool recover = false) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const FloatDP reach_budget(0.0009765625_x, dp), endpoint_budget(0.00048828125_x, dp);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const SymbolicRemainderPolicy policy(16u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, carried_sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{one, one});
        const StepSizeType h(0.03125_x), start(0.5_x);
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const Vector<FloatDP> sum{FloatDP(1u, dp), FloatDP(1u, dp)};
        for (bool control_reach : {false, true}) {
            for (bool control_endpoint : {false, true}) {
                if (!control_reach && !control_endpoint) continue;
                std::unique_ptr<IntegratorBase> local(prototype.clone());
                auto& solver = *local;
                solver.set_remainder_policy(policy);
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.local_accuracy_settings();
                ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                const CoordinatedAccuracyConfiguration settings{
                    {control_reach ? std::optional(std::vector<FloatDP>(2u, reach_budget)) : std::nullopt,
                     control_endpoint ? std::optional(std::vector<FloatDP>(2u, endpoint_budget)) : std::nullopt},
                    0u, predict, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{reach_budget, 0u, predict, std::nullopt, recover}};
                CoordinatedAccuracyController controller(settings);
                const auto check_step = [&](const ValidatedIntegrationStep& step, const StepSizeType& elapsed) {
                    const auto& report = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                    ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                    const auto* symbolic = step.symbolic_continuation();
                    ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint.has_value(), control_endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(),
                        control_reach ? step.reach_models().size() : SizeType(0u));
                    const auto check_record = [&](const auto& record, const FloatDP& budget) {
                        ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                        ARIADNE_TESTING_REQUIRE(record.certified_scalar_errors.size() == 2u);
                        for (const auto& error : record.certified_scalar_errors)
                            ARIADNE_TESTING_PROVE(error <= budget);
                    };
                    for (const auto& reach : report.record.reaches) check_record(reach, reach_budget);
                    if (report.record.endpoint) check_record(*report.record.endpoint, endpoint_budget);
                    const auto check_branch = [&](const SymbolicTaylorState& branch, const StepSizeType& drift) {
                        ARIADNE_TESTING_PROVE(branch.properties().supports_graded_threshold_trials());
                        const auto& remainder = branch.symbolic_remainder();
                        // A coordinate hull would destroy the cancellation
                        // of the shared inherited generator in this direction.
                        ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < reach_budget);
                        ARIADNE_TESTING_PROVE(remainder.support(sum).raw() >= FloatDP(0.0625_x, dp));
                        const Vector<NativeParameterTestDPBounds> sample{NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)};
                        const auto enclosure = branch(sample);
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(refines(sample[i] + NativeParameterTestDPBounds(drift, dp) - NativeParameterTestDPBounds(radius), enclosure[i]));
                            ARIADNE_TESTING_PROVE(refines(sample[i] + NativeParameterTestDPBounds(drift, dp) + NativeParameterTestDPBounds(radius), enclosure[i]));
                        }
                    };
                    check_branch(symbolic->evolve_model(), elapsed);
                    const auto sections = symbolic->reach_sections(step.initial_time() + hlf(h));
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const auto& section : sections) check_branch(section, elapsed - hlf(h));
                    ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.local_suggestion().has_value(), predict);
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(),
                        predict && control_reach ? SizeType(2u) : SizeType(0u));
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(),
                        predict && control_endpoint ? SizeType(2u) : SizeType(0u));
                };
                const auto first = controller.step(solver, ValidatedIntegrationRequest(field, initial, suggest(h), start));
                check_step(first, h);
                const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
                check_step(second, h + h);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            }
        }
    }

    //! \brief Retain the nonpredictive cases and exercise accepted history on the same symbolic paths.
    void test_prepared_symbolic_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_symbolic_composition_budget(solver, false);
        check_prepared_symbolic_composition_budget(solver, true);
        check_prepared_symbolic_composition_budget(solver, true, true);
    }

    //! \brief Internal existence evidence cannot silently replace a caller's constraint.
    void test_certified_equation_tube_provenance() {
        using namespace IntegrationDetail;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{parameter});
        const EulerBounder bounder;
        const auto tube = bounder.try_compute_fixed(field, initial, start, parameters, true, h);
        ARIADNE_TESTING_REQUIRE(tube.has_value());
        const ValidatedIntegrationRequest adaptive(field, initial, start, suggest(h), parameters);
        const auto internal = CertifiedFlowBoundAccess::fixed(adaptive, *tube);
        const ValidatedIntegrationRequest external(field, initial, start, h, parameters, *tube);
        const ValidatedIntegrationRequest impossible(field, initial, start, h, parameters, UpperBoxType(initial));
        ARIADNE_TESTING_PROVE(internal.has_bounding_box());
        ARIADNE_TESTING_PROVE(!internal.has_state_bound_constraint());
        ARIADNE_TESTING_PROVE(!internal.step_size_is_maximum());
        ARIADNE_TESTING_PROVE(external.has_state_bound_constraint());
        ARIADNE_TESTING_PROVE(!FixedNumericalRequest(internal).has_state_bound_constraint());
        ARIADNE_TESTING_PROVE(FixedNumericalRequest(external).has_state_bound_constraint());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, CertifiedFlowBoundAccess::fixed(external, *tube));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, CertifiedFlowBoundAccess::fixed(adaptive, UpperBoxType(ExactBoxType{{0, 0}})));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        for (IntegratorBase* solver : std::vector<IntegratorBase*>{&exponential, &posterior}) {
            for (const bool common : {false, true}) {
                if (common)
                    NumericalProducerTestAccess::enable(*solver, 0u, ParameterPartitionPolicy::STATIC);
                const auto result = solver->step(internal);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), product(initial, parameters));
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)})
                    for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp)})
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(h, dp)*p,
                            result.evolve_model()(Vector<NativeParameterTestDPBounds>{sample, p})[0u]));
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver->step(impossible));
            }
        }
    }

    //! \brief Explicit factories are accepted by their actual patch representation.
    void test_common_external_patch_factory() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const FloatDP threshold(0.00000095367431640625_x, dp);
        const Sweeper<FloatDP> external_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, threshold);
        const ValidatedFunctionPatchFactory external_factory(make_taylor_function_patch_factory(external_sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1});
        const ValidatedIntegrationRequest fixed(field, chart, h, bound, start);
        const auto projection = checked_native_factory_projection(external_factory, chart, 1u);
        const PreparedNumericalStep prepared(fixed);
        const auto numerical = prepared.fixed(fixed, std::nullopt, &projection);
        ARIADNE_TESTING_PROVE(!numerical.has_initial_mapping());
        const auto mapping = native_initial_mapping(numerical);
        const auto* native = dynamic_cast<const NativeParameterTestDPModel*>(mapping.raw_pointer());
        ARIADNE_TESTING_REQUIRE(native != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
        ARIADNE_TESTING_REQUIRE(native->properties().absolute_sweep_threshold().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(*native->properties().absolute_sweep_threshold(), threshold);
        ARIADNE_TESTING_PROVE(native->properties().supports_graded_threshold_trials());

        // The factory is externally configured even though it produces
        // compatible native DP patches. Keep its ownership and policy.
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            std::unique_ptr<IntegratorBase> owned(prototype.clone());
            auto& solver = *owned;
            solver.set_function_factory(external_factory);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_PROVE(!solver.local_accuracy_settings().has_value());
            for (bool affine : {false, true}) {
                if (affine)
                    solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                const auto first = solver.step(fixed);
                const auto next = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
                for (const auto* result : {&first, &next}) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                    ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->has_affine_continuation(), affine);
                    for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)})
                        ARIADNE_TESTING_PROVE(refines(sample + NativeParameterTestDPBounds(result->final_time() - start, dp),
                            result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                }
            }
        });

        // A genuine multiple-precision factory must not be silently
        // replaced by the built-in DP representation.
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> mp_sweeper = TrivialSweeper<FloatMP>(precision);
        const ValidatedFunctionPatchFactory mp_factory(
            new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(mp_sweeper));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            checked_native_factory_projection(mp_factory, chart, 1u));
        TaylorSeriesIntegrator incompatible(StepMaximumError(1e-6), external_sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        incompatible.set_function_factory(mp_factory);
        NumericalProducerTestAccess::enable(incompatible, 0u, ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, incompatible.step(fixed));
    }

    //! \brief Establish the non-DP compatibility baseline before retiring legacy dispatch.
    //! \details Picard actually constructs its recurrence using the configured factory.
    //! Ordinary direct SERIES instead constructs its own DP coefficient model.
    //! Preserve that distinction: an ignored factory is not a precision capability.
    void test_legacy_external_factory_representation_baseline() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> mp_sweeper = TrivialSweeper<FloatMP>(precision);
        const ValidatedFunctionPatchFactory mp_factory(
            new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(mp_sweeper));
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const ValidatedIntegrationRequest fixed(field, chart, h, bound, start);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator picard(StepMaximumError(1e-6), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(8u), MaximumTemporalOrder(8u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(8u));
        graded.set_maximum_error_refinement_iterations(1u);
        TaylorSeriesIntegrator series(StepMaximumError(1e-6), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));

        const auto check = [&](IntegratorBase& solver, bool expect_mp, const char* method) {
            solver.set_function_factory(mp_factory);
            ARIADNE_TESTING_PROVE(!solver.local_accuracy_settings().has_value());
            // Explicit DP selection cannot inherit the historical implicit
            // representation behaviour, even before legacy dispatch is retired.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_at_precision(fixed, IntegrationStepSelection(dp)));
            // The common-dispatch flag is deliberately left at its current
            // legacy default: this is a compatibility baseline, not a new
            // implementation of multiple-precision common evidence.
            const auto run = [&](const ValidatedIntegrationRequest& request, const char* stage) {
                try {
                    return solver.step(request);
                } catch (const std::exception&) {
                    throw;
                } catch (...) {
                    throw std::runtime_error(std::string(method) + " " + stage + ": non-standard exception");
                }
            };
            const auto first = run(fixed, "first step");
            const auto next = run(ValidatedIntegrationRequest(field, first, h, bound), "continuation");
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
            for (const auto* result : {&first, &next}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->reach_models().size(), 1u);
                ARIADNE_TESTING_PROVE(!result->parameter_partition().has_value());
                const auto check_representation = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
                    if (expect_mp) {
                        ARIADNE_TESTING_REQUIRE(dynamic_cast<const MPModel*>(patch.raw_pointer()) != nullptr);
                    } else {
                        ARIADNE_TESTING_REQUIRE(dynamic_cast<const NativeParameterTestDPModel*>(patch.raw_pointer()) != nullptr);
                    }
                };
                check_representation(result->evolve_model());
                check_representation(result->reach_models()[0u]);
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                // Evaluate each concrete representation in its own arithmetic.
                // The type-erased patch does not implicitly convert DP
                // arguments to MP, and the analytic reference must use
                // the same precision as the evaluated enclosure.
                const auto check_fibres = [&](auto pr) {
                    using Bounds = FloatBounds<decltype(pr)>;
                    for (const Bounds& sample : {Bounds(0.125_x, pr), Bounds(0.1875_x, pr), Bounds(0.25_x, pr)}) {
                        ARIADNE_TESTING_PROVE(refines(sample * exp(Bounds(result->final_time() - start, pr)),
                            result->evolve_model()(Vector<Bounds>{sample})[0u]));
                        for (const auto& section : sections) {
                            check_representation(section);
                            ARIADNE_TESTING_PROVE(refines(sample * exp(Bounds(middle - start, pr)),
                                section(Vector<Bounds>{sample})[0u]));
                        }
                    }
                };
                if (expect_mp) check_fibres(precision);
                else check_fibres(dp);
            }

            // The present common evidence adapter must reject rather than
            // silently convert or ignore an incompatible representation.
            NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step(fixed));
        };
        check(picard, true, "Taylor Picard");
        check(graded, true, "Graded Taylor Picard");
        // Preserve the one-refinement baseline and also execute the
        // improvement-selection operation at the original MP precision.
        GradedTaylorPicardIntegrator graded_refined(StepMaximumError(1e-6), Order(8u));
        graded_refined.set_maximum_error_refinement_iterations(2u);
        check(graded_refined, true, "Graded Taylor Picard with improvement selection");
        check(series, false, "Taylor SERIES");
    }

    //! \brief Seven methods, two remainder policies and three target selections.
    void test_common_producer_composition_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& solver) {
            check_prepared_interval_composition_budget(solver, false);
            check_prepared_symbolic_composition_budget(solver, false);
        });
    }

    void test_prepared_affine_fresh_completion() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType native_box{{-1, 1}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p + q}));
        const PreconditionedState frame(Vector<FloatDP>(1u, FloatDP(2u, dp)),
            Matrix<FloatDP>(1u, 1u, FloatDP(-4, dp)), native_box, mapping);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1});
        const auto numerical = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, native_box, suggest(h)));
        const auto inherited = ParameterPartition(chart).certify(mapping, 1u,
            [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
            ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_REQUIRE(inherited.has_value());
        const PreparedNumericalStep prepared(numerical, chart, inherited, mapping);
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));

        // Independent exact point maps check absolute-matrix transport
        // and distinct reach and endpoint radii.
        const auto endpoint = NativeParameterTestDPModel::identity(native_box, sweeper);
        const auto reach = embed(endpoint, ExactIntervalType(0u, h));
        const NativeParameterFreshEvidence fixture{{{reach}, endpoint},
            {{{FloatDP(0.125_x, dp)}}, {FloatDP(0.0625_x, dp)}}};
        const auto physical = prepared_affine_fresh_errors(fixture, frame, factory);
        ARIADNE_TESTING_REQUIRE(physical.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(physical->reach[0u][0u], FloatDP(0.5_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(physical->endpoint[0u], FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(!native_parameter_errors_fit(*physical, FloatDP(0.375_x, dp)));
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(*physical, FloatDP(0.5_x, dp)));

        SizeType completions = 0u;
        const auto complete = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
            ++completions;
            ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.points->endpoint.argument_size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.points->reaches.size(), tentative.reach_models().size());
            const auto errors = prepared_affine_fresh_errors(fresh, frame, factory);
            ARIADNE_TESTING_REQUIRE(errors.has_value());
            return native_parameter_errors_fit(*errors, FloatDP(ExactDouble(1e-6), dp));
        };
        const auto result = NumericalProducerTestAccess::accept_prepared(solver, prepared, {}, complete);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(u + v + NativeParameterTestDPBounds(h, dp), result.evolve_model()(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
            }
        }
        SizeType rejected = 0u;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            NumericalProducerTestAccess::accept_prepared(solver, prepared, {},
                [&](ValidatedIntegrationStep&, const NativeParameterFreshEvidence& fresh) {
                    ++rejected;
                    ARIADNE_TESTING_PROVE(prepared_affine_fresh_errors(fresh, frame, factory).has_value());
                    return false;
                }));
        ARIADNE_TESTING_EXPECT_EQUAL(rejected, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
    }

    //! \brief Public affine interval continuation uses the common covering and completion.
    void check_prepared_affine_autonomous_equation(const IntegratorBase& prototype,
                                                     bool physical_bounding = false,
                                                     bool physical_section = false) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), q + NativeParameterTestDPBounds(3u, dp)}));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(2u, Real(1)),
            EffectiveScalarMultivariateFunction::constant(2u, Real(0))});
        const StepSizeType start(0.5_x), h(0.125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            std::unique_ptr<IntegratorBase> local(prototype.clone());
            auto& solver = *local;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            if (physical_bounding)
                solver.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
            if (physical_section)
                solver.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest(field, mapping, suggest(h), start));
            ARIADNE_TESTING_REQUIRE(first.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(first.time_step() <= h);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            ARIADNE_TESTING_REQUIRE(first.has_affine_continuation());
            const auto original_leaves = first.parameter_partition()->subdomains();
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(result->affine_continuation()->strategy, strategy);
                const auto& next = result->affine_continuation()->state;
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                ARIADNE_TESTING_EXPECT_EQUAL(next.physical_mapping().domain(), chart);
                const auto middle = result->initial_time() + hlf(result->time_step());
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const Vector<NativeParameterTestDPBounds> sample{u, v};
                        const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
                        const Vector<NativeParameterTestDPBounds> exact{u + v + NativeParameterTestDPBounds(2u, dp) + elapsed, v + NativeParameterTestDPBounds(3u, dp)};
                        const auto value = result->evolve_model()(sample);
                        const auto carried = next.normalised_mapping()(sample);
                        const auto retained = next.physical_mapping()(sample);
                        for (SizeType j = 0u; j != 2u; ++j) {
                            NativeParameterTestDPBounds reconstructed(next.centre()[j]);
                            for (SizeType k = 0u; k != 2u; ++k)
                                reconstructed += NativeParameterTestDPBounds(next.linear_map()[j][k]) * carried[k];
                            ARIADNE_TESTING_PROVE(refines(exact[j], value[j]));
                            ARIADNE_TESTING_PROVE(refines(exact[j], retained[j]));
                            ARIADNE_TESTING_PROVE(refines(exact[j], reconstructed));
                        }
                        ARIADNE_TESTING_PROVE(refines(value[1u], exact[1u]));
                        for (const auto& section : sections) {
                            const auto at_middle = section(sample);
                            ARIADNE_TESTING_PROVE(refines(u + v + NativeParameterTestDPBounds(2u, dp) + NativeParameterTestDPBounds(middle - start, dp), at_middle[0u]));
                            ARIADNE_TESTING_PROVE(refines(at_middle[1u], exact[1u]));
                            ARIADNE_TESTING_PROVE(refines(exact[1u], at_middle[1u]));
                        }
                    }
                }
            }
            // The same prescribed step succeeds with a generous physical
            // bound above, but must reject a bound that excludes its drift.
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step(ValidatedIntegrationRequest(field, first, h, first.evolve())));
            const auto unchanged = first.parameter_partition()->subdomains();
            ARIADNE_TESTING_EXPECT_EQUAL(unchanged.size(), original_leaves.size());
            for (SizeType j = 0u; j != unchanged.size(); ++j)
                ARIADNE_TESTING_EXPECT_EQUAL(unchanged[j], original_leaves[j]);
        }
    }

    //! \brief Physical composition targets are certified in the prepared
    //! affine completion, including exact stationary-row restoration.
    void check_prepared_affine_interval_composition_budget(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const auto coordinates = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const auto p = coordinates.get(0u), q = coordinates.get(1u);
        auto polynomial = NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), q + NativeParameterTestDPBounds(3u, dp)});
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        polynomial.model(0u).set_error(NativeParameterTestDPModel::ErrorType(radius));
        const ValidatedVectorMultivariateFunctionPatch mapping(polynomial);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(2u, Real(1)),
            EffectiveScalarMultivariateFunction::constant(2u, Real(0))});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const FloatDP reach_budget(0.0009765625_x, dp), endpoint_budget(0.00048828125_x, dp);
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            for (bool control_reach : {false, true}) {
                for (bool control_endpoint : {false, true}) {
                    if (!control_reach && !control_endpoint) continue;
                    std::unique_ptr<IntegratorBase> local(prototype.clone());
                    auto& solver = *local;
                    solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
                    NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                    const auto baseline = solver.local_accuracy_settings();
                    ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                    const CoordinatedAccuracyConfiguration settings{
                        {control_reach ? std::optional(std::vector<FloatDP>{reach_budget, zero}) : std::nullopt,
                         control_endpoint ? std::optional(std::vector<FloatDP>{endpoint_budget, zero}) : std::nullopt},
                        0u, false, std::nullopt,
                        CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp), 0u, false, std::nullopt, false}};
                    CoordinatedAccuracyController controller(settings);
                    const auto check_step = [&](const ValidatedIntegrationStep& step) {
                        const auto& report = controller.last_attempt();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                        const auto& next = step.affine_continuation()->state;
                        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                        ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                        ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                        ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                        const auto& physical = *report.affine_record;
                        ARIADNE_TESTING_EXPECT_EQUAL(physical.reaches.size(),
                            control_reach ? step.reach_models().size() : SizeType(0u));
                        ARIADNE_TESTING_EXPECT_EQUAL(physical.endpoint.has_value(), control_endpoint);
                        const auto check = [&](const auto& record, const FloatDP& budget) {
                            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                            ARIADNE_TESTING_REQUIRE(record.composition.physical_total_error.size() == 2u);
                            ARIADNE_TESTING_PROVE(record.composition.physical_total_error[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.composition.physical_total_error[1u], zero);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[1u], zero);
                        };
                        for (const auto& record : physical.reaches) check(record, reach_budget);
                        if (physical.endpoint) check(*physical.endpoint, endpoint_budget);
                        const auto middle = step.initial_time() + hlf(h);
                        const auto sections = step.reach_sections(middle);
                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                        for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                            for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                                const Vector<NativeParameterTestDPBounds> sample{u, v};
                                const auto check_map = [&](const auto& map, const StepSizeType& time) {
                                    const auto actual = map(sample);
                                    const auto nominal = u + v + NativeParameterTestDPBounds(2u, dp) + NativeParameterTestDPBounds(time - start, dp);
                                    const auto stationary = v + NativeParameterTestDPBounds(3u, dp);
                                    ARIADNE_TESTING_PROVE(refines(nominal - NativeParameterTestDPBounds(radius), actual[0u]));
                                    ARIADNE_TESTING_PROVE(refines(nominal + NativeParameterTestDPBounds(radius), actual[0u]));
                                    ARIADNE_TESTING_PROVE(refines(actual[1u], stationary));
                                    ARIADNE_TESTING_PROVE(refines(stationary, actual[1u]));
                                };
                                check_map(step.evolve_model(), step.final_time());
                                check_map(next.physical_mapping(), step.final_time());
                                for (const auto& section : sections) check_map(section, middle);
                            }
                        }
                        ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                    };
                    const auto first = controller.step(solver, ValidatedIntegrationRequest(field, mapping, suggest(h), start));
                    check_step(first);
                    const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, h, bound));
                    check_step(second);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    // An impossible physical bound still prevents acceptance
                    // after successful composition, without changing history.
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        controller.step(solver, ValidatedIntegrationRequest(field, first, h, first.evolve())));
                    ARIADNE_TESTING_PROVE(!controller.last_attempt().accepted);
                }
            }
        }
    }

    void test_prepared_affine_interval_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_affine_interval_composition_budget(solver);
    }

    void test_prepared_affine_autonomous_equation() {
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_affine_autonomous_equation(solver);
    }

    //! \brief Original physical Procedure uses the same prepared acceptance and completion.
    void test_prepared_original_affine_series() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-6), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(5u), MinimumTemporalOrder(5u), MaximumSpacialOrder(5u), MaximumTemporalOrder(5u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        for (bool physical : {false, true}) {
            for (bool section : {false, true})
                check_prepared_affine_autonomous_equation(solver, physical, section);
        }

        // Nonconstant Procedure and nonzero temporal truncation: prove
        // actual solution inclusion over two steps, not just a zero defect.
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        for (bool timed : {false, true}) {
            const auto x = EffectiveScalarMultivariateFunction::coordinate(timed ? 2u : 1u, 0u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
            solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(timed
                ? ValidatedIntegrationRequest(field, chart, start, h, ExactBoxType(0u), bound)
                : ValidatedIntegrationRequest(field, chart, h, bound, start));
            const auto next = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            for (const auto* result : {&first, &next}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result->has_explicit_time(), timed);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(result->final_time() - start, dp)),
                        result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                    for (const auto& section : sections)
                        ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(middle - start, dp)),
                            section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                }
            }
        }
    }

    //! \brief Affine hybrid proposals and original Procedure fallback use common slots.
    void test_prepared_original_affine_hybrid() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction linear_field(EffectiveVectorMultivariateFunction{x});
        const ValidatedVectorMultivariateFunction nonlinear_field(EffectiveVectorMultivariateFunction{sqr(x)});
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const StepSizeType requested(0.125_x);
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(linear_field, narrow, suggest(requested)));
        const auto mapping = ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel::identity(narrow, sweeper));
        const auto make_solver = [&](double tolerance, DegreeType series_order, GradedTaylorSeriesCandidate construction) {
            GradedTaylorSeriesIntegrator solver(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumSpacialOrder(series_order), MinimumTemporalOrder(series_order),
                MaximumSpacialOrder(series_order), MaximumTemporalOrder(series_order));
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
            solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
            solver.set_candidate_construction(construction);
            solver.set_gronwall_residual_evaluation_degree(8u);
            return solver;
        };
        for (auto construction : {GradedTaylorSeriesCandidate::DIRECT,
                                  GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                  GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
            // Use an identity affine frame to isolate the actual two proof
            // slots, then separate their tolerances at the same duration.
            auto probe = make_solver(1.0, 1u, construction);
            const auto A = Matrix<FloatDP>::identity(1u, dp);
            const auto context = std::make_shared<const AffineNumericalContext>(AffineNumericalContext{
                linear_field, Vector<FloatDP>(1u, FloatDP(0u, dp)), A, inverse(A), probe.function_factory()});
            const PreparedNumericalStep prepared(fixed, narrow, std::nullopt, mapping,
                nullptr, nullptr, nullptr, context);
            auto producer = NumericalProducerTestAccess::producer(probe);
            ARIADNE_TESTING_EXPECT_EQUAL(producer->candidate_count(), 2u);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt));
            const auto gronwall = producer->generate(prepared.fixed(fixed), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(gronwall != nullptr);
            const auto gp = producer->certify(*gronwall, narrow);
            ARIADNE_TESTING_REQUIRE(gp.has_value());
            const NativeProposalFeedback feedback{true, NativeParameterProofStatus::AboveTolerance, gp->errors};
            const auto series = producer->generate(prepared.fixed(fixed), 1u, feedback);
            ARIADNE_TESTING_REQUIRE(series != nullptr);
            const auto sp = producer->certify(*series, narrow);
            ARIADNE_TESTING_REQUIRE(sp.has_value());
            const auto ge = max(gp->errors.reach[0u][0u], gp->errors.endpoint[0u]);
            const auto se = max(sp->errors.reach[0u][0u], sp->errors.endpoint[0u]);
            ARIADNE_TESTING_REQUIRE(se < ge);
            auto fallback = make_solver((se.get_d() + ge.get_d()) / 2.0, 1u, construction);
            NumericalProducerTestAccess::enable(fallback, 0u, ParameterPartitionPolicy::STATIC);
            const auto accepted = NumericalProducerTestAccess::accept_prepared(fallback, prepared);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), requested);
            ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->maximum_depth(), 0u);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(1u, dp), NativeParameterTestDPBounds(1.0078125_x, dp), NativeParameterTestDPBounds(1.015625_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(requested, dp)),
                    accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }

            // Public continuation with nonzero translation, nonlinear
            // proposal and exact prescribed durations. The proof field is
            // the true local equation regardless of materialization order.
            auto solver = make_solver(1e-4, 5u, construction);
            const ExactBoxType chart{{0.125_x, 0.25_x}};
            const UpperBoxType bound{{0, 2}};
            const StepSizeType start(0.5_x), h(0.03125_x);
            for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                solver.set_affine_preconditioning(strategy, ExactDouble(1e-4));
                NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
                for (auto bounding : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                    solver.set_affine_bounding_coordinates(bounding);
                    for (auto endpoint : {AffineEndpointEvaluation::NATIVE_ENDPOINT,
                                          AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION}) {
                        solver.set_affine_endpoint_evaluation(endpoint);
                        const auto first = solver.step(ValidatedIntegrationRequest(nonlinear_field, chart, h, bound, start));
                        const auto next = solver.step(ValidatedIntegrationRequest(nonlinear_field, first, h, bound));
                        for (const auto* result : {&first, &next}) {
                            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                            const auto middle = result->initial_time() + hlf(h);
                            const auto sections = result->reach_sections(middle);
                            ARIADNE_TESTING_REQUIRE(!sections.empty());
                            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                                const auto exact = [&](const StepSizeType& time) {
                                    return sample / (NativeParameterTestDPBounds(1u, dp) - sample * NativeParameterTestDPBounds(time - start, dp));
                                };
                                ARIADNE_TESTING_PROVE(refines(exact(result->final_time()),
                                    result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                                for (const auto& section : sections)
                                    ARIADNE_TESTING_PROVE(refines(exact(middle), section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                            }
                        }
                    }
                }
            }
        }
    }

    //! \brief Physical and explicit native bounding share the common fixed proposal loop.
    void test_prepared_affine_bounding_coordinates() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        check_prepared_affine_autonomous_equation(classical, true);

        // A genuine fixed-duration Lipschitz limit rejects the maximum
        // before generation. The same common halving rule is used for
        // physical and native bound preparation, including timed fields.
        const ExactBoxType initial{{0.125_x, 0.25_x}}, parameters(0u);
        const UpperBoxType bound{{0, 2}};
        const StepSizeType start(0.5_x), h(0.125_x), accepted(0.0625_x);
        const EulerBounder limited(LipschitzTolerance(0.09375_x), DEFAULT_MINIMUM_STEP_SIZE);
        for (bool timed : {false, true}) {
            const auto x = EffectiveScalarMultivariateFunction::coordinate(timed ? 2u : 1u, 0u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
            for (auto mode : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                if (timed && mode == AffineBoundingCoordinates::PHYSICAL) continue;
                std::unique_ptr<TaylorSeriesIntegrator> solver(classical.clone());
                solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                solver->set_affine_bounding_coordinates(mode);
                solver->set_affine_bounder(limited);
                NumericalProducerTestAccess::enable(*solver, 0u, ParameterPartitionPolicy::STATIC);
                const auto fixed = timed
                    ? ValidatedIntegrationRequest(field, initial, start, h, parameters, bound)
                    : ValidatedIntegrationRequest(field, initial, h, bound, start);
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver->step(fixed));
                const auto adaptive = timed
                    ? ValidatedIntegrationRequest(field, initial, start, suggest(h), parameters)
                    : ValidatedIntegrationRequest(field, initial, suggest(h), start);
                AffineStepProfile profile;
                const auto result = [&] {
                    const ScopedAffineStepProfile scope(&profile);
                    return solver->step(adaptive);
                }();
                const auto count = [&](AffineProfileEvent event) {
                    return profile.events[static_cast<std::size_t>(event)];
                };
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(result.has_explicit_time(), timed);
                ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), initial);
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), initial);
                ARIADNE_TESTING_PROVE(count(AffineProfileEvent::EulerFixedLipschitzRejected) > 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::EulerAdaptiveCalls), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringAscentAttempt), 0u);
                const auto sections = result.reach_sections(start + hlf(accepted));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(accepted, dp)),
                        result.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                    for (const auto& section : sections)
                        ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(hlf(accepted), dp)),
                            section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                }
            }
        }
    }

    //! \brief Physical reconstruction before endpoint section and carried composition.
    void test_prepared_affine_interval_physical_section() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        for (bool physical_bounding : {false, true})
            check_prepared_affine_autonomous_equation(classical, physical_bounding, true);

        // A non-polynomial exact solution requires an actual native
        // correction; check the carried section rather than only the
        // zero-defect constant-drift case above.
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType h(0.0625_x), start(0.5_x);
        const UpperBoxType bound{{0, 2}};
        classical.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
        classical.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        NumericalProducerTestAccess::enable(classical, 0u, ParameterPartitionPolicy::STATIC);
        const auto first = classical.step(ValidatedIntegrationRequest(field, chart, h, bound, start));
        const auto next = classical.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* result : {&first, &next}) {
            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
            const auto middle = result->initial_time() + hlf(h);
            const auto sections = result->reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.1875_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(result->final_time() - start, dp)),
                    result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                for (const auto& section : sections)
                    ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(middle - start, dp)),
                        section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }
        }
        // Preserve the single-flow and autonomous capability boundaries.
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        posterior.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
        posterior.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        NumericalProducerTestAccess::enable(posterior, 0u, ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            posterior.step(ValidatedIntegrationRequest(field, chart, suggest(h), start)));
        const auto xt = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{xt});
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            classical.step(ValidatedIntegrationRequest(timed, chart, start, suggest(h), ExactBoxType(0u))));
    }

    void test_prepared_affine_self_bounding_autonomous() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(2u));
        // Self-bounding must remain native under the common affine policy.
        solver.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
        check_prepared_affine_autonomous_equation(solver);
    }

    //! \brief Affine symbolic continuation retains the joint physical remainder.
    void check_prepared_affine_symbolic_equation(const IntegratorBase& prototype) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        // A non-axis-aligned Jacobian gives QR an actual rotated frame.
        const NativeParameterTestDPModel polynomial({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)});
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState initial(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{one, one});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            std::unique_ptr<IntegratorBase> local(prototype.clone());
            auto& solver = *local;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
            ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            const auto leaves = first.parameter_partition()->subdomains();
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(result->affine_continuation()->strategy, strategy);
                const auto* symbolic = result->symbolic_continuation();
                ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), result->initial_time());
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result->time_step());
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
                const auto& next = result->affine_continuation()->state;
                ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(next.symbolic_mapping()->physical_policy.max_generators, policy.max_generators);
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                if (strategy == AffinePreconditioningStrategy::QR) {
                    ARIADNE_TESTING_PROVE(abs(next.linear_map()[1u][0u]) > FloatDP(0.25_x, dp));
                }
                // Observe the next local remainder back in physical
                // coordinates, without boxing away its shared directions.
                const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
                ARIADNE_TESTING_PROVE(next_physical.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = symbolic->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                const auto check_branch = [&](const SymbolicTaylorState& branch, const NativeParameterTestDPBounds& elapsed) {
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                    for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                        for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                            const Vector<NativeParameterTestDPBounds> sample{u, v};
                            const Vector<NativeParameterTestDPBounds> exact{u + v + NativeParameterTestDPBounds(2u, dp) + elapsed, u - v + NativeParameterTestDPBounds(3u, dp) + elapsed};
                            const auto value = branch(sample);
                            for (SizeType j = 0u; j != 2u; ++j) {
                                ARIADNE_TESTING_PROVE(refines(exact[j] - NativeParameterTestDPBounds(radius), value[j]));
                                ARIADNE_TESTING_PROVE(refines(exact[j] + NativeParameterTestDPBounds(radius), value[j]));
                            }
                        }
                    }
                };
                check_branch(symbolic->evolve_model(), NativeParameterTestDPBounds(result->final_time() - start, dp));
                for (const auto& section : sections)
                    check_branch(section, NativeParameterTestDPBounds(middle - start, dp));
                const auto retained = next.physical_mapping()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0u, dp)});
                const auto carried = next_physical(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0u, dp)});
                const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
                for (SizeType j = 0u; j != 2u; ++j) {
                    const NativeParameterTestDPBounds exact = NativeParameterTestDPBounds(2u + j, dp) + elapsed;
                    const NativeParameterTestDPBounds reconstructed = NativeParameterTestDPBounds(next.centre()[j]) + carried[j];
                    ARIADNE_TESTING_PROVE(refines(exact - NativeParameterTestDPBounds(radius), retained[j]));
                    ARIADNE_TESTING_PROVE(refines(exact + NativeParameterTestDPBounds(radius), retained[j]));
                    ARIADNE_TESTING_PROVE(refines(exact - NativeParameterTestDPBounds(radius), reconstructed));
                    ARIADNE_TESTING_PROVE(refines(exact + NativeParameterTestDPBounds(radius), reconstructed));
                }
            }
            const auto second_leaves = second.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(second_leaves.size() == leaves.size());
            for (SizeType i = 0u; i != leaves.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(second_leaves[i], leaves[i]);
        }
    }

    //! \brief Physical symbolic budgets with and without stationary rows.
    void check_prepared_affine_symbolic_composition_budget(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const auto coordinates = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const auto p = coordinates.get(0u), q = coordinates.get(1u);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(64u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)}),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const FloatDP reach_budget(0.0009765625_x, dp), endpoint_budget(0.00048828125_x, dp);
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const Vector<FloatDP> sum{FloatDP(1u, dp), FloatDP(1u, dp)};
        for (bool stationary : {false, true}) {
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
                EffectiveScalarMultivariateFunction::constant(2u, Real(1)),
                EffectiveScalarMultivariateFunction::constant(2u, Real(stationary ? 0 : 1))});
            for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                for (bool control_reach : {false, true}) {
                    for (bool control_endpoint : {false, true}) {
                        if (!control_reach && !control_endpoint) continue;
                        std::unique_ptr<IntegratorBase> local(prototype.clone());
                        auto& solver = *local;
                        solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
                        solver.set_remainder_policy(policy);
                        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                        const auto baseline = solver.local_accuracy_settings();
                        ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                        const CoordinatedAccuracyConfiguration settings{
                            {control_reach ? std::optional(std::vector<FloatDP>{reach_budget, stationary ? zero : reach_budget}) : std::nullopt,
                             control_endpoint ? std::optional(std::vector<FloatDP>{endpoint_budget, stationary ? zero : endpoint_budget}) : std::nullopt},
                            0u, false, std::nullopt,
                            CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp), 0u, false, std::nullopt, false}};
                        CoordinatedAccuracyController controller(settings);
                        const auto check_step = [&](const ValidatedIntegrationStep& step) {
                            const auto& report = controller.last_attempt();
                            ARIADNE_TESTING_PROVE(report.accepted);
                            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                            ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                            const auto& next = step.affine_continuation()->state;
                            ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                            ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
                            ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                            ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                            ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                            const auto& physical = *report.affine_record;
                            ARIADNE_TESTING_EXPECT_EQUAL(physical.reaches.size(),
                                control_reach ? step.reach_models().size() : SizeType(0u));
                            ARIADNE_TESTING_EXPECT_EQUAL(physical.endpoint.has_value(), control_endpoint);
                            const auto check_record = [&](const auto& record, const FloatDP& budget) {
                                ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                                ARIADNE_TESTING_REQUIRE(record.composition.physical_total_error.size() == 2u);
                                ARIADNE_TESTING_PROVE(record.composition.physical_total_error[0u] <= budget);
                                ARIADNE_TESTING_PROVE(record.composition.physical_total_error[1u] <= (stationary ? zero : budget));
                                if (stationary)
                                    ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_scoped_correction[1u], zero);
                            };
                            for (const auto& record : physical.reaches) check_record(record, reach_budget);
                            if (physical.endpoint) check_record(*physical.endpoint, endpoint_budget);
                            const auto* symbolic = step.symbolic_continuation();
                            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
                            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
                            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
                            const auto check_branch = [&](const SymbolicTaylorState& branch, const StepSizeType& time) {
                                const auto& remainder = branch.symbolic_remainder();
                                ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < reach_budget);
                                ARIADNE_TESTING_PROVE(remainder.support(sum).raw() >= FloatDP(0.0625_x, dp));
                                ARIADNE_TESTING_PROVE(branch.properties().supports_graded_threshold_trials());
                                const NativeParameterTestDPBounds elapsed(time - start, dp);
                                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                                    for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                                        const Vector<NativeParameterTestDPBounds> sample{u, v};
                                        const Vector<NativeParameterTestDPBounds> exact{u + v + NativeParameterTestDPBounds(2u, dp) + elapsed,
                                            u - v + NativeParameterTestDPBounds(3u, dp) + (stationary ? NativeParameterTestDPBounds(zero) : elapsed)};
                                        const auto actual = branch(sample);
                                        for (SizeType i = 0u; i != 2u; ++i) {
                                            ARIADNE_TESTING_PROVE(refines(exact[i] - NativeParameterTestDPBounds(radius), actual[i]));
                                            ARIADNE_TESTING_PROVE(refines(exact[i] + NativeParameterTestDPBounds(radius), actual[i]));
                                        }
                                    }
                                }
                            };
                            check_branch(symbolic->evolve_model(), step.final_time());
                            const auto middle = step.initial_time() + hlf(h);
                            const auto sections = symbolic->reach_sections(middle);
                            ARIADNE_TESTING_REQUIRE(!sections.empty());
                            for (const auto& section : sections) check_branch(section, middle);
                            const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
                            ARIADNE_TESTING_PROVE(next_physical.symbolic_remainder().support(difference).raw() < reach_budget);
                            ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error == baseline->step_maximum_error);
                        };
                        const auto first = controller.step(solver, ValidatedIntegrationRequest(field, initial, h, bound, start));
                        check_step(first);
                        const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, h, bound));
                        check_step(second);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                    }
                }
            }
        }
    }

    void test_prepared_affine_symbolic_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_affine_symbolic_composition_budget(solver);
    }

    //! \brief All seven methods use the same physical composition certificates.
    //! \details Both orientations and all three target selections; the
    //! symbolic fixture exercises moving and stationary physical rows.
    void test_common_producer_affine_composition_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& solver) {
            check_prepared_affine_interval_composition_budget(solver);
            check_prepared_affine_symbolic_composition_budget(solver);
        });
    }

    //! \brief Original Procedure uses the same coordinated physical composition certificates.
    void test_prepared_original_affine_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(3u), MaximumTemporalOrder(4u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        check_prepared_affine_interval_composition_budget(solver);
        check_prepared_affine_symbolic_composition_budget(solver);
        solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        for (auto construction : {GradedTaylorSeriesCandidate::DIRECT,
                                  GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                  GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
            solver.set_candidate_construction(construction);
            check_prepared_affine_interval_composition_budget(solver);
            check_prepared_affine_symbolic_composition_budget(solver);
        }
    }

    //! \brief Transfer only compatible native history, or a scalar tolerance across rotations.
    void check_prepared_affine_prediction(bool composition_targets) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.125_x), start(0.5_x);
        const FloatDP zero(0u, dp), threshold(0.00000095367431640625_x, dp);
        const FloatDP budget(0.0009765625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(16u);
        const auto initial = SymbolicTaylorState::identity(chart, carried, policy);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried));
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, Real(1));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        for (bool joint : {false, true}) {
            for (bool scalar_only : {false, true}) {
                const auto strategy = scalar_only ? AffinePreconditioningStrategy::QR
                                                  : AffinePreconditioningStrategy::TRANSLATE;
                const ValidatedVectorMultivariateFunction field(scalar_only
                    ? EffectiveVectorMultivariateFunction{-x, x}
                    : EffectiveVectorMultivariateFunction{one, one});
                TaylorSeriesIntegrator solver(StepMaximumError(1e-8), carried,
                    DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
                solver.set_affine_preconditioning(strategy, ExactDouble(1e-5));
                if (joint) solver.set_remainder_policy(policy);
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.step_maximum_error();
                CoordinatedAccuracyConfiguration settings{
                    composition_targets
                        ? CoordinatedAccuracyTargets{std::vector<FloatDP>(2u, budget), std::vector<FloatDP>(2u, budget)}
                        : CoordinatedAccuracyTargets{},
                    2u, composition_targets, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{FloatDP(ExactDouble(1e-6), dp), 2u, true}};
                settings.predict_compatible_affine = !scalar_only;
                settings.predict_affine_scalar = scalar_only;
                CoordinatedAccuracyController controller(settings);
                const auto check_step = [&](const ValidatedIntegrationStep& step,
                                            const CoordinatedAccuracyController& active) {
                    const auto& report = active.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                    ARIADNE_TESTING_REQUIRE(step.parameter_partition());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.symbolic_continuation() != nullptr, joint);
                    ARIADNE_TESTING_REQUIRE(report.affine_input_frame && report.local);
                    ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.affine_record.has_value(), composition_targets);
                    ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 2u);
                    ARIADNE_TESTING_REQUIRE(!report.local->reaches.empty());
                    const auto check_local = [&](const auto& radii) {
                        ARIADNE_TESTING_REQUIRE(radii.size() == 2u);
                        for (const auto& radius : radii)
                            ARIADNE_TESTING_PROVE(radius <= settings.local->maximum_error);
                    };
                    check_local(report.local->endpoint);
                    for (const auto& reach : report.local->reaches) check_local(reach);
                    if (composition_targets) {
                        ARIADNE_TESTING_REQUIRE(report.affine_record->endpoint);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.affine_record->reaches.size(), step.reach_models().size());
                        const auto check_record = [&](const auto& record) {
                            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                            for (const auto& radius : record.composition.physical_total_error)
                                ARIADNE_TESTING_PROVE(radius <= budget);
                        };
                        check_record(*report.affine_record->endpoint);
                        for (const auto& reach : report.affine_record->reaches) check_record(reach);
                    }
                    const auto check_map = [&](const auto& map, const StepSizeType& instant) {
                        const Vector<NativeParameterTestDPBounds> sample{NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(zero)};
                        const NativeParameterTestDPBounds elapsed(instant - start, dp);
                        const NativeParameterTestDPBounds decay = NativeParameterTestDPBounds(0.125_x, dp) * exp(-elapsed);
                        const auto value = map(sample);
                        ARIADNE_TESTING_PROVE(refines(scalar_only ? decay : sample[0u] + elapsed, value[0u]));
                        ARIADNE_TESTING_PROVE(refines(scalar_only ? sample[0u] - decay : elapsed, value[1u]));
                    };
                    check_map(step.evolve_model(), step.final_time());
                    const auto middle = step.initial_time() + hlf(step.time_step());
                    const auto sections = step.reach_sections(middle);
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const auto& section : sections) check_map(section, middle);
                    ARIADNE_TESTING_EXPECT_EQUAL(solver.step_maximum_error(), baseline);
                };
                const auto first = controller.step(solver, joint
                    ? ValidatedIntegrationRequest(field, initial, suggest(h), start)
                    : ValidatedIntegrationRequest(field, mapping, suggest(h), start));
                check_step(first, controller);
                const auto& first_report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(!first_report.reused_affine_prediction && !first_report.reused_affine_scalar);
                const auto outgoing = AffinePredictionFrame::from(strategy, first.affine_continuation()->state);
                ARIADNE_TESTING_PROVE(first_report.affine_input_frame->same_context(outgoing));
                ARIADNE_TESTING_EXPECT_EQUAL(first_report.affine_input_frame->compatible(outgoing), !scalar_only);
                ARIADNE_TESTING_EXPECT_EQUAL(first_report.published_affine_prediction, !scalar_only);
                ARIADNE_TESTING_EXPECT_EQUAL(first_report.published_affine_scalar, scalar_only);
                ARIADNE_TESTING_REQUIRE(controller.local_suggestion());
                const auto prior = *controller.local_suggestion();
                ARIADNE_TESTING_REQUIRE(prior.step_maximum_error);
                if (scalar_only) {
                    ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty() && controller.suggestions().endpoint.empty());
                    ARIADNE_TESTING_PROVE(!prior.absolute_sweep_threshold && !prior.ordinary_sweep_budget);
                } else {
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(),
                        composition_targets ? SizeType(2u) : SizeType(0u));
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(),
                        composition_targets ? SizeType(2u) : SizeType(0u));
                    ARIADNE_TESTING_REQUIRE(prior.absolute_sweep_threshold);
                }
                auto fork = controller;
                const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
                check_step(second, controller);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                const auto& second_report = controller.last_attempt();
                ARIADNE_TESTING_EXPECT_EQUAL(second_report.reused_affine_prediction, !scalar_only);
                ARIADNE_TESTING_EXPECT_EQUAL(second_report.reused_affine_scalar, scalar_only);
                ARIADNE_TESTING_PROVE(second_report.affine_input_frame->compatible(outgoing));
                ARIADNE_TESTING_PROVE(second_report.rejected_steps.empty());
                ARIADNE_TESTING_PROVE(second_report.local->proposal.step_maximum_error == prior.step_maximum_error);
                // Equal clock and physical map do not establish frame identity.
                const auto restarted = fork.step(solver, joint
                    ? ValidatedIntegrationRequest(field, first.symbolic_continuation()->evolve_model(), suggest(h), first.final_time())
                    : ValidatedIntegrationRequest(field, first.evolve_model(), suggest(h), first.final_time()));
                check_step(restarted, fork);
                ARIADNE_TESTING_PROVE(!fork.last_attempt().reused_affine_prediction && !fork.last_attempt().reused_affine_scalar);
                ARIADNE_TESTING_EXPECT_EQUAL(restarted.initial_time(), first.final_time());
                controller.reset_history();
                ARIADNE_TESTING_PROVE(!controller.local_suggestion());
                ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty() && controller.suggestions().endpoint.empty());
            }
        }
    }

    void test_prepared_affine_prediction() {
        check_prepared_affine_prediction(true);
    }

    //! \brief The same frame-history contract without composition targets.
    void test_prepared_affine_local_prediction() {
        check_prepared_affine_prediction(false);
    }

    void test_prepared_affine_symbolic_equation() {
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_affine_symbolic_equation(solver);
    }

    //! \brief Original Procedure numerical evidence composes with the same symbolic policy.
    void test_prepared_original_affine_symbolic() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(3u), MaximumTemporalOrder(4u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        for (auto bounding : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
            solver.set_affine_bounding_coordinates(bounding);
            solver.set_correction(GradedTaylorSeriesCorrection::SERIES);
            solver.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
            check_prepared_affine_symbolic_equation(solver);
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
            for (auto construction : {GradedTaylorSeriesCandidate::DIRECT,
                                      GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                      GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
                solver.set_candidate_construction(construction);
                check_prepared_affine_symbolic_equation(solver);
            }
        }
    }

    //! \brief Physical endpoint section uses joint symbolic correction and common completion.
    void test_prepared_symbolic_physical_section() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        classical.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        for (auto bounding : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
            classical.set_affine_bounding_coordinates(bounding);
            check_prepared_affine_symbolic_equation(classical);
        }
        GradedTaylorSeriesIntegrator graded(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(5u), MaximumSpacialOrder(3u), MaximumTemporalOrder(5u));
        graded.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        graded.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        check_prepared_affine_symbolic_equation(graded);
        graded.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        graded.set_candidate_construction(GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH);
        graded.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
        check_prepared_affine_symbolic_equation(graded);

        // A nonzero truncation remainder must survive the physical section,
        // along with inherited uncertainty, on both steps.
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const FloatDP zero(0u, dp), radius(0.00390625_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero),
                Matrix<FloatDP>(1u, 1u, radius), Vector<FloatDP>(1u, zero)), policy);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType start(0.5_x), h(0.0625_x);
        const UpperBoxType bound{{0, 2}};
        classical.set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
        classical.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
        classical.set_remainder_policy(policy);
        NumericalProducerTestAccess::enable(classical, 1u, ParameterPartitionPolicy::STATIC);
        const auto first = classical.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
        const auto second = classical.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* result : {&first, &second}) {
            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
            ARIADNE_TESTING_REQUIRE(result->symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            const auto& endpoint = result->symbolic_continuation()->evolve_model();
            ARIADNE_TESTING_EXPECT_EQUAL(endpoint.domain(), chart);
            const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                const auto actual = endpoint(Vector<NativeParameterTestDPBounds>{sample});
                ARIADNE_TESTING_PROVE(refines((sample - NativeParameterTestDPBounds(radius)) * exp(elapsed), actual[0u]));
                ARIADNE_TESTING_PROVE(refines((sample + NativeParameterTestDPBounds(radius)) * exp(elapsed), actual[0u]));
            }
        }
    }

    void test_prepared_affine_self_bounding_symbolic() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(2u));
        // Self-bounding must remain native under the common affine policy.
        solver.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
        check_prepared_affine_symbolic_equation(solver);
    }

    //! \brief Restore a stationary symbolic coordinate without decoupling its moving neighbour.
    void check_prepared_affine_symbolic_stationary_equation(const IntegratorBase& prototype) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const FloatDP centre(0.015625_x, dp), independent(0.00390625_x, dp);
        const SymbolicRemainderPolicy policy(64u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)}),
            SymbolicTaylorState::Remainder(Vector<FloatDP>{zero, centre},
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>{zero, independent}), policy);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{y, stationary});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const auto check_support = [&](const SymbolicTaylorState& state) {
            ARIADNE_TESTING_PROVE(state.symbolic_remainder().support(difference).raw() < radius);
            ARIADNE_TESTING_PROVE(state.symbolic_remainder().support(-difference).raw() < radius);
        };
        const auto check_branch = [&](const SymbolicTaylorState& branch, const NativeParameterTestDPBounds& elapsed) {
            ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(branch.remainder_policy().max_generators, policy.max_generators);
            check_support(branch);
            for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{u, v};
                    const auto value = branch(sample);
                    const auto before = initial(sample);
                    ARIADNE_TESTING_PROVE(refines(before[1u], value[1u]));
                    ARIADNE_TESTING_PROVE(refines(value[1u], before[1u]));
                    const NativeParameterTestDPBounds x0 = u + v + NativeParameterTestDPBounds(2u, dp);
                    const NativeParameterTestDPBounds y0 = u - v + NativeParameterTestDPBounds(3u, dp) + NativeParameterTestDPBounds(centre);
                    for (const NativeParameterTestDPBounds& sign : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                        for (const NativeParameterTestDPBounds& axis : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                            const NativeParameterTestDPBounds actual_y = y0 + sign * NativeParameterTestDPBounds(radius) + axis * NativeParameterTestDPBounds(independent);
                            const NativeParameterTestDPBounds actual_x = x0 + sign * NativeParameterTestDPBounds(radius) + elapsed * actual_y;
                            ARIADNE_TESTING_PROVE(refines(actual_x, value[0u]));
                            ARIADNE_TESTING_PROVE(refines(actual_y, value[1u]));
                        }
                    }
                }
            }
        };
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            std::unique_ptr<IntegratorBase> owned(prototype.clone());
            auto& solver = *owned;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto chosen = precondition_state(initial.polynomial_part(), solver.function_factory(), strategy);
            const PreconditionedState frame(chosen.centre(), chosen.linear_map(), initial);
            const auto preparation = PreparedSymbolicComposition::prepare_stationary_physical(frame, initial);
            ARIADNE_TESTING_PROVE(subset(frame.local_domain(), preparation.numerical_domain));
            ARIADNE_TESTING_PROVE(subset(symbolic_flow_domain(preparation.normalized), preparation.numerical_domain));
            const std::string orientation = strategy == AffinePreconditioningStrategy::QR ? "QR" : "TRANSLATE";
            const auto run = [&](const ValidatedIntegrationRequest& request, const char* stage) {
                try {
                    return solver.step(request);
                } catch (const FlowTimeStepException& failure) {
                    throw std::runtime_error(orientation + " stationary " + stage + ": " + failure.what());
                }
            };
            const auto first = run(ValidatedIntegrationRequest(field, initial, h, bound, start), "first step");
            ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            ARIADNE_TESTING_REQUIRE(first.has_affine_continuation());
            const auto& carried_frame = first.affine_continuation()->state;
            const auto continued = PreparedSymbolicComposition::prepare_stationary_physical(
                carried_frame, first.symbolic_continuation()->evolve_model());
            ARIADNE_TESTING_PROVE(subset(carried_frame.local_domain(), continued.numerical_domain));
            ARIADNE_TESTING_PROVE(subset(symbolic_flow_domain(continued.normalized), continued.numerical_domain));
            const auto second = run(ValidatedIntegrationRequest(field, first, h, bound), "second step");
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->symbolic_continuation() != nullptr);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                const auto* symbolic = result->symbolic_continuation();
                check_branch(symbolic->evolve_model(), NativeParameterTestDPBounds(result->final_time() - start, dp));
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = symbolic->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections)
                    check_branch(section, NativeParameterTestDPBounds(middle - start, dp));
                const auto& next = result->affine_continuation()->state;
                ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                check_support(next.symbolic_mapping()->local.linear_image(next.linear_map()));
                const Vector<NativeParameterTestDPBounds> sample{NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0u, dp)};
                const auto before = initial(sample);
                const auto retained = next.physical_mapping()(sample);
                ARIADNE_TESTING_PROVE(refines(before[1u], retained[1u]));
                ARIADNE_TESTING_PROVE(refines(retained[1u], before[1u]));
            }
            const auto leaves = first.parameter_partition()->subdomains();
            const auto next_leaves = second.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(next_leaves.size() == leaves.size());
            for (SizeType i = 0u; i != leaves.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(next_leaves[i], leaves[i]);
        }
    }

    void test_prepared_affine_symbolic_stationary_equation() {
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(3u));
        check_prepared_affine_symbolic_stationary_equation(solver);
    }

    void test_prepared_symbolic_stationary_physical_section() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        solver.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        check_prepared_affine_symbolic_stationary_equation(solver);
    }

    //! \brief Retain joint symbolic uncertainty with both kinds of affine timed coordinates.
    void check_prepared_affine_symbolic_timed_equations(const IntegratorBase& prototype,
                                                        bool check_conditioned = true) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType parameters{{-0.25_x, 0.25_x}};
        const auto timed_chart = product(chart, parameters);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto timed_coordinates = NativeParameterTestDPModel::identity(timed_chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const auto u = timed_coordinates.get(0u);
        const auto v = timed_coordinates.get(1u);
        const auto a0 = timed_coordinates.get(2u);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState::Remainder remainder(Vector<FloatDP>(2u, zero),
            Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero));
        const SymbolicTaylorState initial(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)}),
            remainder, policy);
        const SymbolicTaylorState timed_initial(NativeParameterTestDPModel({u + v + a0 + NativeParameterTestDPBounds(2u, dp), u - v + a0 + NativeParameterTestDPBounds(3u, dp)}),
            remainder, policy);
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameter_map(NativeParameterTestDPModel({p + q}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a, time + a});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        const auto check_result = [&](const ValidatedIntegrationStep& result,
            const ExactBoxType& original, const ExactBoxType& fixed, bool timed,
            const StepSizeType& expected_start, AffinePreconditioningStrategy strategy) {
            ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), expected_start);
            ARIADNE_TESTING_EXPECT_EQUAL(result.has_explicit_time(), timed);
            ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain(), fixed);
            ARIADNE_TESTING_REQUIRE(result.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(result.time_step() <= h);
            ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), original);
            ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), original);
            for (SizeType i = 0u; i != result.reach_models().size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(result.reach_parameter_domain(i), original);
            const auto* symbolic = result.symbolic_continuation();
            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), expected_start);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->has_explicit_time(), timed);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->constant_parameter_domain(), fixed);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), original);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
            ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_EQUAL(result.affine_continuation()->strategy, strategy);
            const auto& next = result.affine_continuation()->state;
            ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
            ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
            ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), original);
            ARIADNE_TESTING_EXPECT_EQUAL(next.symbolic_mapping()->physical_policy.max_generators, policy.max_generators);
            ARIADNE_TESTING_PROVE(symbolic->evolve_model().symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
            const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
            ARIADNE_TESTING_PROVE(next_physical.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
        };
        const auto check_fibre = [&](const ValidatedIntegrationStep& result,
            const StepSizeType& elapsed_before, const Vector<NativeParameterTestDPBounds>& sample,
            const Vector<NativeParameterTestDPBounds>& initial_value, const NativeParameterTestDPBounds& clock0, const NativeParameterTestDPBounds& fixed) {
            const auto exact = [&](SizeType j, const NativeParameterTestDPBounds& elapsed) {
                return initial_value[j] + (clock0 + fixed) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp);
            };
            const auto* symbolic = result.symbolic_continuation();
            const auto& next = result.affine_continuation()->state;
            const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
            const NativeParameterTestDPBounds elapsed(elapsed_before + result.time_step(), dp);
            const auto endpoint = symbolic->evolve_model()(sample);
            const auto ordinary = result.evolve_model()(sample);
            const auto retained = next.physical_mapping()(sample);
            const auto carried = next_physical(sample);
            for (SizeType j = 0u; j != 2u; ++j) {
                const auto lower = exact(j, elapsed) - NativeParameterTestDPBounds(radius);
                const auto upper = exact(j, elapsed) + NativeParameterTestDPBounds(radius);
                const auto reconstructed = NativeParameterTestDPBounds(next.centre()[j]) + carried[j];
                ARIADNE_TESTING_PROVE(refines(lower, endpoint[j]));
                ARIADNE_TESTING_PROVE(refines(upper, endpoint[j]));
                ARIADNE_TESTING_PROVE(refines(lower, ordinary[j]));
                ARIADNE_TESTING_PROVE(refines(upper, ordinary[j]));
                ARIADNE_TESTING_PROVE(refines(lower, retained[j]));
                ARIADNE_TESTING_PROVE(refines(upper, retained[j]));
                ARIADNE_TESTING_PROVE(refines(lower, reconstructed));
                ARIADNE_TESTING_PROVE(refines(upper, reconstructed));
            }
            const auto middle = result.initial_time() + hlf(result.time_step());
            const NativeParameterTestDPBounds middle_elapsed(elapsed_before + hlf(result.time_step()), dp);
            const auto sections = symbolic->reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section : sections) {
                ARIADNE_TESTING_PROVE(section.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto value = section(sample);
                for (SizeType j = 0u; j != 2u; ++j) {
                    ARIADNE_TESTING_PROVE(refines(exact(j, middle_elapsed) - NativeParameterTestDPBounds(radius), value[j]));
                    ARIADNE_TESTING_PROVE(refines(exact(j, middle_elapsed) + NativeParameterTestDPBounds(radius), value[j]));
                }
            }
        };
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            // Isolate each frame strategy, including its numerical configuration.
            std::unique_ptr<IntegratorBase> local(prototype.clone());
            auto& solver = *local;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest(field, timed_initial, start, h, parameters, bound));
            check_result(first, timed_chart, parameters, true, start, strategy);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            check_result(second, timed_chart, parameters, true, first.final_time(), strategy);
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            const auto check_geometry = [&](const ValidatedIntegrationStep& previous_step,
                                             const ValidatedIntegrationStep& continued_step) {
                const auto leaves = previous_step.parameter_partition()->subdomains();
                const auto continued = continued_step.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(continued.size() == leaves.size());
                for (SizeType i = 0u; i != leaves.size(); ++i)
                    ARIADNE_TESTING_EXPECT_EQUAL(continued[i], leaves[i]);
            };
            check_geometry(first, second);
            for (const NativeParameterTestDPBounds& r : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& t : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    for (const NativeParameterTestDPBounds& fixed : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const Vector<NativeParameterTestDPBounds> sample{r, t, fixed};
                        const Vector<NativeParameterTestDPBounds> value{r + t + fixed + NativeParameterTestDPBounds(2u, dp), r - t + fixed + NativeParameterTestDPBounds(3u, dp)};
                        check_fibre(first, StepSizeType(0u), sample, value, NativeParameterTestDPBounds(start, dp), fixed);
                        check_fibre(second, first.time_step(), sample, value, NativeParameterTestDPBounds(start, dp), fixed);
                    }
                }
            }
            if (!check_conditioned) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver.step(ValidatedIntegrationRequest::with_conditioning(
                        field, initial, clock, parameter_map, suggest(h))));
                continue;
            }
            const auto correlated_first = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, initial, clock, parameter_map, suggest(h)));
            check_result(correlated_first, chart, ExactBoxType(0u), false, StepSizeType(0u), strategy);
            const auto next_clock = correlated_first.endpoint_clock_map(clock);
            const auto correlated_second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, correlated_first, next_clock, parameter_map, suggest(h)));
            check_result(correlated_second, chart, ExactBoxType(0u), false, StepSizeType(0u), strategy);
            check_geometry(correlated_first, correlated_second);
            for (const NativeParameterTestDPBounds& r : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& t : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{r, t};
                    const Vector<NativeParameterTestDPBounds> value{r + t + NativeParameterTestDPBounds(2u, dp), r - t + NativeParameterTestDPBounds(3u, dp)};
                    check_fibre(correlated_first, StepSizeType(0u), sample, value, r + NativeParameterTestDPBounds(1u, dp), r + t);
                    check_fibre(correlated_second, correlated_first.time_step(), sample, value, r + NativeParameterTestDPBounds(1u, dp), r + t);
                    ARIADNE_TESTING_PROVE(refines(r + NativeParameterTestDPBounds(1u, dp) + NativeParameterTestDPBounds(correlated_first.time_step(), dp), next_clock(sample)));
                }
            }
        }
    }

    void test_prepared_affine_symbolic_timed_equations() {
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(3u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_classical() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_graded() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_original_affine_symbolic_timed() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        check_prepared_affine_symbolic_timed_equations(solver, false);
    }

    void test_prepared_affine_symbolic_timed_picard() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_graded_picard() {
        GradedTaylorPicardIntegrator solver(StepMaximumError(1e-8), Order(4u));
        solver.set_maximum_error_refinement_iterations(1u);
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_exponential() {
        ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    //! \brief Affine fixed parameters and correlated maps retain different time semantics.
    void test_prepared_affine_timed_equations() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType states{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType parameters{{-0.25_x, 0.25_x}};
        const auto timed_chart = product(states, parameters);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{-1, 5}, {-1, 5}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto timed_coordinates = NativeParameterTestDPModel::identity(timed_chart, sweeper);
        const auto correlated_coordinates = NativeParameterTestDPModel::identity(states, sweeper);
        const auto p = correlated_coordinates.get(0u);
        const auto q = correlated_coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({
            p + q + NativeParameterTestDPBounds(2u, dp), q + NativeParameterTestDPBounds(3u, dp)}));
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch correlated_parameters(NativeParameterTestDPModel({p + q}));
        const ValidatedVectorMultivariateFunctionPatch timed_mapping(NativeParameterTestDPModel({
            timed_coordinates.get(0u) + timed_coordinates.get(2u) + NativeParameterTestDPBounds(2u, dp),
            timed_coordinates.get(1u) + NativeParameterTestDPBounds(3u, dp)}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(4u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a, zero});

        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(3u));
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);

            const auto check_result = [&](const ValidatedIntegrationStep& result, const ExactBoxType& chart,
                const ExactBoxType& fixed, bool timed, const StepSizeType& expected_start,
                const StepSizeType& elapsed_before, const Vector<NativeParameterTestDPBounds>& sample,
                const NativeParameterTestDPBounds& x0, const NativeParameterTestDPBounds& y0, const NativeParameterTestDPBounds& clock0, const NativeParameterTestDPBounds& parameter) {
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), expected_start);
                ARIADNE_TESTING_EXPECT_EQUAL(result.has_explicit_time(), timed);
                ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain(), fixed);
                ARIADNE_TESTING_REQUIRE(result.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_REQUIRE(result.time_step() <= h);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(result.affine_continuation()->strategy, strategy);
                const auto& next = result.affine_continuation()->state;
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                const auto exact_x = [&](const NativeParameterTestDPBounds& elapsed) {
                    return x0 + (clock0 + parameter) * elapsed + hlf(sqr(elapsed));
                };
                const NativeParameterTestDPBounds end(elapsed_before + result.time_step(), dp);
                const auto value = result.evolve_model()(sample);
                const auto retained = next.physical_mapping()(sample);
                const auto carried = next.normalised_mapping()(sample);
                const Vector<NativeParameterTestDPBounds> exact{exact_x(end), y0};
                for (SizeType j = 0u; j != 2u; ++j) {
                    NativeParameterTestDPBounds reconstructed(next.centre()[j]);
                    for (SizeType k = 0u; k != 2u; ++k)
                        reconstructed += NativeParameterTestDPBounds(next.linear_map()[j][k]) * carried[k];
                    ARIADNE_TESTING_PROVE(refines(exact[j], value[j]));
                    ARIADNE_TESTING_PROVE(refines(exact[j], retained[j]));
                    ARIADNE_TESTING_PROVE(refines(exact[j], reconstructed));
                }
                ARIADNE_TESTING_PROVE(refines(value[1u], y0));
                for (SizeType slab = 0u; slab != result.reach_models().size(); ++slab)
                    ARIADNE_TESTING_EXPECT_EQUAL(result.reach_parameter_domain(slab), chart);
                const auto sections = result.reach_sections(expected_start + hlf(result.time_step()));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                const NativeParameterTestDPBounds middle(elapsed_before + hlf(result.time_step()), dp);
                for (const auto& section : sections) {
                    const auto v = section(sample);
                    ARIADNE_TESTING_PROVE(refines(exact_x(middle), v[0u]));
                    ARIADNE_TESTING_PROVE(refines(y0, v[1u]));
                    ARIADNE_TESTING_PROVE(refines(v[1u], y0));
                }
            };

            const auto first = solver.step(ValidatedIntegrationRequest(field, timed_mapping, start, suggest(h), parameters));
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            const auto correlated_first = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, mapping, clock, correlated_parameters, suggest(h)));
            const auto next_clock = correlated_first.endpoint_clock_map(clock);
            const auto correlated_second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, correlated_first, next_clock, correlated_parameters, suggest(h)));
            for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    for (const NativeParameterTestDPBounds& fixed : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const Vector<NativeParameterTestDPBounds> sample{u, v, fixed};
                        check_result(first, timed_chart, parameters, true, start, StepSizeType(0u),
                            sample, u + fixed + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), NativeParameterTestDPBounds(start, dp), fixed);
                        check_result(second, timed_chart, parameters, true, first.final_time(), first.time_step(),
                            sample, u + fixed + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), NativeParameterTestDPBounds(start, dp), fixed);
                    }
                    const Vector<NativeParameterTestDPBounds> sample{u, v};
                    check_result(correlated_first, states, ExactBoxType(0u), false, StepSizeType(0u), StepSizeType(0u),
                        sample, u + v + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), u + NativeParameterTestDPBounds(1u, dp), u + v);
                    check_result(correlated_second, states, ExactBoxType(0u), false, StepSizeType(0u), correlated_first.time_step(),
                        sample, u + v + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), u + NativeParameterTestDPBounds(1u, dp), u + v);
                    ARIADNE_TESTING_PROVE(refines(u + NativeParameterTestDPBounds(1u, dp) + NativeParameterTestDPBounds(correlated_first.time_step(), dp), next_clock(sample)));
                }
            }
        }
    }

    //! \brief Correlated clock and parameter maps share the original chart.
    void test_prepared_correlated_equation() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - q}));
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(NativeParameterTestDPModel({p + q}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a});

        const auto conditioning = join(clock, parameters);
        const auto native_parameters = cast_exact_box(UpperBoxType(conditioning.range()));
        const auto leaf = chart.split(0u).first;
        const auto observed = carried_conditioning_observation(conditioning, native_parameters, chart, leaf);
        ARIADNE_TESTING_PROVE(observed[0u] == ExactIntervalType(0.875_x, 1.0_x));
        ARIADNE_TESTING_PROVE(observed[1u] == ExactIntervalType(-0.375_x, 0.25_x));

        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&classical), static_cast<IntegratorBase*>(&graded),
                                      static_cast<IntegratorBase*>(&picard), static_cast<IntegratorBase*>(&graded_picard),
                                      static_cast<IntegratorBase*>(&posterior), static_cast<IntegratorBase*>(&exponential)}) {
            NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver->step(ValidatedIntegrationRequest::with_conditioning(
                field, mapping, clock, parameters, suggest(h)));
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            const auto next_clock = first.endpoint_clock_map(clock);
            const auto second = solver->step(ValidatedIntegrationRequest::with_conditioning(
                field, first, next_clock, parameters, suggest(h)));
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain().dimension(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                for (SizeType slab = 0u; slab != result->reach_models().size(); ++slab)
                    ARIADNE_TESTING_EXPECT_EQUAL(result->reach_parameter_domain(slab), chart);
                const auto sections = result->reach_sections(hlf(h));
                ARIADNE_TESTING_REQUIRE(sections.size() != 0u);
                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const auto exact = [&](const NativeParameterTestDPBounds& elapsed) {
                            return u - v + (NativeParameterTestDPBounds(1u, dp) + u + u + v) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp);
                        };
                        const StepSizeType offset = result == &first ? StepSizeType(0u) : h;
                        ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + h, dp)), result->evolve_model()(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                        for (const auto& section : sections)
                            ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + hlf(h), dp)), section(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                    }
                }
            }
        }
    }

    //! \brief Controlled external clock and parameter maps retain their original chart.
    void check_prepared_correlated_composition_budget(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> carried_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.00000095367431640625_x, dp));
        const auto coordinates = NativeParameterTestDPModel::identity(chart, carried_sweeper);
        const auto p = coordinates.get(0u), q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - q}));
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameters(NativeParameterTestDPModel({p + q}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a});
        const FloatDP budget(0.0009765625_x, dp);
        for (bool symbolic : {false, true}) {
            for (bool affine : {false, true}) {
                std::unique_ptr<IntegratorBase> local(prototype.clone());
                auto& solver = *local;
                if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(32u));
                if (affine) solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const CoordinatedAccuracyConfiguration settings{
                    {std::vector<FloatDP>{budget}, std::vector<FloatDP>{budget}}, 0u, false, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{FloatDP(0.000000059604644775390625_x, dp), 0u, false, std::nullopt, false}};
                CoordinatedAccuracyController controller(settings);
                const auto baseline = solver.local_accuracy_settings();
                ARIADNE_TESTING_REQUIRE(baseline && baseline->step_maximum_error);
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field, mapping, clock, parameters, suggest(h));
                const auto check = [&](const ValidatedIntegrationStep& result, const StepSizeType& offset) {
                    const auto& report = controller.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_REQUIRE(report.local.has_value());
                    ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 1u);
                    ARIADNE_TESTING_PROVE(report.local->endpoint[0u] <= settings.local->maximum_error);
                    ARIADNE_TESTING_REQUIRE(report.local->reaches.size() == result.reach_models().size());
                    for (const auto& radii : report.local->reaches) {
                        ARIADNE_TESTING_REQUIRE(radii.size() == 1u);
                        ARIADNE_TESTING_PROVE(radii[0u] <= settings.local->maximum_error);
                    }
                    ARIADNE_TESTING_PROVE(solver.local_accuracy_settings()->step_maximum_error ==
                                          baseline->step_maximum_error);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(!result.has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain().dimension(), 0u);
                    ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                    ARIADNE_TESTING_PROVE((result.symbolic_continuation() != nullptr) == symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.has_affine_continuation(), affine);
                    if (affine) {
                        ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                        const auto& record = *report.affine_record;
                        ARIADNE_TESTING_REQUIRE(record.endpoint.has_value());
                        ARIADNE_TESTING_PROVE(composition_certificate(*record.endpoint).complete());
                        ARIADNE_TESTING_PROVE(record.endpoint->composition.physical_total_error[0u] <= budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(record.reaches.size(), result.reach_models().size());
                        for (const auto& reach : record.reaches) {
                            ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                            ARIADNE_TESTING_PROVE(reach.composition.physical_total_error[0u] <= budget);
                        }
                    } else {
                        ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                        ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
                        ARIADNE_TESTING_PROVE(report.record.endpoint->certified_scalar_errors[0u] <= budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(), result.reach_models().size());
                        for (const auto& reach : report.record.reaches) {
                            ARIADNE_TESTING_PROVE(composition_certificate(reach).complete());
                            ARIADNE_TESTING_PROVE(reach.certified_scalar_errors[0u] <= budget);
                        }
                    }
                    const auto sections = result.reach_sections(hlf(h));
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                        for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                            const auto exact = [&](const NativeParameterTestDPBounds& elapsed) {
                                return u - v + (NativeParameterTestDPBounds(1u, dp) + u + u + v) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp);
                            };
                            ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + h, dp)), result.evolve_model()(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                            for (const auto& section : sections)
                                ARIADNE_TESTING_PROVE(refines(exact(NativeParameterTestDPBounds(offset + hlf(h), dp)), section(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
                        }
                    }
                };
                const auto first = controller.step(solver, request);
                check(first, StepSizeType(0u));
                const auto next_clock = first.endpoint_clock_map(clock);
                ARIADNE_TESTING_EXPECT_EQUAL(next_clock.domain(), chart);
                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{u, NativeParameterTestDPBounds(0u, dp)};
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(1u, dp) + u + NativeParameterTestDPBounds(h, dp), next_clock(sample)));
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(1u, dp) + u, clock(sample)));
                }
                const auto second = controller.step(solver, ValidatedIntegrationRequest::with_conditioning(
                    field, first, next_clock, parameters, suggest(h)));
                check(second, h);
            }
        }
    }

    void test_prepared_correlated_composition_budget() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const TaylorSeriesIntegrator solver(StepMaximumError(0.01), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_correlated_composition_budget(solver);
    }

    //! \brief All seven methods use the identical correlated-chart contract.
    void test_common_producer_correlated_composition_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& solver) {
            check_prepared_correlated_composition_budget(solver);
        });
    }

    //! \brief Exercise the production compression option on affine and conditioned charts.
    //! \details Use the already qualified analytic fixtures, with all their
    //! certificate, stationary-row, shared-generator and continuation checks.
    //! These flows need not contain a coefficient eligible for sweeping:
    //! the exact compression transaction regression separately forces a
    //! nonzero sweep and verifies both acceptance and rejection.
    void test_prepared_exponential_compression_configurations() {
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY,
            0u, true);
        check_prepared_affine_interval_composition_budget(solver);
        check_prepared_affine_symbolic_composition_budget(solver);
        check_prepared_correlated_composition_budget(solver);
    }

    //! \brief Identical two-step symbolic continuation fixture for each native backend.
    void check_prepared_symbolic_equation(IntegratorBase* solver) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto polynomial = NativeParameterTestDPModel::identity(chart, sweeper);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicTaylorState initial(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
            SymbolicRemainderPolicy(32u));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1, y - y + 1});
        const StepSizeType start(0.5_x), h(0.125_x);
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        const Vector<NativeParameterTestDPBounds> sample(2u, NativeParameterTestDPBounds(0u, dp));
        solver->set_remainder_policy(initial.remainder_policy());
        NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
        const auto first = [&]() {
            try {
                return solver->step(ValidatedIntegrationRequest(field, initial, suggest(h), start));
            } catch (const std::bad_alloc&) {
                throw std::runtime_error("Prepared symbolic equation: allocation failure during first public step");
            }
        }();
        ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
        const auto second = [&]() {
            try {
                return solver->step(ValidatedIntegrationRequest(field, first, suggest(h)));
            } catch (const std::bad_alloc&) {
                throw std::runtime_error("Prepared symbolic equation: allocation failure during second public step");
            }
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
        for (const auto* result : {&first, &second}) {
            // A suggestion is an upper bound, not a prescribed duration.
            // Keep the requested-duration-first obligation: if a step
            // shortened, every larger dyadic trial must fail with the
            // same symbolic input, native settings and inherited tree.
            ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(result->time_step() <= h);
            const auto& prior = result == &first ? initial : first.symbolic_continuation()->evolve_model();
            const auto inherited = result == &first ? std::optional<ParameterPartition>{} : first.parameter_partition();
            const ValidatedVectorMultivariateFunctionPatch observation(prior.materialize());
            auto trial_duration = h;
            while (trial_duration > result->time_step()) {
                const auto fixed = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, symbolic_flow_domain(prior),
                        suggest(trial_duration), result->initial_time()));
                const PreparedNumericalStep prepared(fixed, chart, inherited,
                    observation, nullptr, nullptr, &prior);
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    NumericalProducerTestAccess::accept_prepared(*solver, prepared));
                trial_duration = hlf(trial_duration);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(trial_duration, result->time_step());
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            const auto* symbolic = result->symbolic_continuation();
            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), result->initial_time());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result->time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->final_time(), result->final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
            const auto& remainder = symbolic->evolve_model().symbolic_remainder();
            ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < FloatDP(0.0009765625_x, dp));
            const auto value = symbolic->evolve_model()(sample);
            const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
            for (SizeType j = 0u; j != 2u; ++j) {
                ARIADNE_TESTING_PROVE(refines(elapsed - NativeParameterTestDPBounds(radius), value[j]));
                ARIADNE_TESTING_PROVE(refines(elapsed + NativeParameterTestDPBounds(radius), value[j]));
            }
            const auto middle_time = result->initial_time() + hlf(result->time_step());
            const auto sections = symbolic->reach_sections(middle_time);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            const NativeParameterTestDPBounds middle_elapsed(middle_time - start, dp);
            for (const auto& middle : sections) {
                ARIADNE_TESTING_PROVE(middle.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto middle_value = middle(sample);
                for (SizeType j = 0u; j != 2u; ++j) {
                    ARIADNE_TESTING_PROVE(refines(middle_elapsed - NativeParameterTestDPBounds(radius), middle_value[j]));
                    ARIADNE_TESTING_PROVE(refines(middle_elapsed + NativeParameterTestDPBounds(radius), middle_value[j]));
                }
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
    }

    void test_prepared_symbolic_classical() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_symbolic_equation(&classical);
    }

    void test_prepared_symbolic_graded() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        check_prepared_symbolic_equation(&graded);
    }

    void test_prepared_symbolic_picard() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_prepared_symbolic_equation(&picard);
    }

    void test_prepared_symbolic_graded_picard() {
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        check_prepared_symbolic_equation(&graded_picard);
    }

    void test_prepared_symbolic_posterior() {
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_symbolic_equation(&posterior);
    }

    void test_prepared_symbolic_exponential() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_symbolic_equation(&exponential);
    }

    //! \brief The production compression offer must preserve inherited generators.
    void test_prepared_symbolic_exponential_compression() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY,
            0u, true);
        check_prepared_symbolic_equation(&exponential);
    }

    //! \brief Localize the two-dimensional constant-drift proof without a carried composition.
    //! \details The native posterior and exponential methods must be tested separately
    //! from the new symbolic path. Reuse exactly its domain, field and configuration.
    void check_prepared_symbolic_native_stages(IntegratorBase& solver) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
            SymbolicRemainderPolicy(32u));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1, y - y + 1});
        const StepSizeType start(0.5_x), h(0.125_x);
        const ValidatedVectorMultivariateFunctionPatch observation(initial.materialize());
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), suggest(h), start));
        const PreparedNumericalStep prepared(fixed, chart, std::nullopt, observation, nullptr, nullptr, &initial);
        // Keep the diagnostic stages separate. A failed native proof is not
        // evidence of an allocation problem; it must never be assembled.
        const auto probe = [&](const FixedNumericalRequest& numerical, bool symbolic) {
            auto producer = NumericalProducerTestAccess::producer(solver);
            ARIADNE_TESTING_REQUIRE(producer != nullptr);
            const auto stage = [&](const char* message, auto operation) {
                try {
                    return operation();
                } catch (const std::bad_alloc&) {
                    throw std::runtime_error(message);
                }
            };
            const auto candidate = stage(symbolic
                ? "Allocation failure in symbolic native Generate"
                : "Allocation failure in ordinary native Generate",
                [&]() { return producer->generate(numerical, 0u, std::nullopt); });
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto domain = candidate->splitting_map().domain();
            const auto proof = stage(symbolic
                ? "Allocation failure in symbolic native Certify"
                : "Allocation failure in ordinary native Certify",
                [&]() { return producer->certify(*candidate, domain); });
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            // Symbolic composition occurs only at assembly. The certificate
            // must preserve the absence of an interval carried envelope.
            ARIADNE_TESTING_EXPECT_EQUAL(proof->carried_errors.has_value(), !symbolic);
            ARIADNE_TESTING_REQUIRE(native_parameter_proof_status(proof, producer->maximum_error(),
                producer->strict_maximum_error()) == NativeParameterProofStatus::Certified);
            const auto maps = stage(symbolic
                ? "Allocation failure in symbolic native Assemble"
                : "Allocation failure in ordinary native Assemble",
                [&]() { return producer->assemble(*candidate, NumericalCovering{{domain, *proof}}); });
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(static_cast<bool>(maps.symbolic), symbolic);
            const Vector<NativeParameterTestDPBounds> sample(2u, NativeParameterTestDPBounds(0u, dp));
            const auto value = maps.endpoint(sample);
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp), value[i]));
                if (symbolic) {
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) - NativeParameterTestDPBounds(radius), value[i]));
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) + NativeParameterTestDPBounds(radius), value[i]));
                }
            }
        };
        probe(FixedNumericalRequest(fixed), false);
        probe(prepared.fixed(fixed), true);
    }

    void test_prepared_symbolic_posterior_native_stages() {
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_symbolic_native_stages(posterior);
    }

    void test_prepared_symbolic_exponential_native_stages() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_symbolic_native_stages(exponential);
    }

    //! \brief The actual production posterior kernel supplies the native
    //! proposal and contraction proof, with the same common transaction.
    void test_native_posterior_kernel() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}}, native_initial{{0.0_x, 0.5_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const NativeParameterTestDPModel carried({p - sqr(p)});
        const ValidatedVectorMultivariateFunctionPatch mapping(carried);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const FloatDP limit(0.25_x, dp);
        struct KernelCandidate {
            PosteriorFlowEvidence native;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps composed;
            const StepSizeType& time_step() const { return native.duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        SizeType preparations = 0u;
        const auto prepare_on = [&](const ValidatedVectorMultivariateFunction& equation,
                                    const ExactBoxType& initial,
                                    const ValidatedVectorMultivariateFunctionPatch& carried_mapping,
                                    const StepSizeType& start, const StepSizeType& duration) {
            ++preparations;
            auto native = prepare_posterior_flow_evidence(equation, initial, duration,
                start, ExactBoxType(0u), false, limit, 1u, 1u);
            auto composed = prepare_native_additive_maps(
                {native_additive_branch(native.point, carried_mapping, ExactBoxType(0u), 1u,
                    ExactIntervalType(0u, duration))},
                native_additive_branch(partial_evaluate(native.point, 1u, duration),
                    carried_mapping, ExactBoxType(0u), std::nullopt, std::nullopt));
            return KernelCandidate{std::move(native), carried_mapping, std::move(composed)};
        };
        const auto prepare = [&](const StepSizeType& duration) {
            return prepare_on(field, native_initial, mapping, StepSizeType(0u), duration);
        };
        const auto prove = [&](const KernelCandidate& candidate, const ExactBoxType& leaf) -> std::optional<FloatDP> {
            const auto observation = carried_argument_observation(candidate.mapping, chart, leaf);
            const auto radius = posterior_flow_radius(candidate.native, observation);
            if (!radius) return std::nullopt;
            // Keep the independent endpoint evaluation and all already
            // incurred global composition arithmetic within the test budget.
            if (!native_additive_errors_fit(candidate.composed, NativeParameterErrorEnvelope{{{*radius}}, {*radius}}, limit))
                return std::nullopt;
            return radius;
        };
        const auto assemble = [&](const KernelCandidate& candidate, const auto& certificates) {
            const auto errors = covering_parameter_errors(certificates, [](const FloatDP& radius) {
                return NativeParameterErrorEnvelope{{{radius}}, {radius}};
            });
            return assemble_native_additive_maps(candidate.composed, errors,
                candidate.native.initial_time, 1u, false, ExactBoxType(0u), candidate.native.initial_time);
        };

        // For x'=x the actual order-one point is x0*(1+s).
        // With x0=p(1-p), the root Bernstein upper bound of x0 is
        // 1/2, but each half bounds it by 1/4. At h=1/2 the original
        // correction theorem has Q=1/2 and root B=1/8 versus leaf
        // B=1/16. Only the leaves pass the unchanged trial radius 3/16.
        const PosteriorTaylorIntegrator ordinary(StepMaximumError(0.25), SpacialOrder(1u), TemporalOrder(1u));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, ordinary.step(field, native_initial, requested));
        const auto native_small = ordinary.step(field, native_initial, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(native_small.time_step(), smaller);
        const auto root_only = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, true, 0u}, prepare, prove, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.step.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(root_only.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 2u);
        preparations = 0u;
        const auto partitioned = certify_and_assemble_native_step(chart, std::nullopt,
            NativeParameterStepTrial{requested, floor_duration, false, 1u}, prepare, prove, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.step.time_step(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.temporal_retries, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.step.reach_parameter_domain(0u), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.step.evolve_model().domain(), chart);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample * (NativeParameterTestDPBounds(1u, dp) - sample);
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(smaller, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const NativeParameterTestDPBounds exact = initial * exp(elapsed);
                const auto actual = partitioned.step.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(exact, actual[0u]));
            }
            const NativeParameterTestDPBounds exact = initial * exp(NativeParameterTestDPBounds(requested, dp));
            const auto actual = partitioned.step.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(exact, actual[0u]));
        }
        const auto recombined = certify_and_assemble_native_step(chart, partitioned.partition,
            NativeParameterStepTrial{smaller, floor_duration, false, 1u}, prepare, prove, assemble);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(partitioned.partition.maximum_depth(), 1u);

        // A genuine continuation consumes the accepted endpoint map (with
        // its inherited arithmetic/error) and clock, not the original
        // initial polynomial again. Only the common dispatch sees the tree.
        const auto prepare_from_request = [&](const ValidatedIntegrationRequest& fixed) {
            ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
            ARIADNE_TESTING_PROVE(!fixed.inherited_parameter_partition().has_value());
            // This analytic fixture is defined only on its original chart.
            // Any replacement chart must construct an appropriate new
            // numerical proof. The generic production dispatch does not
            // reject chart changes or inspect the fixture's proof method.
            if (!fixed.has_initial_mapping() ||
                !definitely(fixed.initial_mapping().domain() == chart)) {
                throw std::invalid_argument("Native proof fixture requires its analytic chart");
            }
            ARIADNE_TESTING_REQUIRE(fixed.field_as<ValidatedVectorMultivariateFunction>() != nullptr);
            const auto& map = fixed.initial_mapping();
            const auto initial = hull(cast_exact_box(UpperBoxType(map.range())),
                                      carried_argument_observation(map, chart, chart));
            return prepare_on(*fixed.field_as<ValidatedVectorMultivariateFunction>(), initial,
                map, fixed.initial_time(), fixed.time_step());
        };
        const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
        const auto run = [&](const ValidatedIntegrationRequest& input, SizeType depth, ParameterPartitionPolicy policy) {
            const NativeProofFixture producer(floor_duration, depth, policy, prepare_from_request, prove, assemble);
            return producer.step(input);
        };
        // Exercise the real PosteriorTaylorIntegrator, not only the fixture.
        // The internal qualification gate leaves the ordinary default intact.
        PosteriorTaylorIntegrator native_producer(StepMaximumError(0.25), SpacialOrder(1u),
            TemporalOrder(1u), MinimumStepSize(0.0625_x));
        NumericalProducerTestAccess::enable(native_producer, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto native_unsplit = native_producer.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(native_unsplit.time_step(), smaller);
        PosteriorTaylorIntegrator floor_producer(StepMaximumError(0.25), SpacialOrder(1u),
            TemporalOrder(1u), MinimumStepSize(0.5_x));
        NumericalProducerTestAccess::enable(floor_producer, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, floor_producer.step(request));
        NumericalProducerTestAccess::enable(native_producer, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto native_split = native_producer.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(native_split.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(native_split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(native_split.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample * (NativeParameterTestDPBounds(1u, dp) - sample);
            for (const NativeParameterTestDPBounds& elapsed : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(smaller, dp), NativeParameterTestDPBounds(requested, dp)}) {
                const auto actual = native_split.reach_models()[0u](Vector<NativeParameterTestDPBounds>{sample, elapsed});
                ARIADNE_TESTING_PROVE(refines(initial * exp(elapsed), actual[0u]));
            }
            const auto actual = native_split.evolve_model()(Vector<NativeParameterTestDPBounds>{sample});
            ARIADNE_TESTING_PROVE(refines(initial * exp(NativeParameterTestDPBounds(requested, dp)), actual[0u]));
        }
        const ValidatedIntegrationRequest native_next(field, native_split, suggest(floor_duration));
        const auto native_recombined = native_producer.step(native_next);
        ARIADNE_TESTING_REQUIRE(native_recombined.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(native_recombined.time_step(), floor_duration);
        ARIADNE_TESTING_EXPECT_EQUAL(native_recombined.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(native_recombined.initial_time(), native_split.final_time());

        const auto unsplit = run(request, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_EQUAL(unsplit.time_step(), smaller);
        const auto first = run(request, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
        const ValidatedIntegrationRequest next(field, first, suggest(floor_duration));
        ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.inherited_parameter_partition()->maximum_depth(), 1u);
        const auto second = run(next, 1u, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), floor_duration);
        ARIADNE_TESTING_REQUIRE(second.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), chart);
        const auto retained = run(next, 1u, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        ARIADNE_TESTING_REQUIRE(retained.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(retained.parameter_partition()->maximum_depth(), 1u);

        // A duration-only controller submits the same numerical program
        // at its proposed cap, not at the caller's larger maximum. The
        // ordinary numerical acceptance test still decides whether that
        // cap needs splitting or temporal reduction.
        const StepSizeType maximum(1u);
        const ValidatedIntegrationRequest capped_input(field, mapping, suggest(maximum));
        const auto make_producer = [&](SizeType depth,
                                       const StepSizeType& minimum = StepSizeType(0.0625_x)) {
            return NativeProofFixture(minimum, depth, DEFAULT_PARAMETER_PARTITION_POLICY,
                prepare_from_request, prove, assemble);
        };
        const CoordinatedAccuracyConfiguration settings{
            {}, 0u, false, CoordinatedDurationConfiguration{requested, 2u}};
        CoordinatedIntegrationController unsplit_controller(settings);
        const auto before_unsplit = preparations;
        const auto reduced = unsplit_controller.step(make_producer(0u), capped_input);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations - before_unsplit, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(unsplit_controller.propose_maximum_duration(maximum), smaller);
        const auto reduced_summary = unsplit_controller.last_attempt_summary();
        ARIADNE_TESTING_PROVE(reduced_summary.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced_summary.requested_duration.value(), maximum);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced_summary.dispatched_duration.value(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(reduced_summary.local_duration.value(), smaller);

        CoordinatedIntegrationController split_controller(settings);
        const auto before_split = preparations;
        const auto controlled = split_controller.step(make_producer(1u), capped_input);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations - before_split, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.time_step(), requested);
        ARIADNE_TESTING_REQUIRE(controlled.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split_controller.propose_maximum_duration(maximum), requested);
        const auto controlled_summary = split_controller.last_attempt_summary();
        ARIADNE_TESTING_PROVE(controlled_summary.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled_summary.dispatched_duration.value(), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled_summary.local_duration.value(), requested);
        ARIADNE_TESTING_PROVE(controlled_summary.reaches.empty());
        ARIADNE_TESTING_PROVE(!controlled_summary.endpoint.has_value());

        // The unchanged chart can use the existing program even through
        // the reconditioning API. A shorter accepted continuation updates
        // the controller only after publishing the recombined partition.
        const AdaptiveReconditioningPolicy disabled({FloatDP(0.001953125_x, dp), std::nullopt, false});
        const ValidatedIntegrationRequest controlled_next(field, controlled, suggest(floor_duration));
        const auto continued = split_controller.step_reconditioned(
            make_producer(1u), controlled_next, disabled);
        ARIADNE_TESTING_EXPECT_EQUAL(continued.decision.status, ReconditioningDecisionStatus::Disabled);
        ARIADNE_TESTING_REQUIRE(continued.step.has_value());
        ARIADNE_TESTING_REQUIRE(continued.step->parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(continued.step->parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(continued.step->initial_time(), controlled.final_time());
        ARIADNE_TESTING_EXPECT_EQUAL(continued.step->time_step(), floor_duration);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.parameter_partition()->maximum_depth(), 1u);
        const auto history_before_failure = split_controller.propose_maximum_duration(maximum);

        // Fail a real native proof with no admissible shorter duration.
        // Neither the controller nor any previously returned geometry is
        // mutated; the latest attempt is independently marked rejected.
        CoordinatedIntegrationController failed_controller(settings);
        const auto failing = make_producer(0u, requested);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            failed_controller.step(failing, capped_input));
        ARIADNE_TESTING_PROVE(!failed_controller.last_attempt_summary().accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(failed_controller.propose_maximum_duration(maximum), requested);
        ARIADNE_TESTING_EXPECT_EQUAL(controlled.parameter_partition()->maximum_depth(), 1u);

        // A true chart replacement cannot reuse the analytic fixture's
        // original chart. A blocked decision starts no numerical proof;
        // otherwise the ordinary numerical producer sees the new chart and
        // rejects it at its own precondition, not in common dispatch.
        const AdaptiveReconditioningPolicy enabled({FloatDP(0.001953125_x, dp)});
        const AdaptiveReconditioningPolicy blocked({FloatDP(0.001953125_x, dp), 1u});
        const auto before_blocked = preparations;
        const auto blocked_result = split_controller.step_reconditioned(
            make_producer(1u), controlled_next, blocked, {true});
        ARIADNE_TESTING_EXPECT_EQUAL(blocked_result.decision.status, ReconditioningDecisionStatus::ParameterLimitBlocked);
        ARIADNE_TESTING_PROVE(!blocked_result.step.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, before_blocked);
        ARIADNE_TESTING_EXPECT_EQUAL(split_controller.propose_maximum_duration(maximum), history_before_failure);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            split_controller.step_reconditioned(make_producer(1u), controlled_next, enabled));
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, before_blocked);
        ARIADNE_TESTING_EXPECT_EQUAL(split_controller.propose_maximum_duration(maximum), history_before_failure);

        // Additional accuracy targets must enter the ordinary local-proof
        // path, not silently turn into duration proposals. That path asks
        // the producer for a local numerical chart; this analytic fixture
        // rejects that different chart at its own precondition.
        auto target_settings = settings;
        target_settings.targets.endpoint = std::vector<FloatDP>{limit};
        CoordinatedIntegrationController target_controller(target_settings);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            target_controller.step(make_producer(1u), capped_input));
        ARIADNE_TESTING_PROVE(!target_controller.last_attempt_summary().accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations, before_blocked);

        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.25_x, dp), NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(0.75_x, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const NativeParameterTestDPBounds initial = sample * (NativeParameterTestDPBounds(1u, dp) - sample);
            const NativeParameterTestDPBounds exact = initial * exp(NativeParameterTestDPBounds(second.final_time(), dp));
            ARIADNE_TESTING_PROVE(refines(exact, second.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
        }

        // An independent endpoint suffix extends geometry, not certificates.
        // Here the additional coordinate is redundant for this equation,
        // so the original numerical proof covers its entire interval.
        const ExactBoxType suffix{{-1.0_x, 1.0_x}};
        const auto with_suffix = [&](const KernelCandidate& candidate, const auto& certificates) {
            auto maps = assemble(candidate, certificates);
            maps.endpoint = embed(maps.endpoint, suffix);
            return maps;
        };
        const NativeProofFixture suffix_producer(floor_duration, 1u,
            DEFAULT_PARAMETER_PARTITION_POLICY, prepare_from_request, prove, with_suffix);
        const auto extended = suffix_producer.step(request);
        ARIADNE_TESTING_REQUIRE(extended.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(extended.parameter_partition()->domain(), product(chart, suffix));
        ARIADNE_TESTING_EXPECT_EQUAL(extended.parameter_partition()->maximum_depth(), 1u);
        const auto leaves = first.parameter_partition()->subdomains();
        const auto lifted = extended.parameter_partition()->subdomains();
        ARIADNE_TESTING_REQUIRE(lifted.size() == leaves.size());
        for (SizeType i = 0u; i != leaves.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(lifted[i], product(leaves[i], suffix));
        ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->domain(), chart);
        const ValidatedIntegrationRequest extended_next(field, extended, suggest(floor_duration));
        ARIADNE_TESTING_REQUIRE(extended_next.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(extended_next.inherited_parameter_partition()->domain(), product(chart, suffix));
        // A lifted accepted tree remains frozen under STATIC. The first
        // failed proof must not refine even with spare depth; use a
        // deliberately failing predicate to test geometry alone.
        SizeType static_proofs = 0u;
        const auto frozen_failure = extended.parameter_partition()->certify(
            extended.evolve_model(), 2u, [&](const ExactBoxType&) {
                ++static_proofs;
                return false;
            }, ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_PROVE(!frozen_failure.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(static_proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(extended.parameter_partition()->maximum_depth(), 1u);
    }

    //! \brief Static freezing and reactive recombination use only current proofs.
    void test_inherited_geometry() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        const auto first = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{smaller, floor_duration, true, 2u, ParameterPartitionPolicy::STATIC},
            prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(first.partition.maximum_depth(), 0u);
        const auto frozen = certify_native_parameter_step(chart, first.partition,
            NativeParameterStepTrial{requested, floor_duration, true, 2u, ParameterPartitionPolicy::STATIC},
            prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.duration, smaller);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.partition.maximum_depth(), 0u);

        const auto refined = certify_native_parameter_step(chart, first.partition,
            NativeParameterStepTrial{requested, floor_duration, true, 2u}, prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.duration, requested);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(refined.temporal_retries, 0u);
        const auto retained = certify_native_parameter_step(chart, refined.partition,
            NativeParameterStepTrial{smaller, floor_duration, true, 2u, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY},
            prepare, certify_correction);
        ARIADNE_TESTING_REQUIRE(retained.certificates.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(retained.partition.maximum_depth(), 1u);
        // Children now prove radius 1/16, but a successfully recombined
        // parent proves radius 1/8. Only the parent's CURRENT evidence
        // may be used for final assembly, not the pruned children.
        const auto recombined = certify_native_parameter_step(chart, refined.partition,
            NativeParameterStepTrial{smaller, floor_duration, true, 2u}, prepare, certify_correction);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(recombined.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(recombined.certificates[0u].domain, chart);
        ARIADNE_TESTING_PROVE(recombined.certificates[0u].evidence == FloatDP(0.125_x, dp));
        for (const auto& proof: retained.certificates) {
            ARIADNE_TESTING_PROVE(proof.evidence == FloatDP(0.0625_x, dp));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(refined.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(first.partition.maximum_depth(), 0u);
    }

    //! \brief Distinguish an unavailable global candidate from a leaf failure.
    //! \details The preparation failure is an explicit test fixture, not a
    //! proposed numerical splitting criterion. The subsequent proof uses
    //! the actual correction theorem from the shared regression.
    void test_inconclusive_preparation() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(1u), next(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto seed = certify_native_parameter_step(chart, std::nullopt,
            NativeParameterStepTrial{smaller, floor_duration, false, 1u},
            [&](const StepSizeType& h) { return make_candidate(h, chart); }, certify_correction);
        std::vector<StepSizeType> preparations;
        std::vector<StepSizeType> proofs;
        const auto prepare = [&](const StepSizeType& h) -> std::optional<Candidate> {
            preparations.push_back(h);
            if (h == requested) return std::nullopt;
            return make_candidate(h, chart);
        };
        const auto prove = [&](const Candidate& candidate, const ExactBoxType& leaf) {
            proofs.push_back(candidate.duration);
            return certify_correction(candidate, leaf);
        };
        const auto accepted = certify_native_parameter_step(chart, seed.partition,
            NativeParameterStepTrial{requested, floor_duration, true, 1u}, prepare, prove);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, next);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.partition.maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(seed.partition.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(preparations.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations[0u], requested);
        ARIADNE_TESTING_EXPECT_EQUAL(preparations[1u], next);
        ARIADNE_TESTING_REQUIRE(proofs.size() == 3u);
        for (const auto& h : proofs) ARIADNE_TESTING_EXPECT_EQUAL(h, next);

        preparations.clear();
        proofs.clear();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, seed.partition,
                (NativeParameterStepTrial{requested, floor_duration, false, 1u}), prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(preparations.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 0u);
        preparations.clear();
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, seed.partition,
                (NativeParameterStepTrial{requested, requested, true, 1u}), prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(preparations.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 0u);

        const auto broken = [](const StepSizeType&) -> std::optional<Candidate> {
            throw std::invalid_argument("Unexpected preparation failure");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, seed.partition,
                (NativeParameterStepTrial{requested, floor_duration, true, 1u}), broken, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(proofs.size(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(seed.partition.maximum_depth(), 0u);
    }

    //! \brief Production branch lifting and numerical observations agree.
    //! \details Exercise the original chart, a fixed parameter, an interior
    //! native clock, fresh independent input and separately conditioned
    //! endpoint. Only the original coordinates are narrowed on a leaf.
    void test_common_carried_argument_observation() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}};
        const ExactBoxType parameters{{2.0_x, 3.0_x}};
        const ExactBoxType leaf{{0.0_x, 0.5_x}, {2.0_x, 2.5_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p - sqr(p)}));
        const ExactBoxType native_reach{{0.0_x, 0.5_x}, {0.25_x, 0.5_x},
                                       {2.0_x, 3.0_x}, {-1.0_x, 1.0_x}};
        const auto args = carried_flow_arguments(mapping, native_reach, parameters, 1u);
        const auto full = carried_argument_observation(args, chart, chart);
        const auto observed = carried_argument_observation(args, chart, leaf);
        ARIADNE_TESTING_EXPECT_EQUAL(args.domain(),
            (ExactBoxType{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}, {0.25_x, 0.5_x}, {-1.0_x, 1.0_x}}));
        ARIADNE_TESTING_PROVE(full[0u] == ExactIntervalType(0.0_x, 0.5_x));
        ARIADNE_TESTING_PROVE(observed[0u] == ExactIntervalType(0.0_x, 0.25_x));
        ARIADNE_TESTING_PROVE(observed[1u] == native_reach[1u]);
        ARIADNE_TESTING_PROVE(observed[2u] == leaf[1u]);
        ARIADNE_TESTING_PROVE(observed[3u] == native_reach[3u]);

        // Conditioning is an explicit map, not a new independent axis.
        const ValidatedVectorMultivariateFunctionPatch conditioning(NativeParameterTestDPModel({coordinates.get(1u)}));
        const ExactBoxType native_endpoint{{0.0_x, 0.5_x}, {2.0_x, 3.0_x}, {0.0_x, 1.0_x}};
        const auto endpoint = carried_flow_arguments(mapping, native_endpoint, parameters,
            std::nullopt, &conditioning);
        const auto endpoint_observation = carried_argument_observation(endpoint, chart, leaf);
        ARIADNE_TESTING_EXPECT_EQUAL(endpoint.domain(),
            (ExactBoxType{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}, {0.0_x, 1.0_x}}));
        ARIADNE_TESTING_PROVE(endpoint_observation[0u] == observed[0u]);
        ARIADNE_TESTING_PROVE(endpoint_observation[1u] == observed[2u]);
        ARIADNE_TESTING_PROVE(endpoint_observation[2u] == native_endpoint[2u]);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            carried_argument_observation(args, chart, ExactBoxType{{0.0_x, 1.0_x}}));
        const ExactBoxType wrong_chart{{0.0_x, 0.5_x}, {2.0_x, 3.0_x}};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            carried_argument_observation(args, wrong_chart, leaf));

        // A common native branch may have a larger auxiliary time interval.
        // Test a nonzero starting time with fixed parameters and a time
        // axis following those parameters.
        const ExactBoxType auxiliary{{0.0_x, 1.0_x}, {2.0_x, 3.0_x}, {0.0_x, 2.0_x}};
        const auto point = NativeParameterTestDPModel::projection(auxiliary, range(0u, 1u), sweeper);
        const ExactIntervalType forward(1.0_x, 1.5_x);
        const auto branch = native_additive_branch(point, mapping, parameters, 2u, forward);
        ARIADNE_TESTING_EXPECT_EQUAL(branch.point.domain(), auxiliary);
        ARIADNE_TESTING_PROVE(branch.arguments.domain()[2u] == forward);
        ARIADNE_TESTING_PROVE(compose_native_parameter_branch(branch).domain()[2u] == forward);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_additive_branch(point, mapping, parameters, 2u, std::nullopt));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_additive_branch(point, mapping, parameters, 2u, ExactIntervalType(1.0_x, 3.0_x)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_additive_branch(point, mapping, parameters, std::nullopt, forward));
    }

    //! \brief Retain exact structural operands on rounded independent axes.
    void test_native_additive_structural_coordinates() {
        using namespace IntegrationDetail;
        const FloatDP zero(0u, dp), threshold(0.00000095367431640625_x, dp);
        const FloatDP budget(0.0000152587890625_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, threshold);
        const StepSizeType start(FloatDP(ExactDouble(0.5302289774309308), dp));
        const StepSizeType finish(FloatDP(ExactDouble(0.5453434661463962), dp));
        const ExactIntervalType clock(start, finish);
        const ExactBoxType states{{-0.125_x, 0.125_x}};
        const ExactBoxType parameters{
            IntervalDomainType(FloatDP(0.5_x, dp), FloatDP(ExactDouble(0.7500000000000001), dp))};
        const auto chart = product(states, parameters);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::projection(chart, range(0u, 1u), carried));
        const auto check = [&](const NativeParameterAdditiveBranch& branch, const auto& original,
                               bool reach, const ExactBoxType& domain) {
            ARIADNE_TESTING_EXPECT_EQUAL(branch.arguments.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(branch.point.model(0u).error().raw(), original.model(0u).error().raw());
            const auto ordinary = compose_native_parameter_branch(branch);
            CompositionAccuracyRecord record;
            const auto controlled = compose_with_scoped_accuracy(branch.point, branch.arguments,
                std::vector<FloatDP>{threshold}, std::vector<FloatDP>{budget}, record,
                [](NativeParameterTestDPModel result, const std::vector<FloatDP>& correction) {
                    result.model(0u).error() += NativeParameterTestDPModel::ErrorType(correction[0u]);
                    return result;
                });
            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
            ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] <= budget);
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(controlled.domain(), domain);
            for (const NativeParameterTestDPBounds& x : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& p : {NativeParameterTestDPBounds(0.5_x, dp), NativeParameterTestDPBounds(FloatDP(ExactDouble(0.7500000000000001), dp))}) {
                    for (const auto& instant : {start, finish}) {
                        const Vector<NativeParameterTestDPBounds> sample = reach ? Vector<NativeParameterTestDPBounds>{x, p, NativeParameterTestDPBounds(instant, dp)} : Vector<NativeParameterTestDPBounds>{x, p};
                        const NativeParameterTestDPBounds expected = x + NativeParameterTestDPBounds((reach ? instant : finish) - start, dp) * p;
                        ARIADNE_TESTING_PROVE(refines(expected, ordinary(sample)[0u]));
                        ARIADNE_TESTING_PROVE(refines(expected, controlled(sample)[0u]));
                    }
                }
            }
        };
        // Full matching time and fixed-parameter intervals require exact
        // unit coordinates; their physical projections round outwards.
        const auto native_chart = product(product(states, clock), parameters);
        const auto coordinates = NativeParameterTestDPModel::identity(native_chart, exact);
        ARIADNE_TESTING_PROVE(coordinates.model(1u).error().raw() > zero);
        ARIADNE_TESTING_PROVE(coordinates.model(2u).error().raw() > zero);
        const NativeParameterTestDPModel point({coordinates[0u] + (coordinates[1u] - NativeParameterTestDPBounds(start, dp)) * coordinates[2u]});
        const auto reach = native_additive_branch(point, mapping, parameters, 1u, clock);
        ARIADNE_TESTING_PROVE(reach.point.domain()[1u] == ExactIntervalType(-1, 1));
        ARIADNE_TESTING_PROVE(reach.point.domain()[2u] == ExactIntervalType(-1, 1));
        ARIADNE_TESTING_PROVE(reach.arguments.model(1u).error().raw() == zero);
        ARIADNE_TESTING_PROVE(reach.arguments.model(2u).error().raw() == zero);
        ARIADNE_TESTING_EXPECT_EQUAL(point.domain(), native_chart);
        check(reach, point, true, product(chart, clock));

        const auto endpoint_coordinates = NativeParameterTestDPModel::identity(chart, exact);
        const NativeParameterTestDPModel endpoint({endpoint_coordinates[0u] + NativeParameterTestDPBounds(finish - start, dp) * endpoint_coordinates[1u]});
        const auto end = native_additive_branch(endpoint, mapping, parameters, std::nullopt, std::nullopt);
        ARIADNE_TESTING_PROVE(end.point.domain()[1u] == ExactIntervalType(-1, 1));
        check(end, endpoint, false, chart);

        // A proper forward subinterval must NOT reinterpret the original
        // time scaling. Only the matching parameter axis is normalized.
        const auto wider_chart = product(product(states, ExactIntervalType(0u, 1u)), parameters);
        const auto wider = NativeParameterTestDPModel::identity(wider_chart, exact);
        const NativeParameterTestDPModel wider_point({wider[0u] + (wider[1u] - NativeParameterTestDPBounds(start, dp)) * wider[2u]});
        const auto restricted = native_additive_branch(wider_point, mapping, parameters, 1u, clock);
        ARIADNE_TESTING_PROVE(restricted.point.domain()[1u] == wider_chart[1u]);
        ARIADNE_TESTING_PROVE(restricted.point.domain()[2u] == ExactIntervalType(-1, 1));
        check(restricted, wider_point, true, product(chart, clock));

        // An explicitly conditioned parameter is a physical map, even
        // when its domain coincides with the native parameter interval.
        const auto conditioned = ValidatedVectorMultivariateFunctionPatch(
            NativeParameterTestDPModel({endpoint_coordinates[0u] * NativeParameterTestDPBounds(zero) + NativeParameterTestDPBounds(0.625_x, dp)}));
        const auto fixed = native_additive_branch(endpoint, mapping, parameters, std::nullopt, std::nullopt, &conditioned);
        ARIADNE_TESTING_EXPECT_EQUAL(fixed.point.domain(), endpoint.domain());
        ARIADNE_TESTING_EXPECT_EQUAL(compose_native_parameter_branch(fixed).domain(), chart);
    }

    //! \brief Native MP composition retains the carried chart, clock and fixed parameters.
    void test_mp_native_additive_coordinates() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType states{{0.125_x, 0.25_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto chart = product(states, parameters);
        const ExactIntervalType clock(0.5_x, 0.625_x);
        const ExactIntervalType auxiliary(0.375_x, 0.625_x);
        const auto wide = product(states, auxiliary, parameters);
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::projection(chart, range(0u, 1u), sweeper));
            const auto coordinates = MPModel::identity(wide, sweeper);
            const MPModel point({coordinates[0u] + (coordinates[1u] - B(0.5_x, precision)) * coordinates[2u]});
            const auto endpoint_coordinates = MPModel::identity(chart, sweeper);
            const MPModel endpoint({endpoint_coordinates[0u] + B(0.125_x, precision) * endpoint_coordinates[1u]});
            const auto reach = native_additive_branch(point, mapping, parameters, 1u, clock);
            const auto end = native_additive_branch(endpoint, mapping, parameters, std::nullopt, std::nullopt);
            ARIADNE_TESTING_EXPECT_EQUAL(reach.point.domain(), wide);
            const TypedNativeParameterAdditiveComposition<MPModel> composition{{reach}, end};
            const auto maps = prepare_native_additive_maps(composition);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.reaches[0u].domain(), product(chart, clock));
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.reaches[0u].precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.precision(), precision);
            for (const B& x : {B(0.125_x, precision), B(0.25_x, precision)}) {
                for (const B& p : {B(0.5_x, precision), B(0.75_x, precision)}) {
                    for (const B& time : {B(0.5_x, precision), B(0.5625_x, precision), B(0.625_x, precision)}) {
                        ARIADNE_TESTING_PROVE(refines(x + (time - B(0.5_x, precision)) * p,
                            maps.reaches[0u](Vector<B>{x, p, time})[0u]));
                    }
                    ARIADNE_TESTING_PROVE(refines(x + B(0.125_x, precision) * p,
                        maps.endpoint(Vector<B>{x, p})[0u]));
                }
            }
            const auto other = precision == MultiplePrecision(128_bits) ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other);
            const ValidatedVectorMultivariateFunctionPatch mixed(MPModel::projection(chart, range(0u, 1u), other_sweeper));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                native_additive_branch(point, mixed, parameters, 1u, clock));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                native_additive_branch(point, mapping, parameters, 1u, clock, &mixed));
        }
    }

    //! \brief Native observations preserve sub-DP differences and independent axes.
    void test_native_mp_carried_argument_range() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const ExactIntervalType clock(0.5_x, 0.625_x);
        const ExactBoxType fresh{{-0.25_x, 0.25_x}};
        const auto domain = product(chart, clock, fresh);
        const auto leaf = chart.split(0u).first;
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(domain, sweeper);
            // The MP128/256 shift is smaller than one DP ulp of either
            // state endpoint, but exactly representable in native MP.
            const B shift = precision.bits() == 53u ? B(0x1p-50_x, precision) : B(0x1p-70_x, precision);
            const MPModel arguments({coordinates[0u] + shift, coordinates[1u], coordinates[2u], coordinates[3u]});
            const auto check = [&](const ExactBoxType& observed_leaf) {
                const auto result = carried_argument_range(arguments, chart, observed_leaf);
                ARIADNE_TESTING_REQUIRE(result.dimension() == 4u);
                const auto lower = B(Dyadic(observed_leaf[0u].lower_bound()), precision) + shift;
                const auto upper = B(Dyadic(observed_leaf[0u].upper_bound()), precision) + shift;
                ARIADNE_TESTING_EXPECT_EQUAL(result[0u].lower_bound().raw(), lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(result[0u].upper_bound().raw(), upper.upper_raw());
                ARIADNE_TESTING_PROVE(Dyadic(result[0u].lower_bound().raw()) > Dyadic(observed_leaf[0u].lower_bound()));
                const auto expected = product(observed_leaf, clock, fresh);
                for (SizeType i = 0u; i != result.dimension(); ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result[i].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(result[i].upper_bound().raw().precision(), precision);
                    if (i != 0u) {
                        ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(result[i].lower_bound().raw()), Dyadic(expected[i].lower_bound()));
                        ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(result[i].upper_bound().raw()), Dyadic(expected[i].upper_bound()));
                    }
                }
            };
            check(chart);
            check(leaf);
            check(chart.split(0u).second);
            ARIADNE_TESTING_EXPECT_EQUAL(arguments.domain(), domain);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_argument_range(arguments, chart, ExactBoxType{{0.0_x, 0.25_x}, {0.5_x, 0.75_x}}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_argument_range(arguments, leaf, leaf));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_argument_range(arguments, chart, ExactBoxType{{0.125_x, 0.25_x}}));
        }
    }

    //! \brief Conditioning retains native precision and the full independent suffix.
    void test_native_mp_conditioning_range() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const ExactBoxType parameters{{0.375_x, 0.875_x}};
        const ExactBoxType fresh{{-0.25_x, 0.25_x}};
        const auto all_parameters = product(parameters, fresh);
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B shift = precision.bits() == 53u ? B(0x1p-50_x, precision) : B(0x1p-70_x, precision);
            const MPModel conditioning({coordinates[1u] + shift});
            const auto halves = chart.split(1u);
            for (const auto& leaf : {chart, halves.first, halves.second}) {
                const auto observed = carried_conditioning_range(conditioning, parameters, chart, leaf);
                const auto with_suffix = carried_conditioning_with_suffix_range(conditioning, all_parameters, chart, leaf);
                ARIADNE_TESTING_REQUIRE(observed.dimension() == 1u);
                ARIADNE_TESTING_REQUIRE(with_suffix.dimension() == 2u);
                const B lower = B(Dyadic(leaf[1u].lower_bound()), precision) + shift;
                const B upper = B(Dyadic(leaf[1u].upper_bound()), precision) + shift;
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].lower_bound().raw(), lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].upper_bound().raw(), upper.upper_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[0u].lower_bound().raw(), lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[0u].upper_bound().raw(), upper.upper_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(with_suffix[1u].lower_bound().raw()), Dyadic(fresh[0u].lower_bound()));
                ARIADNE_TESTING_EXPECT_EQUAL(Dyadic(with_suffix[1u].upper_bound().raw()), Dyadic(fresh[0u].upper_bound()));
                for (SizeType j = 0u; j != with_suffix.dimension(); ++j) {
                    ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[j].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(with_suffix[j].upper_bound().raw().precision(), precision);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].upper_bound().raw().precision(), precision);
            }
            // The shift violates this hard DP parameter limit, even if it
            // would be invisible in a nearest-rounded DP conversion.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_range(conditioning, ExactBoxType{{0.5_x, 0.75_x}}, chart, chart));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_with_suffix_range(conditioning, ExactBoxType(0u), chart, chart));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_range(conditioning, parameters, chart, ExactBoxType{{0.125_x, 0.25_x}}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_conditioning_range(conditioning, parameters, halves.first, halves.first));
        }
    }

    //! \brief State and parameter observations share a leaf and native precision.
    void test_native_mp_state_parameter_range() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const ExactBoxType fixed{{0.5_x, 0.75_x}};
        const ExactBoxType conditioned{{0.375_x, 0.875_x}};
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B shift = precision.bits() == 53u ? B(0x1p-50_x, precision) : B(0x1p-70_x, precision);
            const MPModel mapping({coordinates[0u] + coordinates[1u] + shift});
            const MPModel conditioning({coordinates[1u] - shift});
            const auto state_halves = chart.split(0u);
            const auto parameter_halves = chart.split(1u);
            for (const auto& leaf : {chart, state_halves.first, state_halves.second,
                                     parameter_halves.first, parameter_halves.second}) {
                const auto independent = carried_state_parameter_range(mapping, fixed, leaf);
                const auto correlated = carried_state_parameter_range(mapping, conditioned, leaf, &conditioning);
                const auto state_only = carried_state_parameter_range(mapping, ExactBoxType(0u), leaf);
                ARIADNE_TESTING_REQUIRE(independent.dimension() == 2u);
                ARIADNE_TESTING_REQUIRE(correlated.dimension() == 2u);
                ARIADNE_TESTING_REQUIRE(state_only.dimension() == 1u);
                const B x_lower(Dyadic(leaf[0u].lower_bound()), precision);
                const B x_upper(Dyadic(leaf[0u].upper_bound()), precision);
                const B p_lower(Dyadic(leaf[1u].lower_bound()), precision);
                const B p_upper(Dyadic(leaf[1u].upper_bound()), precision);
                const B state_lower = x_lower + p_lower + shift;
                const B state_upper = x_upper + p_upper + shift;
                for (const auto* enclosure : {&independent, &correlated, &state_only}) {
                    ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[0u].lower_bound().raw(), state_lower.lower_raw());
                    ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[0u].upper_bound().raw(), state_upper.upper_raw());
                    for (SizeType j = 0u; j != enclosure->dimension(); ++j) {
                        ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[j].lower_bound().raw().precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL((*enclosure)[j].upper_bound().raw().precision(), precision);
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(independent[1u].lower_bound().raw(), p_lower.lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(independent[1u].upper_bound().raw(), p_upper.upper_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(correlated[1u].lower_bound().raw(), (p_lower - shift).lower_raw());
                ARIADNE_TESTING_EXPECT_EQUAL(correlated[1u].upper_bound().raw(), (p_upper - shift).upper_raw());
            }
            const auto other = precision == MultiplePrecision(128_bits) ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other);
            const MPModel mixed({MPModel::identity(chart, other_sweeper)[1u]});
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, conditioned, chart, &mixed));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, conditioned, chart));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, fixed, chart, &conditioning));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                carried_state_parameter_range(mapping, fixed, ExactBoxType{{0.0_x, 0.25_x}, {0.5_x, 0.75_x}}));
            ARIADNE_TESTING_EXPECT_EQUAL(mapping.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(conditioning.domain(), chart);
        }
    }

    //! \brief Distinct slabs and endpoint keep their pre-existing errors.
    void test_common_additive_budget() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = NativeParameterTestDPModel::identity(chart, sweeper);
        auto first = embed(identity, ExactIntervalType(0.0_x, 0.25_x));
        auto second = embed(identity, ExactIntervalType(0.25_x, 0.5_x));
        auto endpoint = identity;
        first.model(0u).set_error(FloatDPError(FloatDP(0.03125_x, dp)));
        second.model(0u).set_error(FloatDPError(FloatDP(0.0625_x, dp)));
        endpoint.model(0u).set_error(FloatDPError(FloatDP(0.125_x, dp)));
        const NativeParameterAdditiveMaps maps{{first, second}, endpoint};
        const NativeParameterErrorEnvelope errors{{{FloatDP(0.125_x, dp)}, {FloatDP(0.0625_x, dp)}}, {FloatDP(0.125_x, dp)}};
        ARIADNE_TESTING_PROVE(!native_additive_errors_fit(maps, errors, FloatDP(0.1875_x, dp)));
        ARIADNE_TESTING_PROVE(native_additive_errors_fit(maps, errors, FloatDP(0.25_x, dp)));
        const auto corrected = assemble_native_additive_maps(maps, errors,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        ARIADNE_TESTING_EXPECT_EQUAL(corrected.reaches.size(), 2u);
        ARIADNE_TESTING_PROVE(native_test_error(corrected.reaches[0u]) == FloatDP(0.15625_x, dp));
        ARIADNE_TESTING_PROVE(native_test_error(corrected.reaches[1u]) == FloatDP(0.125_x, dp));
        ARIADNE_TESTING_PROVE(native_test_error(corrected.endpoint) == FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(maps.endpoint.error().raw() == FloatDP(0.125_x, dp));
        ARIADNE_TESTING_PROVE(maps.reaches[0u].error().raw() == FloatDP(0.03125_x, dp));
        ARIADNE_TESTING_PROVE(maps.reaches[1u].error().raw() == FloatDP(0.0625_x, dp));
        for (SizeType i = 0u; i != maps.reaches.size(); ++i) {
            const auto* model = dynamic_cast<const NativeParameterTestDPModel*>(corrected.reaches[i].raw_pointer());
            ARIADNE_TESTING_REQUIRE(model != nullptr);
            ARIADNE_TESTING_PROVE(model->domain() == maps.reaches[i].domain());
            ARIADNE_TESTING_PROVE(same(model->model(0u).expansion(), maps.reaches[i].model(0u).expansion()));
        }
        const auto* corrected_endpoint = dynamic_cast<const NativeParameterTestDPModel*>(corrected.endpoint.raw_pointer());
        ARIADNE_TESTING_REQUIRE(corrected_endpoint != nullptr);
        ARIADNE_TESTING_PROVE(corrected_endpoint->domain() == maps.endpoint.domain());
        ARIADNE_TESTING_PROVE(same(corrected_endpoint->model(0u).expansion(), maps.endpoint.model(0u).expansion()));
        const NativeParameterErrorEnvelope malformed{{{FloatDP(0.125_x, dp)}}, {FloatDP(0.125_x, dp)}};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            native_additive_errors_fit(maps, malformed, FloatDP(1u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            assemble_native_additive_maps(maps, malformed, StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u)));
        const auto shared_points = std::make_shared<const NativeParameterAdditiveMaps>(maps);
        const auto retained = retain_native_fresh_evidence(corrected, shared_points, errors);
        ARIADNE_TESTING_REQUIRE(retained.fresh != nullptr);
        ARIADNE_TESTING_PROVE(retained.fresh->points == shared_points);
        ARIADNE_TESTING_PROVE(retained.fresh->points->endpoint.error().raw() == maps.endpoint.error().raw());
    }

    //! \brief Both Picard variants retain global proposal data at factory precision.
    void test_mp_picard_retained_proposals() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
        const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), bound};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const auto identity = MPModel::identity(initial, sweeper);
        const ValidatedVectorMultivariateFunctionPatch mapping(identity);
        const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator ordinary_solver(StepMaximumError(1e-6), dp_sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        ordinary_solver.set_function_factory(factory);
        const auto finite = prepare_mp_taylor_picard_candidate(ordinary_solver, field, mapping, chart);
        ARIADNE_TESTING_EXPECT_EQUAL(finite.updates.size(), 4u);
        GradedTaylorPicardIntegrator graded_solver(StepMaximumError(1e-6), Order(4u));
        graded_solver.set_function_factory(factory);
        graded_solver.set_maximum_error_refinement_iterations(2u);
        const auto graded = prepare_mp_graded_picard_candidate(graded_solver, field, mapping, chart);
        ARIADNE_TESTING_REQUIRE(graded.defects().updates.size() >= 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(graded.trial_radii.size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(graded.trial_radii[0u].precision(), precision);
        const ExactBoxType reference = product(initial, ExactIntervalType(-h, h), ExactBoxType(0u));
        const auto check_point = [&](const MPModel& point) {
            ARIADNE_TESTING_EXPECT_EQUAL(point.domain(), reference);
            ARIADNE_TESTING_EXPECT_EQUAL(point.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(point.model(0u).error().raw(), FloatMP(0u, precision));
        };
        const auto check_update = [&](const auto& update) {
            check_point(update.previous);
            ARIADNE_TESTING_EXPECT_EQUAL(update.defect.domain(), reference);
            ARIADNE_TESTING_EXPECT_EQUAL(update.defect.precision(), precision);
            ARIADNE_TESTING_PROVE(is_finite(update.defect.model(0u).error().raw()));
        };
        check_point(finite.point);
        check_point(graded.point());
        check_update(graded.defects().inclusion);
        for (const auto& update : finite.updates) check_update(update);
        for (const auto& update : graded.defects().updates) check_update(update);

        // At t=0 every integral update is the exact initial coordinate.
        // Its difference from the next retained point must be enclosed by
        // the retained defect, with no numerical proof inferred from this.
        const auto check_defects = [&](const auto& candidate) {
            using B = FloatMPBounds;
            for (SizeType k = 0u; k != candidate.updates.size(); ++k) {
                const auto& next = k + 1u == candidate.updates.size()
                    ? candidate.point : candidate.updates[k + 1u].previous;
                for (const B& sample : {B(0.125_x, precision), B(0.25_x, precision)}) {
                    const Vector<B> arguments{sample, B(0u, precision)};
                    ARIADNE_TESTING_PROVE(refines(sample - next(arguments)[0u],
                        candidate.updates[k].defect(arguments)[0u]));
                }
            }
        };
        check_defects(finite);
        // Use the identical retained evidence interface for the lazy
        // graded defects and the eager ordinary Picard defects.
        struct GradedDefectView {
            const std::vector<TypedPicardUpdateEvidence<MPModel>>& updates;
            const MPModel& point;
        };
        check_defects(GradedDefectView{graded.defects().updates, graded.point()});
    }

    //! \brief Finite Picard induction certifies the original MP point on exact observed rectangles.
    void test_mp_picard_induction() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), bound};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::identity(initial, sweeper));
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator solver(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            solver.set_function_factory(factory);
            const auto candidate = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart);
            const auto halves = initial.split(0u);
            for (const auto& observed : {initial, halves.first, halves.second}) {
                const auto proof = evaluate_mp_taylor_picard_observation(solver.bounder(), candidate, observed);
                ARIADNE_TESTING_REQUIRE(proof.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii.size(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii[0u].precision(), precision);
                ARIADNE_TESTING_PROVE(proof->radii[0u] > FloatMP(0u, precision));
                ARIADNE_TESTING_PROVE(is_finite(proof->radii[0u]));
                auto point = candidate.point;
                point.model(0u).set_error(FloatMPError(proof->radii[0u]));
                using B = FloatMPBounds;
                for (const auto& coordinate : {observed[0u].lower_bound(), observed[0u].upper_bound()}) {
                    const B sample(Dyadic(coordinate), precision);
                    for (const B& elapsed : {B(0u, precision), B(Dyadic(hlf(h)), precision), B(Dyadic(h), precision)}) {
                        ARIADNE_TESTING_PROVE(refines(sample * exp(elapsed),
                            point(Vector<B>{sample, elapsed})[0u]));
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(candidate.point.model(0u).error().raw(), FloatMP(0u, precision));
            }
            const ExactBoxType outside{{0.0_x, 0.25_x}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(solver.bounder(), candidate, outside));
        }
    }

    //! \brief Native supplied hard tubes retain sub-binary64 endpoints.
    void test_mp_supplied_flow_tube() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0, 0}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{64*time});
        const EulerBounder euler;
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Dyadic delta(FloatMP(0x1p-80_x, precision));
            const Dyadic edge(0.0625_x);
            const Vector<B> states{B(0u, precision)};
            const Vector<B> parameters(0u, precision);
            SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u)};
            // h*64 exceeds the Euler Lipschitz cap. The supplied tube
            // independently proves strict inclusion of [0,1/16].
            ARIADNE_TESTING_PROVE(!euler.try_compute_fixed_mp(field, states, StepSizeType(0u),
                parameters, true, h, precision).has_value());
            chart.supplied_mp_bound = Vector<B>{B(Dyadic(-1), edge + delta, precision)};
            const auto proof = try_native_solution_bound(euler, field, chart, states, parameters, precision);
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL((*proof)[0u].upper_raw(), FloatMP(edge + delta, precision));
            ARIADNE_TESTING_EXPECT_EQUAL((*proof)[0u].upper_raw().precision(), precision);
            const auto seed = picard_supplied_seed<MPModel>(chart, precision);
            ARIADNE_TESTING_REQUIRE(seed.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL((*seed)[0u].upper_bound().raw(), (*proof)[0u].upper_raw());

            chart.supplied_mp_bound = Vector<B>{B(Dyadic(-1), edge - delta, precision)};
            ARIADNE_TESTING_PROVE(!try_native_solution_bound(euler, field, chart, states, parameters, precision).has_value());
            // A DP proof must not silently ignore the native constraint.
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                try_native_solution_bound(euler, field, chart, initial));
            chart.supplied_bound = UpperBoxType{{-1, 1}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                try_native_solution_bound(euler, field, chart, states, parameters, precision));
            chart.supplied_bound.reset();
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            chart.supplied_mp_bound = Vector<B>{B(Dyadic(-1), edge + delta, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                try_native_solution_bound(euler, field, chart, states, parameters, precision));
        }
    }

    //! \brief Inspect stored polynomials from the actual graded producer recurrence.
    template<class Raw, class Model>
    void check_graded_picard_stabilisation(typename Raw::PrecisionType precision) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
        const auto generate = [&](const ValidatedVectorMultivariateFunction& vf,
                                  const SeriesFlowChart& local_chart, const Raw& threshold,
                                  DegreeType graded_order = 2u) {
            const Sweeper<Raw> sweeper = GradedThresholdSweeper<Raw>(precision, 2u, threshold);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(Model::identity(local_chart.initial, sweeper));
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(graded_order));
            solver.set_function_factory(factory);
            solver.set_maximum_error_refinement_iterations(1u);
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return prepare_dp_graded_picard_candidate(solver, vf, mapping, local_chart);
            else {
                return prepare_mp_graded_picard_candidate(solver, vf, mapping, local_chart);
            }
        };
        const auto equal_point = [](const Model& a, const Model& b) {
            if (a.precision() != b.precision() || !definitely(a.domain() == b.domain()) ||
                a.result_size() != b.result_size())
                return false;
            for (SizeType i = 0u; i != a.result_size(); ++i)
                if (!same(a.model(i).expansion(), b.model(i).expansion())) return false;
            return true;
        };
        const auto check_stationary = [&](const auto& candidate) {
            ARIADNE_TESTING_REQUIRE(candidate.previous().size() == 2u);
            ARIADNE_TESTING_PROVE(equal_point(candidate.previous()[0u], candidate.previous()[1u]));
            ARIADNE_TESTING_PROVE(equal_point(candidate.previous()[1u], candidate.point()));
        };
        const Raw zero(0u, precision);
        // Linear dyadic field, matching seed centre, hard degree two and
        // zero threshold: all retained coefficients are exactly representable.
        AffineStepProfile changing_radius_profile;
        const auto candidate = [&]() {
            ScopedAffineStepProfile scope(&changing_radius_profile);
            return generate(field, chart, zero);
        }();
        check_stationary(candidate);
        // Equal centres alone are not a licence to reuse the swept image.
        ARIADNE_TESTING_PROVE(candidate.native_trial_radii[0u] != candidate.native_update_radii.front()[0u]);
        const auto recurrence_stage = static_cast<std::size_t>(AffineProfileStage::SeriesRecurrence);
        ARIADNE_TESTING_EXPECT_EQUAL(changing_radius_profile.measurements[recurrence_stage].calls, 4u);

        // G4 comparison: prepare a bounded integral-image replay for the
        // actual stationary linear point, but do not replace the primary
        // swept recurrence. The cached defect is T(P)-P on the wide chart.
        // Every input radius must stay inside the state rectangle used for
        // the Jacobian. Compare with the real retained native updates.
        {
            using B = typename Model::ValidatedNumericType;
            const auto& point = candidate.point();
            const Sweeper<Raw> defect_sweeper = GradedThresholdSweeper<Raw>(precision, 2u, zero);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(defect_sweeper));
            const auto identity = factory.create_projection(point.domain(), range(0u, point.result_size()));
            const auto suffix = factory.create_projection(point.domain(), picard_argument_suffix(field, chart));
            const TypedGradedPicardRecurrence<Model> swept_recurrence(field,
                native_picard_model<Model>(identity), native_picard_model<Model>(suffix),
                std::vector<Model>{point}, point, defect_sweeper);
            const auto& swept = swept_recurrence.defects().inclusion;
            const auto& unswept = candidate.defects().inclusion;
            ARIADNE_TESTING_PROVE(same_picard_model(swept.previous, unswept.previous));
            // The order-two primary point has a genuine cubic time tail
            // in its integral image. The auxiliary policy must retain its
            // enclosure as a positive remainder rather than dropping it.
            ARIADNE_TESTING_PROVE(swept.defect.model(0u).error().raw() > zero);
            for (const auto& term : swept.defect.model(0u).expansion())
                ARIADNE_TESTING_PROVE(term.index().degree() <= 2u);
            const Raw replay_duration(Dyadic(h), precision);
            const std::vector<Raw> cap{Raw(0.125_x, precision)};
            for (const bool use_swept_defect : {false, true}) {
                const auto& inclusion = use_swept_defect ? swept : unswept;
                for (const auto defect_method : {BoundingMethod::Bernstein, BoundingMethod::Taylor}) {
                    if (use_swept_defect && defect_method == BoundingMethod::Bernstein) continue;
                    AffineStepProfile replay_profile;
                    auto replay = [&]() {
                        ScopedAffineStepProfile scope(&replay_profile);
                        return prepare_picard_bounded_image_replay(field, inclusion, replay_duration, cap, defect_method);
                    }();
                    ARIADNE_TESTING_REQUIRE(replay.has_value());
                    ARIADNE_TESTING_PROVE(!replay->apply({Raw(0.25_x, precision)}).has_value());
                    ARIADNE_TESTING_PROVE(!prepare_picard_bounded_image_replay(field, inclusion,
                        Raw(0.015625_x, precision), cap, defect_method).has_value());
                    const auto* input = &candidate.native_trial_radii;
                    for (SizeType k = 0u; k != candidate.native_update_radii.size(); ++k) {
                        std::optional<std::vector<Raw>> image;
                        {
                            ScopedAffineStepProfile scope(&replay_profile);
                            image = replay->apply(*input);
                        }
                        ARIADNE_TESTING_REQUIRE(image.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL((*image)[0u].precision(), precision);
                        // Analytic image for a continuous input P plus a constant
                        // perturbation of either sign. Test both sides of the
                        // integration anchor on the complete native chart.
                        auto enclosed = inclusion.previous;
                        enclosed.model(0u).set_error(Error<Raw>((*image)[0u]));
                        const B initial_value(0.1875_x, precision);
                        for (const B& elapsed : {B(-0.015625_x, precision), B(0.015625_x, precision)}) {
                            for (const B& perturbation : {B(-(*input)[0u]), B((*input)[0u])}) {
                                const B expected = initial_value * (B(1u, precision) + elapsed +
                                    sqr(elapsed) / B(2u, precision) +
                                    sqr(elapsed) * elapsed / B(6u, precision)) + perturbation * elapsed;
                                ARIADNE_TESTING_PROVE(refines(expected, enclosed(Vector<B>{initial_value, elapsed})[0u]));
                            }
                        }
                        ARIADNE_TESTING_NOTE("Picard fixed-centre replay: precision=" << precision
                            << " update=" << k << " replay=" << (*image)[0u]
                            << " native=" << candidate.native_update_radii[k][0u]);
                        input = &candidate.native_update_radii[k];
                    }
                    const auto point_stage = static_cast<std::size_t>(AffineProfileStage::PicardPointRange);
                    const auto jacobian_stage = static_cast<std::size_t>(AffineProfileStage::PicardJacobian);
                    const auto defect_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectRange);
                    ARIADNE_TESTING_EXPECT_EQUAL(replay_profile.measurements[point_stage].calls, 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(replay_profile.measurements[jacobian_stage].calls, 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(replay_profile.measurements[defect_stage].calls, 1u);
                }
            }
            // An analytic field on a point independent of time exercises
            // approximation and sweeping together, with an independent
            // exact integral formula on both sides of the time anchor.
            const ValidatedVectorMultivariateFunction analytic(EffectiveVectorMultivariateFunction{sin(x)});
            const auto& fixed = native_picard_model<Model>(identity);
            const TypedGradedPicardRecurrence<Model> analytic_recurrence(analytic,
                fixed, native_picard_model<Model>(suffix), std::vector<Model>{fixed}, fixed, defect_sweeper);
            const auto analytic_replay = prepare_picard_bounded_image_replay(analytic,
                analytic_recurrence.defects().inclusion, replay_duration, cap, BoundingMethod::Taylor);
            ARIADNE_TESTING_REQUIRE(analytic_replay.has_value());
            const auto analytic_radii = analytic_replay->apply(cap);
            ARIADNE_TESTING_REQUIRE(analytic_radii.has_value());
            auto analytic_image = fixed;
            analytic_image.model(0u).set_error(Error<Raw>((*analytic_radii)[0u]));
            const B initial_value(0.1875_x, precision);
            for (const B& elapsed : {B(-0.03125_x, precision), B(0.03125_x, precision)}) {
                for (const B& perturbation : {B(-cap[0u]), B(cap[0u])}) {
                    const B expected = initial_value + elapsed * sin(initial_value + perturbation);
                    ARIADNE_TESTING_PROVE(refines(expected, analytic_image(Vector<B>{initial_value, elapsed})[0u]));
                }
            }
        }
        // A constant field has an exact stationary integral image, so the
        // full-chart existence certificate must succeed even at zero radius.
        const ValidatedVectorMultivariateFunction constant_field(EffectiveVectorMultivariateFunction{x * 0u + 0.125_x});
        const auto exact_candidate = generate(constant_field, chart, zero);
        // Increasing the requested order must not force repeated evaluations
        // of an already fixed tube. The mandatory validation is still actual.
        AffineStepProfile higher_order_profile;
        const auto higher_order = [&]() {
            ScopedAffineStepProfile scope(&higher_order_profile);
            return generate(constant_field, chart, zero, 5u);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(higher_order_profile.measurements[recurrence_stage].calls, 3u);
        const auto check_exact_recurrence = [&](const auto& actual, const auto& expected) {
            ARIADNE_TESTING_PROVE(same_picard_model(actual.point(), expected.point()));
            ARIADNE_TESTING_REQUIRE(actual.previous().size() == expected.previous().size());
            ARIADNE_TESTING_REQUIRE(actual.native_trial_radii.size() == expected.native_trial_radii.size());
            ARIADNE_TESTING_REQUIRE(actual.native_update_radii.size() == expected.native_update_radii.size());
            for (SizeType i = 0u; i != actual.native_trial_radii.size(); ++i)
                ARIADNE_TESTING_PROVE(actual.native_trial_radii[i] == expected.native_trial_radii[i]);
            for (SizeType k = 0u; k != actual.previous().size(); ++k) {
                ARIADNE_TESTING_PROVE(same_picard_model(actual.previous()[k], expected.previous()[k]));
                ARIADNE_TESTING_REQUIRE(actual.native_update_radii[k].size() == expected.native_update_radii[k].size());
                for (SizeType i = 0u; i != actual.native_update_radii[k].size(); ++i)
                    ARIADNE_TESTING_PROVE(actual.native_update_radii[k][i] == expected.native_update_radii[k][i]);
            }
        };
        check_exact_recurrence(higher_order, exact_candidate);
        AffineStepProfile longer_order_profile;
        const auto longer_order = [&]() {
            ScopedAffineStepProfile scope(&longer_order_profile);
            return generate(constant_field, chart, zero, 8u);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(longer_order_profile.measurements[recurrence_stage].calls, 3u);
        check_exact_recurrence(longer_order, exact_candidate);
        const auto direct = [](const auto& proposal) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return evaluate_dp_graded_picard_direct(proposal);
            else
                return evaluate_mp_graded_picard_direct(proposal);
        };
        const auto proof = direct(exact_candidate);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        using B = typename Model::ValidatedNumericType;
        auto certified = exact_candidate.point();
        certified.model(0u).set_error(Error<Raw>(proof->radii[0u]));
        for (const auto& endpoint : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
            const B sample(Dyadic(endpoint), precision);
            for (const B& elapsed : {B(0u, precision), B(Dyadic(h), precision)}) {
                const auto expected = sample + B(0.125_x, precision) * elapsed;
                ARIADNE_TESTING_PROVE(refines(expected, certified(Vector<B>{sample, elapsed})[0u]));
                ARIADNE_TESTING_PROVE(refines(expected, cast_singleton(proof->solution_bound[0u])));
            }
        }
        // Exercise the real type-erased producer, including the complete
        // additive envelope and the active transaction budget. No fallback
        // defect ranges are needed for this exact full-chart certificate.
        {
            const Sweeper<Raw> sweeper = GradedThresholdSweeper<Raw>(precision, 2u, zero);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(sweeper));
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(2u));
            solver.set_function_factory(factory);
            solver.set_maximum_error_refinement_iterations(1u);
            const Raw limit(0x1p-20_x, precision);
            const auto producer = [&]() {
                if constexpr (std::is_same_v<Raw, FloatDP>)
                    return NumericalProducerTestAccess::producer(solver);
                else
                    return NumericalProducerTestAccess::producer(solver, limit);
            }();
            const ValidatedIntegrationRequest request(constant_field, exact_candidate.mapping, suggest(h));
            AffineStepProfile generation_profile;
            const auto prepared = [&]() {
                ScopedAffineStepProfile scope(&generation_profile);
                return producer->generate(
                    FixedNumericalRequest(NumericalProducerTestAccess::fixed_request(request)), 0u, std::nullopt);
            }();
            const auto auxiliary_stage = static_cast<std::size_t>(AffineProfileStage::PicardAuxiliary);
            ARIADNE_TESTING_EXPECT_EQUAL(generation_profile.measurements[auxiliary_stage].calls, 0u);
            // Two configured graded iterations, one actual validation
            // image, and one logical refinement reusing the exact image.
            ARIADNE_TESTING_EXPECT_EQUAL(generation_profile.measurements[recurrence_stage].calls, 3u);
            ARIADNE_TESTING_EXPECT_EQUAL(exact_candidate.previous().size(), 2u);
            ARIADNE_TESTING_PROVE(exact_candidate.native_trial_radii[0u] ==
                                  exact_candidate.native_update_radii.front()[0u]);
            ARIADNE_TESTING_REQUIRE(prepared != nullptr);
            const auto certify_profiled = [&](const ExactBoxType& domain, const std::optional<Raw>& budget,
                                               bool strict, AffineStepProfile& profile) {
                ScopedAffineStepProfile scope(&profile);
                return producer->certify_with_budget(*prepared, domain, budget, strict);
            };
            const auto defect_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectRange);
            const auto construction_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectConstruction);
            AffineStepProfile root_profile;
            const auto root = certify_profiled(initial, std::optional<Raw>(limit), false, root_profile);
            ARIADNE_TESTING_PROVE(native_parameter_proof_status(root, std::optional<Raw>(limit)) ==
                                  NativeParameterProofStatus::Certified);
            ARIADNE_TESTING_EXPECT_EQUAL(root_profile.measurements[defect_stage].calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(root_profile.measurements[auxiliary_stage].calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(root_profile.measurements[construction_stage].calls, 0u);

            // Strict zero is deliberately impossible: even a valid direct
            // proof must try the fallback on the same candidate and domain.
            AffineStepProfile strict_profile;
            const auto strict_proof = certify_profiled(initial, std::optional<Raw>(zero), true, strict_profile);
            ARIADNE_TESTING_PROVE(native_parameter_proof_status(strict_proof, std::optional<Raw>(zero), true) ==
                                  NativeParameterProofStatus::AboveTolerance);
            ARIADNE_TESTING_PROVE(strict_profile.measurements[defect_stage].calls > 0u);
            // The constant-field points and defects are identical: one
            // auxiliary integral and one observed kernel suffice for every
            // remainder update, including the initial self-inclusion.
            ARIADNE_TESTING_EXPECT_EQUAL(strict_profile.measurements[auxiliary_stage].calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(strict_profile.measurements[defect_stage].calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(strict_profile.measurements[construction_stage].calls, 1u);

            AffineStepProfile leaf_profile;
            const auto leaf = certify_profiled(initial.split(0u).first, std::optional<Raw>(limit), false, leaf_profile);
            ARIADNE_TESTING_PROVE(native_parameter_proof_status(leaf, std::optional<Raw>(limit)) ==
                                  NativeParameterProofStatus::Certified);
            ARIADNE_TESTING_PROVE(leaf_profile.measurements[defect_stage].calls > 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaf_profile.measurements[auxiliary_stage].calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaf_profile.measurements[construction_stage].calls, 0u);
        }

        const auto& stationary_defects = exact_candidate.defects();
        ARIADNE_TESTING_EXPECT_EQUAL(stationary_defects.updates.size(), exact_candidate.previous().size());
        for (const auto& evidence : stationary_defects.updates) {
            ARIADNE_TESTING_PROVE(same_picard_model(evidence.previous, stationary_defects.inclusion.previous));
            ARIADNE_TESTING_PROVE(same_picard_model(evidence.defect, stationary_defects.inclusion.defect));
        }

        auto inadmissible = exact_candidate;
        inadmissible.reference_chart.supplied_bound = UpperBoxType(initial);
        ARIADNE_TESTING_PROVE(!direct(inadmissible).has_value());
        auto mismatched_trial = exact_candidate;
        mismatched_trial.trial_radii[0u] = Raw(0.125_x, precision);
        ARIADNE_TESTING_PROVE(!direct(mismatched_trial).has_value());
        auto insufficient_image = exact_candidate;
        insufficient_image.native_update_radii[0u][0u] = Raw(0.125_x, precision);
        ARIADNE_TESTING_PROVE(!direct(insufficient_image).has_value());

        ARIADNE_TESTING_REQUIRE(candidate.native_update_radii.size() == candidate.previous().size());
        for (const auto& radii : candidate.native_update_radii) {
            ARIADNE_TESTING_REQUIRE(radii.size() == 1u);
            ARIADNE_TESTING_PROVE(radii[0u].precision() == precision);
            ARIADNE_TESTING_PROVE(is_finite(radii[0u]));
            ARIADNE_TESTING_PROVE(radii[0u] >= zero);
        }
        // A degree/term-count match alone would not detect a changed coefficient.
        auto shifted = candidate.point();
        const MultiIndex constant_index(shifted.argument_size());
        auto& expansion = shifted.model(0u).expansion();
        expansion.set(constant_index, Raw(0.5_x, precision));
        ARIADNE_TESTING_PROVE(!equal_point(candidate.point(), shifted));
        ARIADNE_TESTING_PROVE(same_picard_model(candidate.point(), candidate.point()));
        ARIADNE_TESTING_PROVE(!same_picard_model(candidate.point(), shifted));
        auto different_error = candidate.point();
        different_error.model(0u).set_error(Error<Raw>(Raw(0.03125_x, precision)));
        ARIADNE_TESTING_PROVE(!same_picard_model(candidate.point(), different_error));

        // A non-centred supplied seed delays stationarity: the order-two
        // time-squared coefficient still depends on the seed's centre.
        auto offset_chart = chart;
        offset_chart.supplied_bound = UpperBoxType{{0.0_x, 0.5_x}};
        const auto offset = generate(field, offset_chart, zero);
        ARIADNE_TESTING_REQUIRE(offset.previous().size() == 2u);
        ARIADNE_TESTING_PROVE(!equal_point(offset.previous()[0u], offset.previous()[1u]));
        ARIADNE_TESTING_PROVE(equal_point(offset.previous()[1u], offset.point()));
        // The first update changes the target despite sharing the initial
        // integral. The second changes the integral despite a fixed target.
        // Neither may reuse the preceding complete defect.
        AffineStepProfile offset_defect_profile;
        {
            ScopedAffineStepProfile scope(&offset_defect_profile);
            const auto& evidence = offset.defects();
            ARIADNE_TESTING_REQUIRE(evidence.updates.size() == offset.previous().size());
            for (SizeType k = 0u; k != evidence.updates.size(); ++k)
                ARIADNE_TESTING_PROVE(same_picard_model(evidence.updates[k].previous, offset.previous()[k]));
        }
        const auto auxiliary_stage = static_cast<std::size_t>(AffineProfileStage::PicardAuxiliary);
        const auto construction_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectConstruction);
        ARIADNE_TESTING_EXPECT_EQUAL(offset_defect_profile.measurements[auxiliary_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(offset_defect_profile.measurements[construction_stage].calls, 3u);

        // The self-inclusion and first update share the point but not the
        // defect. The next update changes the point: rebuild its Jacobian.
        // Compare every retained kernel against independent full preparation
        // on the same observation, including its upward radius application.
        const auto& offset_evidence = offset.defects();
        const auto observation_tube = product(initial, chart.time, chart.parameters);
        const typename Model::RangeType observation_states(*offset_chart.supplied_bound, precision);
        const Raw duration(Dyadic(h), precision);
        const std::vector<Raw> input_radii{Raw(0.125_x, precision)};
        AffineStepProfile kernel_profile;
        auto kernel = [&]() {
            ScopedAffineStepProfile scope(&kernel_profile);
            return prepare_picard_radius_kernel(field, offset_evidence.inclusion,
                observation_tube, observation_states, duration);
        }();
        ARIADNE_TESTING_REQUIRE(kernel.has_value());
        const auto* previous_evidence = &offset_evidence.inclusion;
        for (const auto& update : offset_evidence.updates) {
            {
                ScopedAffineStepProfile scope(&kernel_profile);
                ARIADNE_TESTING_REQUIRE(refresh_picard_radius_kernel(*kernel, field, *previous_evidence,
                    update, observation_tube, observation_states, duration));
            }
            const auto fresh = prepare_picard_radius_kernel(field, update,
                observation_tube, observation_states, duration);
            ARIADNE_TESTING_REQUIRE(fresh.has_value());
            ARIADNE_TESTING_REQUIRE(kernel->derivatives.size() == fresh->derivatives.size());
            ARIADNE_TESTING_REQUIRE(kernel->defects.size() == fresh->defects.size());
            for (SizeType j = 0u; j != fresh->derivatives.size(); ++j)
                ARIADNE_TESTING_PROVE(kernel->derivatives[j] == fresh->derivatives[j]);
            for (SizeType j = 0u; j != fresh->defects.size(); ++j)
                ARIADNE_TESTING_PROVE(kernel->defects[j] == fresh->defects[j]);
            const auto reused_radii = kernel->apply(input_radii);
            const auto fresh_radii = fresh->apply(input_radii);
            ARIADNE_TESTING_REQUIRE(reused_radii.has_value() && fresh_radii.has_value());
            ARIADNE_TESTING_REQUIRE(reused_radii->size() == fresh_radii->size());
            for (SizeType j = 0u; j != fresh_radii->size(); ++j)
                ARIADNE_TESTING_PROVE((*reused_radii)[j] == (*fresh_radii)[j]);
            previous_evidence = &update;
        }
        const auto point_range_stage = static_cast<std::size_t>(AffineProfileStage::PicardPointRange);
        const auto jacobian_stage = static_cast<std::size_t>(AffineProfileStage::PicardJacobian);
        const auto defect_range_stage = static_cast<std::size_t>(AffineProfileStage::PicardDefectRange);
        ARIADNE_TESTING_EXPECT_EQUAL(kernel_profile.measurements[point_range_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(kernel_profile.measurements[jacobian_stage].calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(kernel_profile.measurements[defect_range_stage].calls, 3u);

        // A positive absolute threshold actually removes a retained term.
        // Test the observed centre equality independently of the zero-threshold run.
        const auto thresholded = generate(field, chart, Raw(0x1p-12_x, precision));
        check_stationary(thresholded);
        ARIADNE_TESTING_PROVE(!equal_point(candidate.point(), thresholded.point()));
        ARIADNE_TESTING_PROVE(thresholded.point().model(0u).number_of_terms() <
                              candidate.point().model(0u).number_of_terms());

        // Test every output component of a coupled nonlinear polynomial.
        const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto v = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction coupled(EffectiveVectorMultivariateFunction{sqr(u), u + v});
        const SeriesFlowChart coupled_chart{ExactBoxType{{0.125_x, 0.25_x}, {0.25_x, 0.375_x}},
                                            ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
        const auto nonlinear = generate(coupled, coupled_chart, zero);
        check_stationary(nonlinear);
        auto changed_second = nonlinear.point();
        const MultiIndex second_constant(changed_second.argument_size());
        changed_second.model(1u).expansion().set(second_constant, Raw(0.5_x, precision));
        ARIADNE_TESTING_PROVE(!equal_point(nonlinear.point(), changed_second));

        // Direct inclusion must distinguish a changed centre from a
        // smaller radius. Use exactly representable differences on the
        // actual candidate's normalised chart.
        const std::vector<Raw> narrow{Raw(0.03125_x, precision)};
        const std::vector<Raw> wide{Raw(0.125_x, precision)};
        const std::vector<Raw> equal{Raw(0.0625_x, precision)};
        ARIADNE_TESTING_PROVE(picard_tube_refines(candidate.point(), narrow, candidate.point(), wide));
        ARIADNE_TESTING_PROVE(picard_tube_refines(candidate.point(), equal, candidate.point(), equal));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(candidate.point(), wide, candidate.point(), narrow));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(shifted, narrow, candidate.point(), wide));

        auto slightly_shifted = candidate.point();
        ARIADNE_TESTING_PROVE(candidate.point().model(0u).expansion().get(constant_index) == Raw(0.1875_x, precision));
        slightly_shifted.model(0u).expansion().set(constant_index, Raw(0.21875_x, precision));
        ARIADNE_TESTING_PROVE(!equal_point(candidate.point(), slightly_shifted));
        ARIADNE_TESTING_PROVE(picard_tube_refines(slightly_shifted, narrow, candidate.point(), wide));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(slightly_shifted, equal, candidate.point(), equal));
        auto nonpoint = candidate.point();
        nonpoint.model(0u).set_error(Error<Raw>(narrow[0u]));
        ARIADNE_TESTING_PROVE(!picard_tube_refines(nonpoint, narrow, candidate.point(), wide));
        const std::vector<Raw> missing;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            picard_tube_refines(candidate.point(), missing, candidate.point(), wide));

        // Analytic composition can depend on the input remainder through
        // approximation choices. Observe actual centre equality, without
        // imposing the polynomial-case hypothesis on this field.
        const ValidatedVectorMultivariateFunction analytic(EffectiveVectorMultivariateFunction{sin(x)});
        const auto analytic_candidate = generate(analytic, chart, zero);
        ARIADNE_TESTING_REQUIRE(analytic_candidate.previous().size() == 2u);
        ARIADNE_TESTING_REQUIRE(analytic_candidate.native_update_radii.size() == 2u);
        const bool stationary = equal_point(analytic_candidate.previous()[0u],
                                            analytic_candidate.previous()[1u]);
        const bool inclusion = picard_tube_refines(analytic_candidate.previous()[1u],
            analytic_candidate.native_update_radii[0u], analytic_candidate.previous()[0u],
            analytic_candidate.trial_radii);
        ARIADNE_TESTING_NOTE("Analytic graded Picard: precision=" << precision
            << " stationary=" << stationary << " direct inclusion=" << inclusion);
        if (stationary) {
            ARIADNE_TESTING_EXPECT_EQUAL(inclusion,
                definitely(analytic_candidate.native_update_radii[0u][0u] <= analytic_candidate.trial_radii[0u]));
        }

    }

    void test_graded_picard_stabilisation() {
        check_graded_picard_stabilisation<FloatDP, ValidatedVectorMultivariateTaylorFunctionModelDP>(dp);
        check_graded_picard_stabilisation<FloatMP, ValidatedVectorMultivariateTaylorFunctionModelMP>(MultiplePrecision(128_bits));
    }

    //! \brief Native graded Picard proves its own invariant tube and refinement.
    void test_mp_graded_picard_induction() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::identity(initial, sweeper));
            GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(2u));
            solver.set_function_factory(factory);
            solver.set_maximum_error_refinement_iterations(2u);
            const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
            const auto candidate = prepare_mp_graded_picard_candidate(solver, field, mapping, chart);
            const auto halves = initial.split(0u);
            for (const auto& observed : {initial, halves.first, halves.second}) {
                const auto proof = evaluate_mp_graded_picard_observation(candidate, observed);
                ARIADNE_TESTING_REQUIRE(proof.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii.size(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->radii[0u].precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->solution_bound[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(proof->solution_bound[0u].upper_bound().raw().precision(), precision);
                ARIADNE_TESTING_PROVE(is_finite(proof->radii[0u]));
                ARIADNE_TESTING_PROVE(proof->radii[0u] > FloatMP(0u, precision));
                auto point = candidate.point();
                point.model(0u).set_error(FloatMPError(proof->radii[0u]));
                using B = FloatMPBounds;
                for (const auto& coordinate : {observed[0u].lower_bound(), observed[0u].upper_bound()}) {
                    const B sample(Dyadic(coordinate), precision);
                    for (const B& elapsed : {B(0u, precision), B(Dyadic(hlf(h)), precision), B(Dyadic(h), precision)}) {
                        const B expected = sample * exp(elapsed);
                        ARIADNE_TESTING_PROVE(refines(expected, point(Vector<B>{sample, elapsed})[0u]));
                        ARIADNE_TESTING_PROVE(refines(expected, cast_singleton(proof->solution_bound[0u])));
                    }
                }
                ARIADNE_TESTING_EXPECT_EQUAL(candidate.point().model(0u).error().raw(), FloatMP(0u, precision));
            }
            const ExactBoxType outside{{0.0_x, 0.25_x}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_graded_picard_observation(candidate, outside));
            auto inadmissible = candidate;
            inadmissible.reference_chart.supplied_bound = UpperBoxType(initial);
            ARIADNE_TESTING_EXPECT_EQUAL(evaluate_mp_graded_picard_observation(inadmissible, initial).has_value(), false);
            // Change only the hard tube, retaining the actual generated
            // invariant tube and recurrence. Distinguish exact equality
            // from a sub-binary64 tightening of the upper endpoint.
            const auto root_proof = evaluate_mp_graded_picard_observation(candidate, initial);
            ARIADNE_TESTING_REQUIRE(root_proof.has_value());
            const auto lower = Dyadic(root_proof->solution_bound[0u].lower_bound().raw());
            const auto upper = Dyadic(root_proof->solution_bound[0u].upper_bound().raw());
            const Dyadic delta(FloatMP(0x1p-80_x, precision));
            auto native_limited = candidate;
            native_limited.reference_chart.supplied_mp_bound = Vector<FloatMPBounds>{
                FloatMPBounds(lower, upper, precision)};
            ARIADNE_TESTING_PROVE(evaluate_mp_graded_picard_observation(native_limited, initial).has_value());
            native_limited.reference_chart.supplied_mp_bound = Vector<FloatMPBounds>{
                FloatMPBounds(lower, upper - delta, precision)};
            ARIADNE_TESTING_PROVE(!evaluate_mp_graded_picard_observation(native_limited, initial).has_value());
            auto insufficient = candidate;
            insufficient.trial_radii[0u] = FloatMP(0u, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(evaluate_mp_graded_picard_observation(insufficient, initial).has_value(), false);
        }
    }

    //! \brief Distinguish the DP Taylor subdomain from the native Picard observation.
    void test_mp_picard_native_observation() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using RangeBox = MPModel::RangeType;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const ExactBoxType carried{{0.125_x, 0.1875_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto domain = product(carried, parameters);
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto q = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*q});
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), parameters, std::nullopt};
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = MPModel::identity(domain, sweeper);
            const B shift(0x1p-70_x, precision);
            const MPModel mapping({coordinates[0u] + shift});
            const MPModel conditioning({coordinates[1u]});
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const auto a = prepare_mp_taylor_picard_candidate(ordinary, field, erased, chart);
            const auto b = prepare_mp_graded_picard_candidate(graded, field, erased, chart);
            // A malformed global error must never tighten the native proof,
            // even if the arithmetic of all generated maps is correct.
            ARIADNE_TESTING_REQUIRE(a.global_errors.has_value());
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            auto malformed = a;
            malformed.global_errors = std::vector<FloatMP>{FloatMP(0u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(ordinary.bounder(), malformed, initial));
            malformed.global_errors = std::vector<FloatMP>{FloatMP(-1, precision)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(ordinary.bounder(), malformed, initial));
            malformed.global_errors = std::vector<FloatMP>{};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_taylor_picard_observation(ordinary.bounder(), malformed, initial));

            auto malformed_graded = b;
            malformed_graded.trial_radii = std::vector<FloatMP>{FloatMP(0u, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                evaluate_mp_graded_picard_observation(malformed_graded, initial));
            const auto halves = domain.split(0u);
            for (const auto& leaf : {domain, halves.first, halves.second}) {
                const auto states = carried_argument_range(mapping, domain, leaf);
                const auto params = carried_conditioning_range(conditioning, parameters, domain, leaf);
                const auto enclosing = enclosing_function_chart(states, initial, precision);
                ARIADNE_TESTING_PROVE(Dyadic(enclosing[0u].lower_bound()) < Dyadic(states[0u].lower_bound().raw()));
                ARIADNE_TESTING_PROVE(Dyadic(enclosing[0u].upper_bound()) > Dyadic(states[0u].upper_bound().raw()));
                const auto ap = evaluate_mp_taylor_picard_native_observation(ordinary.bounder(), a, states, params);
                const auto bp = evaluate_mp_graded_picard_native_observation(b, states, params);
                ARIADNE_TESTING_REQUIRE(ap.has_value());
                ARIADNE_TESTING_REQUIRE(bp.has_value());
                // The existence proof must use the actual native carried
                // rectangle, not the outward DP subdomain of the Taylor model.
                const auto direct = ordinary.bounder().try_compute_fixed_mp(field,
                    cast_singleton(states), StepSizeType(0u), cast_singleton(params), false, h, precision);
                ARIADNE_TESTING_REQUIRE(direct.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(ap->solution_bound.dimension(), direct->size());
                for (SizeType i = 0u; i != direct->size(); ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(ap->solution_bound[i].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(ap->solution_bound[i].upper_bound().raw().precision(), precision);
                    ARIADNE_TESTING_PROVE(refines(cast_singleton(ap->solution_bound[i]), (*direct)[i]));
                    ARIADNE_TESTING_PROVE(refines((*direct)[i], cast_singleton(ap->solution_bound[i])));
                }
                auto pa = a.point;
                auto pb = b.point();
                pa.model(0u).set_error(FloatMPError(ap->radii[0u]));
                pb.model(0u).set_error(FloatMPError(bp->radii[0u]));
                ARIADNE_TESTING_EXPECT_EQUAL(ap->radii[0u].precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(bp->radii[0u].precision(), precision);
                for (const auto& endpoint : {leaf[0u].lower_bound(), leaf[0u].upper_bound()}) {
                    const B sample = B(Dyadic(endpoint), precision) + shift;
                    for (const auto& parameter : {leaf[1u].lower_bound(), leaf[1u].upper_bound()}) {
                        const B param(Dyadic(parameter), precision);
                        const B elapsed(Dyadic(h), precision);
                        const B expected = sample * exp(param * elapsed);
                        ARIADNE_TESTING_PROVE(refines(expected, pa(Vector<B>{sample, elapsed, param})[0u]));
                        ARIADNE_TESTING_PROVE(refines(expected, pb(Vector<B>{sample, elapsed, param})[0u]));
                    }
                }
            }
            const RangeBox outside(UpperBoxType(ExactBoxType{{0.0_x, 0.25_x}}), precision);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                enclosing_function_chart(outside, initial, precision));
        }
    }

    //! \brief Reject mixed precision before the shared Picard Jacobian arithmetic.
    void test_mp_picard_propagation_precision() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using RangeBox = MPModel::RangeType;
        const ExactBoxType initial{{0.125_x, 0.25_x}}, parameters{{0.5_x, 0.75_x}};
        const StepSizeType h(0.03125_x);
        const auto tube = product(initial, ExactIntervalType(0u, h), parameters);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*p});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto coordinates = MPModel::identity(tube, TrivialSweeper<FloatMP>(precision));
            const MPModel point({coordinates[0u]});
            const MPModel defect({coordinates[0u] - coordinates[0u]});
            const TypedPicardUpdateEvidence<MPModel> update{point, defect};
            const RangeBox states(UpperBoxType(initial), precision);
            const RangeBox params(UpperBoxType(parameters), precision);
            const RangeBox wrong_states(UpperBoxType(initial), other);
            const RangeBox wrong_params(UpperBoxType(parameters), other);
            const FloatMP duration(Dyadic(h), precision), radius(0.125_x, precision);
            const std::vector<FloatMP> errors{radius};
            const auto next = picard_propagate(field, update, tube, states, duration, errors, &params);
            ARIADNE_TESTING_REQUIRE(next.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(next->size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL((*next)[0u].precision(), precision);
            // The defect is zero and the state derivative is p in [1/2,3/4].
            ARIADNE_TESTING_PROVE((*next)[0u] >= FloatMP(0.0029296875_x, precision));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, wrong_states, duration, errors, &params));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, states, duration, errors, &wrong_params));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, states, FloatMP(Dyadic(h), other), errors, &params));
            const std::vector<FloatMP> wrong_errors{FloatMP(0.125_x, other)};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, update, tube, states, duration, wrong_errors, &params));
            const auto wrong_coordinates = MPModel::identity(tube, TrivialSweeper<FloatMP>(other));
            const TypedPicardUpdateEvidence<MPModel> wrong_update{point,
                MPModel({wrong_coordinates[0u] - wrong_coordinates[0u]})};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                picard_propagate(field, wrong_update, tube, states, duration, errors, &params));
        }
    }

    //! \brief Exercise the same covering, proposal feedback and restart driver in MP.
    void test_mp_native_trial_feedback_restart() {
        using namespace Ariadne::IntegrationDetail;
        using Feedback = TypedNativeProposalFeedback<FloatMP>;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using Plan = TypedNativeParameterRestartPlan<FloatMP>;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP base(0.125_x, precision), tiny(0x1p-70_x, precision);
            const auto limit = add(up, base, tiny);
            const auto above = add(up, limit, tiny);
            SizeType epoch = 0u, generations = 0u, proofs = 0u, completions = 0u;
            const auto prepare = [&](const StepSizeType& duration, SizeType slot,
                                     const std::optional<Feedback>& feedback) {
                ++generations;
                ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                ARIADNE_TESTING_EXPECT_EQUAL(feedback.has_value(), slot != 0u);
                if (slot != 0u) {
                    ARIADNE_TESTING_REQUIRE(feedback.has_value());
                    ARIADNE_TESTING_PROVE(feedback->generated);
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_status.value(), NativeParameterProofStatus::AboveTolerance);
                    ARIADNE_TESTING_REQUIRE(feedback->root_errors.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u], above);
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u].precision(), precision);
                }
                const auto mapping = ValidatedVectorMultivariateTaylorFunctionModelMP::identity(
                    chart, TrivialSweeper<FloatMP>(precision));
                return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(mapping)};
            };
            const auto prove = [&](const BoundingCandidate&, const ExactBoxType& leaf) -> std::optional<Proof> {
                ++proofs;
                ARIADNE_TESTING_EXPECT_EQUAL(leaf, chart);
                const auto radius = (generations % 2u == 1u) ? above : limit;
                return Proof{radius, {{{radius}}, {radius}}};
            };
            const auto complete = [&](const auto& certified) {
                ++completions;
                ARIADNE_TESTING_REQUIRE(certified.certificates.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(certified.certificates[0u].evidence.errors.endpoint[0u], limit);
                return epoch == 1u;
            };
            const TypedNativeParameterRestartPolicy<FloatMP> restart{1u,
                [&](const StepSizeType& duration, bool may_shorten) -> std::optional<Plan> {
                    ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                    ARIADNE_TESTING_PROVE(!may_shorten);
                    ++epoch;
                    // At equality this new strict limit still rejects the
                    // first proposal, but accepts the second one.
                    return Plan{h, above, 2u, true};
                }};
            TypedNativeParameterStepTrial<FloatMP> trial{h, floor_duration, false, 0u,
                ParameterPartitionPolicy::STATIC, limit};
            trial.candidate_count = 2u;
            trial.restart_policy = &restart;
            const auto accepted = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, complete);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, h);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.temporal_retries, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.proof_counts.above_tolerance, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.proof_counts.inconclusive, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 4u);
            ARIADNE_TESTING_EXPECT_EQUAL(proofs, 4u);
            ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(epoch, 1u);
            const auto radii = covering_parameter_errors(accepted.certificates,
                [](const Proof& proof) { return proof.errors; });
            ARIADNE_TESTING_EXPECT_EQUAL(radii.endpoint[0u], limit);
            ARIADNE_TESTING_EXPECT_EQUAL(radii.endpoint[0u].precision(), precision);
        }
    }

    //! \brief A retry must retain the actual MP precision even without a budget.
    void test_mp_native_transaction_precision() {
        using namespace Ariadne::IntegrationDetail;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using Plan = TypedNativeParameterRestartPlan<FloatMP>;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        const FloatMP radius(0.125_x, MultiplePrecision(128_bits));
        const FloatMP other(0.125_x, MultiplePrecision(256_bits));
        SizeType generations = 0u;
        const auto prepare = [&](const StepSizeType& duration, SizeType) {
            ++generations;
            const auto mapping = ValidatedVectorMultivariateTaylorFunctionModelMP::identity(
                chart, TrivialSweeper<FloatMP>(radius.precision()));
            return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(mapping)};
        };
        const auto prove = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            return Proof{radius, {{{radius}}, {radius}}};
        };
        const auto reject = [](const auto&) { return false; };
        TypedNativeParameterStepTrial<FloatMP> trial{h, floor_duration, false, 0u,
            ParameterPartitionPolicy::STATIC, radius};
        const TypedNativeParameterRestartPolicy<FloatMP> mismatched{1u,
            [&](const StepSizeType&, bool) -> std::optional<Plan> {
                return Plan{h, other, 1u, false};
            }};
        trial.restart_policy = &mismatched;
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);

        // A missing initial tolerance must not leave the restart unbound.
        // Selection is explicit before generation, not inferred from proof.
        generations = 0u;
        trial.maximum_error.reset();
        trial.selected_precision = radius.precision();
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);

        // Removing the tolerance does not allow the next proof to change bits.
        const TypedNativeParameterRestartPolicy<FloatMP> remove_limit{1u,
            [&](const StepSizeType&, bool) -> std::optional<Plan> {
                return Plan{h, std::nullopt, 1u, false};
            }};
        trial.restart_policy = &remove_limit;
        trial.maximum_error = radius;
        generations = 0u;
        const auto change_proof = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            const auto& error = generations == 1u ? radius : other;
            return Proof{error, {{{error}}, {error}}};
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, change_proof, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);

        // A rejected covering may expose another proposal, but not another
        // precision, even if neither proposal has an accuracy limit.
        trial.restart_policy = nullptr;
        trial.maximum_error.reset();
        trial.candidate_count = 2u;
        generations = 0u;
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, change_proof, reject));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);

        // Carried arithmetic evidence is not charged to the local budget,
        // but must use the same arithmetic as the local certificate.
        trial.candidate_count = 1u;
        const auto mixed = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            Proof proof{radius, {{{radius}}, {radius}}};
            proof.carried_errors = TypedNativeParameterErrorEnvelope<FloatMP>{{{other}}, {other}};
            return proof;
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, mixed));
    }

    //! \brief Select native precision even if the first proposal has no proof.
    void test_mp_precision_before_generation() {
        using namespace Ariadne::IntegrationDetail;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        const MultiplePrecision selected(128_bits), other_precision(256_bits);
        const FloatMP radius(0.125_x, selected);
        const auto mapping = MPModel::identity(chart, TrivialSweeper<FloatMP>(selected));
        const auto other_mapping = MPModel::identity(chart, TrivialSweeper<FloatMP>(other_precision));
        SizeType generations = 0u, proofs = 0u;
        const auto prepare = [&](const StepSizeType& duration, SizeType slot) {
            ++generations;
            return BoundingCandidate{duration, ValidatedVectorMultivariateFunctionPatch(
                slot == 0u ? mapping : other_mapping)};
        };
        const auto prove = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            ++proofs;
            return std::nullopt;
        };
        TypedNativeParameterStepTrial<FloatMP> trial{h, floor_duration, false, 0u,
            ParameterPartitionPolicy::STATIC};
        trial.candidate_count = 2u;
        // An unconfigured MP transaction is invalid even before a generator
        // or a proof (possibly inconclusive) has run.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 0u);
        trial.selected_precision = selected;
        trial.maximum_error = FloatMP(0.125_x, other_precision);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 0u);
        trial.maximum_error.reset();
        // An inconclusive proof cannot authorize changing the candidate's
        // arithmetic; reject the second candidate before scoring its chart.
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove));
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);

        // A selected but untoleranced trial can still certify a native step.
        trial.candidate_count = 1u;
        const auto certify = [&](const BoundingCandidate&, const ExactBoxType&) -> std::optional<Proof> {
            return Proof{radius, {{{radius}}, {radius}}};
        };
        const auto accepted = certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates[0u].evidence.errors.endpoint[0u].precision(), selected);
    }

    //! \brief Erase the method evidence but not the native error arithmetic.
    void test_mp_numerical_producer_erasure() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        using Feedback = TypedNativeProposalFeedback<FloatMP>;
        using Points = TypedNativeParameterAdditiveMaps<MPModel>;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType h(0.25_x), floor_duration(0.0625_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h)));
        struct NativeCandidate {
            StepSizeType duration;
            ValidatedVectorMultivariateFunctionPatch mapping;
            Points points;
            FloatMP radius;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto endpoint = MPModel::identity(chart, sweeper);
            const auto reach = embed(endpoint, ExactIntervalType(0u, h));
            const FloatMP base(0.125_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const auto limit = add(up, base, delta);
            const auto above = add(up, limit, delta);
            SizeType generations = 0u, proofs = 0u, assemblies = 0u;
            const auto generate = [&](const FixedNumericalRequest& fixed, SizeType slot,
                                      const std::optional<Feedback>& feedback) -> std::optional<NativeCandidate> {
                ++generations;
                ARIADNE_TESTING_EXPECT_EQUAL(fixed.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(feedback.has_value(), slot != 0u);
                if (slot != 0u) {
                    ARIADNE_TESTING_REQUIRE(feedback.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_status.value(), NativeParameterProofStatus::AboveTolerance);
                    ARIADNE_TESTING_REQUIRE(feedback->root_errors.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u], above);
                    ARIADNE_TESTING_EXPECT_EQUAL(feedback->root_errors->endpoint[0u].precision(), precision);
                }
                return NativeCandidate{fixed.time_step(), ValidatedVectorMultivariateFunctionPatch(endpoint),
                    Points{{reach}, endpoint}, slot == 0u ? above : limit};
            };
            const auto certify = [&](const NativeCandidate& candidate, const ExactBoxType& leaf) -> std::optional<Proof> {
                ++proofs;
                ARIADNE_TESTING_EXPECT_EQUAL(leaf, chart);
                const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{candidate.radius}}, {candidate.radius}};
                const auto errors = typed_native_additive_error_envelope(candidate.points, correction);
                if (!errors) return std::nullopt;
                return Proof{candidate.radius, *errors, *errors};
            };
            const auto assemble = [&](const NativeCandidate& candidate,
                                      const std::vector<NativeParameterLeafCertificate<Proof>>& covering) {
                ++assemblies;
                ARIADNE_TESTING_REQUIRE(covering.size() == 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(covering[0u].evidence.native, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(covering[0u].evidence.errors.endpoint[0u], limit);
                ARIADNE_TESTING_REQUIRE(covering[0u].evidence.carried_errors.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(covering[0u].evidence.carried_errors->endpoint[0u], limit);
                const auto correction = covering_parameter_errors(covering, [](const Proof& proof) {
                    return TypedNativeParameterErrorEnvelope<FloatMP>{{{proof.native}}, {proof.native}};
                });
                return assemble_typed_native_additive_maps(candidate.points, correction,
                    StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            };
            auto producer = make_numerical_producer<NativeCandidate, FloatMP, FloatMP>(
                floor_duration, limit, SizeType(0u), generate, certify, assemble, 2u);
            const auto prepare = [&](const StepSizeType& duration, SizeType slot, const std::optional<Feedback>& feedback) {
                ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                return NumericalCandidateHandle{producer->generate(FixedNumericalRequest(request), slot, feedback)};
            };
            const auto prove = [&](const NumericalCandidateHandle& candidate, const ExactBoxType& leaf) {
                return producer->certify(*candidate.value, leaf);
            };
            TypedNativeParameterStepTrial<FloatMP> trial{h, producer->minimum_duration(), false, 0u,
                ParameterPartitionPolicy::STATIC, producer->maximum_error(), producer->maximum_temporal_retries(),
                producer->candidate_count(), producer->strict_maximum_error()};
            const auto accepted = certify_native_parameter_step(chart, std::nullopt, trial, prepare, prove);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.proof_counts.above_tolerance, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(proofs, 2u);
            const auto maps = producer->assemble(*accepted.candidate.value, accepted.certificates);
            ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
            const auto* native = dynamic_cast<const MPModel*>(maps.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
            using B = FloatMPBounds;
            const B sample(0.1875_x, precision);
            ARIADNE_TESTING_PROVE(refines(sample, maps.endpoint(Vector<B>{sample})[0u]));
            ARIADNE_TESTING_EXPECT_EQUAL(endpoint.model(0u).error().raw(), FloatMP(0u, precision));
        }
    }

    //! \brief Every equation producer must recertify inherited partition geometry.
    //! \details Seed two leaves using a supplemental geometric certificate on
    //! an already validated result. This deliberately does not claim that all
    //! numerical methods need a fresh split on the same equation or duration.
    template<class Raw>
    void check_common_partition_continuation(const IntegratorBase& prototype, const Raw& limit) {
        using B = Bounds<Raw>;
        using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        const auto precision = limit.precision();
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const auto halves = chart.split(0u);
        const StepSizeType h(0.03125_x);
        const Raw radius(0.0009765625_x, precision);
        const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(precision);
        const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModel<Raw>>(sweeper));
        auto initial = Model::identity(chart, sweeper);
        initial.model(0u).set_error(Error<Raw>(radius));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const ValidatedIntegrationRequest request(field, ValidatedVectorMultivariateFunctionPatch(initial), suggest(h));
        const auto advance = [&](const IntegratorBase& solver, const ValidatedIntegrationRequest& input) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return solver.step(input);
            else
                return solver.step_native(input, limit);
        };
        const auto check_result = [&](const ValidatedIntegrationStep& result, bool symbolic) {
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result.template native_evolve<Raw>()[0u].lower_bound().raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(result.template native_reach<Raw>()[0u].upper_bound().raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
            const auto check_map = [&](const ValidatedVectorMultivariateFunctionPatch& map, const StepSizeType& elapsed) {
                const auto* concrete = dynamic_cast<const Model*>(map.raw_pointer());
                ARIADNE_TESTING_REQUIRE(concrete != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(concrete->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(concrete->domain(), chart);
                for (const B& sample : {B(-0.125_x, precision), B(0u, precision), B(0.125_x, precision)}) {
                    const auto enclosure = (*concrete)(Vector<B>{sample})[0u];
                    const B expected = sample + B(elapsed, precision);
                    ARIADNE_TESTING_PROVE(refines(expected - B(radius), enclosure));
                    ARIADNE_TESTING_PROVE(refines(expected + B(radius), enclosure));
                }
            };
            check_map(result.evolve_model(), result.final_time());
            const auto middle = result.initial_time() + hlf(h);
            const auto sections = result.reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section : sections) check_map(section, middle);
        };

        for (bool symbolic : {false, true}) {
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            if (symbolic) solver->set_remainder_policy(SymbolicRemainderPolicy(16u));
            else solver->set_remainder_policy(IntervalRemainderPolicy{});
            IntegrationDetail::NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
            auto first = advance(*solver, request);
            check_result(first, symbolic);
            const auto* original_endpoint = first.evolve_model().raw_pointer();
            const auto& original_reaches = first.reach_models();
            ARIADNE_TESTING_REQUIRE(!original_reaches.empty());
            const auto* original_reach = original_reaches[0u].raw_pointer();
            // The caller demands half-chart leaves. This is only a geometry
            // seed; subsequent numerical acceptance must prove every leaf.
            const auto certificate = [&](const ExactBoxType& leaf) {
                return definitely(leaf == halves.first) || definitely(leaf == halves.second);
            };
            ARIADNE_TESTING_PROVE(!first.certify_parameter_partition(std::nullopt, 0u, certificate));
            ARIADNE_TESTING_PROVE(first.certify_parameter_partition(std::nullopt, 1u, certificate,
                ParameterPartitionPolicy::STATIC));
            ARIADNE_TESTING_PROVE(first.evolve_model().raw_pointer() == original_endpoint);
            ARIADNE_TESTING_PROVE(first.reach_models()[0u].raw_pointer() == original_reach);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            const auto original_leaves = first.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(original_leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(original_leaves[0u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(original_leaves[1u], halves.second);
            const ValidatedIntegrationRequest next(field, first, suggest(h));
            ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());

            for (const auto partition_policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                    ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
                const std::unique_ptr<IntegratorBase> trial(solver->clone());
                IntegrationDetail::NumericalProducerTestAccess::enable(*trial, 1u, partition_policy);
                const auto continued = advance(*trial, next);
                check_result(continued, symbolic);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), first.final_time());
                ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->domain(), chart);
                const auto leaves = continued.parameter_partition()->subdomains();
                if (partition_policy == ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION) {
                    ARIADNE_TESTING_REQUIRE(leaves.size() == 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 0u);
                } else {
                    ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
                    ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 1u);
                }
                // Independent trial histories must not mutate the accepted seed.
                ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
                const auto retained = first.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(retained.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(retained[0u], original_leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(retained[1u], original_leaves[1u]);
            }
        }
    }

    //! \brief Qualify common partition retention and recombination in DP and MP.
    void test_common_partition_continuation_matrix() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_common_partition_continuation(prototype, FloatDP(0.125_x, dp));
            for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                         MultiplePrecision(256_bits)})
                check_common_partition_continuation(prototype, FloatMP(0.125_x, precision));
        });
    }

    //! \brief Splitting decisions preserve native MP column scores and singleton axes.
    void test_mp_partition_native_scores() {
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}, {0.5_x, 0.5_x}};
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B tiny(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const B coefficient = B(1u, precision) + tiny;
            const MPModel mapping({coordinates[0u] + coefficient * coordinates[1u]});
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const auto split = ParameterPartition(chart).certify(erased, 1u,
                [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
                ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_REQUIRE(split.has_value());
            const auto leaves = split->subdomains();
            const auto expected = chart.split(1u);
            ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], expected.first);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], expected.second);
            const MPModel constant({coordinates[0u] - coordinates[0u]});
            const auto unsplittable = ParameterPartition(chart).certify(
                ValidatedVectorMultivariateFunctionPatch(constant), 1u,
                [](const ExactBoxType&) { return false; }, ParameterPartitionPolicy::STATIC);
            ARIADNE_TESTING_PROVE(!unsplittable.has_value());
        }
    }

    //! \brief Shared native order/refinement decision boundaries.
    void test_shared_picard_native_selection() {
        using namespace Ariadne::IntegrationDetail;
        const auto check = [&]<class Raw>(const Raw& threshold, const Raw& delta) {
            const auto pr = threshold.precision();
            const Raw zero(0u, pr), one(1u, pr);
            const auto low = sub(Raw::ROUND_DOWNWARD, threshold, delta);
            const auto high = add(Raw::ROUND_UPWARD, threshold, delta);
            ARIADNE_TESTING_PROVE(picard_order_budget_met(std::vector<Raw>{low, zero}, threshold, 2u, 2u));
            ARIADNE_TESTING_PROVE(!picard_order_budget_met(std::vector<Raw>{low, zero}, threshold, 1u, 2u));
            ARIADNE_TESTING_PROVE(!picard_order_budget_met(std::vector<Raw>{low, threshold}, threshold, 2u, 2u));
            ARIADNE_TESTING_PROVE(!picard_order_budget_met(std::vector<Raw>{high, zero}, threshold, 2u, 2u));
            // Exact fractional improvement of 1/2 is inclusive. A radius
            // just above the halfway point fails, even below DP resolution.
            ARIADNE_TESTING_PROVE(picard_refinement_improved(std::vector<Raw>{one},
                std::vector<Raw>{threshold}, 0.5_x));
            ARIADNE_TESTING_PROVE(!picard_refinement_improved(std::vector<Raw>{one},
                std::vector<Raw>{high}, 0.5_x));
            ARIADNE_TESTING_PROVE(picard_refinement_improved(std::vector<Raw>{zero, one},
                std::vector<Raw>{zero, low}, 0.5_x));
            ARIADNE_TESTING_PROVE(!picard_refinement_improved(std::vector<Raw>{zero},
                std::vector<Raw>{zero}, 0.5_x));
        };
        // A replay tail must use its own outputs and the production stopping
        // rule. A zero defect and a half-contraction give exact dyadic radii.
        const auto check_tail = [this]<class Raw>(const Raw& one) {
            const auto pr = one.precision();
            const Raw zero(0u, pr), half(0.5_x, pr);
            const TypedPicardBoundedImageReplay<Raw> contraction(
                TypedPicardRadiusKernel<Raw>{one, {half}, {zero}}, {one});
            const auto tail = picard_replay_refinement_tail(contraction, {one}, 2u, 4u, 0.25_x);
            ARIADNE_TESTING_REQUIRE(tail.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(tail->updates, 3u);
            ARIADNE_TESTING_PROVE(tail->radii[0u] == Raw(0.125_x, pr));
            const auto stopped = picard_replay_refinement_tail(contraction, {one}, 1u, 0u, 0.75_x);
            ARIADNE_TESTING_REQUIRE(stopped.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(stopped->updates, 1u);
            ARIADNE_TESTING_PROVE(stopped->radii[0u] == half);
            const TypedPicardBoundedImageReplay<Raw> outside(
                TypedPicardRadiusKernel<Raw>{one, {half, zero, zero, one}, {zero, one}}, {one, one});
            // First component improves, second exceeds the cap: the second
            // application must refuse this new input rather than reuse a native one.
            ARIADNE_TESTING_PROVE(!picard_replay_refinement_tail(outside, {one, one}, 1u, 4u, 0.25_x).has_value());
            ARIADNE_TESTING_PROVE(picard_refinement_should_continue(std::vector<Raw>{one},
                std::vector<Raw>{one}, 0u, 1u, 0.25_x));
        };
        check_tail(FloatDP(1u, dp));
        check_tail(FloatMP(1u, MultiplePrecision(128_bits)));
        check(FloatDP(0.5_x, dp), FloatDP(0x1p-52_x, dp));
        for (const MultiplePrecision pr : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP delta(pr.bits() == 53u ? 0x1p-52_x :
                pr.bits() == 128u ? 0x1p-80_x : 0x1p-160_x, pr);
            check(FloatMP(0.5_x, pr), delta);
        }
        const MultiplePrecision p(128_bits), q(256_bits);
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            picard_order_budget_met(std::vector<FloatMP>{FloatMP(0u, q)}, FloatMP(1u, p), 1u, 0u));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            picard_refinement_improved(std::vector<FloatMP>{FloatMP(1u, p)},
                std::vector<FloatMP>{FloatMP(0u, q)}, 0.5_x));
    }

    //! \brief The native MP tolerance, not the legacy DP configuration,
    //! selects the retained finite Picard update sequence.
    void test_mp_picard_native_order_tolerance() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType initial{{0.125_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), bound};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(MPModel::identity(initial, sweeper));
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator solver(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(0u), MaximumTemporalOrder(4u));
            solver.set_function_factory(factory);
            const auto broad = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart,
                FloatMP(2u, precision));
            const auto strict = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart,
                FloatMP(0x1p-70_x, precision));
            ARIADNE_TESTING_REQUIRE(broad.global_bound.has_value());
            ARIADNE_TESTING_REQUIRE(strict.global_bound.has_value());
            // x-x is identically zero as a mathematical function, but
            // subtracting two Taylor enclosures need not cancel their
            // independent uniform remainders. Observe the actual arithmetic
            // separately from the producer's order-selection operation.
            const auto wide_domain = product(initial,
                ExactIntervalType(StepSizeType(0u) - h, h), ExactBoxType(0u));
            const FlowStepModelType projection = factory.create_projection(wide_domain, range(0u, 1u));
            const FlowStepModelType arguments = factory.create_projection(wide_domain, range(2u, 2u));
            FlowStepModelType enclosure = factory.create_constants(wide_domain, cast_singleton(bound));
            std::vector<FloatMP> previous_radii;
            for (SizeType iteration = 0u; iteration != 4u; ++iteration) {
                const auto* concrete = dynamic_cast<const MPModel*>(enclosure.raw_pointer());
                ARIADNE_TESTING_REQUIRE(concrete != nullptr);
                previous_radii.push_back(concrete->model(0u).error().raw());
                enclosure = antiderivative(compose(field, join(enclosure, arguments)), 1u) + projection;
            }
            const auto expected_updates = [&](const FloatMP& tolerance) {
                for (SizeType i = 0u; i != previous_radii.size(); ++i)
                    if (previous_radii[i] < tolerance) return i + 1u;
                return SizeType(previous_radii.size());
            };
            const FloatMP broad_limit(2u, precision), strict_limit(0x1p-70_x, precision);
            ARIADNE_TESTING_EXPECT_EQUAL(broad.updates.size(), expected_updates(broad_limit));
            ARIADNE_TESTING_EXPECT_EQUAL(strict.updates.size(), expected_updates(strict_limit));
            ARIADNE_TESTING_EXPECT_EQUAL(broad.updates.size(), 1u);
            ARIADNE_TESTING_PROVE(strict.updates.size() > broad.updates.size());
            // Equality at the previous radius must not terminate the loop.
            const auto equality = prepare_mp_taylor_picard_candidate(solver, field, mapping, chart,
                previous_radii.front());
            ARIADNE_TESTING_EXPECT_EQUAL(equality.updates.size(), expected_updates(previous_radii.front()));
            ARIADNE_TESTING_PROVE(equality.updates.size() > 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(strict.point.precision(), precision);
        }
    }

    //! \brief Exercise the common affine transaction through public MP dispatch.
    //! \brief Public native affine symbolic dispatch, both endpoint policies.
    //! \brief Prescribed native symbolic tubes remain hard constraints after composition.
    void check_mp_public_symbolic_prescribed_tube(const IntegratorBase& prototype) {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const State initial(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            const auto request = ValidatedIntegrationRequest(field, initial, suggest(h), start);
            const Vector<B> wide{B(-1, 1, precision), B(-1, 1, precision)};
            const auto bounded = request.with_native_mp_bounding_box(wide);
            ARIADNE_TESTING_PROVE(!bounded.step_size_is_maximum());
            ARIADNE_TESTING_PROVE(bounded.has_state_bound_constraint());
            ARIADNE_TESTING_REQUIRE(bounded.native_symbolic_initial_mapping<FloatMP>() != nullptr);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, request.with_native_mp_bounding_box(
                Vector<B>{B(-1, 1, other), B(-1, 1, other)}));
            const Vector<B> excludes_initial{B(zero), B(-1, 1, precision)};
            // The first row admits all initial values but cannot contain
            // the exact endpoint of the positive constant derivative.
            const Vector<B> excludes_future{B(-0.15625_x, 0.15625_x, precision),
                                            B(-1, 1, precision)};
            const FloatMP limit(0.0009765625_x, precision);
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            solver->set_remainder_policy(policy);
            for (const bool affine : {false, true}) {
                if (affine)
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.0009765625));
                else
                    solver->clear_affine_preconditioning();
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(bounded));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(request.with_native_mp_bounding_box(excludes_initial), limit));
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver->step_native(request.with_native_mp_bounding_box(excludes_future), limit));
                const auto first = solver->step_native(bounded, limit);
                const auto continuation = ValidatedIntegrationRequest(field, first, suggest(h));
                // The exact maximum at the second endpoint is 7/32.
                // This hard physical bound contains the entire first endpoint,
                // but excludes that future value by a native dyadic increment.
                const Dyadic delta(FloatMP(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision));
                const Vector<B> excludes_second{B(Dyadic(-1), Dyadic(0.21875_x)-delta, precision),
                                                B(-1, 1, precision)};
                const auto* original = first.evolve_model().raw_pointer();
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver->step_native(continuation.with_native_mp_bounding_box(excludes_second), limit));
                ARIADNE_TESTING_PROVE(first.evolve_model().raw_pointer() == original);
                const auto second = solver->step_native(continuation.with_native_mp_bounding_box(wide), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                for (const auto* result : {&first, &second}) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                    const auto* flow = result->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->evolve_model().domain(), chart);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(refines(cast_singleton(result->native_reach<FloatMP>()[i]), wide[i]));
                        ARIADNE_TESTING_PROVE(refines(cast_singleton(result->native_evolve<FloatMP>()[i]), wide[i]));
                    }
                    const B elapsed(result->final_time()-start, precision);
                    for (const B& sample : {B(-0.125_x, precision), B(0.125_x, precision)}) {
                        const auto value = result->evolve_model()(Vector<B>{sample, sample});
                        for (const B& sign : {B(-1, precision), B(1u, precision)}) {
                            const B physical = sample + sign * B(radius);
                            ARIADNE_TESTING_PROVE(refines(physical + elapsed, value[0u]));
                            ARIADNE_TESTING_PROVE(refines(physical, value[1u]));
                        }
                    }
                }
            }
        }
    }

    //! \brief Check caller-imposed symbolic state tubes across all seven equation methods.
    void test_mp_public_symbolic_prescribed_tube() {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_public_symbolic_prescribed_tube(ordinary);
        check_mp_public_symbolic_prescribed_tube(graded);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_public_symbolic_prescribed_tube(prototype);
        });
    }

    //! \brief Public native affine symbolic dispatch, both endpoint policies.
    void test_mp_public_affine_symbolic_dispatch() {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const State initial(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.0009765625_x, precision);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                solver->set_remainder_policy(policy);
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                    for (const auto endpoint : {AffineEndpointEvaluation::NATIVE_ENDPOINT,
                                                AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION}) {
                        solver->set_affine_endpoint_evaluation(endpoint);
                        for (const auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                            solver->set_affine_bounding_coordinates(coordinates);
                            const auto first = solver->step_native(ValidatedIntegrationRequest(field, initial, suggest(h), start), limit);
                            const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                            for (const auto* result : {&first, &second}) {
                                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                                const auto& frame = result->affine_continuation()->state;
                                ARIADNE_TESTING_REQUIRE(frame.native_symbolic_mapping<FloatMP>() != nullptr);
                                ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), chart);
                                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                                const auto* flow = result->native_symbolic_continuation<FloatMP>();
                                ARIADNE_TESTING_REQUIRE(flow != nullptr);
                                const auto check = [&](const State& branch, const StepSizeType& instant) {
                                    ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                                    const auto value = branch(Vector<B>(2u, B(zero)));
                                    const B elapsed(instant-start, precision);
                                    ARIADNE_TESTING_PROVE(refines(elapsed-B(radius), value[0u]));
                                    ARIADNE_TESTING_PROVE(refines(elapsed+B(radius), value[0u]));
                                    ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), -radius);
                                    ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), radius);
                                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one,-one}).raw() < radius);
                                };
                                check(flow->reach_section(result->initial_time()+hlf(result->time_step())),
                                    result->initial_time()+hlf(result->time_step()));
                                check(flow->evolve_model(), result->final_time());
                                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                            }
                        }
                    }
                }
            }
        }
    }

    //! \brief Exercise the common affine transaction through public MP dispatch.
    //! \brief Physical row certificates and exact stationary restoration in native MP dispatch.
    void check_mp_coordinated_affine_dispatch(const IntegratorBase& prototype) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const FloatMP limit(0.125_x, precision), reach_budget(0.015625_x, precision),
                endpoint_budget(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(precision, 4u,
                GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            const ValidatedVectorMultivariateFunctionPatch mapping(initial.materialize());
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            for (bool symbolic : {false, true}) {
                if (symbolic) solver->set_remainder_policy(policy);
                else solver->set_remainder_policy(IntervalRemainderPolicy{});
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.03125));
                    solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
                    solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
                    for (bool target_reach : {false, true}) {
                        TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                            {target_reach ? std::optional<std::vector<FloatMP>>(std::vector<FloatMP>{reach_budget, zero})
                                          : std::nullopt,
                             std::vector<FloatMP>{endpoint_budget, zero}}, 0u, false, std::nullopt,
                            TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, std::nullopt}};
                        configuration.predict_compatible_affine = true;
                        const TypedCoordinatedAccuracyHistory<FloatMP> history;
                        TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                        TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                        const auto request = symbolic ? ValidatedIntegrationRequest(field, initial, suggest(h))
                            : ValidatedIntegrationRequest(field, mapping, suggest(h));
                        const auto result = NumericalProducerTestAccess::dispatch_mp_coordinated(
                            *solver, request, limit, candidate);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
                        ARIADNE_TESTING_PROVE(result.affine_continuation()->state.uses_native_mp());
                        ARIADNE_TESTING_REQUIRE(report.affine_input_frame.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(report.affine_input_frame->linear.zero_element().precision(), precision);
                        ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                        ARIADNE_TESTING_REQUIRE(report.affine_record->endpoint.has_value());
                        ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                        const auto check = [&](const auto& record, const FloatMP& budget) {
                            const auto certificate = composition_certificate(record);
                            ARIADNE_TESTING_PROVE(certificate.complete());
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_targets[0u], budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                            ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[1u], zero);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_local_errors[1u], zero);
                        };
                        check(*report.affine_record->endpoint, endpoint_budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.affine_record->reaches.size(),
                            target_reach ? result.reach_models().size() : 0u);
                        for (const auto& reach : report.affine_record->reaches) check(reach, reach_budget);
                        const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto value = (*endpoint)(Vector<B>(2u, B(zero)));
                        ARIADNE_TESTING_PROVE(refines(B(h, precision) - B(radius), value[0u]));
                        ARIADNE_TESTING_PROVE(refines(B(h, precision) + B(radius), value[0u]));
                        ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), -radius);
                        ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), radius);
                        if (symbolic) {
                            const auto* flow = result.native_symbolic_continuation<FloatMP>();
                            ARIADNE_TESTING_REQUIRE(flow != nullptr);
                            ARIADNE_TESTING_PROVE(flow->evolve_model().symbolic_remainder()
                                .support(Vector<FloatMP>{one, -one}).raw() < radius);
                        }
                        ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                    }
                }
                // An implicit first chart is prepared using the original
                // factory, before any local retuning or affine factorization.
                const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                    {{}, std::vector<FloatMP>{endpoint_budget, zero}}, 0u, false, std::nullopt,
                    TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, 1024u}};
                const TypedCoordinatedAccuracyHistory<FloatMP> history;
                TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                const auto first = NumericalProducerTestAccess::dispatch_mp_coordinated(*solver,
                    ValidatedIntegrationRequest(field, chart, suggest(h)), limit, candidate);
                ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(report.affine_record && report.affine_record->endpoint);
                ARIADNE_TESTING_PROVE(composition_certificate(*report.affine_record->endpoint).complete());
                ARIADNE_TESTING_EXPECT_EQUAL(*native_mp_local_accuracy_baseline(*solver, limit).absolute_sweep_threshold,
                    FloatMP(0x1p-15_x, precision));
            }
        }
    }

    //! \brief All seven methods use the common MP physical accuracy transaction.
    void test_mp_coordinated_affine_dispatch() {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_coordinated_affine_dispatch(ordinary);
        check_mp_coordinated_affine_dispatch(graded);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_coordinated_affine_dispatch(prototype);
        });
    }

    void test_mp_public_affine_dispatch() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[1u], EffectiveScalarMultivariateFunction::constant(2u, 0u)});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const auto id = M::identity(chart, exact);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const M carried({id.get(0u) + B(delta), id.get(1u)});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.03125_x, precision);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.03125));
                    const ValidatedIntegrationRequest request(field, mapping, suggest(h));
                    const auto first = solver->step_native(request, limit);
                    const auto next = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                    for (const auto* result : {&first, &next}) {
                        ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                        ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                        const auto& continuation = *result->affine_continuation();
                        ARIADNE_TESTING_EXPECT_EQUAL(continuation.strategy, strategy);
                        ARIADNE_TESTING_PROVE(continuation.state.uses_native_mp());
                        ARIADNE_TESTING_EXPECT_EQUAL(continuation.state.native_centre<FloatMP>()[0u].precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                        ARIADNE_TESTING_PROVE(result->time_step() > StepSizeType(0u));
                        ARIADNE_TESTING_PROVE(result->time_step() <= h);
                        const auto* endpoint = dynamic_cast<const M*>(result->evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(1u).error().raw(), FloatMP(0u, precision));
                        ARIADNE_TESTING_EXPECT_EQUAL(result->native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                        for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                            for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                                const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
                                const B elapsed(Dyadic(result->final_time()), precision);
                                const auto value = (*endpoint)(Vector<B>{state, parameter});
                                ARIADNE_TESTING_PROVE(refines(state + B(delta) + elapsed * parameter, value[0u]));
                                ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), parameter.lower_raw());
                                ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), parameter.upper_raw());
                            }
                        }
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
                    const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)),
                            FloatMP(0.03125_x, other)));
                }
            }
        }
    }

    //! \brief Public affine conditioning retains native clock/state/parameter fibres.
    void check_mp_public_affine_conditioning(const IntegratorBase& prototype, bool symbolic) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(4u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + parameter, zero});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto id = M::identity(chart, exact);
            const B one(1u, precision), two(2u, precision), three(3u, precision), shift(delta);
            const M initial({id.get(0u) + id.get(1u) + two + shift, id.get(1u) + three});
            const ValidatedVectorMultivariateFunctionPatch mapping(initial);
            const ValidatedScalarMultivariateFunctionPatch clock(id.get(0u) + one + shift);
            const ValidatedVectorMultivariateFunctionPatch parameters(M({-id.get(0u) + one + shift}));
            const FloatMP limit(0.0009765625_x, precision);
            for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const std::unique_ptr<IntegratorBase> solver(prototype.clone());
                solver->set_function_factory(factory);
                if (symbolic) solver->set_remainder_policy(SymbolicRemainderPolicy(16u));
                solver->set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field, mapping, clock, parameters, suggest(h));
                const auto first = solver->step_native(request, limit);
                const auto next_clock = first.endpoint_clock_map(clock);
                const auto* native_clock = dynamic_cast<const S*>(next_clock.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native_clock != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native_clock->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(next_clock.domain(), chart);
                const auto second = solver->step_native(ValidatedIntegrationRequest::with_conditioning(
                    field, first, next_clock, parameters, suggest(h)), limit);
                for (const auto* result : {&first, &second}) {
                    ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                    ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                    const auto& frame = result->affine_continuation()->state;
                    if (symbolic) {
                        ARIADNE_TESTING_REQUIRE(result->native_symbolic_continuation<FloatMP>() != nullptr);
                        ARIADNE_TESTING_REQUIRE(frame.native_symbolic_mapping<FloatMP>() != nullptr);
                    }
                    ARIADNE_TESTING_PROVE(frame.uses_native_mp());
                    ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain(), ExactBoxType(0u));
                    ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(result->time_step() <= h);
                    const auto before = result == &first ? StepSizeType(0u) : first.time_step();
                    for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                        for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                            const B u(Dyadic(a), precision), v(Dyadic(b), precision);
                            const Vector<B> sample{u, v};
                            const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& map, const StepSizeType& elapsed) {
                                const auto* native = dynamic_cast<const M*>(map.raw_pointer());
                                ARIADNE_TESTING_REQUIRE(native != nullptr);
                                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                                ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                                const B t(Dyadic(elapsed), precision);
                                const auto value = (*native)(sample);
                                const auto expected = u + v + two + shift + (two + shift + shift)*t + hlf(sqr(t));
                                ARIADNE_TESTING_PROVE(refines(expected, value[0u]));
                                ARIADNE_TESTING_PROVE(refines(v + three, value[1u]));
                                ARIADNE_TESTING_PROVE(refines(value[1u], v + three));
                                // At a fixed fibre, clock and parameter cancel their
                                // shared uncertain coordinate. A box-only replacement
                                // would introduce spurious width of order h.
                                ARIADNE_TESTING_PROVE(sub(up, value[0u].upper_raw(), value[0u].lower_raw())
                                    < FloatMP(0.00390625_x, precision));
                            };
                            check(result->evolve_model(), before + result->time_step());
                            check(frame.physical_mapping(), before + result->time_step());
                            const auto middle = hlf(result->time_step());
                            const auto sections = result->reach_sections(middle);
                            ARIADNE_TESTING_REQUIRE(!sections.empty());
                            for (const auto& section : sections) check(section, before + middle);
                            const auto actual_clock = (*native_clock)(sample);
                            ARIADNE_TESTING_PROVE(refines(u + one + shift + B(Dyadic(first.time_step()), precision), actual_clock));
                        }
                    }
                }
                const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
                const auto wrong = M::identity(chart, TrivialSweeper<FloatMP>(other));
                const ValidatedVectorMultivariateFunctionPatch wrong_parameters(M({wrong.get(0u)}));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(ValidatedIntegrationRequest::with_conditioning(
                        field, mapping, clock, wrong_parameters, suggest(h)), limit));
                // Unsupported coordinate/endpoint combinations must not
                // silently fall back to an autonomous DP path.
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
                solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
            }
        }
    }

    //! \\brief Non-affine MP conditioning retains the original chart and correlated fibres.
    void check_mp_public_nonaffine_conditioning(const IntegratorBase& prototype, bool symbolic, bool controlled = false) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + parameter});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = controlled
                ? Sweeper<FloatMP>(GradedThresholdSweeper<FloatMP>(precision, 4u, FloatMP(0x1p-15_x, precision)))
                : Sweeper<FloatMP>(TrivialSweeper<FloatMP>(precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const B one(1u, precision), two(2u, precision), shift(delta);
            const auto id = M::identity(chart, exact);
            const FloatMP initial_radius(symbolic ? 0x1p-12_x : 0.0_x, precision);
            M initial({id.get(0u) + two + shift});
            if (symbolic)
                initial.model(0u).set_error(FloatMPError(initial_radius));
            const ValidatedVectorMultivariateFunctionPatch mapping(initial);
            const ValidatedScalarMultivariateFunctionPatch clock(id.get(0u) + one + shift);
            const ValidatedVectorMultivariateFunctionPatch parameters(M({-id.get(0u) + one + shift}));
            // Isolate configuration and controller history for each method and bit count.
            const std::unique_ptr<IntegratorBase> instance(prototype.clone());
            auto& solver = *instance;
            solver.set_function_factory(factory);
            if (symbolic)
                solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
            const FloatMP limit(0.0009765625_x, precision);
            const auto request = ValidatedIntegrationRequest::with_conditioning(
                field, mapping, clock, parameters, suggest(h));
            const FloatMP reach_budget(0.001953125_x, precision), endpoint_budget(0.0009765625_x, precision);
            const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                {std::vector<FloatMP>{reach_budget}, std::vector<FloatMP>{endpoint_budget}},
                0u, false, std::nullopt,
                TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, std::nullopt}};
            NativeMPCoordinatedAccuracyController controller(configuration, limit);
            const auto advance = [&](const ValidatedIntegrationRequest& input) {
                if (!controlled) return solver.step_native(input, limit);
                auto result = controller.step(solver, input);
                const auto& report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(report.accepted);
                ARIADNE_TESTING_REQUIRE(report.local.has_value());
                ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                ARIADNE_TESTING_PROVE(!report.affine_record.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(), result.reach_models().size());
                const auto check_certificate = [&](const auto& record, const FloatMP& target) {
                    const auto certificate = composition_certificate(record);
                    ARIADNE_TESTING_PROVE(certificate.complete());
                    ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_targets[0u], target);
                    ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                    ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= target);
                };
                check_certificate(*report.record.endpoint, endpoint_budget);
                for (const auto& reach : report.record.reaches)
                    check_certificate(reach, reach_budget);
                return result;
            };
            const auto first = advance(request);
            const auto next_clock = first.endpoint_clock_map(clock);
            const auto* native_clock = dynamic_cast<const S*>(next_clock.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native_clock != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native_clock->precision(), precision);
            const auto second = advance(ValidatedIntegrationRequest::with_conditioning(
                field, first, next_clock, parameters, suggest(h)));
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_PROVE(!result->has_affine_continuation());
                if (symbolic) {
                    const auto* flow = result->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->evolve_model().domain(), chart);
                    const auto middle = flow->reach_section(hlf(result->time_step()));
                    ARIADNE_TESTING_EXPECT_EQUAL(middle.domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(middle.precision(), precision);
                } else {
                    ARIADNE_TESTING_PROVE(!result->has_symbolic_continuation());
                }
                ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain(), ExactBoxType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_PROVE(result->time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(result->time_step() <= h);
                const auto before = result == &first ? StepSizeType(0u) : first.time_step();
                const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& elapsed) {
                    const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(native != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                    for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                        const B u(Dyadic(a), precision), duration(elapsed, precision);
                        const auto value = (*native)(Vector<B>{u})[0u];
                        const B expected = u + two + shift + (two + shift + shift)*duration + hlf(sqr(duration));
                        // In the symbolic case an actual inherited remainder
                        // must survive both steps and intermediate sections.
                        ARIADNE_TESTING_PROVE(refines(expected - B(initial_radius), value));
                        ARIADNE_TESTING_PROVE(refines(expected + B(initial_radius), value));
                        ARIADNE_TESTING_PROVE(sub(up, value.upper_raw(), value.lower_raw()) <
                            FloatMP(0.00390625_x, precision));
                    }
                };
                check(result->evolve_model(), before + result->time_step());
                const auto middle = hlf(result->time_step());
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections) check(section, before + middle);
            }
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto wrong = M::identity(chart, TrivialSweeper<FloatMP>(other));
            const ValidatedVectorMultivariateFunctionPatch wrong_parameters(M({wrong.get(0u)}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_native(ValidatedIntegrationRequest::with_conditioning(
                    field, mapping, clock, wrong_parameters, suggest(h)), limit));
            const auto wrong_limit = FloatMP(0.0009765625_x, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(request, wrong_limit));
        }
    }

    //! \brief All seven equation producers preserve the same MP correlated interval chart.
    void test_mp_public_interval_conditioning() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_mp_public_nonaffine_conditioning(prototype, false);
        });
    }

    //! \brief All seven equation producers preserve the inherited symbolic uncertainty.
    void test_mp_public_symbolic_conditioning() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_mp_public_nonaffine_conditioning(prototype, true);
        });
    }

    //! \brief All seven equation producers satisfy the native physical accuracy contract.
    void test_mp_public_coordinated_conditioning() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_mp_public_nonaffine_conditioning(prototype, false, true);
            check_mp_public_nonaffine_conditioning(prototype, true, true);
        });
    }

    //! \brief Preserve the original Picard configurations while extending to every producer.
    void check_mp_affine_conditioning_matrix(bool symbolic) {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_public_affine_conditioning(ordinary, symbolic);
        check_mp_public_affine_conditioning(graded, symbolic);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_public_affine_conditioning(prototype, symbolic);
        });
    }

    void test_mp_public_affine_conditioning() { check_mp_affine_conditioning_matrix(false); }
    void test_mp_public_affine_symbolic_conditioning() { check_mp_affine_conditioning_matrix(true); }

    //! \brief Public physical sections compose the native reach on the carried chart.
    void test_mp_public_affine_physical_sections() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[1u], EffectiveScalarMultivariateFunction::constant(2u, 0u)});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const auto id = M::identity(chart, exact);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const ValidatedVectorMultivariateFunctionPatch mapping(M({id.get(0u) + B(delta), id.get(1u)}));
            const FloatMP limit(0.0009765625_x, precision);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                    for (const auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                        solver->set_affine_bounding_coordinates(coordinates);
                        const auto first = solver->step_native(ValidatedIntegrationRequest(field, mapping, suggest(h), start), limit);
                        const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                        for (const auto* result : {&first, &second}) {
                            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                            const auto& frame = result->affine_continuation()->state;
                            ARIADNE_TESTING_PROVE(frame.uses_native_mp());
                            ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), chart);
                            ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
                            ARIADNE_TESTING_PROVE(result->time_step() <= h);
                            for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                                for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                                    const B u(Dyadic(a), precision), v(Dyadic(b), precision);
                                    const Vector<B> sample{u, v};
                                    const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& map, const StepSizeType& instant) {
                                        const auto* native = dynamic_cast<const M*>(map.raw_pointer());
                                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                                        const auto actual = (*native)(sample);
                                        const B elapsed(Dyadic(instant - start), precision);
                                        ARIADNE_TESTING_PROVE(refines(u + B(delta) + elapsed*v, actual[0u]));
                                        ARIADNE_TESTING_EXPECT_EQUAL(actual[1u].lower_raw(), v.lower_raw());
                                        ARIADNE_TESTING_EXPECT_EQUAL(actual[1u].upper_raw(), v.upper_raw());
                                    };
                                    check(result->evolve_model(), result->final_time());
                                    check(frame.physical_mapping(), result->final_time());
                                    for (const auto& instant : {result->initial_time() + hlf(result->time_step()), result->final_time()}) {
                                        const auto sections = result->reach_sections(instant);
                                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                                        for (const auto& section : sections) check(section, instant);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    //! \brief Explicit affine bounder uses the selected coordinates and native precision.
    void test_mp_explicit_affine_bounder() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        struct RecordingBounder final : BounderBase {
            EulerBounder native;
            mutable std::vector<StepSizeType> durations;
            mutable std::vector<Vector<B>> observations;
            StepSizeType maximum;
            explicit RecordingBounder(const StepSizeType& cap)
                : BounderBase(DEFAULT_LIPSCHITZ_TOLERANCE, DEFAULT_MINIMUM_STEP_SIZE), maximum(cap) {}
            using BounderBase::compute;
            RecordingBounder* clone() const override { return new RecordingBounder(*this); }
            Void _write(OutputStream& os) const override { os << "RecordingMPAffineBounder"; }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction&,
                const BoxDomainType&, const BoxDomainType&, const Suggestion<StepSizeType>&) const override {
                throw std::logic_error("MP affine bounding fell back to adaptive DP");
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction&,
                const BoxDomainType&, const StepSizeType&, const BoxDomainType&,
                const Suggestion<StepSizeType>&) const override {
                throw std::logic_error("MP affine bounding fell back to adaptive DP");
            }
            std::optional<UpperBoxType> try_compute_fixed(const ValidatedVectorMultivariateFunction&,
                const BoxDomainType&, const StepSizeType&, const BoxDomainType&,
                bool, const StepSizeType&) const override {
                throw std::logic_error("MP affine bounding fell back to fixed DP");
            }
            std::optional<Vector<B>> try_compute_fixed_mp(const ValidatedVectorMultivariateFunction& field,
                const Vector<B>& initial, const StepSizeType& start, const Vector<B>& parameters,
                bool timed, const StepSizeType& duration, MultiplePrecision precision) const override {
                durations.push_back(duration);
                observations.push_back(initial);
                if (duration > maximum) return std::nullopt;
                return native.try_compute_fixed_mp(field, initial, start, parameters, timed, duration, precision);
            }
        };
        const ExactBoxType chart{{1, 1.125_x}};
        const StepSizeType h(0.03125_x), cap(0.015625_x);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, 1u)});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto id = M::identity(chart, exact);
            const M carried({id.get(0u) + B(delta)});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.03125_x, precision);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
                for (const auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                    solver->set_affine_bounding_coordinates(coordinates);
                    solver->set_affine_bounder(RecordingBounder(cap));
                    const ValidatedIntegrationRequest request(field, mapping, suggest(h));
                    const auto result = solver->step_native(request, limit);
                    const auto& bounder = dynamic_cast<const RecordingBounder&>(solver->affine_bounder());
                    ARIADNE_TESTING_REQUIRE(bounder.durations.size() >= 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(bounder.durations.front(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(bounder.durations[1u], cap);
                    ARIADNE_TESTING_PROVE(result.time_step() <= cap);
                    ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
                    for (const auto& observed : bounder.observations) {
                        ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].lower_raw().precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].upper_raw().precision(), precision);
                        if (coordinates == AffineBoundingCoordinates::PHYSICAL)
                            ARIADNE_TESTING_PROVE(observed[0u].lower_raw() > FloatMP(0.5_x, precision));
                        else
                            ARIADNE_TESTING_PROVE(observed[0u].upper_raw() < FloatMP(0.5_x, precision));
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                    for (const auto& x0 : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                        const auto x = B(Dyadic(x0), precision);
                        const auto actual = result.evolve_model()(Vector<B>{x})[0u];
                        ARIADNE_TESTING_PROVE(refines(x + B(delta) + B(Dyadic(result.time_step()), precision), actual));
                    }

                    // A fixed request cannot accept a shorter bounder result.
                    solver->set_affine_bounder(RecordingBounder(cap));
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        solver->step_native(NumericalProducerTestAccess::fixed_request(request), limit));
                    const auto& refused = dynamic_cast<const RecordingBounder&>(solver->affine_bounder());
                    ARIADNE_TESTING_EXPECT_EQUAL(refused.durations.size(), 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(refused.durations.front(), h);

                    // Internal local proof and caller's physical hard tube
                    // are different constraints, including on continuation.
                    solver->set_affine_bounder(RecordingBounder(h));
                    const Vector<B> wide{B(0u, 4u, precision)};
                    const auto continuation = ValidatedIntegrationRequest(field, result, suggest(cap));
                    const auto bounded = solver->step_native(continuation.with_native_mp_bounding_box(wide), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(bounded.time_step(), cap);
                    ARIADNE_TESTING_PROVE(refines(cast_singleton(bounded.native_reach<FloatMP>()[0u]), wide[0u]));
                    ARIADNE_TESTING_EXPECT_EQUAL(bounded.initial_time(), result.final_time());
                    const auto end = result.native_evolve<FloatMP>()[0u];
                    const Vector<B> tight{B(end.lower_bound().raw(), end.upper_bound().raw())};
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        solver->step_native(continuation.with_native_mp_bounding_box(tight), limit));
                }
            }
        }
    }

    //! \brief Run both actual Picard methods through the shared native producer.
    //! \brief Run both actual Picard producers on a prepared native symbolic chart.
    //! \brief Actual MP producers receive a retuned factory and native limit.
    void test_mp_picard_native_producer_retuning() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using Proposal = TypedNativeLocalAccuracyProposal<FloatMP>;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            Dyadic exact_tiny(1u);
            for (unsigned i = 0u; i != 1100u; ++i) exact_tiny = hlf(exact_tiny);
            const FloatMP tiny(exact_tiny, precision), initial_sweep(0x1p-12_x, precision);
            const FloatMP limit(0x1p-10_x, precision), tighter(0x1p-11_x, precision);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            for (bool threshold : {false, true}) {
                const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(precision, 4u,
                    threshold ? GradedSweepMode::Threshold : GradedSweepMode::ErrorBudget, initial_sweep);
                const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
                const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
                const ValidatedVectorMultivariateFunctionPatch mapping(M::identity(chart, exact));
                const auto fixed = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, mapping, suggest(duration)));
                const PreparedNumericalStep prepared(fixed);
                TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                    DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
                GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
                graded.set_maximum_error_refinement_iterations(2u);
                for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                               static_cast<IntegratorBase*>(&graded)}) {
                    solver->set_function_factory(factory);
                    const auto baseline = native_mp_local_accuracy_baseline(*solver, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*baseline.step_maximum_error, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*(threshold ? baseline.absolute_sweep_threshold
                        : baseline.ordinary_sweep_budget), initial_sweep);
                    const Proposal proposal{tighter, threshold ? std::optional<FloatMP>(tiny) : std::nullopt,
                        threshold ? std::nullopt : std::optional<FloatMP>(tiny)};
                    const auto trial = retune_native_mp_producer(*solver, limit, proposal);
                    ARIADNE_TESTING_REQUIRE(trial.solver != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(trial.limit, tighter);
                    const auto retuned = native_mp_local_accuracy_baseline(*trial.solver, trial.limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*(threshold ? retuned.absolute_sweep_threshold
                        : retuned.ordinary_sweep_budget), tiny);
                    const Proposal tolerance_only{tiny, std::nullopt, std::nullopt};
                    const auto tolerance_trial = retune_native_mp_producer(*solver, limit, tolerance_only);
                    ARIADNE_TESTING_PROVE(!tolerance_trial.solver);
                    ARIADNE_TESTING_EXPECT_EQUAL(tolerance_trial.limit, tiny);
                    const Proposal wrong{FloatMP(1u, other), std::nullopt, std::nullopt};
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        retune_native_mp_producer(*solver, limit, wrong));
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        native_mp_local_accuracy_baseline(*solver, FloatMP(1u, other)));
                    SizeType completions = 0u;
                    const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                        [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>& fresh) {
                            ++completions;
                            const auto properties = fresh.points->endpoint.properties();
                            ARIADNE_TESTING_EXPECT_EQUAL(properties.precision(), precision);
                            const auto parameter = threshold ? properties.absolute_sweep_threshold()
                                : properties.ordinary_sweep_budget();
                            ARIADNE_TESTING_REQUIRE(parameter.has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(*parameter, tiny);
                            return true;
                        }, &proposal);
                    ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                    const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                    const B sample(0.125_x, precision);
                    ARIADNE_TESTING_PROVE(refines(sample + B(duration, precision),
                        (*endpoint)(Vector<B>{sample})[0u]));
                    const auto unchanged = native_mp_local_accuracy_baseline(*solver, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(*(threshold ? unchanged.absolute_sweep_threshold
                        : unchanged.ordinary_sweep_budget), initial_sweep);
                    ARIADNE_TESTING_EXPECT_EQUAL(*unchanged.step_maximum_error, limit);
                }
            }
        }
    }

    //! \brief Actual MP producers retry at the certified completion boundary.
    //! \details The callback supplies a deliberate typed rejection to exercise
    //! replacement; it does not pretend to be a physical Horner certificate.
    void test_mp_picard_coordinated_prepared_retry() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.1875_x}};
        const StepSizeType duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.125_x, precision), tight(0.0625_x, precision), zero(0u, precision);
            const FloatMP sweep(0x1p-12_x, precision), tight_sweep(0x1p-13_x, precision);
            const Sweeper<FloatMP> sweeper = GradedThresholdSweeper<FloatMP>(precision, 6u, sweep);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const ValidatedVectorMultivariateFunctionPatch mapping(M::identity(chart, exact));
            const auto fixed = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, mapping, suggest(duration)));
            const PreparedNumericalStep prepared(fixed);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
            graded.set_maximum_error_refinement_iterations(2u);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                           static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                    {}, 2u, false, std::nullopt,
                    TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 1u, true, std::nullopt}};
                const TypedCoordinatedAccuracyHistory<FloatMP> history;
                TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                SizeType completions = 0u;
                const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>&) {
                        ++completions;
                        ARIADNE_TESTING_EXPECT_EQUAL(tentative.time_step(), duration);
                        ARIADNE_TESTING_REQUIRE(report.local.has_value());
                        ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 1u);
                        ARIADNE_TESTING_PROVE(report.local->endpoint[0u] > zero);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u].precision(), precision);
                        if (completions == 1u) {
                            ARIADNE_TESTING_EXPECT_EQUAL(*report.local->proposal.step_maximum_error, limit);
                            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, 0u);
                        }
                        ARIADNE_TESTING_EXPECT_EQUAL(*report.local->proposal.step_maximum_error, tight);
                        ARIADNE_TESTING_EXPECT_EQUAL(*report.local->proposal.absolute_sweep_threshold, tight_sweep);
                        return true;
                    }, nullptr, &candidate);
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
                const auto& rejected = report.rejected_steps.front();
                ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::LocalRetuning);
                ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, duration);
                ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, duration);
                ARIADNE_TESTING_REQUIRE(rejected.local.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(*rejected.local->proposal.step_maximum_error, limit);
                ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                const B sample(0.125_x, precision);
                ARIADNE_TESTING_PROVE(refines(sample * exp(B(duration, precision)),
                    (*endpoint)(Vector<B>{sample})[0u]));
                ARIADNE_TESTING_EXPECT_EQUAL(*native_mp_local_accuracy_baseline(*solver, limit).absolute_sweep_threshold, sweep);

                // A fixed request cannot use its configured temporal retry
                // allowance after exhausting its one permitted local retry.
                report = TypedCoordinatedAccuracyAttemptReport<FloatMP>{};
                completions = 0u;
                ARIADNE_TESTING_EXPECT_THROWS(CompositionAccuracyExceeded,
                    NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                        [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>&) -> bool {
                            ++completions;
                            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, 0u);
                        }, nullptr, &candidate));
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
                ARIADNE_TESTING_REQUIRE(report.rejected_steps.size() == 1u);
                ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                // A composition target needs actual retained carried operands.
                const auto unmapped = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, chart, suggest(duration)));
                const PreparedNumericalStep unprepared(unmapped);
                auto unsupported = configuration;
                unsupported.targets.endpoint = std::vector<FloatMP>{limit};
                TypedNativeCoordinatedAccuracyCandidate<FloatMP> targeted{unsupported, history, report};
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    NumericalProducerTestAccess::accept_mp_prepared(*solver, unprepared, limit, {}, nullptr, &targeted));
            }
        }
    }

    //! \brief Certify ordinary interval and symbolic MP composition on real producer coverings.
    void test_mp_picard_coordinated_composition() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType duration(0.03125_x);
        const auto one = EffectiveScalarMultivariateFunction::constant(1u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{one});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), inherited(0.03125_x, precision);
            const FloatMP limit(0.125_x, precision), reach_budget(0.015625_x, precision),
                endpoint_budget(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedThresholdSweeper<FloatMP>(
                precision, 4u, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto polynomial = M::identity(chart, sweeper);
            const SymbolicRemainderPolicy policy(16u);
            const State state(polynomial, State::Remainder(Vector<FloatMP>(1u, zero),
                Matrix<FloatMP>(1u, 1u, inherited), Vector<FloatMP>(1u, zero)), policy);
            const ValidatedVectorMultivariateFunctionPatch mapping(state.materialize());
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
            graded.set_maximum_error_refinement_iterations(2u);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                           static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                for (bool symbolic : {false, true}) {
                    if (symbolic) solver->set_remainder_policy(policy);
                    else solver->set_remainder_policy(IntervalRemainderPolicy{});
                    const auto fixed = NumericalProducerTestAccess::fixed_request(
                        ValidatedIntegrationRequest(field, symbolic
                            ? native_symbolic_flow_domain(state) : cast_exact_box(UpperBoxType(mapping.range())),
                            suggest(duration)));
                    const PreparedNumericalStep prepared(fixed, chart, std::nullopt, mapping,
                        nullptr, nullptr, symbolic ? &state : nullptr);
                    for (bool target_reach : {false, true}) {
                        const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                            {target_reach ? std::optional<std::vector<FloatMP>>(std::vector<FloatMP>{reach_budget}) : std::nullopt,
                             std::vector<FloatMP>{endpoint_budget}}, 0u, false, std::nullopt,
                            TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, std::nullopt}};
                        const TypedCoordinatedAccuracyHistory<FloatMP> history;
                        TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                        TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                        const auto result = NumericalProducerTestAccess::accept_mp_prepared(
                            *solver, prepared, limit, {}, nullptr, &candidate);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                        const auto check = [&](const auto& record, const FloatMP& target) {
                            const auto certificate = composition_certificate(record);
                            ARIADNE_TESTING_PROVE(certificate.complete());
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_targets[0u], target);
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                            ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= target);
                        };
                        check(*report.record.endpoint, endpoint_budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(),
                            target_reach ? result.reach_models().size() : 0u);
                        for (const auto& branch : report.record.reaches) check(branch, reach_budget);
                        const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto value = (*endpoint)(Vector<B>{B(zero)})[0u];
                        ARIADNE_TESTING_PROVE(refines(B(duration, precision) - B(inherited), value));
                        ARIADNE_TESTING_PROVE(refines(B(duration, precision) + B(inherited), value));
                        ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                    }
                }
            }
        }
    }

    void test_mp_picard_prepared_symbolic_producer() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u]-x[0u]+1, x[1u]-x[1u]+1});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(16u));
            const ValidatedVectorMultivariateFunctionPatch observation(initial.materialize());
            const auto domain = native_symbolic_flow_domain(initial);
            const auto fixed = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, domain, suggest(duration), start));
            const PreparedNumericalStep prepared(fixed, chart, std::nullopt, observation,
                nullptr, nullptr, &initial);
            ARIADNE_TESTING_REQUIRE(prepared.native_symbolic_state<FloatMP>() != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.native_symbolic_state<FloatMP>()->precision(), precision);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, prepared.symbolic_state());
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0x1p-10_x, precision);
            for (const IntegratorBase* solver : {static_cast<const IntegratorBase*>(&ordinary),
                                                static_cast<const IntegratorBase*>(&graded)}) {
                SizeType completions = 0u;
                const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>& evidence) {
                        ++completions;
                        ARIADNE_TESTING_PROVE(tentative.has_symbolic_continuation());
                        ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.precision(), precision);
                        ARIADNE_TESTING_PROVE(evidence.symbolic_native_time_index.has_value());
                        ARIADNE_TESTING_PROVE(!evidence.interval_composition);
                        return true;
                    });
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                const auto* flow = result.native_symbolic_continuation<FloatMP>();
                ARIADNE_TESTING_REQUIRE(flow != nullptr);
                const auto check = [&](const State& branch, const StepSizeType& elapsed) {
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                    const Vector<B> sample(2u, B(zero));
                    const B exact(elapsed, precision);
                    const auto value = branch(sample);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(refines(exact - B(radius), value[i]));
                        ARIADNE_TESTING_PROVE(refines(exact + B(radius), value[i]));
                    }
                    const Vector<FloatMP> difference{one, -one};
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < radius);
                };
                check(flow->reach_section(start + hlf(duration)), hlf(duration));
                check(flow->evolve_model(), duration);
            }
        }
    }

    //! \brief Exercise the ordinary native Picard producer transaction.
    //! \brief Public native symbolic dispatch shares the qualified producer transaction.
    void test_mp_public_symbolic_picard() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]+1});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0x1p-10_x, precision);
            const ValidatedIntegrationRequest request(field, initial, suggest(duration), start);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                          static_cast<IntegratorBase*>(&graded)}) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_remainder_policy(policy);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(request));
                const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(request, FloatMP(0x1p-10_x, other)));
                const auto first = solver->step_native(request, limit);
                const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(duration)), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                for (const auto* step : {&first, &second}) {
                    ARIADNE_TESTING_PROVE(step->time_step() > StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(step->time_step() <= duration);
                    ARIADNE_TESTING_REQUIRE(step->parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(step->parameter_partition()->domain(), chart);
                    const auto* flow = step->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    const auto check = [&](const State& branch, const StepSizeType& instant) {
                        ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                        const B elapsed(instant - start, precision);
                        const auto value = branch(Vector<B>(2u, B(zero)));
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(refines(elapsed - B(radius), value[i]));
                            ARIADNE_TESTING_PROVE(refines(elapsed + B(radius), value[i]));
                        }
                        ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one, -one}).raw() < radius);
                    };
                    const auto midpoint = step->initial_time() + hlf(step->time_step());
                    check(flow->reach_section(midpoint), midpoint);
                    check(flow->evolve_model(), step->final_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(step->native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                }
                const auto fresh = solver->step_native(ValidatedIntegrationRequest(field, chart,
                    suggest(duration), start), limit);
                ARIADNE_TESTING_REQUIRE(fresh.native_symbolic_continuation<FloatMP>() != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh.evolve_model().domain(), chart);
            }
        }
    }

    //! \brief Exercise the ordinary native Picard producer transaction.
    //! \brief Classical SERIES uses native jets and one retained reference through public continuation.
    //! \brief Retain native original physical Procedure provenance through affine continuation.
    //! \brief Native Gronwall evidence, materialized proposals and ordered fallback.
    //! \brief Native exponential proposal order and independent multi-slab continuation.
    //! \brief The absolute equation clock is not a DP function-domain coordinate.
    //! \details The elapsed-last posterior and exponential polynomial domains
    //! represent [0,h], while t0 is a non-binary64-representable exact dyadic.
    void test_mp_elapsed_last_exact_clock() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}};
        const StepSizeType start = StepSizeType(1u) + StepSizeType(0x1p-70_x);
        const StepSizeType h(0.0625_x);
        ARIADNE_TESTING_PROVE(Dyadic(FloatDP(start, down, dp)) != start);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(2u,1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time});
        for (const auto& precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const FloatMP limit(0x1p-85_x, precision);
            PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
            ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(2u),
                TemporalOrder(4u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
                ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, initial, start, suggest(h), ExactBoxType(0u)));
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&posterior),
                                          static_cast<IntegratorBase*>(&exponential)}) {
                solver->set_function_factory(factory);
                const auto first = solver->step_native(request, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(first.reach_time_offset(), start);
                const B x0(0.15625_x, precision);
                const auto verify = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& elapsed) {
                    const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(native != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), initial);
                    const B t(elapsed, precision);
                    const B exact = x0 + t*B(start,precision) + hlf(t*t);
                    const B narrowed = x0 + t + hlf(t*t);
                    const auto value = (*native)(Vector<B>{x0})[0u];
                    ARIADNE_TESTING_PROVE(refines(exact,value));
                    ARIADNE_TESTING_PROVE(narrowed.upper_raw() < value.lower_raw() ||
                                          value.upper_raw() < narrowed.lower_raw());
                    ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
                };
                verify(first.evolve_model(),h);
                const auto sections = first.reach_sections(start+hlf(h));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections) verify(section,hlf(h));
            }
        }
    }

    void test_mp_exponential_series_native() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}}, parameters{{0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.0625_x);
        const auto args = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{args[1u]+args[2u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const FloatMP limit(0x1p-15_x, precision);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(timed, initial, start, suggest(h), parameters));
            const Vector<B> wide{B(Dyadic(-1), Dyadic(2), precision)};
            const auto fixed = request.with_native_mp_bounding_box(wide);
            // Constant forcing omits the time slope: it cannot meet the
            // prescribed tolerance at this duration, although the exact
            // linear-in-time forcing can.
            ExponentialSeriesIntegrator baseline(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(4u));
            baseline.set_function_factory(factory);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, baseline.step_native(fixed, limit));

            for (auto construction : {ExponentialResidualConstruction::INTERPOLATION, ExponentialResidualConstruction::GRADED}) {
                for (auto policy : {ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY}) {
                    if (construction == ExponentialResidualConstruction::INTERPOLATION &&
                        policy == ExponentialGradedCandidatePolicy::GRADED_ONLY) continue;
                    ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(4u),
                        4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u, construction, policy, 0u, true);
                    solver.set_function_factory(factory);
                    const auto first = solver.step_native(fixed, limit);
                    const auto next = solver.step_native(NumericalProducerTestAccess::fixed_request(
                        ValidatedIntegrationRequest(timed, first, suggest(h))), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
                    const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& time) {
                        const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), product(initial, parameters));
                        const B elapsed(time-start, precision), x0(0.15625_x, precision), p(0.625_x, precision);
                        const B exact = x0+elapsed*(B(start, precision)+p)+hlf(elapsed*elapsed);
                        ARIADNE_TESTING_PROVE(refines(exact, (*native)(Vector<B>{x0,p})[0u]));
                    };
                    for (const auto* result : {&first, &next}) {
                        check(result->evolve_model(), result->final_time());
                        ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain(), parameters);
                        ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                        const auto middle = result->initial_time()+hlf(h);
                        const auto sections = result->reach_sections(middle);
                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                        for (const auto& section : sections) check(section, middle);
                    }
                    const Vector<B> tight{B(Dyadic(0.125_x), Dyadic(0.1875_x), precision)};
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(request.with_native_mp_bounding_box(tight), limit));
                    const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(fixed, FloatMP(0x1p-15_x, other)));
                }
            }

            // Force temporal subdivision with a low-degree representation
            // of a genuinely non-polynomial reference. The endpoint must
            // be independent of the last slab and preserve native bounds.
            const auto x = EffectiveScalarMultivariateFunction::coordinate(1u,0u);
            const ValidatedVectorMultivariateFunction decay(EffectiveVectorMultivariateFunction{-x});
            const ExactBoxType positive{{1.0_x,1.125_x}};
            const StepSizeType duration(0.25_x);
            ExponentialSeriesIntegrator multislab(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
            multislab.set_function_factory(factory);
            const auto result = multislab.step_native(NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(decay, positive, suggest(duration))), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
            ARIADNE_TESTING_REQUIRE(result.reach_models().size()>1u);
            StepSizeType left(0u);
            for (const auto& patch : result.reach_models()) {
                const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(StepSizeType(native->domain()[1u].lower_bound()), left);
                left = StepSizeType(native->domain()[1u].upper_bound());
                ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(left, duration);
            const auto endpoint = result.evolve_model();
            const auto* native = dynamic_cast<const M*>(endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
            const B sample(1.0625_x, precision);
            const B analytic = sample*exp(-B(duration,precision));
            const B evaluated = (*native)(Vector<B>{sample})[0u];
            ARIADNE_TESTING_PROVE(analytic.lower_raw() <= evaluated.upper_raw() &&
                                  evaluated.lower_raw() <= analytic.upper_raw());
            ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
        }
    }

    void test_mp_posterior_taylor_native() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}}, parameters{{0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto args = EffectiveScalarMultivariateFunction::coordinates(3u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{args[1u]+args[2u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            PosteriorTaylorIntegrator solver(StepMaximumError(1e-6), SpacialOrder(2u), TemporalOrder(2u));
            solver.set_function_factory(ValidatedFunctionPatchFactory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
            const FloatMP limit(0x1p-10_x, precision);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, initial, start, suggest(h), parameters));
            const Vector<B> wide{B(Dyadic(-1), Dyadic(2), precision)};
            const auto first = solver.step_native(request.with_native_mp_bounding_box(wide), limit);
            const auto next = solver.step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
            for (const auto* result : {&first, &next}) {
                const auto endpoint = result->evolve_model();
                const auto* native = dynamic_cast<const M*>(endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), product(initial, parameters));
                const B elapsed(result->final_time()-start, precision);
                const B x(0.15625_x, precision), p(0.625_x, precision);
                ARIADNE_TESTING_PROVE(refines(x+elapsed*(B(start, precision)+p)+hlf(elapsed*elapsed), (*native)(Vector<B>{x,p})[0u]));
            }
            const auto evidence = prepare_posterior_flow_evidence(field, initial, h, start, parameters, true, limit, 2u, 2u);
            const auto radius = posterior_flow_radius(evidence, product(initial, parameters));
            ARIADNE_TESTING_REQUIRE(radius.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(radius->precision(), precision);
            const Vector<B> tight{B(Dyadic(0.125_x), Dyadic(0.1875_x), precision)};
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(request.with_native_mp_bounding_box(tight), limit));
            const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
            const ValidatedVectorMultivariateFunction stiff(EffectiveVectorMultivariateFunction{64*x});
            const auto fixed = NumericalProducerTestAccess::fixed_request(ValidatedIntegrationRequest(stiff, initial, suggest(h)));
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
            const auto other = MultiplePrecision(precision.bits()==53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(request, FloatMP(0x1p-10_x, other)));
            const TypedPosteriorCorrectionBounds<FloatMP> bad{FloatMP(0u, other), FloatMP(0u, precision)};
            ARIADNE_TESTING_PROVE(!certify_contractive_correction<FloatMP>({{bad,bad}}, limit).has_value());
        }
    }

    //! \brief Force fresh native MP partition refinement by the posterior contraction proof.
    //! \details Preserve the analytic DP discriminator in test_native_posterior_kernel:
    //! x'=x with x(0)=p(1-p). The root Bernstein observation is [0,1/2],
    //! whereas each half gives [0,1/4]. No partition is seeded and no
    //! proof is replaced. Only the permitted subdivision depth is changed.
    void test_mp_posterior_fresh_partition() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        const StepSizeType requested(0.5_x), smaller(0.25_x), floor_duration(0.0625_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP limit(0.25_x, precision), zero(0u, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = M::identity(chart, sweeper);
            const auto p = coordinates.get(0u);
            const M carried({p - sqr(p)});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const ValidatedIntegrationRequest request(field, mapping, suggest(requested));
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_PROVE(!request.inherited_parameter_partition().has_value());
            ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            PosteriorTaylorIntegrator solver(StepMaximumError(0.25), SpacialOrder(1u),
                TemporalOrder(1u), MinimumStepSize(0.0625_x));
            solver.set_function_factory(factory);
            NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
            const auto reduced = solver.step_native(request, limit);
            ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), smaller);
            ARIADNE_TESTING_REQUIRE(reduced.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(reduced.parameter_partition()->maximum_depth(), 0u);

            NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto split = solver.step_native(fixed, limit);
            ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
            ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
            const auto leaves = split.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
            const auto continued = solver.step_native(
                ValidatedIntegrationRequest(field, split, suggest(floor_duration)), limit);
            ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), split.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.time_step(), floor_duration);
            ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->subdomains()[0u], leaves[0u]);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->subdomains()[1u], leaves[1u]);

            const auto verify_result = [&](const ValidatedIntegrationStep* result) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                const auto* endpoint = dynamic_cast<const M*>(result->evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                const auto middle = result->initial_time() + hlf(result->time_step());
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const B& sample : {B(0u, precision), B(0.25_x, precision), B(0.5_x, precision),
                                        B(0.75_x, precision), B(1u, precision)}) {
                    const B initial = sample * (B(1u, precision)-sample);
                    ARIADNE_TESTING_PROVE(refines(initial * exp(B(result->final_time(), precision)),
                        (*endpoint)(Vector<B>{sample})[0u]));
                    for (const auto& section : sections) {
                        const auto* native = dynamic_cast<const M*>(section.raw_pointer());
                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                        ARIADNE_TESTING_PROVE(refines(initial * exp(B(middle, precision)),
                            (*native)(Vector<B>{sample})[0u]));
                    }
                }
            };
            verify_result(&reduced);
            verify_result(&split);
            verify_result(&continued);

            // The original two leaves were necessary for the numerical
            // certificate. Both retaining policies must preserve them.
            const ValidatedIntegrationRequest inherited(field, split, suggest(floor_duration));
            ARIADNE_TESTING_REQUIRE(inherited.inherited_parameter_partition().has_value());
            const auto* original_endpoint = split.evolve_model().raw_pointer();
            for (const auto policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY}) {
                const std::unique_ptr<IntegratorBase> branch(solver.clone());
                NumericalProducerTestAccess::enable(*branch, 1u, policy);
                const auto retained = branch->step_native(inherited, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(retained.initial_time(), split.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.time_step(), floor_duration);
                ARIADNE_TESTING_REQUIRE(retained.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.parameter_partition()->maximum_depth(), 1u);
                const auto current = retained.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(current.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(current[0u], leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(current[1u], leaves[1u]);
                verify_result(&retained);
                ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                const auto original = split.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(original.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(original[0u], leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(original[1u], leaves[1u]);
                ARIADNE_TESTING_PROVE(split.evolve_model().raw_pointer() == original_endpoint);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(carried.model(0u).error().raw(), zero);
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

    //! \brief Solver families sharing the odd-cubic fresh partition fixture.
    enum class OddCubicPartitionFamily { Series, Picard, SelfBounding, Gronwall };

    //! \brief Distinguish genuine MP leaf accuracy from global candidate availability.
    //! \details Use the odd cubic carried chart of the existing DP regressions.
    //! Measure actual root and half-chart certificates at native precision,
    //! then fix a tolerance strictly between them. No synthetic leaf predicate.
    void check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily family) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        struct ClassicalProbe : TaylorSeriesIntegrator {
            using TaylorSeriesIntegrator::TaylorSeriesIntegrator;
            using TaylorSeriesIntegrator::_mp_numerical_producer;
        };
        struct GradedProbe : GradedTaylorSeriesIntegrator {
            using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;
            using GradedTaylorSeriesIntegrator::_mp_numerical_producer;
        };
        struct PicardProbe : TaylorPicardIntegrator {
            using TaylorPicardIntegrator::TaylorPicardIntegrator;
            using TaylorPicardIntegrator::_mp_numerical_producer;
        };
        struct GradedPicardProbe : GradedTaylorPicardIntegrator {
            using GradedTaylorPicardIntegrator::GradedTaylorPicardIntegrator;
            using GradedTaylorPicardIntegrator::_mp_numerical_producer;
        };
        struct SelfBoundingProbe : TaylorSeriesBounderIntegrator {
            using TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator;
            using TaylorSeriesBounderIntegrator::_mp_numerical_producer;
        };
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        const StepSizeType requested(0.125_x), start(0.5_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const FloatMP broad(1u, precision), zero(0u, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = M::identity(chart, sweeper);
            const auto p = coordinates.get(0u);
            const M carried({(p-sqr(p))*(p+p-B(1u, precision))});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const ValidatedIntegrationRequest request(field, mapping, suggest(requested), start);
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            const auto check = [&](auto& solver) {
                solver.set_function_factory(factory);
                NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
                auto producer = solver._mp_numerical_producer(broad);
                ARIADNE_TESTING_REQUIRE(producer != nullptr);
                const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                ARIADNE_TESTING_REQUIRE(candidate != nullptr);
                const auto root = producer->certify(*candidate, chart);
                const auto left = producer->certify(*candidate, halves.first);
                const auto right = producer->certify(*candidate, halves.second);
                ARIADNE_TESTING_REQUIRE(root.has_value());
                ARIADNE_TESTING_REQUIRE(left.has_value());
                ARIADNE_TESTING_REQUIRE(right.has_value());
                const auto maximum = [&](const TypedNumericalCertificate<FloatMP>& proof) {
                    FloatMP error(0u, precision);
                    for (const auto& row : proof.errors.reach)
                        for (const auto& radius : row) error = max(error, radius);
                    for (const auto& radius : proof.errors.endpoint) error = max(error, radius);
                    return error;
                };
                auto root_error = maximum(*root);
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(solver)>, GradedPicardProbe>) {
                    // Both root certificates must fail the discriminating
                    // budget, not just the preferred broad-budget proof.
                    const auto fallback_root = producer->certify_with_budget(*candidate, chart,
                        std::optional<FloatMP>(zero), true);
                    ARIADNE_TESTING_REQUIRE(fallback_root.has_value());
                    root_error = min(root_error, maximum(*fallback_root));
                }
                const auto leaf_error = max(maximum(*left), maximum(*right));
                ARIADNE_TESTING_REQUIRE(leaf_error < root_error);
                const FloatMP limit = hlf(B(leaf_error)+B(root_error)).value();
                ARIADNE_TESTING_EXPECT_EQUAL(limit.precision(), precision);
                ARIADNE_TESTING_REQUIRE(leaf_error < limit && limit < root_error);

                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(solver)>, SelfBoundingProbe>) {
                    // The self-inclusion theorem is independent of auxiliary
                    // Euler partition geometry, and its tolerance is strict.
                    ARIADNE_TESTING_PROVE(producer->strict_maximum_error());
                    solver.set_bounding_partition_depth(1u);
                    auto auxiliary = solver._mp_numerical_producer(broad);
                    const auto auxiliary_candidate = auxiliary->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                    ARIADNE_TESTING_REQUIRE(auxiliary_candidate != nullptr);
                    const auto auxiliary_root = auxiliary->certify(*auxiliary_candidate, chart);
                    ARIADNE_TESTING_REQUIRE(auxiliary_root.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(maximum(*auxiliary_root), root_error);
                    solver.set_bounding_partition_depth(0u);
                    auto equality = solver._mp_numerical_producer(root_error);
                    const auto equality_candidate = equality->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                    ARIADNE_TESTING_REQUIRE(equality_candidate != nullptr);
                    const auto equality_proof = equality->certify(*equality_candidate, chart);
                    ARIADNE_TESTING_REQUIRE(equality_proof.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(maximum(*equality_proof), root_error);
                    ARIADNE_TESTING_PROVE(native_parameter_proof_status(equality_proof,
                        equality->maximum_error(), equality->strict_maximum_error()) == NativeParameterProofStatus::AboveTolerance);
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, root_error));
                }

                // Recreate the actual producer at the selected tolerance.
                // Ensure the discrimination survives its configured limit.
                auto restricted = solver._mp_numerical_producer(limit);
                const auto trial = restricted->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                ARIADNE_TESTING_REQUIRE(trial != nullptr);
                ARIADNE_TESTING_PROVE(native_parameter_proof_status(restricted->certify(*trial, chart),
                    restricted->maximum_error(), restricted->strict_maximum_error()) == NativeParameterProofStatus::AboveTolerance);
                for (const auto& leaf : {halves.first, halves.second}) {
                    ARIADNE_TESTING_PROVE(native_parameter_proof_status(restricted->certify(*trial, leaf),
                        restricted->maximum_error(), restricted->strict_maximum_error()) == NativeParameterProofStatus::Certified);
                }
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
                const auto reduced = solver.step_native(request, limit);
                ARIADNE_TESTING_PROVE(reduced.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(reduced.time_step() < requested);
                ARIADNE_TESTING_REQUIRE(reduced.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(reduced.parameter_partition()->maximum_depth(), 0u);
                NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
                const auto split = solver.step_native(fixed, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), requested);
                ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                const auto leaves = split.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
                ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
                const auto verify_result = [&](const ValidatedIntegrationStep& result) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                    const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                    ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                    const auto middle = result.initial_time() + hlf(result.time_step());
                    const auto sections = result.reach_sections(middle);
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const B& sample : {B(0u, precision), B(0.25_x, precision), B(0.5_x, precision),
                                            B(0.75_x, precision), B(1u, precision)}) {
                        const B initial = sample*(B(1u, precision)-sample)*(sample+sample-B(1u, precision));
                        ARIADNE_TESTING_PROVE(refines(initial*exp(B(result.final_time()-start, precision)),
                            (*endpoint)(Vector<B>{sample})[0u]));
                        for (const auto& section : sections) {
                            const auto* native = dynamic_cast<const M*>(section.raw_pointer());
                            ARIADNE_TESTING_REQUIRE(native != nullptr);
                            ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                            ARIADNE_TESTING_PROVE(refines(initial*exp(B(middle-start, precision)),
                                (*native)(Vector<B>{sample})[0u]));
                        }
                    }
                };
                ARIADNE_TESTING_EXPECT_EQUAL(reduced.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
                verify_result(reduced);
                verify_result(split);

                // Unlike the geometry-seeded continuation matrix, this
                // tree was necessary for the actual preceding numerical proof.
                // All branches start from exactly the same accepted step.
                const StepSizeType short_step(0.0009765625_x);
                const ValidatedIntegrationRequest next(field, split, suggest(short_step));
                ARIADNE_TESTING_REQUIRE(next.inherited_parameter_partition().has_value());
                const auto* original_endpoint = split.evolve_model().raw_pointer();
                for (const auto policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                    ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
                    const std::unique_ptr<IntegratorBase> continuation(solver.clone());
                    NumericalProducerTestAccess::enable(*continuation, 1u, policy);
                    const auto continued = continuation->step_native(next, limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), split.final_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(continued.time_step(), short_step);
                    ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
                    const auto current_leaves = continued.parameter_partition()->subdomains();
                    if (policy == ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION) {
                        ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 0u);
                        ARIADNE_TESTING_REQUIRE(current_leaves.size() == 1u);
                        ARIADNE_TESTING_EXPECT_EQUAL(current_leaves[0u], chart);
                    } else {
                        ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->maximum_depth(), 1u);
                        ARIADNE_TESTING_REQUIRE(current_leaves.size() == 2u);
                        ARIADNE_TESTING_EXPECT_EQUAL(current_leaves[0u], leaves[0u]);
                        ARIADNE_TESTING_EXPECT_EQUAL(current_leaves[1u], leaves[1u]);
                    }
                    verify_result(continued);
                    ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                    const auto retained = split.parameter_partition()->subdomains();
                    ARIADNE_TESTING_REQUIRE(retained.size() == 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(retained[0u], leaves[0u]);
                    ARIADNE_TESTING_EXPECT_EQUAL(retained[1u], leaves[1u]);
                    ARIADNE_TESTING_PROVE(split.evolve_model().raw_pointer() == original_endpoint);
                }
                ARIADNE_TESTING_EXPECT_EQUAL(carried.model(0u).error().raw(), zero);
            };
            if (family == OddCubicPartitionFamily::SelfBounding) {
                SelfBoundingProbe self_bounding(StepMaximumError(1.0), TrivialSweeper<FloatDP>(dp),
                    DEFAULT_LIPSCHITZ_TOLERANCE, Order(1u));
                // This external Euler tolerance would reject h=1/8 for x'=x.
                // The producer must establish existence by self-inclusion.
                self_bounding.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
                check(self_bounding);
            } else if (family == OddCubicPartitionFamily::Picard) {
                PicardProbe ordinary(StepMaximumError(1.0), TrivialSweeper<FloatDP>(dp),
                    DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(2u), MaximumTemporalOrder(2u));
                GradedPicardProbe graded(StepMaximumError(1.0), Order(2u));
                graded.set_maximum_error_refinement_iterations(1u);
                check(ordinary);
                check(graded);
            } else {
                if (family == OddCubicPartitionFamily::Series) {
                    ClassicalProbe classical(StepMaximumError(1.0), Order(1u));
                    check(classical);
                }
                GradedProbe graded(StepMaximumError(1.0));
                graded.set_minimum_spacial_order(1u);
                graded.set_maximum_spacial_order(1u);
                graded.set_minimum_temporal_order(1u);
                graded.set_maximum_temporal_order(1u);
                if (family == OddCubicPartitionFamily::Gronwall) {
                    graded.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
                    graded.set_gronwall_residual_evaluation_degree(3u);
                }
                check(graded);
            }
        }
    }

    //! \brief Classical and direct graded SERIES: fixed first-order coefficients.
    void test_mp_series_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::Series);
    }

    //! \brief Ordinary and graded Picard: fixed recurrence and refinement settings.
    void test_mp_picard_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::Picard);
    }

    //! \brief Self-bounding SERIES: genuine self-inclusion and strict accuracy.
    void test_mp_self_bounding_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::SelfBounding);
    }

    //! \brief Direct Gronwall: fresh subdivision driven by the actual defect certificate.
    void test_mp_graded_gronwall_fresh_partition() {
        check_mp_odd_cubic_fresh_partition(OddCubicPartitionFamily::Gronwall);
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

    void test_mp_picard_common_producer() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using Feedback = TypedNativeProposalFeedback<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType initial{{0.125_x, 0.1875_x}};
        const ExactBoxType parameters{{0.5_x, 0.75_x}};
        const auto chart = product(initial, parameters);
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*p});
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = MPModel::identity(chart, sweeper);
            const B shift(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const MPModel mapping({coordinates[0u] + shift});
            const ValidatedVectorMultivariateFunctionPatch erased(mapping);
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, erased, StepSizeType(0u), suggest(h), parameters));
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.125_x, precision);
            auto first = make_mp_picard_producer(ordinary, limit);
            auto second = make_mp_picard_producer(graded, limit);
            // Public native dispatch: fresh projection and adaptive continuation.
            // These calls do not use the internal qualification switch.
            for (const IntegratorBase* solver : {static_cast<const IntegratorBase*>(&ordinary),
                                                static_cast<const IntegratorBase*>(&graded)}) {
                const ValidatedIntegrationRequest fresh_request(field, initial, StepSizeType(0u), suggest(h), parameters);
                const auto fresh = solver->step_native(fresh_request, limit);
                const auto* fresh_endpoint = dynamic_cast<const MPModel*>(fresh.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(fresh_endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh_endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh_endpoint->domain(), chart);
                ARIADNE_TESTING_PROVE(fresh.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(fresh.time_step() <= h);
                // The public native tube is per-request, not inherited
                // numerical history. Keep its MP-only endpoint and the
                // exact prescribed duration through fixed preparation.
                const Dyadic delta(FloatMP(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision));
                const Vector<B> supplied{B(Dyadic(-1), Dyadic(2u) + delta, precision)};
                const auto bounded = fresh_request.with_native_mp_bounding_box(supplied);
                ARIADNE_TESTING_PROVE(!bounded.step_size_is_maximum());
                ARIADNE_TESTING_PROVE(!bounded.has_bounding_box());
                ARIADNE_TESTING_PROVE(bounded.has_native_mp_bounding_box());
                ARIADNE_TESTING_PROVE(bounded.has_state_bound_constraint());
                const FixedNumericalRequest fixed_bounded(bounded);
                ARIADNE_TESTING_EXPECT_EQUAL(fixed_bounded.native_mp_bounding_box()[0u].upper_raw(),
                    supplied[0u].upper_raw());
                const auto bounded_step = solver->step_native(bounded, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_step.time_step(), h);
                ARIADNE_TESTING_PROVE(refines(cast_singleton(bounded_step.native_reach<FloatMP>()[0u]), supplied[0u]));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(bounded));
                const MultiplePrecision wrong_pr(precision.bits() == 53u ? 128_bits : 53_bits);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(bounded, FloatMP(0.125_x, wrong_pr)));
                const ValidatedIntegrationRequest continuation(field, fresh, suggest(h));
                const auto bounded_continuation = continuation.with_native_mp_bounding_box(supplied);
                const auto bounded_next = solver->step_native(bounded_continuation, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_next.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_next.initial_time(), fresh.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(bounded_next.evolve_model().domain(), chart);
                ARIADNE_TESTING_PROVE(refines(cast_singleton(bounded_next.native_reach<FloatMP>()[0u]), supplied[0u]));
                const auto next = solver->step_native(continuation, limit);
                const auto* endpoint = dynamic_cast<const MPModel*>(next.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), fresh.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(next.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_PROVE(next.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(next.time_step() <= h);
                for (const auto& a : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
                        const B elapsed(Dyadic(next.final_time()), precision);
                        ARIADNE_TESTING_PROVE(refines(state * exp(parameter * elapsed),
                            (*endpoint)(Vector<B>{state, parameter})[0u]));
                    }
                }
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(fresh_request, FloatMP(0u, precision)));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(continuation, FloatMP(0.125_x,
                        MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits))));
            }
            // Reject mixed bit counts rather than silently rounding either
            // the carried model or the configured native tolerance.
            const MultiplePrecision other_precision(precision.bits() == 53u ? 128_bits : 53_bits);
            const FloatMP mismatched_limit(0.125_x, other_precision);
            for (auto* incompatible : {first.get(), second.get()}) {
                const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other_precision);
                // The chart has two arguments, but only its first
                // coordinate is a physical state; the second is a fixed
                // parameter. Preserve that distinction at the other precision.
                const auto other_coordinates = MPModel::identity(chart, other_sweeper);
                const MPModel other_native({other_coordinates[0u]});
                const ValidatedVectorMultivariateFunctionPatch other_mapping(other_native);
                const auto other_request = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, other_mapping, StepSizeType(0u), suggest(h), parameters));
                ARIADNE_TESTING_EXPECT_EQUAL(other_request.initial().dimension(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(other_request.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    incompatible->generate(FixedNumericalRequest(other_request), 0u, std::nullopt));
            }
            auto wrong_first = make_mp_picard_producer(ordinary, mismatched_limit);
            auto wrong_second = make_mp_picard_producer(graded, mismatched_limit);
            for (auto* incompatible : {wrong_first.get(), wrong_second.get()}) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    incompatible->generate(FixedNumericalRequest(request), 0u, std::nullopt));
            }
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                make_mp_picard_producer(ordinary, FloatMP(0u, precision)));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                make_mp_picard_producer(graded, FloatMP(0u, precision)));
            NumericalProducerTestAccess::enable(ordinary, 1u, ParameterPartitionPolicy::STATIC);
            NumericalProducerTestAccess::enable(graded, 1u, ParameterPartitionPolicy::STATIC);
            for (auto* producer : {first.get(), second.get()}) {
                const IntegratorBase& solver = producer == first.get()
                    ? static_cast<const IntegratorBase&>(ordinary)
                    : static_cast<const IntegratorBase&>(graded);
                const auto seed = ParameterPartition(chart).certify(erased, 1u,
                    [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
                    ParameterPartitionPolicy::STATIC);
                ARIADNE_TESTING_REQUIRE(seed.has_value());
                const auto prepare = [&](const StepSizeType& duration, SizeType slot, const std::optional<Feedback>& feedback) {
                    ARIADNE_TESTING_EXPECT_EQUAL(duration, h);
                    auto candidate = producer->generate(FixedNumericalRequest(request), slot, feedback);
                    ARIADNE_TESTING_REQUIRE(candidate != nullptr);
                    return NumericalCandidateHandle{std::move(candidate)};
                };
                const auto prove = [&](const NumericalCandidateHandle& candidate, const ExactBoxType& leaf) {
                    return producer->certify(*candidate.value, leaf);
                };
                TypedNativeParameterStepTrial<FloatMP> trial{h, producer->minimum_duration(), false, 1u,
                    ParameterPartitionPolicy::STATIC, limit};
                const auto accepted = certify_native_parameter_step(chart, seed, trial, prepare, prove);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.certificates.size(), 2u);
                for (const auto& leaf : accepted.certificates) {
                    ARIADNE_TESTING_EXPECT_EQUAL(leaf.evidence.errors.endpoint[0u].precision(), precision);
                    ARIADNE_TESTING_REQUIRE(leaf.evidence.carried_errors.has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(leaf.evidence.carried_errors->endpoint[0u].precision(), precision);
                }
                const auto maps = producer->assemble(*accepted.candidate.value, accepted.certificates);
                ARIADNE_TESTING_REQUIRE(maps.fresh != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(maps.fresh->points->endpoint.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(maps.fresh->correction.endpoint[0u].precision(), precision);
                ARIADNE_TESTING_REQUIRE(maps.fresh->interval_composition != nullptr);
                const auto& operands = *maps.fresh->interval_composition;
                ARIADNE_TESTING_EXPECT_EQUAL(operands.endpoint.point.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(operands.endpoint.arguments.precision(), precision);
                ARIADNE_TESTING_REQUIRE(!maps.fresh->symbolic_native_time_index.has_value());
                ARIADNE_TESTING_REQUIRE(!maps.fresh->output_compression.has_value());
                const auto replay = assemble_typed_native_additive_maps(
                    prepare_native_additive_maps(operands), maps.fresh->correction,
                    maps.initial_time, maps.time_index, maps.has_explicit_time,
                    maps.constant_parameters, maps.time_offset);
                const auto* replay_endpoint = dynamic_cast<const MPModel*>(replay.endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(replay_endpoint != nullptr);
                const auto* endpoint = dynamic_cast<const MPModel*>(maps.endpoint.raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).error().raw(), replay_endpoint->model(0u).error().raw());
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->domain(), chart);
                ARIADNE_TESTING_REQUIRE(maps.reaches.size() == 1u);
                const auto* reach = dynamic_cast<const MPModel*>(maps.reaches[0u].raw_pointer());
                ARIADNE_TESTING_REQUIRE(reach != nullptr);
                // All assembled branches may agree with each other while
                // disagreeing with the certified precision. Reject before
                // range materialization or completion.
                const auto wrong_precision = precision == MultiplePrecision(128_bits)
                    ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
                const Sweeper<FloatMP> wrong_sweeper = TrivialSweeper<FloatMP>(wrong_precision);
                // Direct assembly must reject malformed evidence before
                // invoking any producer arithmetic on its operands.
                auto invalid_certificates = accepted.certificates;
                invalid_certificates.front().evidence.carried_errors =
                    TypedNativeParameterErrorEnvelope<FloatMP>{{{FloatMP(0u, wrong_precision)}},
                                                               {FloatMP(0u, wrong_precision)}};
                // Borrow the immutable candidate's splitting map without
                // copying its unique ownership.
                using AssemblyEvidence = std::decay_t<decltype(accepted.certificates.front().evidence)>;
                const CertifiedNativeParameterStep<BoundingCandidate, AssemblyEvidence> invalid_covering{
                    accepted.duration, BoundingCandidate{accepted.duration, accepted.candidate.splitting_map()},
                    accepted.partition, std::move(invalid_certificates),
                    accepted.temporal_retries, accepted.proof_counts};
                SizeType invalid_assembly_calls = 0u;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(invalid_covering,
                        [&](const auto&, const auto&) {
                            ++invalid_assembly_calls;
                            return maps;
                        }));
                ARIADNE_TESTING_EXPECT_EQUAL(invalid_assembly_calls, 0u);
                auto wrong_maps = maps;
                const auto wrong_coordinates = MPModel::identity(chart, wrong_sweeper);
                const MPModel wrong_endpoint({wrong_coordinates[0u]});
                wrong_maps.endpoint = ValidatedVectorMultivariateFunctionPatch(wrong_endpoint);
                wrong_maps.reaches[0u] = ValidatedVectorMultivariateFunctionPatch(
                    embed(wrong_endpoint, ExactIntervalType(0u, h)));
                wrong_maps.fresh.reset();
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_maps; }));

                auto wrong_fresh = maps;
                auto mutated_evidence = std::make_shared<TypedNativeParameterFreshEvidence<FloatMP>>(*maps.fresh);
                const FloatMP wrong_radius(0u, wrong_precision);
                mutated_evidence->correction = TypedNativeParameterErrorEnvelope<FloatMP>{{{wrong_radius}}, {wrong_radius}};
                wrong_fresh.fresh = mutated_evidence;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_fresh; }));
                mutated_evidence = std::make_shared<TypedNativeParameterFreshEvidence<FloatMP>>(*maps.fresh);
                auto mutated_points = std::make_shared<TypedNativeParameterAdditiveMaps<MPModel>>(*mutated_evidence->points);
                mutated_points->endpoint = MPModel::identity(mutated_points->endpoint.domain(), wrong_sweeper);
                mutated_evidence->points = std::move(mutated_points);
                wrong_fresh.fresh = mutated_evidence;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_fresh; }));

                mutated_evidence = std::make_shared<TypedNativeParameterFreshEvidence<FloatMP>>(*maps.fresh);
                auto replay_operands = std::make_shared<TypedNativeParameterAdditiveComposition<MPModel>>(
                    *mutated_evidence->interval_composition);
                replay_operands->endpoint.arguments = MPModel::identity(
                    replay_operands->endpoint.arguments.domain(), wrong_sweeper);
                mutated_evidence->interval_composition = replay_operands;
                wrong_fresh.fresh = mutated_evidence;
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    assemble_certified_native_step<FloatMP>(accepted,
                        [&](const auto&, const auto&) { return wrong_fresh; }));

                const auto completed = assemble_certified_native_step<FloatMP>(accepted,
                    [&](const auto&, const auto&) { return maps; });
                const auto& step = completed.step;
                ARIADNE_TESTING_REQUIRE(completed.fresh != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(completed.partition.domain(), chart);
                const auto expected_tube = reach->range();
                const auto expected_end = endpoint->range();
                const auto check_bounds = [&](const auto& actual, const auto& expected, const UpperBoxType& view) {
                    ARIADNE_TESTING_REQUIRE(actual.dimension() == expected.dimension());
                    for (SizeType j = 0u; j != actual.dimension(); ++j) {
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].lower_bound().raw(), expected[j].lower_bound().raw());
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].upper_bound().raw(), expected[j].upper_bound().raw());
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].lower_bound().raw().precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(actual[j].upper_bound().raw().precision(), precision);
                        ARIADNE_TESTING_PROVE(Dyadic(view[j].lower_bound().raw()) <= Dyadic(actual[j].lower_bound().raw()));
                        ARIADNE_TESTING_PROVE(Dyadic(view[j].upper_bound().raw()) >= Dyadic(actual[j].upper_bound().raw()));
                    }
                };
                check_bounds(step.native_reach<FloatMP>(), expected_tube, step.reach());
                check_bounds(step.native_evolve<FloatMP>(), expected_end, step.evolve());
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, step.native_reach<FloatDP>());
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, step.native_evolve<FloatDP>());
                // Exercise the common IntegratorBase transaction with
                // actual native evidence and inherited partition geometry.
                SizeType completions = 0u;
                const PreparedNumericalStep prepared(request);
                const auto generate_fixed = [&](const ValidatedIntegrationRequest& fixed, SizeType slot,
                                                const std::optional<Feedback>& feedback)
                    -> std::optional<NumericalCandidateHandle> {
                    ARIADNE_TESTING_EXPECT_EQUAL(fixed.time_step(), h);
                    ARIADNE_TESTING_PROVE(!fixed.step_size_is_maximum());
                    ARIADNE_TESTING_PROVE(!fixed.inherited_parameter_partition().has_value());
                    return generate_prepared_numerical_candidate(*producer, prepared, fixed, slot, feedback);
                };
                const auto before_assembly = [] {};
                const auto after_assembly = [](const auto&, const auto&) {};
                const auto complete = [&](ValidatedIntegrationStep& tentative,
                                           const TypedNativeParameterFreshEvidence<FloatMP>& fresh) {
                    ++completions;
                    ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->subdomains().size(), 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(fresh.correction.endpoint[0u].precision(), precision);
                    check_bounds(tentative.native_evolve<FloatMP>(), expected_end, tentative.evolve());
                    return true;
                };
                // Completion must not replace the structured maps with
                // another precision even if its native box metadata still
                // advertises the original bit count. The replacement keeps
                // the same state dimension, chart, duration and time index.
                const std::function<bool(ValidatedIntegrationStep&)> change_maps =
                    [&](ValidatedIntegrationStep& tentative) {
                        auto replacement_maps = wrong_maps;
                        auto replacement = materialize_native_step_maps(h, replacement_maps);
                        wrong_maps.retain_native_bounds(replacement,
                            {tentative.native_reach<FloatMP>(), tentative.native_evolve<FloatMP>()});
                        tentative = std::move(replacement);
                        return true;
                    };
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                        solver, prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                        generate_fixed, before_assembly, after_assembly, change_maps, &seed));

                // Conversely the native boxes may not silently change bits
                // while leaving all structured maps at the correct precision.
                const std::function<bool(ValidatedIntegrationStep&)> change_bounds =
                    [&](ValidatedIntegrationStep& tentative) {
                        maps.retain_native_bounds(tentative, native_step_map_bounds(wrong_maps));
                        return true;
                    };
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                        solver, prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                        generate_fixed, before_assembly, after_assembly, change_bounds, &seed));

                const auto committed = NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                    solver, prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                    generate_fixed, before_assembly, after_assembly, std::function<bool(ValidatedIntegrationStep&)>{},
                    &seed, complete);
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                ARIADNE_TESTING_REQUIRE(committed.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(committed.parameter_partition()->subdomains().size(), 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(committed.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_EXPECT_EQUAL(committed.initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(committed.time_step(), h);
                check_bounds(committed.native_reach<FloatMP>(), expected_tube, committed.reach());
                check_bounds(committed.native_evolve<FloatMP>(), expected_end, committed.evolve());

                // Continue through the public request constructor, not a
                // reconstructed box or manually lifted parameter chart.
                const ValidatedIntegrationRequest next_request(field, committed, suggest(h));
                ARIADNE_TESTING_PROVE(next_request.has_initial_mapping());
                ARIADNE_TESTING_REQUIRE(next_request.inherited_parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(next_request.initial_mapping().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(next_request.initial_time(), h);
                const auto* inherited_model = dynamic_cast<const MPModel*>(next_request.initial_mapping().raw_pointer());
                ARIADNE_TESTING_REQUIRE(inherited_model != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(inherited_model->precision(), precision);
                const PreparedNumericalStep next_prepared(next_request);
                const auto generate_next = [&](const ValidatedIntegrationRequest& fixed, SizeType slot,
                                               const std::optional<Feedback>& feedback) {
                    return generate_prepared_numerical_candidate(*producer, next_prepared, fixed, slot, feedback);
                };
                const auto continued = NumericalProducerTestAccess::accept_native_prepared<FloatMP>(
                    solver, next_prepared, producer, producer->minimum_duration(), producer->maximum_error(),
                    generate_next, before_assembly, after_assembly);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.initial_time(), h);
                ARIADNE_TESTING_PROVE(continued.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(continued.time_step() <= h);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.constant_parameter_domain(), parameters);
                ARIADNE_TESTING_REQUIRE(continued.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.parameter_partition()->subdomains().size(), 2u);
                const auto* continued_endpoint = dynamic_cast<const MPModel*>(continued.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(continued_endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(continued_endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(continued_endpoint->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(continued.native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                for (const auto& a : {initial[0u].lower_bound(), initial[0u].upper_bound()}) {
                    for (const auto& b : {parameters[0u].lower_bound(), parameters[0u].upper_bound()}) {
                        const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
                        const B elapsed(Dyadic(h), precision), middle(Dyadic(hlf(h)), precision);
                        ARIADNE_TESTING_PROVE(refines((state + shift) * exp(parameter * elapsed),
                            (*endpoint)(Vector<B>{state, parameter})[0u]));
                        ARIADNE_TESTING_PROVE(refines((state + shift) * exp(parameter * middle),
                            maps.reaches[0u](Vector<B>{state, parameter, middle})[0u]));
                        const B total(Dyadic(continued.final_time()), precision);
                        ARIADNE_TESTING_PROVE(refines((state + shift) * exp(parameter * total),
                            (*continued_endpoint)(Vector<B>{state, parameter})[0u]));
                    }
                }
            }
        }
    }

    //! \brief Materialization keeps distinct native slabs and endpoint enclosures.
    void test_mp_native_materialized_bounds() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType h(0.25_x);
        const auto full = product(chart, ExactIntervalType(0u, h));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const auto coordinates = MPModel::identity(full, sweeper);
            const B shift(precision.bits() == 53u ? 0x1p-50_x : 0x1p-70_x, precision);
            const MPModel flow({coordinates[0u] + coordinates[1u] + shift});
            const auto halves = full.split(1u);
            const auto left = restriction(flow, halves.first);
            const auto right = restriction(flow, halves.second);
            const auto endpoint = partial_evaluate(flow, 1u, h);
            TypedNativeParameterStepMaps<FloatMP> maps{
                {ValidatedVectorMultivariateFunctionPatch(left), ValidatedVectorMultivariateFunctionPatch(right)},
                ValidatedVectorMultivariateFunctionPatch(endpoint), StepSizeType(0u), 1u, false,
                ExactBoxType(0u), StepSizeType(0u)};
            const auto lo = left.range()[0u].lower_bound().raw();
            const auto hi = right.range()[0u].upper_bound().raw();
            const auto expected_endpoint = endpoint.range();
            auto mixed = maps;
            const auto other = precision == MultiplePrecision(128_bits) ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            const Sweeper<FloatMP> other_sweeper = TrivialSweeper<FloatMP>(other);
            const auto other_coordinates = MPModel::identity(full, other_sweeper);
            const MPModel other_flow({other_coordinates[0u] + other_coordinates[1u]});
            mixed.reaches[1u] = ValidatedVectorMultivariateFunctionPatch(restriction(other_flow, halves.second));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, native_step_map_bounds(mixed));
            const auto step = materialize_native_step_maps(h, maps);
            ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_reach<FloatMP>()[0u].lower_bound().raw(), lo);
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_reach<FloatMP>()[0u].upper_bound().raw(), hi);
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_evolve<FloatMP>()[0u].lower_bound().raw(), expected_endpoint[0u].lower_bound().raw());
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_evolve<FloatMP>()[0u].upper_bound().raw(), expected_endpoint[0u].upper_bound().raw());
            ARIADNE_TESTING_EXPECT_EQUAL(step.native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
            ARIADNE_TESTING_PROVE(step.native_reach<FloatMP>()[0u].lower_bound().raw() <
                step.native_evolve<FloatMP>()[0u].lower_bound().raw());
            ARIADNE_TESTING_PROVE(Dyadic(step.reach()[0u].upper_bound().raw()) >= Dyadic(hi));
        }
        const UpperBoxType box{{0.125_x, 0.25_x}};
        const ValidatedIntegrationStep legacy(h, box, box);
        ARIADNE_TESTING_EXPECT_EQUAL(legacy.native_reach<FloatDP>()[0u].lower_bound().raw(), box[0u].lower_bound().raw());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, legacy.native_evolve<FloatMP>());
    }

    //! \brief Reduce independent reach slabs and endpoint without narrowing MP evidence.
    void test_typed_mp_covering_errors() {
        using namespace Ariadne::IntegrationDetail;
        using Envelope = TypedNativeParameterErrorEnvelope<FloatMP>;
        using Certificate = NativeParameterLeafCertificate<Envelope>;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision);
            const FloatMP a(0.125_x, precision), b(0.25_x, precision);
            const FloatMP delta(0x1p-70_x, precision);
            const FloatMP a_high = add(up, a, delta), b_high = add(up, b, delta);
            const std::vector<Certificate> certificates{
                {halves.first, {{{a_high, zero}, {b, a}}, {a, b_high}}},
                {halves.second, {{{a, b}, {b_high, zero}}, {a_high, b}}}
            };
            const auto project = [](const Envelope& proof) { return proof; };
            const auto combined = covering_parameter_errors(certificates, project);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach.size(), 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[0u][0u], a_high);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[0u][1u], b);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[1u][0u], b_high);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.reach[1u][1u], a);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.endpoint[0u], a_high);
            ARIADNE_TESTING_EXPECT_EQUAL(combined.endpoint[1u], b_high);
            for (const auto& slab : combined.reach)
                for (const auto& radius : slab)
                    ARIADNE_TESTING_EXPECT_EQUAL(radius.precision(), precision);
            for (const auto& radius : combined.endpoint)
                ARIADNE_TESTING_EXPECT_EQUAL(radius.precision(), precision);
            ARIADNE_TESTING_PROVE(Dyadic(b_high) > Dyadic(b));
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, std::nullopt));
            const std::optional<FloatMP> no_limit;
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, no_limit, true));
            ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(combined, b));
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, b_high));
            ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(combined, b_high, true));
            ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(combined, add(up, b_high, delta), true));
            const auto other = precision == MultiplePrecision(128_bits)
                ? MultiplePrecision(256_bits) : MultiplePrecision(128_bits);
            auto malformed = certificates;
            malformed[1u].evidence.reach[0u][0u] = FloatMP(0u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            malformed = certificates;
            malformed[1u].evidence = Envelope{
                {{FloatMP(0u, other), FloatMP(0u, other)}, {FloatMP(0u, other), FloatMP(0u, other)}},
                {FloatMP(0u, other), FloatMP(0u, other)}};
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            malformed = certificates;
            malformed[1u].evidence.endpoint[0u] = -a;
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                typed_native_parameter_errors_fit(malformed[1u].evidence, std::nullopt));
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                typed_native_parameter_errors_fit(malformed[1u].evidence, no_limit));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                typed_native_parameter_errors_fit(combined, -a));
            malformed = certificates;
            malformed[1u].evidence.reach.pop_back();
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, covering_parameter_errors(malformed, project));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                typed_native_parameter_errors_fit(combined, FloatMP(1u, other)));
        }
    }

    //! \brief MP evidence attaches native radii, reporting only an outward DP budget.
    void test_typed_mp_additive_budget() {
        using namespace Ariadne::IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto identity = MPModel::identity(chart, sweeper);
        auto reach = embed(identity, ExactIntervalType(0.0_x, 0.25_x));
        auto endpoint = identity;
        const FloatMP tiny(0x1p-70_x, precision);
        const FloatMP a(0.125_x, precision), b(0.25_x, precision);
        const FloatMP reach_radius = add(up, a, tiny);
        const FloatMP endpoint_radius = add(up, b, tiny);
        reach.model(0u).set_error(FloatMPError(tiny));
        endpoint.model(0u).set_error(FloatMPError(tiny));
        const TypedNativeParameterAdditiveMaps<MPModel> points{{reach}, endpoint};
        const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{reach_radius}}, {endpoint_radius}};
        const auto budget = typed_native_additive_error_envelope(points, correction);
        ARIADNE_TESTING_REQUIRE(budget.has_value());
        const auto expected_reach = add(up, reach_radius, tiny);
        const auto expected_endpoint = add(up, endpoint_radius, tiny);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->reach[0u][0u], expected_reach);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->endpoint[0u], expected_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->reach[0u][0u].precision(), precision);
        ARIADNE_TESTING_EXPECT_EQUAL(budget->endpoint[0u].precision(), precision);
        // Outward projection to DP would reject an otherwise valid native budget.
        const FloatDP projected(expected_endpoint, up, dp);
        ARIADNE_TESTING_PROVE(Dyadic(projected) > Dyadic(expected_endpoint));
        ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(*budget, b));
        ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(*budget, expected_endpoint));
        ARIADNE_TESTING_PROVE(!typed_native_parameter_errors_fit(*budget, expected_endpoint, true));
        ARIADNE_TESTING_PROVE(typed_native_parameter_errors_fit(*budget, add(up, expected_endpoint, tiny), true));
        using Proof = NativeParameterErrorProof<int, FloatMP>;
        const std::optional<Proof> proof(Proof{1, *budget, *budget});
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, b) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, expected_endpoint) == NativeParameterProofStatus::Certified);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, expected_endpoint, true) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(proof, std::nullopt) == NativeParameterProofStatus::Certified);
        const std::optional<Proof> missing;
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(missing, expected_endpoint) == NativeParameterProofStatus::Inconclusive);
        const auto feedback = NativeParameterStepDetail::proposal_errors(proof);
        ARIADNE_TESTING_REQUIRE(feedback.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(feedback->endpoint[0u], expected_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(feedback->endpoint[0u].precision(), precision);
        const auto assembled = assemble_typed_native_additive_maps(points, correction,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        const auto* native_reach = dynamic_cast<const MPModel*>(assembled.reaches[0u].raw_pointer());
        const auto* native_endpoint = dynamic_cast<const MPModel*>(assembled.endpoint.raw_pointer());
        ARIADNE_TESTING_REQUIRE(native_reach != nullptr);
        ARIADNE_TESTING_REQUIRE(native_endpoint != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(native_reach->model(0u).error().raw(), expected_reach);
        ARIADNE_TESTING_EXPECT_EQUAL(native_endpoint->model(0u).error().raw(), expected_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), tiny);
        ARIADNE_TESTING_EXPECT_EQUAL(points.reaches[0u].model(0u).error().raw(), tiny);
        ARIADNE_TESTING_PROVE(native_reach->domain() == points.reaches[0u].domain());
        ARIADNE_TESTING_PROVE(native_endpoint->domain() == points.endpoint.domain());
        ARIADNE_TESTING_PROVE(native_reach->precision() == precision);
        ARIADNE_TESTING_PROVE(native_endpoint->precision() == precision);
        ARIADNE_TESTING_PROVE(same(native_reach->model(0u).expansion(), points.reaches[0u].model(0u).expansion()));
        ARIADNE_TESTING_PROVE(same(native_endpoint->model(0u).expansion(), points.endpoint.model(0u).expansion()));
        using B = FloatMPBounds;
        const B sample(0.5_x, precision);
        const auto value = assembled.endpoint(Vector<B>{sample})[0u];
        ARIADNE_TESTING_PROVE(refines(sample + B(endpoint_radius), value));
        ARIADNE_TESTING_PROVE(refines(sample - B(endpoint_radius), value));
        auto malformed = correction;
        malformed.endpoint.clear();
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, typed_native_additive_error_envelope(points, malformed));
        auto negative = correction;
        negative.endpoint[0u] = FloatMP(-1, precision);
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, typed_native_additive_error_envelope(points, negative));
        auto mixed = correction;
        mixed.reach[0u][0u] = FloatMP(0u, MultiplePrecision(256_bits));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, typed_native_additive_error_envelope(points, mixed));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            assemble_typed_native_additive_maps(points, mixed, StepSizeType(0u),
                1u, false, ExactBoxType(0u), StepSizeType(0u)));
    }

    //! \brief Replay compressed interval operands without projecting an MP range to DP.
    //! \brief Replay compressed symbolic operands using the original correlated state.
    void test_mp_compressed_symbolic_maps() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const ExactBoxType local{{-1, 1}, {-1, 1}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u]-x[0u], x[1u]-x[1u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP zero(0u, precision), one(1u, precision), inherited(0.0625_x, precision);
            const FloatMP small(0.0078125_x, precision), threshold(0.015625_x, precision);
            const FloatMP limit(0.03125_x, precision);
            const State previous(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, inherited),
                    Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(16u));
            const auto coordinates = M::identity(local, exact);
            const M point({coordinates[0u] + sqr(coordinates[0u]) * B(small), coordinates[1u]});
            const TypedNativeParameterAdditiveMaps<M> points{{embed(point, slab)}, point};
            // For a stationary ODE the small quadratic perturbation is
            // bounded by small everywhere on the reference rectangle.
            const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{small, zero}}, {small, zero}};
            auto maps = PreparedSymbolicComposition::assemble_native<FloatMP>(points, correction,
                previous, nullptr, start, h, 2u, false, ExactBoxType(0u), start,
                TypedNativeParameterOutputCompression<FloatMP>{threshold, limit});
            const auto fresh = maps.fresh;
            const auto original = materialize_native_step_maps(h, maps);
            const ValidatedIntegrationRequest numerical(field, native_symbolic_flow_domain(previous),
                suggest(h), start);
            auto compressed = compressed_native_output_maps(original, *fresh, numerical, &previous, nullptr);
            ARIADNE_TESTING_REQUIRE(compressed.has_value());
            ARIADNE_TESTING_REQUIRE(compressed->symbolic != nullptr && compressed->fresh != nullptr);
            ARIADNE_TESTING_PROVE(!compressed->fresh->interval_composition);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->correction.endpoint[0u], small);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->points->endpoint.model(0u).number_of_terms(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh->points->endpoint.model(0u).number_of_terms(), 2u);
            const auto result = materialize_native_step_maps(h, *compressed);
            const auto* flow = result.native_symbolic_continuation<FloatMP>();
            ARIADNE_TESTING_REQUIRE(flow != nullptr);
            const Vector<FloatMP> direction{one, -one};
            const auto check = [&](const State& branch) {
                ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                const auto value = branch(Vector<B>(2u, B(zero)));
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_PROVE(refines(B(-inherited), value[i]));
                    ARIADNE_TESTING_PROVE(refines(B(inherited), value[i]));
                }
                ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(direction).raw() < inherited);
            };
            check(flow->reach_section(start + hlf(h)));
            check(flow->evolve_model());
            auto tentative = original;
            SizeType trials = 0u, fallbacks = 0u, completions = 0u;
            const auto accepted = complete_with_optional_native_compression<FloatMP>(
                tentative, fresh.get(), fresh.get(), numerical, false,
                [&](const auto& step, const auto& evidence) {
                    return compressed_native_output_maps(step, evidence, numerical, &previous, nullptr);
                },
                [&](auto&, const auto& evidence) {
                    ++trials;
                    ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.model(0u).number_of_terms(), 1u);
                },
                [&](bool attempted) {
                    ARIADNE_TESTING_PROVE(attempted);
                    ++fallbacks;
                },
                [&](auto&, const auto* evidence) {
                    ++completions;
                    return evidence == fresh.get();
                });
            ARIADNE_TESTING_PROVE(accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(trials, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fallbacks, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
            ARIADNE_TESTING_PROVE(tentative.native_symbolic_continuation<FloatMP>() ==
                original.native_symbolic_continuation<FloatMP>());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.native_evolve<FloatMP>()[0u].upper_bound().raw(),
                original.native_evolve<FloatMP>()[0u].upper_bound().raw());
        }
    }

    //! \brief Replay compressed interval operands without projecting an MP range to DP.
    void test_mp_compressed_interval_maps() {
        using namespace IntegrationDetail;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const auto coordinates = Model::identity(chart, exact);
        const FloatMP small(0.0078125_x, precision), radius(0.015625_x, precision);
        const FloatMP zero(0u, precision), threshold(0.015625_x, precision);
        const FloatMP limit(0.03125_x, precision);
        const Model point({coordinates[0u] + sqr(coordinates[0u]) * B(small)});
        const auto reach = embed(point, slab);
        const Model inner({coordinates[0u] * B(0.5_x, precision)});
        const ValidatedVectorMultivariateFunctionPatch mapping(inner);
        const TypedNativeParameterAdditiveMaps<Model> points{{reach}, point};
        const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{radius}}, {radius}};
        using Composition = TypedNativeParameterAdditiveComposition<Model>;
        auto operands = std::make_shared<const Composition>(Composition{
            {native_additive_branch(reach, mapping, ExactBoxType(0u), 1u, slab)},
            native_additive_branch(point, mapping, ExactBoxType(0u), std::nullopt, std::nullopt)});
        auto maps = assemble_typed_native_additive_maps(prepare_native_additive_maps(*operands), correction,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        maps = retain_native_fresh_evidence(std::move(maps), points, correction, std::nullopt,
            operands, TypedNativeParameterOutputCompression<FloatMP>{threshold, limit});
        const auto fresh = maps.fresh;
        const auto original = materialize_native_step_maps(h, maps);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const ValidatedIntegrationRequest numerical(field, chart, suggest(h));
        auto compressed = compressed_native_output_maps(original, *fresh, numerical, nullptr, nullptr);
        ARIADNE_TESTING_REQUIRE(compressed.has_value());
        ARIADNE_TESTING_REQUIRE(compressed->fresh != nullptr);
        ARIADNE_TESTING_REQUIRE(compressed->fresh->interval_composition != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->points->endpoint.model(0u).number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fresh->points->endpoint.model(0u).number_of_terms(), 2u);
        const auto result = materialize_native_step_maps(h, *compressed);
        // Reject the actual compressed operands at downstream completion.
        // Retry the untouched original representation, not a new covering.
        auto tentative = original;
        SizeType builds = 0u, trials = 0u, fallbacks = 0u, completions = 0u;
        const auto accepted = complete_with_optional_native_compression<FloatMP>(
            tentative, fresh.get(), fresh.get(), numerical, false,
            [&](const auto& step, const auto& evidence) {
                ++builds;
                return compressed_native_output_maps(step, evidence, numerical, nullptr, nullptr);
            },
            [&](auto&, const auto& evidence) {
                ++trials;
                ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.model(0u).number_of_terms(), 1u);
            },
            [&](bool attempted) {
                ARIADNE_TESTING_PROVE(attempted);
                ++fallbacks;
            },
            [&](auto&, const auto* evidence) {
                ++completions;
                return evidence == fresh.get();
            });
        ARIADNE_TESTING_PROVE(accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(builds, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fallbacks, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(tentative.native_evolve<FloatMP>()[0u].upper_bound().raw(),
            original.native_evolve<FloatMP>()[0u].upper_bound().raw());
        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
        for (const auto& sample : {B(-1, precision), B(0u, precision), B(1u, precision)}) {
            const auto arg = sample * B(0.5_x, precision);
            const auto actual = arg + sqr(arg) * B(small);
            const auto value = result.evolve_model()(Vector<B>{sample})[0u];
            ARIADNE_TESTING_PROVE(refines(actual - B(radius), value));
            ARIADNE_TESTING_PROVE(refines(actual + B(radius), value));
        }
        // A tight supplied MP tube can refuse the optional representation.
        const auto tight = numerical.with_native_mp_bounding_box(Vector<B>{B(-1, 1, precision)});
        ARIADNE_TESTING_PROVE(!compressed_native_output_maps(original, *fresh, tight, nullptr, nullptr).has_value());
        // Direct bound check distinguishes a native endpoint just beyond
        // the constraint even when both share the same outward DP view.
        const FloatMP tiny(0x1p-80_x, precision);
        const FloatMP one(1u, precision);
        const auto shifted = add(up, one, tiny);
        const FloatMPUpperBox box(1u, [&](SizeType) {
            return make_interval(B(zero, shifted));
        });
        const auto wider = numerical.with_native_mp_bounding_box(Vector<B>{B(zero, shifted)});
        const auto narrower = numerical.with_native_mp_bounding_box(Vector<B>{B(zero, one)});
        ARIADNE_TESTING_PROVE(native_compression_box_fits<FloatMP>(box, precision, wider));
        ARIADNE_TESTING_PROVE(!native_compression_box_fits<FloatMP>(box, precision, narrower));
    }

    //! \brief Exercise an opt-in MP producer through the real public transaction.
    //! \details For x'=0 the point x+small*x^2 differs from the exact
    //! stationary flow by at most small on the entire chart. The separate
    //! correction therefore certifies both reach and endpoint, independent
    //! of whether the optional sweep is accepted.
    void test_mp_optional_compression_transaction() {
        using namespace IntegrationDetail;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using Points = TypedNativeParameterAdditiveMaps<Model>;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        struct Fixture final : IntegratorBase {
            struct Candidate {
                StepSizeType duration;
                ValidatedVectorMultivariateFunctionPatch mapping;
                Points points;
                FloatMP radius;
                const StepSizeType& time_step() const { return duration; }
                const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
            };
            mutable SizeType generations = 0u, proofs = 0u, assemblies = 0u;
            Fixture* clone() const override { return new Fixture(*this); }
            OutputStream& _write(OutputStream& os) const override { return os << "MPCompressionFixture"; }
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
                throw std::logic_error("Expected native MP dispatch");
            }
            std::unique_ptr<NumericalProducerInterface<FloatMP>> _mp_numerical_producer(const FloatMP& limit) const override {
                const auto precision = limit.precision();
                const auto generate = [this, precision](const FixedNumericalRequest& request) {
                    ++generations;
                    const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
                    const auto identity = Model::identity(request.initial(), exact);
                    const FloatMP small(0.0078125_x, precision);
                    const Model point({identity[0u] + sqr(identity[0u]) * B(small)});
                    const auto reach = embed(point, ExactIntervalType(0u, request.time_step()));
                    return std::optional(Candidate{request.time_step(),
                        ValidatedVectorMultivariateFunctionPatch(identity), Points{{reach}, point},
                        FloatMP(0.015625_x, precision)});
                };
                const auto certify = [this](const Candidate& candidate, const ExactBoxType&)
                    -> std::optional<Proof> {
                    ++proofs;
                    const TypedNativeParameterErrorEnvelope<FloatMP> correction{
                        {{candidate.radius}}, {candidate.radius}};
                    const auto errors = typed_native_additive_error_envelope(candidate.points, correction);
                    if (!errors) return std::nullopt;
                    return Proof{candidate.radius, *errors, *errors};
                };
                const auto assemble = [this, limit](const Candidate& candidate,
                    const std::vector<NativeParameterLeafCertificate<Proof>>& covering) {
                    ++assemblies;
                    const auto correction = covering_parameter_errors(covering, [](const Proof& proof) {
                        return TypedNativeParameterErrorEnvelope<FloatMP>{{{proof.native}}, {proof.native}};
                    });
                    auto maps = assemble_typed_native_additive_maps(candidate.points, correction,
                        StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
                    return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                        std::nullopt, nullptr, TypedNativeParameterOutputCompression<FloatMP>{
                            FloatMP(0.015625_x, limit.precision()), limit});
                };
                return make_numerical_producer<Candidate, FloatMP, FloatMP>(
                    StepSizeType(0.0625_x), limit, SizeType(0u), generate, certify, assemble);
            }
        };
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h)));
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            for (const bool compress : {false, true}) {
                Fixture fixture;
                const FloatMP limit(compress ? 0.03125_x : 0.015625_x, precision);
                const auto result = fixture.step_native(request, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.generations, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.proofs, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.assemblies, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), compress ? 1u : 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).error().raw(),
                    FloatMP(compress ? 0.0234375_x : 0.015625_x, precision));
                for (const auto& sample : {B(-1, precision), B(0u, precision), B(1u, precision)}) {
                    ARIADNE_TESTING_PROVE(refines(sample, result.evolve_model()(Vector<B>{sample})[0u]));
                    ARIADNE_TESTING_PROVE(refines(sample, result.reach_models()[0u](
                        Vector<B>{sample, B(h, precision)})[0u]));
                }
            }

            // The real MP dispatcher must pass the fresh representation
            // being tried, not the original proof with compressed maps.
            for (const bool reject_compressed : {false, true}) {
                Fixture fixture;
                const FloatMP limit(0.03125_x, precision);
                SizeType completions = 0u;
                const auto accepted = NumericalProducerTestAccess::accept_mp_prepared(
                    fixture, PreparedNumericalStep(request), limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>& evidence) {
                        ++completions;
                        const auto* endpoint = dynamic_cast<const Model*>(tentative.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto terms = evidence.points->endpoint.model(0u).number_of_terms();
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), terms);
                        ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.precision(), precision);
                        ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(terms, completions == 1u ? 1u : 2u);
                        return !reject_compressed || terms == 2u;
                    });
                ARIADNE_TESTING_EXPECT_EQUAL(completions, reject_compressed ? 2u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.generations, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.proofs, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.assemblies, 1u);
                const auto* endpoint = dynamic_cast<const Model*>(accepted.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), reject_compressed ? 2u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
            }
            Fixture rejected;
            SizeType refusals = 0u;
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                NumericalProducerTestAccess::accept_mp_prepared(rejected,
                    PreparedNumericalStep(request), FloatMP(0.03125_x, precision),
                    [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>&) {
                        ++refusals;
                        return false;
                    }));
            ARIADNE_TESTING_EXPECT_EQUAL(refusals, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.generations, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.proofs, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.assemblies, 1u);
        }
    }

    //! \brief Preserve the native physical point and its separate certified radii.
    void test_mp_affine_fresh_reconstruction() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}};
        const StepSizeType h(0.125_x);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, one, delta);
            const Vector<FloatMP> centre{shift, two};
            auto matrix = Matrix<FloatMP>::identity(2u, precision);
            matrix[0u][0u] = FloatMP(-2, precision);
            matrix[0u][1u] = shift;
            matrix[1u][1u] = FloatMP(4u, precision);
            auto endpoint = M::identity(chart, exact);
            const FloatMP arithmetic(0.03125_x, precision);
            endpoint.model(0u).set_error(FloatMPError(arithmetic));
            const auto reach = embed(endpoint, ExactIntervalType(0u, h));
            const FloatMP r(0.125_x, precision), e(0.0625_x, precision);
            const TypedNativeParameterFreshEvidence<FloatMP> fresh{
                {{reach}, endpoint}, {{{r, r}}, {e, e}}};
            const auto transform = [&](const M& point) {
                const auto patch = reconstruct_native_affine_patch<FloatMP>(
                    ValidatedVectorMultivariateFunctionPatch(point), centre, matrix, factory);
                return dynamic_cast<const M&>(patch.reference());
            };
            const auto mapped = prepare_native_affine_fresh_maps<FloatMP>(
                fresh, centre, matrix, factory, nullptr);
            ARIADNE_TESTING_REQUIRE(mapped.has_value());
            const auto& [points, correction] = *mapped;
            const auto sum = B(two) + B(shift);
            const auto expected_reach = (sum * B(r)).upper_raw();
            const auto expected_endpoint = (sum * B(e)).upper_raw();
            ARIADNE_TESTING_EXPECT_EQUAL(correction.reach[0u][0u], expected_reach);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[0u], expected_endpoint);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.reach[0u][1u], FloatMP(0.5_x, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[1u], FloatMP(0.25_x, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(points.reaches[0u].domain(), reach.domain());
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), FloatMP(0.0625_x, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.points->endpoint.model(0u).error().raw(), arithmetic);
            const auto assembled = assemble_typed_native_additive_maps(points, correction,
                StepSizeType(0u), 2u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const M*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(),
                add(up, FloatMP(0.0625_x, precision), expected_endpoint));
            const auto value = points.endpoint(Vector<B>{B(zero), B(zero)});
            ARIADNE_TESTING_PROVE(refines(B(shift), value[0u]));
            ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), two);
            ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), two);
            // The physical box is the image of the whole local chart, not
            // merely the nominal centre or the narrower carried mapping.
            const auto box = native_affine_physical_box<FloatMP>(chart, centre, matrix, factory);
            ARIADNE_TESTING_EXPECT_EQUAL(box[1u].lower_bound().raw(), FloatMP(-2, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(box[1u].upper_bound().raw(), FloatMP(6u, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(box[0u].lower_bound().raw().precision(), precision);
            ARIADNE_TESTING_PROVE(Dyadic(box[0u].lower_bound().raw()) <= Dyadic(-2));
            const auto upper = (B(shift) + B(two) + B(shift)).upper_raw();
            ARIADNE_TESTING_PROVE(Dyadic(upper) <= Dyadic(box[0u].upper_bound().raw()));
            // Detect loss of the native-only correction contribution even
            // if a rounded DP value would remain an outward enclosure.
            ARIADNE_TESTING_PROVE(correction.endpoint[0u] > FloatMP(0.1875_x, precision));
            // Complete the already certified carried maps, retaining native
            // bounds and all time metadata. The stationary second row of
            // this identity-flow fixture is restored from its original map.
            auto local_maps = assemble_typed_native_additive_maps(*fresh.points, fresh.correction,
                StepSizeType(0u), 2u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto local = materialize_native_step_maps(h, local_maps);
            const auto physical = reconstruct_native_affine_step<FloatMP>(local, centre, matrix, factory);
            ARIADNE_TESTING_EXPECT_EQUAL(physical.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(physical.reach_time_index(), local.reach_time_index());
            ARIADNE_TESTING_EXPECT_EQUAL(physical.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(physical.native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
            const auto original = ValidatedVectorMultivariateFunctionPatch(transform(M::identity(chart, exact)));
            Vector<Bool> stationary(2u, false);
            stationary[1u] = true;
            const auto restored = preserve_native_stationary_components<FloatMP>(stationary, physical, original);
            const auto* restored_model = dynamic_cast<const M*>(restored.evolve_model().raw_pointer());
            ARIADNE_TESTING_REQUIRE(restored_model != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_model->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_model->model(1u).error().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(restored.native_evolve<FloatMP>()[1u].lower_bound().raw(), FloatMP(-2, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(restored.native_evolve<FloatMP>()[1u].upper_bound().raw(), FloatMP(6u, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(restored.native_evolve<FloatMP>()[0u].upper_bound().raw(),
                physical.native_evolve<FloatMP>()[0u].upper_bound().raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored.reach_models()[0u].domain(), physical.reach_models()[0u].domain());

            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto wrong = Matrix<FloatMP>::identity(2u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                reconstruct_native_affine_fresh<FloatMP>(fresh, wrong, transform));
        }
    }

    //! \brief Correlated conditioning and physical sections retain native arithmetic.
    void test_mp_affine_conditioning_and_sections() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP zero(0u, precision), one(1u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, one, delta);
            const auto id = M::identity(chart, exact);
            const auto clock = id.get(0u) * B(0.125_x, precision) + B(shift);
            const M parameters({-id.get(0u) * B(0.125_x, precision) + B(shift)});
            const auto conditioned = StepOrchestration::prepare_conditioning(
                ValidatedScalarMultivariateFunctionPatch(clock),
                ValidatedVectorMultivariateFunctionPatch(parameters), false);
            const auto* joint = dynamic_cast<const M*>(conditioned.mapping.raw_pointer());
            ARIADNE_TESTING_REQUIRE(joint != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(joint->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(joint->domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(conditioned.domain.dimension(), 2u);
            const auto range = joint->range();
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(Dyadic(conditioned.domain[i].lower_bound()) <= Dyadic(range[i].lower_bound().raw()));
                ARIADNE_TESTING_PROVE(Dyadic(range[i].upper_bound().raw()) <= Dyadic(conditioned.domain[i].upper_bound()));
            }
            const auto centre = (*joint)(Vector<B>{B(zero)});
            ARIADNE_TESTING_EXPECT_EQUAL(centre[0u].lower_raw(), shift);
            ARIADNE_TESTING_EXPECT_EQUAL(centre[0u].upper_raw(), shift);
            ARIADNE_TESTING_EXPECT_EQUAL(centre[1u].lower_raw(), shift);
            const auto cancel = joint->get(0u) + joint->get(1u);
            const auto combined = cancel(Vector<B>{B(one)});
            ARIADNE_TESTING_EXPECT_EQUAL(combined.lower_raw(), add(up, shift, shift));
            ARIADNE_TESTING_EXPECT_EQUAL(combined.upper_raw(), add(up, shift, shift));
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const M wrong = M::identity(chart, TrivialSweeper<FloatMP>(other));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                StepOrchestration::prepare_conditioning(ValidatedScalarMultivariateFunctionPatch(clock),
                    ValidatedVectorMultivariateFunctionPatch(wrong), false));

            // Independent reach branches have distinct covering corrections.
            // Select a noninitial slab and fix its time at an exact dyadic.
            const auto first_chart = product(chart, ExactBoxType{{0, 0.125_x}});
            const auto second_chart = product(chart, ExactBoxType{{0.125_x, 0.25_x}});
            const auto first_id = M::identity(first_chart, exact);
            const auto second_id = M::identity(second_chart, exact);
            const M first({first_id.get(0u) + first_id.get(1u) + B(shift)});
            const M second({second_id.get(0u) + second_id.get(1u) + B(shift)});
            const M endpoint({id.get(0u)});
            const FloatMP first_radius(0.03125_x, precision), second_radius(0.0625_x, precision);
            const FloatMP endpoint_radius(0.015625_x, precision);
            TypedNativeParameterAdditiveMaps<M> points{{first, second}, endpoint};
            TypedNativeParameterErrorEnvelope<FloatMP> correction{{{first_radius}, {second_radius}}, {endpoint_radius}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                select_native_affine_section<FloatMP>(points, correction, 1u, 1u, StepSizeType(0u)));
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[0u], endpoint_radius);
            const StepSizeType section_time = h + Dyadic(delta);
            const auto selected = select_native_affine_section<FloatMP>(points, correction, 1u, 1u, section_time);
            ARIADNE_TESTING_PROVE(selected);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[0u], second_radius);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.reach[0u][0u], first_radius);
            const auto value = points.endpoint(Vector<B>{B(zero)})[0u];
            const auto expected = add(up, shift, FloatMP(section_time, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(value.lower_raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(value.upper_raw(), expected);
            const auto assembled = assemble_typed_native_additive_maps(points, correction,
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const M*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), second_radius);
        }
    }

    //! \brief Native MP compression must distinguish budgets below binary64 resolution.
    void test_mp_scoped_output_compression() {
        using namespace IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType chart{{-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP small(0.0078125_x, precision), original_error(0.00390625_x, precision);
            const FloatMP threshold(0.015625_x, precision), limit(0.02734375_x, precision);
            const FloatMP correction(0.015625_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-60_x : 0x1p-80_x, precision);
            const FloatMP expected(0.01171875_x, precision);
            const auto coordinates = MPModel::identity(chart, exact);
            auto endpoint = MPModel({coordinates[0u] + sqr(coordinates[0u]) * FloatMPBounds(small)});
            endpoint.model(0u).set_error(FloatMPError(original_error));
            const auto reach = embed(endpoint, ExactIntervalType(0u, 1u));
            const TypedNativeParameterAdditiveMaps<MPModel> points{{reach}, endpoint};
            const TypedNativeParameterErrorEnvelope<FloatMP> radii{{{correction}}, {correction}};
            const auto below = sub(down, limit, delta);
            ARIADNE_TESTING_PROVE(below < limit);
            ARIADNE_TESTING_PROVE(!compress_native_additive_points(points, radii, threshold, below).has_value());
            const auto compressed = compress_native_additive_points(points, radii, threshold, limit);
            ARIADNE_TESTING_REQUIRE(compressed.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).number_of_terms(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).error().raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->reaches[0u].model(0u).error().raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), original_error);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).number_of_terms(), 2u);
            ARIADNE_TESTING_PROVE(native_additive_errors_fit(*compressed, radii, limit));
            ARIADNE_TESTING_PROVE(!native_additive_errors_fit(*compressed, radii, below));
            if (precision.bits() > 53u)
                ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(below, up, dp), FloatDP(limit, up, dp));
            const auto assembled = assemble_typed_native_additive_maps(*compressed, radii,
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const MPModel*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), limit);
            for (const auto& sample : {FloatMPBounds(-1, precision), FloatMPBounds(0u, precision),
                                       FloatMPBounds(1u, precision)}) {
                const auto actual = sample + sqr(sample) * FloatMPBounds(small);
                const auto enclosure = assembled.endpoint(Vector<FloatMPBounds>{sample})[0u];
                ARIADNE_TESTING_PROVE(refines(actual - FloatMPBounds(correction), enclosure));
                ARIADNE_TESTING_PROVE(refines(actual + FloatMPBounds(correction), enclosure));
            }
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                compress_native_additive_points(points, radii, FloatMP(1u, other), limit));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                compress_native_additive_points(points, radii, threshold, FloatMP(1u, other)));
            auto malformed = radii;
            malformed.endpoint[0u] = FloatMP(0u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                compress_native_additive_points(points, malformed, threshold, limit));
        }
    }

    //! \brief Optional point compression reserves, but does not absorb, fibre correction.
    void test_scoped_output_compression() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-1, 1}};
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.0009765625_x, dp));
        const FloatDP small(0.0078125_x, dp), original_error(0.00390625_x, dp);
        const FloatDP correction(0.015625_x, dp), limit(0.02734375_x, dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
        auto endpoint = NativeParameterTestDPModel({coordinates[0u] + sqr(coordinates[0u]) * NativeParameterTestDPBounds(small)});
        endpoint.model(0u).set_error(NativeParameterTestDPModel::ErrorType(original_error));
        const auto reach = embed(endpoint, ExactIntervalType(0u, 1u));
        const NativeParameterAdditiveMaps points{{reach}, endpoint};
        const NativeParameterErrorEnvelope radii{{{correction}}, {correction}};
        const FloatDP threshold(0.015625_x, dp);
        ARIADNE_TESTING_PROVE(!compress_native_additive_points(points, radii, threshold,
            FloatDP(0.0234375_x, dp)).has_value());
        const auto compressed = compress_native_additive_points(points, radii, threshold, limit);
        ARIADNE_TESTING_REQUIRE(compressed.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).error().raw(), FloatDP(0.01171875_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), original_error);
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).number_of_terms(), 2u);
        ARIADNE_TESTING_PROVE(native_additive_errors_fit(*compressed, radii, limit));
        auto inner = NativeParameterTestDPModel::identity(chart, carried);
        // Keep the carried map inside the point domain, even with inherited error.
        inner = NativeParameterTestDPModel({inner[0u] * NativeParameterTestDPBounds(0.5_x, dp)});
        inner.model(0u).set_error(NativeParameterTestDPModel::ErrorType(FloatDP(0.125_x, dp)));
        CompositionAccuracyRecord record;
        const auto result = compose_with_scoped_accuracy(compressed->endpoint, inner,
            radii.endpoint, std::vector<FloatDP>{limit}, record,
            [](NativeParameterTestDPModel composed, const std::vector<FloatDP>& extra) {
                composed.model(0u).error() += NativeParameterTestDPModel::ErrorType(extra[0u]);
                return composed;
            });
        ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
        ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[0u], limit);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const auto nominal = sample * NativeParameterTestDPBounds(0.5_x, dp);
            const auto enclosure = result(Vector<NativeParameterTestDPBounds>{sample})[0u];
            for (const NativeParameterTestDPBounds& sign : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                const auto actual = nominal + sign * NativeParameterTestDPBounds(0.125_x, dp);
                const auto value = actual + sqr(actual) * NativeParameterTestDPBounds(small);
                ARIADNE_TESTING_PROVE(refines(value - NativeParameterTestDPBounds(correction), enclosure));
                ARIADNE_TESTING_PROVE(refines(value + NativeParameterTestDPBounds(correction), enclosure));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(inner.model(0u).error().raw(), FloatDP(0.125_x, dp));
    }

    //! \brief Reject an actual optional sweep at completion, not the numerical proof.
    void check_prepared_compression_fallback(bool symbolic) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x);
        const FloatDP zero(0u, dp), threshold(0.015625_x, dp), limit(0.125_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, zero);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried));
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});
        struct ExactCandidate {
            StepSizeType duration;
            StepSizeType start;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps points;
            std::shared_ptr<const NativeParameterAdditiveComposition> operands;
            std::shared_ptr<const SymbolicTaylorState> symbolic;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        SizeType generations = 0u, proofs = 0u, assemblies = 0u;
        const auto generate = [&](const FixedNumericalRequest& request) {
            ++generations;
            const auto dt = request.time_step();
            const auto slab = ExactIntervalType(0u, dt);
            const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
            const auto tube = NativeParameterTestDPModel::identity(product(chart, ExactBoxType{slab}), exact);
            const NativeParameterTestDPModel endpoint({coordinates[0u] + sqr(coordinates[1u]) * NativeParameterTestDPBounds(dt, dp), coordinates[1u]});
            const NativeParameterTestDPModel reach({tube[0u] + tube[2u] * sqr(tube[1u]), tube[1u]});
            const auto& initial = request.initial_mapping();
            auto operands = std::make_shared<const NativeParameterAdditiveComposition>(
                NativeParameterAdditiveComposition{{native_additive_branch(reach, initial,
                    ExactBoxType(0u), 2u, slab)}, native_additive_branch(endpoint, initial,
                    ExactBoxType(0u), std::nullopt, std::nullopt)});
            return std::optional(ExactCandidate{dt, request.initial_time(), initial,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands), request.symbolic_state()});
        };
        const auto certify = [&](const ExactCandidate&, const ExactBoxType&)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            ++proofs;
            // Exact flow x+t*y^2, y on a dyadic chart.
            return NativeParameterErrorProof<SizeType>{0u, {{{zero, zero}}, {zero, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            ++assemblies;
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            if (candidate.symbolic)
                return PreparedSymbolicComposition::assemble(candidate.points, correction, *candidate.symbolic,
                    nullptr, candidate.start, candidate.duration, 2u, false, ExactBoxType(0u),
                    candidate.start, NativeParameterOutputCompression{threshold, limit});
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands, NativeParameterOutputCompression{threshold, limit});
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 0u, ParameterPartitionPolicy::STATIC);
        if (symbolic) fixture.set_remainder_policy(SymbolicRemainderPolicy(16u));
        // Zero endpoint target: the exact unswept polynomial fits, but
        // removal of its nonzero dyadic y^2 term necessarily exceeds it.
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{zero, zero}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{limit, 0u, false, std::nullopt, false}};
        CoordinatedAccuracyController controller(settings);
        const auto result = controller.step(fixture, ValidatedIntegrationRequest(field, mapping, suggest(h)));
        const auto& report = controller.last_attempt();
        ARIADNE_TESTING_PROVE(report.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(report.output_compression_trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_PROVE(report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.symbolic_continuation() != nullptr, symbolic);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(report.record.endpoint && report.local);
        ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
        ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint->certified_scalar_errors[0u], zero);
        ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u], zero);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            const auto value = result.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
        }

        // The very same optional sweep must be retained when the actual
        // composition allowance permits it, with its increased fresh error.
        generations = proofs = assemblies = 0u;
        auto permissive = settings;
        permissive.targets.endpoint = std::vector<FloatDP>{limit, limit};
        CoordinatedAccuracyController permissive_controller(permissive);
        const auto sparse = permissive_controller.step(fixture,
            ValidatedIntegrationRequest(field, mapping, suggest(h)));
        const auto& accepted = permissive_controller.last_attempt();
        ARIADNE_TESTING_PROVE(accepted.accepted && accepted.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.output_compression_trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.output_compression_fallbacks, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse.symbolic_continuation() != nullptr, symbolic);
        ARIADNE_TESTING_REQUIRE(accepted.record.endpoint && accepted.local);
        ARIADNE_TESTING_PROVE(composition_certificate(*accepted.record.endpoint).complete());
        ARIADNE_TESTING_PROVE(accepted.local->endpoint[0u] > zero);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.record.endpoint->allocation.local_errors[0u],
            accepted.local->endpoint[0u]);
        ARIADNE_TESTING_PROVE(accepted.record.endpoint->certified_scalar_errors[0u] <= limit);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            const auto value = sparse.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
        }

        if (symbolic) {
            ARIADNE_TESTING_EXPECT_EQUAL(sparse.symbolic_continuation()->evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result.symbolic_continuation()->evolve_model().domain(), chart);
            return;
        }

        // Prediction must consume only the accepted UNSWEPT completion.
        // The carried cap removes the exact quadratic term in the first
        // Horner trial; a zero target requires the degree-only fallback.
        const Sweeper<FloatDP> predictive_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        const ValidatedVectorMultivariateFunctionPatch predictive_mapping(
            NativeParameterTestDPModel::identity(chart, predictive_sweeper));
        auto predictive_settings = settings;
        predictive_settings.predict_thresholds = true;
        predictive_settings.local->predict = true;
        CoordinatedAccuracyController predictive(predictive_settings);
        const auto predictive_request = ValidatedIntegrationRequest(field, predictive_mapping, suggest(h));
        generations = proofs = assemblies = 0u;
        const auto first_prediction = predictive.step(fixture, predictive_request);
        const auto first_report = predictive.last_attempt();
        ARIADNE_TESTING_PROVE(first_report.accepted && first_report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(first_report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_REQUIRE(first_report.record.endpoint && first_report.local);
        const auto& first_endpoint = *first_report.record.endpoint;
        ARIADNE_TESTING_PROVE(composition_certificate(first_endpoint).complete());
        ARIADNE_TESTING_REQUIRE(first_endpoint.composition.thresholds[0u].size() > 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(first_endpoint.composition.thresholds[0u].front(), threshold);
        ARIADNE_TESTING_EXPECT_EQUAL(first_endpoint.composition.thresholds[0u].back(), zero);
        ARIADNE_TESTING_REQUIRE(predictive.suggestions().endpoint.size() == 2u);
        const auto suggestion = predictive.suggestions().endpoint[0u];
        ARIADNE_TESTING_EXPECT_EQUAL(suggestion, (NativeParameterTestDPBounds(threshold) * NativeParameterTestDPBounds(0.5_x, dp)).lower_raw());
        ARIADNE_TESTING_REQUIRE(predictive.local_suggestion().has_value());
        const auto previous_tolerance = predictive.local_suggestion()->step_maximum_error;
        auto fork = predictive;
        const auto second_prediction = predictive.step(fixture, predictive_request);
        const auto& second_report = predictive.last_attempt();
        ARIADNE_TESTING_PROVE(second_report.accepted && second_report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(second_report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_REQUIRE(second_report.record.endpoint && second_report.local);
        const auto& second_endpoint = *second_report.record.endpoint;
        ARIADNE_TESTING_PROVE(composition_certificate(second_endpoint).complete());
        ARIADNE_TESTING_PROVE(second_endpoint.composition.suggested_start[0u]);
        ARIADNE_TESTING_EXPECT_EQUAL(second_endpoint.composition.thresholds[0u].front(), suggestion);
        ARIADNE_TESTING_PROVE(second_report.local->proposal.step_maximum_error == previous_tolerance);
        ARIADNE_TESTING_EXPECT_EQUAL(fork.suggestions().endpoint[0u], suggestion);
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        for (const auto* step : {&first_prediction, &second_prediction}) {
            ARIADNE_TESTING_EXPECT_EQUAL(step->time_step(), h);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                const auto value = step->evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
                ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
            }
        }
        predictive.reset_history();
        ARIADNE_TESTING_PROVE(predictive.suggestions().endpoint.empty());
        ARIADNE_TESTING_PROVE(!predictive.local_suggestion());
        ARIADNE_TESTING_EXPECT_EQUAL(fork.suggestions().endpoint[0u], suggestion);
    }

    void test_prepared_compression_fallback() {
        check_prepared_compression_fallback(false);
    }

    //! \brief The same optional sweep and fallback on the retained symbolic chart.
    void test_prepared_symbolic_compression_fallback() {
        check_prepared_compression_fallback(true);
    }

    //! \brief Recovery must use accepted covering and Horner certificates.
    void test_prepared_composition_recovery() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x);
        const FloatDP zero(0u, dp), budget(0.005859375_x, dp);
        const FloatDP initial_goal(0.0029296875_x, dp), tight_goal(0.00146484375_x, dp);
        const FloatDP recovered_goal(0.0018310546875_x, dp);
        const FloatDP small_radius(0.000244140625_x, dp), larger_radius(0.0009765625_x, dp);
        const FloatDP mandatory_tail(0.00390625_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 1u, GradedSweepMode::Threshold, zero);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried));
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});
        struct ExactCandidate {
            StepSizeType duration;
            StepSizeType start;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps points;
            std::shared_ptr<const NativeParameterAdditiveComposition> operands;
            FloatDP radius;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        std::vector<FloatDP> proposals;
        SizeType proofs = 0u, assemblies = 0u;
        const auto generate = [&](const FixedNumericalRequest& request, const FloatDP& tolerance) {
            proposals.push_back(tolerance);
            const auto dt = request.time_step();
            const auto slab = ExactIntervalType(0u, dt);
            const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
            const auto tube = NativeParameterTestDPModel::identity(product(chart, ExactBoxType{slab}), exact);
            const NativeParameterTestDPModel endpoint({coordinates[0u] + sqr(coordinates[1u]) * NativeParameterTestDPBounds(dt, dp), coordinates[1u]});
            const NativeParameterTestDPModel reach({tube[0u] + tube[2u] * sqr(tube[1u]), tube[1u]});
            const auto& initial = request.initial_mapping();
            auto operands = std::make_shared<const NativeParameterAdditiveComposition>(
                NativeParameterAdditiveComposition{{native_additive_branch(reach, initial,
                    ExactBoxType(0u), 2u, slab)}, native_additive_branch(endpoint, initial,
                    ExactBoxType(0u), std::nullopt, std::nullopt)});
            // The analytic point is exact. Each nonnegative conservative
            // correction is sound; its size models tolerance-dependent
            // native proof quality, without inventing a failed certificate.
            const auto radius = tolerance >= initial_goal ? initial_goal
                : tolerance <= tight_goal ? small_radius : larger_radius;
            return std::optional(ExactCandidate{dt, request.initial_time(), initial,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands), radius});
        };
        const auto certify = [&](const ExactCandidate& candidate, const ExactBoxType&)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            ++proofs;
            return NativeParameterErrorProof<SizeType>{0u, {{{candidate.radius, zero}}, {candidate.radius, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            ++assemblies;
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands);
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 0u, ParameterPartitionPolicy::STATIC);
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{budget, zero}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{FloatDP(0.125_x, dp), 1u, true, std::nullopt, true}};
        CoordinatedAccuracyController controller(settings);
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, mapping, suggest(h)));
        // Repeat the same prescribed problem to isolate proposal recovery
        // from changes in the chart, duration or polynomial complexity.
        const auto check_step = [&](CoordinatedAccuracyController& active, const FloatDP& goal,
                                    const FloatDP& radius, SizeType rejected) {
            const auto step = active.step(fixture, request);
            const auto& report = active.last_attempt();
            ARIADNE_TESTING_PROVE(report.accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(report.rejected_steps.size(), rejected);
            ARIADNE_TESTING_REQUIRE(report.local && report.record.endpoint);
            ARIADNE_TESTING_REQUIRE(report.local->proposal.step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*report.local->proposal.step_maximum_error, dp), goal);
            ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u], radius);
            ARIADNE_TESTING_REQUIRE(active.local_suggestion() && active.local_suggestion()->step_maximum_error);
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*active.local_suggestion()->step_maximum_error, dp), goal);
            const auto& record = *report.record.endpoint;
            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
            ARIADNE_TESTING_EXPECT_EQUAL(record.allocation.local_errors[0u], radius);
            ARIADNE_TESTING_EXPECT_EQUAL(record.composition.attempts[0u].back().raw(), mandatory_tail);
            ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[0u],
                (NativeParameterTestDPBounds(radius) + NativeParameterTestDPBounds(mandatory_tail)).upper_raw());
            ARIADNE_TESTING_PROVE(record.certified_scalar_errors[0u] <= budget);
            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                const auto value = step.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
                ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
            }
            ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*fixture.local_accuracy_settings()->step_maximum_error, dp),
                FloatDP(0.125_x, dp));
        };
        check_step(controller, tight_goal, small_radius, 1u);
        const auto rejected = controller.last_attempt().rejected_steps.front();
        ARIADNE_TESTING_PROVE(rejected.reason == CompositionAccuracyFailure::HornerError);
        ARIADNE_TESTING_PROVE(rejected.retry == CoordinatedAccuracyRetry::LocalRetuning);
        ARIADNE_TESTING_EXPECT_EQUAL(rejected.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(rejected.next_cap, h);
        ARIADNE_TESTING_REQUIRE(rejected.record.endpoint);
        ARIADNE_TESTING_PROVE(rejected.record.endpoint->composition.attempts[0u].back().raw() >
            rejected.record.endpoint->allocation.horner_targets[0u]);
        // The rejected first attempt suppresses immediate relaxation.
        check_step(controller, tight_goal, small_radius, 0u);
        auto fork = controller;
        // The clean, low-error step permits a 25% relaxation. The new
        // physical total exceeds 3/4 of its budget, though still valid.
        check_step(controller, recovered_goal, larger_radius, 0u);
        check_step(controller, recovered_goal, larger_radius, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*fork.local_suggestion()->step_maximum_error, dp), tight_goal);
        check_step(fork, recovered_goal, larger_radius, 0u);
        controller.reset_history();
        ARIADNE_TESTING_PROVE(!controller.local_suggestion());
        check_step(controller, tight_goal, small_radius, 1u);
        const std::vector<FloatDP> expected{initial_goal, tight_goal, tight_goal,
            recovered_goal, recovered_goal, recovered_goal, initial_goal, tight_goal};
        ARIADNE_TESTING_EXPECT_EQUAL(proposals.size(), expected.size());
        for (SizeType i = 0u; i != std::min(proposals.size(), expected.size()); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(proposals[i], expected[i]);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, expected.size());
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, expected.size());
    }

    //! \brief No implicit adaptive backend call or exhausted retry can publish a partition.
    void test_native_error_proof_status() {
        using namespace IntegrationDetail;
        using Proof = NativeParameterErrorProof<int>;
        const FloatDP limit(0.125_x, dp);
        const std::optional<Proof> absent;
        const std::optional<Proof> at_limit(Proof{0, {{{limit}, {limit}}, {limit}}});
        const std::optional<Proof> endpoint_above(Proof{0, {{{limit}, {limit}}, {FloatDP(0.25_x, dp)}}});
        const std::optional<Proof> reach_above(Proof{0, {{{limit}, {FloatDP(0.25_x, dp)}}, {limit}}});
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(absent, limit) == NativeParameterProofStatus::Inconclusive);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(at_limit, limit) == NativeParameterProofStatus::Certified);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(at_limit, limit, true) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(at_limit, std::nullopt, true) == NativeParameterProofStatus::Certified);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(endpoint_above, limit) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(reach_above, limit) == NativeParameterProofStatus::AboveTolerance);
        ARIADNE_TESTING_PROVE(native_parameter_proof_status(endpoint_above, std::nullopt) == NativeParameterProofStatus::Certified);
        const std::optional<Proof> malformed(Proof{0, {{{limit}}, {FloatDP(-0.125_x, dp)}}});
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, native_parameter_proof_status(malformed, limit));
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(endpoint_above->errors, std::nullopt, true));
        const std::optional<FloatDP> no_limit;
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(endpoint_above->errors, no_limit));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, native_parameter_errors_fit(malformed->errors, std::nullopt));
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error, native_parameter_errors_fit(malformed->errors, no_limit));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            native_parameter_errors_fit(at_limit->errors, FloatDP(-0.125_x, dp)));
    }

    //! \brief Select sufficient numerical evidence before changing geometry or duration.
    void test_budget_aware_certificate_selection() {
        using namespace IntegrationDetail;
        using Proof = NativeParameterErrorProof<int>;
        const FloatDP radius(0.125_x, dp), large(0.25_x, dp), small(0.0625_x, dp);
        const std::optional<FloatDP> limit(radius);
        const std::optional<Proof> preferred(Proof{1, {{{radius}}, {radius}}});
        const std::optional<Proof> tighter(Proof{2, {{{small}}, {small}}});
        const std::optional<Proof> too_wide(Proof{3, {{{large}}, {radius}}});
        SizeType fallback_calls = 0u;
        const auto fallback = [&]() { ++fallback_calls; return tighter; };
        const auto fitting = prefer_native_parameter_proof(preferred, fallback, limit, false);
        ARIADNE_TESTING_REQUIRE(fitting.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(fitting->native, 1);
        ARIADNE_TESTING_EXPECT_EQUAL(fallback_calls, 0u);
        const auto strict = prefer_native_parameter_proof(preferred, fallback, limit, true);
        ARIADNE_TESTING_REQUIRE(strict.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(strict->native, 2);
        const auto recovered = prefer_native_parameter_proof(too_wide, fallback, limit, false);
        ARIADNE_TESTING_REQUIRE(recovered.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(recovered->native, 2);
        const auto retained = prefer_native_parameter_proof(too_wide,
            []() -> std::optional<Proof> { return std::nullopt; }, limit, false);
        ARIADNE_TESTING_REQUIRE(retained.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(retained->native, 3);
        const auto absent = prefer_native_parameter_proof(std::optional<Proof>{}, fallback, limit, false);
        ARIADNE_TESTING_REQUIRE(absent.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(absent->native, 2);
        ARIADNE_TESTING_EXPECT_EQUAL(fallback_calls, 3u);

        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType h(0.5_x);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        const auto certify = [&](const Candidate&, const ExactBoxType& domain,
                                 const std::optional<FloatDP>& active_limit, bool active_strict) {
            ARIADNE_TESTING_PROVE(definitely(domain == chart));
            ARIADNE_TESTING_REQUIRE(active_limit.has_value());
            ARIADNE_TESTING_PROVE(*active_limit == radius);
            ARIADNE_TESTING_PROVE(active_strict);
            return prefer_native_parameter_proof(preferred, fallback, active_limit, active_strict);
        };
        NativeParameterStepTrial trial{h, h, false, 0u};
        trial.maximum_error = limit;
        trial.strict_maximum_error = true;
        const auto result = certify_native_parameter_step(chart, std::nullopt, trial, prepare, certify);
        ARIADNE_TESTING_EXPECT_EQUAL(result.duration, h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.temporal_retries, 0u);
        ARIADNE_TESTING_REQUIRE(result.certificates.size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.certificates.front().evidence.native, 2);
        ARIADNE_TESTING_EXPECT_EQUAL(fallback_calls, 4u);
    }

    void test_failure_contract() {
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const StepSizeType requested(0.5_x), smaller(0.25_x);
        const ParameterPartition inherited(chart);
        const auto prepare = [&](const StepSizeType& duration) { return make_candidate(duration, chart); };
        const auto shortened = [&](const StepSizeType&) { return make_candidate(smaller, chart); };
        SizeType proof_calls = 0u;
        const auto proof = [&](const Candidate& candidate, const ExactBoxType& leaf_domain) {
            ++proof_calls;
            return certify_correction(candidate, leaf_domain);
        };
        const NativeParameterStepTrial adaptive{requested, requested, true, 0u};
        ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
            certify_native_parameter_step(chart, inherited, adaptive, shortened, proof));
        ARIADNE_TESTING_EXPECT_EQUAL(proof_calls, 0u);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            certify_native_parameter_step(chart, inherited, adaptive, prepare, proof));
        ARIADNE_TESTING_EXPECT_EQUAL(proof_calls, 1u);
        const auto broken_proof = [](const Candidate&, const ExactBoxType&) -> std::optional<FloatDP> {
            throw std::runtime_error("Unexpected certificate failure");
        };
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            certify_native_parameter_step(chart, inherited, adaptive, prepare, broken_proof));
        ARIADNE_TESTING_EXPECT_EQUAL(inherited.maximum_depth(), 0u);
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_native_parameter_step");
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_series_evidence);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_classical_series_partition_proof);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_series_interpolation_bound);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_classical_series_candidate);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_classical_series_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_timed_additive_producers);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prescribed_series_steep_clock);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_self_bounding_series_proposal_clock);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_self_bounding_series_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_self_bounding_series_extended_chart);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_taylor_picard_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_taylor_picard_adaptive_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_adaptive_nonrepresentable_relative_time);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_picard_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_series_polynomial_error);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_affine_series_polynomial_error);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_physical_series_tube);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_series_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_gronwall_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_gronwall_materialized_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_legacy_bounder_fixed_adapter);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_fixed_duration_bounding);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_bounded_base_partition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_bounding_search_optional_candidate);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_bounding_search_continuation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_refine_before_halving);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_duration_ladder);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_exact_common_retry_floor);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_same_duration_alternatives);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_posterior_assembly);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_completion_restart);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_exact_completion_restart_floor);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_coordinated_restart);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_directional_completion);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_numerical_coordinates);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_producer_retuning_contract);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_local_accuracy_controller);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_interval_composition_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_implicit_composition_chart);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_implicit_symbolic_composition_chart);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_horner_rollback_retry);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_horner_temporal_retry);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_composition_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_certified_equation_tube_provenance);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_external_patch_factory);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_legacy_external_factory_representation_baseline);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_producer_composition_matrix);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_fresh_completion);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_autonomous_equation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_original_affine_series);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_original_affine_hybrid);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_bounding_coordinates);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_interval_physical_section);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_interval_composition_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_self_bounding_autonomous);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_equation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_original_affine_symbolic);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_physical_section);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_composition_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_original_affine_composition_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_producer_affine_composition_matrix);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_prediction);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_local_prediction);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_self_bounding_symbolic);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_stationary_equation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_stationary_physical_section);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_timed_equations);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_timed_classical);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_timed_graded);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_original_affine_symbolic_timed);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_timed_picard);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_timed_graded_picard);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_symbolic_timed_exponential);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_affine_timed_equations);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_correlated_equation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_correlated_composition_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_producer_correlated_composition_matrix);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_exponential_compression_configurations);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_classical);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_graded);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_picard);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_graded_picard);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_posterior);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_exponential);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_exponential_compression);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_posterior_native_stages);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_exponential_native_stages);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_posterior_kernel);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_inherited_geometry);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_inconclusive_preparation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_carried_argument_observation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_additive_structural_coordinates);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_native_additive_coordinates);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_mp_carried_argument_range);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_mp_conditioning_range);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_mp_state_parameter_range);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_additive_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_typed_mp_additive_budget);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_retained_proposals);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_induction);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_graded_picard_stabilisation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_graded_picard_induction);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_supplied_flow_tube);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_native_observation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_propagation_precision);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_native_trial_feedback_restart);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_native_transaction_precision);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_precision_before_generation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_numerical_producer_erasure);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_common_partition_continuation_matrix);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_partition_native_scores);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_shared_picard_native_selection);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_native_order_tolerance);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_common_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_classical_series_public_continuation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_series_fresh_partition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_fresh_partition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_self_bounding_fresh_partition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_graded_gronwall_fresh_partition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_graded_series_public_continuation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_original_affine_series_and_residual_coefficients);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_graded_gronwall_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_posterior_taylor_native);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_posterior_fresh_partition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_exponential_series_native);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_elapsed_last_exact_clock);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_self_bounding_series_public_continuation);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_prepared_symbolic_producer);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_native_producer_retuning);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_coordinated_prepared_retry);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_picard_coordinated_composition);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_symbolic_picard);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_affine_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_coordinated_affine_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_affine_symbolic_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_symbolic_prescribed_tube);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_interval_conditioning);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_symbolic_conditioning);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_coordinated_conditioning);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_affine_conditioning);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_affine_symbolic_conditioning);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_public_affine_physical_sections);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_explicit_affine_bounder);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_native_materialized_bounds);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_typed_mp_covering_errors);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_scoped_output_compression);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_scoped_output_compression);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_affine_fresh_reconstruction);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_affine_conditioning_and_sections);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_compressed_interval_maps);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_compressed_symbolic_maps);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_mp_optional_compression_transaction);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_compression_fallback);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_symbolic_compression_fallback);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_prepared_composition_recovery);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_native_error_proof_status);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_budget_aware_certificate_selection);
    ARIADNE_TESTING_ADD_TEST(TestNativeParameterStep, test_failure_contract);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
