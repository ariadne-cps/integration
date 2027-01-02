/***************************************************************************
 *            src/series_flow_evidence.hpp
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

/** @file src/series_flow_evidence.hpp
 *  @brief Separate the existing series recurrences from global remainder assembly.
 */
#ifndef ARIADNE_SERIES_FLOW_EVIDENCE_HPP
#define ARIADNE_SERIES_FLOW_EVIDENCE_HPP

#include <memory>
#include <optional>
#include <utility>
#include <type_traits>
#include <vector>

#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/graded.hpp"
#include "function/procedure.hpp"
#include "function/taylor_function.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator.hpp"
#include "native_flow_chart.hpp"

namespace Ariadne::IntegrationDetail {

struct CarriedStateObservation;

inline const TwoExp SERIES_SWEEP_THRESHOLD_RATIO = TwoExp(-10);

template<class NativeScalar>
using TypedSeriesDerivatives = Vector<Differential<Bounds<NativeScalar>>>;
using SeriesDerivatives = TypedSeriesDerivatives<FloatDP>;
template<class NativeScalar>
using TypedGradedSeriesDerivatives = Vector<Graded<Differential<Bounds<NativeScalar>>>>;
using GradedSeriesDerivatives = TypedGradedSeriesDerivatives<FloatDP>;

//! \brief Certify the full forward interpolation region for a SERIES observation.
//! \details The initial box encloses a carried leaf's state image in the fixed
//! reference chart. Bound trajectories from its rectangular hull with the
//! global expansion centre, using the full reference parameter domain and
//! the original fixed duration. This also covers all straight spatial
//! interpolation segments needed by the classical and graded remainder.
//! A failure is inconclusive; no adaptive solve or local flow patch is used.
//! A supplied tube restricts the independently certified interpolation bound.
//! If ordinary fixed-duration bounding cannot establish it, prove the
//! supplied tube directly by forward self-inclusion, over the complete
//! interpolation initial box, time interval and independent parameters.
//! A supplied tube alone is not a certificate of existence.
//! The returned bound is NOT a certificate on the whole reference chart.
std::optional<UpperBoxType> try_series_interpolation_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const ExactBoxType& initial_observation);

//! \brief Ordinary Taylor centre jet, independent of derivative-range evidence.
SeriesDerivatives classical_series_centre_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    DegreeType truncation_degree);

//! \brief Ordinary Taylor range jet using the existing differential recurrence.
//! \pre The supplied state bound and parameter/time ranges certify all
//! trajectories needed by the Taylor theorem, including interpolation from
//! the global expansion centre. A bound for just an arbitrary leaf image
//! is not automatically sufficient. The result contains coefficients, not
//! a flow patch on the full native chart.
SeriesDerivatives classical_series_range_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType truncation_degree);

//! \brief Graded centre recurrence for the fixed reference chart.
GradedSeriesDerivatives graded_series_centre_derivatives(
    const Vector<Procedure<ValidatedNumber>>& procedure, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Graded range recurrence, without constructing a local flow patch.
//! \pre Same Taylor theorem coverage obligation as the classical range jet.
GradedSeriesDerivatives graded_series_range_derivatives(
    const Vector<Procedure<ValidatedNumber>>& procedure, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Original physical Procedure centre recurrence in fixed local coordinates.
GradedSeriesDerivatives graded_affine_series_centre_derivatives(
    const Vector<Procedure<ValidatedNumber>>& physical_p, const SeriesFlowChart& chart,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A, const Matrix<FloatDPBounds>& inverse_A,
    DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Intersect the physical image of a certified local interpolation
//! tube with the directly certified physical tube, when available.
//! \pre Both enclosures cover the same interpolation trajectories on this chart.
UpperBoxType graded_affine_series_physical_bound(const SeriesFlowChart& chart,
    const UpperBoxType& local_bound);

//! \brief Original physical Procedure range recurrence, without flow assembly.
//! \pre Both bounds enclose the same complete interpolation trajectories in
//! their respective coordinate systems. Neither bound alone is a proof.
GradedSeriesDerivatives graded_affine_series_range_derivatives(
    const Vector<Procedure<ValidatedNumber>>& physical_p, const SeriesFlowChart& chart,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A, const Matrix<FloatDPBounds>& inverse_A,
    const UpperBoxType& local_bound, const UpperBoxType& physical_bound,
    DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Interval coefficients in the original normalized symmetric chart.
//! \details The coefficients include the actual Taylor remainder terms,
//! not just the centre jet. They enclose the series representation only
//! on those arguments for which the range-derivative proof is valid.
//! The domain identifies the scaling and expansion centre, NOT the set
//! on which the differential equation has been certified.
template<class NativeScalar>
struct TypedSeriesCoefficientEvidence {
    ExactBoxType reference_domain;
    std::vector<std::vector<std::pair<MultiIndex, Bounds<NativeScalar>>>> coefficients;
};

using SeriesCoefficientEvidence = TypedSeriesCoefficientEvidence<FloatDP>;

//! \brief Evidence captured by the actual native coefficient assembly.
//! \details The retained point is on the original symmetric scaling, BEFORE
//! forward-time restriction. Its zero stored error is not a flow certificate.
//! The coefficient intervals include all terms before native uniformization
//! and sweeping; use only on an observation covered by the numerical proof.
struct SeriesAssemblyEvidence {
    SeriesCoefficientEvidence coefficients;
    ValidatedVectorMultivariateTaylorFunctionModelDP point;
};

//! \brief Original classical model assembly, for globally valid derivative evidence only.
//! \details Do not use partial leaf evidence to construct a validated flow on
//! the whole native chart. The optional output captures the actual coefficient
//! stream and retained point without a second assembly or recurrence.
ValidatedVectorMultivariateTaylorFunctionModelDP assemble_classical_series(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    std::optional<SeriesAssemblyEvidence>* evidence = nullptr);

//! \brief Original graded model assembly, for globally valid derivative evidence only.
ValidatedVectorMultivariateTaylorFunctionModelDP assemble_graded_series(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree,
    std::optional<SeriesAssemblyEvidence>* evidence = nullptr);

//! \brief Native MP centre-only Gronwall proposal, not a certified flow.
ValidatedVectorMultivariateTaylorFunctionModelMP graded_series_centre_polynomial(
    const Vector<Procedure<ValidatedNumber>>& procedure, const SeriesFlowChart& chart,
    const Sweeper<FloatMP>& sweeper, DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Coefficient evidence from the original classical SERIES formula.
SeriesCoefficientEvidence classical_series_coefficients(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& ranges);

//! \brief Coefficient evidence from the original graded SERIES formula.
SeriesCoefficientEvidence graded_series_coefficients(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges,
    DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Select the exact polynomial retained by the existing native assembly.
//! \details These are point proposals on the symmetric reference chart,
//! NOT certified flows. Use the same reference for every leaf, including
//! its swept coefficients. No local reference may be substituted.
//! A provider must obtain suitable reference derivative data; this does
//! not require that the reference satisfies the numerical error budget.
ValidatedVectorMultivariateTaylorFunctionModelDP classical_series_reference(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& reference_ranges, const Sweeper<FloatDP>& sweeper);
ValidatedVectorMultivariateTaylorFunctionModelDP graded_series_reference(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& reference_ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Bound the error of one fixed point polynomial using interval coefficients.
//! \pre The range evidence must be valid on the whole argument observation
//! (including all intermediate arguments required by the remainder theorem).
//! The point polynomial must have zero stored error and the same scaling.
//! \details Every coefficient is compared against the SAME retained point,
//! including missing or swept terms. Bound each normalized monomial over
//! the observation, not the whole reference domain. Return componentwise
//! upper radii before the native uniform remainder is attached. No local
//! function patches or independent polynomial selections are constructed.
//! Nonfinite/inconclusive arithmetic returns nullopt. Chart mismatches
//! or a non-point reference are invalid arguments. A successful result
//! does not itself certify the supplied differential-equation evidence.
std::optional<std::vector<FloatDP>> series_polynomial_error(
    const ValidatedVectorMultivariateTaylorFunctionModelDP& point,
    const SeriesCoefficientEvidence& evidence, const ExactBoxType& observation);

//! \brief Fixed-order classical SERIES candidate on one carried chart.
//! \details The point polynomial is immutable during domain certification.
//! The optional global bound is used for legacy point selection, not as
//! a prerequisite for preparing a candidate. If unavailable, the centre
//! jet supplies a point proposal through the same native assembly.
//! Neither proposal has a certified remainder until the leaf proofs succeed.
template<class NativeScalar>
using ClassicalSeriesBound = std::conditional_t<std::is_same_v<NativeScalar, FloatDP>,
    UpperBoxType, Vector<Bounds<NativeScalar>>>;

template<class NativeScalar>
struct TypedClassicalSeriesStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    SeriesFlowChart reference_chart;
    DegreeType field_jet_degree;
    std::optional<NativeScalar> maximum_error;
    TypedSeriesDerivatives<NativeScalar> centre;
    std::optional<ClassicalSeriesBound<NativeScalar>> global_bound;
    ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar> point;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

using ClassicalSeriesStepCandidate = TypedClassicalSeriesStepCandidate<FloatDP>;
using MPClassicalSeriesStepCandidate = TypedClassicalSeriesStepCandidate<FloatMP>;

//! \brief Prepare exactly one point polynomial at the requested duration.
//! \pre The reference initial box contains the carried state image; the
//! full reference parameter domain is retained in every numerical proof.
ClassicalSeriesStepCandidate prepare_classical_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType field_jet_degree, const Sweeper<FloatDP>& sweeper,
    std::optional<FloatDP> maximum_error);

//! \brief Numerical proof data for the same point on one carried leaf.
template<class NativeScalar>
struct TypedClassicalSeriesLeafEvidence {
    ClassicalSeriesBound<NativeScalar> interpolation_bound;
    std::vector<NativeScalar> radii;
};
using ClassicalSeriesLeafEvidence = TypedClassicalSeriesLeafEvidence<FloatDP>;

//! \brief Prepare the same classical SERIES reference in actual MP arithmetic.
MPClassicalSeriesStepCandidate prepare_classical_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType field_jet_degree, const Sweeper<FloatMP>& sweeper,
    std::optional<FloatMP> maximum_error);

//! \brief Certify a leaf using its native state and parameter observations.
std::optional<TypedClassicalSeriesLeafEvidence<FloatMP>> evaluate_classical_series_leaf(
    const BounderInterface& bounder, const MPClassicalSeriesStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Evaluate a finite native error certificate without a tolerance test.
//! \details A result may exceed the configured budget; nullopt indicates
//! numerical inconclusiveness. The same point, bound and recurrence are
//! used as in the legacy tolerance-checking wrapper below.
std::optional<ClassicalSeriesLeafEvidence> evaluate_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain, const ExactBoxType* observed_parameters = nullptr);

//! \brief Certify using the state observation already obtained by the common producer.
std::optional<ClassicalSeriesLeafEvidence> evaluate_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const CarriedStateObservation& observation, const ExactBoxType* observed_parameters);

//! \brief Certify the full forward slab, including its endpoint.
//! \details Bound the interpolation region, use the existing range
//! recurrence and check the numerical error budget before adding any
//! uniform remainder. The common driver owns partition policy and retry.
std::optional<ClassicalSeriesLeafEvidence> certify_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain);

//! \brief One fixed-order graded SERIES proposal, retaining the native jet.
template<class NativeScalar>
struct TypedGradedSeriesStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    SeriesFlowChart reference_chart;
    DegreeType spatial_degree;
    DegreeType temporal_degree;
    Vector<Procedure<ValidatedNumber>> procedure;
    TypedGradedSeriesDerivatives<NativeScalar> centre;
    std::optional<ClassicalSeriesBound<NativeScalar>> global_bound;
    ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar> point;
    // The original native global forward-patch error, only when requested
    // and a valid global bound exists. For order selection, never acceptance.
    std::optional<Error<NativeScalar>> native_order_error;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

using GradedSeriesStepCandidate = TypedGradedSeriesStepCandidate<FloatDP>;
using MPGradedSeriesStepCandidate = TypedGradedSeriesStepCandidate<FloatMP>;

//! \brief Select a single global graded reference using the existing recurrence.
//! \details A centre-only proposal is permitted if the global interpolation
//! bound fails. It has no certified numerical remainder yet.
GradedSeriesStepCandidate prepare_graded_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree, const Sweeper<FloatDP>& sweeper,
    bool observe_order_error = false);

//! \brief Native interpolation and coefficient evidence, without testing tolerance.
std::optional<ClassicalSeriesLeafEvidence> evaluate_graded_series_leaf(
    const BounderInterface& bounder, const GradedSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain, const ExactBoxType* observed_parameters = nullptr);

//! \brief Use the common producer's already observed state enclosure.
std::optional<ClassicalSeriesLeafEvidence> evaluate_graded_series_leaf(
    const BounderInterface& bounder, const GradedSeriesStepCandidate& candidate,
    const CarriedStateObservation& observation, const ExactBoxType* observed_parameters = nullptr);

//! \brief Native MP direct graded SERIES candidate and its leaf proof.
//! \details Original physical Procedure provenance is a separate capability.
MPGradedSeriesStepCandidate prepare_graded_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree, const Sweeper<FloatMP>& sweeper,
    bool observe_order_error = false);

std::optional<TypedClassicalSeriesLeafEvidence<FloatMP>> evaluate_graded_series_leaf(
    const BounderInterface& bounder, const MPGradedSeriesStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Immutable self-bounding proposal and its independently retained reference.
template<class NativeScalar>
struct TypedSelfBoundingSeriesCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    SeriesFlowChart reference_chart;
    DegreeType degree;
    TypedSeriesDerivatives<NativeScalar> centre;
    ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar> proposal;
    ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar> point;

    // Conditional data from the exact full proposal range used to select
    // the point. Neither the range nor its jet certifies existence.
    // Reuse only on the full interpolation initial box of this candidate.
    struct FullProposalEvidence {
        typename ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar>::RangeType range;
        TypedSeriesDerivatives<NativeScalar> derivatives;
    };
    std::optional<FullProposalEvidence> full_proposal_evidence = std::nullopt;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

using SelfBoundingSeriesCandidate = TypedSelfBoundingSeriesCandidate<FloatDP>;
using MPSelfBoundingSeriesCandidate = TypedSelfBoundingSeriesCandidate<FloatMP>;

//! \brief Construct the centre-series proposal without an external bounder.
SelfBoundingSeriesCandidate prepare_self_bounding_series_candidate(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType truncation_degree, const Sweeper<FloatDP>& sweeper);
MPSelfBoundingSeriesCandidate prepare_self_bounding_series_candidate(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType truncation_degree, const Sweeper<FloatMP>& sweeper);

//! \brief Prove self-inclusion on the full interpolation region before accepting any error evidence.
std::optional<ClassicalSeriesLeafEvidence> evaluate_self_bounding_series_leaf(
    const SelfBoundingSeriesCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters);
//! \brief Use the common producer's already observed state enclosure.
std::optional<ClassicalSeriesLeafEvidence> evaluate_self_bounding_series_leaf(
    const SelfBoundingSeriesCandidate& candidate, const CarriedStateObservation& observation,
    const ExactBoxType* observed_parameters);
std::optional<TypedClassicalSeriesLeafEvidence<FloatMP>> evaluate_self_bounding_series_leaf(
    const MPSelfBoundingSeriesCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Native self-bounding proposal domain.
ExactBoxType self_bounding_series_proposal_domain(const SeriesFlowChart& chart);

//! \brief Global centre-series proposal, not a certified flow.
ValidatedVectorMultivariateTaylorFunctionModelDP self_bounding_series_proposal(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre, const Sweeper<FloatDP>& sweeper);

} // namespace Ariadne::IntegrationDetail

namespace Ariadne {

//! \brief Construct spatial Taylor patches for the divided-power residual jet.
//! \details Reuse the classical graded flow recurrence at the state and
//! parameter midpoint, with the clock at the initial absolute time.
//! For temporal degree k, return h^k*k!*[s^k](f(y(s),t0+s,a)-L*y(s)).
//! These are candidate coefficients only, not a validated residual on
//! the full time interval. With L=0 the same coefficients construct the
//! classical Taylor flow candidate. No bounding-box recurrence is performed.
std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP> graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field,
    const Matrix<FloatDPBounds>& linear,
    const ExactBoxType& initial,
    const ExactBoxType& parameters,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    DegreeType spatial_degree,
    DegreeType residual_degree);

//! \brief The same divided-power proposal in native MP arithmetic.
std::vector<ValidatedVectorMultivariateTaylorFunctionModelMP> graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field, const Matrix<FloatMPBounds>& linear,
    const ExactBoxType& initial, const ExactBoxType& parameters,
    const StepSizeType& initial_time, const StepSizeType& duration,
    DegreeType spatial_degree, DegreeType residual_degree, MultiplePrecision precision);

} // namespace Ariadne

#endif
