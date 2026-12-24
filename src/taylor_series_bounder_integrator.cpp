/***************************************************************************
 *            taylor_series_bounder_integrator.cpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file src/taylor_series_bounder_integrator.cpp
 *  @brief Self-bounding Taylor series integration and native producer.
 */

#include "integration/taylor_series_bounder_integrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "affine_step_profile.hpp"
#include "bounding_search_context.hpp"
#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/expansion.inl.hpp"
#include "algebra/matrix.hpp"
#include "algebra/polynomial.hpp"
#include "algebra/sweeper.hpp"
#include "algebra/vector.hpp"
#include "function/formula.hpp"
#include "function/function.hpp"
#include "function/function_model.hpp"
#include "function/function_patch.hpp"
#include "function/functional.hpp"
#include "function/scaling.hpp"
#include "function/taylor_function.hpp"
#include "function/taylor_model.hpp"
#include "graded_flow_candidate.hpp"
#include "series_flow_evidence.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "inclusion_tube_evidence.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"
#include "algebra/graded.hpp"
#include "function/procedure.hpp"

namespace Ariadne {

using FlowStepTaylorModelType = ValidatedVectorMultivariateTaylorFunctionModelDP;

TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator(StepMaximumError err, const Sweeper<FloatDP>& swp, LipschitzTolerance lip, Order ord)
    : TaylorSeriesIntegrator(err, swp, lip, ord) {}

TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator(StepMaximumError err, Order ord)
    : TaylorSeriesIntegrator(err, ord) {}

TaylorSeriesBounderIntegrator* TaylorSeriesBounderIntegrator::clone() const { return new TaylorSeriesBounderIntegrator(*this); }

FlowStepModelType
    series_flow_step(const ValidatedVectorMultivariateFunction& f,
                     const ExactBoxType& domx,
                     const ExactIntervalType& domt,
                     const ExactBoxType& doma,
                     const UpperBoxType& bndbx,
                     Vector<Differential<Bounds<FloatDP>>> cdphi,
                     DegreeType deg,
                     Sweeper<FloatDP> swp,
                     Nat = 0) {
    const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
    const auto ranges = IntegrationDetail::classical_series_range_derivatives(f, chart, bndbx, deg);
    return IntegrationDetail::assemble_classical_series(chart, cdphi, ranges, swp);
}

namespace {

//! \brief Immutable self-bounding candidate and its separate bound proposal.
struct SelfBoundingSeriesCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    DegreeType degree;
    IntegrationDetail::SeriesDerivatives centre;
    FlowStepTaylorModelType proposal;
    FlowStepTaylorModelType point;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief The native inclusion test on the full interpolation region.
//! \details A range jet on a proposed box is conditional evidence until
//! self-inclusion is established. The hull with the fixed expansion centre
//! is essential: a leaf-only existence test would not justify the Taylor
//! remainder along the spatial interpolation segments.
std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> evaluate_self_bounding_series_leaf(
    const SelfBoundingSeriesCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters) {
    using namespace IntegrationDetail;
    const auto& chart = candidate.reference_chart;
    const auto observation = carried_argument_observation(candidate.mapping, candidate.mapping.domain(), leaf);
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Self-bounding SERIES observation outside reference chart");
    auto interpolation = observation;
    for (SizeType i = 0u; i != interpolation.dimension(); ++i) {
        const auto centre = chart.initial[i].midpoint();
        interpolation[i] = hull(interpolation[i], ExactIntervalType(centre, centre));
    }
    // Keep the entire reference parameter box in the self-inclusion
    // proof, including all interpolation segments from its midpoint.
    // A narrower correlated observation is used only for the final error.
    if (observed_parameters && !definitely(subset(*observed_parameters, chart.parameters)))
        throw std::invalid_argument("Self-bounding SERIES parameters outside reference chart");
    const SeriesFlowChart observed_chart{interpolation, chart.time, chart.parameters};
    const auto proposal_domain = self_bounding_series_proposal_domain(observed_chart);
    if (!definitely(subset(proposal_domain, candidate.proposal.domain()))) return std::nullopt;
    // Observe the SAME widened centre-series proposal; no new recurrence,
    // local integration, external bounder, or adaptive call is involved.
    const UpperBoxType bound(definitely(interpolation == chart.initial)
        ? candidate.proposal.range()
        : candidate.proposal.range(proposal_domain, BoundingMethod::Bernstein, 0u));
    const auto exact_bound = cast_exact_box(bound);
    if (exact_bound.is_empty() || !exact_bound.is_bounded() ||
        !definitely(subset(interpolation, exact_bound))) return std::nullopt;

    const auto ranges = classical_series_range_derivatives(candidate.field, chart, bound, candidate.degree);
    const auto coefficients = classical_series_coefficients(chart, candidate.centre, ranges);
    const auto interpolation_tube = product(interpolation, chart.time, chart.parameters);
    const auto inclusion_radii = series_polynomial_error(candidate.point, coefficients, interpolation_tube);
    if (!inclusion_radii) return std::nullopt;
    // Form only a range enclosure of the conditional Taylor series, not
    // a local flow patch. The original refines(range, proposed_box)
    // obligation must hold before any error certificate is returned.
    UpperBoxType enclosure(candidate.point.range(interpolation_tube, BoundingMethod::Bernstein, 0u));
    for (SizeType i = 0u; i != enclosure.dimension(); ++i) {
        const auto& radius = (*inclusion_radii)[i];
        enclosure[i] = enclosure[i] + UpperIntervalType(-radius, radius);
    }
    if (!refines(enclosure, bound)) return std::nullopt;
    // A caller's prescribed tube is an additional acceptance constraint,
    // never a substitute for the native existence certificate.
    if (chart.supplied_bound &&
        !definitely(subset(cast_exact_box(enclosure), cast_exact_box(*chart.supplied_bound))))
        return std::nullopt;
    // Only now is the range jet certified for this interpolation region.
    // The local accuracy certificate needs only the actual leaf image.
    auto radii = series_polynomial_error(candidate.point, coefficients,
        product(observation, chart.time, observed_parameters ? *observed_parameters : chart.parameters));
    if (!radii) return std::nullopt;
    return ClassicalSeriesLeafEvidence{bound, std::move(*radii)};
}

} // namespace

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorSeriesBounderIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    const auto prepare = [this](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<SelfBoundingSeriesCandidate> {
        const auto n = chart.initial.dimension();
        const auto np = chart.parameters.dimension();
        if (this->order() == 0u || field.result_size() != n ||
            (field.argument_size() != n + np && field.argument_size() != n + np + 1u))
            throw std::invalid_argument("Invalid self-bounding SERIES configuration");
        const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
        auto centre = classical_series_centre_derivatives(field, chart, this->order());
        auto proposal = self_bounding_series_proposal(chart, centre, this->sweeper());
        const UpperBoxType bound(proposal.range());
        const auto exact_bound = cast_exact_box(bound);
        // Keep the native global reference selection where possible. If
        // the proposal is nonfinite, the centre still supplies a point;
        // it does not assert existence or a certified remainder.
        auto point = !exact_bound.is_empty() && exact_bound.is_bounded()
            ? classical_series_reference(chart, centre,
                classical_series_range_derivatives(field, chart, bound, this->order()), this->sweeper())
            : classical_series_reference(chart, centre, centre, this->sweeper());
        return SelfBoundingSeriesCandidate{duration, field, mapping, chart, this->order(),
            std::move(centre), std::move(proposal), std::move(point)};
    };
    return make_ordinary_additive_producer<SelfBoundingSeriesCandidate, ClassicalSeriesLeafEvidence>(
        FloatDP(this->step_maximum_error(), dp), prepare, evaluate_self_bounding_series_leaf, 1u, true, true);
}

namespace {
template<class... DS>
inline decltype(auto) differential_flow(DS const&... ds) { return flow(ds...); }
} // namespace

FlowStepModelType
    TaylorSeriesBounderIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f,
                                             const ExactBoxType& domx, const Suggestion<StepSizeType>& hsug) const {
    Dyadic max_err = Dyadic(this->step_maximum_error());
    auto deg = this->order();
    auto swp = this->sweeper();

    StepSizeType h = hsug.suggestion();
    ExactIntervalType domt(0, h);
    ExactBoxType doma;

    ARIADNE_PRECONDITION(f.result_size() == domx.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == domx.dimension() + doma.dimension() || f.argument_size() == domx.dimension() + domt.dimension() + doma.dimension());
    const bool is_autonomous = f.argument_size() == domx.dimension() + doma.dimension();

    typedef DoublePrecision PR;
    typedef FloatBounds<PR> X;
    PR pr;

    Vector<X> cx(midpoint(domx), pr);
    X ct(domt.lower_bound(), pr);
    Vector<X> ca(midpoint(doma), pr);
    Vector<Differential<X>> cdf = is_autonomous ? f.differential(join(cx, ca), deg) : f.differential(join(cx, ct, ca), deg);
    Vector<Differential<X>> cdphi = is_autonomous ? differential_flow(cdf, cx, ca) : differential_flow(cdf, cx, ct, ca);

    // Use the centre series only to propose a bounding box. Recompute that
    // proposal at every smaller step: an unvalidated range must not be reused
    // as though it already certified a larger flow.
    StepSizeType hprev = h * 1.5_dy;
    for (;;) {
        domt = ExactIntervalType(0, h);
        const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
        FlowStepModelType proposal = self_bounding_series_proposal(chart, cdphi, swp);
        UpperBoxType bndbx = proposal.range();
        FlowStepModelType phi = series_flow_step(f, domx, domt, doma, bndbx, cdphi, deg, swp);
        // Certify the range of this model, not a range saved before the
        // latest recomputation. Accuracy alone cannot certify existence.
        if (refines(phi.range(), bndbx) && definitely(phi.error() < max_err)) {
            return phi;
        }
        StepSizeType hnew = hlf(hprev);
        hprev = h;
        h = hnew;
    }
}

OutputStream& TaylorSeriesBounderIntegrator::_write(OutputStream& os) const {
    os << "TaylorSeriesBounderIntegrator"
       << "( function_factory = " << this->function_factory()
       << ", step_maximum_error = " << this->step_maximum_error()
       << ", sweeper = " << this->sweeper()
       << ", order = " << this->order()
       << " )";
    return os;
}

} // namespace Ariadne
