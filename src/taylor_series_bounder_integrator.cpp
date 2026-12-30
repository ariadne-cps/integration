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
#include "series_flow_evidence.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "native_flow_chart.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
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

template<class NativeScalar>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<NativeScalar>> make_self_bounding_series_producer(
    const TaylorSeriesBounderIntegrator& solver, const NativeScalar& limit) {
    using namespace IntegrationDetail;
    using NativePatch = ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar>;
    using Candidate = TypedSelfBoundingSeriesCandidate<NativeScalar>;
    using Evidence = TypedClassicalSeriesLeafEvidence<NativeScalar>;
    using Feedback = TypedNativeProposalFeedback<NativeScalar>;
    if (!is_finite(limit) || !(limit > NativeScalar(0u, limit.precision())))
        throw std::invalid_argument("Self-bounding SERIES requires a finite positive tolerance");
    const auto prepare = [&solver, limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<Feedback>&) -> std::optional<Candidate> {
        const auto sweeper = [&]() {
            if constexpr (std::is_same_v<NativeScalar, FloatDP>) {
                return solver.sweeper();
            } else {
                const auto projection = solver.function_factory().create_projection(chart.initial, range(0u, chart.initial.dimension()));
                const auto& native = native_picard_model<NativePatch>(projection);
                if (native.precision() != limit.precision())
                    throw std::invalid_argument("Native MP self-bounding SERIES factory and tolerance precision differ");
                return native.properties();
            }
        }();
        return prepare_self_bounding_series_candidate(field, mapping, chart, solver.order(), sweeper);
    };
    const auto evaluate = [](const Candidate& candidate, const auto& observation, const auto& parameters) {
        return evaluate_self_bounding_series_leaf(candidate, observation, parameters);
    };
    const ValidatedFunctionPatchFactory* factory = nullptr;
    if constexpr (!std::is_same_v<NativeScalar, FloatDP>) factory = &solver.function_factory();
    return make_ordinary_additive_producer<Candidate, Evidence, NativeScalar>(
        limit, prepare, evaluate, 1u, true, true, factory);
}

} // namespace

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorSeriesBounderIntegrator::_numerical_producer() const {
    return make_self_bounding_series_producer(*this, FloatDP(this->step_maximum_error(), dp));
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
TaylorSeriesBounderIntegrator::_mp_numerical_producer(const FloatMP& native_limit) const {
    return make_self_bounding_series_producer(*this, native_limit);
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
    const StepSizeType minimum = min(h, StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()));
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
        const StepSizeType hnew = hlf(hprev);
        if (!(hnew > StepSizeType(0u)) || !(hnew < h) || hnew < minimum) {
            throw FlowTimeStepException("Self-bounding Taylor series could not certify a step above the minimum duration");
        }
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
