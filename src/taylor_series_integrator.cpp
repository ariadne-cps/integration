/***************************************************************************
 *            taylor_series_integrator.cpp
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

/** @file src/taylor_series_integrator.cpp
 *  @brief Classical Taylor series integration and native producer.
 */

#include "integration/taylor_series_integrator.hpp"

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

TaylorSeriesIntegrator::TaylorSeriesIntegrator(const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order ord)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(0), _has_step_maximum_error(false), _sweeper(sweeper), _order(ord) {}

TaylorSeriesIntegrator::TaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order ord)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(cast_exact(err.value())), _has_step_maximum_error(true), _sweeper(sweeper), _order(ord) {}

TaylorSeriesIntegrator::TaylorSeriesIntegrator(StepMaximumError err, Order ord)
    : TaylorSeriesIntegrator(err, ThresholdSweeper<FloatDP>(DP(), err.value() * IntegrationDetail::SERIES_SWEEP_THRESHOLD_RATIO), DEFAULT_LIPSCHITZ_TOLERANCE, ord) {}

DegreeType TaylorSeriesIntegrator::order() const { return this->_order; }

Void TaylorSeriesIntegrator::set_order(DegreeType n) { this->_order = n; }

Bool TaylorSeriesIntegrator::has_step_maximum_error() const { return this->_has_step_maximum_error; }

ExactDouble TaylorSeriesIntegrator::step_maximum_error() const {
    /** @brief Construct the integration object. */
    ARIADNE_PRECONDITION(this->has_step_maximum_error());
    return this->_step_maximum_error;
}

Void TaylorSeriesIntegrator::set_step_maximum_error(ApproximateDouble e) {
    this->_step_maximum_error = cast_exact(e);
    this->_has_step_maximum_error = true;
}

const Sweeper<FloatDP>& TaylorSeriesIntegrator::sweeper() const { return this->_sweeper; }

Void TaylorSeriesIntegrator::set_sweeper(const Sweeper<FloatDP>& sweeper) {
    _sweeper = sweeper;
    this->_set_native_taylor_factory(_sweeper);
}

TaylorSeriesIntegrator* TaylorSeriesIntegrator::clone() const { return new TaylorSeriesIntegrator(*this); }

std::optional<LocalAccuracySettings> TaylorSeriesIntegrator::_local_accuracy_settings() const {
    return LocalAccuracySettings{_has_step_maximum_error ? std::optional<ExactDouble>(_step_maximum_error) : std::nullopt, _sweeper};
}

Void TaylorSeriesIntegrator::_apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                                                   const std::optional<Sweeper<FloatDP>>& sweeper) {
    if (tolerance) {
        _step_maximum_error = *tolerance;
        _has_step_maximum_error = true;
    }
    if (sweeper) {
        _sweeper = *sweeper;
        this->_set_native_taylor_factory(_sweeper);
    }
}

// Solve \f$\dt{\phi}(x,t,a)=f(\phi(x,t),t,a)\f$ for x in domx, t in domt, and a in doma, assuming x remains in bndx.
FlowStepModelType
    series_flow_step(const ValidatedVectorMultivariateFunction& f,
                     const ExactBoxType& domx,
                     const ExactIntervalType& domt,
                     const ExactBoxType& doma,
                     const UpperBoxType& bndbx,
                     DegreeType deg,
                     Sweeper<FloatDP> swp) {
    ARIADNE_PRECONDITION(f.result_size() == domx.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == domx.dimension() + doma.dimension() || f.argument_size() == domx.dimension() + domt.dimension() + doma.dimension());
    ARIADNE_PRECONDITION(bndbx.dimension() == domx.dimension());
    const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
    const auto centre = IntegrationDetail::classical_series_centre_derivatives(f, chart, deg);
    const auto ranges = IntegrationDetail::classical_series_range_derivatives(f, chart, bndbx, deg);
    return IntegrationDetail::assemble_classical_series(chart, centre, ranges, swp);
}

FlowStepModelType
    TaylorSeriesIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx, const StepSizeType& h, const UpperBoxType& bndx) const {
    Interval<StepSizeType> domt(0, h);
    ExactBoxType doma;

    return this->flow_step(f, domx, domt, doma, bndx);
}

FlowStepModelType
    TaylorSeriesIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx, const Interval<StepSizeType>& rngt, const ExactBoxType& doma, const UpperBoxType& bndx) const {
    ExactIntervalType domt(rngt);
    FlowStepModelType tphi = Ariadne::series_flow_step(f, domx, domt, doma, bndx, this->order(), this->sweeper());
    if (this->has_step_maximum_error() && possibly(tphi.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException, "TaylorSeriesIntegrator::flow_step",
                      "Integration of " << f << " over " << domx << " for time interval " << domt
                                        << " has error " << tphi.error()
                                        << ", which exceeds maximum single-step error " << this->step_maximum_error())
    }
    return tphi;
}

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorSeriesIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    const auto limit = this->has_step_maximum_error()
        ? std::optional<FloatDP>(FloatDP(this->step_maximum_error(), dp)) : std::nullopt;
    const auto prepare = [this, limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<ClassicalSeriesStepCandidate> {
        return prepare_classical_series_candidate(this->bounder(), field, mapping,
            chart, this->order(), this->sweeper(), limit);
    };
    const auto evaluate = [this](const ClassicalSeriesStepCandidate& candidate, const CarriedStateObservation& observation,
        const ExactBoxType* observed_parameters) {
        return evaluate_classical_series_leaf(this->bounder(), candidate, observation, observed_parameters);
    };
    return make_ordinary_additive_producer<ClassicalSeriesStepCandidate, ClassicalSeriesLeafEvidence, FloatDP, true>(
        limit, prepare, evaluate, 1u, false, true);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
TaylorSeriesIntegrator::_mp_numerical_producer(const FloatMP& native_limit) const {
    using namespace IntegrationDetail;
    using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelMP;
    if (!is_finite(native_limit) || !(native_limit > FloatMP(0u, native_limit.precision())))
        throw std::invalid_argument("Native MP Taylor SERIES requires a finite positive tolerance");
    const auto prepare = [this, native_limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<TypedNativeProposalFeedback<FloatMP>>&)
        -> std::optional<MPClassicalSeriesStepCandidate> {
        const auto projection = this->function_factory().create_projection(chart.initial, range(0u, chart.initial.dimension()));
        const auto& native = native_picard_model<NativePatch>(projection);
        if (native.precision() != native_limit.precision())
            throw std::invalid_argument("Native MP SERIES factory and tolerance precision differ");
        return prepare_classical_series_candidate(this->bounder(), field, mapping,
            chart, this->order(), native.properties(), native_limit);
    };
    const auto evaluate = [this](const MPClassicalSeriesStepCandidate& candidate,
        const NativePatch::RangeType& states, const NativePatch::RangeType& parameters) {
        return evaluate_classical_series_leaf(this->bounder(), candidate, states, parameters);
    };
    return make_ordinary_additive_producer<MPClassicalSeriesStepCandidate,
        TypedClassicalSeriesLeafEvidence<FloatMP>, FloatMP>(native_limit, prepare, evaluate,
            1u, false, true, &this->function_factory());
}

OutputStream& TaylorSeriesIntegrator::_write(OutputStream& os) const {
    os << "TaylorSeriesIntegrator"
       << "( function_factory = " << this->function_factory();
    if (this->has_step_maximum_error()) {
        os << ", step_maximum_error = " << this->step_maximum_error();
    }
    os << ", sweeper = " << this->sweeper()
       << ", order = " << this->order()
       << " )";
    return os;
}

} // namespace Ariadne
