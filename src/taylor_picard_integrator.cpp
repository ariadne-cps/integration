/***************************************************************************
 *            integrator.cpp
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

/** @file src/taylor_picard_integrator.cpp
 *  @brief Taylor Picard implementation and native producer.
 */

#include "integration/taylor_picard_integrator.hpp"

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
#include "picard_flow_evidence.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"

namespace Ariadne {

using namespace IntegrationDetail;
using FlowStepTaylorModelType = ValidatedVectorMultivariateTaylorFunctionModelDP;

inline ExactDouble operator*(ExactDouble, TwoExp);
inline ExactDouble operator/(ExactDouble, TwoExp);

namespace {

//! \brief Native Picard iteration selection, not final step acceptance.
//! \details Test the PREVIOUS enclosure and still perform the next update.
//! The strict comparison is distinct from the final non-strict budget.
bool taylor_picard_stop_after_update(const FlowStepModelType& previous,
    DegreeType iteration, DegreeType minimum_order, const ExactDouble& tolerance) {
    return iteration >= minimum_order && definitely(previous.error() < tolerance);
}

} // namespace

TaylorPicardIntegrator::TaylorPicardIntegrator(StepMaximumError err)
    : TaylorPicardIntegrator(err, ThresholdSweeper<FloatDP>(DP(), err.value() / 8), DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(0), MaximumTemporalOrder(12)) {}

TaylorPicardIntegrator::TaylorPicardIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                               MinimumTemporalOrder minto, MaximumTemporalOrder maxto)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(cast_exact(err.value())), _sweeper(sweeper), _minimum_temporal_order(minto), _maximum_temporal_order(maxto) {}

FlowStepModelType
    TaylorPicardIntegrator::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const StepSizeType& h, const UpperBoxType& bx) const {
    ARIADNE_PRECONDITION(vf.result_size() == dx.dimension());
    ARIADNE_PRECONDITION(vf.argument_size() == dx.dimension());
    ARIADNE_PRECONDITION(bx.dimension() == dx.dimension());
    return this->_flow_step(vf, dx, IntervalDomainType(0, h), BoxDomainType(0u), bx);
}

FlowStepModelType
    TaylorPicardIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& D, const Interval<StepSizeType>& T, const ExactBoxType& A, const UpperBoxType& B) const {
    ARIADNE_PRECONDITION(f.result_size() == D.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == D.dimension() + T.dimension() + A.dimension());
    ARIADNE_PRECONDITION(B.dimension() == D.dimension());
    return this->_flow_step(f, D, IntervalDomainType(T), A, B);
}

FlowStepModelType
    TaylorPicardIntegrator::_flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& D, const ExactIntervalType& T, const ExactBoxType& A, const UpperBoxType& B) const {
    LOGGING_SCOPE_CREATE;
    LOGGING_PRINTLN("f=" << f);
    LOGGING_PRINTLN("D=" << D << " T=" << T << ", A=" << A << ", B=" << B);

    const bool is_autonomous = (f.argument_size() == D.dimension() + A.dimension());

    const SizeType nx = D.size();
    const SizeType na = A.size();

    Range tarng = is_autonomous ? Range(nx + 1u, nx + 1u + na) : Range(nx, nx + 1u + na);

    StepSizeType t = static_cast<StepSizeType>(T.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(T.upper_bound()) - t;

    // Time interval centred on initial time, which will make the antiderivative more efficient
    ExactIntervalType wT(t - h, t + h);
    // Interval construction converts both dyadic endpoints exactly, so med(wT)==t.

    ExactBoxType dom = join(D, T, A);
    ExactBoxType wdom = join(D, wT, A);
    const UpperBoxType& bx = B;
    LOGGING_PRINTLN_AT(2, "dom=" << dom << ", wdom=" << wdom);

    FlowStepModelType phi0 = this->function_factory().create_projection(wdom, range(0, nx));
    LOGGING_PRINTLN_AT(1, "phi0=" << phi0);
    FlowStepModelType phi = this->function_factory().create_constants(wdom, cast_singleton(bx));
    FlowStepModelType ta = this->function_factory().create_projection(wdom, tarng);

    LOGGING_PRINTLN_AT(1, "phi=" << phi);
    FlowStepModelType fphi = compose(f, join(phi0, ta));
    for (DegreeType k = 0; k != this->_maximum_temporal_order; ++k) {
        const bool stop_after_update = taylor_picard_stop_after_update(
            phi, k, this->_minimum_temporal_order, this->step_maximum_error());
        try {
            fphi = compose(f, join(std::move(phi), ta));
            LOGGING_PRINTLN_AT(2, "fphi=" << fphi);
        } catch (...) {
            ARIADNE_THROW(FlowTimeStepException, "TaylorPicardIntegrator::flow_step", "Could not evaluate f=" << f << " over model join(phi,t,a) with phi=" << phi)
        }
        // NOTE: In principle safer to use antiderivative(fphi,nx,t) here,
        // but since t is the midpoint of wdom, the (standard) antiderivative works
        // TODO: Change based antiderivative to be efficient when t is midpoint of domain
        phi = antiderivative(fphi, nx) + phi0;
        LOGGING_PRINTLN_AT(2, "phi=" << phi);
        if (stop_after_update) {
            break;
        }
    }
    if (possibly(phi.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException, "TaylorPicardIntegrator::flow_step", "Integration of " << f << " starting in " << D << " over time interval " << T << " of length " << h << " has error " << phi.error() << " after " << this->_maximum_temporal_order << " iterations, which exceeds step maximum error " << this->step_maximum_error())
    }

    return restriction(phi, dom);
}

OutputStream& TaylorPicardIntegrator::_write(OutputStream& os) const {
    os << "TaylorPicardIntegrator"
       << ", function_factory = " << this->function_factory()
       << ", step_maximum_error = " << this->step_maximum_error()
       << ", sweeper = " << this->sweeper()
       << ", minimum_temporal_order = " << this->minimum_temporal_order()
       << ", maximum_temporal_order = " << this->maximum_temporal_order()
       << " )";
    return os;
}

DegreeType TaylorPicardIntegrator::minimum_temporal_order() const { return this->_minimum_temporal_order; }

Void TaylorPicardIntegrator::set_minimum_temporal_order(Nat m) {
    ARIADNE_PRECONDITION(m <= std::numeric_limits<DegreeType>::max());
    this->_minimum_temporal_order = static_cast<DegreeType>(m);
}

DegreeType TaylorPicardIntegrator::maximum_temporal_order() const { return this->_maximum_temporal_order; }

Void TaylorPicardIntegrator::set_maximum_temporal_order(Nat m) {
    ARIADNE_PRECONDITION(m <= std::numeric_limits<DegreeType>::max());
    this->_maximum_temporal_order = static_cast<DegreeType>(m);
}

const Sweeper<FloatDP>& TaylorPicardIntegrator::sweeper() const { return this->_sweeper; }

ExactDouble TaylorPicardIntegrator::step_maximum_error() const { return this->_step_maximum_error; }

Void TaylorPicardIntegrator::set_step_maximum_error(ApproximateDouble e) { _step_maximum_error = cast_exact(e); }

TaylorPicardIntegrator* TaylorPicardIntegrator::clone() const { return new TaylorPicardIntegrator(*this); }

std::optional<LocalAccuracySettings> TaylorPicardIntegrator::_local_accuracy_settings() const {
    return LocalAccuracySettings{_step_maximum_error, _sweeper};
}

Void TaylorPicardIntegrator::_apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                                                   const std::optional<Sweeper<FloatDP>>& sweeper) {
    if (tolerance) {
        _step_maximum_error = *tolerance;
    }
    if (sweeper) {
        _sweeper = *sweeper;
        this->_set_native_taylor_factory(_sweeper);
    }
}

namespace {

//! \brief One global Picard update and its validated arithmetic defect.
//! \details defect encloses x + integral f(P_k) - P_{k+1}.
using PicardUpdateEvidence = IntegrationDetail::TypedPicardUpdateEvidence<FlowStepTaylorModelType>;
using TaylorPicardStepCandidate = IntegrationDetail::TypedTaylorPicardStepCandidate<FlowStepTaylorModelType>;
//! \brief A certified solution box and finite Picard induction radii.
using TaylorPicardLeafEvidence = IntegrationDetail::TypedTaylorPicardLeafEvidence<FlowStepTaylorModelType>;

// The DP chart is the function domain, not the numerical proof rectangle.
// Both precisions share Picard's seed, acceptance and finite induction;
// only the existing bounder capability adapter differs during migration.
template<class Model>
std::optional<typename Model::RangeType> picard_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation,
    typename Model::PrecisionType precision, const ExactBoxType* observed_parameters = nullptr,
    const typename Model::RangeType* native_states = nullptr,
    const typename Model::RangeType* native_parameters = nullptr) {
    using RangeBox = typename Model::RangeType;
    if constexpr (std::is_same_v<IntegrationDetail::PicardRaw<Model>, FloatDP>) {
        const auto proof = IntegrationDetail::try_native_solution_bound(bounder, field, chart, observation);
        if (!proof) return std::nullopt;
        return RangeBox(*proof, precision);
    } else {
        const RangeBox initial = native_states ? *native_states : RangeBox(UpperBoxType(observation), precision);
        const RangeBox parameters = native_parameters ? *native_parameters :
            RangeBox(UpperBoxType(observed_parameters ? *observed_parameters : chart.parameters), precision);
        const auto proof = IntegrationDetail::try_native_solution_bound(bounder, field, chart,
            cast_singleton(initial), cast_singleton(parameters), precision);
        if (!proof) return std::nullopt;
        using Interval = typename RangeBox::IntervalType;
        RangeBox result(proof->size(), Interval(0, 0, precision));
        for (SizeType i = 0u; i != proof->size(); ++i)
            result[i] = Interval((*proof)[i].lower(), (*proof)[i].upper());
        return result;
    }
}

template<class Model = FlowStepTaylorModelType>
IntegrationDetail::TypedTaylorPicardStepCandidate<Model> prepare_taylor_picard_candidate(
    const TaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping,
    const IntegrationDetail::SeriesFlowChart& chart,
    const std::optional<IntegrationDetail::PicardRaw<Model>>& limit = std::nullopt) {
    const SizeType n = chart.initial.dimension();
    const auto h = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    const auto start = StepSizeType(chart.time.lower_bound());
    const auto wide_domain = product(chart.initial, ExactIntervalType(start - h, start + h), chart.parameters);
    const auto& factory = solver.function_factory();
    const FlowStepModelType phi0 = factory.create_projection(wide_domain, range(0u, n));
    const FlowStepModelType ta = factory.create_projection(wide_domain, picard_argument_suffix(field, chart));
    check_picard_precision<Model>(mapping, phi0, limit);
    using RangeBox = typename Model::RangeType;
    const auto precision = native_picard_model<Model>(phi0).precision();
    auto global_bound = picard_solution_bound<Model>(solver.bounder(), field, chart, chart.initial, precision);
    // An uncertified seed is proposal data only, not a solution enclosure.
    const auto supplied_seed = picard_supplied_seed<Model>(chart, precision);
    const RangeBox seed = supplied_seed ? *supplied_seed
        : (global_bound ? *global_bound : RangeBox(UpperBoxType(chart.initial), precision));
    FlowStepModelType phi = factory.create_constants(wide_domain, Vector<ValidatedNumber>(cast_singleton(seed)));
    auto point = series_point_reference(native_picard_model<Model>(phi));
    std::vector<IntegrationDetail::TypedPicardUpdateEvidence<Model>> updates;
    updates.reserve(solver.maximum_temporal_order());
    for (DegreeType k = 0u; k != solver.maximum_temporal_order(); ++k) {
        // Preserve the original native selection metric on the symmetric
        // chart. An uncertified seed cannot justify early termination.
        const bool stop_after_update = global_bound && [&]() {
            const auto& native = native_picard_model<Model>(phi);
            const auto tolerance = limit ? *limit :
                IntegrationDetail::PicardRaw<Model>(solver.step_maximum_error(), native.precision());
            return picard_order_budget_met(picard_component_radii(native), tolerance,
                k, solver.minimum_temporal_order());
        }();
        // Original global validated recurrence, factory and sweeper.
        FlowStepModelType fphi = compose(field, join(phi, ta));
        phi = antiderivative(fphi, n) + phi0;
        auto next = series_point_reference(native_picard_model<Model>(phi));
        // Retain arithmetic and swept terms in the point-update difference.
        const auto point_field = ta.result_size() == 0u ? compose(field, point)
            : compose(field, join(point, native_picard_model<Model>(ta)));
        const auto point_update = antiderivative(point_field, n) + native_picard_model<Model>(phi0);
        auto defect = point_update - next;
        updates.push_back({std::move(point), std::move(defect)});
        point = std::move(next);
        if (stop_after_update) break;
    }
    std::optional<std::vector<IntegrationDetail::PicardRaw<Model>>> global_errors;
    if (global_bound) {
        auto errors = picard_component_radii(native_picard_model<Model>(phi));
        bool finite = true;
        for (const auto& radius : errors)
            if (!is_finite(radius)) finite = false;
        if (finite) global_errors = std::move(errors);
    }
    return {h, field, mapping, chart, std::move(global_bound),
        std::move(updates), std::move(point), std::move(global_errors)};
}

//! \brief Finite Picard enclosure propagation on one observed state image.
//! \details Given a certified solution box B, inductively bound the error
//! of the SAME global iterates: e_{k+1,i} <= d_{k,i} + h sum_j L_{k,ij} e_{k,j}.
//! L bounds the Jacobian on the hull of B and P_k's observed range.
//! No contraction assumption, residual theorem or local flow recurrence.
template<class Model>
std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<Model>> evaluate_taylor_picard_observation(
    const BounderInterface& bounder,
    const IntegrationDetail::TypedTaylorPicardStepCandidate<Model>& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters,
    const typename Model::RangeType* native_parameters = nullptr,
    const typename Model::RangeType* native_states = nullptr) {
    using namespace IntegrationDetail;
    using Raw = PicardRaw<Model>;
    using RangeBox = typename Model::RangeType;
    using Bounds = typename Model::ValidatedNumericType;
    const auto precision = candidate.point.precision();
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Picard observation outside the reference chart");
    // A native observation may be strictly smaller than its enclosing DP
    // function chart, even when that chart equals the global chart.
    const bool use_global = native_states == nullptr && native_parameters == nullptr &&
        (observed_parameters == nullptr || definitely(*observed_parameters == chart.parameters)) &&
        definitely(observation == chart.initial);
    auto bound = use_global ? candidate.global_bound :
        picard_solution_bound<Model>(bounder, candidate.field, chart, observation, precision,
            observed_parameters, native_states, native_parameters);
    if (!bound) bound = candidate.global_bound;
    if (!bound || candidate.updates.empty()) return std::nullopt;
    const RangeBox initial = native_states ? *native_states : RangeBox(UpperBoxType(observation), precision);
    if (bound->dimension() != initial.dimension()) return std::nullopt;
    for (SizeType i = 0u; i != initial.dimension(); ++i) {
        if (!picard_observation_interval_valid((*bound)[i], precision) ||
            !picard_observation_interval_valid(initial[i], precision))
            return std::nullopt;
        const auto lower = (*bound)[i].lower_bound().raw(), upper = (*bound)[i].upper_bound().raw();
        if (!(lower <= initial[i].lower_bound().raw()) || !(initial[i].upper_bound().raw() <= upper))
            return std::nullopt;
    }
    const auto tube = product(observation, chart.time,
        observed_parameters ? *observed_parameters : chart.parameters);
    const SizeType n = chart.initial.dimension();
    const Raw H = Bounds(candidate.duration, precision).upper_raw();
    const Raw zero(0u, precision);
    if (!(H > zero) || !is_finite(H)) return std::nullopt;
    const RangeBox& native_bound = *bound;
    if (candidate.updates.front().previous.precision() != precision)
        throw std::invalid_argument("Incompatible native Picard initial point precision");
    const RangeBox initial_point(candidate.updates.front().previous.range(tube, BoundingMethod::Bernstein, 0u));
    if (initial_point.dimension() != n)
        throw std::invalid_argument("Incompatible native Picard initial point dimension");
    std::vector<Raw> errors(n, zero);
    for (SizeType i = 0u; i != n; ++i) {
        if (!picard_observation_interval_valid(initial_point[i], precision)) return std::nullopt;
        errors[i] = mag(native_bound[i] - initial_point[i]).raw();
        if (!is_finite(errors[i])) return std::nullopt;
    }
    for (const auto& update : candidate.updates) {
        auto next = picard_propagate(candidate.field, update, tube, native_bound, H, errors, native_parameters);
        if (!next) return std::nullopt;
        errors = std::move(*next);
    }
    if (candidate.global_errors) {
        if (candidate.global_errors->size() != n)
            throw std::invalid_argument("Incompatible native Picard global error dimension");
        for (SizeType i = 0u; i != n; ++i) {
            const auto& radius = (*candidate.global_errors)[i];
            if (radius.precision() != precision || !is_finite(radius) || radius < zero)
                throw std::invalid_argument("Invalid native Picard global error radius");
            errors[i] = min(errors[i], radius);
        }
    }
    return TypedTaylorPicardLeafEvidence<Model>{native_bound, std::move(errors)};
}

std::optional<TaylorPicardLeafEvidence> evaluate_taylor_picard_leaf(
    const BounderInterface& bounder, const TaylorPicardStepCandidate& candidate,
    const ExactBoxType& leaf, const ExactBoxType* observed_parameters) {
    const auto observation = IntegrationDetail::carried_argument_observation(
        candidate.mapping, candidate.mapping.domain(), leaf);
    return evaluate_taylor_picard_observation(bounder, candidate, observation, observed_parameters);
}

} // namespace

IntegrationDetail::MPTaylorPicardStepCandidate IntegrationDetail::prepare_mp_taylor_picard_candidate(
    const TaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit) {
    if (!valid_picard_chart(field, chart) || solver.maximum_temporal_order() == 0u)
        throw std::invalid_argument("Invalid MP Taylor Picard proposal chart or order");
    return prepare_taylor_picard_candidate<ValidatedVectorMultivariateTaylorFunctionModelMP>(
        solver, field, mapping, chart, limit);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_taylor_picard_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters) {
    return evaluate_taylor_picard_observation(bounder, candidate, observation, observed_parameters);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_taylor_picard_native_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto precision = candidate.point.precision();
    const auto initial = enclosing_function_chart(states, candidate.reference_chart.initial, precision);
    const auto parameter_chart = enclosing_function_chart(parameters, candidate.reference_chart.parameters, precision);
    return evaluate_taylor_picard_observation(bounder, candidate, initial, &parameter_chart, &parameters, &states);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
IntegrationDetail::make_mp_picard_producer(const TaylorPicardIntegrator& solver, const FloatMP& limit) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
    if (!is_finite(limit) || !(limit > FloatMP(0u, limit.precision())))
        throw std::invalid_argument("Native MP Picard requires a finite positive tolerance");
    const auto prepare = [&solver, limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<TypedNativeProposalFeedback<FloatMP>>&) -> std::optional<MPTaylorPicardStepCandidate> {
        return prepare_mp_taylor_picard_candidate(solver, field, mapping, chart, limit);
    };
    const auto evaluate = [&solver](const MPTaylorPicardStepCandidate& candidate,
        const Model::RangeType& states, const Model::RangeType& parameters) {
        return evaluate_mp_taylor_picard_native_observation(solver.bounder(), candidate, states, parameters);
    };
    return make_ordinary_additive_producer<MPTaylorPicardStepCandidate, TypedTaylorPicardLeafEvidence<Model>, FloatMP>(
        limit, prepare, evaluate, 1u, false, true, &solver.function_factory());
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
TaylorPicardIntegrator::_mp_numerical_producer(const FloatMP& native_limit) const {
    return IntegrationDetail::make_mp_picard_producer(*this, native_limit);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorPicardIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    // A positive iteration budget is required by the retained induction.
    // The native early-stop rule selects the single global proposal; only
    // common Accept may publish it or refine the covering/retry duration.
    if (this->maximum_temporal_order() == 0u) {
        throw std::invalid_argument("Taylor Picard producer requires a positive maximum iteration count");
    }
    const auto prepare = [this](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<TaylorPicardStepCandidate> {
        if (!valid_picard_chart(field, chart))
            throw std::invalid_argument("Invalid Taylor Picard field dimension");
        return prepare_taylor_picard_candidate(*this, field, mapping, chart);
    };
    const auto evaluate = [this](const TaylorPicardStepCandidate& candidate, const ExactBoxType& leaf,
        const ExactBoxType* observed_parameters) {
        return evaluate_taylor_picard_leaf(this->bounder(), candidate, leaf, observed_parameters);
    };
    return make_ordinary_additive_producer<TaylorPicardStepCandidate, TaylorPicardLeafEvidence>(
        FloatDP(this->step_maximum_error(), dp), prepare, evaluate, 1u, false, true);
}

} // namespace Ariadne
