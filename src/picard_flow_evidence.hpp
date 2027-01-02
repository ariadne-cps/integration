/***************************************************************************
 *            src/picard_flow_evidence.hpp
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

/** @file src/picard_flow_evidence.hpp
 *  @brief Retained global Picard proposals in their native Taylor arithmetic.
 */
#ifndef ARIADNE_PICARD_FLOW_EVIDENCE_HPP
#define ARIADNE_PICARD_FLOW_EVIDENCE_HPP

#include <chrono>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
#include "affine_step_profile.hpp"
#include "algebra/differential.hpp"
#include "integration/taylor_picard_integrator.hpp"
#include "integration/graded_taylor_picard_integrator.hpp"
#include "native_flow_chart.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Temporary measurement of actual primary recurrence evaluations.
struct PicardRefinementMeasurement {
    SizeType evaluations = 0u, refinement_evaluations = 0u, unchanged_points = 0u, skipped_fixed_images = 0u;
    double field_us = 0.0, refinement_field_us = 0.0, unchanged_field_us = 0.0;
    inline static thread_local PicardRefinementMeasurement* active = nullptr;
    PicardRefinementMeasurement() : previous(active) { active = this; }
    ~PicardRefinementMeasurement() { active = previous; }
    PicardRefinementMeasurement(const PicardRefinementMeasurement&) = delete;
    PicardRefinementMeasurement& operator=(const PicardRefinementMeasurement&) = delete;
  private:
    PicardRefinementMeasurement* previous;
};


template<class Model>
using PicardRaw = RawFloat<typename Model::PrecisionType>;

//! \brief Read the exact stored component radii without a type-erased budget view.
template<class Model>
std::vector<PicardRaw<Model>> picard_component_radii(const Model& model) {
    std::vector<PicardRaw<Model>> radii;
    radii.reserve(model.result_size());
    for (SizeType i = 0u; i != model.result_size(); ++i)
        radii.push_back(model.model(i).error().raw());
    return radii;
}

//! \brief Supplied proposal seed at the model's actual precision.
//! \details Both Picard variants consume the same native enclosure adapter.
template<class Model>
std::optional<typename Model::RangeType> picard_supplied_seed(
    const SeriesFlowChart& chart, typename Model::PrecisionType precision) {
    using RangeBox = typename Model::RangeType;
    if constexpr (std::is_same_v<PicardRaw<Model>, FloatMP>) {
        const auto supplied = native_mp_supplied_flow_tube(chart, precision);
        if (!supplied) return std::nullopt;
        using Interval = typename RangeBox::IntervalType;
        RangeBox result(supplied->size(), Interval(0, 0, precision));
        for (SizeType i = 0u; i != supplied->size(); ++i)
            result[i] = Interval((*supplied)[i].lower(), (*supplied)[i].upper());
        return result;
    } else {
        if (chart.supplied_mp_bound)
            throw std::invalid_argument("Native MP supplied tube requires MP proposal");
        if (!chart.supplied_bound) return std::nullopt;
        return RangeBox(*chart.supplied_bound, precision);
    }
}

//! \brief Validate a represented outer interval before native proof arithmetic.
//! \details Precision mismatches are contract errors; invalid numerical
//! enclosures are inconclusive. The same check is used by both Picard methods.
template<class Interval, class Precision>
bool picard_observation_interval_valid(const Interval& interval, Precision precision) {
    const auto lower = interval.lower_bound().raw(), upper = interval.upper_bound().raw();
    if (lower.precision() != precision || upper.precision() != precision)
        throw std::invalid_argument("Incompatible native Picard observation precision");
    return is_finite(lower) && is_finite(upper) && lower <= upper;
}

//! \brief Strict early-order selection on the previous enclosure, not acceptance.
//! \details The update must still be performed. A nonfinite radius cannot
//! justify stopping; mismatched arithmetic is a programming error.
template<class Raw>
bool picard_order_budget_met(const std::vector<Raw>& radii, const Raw& tolerance,
    DegreeType iteration, DegreeType minimum_order) {
    const auto precision = tolerance.precision();
    const Raw zero(0u, precision);
    if (!is_finite(tolerance) || !(tolerance > zero))
        throw std::invalid_argument("Invalid native Picard order tolerance");
    if (radii.empty()) throw std::logic_error("Missing native Picard radii");
    bool acceptable = iteration >= minimum_order;
    for (const auto& radius : radii) {
        if (radius.precision() != precision || radius < zero)
            throw std::logic_error("Invalid native Picard order radius");
        if (!is_finite(radius) || !(radius < tolerance)) acceptable = false;
    }
    return acceptable;
}

//! \brief Compare relative refinement on stored radii without a rounded quotient.
//! \details The exact dyadic inequality (before-after) >= fraction*before
//! is common to DP and MP. Exact arithmetic here is a decision on represented
//! native radii, not an additional arithmetic precision for the model.
template<class Raw>
bool picard_refinement_improved(const std::vector<Raw>& before,
    const std::vector<Raw>& after, const ExactDouble& fraction) {
    if (before.empty() || before.size() != after.size())
        throw std::logic_error("Incompatible Picard refinement radii");
    const auto precision = before.front().precision();
    const Raw zero(0u, precision);
    const Dyadic threshold(fraction);
    bool improved = false;
    for (SizeType i = 0u; i != before.size(); ++i) {
        if (before[i].precision() != precision || after[i].precision() != precision ||
            before[i] < zero || after[i] < zero)
            throw std::logic_error("Invalid native Picard refinement radius");
        if (!is_finite(before[i]) || !is_finite(after[i]) || !(before[i] > zero))
            continue;
        const Dyadic previous(before[i]), next(after[i]);
        if (previous - next >= threshold * previous) improved = true;
    }
    return improved;
}

//! \brief Continue refinement after an actual update, with zero meaning unlimited.
//! \details Iteration zero is the mandatory validation image, followed by at
//! least one refinement. Preserve the cap short circuit before the numeric
//! improvement test. Shared by the primary recurrence and replay experiments.
template<class Raw>
bool picard_refinement_should_continue(const std::vector<Raw>& before,
    const std::vector<Raw>& after, SizeType iteration, SizeType maximum_iterations,
    const ExactDouble& fraction) {
    if (iteration == 0u) return true;
    if (maximum_iterations != 0u && iteration >= maximum_iterations) return false;
    return picard_refinement_improved(before, after, fraction);
}

//! \brief Exact equality of finite stored native models on the same chart.
//! \details Used only to reuse validated numerical evidence for the same
//! represented polynomial and error. Degree, term count and approximate
//! coefficient equality are deliberately insufficient.
template<class Model>
bool same_picard_model(const Model& a, const Model& b) {
    using Raw = PicardRaw<Model>;
    const auto precision = a.precision();
    if (b.precision() != precision || !definitely(a.domain() == b.domain()) ||
        a.result_size() != b.result_size()) return false;
    for (SizeType i = 0u; i != a.result_size(); ++i) {
        const auto& left = a.model(i);
        const auto& right = b.model(i);
        if (left.precision() != precision || right.precision() != precision ||
            !is_finite(left.error().raw()) || !is_finite(right.error().raw()) ||
            !(left.error().raw() == right.error().raw())) return false;
        for (const auto& term : left.expansion()) {
            const Raw coefficient = term.coefficient();
            if (!is_finite(coefficient)) return false;
        }
        for (const auto& term : right.expansion()) {
            const Raw coefficient = term.coefficient();
            if (!is_finite(coefficient)) return false;
        }
        if (!same(left.expansion(), right.expansion())) return false;
    }
    return true;
}

//! \brief Sufficient inclusion of two native Taylor tubes on one identical chart.
//! \details Radii are taken separately from the point models. Equal stored
//! expansions need only a radius comparison; otherwise reuse Function's
//! validated coefficient-difference norm. False is inconclusive, not disjointness.
//! This is an inclusion primitive, not by itself a Picard existence proof.
template<class Model>
bool picard_tube_refines(const Model& inner, const std::vector<PicardRaw<Model>>& inner_radii,
                         const Model& outer, const std::vector<PicardRaw<Model>>& outer_radii) {
    using Raw = PicardRaw<Model>;
    const auto precision = outer.precision();
    if (inner.precision() != precision || !definitely(inner.domain() == outer.domain()) ||
        inner.result_size() != outer.result_size() || inner_radii.size() != inner.result_size() ||
        outer_radii.size() != outer.result_size())
        throw std::invalid_argument("Incompatible native Picard tube inclusion operands");
    const Raw zero(0u, precision);
    if (inner.result_size() == 0u) return false;
    for (SizeType i = 0u; i != inner.result_size(); ++i) {
        const auto& a = inner.model(i);
        const auto& b = outer.model(i);
        const auto& ar = inner_radii[i];
        const auto& br = outer_radii[i];
        if (ar.precision() != precision || br.precision() != precision ||
            a.precision() != precision || b.precision() != precision)
            throw std::invalid_argument("Incompatible native Picard tube inclusion precision");
        if (!is_finite(ar) || !is_finite(br) || ar < zero || br < zero || ar > br ||
            !(a.error().raw() == zero) || !(b.error().raw() == zero))
            return false;
        for (const auto& term : a.expansion()) {
            const Raw coefficient = term.coefficient();
            if (!is_finite(coefficient)) return false;
        }
        for (const auto& term : b.expansion()) {
            const Raw coefficient = term.coefficient();
            if (!is_finite(coefficient)) return false;
        }
        if (same(a.expansion(), b.expansion())) continue;
        auto inner_model = a;
        auto outer_model = b;
        inner_model.set_error(Error<Raw>(ar));
        outer_model.set_error(Error<Raw>(br));
        if (!refines(inner_model, outer_model)) return false;
    }
    return true;
}

template<class Model>
struct TypedPicardUpdateEvidence {
    Model previous;
    Model defect;
};

//! \brief A finite native Picard recurrence with retained pre-uniform evidence.
template<class Model>
struct TypedTaylorPicardStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    std::optional<typename Model::RangeType> global_bound;
    std::vector<TypedPicardUpdateEvidence<Model>> updates;
    Model point;
    // Independent uniform cap, only when the global seed was certified.
    std::optional<std::vector<PicardRaw<Model>>> global_errors;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief The original graded recurrence and its lazily constructed defects.
template<class Model>
struct TypedGradedPicardDefects {
    TypedPicardUpdateEvidence<Model> inclusion;
    std::vector<TypedPicardUpdateEvidence<Model>> updates;
};

//! \brief Transaction-local immutable recurrence, with one shared lazy fallback.
template<class Model>
class TypedGradedPicardRecurrence {
    const ValidatedVectorMultivariateFunction _field;
    const Model _identity;
    const Model _suffix;
    const std::vector<Model> _previous;
    const Model _point;
    const std::optional<Sweeper<PicardRaw<Model>>> _defect_sweeper;
    mutable std::once_flag _once;
    mutable std::optional<TypedGradedPicardDefects<Model>> _defects;

  public:
    //! \brief Retain exact point models; optionally select a certified auxiliary sweeper.
    //! \details The default preserves the unswept production defect. The
    //! experimental policy affects only the auxiliary enclosure, never the
    //! retained points or the primary recurrence.
    TypedGradedPicardRecurrence(const ValidatedVectorMultivariateFunction& field,
        Model identity, Model suffix, std::vector<Model> previous, Model point,
        std::optional<Sweeper<PicardRaw<Model>>> defect_sweeper = std::nullopt)
        : _field(field), _identity(std::move(identity)), _suffix(std::move(suffix)),
          _previous(std::move(previous)), _point(std::move(point)),
          _defect_sweeper(std::move(defect_sweeper)) {
        if (_defect_sweeper && _defect_sweeper->precision() != _point.precision())
            throw std::invalid_argument("Incompatible graded Picard defect sweeper precision");
    }
    const std::vector<Model>& previous() const { return _previous; }
    const Model& point() const { return _point; }
    const TypedGradedPicardDefects<Model>& defects() const;
};

template<class Model>
struct TypedGradedPicardStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    std::shared_ptr<const TypedGradedPicardRecurrence<Model>> recurrence;
    std::vector<PicardRaw<Model>> trial_radii;
    const Model& point() const { return recurrence->point(); }
    const std::vector<Model>& previous() const { return recurrence->previous(); }
    const TypedGradedPicardDefects<Model>& defects() const { return recurrence->defects(); }
    // Validated radii of the actual native recurrence, one vector per update.
    std::vector<std::vector<PicardRaw<Model>>> native_update_radii;
    // Input radii of the actual first recurrence image, not a freely
    // adjustable trial for the independent integral-defect certificate.
    std::vector<PicardRaw<Model>> native_trial_radii;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief The certified solution enclosure and radii of the original global point.
template<class Model>
struct TypedTaylorPicardLeafEvidence {
    typename Model::RangeType solution_bound;
    std::vector<PicardRaw<Model>> radii;
};

using MPTaylorPicardStepCandidate = TypedTaylorPicardStepCandidate<ValidatedVectorMultivariateTaylorFunctionModelMP>;
using MPGradedPicardStepCandidate = TypedGradedPicardStepCandidate<ValidatedVectorMultivariateTaylorFunctionModelMP>;
using DPGradedPicardStepCandidate = TypedGradedPicardStepCandidate<ValidatedVectorMultivariateTaylorFunctionModelDP>;

//! \brief Generate MP proposals by the same recurrence used by the DP producer.
//! \details These are retained proposal data, not certified flow maps.
MPTaylorPicardStepCandidate prepare_mp_taylor_picard_candidate(
    const TaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit = std::nullopt);

//! \brief Expose the actual DP graded recurrence at the same internal proposal boundary as MP.
DPGradedPicardStepCandidate prepare_dp_graded_picard_candidate(
    const GradedTaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart);

MPGradedPicardStepCandidate prepare_mp_graded_picard_candidate(
    const GradedTaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit = std::nullopt);

//! \brief Certify the same global finite Picard proposal on an observed rectangle.
//! \details The caller supplies an exact enclosure of the carried initial
//! image; this entry does not infer a new carried geometry or accept a step.
//! The rectangular bounder supplies existence evidence in the selected precision.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_taylor_picard_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters = nullptr);

//! \brief Certify the retained graded Picard trial tube and refinements in MP.
//! \details The caller supplies the exact DP observation geometry. No external
//! existence bounder or new local proposal is used.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_graded_picard_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters = nullptr);

//! \brief Certify MP Picard on a native carried observation, preserving its enclosure.
//! \details Only the Taylor range subdomain uses the enclosing DP chart.
//! The existence proof and Jacobian use native state and parameter evidence.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_taylor_picard_native_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Qualify direct invariant-tube existence on the complete reference chart.
//! \details An inconclusive result does not reject the candidate. The existing
//! defect-based certificate remains available for restricted observations.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelDP>>
evaluate_dp_graded_picard_direct(const DPGradedPicardStepCandidate& candidate);
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_graded_picard_direct(const MPGradedPicardStepCandidate& candidate);

//! \brief Certify the same graded invariant tube on a native observation.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_graded_picard_native_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Internal native producer qualification; solver must outlive the producer.
//! \details Public dispatch and native fresh-evidence completion are not yet enabled.
std::unique_ptr<NumericalProducerInterface<FloatMP>>
make_mp_picard_producer(const TaylorPicardIntegrator& solver, const FloatMP& limit);

std::unique_ptr<NumericalProducerInterface<FloatMP>>
make_mp_picard_producer(const GradedTaylorPicardIntegrator& solver, const FloatMP& limit);

//! \brief Reject inconsistent arithmetic before generating a native proposal.
//! \details The model's actual bit count, not the erased factory's identity,
//! defines the arithmetic. The MP limit is shared by order selection and
//! common acceptance; no legacy DP tolerance is substituted.
template<class Model>
void check_picard_precision(const ValidatedVectorMultivariateFunctionPatch& mapping,
    const ValidatedVectorMultivariateFunctionPatch& projection,
    const std::optional<IntegrationDetail::PicardRaw<Model>>& limit = std::nullopt) {
    const auto precision = native_picard_model<Model>(mapping).precision();
    if (native_picard_model<Model>(projection).precision() != precision)
        throw std::invalid_argument("Picard factory and carried model have different native precision");
    if (limit && (limit->precision() != precision || !is_finite(*limit) ||
                  !(*limit > IntegrationDetail::PicardRaw<Model>(0u, precision))))
        throw std::invalid_argument("Picard tolerance must be positive, finite and match native precision");
}

// The native Picard integral has state arguments followed by the
// optional physical clock and the complete fixed parameter domain.
inline Range picard_argument_suffix(const ValidatedVectorMultivariateFunction& field,
                             const IntegrationDetail::SeriesFlowChart& chart) {
    const SizeType n = chart.initial.dimension(), np = chart.parameters.dimension();
    return range(field.argument_size() == n + np ? n + 1u : n, n + 1u + np);
}

inline bool valid_picard_chart(const ValidatedVectorMultivariateFunction& field,
                        const IntegrationDetail::SeriesFlowChart& chart) {
    const SizeType n = chart.initial.dimension(), np = chart.parameters.dimension();
    return field.result_size() == n &&
        (field.argument_size() == n + np || field.argument_size() == n + 1u + np);
}

//! \brief Exact represented native arguments for the state-hull differential.
//! \details The caller supplies the two state rectangles to be hulled.
template<class Model>
std::optional<Vector<typename Model::ValidatedNumericType>> picard_tube_arguments(
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const typename Model::RangeType& point_range, typename Model::PrecisionType precision,
    const typename Model::RangeType* native_parameters = nullptr) {
    using RangeBox = typename Model::RangeType;
    using Bounds = typename Model::ValidatedNumericType;
    const SizeType n = solution_box.dimension();
    if (point_range.dimension() != n || field.result_size() != n || tube.dimension() <= n ||
        (field.argument_size() != tube.dimension() && field.argument_size() != tube.dimension() - 1u))
        throw std::invalid_argument("Incompatible native Picard differential dimensions");
    const auto valid_interval = [&](const auto& interval) {
        return picard_observation_interval_valid(interval, precision);
    };
    for (SizeType i = 0u; i != n; ++i)
        if (!valid_interval(solution_box[i])) return std::nullopt;
    // Assemble the Jacobian arguments at the selected precision. The generic
    // box hull currently allocates its result at the default precision before
    // assigning the intervals, which can invalidate its UniformArray metadata.
    // Reuse the scalar hull and avoid that intermediate box altogether.
    Vector<Bounds> jacobian_state(n, precision);
    // An upper interval can certify emptiness, but its one-sided predicate
    // cannot certify non-emptiness. Check the represented outer rectangle
    // using its exact stored endpoints; singleton coordinates are admissible.
    for (SizeType i = 0u; i != n; ++i) {
        if (!valid_interval(point_range[i])) return std::nullopt;
        const auto component = hull(solution_box[i], point_range[i]);
        const auto lower = component.lower_bound().raw();
        const auto upper = component.upper_bound().raw();
        if (!is_finite(lower) || !is_finite(upper) || !(lower <= upper))
            return std::nullopt;
        ARIADNE_PRECONDITION(lower.precision() == precision && upper.precision() == precision);
        jacobian_state.set(i, cast_singleton(component));
    }
    // Keep the entire Jacobian evaluation in the model's arithmetic.
    // The exact time/parameter chart is embedded outward at that precision.
    const SizeType suffix_begin = field.argument_size() == tube.dimension() ? n : n + 1u;
    // The suffix is already an exact DP chart. Its DP upper-box view
    // represents the same endpoints; the supported upper-box conversion
    // then embeds those bounds outward at the actual model precision.
    // In particular, never convert the native Jacobian state hull to DP.
    auto suffix = cast_singleton(RangeBox(
        UpperBoxType(ExactBoxType(tube[range(suffix_begin, tube.dimension())])), precision));
    if (native_parameters != nullptr) {
        const SizeType offset = suffix_begin == n ? 1u : 0u;
        if (suffix.size() != offset + native_parameters->dimension())
            throw std::logic_error("Incompatible native Picard parameter evidence");
        for (SizeType j = 0u; j != native_parameters->dimension(); ++j) {
            if (!valid_interval((*native_parameters)[j])) return std::nullopt;
            suffix.set(offset + j, cast_singleton((*native_parameters)[j]));
        }
    }
    return suffix.size() == 0u ? jacobian_state : join(jacobian_state, suffix);
}

//! \brief Evaluate the native differential on already validated arguments.
template<class Bounds>
auto picard_differential_at(const ValidatedVectorMultivariateFunction& field,
    const Vector<Bounds>& values) {
    AffineProfileTimer jacobian_timer(AffineProfileStage::PicardJacobian);
    return field.differential(values, 1u);
}

//! \brief Native field differential over a state hull and the exact slab suffix.
template<class Model>
auto picard_tube_differential(const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const typename Model::RangeType& point_range, typename Model::PrecisionType precision,
    const typename Model::RangeType* native_parameters = nullptr)
    -> std::optional<decltype(field.differential(
        std::declval<const Vector<typename Model::ValidatedNumericType>&>(), 1u))> {
    const auto values = picard_tube_arguments<Model>(field, tube, solution_box, point_range,
        precision, native_parameters);
    if (!values) return std::nullopt;
    return picard_differential_at(field, *values);
}

//! \brief Last native state-Jacobian magnitudes within one leaf observation.
//! \details The field must remain immutable. Match every represented argument
//! endpoint and its precision, including time and native parameter evidence.
//! Different point polynomials may induce exactly the same state hull.
//! No defect, radius or proof is reused through this cache.
template<class Model>
struct TypedPicardJacobianEvidence {
    using Bounds = typename Model::ValidatedNumericType;
    const ValidatedVectorMultivariateFunction* field;
    Vector<Bounds> arguments;
    std::vector<PicardRaw<Model>> derivatives;

    bool matches(const ValidatedVectorMultivariateFunction& candidate_field,
        const Vector<Bounds>& candidate_arguments) const {
        if (field != &candidate_field || arguments.size() != candidate_arguments.size())
            return false;
        for (SizeType i = 0u; i != arguments.size(); ++i) {
            const auto& a = arguments[i];
            const auto& b = candidate_arguments[i];
            if (a.lower_raw().precision() != b.lower_raw().precision() ||
                a.upper_raw().precision() != b.upper_raw().precision() ||
                !(a.lower_raw() == b.lower_raw()) || !(a.upper_raw() == b.upper_raw()))
                return false;
        }
        return true;
    }
};

//! \brief Fixed native evidence for a Picard remainder update on one observation.
//! \details The defect and Jacobian bounds do not depend on the input radii.
//! Keep duration and the same upward arithmetic ordering in each application.
template<class Raw>
struct TypedPicardRadiusKernel {
    Raw duration;
    std::vector<Raw> derivatives;
    std::vector<Raw> defects;

    std::optional<std::vector<Raw>> apply(const std::vector<Raw>& errors) const {
        const auto precision = duration.precision();
        const SizeType n = defects.size();
        if (errors.size() != n)
            throw std::invalid_argument("Incompatible native Picard input radius dimension");
        const Raw zero(0u, precision);
        for (const auto& error : errors) {
            if (error.precision() != precision)
                throw std::invalid_argument("Incompatible native Picard input radius precision");
            if (!is_finite(error) || error < zero) return std::nullopt;
        }
        std::vector<Raw> next(n, zero);
        for (SizeType i = 0u; i != n; ++i) {
            Raw composition_error(0u, precision);
            for (SizeType j = 0u; j != n; ++j)
                composition_error = add(up, composition_error, mul(up, derivatives[i*n+j], errors[j]));
            next[i] = add(up, defects[i], mul(up, duration, composition_error));
            if (!is_finite(next[i])) return std::nullopt;
        }
        return next;
    }
};

//! \brief Bound the integral defect independently of the point Jacobian.
template<class Model>
std::optional<std::vector<PicardRaw<Model>>> picard_defect_magnitudes(
    const Model& defect, const ExactBoxType& tube, typename Model::PrecisionType precision,
    BoundingMethod method = BoundingMethod::Bernstein) {
    using Raw = PicardRaw<Model>;
    if (defect.precision() != precision)
        throw std::invalid_argument("Incompatible native Picard defect precision");
    const auto defects = [&]() {
        AffineProfileTimer range_timer(AffineProfileStage::PicardDefectRange);
        return defect.range(tube, method, 0u);
    }();
    std::vector<Raw> magnitudes;
    magnitudes.reserve(defect.result_size());
    for (SizeType i = 0u; i != defect.result_size(); ++i) {
        if (!picard_observation_interval_valid(defects[i], precision)) return std::nullopt;
        const auto bound = mag(defects[i]).raw();
        if (bound.precision() != precision)
            throw std::logic_error("Native Picard defect changed precision");
        if (!is_finite(bound)) return std::nullopt;
        magnitudes.push_back(bound);
    }
    return magnitudes;
}

//! \brief Assemble common radius arithmetic from certified point and state ranges.
//! \details Both callers below construct the point range on the actual chart.
//! The state rectangle must enclose the values whose distance to the point
//! is being propagated.
template<class Model>
std::optional<TypedPicardRadiusKernel<PicardRaw<Model>>> assemble_picard_radius_kernel(
    const ValidatedVectorMultivariateFunction& field,
    const TypedPicardUpdateEvidence<Model>& update,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const typename Model::RangeType& point_range,
    const PicardRaw<Model>& H,
    const typename Model::RangeType* native_parameters = nullptr,
    BoundingMethod defect_method = BoundingMethod::Bernstein,
    std::optional<TypedPicardJacobianEvidence<Model>>* retained_jacobian = nullptr) {
    using Raw = PicardRaw<Model>;
    const auto precision = update.previous.precision();
    const SizeType n = update.previous.result_size();
    auto values = picard_tube_arguments<Model>(field, tube, solution_box, point_range,
        precision, native_parameters);
    if (!values) return std::nullopt;
    const bool reuse = retained_jacobian != nullptr && retained_jacobian->has_value() &&
        (*retained_jacobian)->matches(field, *values);
    std::vector<Raw> derivatives;
    if (reuse) {
        derivatives = (*retained_jacobian)->derivatives;
    } else {
        const auto jacobian = picard_differential_at(field, *values);
        derivatives.reserve(n*n);
        for (SizeType i = 0u; i != n; ++i) {
            for (SizeType j = 0u; j != n; ++j) {
                const auto derivative_bound = mag(jacobian[i].gradient()[j]).raw();
                if (derivative_bound.precision() != precision)
                    throw std::logic_error("Native Picard Jacobian changed precision");
                if (!is_finite(derivative_bound)) return std::nullopt;
                derivatives.push_back(derivative_bound);
            }
        }
    }
    auto defects = picard_defect_magnitudes(update.defect, tube, precision, defect_method);
    if (!defects) return std::nullopt;
    if (!reuse && retained_jacobian != nullptr)
        retained_jacobian->emplace(TypedPicardJacobianEvidence<Model>{&field, std::move(*values), derivatives});
    return TypedPicardRadiusKernel<Raw>{H, std::move(derivatives), std::move(*defects)};
}

//! \brief Prepare the fixed defect and state-Jacobian bounds for one observation.
template<class Model>
std::optional<TypedPicardRadiusKernel<PicardRaw<Model>>> prepare_picard_radius_kernel(
    const ValidatedVectorMultivariateFunction& field,
    const TypedPicardUpdateEvidence<Model>& update,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const PicardRaw<Model>& H,
    const typename Model::RangeType* native_parameters = nullptr,
    std::optional<TypedPicardJacobianEvidence<Model>>* retained_jacobian = nullptr,
    const typename Model::RangeType* retained_point_range = nullptr) {
    using Raw = PicardRaw<Model>;
    using RangeBox = typename Model::RangeType;
    const auto precision = update.previous.precision();
    const SizeType n = update.previous.result_size();
    const Raw zero(0u, precision);
    if (update.defect.precision() != precision || H.precision() != precision)
        throw std::invalid_argument("Incompatible native Picard propagation precision");
    if (solution_box.dimension() != n || update.defect.result_size() != n ||
        field.result_size() != n || tube.dimension() <= n ||
        (field.argument_size() != tube.dimension() && field.argument_size() != tube.dimension() - 1u))
        throw std::invalid_argument("Incompatible native Picard propagation dimensions");
    if (!is_finite(H) || !(H > zero)) return std::nullopt;
    const auto valid_interval = [&](const auto& interval) {
        return picard_observation_interval_valid(interval, precision);
    };
    for (SizeType i = 0u; i != n; ++i)
        if (!valid_interval(solution_box[i])) return std::nullopt;
    // The optional range must be the same previous model, tube, Bernstein
    // method and depth zero; callers retain it only within this observation.
    if (retained_point_range != nullptr)
        return assemble_picard_radius_kernel(field, update, tube, solution_box,
            *retained_point_range, H, native_parameters, BoundingMethod::Bernstein, retained_jacobian);
    const RangeBox point_range = [&]() {
        AffineProfileTimer range_timer(AffineProfileStage::PicardPointRange);
        return RangeBox(update.previous.range(tube, BoundingMethod::Bernstein, 0u));
    }();
    ARIADNE_PRECONDITION(point_range.dimension() == n);
    return assemble_picard_radius_kernel(field, update, tube, solution_box, point_range,
        H, native_parameters, BoundingMethod::Bernstein, retained_jacobian);
}

//! \brief A fixed-centre integral image kernel restricted to its certified input cap.
//! \details Unlike solution-error propagation, this must cover EVERY input
//! function in the tube of the capped radius. A successful application
//! encloses the integral image about the target of the supplied defect.
//! It is not a claim about the coefficients or radius chosen by a fresh
//! swept composition, and is not by itself a solution-existence proof.
template<class Raw>
class TypedPicardBoundedImageReplay {
    TypedPicardRadiusKernel<Raw> _kernel;
    std::vector<Raw> _cap;

  public:
    TypedPicardBoundedImageReplay(TypedPicardRadiusKernel<Raw> kernel, std::vector<Raw> cap)
        : _kernel(std::move(kernel)), _cap(std::move(cap)) {}

    std::optional<std::vector<Raw>> apply(const std::vector<Raw>& radii) const {
        if (radii.size() != _cap.size())
            throw std::invalid_argument("Incompatible Picard image replay dimension");
        const auto precision = _kernel.duration.precision();
        const Raw zero(0u, precision);
        for (SizeType i = 0u; i != radii.size(); ++i) {
            if (radii[i].precision() != precision)
                throw std::invalid_argument("Incompatible Picard image replay precision");
            if (!is_finite(radii[i]) || radii[i] < zero || radii[i] > _cap[i])
                return std::nullopt;
        }
        return _kernel.apply(radii);
    }
};

//! \brief Result of an experimental refinement tail with radius feedback.
template<class Raw>
struct TypedPicardReplayTail {
    std::vector<Raw> radii;
    SizeType updates;
};

//! \brief Replay from an observed stationary centre and current input radii.
//! \details Each subsequent input is the previous replay output, never a
//! recorded future native radius. Return inconclusive on a cap/finite failure.
//! This is an integral-image experiment, not a solution certificate or a
//! production substitution; the caller must establish the first eligible
//! refinement index using already executed native updates.
template<class Raw>
std::optional<TypedPicardReplayTail<Raw>> picard_replay_refinement_tail(
    const TypedPicardBoundedImageReplay<Raw>& replay, std::vector<Raw> radii,
    SizeType first_iteration, SizeType maximum_iterations, const ExactDouble& fraction) {
    if (first_iteration == 0u || (maximum_iterations != 0u && first_iteration > maximum_iterations))
        throw std::invalid_argument("Invalid Picard replay refinement index");
    SizeType updates = 0u;
    for (SizeType iteration = first_iteration; ; ++iteration) {
        auto next = replay.apply(radii);
        if (!next) return std::nullopt;
        ++updates;
        if (!picard_refinement_should_continue(radii, *next, iteration, maximum_iterations, fraction))
            return TypedPicardReplayTail<Raw>{std::move(*next), updates};
        radii = std::move(*next);
    }
}

//! \brief Experimental remainder-only image preparation on the complete native chart.
//! \details The defect bounding method is independent of the recurrence and
//! radius arithmetic. The existing Bernstein default is retained; the
//! experimental comparison can select Native without changing the point
//! range, Jacobian or production certification policy.
//! The supplied evidence must be a validated integral defect relative
//! to the chosen target, with integration anchored at the time-chart midpoint.
//! The field must be continuously differentiable in the state on the capped
//! rectangle. Bound the fixed point once and inflate by the input cap before
//! preparing the common Jacobian and defect kernel. No reuse across charts,
//! fields, point polynomials, targets or caps. Keep the existing primary
//! swept recurrence until this alternative's quality and cost are qualified.
template<class Model>
std::optional<TypedPicardBoundedImageReplay<PicardRaw<Model>>> prepare_picard_bounded_image_replay(
    const ValidatedVectorMultivariateFunction& field,
    const TypedPicardUpdateEvidence<Model>& update,
    const PicardRaw<Model>& H, const std::vector<PicardRaw<Model>>& cap,
    BoundingMethod defect_method = BoundingMethod::Bernstein) {
    using Raw = PicardRaw<Model>;
    using RangeBox = typename Model::RangeType;
    using RangeInterval = typename RangeBox::IntervalType;
    const auto precision = update.previous.precision();
    const auto& tube = update.previous.domain();
    const SizeType n = update.previous.result_size();
    const Raw zero(0u, precision);
    if (update.defect.precision() != precision || H.precision() != precision ||
        !definitely(update.defect.domain() == tube) || cap.size() != n ||
        update.defect.result_size() != n || field.result_size() != n || tube.dimension() <= n ||
        (field.argument_size() != tube.dimension() && field.argument_size() != tube.dimension() - 1u))
        throw std::invalid_argument("Incompatible Picard image replay operands");
    if (n == 0u || !is_finite(H) || !(H > zero)) return std::nullopt;
    // The complete wide chart includes both directions from the integration
    // anchor. A duration shorter than its exact half-width is not evidence.
    const auto time_width = Dyadic(tube[n].upper_bound()) - Dyadic(tube[n].lower_bound());
    if (Dyadic(H) < hlf(time_width)) return std::nullopt;
    for (SizeType i = 0u; i != n; ++i) {
        if (cap[i].precision() != precision || update.previous.model(i).precision() != precision)
            throw std::invalid_argument("Incompatible Picard image replay cap precision");
        if (!is_finite(cap[i]) || cap[i] < zero ||
            !(update.previous.model(i).error().raw() == zero))
            return std::nullopt;
    }
    const RangeBox point_range = [&]() {
        AffineProfileTimer range_timer(AffineProfileStage::PicardPointRange);
        return RangeBox(update.previous.range(tube, BoundingMethod::Bernstein, 0u));
    }();
    if (point_range.dimension() != n) return std::nullopt;
    RangeBox capped_range(point_range);
    for (SizeType i = 0u; i != n; ++i) {
        if (!picard_observation_interval_valid(point_range[i], precision)) return std::nullopt;
        capped_range[i] = point_range[i] + RangeInterval(-cap[i], cap[i]);
        if (!picard_observation_interval_valid(capped_range[i], precision)) return std::nullopt;
    }
    auto kernel = assemble_picard_radius_kernel<Model>(field, update, tube, capped_range, point_range, H,
        nullptr, defect_method);
    if (!kernel) return std::nullopt;
    return TypedPicardBoundedImageReplay<Raw>(std::move(*kernel), cap);
}

//! \brief Refresh a successfully prepared kernel within the SAME observation.
//! \details The previous kernel must have been constructed for previous with
//! this field, tube, solution box, duration and native parameter evidence.
//! Exact point equality permits reusing the state-Jacobian magnitudes even
//! when the integral defect changes. Never carry a kernel to another leaf.
template<class Model>
bool refresh_picard_radius_kernel(
    TypedPicardRadiusKernel<PicardRaw<Model>>& kernel,
    const ValidatedVectorMultivariateFunction& field,
    const TypedPicardUpdateEvidence<Model>& previous,
    const TypedPicardUpdateEvidence<Model>& update,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const PicardRaw<Model>& H,
    const typename Model::RangeType* native_parameters = nullptr) {
    const auto precision = update.previous.precision();
    const SizeType n = update.previous.result_size();
    if (same_picard_model(previous.previous, update.previous) &&
        H.precision() == precision && kernel.duration.precision() == precision &&
        definitely(kernel.duration == H) && kernel.derivatives.size() == n*n &&
        kernel.defects.size() == n) {
        if (update.defect.precision() != precision || update.defect.result_size() != n)
            throw std::invalid_argument("Incompatible native Picard refreshed defect");
        if (same_picard_model(previous.defect, update.defect)) return true;
        auto defects = picard_defect_magnitudes(update.defect, tube, precision);
        if (!defects) return false;
        kernel.defects = std::move(*defects);
        return true;
    }
    auto replacement = prepare_picard_radius_kernel(field, update, tube, solution_box, H, native_parameters);
    if (!replacement) return false;
    kernel = std::move(*replacement);
    return true;
}

//! \brief One native Picard integral error propagation on a forward slab.
//! \details The Jacobian covers both the input point and every admissible
//! solution (or trial function) value. This bounds the integral difference,
//! not a differential residual or a Gronwall correction.
template<class Model>
std::optional<std::vector<IntegrationDetail::PicardRaw<Model>>> picard_propagate(
    const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::TypedPicardUpdateEvidence<Model>& update,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const IntegrationDetail::PicardRaw<Model>& H,
    const std::vector<IntegrationDetail::PicardRaw<Model>>& errors,
    const typename Model::RangeType* native_parameters = nullptr,
    std::optional<TypedPicardJacobianEvidence<Model>>* retained_jacobian = nullptr,
    const typename Model::RangeType* retained_point_range = nullptr) {
    using Raw = IntegrationDetail::PicardRaw<Model>;
    const auto precision = update.previous.precision();
    const SizeType n = errors.size();
    const Raw zero(0u, precision);
    // Verify native operands before any hull, product or Jacobian
    // evaluation can silently round a mismatched MP operand.
    if (update.defect.precision() != precision || H.precision() != precision)
        throw std::invalid_argument("Incompatible native Picard propagation precision");
    if (solution_box.dimension() != n || update.previous.result_size() != n ||
        update.defect.result_size() != n || field.result_size() != n ||
        tube.dimension() <= n ||
        (field.argument_size() != tube.dimension() && field.argument_size() != tube.dimension() - 1u))
        throw std::invalid_argument("Incompatible native Picard propagation dimensions");
    if (!is_finite(H) || !(H > zero)) return std::nullopt;
    for (const auto& error : errors) {
        if (error.precision() != precision)
            throw std::invalid_argument("Incompatible native Picard input radius precision");
        if (!is_finite(error) || error < zero) return std::nullopt;
    }
    const auto kernel = prepare_picard_radius_kernel(field, update, tube, solution_box, H,
        native_parameters, retained_jacobian, retained_point_range);
    if (!kernel) return std::nullopt;
    return kernel->apply(errors);
}

} // namespace Ariadne::IntegrationDetail

#endif
