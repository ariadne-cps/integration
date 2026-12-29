/***************************************************************************
 *            src/flow_argument_coordinates.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/flow_argument_coordinates.hpp
 *  @brief Exact independent flow-argument coordinates in a native Taylor chart.
 */
#ifndef ARIADNE_FLOW_ARGUMENT_COORDINATES_HPP
#define ARIADNE_FLOW_ARGUMENT_COORDINATES_HPP

#include <optional>
#include <stdexcept>
#include <type_traits>

#include "function/function_patch.hpp"
#include "function/taylor_function.hpp"

#include "integration/symbolic_flow_step.hpp"

namespace Ariadne::IntegrationDetail {

// The prescribed numerical chart always contains absolute time. A
// parameter-only equation needs only a projection, not a new uncertain
// input or a change to the original trajectory-constant parameter domain.
inline ValidatedVectorMultivariateFunction timed_equation_field(
    const ValidatedVectorMultivariateFunction& field, SizeType n, SizeType np) {
    if (np == 0u || field.result_size() != n || field.argument_size() != n + np) {
        return field;
    }
    const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(n + 1u + np);
    List<ValidatedScalarMultivariateFunction> arguments;
    for (SizeType i = 0u; i != n; ++i) {
        arguments.append(coordinates[i]);
    }
    for (SizeType i = 0u; i != np; ++i) {
        arguments.append(coordinates[n + 1u + i]);
    }
    return compose(field, ValidatedVectorMultivariateFunction(arguments));
}

//! \brief Lift an independent exact coordinate, normalizing its chart if necessary.
//! \details Physical DP scaling can have a rounded midpoint or half-width.
//! If source and outer intervals agree, use the exact unit coordinate and
//! reinterpret the outer model on [-1,1]. Its stored normalized coefficients
//! and uniform error are unchanged. This is a chart change, not extrapolation.
template<class Raw>
ScaledFunctionPatch<TaylorModel<ValidatedTag, Raw>> structural_flow_coordinate(
    const BoxDomainType& domain, SizeType source, SizeType target,
    BoxDomainType& outer_domain, const Sweeper<Raw>& properties) {
    using CoordinatePatch = ScaledFunctionPatch<TaylorModel<ValidatedTag, Raw>>;
    auto coordinate = CoordinatePatch::coordinate(domain, source, properties);
    const auto& interval = domain[source];
    if (interval == outer_domain[target] && interval.lower_bound() != interval.upper_bound()) {
        const auto bounds = cast_singleton(coordinate.range());
        if (coordinate.model().error().raw() != Raw(0u, coordinate.precision()) ||
            Dyadic(bounds.lower_raw()) < Dyadic(interval.lower_bound()) ||
            Dyadic(bounds.upper_raw()) > Dyadic(interval.upper_bound())) {
            outer_domain[target] = IntervalDomainType(-1, 1);
            return CoordinatePatch(domain, CoordinatePatch::ModelType::coordinate(domain.dimension(), source, properties));
        }
    }
    return coordinate;
}

//! \brief Lift a carried state into the native order of a flow branch.
//! \details Keep every original parameter coordinate. Append only numerical
//! time (if any) and the full independent input axes of this branch. Fixed
//! parameters are existing original coordinates or supplied conditioning maps.
//! A controlled caller may explicitly normalize independent outer axes.
//! This is the existing production equation/inclusion argument construction;
//! it neither certifies an ODE nor chooses a partition.
//! ReturnNative is for internal consumers retaining concrete Taylor operands;
//! both return forms share the same construction and geometry checks.
template<class Native = ValidatedVectorMultivariateTaylorFunctionModelDP, bool ReturnNative = false>
std::conditional_t<ReturnNative, Native, ValidatedVectorMultivariateFunctionPatch> carried_flow_arguments(
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& local_domain,
    const ExactBoxType& parameters,
    const std::optional<SizeType>& time_index,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
    ExactBoxType* normalized_chart = nullptr) {
    const SizeType n = previous.result_size(), m = previous.argument_size();
    const SizeType np = parameters.dimension(), nt = time_index ? 1u : 0u;
    const SizeType prefix = n + np + nt;
    if ((!conditioning && np != 0u && m < n + np) || local_domain.dimension() < prefix ||
        (time_index && (*time_index < n || *time_index > n + np))) {
        throw std::invalid_argument("Incompatible local flow arguments");
    }
    // Ariadne logical predicates may overload &&/||; do not combine
    // pointer guards with predicates that could dereference the pointer.
    if (conditioning != nullptr) {
        if (conditioning->result_size() != np ||
            !(conditioning->domain() == previous.domain())) {
            throw std::invalid_argument("Incompatible external flow conditioning");
        }
    }
    const auto old_domain = previous.domain();
    for (SizeType j = 0u; j != np; ++j) {
        const SizeType k = n + j;
        const SizeType local = k + (time_index && *time_index <= k ? 1u : 0u);
        if (conditioning == nullptr) {
            if (!(old_domain[k] == parameters[j])) {
                throw std::invalid_argument("Flow must retain fixed parameter coordinates");
            }
        }
        if (!(local_domain[local] == parameters[j])) {
            throw std::invalid_argument("Incompatible local flow parameter domain");
        }
    }
    ExactBoxType appended(local_domain.dimension() - n - np);
    SizeType next = 0u;
    if (time_index) {
        appended[next++] = local_domain[*time_index];
    }
    for (SizeType i = prefix; i != local_domain.dimension(); ++i) {
        appended[next++] = local_domain[i];
    }
    using Result = std::conditional_t<ReturnNative, Native, ValidatedVectorMultivariateFunctionPatch>;
    // Erased callers and conditioned construction retain their existing
    // boundary. A native consumer needs an owning concrete operand instead.
    const auto finish_erased = [](const ValidatedVectorMultivariateFunctionPatch& patch) -> Result {
        if constexpr (ReturnNative) {
            const auto* native = dynamic_cast<const Native*>(patch.raw_pointer());
            if (native == nullptr)
                throw std::invalid_argument("Controlled interval composition requires the selected native Taylor chart");
            return *native;
        } else {
            return patch;
        }
    };
    // In the native, unconditioned case every appended output is an
    // independent coordinate on the same chart. Allocate the final vector
    // once instead of copying the increasingly large vector at each join.
    const auto independent_coordinate = [&](SizeType i) -> SizeType {
        if (time_index && i == *time_index) return m;
        if (i < prefix) return i - (time_index && *time_index < i ? 1u : 0u);
        return m + nt + i - prefix;
    };
    if (normalized_chart != nullptr && conditioning == nullptr) {
        const auto* native = dynamic_cast<const Native*>(previous.raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Controlled interval composition requires the selected native Taylor chart");
        // An endpoint without extra outputs needs only the owning original
        // map. Otherwise embed each state component directly into its final
        // slot using the very same structural scalar kernel as vector embed.
        // This avoids an intermediate embedded vector and its erased wrapper.
        if (local_domain.dimension() == n) return finish_erased(previous);
        const auto domain = appended.dimension() ? product(old_domain, appended) : old_domain;
        const auto properties = native->properties();
        Native result(local_domain.dimension(), domain, properties);
        for (SizeType i = 0u; i != n; ++i) {
            if (appended.dimension())
                result.model(i) = embed(0u, native->model(i), appended.dimension());
            else
                result.model(i) = native->model(i);
        }
        for (SizeType i = n; i != local_domain.dimension(); ++i) {
            const auto value = IntegrationDetail::structural_flow_coordinate(
                domain, independent_coordinate(i), i, *normalized_chart, properties);
            result.model(i) = value.model();
        }
        // Do not heap-wrap and copy a freshly constructed native vector
        // merely to recover its concrete type at the next internal boundary.
        if constexpr (ReturnNative) return result;
        else return ValidatedVectorMultivariateFunctionPatch(result);
    }
    auto arguments = appended.dimension() ? embed(previous, appended) : previous;
    auto creator = factory(arguments);
    for (SizeType i = n; i != local_domain.dimension(); ++i) {
        const SizeType coordinate = independent_coordinate(i);
        if (conditioning && i < prefix && !(time_index && i == *time_index)) {
            const auto value = conditioning->get(coordinate - n);
            arguments = join(arguments, appended.dimension() ? embed(value, appended) : value);
            continue;
        }
        if (normalized_chart != nullptr) {
            const auto* native = dynamic_cast<const Native*>(arguments.raw_pointer());
            if (native == nullptr)
                throw std::invalid_argument("Controlled interval composition requires the selected native Taylor chart");
            const auto value = IntegrationDetail::structural_flow_coordinate(
                arguments.domain(), coordinate, i, *normalized_chart, native->properties());
            arguments = join(arguments, ValidatedScalarMultivariateFunctionPatch(value));
        } else {
            arguments = join(arguments, creator.create(
                                            ValidatedScalarMultivariateFunction::coordinate(m + appended.dimension(), coordinate)));
        }
    }
    return finish_erased(arguments);
}

//! \brief Observe a shared branch argument map on one original carried leaf.
//! \details All appended axes (time, fresh inputs) retain their full native
//! domains. No local function patch is created or re-integrated. This is a
//! numerical range operation, not a certificate of a solution. The caller
//! must apply the method's own pre-uniform proof to the returned evidence.
template<class Arguments>
auto carried_argument_range(
    const Arguments& arguments,
    const ExactBoxType& carried_chart, const ExactBoxType& leaf,
    BoundingMethod method = BoundingMethod::Bernstein, SizeType subdivision_depth = 0u) {
    auto domain = arguments.domain();
    const SizeType m = carried_chart.dimension();
    if (m > domain.dimension() || leaf.dimension() != m ||
        definitely(leaf.is_empty()) || !definitely(subset(leaf, carried_chart))) {
        throw std::invalid_argument("Invalid carried flow observation");
    }
    for (SizeType i = 0u; i != m; ++i) {
        if (!definitely(domain[i] == carried_chart[i])) {
            throw std::invalid_argument("Flow observation does not preserve the carried chart");
        }
        domain[i] = leaf[i];
    }
    // A concrete Taylor model returns its native RangeType, including the
    // selected MP bit count. The subdomain is always the exact DP chart.
    return arguments.range(domain, method, subdivision_depth);
}

//! \brief Transitional DP chart adapter for the existing rectangular proofs.
//! \details Native numerical observations must use carried_argument_range
//! on their concrete model, rather than this type-erased DP chart boundary.
inline ExactBoxType carried_argument_observation(
    const ValidatedVectorMultivariateFunctionPatch& arguments,
    const ExactBoxType& carried_chart, const ExactBoxType& leaf,
    BoundingMethod method = BoundingMethod::Bernstein, SizeType subdivision_depth = 0u) {
    return cast_exact_box(UpperBoxType(
        carried_argument_range(arguments, carried_chart, leaf, method, subdivision_depth)));
}

//! \brief Select the retained Bernstein depth-zero state observation only on its full chart.
//! \pre The retained observation was obtained from this same immutable carried
//! map (or its exact value-copy). A proper subleaf must be observed afresh.
//! The default range used in the proposal hull is not this observation.
template<class Observation, class Observe>
Observation carried_state_observation_for_leaf(const ExactBoxType& chart, const ExactBoxType& leaf,
    const std::optional<Observation>& full_observation, const Observe& observe) {
    if (full_observation && definitely(leaf == chart)) return *full_observation;
    return observe();
}

//! \brief Distinguish an observed DP state box from a carried parameter leaf.
//! \details Numerical consumers of this argument do not perform another
//! observation of the carried map; the common producer owns that operation.
struct CarriedStateObservation {
    ExactBoxType states;
    ExactBoxType leaf;
};

//! \brief Check containment of the represented native outer interval in a DP chart.
//! \details The DP endpoints are exact domain data, not a numerical bound to
//! be rounded to the selected precision before testing containment.
template<class Interval, class Precision>
bool conditioning_interval_within_chart(const Interval& enclosure,
    const ExactIntervalType& chart, Precision precision) {
    const auto lower = enclosure.lower_bound().raw();
    const auto upper = enclosure.upper_bound().raw();
    if (lower.precision() != precision || upper.precision() != precision || !(lower <= upper))
        throw std::logic_error("Invalid native conditioning enclosure");
    return lower >= chart.lower_bound() && upper <= chart.upper_bound();
}

//! \brief Shared conditioning observation with a representation boundary.
//! \details The full parameter box is already a certified enclosure of the
//! map. If a different leaf range algorithm returns a wider enclosure,
//! retain the known full interval for that component. Concrete native models
//! preserve their range type; the legacy erased adapter supplies DP bounds.
template<class Arguments, class Precision, class Convert>
auto carried_conditioning_range_impl(const Arguments& conditioning,
    const ExactBoxType& parameters, const ExactBoxType& chart, const ExactBoxType& leaf,
    Precision precision, const Convert& convert) {
    if (conditioning.result_size() != parameters.dimension() ||
        !definitely(conditioning.domain() == chart)) {
        throw std::invalid_argument("Invalid carried conditioning observation");
    }
    const auto full = convert(conditioning.range());
    if (full.dimension() != parameters.dimension())
        throw std::logic_error("Incompatible native conditioning range");
    for (SizeType j = 0u; j != parameters.dimension(); ++j) {
        if (!conditioning_interval_within_chart(full[j], parameters[j], precision))
            throw std::invalid_argument("Invalid carried conditioning observation");
    }
    auto observed = convert(carried_argument_range(conditioning, chart, leaf));
    if (observed.dimension() != parameters.dimension())
        throw std::logic_error("Incompatible native conditioning observation");
    using RangeBox = decltype(observed);
    const RangeBox fallback(UpperBoxType(parameters), precision);
    for (SizeType j = 0u; j != parameters.dimension(); ++j) {
        if (!conditioning_interval_within_chart(observed[j], parameters[j], precision))
            observed[j] = fallback[j];
    }
    return observed;
}

//! \brief Observe conditioning without discarding native numerical precision.
template<class Model>
typename Model::RangeType carried_conditioning_range(const Model& conditioning,
    const ExactBoxType& parameters, const ExactBoxType& chart, const ExactBoxType& leaf) {
    return carried_conditioning_range_impl(conditioning, parameters, chart, leaf,
        conditioning.precision(), [](const auto& range) { return range; });
}

//! \brief Transitional DP chart adapter for existing conditioning proofs.
inline ExactBoxType carried_conditioning_observation(
    const ValidatedVectorMultivariateFunctionPatch& conditioning,
    const ExactBoxType& parameters, const ExactBoxType& chart, const ExactBoxType& leaf) {
    return cast_exact_box(carried_conditioning_range_impl(conditioning, parameters, chart, leaf,
        dp, [](const auto& range) { return UpperBoxType(range); }));
}

//! \brief Observe a conditioned persistent prefix and retain every fresh native axis.
//! \details Surrogate input parameters are independent of the original chart;
//! their complete domains remain in each proof, even when clock/parameter
//! observations shrink on a carried leaf.
template<class Arguments, class Precision, class Convert>
auto carried_conditioning_with_suffix_range_impl(const Arguments& conditioning,
    const ExactBoxType& native_parameters, const ExactBoxType& chart, const ExactBoxType& leaf,
    Precision precision, const Convert& convert) {
    const SizeType prefix = conditioning.result_size();
    if (prefix > native_parameters.dimension())
        throw std::invalid_argument("Conditioning prefix exceeds native parameters");
    const auto observed = carried_conditioning_range_impl(conditioning,
        ExactBoxType(native_parameters[range(0u, prefix)]), chart, leaf, precision, convert);
    if (prefix == native_parameters.dimension()) return observed;
    // Allocate the complete enclosure with native element characteristics.
    // Avoid a generic box product that could use default MP precision.
    using RangeBox = std::remove_cv_t<decltype(observed)>;
    RangeBox result(UpperBoxType(native_parameters), precision);
    for (SizeType j = 0u; j != prefix; ++j) result[j] = observed[j];
    return result;
}

//! \brief Native conditioned prefix with independent fresh suffix.
template<class Model>
typename Model::RangeType carried_conditioning_with_suffix_range(const Model& conditioning,
    const ExactBoxType& native_parameters, const ExactBoxType& chart, const ExactBoxType& leaf) {
    return carried_conditioning_with_suffix_range_impl(conditioning, native_parameters, chart, leaf,
        conditioning.precision(), [](const auto& range) { return range; });
}

//! \brief Transitional DP chart adapter for conditioning with a fresh suffix.
inline ExactBoxType carried_conditioning_with_suffix_observation(
    const ValidatedVectorMultivariateFunctionPatch& conditioning,
    const ExactBoxType& native_parameters, const ExactBoxType& chart, const ExactBoxType& leaf) {
    return cast_exact_box(carried_conditioning_with_suffix_range_impl(conditioning, native_parameters, chart, leaf,
        dp, [](const auto& range) { return UpperBoxType(range); }));
}

//! \brief Observe the native [state, fixed parameters] enclosure on a carried leaf.
//! \details Fixed parameters are exact original chart coordinates, not
//! state-map outputs. Preserve the original carried chart and use the same
//! observation geometry for state and explicit conditioning maps.
//! This is a rectangular enclosure, not a claim of independent state and
//! parameter variation in the carried map.
template<class Arguments, class Precision, class Convert, class RangeBox>
RangeBox assemble_carried_state_parameter_range(const Arguments& mapping,
    const ExactBoxType& parameters, const ExactBoxType& leaf,
    const Arguments* conditioning, Precision precision, const Convert& convert,
    const RangeBox& states) {
    const auto chart = mapping.domain();
    const SizeType n = mapping.result_size(), np = parameters.dimension();
    if (states.dimension() != n)
        throw std::logic_error("Incompatible carried state enclosure");
    using RangeInterval = typename RangeBox::IntervalType;
    // Allocate before assigning any native interval, including empty
    // state/parameter products: no default-precision box product.
    RangeBox result(n + np, RangeInterval(0, 0, precision));
    for (SizeType i = 0u; i != n; ++i) {
        if (states[i].lower_bound().raw().precision() != precision ||
            states[i].upper_bound().raw().precision() != precision)
            throw std::logic_error("Incompatible carried state enclosure precision");
        result[i] = states[i];
    }
    if (conditioning != nullptr) {
        const auto observed = carried_conditioning_range_impl(
            *conditioning, parameters, chart, leaf, precision, convert);
        for (SizeType j = 0u; j != np; ++j) result[n + j] = observed[j];
        return result;
    }
    if (np == 0u) return result;
    if (chart.dimension() < n + np)
        throw std::invalid_argument("Missing carried fixed parameter coordinates");
    ExactBoxType fixed(np);
    for (SizeType j = 0u; j != np; ++j) {
        if (!definitely(chart[n + j] == parameters[j]))
            throw std::invalid_argument("Incompatible carried fixed parameter coordinates");
        fixed[j] = leaf[n + j];
    }
    const RangeBox native_fixed(UpperBoxType(fixed), precision);
    for (SizeType j = 0u; j != np; ++j) result[n + j] = native_fixed[j];
    return result;
}

template<class Arguments, class Precision, class Convert>
auto carried_state_parameter_range_impl(const Arguments& mapping,
    const ExactBoxType& parameters, const ExactBoxType& leaf,
    const Arguments* conditioning, Precision precision, const Convert& convert) {
    const auto states = convert(carried_argument_range(mapping, mapping.domain(), leaf));
    return assemble_carried_state_parameter_range(mapping, parameters, leaf, conditioning,
        precision, convert, states);
}

//! \brief Assemble native state and parameter observations at one precision.
//! \details Only the full-chart state observation can be retained; fixed and
//! conditioned parameter observations are still constructed on each leaf.
template<class Model>
typename Model::RangeType carried_state_parameter_range(const Model& mapping,
    const ExactBoxType& parameters, const ExactBoxType& leaf,
    const std::type_identity_t<Model>* conditioning = nullptr,
    const std::optional<typename Model::RangeType>& full_observation = std::nullopt) {
    if (conditioning != nullptr) {
        if (conditioning->precision() != mapping.precision())
            throw std::invalid_argument("Incompatible carried conditioning precision");
    }
    const auto chart = mapping.domain();
    const auto states = carried_state_observation_for_leaf(chart, leaf, full_observation,
        [&]() { return carried_argument_range(mapping, chart, leaf); });
    return assemble_carried_state_parameter_range(mapping, parameters, leaf, conditioning,
        mapping.precision(), [](const auto& enclosure) { return enclosure; }, states);
}

//! \brief Transitional DP chart adapter for existing rectangular proofs.
inline ExactBoxType carried_state_parameter_observation(
    const ValidatedVectorMultivariateFunctionPatch& mapping,
    const ExactBoxType& parameters, const ExactBoxType& leaf,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr) {
    return cast_exact_box(carried_state_parameter_range_impl(mapping, parameters, leaf,
        conditioning, dp, [](const auto& enclosure) { return UpperBoxType(enclosure); }));
}

//! \brief Combine a state observation with already certified conditioned parameters.
//! \details A conditioning map need not have explicit parameter coordinates
//! in the carried chart. Do not first read fixed coordinates that do not exist.
//! With no conditioning observation, retain the ordinary persistent-axis path.
inline ExactBoxType carried_state_parameter_observation_with_parameters(
    const ValidatedVectorMultivariateFunctionPatch& mapping,
    const ExactBoxType& parameters, const CarriedStateObservation& observation,
    const ExactBoxType* observed_parameters) {
    if (observed_parameters == nullptr) {
        return cast_exact_box(assemble_carried_state_parameter_range(
            mapping, parameters, observation.leaf,
            static_cast<const ValidatedVectorMultivariateFunctionPatch*>(nullptr),
            dp, [](const auto& enclosure) { return UpperBoxType(enclosure); },
            UpperBoxType(observation.states)));
    }
    if (observed_parameters->dimension() != parameters.dimension() ||
        !definitely(subset(*observed_parameters, parameters)))
        throw std::invalid_argument("Conditioned parameter observation outside reference chart");
    return product(observation.states, *observed_parameters);
}

//! \brief Enclose native numerical evidence in an exact DP function domain.
//! \details Use only for geometry. The caller retains the native evidence;
//! directed conversion must not be used as a numerical acceptance budget.
template<class RangeBox, class Precision>
ExactBoxType outward_function_chart(const RangeBox& enclosure, Precision precision) {
    ExactBoxType result(enclosure.dimension());
    for (SizeType i = 0u; i != enclosure.dimension(); ++i) {
        const auto lower = enclosure[i].lower_bound().raw();
        const auto upper = enclosure[i].upper_bound().raw();
        if (lower.precision() != precision || upper.precision() != precision ||
            !is_finite(lower) || !is_finite(upper) || !(lower <= upper))
            throw std::invalid_argument("Invalid native observation enclosure");
        const FloatDP lo(lower, down, dp), hi(upper, up, dp);
        if (!is_finite(lo) || !is_finite(hi) || !(lo <= lower) || !(hi >= upper))
            throw std::invalid_argument("Native observation has no finite DP function chart");
        result[i] = ExactIntervalType(lo, hi);
    }
    return result;
}

//! \brief Construct a DP subdomain of an existing exact reference chart.
template<class RangeBox, class Precision>
ExactBoxType enclosing_function_chart(const RangeBox& enclosure,
    const ExactBoxType& reference, Precision precision) {
    if (enclosure.dimension() != reference.dimension())
        throw std::invalid_argument("Incompatible native observation dimension");
    const auto result = outward_function_chart(enclosure, precision);
    if (!definitely(subset(result, reference)))
        throw std::invalid_argument("Native observation outside the reference chart");
    return result;
}

} // namespace Ariadne::IntegrationDetail

namespace Ariadne::IntegrationDetail {

//! \brief Lift a carried remainder by appending output coordinates.
//! \details Copy the existing centre, ordered generator columns and residual
//! radii verbatim. Unlike a generic linear image, this requires neither
//! interval matrix arithmetic nor generator reduction. Scalar errors of the
//! appended polynomial arguments become independent residual radii; no
//! pre-existing scalar error is discarded.
template<class State>
State pad_symbolic_flow_arguments(typename State::Polynomial polynomial,
    const State& previous) {
    using NativeScalar = typename State::Raw;
    using Remainder = typename State::Remainder;
    if (polynomial.precision() != previous.precision())
        throw std::invalid_argument("Incompatible symbolic argument precision");
    const auto& carried = previous.symbolic_remainder();
    const SizeType n = previous.result_size();
    const SizeType count = polynomial.result_size();
    ARIADNE_PRECONDITION(count >= n);
    const NativeScalar zero(0u, previous.precision());
    Vector<NativeScalar> centre(count, zero);
    Vector<NativeScalar> residual(count, zero);
    Matrix<NativeScalar> generators(count, carried.number_of_generators(), zero);
    for (SizeType i = 0u; i != n; ++i) {
        centre[i] = carried.centre()[i];
        residual[i] = carried.error()[i];
        for (SizeType j = 0u; j != carried.number_of_generators(); ++j) {
            generators[i][j] = carried.generators()[i][j];
        }
    }
    for (SizeType i = 0u; i != count; ++i) {
        const auto error = polynomial.model(i).error();
        if (error.raw() != zero) {
            residual[i] = (Error<NativeScalar>(residual[i]) + error).raw();
            polynomial.model(i).set_error(0u);
        }
    }
    return State(std::move(polynomial),
                               Remainder(centre, generators, residual),
                               previous.remainder_policy());
}

} // namespace Ariadne::IntegrationDetail

#endif
