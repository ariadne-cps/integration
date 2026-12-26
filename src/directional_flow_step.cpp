/***************************************************************************
 *            src/directional_flow_step.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/directional_flow_step.cpp
 *  @brief Certified directional continuation of validated physical steps.
 */

#include "directional_flow.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"

namespace Ariadne {
namespace {

using VectorPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

template<class Raw>
ValidatedScalarMultivariateTaylorFunctionModel<Raw> project_observable(
    const Matrix<Bounds<Raw>>& direction, ValidatedVectorMultivariateTaylorFunctionModel<Raw> physical) {
    physical.set_properties(TrivialSweeper<Raw>(physical.precision()));
    const auto projected = IntegrationDetail::coefficient_matrix_product<Raw>(direction, physical);
    return ValidatedScalarMultivariateTaylorFunctionModel<Raw>(projected.domain(), projected.model(0u));
}

template<class Raw>
ValidatedScalarMultivariateTaylorFunctionModel<Raw> project_observable(
    const Matrix<Bounds<Raw>>& direction, const SymbolicRemainderPolicy::Function<Raw>& physical) {
    // Apply the row before converting the correlated remainder to a scalar interval.
    const auto projected = physical.linear_image(direction).materialize();
    return ValidatedScalarMultivariateTaylorFunctionModel<Raw>(projected.domain(), projected.model(0u));
}

// Every inclusion patch keeps the incoming arguments as a prefix after
// removing time. Reach and endpoint can append different free inputs.
bool extends_parameter_domain(const BoxDomainType& extended, const BoxDomainType& initial) {
    return extended.dimension() >= initial.dimension() &&
           static_cast<bool>(extended[range(0u, initial.dimension())] == initial);
}

template<class Raw>
ValidatedScalarMultivariateTaylorFunctionModel<Raw> lift_observable(
    const ValidatedScalarMultivariateTaylorFunctionModel<Raw>& observable, const BoxDomainType& domain,
    SizeType time_index) {
    using NativeVector = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const SizeType m = observable.argument_size();
    if (time_index >= m) {
        return m == domain.dimension()
                 ? observable
                 : embed(BoxDomainType(0u), observable, domain[range(m, domain.dimension())]);
    }
    const auto properties = observable.properties();
    const auto before = NativeVector::projection(domain, range(0u, time_index), properties);
    const auto after = NativeVector::projection(domain, range(time_index + 1u, m + 1u), properties);
    return compose(observable, join(before, after));
}

// Both models enclose the same scalar observable on the same domain. A
// uniform integral can lose parameter dependence when the field drifts.
template<class Raw>
ValidatedScalarMultivariateTaylorFunctionModel<Raw> propagate_observable(
    ValidatedScalarMultivariateTaylorFunctionModel<Raw> carried, const Bounds<Raw>& increment,
    ValidatedScalarMultivariateTaylorFunctionModel<Raw> projected) {
    carried.model() += increment;
    const auto enclosure = carried.range();
    if (carried.model().error().raw() <= projected.model().error().raw() &&
        IntegrationDetail::finite_interval(Bounds<Raw>(enclosure.lower_bound().raw(), enclosure.upper_bound().raw()))) {
        return carried;
    }
    return projected;
}

// The optional structured field encloses the same admissible velocities
// with shared input coordinates. The box extension remains sufficient for
// a coarser directional derivative when the structured data is unavailable.
std::optional<InclusionIntegratorFieldData> inclusion_directional_field(
    const ValidatedBoxMultifunctionInterface* autonomous, const ValidatedTimedBoxMultifunctionInterface* timed) {
    try {
        if (const auto* provider = dynamic_cast<const InclusionIntegratorFieldProvider*>(autonomous)) {
            return provider->inclusion_integrator_field();
        }
        if (const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(timed)) {
            return provider->timed_inclusion_integrator_field();
        }
    } catch (const std::invalid_argument&) {
        // A wrapper may provide structured data only for some source fields.
    } catch (const NotImplemented&) {
        // Use the ordinary box extension.
    }
    return std::nullopt;
}

std::optional<Matrix<FloatDPBounds>> narrowest_velocity_coordinate(const UpperBoxType& velocities) {
    const FloatDP zero(0u, dp);
    std::optional<SizeType> best;
    FloatDP width(zero);
    for (SizeType i = 0u; i != velocities.dimension(); ++i) {
        const auto value = cast_singleton(velocities[i]);
        if (IntegrationDetail::finite_interval(value)) {
            const auto candidate = (FloatDPBounds(value.upper_raw()) - FloatDPBounds(value.lower_raw())).upper_raw();
            if (!best || candidate < width) {
                best = i;
                width = candidate;
            }
        }
    }
    if (!best) {
        return std::nullopt;
    }
    Matrix<FloatDPBounds> direction(1u, velocities.dimension(), FloatDPBounds(zero));
    direction[0u][*best] = FloatDPBounds(1u, dp);
    return direction;
}

template<class Raw>
bool same_direction(const Matrix<Bounds<Raw>>& left, const Matrix<Bounds<Raw>>& right) {
    if (left.row_size() != 1u || right.row_size() != 1u || left.column_size() != right.column_size()) {
        return false;
    }
    for (SizeType j = 0u; j != left.column_size(); ++j) {
        if (left[0u][j].lower_raw() != right[0u][j].lower_raw() ||
            left[0u][j].upper_raw() != right[0u][j].upper_raw()) {
            return false;
        }
    }
    return true;
}

using DirectionalProof = std::pair<Matrix<FloatDPBounds>, IntegrationDetail::DirectionalFlowIncrements>;

std::optional<DirectionalProof> certify_inclusion_direction(
    const ValidatedIntegrationRequest& request, const ValidatedIntegrationStep& step,
    const VectorPatch* conditioning, const Matrix<FloatDPBounds>* specified, const DirectionalContinuation* previous) {
    using X = FloatDPBounds;
    const auto* autonomous = request.field_as<ValidatedBoxMultifunctionInterface>();
    const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>();
    const SizeType n = step.evolve().dimension();
    const auto fixed_parameters = request.has_external_conditioning()
                                    ? cast_exact_box(UpperBoxType(request.parameter_mapping().range()))
                                    : step.constant_parameter_domain();
    const auto clock = request.has_external_conditioning()
                         ? std::optional(UpperIntervalType(request.initial_clock().range()))
                         : std::nullopt;
    const auto times = [&](const StepSizeType& start, const StepSizeType& end) {
        const UpperIntervalType interval(start, end);
        return clock ? interval + *clock : interval;
    };
    const auto velocities = [&](const UpperBoxType& box, const StepSizeType& start, const StepSizeType& end) {
        return timed != nullptr ? timed->evaluate(box, times(start, end), UpperBoxType(fixed_parameters))
                                : autonomous->evaluate(box);
    };

    auto data = inclusion_directional_field(autonomous, timed);
    const SizeType prefix_size = timed != nullptr ? n + 1u + fixed_parameters.dimension() : n;
    if (data && (data->field.result_size() != n || data->field.argument_size() != prefix_size + data->inputs.dimension())) {
        data.reset();
    }
    const auto structured_arguments = [&](const UpperBoxType& box, const StepSizeType& start, const StepSizeType& end) {
        const auto physical = cast_exact_box(box);
        const auto prefix = timed != nullptr
                              ? product(product(physical, cast_exact_interval(times(start, end))), fixed_parameters)
                              : physical;
        return product(prefix, data->inputs);
    };
    auto direction = specified != nullptr ? std::optional(*specified)
                   : previous != nullptr  ? std::optional(previous->direction)
                                          : std::nullopt;
    if (!direction && data) {
        direction = IntegrationDetail::choose_near_null_direction(exponential_linear_part(
            data->field, structured_arguments(step.reach(), step.initial_time(), step.final_time())));
    }
    if (!direction) {
        direction = narrowest_velocity_coordinate(velocities(step.reach(), step.initial_time(), step.final_time()));
    }
    if (!direction || direction->column_size() != n || direction->row_size() != 1u) {
        return std::nullopt;
    }

    const Sweeper<FloatDP> sweeper = GradedSweeper<FloatDP>(dp, 5u);
    const auto project_derivative = [&](const UpperBoxType& box, const StepSizeType& start, const StepSizeType& end) -> X {
        if (data) {
            const ValidatedVectorMultivariateFunction field = data->field;
            const auto arguments = conditioning != nullptr
                                     ? IntegrationDetail::conditioned_directional_arguments<FloatDP>(field, cast_exact_box(box), start, end,
                                                                                            *conditioning, sweeper, data->inputs)
                                     : VectorPatch::identity(structured_arguments(box, start, end), sweeper);
            return cast_singleton(IntegrationDetail::coefficient_matrix_product(
                                      *direction, compose(field, arguments))
                                      .range()[0u]);
        }
        const auto enclosure = velocities(box, start, end);
        X projected(0u, dp);
        for (SizeType i = 0u; i != n; ++i) {
            projected += (*direction)[0u][i] * cast_singleton(enclosure[i]);
        }
        return projected;
    };
    // The incoming observable is lifted independently into each actual
    // slab chart below. Only its carried prefix is shared; no relationship
    // between different slabs' free input suffixes is required.
    auto increments = IntegrationDetail::integrate_directional_reach_slabs(step, nullptr, project_derivative);
    if (!increments) {
        return std::nullopt;
    }
    return DirectionalProof{std::move(*direction), std::move(*increments)};
}

} // namespace

namespace {
template<class Raw>
void validate_directional_rows(const Matrix<Bounds<Raw>>& directions, typename Raw::PrecisionType precision) {
    if (directions.row_size() == 0u || directions.column_size() == 0u) {
        throw std::invalid_argument("Explicit directional rows must be nonempty");
    }
    for (SizeType i = 0u; i != directions.row_size(); ++i) {
        bool nonzero = false;
        for (SizeType j = 0u; j != directions.column_size(); ++j) {
            const Bounds<Raw> entry = directions[i][j];
            if (entry.lower_raw().precision() != precision || entry.upper_raw().precision() != precision ||
                !IntegrationDetail::finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                throw std::invalid_argument("Explicit directional coefficients must be finite exact points");
            }
            nonzero = nonzero || entry.lower_raw() != Raw(0u, precision);
        }
        if (!nonzero) {
            throw std::invalid_argument("Explicit directional rows must be nonzero");
        }
    }
}
} // namespace

Void IntegratorBase::set_directional_directions(const Matrix<FloatDPBounds>& directions) {
    validate_directional_rows<FloatDP>(directions, dp);
    _native_directional_directions.reset();
    _directional_directions = directions;
}

Void IntegratorBase::set_native_directional_directions(const Matrix<FloatMPBounds>& directions) {
    if (directions.row_size() == 0u || directions.column_size() == 0u)
        throw std::invalid_argument("Explicit directional rows must be nonempty");
    const auto precision = FloatMPBounds(directions[0u][0u]).precision();
    validate_directional_rows<FloatMP>(directions, precision);
    _directional_directions.reset();
    _native_directional_directions = directions;
}

Void IntegratorBase::_validate_directional_request(
    const ValidatedIntegrationRequest& request, const FloatMP* native_limit) const {
    const auto validate = [&]<class Raw>(const std::optional<Matrix<Bounds<Raw>>>& rows,
        typename Raw::PrecisionType precision) {
        const auto dimension = request.initial().dimension();
        if (rows) {
            if (rows->column_size() != dimension)
                throw std::invalid_argument("Explicit directional rows must have the physical state dimension");
            validate_directional_rows<Raw>(*rows, precision);
        }
        using Scalar = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
        for (const auto& certificate : request._directional_continuations.template get<Raw>()) {
            const auto* endpoint = dynamic_cast<const Scalar*>(certificate.evolve_model.raw_pointer());
            if (endpoint == nullptr || endpoint->precision() != precision ||
                certificate.direction.column_size() != dimension)
                throw std::invalid_argument("Directional continuation and selected arithmetic differ");
            validate_directional_rows<Raw>(certificate.direction, precision);
        }
    };
    if (native_limit != nullptr) {
        if (_directional_directions || request._directional_continuations.has<FloatDP>())
            throw std::invalid_argument("DP directional rows or continuation require DP dispatch");
        validate.template operator()<FloatMP>(_native_directional_directions, native_limit->precision());
    } else {
        if (_native_directional_directions || request._directional_continuations.has<FloatMP>())
            throw std::invalid_argument("MP directional rows or continuation require MP dispatch");
        validate.template operator()<FloatDP>(_directional_directions, dp);
    }
}

Void IntegratorBase::_attach_directional_continuation(
    const ValidatedIntegrationRequest& request, ValidatedIntegrationStep& result,
    const SymbolicTaylorState* symbolic_initial) const {
    _attach_native_directional_continuation<FloatDP>(request, result, dp, symbolic_initial);
}

template<class Raw>
Void IntegratorBase::_attach_native_directional_continuation(
    const ValidatedIntegrationRequest& request, ValidatedIntegrationStep& result,
    typename Raw::PrecisionType precision, const SymbolicRemainderPolicy::Function<Raw>* symbolic_initial) const {
    using NativeScalar = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    using NativeVector = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using NativeState = SymbolicRemainderPolicy::Function<Raw>;
    using NativeContinuation = TypedDirectionalContinuation<Raw>;
    using X = Bounds<Raw>;
    using Proof = std::pair<Matrix<X>, IntegrationDetail::TypedDirectionalFlowIncrements<Raw>>;
    const auto& previous_certificates = request._directional_continuations.template get<Raw>();
    const Matrix<X>* rows = nullptr;
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        if (_directional_directions) rows = &*_directional_directions;
    } else {
        if (_native_directional_directions) rows = &*_native_directional_directions;
    }
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (!result.has_evolve_model() || !result.has_reach_models() || !result.reach_time_index()) {
        return;
    }
    const auto* endpoint = dynamic_cast<const NativeVector*>(result.evolve_model().raw_pointer());
    if (endpoint == nullptr || endpoint->precision() != precision) {
        return;
    }

    const auto* previous_dynamic = [&]() -> const NativeContinuation* {
        for (const auto& certificate: previous_certificates) {
            if (certificate.dynamically_selected) return &certificate;
        }
        return nullptr;
    }();
    const auto find_previous = [&](const Matrix<X>& direction) -> const NativeContinuation* {
        for (const auto& certificate: previous_certificates) {
            if (same_direction(certificate.direction, direction)) return &certificate;
        }
        return nullptr;
    };

    // Each optional proof is isolated from other rows and the physical step.
    const auto certify = [&](const Matrix<X>* specified, bool dynamic) -> std::optional<NativeContinuation> {
        try {
            const auto prove = [&](const NativeVector* native_conditioning) -> std::optional<Proof> {
                if (field == nullptr) {
                    if constexpr (std::is_same_v<Raw, FloatDP>)
                        return certify_inclusion_direction(request, result, native_conditioning, specified, dynamic ? previous_dynamic : nullptr);
                    else
                        return std::nullopt;
                }
                auto direction = [&] {
                    if (specified != nullptr) {
                        return std::optional(*specified);
                    }
                    if (previous_dynamic != nullptr) {
                        return std::optional(previous_dynamic->direction);
                    }
                    if constexpr (std::is_same_v<Raw, FloatDP>) {
                        const auto physical = cast_exact_box(result.reach());
                        const auto arguments = native_conditioning != nullptr
                            ? cast_exact_box(UpperBoxType(IntegrationDetail::conditioned_directional_arguments<Raw>(
                                *field, physical, result.initial_time(), result.final_time(),
                                *native_conditioning, TrivialSweeper<Raw>(precision)).range()))
                            : IntegrationDetail::directional_field_domain(result, physical, result.initial_time(), result.final_time());
                        return IntegrationDetail::choose_near_null_direction<Raw>(exponential_linear_part(*field, arguments), precision);
                    } else {
                        const auto& box = result.template native_reach<Raw>();
                        const auto physical = IntegrationDetail::outward_function_chart(box, precision);
                        Vector<X> arguments(field->argument_size(), precision);
                        if (native_conditioning != nullptr) {
                            const auto coordinates = IntegrationDetail::conditioned_directional_arguments<Raw>(
                                *field, physical, result.initial_time(), result.final_time(),
                                *native_conditioning, TrivialSweeper<Raw>(precision));
                            const auto evaluation = IntegrationDetail::directional_evaluation_arguments<Raw>(
                                coordinates.domain(), box, result.initial_time(), result.final_time(), true, precision);
                            arguments = coordinates(evaluation);
                        } else {
                            const auto domain = IntegrationDetail::directional_field_domain(
                                result, physical, result.initial_time(), result.final_time());
                            arguments = IntegrationDetail::directional_evaluation_arguments<Raw>(
                                domain, box, result.initial_time(), result.final_time(), result.has_explicit_time(), precision);
                        }
                        return IntegrationDetail::choose_near_null_direction<Raw>(
                            exponential_linear_part(*field, arguments, precision), precision);
                    }
                }();
                if (!direction) {
                    return std::nullopt;
                }
                auto increments = IntegrationDetail::integrate_directional_observable<Raw>(
                    *field, result, *direction, precision, 5u, native_conditioning);
                if (!increments) {
                    return std::nullopt;
                }
                return Proof{std::move(*direction), std::move(*increments)};
            };
            // Keep the conditioning patch alive throughout the proof without
            // an optional owning FunctionPatch (GCC 13 Release diagnostic).
            auto proof = [&]() -> std::optional<Proof> {
                if (!request.has_external_conditioning()) {
                    return prove(nullptr);
                }
                const auto conditioning = join(request.initial_clock(), request.parameter_mapping());
                const auto* native_conditioning = dynamic_cast<const NativeVector*>(conditioning.raw_pointer());
                if (field != nullptr && native_conditioning == nullptr) {
                    return std::nullopt;
                }
                return prove(native_conditioning);
            }();
            if (!proof) {
                return std::nullopt;
            }
            auto& [direction, increments] = *proof;
            const auto* previous = find_previous(direction);

            auto initial_observable = [&]() -> std::optional<NativeScalar> {
                if (previous) {
                    const auto* scalar = dynamic_cast<const NativeScalar*>(previous->evolve_model.raw_pointer());
                    if (scalar != nullptr && scalar->precision() == precision) {
                        return *scalar;
                    }
                    return std::nullopt;
                }
                if (symbolic_initial != nullptr) {
                    return project_observable<Raw>(direction, *symbolic_initial);
                }
                if (!request.has_initial_mapping()) {
                    const auto domain = product(request.initial(), request.constant_parameter_domain());
                    return project_observable<Raw>(direction, NativeVector::projection(
                                                             domain, range(0u, endpoint->result_size()), TrivialSweeper<Raw>(precision)));
                }
                const auto* physical = dynamic_cast<const NativeVector*>(request.initial_mapping().raw_pointer());
                if (physical != nullptr && physical->precision() == precision) {
                    return project_observable<Raw>(direction, *physical);
                }
                return std::nullopt;
            }();
            if (!initial_observable) {
                return std::nullopt;
            }
            const auto initial_domain = initial_observable->domain();
            const auto endpoint_domain = endpoint->domain();
            if ((field != nullptr && endpoint_domain.dimension() != initial_domain.dimension()) ||
                !extends_parameter_domain(endpoint_domain, initial_domain)) {
                return std::nullopt;
            }
            const SizeType time_index = *result.reach_time_index();
            const auto propagate = [&](NativeScalar carried, const X& increment, const NativeVector& physical,
                                       const NativeState* symbolic) {
                if (field == nullptr) {
                    // A direct projection of an inclusion map can have zero
                    // Taylor error while varying with every fresh input axis.
                    // Keep the bound proved for all admissible selections.
                    carried.model() += increment;
                    const auto enclosure = carried.range();
                    if (!IntegrationDetail::finite_interval(X(enclosure.lower_bound().raw(), enclosure.upper_bound().raw()))) {
                        throw std::overflow_error("Nonfinite directional inclusion bound");
                    }
                    return carried;
                }
                auto projected = symbolic != nullptr ? project_observable<Raw>(direction, *symbolic)
                                                     : project_observable<Raw>(direction, physical);
                return propagate_observable<Raw>(std::move(carried), increment, std::move(projected));
            };

            const auto* symbolic_result = result.template native_symbolic_continuation<Raw>();
            List<ValidatedScalarMultivariateFunctionPatch> reaches;
            SizeType slab = 0u;
            for (const auto& model: result.reach_models()) {
                const auto& physical = dynamic_cast<const NativeVector&>(*model.raw_pointer());
                const auto domain = physical.domain();
                if (!extends_parameter_domain(IntegrationDetail::directional_parameter_domain(domain, time_index), initial_domain)) {
                    return std::nullopt;
                }
                auto carried = lift_observable<Raw>(*initial_observable, domain, time_index);
                const auto* symbolic = symbolic_result != nullptr ? &symbolic_result->reach_models()[slab] : nullptr;
                reaches.append(ValidatedScalarMultivariateFunctionPatch(
                    propagate(std::move(carried), increments.tube[slab], physical, symbolic)));
                ++slab;
            }
            auto carried = lift_observable<Raw>(*initial_observable, endpoint_domain, endpoint_domain.dimension());
            const auto* symbolic = symbolic_result != nullptr ? &symbolic_result->evolve_model() : nullptr;
            auto evolve = propagate(std::move(carried), increments.endpoint, *endpoint, symbolic);
            return NativeContinuation{std::move(direction), std::move(reaches),
                                           ValidatedScalarMultivariateFunctionPatch(std::move(evolve)), dynamic};
        } catch (const NotImplemented&) {
            // The field does not supply the required Taylor or differential evaluation.
        } catch (const std::invalid_argument&) {
            // The direction heuristic could not use this linearization domain.
        } catch (const DomainException&) {
            // The extra proof could not evaluate the field on its slab box.
        } catch (const BoundingNotFoundException&) {
            // The direction heuristic could not compute a finite Jacobian.
        } catch (const std::overflow_error&) {
            // Directional arithmetic could not produce finite bounds.
        }
        return std::nullopt;
    };

    List<NativeContinuation> certificates;
    if (_directional_continuation_enabled) {
        if (auto certificate = certify(nullptr, true)) {
            certificates.append(std::move(*certificate));
        }
    }
    if (rows) {
        for (SizeType i = 0u; i != rows->row_size(); ++i) {
            Matrix<X> direction(1u, rows->column_size(), X(0u, precision));
            for (SizeType j = 0u; j != direction.column_size(); ++j) {
                direction[0u][j] = (*rows)[i][j];
            }
            bool duplicate = false;
            for (const auto& certificate: certificates) {
                duplicate = duplicate || same_direction(certificate.direction, direction);
            }
            if (!duplicate) {
                if (auto certificate = certify(&direction, false)) {
                    certificates.append(std::move(*certificate));
                }
            }
        }
    }
    if (!certificates.empty()) {
        result._directional_continuations.template set<Raw>(std::move(certificates));
    }
}

template Void IntegratorBase::_attach_native_directional_continuation<FloatMP>(
    const ValidatedIntegrationRequest&, ValidatedIntegrationStep&, MultiplePrecision,
    const SymbolicRemainderPolicy::Function<FloatMP>*) const;

} // namespace Ariadne
