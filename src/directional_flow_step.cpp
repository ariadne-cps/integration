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

using ScalarPatch = ValidatedScalarMultivariateTaylorFunctionModelDP;
using VectorPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

ScalarPatch project_observable(const Matrix<FloatDPBounds>& direction, VectorPatch physical) {
    physical.set_properties(TrivialSweeper<FloatDP>(dp));
    const auto projected = IntegrationDetail::coefficient_matrix_product(direction, physical);
    return ScalarPatch(projected.domain(), projected.model(0u));
}

ScalarPatch project_observable(const Matrix<FloatDPBounds>& direction,
                               const SymbolicTaylorState& physical) {
    // Apply the row before converting the correlated remainder to a scalar interval.
    const auto projected = physical.linear_image(direction).materialize();
    return ScalarPatch(projected.domain(), projected.model(0u));
}

// Every inclusion patch keeps the incoming arguments as a prefix after
// removing time. Reach and endpoint can append different free inputs.
bool extends_parameter_domain(const BoxDomainType& extended, const BoxDomainType& initial) {
    return extended.dimension() >= initial.dimension() &&
           static_cast<bool>(extended[range(0u, initial.dimension())] == initial);
}

ScalarPatch lift_observable(const ScalarPatch& observable, const BoxDomainType& domain,
                            SizeType time_index) {
    const SizeType m = observable.argument_size();
    if (time_index >= m) {
        return m == domain.dimension()
                 ? observable
                 : embed(BoxDomainType(0u), observable, domain[range(m, domain.dimension())]);
    }
    const auto properties = observable.properties();
    const auto before = VectorPatch::projection(domain, range(0u, time_index), properties);
    const auto after = VectorPatch::projection(domain, range(time_index + 1u, m + 1u), properties);
    return compose(observable, join(before, after));
}

// Both models enclose the same scalar observable on the same domain. A
// uniform integral can lose parameter dependence when the field drifts.
ScalarPatch propagate_observable(ScalarPatch carried, const FloatDPBounds& increment, ScalarPatch projected) {
    carried.model() += increment;
    if (carried.model().error().raw() <= projected.model().error().raw() &&
        IntegrationDetail::finite_interval(cast_singleton(carried.range()))) {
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

bool same_direction(const Matrix<FloatDPBounds>& left, const Matrix<FloatDPBounds>& right) {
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

Void IntegratorBase::set_directional_directions(const Matrix<FloatDPBounds>& directions) {
    if (directions.row_size() == 0u || directions.column_size() == 0u) {
        throw std::invalid_argument("Explicit directional rows must be nonempty");
    }
    for (SizeType i = 0u; i != directions.row_size(); ++i) {
        bool nonzero = false;
        for (SizeType j = 0u; j != directions.column_size(); ++j) {
            const FloatDPBounds entry = directions[i][j];
            if (!IntegrationDetail::finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                throw std::invalid_argument("Explicit directional coefficients must be finite exact points");
            }
            nonzero = nonzero || entry.lower_raw() != FloatDP(0u, dp);
        }
        if (!nonzero) {
            throw std::invalid_argument("Explicit directional rows must be nonzero");
        }
    }
    _directional_directions = directions;
}

Void IntegratorBase::_attach_directional_continuation(
    const ValidatedIntegrationRequest& request, ValidatedIntegrationStep& result,
    const SymbolicTaylorState* symbolic_initial) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (!result.has_evolve_model() || !result.has_reach_models() || !result.reach_time_index()) {
        return;
    }
    const auto* endpoint = dynamic_cast<const VectorPatch*>(result.evolve_model().raw_pointer());
    if (endpoint == nullptr) {
        return;
    }

    const auto* previous_dynamic = [&]() -> const DirectionalContinuation* {
        if (request._directional_continuations) {
            for (const auto& certificate: *request._directional_continuations) {
                if (certificate.dynamically_selected) {
                    return &certificate;
                }
            }
        }
        return nullptr;
    }();
    const auto find_previous = [&](const Matrix<FloatDPBounds>& direction) -> const DirectionalContinuation* {
        if (request._directional_continuations) {
            for (const auto& certificate: *request._directional_continuations) {
                if (same_direction(certificate.direction, direction)) {
                    return &certificate;
                }
            }
        }
        return nullptr;
    };

    // Each optional proof is isolated from other rows and the physical step.
    const auto certify = [&](const Matrix<FloatDPBounds>* specified, bool dynamic) -> std::optional<DirectionalContinuation> {
        try {
            const auto prove = [&](const VectorPatch* native_conditioning) -> std::optional<DirectionalProof> {
                if (field == nullptr) {
                    return certify_inclusion_direction(request, result, native_conditioning, specified, dynamic ? previous_dynamic : nullptr);
                }
                auto direction = [&] {
                    if (specified != nullptr) {
                        return std::optional(*specified);
                    }
                    if (previous_dynamic != nullptr) {
                        return std::optional(previous_dynamic->direction);
                    }
                    const auto physical = cast_exact_box(result.reach());
                    const auto arguments = native_conditioning != nullptr
                                             ? cast_exact_box(UpperBoxType(IntegrationDetail::conditioned_directional_arguments<FloatDP>(
                                                                               *field, physical, result.initial_time(), result.final_time(),
                                                                               *native_conditioning, TrivialSweeper<FloatDP>(dp))
                                                                               .range()))
                                             : IntegrationDetail::directional_field_domain(result, physical, result.initial_time(), result.final_time());
                    return IntegrationDetail::choose_near_null_direction(exponential_linear_part(*field, arguments));
                }();
                if (!direction) {
                    return std::nullopt;
                }
                auto increments = IntegrationDetail::integrate_directional_observable(
                    *field, result, *direction, 5u, native_conditioning);
                if (!increments) {
                    return std::nullopt;
                }
                return DirectionalProof{std::move(*direction), std::move(*increments)};
            };
            // Keep the conditioning patch alive throughout the proof without
            // an optional owning FunctionPatch (GCC 13 Release diagnostic).
            auto proof = [&]() -> std::optional<DirectionalProof> {
                if (!request.has_external_conditioning()) {
                    return prove(nullptr);
                }
                const auto conditioning = join(request.initial_clock(), request.parameter_mapping());
                const auto* native_conditioning = dynamic_cast<const VectorPatch*>(conditioning.raw_pointer());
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

            auto initial_observable = [&]() -> std::optional<ScalarPatch> {
                if (previous) {
                    const auto* scalar = dynamic_cast<const ScalarPatch*>(previous->evolve_model.raw_pointer());
                    if (scalar != nullptr) {
                        return *scalar;
                    }
                    return std::nullopt;
                }
                if (symbolic_initial != nullptr) {
                    return project_observable(direction, *symbolic_initial);
                }
                if (!request.has_initial_mapping()) {
                    const auto domain = product(request.initial(), request.constant_parameter_domain());
                    return project_observable(direction, VectorPatch::projection(
                                                             domain, range(0u, endpoint->result_size()), TrivialSweeper<FloatDP>(dp)));
                }
                const auto* physical = dynamic_cast<const VectorPatch*>(request.initial_mapping().raw_pointer());
                if (physical != nullptr) {
                    return project_observable(direction, *physical);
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
            const auto propagate = [&](ScalarPatch carried, const FloatDPBounds& increment, const VectorPatch& physical,
                                       const SymbolicTaylorState* symbolic) {
                if (field == nullptr) {
                    // A direct projection of an inclusion map can have zero
                    // Taylor error while varying with every fresh input axis.
                    // Keep the bound proved for all admissible selections.
                    carried.model() += increment;
                    if (!IntegrationDetail::finite_interval(cast_singleton(carried.range()))) {
                        throw std::overflow_error("Nonfinite directional inclusion bound");
                    }
                    return carried;
                }
                auto projected = symbolic != nullptr ? project_observable(direction, *symbolic)
                                                     : project_observable(direction, physical);
                return propagate_observable(std::move(carried), increment, std::move(projected));
            };

            const auto* symbolic_result = result.symbolic_continuation();
            List<ValidatedScalarMultivariateFunctionPatch> reaches;
            SizeType slab = 0u;
            for (const auto& model: result.reach_models()) {
                const auto& physical = dynamic_cast<const VectorPatch&>(*model.raw_pointer());
                const auto domain = physical.domain();
                if (!extends_parameter_domain(IntegrationDetail::directional_parameter_domain(domain, time_index), initial_domain)) {
                    return std::nullopt;
                }
                auto carried = lift_observable(*initial_observable, domain, time_index);
                const auto* symbolic = symbolic_result != nullptr ? &symbolic_result->reach_models()[slab] : nullptr;
                reaches.append(ValidatedScalarMultivariateFunctionPatch(
                    propagate(std::move(carried), increments.tube[slab], physical, symbolic)));
                ++slab;
            }
            auto carried = lift_observable(*initial_observable, endpoint_domain, endpoint_domain.dimension());
            const auto* symbolic = symbolic_result != nullptr ? &symbolic_result->evolve_model() : nullptr;
            auto evolve = propagate(std::move(carried), increments.endpoint, *endpoint, symbolic);
            return DirectionalContinuation{std::move(direction), std::move(reaches),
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

    List<DirectionalContinuation> certificates;
    if (_directional_continuation_enabled) {
        if (auto certificate = certify(nullptr, true)) {
            certificates.append(std::move(*certificate));
        }
    }
    if (_directional_directions) {
        for (SizeType i = 0u; i != _directional_directions->row_size(); ++i) {
            Matrix<FloatDPBounds> direction(1u, _directional_directions->column_size(), FloatDPBounds(0u, dp));
            for (SizeType j = 0u; j != direction.column_size(); ++j) {
                direction[0u][j] = (*_directional_directions)[i][j];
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
        result._directional_continuations = std::make_shared<const List<DirectionalContinuation>>(std::move(certificates));
    }
}

} // namespace Ariadne
