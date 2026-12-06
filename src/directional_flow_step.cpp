/***************************************************************************
 *            src/directional_flow_step.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/directional_flow_step.cpp
 *  @brief Certified directional continuation of ordinary physical steps.
 */

#include "directional_flow_certificate.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/validated_step_integrator.hpp"

namespace Ariadne {
namespace {

using ScalarPatch = ValidatedScalarMultivariateTaylorFunctionModelDP;
using VectorPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

ScalarPatch project_observable(const Matrix<FloatDPBounds>& direction, VectorPatch physical) {
    physical.set_properties(TrivialSweeper<FloatDP>(dp));
    const auto projected = IntegrationDetail::coefficient_matrix_product(direction, physical);
    return ScalarPatch(projected.domain(), projected.model(0u));
}

// Both models enclose the same scalar observable on the same domain. A
// uniform integral can lose parameter dependence when the field drifts.
ScalarPatch propagate_observable(const Matrix<FloatDPBounds>& direction, const VectorPatch& physical,
                                 ScalarPatch carried, const FloatDPBounds& increment) {
    carried.model() += increment;
    auto projected = project_observable(direction, physical);
    if (carried.model().error().raw() <= projected.model().error().raw() &&
        IntegrationDetail::finite_interval(cast_singleton(carried.range()))) {
        return carried;
    }
    return projected;
}

} // namespace

Void IntegratorBase::_attach_directional_continuation(
    const ValidatedIntegrationRequest& request, ValidatedIntegrationStep& result) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (field == nullptr || request.has_explicit_time() || !result.has_evolve_model() ||
        !result.has_reach_models() || !result.reach_time_index()) {
        return;
    }
    const auto* endpoint = dynamic_cast<const VectorPatch*>(result.evolve_model().raw_pointer());
    if (endpoint == nullptr) {
        return;
    }

    // Directional certification is optional. Its failure leaves the
    // previously validated physical result and its accepted duration intact.
    try {
        const auto& previous = request._directional_continuation;
        auto direction = previous ? std::optional(previous->direction)
                                  : IntegrationDetail::choose_near_null_direction(
                                        exponential_linear_part(*field, cast_exact_box(result.reach())));
        if (!direction) {
            return;
        }
        const auto increments = IntegrationDetail::integrate_directional_observable(*field, result, *direction);
        if (!increments) {
            return;
        }

        const auto initial_observable = [&]() -> std::optional<ScalarPatch> {
            if (previous) {
                const auto* scalar = dynamic_cast<const ScalarPatch*>(previous->evolve_model.raw_pointer());
                if (scalar != nullptr) {
                    return *scalar;
                }
                return std::nullopt;
            }
            if (!request.has_initial_mapping()) {
                return project_observable(*direction,
                                          VectorPatch::identity(request.initial(), TrivialSweeper<FloatDP>(dp)));
            }
            const auto* physical = dynamic_cast<const VectorPatch*>(request.initial_mapping().raw_pointer());
            if (physical != nullptr) {
                return project_observable(*direction, *physical);
            }
            return std::nullopt;
        }();
        if (!initial_observable || not(initial_observable->domain() == endpoint->domain())) {
            return;
        }

        List<ValidatedScalarMultivariateFunctionPatch> reaches;
        SizeType slab = 0u;
        for (const auto& model: result.reach_models()) {
            const auto& physical = dynamic_cast<const VectorPatch&>(*model.raw_pointer());
            const auto domain = physical.domain();
            const auto carried = embed(BoxDomainType(0u), *initial_observable,
                                       BoxDomainType(1u, domain[*result.reach_time_index()]));
            reaches.append(ValidatedScalarMultivariateFunctionPatch(
                propagate_observable(*direction, physical, carried, increments->tube[slab++])));
        }
        auto evolve = propagate_observable(*direction, *endpoint, *initial_observable, increments->endpoint);
        result._directional_continuation = std::make_shared<const DirectionalContinuation>(
            DirectionalContinuation{std::move(*direction), std::move(reaches),
                                    ValidatedScalarMultivariateFunctionPatch(std::move(evolve))});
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
}

} // namespace Ariadne
