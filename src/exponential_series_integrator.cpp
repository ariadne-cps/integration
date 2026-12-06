/***************************************************************************
 *            src/exponential_series_integrator.cpp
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

/** @file src/exponential_series_integrator.cpp
 *  @brief A posteriori exponential series solver and residual refinement.
 */

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "algebra/matrix_semigroup.hpp"
#include "function/taylor_function.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/posterior_correction.hpp"
#include "state_jacobian_bound.hpp"
#include "vector_posterior_correction.hpp"
#include "directional_posterior_correction.hpp"
#include "graded_flow_candidate.hpp"
#include "exponential_output_compression.hpp"
#include "exponential_coefficient_matrix.hpp"

namespace Ariadne {
namespace {

using X = FloatDPBounds;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using S = ValidatedScalarMultivariateTaylorFunctionModelDP;

using IntegrationDetail::finite_interval;
using IntegrationDetail::CorrectionVector;
using IntegrationDetail::ComparisonSlabRadii;
using IntegrationDetail::certify_comparison_slab;
using IntegrationDetail::ExponentialProfileTimer;

//! \brief Require the native representation produced by the reference kernel.
const P& native_reference(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* concrete = dynamic_cast<const P*>(patch.raw_pointer());
    if (concrete == nullptr) {
        throw std::logic_error("Exponential reference is not a native DP Taylor patch");
    }
    return *concrete;
}

//! \brief Bound the infinity norm of a native patch's entire range.
FloatDP range_radius(const P& patch) {
    const auto values = patch.range();
    FloatDP result(0u, dp);
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        const X value = cast_singleton(values[i]);
        if (!finite_interval(value)) {
            throw FlowTimeStepException("Nonfinite exponential residual range");
        }
        const auto entry = abs(value).upper_raw();
        if (entry > result) {
            result = entry;
        }
    }
    return result;
}

//! \brief Enclose the reference patch, its point polynomial and correction ball.
//! \details Native symmetric remainder enclosures contain both the exact
//! reference and its polynomial. The outward-expanded box is convex.
ExactBoxType correction_domain(const UpperBoxType& reference, const FloatDP& radius) {
    const auto reference_box = cast_exact_box(reference);
    ExactBoxType result(reference.dimension());
    for (SizeType i = 0u; i != reference.dimension(); ++i) {
        const X value = cast_singleton(reference_box[i]) + X(-radius, radius);
        if (!finite_interval(value)) {
            throw FlowTimeStepException("Nonfinite exponential correction domain");
        }
        result[i] = IntervalDomainType(value.lower_raw(), value.upper_raw());
    }
    return result;
}

//! \brief Choose the exact polynomial represented by the native coefficients.
//! \details This is candidate selection only. Every discarded remainder
//! must be accounted for by a separate certificate when used for validation.
P point_polynomial(P candidate) {
    if (!is_finite(candidate.error().raw())) {
        throw FlowTimeStepException("Nonfinite exponential candidate approximation");
    }
    for (SizeType i = 0u; i != candidate.result_size(); ++i) {
        candidate.model(i).set_error(0u);
    }
    (void)range_radius(candidate);
    return candidate;
}

//! \brief Construct physical state coordinates on the state/parameter domain.
P state_identity(const ExactBoxType& domain, SizeType dimension,
                 const Sweeper<FloatDP>& sweeper) {
    return domain.dimension() == dimension ? P::identity(domain, sweeper)
        : P::projection(domain, range(0u, dimension), sweeper);
}

//! \brief Numerical metadata for the timed or autonomous equation.
//! \details The reference's internal time coordinate is last. Physical
//! field arguments always put the absolute time before fixed parameters.
struct EquationCoordinates {
    bool timed;
    StepSizeType initial_time;
    ExactBoxType parameters;
};

//! \brief Lift a state enclosure to the field's argument box on one slab.
ExactBoxType field_box(const ExactBoxType& state, const EquationCoordinates& coordinates,
                       const StepSizeType& left, const StepSizeType& right) {
    if (!coordinates.timed) {
        return state;
    }
    return product(state, to_time_bounds(coordinates.initial_time + left,
                                        coordinates.initial_time + right), coordinates.parameters);
}

//! \brief Compose the physical field with a state patch and absolute clock.
//! \details The clock and parameters are not perturbed by state corrections.
//! Their original coordinate maps are used in each residual evaluation.
P compose_equation_field(const ValidatedVectorMultivariateFunction& field,
                         const P& state, const EquationCoordinates& coordinates, const S& clock) {
    if (!coordinates.timed) {
        return compose(field, state);
    }
    auto arguments = join(state, clock);
    const auto domain = state.domain();
    const SizeType n = state.result_size();
    for (SizeType j = 0u; j != coordinates.parameters.dimension(); ++j) {
        arguments = join(arguments, S::coordinate(domain, n + j, state.properties()));
    }
    return compose(field, arguments);
}

//! \brief Form the residual using a state patch and the corresponding absolute clock.
P residual_value(const ValidatedVectorMultivariateFunction& field, const Matrix<X>& linear,
                 const P& state, const EquationCoordinates& coordinates, const S& clock) {
    return compose_equation_field(field, state, coordinates, clock) - linear * state;
}

//! \brief Construct a polynomial candidate for the residual at one time node.
//! \details No claim about its error between nodes is made here.
P residual_sample(const ValidatedVectorMultivariateFunction& field,
                  const Matrix<X>& linear, P state,
                  const Sweeper<FloatDP>& spatial_sweeper,
                  const EquationCoordinates& coordinates, const StepSizeType& elapsed) {
    state.set_properties(spatial_sweeper);
    if (!coordinates.timed) {
        return compose(field, state) - linear * state;
    }
    const auto clock = S::constant(state.domain(), X(coordinates.initial_time + elapsed, dp),
                                   spatial_sweeper);
    return residual_value(field, linear, state, coordinates, clock);
}

//! \brief Interpolate residual samples in normalized time by Lagrange polynomials.
//! \details Choose dyadic nodes including both endpoints. All coefficient
//! computations are performed in native Taylor arithmetic. Only the point
//! polynomial part of the resulting coefficients defines the next reference;
//! the independent defect certificate, not interpolation accuracy, validates it.
//! The returned coefficients are in the divided-power convention j!*[u^j].
std::vector<P> interpolate_residual(
    const ValidatedVectorMultivariateFunction& field, const Matrix<X>& linear,
    const ExactBoxType& initial, const ValidatedIntegrationStep& reference,
    const Sweeper<FloatDP>& spatial_sweeper, unsigned forcing_degree,
    const EquationCoordinates& coordinates) {
    const auto duration = reference.time_step();
    StepSizeType spacing = duration;
    for (unsigned count = 1u; count < forcing_degree; count *= 2u) {
        spacing = hlf(spacing);
    }
    std::vector<X> nodes;
    std::vector<P> samples;
    StepSizeType elapsed(0u);
    const auto identity = state_identity(initial, linear.row_size(), spatial_sweeper);
    for (unsigned j = 0u; j <= forcing_degree; ++j) {
        if (j == forcing_degree) {
            elapsed = duration;
        }
        nodes.push_back(X(elapsed, dp) / X(duration, dp));
        if (j == 0u) {
            samples.push_back(residual_sample(field, linear, identity, spatial_sweeper, coordinates, elapsed));
        } else if (j == forcing_degree) {
            samples.push_back(residual_sample(field, linear, native_reference(reference.evolve_model()),
                                              spatial_sweeper, coordinates, elapsed));
        } else {
            const auto sections = reference.reach_sections(reference.initial_time() + elapsed);
            samples.push_back(residual_sample(field, linear, native_reference(sections[0u]),
                                              spatial_sweeper, coordinates, elapsed));
        }
        elapsed += spacing;
    }
    const X zero(0u, dp);
    const X one(1u, dp);
    const SizeType count = static_cast<SizeType>(forcing_degree) + 1u;
    std::vector<P> coefficients(count, zero * identity);
    for (SizeType j = 0u; j != count; ++j) {
        std::vector<X> weights{one};
        for (SizeType i = 0u; i != count; ++i) {
            if (i == j) {
                continue;
            }
            const X denominator = nodes[j] - nodes[i];
            if (!finite_interval(denominator) ||
                (denominator.lower_raw() <= zero.lower_raw() &&
                 denominator.upper_raw() >= zero.upper_raw())) {
                throw FlowTimeStepException("Exponential interpolation nodes are indistinguishable");
            }
            std::vector<X> next(weights.size() + 1u, zero);
            for (SizeType k = 0u; k != weights.size(); ++k) {
                next[k] -= (nodes[i] * weights[k]) / denominator;
                next[k + 1u] += weights[k] / denominator;
            }
            weights = std::move(next);
        }
        for (SizeType k = 0u; k != count; ++k) {
            coefficients[k] = coefficients[k] + weights[k] * samples[j];
        }
    }
    X factorial(1u, dp);
    const Sweeper<FloatDP> reference_sweeper = TrivialSweeper<FloatDP>(dp);
    for (SizeType k = 0u; k != count; ++k) {
        if (k != 0u) {
            factorial *= X(static_cast<unsigned>(k), dp);
        }
        auto coefficient = factorial * coefficients[k];
        coefficient.set_properties(reference_sweeper);
        coefficients[k] = point_polynomial(std::move(coefficient));
    }
    return coefficients;
}

//! \brief Evaluate the exact divided-power forcing polynomial on a reference slab.
P forcing_on_slab(const std::vector<P>& forcing, const P& reference,
                  const StepSizeType& duration) {
    const auto domain = reference.domain();
    const SizeType time_index = forcing.front().argument_size();
    const auto normalized_time = S::coordinate(domain, time_index, reference.properties()) / X(duration, dp);
    auto result = embed(forcing.back(), domain[time_index]);
    for (SizeType j = forcing.size() - 1u; j != 0u; --j) {
        result = embed(forcing[j - 1u], domain[time_index]) +
                 (normalized_time / X(static_cast<unsigned>(j), dp)) * result;
    }
    return result;
}

//! \brief Add a certified correction once, preserving native polynomial data.
ValidatedVectorMultivariateFunctionPatch corrected(
    const ValidatedVectorMultivariateFunctionPatch& patch,
    const CorrectionVector& radii, const FloatDP& tolerance) {
    auto result = native_reference(patch);
    if (radii.size() != result.result_size()) {
        throw std::logic_error("Exponential correction dimension mismatch");
    }
    for (SizeType i = 0u; i != result.result_size(); ++i) {
        result.model(i).set_error(result.model(i).error() + P::ErrorType(radii[i]));
    }
    if (!is_finite(result.error().raw()) || result.error().raw() > tolerance) {
        throw FlowTimeStepException("Exponential flow exceeds the requested accuracy");
    }
    // A finite uniform error does not by itself ensure a finite range.
    (void)range_radius(result);
    return ValidatedVectorMultivariateFunctionPatch(result);
}

//! \brief Sparsify only the selected, independently certified output maps.
//! \details Preserve original sweepers, domain, time metadata and independent
//! endpoint. Rebuild bounds from the compressed models. A request's explicit
//! bounding box is checked by the caller before replacing the original step.
ValidatedIntegrationStep compress_certified_output(
    const ValidatedIntegrationStep& original, const FloatDP& limit) {
    ExponentialProfileTimer timing(ExponentialProfileStage::OutputCompression);
    const FloatDP threshold = (X(limit)/X(1024u, dp)).lower_raw();
    if (!(threshold > FloatDP(0u, dp))) {
        return original;
    }
    const auto compress = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        auto result = native_reference(patch);
        bool changed = false;
        for (SizeType i = 0u; i != result.result_size(); ++i) {
            if (IntegrationDetail::compress_exponential_output_model(result.model(i), threshold, limit)) {
                changed = true;
            }
        }
        if (!changed) {
            return patch;
        }
        try {
            (void)range_radius(result);
        } catch (const FlowTimeStepException&) {
            return patch;
        }
        return ValidatedVectorMultivariateFunctionPatch(result);
    };
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& patch: original.reach_models()) {
        const auto reach = compress(patch);
        const UpperBoxType box(reach.range());
        tube = tube ? hull(*tube, box) : box;
        reaches.append(reach);
    }
    const auto endpoint = compress(original.evolve_model());
    return ValidatedIntegrationStep(original.time_step(), tube.value(), UpperBoxType(endpoint.range()),
        {}, std::move(reaches), endpoint, original.initial_time(), original.reach_time_index(),
        original.has_explicit_time(), original.constant_parameter_domain(), original.reach_time_offset());
}

//! \brief Propagate nonnegative convolution bounds with outward arithmetic.
//! \details For an upper bound W(a) at the left endpoint and a local
//! integrand bound w, W(t) <= M*W(a)+K*w throughout the slab;
//! M can be replaced by the endpoint semigroup bound at its right edge.
PosteriorCorrectionBounds advance_correction(const PosteriorCorrectionBounds& previous,
                                    const FloatDP& factor, const FloatDP& integral,
                                    const FloatDP& defect, const FloatDP& lipschitz) {
    const X next_defect = X(factor)*X(previous.defect) + X(integral)*X(defect);
    const X next_contraction = X(factor)*X(previous.contraction) + X(integral)*X(lipschitz);
    if (!finite_interval(next_defect) || !finite_interval(next_contraction)) {
        throw FlowTimeStepException("Nonfinite exponential correction convolution");
    }
    return {next_defect.upper_raw(), next_contraction.upper_raw()};
}

//! \brief A successful independently certified candidate and its maximum model error.
struct CertifiedCandidate {
    ValidatedIntegrationStep result;
    FloatDP maximum_error;
};

//! \brief Joint scalar and componentwise Jacobian bounds on the correction domain.
//! \details residual_abs bounds |D(f-L*x)| entrywise. comparison is the
//! point Metzler majorant of Df: upper diagonal, absolute off diagonal.
//! The same state Jacobian evaluation supplies both certificates.
struct ExponentialCorrectionJacobian {
    FloatDP infinity_norm;
    Matrix<X> residual_abs;
    Matrix<X> comparison;
    Matrix<X> state;
};

//! \brief Bound the two Jacobians without evaluating the field twice.
std::optional<ExponentialCorrectionJacobian> correction_jacobian(
    const ValidatedVectorMultivariateFunction& field, const BoxDomainType& arguments,
    const Matrix<X>& linear) {
    const auto jac = field.jacobian(cast_singleton(arguments));
    const SizeType n = linear.row_size();
    const X zero(0u, dp);
    ExponentialCorrectionJacobian result{
        zero.upper_raw(), Matrix<X>(n, n, zero), Matrix<X>(n, n, zero), Matrix<X>(n, n, zero)};
    for (SizeType i = 0u; i != n; ++i) {
        X row_sum(zero);
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = jac[i][j];
            if (!finite_interval(entry)) {
                return std::nullopt;
            }
            result.state[i][j] = entry;
            const X delta = entry - linear[i][j];
            if (!finite_interval(delta)) {
                return std::nullopt;
            }
            const X magnitude = abs(delta);
            row_sum += magnitude;
            result.residual_abs[i][j] = X(magnitude.upper_raw());
            result.comparison[i][j] = X(i == j ? entry.upper_raw() : abs(entry).upper_raw());
        }
        if (!finite_interval(row_sum)) {
            return std::nullopt;
        }
        if (row_sum.upper_raw() > result.infinity_norm) {
            result.infinity_norm = row_sum.upper_raw();
        }
    }
    return result;
}

//! \brief Certify the exact forced reference against the nonlinear ODE.
//! \details On each slab let Y be the native reference's point polynomial,
//! E its uniform representation error, p the exact forcing and eta a
//! validated bound for D(f-L*x) on the expanded reference range. Then
//! ||g(y)-p|| <= ||g(Y)-p|| + eta*E. The first term is evaluated by
//! validated Taylor composition, retaining dependencies and arithmetic errors.
//! The second term uses only the residual Jacobian, not the stiff L.
//! Accumulate both defect and Lipschitz convolutions with the semigroup.
//! A global or sequential slab-wise correction-ball self-map and contraction
//! certify every fixed initial point. Alternatively, componentwise differential
//! comparison with a Metzler majorant of Df gives a strict no-exit certificate,
//! using the same domain and defect. Both proofs are independent; take the
//! smaller certified radius in each coordinate. Slabs do not restart the ODE
//! or reference.
std::optional<CertifiedCandidate> certify_reference(
    const ValidatedVectorMultivariateFunction& field, const Matrix<X>& linear,
    const std::vector<P>& forcing, const ValidatedIntegrationStep& reference,
    const FloatDP& trial_radius, const FloatDP& limit, DegreeType evaluation_degree,
    const EquationCoordinates& coordinates) {
    const FloatDP zero(0u, dp);
    const auto logarithmic_norm = log_norm(linear);
    bool scalar_available = is_finite(logarithmic_norm.raw());
    // Retain the established scalar path for one-dimensional problems.
    bool comparison_available = linear.row_size() > 1u;
    std::vector<ComparisonSlabRadii> comparison_radii;
    comparison_radii.reserve(reference.reach_models().size());
    CorrectionVector incoming(linear.row_size(), zero);
    // Keep a single chart for all slabs of the exact forced reference.
    // The branch experiment applies only to multi-slab autonomous flows.
    std::optional<IntegrationDetail::DirectionalCorrectionChart> chart;
    if (!coordinates.timed && linear.row_size() > 1u && reference.reach_models().size() > 1u) {
        const auto row = IntegrationDetail::choose_near_null_direction(linear);
        if (row.has_value()) {
            chart = IntegrationDetail::directional_correction_chart(row.value());
        }
    }
    bool directional_available = chart.has_value();
    CorrectionVector directional_incoming(linear.row_size(), zero);
    std::vector<ComparisonSlabRadii> directional_radii;
    if (directional_available) {
        directional_radii.reserve(reference.reach_models().size());
    }
    const Sweeper<FloatDP> evaluation_sweeper = GradedSweeper<FloatDP>(dp, evaluation_degree);
    const auto duration = reference.time_step();
    const SizeType time_index = forcing.front().argument_size();
    std::vector<PosteriorSlabBounds> bounds;
    bounds.reserve(reference.reach_models().size());
    std::vector<PosteriorSlabTransferBounds> transfers;
    transfers.reserve(reference.reach_models().size());
    PosteriorCorrectionBounds previous{zero, zero};
    StepSizeType previous_end(0u);
    for (const auto& patch: reference.reach_models()) {
        const P& native = native_reference(patch);
        const auto domain = native.domain();
        const StepSizeType left(domain[time_index].lower_bound());
        const StepSizeType right(domain[time_index].upper_bound());
        if (left != previous_end || !(right > left)) {
            throw std::logic_error("Exponential reference slabs must be a contiguous ordered partition");
        }
        const auto jacobian = [&]() {
            ExponentialProfileTimer timing(ExponentialProfileStage::ResidualJacobian);
            const auto state_box = correction_domain(UpperBoxType(native.range()), trial_radius);
            return correction_jacobian(field, field_box(state_box, coordinates, left, right), linear);
        }();
        if (!jacobian.has_value()) {
            return std::nullopt;
        }
        CorrectionVector component_defect;
        CorrectionVector directional_defect;
        if (comparison_available) {
            component_defect.reserve(native.result_size());
        }
        const X local_defect = [&]() {
            ExponentialProfileTimer timing(ExponentialProfileStage::Defect);
            const auto polynomial = [&]() {
                ExponentialProfileTimer preparation_timing(ExponentialProfileStage::DefectPreparation);
                auto point = point_polynomial(native);
                point.set_properties(evaluation_sweeper);
                return point;
            }();
            const auto field_patch = [&]() {
                ExponentialProfileTimer composition_timing(ExponentialProfileStage::DefectFieldComposition);
                if (!coordinates.timed) {
                    return compose(field, polynomial);
                }
                const auto clock = S::coordinate(domain, time_index, evaluation_sweeper) +
                                   X(coordinates.initial_time, dp);
                return compose_equation_field(field, polynomial, coordinates, clock);
            }();
            const auto linear_patch = [&]() {
                ExponentialProfileTimer linear_timing(ExponentialProfileStage::DefectLinearProduct);
                return IntegrationDetail::coefficient_matrix_product(linear, polynomial);
            }();
            // Preserve the original left-associated validated subtraction.
            // Keep the forcing's original validated arithmetic and errors.
            const auto forcing_patch = [&]() {
                ExponentialProfileTimer forcing_timing(ExponentialProfileStage::DefectForcing);
                auto result = forcing_on_slab(forcing, native, duration);
                result.set_properties(evaluation_sweeper);
                return result;
            }();
            ExponentialProfileTimer range_timing(ExponentialProfileStage::DefectRange);
            const auto defect_patch = (field_patch - linear_patch) - forcing_patch;
            const auto values = defect_patch.range();
            if (directional_available) {
                // Apply the signed chart in coefficient space BEFORE range
                // evaluation. The reference representation error is charged
                // using T*(Df-L), not |T|*|Df-L|.
                const auto& transform = chart->forward;
                const auto projected = IntegrationDetail::coefficient_matrix_product(transform, defect_patch);
                const auto projected_values = projected.range();
                const Matrix<X> signed_residual = transform*(jacobian->state-linear);
                directional_defect.reserve(native.result_size());
                for (SizeType i = 0u; i != native.result_size(); ++i) {
                    X bound = abs(cast_singleton(projected_values[i]));
                    for (SizeType j = 0u; j != native.result_size(); ++j) {
                        bound += abs(signed_residual[i][j])*X(native.model(j).error().raw());
                    }
                    if (!finite_interval(bound)) {
                        directional_available = false;
                        break;
                    }
                    directional_defect.push_back(bound.upper_raw());
                }
            }
            FloatDP polynomial_defect(zero);
            for (SizeType i = 0u; i != native.result_size(); ++i) {
                const X value = cast_singleton(values[i]);
                if (!finite_interval(value)) {
                    throw FlowTimeStepException("Nonfinite exponential residual range");
                }
                const FloatDP magnitude = abs(value).upper_raw();
                if (magnitude > polynomial_defect) {
                    polynomial_defect = magnitude;
                }
                if (comparison_available) {
                    X bound(magnitude);
                    for (SizeType j = 0u; j != native.result_size(); ++j) {
                        bound += jacobian->residual_abs[i][j] * X(native.model(j).error().raw());
                    }
                    if (!finite_interval(bound)) {
                        comparison_available = false;
                    } else {
                        component_defect.push_back(bound.upper_raw());
                    }
                }
            }
            return X(polynomial_defect) + X(jacobian->infinity_norm)*X(native.error().raw());
        }();
        const X length(right - left, dp);
        if (!finite_interval(length) || length.lower_raw() <= zero) {
            return std::nullopt;
        }
        if (scalar_available) {
            ExponentialProfileTimer convolution_timing(ExponentialProfileStage::Semigroup);
            const auto uniform = semigroup_bound(logarithmic_norm, X(zero, length.upper_raw()));
            const auto endpoint = semigroup_bound(logarithmic_norm, length);
            const auto integral = semigroup_integral_bound(logarithmic_norm, length);
            if (!finite_interval(local_defect) || !is_finite(uniform.raw()) ||
                !is_finite(endpoint.raw()) || !is_finite(integral.raw())) {
                scalar_available = false;
            } else {
                try {
                    const auto tube = advance_correction(previous, uniform.raw(), integral.raw(),
                        local_defect.upper_raw(), jacobian->infinity_norm);
                    const auto end = advance_correction(previous, endpoint.raw(), integral.raw(),
                        local_defect.upper_raw(), jacobian->infinity_norm);
                    const auto local = advance_correction({zero, zero}, uniform.raw(), integral.raw(),
                        local_defect.upper_raw(), jacobian->infinity_norm);
                    bounds.push_back({tube, end});
                    transfers.push_back({uniform.raw(), endpoint.raw(), local});
                    previous = end;
                } catch (const FlowTimeStepException&) {
                    scalar_available = false;
                }
            }
        }
        if (comparison_available) {
            ExponentialProfileTimer comparison_timing(ExponentialProfileStage::ComparisonSlabUncertified);
            const auto radii = certify_comparison_slab(jacobian->comparison, incoming,
                component_defect, length, trial_radius);
            if (radii.has_value()) {
                incoming = radii->endpoint;
                comparison_radii.push_back(radii.value());
                comparison_timing.classify(ExponentialProfileStage::ComparisonSlabCertified);
            } else {
                comparison_available = false;
            }
        }
        if (directional_available) {
            ExponentialProfileTimer timing(ExponentialProfileStage::DirectionalSlabUncertified);
            const auto matrix = IntegrationDetail::directional_comparison_matrix(chart.value(), jacobian->state);
            const auto radii = matrix.has_value()
                ? IntegrationDetail::certify_directional_comparison_slab(chart.value(), matrix.value(),
                    directional_incoming, directional_defect, length, trial_radius)
                : std::nullopt;
            if (radii.has_value()) {
                directional_incoming = radii->directional.endpoint;
                directional_radii.push_back(radii->physical);
                timing.classify(ExponentialProfileStage::DirectionalSlabCertified);
            } else {
                directional_available = false;
            }
        }
        if (!scalar_available && !comparison_available && !directional_available) {
            return std::nullopt;
        }
        previous_end = right;
    }
    if (reference.reach_models().size() == 0u || previous_end != duration) {
        throw std::logic_error("Exponential reference does not cover its complete step");
    }
    ExponentialProfileTimer correction_timing(ExponentialProfileStage::Correction);
    const auto certified_radius = scalar_available
        ? certify_contractive_correction(bounds, trial_radius) : std::nullopt;
    // A single slab already has the sharp local contraction observation.
    // On multiple slabs, certify each incoming endpoint independently.
    const auto sequential = scalar_available && bounds.size() > 1u
        ? certify_sequential_correction(transfers, trial_radius) : std::nullopt;
    if (!certified_radius.has_value() && !sequential.has_value() &&
        !comparison_available && !directional_available) {
        return std::nullopt;
    }
    if (directional_available) {
        ExponentialProfileTimer timing(ExponentialProfileStage::DirectionalStepCertified);
    }
    const auto local_radii = [&](SizeType slab_index, bool at_endpoint) -> CorrectionVector {
        std::optional<FloatDP> radius;
        if (certified_radius.has_value()) {
            const auto& local = at_endpoint ? bounds[slab_index].endpoint : bounds[slab_index].tube;
            radius = localize_posterior_correction(local, certified_radius.value());
        }
        if (sequential.has_value()) {
            const auto& slab = sequential.value()[slab_index];
            const auto& alternative = at_endpoint ? slab.endpoint : slab.tube;
            if (!radius.has_value()) {
                radius = alternative;
            } else if (alternative < radius.value()) {
                radius = alternative;
            }
        }
        std::optional<CorrectionVector> result;
        if (radius.has_value()) {
            result = CorrectionVector(linear.row_size(), radius.value());
        }
        const auto merge = [&](const ComparisonSlabRadii& slab) {
            const auto& alternative = at_endpoint ? slab.endpoint : slab.tube;
            if (!result.has_value()) {
                result = alternative;
                return;
            }
            for (SizeType i = 0u; i != alternative.size(); ++i) {
                if (alternative[i] < result.value()[i]) {
                    result.value()[i] = alternative[i];
                }
            }
        };
        if (comparison_available) {
            merge(comparison_radii[slab_index]);
        }
        if (directional_available) {
            const auto& slab = directional_radii[slab_index];
            const auto& alternative = at_endpoint ? slab.endpoint : slab.tube;
            bool improved = !result.has_value();
            if (result.has_value()) {
                for (SizeType i = 0u; i != alternative.size(); ++i) {
                    if (alternative[i] < result.value()[i]) { improved = true; }
                }
            }
            if (improved) {
                ExponentialProfileTimer timing(ExponentialProfileStage::DirectionalOutputImproved);
            }
            merge(slab);
        }
        if (!result.has_value()) {
            throw FlowTimeStepException("Nonfinite exponential correction image");
        }
        return result.value();
    };

    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube_box;
    FloatDP maximum_error(zero);
    SizeType index = 0u;
    for (const auto& patch: reference.reach_models()) {
        const auto reach = corrected(patch, local_radii(index, false), limit);
        const UpperBoxType reach_box(reach.range());
        tube_box = tube_box ? hull(*tube_box, reach_box) : reach_box;
        reaches.append(reach);
        const auto entry = native_reference(reach).error().raw();
        if (entry > maximum_error) {
            maximum_error = entry;
        }
        ++index;
    }
    const auto endpoint = corrected(reference.evolve_model(),
                                    local_radii(index-1u, true), limit);
    const auto endpoint_error = native_reference(endpoint).error().raw();
    if (endpoint_error > maximum_error) {
        maximum_error = endpoint_error;
    }
    return CertifiedCandidate{
        ValidatedIntegrationStep(duration, *tube_box, UpperBoxType(endpoint.range()),
                                 {}, std::move(reaches), endpoint, reference.initial_time(),
                                 time_index, coordinates.timed, coordinates.parameters, reference.reach_time_offset()),
        maximum_error};
}

} // namespace

ExponentialSeriesIntegrator::ExponentialSeriesIntegrator(
    StepMaximumError tolerance, SpacialOrder spatial_degree, TemporalOrder slab_degree,
    SizeType maximum_patches, MinimumStepSize minimum_step,
    TemporalOrder residual_order, unsigned refinement_iterations,
    ExponentialResidualConstruction residual_construction,
    ExponentialGradedCandidatePolicy graded_policy, unsigned defect_order, bool compress_output)
    : _tolerance(tolerance), _spatial_degree(spatial_degree), _slab_degree(slab_degree),
      _maximum_patches(maximum_patches), _minimum_step(minimum_step),
      _residual_order(residual_order), _refinement_iterations(refinement_iterations),
      _residual_construction(residual_construction), _graded_policy(graded_policy),
      _defect_order(defect_order), _compress_output(compress_output) {
    const FloatDP limit(cast_exact(tolerance.value()), dp);
    const FloatDP retry_limit(minimum_step.value(), dp);
    if (!is_finite(limit) || !(limit > FloatDP(0u, dp)) ||
        !is_finite(retry_limit) || !(retry_limit > FloatDP(0u, dp)) ||
        spatial_degree.value() == 0u || spatial_degree.value() > 64u ||
        slab_degree.value() == 0u || slab_degree.value() > 64u || maximum_patches == 0u ||
        residual_order.value() > slab_degree.value() || residual_order.value() > 8u ||
        refinement_iterations > 8u || defect_order > 128u ||
        (residual_construction != ExponentialResidualConstruction::INTERPOLATION &&
         residual_construction != ExponentialResidualConstruction::GRADED) ||
        (graded_policy != ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED &&
         graded_policy != ExponentialGradedCandidatePolicy::GRADED_ONLY) ||
        (graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY &&
         residual_construction != ExponentialResidualConstruction::GRADED) ||
        (residual_order.value() != 0u && refinement_iterations == 0u &&
         residual_construction == ExponentialResidualConstruction::INTERPOLATION)) {
        throw std::invalid_argument("Invalid exponential series configuration");
    }
}

ExponentialSeriesIntegrator* ExponentialSeriesIntegrator::clone() const {
    return new ExponentialSeriesIntegrator(*this);
}

OutputStream& ExponentialSeriesIntegrator::_write(OutputStream& os) const {
    os << "ExponentialSeriesIntegrator(tolerance=" << _tolerance.value()
       << ", spatial_degree=" << static_cast<unsigned>(_spatial_degree.value())
       << ", slab_degree=" << static_cast<unsigned>(_slab_degree.value())
       << ", maximum_patches=" << _maximum_patches
       << ", minimum_step=" << _minimum_step.value()
       << ", residual_order=" << static_cast<unsigned>(_residual_order.value())
       << ", refinement_iterations=" << _refinement_iterations
       << ", residual_construction=" << (_residual_construction == ExponentialResidualConstruction::GRADED ? "graded" : "interpolation")
       << ", graded_policy=" << (_graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY ? "graded-only" : "both")
       << ", defect_order=" << _defect_order
       << ", compress_output=" << (_compress_output ? "true" : "false")
       << ")";
    return os;
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time) const {
    auto result = _step(field, initial, duration, initial_time, ExactBoxType(0u), false);
    if (_compress_output) {
        return compress_certified_output(result, FloatDP(cast_exact(_tolerance.value()), dp));
    }
    return result;
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& initial_time, const StepSizeType& duration,
    const ExactBoxType& constant_parameters) const {
    auto result = _step(field, initial, duration, initial_time, constant_parameters, true);
    if (_compress_output) {
        return compress_certified_output(result, FloatDP(cast_exact(_tolerance.value()), dp));
    }
    return result;
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::_step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time,
    const ExactBoxType& constant_parameters, bool has_explicit_time) const {
    const SizeType n = initial.dimension();
    const SizeType np = constant_parameters.dimension();
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (has_explicit_time ? 1u + np : 0u) ||
        !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Exponential series field does not match state, time and parameters");
    }
    ExponentialProfileTimer attempt_timing(ExponentialProfileStage::AttemptRejected);
    const EquationCoordinates coordinates{has_explicit_time, initial_time, constant_parameters};
    const auto linear = [&]() {
        ExponentialProfileTimer timing(ExponentialProfileStage::Linearization);
        return exponential_linear_part(field,
            field_box(initial, coordinates, StepSizeType(0u), StepSizeType(0u)));
    }();
    const ExactBoxType argument_domain = np == 0u ? initial : product(initial, constant_parameters);
    const FloatDP limit(cast_exact(_tolerance.value()), dp);
    // Reserve room for the nonlinear correction and its outward addition.
    const FloatDP reference_limit = (X(limit) / X(8u, dp)).lower_raw();
    const FloatDP trial_radius = (X(limit) * X(3u, dp) / X(4u, dp)).lower_raw();
    if (!(reference_limit > FloatDP(0u, dp)) || !(trial_radius > FloatDP(0u, dp))) {
        throw FlowTimeStepException("Exponential accuracy budget underflow");
    }

    // Each forcing polynomial defines an exact deterministic reference.
    // Approximation errors in the candidate selection are not silently
    // discarded as certified errors: the per-slab defect is recomputed
    // against the actual vector field for every selected candidate.
    const Sweeper<FloatDP> spatial_sweeper = GradedSweeper<FloatDP>(dp, _spatial_degree.value());
    const auto constant_forcing = [&]() {
        ExponentialProfileTimer timing(ExponentialProfileStage::ConstantForcing);
        const auto spatial_identity = state_identity(argument_domain, n, spatial_sweeper);
        auto coefficient = residual_sample(field, linear, spatial_identity, spatial_sweeper,
                                           coordinates, StepSizeType(0u));
        const Sweeper<FloatDP> reference_sweeper = TrivialSweeper<FloatDP>(dp);
        coefficient.set_properties(reference_sweeper);
        return std::vector<P>{point_polynomial(std::move(coefficient))};
    };
    const auto graded_forcing = [&]() {
        ExponentialProfileTimer timing(ExponentialProfileStage::GradedForcing);
        auto coefficients = graded_flow_residual_coefficients(
            field, linear, initial, constant_parameters, initial_time, duration,
            _spatial_degree.value(), _residual_order.value());
        for (auto& entry: coefficients) {
            entry = point_polynomial(std::move(entry));
        }
        return coefficients;
    };
    const unsigned forcing_degree = _residual_order.value();
    const bool graded = _residual_construction == ExponentialResidualConstruction::GRADED;
    const unsigned iterations = forcing_degree == 0u ? 0u : (graded ? 1u : _refinement_iterations);
    // The defect is evaluated in the combined state-time space. A total
    // degree cutoff limits composition cost, but does not impose a spatial
    // cutoff on the temporal reference itself. All swept terms enter its error.
    const auto evaluation_degree = static_cast<DegreeType>(
        _defect_order == 0u ? static_cast<unsigned>(_spatial_degree.value()) +
            static_cast<unsigned>(_slab_degree.value()) : _defect_order);
    std::optional<CertifiedCandidate> best;
    std::vector<P> forcing;
    const unsigned first_iteration = graded && forcing_degree != 0u &&
        _graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY ? 1u : 0u;
    for (unsigned iteration = first_iteration; iteration <= iterations; ++iteration) {
        try {
            if (iteration == 0u) {
                forcing = constant_forcing();
            } else if (graded) {
                forcing = graded_forcing();
            }
            const auto reference = [&]() {
                ExponentialProfileTimer timing(iteration == 0u ? ExponentialProfileStage::BaselineReference
                                                               : ExponentialProfileStage::RefinedReference);
                return exponential_polynomial_step(
                    linear, forcing, duration, StepMaximumError(reference_limit.get_d()),
                    _slab_degree, _maximum_patches, initial_time, constant_parameters);
            }();
            auto candidate = [&]() {
                ExponentialProfileTimer timing(iteration == 0u ? ExponentialProfileStage::BaselineUncertified
                                                               : ExponentialProfileStage::RefinedUncertified);
                auto result = certify_reference(field, linear, forcing, reference, trial_radius,
                                                limit, evaluation_degree, coordinates);
                if (result.has_value()) {
                    timing.classify(iteration == 0u ? ExponentialProfileStage::BaselineCertified
                                                   : ExponentialProfileStage::RefinedCertified);
                }
                return result;
            }();
            // FloatDP comparisons return Ariadne::Boolean, whose overloaded
            // logical operators do not short-circuit. Establish engagement
            // using native control flow before reading either optional.
            if (candidate.has_value()) {
                if (!best.has_value()) {
                    best = std::move(candidate);
                } else if (candidate.value().maximum_error < best.value().maximum_error) {
                    best = std::move(candidate);
                }
            }
            if (iteration != iterations && !graded) {
                ExponentialProfileTimer timing(ExponentialProfileStage::InterpolatedForcing);
                forcing = interpolate_residual(field, linear, argument_domain, reference,
                                               spatial_sweeper, forcing_degree, coordinates);
            }
        } catch (const FlowTimeStepException&) {
            // Graded coefficients do not depend on the baseline reference.
            // A numerical failure of that reference must not block their attempt.
            if (graded && iteration == 0u && iterations != 0u) {
                continue;
            }
            // Interpolation needs the preceding reference. Retain any
            // independently certified candidate after numerical failure.
            if (!best.has_value()) {
                throw;
            }
            break;
        }
    }
    if (!best.has_value()) {
        throw FlowTimeStepException("Exponential residual does not certify the requested step");
    }
    attempt_timing.classify(ExponentialProfileStage::AttemptAccepted);
    return std::move(best.value().result);
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(const ValidatedIntegrationRequest& request) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (field == nullptr) {
        throw std::invalid_argument("Exponential series requires a single-valued equation step");
    }
    const ExactBoxType current = request.has_initial_mapping()
        ? cast_exact_box(UpperBoxType(request.initial_mapping().range())) : request.initial();
    if (request.has_bounding_box()) {
        if (not definitely(subset(current, cast_exact_box(request.bounding_box())))) {
            throw std::invalid_argument("Exponential initial domain exceeds the supplied state bound");
        }
    }
    StepSizeType duration = request.time_step();
    const StepSizeType retry_limit(_minimum_step.value());
    for (unsigned retry = 0u; ; ++retry) {
        try {
            auto result = _step(*field, current, duration, request.initial_time(),
                                request.constant_parameter_domain(), request.has_explicit_time());
            if (request.has_bounding_box()) {
                if (not definitely(subset(cast_exact_box(result.reach()), cast_exact_box(request.bounding_box())))) {
                    throw FlowTimeStepException("Exponential flow exceeds the supplied state bound");
                }
            }
            if (_compress_output) {
                auto compressed = compress_certified_output(result, FloatDP(cast_exact(_tolerance.value()), dp));
                if (!request.has_bounding_box() ||
                    definitely(subset(cast_exact_box(compressed.reach()), cast_exact_box(request.bounding_box())))) {
                    result = std::move(compressed);
                }
            }
            if (request.has_initial_mapping()) {
                return compose_validated_flow_step(result, request.initial_mapping());
            }
            return result;
        } catch (const FlowTimeStepException&) {
            if (!request.step_size_is_maximum() || retry >= 64u) {
                throw;
            }
            duration = hlf(duration);
            if (duration < retry_limit) {
                throw;
            }
        }
    }
}

} // namespace Ariadne
