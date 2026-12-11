/***************************************************************************
 *            src/affine_exponential_step.cpp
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

/** @file src/affine_exponential_step.cpp
 *  @brief Full affine exponential tube and independently certified endpoint.
 */

#include "integration/affine_exponential_step.hpp"

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "algebra/matrix_phi_functions.hpp"
#include "algebra/matrix_semigroup.hpp"
#include "exponential_coefficient_matrix.hpp"
#include "exponential_temporal_polynomial.hpp"
#include "function/taylor_function.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/exponential_polynomial_step.hpp"

namespace Ariadne {
namespace {

using AffineFlowPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;
using AffineTimePatch = ValidatedScalarMultivariateTaylorFunctionModelDP;
using IntegrationDetail::ExponentialProfileTimer;

//! \brief Check both endpoints, without reducing a finite interval to a double.
bool finite_bounds(const FloatDPBounds& value) {
    return is_finite(value.lower_raw()) && is_finite(value.upper_raw()) &&
           value.lower_raw() <= value.upper_raw();
}

//! \brief Test whether the patch has finite ranges and meets the uniform error budget.
bool accurate_patch(const AffineFlowPatch& patch, const FloatDP& tolerance) {
    if (!is_finite(patch.error().raw()) || patch.error().raw() > tolerance) {
        return false;
    }
    const auto values = patch.range();
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        if (!finite_bounds(cast_singleton(values[i]))) {
            return false;
        }
    }
    return true;
}

//! \brief Evaluate the requested matrix phi functions at an exact dyadic time.
std::vector<Matrix<FloatDPBounds>> affine_functions(const Matrix<FloatDPBounds>& linear,
                                                    const StepSizeType& time, unsigned maximum_order = 1u) {
    ExponentialProfileTimer timing(ExponentialProfileStage::MatrixPhi);
    const Matrix<FloatDPBounds> argument(linear * FloatDPBounds(time, dp));
    auto result = MatrixPhiFunctions<ValidatedTag, DoublePrecision>(dp)(argument, maximum_order);
    if (result.status != MatrixExponentialStatus::SUCCESS || !result.data) {
        throw FlowTimeStepException("Affine exponential matrix functions are inconclusive");
    }
    return std::move(*result.data);
}

//! \brief Evaluate the affine solution map directly at a fixed time.
//! \details Never propagate the previous slab's Taylor truncation error.
AffineFlowPatch affine_at(const AffineFlowPatch& identity,
                          const Vector<FloatDPBounds>& offset,
                          const std::vector<Matrix<FloatDPBounds>>& functions,
                          const StepSizeType& time) {
    const Vector<FloatDPBounds> displacement(functions[1u] * offset);
    return functions[0u] * identity + FloatDPBounds(time, dp) * displacement;
}

//! \brief Build one certified temporal Taylor slab on the original initial domain.
//! \details For left time a, length d, u=(t-a)/d in [0,1], write
//! y(a+d*u)=y(a)+sum_{j=1}^m C_j*u^j+R.
//! C_1=d*exp(a*A)*(A*x+b), C_(j+1)=d*A*C_j/(j+1).
//! Taylor's integral remainder is enclosed componentwise by
//! sup_{0<=s<=d} ||exp(s*A)||_inf * sup_x ||C_(m+1)(x)||_inf.
//! Coefficient and patch arithmetic errors are independently tracked by
//! the native validated Taylor model; the analytic tail is added once.
//! No interval enclosure of the full stiff derivative on a physical
//! bounding box is needed. Failure of the tolerance test requests a
//! smaller time slab, not a shorter overall ODE step.
std::optional<AffineFlowPatch> affine_slab(
    const Matrix<FloatDPBounds>& linear,
    const Vector<FloatDPBounds>& offset,
    const AffineFlowPatch& identity,
    const AffineFlowPatch& initial_velocity,
    const FloatDPUpperBound& logarithmic_norm,
    const StepSizeType& left, const StepSizeType& right,
    unsigned slab_degree, const FloatDP& tolerance) {
    const IntervalDomainType time_domain(left, right);
    if (Dyadic(time_domain.lower_bound()) != left ||
        Dyadic(time_domain.upper_bound()) != right) {
        throw FlowTimeStepException("Affine exponential time slab is not exactly representable in DP");
    }
    const StepSizeType length = right - left;
    const FloatDPBounds dt(length, dp);
    const Matrix<FloatDPBounds> scaled(linear * dt);

    // Every slab starts from an independent direct evaluation at its left
    // endpoint, including the first one (where the identity is exact).
    const auto functions = affine_functions(linear, left);
    const AffineFlowPatch base = left == StepSizeType(0u)
                                   ? identity
                                   : affine_at(identity, offset, functions, left);
    std::vector<AffineFlowPatch> coefficients;
    coefficients.reserve(static_cast<SizeType>(slab_degree) + 1u);
    coefficients.push_back(dt * (functions[0u] * initial_velocity));
    for (unsigned j = 1u; j <= slab_degree; ++j) {
        coefficients.push_back((scaled * coefficients.back()) / FloatDPBounds(j + 1u, dp));
    }

    const auto last_range = coefficients.back().range();
    FloatDP magnitude(0u, dp);
    for (SizeType i = 0u; i != initial_velocity.result_size(); ++i) {
        const FloatDPBounds value = cast_singleton(last_range[i]);
        if (!finite_bounds(value)) {
            return std::nullopt;
        }
        const FloatDP candidate = abs(value).upper_raw();
        if (candidate > magnitude) {
            magnitude = candidate;
        }
    }
    FloatDP tail(0u, dp);
    if (magnitude > FloatDP(0u, dp)) {
        const FloatDPBounds elapsed(FloatDP(0u, dp), dt.upper_raw());
        const auto factor = semigroup_bound(logarithmic_norm, elapsed);
        if (!is_finite(factor.raw())) {
            return std::nullopt;
        }
        tail = (FloatDPBounds(magnitude) * FloatDPBounds(factor.raw())).upper_raw();
    }
    if (!is_finite(tail) || tail > tolerance) {
        return std::nullopt;
    }

    const auto embedded = embed(base, time_domain);
    const auto time = AffineTimePatch::coordinate(embedded.domain(), identity.argument_size(),
                                                  identity.properties());
    const auto unit_time = (time - FloatDPBounds(left, dp)) / dt;
    auto series = embed(coefficients[slab_degree - 1u], time_domain);
    for (unsigned j = slab_degree - 1u; j != 0u; --j) {
        series = embed(coefficients[j - 1u], time_domain) + unit_time * series;
    }
    auto patch = embedded + unit_time * series;
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        patch.model(i).set_error(patch.model(i).error() + AffineFlowPatch::ErrorType(tail));
    }
    if (!accurate_patch(patch, tolerance)) {
        return std::nullopt;
    }
    return patch;
}

//! \brief Validate the common endpoint and full-step inputs, returning the DP error limit.
FloatDP affine_error_limit(const Matrix<FloatDPBounds>& linear,
                           const Vector<FloatDPBounds>& offset,
                           const ExactBoxType& initial,
                           const StepSizeType& duration,
                           StepMaximumError tolerance) {
    const SizeType dimension = initial.dimension();
    const FloatDP error_limit(cast_exact(tolerance.value()), dp);
    if (dimension == 0u || linear.row_size() != dimension ||
        linear.column_size() != dimension || offset.size() != dimension ||
        !(duration > StepSizeType(0u)) || !is_finite(error_limit) ||
        !(error_limit > FloatDP(0u, dp))) {
        throw std::invalid_argument("Invalid affine exponential integration configuration");
    }
    const IntervalDomainType full_time(StepSizeType(0u), duration);
    if (Dyadic(full_time.upper_bound()) != duration) {
        throw std::invalid_argument("Affine exponential duration must be exactly representable in DP");
    }
    for (SizeType i = 0u; i != dimension; ++i) {
        if (!finite_bounds(cast_singleton(initial[i])) || !finite_bounds(offset[i])) {
            throw std::invalid_argument("Nonfinite affine exponential input");
        }
        for (SizeType j = 0u; j != dimension; ++j) {
            if (!finite_bounds(linear[i][j])) {
                throw std::invalid_argument("Nonfinite affine exponential matrix");
            }
        }
    }

    return error_limit;
}

//! \brief Construct the direct endpoint and enforce its uniform error tolerance.
AffineFlowPatch checked_affine_endpoint(const Matrix<FloatDPBounds>& linear,
                                        const Vector<FloatDPBounds>& offset,
                                        const AffineFlowPatch& identity,
                                        const StepSizeType& duration,
                                        const FloatDP& error_limit) {
    auto endpoint = affine_at(identity, offset, affine_functions(linear, duration), duration);
    if (!accurate_patch(endpoint, error_limit)) {
        throw FlowTimeStepException("Affine exponential endpoint exceeds the requested accuracy");
    }
    return endpoint;
}

//! \brief Shared time-slab subdivision and common step construction.
template<class SlabFactory>
ValidatedIntegrationStep assemble_exponential_step(
    const AffineFlowPatch& endpoint, const StepSizeType& duration,
    const StepSizeType& initial_time, SizeType dimension, SizeType maximum_patches,
    SlabFactory make_slab, const ExactBoxType& constant_parameters = ExactBoxType(0u)) {
    // Depth-first subdivision maintains time order while bounding storage.
    // The pending+accepted slab count is a lower bound on the final count.
    std::vector<std::pair<StepSizeType, StepSizeType>> pending;
    pending.emplace_back(StepSizeType(0u), duration);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube_box;
    while (!pending.empty()) {
        const auto interval = pending.back();
        pending.pop_back();
        const auto patch = make_slab(interval.first, interval.second);
        if (patch) {
            const UpperBoxType patch_box(patch->range());
            if (tube_box) {
                tube_box = hull(*tube_box, patch_box);
            } else {
                tube_box = patch_box;
            }
            reaches.append(ValidatedVectorMultivariateFunctionPatch(*patch));
        } else {
            if (reaches.size() + pending.size() + 1u >= maximum_patches) {
                throw FlowTimeStepException("Affine exponential tube exceeded its time-slab budget");
            }
            // The exact dyadic midpoint need not fit a DP significand even
            // when both endpoints do. Use a representable interior split;
            // both children share that exact boundary and cover the parent.
            const StepSizeType middle(FloatDP(hlf(interval.first + interval.second),
                                              FloatDP::ROUND_DOWNWARD, dp));
            if (!(interval.first < middle) || !(middle < interval.second)) {
                throw FlowTimeStepException("Exponential time slab has no representable interior split");
            }
            pending.emplace_back(middle, interval.second);
            pending.emplace_back(interval.first, middle);
        }
    }
    const ValidatedVectorMultivariateFunctionPatch end_patch(endpoint);
    return ValidatedIntegrationStep(duration, *tube_box, UpperBoxType(end_patch.range()),
                                    {}, std::move(reaches), end_patch, initial_time,
                                    dimension + constant_parameters.dimension(), false,
                                    constant_parameters, initial_time);
}

//! \brief Evaluate the exponential convolution independently at one time.
//! \details With divided-power forcing r_j*(t/h)^j/j!, its convolution
//! is t*(t/h)^j*phi_(j+1)(t*L)*r_j, including at a singular L.
AffineFlowPatch polynomial_at(const Matrix<FloatDPBounds>& linear,
                              const AffineFlowPatch& identity,
                              const std::vector<AffineFlowPatch>& forcing,
                              const StepSizeType& duration,
                              const StepSizeType& elapsed) {
    ExponentialProfileTimer timing(ExponentialProfileStage::ReferenceSection);
    if (elapsed == StepSizeType(0u)) {
        return identity;
    }
    const auto functions = affine_functions(linear, elapsed, static_cast<unsigned>(forcing.size()));
    const FloatDPBounds t(elapsed, dp);
    const FloatDPBounds fraction = t / FloatDPBounds(duration, dp);
    const SizeType dimension = identity.result_size();
    const SizeType columns = dimension * (1u + forcing.size());
    Matrix<FloatDPBounds> weights(dimension, columns, FloatDPBounds(0u, dp));
    for (SizeType i = 0u; i != dimension; ++i) {
        for (SizeType j = 0u; j != dimension; ++j) {
            weights[i][j] = functions[0u][i][j];
        }
    }
    FloatDPBounds factor = t;
    for (SizeType k = 0u; k != forcing.size(); ++k) {
        for (SizeType i = 0u; i != dimension; ++i) {
            for (SizeType j = 0u; j != dimension; ++j) {
                weights[i][(k + 1u) * dimension + j] = factor * functions[k + 1u][i][j];
            }
        }
        factor *= fraction;
    }
    return IntegrationDetail::coefficient_matrix_product(
        weights, identity.domain(), columns,
        [&](SizeType j) -> const ValidatedTaylorModelDP& {
            if (j < dimension) {
                return identity.model(j);
            }
            return forcing[j / dimension - 1u].model(j % dimension);
        });
}

//! \brief Represent an exact polynomial-forced reference on one time slab.
//! \details For u=(t-a)/d, C_k=y^(k)(a)*d^k/k!, and Q_k is the
//! coefficient of u^k in r(x0,a+d*u). Then
//! (k+1)*C_(k+1)=d*L*C_k+d*Q_k. If m >= degree(r),
//! y^(m+1) satisfies the homogeneous linear equation. Its integral
//! Taylor tail is bounded by the semigroup norm times ||C_(m+1)||.
//! Every slab starts from an independent phi convolution, not a prior
//! slab's endpoint or interval hull.
std::optional<AffineFlowPatch> polynomial_slab(
    const Matrix<FloatDPBounds>& linear, const AffineFlowPatch& identity,
    const std::vector<AffineFlowPatch>& forcing, const StepSizeType& duration,
    const FloatDPUpperBound& logarithmic_norm,
    const StepSizeType& left, const StepSizeType& right,
    unsigned slab_degree, const FloatDP& tolerance) {
    ExponentialProfileTimer timing(ExponentialProfileStage::SlabRejected);
    const IntervalDomainType time_domain(left, right);
    if (Dyadic(time_domain.lower_bound()) != left || Dyadic(time_domain.upper_bound()) != right) {
        throw FlowTimeStepException("Polynomial exponential time slab is not exactly representable in DP");
    }
    const FloatDPBounds dt(right - left, dp);
    const FloatDPBounds total(duration, dp);
    const FloatDPBounds fraction = FloatDPBounds(left, dp) / total;
    const FloatDPBounds fraction_step = dt / total;
    const Matrix<FloatDPBounds> scaled(linear * dt);
    std::vector<AffineFlowPatch> coefficients;
    coefficients.reserve(static_cast<SizeType>(slab_degree) + 2u);
    coefficients.push_back(polynomial_at(linear, identity, forcing, duration, left));
    {
        ExponentialProfileTimer recurrence(ExponentialProfileStage::ReferenceRecurrence);
        const SizeType dimension = identity.result_size();
        FloatDPBounds derivative_weight(1u, dp);
        for (unsigned k = 0u; k <= slab_degree; ++k) {
            const SizeType forcing_count = k < forcing.size() ? forcing.size() - k : 0u;
            const SizeType columns = dimension * (1u + forcing_count);
            const auto weights = [&]() {
                ExponentialProfileTimer weight_timing(ExponentialProfileStage::ReferenceRecurrenceWeights);
                const FloatDPBounds divisor(k + 1u, dp);
                Matrix<FloatDPBounds> result(dimension, columns, FloatDPBounds(0u, dp));
                for (SizeType i = 0u; i != dimension; ++i) {
                    for (SizeType j = 0u; j != dimension; ++j) {
                        result[i][j] = scaled[i][j] / divisor;
                    }
                }
                if (forcing_count != 0u) {
                    // For r(s)=sum_j r_j*s^j/j!, its k-th derivative
                    // at fraction is sum_(j>=k) r_j*fraction^(j-k)/(j-k)!.
                    // Incorporate dt, fraction_step^k/k! and the final
                    // division into the same validated matrix action.
                    FloatDPBounds weight = (dt * derivative_weight) / divisor;
                    for (SizeType j = 0u; j != forcing_count; ++j) {
                        for (SizeType i = 0u; i != dimension; ++i) {
                            result[i][(j + 1u) * dimension + i] = weight;
                        }
                        if (j + 1u != forcing_count) {
                            weight *= fraction / FloatDPBounds(j + 1u, dp);
                        }
                    }
                    derivative_weight *= fraction_step / divisor;
                }
                return result;
            }();
            auto next = [&]() {
                ExponentialProfileTimer product_timing(ExponentialProfileStage::ReferenceRecurrenceProduct);
                return IntegrationDetail::coefficient_matrix_product(
                    weights, identity.domain(), columns,
                    [&](SizeType j) -> const ValidatedTaylorModelDP& {
                        if (j < dimension) {
                            return coefficients.back().model(j);
                        }
                        return forcing[k + j / dimension - 1u].model(j % dimension);
                    });
            }();
            coefficients.push_back(std::move(next));
        }
    }
    const auto last_range = coefficients.back().range();
    FloatDP magnitude(0u, dp);
    for (SizeType i = 0u; i != identity.result_size(); ++i) {
        const FloatDPBounds value = cast_singleton(last_range[i]);
        if (!finite_bounds(value)) {
            return std::nullopt;
        }
        const FloatDP entry = abs(value).upper_raw();
        if (entry > magnitude) {
            magnitude = entry;
        }
    }
    FloatDP tail(0u, dp);
    if (magnitude > FloatDP(0u, dp)) {
        const FloatDPBounds elapsed(FloatDP(0u, dp), dt.upper_raw());
        const auto factor = semigroup_bound(logarithmic_norm, elapsed);
        if (!is_finite(factor.raw())) {
            return std::nullopt;
        }
        tail = (FloatDPBounds(magnitude) * FloatDPBounds(factor.raw())).upper_raw();
    }
    if (!is_finite(tail) || tail > tolerance) {
        return std::nullopt;
    }
    // In the normalized time coordinate v, u=(1+v)/2 exactly.
    // Transform the spatial coefficients directly to powers of v,
    // without building intermediate multivariate Horner models.
    auto patch = [&]() {
        ExponentialProfileTimer assembly(ExponentialProfileStage::ReferenceTemporalAssembly);
        AffineFlowPatch result(identity.result_size(),
                               product(identity.domain(), ExactBoxType(1u, time_domain)), identity.properties());
        std::vector<const ValidatedTaylorModelDP*> scalar_coefficients;
        scalar_coefficients.reserve(static_cast<SizeType>(slab_degree) + 1u);
        for (SizeType i = 0u; i != result.result_size(); ++i) {
            scalar_coefficients.clear();
            for (unsigned j = 0u; j <= slab_degree; ++j) {
                scalar_coefficients.push_back(&coefficients[j].model(i));
            }
            result.model(i) = IntegrationDetail::assemble_normalized_temporal_polynomial(scalar_coefficients);
        }
        return result;
    }();
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        patch.model(i).set_error(patch.model(i).error() + AffineFlowPatch::ErrorType(tail));
    }
    if (!accurate_patch(patch, tolerance)) {
        return std::nullopt;
    }
    timing.classify(ExponentialProfileStage::SlabAccepted);
    return patch;
}

} // namespace

ValidatedVectorMultivariateFunctionPatch affine_exponential_endpoint(
    const Matrix<FloatDPBounds>& linear,
    const Vector<FloatDPBounds>& offset,
    const ExactBoxType& initial,
    const StepSizeType& duration,
    StepMaximumError tolerance) {
    const FloatDP error_limit = affine_error_limit(linear, offset, initial, duration, tolerance);
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    const auto identity = AffineFlowPatch::identity(initial, sweeper);
    return ValidatedVectorMultivariateFunctionPatch(
        checked_affine_endpoint(linear, offset, identity, duration, error_limit));
}

ValidatedIntegrationStep affine_exponential_step(
    const Matrix<FloatDPBounds>& linear,
    const Vector<FloatDPBounds>& offset,
    const ExactBoxType& initial,
    const StepSizeType& duration,
    StepMaximumError tolerance,
    TemporalOrder temporal_degree,
    SizeType maximum_patches,
    const StepSizeType& initial_time) {
    const SizeType dimension = initial.dimension();
    const unsigned slab_degree = temporal_degree.value();
    if (slab_degree == 0u || slab_degree > 64u || maximum_patches == 0u) {
        throw std::invalid_argument("Invalid affine exponential time-slab configuration");
    }
    const FloatDP error_limit = affine_error_limit(linear, offset, initial, duration, tolerance);
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    const AffineFlowPatch identity = AffineFlowPatch::identity(initial, sweeper);
    const AffineFlowPatch velocity = linear * identity + offset;
    const auto logarithmic_norm = log_norm(linear);
    if (!is_finite(logarithmic_norm.raw())) {
        throw FlowTimeStepException("Nonfinite affine semigroup bound");
    }

    // The independently computed endpoint is not a slice of the tube.
    const auto endpoint = checked_affine_endpoint(linear, offset, identity, duration, error_limit);

    return assemble_exponential_step(endpoint, duration, initial_time, dimension, maximum_patches,
                                     [&](const StepSizeType& left, const StepSizeType& right) {
                                         return affine_slab(linear, offset, identity, velocity, logarithmic_norm,
                                                            left, right, slab_degree, error_limit);
                                     });
}

ValidatedIntegrationStep exponential_polynomial_step(
    const Matrix<FloatDPBounds>& linear,
    const std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP>& forcing,
    const StepSizeType& duration, StepMaximumError tolerance,
    TemporalOrder temporal_degree, SizeType maximum_patches,
    const StepSizeType& initial_time, const ExactBoxType& constant_parameters) {
    const unsigned slab_degree = temporal_degree.value();
    if (forcing.empty() || slab_degree == 0u || slab_degree > 64u ||
        forcing.size() > static_cast<SizeType>(slab_degree) + 1u || maximum_patches == 0u) {
        throw std::invalid_argument("Invalid polynomial exponential representation configuration");
    }
    const auto initial = forcing.front().domain();
    const SizeType dimension = linear.row_size();
    const SizeType np = constant_parameters.dimension();
    if (dimension == 0u || initial.dimension() < dimension ||
        initial.dimension() - dimension != np) {
        throw std::invalid_argument("Invalid polynomial exponential state and parameter dimensions");
    }
    const ExactBoxType states(initial[range(0u, dimension)]);
    if (np != 0u) {
        if (not(initial[range(dimension, initial.dimension())] == constant_parameters)) {
            throw std::invalid_argument("Polynomial exponential parameter domain mismatch");
        }
    }
    for (SizeType j = 0u; j != initial.dimension(); ++j) {
        if (!finite_bounds(cast_singleton(initial[j]))) {
            throw std::invalid_argument("Nonfinite polynomial exponential argument domain");
        }
    }
    const Vector<FloatDPBounds> zero_offset(dimension, FloatDPBounds(0u, dp));
    const FloatDP error_limit = affine_error_limit(linear, zero_offset, states, duration, tolerance);
    for (SizeType i = 0u; i != dimension; ++i) {
        for (SizeType j = 0u; j != dimension; ++j) {
            if (linear[i][j].lower_raw() != linear[i][j].upper_raw()) {
                throw std::invalid_argument("Polynomial exponential reference requires a point matrix");
            }
        }
    }
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    auto coefficients = forcing;
    for (auto& coefficient: coefficients) {
        if (coefficient.result_size() != dimension || not(coefficient.domain() == initial) ||
            coefficient.error().raw() != FloatDP(0u, dp) ||
            !accurate_patch(coefficient, FloatDP(0u, dp))) {
            throw std::invalid_argument("Polynomial exponential reference requires exact coefficient patches");
        }
        // Spatial approximation of the forcing and temporal approximation
        // of the semigroup are independent. Do not retain a spatial cutoff
        // when introducing the time coordinate of the reference.
        coefficient.set_properties(sweeper);
        if (coefficient.error().raw() != FloatDP(0u, dp)) {
            throw std::invalid_argument("Polynomial exponential coefficient changed during setup");
        }
    }
    const auto identity = np == 0u ? AffineFlowPatch::identity(initial, sweeper)
                                   : AffineFlowPatch::projection(initial, range(0u, dimension), sweeper);
    const auto logarithmic_norm = log_norm(linear);
    if (!is_finite(logarithmic_norm.raw())) {
        throw FlowTimeStepException("Nonfinite polynomial exponential semigroup bound");
    }
    const auto endpoint = polynomial_at(linear, identity, coefficients, duration, duration);
    if (!accurate_patch(endpoint, error_limit)) {
        throw FlowTimeStepException("Polynomial exponential endpoint exceeds the requested accuracy");
    }
    return assemble_exponential_step(endpoint, duration, initial_time, dimension, maximum_patches, [&](const StepSizeType& left, const StepSizeType& right) { return polynomial_slab(linear, identity, coefficients, duration, logarithmic_norm,
                                                                                                                                                                                     left, right, slab_degree, error_limit); }, constant_parameters);
}

} // namespace Ariadne
