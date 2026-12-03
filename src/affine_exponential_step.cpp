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

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "algebra/matrix_phi_functions.hpp"
#include "algebra/matrix_semigroup.hpp"
#include "function/taylor_function.hpp"
#include "integration/affine_exponential_step.hpp"

namespace Ariadne {
namespace {

using AffineFlowPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;
using AffineTimePatch = ValidatedScalarMultivariateTaylorFunctionModelDP;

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

//! \brief Evaluate the two affine matrix functions at an exact dyadic time.
std::vector<Matrix<FloatDPBounds>> affine_functions(const Matrix<FloatDPBounds>& linear,
                                                    const StepSizeType& time) {
    const Matrix<FloatDPBounds> argument(linear * FloatDPBounds(time, dp));
    auto result = MatrixPhiFunctions<ValidatedTag, DoublePrecision>(dp)(argument, 1u);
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
        ? identity : affine_at(identity, offset, functions, left);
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

    // Depth-first subdivision maintains time order while bounding storage.
    // The pending+accepted slab count is a lower bound on the final count.
    std::vector<std::pair<StepSizeType, StepSizeType>> pending;
    pending.emplace_back(StepSizeType(0u), duration);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube_box;
    while (!pending.empty()) {
        const auto interval = pending.back();
        pending.pop_back();
        const auto patch = affine_slab(linear, offset, identity, velocity, logarithmic_norm,
                                       interval.first, interval.second, slab_degree, error_limit);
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
            const StepSizeType middle = hlf(interval.first + interval.second);
            pending.emplace_back(middle, interval.second);
            pending.emplace_back(interval.first, middle);
        }
    }
    const ValidatedVectorMultivariateFunctionPatch end_patch(endpoint);
    return ValidatedIntegrationStep(duration, *tube_box, UpperBoxType(end_patch.range()),
                                    {}, std::move(reaches), end_patch, initial_time,
                                    dimension, false, ExactBoxType(0u), initial_time);
}

} // namespace Ariadne
