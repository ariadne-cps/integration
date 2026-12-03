/***************************************************************************
 *            src/exponential_bounder.cpp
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

/** @file src/exponential_bounder.cpp
 *  @brief Certified residual-based exponential flow bounding.
 */

#include <optional>
#include <stdexcept>

#include "algebra/matrix_semigroup.hpp"
#include "function/function.hpp"
#include "function/taylor_model.hpp"
#include "integration/exponential_bounder.hpp"

namespace Ariadne {
namespace {

using BoundsScalar = FloatDPBounds;

//! \brief Check that both bounds are finite and ordered.
bool finite_interval(const BoundsScalar& value) {
    return is_finite(value.lower_raw()) && is_finite(value.upper_raw()) &&
           value.lower_raw() <= value.upper_raw();
}

//! \brief Check a physical or argument box before evaluating a function.
bool finite_domain(const BoxDomainType& domain) {
    for (SizeType i = 0u; i != domain.dimension(); ++i) {
        if (!finite_interval(cast_singleton(domain[i]))) {
            return false;
        }
    }
    return true;
}

//! \brief Return a point box at the validated domain's midpoint.
BoxDomainType centre_box(const BoxDomainType& domain) {
    BoxDomainType result(domain.dimension());
    for (SizeType i = 0u; i != domain.dimension(); ++i) {
        const FloatDP centre_value = midpoint(cast_singleton(domain[i]));
        if (!is_finite(centre_value)) {
            throw BoundingNotFoundException("Exponential bounder midpoint is nonfinite");
        }
        result[i] = IntervalDomainType(centre_value, centre_value);
    }
    return result;
}

//! \brief Assemble the field domain, with time before the fixed parameters.
BoxDomainType argument_box(const BoxDomainType& states, const BoxDomainType& parameters,
                           bool timed, const IntervalDomainType& times) {
    return timed ? product(states, times, parameters) : product(states, parameters);
}

//! \brief Bound the infinity norm of a vector of validated values.
std::optional<FloatDP> infinity_radius(const Vector<BoundsScalar>& values) {
    FloatDP result(0u, dp);
    for (SizeType i = 0u; i != values.size(); ++i) {
        if (!finite_interval(values[i])) {
            return std::nullopt;
        }
        const FloatDP entry = abs(values[i]).upper_raw();
        if (entry > result) {
            result = entry;
        }
    }
    return result;
}

//! \brief Bound the infinity radius of a box relative to a point box.
std::optional<FloatDP> radius_about(const BoxDomainType& domain, const BoxDomainType& centre) {
    const Vector<BoundsScalar> delta(cast_singleton(domain) - cast_singleton(centre));
    return infinity_radius(delta);
}

//! \brief Enclose a closed infinity-norm ball using outward-rounded endpoints.
std::optional<BoxDomainType> enclosing_ball(const BoxDomainType& centre, const FloatDP& ball_radius) {
    if (!is_finite(ball_radius) || ball_radius < FloatDP(0u, dp)) {
        return std::nullopt;
    }
    const BoundsScalar deviation(-ball_radius, ball_radius);
    BoxDomainType result(centre.dimension());
    for (SizeType i = 0u; i != centre.dimension(); ++i) {
        const BoundsScalar value = cast_singleton(centre[i]) + deviation;
        if (!finite_interval(value)) {
            return std::nullopt;
        }
        result[i] = IntervalDomainType(value.lower_raw(), value.upper_raw());
    }
    return result;
}

//! \brief Bound the state-Jacobian discrepancy in the induced infinity norm.
//! \details The linear part is point-valued. Time and fixed parameter
//! columns are deliberately excluded; their values are held constant in
//! the mean-value argument in the state variables.
std::optional<FloatDP> residual_lipschitz(const ValidatedVectorMultivariateFunction& f,
                                         const BoxDomainType& arguments,
                                         const Matrix<BoundsScalar>& linear) {
    const auto jac = f.jacobian(cast_singleton(arguments));
    FloatDP largest_row(0u, dp);
    for (SizeType i = 0u; i != linear.row_size(); ++i) {
        BoundsScalar row_sum(0u, dp);
        for (SizeType j = 0u; j != linear.column_size(); ++j) {
            if (!finite_interval(jac[i][j])) {
                return std::nullopt;
            }
            const BoundsScalar delta = jac[i][j] - linear[i][j];
            if (!finite_interval(delta)) {
                return std::nullopt;
            }
            row_sum += abs(delta);
        }
        if (!finite_interval(row_sum)) {
            return std::nullopt;
        }
        if (row_sum.upper_raw() > largest_row) {
            largest_row = row_sum.upper_raw();
        }
    }
    return largest_row;
}

//! \brief Attempt one a priori certificate for a proposed time step.
//! \details For z=x-c and z'=Lz+g, let M bound exp(tL) uniformly
//! and K bound its norm integral up to h. Given ||z(0)||<=r0 and
//! ||g(0,t,a)||<=F, let base=M*r0+K*F. For a box with actual
//! radius rB, the variation-of-constants image has radius at most
//! base+K*eta*rB, where eta bounds ||D_x f-L|| on that box.
//! Require K*eta below the configured contraction threshold and
//! image radius strictly below the proposed radius. This proves
//! self-inclusion for every time and every fixed parameter, with
//! a contraction in the continuous-path supremum norm. The actual
//! rounded box radius is used, not the nominal requested radius.
//! The returned image ball is also a valid a priori enclosure.
std::optional<UpperBoxType> certify_bound(
    const ValidatedVectorMultivariateFunction& f,
    const BoxDomainType& centre, const BoxDomainType& parameters,
    bool timed, const StepSizeType& initial_time, const StepSizeType& duration,
    const Matrix<BoundsScalar>& linear, const FloatDPUpperBound& logarithmic_norm,
    const FloatDP& initial_radius, const FloatDP& contraction_limit) {
    const BoundsScalar elapsed(duration, dp);
    if (!finite_interval(elapsed) || elapsed.lower_raw() <= FloatDP(0u, dp)) {
        return std::nullopt;
    }
    const BoundsScalar time_range(FloatDP(0u, dp), elapsed.upper_raw());
    const auto semigroup = semigroup_bound(logarithmic_norm, time_range);
    const auto integral = semigroup_integral_bound(logarithmic_norm, elapsed);
    if (!is_finite(semigroup.raw()) || !is_finite(integral.raw())) {
        return std::nullopt;
    }
    const IntervalDomainType physical_time = to_time_bounds(initial_time, initial_time + duration);
    const auto centre_arguments = argument_box(centre, parameters, timed, physical_time);
    if (!finite_domain(centre_arguments)) {
        return std::nullopt;
    }
    const Vector<BoundsScalar> centre_field(f(cast_singleton(centre_arguments)));
    const auto forcing = infinity_radius(centre_field);
    if (!forcing) {
        return std::nullopt;
    }
    const BoundsScalar base = BoundsScalar(semigroup.raw()) * BoundsScalar(initial_radius)
                            + BoundsScalar(integral.raw()) * BoundsScalar(*forcing);
    if (!finite_interval(base)) {
        return std::nullopt;
    }

    // A strict margin is needed even for an equilibrium point. Scale
    // the positive margin by base, so it is not a fixed physical tolerance.
    const BoundsScalar one(1u, dp);
    const BoundsScalar margin = (one + base) * BoundsScalar(0x1p-40_x, dp);
    const BoundsScalar proposed = BoundsScalar(2u, dp) * base + margin;
    if (!finite_interval(proposed)) {
        return std::nullopt;
    }
    const FloatDP trial_radius = proposed.upper_raw();
    const auto candidate = enclosing_ball(centre, trial_radius);
    if (!candidate) {
        return std::nullopt;
    }
    const auto actual_radius = radius_about(*candidate, centre);
    if (!actual_radius) {
        return std::nullopt;
    }
    const auto arguments = argument_box(*candidate, parameters, timed, physical_time);
    const auto eta = residual_lipschitz(f, arguments, linear);
    if (!eta) {
        return std::nullopt;
    }
    const BoundsScalar contraction = BoundsScalar(integral.raw()) * BoundsScalar(*eta);
    if (!finite_interval(contraction) || contraction.upper_raw() > contraction_limit) {
        return std::nullopt;
    }
    const BoundsScalar image_radius = base + contraction * BoundsScalar(*actual_radius);
    if (!finite_interval(image_radius) || !(image_radius.upper_raw() < trial_radius)) {
        return std::nullopt;
    }
    const auto enclosure = enclosing_ball(centre, image_radius.upper_raw());
    if (!enclosure) {
        return std::nullopt;
    }
    return UpperBoxType(*enclosure);
}

} // namespace

Matrix<FloatDPBounds> exponential_linear_part(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& arguments) {
    const SizeType n = f.result_size();
    if (n == 0u || f.argument_size() < n ||
        arguments.dimension() != f.argument_size() || !finite_domain(arguments)) {
        throw std::invalid_argument("Invalid exponential linearization domain");
    }
    const auto jac = f.jacobian(cast_singleton(centre_box(arguments)));
    Matrix<BoundsScalar> linear(n, n, BoundsScalar(0u, dp));
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            if (!finite_interval(jac[i][j])) {
                throw BoundingNotFoundException("Nonfinite exponential linearization");
            }
            const FloatDP entry = midpoint(jac[i][j]);
            if (!is_finite(entry)) {
                throw BoundingNotFoundException("Nonfinite exponential linearization midpoint");
            }
            linear[i][j] = BoundsScalar(entry);
        }
    }
    return linear;
}

ExponentialBounder::ExponentialBounder(LipschitzTolerance lipschitz, MinimumStepSize minimum_step)
    : BounderBase(lipschitz, minimum_step) {
    const FloatDP contraction_limit(lipschitz.value(), dp);
    const FloatDP retry_limit(minimum_step.value(), dp);
    if (!is_finite(contraction_limit) || !is_finite(retry_limit) ||
        !(contraction_limit > FloatDP(0u, dp) && contraction_limit < FloatDP(1u, dp)) ||
        !(retry_limit > FloatDP(0u, dp))) {
        throw std::invalid_argument("Invalid exponential bounder tolerances");
    }
}

ExponentialBounder* ExponentialBounder::clone() const {
    return new ExponentialBounder(*this);
}

Void ExponentialBounder::_write(OutputStream& os) const {
    os << "ExponentialBounder";
}

Pair<StepSizeType, UpperBoxType> ExponentialBounder::compute(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const BoxDomainType& parameter_domain,
    const Suggestion<StepSizeType>& suggested_time_step) const {
    return _compute(f, state_domain, StepSizeType(0u), parameter_domain, false, suggested_time_step);
}

Pair<StepSizeType, UpperBoxType> ExponentialBounder::compute(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    const Suggestion<StepSizeType>& suggested_time_step) const {
    return _compute(f, state_domain, initial_time, parameter_domain, true, suggested_time_step);
}

Pair<StepSizeType, UpperBoxType> ExponentialBounder::_compute(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step) const {
    const SizeType n = state_domain.dimension();
    StepSizeType duration = suggested_time_step.suggestion();
    if (n == 0u || f.result_size() != n ||
        f.argument_size() != n + parameter_domain.dimension() + (has_explicit_time ? 1u : 0u) ||
        !(duration > StepSizeType(0u)) || !finite_domain(state_domain) ||
        !finite_domain(parameter_domain)) {
        throw std::invalid_argument("Invalid exponential bounder domain or step");
    }

    const auto centre = centre_box(state_domain);
    const auto initial_radius = radius_about(state_domain, centre);
    if (!initial_radius) {
        throw BoundingNotFoundException("Nonfinite exponential initial radius");
    }
    const auto initial_arguments = argument_box(state_domain, parameter_domain, has_explicit_time,
                                                to_time_bounds(initial_time, initial_time));
    const auto linear = exponential_linear_part(f, initial_arguments);
    const auto logarithmic_norm = log_norm(linear);
    if (!is_finite(logarithmic_norm.raw())) {
        throw BoundingNotFoundException("Nonfinite exponential logarithmic norm");
    }
    const FloatDP contraction_limit(_lipschitz_tolerance.value(), dp);
    const StepSizeType retry_limit(_minimum_step_size.value());
    // The chosen linear part is independent of the trial duration.
    // Retry only smaller exact dyadic steps; never enlarge the suggestion.
    while (true) {
        const auto bound = certify_bound(f, centre, parameter_domain, has_explicit_time,
                                         initial_time, duration, linear, logarithmic_norm,
                                         *initial_radius, contraction_limit);
        if (bound) {
            return std::make_pair(duration, *bound);
        }
        duration = hlf(duration);
        if (duration < retry_limit) {
            throw BoundingNotFoundException("Exponential flow bound not found above the minimum step");
        }
    }
}

} // namespace Ariadne
