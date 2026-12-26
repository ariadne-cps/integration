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

#include "integration/exponential_bounder.hpp"

#include <numeric>
#include <optional>
#include <stdexcept>

#include "algebra/matrix_semigroup.hpp"
#include "function/function.hpp"
#include "function/taylor_model.hpp"
#include "state_jacobian_bound.hpp"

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
    RoundingSession<FloatDP> rounding;
    rounding.set(near);
    for (SizeType i = 0u; i != domain.dimension(); ++i) {
        const auto bounds = cast_singleton(domain[i]);
        const FloatDP centre_value(ExactDouble(std::midpoint(bounds.lower_raw().get_d(), bounds.upper_raw().get_d())), dp);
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

//! \brief Bound the infinity radius of a finite box about its centre.
//! \details Used with rounded midpoints and outward-rounded balls. For a midpoint,
//! each endpoint lies within the maximum finite distance: on the opposite-sign side
//! near that limit, the difference between the endpoint magnitude and the limit is
//! exactly representable. For a finite ball of radius r about c >= 0, c+r <= max.
//! When c is at least the largest spacing, c-r >= 2*c-max leaves room for outward
//! rounding. For smaller positive c, r is at most the predecessor of max, so the
//! lower endpoint is at least the negated predecessor. The case c < 0 is symmetric.
FloatDP radius_about(const BoxDomainType& domain, const BoxDomainType& centre) {
    const Vector<BoundsScalar> delta(cast_singleton(domain) - cast_singleton(centre));
    return sup_norm(delta).raw();
}

//! \brief Enclose a closed infinity-norm ball of finite nonnegative radius.
std::optional<BoxDomainType> enclosing_ball(const BoxDomainType& centre, const FloatDP& ball_radius) {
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

using IntegrationDetail::residual_lipschitz;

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
    const IntervalDomainType physical_time = IntegrationDetail::outward_time_domain(initial_time, initial_time + duration);
    const auto centre_arguments = argument_box(centre, parameters, timed, physical_time);
    if (!finite_domain(centre_arguments)) {
        return std::nullopt;
    }
    const Vector<BoundsScalar> centre_field(f(cast_singleton(centre_arguments)));
    const auto forcing = infinity_radius(centre_field);
    if (!forcing) {
        return std::nullopt;
    }
    const BoundsScalar base = BoundsScalar(semigroup.raw()) * BoundsScalar(initial_radius) + BoundsScalar(integral.raw()) * BoundsScalar(*forcing);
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
    const FloatDP actual_radius = radius_about(*candidate, centre);
    const auto arguments = argument_box(*candidate, parameters, timed, physical_time);
    const auto eta = residual_lipschitz(f, arguments, linear);
    if (!eta) {
        return std::nullopt;
    }
    const BoundsScalar contraction = BoundsScalar(integral.raw()) * BoundsScalar(*eta);
    if (!finite_interval(contraction) || contraction.upper_raw() > contraction_limit) {
        return std::nullopt;
    }
    const BoundsScalar image_radius = base + contraction * BoundsScalar(actual_radius);
    if (!finite_interval(image_radius) || !(image_radius.upper_raw() < trial_radius)) {
        return std::nullopt;
    }
    // Outward rounding is monotone, so the smaller ball has finite endpoints
    // whenever the trial ball at the same centre does.
    return UpperBoxType(enclosing_ball(centre, image_radius.upper_raw()).value());
}

//! \brief Existing linearization and data, independent of the trial duration.
struct PreparedExponentialBound {
    BoxDomainType centre;
    FloatDP initial_radius;
    Matrix<FloatDPBounds> linear;
    FloatDPUpperBound logarithmic_norm;
};

PreparedExponentialBound prepare_bound(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const StepSizeType& duration) {
    const SizeType n = state_domain.dimension();
    if (n == 0u || f.result_size() != n ||
        f.argument_size() != n + parameter_domain.dimension() + (has_explicit_time ? 1u : 0u) ||
        !is_finite(duration) || !(duration > StepSizeType(0u)) || !finite_domain(state_domain) ||
        !finite_domain(parameter_domain)) {
        throw std::invalid_argument("Invalid exponential bounder domain or step");
    }
    const auto centre = centre_box(state_domain);
    const FloatDP initial_radius = radius_about(state_domain, centre);
    const auto initial_arguments = argument_box(state_domain, parameter_domain, has_explicit_time,
                                                IntegrationDetail::outward_time_domain(initial_time, initial_time));
    const auto linear = exponential_linear_part(f, initial_arguments);
    const auto logarithmic_norm = log_norm(linear);
    if (!is_finite(logarithmic_norm.raw())) {
        throw BoundingNotFoundException("Nonfinite exponential logarithmic norm");
    }
    return {centre, initial_radius, linear, logarithmic_norm};
}

} // namespace

namespace {

//! \brief Choose a point state Jacobian from a native midpoint observation.
template<class Raw>
Matrix<Bounds<Raw>> native_exponential_linear_part(
    const ValidatedVectorMultivariateFunction& f, const Vector<Bounds<Raw>>& centre,
    typename Raw::PrecisionType precision) {
    const SizeType n = f.result_size();
    if (n == 0u || f.argument_size() < n || centre.size() != f.argument_size())
        throw std::invalid_argument("Invalid exponential linearization domain");
    for (SizeType i = 0u; i != centre.size(); ++i)
        if (centre[i].precision() != precision || !IntegrationDetail::finite_interval(centre[i]) ||
            centre[i].lower_raw() != centre[i].upper_raw())
            throw std::invalid_argument("Invalid native exponential linearization centre");
    const auto jac = f.jacobian(centre);
    Matrix<Bounds<Raw>> linear(n, n, Bounds<Raw>(0u, precision));
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            const auto& value = jac[i][j];
            if (value.precision() != precision)
                throw std::logic_error("Exponential linearization Jacobian precision mismatch");
            if (!IntegrationDetail::finite_interval(value))
                throw BoundingNotFoundException("Nonfinite exponential linearization");
            const Raw entry = midpoint(value);
            if (!is_finite(entry) || entry.precision() != precision)
                throw BoundingNotFoundException("Nonfinite exponential linearization midpoint");
            linear[i][j] = Bounds<Raw>(entry);
        }
    }
    return linear;
}

} // namespace

Matrix<FloatDPBounds> exponential_linear_part(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& arguments) {
    if (arguments.dimension() != f.argument_size() || !finite_domain(arguments))
        throw std::invalid_argument("Invalid exponential linearization domain");
    return native_exponential_linear_part<FloatDP>(f, cast_singleton(centre_box(arguments)), dp);
}

Matrix<FloatMPBounds> exponential_linear_part(
    const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& arguments,
    MultiplePrecision precision) {
    if (arguments.size() != f.argument_size())
        throw std::invalid_argument("Invalid native exponential linearization domain");
    Vector<FloatMPBounds> centre(arguments.size(), precision);
    for (SizeType i = 0u; i != arguments.size(); ++i) {
        const auto& value = arguments[i];
        if (value.precision() != precision || !IntegrationDetail::finite_interval(value))
            throw std::invalid_argument("Invalid native exponential linearization domain");
        // Form the midpoint as an exact dyadic before rounding at the
        // selected precision. No conversion through a binary64 chart.
        const FloatMP entry(hlf(Dyadic(value.lower_raw()) + Dyadic(value.upper_raw())),
            FloatMP::ROUND_TO_NEAREST, precision);
        if (!is_finite(entry))
            throw BoundingNotFoundException("Nonfinite exponential linearization centre");
        centre.set(i, FloatMPBounds(entry));
    }
    return native_exponential_linear_part<FloatMP>(f, centre, precision);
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

std::optional<UpperBoxType> ExponentialBounder::try_compute_fixed(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const StepSizeType& duration) const {
    try {
        const auto prepared = prepare_bound(f, state_domain, initial_time, parameter_domain, has_explicit_time, duration);
        return certify_bound(f, prepared.centre, parameter_domain, has_explicit_time,
                             initial_time, duration, prepared.linear, prepared.logarithmic_norm,
                             prepared.initial_radius, FloatDP(_lipschitz_tolerance.value(), dp));
    } catch (const BoundingNotFoundException&) {
        // Only a numerical inability to establish the bound is inconclusive.
        // Invalid arguments and unrelated errors retain their normal contract.
        return std::nullopt;
    }
}

Pair<StepSizeType, UpperBoxType> ExponentialBounder::_compute(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step) const {
    StepSizeType duration = suggested_time_step.suggestion();
    const auto prepared = prepare_bound(f, state_domain, initial_time, parameter_domain, has_explicit_time, duration);
    const FloatDP contraction_limit(_lipschitz_tolerance.value(), dp);
    const StepSizeType retry_limit(_minimum_step_size.value());
    // The chosen linear part is independent of the trial duration.
    // Retry only smaller exact dyadic steps; never enlarge the suggestion.
    while (true) {
        const auto bound = certify_bound(f, prepared.centre, parameter_domain, has_explicit_time,
                                         initial_time, duration, prepared.linear, prepared.logarithmic_norm,
                                         prepared.initial_radius, contraction_limit);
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
