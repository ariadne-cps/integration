/***************************************************************************
 *            bounder.cpp
 *
 *  Copyright  2018-20  Luca Geretti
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

/** @file src/bounder.cpp
 *  @brief Implement bounder operations.
 */

#include "bounder.hpp"
#include "affine_step_profile.hpp"

#include <stdexcept>
#include <utility>

#include "algebra/differential.hpp"
#include "numeric/float_bounds.hpp"

#include "function/formula.hpp"
#include "function/taylor_model.hpp"

namespace Ariadne {
const MinimumStepSize DEFAULT_MINIMUM_STEP_SIZE = MinimumStepSize(0.00000095367431640625_x);
const Generator<MinimumStepSize> minimum_step_size = Generator<MinimumStepSize>();
const LipschitzTolerance DEFAULT_LIPSCHITZ_TOLERANCE = LipschitzTolerance(0.5_x);
const Generator<LipschitzTolerance> lipschitz_tolerance = Generator<LipschitzTolerance>();
Pair<StepSizeType, UpperBoxType> BounderHandle::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const Suggestion<StepSizeType>& hsug) const {
    return _impl->compute(f, D, hsug);
}
Pair<StepSizeType, UpperBoxType> BounderHandle::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const {
    return _impl->compute(f, D, A, hsug);
}
Pair<StepSizeType, UpperBoxType> BounderHandle::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const Suggestion<StepSizeType>& hsug) const {
    return _impl->compute(f, D, t, hsug);
}
Pair<StepSizeType, UpperBoxType> BounderHandle::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const {
    return _impl->compute(f, D, t, A, hsug);
}
std::optional<UpperBoxType> BounderInterface::try_compute_fixed(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const StepSizeType& duration) const {
    const auto n = state_domain.dimension(), np = parameter_domain.dimension();
    if (f.result_size() != n || f.argument_size() != n + np + (has_explicit_time ? 1u : 0u) ||
        !is_finite(duration) || !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Invalid fixed-duration custom bounder domain or step");
    }
    try {
        // Compatibility only: the external implementation may search
        // internally, but the common transaction never adopts its duration.
        // Do not call it again or infer a longer proof from a shorter one.
        const auto cap = suggest(duration);
        auto result = has_explicit_time
            ? (np == 0u ? compute(f, state_domain, initial_time, cap)
                        : compute(f, state_domain, initial_time, parameter_domain, cap))
            : (np == 0u ? compute(f, state_domain, cap)
                        : compute(f, state_domain, parameter_domain, cap));
        if (!is_finite(result.first) || !(result.first > StepSizeType(0u)) ||
            result.first > duration)
            throw std::logic_error("Custom bounder returned an invalid duration");
        if (result.first != duration) return std::nullopt;
        const auto exact = cast_exact_box(result.second);
        if (exact.dimension() != n || exact.is_empty() || !exact.is_bounded() ||
            !definitely(subset(state_domain, exact)))
            throw std::logic_error("Custom bounder returned an invalid certified tube");
        return std::move(result.second);
    } catch (const BoundingNotFoundException&) {
        return std::nullopt;
    }
}
Pair<StepSizeType, Vector<FloatMPBounds>> BounderInterface::compute_mp(
    const ValidatedVectorMultivariateFunction&, const Vector<FloatMPBounds>&,
    const StepSizeType&, const Vector<FloatMPBounds>&, bool, const Suggestion<StepSizeType>&,
    MultiplePrecision) const {
    throw std::invalid_argument("Bounder does not support native MP adaptive proofs");
}

Pair<StepSizeType, Vector<FloatMPBounds>> BounderHandle::compute_mp(
    const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
    const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
    bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
    MultiplePrecision precision) const {
    return _impl->compute_mp(f, state_domain, initial_time, parameter_domain,
        has_explicit_time, suggested_time_step, precision);
}

std::optional<Vector<FloatMPBounds>> BounderInterface::try_compute_fixed_mp(
    const ValidatedVectorMultivariateFunction&, const Vector<FloatMPBounds>&,
    const StepSizeType&, const Vector<FloatMPBounds>&, bool, const StepSizeType&,
    MultiplePrecision) const {
    throw std::invalid_argument("Bounder does not support native MP fixed-duration proofs");
}

std::optional<UpperBoxType> BounderHandle::try_compute_fixed(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const StepSizeType& duration) const {
    return _impl->try_compute_fixed(f, state_domain, initial_time, parameter_domain, has_explicit_time, duration);
}
BounderHandle* BounderHandle::clone() const { return new BounderHandle(*this); }
Void BounderHandle::_write(OutputStream& os) const { _impl->_write(os); }
BounderHandle::operator const BounderInterface&() const { return *_impl; }
BounderHandle& BounderHandle::operator=(const BounderHandle& other) {
    _impl = other._impl;
    return *this;
}
BounderHandle::BounderHandle(const BounderHandle& other) : _impl(other._impl) {}
BounderHandle::BounderHandle(const BounderInterface& bounder) : _impl(bounder.clone()) {}
EulerBounder* EulerBounder::clone() const { return new EulerBounder(*this); }
Void EulerBounder::_write(OutputStream& os) const { os << "EulerBounder"; }
MinimumStepSize::MinimumStepSize(const ExactDouble& value) : Attribute<ExactDouble>(value) {}
LipschitzTolerance::LipschitzTolerance(const ExactDouble& value) : Attribute<ExactDouble>(value) {}
BoundingNotFoundException::BoundingNotFoundException(const String& str) : std::runtime_error(str) {}

OutputStream& operator<<(OutputStream& os, const BounderInterface& bounder) {
    bounder._write(os);
    return os;
}

BounderBase::BounderBase(LipschitzTolerance lipschitz, MinimumStepSize minimum_step)
    : _lipschitz_tolerance(lipschitz), _minimum_step_size(minimum_step) {}

Pair<StepSizeType, UpperBoxType> BounderBase::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const Suggestion<StepSizeType>& hsug) const {
    return this->compute(f, D, BoxDomainType(0u), hsug);
}

Pair<StepSizeType, UpperBoxType> BounderBase::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const Suggestion<StepSizeType>& hsug) const {
    return this->compute(f, D, t, BoxDomainType(0u), hsug);
}

EulerBounder::EulerBounder(LipschitzTolerance lipschitz, MinimumStepSize minimum_step)
    : BounderBase(lipschitz, minimum_step), _exact_lipschitz_tolerance(lipschitz.value()),
      _exact_minimum_duration(minimum_step.value()) {}

EulerBounder EulerBounder::with_exact_lipschitz_tolerance(
    const Dyadic& tolerance, MinimumStepSize minimum_step) {
    if (!is_finite(tolerance) || !(tolerance > Dyadic(0u)))
        throw std::invalid_argument("Invalid exact Euler Lipschitz tolerance");
    EulerBounder result(DEFAULT_LIPSCHITZ_TOLERANCE, minimum_step);
    result._exact_lipschitz_tolerance = tolerance;
    return result;
}

EulerBounder EulerBounder::with_exact_configuration(
    const Dyadic& tolerance, const Dyadic& minimum_duration) {
    if (!is_finite(minimum_duration) || !(minimum_duration > Dyadic(0u)))
        throw std::invalid_argument("Invalid exact Euler minimum duration");
    auto result = with_exact_lipschitz_tolerance(tolerance);
    result._exact_minimum_duration = minimum_duration;
    return result;
}

Pair<StepSizeType, UpperBoxType> EulerBounder::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const {
    ARIADNE_PRECONDITION(f.result_size() == D.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == D.dimension() + A.dimension());
    return this->_compute(f, D, 0, A, hsug);
}

Pair<StepSizeType, UpperBoxType> EulerBounder::compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const {
    ARIADNE_PRECONDITION(f.result_size() == D.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == D.dimension() + 1u + A.dimension());
    return this->_compute(f, D, t, A, hsug);
}

namespace {

// The numerical chart remains exact DP geometry. Embed its represented
// endpoints outward; never round a native observation through that chart.
template<class Raw>
Vector<Bounds<Raw>> embed_euler_chart(const ExactBoxType& box, typename Raw::PrecisionType precision) {
    Vector<Bounds<Raw>> result(box.dimension(), precision);
    for (SizeType i = 0u; i != box.dimension(); ++i)
        result.set(i, Bounds<Raw>(Dyadic(box[i].lower_bound()), Dyadic(box[i].upper_bound()), precision));
    return result;
}

template<class Raw>
bool valid_euler_rectangle(const Vector<Bounds<Raw>>& box, typename Raw::PrecisionType precision) {
    for (SizeType i = 0u; i != box.size(); ++i) {
        const auto lower = box[i].lower_raw();
        const auto upper = box[i].upper_raw();
        if (lower.precision() != precision || upper.precision() != precision ||
            !is_finite(lower) || !is_finite(upper) || !(lower <= upper))
            return false;
    }
    return true;
}

template<class Raw>
bool euler_subset(const Vector<Bounds<Raw>>& inner, const Vector<Bounds<Raw>>& outer) {
    if (inner.size() != outer.size()) return false;
    for (SizeType i = 0u; i != inner.size(); ++i)
        if (!refines(inner[i], outer[i])) return false;
    return true;
}

// Explicit native allocation avoids default-precision intermediates in
// generic product/hull operations.
template<class Raw>
Vector<Bounds<Raw>> euler_arguments(const Vector<Bounds<Raw>>& states,
    const Bounds<Raw>& time, const Vector<Bounds<Raw>>& parameters, bool timed) {
    Vector<Bounds<Raw>> result(states.size() + (timed ? 1u : 0u) + parameters.size(), time.precision());
    for (SizeType i = 0u; i != states.size(); ++i)
        result.set(i, states[i]);
    if (timed) result.set(states.size(), time);
    for (SizeType i = 0u; i != parameters.size(); ++i)
        result.set(states.size() + (timed ? 1u : 0u) + i, parameters[i]);
    return result;
}

// One formula and one contraction/refinement schedule for both arithmetic
// instantiations. No duration selection or partition decision lives here.
template<class Raw>
std::optional<Vector<Bounds<Raw>>> certify_euler_rectangle(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<Bounds<Raw>>& initial, const Vector<Bounds<Raw>>& parameters,
    const StepSizeType& start, const StepSizeType& duration, bool timed,
    typename Raw::PrecisionType precision) {
    using B = Bounds<Raw>;
    using Rectangle = Vector<B>;
    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    LOGGING_SCOPE_CREATE;
    const B time(Dyadic(start), Dyadic(start + duration), precision);
    const B elapsed(Dyadic(0u), Dyadic(duration), precision);
    const Raw zero(0u, precision);
    const Raw one(1u, precision);
    // Padding belongs to the search for a proof, not its refinement.
    const Raw initial_radius_padding(0.25_x, precision);
    const Raw initial_velocity_scale(2u, precision);
    const Raw retry_velocity_scale(1.125_x, precision);
    const CounterType expansion_steps = 4;
    const CounterType refinement_steps = 4;
    const auto formula = [&](const Rectangle& trial, const Raw& radius_padding,
                             const Raw& velocity_scale) -> std::optional<Rectangle> {
        if (!valid_euler_rectangle(trial, precision)) return std::nullopt;
        record_affine_profile_event(AffineProfileEvent::EulerFieldEvaluations);
        const auto velocities = field(euler_arguments(trial, time, parameters, timed));
        if (velocities.size() != initial.size() || !valid_euler_rectangle(velocities, precision))
            return std::nullopt;
        Rectangle image(initial.size(), precision);
        const B scale = velocity_scale * elapsed;
        for (SizeType i = 0u; i != initial.size(); ++i) {
            const B widened = radius_padding == zero ? initial[i]
                : initial[i] + radius_padding * (initial[i] - initial[i].value());
            image.set(i, widened + scale * velocities[i]);
        }
        if (!valid_euler_rectangle(image, precision)) return std::nullopt;
        return image;
    };
    LOGGING_PRINTLN("Finding contraction");
    auto proposal = formula(initial, initial_radius_padding, initial_velocity_scale);
    if (!proposal) return std::nullopt;
    for (CounterType i = 0; i < expansion_steps; ++i) {
        auto image = formula(*proposal, zero, one);
        if (!image) return std::nullopt;
        if (euler_subset(*image, *proposal)) {
            // The interval image is enclosed by the trial tube. Its
            // refinement is also a valid enclosure of the same solution.
            LOGGING_PRINTLN("Found contraction; refining B");
            auto certified = std::move(*image);
            for (CounterType k = 0; k < refinement_steps; ++k) {
                record_affine_profile_event(AffineProfileEvent::EulerRefinementAttempts);
                auto refined = formula(certified, zero, one);
                // Keep the last certified enclosure if finite-precision
                // rounding prevents a nested refinement.
                if (!refined || !euler_subset(*refined, certified)) break;
                certified = std::move(*refined);
            }
            return certified;
        }
        record_affine_profile_event(AffineProfileEvent::EulerExpansionAttempts);
        proposal = formula(*proposal, zero, retry_velocity_scale);
        if (!proposal) return std::nullopt;
    }
    return std::nullopt;
}

// Infinity norm of the complete argument Jacobian, matching the original
// Euler step policy. Accumulate upper bounds at the selected precision.
template<class Raw>
std::optional<Raw> euler_native_jacobian_norm(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<Bounds<Raw>>& arguments, typename Raw::PrecisionType precision) {
    const auto derivatives = field.differential(arguments, 1u);
    Raw maximum(0u, precision);
    for (SizeType i = 0u; i != derivatives.size(); ++i) {
        Raw row(0u, precision);
        const auto gradient = derivatives[i].gradient();
        for (SizeType j = 0u; j != arguments.size(); ++j) {
            const auto term = mag(gradient[j]).raw();
            if (term.precision() != precision || !is_finite(term)) return std::nullopt;
            row = add(up, row, term);
            if (!is_finite(row)) return std::nullopt;
        }
        maximum = max(maximum, row);
    }
    return maximum;
}

// One conservative duration cap for fixed and adaptive Euler proofs.
// Embed the exact dyadic configuration downward at the selected
// precision, without narrowing the Jacobian or the resulting MP cap.
template<class Raw>
StepSizeType euler_lipschitz_cap(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<Bounds<Raw>>& states, const Vector<Bounds<Raw>>& parameters,
    const StepSizeType& start, const StepSizeType& requested, bool timed,
    const Dyadic& configured_tolerance, typename Raw::PrecisionType precision) {
    using B = Bounds<Raw>;
    const Raw zero(0u, precision);
    if (!is_finite(configured_tolerance) || !(configured_tolerance > Dyadic(0u)))
        throw std::invalid_argument("Invalid Euler Lipschitz tolerance");
    if (!is_finite(start) || !is_finite(requested) || !(requested > StepSizeType(0u)))
        return StepSizeType(0u);
    const B time(Dyadic(start), Dyadic(start + requested), precision);
    const Raw tolerance = B(configured_tolerance, precision).lower_raw();
    const auto arguments = euler_arguments(states, time, parameters, timed);
    if (!valid_euler_rectangle(arguments, precision)) return StepSizeType(0u);
    const auto norm = euler_native_jacobian_norm(field, arguments, precision);
    if (!norm) return StepSizeType(0u);
    if (*norm == zero) return requested;
    // A positive exact budget below the representable range cannot prove
    // a positive cap for a nonzero norm at this precision.
    if (!is_finite(tolerance) || !(tolerance > zero)) return StepSizeType(0u);
    const Raw cap = div(Raw::ROUND_DOWNWARD, tolerance, *norm);
    // Compare the exact dyadic representations, not double approximations.
    // Directed division is a lower bound on tolerance / norm.
    if (!(cap > zero)) return StepSizeType(0u);
    if (is_inf(cap)) return requested;
    return min(requested, StepSizeType(Dyadic(cap)));
}

} // namespace

StepSizeType EulerBounder::_lipschitz_step(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t,
    const BoxDomainType& A, const StepSizeType& h) const {
    return euler_lipschitz_cap(f, embed_euler_chart<FloatDP>(D, dp),
        embed_euler_chart<FloatDP>(A, dp), t, h,
        f.argument_size() == D.dimension() + 1u + A.dimension(),
        _exact_lipschitz_tolerance, dp);
}

std::optional<UpperBoxType> EulerBounder::_certify_duration(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t,
    const BoxDomainType& A, const StepSizeType& h) const {
    auto proof = certify_euler_rectangle(f, embed_euler_chart<FloatDP>(D, dp),
        embed_euler_chart<FloatDP>(A, dp), t, h, f.argument_size() == D.dimension() + 1u + A.dimension(), dp);
    if (!proof) return std::nullopt;
    return UpperBoxType(proof->size(), [&](SizeType i) {
        return UpperIntervalType((*proof)[i].lower(), (*proof)[i].upper());
    });
}

std::optional<Vector<FloatMPBounds>> EulerBounder::try_compute_fixed_mp(
    const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
    const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
    bool has_explicit_time, const StepSizeType& duration, MultiplePrecision precision) const {
    if (f.result_size() != state_domain.size() ||
        f.argument_size() != state_domain.size() + parameter_domain.size() + (has_explicit_time ? 1u : 0u) ||
        !is_finite(initial_time) || !is_finite(duration) || !(duration > StepSizeType(0u)) ||
        !valid_euler_rectangle(state_domain, precision) || !valid_euler_rectangle(parameter_domain, precision))
        throw std::invalid_argument("Invalid native MP Euler bounder domain, precision or duration");

    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    record_affine_profile_event(AffineProfileEvent::EulerFixedCalls);
    if (euler_lipschitz_cap(f, state_domain, parameter_domain, initial_time,
            duration, has_explicit_time, _exact_lipschitz_tolerance, precision) < duration) {
        record_affine_profile_event(AffineProfileEvent::EulerFixedLipschitzRejected);
        return std::nullopt;
    }
    auto result = certify_euler_rectangle(f, state_domain, parameter_domain, initial_time,
        duration, has_explicit_time, precision);
    if (!result) record_affine_profile_event(AffineProfileEvent::EulerFixedContractionRejected);
    return result;
}

std::optional<UpperBoxType> EulerBounder::try_compute_fixed(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
    const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
    bool has_explicit_time, const StepSizeType& duration) const {
    if (f.result_size() != state_domain.dimension() ||
        f.argument_size() != state_domain.dimension() + parameter_domain.dimension() + (has_explicit_time ? 1u : 0u) ||
        !is_finite(duration) || !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Invalid fixed-duration Euler bounder domain or step");
    }
    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    record_affine_profile_event(AffineProfileEvent::EulerFixedCalls);
    // Use the common native duration cap. A failed fixed limit rejects
    // this proof rather than adopting a shorter duration.
    if (!(duration <= _lipschitz_step(f, state_domain, initial_time, parameter_domain, duration))) {
        record_affine_profile_event(AffineProfileEvent::EulerFixedLipschitzRejected);
        return std::nullopt;
    }
    auto bound = _certify_duration(f, state_domain, initial_time, parameter_domain, duration);
    if (!bound) record_affine_profile_event(AffineProfileEvent::EulerFixedContractionRejected);
    return bound;
}

namespace {

// Standalone DP and MP adaptive bounding share the original retry policy.
// The numerical producer transaction uses only the fixed proof above.
template<class Raw>
Pair<StepSizeType, Vector<Bounds<Raw>>> compute_adaptive_euler(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<Bounds<Raw>>& states, const Vector<Bounds<Raw>>& parameters,
    const StepSizeType& start, const Suggestion<StepSizeType>& hsug, bool timed,
    const Dyadic& tolerance, const Dyadic& minimum_duration, typename Raw::PrecisionType precision) {
    LOGGING_SCOPE_CREATE;
    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    record_affine_profile_event(AffineProfileEvent::EulerAdaptiveCalls);
    StepSizeType h = euler_lipschitz_cap(field, states, parameters, start,
        hsug.suggestion(), timed, tolerance, precision);
    if (h < hsug.suggestion()) record_affine_profile_event(AffineProfileEvent::EulerAdaptiveLipschitzReduced);
    if (!(h > StepSizeType(0u)))
        throw BoundingNotFoundException("Euler Lipschitz cap has no positive certified duration");
    LOGGING_PRINTLN("min(hlip,h)=" << h);
    StepSizeType hprev = h * 1.5_dy;
    // Keep the historical adaptive proposal/retry sequence unchanged.
    for (;;) {
        if (auto bound = certify_euler_rectangle(field, states, parameters, start, h, timed, precision)) {
            LOGGING_PRINTLN("Found B=" << *bound << " using h=" << h);
            if (h == hsug.suggestion()) record_affine_profile_event(AffineProfileEvent::EulerAdaptiveRootAccepted);
            return std::make_pair(h, std::move(*bound));
        }
        record_affine_profile_event(AffineProfileEvent::EulerAdaptiveContractionRejected);
        const StepSizeType hnew = hlf(hprev);
        // The retry ladder is exact dyadic bookkeeping. Rounding through
        // double can move a retry across the configured minimum or change
        // the duration for which the next enclosure is certified.
        LOGGING_PRINTLN_AT(1, "Reduced h to " << hnew);
        hprev = h;
        h = hnew;
        if (h < minimum_duration)
            ARIADNE_THROW(BoundingNotFoundException, "EulerBounder::_compute", "The step size is lower than the minimum (" << minimum_duration << ") allowed, bounding could not be found.");
    }
}

} // namespace

Pair<StepSizeType, UpperBoxType> EulerBounder::_compute(
    const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
    const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const {
    auto result = compute_adaptive_euler(f, embed_euler_chart<FloatDP>(D, dp),
        embed_euler_chart<FloatDP>(A, dp), t, hsug, f.argument_size() == D.dimension() + 1u + A.dimension(),
        _exact_lipschitz_tolerance, _exact_minimum_duration, dp);
    return {result.first, UpperBoxType(result.second.size(), [&](SizeType i) {
        return UpperIntervalType(result.second[i].lower(), result.second[i].upper());
    })};
}

Pair<StepSizeType, Vector<FloatMPBounds>> EulerBounder::compute_mp(
    const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
    const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
    bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
    MultiplePrecision precision) const {
    if (f.result_size() != state_domain.size() ||
        f.argument_size() != state_domain.size() + parameter_domain.size() + (has_explicit_time ? 1u : 0u) ||
        !is_finite(initial_time) || !is_finite(suggested_time_step.suggestion()) ||
        !(suggested_time_step.suggestion() > StepSizeType(0u)) ||
        !valid_euler_rectangle(state_domain, precision) || !valid_euler_rectangle(parameter_domain, precision))
        throw std::invalid_argument("Invalid native MP adaptive Euler domain, precision or duration");
    return compute_adaptive_euler(f, state_domain, parameter_domain, initial_time, suggested_time_step,
        has_explicit_time, _exact_lipschitz_tolerance, _exact_minimum_duration, precision);
}

} // namespace Ariadne
