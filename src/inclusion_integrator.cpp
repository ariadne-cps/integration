/***************************************************************************
 *            inclusion_integrator.cpp
 *
 *  Copyright  2008-18  Luca Geretti, Pieter Collins, Sanja Zivanovic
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

/** @file src/inclusion_integrator.cpp
 *  @brief Implement inclusion integrator operations.
 */

#include "inclusion_integrator.hpp"
#include "numerical_producer.hpp"

#include <type_traits>

#include "algebra/expansion.inl.hpp"
#include "function/taylor_function.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator.hpp"

namespace Ariadne {

TimeStepType lower_bound(const TimeStepType &t) {
    return TimeStepType(FloatDPLowerBound(t, DoublePrecision()).raw());
}

TimeStepType lower_bound(const Real &t) {
    return TimeStepType(FloatDPLowerBound(t, DoublePrecision()).raw());
}

Vector<FloatDP> cast_exact(const Vector<ErrorType> &v) {
    // Vector specializations need not share a layout. Extract the exact values
    // into independent storage instead of aliasing the error vector.
    Vector<FloatDP> result(v.size(), v.zero_element().raw());
    for (SizeType i = 0u; i < v.size(); ++i) {
        result[i] = v[i].raw();
    }
    return result;
}

std::ostream &operator<<(std::ostream &os, const ErrorConstants &n) {
    os << "K=" << n.K << ", Kj=" << n.Kj << ", K'=" << n.pK << ", K'v=" << n.pKv << ", Kw'=" << n.pKw << ", Kj'=" << n.Kj << ", K'jv=" << n.pKjv << ", K'jw=" << n.pKjw << ", L=" << n.L << ", Lj=" << n.Lj << ", L'=" << n.pL << ", L'v=" << n.pLv << ", L'w=" << n.pLw << ", Lj'=" << n.pLj << ", Lj'v=" << n.pLjv << ", Lj'w=" << n.pLjw << ", H=" << n.H << ", Hj=" << n.Hj << ", H'=" << n.pH << ", H'v=" << n.pHv << ", H'w=" << n.pHw << ", Hj'=" << n.pHj << ", Hj'v=" << n.pHjv << ", Hj'w=" << n.pHjw << ", Lambda=" << n.Lambda << ", expLambda=" << n.expLambda << ", expL=" << n.expL;
    return os;
}

std::ostream &operator<<(std::ostream &os, const InputApproximationInterface &a) {
    a.write(os);
    return os;
}

std::ostream &operator<<(std::ostream &os, const InputsRelationKind &kind) {
    switch (kind) {
        case InputsRelationKind::AFFINE:
            os << "AFFINE";
            break;
        case InputsRelationKind::SINGULAR:
            os << "SINGULAR";
            break;
        case InputsRelationKind::DUAL:
            os << "DUAL";
            break;
        case InputsRelationKind::ADDITIVE:
            os << "ADDITIVE";
            break;
        /** @brief Construct the integration object. */
        default:
            ARIADNE_FAIL_MSG("Unhandled InputsRoles for output streaming");
    }
    return os;
}

SizeType ErrorConstants::dimension() const { return _dimension; }

ErrorConstants::PrecisionType ErrorConstants::precision() const { return PrecisionType(); }

bool ZeroApproximation::is_reach_rigorous() const { return true; }

Void ZeroApproximation::write(OutputStream &os) const { os << "ZERO"; }

Nat ZeroApproximation::index() const { return 0; }

ZeroApproximation *ZeroApproximation::clone() const { return new ZeroApproximation(*this); }

bool ConstantApproximation::is_reach_rigorous() const { return true; }

Void ConstantApproximation::write(OutputStream &os) const { os << "CONSTANT"; }

Nat ConstantApproximation::index() const { return 1; }

ConstantApproximation *ConstantApproximation::clone() const { return new ConstantApproximation(*this); }

bool AffineApproximation::is_reach_rigorous() const { return false; }

Void AffineApproximation::write(OutputStream &os) const { os << "AFFINE"; }

Nat AffineApproximation::index() const { return 2; }

AffineApproximation *AffineApproximation::clone() const { return new AffineApproximation(*this); }

bool SinusoidalApproximation::is_reach_rigorous() const { return false; }

Void SinusoidalApproximation::write(OutputStream &os) const { os << "SINUSOIDAL"; }

Nat SinusoidalApproximation::index() const { return 3; }

SinusoidalApproximation *SinusoidalApproximation::clone() const { return new SinusoidalApproximation(*this); }

bool PiecewiseApproximation::is_reach_rigorous() const { return false; }

Void PiecewiseApproximation::write(OutputStream &os) const { os << "PIECEWISE"; }

Nat PiecewiseApproximation::index() const { return 4; }

PiecewiseApproximation *PiecewiseApproximation::clone() const { return new PiecewiseApproximation(*this); }

bool InputApproximation::is_reach_rigorous() const { return this->_ptr->is_reach_rigorous(); }

InclusionIntegratorFactory::InclusionIntegratorFactory(const SingleFlowIntegratorBase &integrator) : _integrator(integrator.clone()) {}

InclusionIntegratorFactory *InclusionIntegratorFactory::clone() const { return new InclusionIntegratorFactory(*this); }

std::unique_ptr<IntegrationDetail::NumericalProducer> InclusionIntegratorFactory::_native_surrogate_producer() const {
    return _integrator->_numerical_producer();
}

ValidatedVectorMultivariateFunctionPatch InclusionIntegratorFactory::integrate_surrogate(
    const InclusionSurrogateEquation& equation, const BoxDomainType& initial,
    const Interval<TimeStepType>& time, const UpperBoxType& bound) const {
    return _integrator->flow_step(equation.field, initial, time, equation.parameters, bound);
}

std::ostream &operator<<(std::ostream &os, const InclusionIntegratorInterface &approximator) {
    approximator.write(os);
    return os;
}

Bool operator==(const InclusionIntegrator &lhs, const InclusionIntegrator &rhs) {
    return lhs._ptr->operator==(*rhs._ptr);
}

Bool operator<(const InclusionIntegrator &lhs, const InclusionIntegrator &rhs) {
    return lhs._ptr->operator<(*rhs._ptr);
}

std::ostream &operator<<(std::ostream &os, const InclusionIntegrator &approximator) {
    os << *approximator._ptr;
    return os;
}

bool InclusionIntegrator::is_reach_rigorous() const { return _ptr->is_reach_rigorous(); }

Nat InclusionIntegrator::index() const { return _ptr->index(); }

Nat InclusionIntegrator::num_params_per_input() const { return _ptr->num_params_per_input(); }

InclusionIntegrator::operator const InclusionIntegratorInterface &() const { return *_ptr; }

InclusionIntegrator *InclusionIntegrator::clone() const { return new InclusionIntegrator(*this); }

List<ValidatedVectorMultivariateFunctionPatch> InclusionIntegrator::reach(const BoxDomainType &D, const ValidatedVectorMultivariateFunctionPatch &evolve_function, const UpperBoxType &B, const TimeStepType &t, const StepSizeType &h) const { return _ptr->reach(D, evolve_function, B, t, h); }

std::optional<InclusionSurrogateEquation> InclusionIntegrator::single_stage_surrogate(
    const Interval<TimeStepType>& time) const {
    return _ptr->single_stage_surrogate(time);
}

std::optional<InclusionPiecewiseSurrogate> InclusionIntegrator::piecewise_surrogate(
    const TimeStepType& t, const StepSizeType& h) const {
    return _ptr->piecewise_surrogate(t, h);
}

Vector<ErrorType> InclusionIntegrator::input_approximation_errors(
    const StepSizeType& h, const UpperBoxType& B) const {
    const auto exact_bound = cast_exact_box(B);
    if (!(h > StepSizeType(0u)) || exact_bound.is_empty() || !exact_bound.is_bounded())
        throw std::invalid_argument("Input approximation errors require a positive duration and a finite nonempty tube");
    return _ptr->input_approximation_errors(h, B);
}

InclusionLocalApproximation InclusionIntegrator::local_approximation(
    const BoxDomainType &D, const UpperBoxType &B, const TimeStepType &t, const StepSizeType &h) const {
    return _ptr->local_approximation(D, B, t, h);
}

ValidatedVectorMultivariateFunctionPatch InclusionIntegrator::evolve(const ValidatedVectorMultivariateFunctionPatch &reach_function, const TimeStepType &t) const { return _ptr->evolve(reach_function, t); }

template<class I>
decltype(auto) inline norm(const Box<I> &bx) { return norm(cast_vector(bx)); }

namespace {
static const typename ErrorType::PrecisionType error_precision = typename ErrorType::PrecisionType();

template<class M>
inline VectorScaledFunctionPatch<M> compose(const ValidatedVectorMultivariateFunctionPatch &g, const VectorScaledFunctionPatch<M> &f) {
    return compose(cast_unrestricted(g), f);
}

} // namespace

template<>
ErrorType wstar_multiplier<ZeroApproximation>() { return ErrorType(0u, error_precision); }
template<>
ErrorType wstar_multiplier<ConstantApproximation>() { return ErrorType(1u, error_precision); }
template<>
ErrorType wstar_multiplier<AffineApproximation>() { return ErrorType(5u, error_precision) / 3u; }
template<>
ErrorType wstar_multiplier<SinusoidalApproximation>() { return ErrorType(1.3645_dec, error_precision); }
template<>
ErrorType wstar_multiplier<PiecewiseApproximation>() { return ErrorType(1.25_x, error_precision); }

ErrorType vstar(const BoxDomainType &inputs) {
    ErrorType result(0u, error_precision);
    for (auto i: range(0, inputs.size())) {
        result = max(result, cast_positive(cast_exact(abs(inputs[i]).upper_bound())));
    }
    return result;
}

ErrorType zeroparam_worstcase_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h);
ErrorType oneparam_worstcase_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h);
template<class R>
ErrorType twoparam_worstcase_error(const ErrorConstants &n, const ErrorType &v, const ErrorType &w, const PositiveFloatDP &h);
ErrorType zeroparam_component_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h, SizeType j);
ErrorType oneparam_component_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h, SizeType j);
template<class R>
ErrorType twoparam_component_error(const ErrorConstants &n, const ErrorType &v, const ErrorType &w, const PositiveFloatDP &h, SizeType j);

template<class A, class R>
ErrorType worstcase_error(const ErrorConstants &n, const BoxDomainType &inputs, const PositiveFloatDP &h) {
    if constexpr (Same<A, ZeroApproximation>) {
        return zeroparam_worstcase_error(n, vstar(inputs), wstar<A>(inputs), h);
    } else if constexpr (Same<A, ConstantApproximation>) {
        return oneparam_worstcase_error(n, vstar(inputs), wstar<A>(inputs), h);
    } else {
        return twoparam_worstcase_error<R>(n, vstar(inputs), wstar<A>(inputs), h);
    }
}

template<class A, class R>
ErrorType component_error(const ErrorConstants &n, const BoxDomainType &inputs, const PositiveFloatDP &h, SizeType j) {
    if constexpr (Same<A, ZeroApproximation>) {
        return zeroparam_component_error(n, vstar(inputs), wstar<A>(inputs), h, j);
    } else if constexpr (Same<A, ConstantApproximation>) {
        return oneparam_component_error(n, vstar(inputs), wstar<A>(inputs), h, j);
    } else {
        return twoparam_component_error<R>(n, vstar(inputs), wstar<A>(inputs), h, j);
    }
}

ErrorConstants::ErrorConstants(const ErrorType &K_, const Vector<ErrorType> &Kj_, const ErrorType &pK_, const ErrorType &pKv_, const ErrorType &pKw_, const Vector<ErrorType> &pKj_, const Vector<ErrorType> &pKjv_, const Vector<ErrorType> &pKjw_,
                               const ErrorType &L_, const Vector<ErrorType> &Lj_, const ErrorType &pL_, const ErrorType &pLv_, const ErrorType &pLw_, const Vector<ErrorType> &pLj_, const Vector<ErrorType> &pLjv_, const Vector<ErrorType> &pLjw_,
                               const ErrorType &H_, const Vector<ErrorType> &Hj_, const ErrorType &pH_, const ErrorType &pHv_, const ErrorType &pHw_, const Vector<ErrorType> &pHj_, const Vector<ErrorType> &pHjv_, const Vector<ErrorType> &pHjw_,
                               const FloatDPUpperBound &Lambda_, const ErrorType &expLambda_, const ErrorType &expL_)
    : K(K_), Kj(Kj_), pK(pK_), pKv(pKv_), pKw(pKw_), pKj(pKj_), pKjv(pKjv_), pKjw(pKjw_),
      L(L_), Lj(Lj_), pL(pL_), pLv(pLv_), pLw(pLw_), pLj(pLj_), pLjv(pLjv_), pLjw(pLjw_),
      H(H_), Hj(Hj_), pH(pH_), pHv(pHv_), pHw(pHw_), pHj(pHj_), pHjv(pHjv_), pHjw(pHjw_),
      Lambda(Lambda_), expLambda(expLambda_), expL(expL_) {
    _dimension = Kj.size();
    ARIADNE_PRECONDITION(pKj.size() == _dimension and pKjv.size() == _dimension and pKjw.size() == _dimension and
                         Lj.size() == _dimension and pLj.size() == _dimension and pLjv.size() == _dimension and pLjw.size() == _dimension and
                         Hj.size() == _dimension and pHj.size() == _dimension and pHjv.size() == _dimension and pHjw.size() == _dimension);
}

auto ErrorConstants::values() const
    -> Tuple<ErrorType, Vector<ErrorType>, ErrorType, ErrorType, ErrorType, Vector<ErrorType>, Vector<ErrorType>, Vector<ErrorType>,
             ErrorType, Vector<ErrorType>, ErrorType, ErrorType, ErrorType, Vector<ErrorType>, Vector<ErrorType>, Vector<ErrorType>,
             ErrorType, Vector<ErrorType>, ErrorType, ErrorType, ErrorType, Vector<ErrorType>, Vector<ErrorType>, Vector<ErrorType>,
             FloatDPUpperBound, ErrorType, ErrorType> {
    return std::tie(this->K, this->Kj, this->pK, this->pKv, this->pKw, this->pKj, this->pKjv, this->pKjw, this->L, this->Lj, this->pL, this->pLv, this->pLw, this->pLj, this->pLjv, this->pLjw, this->H, this->Hj, this->pH, this->pHv, this->pHw, this->pHj, this->pHjv, this->pHjw, this->Lambda, this->expLambda, this->expL);
}

template<class A>
ErrorConstants
    compute_constants(const EffectiveVectorMultivariateFunction &noise_independent_component, const Vector<EffectiveVectorMultivariateFunction> &input_derivatives, const BoxDomainType &inputs, const PositiveFloatDP &h, const UpperBoxType &B) {
    auto n = noise_independent_component.result_size();
    auto m = input_derivatives.size();
    ErrorType ze(error_precision);
    ErrorType K = ze, pK = ze, pKv = ze, pKw = ze, L = ze, pL = ze, pLv = ze, pLw = ze, H = ze, pH = ze, pHv = ze, pHw = ze;
    Vector<ErrorType> Kj(n, error_precision), pKj(n, error_precision), pKjv(n, error_precision), pKjw(n, error_precision), Lj(n, error_precision), pLj(n, error_precision), pLjv(n, error_precision), pLjw(n, error_precision), Hj(n, error_precision), pHj(n, error_precision), pHjv(n, error_precision), pHjw(n, error_precision);
    FloatDPUpperBound Lambda(-infty, double_precision);

    auto Df = noise_independent_component.differential(cast_singleton(B), 2);
    for (auto j: range(n)) {
        auto Df_j = Df[j].expansion();
        ErrorType K_j = ze, L_j = ze, H_j = ze;
        FloatDPUpperBound Lambda_j = ze;
        for (auto ac: Df_j) {
            UniformReference<MultiIndex> a = ac.index();
            UniformReference<FloatDPBounds> c = ac.coefficient();
            if (a.degree() == 0) {
                K_j = mag(c);
            } else if (a.degree() == 1) {
                L_j += mag(c);
                if (a[j] == 1) {
                    Lambda_j += c.upper();
                } else {
                    Lambda_j += mag(c);
                }
            } else {
                // The differential was requested at order two; after
                // degrees zero and one, only degree two can remain.
                H_j += mag(c);
            }
        }
        K = max(K, K_j);
        L = max(L, L_j);
        H = max(H, H_j);
        Lambda = max(Lambda, Lambda_j);
        Kj[j] = K_j;
        Lj[j] = L_j;
        Hj[j] = H_j;
    }

    Matrix<ErrorType> pK_ij(m, n, error_precision), pL_ij(m, n, error_precision), pH_ij(m, n, error_precision);

    for (auto i: range(m)) {
        auto Diff_g_i = input_derivatives[i].differential(cast_singleton(B), 2);
        ErrorType pK_i = ze, pL_i = ze, pH_i = ze;
        for (auto j: range(n)) {
            auto Diff_g_ij = Diff_g_i[j].expansion();
            ErrorType g_ij = ze, Dg_ij = ze, D2g_ij = ze;
            for (auto ac: Diff_g_ij) {
                UniformReference<MultiIndex> a = ac.index();
                const FloatDPBounds &c = ac.coefficient();
                auto val = mag(c);
                if (a.degree() == 0) {
                    g_ij = val;
                    pK_ij[i][j] = val;
                } else if (a.degree() == 1) {
                    Dg_ij += val;
                    pL_ij[i][j] = max(pL_ij[i][j], ErrorType(val));
                } else {
                    // The differential was requested at order two; after
                    // degrees zero and one, only degree two can remain.
                    D2g_ij += val;
                    pH_ij[i][j] = max(pH_ij[i][j], ErrorType(val));
                }
            }
            pK_i = max(pK_i, g_ij);
            pL_i = max(pL_i, Dg_ij);
            pH_i = max(pH_i, D2g_ij);
        }
        pK += pK_i;
        pL += pL_i;
        pH += pH_i;
    }

    for (auto j: range(n)) {
        for (auto i: range(m)) {
            ErrorType Vi(abs(inputs[i]).upper_bound());
            ErrorType Wi(Vi * wstar_multiplier<A>());
            pKjv[j] += Vi * pK_ij[i][j];
            pLjv[j] += Vi * pL_ij[i][j];
            pHjv[j] += Vi * pH_ij[i][j];
            pKjw[j] += Wi * pK_ij[i][j];
            pLjw[j] += Wi * pL_ij[i][j];
            pHjw[j] += Wi * pH_ij[i][j];
        }
        pKv = max(pKv, pKjv[j]);
        pLv = max(pLv, pLjv[j]);
        pHv = max(pHv, pHjv[j]);
        pKw = max(pKw, pKjw[j]);
        pLw = max(pLw, pLjw[j]);
        pHw = max(pHw, pHjw[j]);
    }

    ErrorType expLambda = (possibly(Lambda > 0)) ? ErrorType(dexp(Lambda * h)) : ErrorType(1u, error_precision);
    ErrorType expL = cast_positive(exp(L * h));

    return ErrorConstants(K, Kj, pK, pKv, pKw, pKj, pKjv, pKjw,
                          L, Lj, pL, pLv, pLw, pLj, pLjv, pLjw,
                          H, Hj, pH, pHv, pHw, pHj, pHjv, pHjw,
                          Lambda, expLambda, expL);
}

ErrorType zeroparam_worstcase_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h) {
    return min(n.pK * n.expLambda * h, (n.K * 2u + n.pK) * h);
}
ErrorType zeroparam_component_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h, SizeType j) {
    return min(n.pKv * n.expL * h, min((n.Kj[j] * 2u + n.pKjv[j]) * h, n.pKv * n.expLambda * h));
}

ErrorType oneparam_worstcase_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h) {
    return pow(h, 2u) * ((n.K + n.pKv) * n.pLv + n.pKv * (n.L + n.pLw) * n.expLambda) * 2u;
}
ErrorType oneparam_component_error(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h, SizeType j) {
    return pow(h, 2u) * (n.pLjv[j] * (n.K + n.pKv) / 2u + (n.Lj[j] + n.pLjw[j]) * (n.pKv + n.pKw) * cast_positive(cast_exact(n.expLambda - 1u)) / (cast_positive(cast_exact(n.Lambda)) * h));
}

template<>
ErrorType twoparam_worstcase_error<AffineInputs>(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h) {
    return (n.pLv * n.pKv + n.pLw * n.pKw +
            h * (n.pKv + n.pKw) * ((n.pHw * 2u + n.H) * (n.K + n.pKw) + sqr(n.L) + (n.L * 3u + n.pLw * 2u) * n.pLw) * n.expLambda +
            (n.K + n.pKv) * h / 6u * ((n.H * (n.pKv + n.pKw) + n.L * (n.pLv + n.pLw)) * 3u + ((n.pHv + n.pHw) * n.K + n.L * (n.pLv + n.pLw)) * 4u)) /
           cast_positive(+1u - h * n.L / 2u - h * n.pLw) * pow(h, 2u) / 4u;
}
template<>
ErrorType twoparam_worstcase_error<AdditiveInputs>(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h) {
    return (n.H * (n.K + n.pKv) / 2u +
            (pow(n.L, 2u) + n.H * (n.K + n.pKv)) * n.expLambda) /
           cast_positive(+1u - h * n.L / 2u) * (n.pKv + n.pKw) * pow(h, 3u) / 4u;
}
template<>
ErrorType twoparam_worstcase_error<SingularInput>(const ErrorConstants &n, const ErrorType &, const ErrorType &, const PositiveFloatDP &h) {
    return ((n.pKv + n.pKw) * ((n.pHw * 2u + n.H) * (n.K + n.pKw) + sqr(n.L) + (n.L * 3u + 2u * n.pLw) * n.pLw) * n.expLambda +
            (n.K + n.pKv) / 6u * (((n.H * (n.pKv + n.pKw) + n.L * (n.pLv + n.pLw)) * 3u + ((n.pHv + n.pHw) * n.K + n.L * (n.pLv + n.pLw)) * 4u) + (n.pHv * n.pKv + sqr(n.pLv) + n.pHw * n.pKw + sqr(n.pLw)) * 8u)) *
           pow(h, 3u) / 4u / cast_positive(+1u - h * n.L / 2u - h * n.pLw);
}
template<>
ErrorType twoparam_worstcase_error<DualInputs>(const ErrorConstants &n, const ErrorType &v, const ErrorType &w, const PositiveFloatDP &h) {
    return twoparam_worstcase_error<AffineInputs>(n, v, w, h);
}

template<>
ErrorType twoparam_component_error<AffineInputs>(const ErrorConstants &n, const ErrorType &, const ErrorType &w, const PositiveFloatDP &h, SizeType j) {
    return (
               pow(h, 2u) * (n.pKv * n.pLjv[j] + n.pKw * n.pLjw[j]) +
               pow(h, 3u) * (((
                                  n.Hj[j] * (n.pKv + n.pKw) + n.Lj[j] * (n.pLv + n.pLw)) *
                                  (n.K + n.pKv) / 8u +
                              ((n.pHjv[j] + n.pHjw[j]) * n.K * (n.K + n.pKv) + n.L * (n.pLjv[j] + n.pLjw[j]) * (n.K + n.pKw)) / 6u) +
                             (n.pKv + n.pKw) * (n.Lj[j] * n.pLw + n.Lj[j] * n.pL + n.Hj[j] * (n.K + n.pKw)) * psi0(n.Lambda * h) +
                             (n.pKv + n.pKw) * (n.pLjv[j] * n.L + n.pLv * n.pLjv[j] + n.pHjw[j] * (n.K + n.pKw)) * psi1(n.Lambda * h))) /
           cast_positive(1u - h * (n.Lj[j] / 2u + w * n.pLj[j]));
}
template<>
ErrorType twoparam_component_error<AdditiveInputs>(const ErrorConstants &n, const ErrorType &v, const ErrorType &w, const PositiveFloatDP &h, SizeType j) {
    return pow(h, 3u) * (v + w) * (n.Hj[j] * (n.K + v) / 8u + (n.Lj[j] * n.L + n.Hj[j] * (n.K + w)) * psi0(n.Lambda * h)) / cast_positive(+1u - h * n.Lj[j] / 2u);
}
template<>
ErrorType twoparam_component_error<SingularInput>(const ErrorConstants &n, const ErrorType &, const ErrorType &w, const PositiveFloatDP &h, SizeType j) {
    return pow(h, 3u) * (((n.pHj[j] * n.pK * (n.K + n.pKv) + n.pL * n.pLj[j] * (n.K + n.pKw)) / 6u + (n.Hj[j] * (n.pKv + n.pKw) + n.Lj[j] * (n.pLv + n.pLw)) * (n.K + n.pKv) / 8u + ((n.pHjv[j] + n.pHjw[j]) * n.K * (n.K + n.pKv) + n.L * (n.pLjv[j] + n.pLjw[j]) * (n.K + n.pKw)) / 6u) + (n.pKv + n.pKw) * (n.Lj[j] * n.pLw + n.Lj[j] * n.pL + n.Hj[j] * (n.K + n.pKw)) * psi0(n.Lambda * h) + (n.pKv + n.pKw) * (n.pLjv[j] * n.L + n.pLv * n.pLjv[j] + n.pHjw[j] * (n.K + n.pKw)) * psi1(n.Lambda * h)) / cast_positive(1u - h * n.Lj[j] / 2u - h * w * n.pLj[j]);
}
template<>
ErrorType twoparam_component_error<DualInputs>(const ErrorConstants &n, const ErrorType &v, const ErrorType &w, const PositiveFloatDP &h, SizeType j) {
    return twoparam_component_error<AffineInputs>(n, v, w, h, j);
}

template<class A, class R>
Vector<ErrorType> ApproximationErrorProcessor<A, R>::process(const ErrorConstants &n, const PositiveFloatDP &h) const {
    Vector<ErrorType> result_worstcase(n.dimension(), worstcase_error<A, R>(n, _inputs, h));

    Vector<ErrorType> result_componentwise(n.dimension(), n.precision());
    for (auto j: range(n.dimension()))
        result_componentwise[j] = component_error<A, R>(n, _inputs, h, j);

    Vector<ErrorType> result(n.dimension(), n.precision());
    for (auto j: range(n.dimension())) {
        result[j] = min(result_worstcase[j], result_componentwise[j]);
    }

    return result;
}

template<class A, class R>
Vector<ErrorType> ApproximationErrorProcessor<A, R>::process(const PositiveFloatDP &h, const UpperBoxType &B) const {
    LOGGING_SCOPE_CREATE;
    ErrorConstants norms = compute_constants<A>(Ariadne::noise_independent_component(_f, _inputs.size()),
                                                Ariadne::input_derivatives(_f, _inputs.size()), _inputs, h, B);
    LOGGING_PRINTLN("norms: " << norms);
    Set<Nat> input_idx;
    for (SizeType i: range(_f.result_size(), _f.result_size() + _inputs.size())) {
        input_idx.insert(static_cast<Nat>(i));
    }
    if (is_additive_in(_f, input_idx))
        norms.pK = mag(norm(_inputs));
    return process(norms, h);
}

InclusionIntegrator
    InclusionIntegratorFactory::create(const EffectiveVectorMultivariateFunction &f, const BoxDomainType &inputs, const InputApproximation &approximation) const {
    if (approximation.handles(ZeroApproximation()))
        return InclusionIntegrator(new InclusionIntegratorImpl<ZeroApproximation>(f, inputs, _integrator));
    if (approximation.handles(ConstantApproximation()))
        return InclusionIntegrator(new InclusionIntegratorImpl<ConstantApproximation>(f, inputs, _integrator));
    if (approximation.handles(AffineApproximation()))
        return InclusionIntegrator(new InclusionIntegratorImpl<AffineApproximation>(f, inputs, _integrator));
    if (approximation.handles(SinusoidalApproximation()))
        return InclusionIntegrator(new InclusionIntegratorImpl<SinusoidalApproximation>(f, inputs, _integrator));
    if (not approximation.handles(PiecewiseApproximation()))
        ARIADNE_FAIL_MSG("Unhandled input approximation " << approximation);
    return InclusionIntegrator(new InclusionIntegratorImpl<PiecewiseApproximation>(f, inputs, _integrator));
}

template<class A>
Bool InclusionIntegratorImpl<A>::operator==(const InclusionIntegratorInterface &rhs) const {
    return instance_of<InclusionIntegratorImpl<A>>(&rhs);
}

template<class A>
Bool InclusionIntegratorImpl<A>::operator<(const InclusionIntegratorInterface &rhs) const {
    return this->index() < rhs.index();
}

template<class A>
std::optional<InclusionSurrogateEquation> InclusionIntegratorImpl<A>::single_stage_surrogate(
    const Interval<TimeStepType>& time) const {
    if constexpr (std::is_same_v<A, PiecewiseApproximation>) {
        return std::nullopt;
    } else {
        auto parameters = this->build_parameter_domain(_inputs);
        auto w = build_w_functions<A>(time, parameters, _f.result_size(), _inputs.size());
        return InclusionSurrogateEquation{substitute_v_with_w(_f, w), std::move(parameters)};
    }
}

template<class A>
std::optional<InclusionPiecewiseSurrogate> InclusionIntegratorImpl<A>::piecewise_surrogate(
    const TimeStepType& t, const StepSizeType& h) const {
    if constexpr (!std::is_same_v<A, PiecewiseApproximation>) {
        return std::nullopt;
    } else {
        if (!(h > StepSizeType(0u)))
            throw std::invalid_argument("Piecewise surrogate requires a positive duration");
        const SizeType n = _f.result_size();
        const SizeType m = _inputs.size();
        const TimeStepType middle = lower_bound(t + hlf(h));
        const TimeStepType end = lower_bound(t + h);
        const Interval<TimeStepType> first_time(t, middle);
        const Interval<TimeStepType> second_time(middle, end);
        auto parameters = this->build_parameter_domain(_inputs);
        auto first_field = substitute_v_with_w(
            _f, build_w_functions<A>(first_time, parameters, n, m));
        auto second_field = substitute_v_with_w(
            _f, this->build_secondhalf_piecewise_w_functions(second_time, parameters, n, m));
        return InclusionPiecewiseSurrogate{std::move(first_field), std::move(second_field),
            std::move(parameters), first_time, second_time};
    }
}

template<class A>
InclusionLocalApproximation InclusionIntegratorImpl<A>::local_approximation(
    const BoxDomainType &domx, const UpperBoxType &B, const TimeStepType &t, const StepSizeType &h) const {
    if constexpr (std::is_same_v<A, PiecewiseApproximation>) {
        const auto proposal = this->piecewise_surrogate(t, h);
        const auto middle = proposal->first_time.upper_bound();
        const auto end = proposal->second_time.upper_bound();
        auto errors = this->input_approximation_errors(h, B);
        const auto first_flow = this->_integrator->flow_step(
            proposal->first_field, domx, proposal->first_time, proposal->parameters, B);
        const auto first_endpoint = this->evolve(first_flow, middle);
        const auto second_domain = cast_exact_box(first_endpoint.range());
        const auto second_flow = this->_integrator->flow_step(
            proposal->second_field, second_domain, proposal->second_time, proposal->parameters, B);
        // Keep exactly the same input coordinates in both stages. The
        // composed surrogate includes both numerical errors, but not the
        // whole-step input approximation error. Its final section is valid;
        // the second-half patch is not a certificate for the whole tube.
        auto surrogate = this->build_secondhalf_piecewise_reach_function(
            first_endpoint, second_flow, middle, end);
        return InclusionLocalApproximation{std::move(surrogate), std::move(errors), A().is_reach_rigorous()};
    } else {
        if (!(h > StepSizeType(0u))) {
            throw std::invalid_argument("Local inclusion approximation requires a positive duration");
        }
        LOGGING_SCOPE_CREATE;

        TimeStepType new_t = lower_bound(t + h);

        Interval<TimeStepType> domt(t, new_t);

        auto e = this->input_approximation_errors(h, B);
        LOGGING_PRINTLN("approximation errors:" << e);
        const auto equation = this->single_stage_surrogate(domt);
        LOGGING_PRINTLN("Fw:" << equation->field);
        auto phi = this->_integrator->flow_step(equation->field, domx, domt, equation->parameters, B);
        return InclusionLocalApproximation{std::move(phi), std::move(e), A().is_reach_rigorous()};
    }
}

template<class A>
List<ValidatedVectorMultivariateFunctionPatch>
    InclusionIntegratorImpl<A>::reach(const BoxDomainType &domx, const ValidatedVectorMultivariateFunctionPatch &evolve_function, const UpperBoxType &B, const TimeStepType &t, const StepSizeType &h) const {
    LOGGING_SCOPE_CREATE;
    auto local = this->local_approximation(domx, B, t, h);
    add_errors(local.surrogate_flow, local.input_approximation_errors);

    List<ValidatedVectorMultivariateFunctionPatch> result;
    result.append(this->build_reach_function(evolve_function, local.surrogate_flow, t, lower_bound(t + h)));
    return result;
}

template<class A>
Vector<EffectiveScalarMultivariateFunction> InclusionIntegratorImpl<A>::build_secondhalf_piecewise_w_functions(const Interval<TimeStepType> &, const BoxDomainType &doma, SizeType n, SizeType m) const {
    auto zero = EffectiveScalarMultivariateFunction::zero(n + 1 + 2 * m);
    auto one = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 1_z);

    auto result = Vector<EffectiveScalarMultivariateFunction>(m, n + 1 + 2 * m);
    for (auto i: range(m)) {
        auto Vi = ExactNumber(doma[i].upper_bound());
        auto p0 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + i);
        auto p1 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + m + i);
        result[i] = (definitely(doma[i].upper_bound() == 0.0_exact) ? zero : p0 + (one - p0 * p0 / Vi / Vi) * p1);
    }
    return result;
}

template<class A>
ValidatedVectorMultivariateFunctionPatch InclusionIntegratorImpl<A>::build_secondhalf_piecewise_reach_function(
    const ValidatedVectorMultivariateFunctionPatch &evolve_function, const ValidatedVectorMultivariateFunctionPatch &Phi, const TimeStepType &t,
    const TimeStepType &new_t) const {
    // Evolve function is e(x,a,b) at s; Flow is phi(x,h,b)
    // Want (x,t,a,b):->phi(e(x,a,b),t-s,b))

    auto swp = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP &>(Phi.reference()).properties();

    SizeType n = evolve_function.result_size();
    SizeType b = Phi.argument_size() - (n + 1);

    SizeType a = evolve_function.argument_size() - n - b;

    BoxDomainType X = evolve_function.domain()[range(0, n)];
    BoxDomainType PA = evolve_function.domain()[range(n, n + a)];
    BoxDomainType PB = Phi.domain()[range(n + 1, n + 1 + b)];
    // TODO: Change to use FunctionPatch
    auto Tau = IntervalDomainType(t, new_t);
    BoxDomainType XTP = product(X, Tau, PA, PB);
    ValidatedVectorMultivariateTaylorFunctionModelDP xf = ValidatedVectorMultivariateTaylorFunctionModelDP::projection(XTP, range(0, n), swp);
    ValidatedScalarMultivariateTaylorFunctionModelDP tf = ValidatedScalarMultivariateTaylorFunctionModelDP::coordinate(XTP, n, swp);
    ValidatedVectorMultivariateTaylorFunctionModelDP af = ValidatedVectorMultivariateTaylorFunctionModelDP::projection(XTP, range(n + 1, n + 1 + a), swp);
    ValidatedVectorMultivariateTaylorFunctionModelDP bf = ValidatedVectorMultivariateTaylorFunctionModelDP::projection(XTP, range(n + 1 + a, n + 1 + a + b), swp);

    ValidatedVectorMultivariateTaylorFunctionModelDP ef = compose(evolve_function, join(xf, af, bf));

    return compose(Phi, join(ef, tf, bf));
}

template<class A>
ValidatedVectorMultivariateFunctionPatch InclusionIntegratorImpl<A>::build_reach_function(
    const ValidatedVectorMultivariateFunctionPatch &evolve_function, const ValidatedVectorMultivariateFunctionPatch &Phi, const TimeStepType &t,
    const TimeStepType &new_t) const {
    // Evolve function is e(x,a) at s; flow is phi(x,h,b)
    // Want (x,t,a,b):->phi(e(x,a),t-s,b))

    auto swp = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP &>(Phi.reference()).properties();

    SizeType n = evolve_function.result_size();

    SizeType a = evolve_function.argument_size() - n;
    SizeType b = Phi.argument_size() - (n + 1);

    BoxDomainType X = evolve_function.domain()[range(0, n)];
    BoxDomainType PA = evolve_function.domain()[range(n, n + a)];
    BoxDomainType PB = Phi.domain()[range(n + 1, n + 1 + b)];

    auto Tau = IntervalDomainType(t, new_t);
    BoxDomainType XTP = product(X, Tau, PA, PB);
    ValidatedVectorMultivariateTaylorFunctionModelDP xf(ValidatedVectorMultivariateTaylorFunctionModelDP::projection(XTP, range(0, n), swp));
    ValidatedVectorMultivariateTaylorFunctionModelDP tf(ValidatedScalarMultivariateTaylorFunctionModelDP::coordinate(XTP, n, swp));
    ValidatedVectorMultivariateTaylorFunctionModelDP af(ValidatedVectorMultivariateTaylorFunctionModelDP::projection(XTP, range(n + 1, n + 1 + a), swp));
    ValidatedVectorMultivariateTaylorFunctionModelDP bf(ValidatedVectorMultivariateTaylorFunctionModelDP::projection(XTP, range(n + 1 + a, n + 1 + a + b), swp));

    ValidatedVectorMultivariateTaylorFunctionModelDP ef = compose(evolve_function, join(xf, af));

    return compose(Phi, join(ef, tf, bf));
}

template<class A>
ValidatedVectorMultivariateFunctionPatch InclusionIntegratorImpl<A>::evolve(const ValidatedVectorMultivariateFunctionPatch &reach_function, const TimeStepType &t) const {
    return partial_evaluate(reach_function, reach_function.result_size(), t);
}

Void add_errors(ValidatedVectorMultivariateFunctionPatch &phi, const Vector<ErrorType> &e) {
    ARIADNE_PRECONDITION(phi.result_size() == e.size());
    ValidatedVectorMultivariateTaylorFunctionModelDP &tphi = dynamic_cast<ValidatedVectorMultivariateTaylorFunctionModelDP &>(phi.reference());
    for (auto i: range(e.size())) {
        tphi[i].add_error(e[i]);
    }
}

EffectiveVectorMultivariateFunction substitute_v_with_w(const EffectiveVectorMultivariateFunction &F, const Vector<EffectiveScalarMultivariateFunction> &w) {
    auto n = F.result_size();
    auto m = w.size();
    auto p = w[0].argument_size();

    auto coordinates = EffectiveVectorMultivariateFunction::coordinates(p);

    auto substitution = EffectiveVectorMultivariateFunction::zeros(n + m, p);
    for (auto i: range(n)) {
        substitution.set(i, coordinates[i]);
    }
    for (auto i: range(m)) {
        substitution.set(n + i, w[i]);
    }

    return compose(F, substitution);
}

template<class A>
BoxDomainType InclusionIntegratorImpl<A>::build_parameter_domain(const BoxDomainType &V) const {
    BoxDomainType result(0u);
    for (SizeType i = 0; i < this->_num_params_per_input; ++i)
        result = product(result, V);
    return result;
}

template<>
Vector<EffectiveScalarMultivariateFunction> build_w_functions<ZeroApproximation>(const Interval<TimeStepType> &, const BoxDomainType &, SizeType n, SizeType m) {
    auto result = Vector<EffectiveScalarMultivariateFunction>(m, n + 1);
    for (auto i: range(0, m))
        result[i] = EffectiveScalarMultivariateFunction::zero(n + 1);
    return result;
}

template<>
Vector<EffectiveScalarMultivariateFunction> build_w_functions<ConstantApproximation>(const Interval<TimeStepType> &, const BoxDomainType &, SizeType n, SizeType m) {
    auto result = Vector<EffectiveScalarMultivariateFunction>(m, n + 1 + m);
    for (auto i: range(0, m))
        result[i] = EffectiveScalarMultivariateFunction::coordinate(n + 1 + m, n + 1 + i);
    return result;
}

template<>
Vector<EffectiveScalarMultivariateFunction> build_w_functions<AffineApproximation>(const Interval<TimeStepType> &domt, const BoxDomainType &doma, SizeType n, SizeType m) {
    auto zero = EffectiveScalarMultivariateFunction::zero(n + 1 + 2 * m);
    auto one = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 1_z);
    auto three = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 3_z);
    auto t = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n);
    auto tk = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, domt.lower_bound());
    auto hc = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, domt.width());

    auto result = Vector<EffectiveScalarMultivariateFunction>(m, n + 1 + 2 * m);
    for (auto i: range(m)) {
        auto Vi = ExactNumber(doma[i].upper_bound());
        auto p0 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + i);
        auto p1 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + m + i);
        result[i] = (definitely(doma[i].upper_bound() == 0.0_exact) ? zero : p0 + three * (one - p0 * p0 / Vi / Vi) * p1 * (t - tk - hc / 2) / hc);
    }
    return result;
}

template<>
Vector<EffectiveScalarMultivariateFunction> build_w_functions<SinusoidalApproximation>(const Interval<TimeStepType> &domt, const BoxDomainType &doma, SizeType n, SizeType m) {
    auto zero = EffectiveScalarMultivariateFunction::zero(n + 1 + 2 * m);
    auto one = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 1_z);
    auto pgamma = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 1.1464_dec);
    auto gamma = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 4.162586_dec);
    auto t = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n);
    auto tk = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, domt.lower_bound());
    auto hc = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, domt.width());

    auto result = Vector<EffectiveScalarMultivariateFunction>(m, n + 1 + 2 * m);
    for (auto i: range(m)) {
        auto Vi = ExactNumber(doma[i].upper_bound());
        auto p0 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + i);
        auto p1 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + m + i);
        result[i] = (definitely(doma[i].upper_bound() == 0.0_exact) ? zero : p0 + (one - p0 * p0 / Vi / Vi) * pgamma * p1 * sin((t - tk - hc / 2) * gamma / hc));
    }
    return result;
}

template<>
Vector<EffectiveScalarMultivariateFunction> build_w_functions<PiecewiseApproximation>(const Interval<TimeStepType> &, const BoxDomainType &doma, SizeType n, SizeType m) {
    auto zero = EffectiveScalarMultivariateFunction::zero(n + 1 + 2 * m);
    auto one = EffectiveScalarMultivariateFunction::constant(n + 1 + 2 * m, 1_z);

    auto result = Vector<EffectiveScalarMultivariateFunction>(m, n + 1 + 2 * m);
    for (auto i: range(m)) {
        auto Vi = ExactNumber(doma[i].upper_bound());
        auto p0 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + i);
        auto p1 = EffectiveScalarMultivariateFunction::coordinate(n + 1 + 2 * m, n + 1 + m + i);
        result[i] = (definitely(doma[i].upper_bound() == 0.0_exact) ? zero : p0 - (one - p0 * p0 / Vi / Vi) * p1);
    }
    return result;
}

template<>
List<ValidatedVectorMultivariateFunctionPatch>
    InclusionIntegratorImpl<PiecewiseApproximation>::reach(const BoxDomainType &domx, const ValidatedVectorMultivariateFunctionPatch &evolve_function, const UpperBoxType &B, const TimeStepType &t, const StepSizeType &h) const {
    LOGGING_SCOPE_CREATE;

    List<ValidatedVectorMultivariateFunctionPatch> result;

    const auto proposal = this->piecewise_surrogate(t, h);
    const auto intermediate_t = proposal->first_time.upper_bound();
    const auto new_t = proposal->second_time.upper_bound();

    auto e = this->input_approximation_errors(h, B);
    LOGGING_PRINTLN("approximation errors:" << e);
    LOGGING_PRINTLN_AT(1, "Fw_hlf:" << proposal->first_field);

    auto phi_hlf = this->_integrator->flow_step(
        proposal->first_field, domx, proposal->first_time, proposal->parameters, B);
    auto intermediate_reach = this->build_reach_function(evolve_function, phi_hlf, t, intermediate_t);
    auto intermediate_evolve = this->evolve(intermediate_reach, intermediate_t);

    auto domx_second = cast_exact_box(intermediate_evolve.range());

    LOGGING_PRINTLN_AT(1, "Fw:" << proposal->second_field);
    auto phi = this->_integrator->flow_step(
        proposal->second_field, domx_second, proposal->second_time, proposal->parameters, B);
    add_errors(phi, e);

    // The reach set is only the second part, but this is ok since we can't use this reach set except for construction of the evolve set
    return this->build_secondhalf_piecewise_reach_function(intermediate_evolve, phi, intermediate_t, new_t);
}

template class ApproximationErrorProcessor<ZeroApproximation, AffineInputs>;
template class ApproximationErrorProcessor<ZeroApproximation, SingularInput>;
template class ApproximationErrorProcessor<ZeroApproximation, DualInputs>;
template class ApproximationErrorProcessor<ZeroApproximation, AdditiveInputs>;
template class ApproximationErrorProcessor<ConstantApproximation, AffineInputs>;
template class ApproximationErrorProcessor<ConstantApproximation, SingularInput>;
template class ApproximationErrorProcessor<ConstantApproximation, DualInputs>;
template class ApproximationErrorProcessor<ConstantApproximation, AdditiveInputs>;
template class ApproximationErrorProcessor<AffineApproximation, AffineInputs>;
template class ApproximationErrorProcessor<AffineApproximation, SingularInput>;
template class ApproximationErrorProcessor<AffineApproximation, DualInputs>;
template class ApproximationErrorProcessor<AffineApproximation, AdditiveInputs>;
template class ApproximationErrorProcessor<SinusoidalApproximation, AffineInputs>;
template class ApproximationErrorProcessor<SinusoidalApproximation, SingularInput>;
template class ApproximationErrorProcessor<SinusoidalApproximation, DualInputs>;
template class ApproximationErrorProcessor<SinusoidalApproximation, AdditiveInputs>;
template class ApproximationErrorProcessor<PiecewiseApproximation, AffineInputs>;
template class ApproximationErrorProcessor<PiecewiseApproximation, SingularInput>;
template class ApproximationErrorProcessor<PiecewiseApproximation, DualInputs>;
template class ApproximationErrorProcessor<PiecewiseApproximation, AdditiveInputs>;

} // namespace Ariadne
