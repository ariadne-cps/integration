/***************************************************************************
 *            integration/bounder.hpp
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

/** @file integration/bounder.hpp
 *  @brief Flow bounding strategies and interfaces for ordinary differential equations.
 */

#ifndef ARIADNE_BOUNDER_HPP
#define ARIADNE_BOUNDER_HPP

#include <optional>

#include "algebra/algebra.hpp"
#include "function/domain.hpp"
#include "function/function_model.hpp"
#include "integrator_interface.hpp"
#include "logging/logging.hpp"
#include "utility/attribute.hpp"
#include "utility/typedefs.hpp"

namespace Ariadne {

//! \brief An argument is a suggestion or hint, which is allowed to be ignored or used approximately.
template<class T>
class Suggestion {
    T _suggestion;

  public:
    explicit Suggestion(const T& t) : _suggestion(t) {}
    template<class TT>
        requires Convertible<TT, T>
    Suggestion(const Suggestion<TT>& s)
        : Suggestion(s.suggestion()) {}
    /** @brief Perform the integration operation. */
    template<class TT>
    friend Suggestion<TT> suggest(TT&& t);
    const T& suggestion() const { return _suggestion; }
    explicit operator T&() { return _suggestion; }
    explicit operator const T&() const { return _suggestion; }
};
template<class T>
Suggestion<T> suggest(T&& t) { return Suggestion<T>{std::forward<T>(t)}; }

/** @brief Error raised when a flow bound cannot be established. */
class BoundingNotFoundException : public std::runtime_error {
  public:
    BoundingNotFoundException(const String& str);
};

/** @brief Type representing lipschitz tolerance in integration algorithms. */
struct LipschitzTolerance : Attribute<ExactDouble> {
    LipschitzTolerance(const ExactDouble& value);
};
extern const Generator<LipschitzTolerance> lipschitz_tolerance;
/** @brief Construct the integration object. */
extern const LipschitzTolerance DEFAULT_LIPSCHITZ_TOLERANCE;
/** @brief Type representing minimum step size in integration algorithms. */
struct MinimumStepSize : Attribute<ExactDouble> {
    MinimumStepSize(const ExactDouble& value);
};
extern const Generator<MinimumStepSize> minimum_step_size;
/** @brief Construct the integration object. */
extern const MinimumStepSize DEFAULT_MINIMUM_STEP_SIZE;

//! \ingroup DifferentialEquationSubModule
//! \brief Interface for classes calculating the bounds of a flow.
class BounderInterface {
  public:
    //! \brief Compute a pair \f$(h,B)\f$ consisting of a bound \a B for the flow
    //! of \f$\dt{x}=f(x)\f$ starting in \f$dom\f$  for time step \f$h\leq h_{sug}\f$.
    //! <br>
    //! Arguments: \f$f\f$ is the \a vector_field, \f$dom\f$ is the \a state_domain and \f$h_{sug}\f$ is the suggested time step.
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const Suggestion<StepSizeType>& hsug) const = 0;

    //! \brief Compute a pair \f$(h,B)\f$ consisting of a bound \a B for the flow
    //! of \f$\dt{x}=f(x,t)\f$ starting in \f$dom\f$  for time step \f$h\leq h_{sug}\f$.
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& differential_equation, const BoxDomainType& state_domain, const StepSizeType& initial_time, const Suggestion<StepSizeType>& suggested_time_step) const = 0;

    //! \brief Compute a pair \f$(h,B)\f$ consisting of a bound \a B for the flow
    //! of \f$\dt{x}=f(x,a)\f$ starting in \f$D\f$ with \f$a\in A\f$ for time step \f$h\leq h_{sug}\f$.
    //! <br>
    //! Arguments: \f$f\f$ is the \a vector_field, \f$D\f$ is the \a state_domain and \f$h_{sug}\f$ is the suggested time step.
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& vector_field, const BoxDomainType& state_domain, const BoxDomainType& parameter_domain, const Suggestion<StepSizeType>& suggested_time_step) const = 0;

    //! \brief Compute a pair \f$(h,B)\f$ consisting of a bound \a B for the flow
    //! of \f$\dt{x}=f(x,t,a)\f$ starting in \f$D\f$ with \f$a\in A\f$ for time step \f$h\leq h_{sug}\f$.
    //! Arguments: \f$f\f$ is the \a vector_field, \f$dom\f$ is the \a state_domain and \f$h_{sug}\f$ is the suggested time step.
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& differential_equation, const BoxDomainType& state_domain, const StepSizeType& initial_time, const BoxDomainType& parameter_domain, const Suggestion<StepSizeType>& suggested_time_step) const = 0;

    /** @brief Try the existing numerical bounding proof at exactly the requested duration.
     *  @details No time-step selection or retry is allowed. Return a certified
     *  bound for the complete state/parameter box and time interval, or nullopt
     *  if the proof is inconclusive. The explicit-time flag selects the existing
     *  field convention. This operation does not choose a partition or construct
     *  a local integration map. The compatibility implementation for older
     *  custom bounders calls compute() once with the requested cap and accepts
     *  only a certified result at exactly that duration. A smaller returned
     *  duration is inconclusive, not a new trial duration. Override this method
     *  to avoid the potentially adaptive internals of the legacy compute().
     *  Native bounders implement the fixed proof directly.
     */
    virtual std::optional<UpperBoxType> try_compute_fixed(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration) const;

    //! \brief Adaptive MP flow bounding on native state and parameter rectangles.
    //! \details Standalone bounder operation; integration producers must use
    //! fixed-duration proofs so that the common transaction owns retries.
    //! Legacy bounders reject this capability rather than falling back to DP.
    virtual Pair<StepSizeType, Vector<FloatMPBounds>> compute_mp(
        const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
        const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
        bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
        MultiplePrecision precision) const;

    //! \brief Fixed-duration MP proof on native state and parameter rectangles.
    //! \details The explicit bit count applies to every numerical argument,
    //! evaluation and result. Legacy bounders reject this capability rather
    //! than silently narrowing the proof to DP.
    virtual std::optional<Vector<FloatMPBounds>> try_compute_fixed_mp(
        const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
        const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration, MultiplePrecision precision) const;

  public:
    /** @brief Perform the integration operation. */
    virtual Void _write(OutputStream& os) const = 0;
    /** @brief Perform the integration operation. */
    virtual BounderInterface* clone() const = 0;

    /** @brief Apply the corresponding integration operator. */
    friend OutputStream& operator<<(OutputStream& os, const BounderInterface& bounder);

    virtual ~BounderInterface() = default;
};

/** @brief Type representing bounder base in integration algorithms. */
class BounderBase : public BounderInterface {
  public:
    /** @brief Construct the integration object. */
    BounderBase(LipschitzTolerance lipschitz, MinimumStepSize minimum_step);
    /** @brief Compute the requested flow, enclosure, or integration step. */
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const Suggestion<StepSizeType>& hsug) const override;
    /** @brief Compute the requested flow, enclosure, or integration step. */
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const Suggestion<StepSizeType>& hsug) const override;
    /** @brief Compute the requested flow, enclosure, or integration step. */
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const override = 0;
    /** @brief Compute the requested flow, enclosure, or integration step. */
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const override = 0;

  protected:
    const LipschitzTolerance _lipschitz_tolerance;
    const MinimumStepSize _minimum_step_size;
};

//! \ingroup DifferentialEquationSubModule
//! \brief Compute bounds on the flow of a differential equation using a set-based Euler method.
class EulerBounder final : public BounderBase {
  public:
    /** @brief Construct the integration object. */
    EulerBounder(LipschitzTolerance lipschitz = DEFAULT_LIPSCHITZ_TOLERANCE, MinimumStepSize = DEFAULT_MINIMUM_STEP_SIZE);
    //! \brief Configure an exact dyadic Lipschitz budget without narrowing to DP.
    static EulerBounder with_exact_lipschitz_tolerance(
        const Dyadic& tolerance, MinimumStepSize minimum_step = DEFAULT_MINIMUM_STEP_SIZE);
    //! \brief Configure both the Lipschitz budget and retry floor as exact dyadics.
    //! \details The floor constrains retries, not a successful initial proposal
    //! or a separately requested fixed-duration proof.
    static EulerBounder with_exact_configuration(
        const Dyadic& tolerance, const Dyadic& minimum_duration);
    using BounderBase::compute;
    /** @brief Compute the requested flow, enclosure, or integration step. */
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const override;
    /** @brief Compute the requested flow, enclosure, or integration step. */
    virtual Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const override;
    virtual Void _write(OutputStream& os) const override;
    virtual EulerBounder* clone() const override;
    //! \brief Fixed-duration Euler bounding proof, using the existing Lipschitz limit.
    std::optional<UpperBoxType> try_compute_fixed(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration) const override;
    //! \brief Native MP adaptive Euler bounding with the shared exact retry ladder.
    Pair<StepSizeType, Vector<FloatMPBounds>> compute_mp(
        const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
        const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
        bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
        MultiplePrecision precision) const override;
    std::optional<Vector<FloatMPBounds>> try_compute_fixed_mp(
        const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
        const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration, MultiplePrecision precision) const override;

  private:
    Dyadic _exact_lipschitz_tolerance;
    Dyadic _exact_minimum_duration;
    //! \brief DP geometry adapter to the common native Lipschitz duration cap.
    StepSizeType _lipschitz_step(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
                                const StepSizeType& t, const BoxDomainType& A, const StepSizeType& h) const;
    //! \brief One existing Euler expansion/refinement attempt, without changing h.
    std::optional<UpperBoxType> _certify_duration(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, const StepSizeType& h) const;
    // Compute the bounds on the reach set of dx/dt = f(x,t,a) starting at time t, for a suggested step size of h.
    /** @brief Perform the integration operation. */
    Pair<StepSizeType, UpperBoxType> _compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const;

};

/** @brief Type representing bounder handle in integration algorithms. */
class BounderHandle {
  private:
    SharedPointer<BounderInterface> _impl;

  public:
    BounderHandle(const BounderInterface& bounder);
    BounderHandle(const BounderHandle& other);
    BounderHandle& operator=(const BounderHandle& other);

    operator const BounderInterface&() const;

    //! \brief Forward standalone native MP adaptive bounding.
    Pair<StepSizeType, Vector<FloatMPBounds>> compute_mp(
        const ValidatedVectorMultivariateFunction& f, const Vector<FloatMPBounds>& state_domain,
        const StepSizeType& initial_time, const Vector<FloatMPBounds>& parameter_domain,
        bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
        MultiplePrecision precision) const;

    //! \brief Forward the fixed-duration proof without adaptive fallback.
    std::optional<UpperBoxType> try_compute_fixed(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration) const;

    Void _write(OutputStream& os) const;
    BounderHandle* clone() const;

    /** @brief Compute the requested flow, enclosure, or integration step. */
    Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const Suggestion<StepSizeType>& hsug) const;

    /** @brief Compute the requested flow, enclosure, or integration step. */
    Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const;

    /** @brief Compute the requested flow, enclosure, or integration step. */
    Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const Suggestion<StepSizeType>& hsug) const;

    /** @brief Compute the requested flow, enclosure, or integration step. */
    Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const;
};

} // namespace Ariadne

#endif /* ARIADNE_BOUNDER_HPP */
