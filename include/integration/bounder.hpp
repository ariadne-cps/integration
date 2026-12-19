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

#include <functional>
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
     *  a local integration map. Older custom bounders retain their compute()
     *  contract; the default fixed-duration operation reports that this new
     *  operation is unavailable rather than calling an adaptive solve.
     */
    virtual std::optional<UpperBoxType> try_compute_fixed(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration) const;

    //! \brief Fixed-duration proof for the complete original rectangle (possibly a covering proof).
    using FixedDurationProof = std::function<std::optional<UpperBoxType>(const StepSizeType&)>;

    //! \brief Adapt the duration using only the supplied complete-domain proof.
    //! \details Try the original suggestion first; after each failed proof,
    //! try a strictly smaller duration with the SAME proof operation. Never
    //! fall back to compute(), which could hide unchecked intermediate trials.
    //! The default reports an unsupported adaptive-proof contract explicitly.
    virtual Pair<StepSizeType, UpperBoxType> compute_with_proof(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
        const FixedDurationProof& proof) const;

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

    //! \brief Common adaptive proof loop, preserving the bounder's retry floor and proposals.
    Pair<StepSizeType, UpperBoxType> compute_with_proof(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step,
        const FixedDurationProof& proof) const override;

  protected:
    //! \brief Native first-trial duration, used as an anchor, not a proof or a pruning threshold.
    virtual StepSizeType _retry_anchor(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, const StepSizeType& requested) const;

    //! \brief Native proposal sequence at and below the anchor; previous is absent on its first trial.
    virtual StepSizeType _retry_duration(const StepSizeType& current,
                                        const std::optional<StepSizeType>& previous) const;

    const LipschitzTolerance _lipschitz_tolerance;
    const MinimumStepSize _minimum_step_size;
};

//! \ingroup DifferentialEquationSubModule
//! \brief Compute bounds on the flow of a differential equation using a set-based Euler method.
class EulerBounder final : public BounderBase {
  public:
    /** @brief Construct the integration object. */
    EulerBounder(LipschitzTolerance lipschitz = DEFAULT_LIPSCHITZ_TOLERANCE, MinimumStepSize = DEFAULT_MINIMUM_STEP_SIZE);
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

  private:
    StepSizeType _retry_anchor(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, const StepSizeType& requested) const override;
    StepSizeType _retry_duration(const StepSizeType& current,
                                const std::optional<StepSizeType>& previous) const override;

    //! \brief Original Lipschitz step cap, shared with the adaptive entry point.
    StepSizeType _lipschitz_step(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
                                const StepSizeType& t, const BoxDomainType& A, const StepSizeType& h) const;
    //! \brief One existing Euler expansion/refinement attempt, without changing h.
    std::optional<UpperBoxType> _certify_duration(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, const StepSizeType& h) const;
    // Compute the bounds on the reach set of dx/dt = f(x,t,a) starting at time t, for a suggested step size of h.
    /** @brief Perform the integration operation. */
    Pair<StepSizeType, UpperBoxType> _compute(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const StepSizeType& t, const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const;
    // Compute a bounding box for the flow of f starting in D at T.lower() to time T.upper() with parameters A, assuming flow remains in B,
    // but widening D by INITIAL_WIDENING and the flow vectors by VECTOR_WIDENING.
    /** @brief Perform the integration operation. */
    UpperBoxType _formula(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const IntervalDomainType& T, const BoxDomainType& A, const UpperBoxType& B, PositiveFloatDP INITIAL_WIDENING, PositiveFloatDP VECTOR_WIDENING) const;
    /** @brief Perform the integration operation. */
    UpperBoxType _refinement(const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D, const IntervalDomainType& T, const BoxDomainType& A, const UpperBoxType& B) const;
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
