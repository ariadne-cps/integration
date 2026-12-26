/***************************************************************************
 *            integration/integrator_interface.hpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file integration/integrator_interface.hpp
 *  @brief Interface and error types for flow and integration solvers.
 */

#ifndef ARIADNE_INTEGRATOR_INTERFACE_HPP
#define ARIADNE_INTEGRATOR_INTERFACE_HPP

#include <iosfwd>
#include <memory>
#include <stdexcept>
#include <string>

#include "algebra/declarations.hpp"
#include "function/declarations.hpp"
#include "geometry/declarations.hpp"
#include "numeric/declarations.hpp"
#include "integration/integration_precision.hpp"

namespace Ariadne {

/** @brief Error raised when validated flow bounds are unavailable. */
struct FlowBoundsException : public std::runtime_error {
    FlowBoundsException(const StringType& what);
};

/** @brief Type representing flow step model type in integration algorithms. */
class FlowStepModelType;
/** @brief Type representing flow model type in integration algorithms. */
class FlowModelType;

template<class T>
class Suggestion;

//! \ingroup DifferentialEquationSubModule
//! \brief A solution to the differential equation could not be computed over the requested time interval.
struct IncompleteFlowException : public std::runtime_error {
    /** @brief Construct the integration object. */
    IncompleteFlowException(const StringType& what, const FlowStepModelType& model);
    /** @brief Construct the integration object. */
    IncompleteFlowException(const IncompleteFlowException& other);
    const FlowStepModelType& computed_model() const;

  private:
    std::unique_ptr<FlowStepModelType> _computed_model;
};

//! \ingroup DifferentialEquationSubModule
//! \brief A solution to a differential equation could not be computed within the requested tolerances.
struct FlowTimeStepException : public std::runtime_error {
    FlowTimeStepException(const StringType& what);
};

//! \ingroup DifferentialEquationSubModule
//! \brief The type to use for the size of a step of a continuous (or hybrid) system.
typedef Dyadic StepSizeType;

class ValidatedIntegrationRequest;
class ValidatedIntegrationStep;
template<class P>
class FunctionPatchFactory;
using ValidatedFunctionPatchFactory = FunctionPatchFactory<ValidatedTag>;

//! \brief Strategy for explicit reconditioning of a complete enclosure.
//! \details KUHN combines reduction of eligible Taylor terms with exposure
//! of uniform error as new parameters. The enclosure owner decides when to
//! apply the complete operation and may supply a limit on new parameters.
enum class ReconditioningStrategy { KUHN };
inline constexpr ReconditioningStrategy DEFAULT_RECONDITIONING_STRATEGY = ReconditioningStrategy::KUHN;

//! \ingroup DifferentialEquationSubModule
//! \brief Common numerical interface for validated equation and inclusion solvers.
class IntegratorInterface {
  public:
    //! \brief Virtual destructor.
    virtual ~IntegratorInterface() = default;

    //! \brief Make a dynamically-allocated copy.
    virtual IntegratorInterface* clone() const = 0;

    //! \brief Compute the certified numerical step, with its native reach and endpoint.
    virtual ValidatedIntegrationStep step(const ValidatedIntegrationRequest& request) const = 0;

    //! \brief Explicit per-transaction arithmetic through the polymorphic interface.
    //! \details Legacy external implementations retain DP support; MP is never
    //! silently dispatched to the legacy step.
    virtual ValidatedIntegrationStep step_at_precision(const ValidatedIntegrationRequest& request,
        const IntegrationStepSelection& selection) const;

    //! \brief Factory for validated function patches used by clients of the solver.
    virtual const ValidatedFunctionPatchFactory& function_factory() const = 0;

    //! \brief Strategy for callers that explicitly recondition their enclosure.
    virtual ReconditioningStrategy reconditioning_strategy() const { return DEFAULT_RECONDITIONING_STRATEGY; }

    //! \brief Write to an output stream.
    virtual OutputStream& _write(OutputStream& os) const = 0;

    //! \brief Write to an output stream.
    friend OutputStream& operator<<(OutputStream& os, const IntegratorInterface& integrator);
};

} // namespace Ariadne

#endif /* ARIADNE_INTEGRATOR_INTERFACE_HPP */
