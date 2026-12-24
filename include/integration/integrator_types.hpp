/***************************************************************************
 *            integration/integrator_types.hpp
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

/** @file integration/integrator_types.hpp
 *  @brief Shared integration attributes and flow result types.
 */

#ifndef ARIADNE_INTEGRATOR_TYPES_HPP
#define ARIADNE_INTEGRATOR_TYPES_HPP

#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "algebra/declarations.hpp"
#include "algebra/matrix.hpp"
#include "algebra/sweeper.hpp"
#include "function/affine.hpp"
#include "function/declarations.hpp"
#include "function/function_interface.hpp"
#include "function/function_patch.hpp"
#include "function/taylor_function.decl.hpp"
#include "geometry/declarations.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_base.hpp"
#include "integration/preconditioning.hpp"
#include "logging/logging.hpp"
#include "numeric/declarations.hpp"
#include "numeric/dyadic.hpp"
#include "utility/attribute.hpp"
#include "utility/pointer.hpp"

namespace Ariadne {

/** @brief Type representing real in integration algorithms. */
class Real;
template<class X>
class Vector;
template<class X>
class Differential;
template<class X>
class Procedure;
template<class I, class X>
class Polynomial;
template<class X>
using MultivariatePolynomial = Polynomial<MultiIndex, X>;

template<class P>
class FunctionPatchFactoryInterface;
typedef FunctionPatchFactoryInterface<ValidatedTag> ValidatedFunctionPatchFactoryInterface;
typedef SharedPointer<const ValidatedFunctionPatchFactoryInterface> ValidatedFunctionPatchFactoryPointer;
typedef SharedPointer<const ValidatedFunctionPatchFactoryInterface> FunctionFactoryPointer;
typedef SharedPointer<const BounderInterface> BounderPointer;

/** @brief Type representing step maximum error in integration algorithms. */
struct StepMaximumError : Attribute<ApproximateDouble> {
    StepMaximumError(ApproximateDouble x);
    StepMaximumError(double x);
};

/** @brief Type representing step sweep threshold in integration algorithms. */
struct StepSweepThreshold : Attribute<ApproximateDouble> {
    explicit StepSweepThreshold(const ApproximateDouble& value);
};
/** @brief Type representing order in integration algorithms. */
struct Order : Attribute<DegreeType> {
    Order(DegreeType v);
};
/** @brief Type representing spacial order in integration algorithms. */
struct SpacialOrder : Attribute<DegreeType> {
    SpacialOrder(DegreeType v);
};
/** @brief Type representing temporal order in integration algorithms. */
struct TemporalOrder : Attribute<DegreeType> {
    TemporalOrder(DegreeType v);
};
/** @brief Type representing minimum spacial order in integration algorithms. */
struct MinimumSpacialOrder : Attribute<DegreeType> {
    MinimumSpacialOrder(DegreeType v);
};
/** @brief Type representing minimum temporal order in integration algorithms. */
struct MinimumTemporalOrder : Attribute<DegreeType> {
    MinimumTemporalOrder(DegreeType v);
};
/** @brief Type representing maximum spacial order in integration algorithms. */
struct MaximumSpacialOrder : Attribute<DegreeType> {
    MaximumSpacialOrder(DegreeType v);
};
/** @brief Type representing maximum temporal order in integration algorithms. */
struct MaximumTemporalOrder : Attribute<DegreeType> {
    MaximumTemporalOrder(DegreeType v);
};

extern const Generator<StepMaximumError> step_maximum_error;
extern const Generator<StepSweepThreshold> step_sweep_threshold;
extern const Generator<Order> order;
extern const Generator<SpacialOrder> spacial_order;
extern const Generator<TemporalOrder> temporal_order;
extern const Generator<MinimumTemporalOrder> minimum_temporal_order;
extern const Generator<MinimumSpacialOrder> minimum_spacial_order;
extern const Generator<MaximumSpacialOrder> maximum_spacial_order;
extern const Generator<MaximumTemporalOrder> maximum_temporal_order;

//! \brief Class used for storing the result of a flow step.
class FlowStepModelType : public ValidatedVectorMultivariateFunctionPatch {
  public:
    using ValidatedVectorMultivariateFunctionPatch::ValidatedVectorMultivariateFunctionPatch;
    FlowStepModelType(const ValidatedVectorMultivariateFunctionPatch& fsmt);
    /** @brief Apply the corresponding integration operator. */
    friend OutputStream& operator<<(OutputStream& os, const FlowStepModelType& flwstpm);
};

//! \brief Class used for storing the result of a flow tube.
class FlowModelType : public List<ValidatedVectorMultivariateFunctionPatch> {
  public:
    using List<ValidatedVectorMultivariateFunctionPatch>::List;
    /** @brief Apply the corresponding integration operator. */
    friend OutputStream& operator<<(OutputStream& os, const FlowModelType& flwm);
};

} // namespace Ariadne

#endif /* ARIADNE_INTEGRATOR_TYPES_HPP */
