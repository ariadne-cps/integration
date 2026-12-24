/***************************************************************************
 *            src/integrator_accessors.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/integrator_accessors.cpp
 *  @brief Non-template integration configuration and state accessors.
 */

#include "integration/integrator.hpp"

namespace Ariadne {

const Generator<StepMaximumError> step_maximum_error{};
const Generator<StepSweepThreshold> step_sweep_threshold{};
const Generator<Order> order{};
const Generator<SpacialOrder> spacial_order{};
const Generator<TemporalOrder> temporal_order{};
const Generator<MinimumTemporalOrder> minimum_temporal_order{};
const Generator<MinimumSpacialOrder> minimum_spacial_order{};
const Generator<MaximumSpacialOrder> maximum_spacial_order{};
const Generator<MaximumTemporalOrder> maximum_temporal_order{};

StepMaximumError::StepMaximumError(ApproximateDouble x) : Attribute<ApproximateDouble>(x) {}

StepMaximumError::StepMaximumError(double x) : Attribute<ApproximateDouble>(x) {}

StepSweepThreshold::StepSweepThreshold(const ApproximateDouble& value) : Attribute<ApproximateDouble>(value) {}

Order::Order(DegreeType v) : Attribute<DegreeType>(v) {}

SpacialOrder::SpacialOrder(DegreeType v) : Attribute<DegreeType>(v) {}

TemporalOrder::TemporalOrder(DegreeType v) : Attribute<DegreeType>(v) {}

MinimumSpacialOrder::MinimumSpacialOrder(DegreeType v) : Attribute<DegreeType>(v) {}

MinimumTemporalOrder::MinimumTemporalOrder(DegreeType v) : Attribute<DegreeType>(v) {}

MaximumSpacialOrder::MaximumSpacialOrder(DegreeType v) : Attribute<DegreeType>(v) {}

MaximumTemporalOrder::MaximumTemporalOrder(DegreeType v) : Attribute<DegreeType>(v) {}

FlowStepModelType::FlowStepModelType(const ValidatedVectorMultivariateFunctionPatch& fsmt) : ValidatedVectorMultivariateFunctionPatch(fsmt) {}

} // namespace Ariadne
