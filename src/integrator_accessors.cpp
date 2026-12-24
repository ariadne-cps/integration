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


Bool PreconditionedState::has_physical_mapping() const { return static_cast<Bool>(_physical_mapping != nullptr); }

const ValidatedVectorMultivariateFunctionPatch& PreconditionedState::physical_mapping() const { return *_physical_mapping; }

const Vector<FloatDP>& PreconditionedState::centre() const { return _centre; }

const Matrix<FloatDP>& PreconditionedState::linear_map() const { return _linear_map; }

const ExactBoxType& PreconditionedState::local_domain() const { return _local_domain; }

const ValidatedVectorMultivariateFunctionPatch& PreconditionedState::normalised_mapping() const { return _normalised_mapping; }

const ExactBoxType PreconditionedState::parameter_domain() const { return _normalised_mapping.domain(); }

PreconditionedState::PreconditionedState(
    Vector<FloatDP> centre,
    Matrix<FloatDP> linear_map,
    ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping) : _centre(std::move(centre)),
                                                                   _linear_map(std::move(linear_map)),
                                                                   _local_domain(std::move(local_domain)),
                                                                   _normalised_mapping(std::move(normalised_mapping)) {}

PreconditionedState::PreconditionedState(
    Vector<FloatDP> centre,
    Matrix<FloatDP> linear_map,
    ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping,
    ValidatedVectorMultivariateFunctionPatch physical_mapping) : _centre(std::move(centre)),
                                                                 _linear_map(std::move(linear_map)),
                                                                 _local_domain(std::move(local_domain)),
                                                                 _normalised_mapping(std::move(normalised_mapping)),
                                                                 _physical_mapping(std::make_shared<const ValidatedVectorMultivariateFunctionPatch>(
                                                                     std::move(physical_mapping))) {}

} // namespace Ariadne
