/***************************************************************************
 *            integrator_types.cpp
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

/** @file src/integrator_types.cpp
 *  @brief Integration attributes and flow result operations.
 */

#include "integration/integrator_types.hpp"
#include "integration/integrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "affine_step_profile.hpp"
#include "bounding_search_context.hpp"
#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/expansion.inl.hpp"
#include "algebra/matrix.hpp"
#include "algebra/polynomial.hpp"
#include "algebra/sweeper.hpp"
#include "algebra/vector.hpp"
#include "function/formula.hpp"
#include "function/function.hpp"
#include "function/function_model.hpp"
#include "function/function_patch.hpp"
#include "function/functional.hpp"
#include "function/scaling.hpp"
#include "function/taylor_function.hpp"
#include "function/taylor_model.hpp"
#include "graded_flow_candidate.hpp"
#include "series_flow_evidence.hpp"
#include "flow_box_arithmetic.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "inclusion_tube_evidence.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"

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

OutputStream& operator<<(OutputStream& os, const FlowStepModelType& fsm) {
    return os << static_cast<const ValidatedVectorMultivariateFunctionPatch&>(fsm);
}

OutputStream& operator<<(OutputStream& os, const FlowModelType& fm) {
    os << "[ ";
    for (SizeType i = 0; i != fm.size(); ++i) {
        if (i != 0u) {
            os << ",\n";
        }
        os << "  " << fm[i];
    }
    os << " ]";
    return os;
}
IncompleteFlowException::IncompleteFlowException(const StringType& what, const FlowStepModelType& model)
    : std::runtime_error(what), _computed_model(new FlowStepModelType(model)) {
}

IncompleteFlowException::IncompleteFlowException(const IncompleteFlowException& other)
    : std::runtime_error(other),
      _computed_model(new FlowStepModelType(other.computed_model())) {
}

} // namespace Ariadne
