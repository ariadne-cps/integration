/***************************************************************************
 *            tests/native_parameter_test_support.hpp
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

/** @file tests/native_parameter_test_support.hpp
 *  @brief Shared concrete model inspection and immutable bounding candidate for regression fixtures.
 */

#ifndef ARIADNE_INTEGRATION_NATIVE_PARAMETER_TEST_SUPPORT_HPP
#define ARIADNE_INTEGRATION_NATIVE_PARAMETER_TEST_SUPPORT_HPP

#include <stdexcept>
#include "ariadne-integration.hpp"
#include "function/taylor_function.hpp"

namespace Ariadne::Testing::NativeParameterSupport {

using NativeParameterTestDPBounds = FloatDPBounds;
using NativeParameterTestDPModel = ValidatedVectorMultivariateTaylorFunctionModelDP;

//! \brief Inspect the concrete DP error without assuming the type-erased error has raw().
inline FloatDP native_test_error(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const NativeParameterTestDPModel*>(patch.raw_pointer());
    if (native == nullptr) throw std::logic_error("Expected a native DP Taylor test patch");
    return native->error().raw();
}

//! \brief One immutable initial chart used by a fixed-duration bounding trial.
//! \details Only ranges of the shared state map are evaluated on a leaf.
struct BoundingCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunctionPatch mapping;
    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

} // namespace Ariadne::Testing::NativeParameterSupport

#endif
