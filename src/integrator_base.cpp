/***************************************************************************
 *            integrator_base.cpp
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

/** @file src/integrator_base.cpp
 *  @brief Common integrator configuration and factory management.
 */

#include "integration/integrator_base.hpp"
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

IntegratorBase::IntegratorBase()
    : IntegratorBase(ThresholdSweeper<FloatDP>(dp, 1e-10)) {}

IntegratorBase::IntegratorBase(Sweeper<FloatDP> s)
    : _function_factory(make_taylor_function_patch_factory(s)), _native_taylor_factory(true) {}

IntegratorBase::IntegratorBase(const ValidatedFunctionPatchFactory& factory)
    : _function_factory(factory) {}

Void IntegratorBase::set_function_factory(const ValidatedFunctionPatchFactory& factory) {
    this->_function_factory = factory;
    this->_native_taylor_factory = false;
}

Void IntegratorBase::_set_native_taylor_factory(const Sweeper<FloatDP>& sweeper) {
    this->_function_factory = ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(sweeper));
    this->_native_taylor_factory = true;
}

std::optional<LocalAccuracySettings> IntegratorBase::local_accuracy_settings() const {
    if (!_native_taylor_factory) {
        return std::nullopt;
    }
    return _local_accuracy_settings();
}

Void IntegratorBase::_apply_local_accuracy(const std::optional<ExactDouble>&,
                                           const std::optional<Sweeper<FloatDP>>&) {
    throw std::invalid_argument("Local accuracy retuning is not supported by this integrator");
}

std::unique_ptr<IntegratorBase> IntegratorBase::with_local_accuracy(const LocalAccuracyProposal& proposal) const {
    const auto settings = local_accuracy_settings();
    if (!settings) {
        throw std::invalid_argument("Local accuracy retuning requires a supported native solver and factory");
    }
    if (proposal.absolute_sweep_threshold && proposal.ordinary_sweep_budget) {
        throw std::invalid_argument("Specify only one local sweeping parameter");
    }
    if (proposal.step_maximum_error) {
        const FloatDP tolerance(*proposal.step_maximum_error, dp);
        if (!is_finite(tolerance) || !(tolerance > FloatDP(0u, dp))) {
            throw std::invalid_argument("Local step accuracy tolerance must be finite and positive");
        }
    }
    std::optional<Sweeper<FloatDP>> sweeper;
    if (proposal.absolute_sweep_threshold) {
        sweeper = settings->sweeper.with_absolute_sweep_threshold(*proposal.absolute_sweep_threshold);
    } else if (proposal.ordinary_sweep_budget) {
        sweeper = settings->sweeper.with_ordinary_sweep_budget(*proposal.ordinary_sweep_budget);
    }
    std::unique_ptr<IntegratorBase> trial(this->clone());
    trial->_apply_local_accuracy(proposal.step_maximum_error, sweeper);
    return trial;
}

const ValidatedFunctionPatchFactory&
    IntegratorBase::function_factory() const {
    return this->_function_factory;
}

} // namespace Ariadne
