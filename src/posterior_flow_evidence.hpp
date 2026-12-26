/***************************************************************************
 *            src/posterior_flow_evidence.hpp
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

/** @file src/posterior_flow_evidence.hpp
 *  @brief Native posterior Taylor preparation and correction evidence.
 */
#ifndef ARIADNE_POSTERIOR_FLOW_EVIDENCE_HPP
#define ARIADNE_POSTERIOR_FLOW_EVIDENCE_HPP

#include <optional>

#include "function/taylor_function.hpp"
#include "integration/posterior_taylor_integrator.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief One native point proposal and the actual posterior defect patches.
//! \details All patches retain their full native chart; no correction has
//! been attached. Native arguments are [state, fixed parameters, elapsed
//! time] for the point/residual, and [state, fixed parameters] for the
//! initial defect. These are not certified flow maps.
template<class Raw>
struct TypedPosteriorFlowEvidence {
    StepSizeType duration;
    StepSizeType initial_time;
    ExactBoxType parameters;
    bool timed;
    Raw limit;
    Raw trial_radius;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateTaylorFunctionModel<Raw> point;
    ValidatedVectorMultivariateTaylorFunctionModel<Raw> initial_defect;
    ValidatedVectorMultivariateTaylorFunctionModel<Raw> residual;
};
using PosteriorFlowEvidence = TypedPosteriorFlowEvidence<FloatDP>;
using MPPosteriorFlowEvidence = TypedPosteriorFlowEvidence<FloatMP>;

//! \brief Prepare the existing native Taylor proposal at exactly h.
//! \details The original recurrence, point selection, differentiation and
//! evaluation sweep are retained; only the defect range evaluation is
//! deferred. No partition, adaptation or local integration is performed.
PosteriorFlowEvidence prepare_posterior_flow_evidence(
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& initial, const StepSizeType& duration,
    const StepSizeType& initial_time, const ExactBoxType& parameters,
    bool timed, const FloatDP& limit, DegreeType spatial_degree,
    DegreeType temporal_degree);

MPPosteriorFlowEvidence prepare_posterior_flow_evidence(
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& initial, const StepSizeType& duration,
    const StepSizeType& initial_time, const ExactBoxType& parameters,
    bool timed, const FloatMP& limit, DegreeType spatial_degree,
    DegreeType temporal_degree);

//! \brief Prove the existing Picard correction on a native observation.
//! \details With no observation use the legacy full-domain range operations
//! and numerical exception contract. With an observation, evaluate shared
//! patches on the exact native state/parameter subbox over the ENTIRE
//! elapsed time interval; inconclusive numerical evidence returns nullopt.
//! The caller establishes the observation's relation to the carried leaf.
//! This proves only the path correction; independent endpoint evaluation,
//! arithmetic error budgets and any further native conditions still apply.
std::optional<FloatDP> posterior_flow_radius(
    const PosteriorFlowEvidence& candidate,
    const std::optional<ExactBoxType>& observation = std::nullopt);

//! \brief Native MP certificate; the observation is an outward restriction chart.
std::optional<FloatMP> posterior_flow_radius(
    const MPPosteriorFlowEvidence& candidate,
    const std::optional<ExactBoxType>& observation = std::nullopt);

} // namespace Ariadne::IntegrationDetail

#endif
