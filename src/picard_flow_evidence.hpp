/***************************************************************************
 *            src/picard_flow_evidence.hpp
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

/** @file src/picard_flow_evidence.hpp
 *  @brief Retained global Picard proposals in their native Taylor arithmetic.
 */
#ifndef ARIADNE_PICARD_FLOW_EVIDENCE_HPP
#define ARIADNE_PICARD_FLOW_EVIDENCE_HPP

#include <type_traits>
#include "series_flow_evidence.hpp"

namespace Ariadne::IntegrationDetail {

template<class Model>
using PicardRaw = RawFloat<typename Model::PrecisionType>;

template<class Model>
struct TypedPicardUpdateEvidence {
    Model previous;
    Model defect;
};

//! \brief A finite native Picard recurrence with retained pre-uniform evidence.
template<class Model>
struct TypedTaylorPicardStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    std::optional<UpperBoxType> global_bound;
    std::vector<TypedPicardUpdateEvidence<Model>> updates;
    Model point;
    // Independent uniform cap, only when the global seed was certified.
    std::optional<std::vector<PicardRaw<Model>>> global_errors;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

template<class Model>
struct TypedGradedPicardStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    TypedPicardUpdateEvidence<Model> inclusion;
    std::vector<PicardRaw<Model>> trial_radii;
    std::vector<TypedPicardUpdateEvidence<Model>> updates;
    Model point;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief The certified solution enclosure and radii of the original global point.
template<class Model>
struct TypedTaylorPicardLeafEvidence {
    typename Model::RangeType solution_bound;
    std::vector<PicardRaw<Model>> radii;
};

using MPTaylorPicardStepCandidate = TypedTaylorPicardStepCandidate<ValidatedVectorMultivariateTaylorFunctionModelMP>;
using MPGradedPicardStepCandidate = TypedGradedPicardStepCandidate<ValidatedVectorMultivariateTaylorFunctionModelMP>;

//! \brief Generate MP proposals by the same recurrence used by the DP producer.
//! \details These are retained proposal data, not certified flow maps.
MPTaylorPicardStepCandidate prepare_mp_taylor_picard_candidate(
    const TaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit = std::nullopt);

MPGradedPicardStepCandidate prepare_mp_graded_picard_candidate(
    const GradedTaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit = std::nullopt);

//! \brief Certify the same global finite Picard proposal on an observed rectangle.
//! \details The caller supplies an exact enclosure of the carried initial
//! image; this entry does not infer a new carried geometry or accept a step.
//! The existing rectangular bounder still supplies the existence enclosure.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_taylor_picard_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters = nullptr);

//! \brief Certify the retained graded Picard trial tube and refinements in MP.
//! \details The caller supplies the exact DP observation geometry. No external
//! existence bounder or new local proposal is used.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_graded_picard_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters = nullptr);

//! \brief Certify MP Picard on a native carried observation, preserving its enclosure.
//! \details Only the Taylor range subdomain and transitional existence bounder
//! use the enclosing DP chart. Native parameter evidence is used by the Jacobian.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_taylor_picard_native_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Certify the same graded invariant tube on a native observation.
std::optional<TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_graded_picard_native_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters);

//! \brief Internal native producer qualification; solver must outlive the producer.
//! \details Public dispatch and native fresh-evidence completion are not yet enabled.
std::unique_ptr<NumericalProducerInterface<FloatMP>>
make_mp_picard_producer(const TaylorPicardIntegrator& solver, const FloatMP& limit);

std::unique_ptr<NumericalProducerInterface<FloatMP>>
make_mp_picard_producer(const GradedTaylorPicardIntegrator& solver, const FloatMP& limit);

} // namespace Ariadne::IntegrationDetail

#endif
