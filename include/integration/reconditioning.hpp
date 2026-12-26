/***************************************************************************
 *            integration/reconditioning.hpp
 *
 *  Copyright  2026  Luca Geretti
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

/** @file integration/reconditioning.hpp
 *  @brief Common parameter-domain change for enclosure reconditioning.
 */
#ifndef ARIADNE_RECONDITIONING_HPP
#define ARIADNE_RECONDITIONING_HPP

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#include <type_traits>

#include "function/taylor_remainder_policy.hpp"
#include "integration/preconditioning.hpp"
#include "integration/validated_integration_step.hpp"

namespace Ariadne {

//! \brief Immutable parameter-domain change for native Taylor patches.
//! \details Retain original axes in increasing order and append independent
//! error axes on [-1,1]. Function certifies the abstraction of discarded
//! variables and exposure of a uniform remainder. All maps of one enclosure
//! must use the same plan, including maps which keep their uniform error.
//! This is an enclosure enlargement, not an invertible chart change:
//! dependence on discarded axes may be lost, while retained axes preserve
//! their original physical intervals and normalized coefficients.
//! Protected axes cannot be discarded. The caller must protect every axis
//! required for fixed-parameter correlations before constructing the plan.
//! Error slots allocated to distinct uncertain components must be distinct
//! across the whole enclosure unless a common error is independently proved.
class ReconditioningPlan {
  public:
    using ScalarPatch = ValidatedScalarMultivariateTaylorFunctionModelDP;
    using VectorPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using Model = ScalarPatch::ModelType;
    using SymbolicState = ValidatedVectorTaylorFunction<FloatDP, SymbolicRemainderPolicy>;

  private:
    BoxDomainType _source;
    std::vector<SizeType> _retained;
    Array<SizeType> _discarded;
    SizeType _error_axes;

    //! \brief Apply the existing Function primitives without a fresh sweep.
    template<class NativeModel>
    NativeModel _apply_model(const NativeModel& model, std::optional<SizeType> error_slot) const {
        auto reduced = discard_variables(model, _discarded);
        if (!error_slot) {
            return embed(0u, reduced, _error_axes);
        }
        if (*error_slot >= _error_axes) {
            throw std::invalid_argument("Invalid reconditioning error slot");
        }
        // Expose the certified error in precisely the assigned appended
        // variable, not in an already retained physical parameter.
        auto before = embed(0u, reduced, *error_slot);
        auto exposed = embed_error(before);
        return embed(0u, exposed, _error_axes - *error_slot - 1u);
    }

  public:
    //! \brief Specify sorted discarded axes, a protection mask and appended slots.
    //! \details An empty mask means no protected axes. An empty discard
    //! list permits pure uniform-error exposure. A plan with neither
    //! operation is an identity. The protection mask describes source axes.
    ReconditioningPlan(BoxDomainType source, const std::vector<SizeType>& discarded,
                       SizeType error_axes, const std::vector<bool>& protected_axes = {})
        : _source(std::move(source)), _discarded(discarded.size()), _error_axes(error_axes) {
        const SizeType dimension = _source.dimension();
        if ((!protected_axes.empty() && protected_axes.size() != dimension) ||
            !std::is_sorted(discarded.begin(), discarded.end()) ||
            std::adjacent_find(discarded.begin(), discarded.end()) != discarded.end()) {
            throw std::invalid_argument("Invalid reconditioning axes");
        }
        for (SizeType i = 0u; i != discarded.size(); ++i) {
            const SizeType axis = discarded[i];
            if (axis >= dimension || (!protected_axes.empty() && protected_axes[axis])) {
                throw std::invalid_argument("Cannot discard an invalid or protected reconditioning axis");
            }
            _discarded[i] = axis;
        }
        for (SizeType axis = 0u; axis != dimension; ++axis) {
            if (!std::binary_search(discarded.begin(), discarded.end(), axis)) {
                _retained.push_back(axis);
            }
        }
        if (_error_axes > std::numeric_limits<SizeType>::max() - _retained.size()) {
            throw std::invalid_argument("Reconditioning dimension overflow");
        }
    }

    //! \brief Original common parameter domain.
    const BoxDomainType& source_domain() const { return _source; }

    //! \brief Original retained indices, also suitable for variable-kind metadata.
    const std::vector<SizeType>& retained_axes() const { return _retained; }

    //! \brief Number of appended independent error coordinates.
    SizeType error_axes() const { return _error_axes; }

    //! \brief Project an original or reduced domain and append error intervals.
    //! \details Reduced domains must be contained in the original domain.
    //! Never retain a restriction on a newly introduced uncertainty axis.
    BoxDomainType transform_domain(const BoxDomainType& domain) const {
        if (domain.dimension() != _source.dimension() || !definitely(subset(domain, _source))) {
            throw std::invalid_argument("Incompatible reconditioning domain");
        }
        BoxDomainType result(_retained.size() + _error_axes);
        for (SizeType i = 0u; i != _retained.size(); ++i) {
            result[i] = domain[_retained[i]];
        }
        for (SizeType i = _retained.size(); i != result.dimension(); ++i) {
            result[i] = IntervalDomainType(-1, 1);
        }
        return result;
    }

    //! \brief Common target parameter domain for transformed maps.
    BoxDomainType target_domain() const { return transform_domain(_source); }

    //! \brief Abstract discarded monomials jointly, without premature generator reduction.
    //! \details Intermediate policy is deliberately unlimited: a later exposure
    //! can move every direction into the common parameter domain. Do not carry
    //! this intermediate state into a numerical integration step.
    template<class State>
    State abstract_symbolic(const State& state) const {
        if (!(state.domain() == _source)) {
            throw std::invalid_argument("Reconditioning symbolic state must use the source domain");
        }
        std::vector<MultiIndex> terms;
        for (SizeType i = 0u; i != state.result_size(); ++i) {
            for (const auto& term: state.polynomial_part().model(i).expansion()) {
                for (const SizeType axis: _discarded) {
                    if (term.index()[axis] != 0u) {
                        terms.push_back(term.index());
                        break;
                    }
                }
            }
        }
        const State unlimited(state.polynomial_part(), state.symbolic_remainder(),
                                      SymbolicRemainderPolicy(std::numeric_limits<SizeType>::max()));
        const auto abstracted = unlimited.discard_terms(terms);
        const ReconditioningPlan projection(_source, std::vector<SizeType>(_discarded.begin(), _discarded.end()), 0u);
        return State(projection.apply_native_vector(abstracted.polynomial_part()), abstracted.symbolic_remainder(),
                             unlimited.remainder_policy());
    }

    //! \brief Number of nonzero shared generator and independent residual directions.
    template<class State>
    static SizeType symbolic_error_axes(const State& state) {
        const auto& remainder = state.symbolic_remainder();
        const typename State::Raw zero(0u, state.precision());
        SizeType count = 0u;
        for (SizeType j = 0u; j != remainder.number_of_generators(); ++j) {
            for (SizeType i = 0u; i != state.result_size(); ++i) {
                if (remainder.generators()[i][j] != zero) {
                    ++count;
                    break;
                }
            }
        }
        for (SizeType i = 0u; i != state.result_size(); ++i) {
            if (remainder.error()[i] != zero) {
                ++count;
            }
        }
        return count;
    }

    //! \brief Expose all symbolic directions using one coordinate per shared generator.
    //! \details The centre remains in the symbolic remainder, not an error
    //! axis. Restore the original generator budget after exposure. Extra
    //! appended axes are available for the other maps of the enclosure.
    //! Never materialize the symbolic remainder into independent intervals.
    template<class State>
    State apply_symbolic(const State& state) const {
        const auto abstracted = abstract_symbolic(state);
        const SizeType required = symbolic_error_axes(abstracted);
        if (required > _error_axes) {
            throw std::invalid_argument("Insufficient shared symbolic reconditioning slots");
        }
        const auto exposed = abstracted.expose_remainder(required);
        const ReconditioningPlan padding(exposed.domain(), {}, _error_axes - required);
        return State(padding.apply_native_vector(exposed.polynomial_part()), exposed.symbolic_remainder(),
                             state.remainder_policy());
    }

    //! \brief Transform a scalar map, optionally exposing its uniform error.
    //! \details Without a slot the discarded-term and inherited error stays
    //! uniform. The slot is relative to the appended axes, not the domain.
    template<class Patch>
    Patch apply_native_scalar(const Patch& patch, std::optional<SizeType> error_slot = std::nullopt) const {
        if (!(patch.domain() == _source)) {
            throw std::invalid_argument("Reconditioning patch must use the source domain");
        }
        return Patch(target_domain(), _apply_model(patch.model(), error_slot));
    }

    ScalarPatch apply(const ScalarPatch& patch, std::optional<SizeType> error_slot = std::nullopt) const {
        return apply_native_scalar(patch, error_slot);
    }

    //! \brief Transform a vector map with independent, optional output slots.
    //! \details Empty slots retains all uniform errors. Distinct outputs
    //! cannot use the same slot in this overload.
    template<class Patch>
    Patch apply_native_vector(const Patch& patch,
        const std::vector<std::optional<SizeType>>& slots = {}) const {
        if (!(patch.domain() == _source) || (!slots.empty() && slots.size() != patch.result_size())) {
            throw std::invalid_argument("Incompatible reconditioning vector map or error slots");
        }
        std::vector<bool> used(_error_axes, false);
        using NativeModel = std::remove_cvref_t<decltype(patch.model(0u))>;
        Vector<NativeModel> models(patch.result_size(),
            NativeModel(target_domain().dimension(), patch.properties()));
        for (SizeType i = 0u; i != patch.result_size(); ++i) {
            const auto slot = slots.empty() ? std::optional<SizeType>{} : slots[i];
            if (slot) {
                if (*slot >= _error_axes || used[*slot]) {
                    throw std::invalid_argument("Reconditioning output error slots must be distinct and valid");
                }
                used[*slot] = true;
            }
            models[i] = _apply_model(patch.model(i), slot);
        }
        return Patch(target_domain(), models);
    }

    VectorPatch apply(const VectorPatch& patch, const std::vector<std::optional<SizeType>>& slots = {}) const {
        return apply_native_vector(patch, slots);
    }
};

//! \brief Numerical policy independent of solver, QR and fresh step accuracy.
//! \details The spatial threshold is a physical-coordinate infinity norm
//! trigger on accumulated uniform state errors, not a bound on enclosure
//! width, clock/dwell error, or newly introduced numerical error.
//! The optional dimension limit counts retained and newly exposed axes.
//! No default stepping behaviour is enabled by constructing this policy.
template<class Raw>
struct TypedAdaptiveReconditioningConfiguration {
    Raw maximum_spacial_error;
    std::optional<SizeType> maximum_parameters = std::nullopt;
    bool enabled = true;
};

using AdaptiveReconditioningConfiguration = TypedAdaptiveReconditioningConfiguration<FloatDP>;

//! \brief Outcome of a numerical reconditioning decision.
enum class ReconditioningDecisionStatus {
    Disabled,
    NotRequired,
    Ready,
    ParameterLimitBlocked
};

//! \brief One ordinary scalar map of the same enclosure.
//! \details Supply clock, dwell, constraints or fixed-parameter components
//! in a stable caller-defined order. Exposure is opt-in. An optional
//! independent uniform-error trigger requires exposure; it never uses the
//! physical state's maximum_spacial_error. The caller must protect every
//! fixed-parameter dependency using the common protection mask.
template<class Raw>
struct TypedReconditioningAuxiliaryMap {
    ValidatedScalarMultivariateTaylorFunctionModel<Raw> map;
    bool expose_error = false;
    std::optional<Raw> maximum_error = std::nullopt;
};
using ReconditioningAuxiliaryMap = TypedReconditioningAuxiliaryMap<FloatDP>;

//! \brief Evidence and a common plan; only Ready contains an operation.
//! \details Ordinary slots are relative to the appended axes, one per
//! nonzero uniform state error after abstraction. For a symbolic decision
//! the slots vector is empty: apply_symbolic assigns shared directions in
//! Function's generator/residual order. Other enclosure maps can use the
//! same plan retaining their own uniform errors or their assigned slots.
//! State directions occupy the first state_error_axes appended coordinates.
//! Auxiliary slots follow in input order and never alias state directions.
struct ReconditioningDecision {
    ReconditioningDecisionStatus status;
    bool spatial_pressure;
    bool parameter_pressure;
    std::optional<ReconditioningPlan> plan;
    std::vector<std::optional<SizeType>> state_error_slots;
    bool auxiliary_pressure = false;
    SizeType state_error_axes = 0u;
    std::vector<std::optional<SizeType>> auxiliary_error_slots = {};
};

//! \brief Select a certified parameter plan for a physical state in native arithmetic.
//! \details The caller supplies protection for all fixed-parameter
//! dependencies of the enclosure. Rank eligible axes by the maximum
//! certified uniform radius after discarding that axis alone (ascending,
//! ties by source index). This is a deterministic heuristic, not a
//! globally optimal subset search. Recompute the actual joint abstraction
//! for every prefix, rather than adding the ranking scores. Rank using
//! physical state radii only (auxiliary maps may have different units),
//! but include every requested auxiliary exposure in the common cap.
//! The target cap includes explicit nonzero-error slots, and is never
//! silently violated. A blocked decision leaves the input unchanged.
//! This is an opt-in decision primitive; it does not execute a
//! reconditioning inside an integration step or alter controller history.
template<class Raw>
class TypedAdaptiveReconditioningPolicy {
  private:
    TypedAdaptiveReconditioningConfiguration<Raw> _configuration;

    struct Candidate {
        Raw maximum_error;
        SizeType error_axes;
        std::vector<std::optional<SizeType>> slots;
    };

    Raw _maximum_error(const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& state) const {
        const auto precision = _configuration.maximum_spacial_error.precision();
        if (state.precision() != precision)
            throw std::invalid_argument("Reconditioning state precision mismatch");
        Raw result(0u, precision);
        for (SizeType i = 0u; i != state.result_size(); ++i) {
            const auto component_error = state.model(i).error().raw();
            if (component_error.precision() != precision || !is_finite(component_error) ||
                component_error < Raw(0u, precision)) {
                throw std::invalid_argument("Invalid physical state reconditioning error");
            }
            result = max(result, component_error);
        }
        return result;
    }

    //! \brief Centered physical radius of the correlated remainder.
    Raw _maximum_error(const ValidatedVectorTaylorFunction<Raw, SymbolicRemainderPolicy>& state) const {
        const auto& remainder = state.symbolic_remainder();
        const auto precision = _configuration.maximum_spacial_error.precision();
        if (state.precision() != precision)
            throw std::invalid_argument("Reconditioning state precision mismatch");
        Raw result(0u, precision);
        for (SizeType i = 0u; i != state.result_size(); ++i) {
            const auto residual = remainder.error()[i];
            if (residual.precision() != precision || !is_finite(residual) || residual < Raw(0u, precision))
                throw std::invalid_argument("Invalid symbolic spatial reconditioning residual");
            Bounds<Raw> radius(residual);
            for (SizeType j = 0u; j != remainder.number_of_generators(); ++j) {
                const auto coefficient = remainder.generators()[i][j];
                if (coefficient.precision() != precision || !is_finite(coefficient))
                    throw std::invalid_argument("Invalid symbolic spatial reconditioning generator");
                radius += abs(Bounds<Raw>(coefficient));
            }
            if (!is_finite(radius.upper_raw())) {
                throw std::invalid_argument("Invalid symbolic spatial reconditioning error");
            }
            result = max(result, radius.upper_raw());
        }
        return result;
    }

    //! \brief Validate auxiliary metadata and evaluate independent triggers.
    bool _auxiliary_pressure(const BoxDomainType& domain,
                                    const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary) const {
        bool pressure = false;
        const auto precision = _configuration.maximum_spacial_error.precision();
        const Raw zero(0u, precision);
        for (const auto& entry: auxiliary) {
            const auto radius = entry.map.model().error().raw();
            if (!(entry.map.domain() == domain) || entry.map.precision() != precision ||
                radius.precision() != precision || !is_finite(radius) || radius < zero) {
                throw std::invalid_argument("Invalid auxiliary reconditioning map");
            }
            if (entry.maximum_error) {
                if (!entry.expose_error || entry.maximum_error->precision() != precision ||
                    !is_finite(*entry.maximum_error) || *entry.maximum_error < zero) {
                    throw std::invalid_argument("Invalid auxiliary reconditioning trigger");
                }
                if (radius > *entry.maximum_error) {
                    pressure = true;
                }
            }
        }
        return pressure;
    }

    //! \brief Allocate distinct auxiliary slots after the state directions.
    std::vector<std::optional<SizeType>> _allocate_auxiliary(
        const ReconditioningPlan& abstraction, const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary,
        SizeType& count) const {
        std::vector<std::optional<SizeType>> slots(auxiliary.size());
        for (SizeType i = 0u; i != auxiliary.size(); ++i) {
            const auto reduced = abstraction.apply_native_scalar(auxiliary[i].map);
            const auto radius = reduced.model().error().raw();
            if (radius.precision() != _configuration.maximum_spacial_error.precision() ||
                !is_finite(radius)) {
                throw std::invalid_argument("Invalid abstracted auxiliary reconditioning error");
            }
            if (auxiliary[i].expose_error && radius > Raw(0u, _configuration.maximum_spacial_error.precision())) {
                slots[i] = count++;
            }
        }
        return slots;
    }

    template<class Assess>
    ReconditioningDecision _decide(const BoxDomainType& domain, const Raw& initial_error,
                                   const std::vector<bool>& protected_axes,
                                   const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary, Assess assess) const {
        const SizeType dimension = domain.dimension();
        if (!protected_axes.empty() && protected_axes.size() != dimension) {
            throw std::invalid_argument("Invalid reconditioning protection mask");
        }
        const bool spatial = initial_error > _configuration.maximum_spacial_error;
        const auto cap = _configuration.maximum_parameters;
        const bool pressure = cap && dimension > *cap;
        const bool auxiliary_pressure = _auxiliary_pressure(domain, auxiliary);
        if (!_configuration.enabled) {
            return {ReconditioningDecisionStatus::Disabled, spatial, pressure, std::nullopt, {}, auxiliary_pressure, 0u, {}};
        }
        if (!spatial && !pressure && !auxiliary_pressure) {
            return {ReconditioningDecisionStatus::NotRequired, spatial, pressure, std::nullopt, {}, auxiliary_pressure, 0u, {}};
        }

        std::vector<SizeType> discarded;
        std::vector<std::pair<Raw, SizeType>> ranking;
        bool ranked = false;
        while (true) {
            const ReconditioningPlan abstraction(domain, discarded, 0u, protected_axes);
            auto candidate = assess(abstraction);
            SizeType count = candidate.error_axes;
            auto auxiliary_slots = _allocate_auxiliary(abstraction, auxiliary, count);
            const SizeType retained = dimension - discarded.size();
            if (!cap || (retained <= *cap && count <= *cap - retained)) {
                return {ReconditioningDecisionStatus::Ready, spatial, pressure,
                        ReconditioningPlan(domain, discarded, count, protected_axes),
                        std::move(candidate.slots), auxiliary_pressure, candidate.error_axes, std::move(auxiliary_slots)};
            }

            // Only compute scores when a dimension constraint actually
            // requires variable abstraction.
            if (!ranked) {
                for (SizeType axis = 0u; axis != dimension; ++axis) {
                    if (protected_axes.empty() || !protected_axes[axis]) {
                        const ReconditioningPlan trial(domain, {axis}, 0u, protected_axes);
                        ranking.emplace_back(assess(trial).maximum_error, axis);
                    }
                }
                std::sort(ranking.begin(), ranking.end(), [](const auto& left, const auto& right) -> bool {
                    if (left.first == right.first) {
                        return left.second < right.second;
                    }
                    return static_cast<bool>(left.first < right.first);
                });
                ranked = true;
            }
            if (discarded.size() == ranking.size()) {
                return {ReconditioningDecisionStatus::ParameterLimitBlocked, spatial, pressure, std::nullopt, {}, auxiliary_pressure, 0u, {}};
            }
            const auto axis = ranking[discarded.size()].second;
            discarded.insert(std::lower_bound(discarded.begin(), discarded.end(), axis), axis);
        }
    }

  public:
    explicit TypedAdaptiveReconditioningPolicy(TypedAdaptiveReconditioningConfiguration<Raw> configuration)
        : _configuration(std::move(configuration)) {
        const auto limit = _configuration.maximum_spacial_error;
        if (!is_finite(limit) || limit < Raw(0u, _configuration.maximum_spacial_error.precision())) {
            throw std::invalid_argument("Invalid maximum spacial error");
        }
    }

    const TypedAdaptiveReconditioningConfiguration<Raw>& configuration() const { return _configuration; }

    //! \brief Decide whether and how to recondition; do not mutate the input.
    ReconditioningDecision decide(const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& state,
                                  const std::vector<bool>& protected_axes = {},
                                  const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary = {}) const {
        return _decide(state.domain(), _maximum_error(state), protected_axes, auxiliary,
                       [&](const ReconditioningPlan& abstraction) {
                           const auto reduced = abstraction.apply_native_vector(state);
                           Candidate candidate{_maximum_error(reduced), 0u,
                                               std::vector<std::optional<SizeType>>(state.result_size())};
                           for (SizeType i = 0u; i != state.result_size(); ++i) {
                               if (reduced.model(i).error().raw() > Raw(0u, _configuration.maximum_spacial_error.precision())) {
                                   candidate.slots[i] = candidate.error_axes++;
                               }
                           }
                           return candidate;
                       });
    }

    //! \brief Decide from the symbolic centered radius, without boxing generators.
    //! \details Each nonzero generator requires one shared parameter, each
    //! nonzero residual one independent parameter. A known centre is not
    //! spatial uncertainty. A blocked cap never causes implicit boxing or
    //! premature generator reduction.
    ReconditioningDecision decide(const ValidatedVectorTaylorFunction<Raw, SymbolicRemainderPolicy>& state,
                                  const std::vector<bool>& protected_axes = {},
                                  const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary = {}) const {
        return _decide(state.domain(), _maximum_error(state), protected_axes, auxiliary,
                       [&](const ReconditioningPlan& abstraction) {
                           const auto reduced = abstraction.abstract_symbolic(state);
                           return Candidate{_maximum_error(reduced), ReconditioningPlan::symbolic_error_axes(reduced), {}};
                       });
    }
};

using AdaptiveReconditioningPolicy = TypedAdaptiveReconditioningPolicy<FloatDP>;

//! \brief Prepared change of physical parameterization and optional affine frame.
//! \details Only a Ready decision contains a replacement physical state.
//! The caller commits the replacement together with all transformed auxiliary
//! maps, then discards its old frame and numerical prediction history.
//! A failed or inactive decision does not change any accepted continuation.
template<class State>
struct PreparedReconditioning {
    ReconditioningDecision decision;
    std::optional<State> physical;
    std::optional<AffineContinuation> affine;
};

//! \brief Prepare ordinary physical reconditioning before optional refactorization.
//! \details Use the accepted physical endpoint, never the normalized map of
//! the old frame, to evaluate spatial pressure and rank discarded axes.
//! The caller supplies the carried-map factory (not necessarily the solver's
//! native factory). No affine arithmetic is performed for an inactive decision
//! or when orientation is absent. Existing integration defaults are unchanged.
template<class Raw>
PreparedReconditioning<ValidatedVectorMultivariateTaylorFunctionModel<Raw>> prepare_reconditioning(
    const TypedAdaptiveReconditioningPolicy<Raw>& policy, const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& physical,
    const ValidatedFunctionPatchFactory& factory,
    std::optional<AffinePreconditioningStrategy> orientation = std::nullopt,
    const std::vector<bool>& protected_axes = {},
    const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary = {}) {
    auto decision = policy.decide(physical, protected_axes, auxiliary);
    if (decision.status != ReconditioningDecisionStatus::Ready) {
        return {std::move(decision), std::nullopt, std::nullopt};
    }
    auto replacement = decision.plan->apply_native_vector(physical, decision.state_error_slots);
    std::optional<AffineContinuation> frame;
    if (orientation) {
        frame.emplace(AffineContinuation{*orientation, IntegrationDetail::precondition_state_native<Raw>(replacement, factory, *orientation)});
    }
    return {std::move(decision), std::move(replacement), std::move(frame)};
}

//! \brief Prepare symbolic physical reconditioning without materializing the remainder.
//! \details Choose orientation from the new physical polynomial, then construct
//! the frame from the native symbolic replacement. The replacement and frame
//! retain the same parameter domain. Do not box inherited generators to
//! construct the replacement. As with ordinary reconditioning, a changed
//! domain requires a new request and coordinated transformation of all maps.
template<class Raw>
PreparedReconditioning<ValidatedVectorTaylorFunction<Raw, SymbolicRemainderPolicy>> prepare_reconditioning(
    const TypedAdaptiveReconditioningPolicy<Raw>& policy, const ValidatedVectorTaylorFunction<Raw, SymbolicRemainderPolicy>& physical,
    const ValidatedFunctionPatchFactory& factory,
    std::optional<AffinePreconditioningStrategy> orientation = std::nullopt,
    const std::vector<bool>& protected_axes = {},
    const std::vector<TypedReconditioningAuxiliaryMap<Raw>>& auxiliary = {}) {
    auto decision = policy.decide(physical, protected_axes, auxiliary);
    if (decision.status != ReconditioningDecisionStatus::Ready) {
        return {std::move(decision), std::nullopt, std::nullopt};
    }
    auto replacement = decision.plan->apply_symbolic(physical);
    std::optional<AffineContinuation> frame;
    if (orientation) {
        const auto chosen = IntegrationDetail::precondition_state_native<Raw>(replacement.polynomial_part(), factory, *orientation);
        frame.emplace(AffineContinuation{*orientation,
                                         PreconditionedState(chosen.template native_centre<Raw>(), chosen.template native_linear_map<Raw>(), replacement)});
    }
    return {std::move(decision), std::move(replacement), std::move(frame)};
}

//! \brief Preserve the historical DP overloads and their default arguments.
inline PreparedReconditioning<ReconditioningPlan::VectorPatch> prepare_reconditioning(
    const AdaptiveReconditioningPolicy& policy, const ReconditioningPlan::VectorPatch& physical,
    const ValidatedFunctionPatchFactory& factory,
    std::optional<AffinePreconditioningStrategy> orientation = std::nullopt,
    const std::vector<bool>& protected_axes = {},
    const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {}) {
    return prepare_reconditioning<FloatDP>(policy, physical, factory, orientation, protected_axes, auxiliary);
}

inline PreparedReconditioning<ReconditioningPlan::SymbolicState> prepare_reconditioning(
    const AdaptiveReconditioningPolicy& policy, const ReconditioningPlan::SymbolicState& physical,
    const ValidatedFunctionPatchFactory& factory,
    std::optional<AffinePreconditioningStrategy> orientation = std::nullopt,
    const std::vector<bool>& protected_axes = {},
    const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {}) {
    return prepare_reconditioning<FloatDP>(policy, physical, factory, orientation, protected_axes, auxiliary);
}

//! \brief A reconditioning decision and, when permitted, the next certified step.
//! \details Auxiliary maps are transformed to the step's initial parameter
//! domain, not advanced in time by the numerical solve. For a high-order inclusion
//! use the step's endpoint map-lifting queries to carry these maps forward.
//! A blocked decision has
//! no step or auxiliary replacement. Inactive decisions retain the maps.
template<class Raw>
struct TypedReconditionedIntegrationStep {
    ReconditioningDecision decision;
    std::optional<ValidatedIntegrationStep> step;
    std::vector<ValidatedScalarMultivariateTaylorFunctionModel<Raw>> auxiliary;
    //! \brief Correlated clock at the start of the accepted step, on its carried domain.
    std::optional<ValidatedScalarMultivariateFunctionPatch> initial_clock = std::nullopt;
    //! \brief Correlated trajectory-constant parameters on the same domain.
    std::optional<ValidatedVectorMultivariateFunctionPatch> parameters = std::nullopt;
    //! \brief Physical START map, materialized from the actual prepared physical state.
    //! \details Present only when an accepted Ready decision changes the chart.
    //! For an unchanged chart the caller already owns its source map.
    //! Use this map for queries at the source of the accepted step (e.g. hybrid
    //! guards). It is not a new numerical continuation or the endpoint.
    std::optional<ValidatedVectorMultivariateFunctionPatch> initial_state = std::nullopt;
};

using ReconditionedIntegrationStep = TypedReconditionedIntegrationStep<FloatDP>;

} // namespace Ariadne

#endif // ARIADNE_RECONDITIONING_HPP
