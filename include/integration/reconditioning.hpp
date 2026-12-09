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

#include "function/taylor_function.hpp"

namespace Ariadne {

//! \brief Immutable parameter-domain change for native DP Taylor patches.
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

  private:
    BoxDomainType _source;
    std::vector<SizeType> _retained;
    Array<SizeType> _discarded;
    SizeType _error_axes;

    //! \brief Apply the existing Function primitives without a fresh sweep.
    Model _apply_model(const Model& model, std::optional<SizeType> error_slot) const {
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

    //! \brief Transform a scalar map, optionally exposing its uniform error.
    //! \details Without a slot the discarded-term and inherited error stays
    //! uniform. The slot is relative to the appended axes, not the domain.
    ScalarPatch apply(const ScalarPatch& patch, std::optional<SizeType> error_slot = std::nullopt) const {
        if (!(patch.domain() == _source)) {
            throw std::invalid_argument("Reconditioning patch must use the source domain");
        }
        return ScalarPatch(target_domain(), _apply_model(patch.model(), error_slot));
    }

    //! \brief Transform a vector map with independent, optional output slots.
    //! \details Empty slots retains all uniform errors. Distinct outputs
    //! cannot use the same slot in this overload.
    VectorPatch apply(const VectorPatch& patch, const std::vector<std::optional<SizeType>>& slots = {}) const {
        if (!(patch.domain() == _source) || (!slots.empty() && slots.size() != patch.result_size())) {
            throw std::invalid_argument("Incompatible reconditioning vector map or error slots");
        }
        std::vector<bool> used(_error_axes, false);
        Vector<Model> models(patch.result_size(), Model(target_domain().dimension(), patch.properties()));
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
        return VectorPatch(target_domain(), models);
    }
};

} // namespace Ariadne

#endif // ARIADNE_RECONDITIONING_HPP
