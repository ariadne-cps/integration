/***************************************************************************
 *            native_affine_completion.hpp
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

/** @file src/native_affine_completion.hpp
 *  @brief Common native interval affine completion operations.
 */
#ifndef ARIADNE_NATIVE_AFFINE_COMPLETION_HPP
#define ARIADNE_NATIVE_AFFINE_COMPLETION_HPP

#include "native_interval_affine_frame.hpp"
#include "native_parameter_step.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Transform the already certified carried interval maps.
//! \details Compute authoritative ranges in native arithmetic. The common
//! transaction reattaches the accepted partition after completion. No
//! symbolic or producer-specific representation is inferred from these maps.
template<class Raw, class Transform>
ValidatedIntegrationStep transform_native_affine_step(
    const ValidatedIntegrationStep& source, const Transform& transform) {
    if (!source.reach_time_index() || source.reach_models().empty())
        throw std::invalid_argument("Affine completion requires structured reach maps");
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    for (const auto& map : source.reach_models())
        reaches.append(transform(map));
    TypedNativeParameterStepMaps<Raw> maps{std::move(reaches), transform(source.evolve_model()),
        source.initial_time(), *source.reach_time_index(), source.has_explicit_time(),
        source.constant_parameter_domain(), source.reach_time_offset()};
    return materialize_native_step_maps(source.time_step(), maps);
}

//! \brief Reconstruct certified carried maps in the physical coordinates.
template<class Raw>
ValidatedIntegrationStep reconstruct_native_affine_step(
    const ValidatedIntegrationStep& local, const Vector<Raw>& centre,
    const Matrix<Raw>& linear_map, const ValidatedFunctionPatchFactory& factory) {
    return transform_native_affine_step<Raw>(local, [&](const auto& patch) {
        return reconstruct_native_affine_patch<Raw>(patch, centre, linear_map, factory);
    });
}

//! \brief Restore stationary rows on the original carried chart.
template<class Raw>
ValidatedIntegrationStep preserve_native_stationary_components(
    const Vector<Bool>& stationary, const ValidatedIntegrationStep& physical,
    const ValidatedVectorMultivariateFunctionPatch& original) {
    if (!definitely(original.domain() == physical.evolve_model().domain()) ||
        stationary.size() != original.result_size())
        throw std::invalid_argument("Original physical map has incompatible continuation domain");
    bool any_stationary = false;
    for (SizeType i = 0u; i != stationary.size(); ++i)
        any_stationary = any_stationary || stationary[i];
    if (!any_stationary) return physical;
    return transform_native_affine_step<Raw>(physical, [&](const auto& map) {
        auto restored = map;
        restore_native_carried_stationary_components<Raw>(restored, stationary, original);
        return restored;
    });
}

//! \brief Physical fresh point maps and their separate covering correction.
template<class Raw>
struct TypedPreparedPhysicalFreshMaps {
    TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model> points;
    TypedNativeParameterErrorEnvelope<Raw> correction;
};

//! \brief Reconstruct fresh point evidence without publishing a rectangular flow.
//! \details The stationary mask requires an independent physical tube proof.
//! A section replaces the endpoint using the selected reach's correction.
template<class Raw>
std::optional<TypedPreparedPhysicalFreshMaps<Raw>> prepare_native_affine_fresh_maps(
    const TypedNativeParameterFreshEvidence<Raw>& fresh,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map,
    const ValidatedFunctionPatchFactory& factory, const Vector<Bool>* stationary,
    const std::optional<StepSizeType>& section_time = std::nullopt) {
    using Native = typename TypedNativeParameterFreshEvidence<Raw>::Model;
    const SizeType n = linear_map.row_size();
    if (n != centre.size())
        throw std::invalid_argument("Incompatible fresh affine frame dimension");
    const auto transform = [&](const Native& point) {
        auto mapped = reconstruct_native_affine_patch<Raw>(
            ValidatedVectorMultivariateFunctionPatch(point), centre, linear_map, factory);
        if (stationary != nullptr)
            restore_native_local_stationary_components<Raw>(
                mapped, *stationary, centre, linear_map, factory);
        const auto* native = dynamic_cast<const Native*>(mapped.raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Fresh affine reconstruction requires native Taylor patches");
        return *native;
    };
    auto reconstructed = reconstruct_native_affine_fresh<Raw>(fresh, linear_map, transform, stationary);
    if (!reconstructed) return std::nullopt;
    auto& [points, correction] = *reconstructed;
    if (section_time) {
        if (points.reaches.size() != 1u || points.reaches.front().argument_size() != n + 1u ||
            points.endpoint.argument_size() != n)
            throw std::invalid_argument("Physical flow section requires an autonomous single-flow point");
        if (!select_native_affine_section<Raw>(points, correction, 0u, n, *section_time))
            return std::nullopt;
    }
    if (!typed_native_additive_error_envelope(points, correction)) return std::nullopt;
    return TypedPreparedPhysicalFreshMaps<Raw>{std::move(points), std::move(correction)};
}

} // namespace Ariadne::IntegrationDetail

#endif
