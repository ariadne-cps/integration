/***************************************************************************
 *            integration/posterior_correction.hpp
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

/** @file integration/posterior_correction.hpp
 *  @brief Method-independent scalar a posteriori correction certificates.
 */
#ifndef ARIADNE_POSTERIOR_CORRECTION_HPP
#define ARIADNE_POSTERIOR_CORRECTION_HPP

#include <optional>
#include <vector>

#include "numeric/floats.hpp"

namespace Ariadne {

//! \brief Validated nonnegative upper bounds for a local correction operator.
//! \details For a fixed continuous-path correction ball and a chosen norm,
//! defect bounds the norm of the operator applied to zero, and contraction
//! bounds its Lipschitz constant from the full ball to the local observation.
//! Both bounds are upper bounds, not estimates of the actual error.
struct PosteriorCorrectionBounds {
    FloatDP defect;
    FloatDP contraction;
};

//! \brief A uniform observation and a separate endpoint observation on a slab.
struct PosteriorSlabBounds {
    PosteriorCorrectionBounds tube;
    PosteriorCorrectionBounds endpoint;
};

namespace PosteriorDetail {

//! \brief Check a finite nonnegative bound.
inline bool valid_bound(const FloatDP& value) {
    return is_finite(value) && value >= FloatDP(0u, dp);
}

//! \brief Check both supplied upper bounds.
inline bool valid_bounds(const PosteriorCorrectionBounds& bounds) {
    return valid_bound(bounds.defect) && valid_bound(bounds.contraction);
}

} // namespace PosteriorDetail

//! \brief Bound the image of the correction ball under one observation.
//! \details Computes B+Q*r with outward rounding. This bound alone is
//! not a certificate of existence; the caller must establish the
//! operator contract and an appropriate fixed-point theorem.
inline std::optional<FloatDP> posterior_correction_image(
    const PosteriorCorrectionBounds& bounds, const FloatDP& radius) {
    if (!PosteriorDetail::valid_bounds(bounds) || !PosteriorDetail::valid_bound(radius)) {
        return std::nullopt;
    }
    const FloatDPBounds image = FloatDPBounds(bounds.defect) +
                                FloatDPBounds(bounds.contraction) * FloatDPBounds(radius);
    if (!PosteriorDetail::valid_bound(image.upper_raw())) {
        return std::nullopt;
    }
    return image.upper_raw();
}

//! \brief Check strict self-inclusion using a certified image radius.
//! \details Independent of metric contraction. Does not itself prove a
//! fixed point exists, or that the supplied image bound is valid.
inline bool posterior_strict_self_inclusion(const FloatDP& image, const FloatDP& trial_radius) {
    return PosteriorDetail::valid_bound(image) && PosteriorDetail::valid_bound(trial_radius) &&
           image < trial_radius;
}

//! \brief Certify and refine a uniform correction radius by contraction.
//! \details This is a sufficient specialization of the a posteriori
//! remainder inclusion strategy, not a required test for every integrator.
//! The caller must establish a well-defined correction operator on a closed
//! ball of a complete normed space, using the same trial radius and norm
//! for every bound. For each initial point, the tube observations together
//! must cover the entire path, and their B_i and Q_i must bound the defect
//! and Lipschitz constant from the global ball to that observation.
//! Endpoint bounds must be valid on the same ball. No assumption of
//! differentiability of a model remainder is made here.
//! Require max Q_i < 1 and max(B_i+Q_i*r) < r. Banach's theorem then gives
//! a unique fixed point in the ball, with norm bounded by
//! min(max(B_i+Q_i*r), max B_i/(1-max Q_i)).
//! Return nullopt for invalid data or an inconclusive certificate.
//!
//! \par References
//! - X. Chen and S. Sankaranarayanan, Decomposed Reachability Analysis
//!   for Nonlinear Systems, RTSS 2016, pp. 13-24, Section II-A.
//! - X. Chen, Reachability Analysis of Non-Linear Hybrid Systems Using
//!   Taylor Models, PhD thesis, RWTH Aachen University, 2015,
//!   Sections 3.3.1 and 3.3.3.
//! The references motivate construction followed by remainder validation.
//! The scalar contractive bound here is a sufficient adaptation based
//! on Banach's fixed-point theorem, not a reproduction of their full
//! Taylor model inclusion algorithm or symbolic remainder tracking.
inline std::optional<FloatDP> certify_contractive_correction(
    const std::vector<PosteriorSlabBounds>& observations, const FloatDP& trial_radius) {
    const FloatDP zero(0u, dp);
    const FloatDP one(1u, dp);
    if (observations.empty() || !PosteriorDetail::valid_bound(trial_radius)) {
        return std::nullopt;
    }
    FloatDP maximum_defect(zero);
    FloatDP maximum_contraction(zero);
    FloatDP maximum_image(zero);
    for (const auto& observation: observations) {
        if (!PosteriorDetail::valid_bounds(observation.endpoint)) {
            return std::nullopt;
        }
        const auto image = posterior_correction_image(observation.tube, trial_radius);
        if (!image.has_value()) {
            return std::nullopt;
        }
        if (observation.tube.defect > maximum_defect) {
            maximum_defect = observation.tube.defect;
        }
        if (observation.tube.contraction > maximum_contraction) {
            maximum_contraction = observation.tube.contraction;
        }
        if (image.value() > maximum_image) {
            maximum_image = image.value();
        }
    }
    if (!(maximum_contraction < one) || !posterior_strict_self_inclusion(maximum_image, trial_radius)) {
        return std::nullopt;
    }
    const FloatDPBounds refined = FloatDPBounds(maximum_defect) /
                                  (FloatDPBounds(one) - FloatDPBounds(maximum_contraction));
    if (PosteriorDetail::valid_bound(refined.upper_raw()) &&
        refined.upper_raw() < maximum_image) {
        return refined.upper_raw();
    }
    return maximum_image;
}

//! \brief Localize an already certified global fixed-point radius.
//! \pre global_radius is a certified radius, and bounds apply on the
//! original trial ball containing that radius. This routine is not a
//! standalone certificate; it only refines a valid global enclosure.
inline std::optional<FloatDP> localize_posterior_correction(
    const PosteriorCorrectionBounds& bounds, const FloatDP& global_radius) {
    const auto image = posterior_correction_image(bounds, global_radius);
    if (!image.has_value()) {
        return std::nullopt;
    }
    return image.value() < global_radius ? image.value() : global_radius;
}

//! \brief Bounds for one local Volterra correction operator on a time slab.
//! \details The semigroup factors bound propagation of the incoming endpoint
//! error, uniformly on the slab and at its right endpoint respectively.
//! local bounds the zero-incoming-error defect and Lipschitz convolution
//! on this slab alone, for both observations, on the supplied trial ball.
struct PosteriorSlabTransferBounds {
    FloatDP tube_factor;
    FloatDP endpoint_factor;
    PosteriorCorrectionBounds local;
};

//! \brief Certified correction radii for a slab and its right endpoint.
struct PosteriorSlabCorrectionRadii {
    FloatDP tube;
    FloatDP endpoint;
};

//! \brief Certify successive restrictions of one continuous reference path.
//! \details Start with zero incoming error. On each slab, include the
//! already certified incoming endpoint in the zero-image bound, then apply
//! Banach's theorem to the local Volterra operator on the same trial ball.
//! The caller must certify the local operator and semigroup bounds on that
//! ball and provide an ordered contiguous partition. The reference itself
//! is not restarted. Endpoint localization supplies the next incoming error.
//! This is an alternative to, not a weakening of, the global contraction test.
inline std::optional<std::vector<PosteriorSlabCorrectionRadii>> certify_sequential_correction(
    const std::vector<PosteriorSlabTransferBounds>& transfers, const FloatDP& trial_radius) {
    if (transfers.empty() || !PosteriorDetail::valid_bound(trial_radius)) {
        return std::nullopt;
    }
    std::vector<PosteriorSlabCorrectionRadii> radii;
    radii.reserve(transfers.size());
    FloatDP incoming(0u, dp);
    for (const auto& transfer: transfers) {
        if (!PosteriorDetail::valid_bounds(transfer.local)) {
            return std::nullopt;
        }
        const auto tube_defect = posterior_correction_image(
            {transfer.local.defect, transfer.tube_factor}, incoming);
        const auto endpoint_defect = posterior_correction_image(
            {transfer.local.defect, transfer.endpoint_factor}, incoming);
        if (!tube_defect.has_value() || !endpoint_defect.has_value()) {
            return std::nullopt;
        }
        const PosteriorSlabBounds observation{
            {    tube_defect.value(), transfer.local.contraction},
            {endpoint_defect.value(), transfer.local.contraction}
        };
        const auto radius = certify_contractive_correction({observation}, trial_radius);
        if (!radius.has_value()) {
            return std::nullopt;
        }
        const auto tube = localize_posterior_correction(observation.tube, radius.value());
        const auto endpoint = localize_posterior_correction(observation.endpoint, radius.value());
        if (!tube.has_value() || !endpoint.has_value()) {
            return std::nullopt;
        }
        radii.push_back({tube.value(), endpoint.value()});
        incoming = endpoint.value();
    }
    return radii;
}

} // namespace Ariadne

#endif // ARIADNE_POSTERIOR_CORRECTION_HPP
