/***************************************************************************
 *            src/output_compression.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/output_compression.hpp
 *  @brief Certified sparsification of already validated scalar Taylor models.
 */
#ifndef ARIADNE_OUTPUT_COMPRESSION_HPP
#define ARIADNE_OUTPUT_COMPRESSION_HPP

#include <stdexcept>
#include <utility>

#include "function/taylor_model.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Try a validated coefficient sweep while reserving a separate correction.
//! \details The point's remainder receives only the removed coefficient mass.
//! A covering-scoped correction must not be added to the globally defined
//! point. Test the outward sum against the local budget, but leave the
//! correction separate for subsequent composition and attachment.
//! The default zero correction also serves ordinary rectangular outputs.
inline bool compress_output_model(ValidatedTaylorModelDP& model,
                                  const FloatDP& threshold,
                                  const FloatDP& limit,
                                  const FloatDP& correction = FloatDP(0u, dp)) {
    const FloatDP zero(0u, dp);
    if (!is_finite(correction) || correction < zero)
        throw std::invalid_argument("Invalid scoped output compression correction");
    if (!(threshold > zero)) {
        return false;
    }
    auto trial = model;
    const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, threshold);
    trial.sweep(sweeper);
    if (trial.number_of_terms() >= model.number_of_terms() || !is_finite(trial.error().raw())) {
        return false;
    }
    const auto augmented = trial.error() + FloatDPError(correction);
    if (!is_finite(augmented.raw()) || augmented.raw() > limit) {
        return false;
    }
    model = std::move(trial);
    return true;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_OUTPUT_COMPRESSION_HPP
