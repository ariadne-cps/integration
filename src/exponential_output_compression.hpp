/***************************************************************************
 *            src/exponential_output_compression.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/exponential_output_compression.hpp
 *  @brief Certified sparsification of already validated scalar Taylor models.
 */
#ifndef ARIADNE_EXPONENTIAL_OUTPUT_COMPRESSION_HPP
#define ARIADNE_EXPONENTIAL_OUTPUT_COMPRESSION_HPP

#include <utility>
#include "function/taylor_model.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Try an absolute coefficient sweep without changing the model's policy.
//! \details All removed terms are charged by the validated sweeper to the
//! original remainder. If that charge exceeds the budget, leave the model
//! untouched. The threshold is strictly positive; zero disables compression.
inline bool compress_exponential_output_model(ValidatedTaylorModelDP& model,
                                               const FloatDP& threshold,
                                               const FloatDP& limit) {
    if (!(threshold > FloatDP(0u, dp))) {
        return false;
    }
    auto trial = model;
    const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, threshold);
    trial.sweep(sweeper);
    if (trial.number_of_terms() >= model.number_of_terms() ||
        !is_finite(trial.error().raw()) || trial.error().raw() > limit) {
        return false;
    }
    model = std::move(trial);
    return true;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_EXPONENTIAL_OUTPUT_COMPRESSION_HPP
