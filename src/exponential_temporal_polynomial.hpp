/***************************************************************************
 *            src/exponential_temporal_polynomial.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/exponential_temporal_polynomial.hpp
 *  @brief Specialized validated multiplication by normalized unit time.
 */
#ifndef ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP
#define ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP

#include <array>
#include <stdexcept>
#include <vector>

#include "function/taylor_model.hpp"
#include "numeric/rounding.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Evaluate seed + (1+v)*model/2 in the native normalized time basis.
//! \pre Both inputs have the same dimension, trivial sweepers and a valid
//! time_index. Their expansions are sorted in reverse lexicographic order.
//! \details Scale once with the validated model calculus. Merge the three
//! ordered streams (seed, half, shifted half) directly into the result;
//! shifting all indices by one unit preserves their ordering. The half
//! model's uniform error bounds each stream because |v|<=1. Compute the
//! coefficient centres in one nearest-rounded pass, then enclose the
//! two additions for every overlapping index in one upward-rounded pass.
//! Charge the distance from the actual computed centre to the directed
//! endpoints, not half the interval width (there may be two roundings).
inline ValidatedTaylorModelDP normalized_time_horner(
    const ValidatedTaylorModelDP& seed, const ValidatedTaylorModelDP& model,
    SizeType time_index) {
    using M = ValidatedTaylorModelDP;
    const auto half = model * FloatDPBounds(0.5_x, dp);
    const SizeType as = model.argument_size();
    M result(as, model.sweeper());
    result.expansion().reserve(seed.number_of_terms() + 2u * half.number_of_terms());

    auto base = seed.begin();
    auto ordinary = half.begin();
    auto shifted = half.begin();
    MultiIndex base_index(as), ordinary_index(as), shifted_index(as);
    const auto update_indices = [&]() {
        if (base != seed.end()) {
            base_index = base->index();
        }
        if (ordinary != half.end()) {
            ordinary_index = ordinary->index();
        }
        if (shifted != half.end()) {
            shifted_index = shifted->index();
            ++shifted_index[time_index];
        }
    };
    update_indices();
    const ReverseLexicographicLess less;
    const FloatDP nil(0u, dp);
    // Store only overlapping coefficients for the directed pass. There
    // is no roundoff in moving a single coefficient to another index.
    std::vector<std::array<FloatDP, 4u>> overlaps;
    overlaps.reserve(half.number_of_terms());
    FloatDP roundoff(0u, dp);
    {
        RoundingSession<FloatDP> rounding;
        rounding.set(near);
        while (base != seed.end() || ordinary != half.end() || shifted != half.end()) {
            const MultiIndex* key = base != seed.end() ? &base_index : nullptr;
            if (ordinary != half.end() && (key == nullptr || less(ordinary_index, *key))) {
                key = &ordinary_index;
            }
            if (shifted != half.end() && (key == nullptr || less(shifted_index, *key))) {
                key = &shifted_index;
            }
            const bool take_base = base != seed.end() && base_index == *key;
            const bool take_ordinary = ordinary != half.end() && ordinary_index == *key;
            const bool take_shifted = shifted != half.end() && shifted_index == *key;
            const FloatDP c = take_base ? FloatDP(base->coefficient()) : nil;
            const FloatDP a = take_ordinary ? FloatDP(ordinary->coefficient()) : nil;
            const FloatDP b = take_shifted ? FloatDP(shifted->coefficient()) : nil;
            const FloatDP centre = add(rounded, add(rounded, c, a), b);
            if (!is_finite(centre)) {
                throw std::overflow_error("Nonfinite exponential temporal coefficient");
            }
            if ((take_base && (take_ordinary || take_shifted)) ||
                (take_ordinary && take_shifted)) {
                overlaps.push_back({c, a, b, centre});
            }
            if (centre != nil) {
                result._append(*key, centre);
            }
            if (take_base) {
                ++base;
                if (base != seed.end()) {
                    base_index = base->index();
                }
            }
            if (take_ordinary) {
                ++ordinary;
                if (ordinary != half.end()) {
                    ordinary_index = ordinary->index();
                }
            }
            if (take_shifted) {
                ++shifted;
                if (shifted != half.end()) {
                    shifted_index = shifted->index();
                    ++shifted_index[time_index];
                }
            }
        }
        rounding.set(up);
        for (const auto& entry: overlaps) {
            const FloatDP upper = add(rounded, add(rounded, entry[0u], entry[1u]), entry[2u]);
            const FloatDP negative_lower = add(rounded, add(rounded, -entry[0u], -entry[1u]), -entry[2u]);
            const FloatDP above = sub(rounded, upper, entry[3u]);
            const FloatDP below = add(rounded, negative_lower, entry[3u]);
            roundoff = add(rounded, roundoff, above < below ? below : above);
        }
    }
    if (!is_finite(roundoff)) {
        throw std::overflow_error("Nonfinite exponential temporal rounding-error bound");
    }
    const auto error = seed.error() + half.error() + half.error() + M::ErrorType(roundoff);
    if (!is_finite(error.raw())) {
        throw std::overflow_error("Nonfinite exponential temporal remainder");
    }
    result.set_error(error);
    return result;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP
