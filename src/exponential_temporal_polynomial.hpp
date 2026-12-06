/***************************************************************************
 *            src/exponential_temporal_polynomial.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/exponential_temporal_polynomial.hpp
 *  @brief Direct validated assembly in the normalized temporal polynomial basis.
 */
#ifndef ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP
#define ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP

#include <stdexcept>
#include <utility>
#include <vector>

#include "function/taylor_model.hpp"
#include "numeric/rounding.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Enclose binomial weights binom(k,j)/2^k through the maximum slab degree.
//! \details All weights are nonnegative. They are exactly representable at
//! ordinary low orders, but the highest supported degrees need directed
//! coefficient bounds. The table is immutable and shared across reference
//! calls; validated arithmetic also covers its construction.
inline const std::vector<std::vector<FloatDPBounds>>& normalized_temporal_weights() {
    static const auto weights = [] {
        const FloatDPBounds half_weight(0.5_x, dp);
        const FloatDPBounds nil(0u, dp);
        std::vector<std::vector<FloatDPBounds>> rows;
        rows.reserve(65u);
        rows.push_back({FloatDPBounds(1u, dp)});
        for (SizeType k = 1u; k <= 64u; ++k) {
            const auto& previous = rows.back();
            std::vector<FloatDPBounds> row(k + 1u, nil);
            row[0u] = half_weight * previous[0u];
            for (SizeType j = 1u; j < k; ++j) {
                row[j] = half_weight * (previous[j - 1u] + previous[j]);
            }
            row[k] = half_weight * previous[k - 1u];
            rows.push_back(std::move(row));
        }
        return rows;
    }();
    return weights;
}

//! \brief Assemble sum_k C_k(x)*((1+v)/2)^k directly in the normalized basis.
//! \pre Nonempty, at most 65 spatial models, identical normalized domain,
//! sorted expansions and trivial sweepers. The time coordinate is appended.
//! \details Group the spatial monomials once. For each monomial compute its
//! new temporal coefficients by the binomial transform. Nearest-rounded
//! dot products select the centres; upward-rounded upper/negative-lower dot
//! products bound the exact transform, including inexact weights. Charge
//! the maximum distance to the chosen centre for each output coefficient.
//! Each original model error contributes at most itself, since 0<=u<=1.
//! Emit the final expansion once in reverse lexicographic order, avoiding
//! intermediate Taylor models and repeated embedded Horner products.
inline ValidatedTaylorModelDP assemble_normalized_temporal_polynomial(
    const std::vector<const ValidatedTaylorModelDP*>& coefficients) {
    using M = ValidatedTaylorModelDP;
    if (coefficients.empty() || coefficients.size() > 65u) {
        throw std::invalid_argument("Invalid exponential temporal polynomial degree");
    }
    const SizeType count = coefficients.size();
    const SizeType as = coefficients.front()->argument_size();
    const FloatDP nil(0u, dp);
    M::ErrorType input_error(nil);
    std::vector<M::ConstIterator> cursors, ends;
    std::vector<MultiIndex> cursor_indices;
    cursors.reserve(count);
    ends.reserve(count);
    cursor_indices.reserve(count);
    SizeType largest_expansion = 0u;
    for (const auto* coefficient: coefficients) {
        if (coefficient->argument_size() != as) {
            throw std::invalid_argument("Incompatible exponential temporal coefficients");
        }
        input_error += coefficient->error();
        if (coefficient->number_of_terms() > largest_expansion) {
            largest_expansion = coefficient->number_of_terms();
        }
        cursors.push_back(coefficient->begin());
        ends.push_back(coefficient->end());
        cursor_indices.emplace_back(as);
        if (cursors.back() != ends.back()) {
            cursor_indices.back() = cursors.back()->index();
        }
    }

    // Merge the spatial streams only once. Missing terms are exactly zero.
    const ReverseLexicographicLess less;
    std::vector<MultiIndex> spatial_indices;
    std::vector<FloatDP> values;
    spatial_indices.reserve(largest_expansion);
    values.reserve(largest_expansion * count);
    while (true) {
        const MultiIndex* key = nullptr;
        for (SizeType k = 0u; k != count; ++k) {
            if (cursors[k] != ends[k] &&
                (key == nullptr || less(cursor_indices[k], *key))) {
                key = &cursor_indices[k];
            }
        }
        if (key == nullptr) {
            break;
        }
        spatial_indices.push_back(*key);
        const auto& current = spatial_indices.back();
        for (SizeType k = 0u; k != count; ++k) {
            if (cursors[k] != ends[k] && cursor_indices[k] == current) {
                values.push_back(FloatDP(cursors[k]->coefficient()));
                ++cursors[k];
                if (cursors[k] != ends[k]) {
                    cursor_indices[k] = cursors[k]->index();
                }
            } else {
                values.push_back(nil);
            }
        }
    }

    const auto& weights = normalized_temporal_weights();
    const SizeType spatial_count = spatial_indices.size();
    std::vector<FloatDP> centres(values.size(), nil);
    FloatDP roundoff(0u, dp);
    {
        RoundingSession<FloatDP> rounding;
        rounding.set(near);
        for (SizeType s = 0u; s != spatial_count; ++s) {
            const SizeType offset = s * count;
            for (SizeType j = 0u; j != count; ++j) {
                FloatDP centre(0u, dp);
                for (SizeType k = j; k != count; ++k) {
                    const auto& value = values[offset + k];
                    if (value != nil) {
                        centre = fma(rounded, value, weights[k][j].lower_raw(), centre);
                    }
                }
                if (!is_finite(centre)) {
                    throw std::overflow_error("Nonfinite exponential temporal coefficient");
                }
                centres[offset + j] = centre;
            }
        }
        rounding.set(up);
        for (SizeType s = 0u; s != spatial_count; ++s) {
            const SizeType offset = s * count;
            for (SizeType j = 0u; j != count; ++j) {
                FloatDP upper(0u, dp);
                FloatDP negative_lower(0u, dp);
                for (SizeType k = j; k != count; ++k) {
                    const auto& value = values[offset + k];
                    if (value != nil) {
                        const auto& weight = weights[k][j];
                        const bool nonnegative = value >= nil;
                        upper = fma(rounded, value,
                                    nonnegative ? weight.upper_raw() : weight.lower_raw(), upper);
                        negative_lower = fma(rounded, -value,
                                             nonnegative ? weight.lower_raw() : weight.upper_raw(), negative_lower);
                    }
                }
                const auto& centre = centres[offset + j];
                const FloatDP above = sub(rounded, upper, centre);
                const FloatDP below = add(rounded, negative_lower, centre);
                roundoff = add(rounded, roundoff, above < below ? below : above);
            }
        }
    }
    if (!is_finite(roundoff)) {
        throw std::overflow_error("Nonfinite exponential temporal rounding-error bound");
    }
    const auto error = input_error + M::ErrorType(roundoff);
    if (!is_finite(error.raw())) {
        throw std::overflow_error("Nonfinite exponential temporal remainder");
    }

    // The highest coordinate is the most significant index in the
    // reverse lexicographic ordering. Within a temporal degree retain
    // the already sorted spatial order.
    M result(as + 1u, coefficients.front()->sweeper());
    result.expansion().reserve(centres.size());
    MultiIndex index(as + 1u);
    for (SizeType j = count; j != 0u; --j) {
        index[as] = static_cast<DegreeType>(j - 1u);
        for (SizeType s = 0u; s != spatial_count; ++s) {
            const auto& centre = centres[s * count + j - 1u];
            if (centre != nil) {
                for (SizeType coordinate = 0u; coordinate != as; ++coordinate) {
                    index[coordinate] = spatial_indices[s][coordinate];
                }
                result._append(index, centre);
            }
        }
    }
    result.set_error(error);
    return result;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP
