/***************************************************************************
 *            src/exponential_coefficient_matrix.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/exponential_coefficient_matrix.hpp
 *  @brief Validated matrix action on native Taylor coefficients.
 */
#ifndef ARIADNE_EXPONENTIAL_COEFFICIENT_MATRIX_HPP
#define ARIADNE_EXPONENTIAL_COEFFICIENT_MATRIX_HPP

#include <stdexcept>
#include <utility>
#include <vector>

#include "algebra/matrix.hpp"
#include "function/taylor_function.hpp"
#include "numeric/rounding.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Apply an interval matrix to scalar Taylor models on a common normalized domain.
//! \pre The accessor supplies columns scalar models on domain, with sorted
//! expansions and the same trivial or graded sweeper.
//! \details Merge the spatial indices across the input components once.
//! At each monomial apply the same matrix to the vector of point coefficients.
//! Batch nearest and upward rounding across all dot products. The interval
//! matrix may be inexact; the chosen centre uses its lower endpoints,
//! while the upper and negative-lower dot products select endpoints by
//! coefficient sign. Every coefficient discrepancy is added to its row's
//! uniform error together with sum_j sup(abs(A_ij))*E_j. This covers
//! all matrix values and every input remainder on the normalized box.
//! No intermediate scalar products or vector sums. With a graded policy,
//! classify the merged indices by total degree before the arithmetic.
//! For each excluded coefficient, evaluate the complete directed dot
//! product and charge its maximum absolute endpoint to the remainder.
//! This permits cancellation before truncation and never inserts excluded
//! monomials. The retained coefficients use the usual validated centres.
//! A trivial sweeper keeps the full expansion. Preserve the input policy.
//! This is private to the exponential integration kernels.
template<class ComponentAccessor>
inline ValidatedVectorMultivariateTaylorFunctionModelDP coefficient_matrix_product(
    const Matrix<FloatDPBounds>& matrix, const ExactBoxType& domain,
    SizeType columns, const ComponentAccessor& component_at) {
    using M = ValidatedTaylorModelDP;
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const SizeType rows = matrix.row_size();
    const SizeType as = domain.dimension();
    if (columns == 0u || rows == 0u || matrix.column_size() != columns) {
        throw std::invalid_argument("Incompatible exponential reference matrix product");
    }
    // Read the actual scalar policy. VectorScaledFunctionPatch::set_properties
    // updates the components, but properties() reads the vector's zero element,
    // which can still carry the original policy.
    const auto sweeper = component_at(0u).sweeper();
    const auto* graded = dynamic_cast<const GradedSweeper<FloatDP>*>(sweeper.raw_const_pointer());
    if (graded == nullptr &&
        dynamic_cast<const TrivialSweeper<FloatDP>*>(sweeper.raw_const_pointer()) == nullptr) {
        throw std::invalid_argument("Unsupported exponential coefficient matrix sweep policy");
    }
    const FloatDP nil(0u, dp);
    struct Weight {
        FloatDP lower;
        FloatDP upper;
        FloatDP magnitude;
    };
    std::vector<Weight> weights;
    weights.reserve(rows * columns);
    for (SizeType i = 0u; i != rows; ++i) {
        for (SizeType j = 0u; j != columns; ++j) {
            const auto& entry = matrix[i][j];
            const FloatDP lo = entry.lower_raw();
            const FloatDP hi = entry.upper_raw();
            if (!is_finite(lo) || !is_finite(hi) || lo > hi) {
                throw std::overflow_error("Nonfinite exponential reference matrix entry");
            }
            const FloatDP negative_lower = -lo;
            weights.push_back({lo, hi, hi > negative_lower ? hi : negative_lower});
        }
    }

    std::vector<M::ConstIterator> cursors, ends;
    std::vector<MultiIndex> cursor_indices;
    std::vector<FloatDP> input_errors;
    cursors.reserve(columns);
    ends.reserve(columns);
    cursor_indices.reserve(columns);
    input_errors.reserve(columns);
    SizeType largest_expansion = 0u;
    for (SizeType j = 0u; j != columns; ++j) {
        const auto& component = component_at(j);
        if (component.argument_size() != as) {
            throw std::invalid_argument("Incompatible exponential coefficient matrix argument dimension");
        }
        const auto component_sweeper = component.sweeper();
        if (graded != nullptr) {
            const auto* component_graded =
                dynamic_cast<const GradedSweeper<FloatDP>*>(component_sweeper.raw_const_pointer());
            if (component_graded == nullptr || component_graded->degree() != graded->degree()) {
                throw std::invalid_argument("Inconsistent exponential coefficient matrix sweep policies");
            }
        } else if (dynamic_cast<const TrivialSweeper<FloatDP>*>(component_sweeper.raw_const_pointer()) == nullptr) {
            throw std::invalid_argument("Inconsistent exponential coefficient matrix sweep policies");
        }
        const FloatDP error = component.error().raw();
        if (!is_finite(error)) {
            throw std::overflow_error("Nonfinite exponential reference input remainder");
        }
        input_errors.push_back(error);
        cursors.push_back(component.begin());
        ends.push_back(component.end());
        cursor_indices.emplace_back(as);
        if (cursors.back() != ends.back()) {
            cursor_indices.back() = cursors.back()->index();
        }
        if (component.number_of_terms() > largest_expansion) {
            largest_expansion = component.number_of_terms();
        }
    }
    const ReverseLexicographicLess less;
    std::vector<MultiIndex> indices;
    std::vector<FloatDP> values;
    indices.reserve(largest_expansion);
    values.reserve(largest_expansion * columns);
    while (true) {
        const MultiIndex* key = nullptr;
        for (SizeType j = 0u; j != columns; ++j) {
            if (cursors[j] != ends[j] &&
                (key == nullptr || less(cursor_indices[j], *key))) {
                key = &cursor_indices[j];
            }
        }
        if (key == nullptr) {
            break;
        }
        indices.push_back(*key);
        for (SizeType j = 0u; j != columns; ++j) {
            if (cursors[j] != ends[j] && cursor_indices[j] == indices.back()) {
                const FloatDP value = cursors[j]->coefficient();
                if (!is_finite(value)) {
                    throw std::overflow_error("Nonfinite exponential reference input coefficient");
                }
                values.push_back(value);
                ++cursors[j];
                if (cursors[j] != ends[j]) {
                    cursor_indices[j] = cursors[j]->index();
                }
            } else {
                values.push_back(nil);
            }
        }
    }

    const SizeType count = indices.size();
    std::vector<bool> retained(count, true);
    SizeType retained_count = count;
    if (graded != nullptr) {
        for (SizeType s = 0u; s != count; ++s) {
            if (indices[s].degree() > graded->degree()) {
                retained[s] = false;
                --retained_count;
            }
        }
    }
    std::vector<FloatDP> centres(count * rows, nil);
    std::vector<FloatDP> errors(rows, nil);
    {
        RoundingSession<FloatDP> rounding;
        rounding.set(near);
        for (SizeType s = 0u; s != count; ++s) {
            if (!retained[s]) {
                continue;
            }
            const SizeType offset = s * columns;
            for (SizeType i = 0u; i != rows; ++i) {
                FloatDP centre(0u, dp);
                for (SizeType j = 0u; j != columns; ++j) {
                    const auto& value = values[offset + j];
                    const auto& weight = weights[i * columns + j];
                    if (value != nil && weight.magnitude != nil) {
                        centre = fma(rounded, value, weight.lower, centre);
                    }
                }
                if (!is_finite(centre)) {
                    throw std::overflow_error("Nonfinite exponential reference matrix coefficient");
                }
                centres[s * rows + i] = centre;
            }
        }
        rounding.set(up);
        for (SizeType i = 0u; i != rows; ++i) {
            for (SizeType j = 0u; j != columns; ++j) {
                errors[i] = fma(rounded, weights[i * columns + j].magnitude,
                                input_errors[j], errors[i]);
            }
        }
        for (SizeType s = 0u; s != count; ++s) {
            const SizeType offset = s * columns;
            for (SizeType i = 0u; i != rows; ++i) {
                FloatDP upper(0u, dp);
                FloatDP negative_lower(0u, dp);
                for (SizeType j = 0u; j != columns; ++j) {
                    const auto& value = values[offset + j];
                    const auto& weight = weights[i * columns + j];
                    if (value != nil && weight.magnitude != nil) {
                        const bool nonnegative = value >= nil;
                        upper = fma(rounded, value,
                                    nonnegative ? weight.upper : weight.lower, upper);
                        negative_lower = fma(rounded, -value,
                                             nonnegative ? weight.lower : weight.upper, negative_lower);
                    }
                }
                if (!is_finite(upper) || !is_finite(negative_lower)) {
                    throw std::overflow_error("Nonfinite exponential reference matrix coefficient bound");
                }
                if (!retained[s]) {
                    errors[i] = add(rounded, errors[i],
                                    upper < negative_lower ? negative_lower : upper);
                } else {
                    const auto& centre = centres[s * rows + i];
                    const FloatDP above = sub(rounded, upper, centre);
                    const FloatDP below = add(rounded, negative_lower, centre);
                    errors[i] = add(rounded, errors[i], above < below ? below : above);
                }
            }
        }
    }

    P result(rows, domain, sweeper);
    for (SizeType i = 0u; i != rows; ++i) {
        if (!is_finite(errors[i])) {
            throw std::overflow_error("Nonfinite exponential reference matrix remainder");
        }
        M component(as, sweeper);
        component.expansion().reserve(retained_count);
        for (SizeType s = 0u; s != count; ++s) {
            const auto& centre = centres[s * rows + i];
            if (retained[s] && centre != nil) {
                component._append(indices[s], centre);
            }
        }
        component.set_error(M::ErrorType(errors[i]));
        result.model(i) = std::move(component);
    }
    return result;
}

//! \brief Apply the coefficient matrix action to one native vector patch.
inline ValidatedVectorMultivariateTaylorFunctionModelDP coefficient_matrix_product(
    const Matrix<FloatDPBounds>& matrix,
    const ValidatedVectorMultivariateTaylorFunctionModelDP& patch) {
    return coefficient_matrix_product(matrix, patch.domain(), patch.result_size(),
                                      [&](SizeType j) -> const ValidatedTaylorModelDP& { return patch.model(j); });
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_EXPONENTIAL_COEFFICIENT_MATRIX_HPP
