/***************************************************************************
 *            src/exponential_polynomial.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/exponential_polynomial.hpp
 *  @brief Validated matrix action and normalized temporal polynomial assembly.
 */
#ifndef ARIADNE_EXPONENTIAL_POLYNOMIAL_HPP
#define ARIADNE_EXPONENTIAL_POLYNOMIAL_HPP

#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "algebra/matrix.hpp"
#include "function/taylor_function.hpp"
#include "numeric/rounding.hpp"
#include "function/taylor_model.hpp"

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
template<class Raw, class ComponentAccessor>
inline ValidatedVectorMultivariateTaylorFunctionModel<Raw> coefficient_matrix_product(
    const Matrix<Bounds<Raw>>& matrix, const ExactBoxType& domain,
    SizeType columns, const ComponentAccessor& component_at) {
    using M = TaylorModel<ValidatedTag, Raw>;
    using P = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const SizeType rows = matrix.row_size();
    const SizeType as = domain.dimension();
    if (columns == 0u || rows == 0u || matrix.column_size() != columns) {
        throw std::invalid_argument("Incompatible exponential reference matrix product");
    }
    // Read the actual scalar policy. VectorScaledFunctionPatch::set_properties
    // updates the components, but properties() reads the vector's zero element,
    // which can still carry the original policy.
    const auto sweeper = component_at(0u).sweeper();
    const auto precision = sweeper.precision();
    if (matrix.zero_element().precision() != precision)
        throw std::invalid_argument("Exponential matrix product precision mismatch");
    const auto* graded = dynamic_cast<const GradedSweeper<Raw>*>(sweeper.raw_const_pointer());
    if (graded == nullptr &&
        dynamic_cast<const TrivialSweeper<Raw>*>(sweeper.raw_const_pointer()) == nullptr) {
        throw std::invalid_argument("Unsupported exponential coefficient matrix sweep policy");
    }
    const Raw nil(0u, precision);
    struct Weight {
        Raw lower;
        Raw upper;
        Raw magnitude;
    };
    std::vector<Weight> weights;
    weights.reserve(rows * columns);
    for (SizeType i = 0u; i != rows; ++i) {
        for (SizeType j = 0u; j != columns; ++j) {
            const auto& entry = matrix[i][j];
            const Raw lo = entry.lower_raw();
            const Raw hi = entry.upper_raw();
            if (lo.precision() != precision || hi.precision() != precision)
                throw std::invalid_argument("Exponential matrix entry precision mismatch");
            if (!is_finite(lo) || !is_finite(hi) || lo > hi) {
                throw std::overflow_error("Nonfinite exponential reference matrix entry");
            }
            const Raw negative_lower = -lo;
            weights.push_back({lo, hi, hi > negative_lower ? hi : negative_lower});
        }
    }

    std::vector<typename M::ConstIterator> cursors, ends;
    std::vector<MultiIndex> cursor_indices;
    std::vector<Raw> input_errors;
    cursors.reserve(columns);
    ends.reserve(columns);
    cursor_indices.reserve(columns);
    input_errors.reserve(columns);
    SizeType largest_expansion = 0u;
    for (SizeType j = 0u; j != columns; ++j) {
        const auto& component = component_at(j);
        if (component.argument_size() != as || component.precision() != precision) {
            throw std::invalid_argument("Incompatible exponential coefficient matrix argument dimension");
        }
        const auto component_sweeper = component.sweeper();
        if (graded != nullptr) {
            const auto* component_graded =
                dynamic_cast<const GradedSweeper<Raw>*>(component_sweeper.raw_const_pointer());
            if (component_graded == nullptr || component_graded->degree() != graded->degree()) {
                throw std::invalid_argument("Inconsistent exponential coefficient matrix sweep policies");
            }
        } else if (dynamic_cast<const TrivialSweeper<Raw>*>(component_sweeper.raw_const_pointer()) == nullptr) {
            throw std::invalid_argument("Inconsistent exponential coefficient matrix sweep policies");
        }
        const Raw error = component.error().raw();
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
    std::vector<Raw> values;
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
                const Raw value = cursors[j]->coefficient();
                if (value.precision() != precision)
                    throw std::invalid_argument("Exponential input coefficient precision mismatch");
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
    std::vector<Raw> centres(count * rows, nil);
    std::vector<Raw> errors(rows, nil);
    {
        RoundingSession<Raw> rounding;
        rounding.set(near);
        for (SizeType s = 0u; s != count; ++s) {
            if (!retained[s]) {
                continue;
            }
            const SizeType offset = s * columns;
            for (SizeType i = 0u; i != rows; ++i) {
                Raw centre(0u, precision);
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
                Raw upper(0u, precision);
                Raw negative_lower(0u, precision);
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
                    const Raw above = sub(rounded, upper, centre);
                    const Raw below = add(rounded, negative_lower, centre);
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
        component.set_error(typename M::ErrorType(errors[i]));
        result.model(i) = std::move(component);
    }
    return result;
}

//! \brief Apply the coefficient matrix action to one native vector patch.
template<class ComponentAccessor>
inline ValidatedVectorMultivariateTaylorFunctionModelDP coefficient_matrix_product(
    const Matrix<FloatDPBounds>& matrix, const ExactBoxType& domain,
    SizeType columns, const ComponentAccessor& component_at) {
    return coefficient_matrix_product<FloatDP>(matrix, domain, columns, component_at);
}

template<class Raw>
inline ValidatedVectorMultivariateTaylorFunctionModel<Raw> coefficient_matrix_product(
    const Matrix<Bounds<Raw>>& matrix,
    const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& patch) {
    return coefficient_matrix_product<Raw>(matrix, patch.domain(), patch.result_size(),
        [&](SizeType j) -> const TaylorModel<ValidatedTag, Raw>& { return patch.model(j); });
}

inline ValidatedVectorMultivariateTaylorFunctionModelDP coefficient_matrix_product(
    const Matrix<FloatDPBounds>& matrix,
    const ValidatedVectorMultivariateTaylorFunctionModelDP& patch) {
    return coefficient_matrix_product<FloatDP>(matrix, patch);
}

//! \brief Enclose binomial weights binom(k,j)/2^k through the maximum slab degree.
//! \details All weights are nonnegative. They are exactly representable at
//! ordinary low orders, but the highest supported degrees need directed
//! coefficient bounds. The table is immutable and shared across reference
//! calls; validated arithmetic also covers its construction.
template<class Raw>
inline std::vector<std::vector<Bounds<Raw>>> make_normalized_temporal_weights(typename Raw::PrecisionType precision) {
    const Bounds<Raw> half_weight(0.5_x, precision);
    const Bounds<Raw> nil(0u, precision);
    std::vector<std::vector<Bounds<Raw>>> rows;
    rows.reserve(65u);
    rows.push_back({Bounds<Raw>(1u, precision)});
    for (SizeType k = 1u; k <= 64u; ++k) {
        const auto& previous = rows.back();
        std::vector<Bounds<Raw>> row(k + 1u, nil);
        row[0u] = half_weight * previous[0u];
        for (SizeType j = 1u; j < k; ++j) {
            row[j] = half_weight * (previous[j - 1u] + previous[j]);
        }
        row[k] = half_weight * previous[k - 1u];
        rows.push_back(std::move(row));
    }
    return rows;
}

inline const std::vector<std::vector<FloatDPBounds>>& normalized_temporal_weights() {
    static const auto weights = make_normalized_temporal_weights<FloatDP>(dp);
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
template<class Raw>
inline TaylorModel<ValidatedTag, Raw> assemble_normalized_temporal_polynomial(
    const std::vector<const TaylorModel<ValidatedTag, Raw>*>& coefficients) {
    using M = TaylorModel<ValidatedTag, Raw>;
    if (coefficients.empty() || coefficients.size() > 65u) {
        throw std::invalid_argument("Invalid exponential temporal polynomial degree");
    }
    const SizeType count = coefficients.size();
    const SizeType as = coefficients.front()->argument_size();
    const auto precision = coefficients.front()->precision();
    const Raw nil(0u, precision);
    typename M::ErrorType input_error(nil);
    std::vector<typename M::ConstIterator> cursors, ends;
    std::vector<MultiIndex> cursor_indices;
    cursors.reserve(count);
    ends.reserve(count);
    cursor_indices.reserve(count);
    SizeType largest_expansion = 0u;
    for (const auto* coefficient: coefficients) {
        if (coefficient->argument_size() != as || coefficient->precision() != precision) {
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
    std::vector<Raw> values;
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
                const Raw value(cursors[k]->coefficient());
                if (value.precision() != precision)
                    throw std::invalid_argument("Exponential temporal coefficient precision mismatch");
                if (!is_finite(value))
                    throw std::overflow_error("Nonfinite exponential temporal coefficient");
                values.push_back(value);
                ++cursors[k];
                if (cursors[k] != ends[k]) {
                    cursor_indices[k] = cursors[k]->index();
                }
            } else {
                values.push_back(nil);
            }
        }
    }

    // Preserve the immutable binary64 table. A native MP table must be
    // constructed at the actual bit count; never reuse a table of another precision.
    const auto native_weights = [&]() {
        if constexpr (std::is_same_v<Raw, FloatDP>) return std::vector<std::vector<Bounds<Raw>>>{};
        else return make_normalized_temporal_weights<Raw>(precision);
    }();
    const auto& weights = [&]() -> const std::vector<std::vector<Bounds<Raw>>>& {
        if constexpr (std::is_same_v<Raw, FloatDP>) return normalized_temporal_weights();
        else return native_weights;
    }();
    const SizeType spatial_count = spatial_indices.size();
    std::vector<Raw> centres(values.size(), nil);
    Raw roundoff(0u, precision);
    {
        RoundingSession<Raw> rounding;
        rounding.set(near);
        for (SizeType s = 0u; s != spatial_count; ++s) {
            const SizeType offset = s * count;
            for (SizeType j = 0u; j != count; ++j) {
                Raw centre(0u, precision);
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
                Raw upper(0u, precision);
                Raw negative_lower(0u, precision);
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
                const Raw above = sub(rounded, upper, centre);
                const Raw below = add(rounded, negative_lower, centre);
                roundoff = add(rounded, roundoff, above < below ? below : above);
            }
        }
    }
    if (!is_finite(roundoff)) {
        throw std::overflow_error("Nonfinite exponential temporal rounding-error bound");
    }
    const auto error = input_error + typename M::ErrorType(roundoff);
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

inline ValidatedTaylorModelDP assemble_normalized_temporal_polynomial(
    const std::vector<const ValidatedTaylorModelDP*>& coefficients) {
    return assemble_normalized_temporal_polynomial<FloatDP>(coefficients);
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_EXPONENTIAL_POLYNOMIAL_HPP
