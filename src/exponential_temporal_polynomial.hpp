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

#include "function/taylor_model.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Multiply by (1+v)/2, where v is a normalized Taylor coordinate.
//! \pre The reference model uses the trivial sweeper and time_index is valid.
//! \details Scale with the validated model calculus, then shift every
//! monomial index by the same unit vector. The shift preserves coefficient
//! ordering and does not change coefficient values. Since |v|<=1, its
//! uniform error is also unchanged. Validated addition accumulates both
//! half-errors and any coefficient-rounding error. This avoids generic
//! polynomial convolution while enclosing exactly the same product.
inline ValidatedTaylorModelDP multiply_by_normalized_unit_time(
    const ValidatedTaylorModelDP& model, SizeType time_index) {
    auto half = model * FloatDPBounds(0.5_x, dp);
    auto shifted = half;
    for (auto iter = shifted.begin(); iter != shifted.end(); ++iter) {
        ++iter->index()[time_index];
    }
    half += shifted;
    return half;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_EXPONENTIAL_TEMPORAL_POLYNOMIAL_HPP
