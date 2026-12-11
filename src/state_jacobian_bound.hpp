/***************************************************************************
 *            src/state_jacobian_bound.hpp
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

/** @file src/state_jacobian_bound.hpp
 *  @brief Internal validated state-Jacobian bounds for local solvers.
 */
#ifndef ARIADNE_STATE_JACOBIAN_BOUND_HPP
#define ARIADNE_STATE_JACOBIAN_BOUND_HPP

#include <optional>

#include "algebra/matrix.hpp"
#include "function/function.hpp"
#include "function/taylor_model.hpp"

namespace Ariadne {
namespace IntegrationDetail {

using BoundsScalar = FloatDPBounds;

//! \brief Binary64 evaluation domain enclosing both exact clock endpoints.
inline IntervalDomainType outward_time_domain(const Dyadic& start, const Dyadic& end) {
    return IntervalDomainType(FloatDP(start, FloatDP::ROUND_DOWNWARD, dp),
                              FloatDP(end, FloatDP::ROUND_UPWARD, dp));
}

//! \brief Check that both bounds are finite and ordered.
inline bool finite_interval(const BoundsScalar& value) {
    return is_finite(value.lower_raw()) && is_finite(value.upper_raw()) &&
           value.lower_raw() <= value.upper_raw();
}

//! \brief Bound the state-Jacobian discrepancy in the induced infinity norm.
//! \details The linear part is point-valued (zero for classical Picard). Time and fixed parameter
//! columns are deliberately excluded; their values are held constant in
//! the mean-value argument in the state variables.
inline std::optional<FloatDP> residual_lipschitz(const ValidatedVectorMultivariateFunction& f,
                                                 const BoxDomainType& arguments,
                                                 const Matrix<BoundsScalar>& linear) {
    const auto jac = f.jacobian(cast_singleton(arguments));
    FloatDP largest_row(0u, dp);
    for (SizeType i = 0u; i != linear.row_size(); ++i) {
        BoundsScalar row_sum(0u, dp);
        for (SizeType j = 0u; j != linear.column_size(); ++j) {
            if (!finite_interval(jac[i][j])) {
                return std::nullopt;
            }
            const BoundsScalar delta = jac[i][j] - linear[i][j];
            if (!finite_interval(delta)) {
                return std::nullopt;
            }
            row_sum += abs(delta);
        }
        if (!finite_interval(row_sum)) {
            return std::nullopt;
        }
        if (row_sum.upper_raw() > largest_row) {
            largest_row = row_sum.upper_raw();
        }
    }
    return largest_row;
}

} // namespace IntegrationDetail
} // namespace Ariadne

#endif // ARIADNE_STATE_JACOBIAN_BOUND_HPP
