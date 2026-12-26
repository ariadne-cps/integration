/***************************************************************************
 *            integration/integration_precision.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file integration/integration_precision.hpp
 *  @brief Explicit native arithmetic selection for validated integration.
 */
#ifndef ARIADNE_INTEGRATION_PRECISION_HPP
#define ARIADNE_INTEGRATION_PRECISION_HPP

#include <stdexcept>
#include <variant>

#include "numeric/numeric.hpp"

namespace Ariadne {

//! \brief Actual arithmetic, including the bit count for MP (not a DP chart type).
using IntegrationPrecision = std::variant<DoublePrecision, MultiplePrecision>;

//! \brief Select arithmetic once for one equation step.
//! \details DP uses the existing method configuration. MP takes its positive
//! native acceptance tolerance explicitly; the tolerance also fixes the bit
//! count. No automatic conversion or precision change is implied.
class IntegrationStepSelection {
    std::variant<DoublePrecision, FloatMP> _selection;
  public:
    explicit IntegrationStepSelection(DoublePrecision precision) : _selection(precision) {}
    explicit IntegrationStepSelection(const FloatMP& limit) : _selection(limit) {
        if (!is_finite(limit) || !(limit > FloatMP(0u, limit.precision())))
            throw std::invalid_argument("Native MP step requires a finite positive tolerance");
    }
    const FloatMP* native_mp_limit() const { return std::get_if<FloatMP>(&_selection); }
    IntegrationPrecision precision() const {
        if (const auto* limit = native_mp_limit()) return limit->precision();
        return dp;
    }
};

} // namespace Ariadne

#endif // ARIADNE_INTEGRATION_PRECISION_HPP
