/***************************************************************************
 *            native_precision_csv.hpp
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

/** @file benchmarks/native_precision_csv.hpp
 *  @brief Preserve the native decimal representation in precision benchmark CSVs.
 */
#ifndef ARIADNE_INTEGRATION_NATIVE_PRECISION_CSV_HPP
#define ARIADNE_INTEGRATION_NATIVE_PRECISION_CSV_HPP

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "numeric/floatdp.hpp"
#include "numeric/floatmp.hpp"

namespace Ariadne::IntegrationBenchmark {

//! \brief Normalize the native decimal writer's fixed-point text for CSV.
//! \details No floating-point conversion or further rounding of the formatted value.
inline std::string scientific_decimal(std::string decimal) {
    if (decimal == "nan" || decimal == "inf" || decimal == "-inf")
        return decimal;
    const bool negative = !decimal.empty() && decimal.front() == '-';
    if (negative)
        decimal.erase(0u, 1u);
    const auto point = decimal.find('.');
    if (point == std::string::npos)
        throw std::logic_error("Expected native fixed-point decimal text");
    decimal.erase(point, 1u);
    const auto first = decimal.find_first_not_of('0');
    if (first == std::string::npos)
        return negative ? "-0e+0" : "0e+0";
    const auto exponent = static_cast<long long>(point) - static_cast<long long>(first) - 1;
    auto digits = decimal.substr(first);
    if (digits.size() > 1u)
        digits.insert(1u, 1u, '.');
    return (negative ? "-" : "") + digits + "e" +
        (exponent >= 0 ? "+" : "") + std::to_string(exponent);
}

inline std::string csv_error(const FloatDP& value) {
    std::ostringstream stream;
    write(stream, value, DecimalPrecision(std::numeric_limits<double>::max_digits10),
          FloatDP::ROUND_TO_NEAREST);
    return scientific_decimal(stream.str());
}

inline std::string csv_error(const FloatMP& value) {
    const auto figures = static_cast<Nat>(
        std::ceil(1.0 + static_cast<double>(value.precision().bits()) * std::log10(2.0)));
    return scientific_decimal(print(value, DecimalPrecision(figures), FloatMP::ROUND_TO_NEAREST));
}

} // namespace Ariadne::IntegrationBenchmark

#endif
