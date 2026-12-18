/***************************************************************************
 *            benchmarks/benchmark_cvdp23.cpp
 *
 *  Copyright  2026  Luca Geretti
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file benchmarks/benchmark_cvdp23.cpp
 *  @brief Uncertain-coupling CVDP23 shared versus autonomous continuation.
 */
#include "splitting_comparison.hpp"

namespace {
using namespace Ariadne;
using namespace Ariadne::SplittingBenchmark;

Problem<5> cvdp23() {
    const auto x1 = EffectiveScalarMultivariateFunction::coordinate(5u, 0u);
    const auto y1 = EffectiveScalarMultivariateFunction::coordinate(5u, 1u);
    const auto x2 = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
    const auto y2 = EffectiveScalarMultivariateFunction::coordinate(5u, 3u);
    const auto b = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
    const auto zero = EffectiveScalarMultivariateFunction::constant(5u, 0);
    const EffectiveVectorMultivariateFunction field = {
        y1, (1 - sqr(x1)) * y1 + b * (x2 - x1) - x1,
        y2, (1 - sqr(x2)) * y2 - b * (x2 - x1) - x2, zero};
    using X = FloatDPBounds;
    const IntervalDomainType x((X(5u, dp) / X(4u, dp)).lower_raw(), (X(31u, dp) / X(20u, dp)).upper_raw());
    const IntervalDomainType y((X(47u, dp) / X(20u, dp)).lower_raw(), (X(49u, dp) / X(20u, dp)).upper_raw());
    return {"CVDP23", field, ExactBoxType{x, y, x, y, ExactIntervalType(1, 3)},
            {"x1", "y1", "x2", "y2", "b"}, Options{}, true,
            [](const UpperBoxType& tube) {
                return definitely(tube[1u].upper_bound() < FloatDP(2.75_x, dp)) &&
                       definitely(tube[3u].upper_bound() < FloatDP(2.75_x, dp));
            }};
}
}

int main(int argc, const char* argv[]) {
    return Ariadne::SplittingBenchmark::run(cvdp23(), argc, argv);
}
