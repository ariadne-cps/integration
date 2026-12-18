/***************************************************************************
 *            benchmarks/benchmark_spre22.cpp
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

/** @file benchmarks/benchmark_spre22.cpp
 *  @brief SPRE22 approaching-mode shared versus autonomous continuation.
 */
#include "splitting_comparison.hpp"

namespace {
using namespace Ariadne;
using namespace Ariadne::SplittingBenchmark;

Problem<4> spre22() {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
    const auto vx = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
    const auto vy = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
    const auto c = [](const Real& value) { return EffectiveScalarMultivariateFunction::constant(4u, value); };
    const Real mu_value(3.986e14_dec * 3600_dec);
    const Real r_value(42164000);
    const Real n_value(sqrt(mu_value / pow(r_value, 3)));
    const auto mu = c(mu_value);
    const auto r = c(r_value);
    const auto n = c(n_value);
    const auto rc = sqrt(sqr(r + x) + sqr(y));
    const auto ux = c(Real(-28.8287_dec)) * x + c(Real(0.1005_dec)) * y
                  + c(Real(-1449.9754_dec)) * vx + c(Real(0.0046_dec)) * vy;
    const auto uy = c(Real(-0.087_dec)) * x + c(Real(-33.2562_dec)) * y
                  + c(Real(0.00462_dec)) * vx + c(Real(-1451.5013_dec)) * vy;
    const EffectiveVectorMultivariateFunction field = {
        vx, vy,
        sqr(n) * x + 2 * n * vy + mu / sqr(r) - mu / pow(r, 3) * (r + x) + ux / 500,
        sqr(n) * y - 2 * n * vx - mu / pow(rc, 3) * y + uy / 500};
    Options options;
    options.duration = 10.0;
    options.partition_depth = 2u;
    options.step_error = 8e-5;
    options.qr_tolerance = 8e-5;
    options.spatial_order = 0u;
    options.temporal_order = 0u;
    options.symbolic_remainder = 32u;
    options.csv = "spre22.csv";
    return {"SPRE22", field,
            ExactBoxType{ExactIntervalType(-925, -875), ExactIntervalType(-425, -375),
                         ExactIntervalType(0, 5), ExactIntervalType(0, 5)},
            {"x", "y", "vx", "vy"}, options, false,
            [](const UpperBoxType& tube) { return definitely(tube[0u].upper_bound() < -100); }};
}
}

int main(int argc, const char* argv[]) {
    return Ariadne::SplittingBenchmark::run(spre22(), argc, argv);
}
