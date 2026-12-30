/***************************************************************************
 *            application_fixtures.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

//! @file application_fixtures.hpp
//! @brief Shared physical problems for application benchmarks and functional regressions.

#ifndef ARIADNE_BENCHMARK_APPLICATION_FIXTURES_HPP
#define ARIADNE_BENCHMARK_APPLICATION_FIXTURES_HPP

#include "ariadne-integration.hpp"

namespace Ariadne::ApplicationBenchmark {

using ApplicationPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

//! \brief CVDP23 physical field, with fixed b=1 and mu=2.
//! \details ARCH suite/nln/CVDP23.hpp at 24e923754fe29f6675b22027a10d356dbc89d0ae.
inline ValidatedVectorMultivariateFunction coupled_van_der_pol() {
    const auto x1 = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
    const auto y1 = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
    const auto x2 = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
    const auto y2 = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
    const auto coupling = x2 - x1;
    const EffectiveVectorMultivariateFunction field = {
        y1, 2 * (1 - sqr(x1)) * y1 + coupling - x1,
        y2, 2 * (1 - sqr(x2)) * y2 - coupling - x2};
    return field;
}

//! \brief Full ARCH initial box, outward-rounded to dyadic DP endpoints.
inline ApplicationPatch cvdp_initial_state() {
    const FloatDPBounds x_lower = FloatDPBounds(5u, dp) / FloatDPBounds(4u, dp);
    const FloatDPBounds x_upper = FloatDPBounds(31u, dp) / FloatDPBounds(20u, dp);
    const FloatDPBounds y_lower = FloatDPBounds(47u, dp) / FloatDPBounds(20u, dp);
    const FloatDPBounds y_upper = FloatDPBounds(49u, dp) / FloatDPBounds(20u, dp);
    const IntervalDomainType x(x_lower.lower_raw(), x_upper.upper_raw());
    const IntervalDomainType y(y_lower.lower_raw(), y_upper.upper_raw());
    const ExactBoxType domain{x, y, x, y};
    return ApplicationPatch::identity(domain, GradedSweeper<FloatDP>(dp, 6u));
}

//! \brief Original ROBE25 field in physical coordinates, without conservation projection.
//! \details ARCH suite/nln/ROBE25.hpp at 34297f3ef876a5f0434364df90180cbc0b47b475.
inline ValidatedVectorMultivariateFunction robertson(unsigned instance) {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
    const auto z = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
    const int beta = instance == 1u ? 100 : 1000;
    const int gamma = instance == 1u ? 1000 : (instance == 2u ? 100000 : 10000000);
    const auto decay = 2 * x / 5;
    const auto transfer = beta * y * z;
    const auto reaction = gamma * sqr(y);
    const EffectiveVectorMultivariateFunction field = {
        -decay + transfer, decay - transfer - reaction, reaction};
    return field;
}

//! \brief Exact initial point represented by a constant map on a dummy argument domain.
//! \details A nondegenerate argument domain avoids singular normalizations.
//! Every argument maps to (1,0,0), so this is not an uncertain initial box.
inline ApplicationPatch robe25_initial_state() {
    const ExactBoxType arguments{
        {-1, 1},
        {-1, 1},
        {-1, 1}
    };
    return ApplicationPatch::constant(arguments, Vector<FloatDPBounds>({FloatDPBounds(1u, dp), FloatDPBounds(0u, dp), FloatDPBounds(0u, dp)}),
                       GradedSweeper<FloatDP>(dp, 6u));
}


} // namespace Ariadne::ApplicationBenchmark

#endif
