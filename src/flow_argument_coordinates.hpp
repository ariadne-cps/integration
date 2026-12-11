/***************************************************************************
 *            src/flow_argument_coordinates.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/flow_argument_coordinates.hpp
 *  @brief Exact independent flow-argument coordinates in a native Taylor chart.
 */
#ifndef ARIADNE_FLOW_ARGUMENT_COORDINATES_HPP
#define ARIADNE_FLOW_ARGUMENT_COORDINATES_HPP

#include "function/taylor_function.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Lift an independent exact coordinate, normalizing its chart if necessary.
//! \details Physical DP scaling can have a rounded midpoint or half-width.
//! If source and outer intervals agree, use the exact unit coordinate and
//! reinterpret the outer model on [-1,1]. Its stored normalized coefficients
//! and uniform error are unchanged. This is a chart change, not extrapolation.
inline ValidatedScalarMultivariateTaylorFunctionModelDP structural_flow_coordinate(const BoxDomainType& domain, SizeType source, SizeType target,
                                                                                   BoxDomainType& outer_domain, const Sweeper<FloatDP>& properties) {
    using S = ValidatedScalarMultivariateTaylorFunctionModelDP;
    using Raw = FloatDP;
    auto coordinate = S::coordinate(domain, source, properties);
    const auto& interval = domain[source];
    if (interval == outer_domain[target] && interval.lower_bound() != interval.upper_bound()) {
        const auto bounds = cast_singleton(coordinate.range());
        if (coordinate.model().error().raw() != Raw(0u, dp) ||
            Dyadic(bounds.lower_raw()) < Dyadic(interval.lower_bound()) ||
            Dyadic(bounds.upper_raw()) > Dyadic(interval.upper_bound())) {
            outer_domain[target] = IntervalDomainType(-1, 1);
            return S(domain, S::ModelType::coordinate(domain.dimension(), source, properties));
        }
    }
    return coordinate;
}

} // namespace Ariadne::IntegrationDetail

#endif
