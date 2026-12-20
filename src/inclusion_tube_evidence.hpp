/***************************************************************************
 *            src/inclusion_tube_evidence.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

#ifndef ARIADNE_INCLUSION_TUBE_EVIDENCE_HPP
#define ARIADNE_INCLUSION_TUBE_EVIDENCE_HPP

#include <stdexcept>
#include "integration/bounder.hpp"

namespace Ariadne::IntegrationDetail {

// Numerical continuation proof for the entire observed initial enclosure.
inline bool first_order_inclusion_holds(
    const ExactBoxType& initial, const StepSizeType& h,
    const UpperBoxType& bound, const UpperBoxType& values) {
    const auto exact_values = cast_exact_box(values);
    if (values.dimension() != initial.dimension() || !exact_values.is_bounded() || exact_values.is_empty()) {
        throw std::invalid_argument("Invalid first-order inclusion velocity enclosure");
    }
    const UpperIntervalType duration(0u, h);
    UpperBoxType reach(initial.dimension());
    for (SizeType i = 0u; i != initial.dimension(); ++i) {
        const UpperIntervalType x(initial[i]);
        reach[i] = x + duration * values[i];
    }
    return definitely(inside(reach, cast_exact_box(bound)));
}

} // namespace Ariadne::IntegrationDetail

#endif
