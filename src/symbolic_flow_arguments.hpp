/***************************************************************************
 *            src/symbolic_flow_arguments.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/symbolic_flow_arguments.hpp
 *  @brief Preserve the carried affine remainder when extending flow arguments.
 */
#ifndef ARIADNE_SYMBOLIC_FLOW_ARGUMENTS_HPP
#define ARIADNE_SYMBOLIC_FLOW_ARGUMENTS_HPP

#include "integration/symbolic_flow_step.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Lift a carried remainder by appending output coordinates.
//! \details Copy the existing centre, ordered generator columns and residual
//! radii verbatim. Unlike a generic linear image, this requires neither
//! interval matrix arithmetic nor generator reduction. Scalar errors of the
//! appended polynomial arguments become independent residual radii; no
//! pre-existing scalar error is discarded.
inline SymbolicTaylorState pad_symbolic_flow_arguments(
    ValidatedVectorMultivariateTaylorFunctionModelDP polynomial,
    const SymbolicTaylorState& previous) {
    using Raw = FloatDP;
    using Remainder = SymbolicTaylorState::Remainder;
    const auto& carried = previous.symbolic_remainder();
    const SizeType n = previous.result_size();
    const SizeType count = polynomial.result_size();
    ARIADNE_PRECONDITION(count >= n);
    const Raw zero(0u, previous.precision());
    Vector<Raw> centre(count, zero);
    Vector<Raw> residual(count, zero);
    Matrix<Raw> generators(count, carried.number_of_generators(), zero);
    for (SizeType i = 0u; i != n; ++i) {
        centre[i] = carried.centre()[i];
        residual[i] = carried.error()[i];
        for (SizeType j = 0u; j != carried.number_of_generators(); ++j) {
            generators[i][j] = carried.generators()[i][j];
        }
    }
    for (SizeType i = 0u; i != count; ++i) {
        const auto error = polynomial.model(i).error();
        if (error.raw() != zero) {
            residual[i] = (Error<Raw>(residual[i]) + error).raw();
            polynomial.model(i).set_error(0u);
        }
    }
    return SymbolicTaylorState(std::move(polynomial),
                               Remainder(centre, generators, residual),
                               previous.remainder_policy());
}

} // namespace Ariadne::IntegrationDetail

#endif
