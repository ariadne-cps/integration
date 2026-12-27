/***************************************************************************
 *            tests/common_equation_producers.hpp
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

/** @file tests/common_equation_producers.hpp
 *  @brief Shared production equation solver prototypes for qualification matrices.
 */

#ifndef ARIADNE_TESTS_COMMON_EQUATION_PRODUCERS_HPP
#define ARIADNE_TESTS_COMMON_EQUATION_PRODUCERS_HPP

#include <vector>

#include "ariadne-integration.hpp"

namespace Ariadne::Testing {

//! \brief Identical solver prototypes for the cross-method composition matrices.
template<class Check>
void for_each_common_equation_producer(Check&& check) {
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    const StepMaximumError tolerance(0.01);
    TaylorSeriesIntegrator series(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
    TaylorSeriesBounderIntegrator bounder(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
    GradedTaylorSeriesIntegrator graded(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
        MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
    TaylorPicardIntegrator picard(tolerance, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
        MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
    GradedTaylorPicardIntegrator graded_picard(tolerance, Order(4u));
    graded_picard.set_maximum_error_refinement_iterations(1u);
    PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
    ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
        TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
        ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
    for (const IntegratorBase* solver : std::vector<const IntegratorBase*>{
             &series, &bounder, &graded, &picard, &graded_picard, &posterior, &exponential}) {
        check(*solver);
    }
}

} // namespace Ariadne::Testing

#endif
