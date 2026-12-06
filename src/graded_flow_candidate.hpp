/***************************************************************************
 *            src/graded_flow_candidate.hpp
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

/** @file src/graded_flow_candidate.hpp
 *  @brief Internal graded residual candidate construction.
 */
#ifndef ARIADNE_GRADED_FLOW_CANDIDATE_HPP
#define ARIADNE_GRADED_FLOW_CANDIDATE_HPP

#include <optional>
#include <vector>

#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"

namespace Ariadne {

//! \brief Construct spatial Taylor patches for the divided-power residual jet.
//! \details Reuse the classical graded flow recurrence at the state and
//! parameter midpoint, with the clock at the initial absolute time.
//! For temporal degree k, return h^k*k!*[s^k](f(y(s),t0+s,a)-L*y(s)).
//! These are candidate coefficients only, not a validated residual on
//! the full time interval. With L=0 the same coefficients construct the
//! classical Taylor flow candidate. No bounding-box recurrence is performed.
std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP> graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field,
    const Matrix<FloatDPBounds>& linear,
    const ExactBoxType& initial,
    const ExactBoxType& parameters,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    DegreeType spatial_degree,
    DegreeType residual_degree);

namespace IntegrationDetail {

//! \brief Diagnostic observation of the existing fixed-order Gronwall proof.
//! \details No tolerance acceptance or adaptive retry is performed here.
//! The caller supplies a bound for the actual solution on the whole slab.
//! A candidate must never be treated as a proof if that premise is absent.
struct GradedGronwallProbe {
    std::optional<ValidatedVectorMultivariateTaylorFunctionModelDP> candidate;
    const char* status = "not-run";
    double materialization_seconds = 0.0;
    double recurrence_seconds = 0.0;
    double certificate_seconds = 0.0;
};

//! \brief Inspect the configured candidate construction and certificate at a prescribed h.
GradedGronwallProbe probe_graded_gronwall(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& initial, const StepSizeType& duration,
    const UpperBoxType& bound, bool allow_jacobian_extension = false);

//! \brief Decompose one certificate into initial defect, residual and amplification.
//! \details All values are nonnegative outward-rounded component bounds except
//! upper_diagonal, which retains the signed upper Jacobian diagonal.
struct GradedGronwallCertificateTerms {
    std::vector<FloatDP> initial_defect;
    std::vector<FloatDP> residual;
    std::vector<FloatDP> row_norm;
    std::vector<FloatDP> upper_diagonal;
    std::vector<FloatDP> radius;
    std::vector<FloatDP> comparison_radius;
};

//! \brief Compare proof fields on exactly the same retained polynomial.
//! \details The historical patch result is only a diagnostic; its derivatives
//! are not an independent enclosure of the original physical dynamics.
//! The optional componentwise candidate uses the genuine field and the
//! existing validated Metzler comparison on the expanded Jacobian hull.
struct GradedGronwallCertificatePair {
    GradedGronwallProbe rigorous;
    GradedGronwallProbe historical;
    GradedGronwallCertificateTerms rigorous_terms;
    GradedGronwallCertificateTerms historical_terms;
    std::optional<ValidatedVectorMultivariateTaylorFunctionModelDP> componentwise_candidate;
    double comparison_seconds = 0.0;
};

GradedGronwallCertificatePair probe_graded_gronwall_certificate_pair(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& physical_field,
    const ValidatedVectorMultivariateFunction& transformed,
    const PreconditionedTaylorSeriesState& frame, const StepSizeType& duration,
    const UpperBoxType& bound);

} // namespace IntegrationDetail

} // namespace Ariadne

#endif // ARIADNE_GRADED_FLOW_CANDIDATE_HPP
