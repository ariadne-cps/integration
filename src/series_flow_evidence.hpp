/***************************************************************************
 *            src/series_flow_evidence.hpp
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

/** @file src/series_flow_evidence.hpp
 *  @brief Separate the existing series recurrences from global remainder assembly.
 */
#ifndef ARIADNE_SERIES_FLOW_EVIDENCE_HPP
#define ARIADNE_SERIES_FLOW_EVIDENCE_HPP

#include <optional>

#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/graded.hpp"
#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"

namespace Ariadne::IntegrationDetail {

using SeriesDerivatives = Vector<Differential<FloatDPBounds>>;
using GradedSeriesDerivatives = Vector<Graded<Differential<FloatDPBounds>>>;

//! \brief One fixed reference chart and absolute forward time interval.
//! \details The native polynomial chart retains state/time/parameter order.
//! It is NOT necessarily the original carried parameter chart.
struct SeriesFlowChart {
    ExactBoxType initial;
    ExactIntervalType time;
    ExactBoxType parameters;
};

//! \brief Ordinary Taylor centre jet, independent of derivative-range evidence.
SeriesDerivatives classical_series_centre_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    DegreeType truncation_degree);

//! \brief Ordinary Taylor range jet using the existing differential recurrence.
//! \pre The supplied state bound and parameter/time ranges certify all
//! trajectories needed by the Taylor theorem, including interpolation from
//! the global expansion centre. A bound for just an arbitrary leaf image
//! is not automatically sufficient. The result contains coefficients, not
//! a flow patch on the full native chart.
SeriesDerivatives classical_series_range_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType truncation_degree);

//! \brief Graded centre recurrence for the fixed reference chart.
GradedSeriesDerivatives graded_series_centre_derivatives(
    const Vector<Procedure<ValidatedNumber>>& procedure, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Graded range recurrence, without constructing a local flow patch.
//! \pre Same Taylor theorem coverage obligation as the classical range jet.
GradedSeriesDerivatives graded_series_range_derivatives(
    const Vector<Procedure<ValidatedNumber>>& procedure, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType spatial_degree, DegreeType temporal_degree);

//! \brief Original classical model assembly, for globally valid derivative evidence only.
//! \details Do not use partial leaf evidence to construct a validated flow on
//! the whole native chart. The existing public flow_step retains this assembly.
ValidatedVectorMultivariateTaylorFunctionModelDP assemble_classical_series(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper);

//! \brief Original graded model assembly, for globally valid derivative evidence only.
ValidatedVectorMultivariateTaylorFunctionModelDP assemble_graded_series(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree);

} // namespace Ariadne::IntegrationDetail

#endif
