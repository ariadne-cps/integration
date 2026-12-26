/***************************************************************************
 *            integration/graded_taylor_series_integrator.hpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file integration/graded_taylor_series_integrator.hpp
 *  @brief Validated graded Taylor series integration.
 */

#ifndef ARIADNE_GRADED_TAYLOR_SERIES_INTEGRATOR_HPP
#define ARIADNE_GRADED_TAYLOR_SERIES_INTEGRATOR_HPP

#include "integration/single_flow_integrator.hpp"

namespace Ariadne {

//! \brief Numerical error certification for graded Taylor series.
//! \details Both Gronwall modes require fixed orders and an autonomous equation.
//! The fallback mode tries SERIES at the same duration if the Gronwall
//! certificate is unavailable or does not meet the local error tolerance.
enum class GradedTaylorSeriesCorrection { SERIES,
                                          GRONWALL,
                                          GRONWALL_WITH_SERIES_FALLBACK };

//! \brief Construction of the polynomial proposed to the Gronwall certificate.
//! \details TAYLOR_PATCH materializes the field on the certified flow bound
//! only to generate candidate coefficients. The original field is always
//! used for the residual and Jacobian proof. PHYSICAL_AFFINE_PATCH
//! materializes the physical field before transforming its outputs; it
//! requires the autonomous original-Procedure affine hybrid path.
enum class GradedTaylorSeriesCandidate { DIRECT,
                                         TAYLOR_PATCH,
                                         PHYSICAL_AFFINE_PATCH };

//! \brief Evaluation of an affine SERIES recurrence.
//! \details ORIGINAL_PROCEDURE retains the actual original field and
//! transforms the graded differential coefficients, not a surrogate patch.
//! Supported for fixed orders. Timed and fixed-parameter equations require
//! direct SERIES with native bounding and endpoint evaluation.
enum class GradedTaylorSeriesAffineEvaluation { TRANSFORMED_FUNCTION,
                                                ORIGINAL_PROCEDURE };

//! \brief An integrator which computes the Taylor series of the flow function with remainder term.
class GradedTaylorSeriesIntegrator
    : public BoundedIntegratorBase {
    ExactDouble _step_maximum_error;
    Sweeper<FloatDP> _sweeper;
    DegreeType _minimum_spacial_order;
    DegreeType _minimum_temporal_order;
    DegreeType _maximum_spacial_order;
    DegreeType _maximum_temporal_order;
    GradedTaylorSeriesCorrection _correction = GradedTaylorSeriesCorrection::SERIES;
    DegreeType _gronwall_residual_evaluation_degree = 0u;
    GradedTaylorSeriesCandidate _candidate_construction = GradedTaylorSeriesCandidate::DIRECT;
    GradedTaylorSeriesAffineEvaluation _affine_evaluation = GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION;

  protected:
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const override;
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override;
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override;

  public:
    //! \brief Constructor.
    GradedTaylorSeriesIntegrator(StepMaximumError err);

    //! \brief Constructor.
    GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper);

    //! \brief Constructor.
    GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip);

    //! \brief Constructor.
    GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, MaximumTemporalOrder maxto);

    //! \brief Constructor.
    GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                 MinimumSpacialOrder minso, MinimumTemporalOrder minto,
                                 MaximumSpacialOrder maxso, MaximumTemporalOrder maxto);

    //! \brief The order of the method in space.
    DegreeType minimum_spacial_order() const;
    Void set_minimum_spacial_order(DegreeType n);
    //! \brief The minimum order of the method in time.
    DegreeType minimum_temporal_order() const;
    Void set_minimum_temporal_order(DegreeType m);
    //! \brief The maximum order of the method in space.
    DegreeType maximum_spacial_order() const;
    Void set_maximum_spacial_order(DegreeType n);
    //! \brief The maximum order of the method in time.
    DegreeType maximum_temporal_order() const;
    Void set_maximum_temporal_order(DegreeType m);
    //! \brief  Set the sweep threshold of the Taylor model.
    const Sweeper<FloatDP>& sweeper() const;
    /** @brief Configure or reset the integration state. */
    Void set_sweeper(const Sweeper<FloatDP>& sweeper);
    //! \brief The local numerical step error budget.
    ExactDouble step_maximum_error() const;
    Void set_step_maximum_error(ApproximateDouble e);

    //! \brief Select the numerical certificate independently of preconditioning.
    GradedTaylorSeriesCorrection correction() const { return _correction; }
    //! \brief Select the numerical certificate; unsupported requests are rejected.
    Void set_correction(GradedTaylorSeriesCorrection value) { _correction = value; }

    //! \brief Set the graded sweeper degree for Gronwall residual evaluation only.
    //! \details Zero retains the ordinary integrator sweeper. A positive
    //! degree uses a separate GradedSweeper on the retained point polynomial.
    //! Candidate generation, initial defect, Jacobian and SERIES are unchanged.
    DegreeType gronwall_residual_evaluation_degree() const { return _gronwall_residual_evaluation_degree; }
    Void set_gronwall_residual_evaluation_degree(DegreeType value) { _gronwall_residual_evaluation_degree = value; }

    //! \brief Select candidate construction, independently of affine geometry.
    //! \details DIRECT is the default. TAYLOR_PATCH requires a Gronwall mode.
    GradedTaylorSeriesCandidate candidate_construction() const { return _candidate_construction; }
    //! \brief Configure the candidate construction; invalid combinations fail at integration.
    Void set_candidate_construction(GradedTaylorSeriesCandidate value) { _candidate_construction = value; }

    //! \brief Configure the evaluation of fixed-order affine SERIES recurrences, including fallback.
    GradedTaylorSeriesAffineEvaluation affine_evaluation() const { return _affine_evaluation; }
    Void set_affine_evaluation(GradedTaylorSeriesAffineEvaluation value) { _affine_evaluation = value; }

    GradedTaylorSeriesIntegrator* clone() const override;
    /** @brief Perform the integration operation. */
    OutputStream& _write(OutputStream& os) const override;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const override;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const override;

    using BoundedIntegratorBase::flow_step;

    //! \brief Evaluate the original-Procedure SERIES kernel on certified affine bounds.
    //! \internal Numerical bridge; the caller owns bounding, retries and composition.
    ValidatedIntegrationStep original_affine_series_step(
        const ValidatedVectorMultivariateFunction& field,
        const PreconditionedState& previous,
        const StepSizeType& duration, const UpperBoxType& local_bound,
        const UpperBoxType& physical_bound, const StepSizeType& initial_time,
        bool explicit_time, const ExactBoxType& parameters) const;

  protected:
    Void _validate_affine_request(const ValidatedIntegrationRequest& request) const override;
    PreconditionedFlowStep _affine_autonomous_step(
        const ValidatedVectorMultivariateFunction& field,
        const PreconditionedState& previous,
        const Suggestion<StepSizeType>& maximum_step,
        AffinePreconditioningStrategy strategy, const ExactDouble& physical_error,
        const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const override;
    ValidatedIntegrationStep _affine_bounded_local_step(
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunction& transformed,
        const PreconditionedState& previous,
        const StepSizeType& duration, const UpperBoxType& local_bound,
        const UpperBoxType& physical_bound, const ExactDouble& physical_error,
        const StepSizeType& initial_time) const override;
};

} // namespace Ariadne

#endif /* ARIADNE_GRADED_TAYLOR_SERIES_INTEGRATOR_HPP */
