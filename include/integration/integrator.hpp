/***************************************************************************
 *            integration/integrator.hpp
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

/** @file integration/integrator.hpp
 *  @brief Validated and approximate integrators for ordinary differential equations.
 */

#ifndef ARIADNE_INTEGRATOR_HPP
#define ARIADNE_INTEGRATOR_HPP

#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "algebra/declarations.hpp"
#include "algebra/matrix.hpp"
#include "algebra/sweeper.hpp"
#include "function/affine.hpp"
#include "function/declarations.hpp"
#include "function/function_interface.hpp"
#include "function/function_patch.hpp"
#include "function/taylor_function.decl.hpp"
#include "geometry/declarations.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_base.hpp"
#include "integration/preconditioning.hpp"
#include "logging/logging.hpp"
#include "numeric/declarations.hpp"
#include "numeric/dyadic.hpp"
#include "utility/attribute.hpp"
#include "utility/pointer.hpp"

namespace Ariadne {

/** @brief Type representing real in integration algorithms. */
class Real;
template<class X>
class Vector;
template<class X>
class Differential;
template<class X>
class Procedure;
template<class I, class X>
class Polynomial;
template<class X>
using MultivariatePolynomial = Polynomial<MultiIndex, X>;

template<class P>
class FunctionPatchFactoryInterface;
typedef FunctionPatchFactoryInterface<ValidatedTag> ValidatedFunctionPatchFactoryInterface;
typedef SharedPointer<const ValidatedFunctionPatchFactoryInterface> ValidatedFunctionPatchFactoryPointer;
typedef SharedPointer<const ValidatedFunctionPatchFactoryInterface> FunctionFactoryPointer;
typedef SharedPointer<const BounderInterface> BounderPointer;

/** @brief Type representing step maximum error in integration algorithms. */
struct StepMaximumError : Attribute<ApproximateDouble> {
    StepMaximumError(ApproximateDouble x);
    StepMaximumError(double x);
};

/** @brief Type representing step sweep threshold in integration algorithms. */
struct StepSweepThreshold : Attribute<ApproximateDouble> {
    explicit StepSweepThreshold(const ApproximateDouble& value);
};
/** @brief Type representing order in integration algorithms. */
struct Order : Attribute<DegreeType> {
    Order(DegreeType v);
};
/** @brief Type representing spacial order in integration algorithms. */
struct SpacialOrder : Attribute<DegreeType> {
    SpacialOrder(DegreeType v);
};
/** @brief Type representing temporal order in integration algorithms. */
struct TemporalOrder : Attribute<DegreeType> {
    TemporalOrder(DegreeType v);
};
/** @brief Type representing minimum spacial order in integration algorithms. */
struct MinimumSpacialOrder : Attribute<DegreeType> {
    MinimumSpacialOrder(DegreeType v);
};
/** @brief Type representing minimum temporal order in integration algorithms. */
struct MinimumTemporalOrder : Attribute<DegreeType> {
    MinimumTemporalOrder(DegreeType v);
};
/** @brief Type representing maximum spacial order in integration algorithms. */
struct MaximumSpacialOrder : Attribute<DegreeType> {
    MaximumSpacialOrder(DegreeType v);
};
/** @brief Type representing maximum temporal order in integration algorithms. */
struct MaximumTemporalOrder : Attribute<DegreeType> {
    MaximumTemporalOrder(DegreeType v);
};

extern const Generator<StepMaximumError> step_maximum_error;
extern const Generator<StepSweepThreshold> step_sweep_threshold;
extern const Generator<Order> order;
extern const Generator<SpacialOrder> spacial_order;
extern const Generator<TemporalOrder> temporal_order;
extern const Generator<MinimumTemporalOrder> minimum_temporal_order;
extern const Generator<MinimumSpacialOrder> minimum_spacial_order;
extern const Generator<MaximumSpacialOrder> maximum_spacial_order;
extern const Generator<MaximumTemporalOrder> maximum_temporal_order;

//! \brief Class used for storing the result of a flow step.
class FlowStepModelType : public ValidatedVectorMultivariateFunctionPatch {
  public:
    using ValidatedVectorMultivariateFunctionPatch::ValidatedVectorMultivariateFunctionPatch;
    FlowStepModelType(const ValidatedVectorMultivariateFunctionPatch& fsmt);
    /** @brief Apply the corresponding integration operator. */
    friend OutputStream& operator<<(OutputStream& os, const FlowStepModelType& flwstpm);
};

//! \brief Class used for storing the result of a flow tube.
class FlowModelType : public List<ValidatedVectorMultivariateFunctionPatch> {
  public:
    using List<ValidatedVectorMultivariateFunctionPatch>::List;
    /** @brief Apply the corresponding integration operator. */
    friend OutputStream& operator<<(OutputStream& os, const FlowModelType& flwm);
};

/** @brief Base for algorithms that certify one ordinary flow patch. */
class SingleFlowIntegratorBase
    : public IntegratorBase {
  protected:
    //! \brief Construct with a sweeper for the function factory
    SingleFlowIntegratorBase(Sweeper<FloatDP> sweeper);
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override;
    bool _supports_affine_flow_section_endpoint() const override { return true; }

  public:
    SingleFlowIntegratorBase* clone() const override = 0;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Suggestion<StepSizeType>& suggested_time_step) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const = 0;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const = 0;

};

/** @brief Type representing bounded integrator base in integration algorithms. */
class BoundedIntegratorBase : public SingleFlowIntegratorBase {
  protected:
    /** @brief Construct the integration object. */
    BoundedIntegratorBase(Sweeper<FloatDP> sweeper, LipschitzTolerance lipschitz_tolerance);
    const BounderInterface& _default_affine_bounder() const override { return this->bounder(); }

  public:
    //! \brief The class that computes bounds.
    const BounderInterface& bounder() const;
    //! \brief Set the class that computes bounds.
    Void set_bounder(const BounderInterface& bounder);

    virtual Pair<StepSizeType, UpperBoxType>
        flow_bounds(const ValidatedVectorMultivariateFunction& vector_field,
                    const ExactBoxType& state_domain,
                    const Suggestion<StepSizeType>& maximum_time_step) const;

    virtual Pair<StepSizeType, UpperBoxType>
        flow_bounds(const ValidatedVectorMultivariateFunction& vector_field,
                    const ExactBoxType& state_domain,
                    const ExactBoxType& parameter_domain,
                    const Suggestion<StepSizeType>& maximum_time_step) const;

    virtual Pair<StepSizeType, UpperBoxType>
        flow_bounds(const ValidatedVectorMultivariateFunction& differential_equation,
                    const ExactBoxType& state_domain,
                    const StepSizeType& starting_time,
                    const ExactBoxType& parameter_domain,
                    const Suggestion<StepSizeType>& maximum_time_step) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step) const override;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Suggestion<StepSizeType>& suggested_time_step) const override;

    using SingleFlowIntegratorBase::flow_step;

  private:
    BounderPointer _bounder_ptr;
};

//! \ingroup DifferentialEquationSubModule
//! \brief An integrator which uses a validated Picard iteration on Taylor models.
class TaylorPicardIntegrator
    : public BoundedIntegratorBase {
    ExactDouble _step_maximum_error;
    Sweeper<FloatDP> _sweeper;
    DegreeType _minimum_temporal_order;
    DegreeType _maximum_temporal_order;

  public:
    //! \brief Default constructor.
    TaylorPicardIntegrator(StepMaximumError err);

    //! \brief Constructor.
    TaylorPicardIntegrator(StepMaximumError lerr, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                           MinimumTemporalOrder minto, MaximumTemporalOrder maxto);

    //! \brief The order of the method in time.
    DegreeType minimum_temporal_order() const;
    Void set_minimum_temporal_order(Nat m);
    DegreeType maximum_temporal_order() const;
    Void set_maximum_temporal_order(Nat m);
    //! \brief  Set the sweep threshold of the Taylor model.
    const Sweeper<FloatDP>& sweeper() const;
    //! \brief  Set the maximum error of a single step.
    ExactDouble step_maximum_error() const;
    Void set_step_maximum_error(ApproximateDouble e);

    virtual TaylorPicardIntegrator* clone() const;
    /** @brief Perform the integration operation. */
    virtual OutputStream& _write(OutputStream& os) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const;

    using SingleFlowIntegratorBase::flow_step;

  private:
    FlowStepModelType
        _flow_step(const ValidatedVectorMultivariateFunction& vector_field_or_differential_equation,
                   const ExactBoxType& state_domain,
                   const ExactIntervalType& time_domain,
                   const ExactBoxType& parameter_domain,
                   const UpperBoxType& bounding_box) const;
};

//! \ingroup DifferentialEquationSubModule
class GradedTaylorPicardIntegrator
    : public SingleFlowIntegratorBase {
    ExactDouble _step_maximum_error;
    GradedThresholdSweeper<FloatDP> _sweeper;
    ExactDouble _error_refinement_minimum_improvement_percentage;
    Nat _maximum_error_refinement_iterations;
    DegreeType _order;
    ApproximateDouble _sweep_threshold;
    Bool _diagnostics;

  public:
    //! \brief Construct with degree truncation only.
    GradedTaylorPicardIntegrator(StepMaximumError err, Order order);
    //! \brief Construct with degree and coefficient-magnitude truncation.
    GradedTaylorPicardIntegrator(StepMaximumError err, Order order, StepSweepThreshold sweep_threshold);

    //! \brief The order of the method.
    DegreeType order() const;
    /** @brief Configure or reset the integration state. */
    Void set_order(Nat m);
    //! \brief  Set the maximum error of a single step.
    ExactDouble step_maximum_error() const;
    Void set_step_maximum_error(ApproximateDouble e);
    ExactDouble error_refinement_minimum_improvement_percentage() const;
    Void set_error_refinement_minimum_improvement_percentage(ApproximateDouble e);
    //! \brief Limit error-refinement iterations; zero preserves the historical unlimited behaviour.
    Void set_maximum_error_refinement_iterations(Nat n);
    Nat maximum_error_refinement_iterations() const;
    Void set_diagnostics(Bool diagnostics);

    virtual GradedTaylorPicardIntegrator* clone() const;
    /** @brief Perform the integration operation. */
    virtual OutputStream& _write(OutputStream& os) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const;

    using SingleFlowIntegratorBase::flow_step;

  private:
    FlowStepModelType
        _flow_step(const ValidatedVectorMultivariateFunction& vector_field_or_differential_equation,
                   const ExactBoxType& state_domain,
                   const ExactIntervalType& time_domain,
                   const ExactBoxType& parameter_domain,
                   const UpperBoxType& bounding_box) const;
};

//! \ingroup DifferentialEquationSubModule
//! \brief An integrator which computes the Taylor series of the flow function with remainder term.
class TaylorSeriesIntegrator
    : public BoundedIntegratorBase {
    ExactDouble _step_maximum_error;
    Bool _has_step_maximum_error;
    Sweeper<FloatDP> _sweeper;
    DegreeType _order;

  public:
    //! \brief Constructor with a maximum permissible single-step error.
    TaylorSeriesIntegrator(StepMaximumError err, Order order);
    //! \brief Constructor with explicit accuracy-control components.
    TaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order order);
    //! \brief Constructor without a maximum single-step error.
    TaylorSeriesIntegrator(const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order order);

    //! \brief The order of the method in space and time.
    DegreeType order() const;
    Void set_order(DegreeType n);
    //! \brief Whether a maximum single-step error is configured.
    Bool has_step_maximum_error() const;
    //! \brief The maximum permissible error of a single step.
    ExactDouble step_maximum_error() const;
    //! \brief Set the maximum permissible error of a single step.
    Void set_step_maximum_error(ApproximateDouble e);
    //! \brief  Set the sweep threshold of the Taylor model.
    const Sweeper<FloatDP>& sweeper() const;
    /** @brief Configure or reset the integration state. */
    Void set_sweeper(const Sweeper<FloatDP>& sweeper);

    virtual TaylorSeriesIntegrator* clone() const;
    /** @brief Perform the integration operation. */
    virtual OutputStream& _write(OutputStream& os) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const;

    using BoundedIntegratorBase::flow_step;

  private:
};

//! \ingroup DifferentialEquationSubModule
//! \brief An integrator which computes the Taylor series of the flow function with remainder term.
class TaylorSeriesBounderIntegrator
    : public TaylorSeriesIntegrator {
  public:
    //! \brief Constructor.
    TaylorSeriesBounderIntegrator(StepMaximumError err, Order order);

    //! \brief Constructor.
    TaylorSeriesBounderIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                  Order order);

    virtual TaylorSeriesBounderIntegrator* clone() const;
    /** @brief Perform the integration operation. */
    virtual OutputStream& _write(OutputStream& os) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Suggestion<StepSizeType>& suggested_time_step) const;

    using TaylorSeriesIntegrator::flow_step;

  private:
    ExactDouble _step_maximum_error;
};

//! \brief Numerical error certification for graded Taylor series.
//! \details Both Gronwall modes require fixed orders and an autonomous equation.
//! The fallback mode tries SERIES at the same duration if the Gronwall
//! certificate is unavailable or does not meet the local error tolerance.
enum class GradedTaylorSeriesCorrection { SERIES, GRONWALL, GRONWALL_WITH_SERIES_FALLBACK };

//! \brief Construction of the polynomial proposed to the Gronwall certificate.
//! \details TAYLOR_PATCH materializes the field on the certified flow bound
//! only to generate candidate coefficients. The original field is always
//! used for the residual and Jacobian proof. PHYSICAL_AFFINE_PATCH
//! materializes the physical field before transforming its outputs; it
//! requires the autonomous original-Procedure affine hybrid path.
enum class GradedTaylorSeriesCandidate { DIRECT, TAYLOR_PATCH, PHYSICAL_AFFINE_PATCH };

//! \brief Evaluation of an autonomous affine SERIES recurrence.
//! \details ORIGINAL_PROCEDURE retains the actual original field and
//! transforms the graded differential coefficients, not a surrogate patch.
//! Supported for fixed orders. Independent of IDENTITY/QR and bounding.
enum class GradedTaylorSeriesAffineEvaluation { TRANSFORMED_FUNCTION, ORIGINAL_PROCEDURE };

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
    //! \brief The order of the method in space.
    DegreeType minimum_temporal_order() const;
    Void set_minimum_temporal_order(DegreeType m);
    //! \brief The maximum order of the method in time.
    DegreeType maximum_spacial_order() const;
    Void set_maximum_spacial_order(DegreeType n);
    //! \brief The maximum order of the method in time.
    DegreeType maximum_temporal_order() const;
    Void set_maximum_temporal_order(DegreeType m);
    //! \brief  Set the sweep threshold of the Taylor model.
    const Sweeper<FloatDP>& sweeper() const;
    /** @brief Configure or reset the integration state. */
    Void set_sweeper(const Sweeper<FloatDP>& sweeper);
    //! \brief  Set the sweep threshold of the Taylor model.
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

  protected:
    Void _validate_affine_request(const ValidatedIntegrationRequest& request) const override;
    PreconditionedFlowStep _affine_autonomous_step(
        const ValidatedVectorMultivariateFunction& field,
        const PreconditionedTaylorSeriesState& previous,
        const Suggestion<StepSizeType>& maximum_step,
        TaylorSeriesPreconditioning strategy, const ExactDouble& physical_error,
        const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const override;
    ValidatedIntegrationStep _affine_bounded_local_step(
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunction& transformed,
        const PreconditionedTaylorSeriesState& previous,
        const StepSizeType& duration, const UpperBoxType& local_bound,
        const UpperBoxType& physical_bound, const ExactDouble& physical_error,
        const StepSizeType& initial_time) const override;
};

//! \brief Result of one preconditioned graded Taylor-series step.
class PreconditionedTaylorSeriesStep {
  private:
    StepSizeType _time_step;
    ValidatedVectorMultivariateFunctionPatch _flowpipe_mapping;
    ValidatedVectorMultivariateFunctionPatch _evolved_mapping;
    PreconditionedTaylorSeriesState _final_state;

  public:
    PreconditionedTaylorSeriesStep(
        StepSizeType time_step,
        ValidatedVectorMultivariateFunctionPatch flowpipe_mapping,
        ValidatedVectorMultivariateFunctionPatch evolved_mapping,
        PreconditionedTaylorSeriesState final_state);

    const StepSizeType& time_step() const;
    const ValidatedVectorMultivariateFunctionPatch& flowpipe_mapping() const;
    const ValidatedVectorMultivariateFunctionPatch& evolved_mapping() const;
    const PreconditionedTaylorSeriesState& final_state() const;
};

//! \brief A graded Taylor-series integrator with explicit preconditioning support.
class PreconditionedGradedTaylorSeriesIntegrator
    : public GradedTaylorSeriesIntegrator {
  private:
    TaylorSeriesPreconditioning _preconditioning = TaylorSeriesPreconditioning::QR;
    Bool _diagnostics = false;
    Bool _carried_expansion_diagnostics = false;

  public:
    //! \brief Construct with QR-compatible fixed default orders.
    PreconditionedGradedTaylorSeriesIntegrator(StepMaximumError err);

    using GradedTaylorSeriesIntegrator::flow_step;
    using GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator;

    TaylorSeriesPreconditioning preconditioning() const;
    Void set_preconditioning(TaylorSeriesPreconditioning value);
    Bool diagnostics() const;
    Void set_diagnostics(Bool value);
    Bool carried_expansion_diagnostics() const;
    Void set_carried_expansion_diagnostics(Bool value);

    /** @brief Perform the integration operation. */
    virtual PreconditionedGradedTaylorSeriesIntegrator* clone() const override;
    /** @brief Perform the integration operation. */
    virtual OutputStream& _write(OutputStream& os) const override;

    //! \brief Factor a parameterised state as x(s)=c+A*y(s), retaining the
    //! complete Taylor-model dependence in y(s).
    PreconditionedTaylorSeriesState
        /** @brief Perform the integration operation. */
        precondition(const ValidatedVectorMultivariateFunctionPatch& state) const;

    //! \brief Propagate a preconditioned local initial set for one validated
    //! time step, retaining its parameter dependence.
    PreconditionedTaylorSeriesStep
        preconditioned_step(const ValidatedVectorMultivariateFunction& vector_field,
                            const PreconditionedTaylorSeriesState& state,
                            const Suggestion<StepSizeType>& suggested_time_step) const;

    //! \brief Propagate x'=f(x,t,p) or x'=f(x,p) with correlated external
    //! initial time and trajectory-constant parameter maps on the SAME
    //! original parameter domain as state. Only state coordinates are
    //! preconditioned; the maps are never rotated or resampled. Returned
    //! flowpipe arguments are [original parameters, elapsed time]. Reuse
    //! the same parameter map and advance initial_time by time_step() when
    //! continuing with final_state().
    PreconditionedTaylorSeriesStep
        preconditioned_step(const ValidatedVectorMultivariateFunction& vector_field,
                            const PreconditionedTaylorSeriesState& state,
                            const ValidatedScalarMultivariateFunctionPatch& initial_time,
                            const ValidatedVectorMultivariateFunctionPatch& constant_parameters,
                            const Suggestion<StepSizeType>& suggested_time_step) const;

    //! \brief Compute a graded Taylor flow after diagonal affine
    //! preconditioning of the state domain to the unit box.
    //!
    //! The returned model is expressed again on the original physical state
    //! domain, so it remains compatible with IntegratorInterface and existing
    //! evolvers.
    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const override;

    //! \brief Precondition state coordinates for f(x,t,p) or f(x,p),
    //! retaining the native physical model domain [x, absolute time, p].
    //! Error acceptance is measured in physical state coordinates.
    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const override;
};

//! \brief An integrator computes a approximation to the flow which is affine in space.
//! \internal This code is written to allow higher-spacial order approximations.
class AffineIntegrator
    : public BoundedIntegratorBase {
    DegreeType _spacial_order;
    DegreeType _temporal_order;

  public:
    /** @brief Construct the integration object. */
    AffineIntegrator(SpacialOrder spacial_order, TemporalOrder temporal_order);

    //! \brief The order of the method in space.
    DegreeType spacial_order() const;
    //! \brief The order of the method in time.
    DegreeType temporal_order() const;
    virtual AffineIntegrator* clone() const;
    /** @brief Perform the integration operation. */
    virtual OutputStream& _write(OutputStream& os) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const;

    using BoundedIntegratorBase::flow_step;

    //! \brief Compute the derivative of the flow of f at time zero within \a dom.
    Vector<Differential<FloatDPBounds>>
        flow_derivative(const ValidatedVectorMultivariateFunction& f,
                        const Vector<FloatDPBounds>& dom) const;
};

template<class P>
class Sweeper;

ValidatedVectorMultivariateFunctionPatch
    series_flow_step(const ValidatedVectorMultivariateFunction& f,
                     const ExactBoxType& domx,
                     const Interval<StepSizeType>& domt,
                     const ExactBoxType& doma,
                     const UpperBoxType& bndbx,
                     DegreeType deg,
                     Sweeper<FloatDP> swp);

} // namespace Ariadne

#endif /* ARIADNE_INTEGRATOR_HPP */
