/***************************************************************************
 *            integration/exponential_series_integrator.hpp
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

/** @file integration/exponential_series_integrator.hpp
 *  @brief A posteriori validated exponential integration of nonlinear equations.
 */
#ifndef ARIADNE_EXPONENTIAL_SERIES_INTEGRATOR_HPP
#define ARIADNE_EXPONENTIAL_SERIES_INTEGRATOR_HPP

#include "integration/exponential_bounder.hpp"
#include "integration/exponential_polynomial_step.hpp"
#include "integration/validated_integration_request.hpp"

namespace Ariadne {

//! \brief Construction of the higher temporal residual candidate.
enum class ExponentialResidualConstruction {
    INTERPOLATION, //!< Sample and interpolate the previous reference.
    GRADED         //!< Use the local graded flow derivative recurrence.
};

//! \brief Selection of independently constructed graded residual candidates.
enum class ExponentialGradedCandidatePolicy {
    BASELINE_AND_GRADED, //!< Try both, retaining the best certified result.
    GRADED_ONLY          //!< Skip the baseline for positive graded order.
};

//! \brief Exponential series solver with an independently certified residual.
//! \details Supports fresh autonomous and explicitly timed single-valued
//! equations with trajectory-constant parameters. Freeze the
//! state Jacobian at the initial time and state/parameter midpoint and start with the point polynomial
//! approximation of f(x0,t0,a)-L*x0 at the configured spatial order. Optionally
//! refine the candidate by interpolating the residual along the preceding
//! exponential reference at dyadic normalized times, or construct the
//! residual jet using the existing graded Taylor derivative recurrence.
//! The graded strategy constructs its higher-order candidate independently;
//! the baseline is optional and its numerical failure does not prevent
//! the graded attempt. refinement_iterations controls interpolation only. The residual order
//! controls the degree of this forcing polynomial, independently of spatial
//! degree and temporal slab degree. The optional defect_order (1..128)
//! sets the total-degree sweeper for defect evaluation; zero selects the
//! original sum of spatial and slab degrees. Reference construction is
//! unaffected. All swept terms enter validated remainders.
//! Optional compress_output (off by default) applies a separate absolute
//! coefficient sweep at tolerance/1024 to the selected certified output.
//! Each component keeps its original model if the sweep exceeds tolerance.
//! No change to the reference, defect certificate or candidate ranking.
//! Each candidate is certified separately
//! using validated per-slab defects and semigroup convolution bounds on a
//! continuous-path correction ball. The best successful candidate is retained.
//! Neither interpolation nor a formal residual jet proves correctness.
//! No Euler or ExponentialBounder state bound is required. Residual order zero
//! selects the constant-forcing baseline; the initial global interpolation
//! strategy need not resolve all fast transients.
//! The common step interface accepts fresh autonomous fixed or maximum steps
//! and fresh timed fixed steps. Timed fields use [state,absolute time,a];
//! reach patches use [x0,a,local time] and endpoints use [x0,a].
//! Ordinary continuation retains the prior endpoint map and fixed parameter
//! coordinates via compose_validated_flow_step(). Symbolic continuation is
//! an independent operation; multifunction fields are rejected.
//!
//! \par Mathematical provenance
//! The variation-of-constants construction and phi functions follow
//! M. Hochbruck and A. Ostermann, Exponential integrators, Acta Numerica
//! 19 (2010), 209-286, doi:10.1017/S0962492910000048.
//! The local candidate/remainder validation strategy is motivated by
//! X. Chen and S. Sankaranarayanan, Decomposed Reachability Analysis for
//! Nonlinear Systems, RTSS 2016, pp. 13-24, Section II-A, and X. Chen's
//! 2015 thesis, Sections 3.3.1 and 3.3.3. The exponential residual
//! interpolation and slab-wise semigroup defect bounds are adaptations,
//! not the original Chen Taylor model algorithm. The contractive
//! certification is shared via certify_contractive_correction().
//! Symbolic remainder propagation (Section III of the RTSS paper)
//! is independent of the local solver; see compose_symbolic_flow_step().
//! \see exponential_polynomial_step
class ExponentialSeriesIntegrator final : public IntegratorBase {
  public:
    explicit ExponentialSeriesIntegrator(
        StepMaximumError tolerance = StepMaximumError(1e-8),
        SpacialOrder spatial_degree = SpacialOrder(4u),
        TemporalOrder slab_degree = TemporalOrder(8u),
        SizeType maximum_patches = 4096u,
        MinimumStepSize minimum_step = DEFAULT_MINIMUM_STEP_SIZE,
        TemporalOrder residual_order = TemporalOrder(0u),
        unsigned refinement_iterations = 2u,
        ExponentialResidualConstruction residual_construction = ExponentialResidualConstruction::INTERPOLATION,
        ExponentialGradedCandidatePolicy graded_policy = ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED,
        unsigned defect_order = 0u,
        bool compress_output = false);

    //! \brief Independently certify the requested full autonomous step or throw.
    ValidatedIntegrationStep step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial,
        const StepSizeType& duration,
        const StepSizeType& initial_time = StepSizeType(0u)) const;

    //! \brief Independently certify a prescribed timed step with fixed parameters.
    //! \details Parameters remain original-domain coordinates, not dynamical states.
    ValidatedIntegrationStep step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial,
        const StepSizeType& initial_time,
        const StepSizeType& duration,
        const ExactBoxType& constant_parameters) const;

    //! \brief Common step contract; adaptive autonomous requests retry smaller dyadic steps.
    using IntegratorBase::step;

    //! \brief Copy the configured solver for polymorphic ownership.
    ExponentialSeriesIntegrator* clone() const override;
    //! \brief Write the numerical configuration.
    OutputStream& _write(OutputStream& os) const override;

  private:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override;
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                              const std::optional<Sweeper<FloatDP>>& sweeper) override;
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& limit) const override;
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override;
    //! \brief Shared single-valued solver with explicit-time metadata.
    ValidatedIntegrationStep _step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial, const StepSizeType& duration,
        const StepSizeType& initial_time, const ExactBoxType& constant_parameters,
        bool has_explicit_time) const;

    StepMaximumError _tolerance;
    SpacialOrder _spatial_degree;
    TemporalOrder _slab_degree;
    SizeType _maximum_patches;
    MinimumStepSize _minimum_step;
    TemporalOrder _residual_order;
    unsigned _refinement_iterations;
    ExponentialResidualConstruction _residual_construction;
    ExponentialGradedCandidatePolicy _graded_policy;
    unsigned _defect_order;
    bool _compress_output;
};

} // namespace Ariadne

#endif // ARIADNE_EXPONENTIAL_SERIES_INTEGRATOR_HPP
