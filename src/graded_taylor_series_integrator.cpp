/***************************************************************************
 *            graded_taylor_series_integrator.cpp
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

/** @file src/graded_taylor_series_integrator.cpp
 *  @brief Graded Taylor series integration and native Gronwall producer.
 */

#include "integration/graded_taylor_series_integrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "affine_step_profile.hpp"
#include "bounding_search_context.hpp"
#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/expansion.inl.hpp"
#include "algebra/matrix.hpp"
#include "algebra/polynomial.hpp"
#include "algebra/sweeper.hpp"
#include "algebra/vector.hpp"
#include "function/formula.hpp"
#include "function/function.hpp"
#include "function/function_model.hpp"
#include "function/function_patch.hpp"
#include "function/functional.hpp"
#include "function/scaling.hpp"
#include "function/taylor_function.hpp"
#include "function/taylor_model.hpp"
#include "series_flow_evidence.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "native_flow_chart.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"
#include "algebra/graded.hpp"
#include "function/procedure.hpp"

namespace Ariadne {

using FlowStepTaylorModelType = ValidatedVectorMultivariateTaylorFunctionModelDP;
typedef Procedure<ValidatedNumber> ValidatedProcedure;
typedef Differential<FloatDPBounds> ValidatedDifferential;
typedef Graded<ValidatedDifferential> GradedValidatedDifferential;
typedef FloatDPBounds ValidatedNumericType;

GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator(StepMaximumError err)
    : GradedTaylorSeriesIntegrator(err, ThresholdSweeper<FloatDP>(DP(), err.value() * IntegrationDetail::SERIES_SWEEP_THRESHOLD_RATIO), DEFAULT_LIPSCHITZ_TOLERANCE) {}

GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper)
    : GradedTaylorSeriesIntegrator(err, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE) {}

GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip)
    : GradedTaylorSeriesIntegrator(err, sweeper, lip, MaximumTemporalOrder(12)) {}

GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                                           MaximumTemporalOrder maxto)
    : GradedTaylorSeriesIntegrator(err, sweeper, lip, MinimumSpacialOrder(1), MinimumTemporalOrder(4), MaximumSpacialOrder(4), maxto) {
}

GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                                           MinimumSpacialOrder minso, MinimumTemporalOrder minto,
                                                           MaximumSpacialOrder maxso, MaximumTemporalOrder maxto)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(cast_exact(err.value())), _sweeper(sweeper), _minimum_spacial_order(minso), _minimum_temporal_order(minto), _maximum_spacial_order(maxso), _maximum_temporal_order(maxto) {}

DegreeType GradedTaylorSeriesIntegrator::minimum_spacial_order() const { return this->_minimum_spacial_order; }

Void GradedTaylorSeriesIntegrator::set_minimum_spacial_order(DegreeType n) { this->_minimum_spacial_order = n; }

DegreeType GradedTaylorSeriesIntegrator::minimum_temporal_order() const { return this->_minimum_temporal_order; }

Void GradedTaylorSeriesIntegrator::set_minimum_temporal_order(DegreeType m) { this->_minimum_temporal_order = m; }

DegreeType GradedTaylorSeriesIntegrator::maximum_spacial_order() const { return this->_maximum_spacial_order; }

Void GradedTaylorSeriesIntegrator::set_maximum_spacial_order(DegreeType n) { this->_maximum_spacial_order = n; }

DegreeType GradedTaylorSeriesIntegrator::maximum_temporal_order() const { return this->_maximum_temporal_order; }

Void GradedTaylorSeriesIntegrator::set_maximum_temporal_order(DegreeType m) { this->_maximum_temporal_order = m; }

const Sweeper<FloatDP>& GradedTaylorSeriesIntegrator::sweeper() const { return this->_sweeper; }

Void GradedTaylorSeriesIntegrator::set_sweeper(const Sweeper<FloatDP>& sweeper) {
    _sweeper = sweeper;
    this->_set_native_taylor_factory(_sweeper);
}

ExactDouble GradedTaylorSeriesIntegrator::step_maximum_error() const { return this->_step_maximum_error; }

Void GradedTaylorSeriesIntegrator::set_step_maximum_error(ApproximateDouble e) { _step_maximum_error = cast_exact(e); }

GradedTaylorSeriesIntegrator* GradedTaylorSeriesIntegrator::clone() const { return new GradedTaylorSeriesIntegrator(*this); }


std::optional<LocalAccuracySettings> GradedTaylorSeriesIntegrator::_local_accuracy_settings() const {
    return LocalAccuracySettings{_step_maximum_error, _sweeper};
}

Void GradedTaylorSeriesIntegrator::_apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                                                         const std::optional<Sweeper<FloatDP>>& sweeper) {
    if (tolerance) {
        _step_maximum_error = *tolerance;
    }
    if (sweeper) {
        _sweeper = *sweeper;
        this->_set_native_taylor_factory(_sweeper);
    }
}

namespace {

FlowStepTaylorModelType
    graded_series_centre_polynomial_step(
        const Vector<ValidatedProcedure>& p,
        const ExactBoxType& domx,
        const ExactIntervalType& domt,
        const Sweeper<FloatDP>& sweeper,
        DegreeType so,
        DegreeType to) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::CentreProposal);
    const IntegrationDetail::SeriesFlowChart chart{domx, domt, ExactBoxType(0u)};
    const auto centre = IntegrationDetail::graded_series_centre_derivatives(p, chart, so, to);

    // Use the centre branch for every retained coefficient, including the
    // highest temporal/spatial terms. This is intentionally a polynomial
    // proposal, not a validated flow enclosure. The Gronwall certificate
    // subsequently selects the point polynomial and checks its defect.
    return IntegrationDetail::assemble_graded_series(chart, centre, centre, sweeper, so, to);
}

// Materialization is a proposal optimization, never a proof of derivatives
// of an unknown patch remainder. A patch is constructed on the known flow
// bound; its coefficients may propose any polynomial, but the certificate
// below always receives the original field.
ValidatedVectorMultivariateFunction graded_gronwall_proposal_field(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& domain) {
    if (solver.candidate_construction() == GradedTaylorSeriesCandidate::DIRECT) {
        return field;
    }
    if (solver.candidate_construction() != GradedTaylorSeriesCandidate::TAYLOR_PATCH) {
        throw std::invalid_argument("Physical affine patch proposal requires the explicit affine hybrid kernel");
    }
    if (domain.is_empty() || !domain.is_bounded()) {
        throw FlowTimeStepException("Taylor candidate requires a finite nonempty flow bound");
    }
    const auto& factory = solver.function_factory();
    const ValidatedVectorMultivariateFunctionPatch patch =
        compose(field, factory.create_identity(domain));
    return cast_unrestricted(patch);
}

// Reproduce the legacy proposal construction order without using the
// resulting patch as the proof field. The independent certificate still
// evaluates the actual unrestricted transformed function.
template<class Raw>
ValidatedVectorMultivariateFunction graded_physical_affine_proposal_field(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& physical_field,
    const Vector<Raw>& centre, const Matrix<Raw>& A,
    const Matrix<Bounds<Raw>>& inverse_A, const ExactBoxType& domain) {
    if (domain.is_empty() || !domain.is_bounded()) {
        throw FlowTimeStepException("Affine Taylor candidate requires a finite nonempty flow bound");
    }
    const auto& factory = solver.function_factory();
    const auto n = centre.size();
    const auto y = factory.create_identity(domain);
    auto x_of_y = factory.create_zeros(n, domain);
    for (SizeType i = 0u; i != n; ++i) {
        x_of_y[i] = factory.create_constant(domain, ValidatedNumber(Bounds<Raw>(centre[i])));
        for (SizeType j = 0u; j != n; ++j) {
            x_of_y[i] = x_of_y[i] + y[j] * ValidatedNumber(Bounds<Raw>(A[i][j]));
        }
    }
    const ValidatedVectorMultivariateFunctionPatch physical_patch = compose(physical_field, x_of_y);
    auto local_patch = factory.create_zeros(n, domain);
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            local_patch[i] = local_patch[i] + physical_patch[j] * ValidatedNumber(inverse_A[i][j]);
        }
    }
    return cast_unrestricted(local_patch);
}

// Certify the EXACT retained polynomial, not a truncated differential
// composition and not the derivative of an unknown Taylor remainder.
// The true solution is covered by the caller's validated flow bound B.
// Bound J on the convex hull of B and P's range, rather than requiring
// P to be contained in the solution bound B. Every segment connecting
// the true solution and P is in this hull. The caller must supply a
// genuine field admitting validated evaluation on the hull; the legacy
// bounded Taylor-patch representation cannot be extrapolated.
// Let q_i = |e_i(0)| + h sup|P'_i-f_i(P)|, R_i = sum_j sup|J_ij|,
// L=max_i R_i, and U=exp(L*h)*max_i q_i. Gronwall bounds ||e||_inf
// by U for the entire slab. Integrating each component then bounds
// |e_i| by min(U, q_i+h*R_i*U), including errors transmitted from
// other components. All scalar bounds below are rounded upwards.
//! \brief One retained point and the global validated defect patches.
//! \details The residual is evaluated with the native optional residual
//! sweeper; its error is retained. The candidate itself stays a point.
template<class Raw>
struct GradedGronwallEvidence {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using InitialDefect = std::conditional_t<std::is_same_v<Raw, FloatDP>,
        ValidatedVectorMultivariateFunctionPatch, Model>;
    Model point;
    InitialDefect initial_defect;
    Model residual;
};

template<class Raw>
GradedGronwallEvidence<Raw> prepare_graded_gronwall_evidence(
    const ValidatedVectorMultivariateFunction& f,
    const ExactBoxType& initial, const ExactIntervalType& time,
    const ValidatedFunctionPatchFactory& factory,
    ValidatedVectorMultivariateTaylorFunctionModel<Raw> candidate,
    const Sweeper<Raw>* residual_sweeper) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using Taylor = TaylorModel<ValidatedTag, Raw>;
    const SizeType n = initial.dimension();
    for (SizeType i = 0u; i != n; ++i) {
        candidate.model(i).clobber();
    }
    const auto initial_polynomial = partial_evaluate(candidate, n, StepSizeType(time.lower_bound()));
    const auto identity = factory.create_identity(initial);
    auto initial_defect = [&]() -> typename GradedGronwallEvidence<Raw>::InitialDefect {
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            return ValidatedVectorMultivariateFunctionPatch(initial_polynomial) - identity;
        } else {
            const auto& native_identity = IntegrationDetail::native_picard_model<Model>(identity);
            if (native_identity.precision() != candidate.precision())
                throw std::invalid_argument("Native Gronwall initial defect precision mismatch");
            return initial_polynomial - native_identity;
        }
    }();
    // Keep the output point unchanged, including its retained coefficients.
    // set_properties replaces only the sweeper; it does not sweep coefficients.
    std::optional<Model> evaluation;
    if (residual_sweeper != nullptr) {
        evaluation.emplace(candidate);
        evaluation->set_properties(*residual_sweeper);
    }
    const auto& polynomial = evaluation.has_value() ? *evaluation : candidate;
    const Vector<Taylor> field_models = f(polynomial.models());
    Vector<Taylor> residuals(field_models);
    for (SizeType i = 0u; i != n; ++i) {
        residuals[i] = derivative(polynomial.get(i), n).model() - field_models[i];
    }
    auto residual = Model(polynomial.domain(), residuals);
    return {std::move(candidate), std::move(initial_defect), std::move(residual)};
}

//! \brief The original componentwise Gronwall theorem, before attachment.
//! \details The optional observation is a state subbox of the global
//! reference, not a local candidate. Both defect ranges and the hull for
//! the Jacobian cover the complete forward slab.
template<class Raw>
std::optional<std::vector<Raw>> evaluate_graded_gronwall_radii(
    const ValidatedVectorMultivariateFunction& f,
    const GradedGronwallEvidence<Raw>& evidence, const ExactBoxType& initial,
    const ExactIntervalType& time, const IntegrationDetail::ClassicalSeriesBound<Raw>& bound,
    const std::optional<ExactBoxType>& observation = std::nullopt,
    const Vector<Bounds<Raw>>* native_observation = nullptr) {
    using B = Bounds<Raw>;
    const auto precision = evidence.point.precision();
    const SizeType n = initial.dimension();
    if (observation && (observation->is_empty() || !observation->is_bounded() ||
                       !definitely(subset(*observation, initial)))) {
        throw std::invalid_argument("Invalid graded Gronwall observation");
    }
    const auto& states = observation ? *observation : initial;
    const auto tube = product(states, time);
    // The DP compatibility path retains its existing bound and range semantics.
    // MP uses the outward DP subdomain only to restrict the polynomial;
    // all subsequent enclosure and Jacobian arithmetic stays native.
    const auto jacobian_values = [&]() -> std::optional<Vector<B>> {
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            const auto exact_bound = cast_exact_box(bound);
            if (!definitely(subset(states, exact_bound))) return std::nullopt;
            const UpperBoxType polynomial_range(observation
                ? evidence.point.range(tube, BoundingMethod::Bernstein, 0u) : evidence.point.range());
            const bool contained = definitely(subset(polynomial_range, exact_bound));
            const UpperBoxType jacobian_box = contained ? bound : hull(bound, polynomial_range);
            const auto exact_jacobian_box = cast_exact_box(jacobian_box);
            if (exact_jacobian_box.is_empty() || !exact_jacobian_box.is_bounded()) return std::nullopt;
            return cast_singleton(jacobian_box);
        } else {
            if (native_observation == nullptr || native_observation->size() != n || bound.size() != n)
                throw std::invalid_argument("Missing native Gronwall observation");
            const auto polynomial_range = cast_singleton(observation
                ? evidence.point.range(tube, BoundingMethod::Bernstein, 0u) : evidence.point.range());
            const auto finite = [&](const B& x) {
                return x.precision() == precision && is_finite(x.lower_raw()) &&
                    is_finite(x.upper_raw()) && x.lower_raw() <= x.upper_raw();
            };
            Vector<B> jacobian_box(n, precision);
            for (SizeType i = 0u; i != n; ++i) {
                if (!finite(bound[i]) || !finite(polynomial_range[i]) ||
                    !finite((*native_observation)[i]) ||
                    !refines((*native_observation)[i], bound[i])) return std::nullopt;
                jacobian_box.set(i, B(min(bound[i].lower_raw(), polynomial_range[i].lower_raw()),
                                     max(bound[i].upper_raw(), polynomial_range[i].upper_raw())));
            }
            return jacobian_box;
        }
    }();
    if (!jacobian_values) return std::nullopt;
    const auto initial_ranges = observation
        ? evidence.initial_defect.range(states, BoundingMethod::Bernstein, 0u)
        : evidence.initial_defect.range();
    const auto residual_ranges = observation
        ? evidence.residual.range(tube, BoundingMethod::Bernstein, 0u) : evidence.residual.range();
    const Vector<Differential<B>> jacobian = f.differential(*jacobian_values, 1u);
    const StepSizeType h = StepSizeType(time.upper_bound()) - StepSizeType(time.lower_bound());
    const Raw H = B(h, precision).upper_raw();
    const Raw zero_bound(0u, precision);
    if (!(H > zero_bound) || !is_finite(H)) {
        return std::nullopt;
    }
    Vector<Raw> q(n, zero_bound), rows(n, zero_bound);
    Raw Q = zero_bound, L = zero_bound;
    for (SizeType i = 0u; i != n; ++i) {
        const Raw initial_error = mag(initial_ranges[i]).raw();
        const Raw residual_error = mag(residual_ranges[i]).raw();
        if (initial_error.precision() != precision || residual_error.precision() != precision)
            throw std::logic_error("Graded Gronwall defect arithmetic changed precision");
        if (!is_finite(initial_error) || !is_finite(residual_error)) return std::nullopt;
        q[i] = add(up, initial_error, mul(up, H, residual_error));
        for (SizeType j = 0u; j != n; ++j) {
            const auto entry = jacobian[i].gradient()[j];
            const Raw magnitude = mag(entry).raw();
            if (magnitude.precision() != precision)
                throw std::logic_error("Graded Gronwall Jacobian arithmetic changed precision");
            if (!is_finite(magnitude)) return std::nullopt;
            rows[i] = add(up, rows[i], magnitude);
        }
        if (!is_finite(q[i]) || !is_finite(rows[i])) {
            return std::nullopt;
        }
        Q = max(Q, q[i]);
        L = max(L, rows[i]);
    }
    const Raw U = mul(up, exp(up, mul(up, L, H)), Q);
    if (!is_finite(U)) {
        return std::nullopt;
    }
    std::vector<Raw> radii;
    radii.reserve(n);
    for (SizeType i = 0u; i != n; ++i) {
        const Raw radius = min(U, add(up, q[i], mul(up, mul(up, H, rows[i]), U)));
        radii.push_back(radius);
    }
    return radii;
}

std::optional<FlowStepTaylorModelType> certify_graded_gronwall_candidate(
    const ValidatedVectorMultivariateFunction& f,
    const ExactBoxType& initial, const ExactIntervalType& time,
    const UpperBoxType& bound, const ValidatedFunctionPatchFactory& factory,
    FlowStepTaylorModelType candidate, const Sweeper<FloatDP>* residual_sweeper = nullptr) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::GronwallCertificate);
    const SizeType n = initial.dimension();
    if (n == 0u || f.argument_size() != n || f.result_size() != n ||
        bound.dimension() != n || candidate.argument_size() != n + 1u ||
        !definitely(subset(initial, cast_exact_box(bound)))) {
        return std::nullopt;
    }
    // Preserve the early rejection before attempting residual evaluation
    // on a nonfinite point in the historical globally bounded path.
    for (SizeType i = 0u; i != n; ++i) candidate.model(i).clobber();
    const UpperBoxType polynomial_range(candidate.range());
    const auto jacobian_box = cast_exact_box(hull(bound, polynomial_range));
    if (jacobian_box.is_empty() || !jacobian_box.is_bounded()) return std::nullopt;
    auto evidence = prepare_graded_gronwall_evidence<FloatDP>(f, initial, time, factory,
        std::move(candidate), residual_sweeper);
    const auto radii = evaluate_graded_gronwall_radii<FloatDP>(f, evidence, initial, time, bound);
    if (!radii) return std::nullopt;
    for (SizeType i = 0u; i != n; ++i) {
        evidence.point.model(i).set_error(Error<FloatDP>((*radii)[i]));
    }
    return std::move(evidence.point);
}

std::optional<FlowStepTaylorModelType> try_graded_gronwall_step(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const ExactIntervalType& time, const UpperBoxType& bound,
    const PreconditionedState* previous = nullptr,
    const ValidatedVectorMultivariateFunction* physical_field = nullptr) {
    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    IntegrationDetail::AffineProfileTimer preparation(IntegrationDetail::AffineProfileStage::ProposalPreparation);
    const auto proposal_field = [&] {
        if (solver.candidate_construction() == GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH) {
            if (previous == nullptr || physical_field == nullptr) {
                throw std::invalid_argument("Physical affine patch proposal requires an affine frame and physical field");
            }
            return graded_physical_affine_proposal_field(solver, *physical_field,
                previous->centre(), previous->linear_map(), inverse(previous->linear_map()), cast_exact_box(bound));
        }
        return graded_gronwall_proposal_field(solver, field, cast_exact_box(bound));
    }();
    const Vector<ValidatedProcedure> procedure(proposal_field);
    preparation.stop();
    auto recurrence = graded_series_centre_polynomial_step(
        procedure, initial, time, solver.sweeper(), solver.minimum_spacial_order(),
        solver.minimum_temporal_order());
    const auto residual_degree = solver.gronwall_residual_evaluation_degree();
    std::optional<Sweeper<FloatDP>> residual_sweeper;
    if (residual_degree != 0u) {
        residual_sweeper.emplace(GradedSweeper<FloatDP>(dp, residual_degree));
    }
    auto candidate = certify_graded_gronwall_candidate(field, initial, time, bound,
                                                       solver.function_factory(), std::move(recurrence),
                                                       residual_sweeper.has_value() ? &*residual_sweeper : nullptr);
    if (!candidate.has_value()) {
        record_affine_profile_event(AffineProfileEvent::GronwallUncertified);
        return std::nullopt;
    }
    if (!definitely(candidate->error() <= solver.step_maximum_error())) {
        record_affine_profile_event(AffineProfileEvent::GronwallLocalRejected);
        return std::nullopt;
    }
    record_affine_profile_event(AffineProfileEvent::GronwallLocalAccepted);
    return candidate;
}

} // namespace

namespace {

FlowStepTaylorModelType
    graded_series_flow_step_affine_procedure(
        const Vector<ValidatedProcedure>& physical_p,
        const Vector<FloatDP>& centre,
        const Matrix<FloatDP>& A,
        const Matrix<FloatDPBounds>& inverse_A,
        const ExactBoxType& domy,
        const ExactIntervalType& domt,
        const ExactBoxType& doma,
        const UpperBoxType& bndy,
        const UpperBoxType& physical_bounding_box,
        const Sweeper<FloatDP>& sweeper,
        DegreeType so,
        DegreeType to) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::SeriesRecurrence);
    const IntegrationDetail::SeriesFlowChart chart{domy, domt, doma};
    const auto centre_derivatives = IntegrationDetail::graded_affine_series_centre_derivatives(
        physical_p, chart, centre, A, inverse_A, so, to);
    const auto range_derivatives = IntegrationDetail::graded_affine_series_range_derivatives(
        physical_p, chart, centre, A, inverse_A, bndy, physical_bounding_box, so, to);
    return IntegrationDetail::assemble_graded_series(
        chart, centre_derivatives, range_derivatives, sweeper, so, to);
}

} // namespace

// Flow step using graded differential with fixed degree
FlowStepTaylorModelType
    graded_series_flow_step(const Vector<ValidatedProcedure>& f,
                            const ExactBoxType& domx, const ExactIntervalType& domt, const ExactBoxType& doma, const UpperBoxType& bndx,
                            const Sweeper<FloatDP>& sweeper, DegreeType so, DegreeType to) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::SeriesRecurrence);
    LOGGING_SCOPE_CREATE;
    LOGGING_PRINTLN_AT(1, "f=" << f);
    LOGGING_PRINTLN_AT(1, "domx=" << domx << ", domt=" << domt << ", doma=" << doma << ", bndx=" << bndx);
    LOGGING_PRINTLN_AT(1, "sweeper=" << sweeper << ", so=" << so << ", to=" << to);

    ARIADNE_PRECONDITION(f.result_size() == domx.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == domx.dimension() + doma.dimension() || f.argument_size() == domx.dimension() + 1u + doma.dimension());
    ARIADNE_PRECONDITION(bndx.dimension() == domx.dimension());

    const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
    const auto centre = IntegrationDetail::graded_series_centre_derivatives(f, chart, so, to);
    const auto ranges = IntegrationDetail::graded_series_range_derivatives(f, chart, bndx, so, to);
    FlowStepTaylorModelType tphi = IntegrationDetail::assemble_graded_series(chart, centre, ranges, sweeper, so, to);
    LOGGING_PRINTLN("phi=" << tphi);

    return tphi;
}

namespace {

const ExactDouble TRY_SPACIAL_ORDER_INCREASE_FACTOR = 4;

//! \brief Native graded order transition, independent of acceptance or splitting.
bool advance_graded_series_order(DegreeType& so, DegreeType& to,
                                 DegreeType init_to, DegreeType max_so, DegreeType max_to,
                                 bool insufficient_temporal_improvement) {
    if (so >= max_so && to >= max_to) return false;
    if (so < max_so && (to >= max_to || insufficient_temporal_improvement)) {
        ++so;
        to = init_to;
    } else {
        ++to;
    }
    return true;
}

template<class NativeError>
bool insufficient_graded_series_improvement(const NativeError& current, const NativeError& previous) {
    return (current * NativeError(TRY_SPACIAL_ORDER_INCREASE_FACTOR, current.raw().precision())).raw() > previous.raw();
}

} // namespace

// Flow step using graded differential with varying degree and specified maximum error
FlowStepModelType
    graded_series_flow_step(const Vector<ValidatedProcedure>& f,
                            const ExactBoxType& domx, const ExactIntervalType& domt, const ExactBoxType& doma, const UpperBoxType& bndx,
                            ExactDouble max_err, const Sweeper<FloatDP>& sweeper, DegreeType init_so, DegreeType init_to, DegreeType max_so, DegreeType max_to) {
    LOGGING_SCOPE_CREATE;
    LOGGING_PRINTLN_AT(1, "f=" << f);
    LOGGING_PRINTLN_AT(1, "domx=" << domx << ", domt=" << domt << ", doma=" << doma << ", bndx=" << bndx);
    LOGGING_PRINTLN_AT(1, "max_err=" << max_err << ", sweeper=" << sweeper << ", " << "init_so=" << init_so << ", init_to=" << init_to << ", max_so=" << max_so << ", max_to=" << max_to);

    DegreeType so = init_so;
    DegreeType to = init_to;

    FlowStepTaylorModelType phi = graded_series_flow_step(f, domx, domt, doma, bndx, sweeper, so, to);

    LOGGING_PRINTLN_AT(1, "phi=" << phi);
    SizeType nnz = 0;
    for (SizeType i = 0; i != phi.size(); ++i) {
        nnz += phi.model(i).number_of_nonzeros();
    }
    LOGGING_PRINTLN_AT(1, "so=" << so << " to=" << to << " nnz=" << nnz << " err=" << phi.error());

    const FloatDPError two(2u, dp);
    FloatDPError old_error = phi.error() * FloatDPError(TRY_SPACIAL_ORDER_INCREASE_FACTOR, dp) * two;

    while (phi.error().raw() > max_err && (so < max_so || to < max_to)) {
        // Compare the current error with the error obtained at the previous
        // order.  The old code overwrote old_error immediately before this
        // comparison, making the spatial-order branch unconditionally true
        // for every positive error.
        const bool insufficient_temporal_improvement =
            insufficient_graded_series_improvement(phi.error(), old_error);
        (void)advance_graded_series_order(so, to, init_to, max_so, max_to,
            insufficient_temporal_improvement);

        old_error = phi.error();
        phi = graded_series_flow_step(f, domx, domt, doma, bndx, sweeper, so, to);

        LOGGING_PRINTLN_AT(2, "so=" << so << " to=" << to << " err=" << phi.error());
    }
    LOGGING_PRINTLN("phi=" << phi);
    return static_cast<ValidatedVectorMultivariateFunctionPatch>(phi);
}

FlowStepModelType
    graded_series_flow_step(const ValidatedVectorMultivariateFunction& f,
                            const ExactBoxType& domx, const Interval<StepSizeType>& domt, const ExactBoxType& doma, const UpperBoxType& bndx,
                            ExactDouble max_err, const Sweeper<FloatDP>& sweeper, DegreeType init_so, DegreeType init_to, DegreeType max_so, DegreeType max_to) {
    Vector<ValidatedProcedure> p(f);
    ExactIntervalType idomt(domt);

    return graded_series_flow_step(p, domx, idomt, doma, bndx, max_err, sweeper, init_so, init_to, max_so, max_to);
}

namespace {



//! \brief Gronwall trial with its own flow-bound and residual evidence.
template<class Raw>
struct GradedGronwallStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    GradedGronwallEvidence<Raw> evidence;
    std::optional<IntegrationDetail::ClassicalSeriesBound<Raw>> global_bound;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief A complete proposal uses exactly one native numerical theorem.
//! \details The common driver sees neither the proof tag nor the fallback.
template<class Raw>
struct GradedGronwallOrSeriesCandidate {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    std::variant<GradedGronwallStepCandidate<Raw>, IntegrationDetail::TypedGradedSeriesStepCandidate<Raw>> native;
    const Model& point() const {
        return std::visit([](const auto& value) -> const Model& {
            if constexpr (std::is_same_v<std::decay_t<decltype(value)>, GradedGronwallStepCandidate<Raw>>)
                return value.evidence.point;
            else
                return value.point;
        }, native);
    }
    const StepSizeType& time_step() const {
        return std::visit([](const auto& value) -> const StepSizeType& { return value.time_step(); }, native);
    }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const {
        return std::visit([](const auto& value) -> const ValidatedVectorMultivariateFunctionPatch& {
            return value.splitting_map();
        }, native);
    }
};


//! \brief Native Gronwall solution bound and its componentwise correction.
template<class Raw>
struct GradedGronwallLeafEvidence {
    IntegrationDetail::ClassicalSeriesBound<Raw> solution_bound;
    std::vector<Raw> radii;
};

//! \brief One selected correction proof, kept distinct until assembly.
template<class Raw>
struct GradedGronwallOrSeriesLeafEvidence {
    std::variant<GradedGronwallLeafEvidence<Raw>, IntegrationDetail::TypedClassicalSeriesLeafEvidence<Raw>> native;
    const std::vector<Raw>& radii() const {
        return std::visit([](const auto& value) -> const std::vector<Raw>& { return value.radii; }, native);
    }
};


} // namespace


namespace {

template<class Raw>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_direct_graded_series_producer(
    const GradedTaylorSeriesIntegrator& solver, const Raw& limit) {
    using namespace IntegrationDetail;
    const DegreeType min_so = solver.minimum_spacial_order(), min_to = solver.minimum_temporal_order();
    const DegreeType max_so = solver.maximum_spacial_order(), max_to = solver.maximum_temporal_order();
    if (min_so == 0u || min_to == 0u || min_so > max_so || min_to > max_to)
        throw std::invalid_argument("Invalid graded SERIES order range");
    const bool original = solver.affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE;
    if (original && (min_so != max_so || min_to != max_to))
        throw std::invalid_argument("Original affine Procedure requires fixed SERIES orders");
    const SizeType spatial_count = SizeType(max_so) - SizeType(min_so) + 1u;
    const SizeType temporal_count = SizeType(max_to) - SizeType(min_to) + 1u;
    if (spatial_count > std::numeric_limits<SizeType>::max() / temporal_count)
        throw std::invalid_argument("Graded SERIES order range is too large");
    const SizeType candidate_count = spatial_count * temporal_count;
    // This state belongs to this producer, not the integrator or its clone.
    // The common driver invokes another slot only after rejection, and
    // resets its feedback at each new duration.
    auto prepare = [&solver, limit, min_so, min_to, max_so, max_to, candidate_count, original,
                    so = min_so, to = min_to, exhausted = false,
                    old_error = std::optional<Error<Raw>>{},
                    current_error = std::optional<Error<Raw>>{}](
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType proposal_index, const std::optional<TypedNativeProposalFeedback<Raw>>& previous) mutable
        -> std::optional<TypedGradedSeriesStepCandidate<Raw>> {
        if (original != static_cast<bool>(chart.native_affine<Raw>()))
            throw std::invalid_argument("Original affine Procedure requires prepared affine provenance");
        if (proposal_index == 0u) {
            if (previous) throw std::logic_error("Unexpected prior graded SERIES proposal");
            so = min_so;
            to = min_to;
            exhausted = false;
            old_error.reset();
            current_error.reset();
        } else {
            if (!previous) throw std::logic_error("Missing rejected graded SERIES proposal");
            if (exhausted) return std::nullopt;
            if (!previous->generated) current_error.reset();
            // Compare the same native metric as legacy graded SERIES.
            // If no global metric exists, do not infer a finite error from
            // an inconclusive proof. Try the temporal increment first.
            const bool insufficient = old_error && current_error &&
                insufficient_graded_series_improvement(*current_error, *old_error);
            if (!advance_graded_series_order(so, to, min_to, max_so, max_to, insufficient)) {
                exhausted = true;
                return std::nullopt;
            }
            old_error = current_error;
            current_error.reset();
        }
        const auto sweeper = [&]() -> Sweeper<Raw> {
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                return solver.sweeper();
            } else {
                using NativePatch = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
                const auto projection = solver.function_factory().create_projection(chart.initial, range(0u, chart.initial.dimension()));
                const auto& native = native_picard_model<NativePatch>(projection);
                if (native.precision() != limit.precision())
                    throw std::invalid_argument("Native graded SERIES factory and tolerance precision differ");
                return native.properties();
            }
        }();
        auto candidate = prepare_graded_series_candidate(solver.bounder(), field, mapping, chart,
            so, to, sweeper, candidate_count > 1u);
        current_error = candidate.native_order_error;
        return candidate;
    };
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        const auto evaluate = [&solver](const GradedSeriesStepCandidate& candidate, const ExactBoxType& leaf,
            const ExactBoxType* observed_parameters) {
            return evaluate_graded_series_leaf(solver.bounder(), candidate, leaf, observed_parameters);
        };
        return make_ordinary_additive_producer<GradedSeriesStepCandidate, ClassicalSeriesLeafEvidence>(limit,
            std::move(prepare), evaluate, candidate_count, false, true);
    } else {
        using NativePatch = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        const auto evaluate = [&solver](const TypedGradedSeriesStepCandidate<Raw>& candidate,
            const typename NativePatch::RangeType& states, const typename NativePatch::RangeType& parameters) {
            return evaluate_graded_series_leaf(solver.bounder(), candidate, states, parameters);
        };
        return make_ordinary_additive_producer<TypedGradedSeriesStepCandidate<Raw>,
            TypedClassicalSeriesLeafEvidence<Raw>, Raw>(limit, std::move(prepare), evaluate,
                candidate_count, false, true, &solver.function_factory());
    }
}

template<class Raw>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_graded_gronwall_producer(
    const GradedTaylorSeriesIntegrator& solver, const Raw& limit) {
    using namespace IntegrationDetail;
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using B = Bounds<Raw>;
    using Candidate = GradedGronwallOrSeriesCandidate<Raw>;
    using Proof = GradedGronwallOrSeriesLeafEvidence<Raw>;
    using Bound = ClassicalSeriesBound<Raw>;
    const auto precision = limit.precision();
    const auto bound_for = [&solver, precision](const ValidatedVectorMultivariateFunction& field,
        const SeriesFlowChart& chart, const auto& observation) -> std::optional<Bound> {
        (void)precision; // Used by the MP specialization.
        if constexpr (std::is_same_v<Raw, FloatDP>)
            return try_native_solution_bound(solver.bounder(), field, chart, observation);
        else
            return try_native_solution_bound(solver.bounder(), field, chart, observation,
                Vector<B>(0u, precision), precision);
    };
    const auto root_observation = [precision](const ExactBoxType& chart) {
        (void)precision;
        if constexpr (std::is_same_v<Raw, FloatDP>) return chart;
        else {
            Vector<B> values(chart.dimension(), precision);
            for (SizeType i = 0u; i != chart.dimension(); ++i)
                values.set(i, B(Dyadic(chart[i].lower_bound()), Dyadic(chart[i].upper_bound()), precision));
            return values;
        }
    };
    const auto sweeper_for = [&solver, precision](const ExactBoxType& chart) -> Sweeper<Raw> {
        (void)precision;
        (void)chart;
        if constexpr (std::is_same_v<Raw, FloatDP>) return solver.sweeper();
        else {
            const auto projection = solver.function_factory().create_identity(chart);
            const auto& native = native_picard_model<Model>(projection);
            if (native.precision() != precision)
                throw std::invalid_argument("Native Gronwall factory and tolerance precision differ");
            return native.properties();
        }
    };
    const auto materialization_domain = [precision](const Bound& box) -> ExactBoxType {
        (void)precision;
        if constexpr (std::is_same_v<Raw, FloatDP>) return cast_exact_box(box);
        else {
            // Conversion is exclusively for the required DP function domain.
            using Range = typename Model::RangeType;
            using Interval = typename Range::IntervalType;
            Range range_box(box.size(), Interval(0, 0, precision));
            for (SizeType i = 0u; i != box.size(); ++i)
                range_box[i] = make_interval(box[i]);
            return outward_function_chart(range_box, precision);
        }
    };
    const bool original = solver.affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE;
    const bool physical_patch = solver.candidate_construction() == GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH;
    const bool hybrid = solver.correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK;
    if (solver.minimum_spacial_order() == 0u || solver.minimum_temporal_order() == 0u ||
        solver.minimum_spacial_order() != solver.maximum_spacial_order() ||
        solver.minimum_temporal_order() != solver.maximum_temporal_order() ||
        (solver.candidate_construction() != GradedTaylorSeriesCandidate::DIRECT &&
         solver.candidate_construction() != GradedTaylorSeriesCandidate::TAYLOR_PATCH && !physical_patch) ||
        (original && !hybrid) || (physical_patch && !original)) {
        throw std::invalid_argument("Graded Gronwall producer requires fixed orders and a supported proposal construction");
    }
    const SizeType slots = solver.correction() == GradedTaylorSeriesCorrection::GRONWALL ? 1u : 2u;
    const auto prepare = [&solver, original, physical_patch, precision, bound_for, root_observation, sweeper_for, materialization_domain](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType proposal_index, const std::optional<TypedNativeProposalFeedback<Raw>>&)
        -> std::optional<Candidate> {
        if (original != static_cast<bool>(chart.native_affine<Raw>()))
            throw std::invalid_argument("Original affine Procedure requires prepared affine provenance");
        // The existing native Gronwall theorem supports autonomous
        // equations with fixed orders only, including supplied tubes.
        if (chart.parameters.dimension() != 0u ||
            field.argument_size() != chart.initial.dimension() ||
            field.result_size() != chart.initial.dimension())
            throw std::invalid_argument("Graded Gronwall correction requires an autonomous equation");
        if (proposal_index == 1u) {
            return Candidate{prepare_graded_series_candidate(
                solver.bounder(), field, mapping, chart, solver.minimum_spacial_order(),
                solver.minimum_temporal_order(), sweeper_for(chart.initial))};
        }
        const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
        auto global_bound = bound_for(field, chart, root_observation(chart.initial));
        // DIRECT needs no global solution bound to generate its point.
        // Both patch constructions need one global materialization domain. Use the
        // prescribed admissible tube when present, as in flow_step;
        // otherwise use the native global bound. A supplied domain is
        // proposal data only until continuation has been proved.
        const auto proposal_field = [&]() -> std::optional<ValidatedVectorMultivariateFunction> {
            if (solver.candidate_construction() == GradedTaylorSeriesCandidate::DIRECT)
                return field;
            const auto supplied = [&]() -> std::optional<Bound> {
                if constexpr (std::is_same_v<Raw, FloatDP>) return chart.supplied_bound;
                else return native_mp_supplied_flow_tube(chart, precision);
            }();
            const auto& proposal_bound = supplied ? supplied : global_bound;
            if (!proposal_bound) return std::nullopt;
            const auto domain = materialization_domain(*proposal_bound);
            if (!definitely(subset(chart.initial, domain))) return std::nullopt;
            if (physical_patch) {
                const auto& affine = *chart.native_affine<Raw>();
                return graded_physical_affine_proposal_field(solver, affine.physical_field,
                    affine.centre, affine.linear_map, affine.inverse_map, domain);
            }
            return graded_gronwall_proposal_field(solver, field, domain);
        }();
        if (!proposal_field) return std::nullopt;
        const Vector<ValidatedProcedure> procedure(*proposal_field);
        const auto sweeper = sweeper_for(chart.initial);
        auto recurrence = [&]() -> Model {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return graded_series_centre_polynomial_step(procedure, chart.initial, chart.time,
                    sweeper, solver.minimum_spacial_order(), solver.minimum_temporal_order());
            else
                return graded_series_centre_polynomial(procedure, chart, sweeper,
                    solver.minimum_spacial_order(), solver.minimum_temporal_order());
        }();
        std::optional<Sweeper<Raw>> residual_sweeper;
        if (solver.gronwall_residual_evaluation_degree() != 0u)
            residual_sweeper.emplace(GradedSweeper<Raw>(precision, solver.gronwall_residual_evaluation_degree()));
        auto evidence = prepare_graded_gronwall_evidence<Raw>(field, chart.initial, chart.time,
            solver.function_factory(), std::move(recurrence),
            residual_sweeper ? &*residual_sweeper : nullptr);
        return Candidate{GradedGronwallStepCandidate<Raw>{
            duration, field, mapping, chart, std::move(evidence), std::move(global_bound)}};
    };
    const auto evaluate = [&solver, precision, bound_for, root_observation](
        const Candidate& candidate, const auto& leaf_or_states, const auto* parameters_ptr) -> std::optional<Proof> {
        (void)precision;
        (void)root_observation;
        return std::visit([&](const auto& native) -> std::optional<Proof> {
            if constexpr (std::is_same_v<std::decay_t<decltype(native)>, TypedGradedSeriesStepCandidate<Raw>>) {
                auto proof = [&]() {
                    if constexpr (std::is_same_v<Raw, FloatDP>)
                        return evaluate_graded_series_leaf(solver.bounder(), native, leaf_or_states);
                    else
                        return evaluate_graded_series_leaf(solver.bounder(), native, leaf_or_states, *parameters_ptr);
                }();
                if (!proof) return std::nullopt;
                return Proof{std::move(*proof)};
            } else {
                const auto& chart = native.reference_chart;
                const auto observation = [&]() {
                    if constexpr (std::is_same_v<Raw, FloatDP>)
                        return carried_argument_observation(native.mapping, native.mapping.domain(), leaf_or_states);
                    else
                        return enclosing_function_chart(leaf_or_states, chart.initial, precision);
                }();
                if (!definitely(subset(observation, chart.initial)))
                    throw std::invalid_argument("Graded Gronwall observation outside the reference chart");
                const auto native_states = [&]() {
                    if constexpr (std::is_same_v<Raw, FloatDP>) return observation;
                    else return cast_singleton(leaf_or_states);
                }();
                const auto same_root = [&]() {
                    if constexpr (std::is_same_v<Raw, FloatDP>) return definitely(observation == chart.initial);
                    else {
                        const auto root = root_observation(chart.initial);
                        for (SizeType i = 0u; i != root.size(); ++i)
                            if (native_states[i].lower_raw() != root[i].lower_raw() ||
                                native_states[i].upper_raw() != root[i].upper_raw()) return false;
                        return true;
                    }
                }();
                auto bound = same_root ? native.global_bound : bound_for(native.field, chart, native_states);
                if (!bound) return std::nullopt;
                auto radii = [&]() {
                    if constexpr (std::is_same_v<Raw, FloatDP>)
                        return evaluate_graded_gronwall_radii<Raw>(native.field, native.evidence,
                            chart.initial, chart.time, *bound, observation);
                    else
                        return evaluate_graded_gronwall_radii<Raw>(native.field, native.evidence,
                            chart.initial, chart.time, *bound, observation, &native_states);
                }();
                if (!radii) return std::nullopt;
                return Proof{GradedGronwallLeafEvidence<Raw>{std::move(*bound), std::move(*radii)}};
            }
        }, candidate.native);
    };
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        const auto certify = [evaluate](const Candidate& candidate, const ExactBoxType& leaf) {
            return evaluate(candidate, leaf, static_cast<const ExactBoxType*>(nullptr));
        };
        return make_ordinary_additive_producer<Candidate, Proof, Raw>(limit,
            prepare, certify, slots, false, true);
    } else {
        const auto certify = [evaluate](const Candidate& candidate, const typename Model::RangeType& states,
            const typename Model::RangeType& parameters) {
            return evaluate(candidate, states, &parameters);
        };
        return make_ordinary_additive_producer<Candidate, Proof, Raw>(limit,
            prepare, certify, slots, false, true, &solver.function_factory());
    }
}

} // namespace

std::unique_ptr<IntegrationDetail::NumericalProducer> GradedTaylorSeriesIntegrator::_numerical_producer() const {
    const FloatDP limit(this->step_maximum_error(), dp);
    if (this->correction() == GradedTaylorSeriesCorrection::GRONWALL ||
        this->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK)
        return make_graded_gronwall_producer(*this, limit);
    if (this->correction() != GradedTaylorSeriesCorrection::SERIES ||
        this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT)
        throw std::invalid_argument("Graded SERIES producer currently requires direct SERIES correction");
    return make_direct_graded_series_producer(*this, limit);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
GradedTaylorSeriesIntegrator::_mp_numerical_producer(const FloatMP& native_limit) const {
    if (!is_finite(native_limit) || !(native_limit > FloatMP(0u, native_limit.precision())))
        throw std::invalid_argument("Native graded SERIES requires a finite positive tolerance");
    if (this->correction() == GradedTaylorSeriesCorrection::GRONWALL ||
        this->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK)
        return make_graded_gronwall_producer(*this, native_limit);
    if (this->correction() != GradedTaylorSeriesCorrection::SERIES ||
        this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT)
        throw std::invalid_argument("Native graded SERIES requires direct candidate construction");
    return make_direct_graded_series_producer(*this, native_limit);
}

FlowStepModelType
    GradedTaylorSeriesIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx, const StepSizeType& h, const UpperBoxType& bndx) const {
    Interval<StepSizeType> domt(0, h);
    ExactBoxType doma;

    return this->flow_step(f, domx, domt, doma, bndx);
}

FlowStepModelType
    GradedTaylorSeriesIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx, const Interval<StepSizeType>& rngt, const ExactBoxType& doma, const UpperBoxType& bndx) const {
    ExactIntervalType domt(rngt);
    ExactDouble max_err = this->step_maximum_error();

    DegreeType init_so = this->minimum_spacial_order();
    DegreeType init_to = this->minimum_temporal_order();
    DegreeType max_so = this->maximum_spacial_order();
    DegreeType max_to = this->maximum_temporal_order();

    if (this->correction() != GradedTaylorSeriesCorrection::SERIES) {
        if (f.argument_size() != domx.dimension() || f.result_size() != domx.dimension() ||
            doma.dimension() != 0u || bndx.dimension() != domx.dimension() ||
            init_so != max_so || init_to != max_to) {
            throw std::invalid_argument("Graded Gronwall correction requires fixed orders and an autonomous equation");
        }
        if (!(rngt.upper_bound() > rngt.lower_bound())) {
            throw std::invalid_argument("Graded Gronwall correction requires a positive duration");
        }
        const auto candidate = try_graded_gronwall_step(*this, f, domx, domt, bndx);
        if (candidate.has_value()) {
            return FlowStepModelType(*candidate);
        }
        if (this->correction() == GradedTaylorSeriesCorrection::GRONWALL) {
            throw FlowTimeStepException("Graded Gronwall candidate did not meet the validated bound and error tolerance");
        }
        // Fall through at the same duration to the ordinary SERIES proof
        // using the original function, not the materialized proposal.
    } else if (this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT) {
        throw std::invalid_argument("Taylor-patch candidate construction requires Gronwall correction");
    }
    FlowStepModelType tphi = Ariadne::graded_series_flow_step(f, domx, rngt, doma, bndx,
                                                              max_err, this->sweeper(), init_so, init_to, max_so, max_to);

    if (possibly(tphi.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException, "GradedTaylorSeriesIntegrator::flow_step",
                      "Integration of " << f << " over " << domx << " for time interval " << domt << " has error " << tphi.errors() << " using spacial order " << max_so << " and temporal order " << max_to << ", which exceeds maximum single-step error " << max_err)
    }

    return tphi;
}

Void GradedTaylorSeriesIntegrator::_validate_affine_request(const ValidatedIntegrationRequest& request) const {
    IntegratorBase::_validate_affine_request(request);
    if (this->candidate_construction() == GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH &&
        (this->correction() != GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK ||
         this->affine_evaluation() != GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE)) {
        throw std::invalid_argument("Physical affine patch proposal requires original-Procedure affine Gronwall with SERIES fallback");
    }
    if (this->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE &&
        (request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
         request.has_external_conditioning() ||
         (request.has_explicit_time() && this->correction() != GradedTaylorSeriesCorrection::SERIES) ||
         (this->correction() != GradedTaylorSeriesCorrection::SERIES &&
          this->correction() != GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK) ||
         (this->correction() == GradedTaylorSeriesCorrection::SERIES &&
          this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT) ||
         this->minimum_spacial_order() != this->maximum_spacial_order() ||
         this->minimum_temporal_order() != this->maximum_temporal_order())) {
        throw std::invalid_argument("Original affine Procedure evaluation requires fixed-order direct SERIES or autonomous Gronwall with SERIES fallback");
    }
}

PreconditionedFlowStep GradedTaylorSeriesIntegrator::_affine_autonomous_step(
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy, const ExactDouble& physical_error,
    const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const {
    if (this->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE) {
        return this->_explicit_affine_autonomous_step(field, previous, maximum_step,
                                                      strategy, physical_error, initial_time, minimum_step);
    }
    return IntegratorBase::_affine_autonomous_step(field, previous, maximum_step,
                                                   strategy, physical_error, initial_time, minimum_step);
}

ValidatedIntegrationStep GradedTaylorSeriesIntegrator::_affine_bounded_local_step(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunction& transformed,
    const PreconditionedState& previous,
    const StepSizeType& duration, const UpperBoxType& local_bound,
    const UpperBoxType& physical_bound, const ExactDouble& physical_error,
    const StepSizeType& initial_time) const {
    if (this->affine_evaluation() != GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE) {
        return IntegratorBase::_affine_bounded_local_step(field, transformed, previous,
                                                          duration, local_bound, physical_bound, physical_error, initial_time);
    }
    const ExactIntervalType time(0u, duration);
    if (this->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK) {
        const auto candidate = try_graded_gronwall_step(*this, transformed,
                                                        previous.local_domain(), time, local_bound, &previous, &field);
        if (candidate.has_value()) {
            return validated_integration_step(FlowStepModelType(*candidate),
                                              Interval<StepSizeType>(StepSizeType(0u), duration), initial_time,
                                              std::nullopt, false, ExactBoxType(0u));
        }
    }
    return this->original_affine_series_step(field, previous, duration, local_bound,
                                             physical_bound, initial_time, false, ExactBoxType(0u));
}

ValidatedIntegrationStep GradedTaylorSeriesIntegrator::original_affine_series_step(
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const StepSizeType& duration, const UpperBoxType& local_bound,
    const UpperBoxType& physical_bound, const StepSizeType& initial_time,
    bool explicit_time, const ExactBoxType& parameters) const {
    const SizeType n = previous.local_domain().dimension();
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (explicit_time ? 1u + parameters.dimension() : 0u) ||
        (!explicit_time && parameters.dimension() != 0u) ||
        local_bound.dimension() != n || physical_bound.dimension() != n ||
        this->minimum_spacial_order() != this->maximum_spacial_order() ||
        this->minimum_temporal_order() != this->maximum_temporal_order()) {
        throw std::invalid_argument("Invalid original affine Procedure SERIES chart");
    }
    if (!(duration > StepSizeType(0u)) ||
        !definitely(subset(previous.local_domain(), cast_exact_box(local_bound)))) {
        throw FlowBoundsException("Invalid original affine Procedure SERIES duration or local bound");
    }
    const StepSizeType first = explicit_time ? initial_time : StepSizeType(0u);
    const Interval<StepSizeType> time_domain(first, first + duration);
    const ExactIntervalType time(time_domain);
    IntegrationDetail::AffineProfileTimer preparation(IntegrationDetail::AffineProfileStage::ProcedurePreparation);
    const auto inverse_A = inverse(previous.linear_map());
    const Vector<ValidatedProcedure> physical_procedure(field);
    preparation.stop();
    const auto model = graded_series_flow_step_affine_procedure(
        physical_procedure, previous.centre(), previous.linear_map(), inverse_A,
        previous.local_domain(), time, parameters, local_bound, physical_bound, this->sweeper(),
        this->minimum_spacial_order(), this->minimum_temporal_order());
    if (!definitely(model.error() <= this->step_maximum_error())) {
        throw FlowTimeStepException("Original affine Procedure SERIES exceeds local error tolerance");
    }
    IntegrationDetail::AffineProfileTimer assembly(IntegrationDetail::AffineProfileStage::FlowAssembly);
    const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Assembly);
    return validated_integration_step(FlowStepModelType(model), time_domain, initial_time,
                                      std::nullopt, explicit_time, parameters);
}

OutputStream& GradedTaylorSeriesIntegrator::_write(OutputStream& os) const {
    os << "GradedTaylorSeriesIntegrator"
       << "( function_factory = " << this->function_factory()
       << ", step_maximum_error = " << this->step_maximum_error()
       << ", sweeper = " << this->sweeper()
       << ", minimum_spacial_order = " << this->minimum_spacial_order()
       << ", minimum_temporal_order = " << this->minimum_temporal_order()
       << ", maximum_temporal_order = " << this->maximum_temporal_order()
       << ", maximum_spacial_order = " << this->maximum_spacial_order()
       << ", correction = " << (this->correction() == GradedTaylorSeriesCorrection::SERIES ? "SERIES" : this->correction() == GradedTaylorSeriesCorrection::GRONWALL ? "GRONWALL"
                                                                                                                                                                     : "GRONWALL_WITH_SERIES_FALLBACK")
       << ", gronwall_residual_evaluation_degree = " << this->gronwall_residual_evaluation_degree()
       << ", candidate_construction = " << (this->candidate_construction() == GradedTaylorSeriesCandidate::DIRECT ? "DIRECT" : this->candidate_construction() == GradedTaylorSeriesCandidate::TAYLOR_PATCH ? "TAYLOR_PATCH"
                                                                                                                                                                                                           : "PHYSICAL_AFFINE_PATCH")
       << ", affine_evaluation = " << (this->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE ? "ORIGINAL_PROCEDURE" : "TRANSFORMED_FUNCTION")
       << " )";
    return os;
}

} // namespace Ariadne
