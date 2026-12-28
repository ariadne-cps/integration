/***************************************************************************
 *            integrator.cpp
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

/** @file src/graded_taylor_picard_integrator.cpp
 *  @brief Graded Taylor Picard implementation and native producer.
 */

#include "integration/graded_taylor_picard_integrator.hpp"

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
#include "picard_flow_evidence.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"

namespace Ariadne {

using namespace IntegrationDetail;
using FlowStepTaylorModelType = ValidatedVectorMultivariateTaylorFunctionModelDP;

// TODO: Move this functionality to Numeric
inline ApproximateNumber convert_to_approximate_number(ValidatedUpperNumber y) { return Approximation<FloatDP>(y.get(dp)); }
inline Bool refines(ValidatedUpperNumber y1, ValidatedUpperNumber y2) { return refines(y1.get(dp), y2.get(dp)); }
inline ApproximateNumber operator-(ValidatedUpperNumber y1, ValidatedUpperNumber y2) {
    return convert_to_approximate_number(y1) - convert_to_approximate_number(y2);
}
inline ApproximateNumber operator/(ApproximateNumber y1, ValidatedUpperNumber y2) {
    return y1 / convert_to_approximate_number(y2);
}
inline ExactNumber cast_exact(ApproximateNumber y) { return cast_exact(y.get(dp)); }

namespace {

//! \brief Report the same numerical stages in either graded Picard entry point.
//! \details Diagnostics observe the actual proposal recurrence, not a second
//! integration or a covering certificate.
void graded_picard_diagnostic(bool enabled, const char* phase, SizeType iteration,
                              const FlowStepModelType& model) {
    if (!enabled) return;
    LOGGING_SCOPE_CREATE;
    const auto& taylor_model =
        dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(model.reference());
    SizeType nnz = 0u;
    for (SizeType i = 0; i != taylor_model.size(); ++i)
        nnz += taylor_model[i].number_of_nonzeros();
    LOGGING_PRINTLN_AT(1, "[GradedStepBreakdown]"
                              << " phase=" << phase
                              << " iteration=" << iteration
                              << " nnz=" << nnz
                              << " errors=" << model.errors()
                              << " error=" << model.error());
}

//! \brief Native graded Picard refinement selection on the global error metric.
template<class Errors>
bool graded_picard_has_improved(const Errors& errors, const Errors& new_errors,
                               const ExactDouble& minimum_improvement,
                               const std::optional<MultiplePrecision>& mp_precision = std::nullopt) {
    for (SizeType i = 0u; i != errors.size(); ++i) {
        if (mp_precision) {
            // MP errors are exact radii stored in the type-erased number.
            // Compare the relative improvement without narrowing to DP
            // or rounding a quotient at the selection threshold.
            const auto before = errors[i].get(*mp_precision).raw();
            const auto after = new_errors[i].get(*mp_precision).raw();
            if (is_finite(before) && is_finite(after) && before > FloatMP(0u, *mp_precision) &&
                Rational(before) - Rational(after) >= Rational(minimum_improvement) * Rational(before))
                return true;
            continue;
        }
        if (possibly(errors[i] > 0)) {
            const auto improvement = cast_exact((errors[i] - new_errors[i]) / errors[i]);
            if (improvement >= minimum_improvement) return true;
        }
    }
    return false;
}

} // namespace

GradedTaylorPicardIntegrator::GradedTaylorPicardIntegrator(StepMaximumError err, Order order)
    : GradedTaylorPicardIntegrator(err, order, step_sweep_threshold = 0.0) {}

GradedTaylorPicardIntegrator::GradedTaylorPicardIntegrator(StepMaximumError err, Order order, StepSweepThreshold threshold)
    : SingleFlowIntegratorBase(GradedThresholdSweeper<FloatDP>(
          DoublePrecision(), order, FloatDP(cast_exact(threshold.value()), DoublePrecision()))),
      _step_maximum_error(cast_exact(err.value())),
      _sweeper(GradedThresholdSweeper<FloatDP>(
          DoublePrecision(), order, FloatDP(cast_exact(threshold.value()), DoublePrecision()))),
      _error_refinement_minimum_improvement_percentage(cast_exact(0.02)),
      _maximum_error_refinement_iterations(0u),
      _order(order), _diagnostics(false) {}

FlowStepModelType
    GradedTaylorPicardIntegrator::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const StepSizeType& h, const UpperBoxType& bx) const {
    ARIADNE_PRECONDITION(vf.result_size() == dx.dimension());
    ARIADNE_PRECONDITION(vf.argument_size() == dx.dimension());
    ARIADNE_PRECONDITION(bx.dimension() == dx.dimension());
    return this->_flow_step(vf, dx, IntervalDomainType(0, h), BoxDomainType(0u), bx);
}

FlowStepModelType
    GradedTaylorPicardIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& D, const Interval<StepSizeType>& T, const ExactBoxType& A, const UpperBoxType& B) const {
    ARIADNE_PRECONDITION(f.result_size() == D.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == D.dimension() + T.dimension() + A.dimension());
    ARIADNE_PRECONDITION(B.dimension() == D.dimension());
    return this->_flow_step(f, D, IntervalDomainType(T), A, B);
}

FlowStepModelType
    GradedTaylorPicardIntegrator::_flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& D, const ExactIntervalType& T, const ExactBoxType& A, const UpperBoxType& B) const {
    LOGGING_SCOPE_CREATE;
    LOGGING_PRINTLN("f=" << f);
    LOGGING_PRINTLN("D=" << D << " T=" << T << ", A=" << A << ", B=" << B);

    const bool is_autonomous = (f.argument_size() == D.dimension() + A.dimension());

    const SizeType nx = D.size();
    const SizeType na = A.size();

    Range tarng = is_autonomous ? Range(nx + 1u, nx + 1u + na) : Range(nx, nx + 1u + na);

    StepSizeType t = static_cast<StepSizeType>(T.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(T.upper_bound()) - t;

    // Time interval centred on initial time, which will make the antiderivative more efficient
    ExactIntervalType wT(t - h, t + h);
    // Interval construction converts both dyadic endpoints exactly, so med(wT)==t.

    ExactBoxType dom = join(D, T, A);
    ExactBoxType wdom = join(D, wT, A);
    const UpperBoxType& bx = B;
    LOGGING_PRINTLN_AT(2, "dom=" << dom << ", wdom=" << wdom);

    FlowStepModelType phi0 = this->function_factory().create_projection(wdom, range(0, nx));
    LOGGING_PRINTLN_AT(1, "phi0=" << phi0);
    FlowStepModelType phi = this->function_factory().create_constants(wdom, cast_singleton(bx));
    FlowStepModelType ta = this->function_factory().create_projection(wdom, tarng);

    LOGGING_PRINTLN_AT(1, "phi=" << phi);

    const auto diagnostic_print = [&](const char* phase, SizeType iteration, const FlowStepModelType& model) {
        graded_picard_diagnostic(this->_diagnostics, phase, iteration, model);
    };

    FlowStepModelType fphi = compose(f, join(phi0, ta));
    diagnostic_print("initial_fphi", 0u, fphi);
    for (DegreeType k = 0; k != this->_order; ++k) {
        try {
            fphi = compose(f, join(std::move(phi), ta));
            LOGGING_PRINTLN_AT(2, "fphi=" << fphi);
        } catch (...) {
            ARIADNE_THROW(FlowTimeStepException, "GradedTaylorPicardIntegrator::flow_step", "Could not evaluate f=" << f << " over model join(phi,t,a) with phi=" << phi)
        }
        phi = antiderivative(fphi, nx) + phi0;
        LOGGING_PRINTLN_AT(2, "phi=" << phi);
        diagnostic_print("picard", k + 1u, phi);
    }
    // The historical type-erased refines helper uses get(dp), which
    // cannot extract an MP-backed number in all numeric configurations.
    // Keep the precision of the actual recurrence for its radius checks.
    const auto mp_precision = [&]() -> std::optional<MultiplePrecision> {
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const auto* native = dynamic_cast<const MPModel*>(&phi.reference());
        if (native != nullptr) return native->precision();
        return std::nullopt;
    }();
    auto errors = phi.errors();
    LOGGING_PRINTLN_AT(2, "initial errors to validate=" << errors);
    fphi = compose(f, join(std::move(phi), ta));
    diagnostic_print("validation_fphi", 1u, fphi);
    phi = antiderivative(fphi, nx) + phi0;
    diagnostic_print("validation_phi", 1u, phi);
    auto new_errors = phi.errors();
    for (SizeType i = 0; i < errors.size(); ++i) {
        const bool radius_refines = mp_precision
            ? refines(new_errors[i].get(*mp_precision), errors[i].get(*mp_precision))
            : refines(new_errors[i], errors[i]);
        if (!radius_refines) {
            ARIADNE_THROW(FlowTimeStepException, "GradedTaylorPicardIntegrator::flow_step", "Integration of " << f << " starting in " << D << " over time interval " << T << " of length " << h << " has errors " << new_errors << ", which are not smaller than previous errors " << errors)
        }
    }
    errors = new_errors;
    LOGGING_PRINTLN_AT(2, "validated errors=" << errors);
    DegreeType diagnostic_refinement_iteration = 0u;
    for (;;) {
        ++diagnostic_refinement_iteration;
        fphi = compose(f, join(std::move(phi), ta));
        diagnostic_print("refinement_fphi", diagnostic_refinement_iteration, fphi);
        phi = antiderivative(fphi, nx) + phi0;
        diagnostic_print("refinement_phi", diagnostic_refinement_iteration, phi);
        new_errors = phi.errors();
        if (this->_maximum_error_refinement_iterations != 0u && diagnostic_refinement_iteration >= this->_maximum_error_refinement_iterations) {
            errors = new_errors;
            break;
        }
        if (!graded_picard_has_improved(errors, new_errors, this->_error_refinement_minimum_improvement_percentage,
                                         mp_precision))
            break;
        errors = new_errors;
        LOGGING_PRINTLN_VAR_AT(2, errors);
    }

    diagnostic_print("final", diagnostic_refinement_iteration, phi);
    if (possibly(phi.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException, "GradedTaylorPicardIntegrator::flow_step", "Integration of " << f << " starting in " << D << " over time interval " << T << " of length " << h << " has error " << phi.error() << ", which exceeds step maximum error " << this->step_maximum_error())
    }

    return restriction(phi, dom);
}

OutputStream& GradedTaylorPicardIntegrator::_write(OutputStream& os) const {
    os << "GradedTaylorPicardIntegrator"
       << "(step_maximum_error = " << this->step_maximum_error()
       << ", function_factory = " << this->function_factory()
       << ", order = " << this->order()
       << " )";
    return os;
}

DegreeType GradedTaylorPicardIntegrator::order() const { return this->_order; }

Void GradedTaylorPicardIntegrator::set_order(Nat m) {
    /** @brief Construct the integration object. */
    ARIADNE_PRECONDITION(m <= std::numeric_limits<DegreeType>::max());
    const DegreeType order = static_cast<DegreeType>(m);
    this->_order = order;
    this->_sweeper = GradedThresholdSweeper<FloatDP>(dp, order, this->_sweeper.absolute_sweep_threshold().value());
    this->_set_native_taylor_factory(this->_sweeper);
}

ExactDouble GradedTaylorPicardIntegrator::step_maximum_error() const { return this->_step_maximum_error; }

Void GradedTaylorPicardIntegrator::set_step_maximum_error(ApproximateDouble e) { _step_maximum_error = cast_exact(e); }

ExactDouble GradedTaylorPicardIntegrator::error_refinement_minimum_improvement_percentage() const { return this->_error_refinement_minimum_improvement_percentage; }

Void GradedTaylorPicardIntegrator::set_error_refinement_minimum_improvement_percentage(ApproximateDouble e) { _error_refinement_minimum_improvement_percentage = cast_exact(e); }

Void GradedTaylorPicardIntegrator::set_maximum_error_refinement_iterations(Nat n) { _maximum_error_refinement_iterations = n; }

Nat GradedTaylorPicardIntegrator::maximum_error_refinement_iterations() const { return _maximum_error_refinement_iterations; }

Void GradedTaylorPicardIntegrator::set_diagnostics(Bool diagnostics) { _diagnostics = diagnostics; }

GradedTaylorPicardIntegrator* GradedTaylorPicardIntegrator::clone() const { return new GradedTaylorPicardIntegrator(*this); }

std::optional<LocalAccuracySettings> GradedTaylorPicardIntegrator::_local_accuracy_settings() const {
    return LocalAccuracySettings{_step_maximum_error, _sweeper};
}

Void GradedTaylorPicardIntegrator::_apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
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

using GradedPicardStepCandidate = IntegrationDetail::TypedGradedPicardStepCandidate<FlowStepTaylorModelType>;

//! \brief A certified solution box and finite Picard induction radii.
using TaylorPicardLeafEvidence = IntegrationDetail::TypedTaylorPicardLeafEvidence<FlowStepTaylorModelType>;

//! \brief Graded Picard's global validation point and subsequent updates.
//! \details The initial state box is only a proposal seed, as in the
//! ordinary adaptive native entry point. The validation point is selected
//! after the configured graded iterations; its native radii are a trial
//! tube, not a proof of existence. All subsequent points remain global.
//! \brief Validated integral of the fixed point under the selected auxiliary policy.
//! \details The default caller retains all monomials. A certified graded
//! sweeper may instead charge discarded terms to the auxiliary remainder.
//! Neither policy selects or modifies the retained primary point.
template<class Model>
Model graded_picard_point_update(
    const ValidatedVectorMultivariateFunction& field, Model point,
    Model identity, Model suffix, const Sweeper<IntegrationDetail::PicardRaw<Model>>& defect_sweeper) {
    AffineProfileTimer auxiliary_timer(AffineProfileStage::PicardAuxiliary);
    point.set_properties(defect_sweeper);
    identity.set_properties(defect_sweeper);
    suffix.set_properties(defect_sweeper);
    const auto point_field = suffix.result_size() == 0u ? compose(field, point)
        : compose(field, join(point, suffix));
    return antiderivative(point_field, point.result_size()) + identity;
}

} // namespace

template<class Model>
const IntegrationDetail::TypedGradedPicardDefects<Model>&
IntegrationDetail::TypedGradedPicardRecurrence<Model>::defects() const {
    // All copies of one proposal share the original recurrence. Publish
    // only complete evidence; call_once also permits retry after exceptions.
    std::call_once(_once, [&]() {
        const Sweeper<PicardRaw<Model>> defect_sweeper = _defect_sweeper
            ? *_defect_sweeper : Sweeper<PicardRaw<Model>>(TrivialSweeper<PicardRaw<Model>>(_point.precision()));
        auto integral = graded_picard_point_update(_field, _previous.front(), _identity, _suffix, defect_sweeper);
        const auto make_defect = [&](const Model& target) {
            AffineProfileTimer timer(AffineProfileStage::PicardDefectConstruction);
            auto reference = target;
            reference.set_properties(defect_sweeper);
            return integral - reference;
        };
        TypedGradedPicardDefects<Model> result{{_previous.front(), make_defect(_previous.front())}, {}};
        result.updates.reserve(_previous.size());
        bool same_input = true;
        for (SizeType k = 0u; k != _previous.size(); ++k) {
            if (!same_input)
                integral = graded_picard_point_update(_field, _previous[k], _identity, _suffix, defect_sweeper);
            const auto& next = k + 1u == _previous.size() ? _point : _previous[k + 1u];
            const bool same_target = same_picard_model(_previous[k], next);
            // The preceding defect targets the current input. Reuse its
            // complete validated subtraction only when BOTH operands match.
            // Retain every logical update, even when its evidence is reused.
            if (same_input && same_target)
                result.updates.push_back(k == 0u ? result.inclusion : result.updates.back());
            else
                result.updates.push_back({_previous[k], make_defect(next)});
            // The target of this update is the input of the next one.
            same_input = same_target;
        }
        _defects.emplace(std::move(result));
    });
    return *_defects;
}

// The qualification tests inspect the lazy evidence across translation units.
template const IntegrationDetail::TypedGradedPicardDefects<ValidatedVectorMultivariateTaylorFunctionModelDP>&
IntegrationDetail::TypedGradedPicardRecurrence<ValidatedVectorMultivariateTaylorFunctionModelDP>::defects() const;
template const IntegrationDetail::TypedGradedPicardDefects<ValidatedVectorMultivariateTaylorFunctionModelMP>&
IntegrationDetail::TypedGradedPicardRecurrence<ValidatedVectorMultivariateTaylorFunctionModelMP>::defects() const;

namespace {

template<class Model = FlowStepTaylorModelType>
IntegrationDetail::TypedGradedPicardStepCandidate<Model> prepare_graded_picard_candidate(
    const GradedTaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping,
    const IntegrationDetail::SeriesFlowChart& chart, bool diagnostics,
    const std::optional<IntegrationDetail::PicardRaw<Model>>& limit = std::nullopt) {
    const SizeType n = chart.initial.dimension();
    const auto h = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    const auto start = StepSizeType(chart.time.lower_bound());
    const auto wide_domain = product(chart.initial, ExactIntervalType(start - h, start + h), chart.parameters);
    const auto& factory = solver.function_factory();
    const FlowStepModelType phi0 = factory.create_projection(wide_domain, range(0u, n));
    const FlowStepModelType ta = factory.create_projection(wide_domain, picard_argument_suffix(field, chart));
    check_picard_precision<Model>(mapping, phi0, limit);
    const auto precision = native_picard_model<Model>(phi0).precision();
    using RangeBox = typename Model::RangeType;
    const auto supplied_seed = picard_supplied_seed<Model>(chart, precision);
    const RangeBox seed = supplied_seed ? *supplied_seed : RangeBox(UpperBoxType(chart.initial), precision);
    FlowStepModelType phi = factory.create_constants(wide_domain, Vector<ValidatedNumber>(cast_singleton(seed)));
    const auto update = [&](const char* field_phase, const char* model_phase, SizeType iteration,
                            bool check_fixed_image = false) {
        AffineProfileTimer recurrence_timer(AffineProfileStage::SeriesRecurrence);
        auto fphi = compose(field, join(phi, ta));
        if (field_phase != nullptr)
            graded_picard_diagnostic(diagnostics, field_phase, iteration, fphi);
        auto next = antiderivative(fphi, n) + phi0;
        // Test the full native tube before releasing the input, without a
        // point-model copy or a separate allocation of component radii.
        const bool stationary = check_fixed_image &&
            IntegrationDetail::same_picard_model(native_picard_model<Model>(phi), native_picard_model<Model>(next));
        phi = std::move(next);
        graded_picard_diagnostic(diagnostics, model_phase, iteration, phi);
        return stationary;
    };
    if (diagnostics)
        graded_picard_diagnostic(true, "initial_fphi", 0u, compose(field, join(phi0, ta)));
    for (DegreeType k = 0u; k != solver.order(); ++k) {
        // Remaining configured iterations would apply the same operator
        // to an exactly identical tube. Still execute the mandatory
        // validation update below, and retain every diagnostic observation.
        const bool check_fixed_image = !diagnostics && k + 1u < solver.order();
        if (update(nullptr, "picard", SizeType(k) + 1u, check_fixed_image)) break;
    }

    auto point = series_point_reference(native_picard_model<Model>(phi));
    std::vector<IntegrationDetail::PicardRaw<Model>> trial_radii;
    trial_radii.reserve(n);
    for (SizeType i = 0u; i != n; ++i)
        trial_radii.push_back(native_picard_model<Model>(phi).model(i).error().raw());

    using Raw = IntegrationDetail::PicardRaw<Model>;
    std::vector<Model> previous;
    std::vector<std::vector<Raw>> native_update_radii;
    bool fixed_image = false;
    const auto retain_update = [&](const char* field_phase, const char* model_phase, SizeType iteration) {
        // If a validated image is exactly its input tube, it is also a
        // validated image of the next identical input. Preserve the logical
        // recurrence and its stopping rule, but do not compose/integrate again.
        // Equal polynomials with different errors are NOT sufficient here.
        // Diagnostics retain the original field/model observations.
        if (fixed_image && !diagnostics) {
            auto radii = native_update_radii.back();
            previous.push_back(point);
            native_update_radii.push_back(std::move(radii));
            return;
        }
        const auto& input_radii = native_update_radii.empty() ? trial_radii : native_update_radii.back();
        update(field_phase, model_phase, iteration);
        auto output_radii = picard_component_radii(native_picard_model<Model>(phi));
        bool equal_radii = input_radii.size() == output_radii.size();
        for (SizeType i = 0u; equal_radii && i != output_radii.size(); ++i)
            equal_radii = is_finite(input_radii[i]) && is_finite(output_radii[i]) &&
                          definitely(input_radii[i] == output_radii[i]);
        previous.push_back(std::move(point));
        point = series_point_reference(native_picard_model<Model>(phi));
        fixed_image = equal_radii && IntegrationDetail::same_picard_model(previous.back(), point);
        native_update_radii.push_back(std::move(output_radii));
    };
    // Mandatory native validation update. Its proof is deferred to the
    // observed domain, not inferred from global scalar error comparison.
    retain_update("validation_fphi", "validation_phi", 1u);
    auto errors = picard_component_radii(native_picard_model<Model>(phi));
    // Preserve the mandatory first update and zero (unlimited) iteration
    // cap. Both precisions compare the actual represented radii.
    SizeType iteration = 1u;
    for (;; ++iteration) {
        retain_update("refinement_fphi", "refinement_phi", iteration);
        const auto new_errors = picard_component_radii(native_picard_model<Model>(phi));
        if (solver.maximum_error_refinement_iterations() != 0u &&
            iteration >= solver.maximum_error_refinement_iterations()) break;
        if (!picard_refinement_improved(errors, new_errors,
                solver.error_refinement_minimum_improvement_percentage())) break;
        errors = new_errors;
    }
    graded_picard_diagnostic(diagnostics, "final", iteration, phi);
    auto native_trial_radii = trial_radii;
    auto recurrence = std::make_shared<const IntegrationDetail::TypedGradedPicardRecurrence<Model>>(
        field, native_picard_model<Model>(phi0), native_picard_model<Model>(ta), std::move(previous), std::move(point));
    return {h, field, mapping, chart, std::move(recurrence), std::move(trial_radii),
            std::move(native_update_radii), std::move(native_trial_radii)};
}

//! \brief Construct the trial-state rectangle and check the admissible bounds.
//! \details Shared by both existence certificates; this is not a proof alone.
template<class Model>
std::optional<typename Model::RangeType> graded_picard_trial_box(
    const IntegrationDetail::TypedGradedPicardStepCandidate<Model>& candidate,
    const ExactBoxType& observation, const ExactBoxType& tube,
    const typename Model::RangeType* native_states = nullptr) {
    using namespace IntegrationDetail;
    using Raw = PicardRaw<Model>;
    using RangeBox = typename Model::RangeType;
    using RangeInterval = typename RangeBox::IntervalType;
    const auto precision = candidate.point().precision();
    const auto& chart = candidate.reference_chart;
    // Validate the supplied constraint before any native tube arithmetic.
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        (void)native_mp_supplied_flow_tube(chart, precision);
    } else if (chart.supplied_mp_bound) {
        throw std::invalid_argument("Native MP supplied tube requires MP proof");
    }
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Graded Picard observation outside the reference chart");
    const Raw zero(0u, precision);
    if (candidate.previous().front().precision() != precision)
        throw std::invalid_argument("Incompatible native graded Picard initial point precision");
    RangeBox solution_box(candidate.previous().front().range(tube, BoundingMethod::Bernstein, 0u));
    const RangeBox native_initial = native_states != nullptr
        ? *native_states : RangeBox(UpperBoxType(observation), precision);
    if (solution_box.dimension() != observation.dimension() ||
        solution_box.dimension() != native_initial.dimension() ||
        solution_box.dimension() != candidate.trial_radii.size() ||
        (chart.supplied_bound && chart.supplied_bound->dimension() != solution_box.dimension()))
        return std::nullopt;
    for (SizeType i = 0u; i != solution_box.dimension(); ++i) {
        const auto radius = candidate.trial_radii[i];
        if (radius.precision() != precision)
            throw std::invalid_argument("Incompatible native graded Picard trial radius precision");
        if (!is_finite(radius) || radius < zero ||
            !picard_observation_interval_valid(solution_box[i], precision) ||
            !picard_observation_interval_valid(native_initial[i], precision))
            return std::nullopt;
        solution_box[i] = solution_box[i] + RangeInterval(-radius, radius);
        // Compare represented outer rectangles, not one-sided predicates
        // on uncertain sets. The exact initial chart is embedded outward;
        // the invariant tube itself remains in the selected precision.
        const auto lower = solution_box[i].lower_bound().raw();
        const auto upper = solution_box[i].upper_bound().raw();
        if (lower.precision() != precision || upper.precision() != precision ||
            !is_finite(lower) || !is_finite(upper) || !(lower <= upper) ||
            !(lower <= native_initial[i].lower_bound().raw()) ||
            !(upper >= native_initial[i].upper_bound().raw()))
            return std::nullopt;
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (chart.supplied_bound) {
                const auto check_lower = chart.supplied_bound_is_existence_evidence
                    ? native_initial[i].lower_bound().raw() : lower;
                const auto check_upper = chart.supplied_bound_is_existence_evidence
                    ? native_initial[i].upper_bound().raw() : upper;
                if (!(Dyadic((*chart.supplied_bound)[i].lower_bound().raw()) <= Dyadic(check_lower) &&
                      Dyadic(check_upper) <= Dyadic((*chart.supplied_bound)[i].upper_bound().raw())))
                    return std::nullopt;
            }
        }
    }
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        // A certified internal existence tube is a seed, not a hard
        // constraint on the auxiliary invariant enclosure. The subsequent
        // self-inclusion/defect proof remains mandatory on that enclosure.
        const auto& checked = chart.supplied_bound_is_existence_evidence ? native_initial : solution_box;
        if (!native_mp_supplied_flow_tube_contains(chart, cast_singleton(checked)))
            return std::nullopt;
    }
    return solution_box;
}

//! \brief Independent full-chart certificate of the actual native recurrence.
//! \details The validated first image is contained in the closed initial tube.
//! A finite field value and state Jacobian on the enclosing rectangle establish
//! boundedness and the uniform Lipschitz condition for the Picard existence
//! argument. Every subsequent actual integral image then contains the solution;
//! no additional self-inclusion test is required for those images.
template<class Model>
std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<Model>> evaluate_graded_picard_direct(
    const IntegrationDetail::TypedGradedPicardStepCandidate<Model>& candidate) {
    using namespace IntegrationDetail;
    using Raw = PicardRaw<Model>;
    using Bounds = typename Model::ValidatedNumericType;
    const auto precision = candidate.point().precision();
    const auto& chart = candidate.reference_chart;
    const Raw zero(0u, precision);
    const Raw H = Bounds(candidate.duration, precision).upper_raw();
    if (!(H > zero) || !is_finite(H) || candidate.previous().empty() ||
        candidate.native_update_radii.size() != candidate.previous().size() ||
        candidate.native_trial_radii.size() != candidate.trial_radii.size())
        return std::nullopt;
    // The independently adjustable defect trial must not be substituted for
    // the actual input of the already computed validated integral image.
    for (SizeType i = 0u; i != candidate.trial_radii.size(); ++i)
        if (candidate.native_trial_radii[i].precision() != precision ||
            candidate.trial_radii[i].precision() != precision ||
            !(candidate.native_trial_radii[i] == candidate.trial_radii[i]))
            return std::nullopt;
    const auto tube = product(chart.initial, chart.time, chart.parameters);
    if (!definitely(subset(tube, candidate.point().domain())) ||
        !definitely(candidate.point().domain() == candidate.previous().front().domain()))
        return std::nullopt;
    // The first retained previous point is the initial recurrence centre.
    // The next retained previous point (or final point) is its actual image.
    const auto& image = candidate.previous().size() > 1u
        ? candidate.previous()[1u] : candidate.point();
    if (!picard_tube_refines(image, candidate.native_update_radii.front(),
            candidate.previous().front(), candidate.native_trial_radii))
        return std::nullopt;
    auto solution_box = graded_picard_trial_box(candidate, chart.initial, tube);
    if (!solution_box) return std::nullopt;
    const auto differential = picard_tube_differential<Model>(
        candidate.field, tube, *solution_box, *solution_box, precision);
    if (!differential) return std::nullopt;
    for (SizeType i = 0u; i != candidate.point().result_size(); ++i) {
        const auto magnitude = mag((*differential)[i].value()).raw();
        if (magnitude.precision() != precision || !is_finite(magnitude)) return std::nullopt;
        for (SizeType j = 0u; j != candidate.point().result_size(); ++j) {
            const auto derivative = mag((*differential)[i].gradient()[j]).raw();
            if (derivative.precision() != precision || !is_finite(derivative)) return std::nullopt;
        }
    }
    const auto& final_radii = candidate.native_update_radii.back();
    if (!picard_tube_refines(candidate.point(), final_radii, candidate.point(), final_radii))
        return std::nullopt;
    return TypedTaylorPicardLeafEvidence<Model>{std::move(*solution_box), final_radii};
}

//! \brief Validate the native trial tube, then the native validation update.
//! \details A comparison of errors around DIFFERENT polynomials is not a
//! self-inclusion theorem. First establish T(P+[-r,r]) subset P+[-r,r]
//! on the complete forward slab using the actual integral defect. For a
//! locally Lipschitz field the invariant tube gives existence (Picard
//! iteration converges by the usual factorial estimate). Then propagate
//! the error to the actual validation point and require non-increasing
//! component radii, as in the native validation phase. No external bounder
//! and no independent local Picard recurrence.
template<class Model>
std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<Model>> evaluate_graded_picard_observation(
    const IntegrationDetail::TypedGradedPicardStepCandidate<Model>& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters,
    const typename Model::RangeType* native_parameters = nullptr,
    const typename Model::RangeType* native_states = nullptr) {
    using namespace IntegrationDetail;
    using Raw = PicardRaw<Model>;
    using Bounds = typename Model::ValidatedNumericType;
    const auto precision = candidate.point().precision();
    const auto& chart = candidate.reference_chart;
    const auto tube = product(observation, chart.time,
        observed_parameters ? *observed_parameters : chart.parameters);
    const Raw H = Bounds(candidate.duration, precision).upper_raw();
    const Raw zero(0u, precision);
    if (!(H > zero) || !is_finite(H) || candidate.previous().empty()) return std::nullopt;
    auto trial_box = graded_picard_trial_box(candidate, observation, tube, native_states);
    if (!trial_box) return std::nullopt;
    auto& solution_box = *trial_box;
    const auto& defects = candidate.defects();
    auto kernel = prepare_picard_radius_kernel(candidate.field, defects.inclusion, tube,
        solution_box, H, native_parameters);
    if (!kernel) return std::nullopt;
    auto errors = kernel->apply(candidate.trial_radii);
    if (!errors) return std::nullopt;
    for (SizeType i = 0u; i != errors->size(); ++i)
        if ((*errors)[i] > candidate.trial_radii[i]) return std::nullopt;

    // The invariant tube now encloses the true solution. Its image under
    // the integral operator gives the (possibly tighter) starting errors.
    const auto* previous = &defects.inclusion;
    for (SizeType k = 0u; k != candidate.previous().size(); ++k) {
        const auto& update = defects.updates[k];
        if (!refresh_picard_radius_kernel(*kernel, candidate.field, *previous, update,
                tube, solution_box, H, native_parameters))
            return std::nullopt;
        previous = &update;
        auto next = kernel->apply(*errors);
        if (!next) return std::nullopt;
        if (k == 0u) {
            for (SizeType i = 0u; i != next->size(); ++i)
                if ((*next)[i] > candidate.trial_radii[i]) return std::nullopt;
        }
        errors = std::move(next);
    }
    return TypedTaylorPicardLeafEvidence<Model>{std::move(solution_box), std::move(*errors)};
}

//! \brief The full-chart certificate is usable only for covered observations.
std::optional<TaylorPicardLeafEvidence> evaluate_graded_picard_direct_leaf(
    const GradedPicardStepCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters) {
    const auto observation = IntegrationDetail::carried_argument_observation(
        candidate.mapping, candidate.mapping.domain(), leaf);
    if (!definitely(subset(observation, candidate.reference_chart.initial)) ||
        (observed_parameters && !definitely(subset(*observed_parameters, candidate.reference_chart.parameters))))
        return std::nullopt;
    return evaluate_graded_picard_direct(candidate);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
evaluate_mp_graded_picard_direct_leaf(
    const IntegrationDetail::MPGradedPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto precision = candidate.point().precision();
    (void)IntegrationDetail::enclosing_function_chart(states, candidate.reference_chart.initial, precision);
    (void)IntegrationDetail::enclosing_function_chart(parameters, candidate.reference_chart.parameters, precision);
    return evaluate_graded_picard_direct(candidate);
}

std::optional<TaylorPicardLeafEvidence> evaluate_graded_picard_leaf(
    const GradedPicardStepCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters) {
    const auto observation = IntegrationDetail::carried_argument_observation(
        candidate.mapping, candidate.mapping.domain(), leaf);
    return evaluate_graded_picard_observation(candidate, observation, observed_parameters);
}

} // namespace

IntegrationDetail::DPGradedPicardStepCandidate IntegrationDetail::prepare_dp_graded_picard_candidate(
    const GradedTaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    bool diagnostics) {
    if (!valid_picard_chart(field, chart) || solver.order() == 0u)
        throw std::invalid_argument("Invalid DP graded Picard proposal chart or order");
    return prepare_graded_picard_candidate<ValidatedVectorMultivariateTaylorFunctionModelDP>(
        solver, field, mapping, chart, diagnostics);
}

IntegrationDetail::MPGradedPicardStepCandidate IntegrationDetail::prepare_mp_graded_picard_candidate(
    const GradedTaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit) {
    if (!valid_picard_chart(field, chart) || solver.order() == 0u)
        throw std::invalid_argument("Invalid MP graded Picard proposal chart or order");
    return prepare_graded_picard_candidate<ValidatedVectorMultivariateTaylorFunctionModelMP>(
        solver, field, mapping, chart, false, limit);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelDP>>
IntegrationDetail::evaluate_dp_graded_picard_direct(const DPGradedPicardStepCandidate& candidate) {
    return evaluate_graded_picard_direct(candidate);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_graded_picard_direct(const MPGradedPicardStepCandidate& candidate) {
    return evaluate_graded_picard_direct(candidate);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_graded_picard_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters) {
    return evaluate_graded_picard_observation(candidate, observation, observed_parameters);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_graded_picard_native_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto precision = candidate.point().precision();
    const auto initial = enclosing_function_chart(states, candidate.reference_chart.initial, precision);
    const auto parameter_chart = enclosing_function_chart(parameters, candidate.reference_chart.parameters, precision);
    return evaluate_graded_picard_observation(candidate, initial, &parameter_chart, &parameters, &states);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
IntegrationDetail::make_mp_picard_producer(const GradedTaylorPicardIntegrator& solver, const FloatMP& limit) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
    if (!is_finite(limit) || !(limit > FloatMP(0u, limit.precision())))
        throw std::invalid_argument("Native MP Picard requires a finite positive tolerance");
    const auto prepare = [&solver, limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<TypedNativeProposalFeedback<FloatMP>>&) -> std::optional<MPGradedPicardStepCandidate> {
        return prepare_mp_graded_picard_candidate(solver, field, mapping, chart, limit);
    };
    return make_ordinary_additive_producer<MPGradedPicardStepCandidate, TypedTaylorPicardLeafEvidence<Model>, FloatMP>(
        limit, prepare, evaluate_mp_graded_picard_native_observation, 1u, false, true, &solver.function_factory(),
        {}, std::nullopt, evaluate_mp_graded_picard_direct_leaf);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
GradedTaylorPicardIntegrator::_mp_numerical_producer(const FloatMP& native_limit) const {
    return IntegrationDetail::make_mp_picard_producer(*this, native_limit);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> GradedTaylorPicardIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    if (this->order() == 0u)
        throw std::invalid_argument("Graded Picard producer requires positive order");
    const auto prepare = [this](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<GradedPicardStepCandidate> {
        return prepare_dp_graded_picard_candidate(*this, field, mapping, chart, this->_diagnostics);
    };
    return make_ordinary_additive_producer<GradedPicardStepCandidate, TaylorPicardLeafEvidence>(
        FloatDP(this->step_maximum_error(), dp), prepare, evaluate_graded_picard_leaf, 1u, false, true,
        nullptr, {}, std::nullopt, evaluate_graded_picard_direct_leaf);
}

} // namespace Ariadne
