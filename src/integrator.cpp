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

/** @file src/integrator.cpp
 *  @brief Implement integrator operations.
 */

#include "integration/integrator.hpp"
#include "integration/validated_step_integrator.hpp"
#include "graded_flow_candidate.hpp"
#include "affine_step_profile.hpp"
#include "vector_posterior_correction.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <optional>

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
#include "integration/bounder.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"

namespace Ariadne {

typedef ValidatedVectorMultivariateTaylorFunctionModelDP FlowStepTaylorModelType;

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

OutputStream& operator<<(OutputStream& os, const FlowStepModelType& fsm) {
    return os << static_cast<const ValidatedVectorMultivariateFunctionPatch&>(fsm);
}

OutputStream& operator<<(OutputStream& os, const FlowModelType& fm) {
    os << "[ ";
    for (SizeType i = 0; i != fm.size(); ++i) {
        if (i != 0u) {
            os << ",\n";
        }
        os << "  " << fm[i];
    }
    os << " ]";
    return os;
}

inline UpperBoxType operator+(Vector<ExactIntervalType> bx, const Vector<UpperIntervalType>& ex) {
    return Vector<UpperIntervalType>(bx) + ex;
}

inline UpperBoxType operator+(Vector<UpperIntervalType> bx, const Vector<FloatDPBounds>& v) {
    return bx + Vector<UpperIntervalType>(v);
}

inline UpperBoxType operator+(Vector<ExactIntervalType> bx, const Vector<FloatDPBounds>& v) {
    return Vector<UpperIntervalType>(bx) + Vector<UpperIntervalType>(v);
}

IncompleteFlowException::IncompleteFlowException(const StringType& what, const FlowStepModelType& model)
    : std::runtime_error(what), _computed_model(new FlowStepModelType(model)) {
}

IncompleteFlowException::IncompleteFlowException(const IncompleteFlowException& other)
    : std::runtime_error(other),
      _computed_model(new FlowStepModelType(other.computed_model())) {
}

IntegratorBase::IntegratorBase()
    : IntegratorBase(ThresholdSweeper<FloatDP>(dp, 1e-10)) {}

IntegratorBase::IntegratorBase(Sweeper<FloatDP> s)
    : _function_factory(make_taylor_function_patch_factory(s)) {}

IntegratorBase::IntegratorBase(const ValidatedFunctionPatchFactory& factory)
    : _function_factory(factory) {}

SingleFlowIntegratorBase::SingleFlowIntegratorBase(Sweeper<FloatDP> s)
    : IntegratorBase(s) {}

Void IntegratorBase::set_function_factory(const ValidatedFunctionPatchFactory& factory) {
    this->_function_factory = factory;
}

const ValidatedFunctionPatchFactory&
    IntegratorBase::function_factory() const {
    return this->_function_factory;
}

BoundedIntegratorBase::BoundedIntegratorBase(Sweeper<FloatDP> sweeper, LipschitzTolerance lipschitz) : SingleFlowIntegratorBase(sweeper), _bounder_ptr(new EulerBounder(lipschitz)) {
    ARIADNE_PRECONDITION(lipschitz > 0.0_x)
}

const BounderInterface&
    BoundedIntegratorBase::bounder() const {
    return *this->_bounder_ptr;
}

Void BoundedIntegratorBase::set_bounder(const BounderInterface& bounder) {
    this->_bounder_ptr = BounderPointer(bounder.clone());
}

Pair<StepSizeType, UpperBoxType>
    BoundedIntegratorBase::flow_bounds(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& D, const Suggestion<StepSizeType>& hsug) const {
    return this->_bounder_ptr->compute(vf, D, hsug);
}

Pair<StepSizeType, UpperBoxType>
    BoundedIntegratorBase::flow_bounds(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& D, const ExactBoxType& A, const Suggestion<StepSizeType>& hsug) const {
    return this->_bounder_ptr->compute(vf, D, A, hsug);
}

Pair<StepSizeType, UpperBoxType>
    BoundedIntegratorBase::flow_bounds(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& D, const StepSizeType& t, const ExactBoxType& A, const Suggestion<StepSizeType>& hsug) const {
    return this->_bounder_ptr->compute(vf, D, t, A, hsug);
}

FlowStepModelType
    SingleFlowIntegratorBase::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx) const {
    StepSizeType hsug = 1.0_dy;
    return this->flow_step(vf, dx, suggest(hsug));
}

FlowStepModelType
    SingleFlowIntegratorBase::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const Suggestion<StepSizeType>& hsug) const {
    StepSizeType h = static_cast<const StepSizeType&>(hsug);
    StepSizeType hprev = h * 1.5_dy;
    for (;;) {
        try {
            return flow_step(vf, dx, h, dx);
        } catch (const FlowTimeStepException&) {
            StepSizeType hnew = hlf(hprev);
            hprev = h;
            h = StepSizeType(hnew.get_d());
            LOGGING_PRINTLN_AT(1, "Reduced h to " << h);
        }
    }
}

FlowStepModelType
    SingleFlowIntegratorBase::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const StepSizeType& h) const {
    // The Picard implementation works on the centred auxiliary time domain
    // [-h,+h] and only restricts the returned model to [0,h] at the end.
    // Hence its a-priori state bound must enclose both the forward and backward
    // displacement from dx.  A one-sided +h*f(dx) bound is invalid here.
    const auto radius = 1.5_dy * (dx - dx.centre());
    const auto displacement = (1.5_dy * h) * cast_singleton(image(dx, vf));
    const UpperBoxType forward_box = dx + radius + displacement;
    const UpperBoxType backward_box = dx + radius + (-displacement);
    UpperBoxType bx = hull(forward_box, backward_box);
    bx = hull(UpperBoxType(dx), bx);
    StepSizeType hred = h;
    FlowStepModelType phi = this->flow_step(vf, dx, hred, bx);
    Nat reduction_count = 0u;
    while (not definitely(subset(phi.range(), cast_exact_box(bx)))) {
        LOGGING_PRINTLN_AT(1, "[FixedStepBoundCheck]"
                                  << " reduction=" << reduction_count
                                  << " h=" << hred
                                  << " bx=" << bx
                                  << " flow_range=" << phi.range());
        if (reduction_count >= 32u) {
            std::stringstream msg;
            msg << "SingleFlowIntegratorBase::flow_step(vf,dx,h): flow range did not fit the "
                << "fixed bounding box after " << reduction_count
                << " step halvings; bx=" << bx << ", last_range=" << phi.range();
            throw IncompleteFlowException(msg.str(), phi);
        }
        hred = hlf(hred);
        ++reduction_count;
        phi = this->flow_step(vf, dx, hred, bx);
    }
    if (reduction_count != 0u) {
        LOGGING_PRINTLN_AT(1, "[FixedStepBoundCheck]"
                                  << " accepted=true reductions=" << reduction_count
                                  << " h=" << hred
                                  << " bx=" << bx
                                  << " flow_range=" << phi.range());
    }
    if (hred == h) {
        return phi;
    } else {
        std::stringstream msg;
        msg << "BoundedIntegratorBase::flow_step(vf,dx,h): vf=" << vf << ", dx=" << dx << ", h=" << h << "; Could not bound flow of vf over state domain dx for time h";
        throw IncompleteFlowException(msg.str(), phi);
    }
}

FlowStepModelType
    BoundedIntegratorBase::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const Suggestion<StepSizeType>& hsug) const {
    StepSizeType h;
    UpperBoxType bx;
    make_lpair(h, bx) = this->flow_bounds(vf, dx, hsug);
    StepSizeType hprev = h * 1.5_dy;
    Nat reductions = 0u;
    for (;;) {
        try {
            return this->flow_step(vf, dx, h, bx);
        } catch (const FlowTimeStepException&) {
            const StepSizeType smaller(hlf(hprev).get_d());
            if (++reductions >= 64u || !(smaller > StepSizeType(0u)) || !(smaller < h)) {
                throw;
            }
            hprev = h;
            h = smaller;
            LOGGING_PRINTLN_AT(1, "Reduced h to " << h);
        }
    }
}

FlowStepModelType
    BoundedIntegratorBase::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const StepSizeType& h) const {
    Suggestion<StepSizeType> hsug = suggest(h);
    StepSizeType hbnd;
    UpperBoxType bx;
    make_lpair(hbnd, bx) = this->flow_bounds(vf, dx, hsug);
    if (hbnd < h) {
        std::stringstream msg;
        msg << "BoundedIntegratorBase::flow_step(vf,dx,h): vf=" << vf << ", dx=" << dx << ", h=" << h << "; Could not bound flow of vf over state domain dx for time h";
        FlowStepModelType phi = this->flow_step(vf, dx, hbnd, bx);
        throw IncompleteFlowException(msg.str(), phi);
    }
    FlowStepModelType phi = this->flow_step(vf, dx, h, bx);
    return phi;
}

inline ExactDouble operator*(ExactDouble, TwoExp);
inline ExactDouble operator/(ExactDouble, TwoExp);

TaylorPicardIntegrator::TaylorPicardIntegrator(StepMaximumError err)
    : TaylorPicardIntegrator(err, ThresholdSweeper<FloatDP>(DP(), err.value() / 8), DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(0), MaximumTemporalOrder(12)) {}

TaylorPicardIntegrator::TaylorPicardIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                               MinimumTemporalOrder minto, MaximumTemporalOrder maxto)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(cast_exact(err.value())), _sweeper(sweeper), _minimum_temporal_order(minto), _maximum_temporal_order(maxto) {}

FlowStepModelType
    TaylorPicardIntegrator::flow_step(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& dx, const StepSizeType& h, const UpperBoxType& bx) const {
    ARIADNE_PRECONDITION(vf.result_size() == dx.dimension());
    ARIADNE_PRECONDITION(vf.argument_size() == dx.dimension());
    ARIADNE_PRECONDITION(bx.dimension() == dx.dimension());
    return this->_flow_step(vf, dx, IntervalDomainType(0, h), BoxDomainType(0u), bx);
}

FlowStepModelType
    TaylorPicardIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& D, const Interval<StepSizeType>& T, const ExactBoxType& A, const UpperBoxType& B) const {
    ARIADNE_PRECONDITION(f.result_size() == D.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == D.dimension() + T.dimension() + A.dimension());
    ARIADNE_PRECONDITION(B.dimension() == D.dimension());
    return this->_flow_step(f, D, IntervalDomainType(T), A, B);
}

FlowStepModelType
    TaylorPicardIntegrator::_flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& D, const ExactIntervalType& T, const ExactBoxType& A, const UpperBoxType& B) const {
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
    FlowStepModelType fphi = compose(f, join(phi0, ta));
    for (DegreeType k = 0; k != this->_maximum_temporal_order; ++k) {
        Bool below_maximum_error = definitely(phi.error() < this->step_maximum_error());
        try {
            fphi = compose(f, join(std::move(phi), ta));
            LOGGING_PRINTLN_AT(2, "fphi=" << fphi);
        } catch (...) {
            ARIADNE_THROW(FlowTimeStepException, "TaylorPicardIntegrator::flow_step", "Could not evaluate f=" << f << " over model join(phi,t,a) with phi=" << phi)
        }
        // NOTE: In principle safer to use antiderivative(fphi,nx,t) here,
        // but since t is the midpoint of wdom, the (standard) antiderivative works
        // TODO: Change based antiderivative to be efficient when t is midpoint of domain
        phi = antiderivative(fphi, nx) + phi0;
        LOGGING_PRINTLN_AT(2, "phi=" << phi);
        if (below_maximum_error && k >= this->_minimum_temporal_order) {
            break;
        }
    }
    if (possibly(phi.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException, "TaylorPicardIntegrator::flow_step", "Integration of " << f << " starting in " << D << " over time interval " << T << " of length " << h << " has error " << phi.error() << " after " << this->_maximum_temporal_order << " iterations, which exceeds step maximum error " << this->step_maximum_error())
    }

    return restriction(phi, dom);
}

OutputStream& TaylorPicardIntegrator::_write(OutputStream& os) const {
    os << "TaylorPicardIntegrator"
       << ", function_factory = " << this->function_factory()
       << ", step_maximum_error = " << this->step_maximum_error()
       << ", sweeper = " << this->sweeper()
       << ", minimum_temporal_order = " << this->minimum_temporal_order()
       << ", maximum_temporal_order = " << this->maximum_temporal_order()
       << " )";
    return os;
}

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
      _order(order), _sweep_threshold(threshold.value()), _diagnostics(false) {}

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

    auto diagnostic_nnz = [](const FlowStepModelType& model) {
        const auto& taylor_model =
            dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(model.reference());
        SizeType nnz = 0u;
        for (SizeType i = 0; i != taylor_model.size(); ++i) {
            nnz += taylor_model[i].number_of_nonzeros();
        }
        return nnz;
    };
    auto diagnostic_print = [&](const char* phase, DegreeType iteration, const FlowStepModelType& model) {
        if (this->_diagnostics) {
            LOGGING_PRINTLN_AT(1, "[GradedStepBreakdown]"
                                      << " phase=" << phase
                                      << " iteration=" << iteration
                                      << " nnz=" << diagnostic_nnz(model)
                                      << " errors=" << model.errors()
                                      << " error=" << model.error());
        }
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
    auto errors = phi.errors();
    LOGGING_PRINTLN_AT(2, "initial errors to validate=" << errors);
    fphi = compose(f, join(std::move(phi), ta));
    diagnostic_print("validation_fphi", 1u, fphi);
    phi = antiderivative(fphi, nx) + phi0;
    diagnostic_print("validation_phi", 1u, phi);
    auto new_errors = phi.errors();
    for (SizeType i = 0; i < errors.size(); ++i) {
        if (not refines(new_errors[i], errors[i])) {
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
        Bool has_improved = false;
        for (SizeType i = 0; i < errors.size(); ++i) {
            if (possibly(errors[i] > 0)) {
                auto error_improvement = cast_exact((errors[i] - new_errors[i]) / errors[i]);
                if (error_improvement >= this->_error_refinement_minimum_improvement_percentage) {
                    has_improved = true;
                    break;
                }
            }
        }
        if (not has_improved)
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

} // namespace Ariadne

#include "algebra/graded.hpp"
#include "function/procedure.hpp"

namespace Ariadne {

template<class X, class A>
static Void compute_procedure(const Vector<Procedure<X>>& p, Vector<Graded<A>>& r, List<Graded<A>>& t, const Vector<Graded<A>>& a) {
    execute(t, p, a);
    r = Vector<Graded<A>>(p._results.size(), [&t, &p](SizeType i) { return t[p._results[i]]; }, a.element_characteristics());
}

typedef Procedure<ValidatedNumber> ValidatedProcedure;
typedef Differential<FloatDPBounds> ValidatedDifferential;
typedef Graded<ValidatedDifferential> GradedValidatedDifferential;
typedef FloatDPBounds ValidatedNumericType;
Bool operator<(const MultiIndex& a1, const MultiIndex& a2);

static const TwoExp SWEEP_THRESHOLD_RATIO = TwoExp(-10);

TaylorSeriesIntegrator::TaylorSeriesIntegrator(const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order ord)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(0), _has_step_maximum_error(false), _sweeper(sweeper), _order(ord) {}

TaylorSeriesIntegrator::TaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order ord)
    : BoundedIntegratorBase(sweeper, lip), _step_maximum_error(cast_exact(err.value())), _has_step_maximum_error(true), _sweeper(sweeper), _order(ord) {}

TaylorSeriesIntegrator::TaylorSeriesIntegrator(StepMaximumError err, Order ord)
    : TaylorSeriesIntegrator(err, ThresholdSweeper<FloatDP>(DP(), err.value() * SWEEP_THRESHOLD_RATIO), DEFAULT_LIPSCHITZ_TOLERANCE, ord) {}

GradedTaylorSeriesIntegrator::GradedTaylorSeriesIntegrator(StepMaximumError err)
    : GradedTaylorSeriesIntegrator(err, ThresholdSweeper<FloatDP>(DP(), err.value() * SWEEP_THRESHOLD_RATIO), DEFAULT_LIPSCHITZ_TOLERANCE) {}

TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator(StepMaximumError err, const Sweeper<FloatDP>& swp, LipschitzTolerance lip, Order ord)
    : TaylorSeriesIntegrator(err, swp, lip, ord), _step_maximum_error(cast_exact(err.value())) {}

TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator(StepMaximumError err, Order ord)
    : TaylorSeriesIntegrator(err, ord), _step_maximum_error(cast_exact(err.value())) {}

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

namespace {

ExactIntervalType forwards_backwards_time_domain(ExactIntervalType domt) {
    Dyadic t0(domt.lower_bound());
    Dyadic tf(domt.upper_bound());
    return ExactIntervalType(t0 - (tf - t0), tf);
}

template<class F>
GradedValidatedDifferential flow(const F& f, const ExactIntervalType& c, DegreeType so, DegreeType to) {
    ValidatedDifferential x = make_differential_variable(1u, so, cast_singleton(c), 0u);
    GradedValidatedDifferential y = make_graded(x);
    GradedValidatedDifferential t = create_graded(x);

    for (DegreeType n = 0; n != to; ++n) {
        t = f(y);
        y = antidifferential(t);
    }

    return y;
}

template<class X>
Void append_join(Expansion<MultiIndex, X>& e, const MultiIndex& a1, const DegreeType a2, const X& c) {
    MultiIndex a(a1.size() + 1);
    for (SizeType i = 0; i != a1.size(); ++i) {
        a[i] = a1[i];
    }
    a[a1.size()] = a2;
    e.append(a, c);
}

Void graded_flow_init(const Vector<ValidatedProcedure>& f,
                      Vector<GradedValidatedDifferential>& fy, List<GradedValidatedDifferential>& tmp,
                      Vector<GradedValidatedDifferential>& yta,
                      const Vector<ValidatedNumericType>& x, const ValidatedNumericType& t0, const Vector<ValidatedNumericType>& a,
                      DegreeType so, DegreeType) {
    LOGGING_SCOPE_CREATE;
    const SizeType xs = x.size();
    const SizeType as = a.size();
    const SizeType ress = f.result_size();
    const SizeType tmps = f.temporaries_size();
    const SizeType args = f.argument_size();

    // The flow entry points validate state, time and parameter dimensions.
    const bool is_autonomous = (args == xs + as);

    CharacteristicsType<ValidatedDifferential> prs(xs + as, so, x.element_characteristics());
    GradedValidatedDifferential null(prs);
    GradedValidatedDifferential zero_differential(0u, prs);
    fy = Vector<GradedValidatedDifferential>(ress, null);
    tmp = List<GradedValidatedDifferential>(tmps, null);
    yta = Vector<GradedValidatedDifferential>(args, zero_differential);
    for (SizeType i = 0; i != xs; ++i) {
        yta[i] = GradedValidatedDifferential(ValidatedDifferential::variable(xs + as, so, x[i], i));
    }
    if (is_autonomous) {
        for (SizeType i = 0; i != as; ++i) {
            yta[xs + i] = GradedValidatedDifferential(ValidatedDifferential::variable(xs + as, so, a[i], xs + i));
        }
    } else {
        yta[xs] = GradedValidatedDifferential(ValidatedDifferential::constant(xs + as, so, t0));
        for (SizeType i = 0; i != as; ++i) {
            yta[xs + 1u + i] = GradedValidatedDifferential(ValidatedDifferential::variable(xs + as, so, a[i], xs + i));
        }
    }
    LOGGING_PRINTLN_AT(1, "fy=" << fy << ", tmp=" << tmp << ", yta=" << yta);
}

Void graded_flow_iterate(const Vector<ValidatedProcedure>& p,
                         Vector<GradedValidatedDifferential>& fy, List<GradedValidatedDifferential>& tmp, Vector<GradedValidatedDifferential>& yta) {
    LOGGING_SCOPE_CREATE;
    LOGGING_PRINTLN_AT(1, "degree=" << yta[0].degree());
    const bool is_autonomous = (p.argument_size() == yta[0][0].argument_size());
    const SizeType n = p.result_size();

    ValidatedDifferential z = nul(yta[0][0]);

    Ariadne::compute_procedure(p, fy, tmp, yta);

    for (SizeType i = 0; i != n; ++i) {
        yta[i] = antidifferential(fy[i]);
    }

    if (is_autonomous) {
        for (SizeType i = n; i != yta.size(); ++i) {
            yta[i].append(z);
        }
    } else {
        GradedValidatedDifferential& t = yta[n];
        if (t.degree() == 0) {
            t.append(z + 1);
        } else {
            t.append(z);
        }
        for (SizeType i = n + 1u; i != yta.size(); ++i) {
            yta[i].append(z);
        }
    }
}

Vector<GradedValidatedDifferential>
    graded_flow_differential(const Vector<GradedValidatedDifferential>& dphic, const Vector<GradedValidatedDifferential>& dphib,
                             DegreeType so, DegreeType to) {
    const SizeType rs = dphic.size();
    const SizeType as = dphic[0][0].argument_size();
    auto z = dphic[0][0].zero_coefficient();

    Vector<GradedValidatedDifferential> gdphi(rs, GradedValidatedDifferential(List<ValidatedDifferential>(to + 1u, ValidatedDifferential(as, so, z))));
    for (SizeType i = 0; i != rs; ++i) {
        for (DegreeType j = 0; j != to; ++j) {
            for (ValidatedDifferential::ConstIterator iter = dphic[i][j].begin(); iter != dphic[i][j].end(); ++iter) {
                if (iter->index().degree() < so) {
                    gdphi[i][j].expansion().append(iter->index(), iter->coefficient());
                }
            }
            for (ValidatedDifferential::ConstIterator iter = dphib[i][j].begin(); iter != dphib[i][j].end(); ++iter) {
                if (iter->index().degree() == so) {
                    gdphi[i][j].expansion().append(iter->index(), iter->coefficient());
                }
            }
        }
        DegreeType j = to;
        for (ValidatedDifferential::ConstIterator iter = dphib[i][j].begin(); iter != dphib[i][j].end(); ++iter) {
            gdphi[i][j].expansion().append(iter->index(), iter->coefficient());
        }
    }
    LOGGING_PRINTLN_AT(1, "gdphi=" << gdphi);

    return gdphi;
}

Vector<ValidatedDifferential>
    differential(const Vector<GradedValidatedDifferential>& gdphi, SizeType gind,
                 DegreeType so, DegreeType to) {
    SizeType rs = gdphi.size();
    SizeType as = gdphi[0][0].argument_size();
    auto z = gdphi[0][0].zero_coefficient();

    Vector<ValidatedDifferential> dphi(rs, as + 1u, so + to, z);
    MultiIndex a(as + 1u);
    for (SizeType i = 0; i != rs; ++i) {
        Expansion<MultiIndex, FloatDPBounds>& component = dphi[i].expansion();
        for (DegreeType j = 0; j <= to; ++j) {
            a[gind] = j;
            const Expansion<MultiIndex, FloatDPBounds>& expansion = gdphi[i][j].expansion();
            for (auto term: expansion) {
                for (SizeType k = 0; k != gind; ++k) {
                    a[k] = term.index()[k];
                }
                for (SizeType k = gind; k != as; ++k) {
                    a[k + 1u] = term.index()[k];
                }
                component.append(a, term.coefficient());
            }
        }
    }
    LOGGING_PRINTLN_AT(1, "dphi=" << dphi);
    return dphi;
}

Vector<ValidatedDifferential>
    flow_differential(const Vector<GradedValidatedDifferential>& dphic, const Vector<GradedValidatedDifferential>& dphib,
                      DegreeType so, DegreeType to) {
    Vector<GradedValidatedDifferential> gdphi = graded_flow_differential(dphic, dphib, so, to);
    return differential(gdphi, dphic.size(), so, to);
}

FlowStepTaylorModelType make_taylor_function_model(const Vector<Differential<FloatBounds<DP>>>& df, const ExactBoxType& dom, Sweeper<FloatDP> swp) {
    // Flow differentials and their joined domain are constructed with the same arguments.
    const SizeType rs = df.size();
    const SizeType as = dom.dimension();
    const DegreeType deg = df.degree();
    FlowStepTaylorModelType tf(rs, dom, swp);

    Vector<Differential<FloatBounds<DP>>> ds = scale(Differential<FloatBounds<DP>>::variables(deg, Vector<FloatBounds<DP>>(as, dp)), dom);
    LOGGING_PRINTLN_AT(1, "ds=" << ds << "\rs");
    // Degree-zero differentials are constant under scaling. Differential
    // composition requires positive degree, so keep those constants directly.
    Vector<Differential<FloatBounds<DP>>> dfs = deg == 0u ? df : compose(df, ds);

    for (SizeType i = 0; i != rs; ++i) {
        ValidatedTaylorModelDP& model = tf.model(i);
        Expansion<MultiIndex, FloatDP>& expansion = model.expansion();
        FloatDPError& error = model.error();
        error = 0u;
        expansion.reserve(dfs[i].expansion().number_of_nonzeros());

        typename Differential<FloatDPBounds>::ConstIterator iter = dfs[i].begin();
        while (iter != dfs[i].end()) {
            const MultiIndex a = iter->index();
            FloatDPBounds coef = iter->coefficient();
            FloatDP x = coef.value();
            error += coef.error();
            expansion.append(a, x);
            ++iter;
        }
        model.cleanup();
    }
    return tf;
}

FlowStepTaylorModelType make_taylor_function_model_diagonal_scaling(
    const Vector<Differential<FloatBounds<DP>>>& df,
    const ExactBoxType& dom,
    Sweeper<FloatDP> swp) {
    // Flow differentials and their joined domain are constructed with the same arguments.
    const SizeType rs = df.size();
    const SizeType as = dom.dimension();
    const DegreeType deg = df.degree();
    FlowStepTaylorModelType tf(rs, dom, swp);

    Vector<Differential<FloatBounds<DP>>> ds =
        scale(
            Differential<FloatBounds<DP>>::variables(
                deg, Vector<FloatBounds<DP>>(as, dp)),
            dom);

    Array<Array<FloatDPBounds>> powers(
        as, Array<FloatDPBounds>(deg + 1u, FloatDPBounds(0, dp)));
    for (SizeType k = 0u; k != as; ++k) {
        powers[k][0u] = FloatDPBounds(1, dp);
        if (deg != 0u) {
            powers[k][1u] = ds[k].gradient(k);
            for (DegreeType j = 2u; j <= deg; ++j) {
                powers[k][j] = powers[k][j - 1u] * powers[k][1u];
            }
        }
    }

    for (SizeType i = 0u; i != rs; ++i) {
        ValidatedTaylorModelDP& model = tf.model(i);
        Expansion<MultiIndex, FloatDP>& expansion = model.expansion();
        FloatDPError& error = model.error();
        error = 0u;
        expansion.reserve(df[i].expansion().number_of_nonzeros());

        typename Differential<FloatDPBounds>::ConstIterator iter = df[i].begin();
        while (iter != df[i].end()) {
            const MultiIndex a = iter->index();
            FloatDPBounds coef(1, dp);
            for (SizeType k = 0u; k != as; ++k) {
                coef = coef * powers[k][a[k]];
            }
            coef = coef * iter->coefficient();
            FloatDP x = coef.value();
            error += coef.error();
            expansion.append(a, x);
            ++iter;
        }
        model.cleanup();
    }
    return tf;
}

FlowStepTaylorModelType flow_function(const Vector<Differential<FloatBounds<DP>>>& dphi, const ExactBoxType& domx, const ExactIntervalType& domt, const ExactBoxType& doma, Sweeper<FloatDP> swp) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::FlowAssembly);
    StepSizeType t = static_cast<StepSizeType>(domt.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(domt.upper_bound()) - t;
    ExactIntervalType wdt(t - h, t + h);

    FlowStepTaylorModelType wide_model =
        make_taylor_function_model(dphi, join(domx, wdt, doma), swp);

    FlowStepTaylorModelType result =
        restriction(wide_model, join(domx, domt, doma));

    return result;
}

// Experimental evaluator for an affine-preconditioned vector field which keeps
// the original physical Procedure intact.  Instead of first constructing the
// dense local function g(y)=A^{-1}f(c+Ay), transform the graded arguments to
// physical coordinates, evaluate the original sparse Procedure, and transform
// only its result back to local coordinates.  This is a diagnostic path used
// to separate expression densification from the graded-differential
// representation itself. The same coefficient evaluator is now also used
// by the configured fixed-order SERIES capability.
Void graded_flow_iterate_affine_procedure(
    const Vector<ValidatedProcedure>& physical_p,
    const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& A,
    const Matrix<FloatDPBounds>& inverse_A,
    Vector<GradedValidatedDifferential>& local_fy,
    Vector<GradedValidatedDifferential>& physical_fy,
    List<GradedValidatedDifferential>& physical_tmp,
    Vector<GradedValidatedDifferential>& local_yta,
    const Vector<ValidatedNumericType>* direct_physical_values,
    const char* diagnostic_branch,
    DegreeType diagnostic_iteration,
    bool diagnostics) {
    const SizeType n = physical_p.result_size();
    // preconditioned_step() validates the autonomous field, local domain and square map.
    // graded_flow_init constructs n local arguments; inverse(A) is n by n.

    Vector<GradedValidatedDifferential> physical_yta(local_yta);

    // Build c+A*y coefficient by coefficient.  Doing this directly on the
    // Differential coefficients preserves the affine dependence instead of
    // compiling it into a denser Procedure in the rotated variables.
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType k = 0u; k != local_yta[i].size(); ++k) {
            ValidatedDifferential d = nul(local_yta[0u][k]);
            if (k == 0u && direct_physical_values != nullptr) {
                // Keep the already validated physical flow-box value instead
                // of interval-mapping the local axis-aligned box back through
                // A.  Retain the local-coordinate gradient A so only the
                // zero-order box wrapping is removed by this diagnostic.
                Covector<FloatDPBounds> gradient(n, FloatDPBounds(0, dp));
                for (SizeType j = 0u; j != n; ++j) {
                    gradient[j] = FloatDPBounds(A[i][j]);
                }
                d = ValidatedDifferential::affine(
                    n, d.degree(), (*direct_physical_values)[i], gradient);
            } else {
                if (k == 0u) {
                    d += FloatDPBounds(centre[i]);
                }
                for (SizeType j = 0u; j != n; ++j) {
                    d += local_yta[j][k] * FloatDPBounds(A[i][j]);
                }
            }
            physical_yta[i][k] = d;
        }
    }

    Ariadne::compute_procedure(
        physical_p, physical_fy, physical_tmp, physical_yta);

    // Transform only the current temporal coefficient of f back with A^{-1}.
    // local_fy stores the previous temporal coefficients and receives one new
    // coefficient on each call, exactly like compute_procedure does in the
    // ordinary graded iterator.
    for (SizeType i = 0u; i != n; ++i) {
        ValidatedDifferential gi = nul(physical_fy[0u].back());
        for (SizeType j = 0u; j != n; ++j) {
            gi += physical_fy[j].back() * inverse_A[i][j];
        }
        local_fy[i].append(gi);
    }

    // Do not inspect coefficient magnitudes on the production path.
    if (diagnostics) {
        auto differential_coefficient_mag =
            [](const ValidatedDifferential& d) {
                auto r = mag(d.value());
                for (const auto& term: d.expansion()) {
                    r = max(r, mag(term.coefficient()));
                }
                return r;
            };
        auto graded_mag =
            [&](const GradedValidatedDifferential& g) {
                auto r = differential_coefficient_mag(g[0u]);
                for (SizeType k = 1u; k != g.size(); ++k) {
                    r = max(r, differential_coefficient_mag(g[k]));
                }
                return r;
            };
        auto vector_mag =
            [&](const Vector<GradedValidatedDifferential>& w) {
                auto r = graded_mag(w[0u]);
                for (SizeType i = 1u; i != w.size(); ++i) {
                    r = max(r, graded_mag(w[i]));
                }
                return r;
            };
        LOGGING_PRINTLN_AT(1, "[AffineProcedureIterationDiagnostic]"
                                  << " branch=" << diagnostic_branch
                                  << " iteration=" << diagnostic_iteration
                                  << " physical_f_coeff_mag=" << vector_mag(physical_fy)
                                  << " local_f_coeff_mag=" << vector_mag(local_fy));
    }

    for (SizeType i = 0u; i != n; ++i) {
        local_yta[i] = antidifferential(local_fy[i]);
    }
}

} // namespace

std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP> graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field,
    const Matrix<FloatDPBounds>& linear,
    const ExactBoxType& initial,
    const ExactBoxType& parameters,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    DegreeType spatial_degree,
    DegreeType residual_degree) {
    const SizeType n = initial.dimension();
    const auto domain = product(initial, parameters);
    const Vector<ValidatedNumericType> x = cast_singleton(initial);
    const Vector<ValidatedNumericType> a = cast_singleton(parameters);
    const Vector<ValidatedProcedure> procedure(field);
    ValidatedDifferential dzero(domain.dimension(), spatial_degree, x.element_characteristics());
    GradedValidatedDifferential null(0u, dzero);
    Vector<GradedValidatedDifferential> state(0u, null), values(0u, null);
    List<GradedValidatedDifferential> temporaries;
    graded_flow_init(procedure, values, temporaries, state, midpoint(x),
                     FloatDPBounds(initial_time, dp), midpoint(a), spatial_degree, residual_degree);
    for (DegreeType k = 0u; k != residual_degree; ++k) {
        graded_flow_iterate(procedure, values, temporaries, state);
    }
    // Append only the last temporal degree using retained procedure temporaries.
    // Only the local temporal jet is computed; no full-step enclosure is asserted.
    Ariadne::compute_procedure(procedure, values, temporaries, state);
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP> forcing;
    forcing.reserve(static_cast<SizeType>(residual_degree) + 1u);
    FloatDPBounds weight(1u, dp);
    for (DegreeType k = 0u; k <= residual_degree; ++k) {
        if (k != 0u) {
            weight *= FloatDPBounds(duration, dp) * FloatDPBounds(static_cast<unsigned>(k), dp);
        }
        Vector<ValidatedDifferential> residual(n, dzero);
        for (SizeType row = 0u; row != n; ++row) {
            ValidatedDifferential coefficient = values[row][k];
            for (SizeType col = 0u; col != n; ++col) {
                coefficient -= state[col][k] * linear[row][col];
            }
            residual[row] = coefficient * weight;
        }
        forcing.push_back(make_taylor_function_model(residual, domain, sweeper));
    }
    return forcing;
}

namespace {

// Implementation-only diagnostics for the fixed-order polynomial recurrence.
// These types/functions deliberately have translation-unit-local linkage.
struct CentrePolynomialRecurrenceResult {
    ValidatedVectorMultivariateTaylorFunctionModelDP polynomial;
    std::optional<ValidatedVectorMultivariateTaylorFunctionModelDP> defect;
    Vector<FloatDPBounds> direct_defect_range;
    Bool exact_polynomial_available;
    DegreeType exact_polynomial_degree;
    Vector<FloatDPBounds> exact_polynomial_defect_range;
};

Bool polynomial_procedure_degree(
    const Vector<ValidatedProcedure>& p,
    DegreeType& result_degree) {
    std::vector<DegreeType> degrees(p._instructions.size(), 0u);
    for (SizeType j = 0u; j != p._instructions.size(); ++j) {
        const ProcedureInstruction& ins = p._instructions[j];
        switch (ins.op().code()) {
            case OperatorCode::CNST:
                degrees[j] = 0u;
                break;
            case OperatorCode::VAR:
                degrees[j] = 1u;
                break;
            case OperatorCode::ADD:
            case OperatorCode::SUB:
                degrees[j] = std::max(degrees[ins.arg1()], degrees[ins.arg2()]);
                break;
            case OperatorCode::MUL:
                degrees[j] = degrees[ins.arg1()] + degrees[ins.arg2()];
                break;
            case OperatorCode::DIV:
                if (degrees[ins.arg2()] != 0u) {
                    return false;
                }
                degrees[j] = degrees[ins.arg1()];
                break;
            case OperatorCode::POS:
            case OperatorCode::NEG:
            case OperatorCode::HLF:
                degrees[j] = degrees[ins.arg()];
                break;
            case OperatorCode::SQR:
                degrees[j] = 2u * degrees[ins.arg()];
                break;
            case OperatorCode::POW:
                // Keep the first rigorous prototype deliberately narrow.
                // Van der Pol only needs SQR; general integer powers can be
                // added once their Differential evaluation path is tested.
                return false;
            default:
                return false;
        }
    }
    result_degree = 0u;
    for (SizeType i = 0u; i != p.result_size(); ++i) {
        result_degree = std::max(result_degree, degrees[p._results[i]]);
    }
    return true;
}

Bool evaluate_polynomial_procedure(
    const Vector<ValidatedProcedure>& p,
    const Vector<ValidatedDifferential>& x,
    Vector<ValidatedDifferential>& result) {
    const ValidatedDifferential zero_differential = x.zero_element();
    List<ValidatedDifferential> values(
        p.temporaries_size(), zero_differential);

    for (SizeType j = 0u; j != p._instructions.size(); ++j) {
        const ProcedureInstruction& ins = p._instructions[j];
        switch (ins.op().code()) {
            case OperatorCode::CNST:
                values[j] = zero_differential.create_constant(
                    p._constants[ins.val()].get(dp));
                break;
            case OperatorCode::VAR:
                values[j] = x[ins.ind()];
                break;
            case OperatorCode::ADD:
                values[j] = values[ins.arg1()] + values[ins.arg2()];
                break;
            case OperatorCode::SUB:
                values[j] = values[ins.arg1()] - values[ins.arg2()];
                break;
            case OperatorCode::MUL:
                values[j] = values[ins.arg1()] * values[ins.arg2()];
                break;
            case OperatorCode::DIV:
                values[j] = values[ins.arg1()] / values[ins.arg2()];
                break;
            case OperatorCode::POS:
                values[j] = +values[ins.arg()];
                break;
            case OperatorCode::NEG:
                values[j] = -values[ins.arg()];
                break;
            case OperatorCode::HLF:
                values[j] = hlf(values[ins.arg()]);
                break;
            case OperatorCode::SQR:
                values[j] = sqr(values[ins.arg()]);
                break;
            default:
                return false;
        }
    }

    for (SizeType i = 0u; i != result.size(); ++i) {
        result[i] = values[p._results[i]];
    }
    return true;
}

} // namespace

namespace {

CentrePolynomialRecurrenceResult
    graded_series_centre_polynomial_step(
        const Vector<ValidatedProcedure>& p,
        const ExactBoxType& domx,
        const ExactIntervalType& domt,
        const Sweeper<FloatDP>& sweeper,
        DegreeType so,
        DegreeType to,
        Bool compute_exact_polynomial_diagnostic) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::CentreProposal);
    const SizeType n = domx.dimension();
    ExactBoxType doma;
    Vector<ValidatedNumericType> dx = cast_singleton(domx);
    Vector<ValidatedNumericType> mdx = midpoint(dx);
    Vector<ValidatedNumericType> da;
    StepSizeType t = static_cast<StepSizeType>(domt.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(domt.upper_bound()) - t;
    ExactIntervalType widt(t - h, t + h);
    Scalar<ValidatedNumericType> mdt = midpoint(cast_singleton(widt));

    ValidatedDifferential dzero(n, so, dx.element_characteristics());
    GradedValidatedDifferential null(0u, dzero);
    Vector<GradedValidatedDifferential> dphic(0u, null), fdphic(0u, null);
    List<GradedValidatedDifferential> tmpdphic;

    Ariadne::graded_flow_init(
        p, fdphic, tmpdphic, dphic, mdx, mdt, da, so, to);

    for (DegreeType i = 0u; i != to; ++i) {
        graded_flow_iterate(p, fdphic, tmpdphic, dphic);
    }

    // Use the centre branch for every retained coefficient, including the
    // highest temporal/spatial terms.  This is intentionally not a validated
    // flow enclosure; it is the polynomial candidate whose residual we want
    // to measure before attaching a separate validated remainder.
    Vector<ValidatedDifferential> dphi =
        flow_differential(dphic, dphic, so, to);

    FlowStepTaylorModelType polynomial =
        flow_function(dphi, domx, domt, doma, sweeper);

    // The production certificate evaluates the exact retained polynomial
    // directly. Do not construct the truncated recurrence defect unless
    // it has been requested for comparison.
    if (!compute_exact_polynomial_diagnostic) {
        return CentrePolynomialRecurrenceResult{
            std::move(polynomial), std::nullopt,
            Vector<FloatDPBounds>(n, FloatDPBounds(0, dp)), false, 0u,
            Vector<FloatDPBounds>(n, FloatDPBounds(0, dp))};
    }

    // At exit from the centre recurrence, dphic=P_m while fdphic/tmpdphic
    // are exactly the incremental Procedure state for g(P_{m-1}).  Advancing
    // that retained state once with P_m appends only the new degree and yields
    // g(P_m), avoiding a complete degree-by-degree replay.
    Vector<GradedValidatedDifferential> final_f = fdphic;
    List<GradedValidatedDifferential> final_tmp = tmpdphic;
    Ariadne::compute_procedure(p, final_f, final_tmp, dphic);

    Vector<ValidatedDifferential> recurrence_field_differential =
        differential(final_f, n, so, to);

    // Build the validated residual on the widened Taylor domain and restrict
    // only after subtraction.  Both operands are materialised separately, so
    // their existing Taylor-model Error budgets are preserved; only the order
    // of subtraction and restriction changes.  The preceding restriction
    // audit showed that separate restriction inhibits cancellation.
    Vector<ValidatedDifferential> derivative_dphi = derivative(dphi, n);
    const ExactBoxType wide_domain = join(domx, widt, doma);
    const ExactBoxType forward_domain = join(domx, domt, doma);

    FlowStepTaylorModelType wide_derivative =
        make_taylor_function_model(derivative_dphi, wide_domain, sweeper);

    FlowStepTaylorModelType wide_field =
        make_taylor_function_model_diagonal_scaling(
            recurrence_field_differential, wide_domain, sweeper);

    FlowStepTaylorModelType wide_validated_defect = wide_derivative;
    for (SizeType i = 0u; i != n; ++i) {
        wide_validated_defect.model(i) =
            wide_derivative.model(i) - wide_field.model(i);
    }

    FlowStepTaylorModelType defect =
        restriction(wide_validated_defect, forward_domain);

    // Keep the cheaper materialise-after-subtraction construction only
    // when diagnostics are explicitly enabled.  Do not even instantiate a
    // stopwatch in clean runs: this block is not part of production
    // certification.
    Vector<FloatDPBounds> direct_defect_range(
        n, FloatDPBounds(0, dp));
    if (compute_exact_polynomial_diagnostic) {
        Vector<ValidatedDifferential> direct_defect_differential =
            derivative_dphi - recurrence_field_differential;
        FlowStepTaylorModelType direct_wide_defect =
            make_taylor_function_model(
                direct_defect_differential, wide_domain, sweeper);
        Vector<FloatDPBounds> forward_half_box(
            direct_wide_defect.argument_size(), FloatDPBounds(-1, 1, dp));
        forward_half_box[n] = FloatDPBounds(0, 1, dp);
        for (SizeType i = 0u; i != n; ++i) {
            direct_defect_range[i] = evaluate(
                direct_wide_defect.model(i), forward_half_box);
        }
    }

    // For polynomial vector fields we can remove the unresolved truncation
    // question entirely: determine the algebraic degree of the Procedure,
    // pad P with structural zero coefficients to the full composition degree,
    // and evaluate the Procedure with Differential arithmetic at that degree.
    // Since only polynomial operations are admitted by the degree analyser,
    // no composition terms are then truncated.
    DegreeType vector_field_degree = 0u;
    Bool exact_polynomial_available =
        polynomial_procedure_degree(p, vector_field_degree);
    DegreeType exact_polynomial_degree = 0u;
    Vector<FloatDPBounds> exact_polynomial_defect_range(
        n, FloatDPBounds(0, dp));
    if (exact_polynomial_available && compute_exact_polynomial_diagnostic) {
        exact_polynomial_degree = static_cast<DegreeType>(
            vector_field_degree * dphi.degree());
        Vector<ValidatedDifferential> padded_dphi(
            n, [&](SizeType i) {
                return ValidatedDifferential(
                    dphi[i].expansion(), exact_polynomial_degree);
            });
        Vector<ValidatedDifferential> exact_field(
            p.result_size(), padded_dphi.zero_element());
        // The degree analyser admitted exactly the operators implemented by
        // this evaluator, so evaluation cannot report an unsupported operator.
        (void)evaluate_polynomial_procedure(p, padded_dphi, exact_field);

        {
            Vector<ValidatedDifferential> derivative_dphi_exact =
                derivative(dphi, n);
            Vector<ValidatedDifferential> padded_derivative(
                n, [&](SizeType i) {
                    return ValidatedDifferential(
                        derivative_dphi_exact[i].expansion(),
                        exact_polynomial_degree);
                });
            Vector<ValidatedDifferential> exact_defect =
                padded_derivative - exact_field;

            FlowStepTaylorModelType exact_wide_defect =
                make_taylor_function_model(
                    exact_defect, join(domx, widt, doma), sweeper);
            Vector<FloatDPBounds> exact_forward_half_box(
                exact_wide_defect.argument_size(), FloatDPBounds(-1, 1, dp));
            exact_forward_half_box[n] = FloatDPBounds(0, 1, dp);
            for (SizeType i = 0u; i != n; ++i) {
                exact_polynomial_defect_range[i] = evaluate(
                    exact_wide_defect.model(i), exact_forward_half_box);
            }
        }
    }
    if (!compute_exact_polynomial_diagnostic) {
        exact_polynomial_available = false;
    }

    return CentrePolynomialRecurrenceResult{
        std::move(polynomial), std::move(defect),
        std::move(direct_defect_range),
        exact_polynomial_available,
        exact_polynomial_degree,
        std::move(exact_polynomial_defect_range)};
}

// Materialization is a proposal optimization, never a proof of derivatives
// of an unknown patch remainder. A patch is constructed on the known flow
// bound; its coefficients may propose any polynomial, but the certificate
// below always receives the original field.
ValidatedVectorMultivariateFunction graded_gronwall_proposal_field(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field,
    const UpperBoxType& bound) {
    if (solver.candidate_construction() == GradedTaylorSeriesCandidate::DIRECT) {
        return field;
    }
    if (solver.candidate_construction() != GradedTaylorSeriesCandidate::TAYLOR_PATCH) {
        throw std::invalid_argument("Physical affine patch proposal requires the explicit affine hybrid kernel");
    }
    const auto domain = cast_exact_box(bound);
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
ValidatedVectorMultivariateFunction graded_physical_affine_proposal_field(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& physical_field,
    const PreconditionedTaylorSeriesState& previous, const UpperBoxType& bound) {
    const auto domain = cast_exact_box(bound);
    if (domain.is_empty() || !domain.is_bounded()) {
        throw FlowTimeStepException("Affine Taylor candidate requires a finite nonempty flow bound");
    }
    const auto& factory = solver.function_factory();
    const auto n = previous.centre().size();
    const auto& A = previous.linear_map();
    const auto inverse_A = inverse(A);
    const auto y = factory.create_identity(domain);
    auto x_of_y = factory.create_zeros(n, domain);
    for (SizeType i = 0u; i != n; ++i) {
        x_of_y[i] = factory.create_constant(domain, previous.centre()[i]);
        for (SizeType j = 0u; j != n; ++j) {
            x_of_y[i] = x_of_y[i] + y[j]*FloatDPBounds(A[i][j]);
        }
    }
    const ValidatedVectorMultivariateFunctionPatch physical_patch = compose(physical_field, x_of_y);
    auto local_patch = factory.create_zeros(n, domain);
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            local_patch[i] = local_patch[i] + physical_patch[j]*inverse_A[i][j];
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
std::optional<FlowStepTaylorModelType> certify_graded_gronwall_candidate(
    const ValidatedVectorMultivariateFunction& f,
    const ExactBoxType& initial, const ExactIntervalType& time,
    const UpperBoxType& bound, const ValidatedFunctionPatchFactory& factory,
    FlowStepTaylorModelType candidate, const char** diagnostic_status = nullptr,
    bool allow_jacobian_extension = false,
    IntegrationDetail::GradedGronwallCertificateTerms* terms = nullptr,
    Matrix<FloatDPBounds>* comparison = nullptr,
    const Sweeper<FloatDP>* residual_sweeper = nullptr,
    const ValidatedVectorMultivariateFunction* residual_physical_field = nullptr,
    const PreconditionedTaylorSeriesState* residual_frame = nullptr) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::GronwallCertificate);
    const auto reject = [&](const char* reason) -> std::optional<FlowStepTaylorModelType> {
        if (diagnostic_status != nullptr) { *diagnostic_status = reason; }
        return std::nullopt;
    };
    const SizeType n = initial.dimension();
    if (n == 0u || f.argument_size() != n || f.result_size() != n ||
        bound.dimension() != n || candidate.argument_size() != n+1u) {
        return reject("invalid-dimensions");
    }
    const auto exact_bound = cast_exact_box(bound);
    if (!definitely(subset(initial, exact_bound))) {
        return reject("initial-outside-bound");
    }
    for (SizeType i = 0u; i != n; ++i) {
        candidate.model(i).clobber();
    }
    const UpperBoxType polynomial_range(candidate.range());
    const bool contained = definitely(subset(polynomial_range, exact_bound));
    if (!contained && !allow_jacobian_extension) {
        return reject("polynomial-outside-bound");
    }
    const UpperBoxType jacobian_box = contained ? bound : hull(bound, polynomial_range);
    const auto exact_jacobian_box = cast_exact_box(jacobian_box);
    if (exact_jacobian_box.is_empty() || !exact_jacobian_box.is_bounded()) {
        return reject("nonfinite-jacobian-domain");
    }
    const ValidatedVectorMultivariateFunctionPatch initial_polynomial =
        partial_evaluate(candidate, n, StepSizeType(time.lower_bound()));
    const ValidatedVectorMultivariateFunctionPatch initial_defect =
        initial_polynomial - factory.create_identity(initial);
    const auto initial_ranges = initial_defect.range();
    // Change only the calculus used to evaluate the already retained point
    // polynomial. set_properties replaces the sweeper, without sweeping or
    // changing any retained coefficients. Keep the output candidate unchanged.
    std::optional<FlowStepTaylorModelType> evaluation;
    if (residual_sweeper != nullptr) {
        evaluation.emplace(candidate);
        evaluation->set_properties(*residual_sweeper);
    }
    const auto& polynomial = evaluation.has_value() ? *evaluation : candidate;
    const Vector<ValidatedTaylorModelDP> field_models = [&] {
        if (residual_physical_field == nullptr || residual_frame == nullptr) {
            return f(polynomial.models());
        }
        // Evaluate the actual physical function on c+A*P before the
        // validated inverse transformation. No derivative of a patch
        // remainder is used, and the Jacobian below is still that of f.
        const auto& A = residual_frame->linear_map();
        const auto inv = inverse(A);
        const auto& models = polynomial.models();
        auto physical = models;
        for (SizeType i = 0u; i != n; ++i) {
            auto value = models[0u].create_constant(FloatDPBounds(residual_frame->centre()[i]));
            for (SizeType j = 0u; j != n; ++j) {
                if (A[i][j].get_d() != 0.0) {
                    value = value + models[j]*FloatDPBounds(A[i][j]);
                }
            }
            physical.set(i, value);
        }
        const Vector<ValidatedTaylorModelDP> evaluated = (*residual_physical_field)(physical);
        auto local = models;
        for (SizeType i = 0u; i != n; ++i) {
            auto value = models[0u].create_zero();
            for (SizeType j = 0u; j != n; ++j) {
                value = value + evaluated[j]*inv[i][j];
            }
            local.set(i, value);
        }
        return local;
    }();
    const Vector<ValidatedNumericType> bound_values = cast_singleton(jacobian_box);
    const Vector<ValidatedDifferential> jacobian = f.differential(bound_values, 1u);
    const StepSizeType h = StepSizeType(time.upper_bound())-StepSizeType(time.lower_bound());
    const FloatDP H = FloatDPBounds(h, dp).upper_raw();
    const FloatDP zero_bound(0u, dp);
    if (!(H > zero_bound) || !is_finite(H)) {
        return reject("nonpositive-or-nonfinite-duration");
    }
    Vector<FloatDP> q(n, zero_bound), rows(n, zero_bound);
    FloatDP Q = zero_bound, L = zero_bound;
    for (SizeType i = 0u; i != n; ++i) {
        const ValidatedTaylorModelDP residual =
            derivative(polynomial.get(i), n).model()-field_models[i];
        const FloatDP initial_error = mag(initial_ranges[i]).raw();
        const FloatDP residual_error = mag(residual.range()).raw();
        q[i] = add(up, initial_error, mul(up, H, residual_error));
        for (SizeType j = 0u; j != n; ++j) {
            const auto entry = jacobian[i].gradient()[j];
            rows[i] = add(up, rows[i], mag(entry).raw());
            if (comparison != nullptr) {
                (*comparison)[i][j] = FloatDPBounds(i == j
                    ? FloatDPBounds(entry).upper_raw() : mag(entry).raw());
            }
        }
        if (terms != nullptr) {
            terms->initial_defect.push_back(initial_error);
            terms->residual.push_back(residual_error);
            terms->row_norm.push_back(rows[i]);
            terms->upper_diagonal.push_back(FloatDPBounds(jacobian[i].gradient()[i]).upper_raw());
        }
        if (!is_finite(q[i]) || !is_finite(rows[i])) {
            return reject("nonfinite-defect-or-jacobian");
        }
        Q = max(Q, q[i]);
        L = max(L, rows[i]);
    }
    const FloatDP U = mul(up, exp(up, mul(up, L, H)), Q);
    if (!is_finite(U)) {
        return reject("nonfinite-gronwall-radius");
    }
    for (SizeType i = 0u; i != n; ++i) {
        const FloatDP radius = min(U, add(up, q[i], mul(up, mul(up, H, rows[i]), U)));
        candidate.model(i).set_error(Error<FloatDP>(radius));
        if (terms != nullptr) { terms->radius.push_back(radius); }
    }
    if (diagnostic_status != nullptr) { *diagnostic_status = contained ? "certified" : "certified-expanded-jacobian"; }
    return candidate;
}

// A proposal patch is never the field used by the certificate. Keep
// construction and local acceptance shared by strict and fallback modes.
// Use the same raw reconstruction as the common affine acceptance path.
ValidatedVectorMultivariateFunctionPatch raw_gronwall_physical_image(
    const FlowStepTaylorModelType& local, const PreconditionedTaylorSeriesState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    const auto n = previous.centre().size();
    auto physical = factory.create_zeros(n, local.domain());
    for (SizeType i = 0u; i != n; ++i) {
        physical[i] = factory.create_constant(local.domain(), previous.centre()[i]);
        for (SizeType j = 0u; j != n; ++j) {
            if (previous.linear_map()[i][j].get_d() != 0.0) {
                physical[i] = physical[i] + local[j]*FloatDPBounds(previous.linear_map()[i][j]);
            }
        }
    }
    return physical;
}

void sample_rejected_gronwall_residual(
    IntegrationDetail::AffineStepProfile& profile,
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& transformed,
    const ValidatedVectorMultivariateFunction& physical_field,
    const ExactBoxType& initial, const ExactIntervalType& time,
    const UpperBoxType& bound, const PreconditionedTaylorSeriesState& previous,
    const ExactDouble& physical_error, const FlowStepTaylorModelType& candidate,
    const StepSizeType& initial_time) {
    using Clock = std::chrono::steady_clock;
    const auto rejection = profile.events[static_cast<std::size_t>(
        IntegrationDetail::AffineProfileEvent::GronwallLocalRejected)];
    // First rejection and every 64th thereafter. Limit diagnostic work
    // independently of trajectory length.
    if (profile.residual_samples.size() >= 16u || (rejection-1u)%64u != 0u) { return; }
    IntegrationDetail::AffineProfileTimer timing(IntegrationDetail::AffineProfileStage::RejectedCandidateResidualProbe);
    // Keep diagnostic certificate calls out of the production stage counters.
    const IntegrationDetail::ScopedAffineStepProfile suspended(nullptr);
    IntegrationDetail::AffineStepProfile::ResidualSample sample;
    sample.rejection = rejection;
    sample.initial_time = initial_time.get_d();
    sample.duration = (StepSizeType(time.upper_bound())-StepSizeType(time.lower_bound())).get_d();
    const auto& factory = solver.function_factory();
    const Sweeper<FloatDP> higher_degree = GradedSweeper<FloatDP>(dp, 15u);
    for (std::size_t mode = 0u; mode != sample.observations.size(); ++mode) {
        auto& observation = sample.observations[mode];
        observation.evaluation = mode == 0u ? "transformed-default" :
            mode == 1u ? "transformed-degree15" :
            mode == 2u ? "physical-default" : "physical-degree15";
        const auto started = Clock::now();
        std::optional<FlowStepTaylorModelType> alternative;
        if (mode == 0u) {
            observation.status = "certified";
            alternative = candidate;
        } else {
            alternative = certify_graded_gronwall_candidate(transformed, initial, time, bound,
                factory, candidate, &observation.status, true, nullptr, nullptr,
                mode == 1u || mode == 3u ? &higher_degree : nullptr,
                mode >= 2u ? &physical_field : nullptr, mode >= 2u ? &previous : nullptr);
        }
        if (alternative.has_value()) {
            const auto physical = raw_gronwall_physical_image(*alternative, previous, factory);
            const auto& native = dynamic_cast<const FlowStepTaylorModelType&>(physical.reference());
            observation.local_error = alternative->error().raw().get_d();
            observation.physical_error = native.error().raw().get_d();
            observation.local_ok = definitely(alternative->error() <= solver.step_maximum_error());
            observation.physical_ok = definitely(physical.error() <= physical_error);
        }
        observation.seconds = std::chrono::duration<double>(Clock::now()-started).count();
    }
    profile.residual_samples.push_back(std::move(sample));
}

std::optional<FlowStepTaylorModelType> try_graded_gronwall_step(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const ExactIntervalType& time, const UpperBoxType& bound,
    const PreconditionedTaylorSeriesState* previous = nullptr,
    const ExactDouble* physical_error = nullptr,
    const ValidatedVectorMultivariateFunction* physical_field = nullptr,
    const StepSizeType& initial_time = StepSizeType(0u)) {
    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    IntegrationDetail::AffineProfileTimer preparation(IntegrationDetail::AffineProfileStage::ProposalPreparation);
    const auto proposal_field = [&] {
        if (solver.candidate_construction() == GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH) {
            if (previous == nullptr || physical_field == nullptr) {
                throw std::invalid_argument("Physical affine patch proposal requires an affine frame and physical field");
            }
            return graded_physical_affine_proposal_field(solver, *physical_field, *previous, bound);
        }
        return graded_gronwall_proposal_field(solver, field, bound);
    }();
    const Vector<ValidatedProcedure> procedure(proposal_field);
    preparation.stop();
    auto recurrence = graded_series_centre_polynomial_step(
        procedure, initial, time, solver.sweeper(), solver.minimum_spacial_order(),
        solver.minimum_temporal_order(), false);
    const auto residual_degree = solver.gronwall_residual_evaluation_degree();
    std::optional<Sweeper<FloatDP>> residual_sweeper;
    if (residual_degree != 0u) { residual_sweeper.emplace(GradedSweeper<FloatDP>(dp, residual_degree)); }
    auto candidate = certify_graded_gronwall_candidate(field, initial, time, bound,
        solver.function_factory(), std::move(recurrence.polynomial), nullptr, true, nullptr, nullptr,
        residual_sweeper.has_value() ? &*residual_sweeper : nullptr);
    if (!candidate.has_value()) {
        record_affine_profile_event(AffineProfileEvent::GronwallUncertified);
        return std::nullopt;
    }
    if (!definitely(candidate->error() <= solver.step_maximum_error())) {
        record_affine_profile_event(AffineProfileEvent::GronwallLocalRejected);
        // Observe the raw physical reach of rejected affine candidates.
        // Match the common reconstruction arithmetic, but do not restore
        // stationary rows or test an endpoint. This never changes acceptance.
        if (previous != nullptr && physical_error != nullptr &&
            IntegrationDetail::ScopedAffineStepProfile::current() != nullptr) {
            IntegrationDetail::AffineProfileTimer probe(IntegrationDetail::AffineProfileStage::RejectedCandidatePhysicalProbe);
            const auto physical = raw_gronwall_physical_image(*candidate, *previous, solver.function_factory());
            record_affine_profile_event(definitely(physical.error() <= *physical_error)
                ? AffineProfileEvent::RejectedCandidateRawPhysicalReachPass
                : AffineProfileEvent::RejectedCandidateRawPhysicalReachFail);
            probe.stop();
            auto* profile = IntegrationDetail::ScopedAffineStepProfile::current();
            if (profile->compare_rejected_residuals && physical_field != nullptr) {
                sample_rejected_gronwall_residual(*profile, solver, field, *physical_field,
                    initial, time, bound, *previous, *physical_error, *candidate, initial_time);
            }
        }
        return std::nullopt;
    }
    record_affine_profile_event(AffineProfileEvent::GronwallLocalAccepted);
    return candidate;
}

} // namespace

IntegrationDetail::GradedGronwallProbe IntegrationDetail::probe_graded_gronwall(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& initial, const StepSizeType& duration,
    const UpperBoxType& bound, bool allow_jacobian_extension) {
    using Clock = std::chrono::steady_clock;
    GradedGronwallProbe result;
    if (solver.minimum_spacial_order() != solver.maximum_spacial_order() ||
        solver.minimum_temporal_order() != solver.maximum_temporal_order() ||
        !(duration > StepSizeType(0u)) ||
        field.argument_size() != initial.dimension() || field.result_size() != initial.dimension()) {
        result.status = "unsupported-probe";
        return result;
    }
    const ExactIntervalType time(0u, duration);
    const auto start = Clock::now();
    const auto proposal_field = graded_gronwall_proposal_field(solver, field, bound);
    const auto materialized = Clock::now();
    auto recurrence = graded_series_centre_polynomial_step(
        Vector<ValidatedProcedure>(proposal_field), initial, time, solver.sweeper(),
        solver.minimum_spacial_order(), solver.minimum_temporal_order(), false);
    const auto generated = Clock::now();
    const auto residual_degree = solver.gronwall_residual_evaluation_degree();
    std::optional<Sweeper<FloatDP>> residual_sweeper;
    if (residual_degree != 0u) { residual_sweeper.emplace(GradedSweeper<FloatDP>(dp, residual_degree)); }
    result.candidate = certify_graded_gronwall_candidate(field, initial, time, bound,
        solver.function_factory(), std::move(recurrence.polynomial), &result.status, allow_jacobian_extension,
        nullptr, nullptr, residual_sweeper.has_value() ? &*residual_sweeper : nullptr);
    const auto certified = Clock::now();
    result.materialization_seconds = std::chrono::duration<double>(materialized-start).count();
    result.recurrence_seconds = std::chrono::duration<double>(generated-materialized).count();
    result.certificate_seconds = std::chrono::duration<double>(certified-generated).count();
    return result;
}

IntegrationDetail::GradedGronwallCertificatePair IntegrationDetail::probe_graded_gronwall_certificate_pair(
    const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& physical_field,
    const ValidatedVectorMultivariateFunction& transformed,
    const PreconditionedTaylorSeriesState& frame, const StepSizeType& duration,
    const UpperBoxType& bound) {
    using Clock = std::chrono::steady_clock;
    GradedGronwallCertificatePair result;
    const auto& initial = frame.local_domain();
    const auto n = initial.dimension();
    if (n == 0u || solver.minimum_spacial_order() != solver.maximum_spacial_order() ||
        solver.minimum_temporal_order() != solver.maximum_temporal_order() ||
        !(duration > StepSizeType(0u)) || bound.dimension() != n ||
        physical_field.argument_size() != n || physical_field.result_size() != n ||
        transformed.argument_size() != n || transformed.result_size() != n) {
        result.rigorous.status = "unsupported-probe";
        result.historical.status = "unsupported-probe";
        return result;
    }
    const ExactIntervalType time(0u, duration);
    const auto start = Clock::now();
    const auto proposal = graded_physical_affine_proposal_field(solver, physical_field, frame, bound);
    const Vector<ValidatedProcedure> procedure(proposal);
    const auto materialized = Clock::now();
    auto recurrence = graded_series_centre_polynomial_step(procedure, initial, time, solver.sweeper(),
        solver.minimum_spacial_order(), solver.minimum_temporal_order(), false);
    const auto generated = Clock::now();
    const auto& factory = solver.function_factory();
    Matrix<FloatDPBounds> comparison(n, n, FloatDPBounds(0u, dp));
    // Both calls start with the identical polynomial, including the same
    // retained coefficients and domain. Each independently clobbers errors.
    result.rigorous.candidate = certify_graded_gronwall_candidate(transformed, initial, time, bound,
        factory, recurrence.polynomial, &result.rigorous.status, true, &result.rigorous_terms, &comparison);
    const auto certified = Clock::now();
    result.historical.candidate = certify_graded_gronwall_candidate(proposal, initial, time, bound,
        factory, std::move(recurrence.polynomial), &result.historical.status, false, &result.historical_terms);
    const auto historical_end = Clock::now();
    result.rigorous.materialization_seconds = std::chrono::duration<double>(materialized-start).count();
    result.rigorous.recurrence_seconds = std::chrono::duration<double>(generated-materialized).count();
    result.rigorous.certificate_seconds = std::chrono::duration<double>(certified-generated).count();
    result.historical.certificate_seconds = std::chrono::duration<double>(historical_end-certified).count();

    if (result.rigorous.candidate.has_value()) {
        // The hull already contains the true solution and retained polynomial,
        // so the comparison inequality is valid over the entire time slab.
        // Use a trial box larger than the scalar certificate; if the existing
        // comparison helper cannot validate a strict box, keep the scalar result.
        const auto radius = result.rigorous.candidate->error().raw();
        const auto trial_radius = mul(up, radius, FloatDP(2u, dp));
        const auto radii = certify_comparison_slab(comparison, result.rigorous_terms.initial_defect,
            result.rigorous_terms.residual, FloatDPBounds(duration, dp), trial_radius);
        if (radii.has_value()) {
            result.componentwise_candidate = result.rigorous.candidate;
            for (SizeType i = 0u; i != n; ++i) {
                const auto tighter = min(result.rigorous_terms.radius[i], radii->tube[i]);
                result.rigorous_terms.comparison_radius.push_back(tighter);
                result.componentwise_candidate->model(i).set_error(Error<FloatDP>(tighter));
            }
        }
    }
    result.comparison_seconds = std::chrono::duration<double>(Clock::now()-historical_end).count();
    return result;
}

namespace {

FlowStepTaylorModelType
    graded_series_flow_step_affine_procedure(
        const Vector<ValidatedProcedure>& physical_p,
        const Vector<FloatDP>& centre,
        const Matrix<FloatDP>& A,
        const Matrix<FloatDPBounds>& inverse_A,
        const ExactBoxType& domy,
        const ExactIntervalType& domt,
        const UpperBoxType& bndy,
        const UpperBoxType& physical_bounding_box,
        const Sweeper<FloatDP>& sweeper,
        DegreeType so,
        DegreeType to,
        bool diagnostics = true) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::SeriesRecurrence);
    const SizeType n = domy.dimension();
    // The caller supplies validated bounds for all trajectories starting
    // in the widened local initial box.

    Vector<ValidatedNumericType> dy = cast_singleton(domy);
    Scalar<ValidatedNumericType> dt = cast_singleton(domt);
    Vector<ValidatedNumericType> by = cast_singleton(bndy);
    Vector<ValidatedNumericType> physical_bounding_values =
        cast_singleton(physical_bounding_box);
    Vector<ValidatedNumericType> mdy = midpoint(dy);
    ExactBoxType doma;
    Vector<ValidatedNumericType> da;
    StepSizeType t = static_cast<StepSizeType>(domt.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(domt.upper_bound()) - t;
    ExactIntervalType widt(t - h, t + h);
    Scalar<ValidatedNumericType> mdt = midpoint(cast_singleton(widt));

    ValidatedDifferential dzero(n, so, dy.element_characteristics());
    GradedValidatedDifferential null(0u, dzero);
    Vector<GradedValidatedDifferential> dphic(0u, null), fdphic(0u, null);
    Vector<GradedValidatedDifferential> dphib(0u, null), fdphib(0u, null);
    List<GradedValidatedDifferential> unused_tmp_c, unused_tmp_b;

    Ariadne::graded_flow_init(
        physical_p, fdphic, unused_tmp_c, dphic, mdy, mdt, da, so, to);
    Ariadne::graded_flow_init(
        physical_p, fdphib, unused_tmp_b, dphib, by, dt, da, so, to);

    GradedValidatedDifferential physical_null(dphic[0u].characteristics());
    Vector<GradedValidatedDifferential> physical_f_c(n, physical_null);
    Vector<GradedValidatedDifferential> physical_f_b(n, physical_null);
    List<GradedValidatedDifferential> physical_tmp_c(
        physical_p.temporaries_size(), physical_null);
    List<GradedValidatedDifferential> physical_tmp_b(
        physical_p.temporaries_size(), physical_null);

    for (DegreeType i = 0u; i != to; ++i) {
        graded_flow_iterate_affine_procedure(
            physical_p, centre, A, inverse_A,
            fdphic, physical_f_c, physical_tmp_c, dphic,
            nullptr, "centre", i + 1u, diagnostics);
        graded_flow_iterate_affine_procedure(
            physical_p, centre, A, inverse_A,
            fdphib, physical_f_b, physical_tmp_b, dphib,
            &physical_bounding_values, "bounding", i + 1u, diagnostics);
    }

    Vector<ValidatedDifferential> dphi =
        flow_differential(dphic, dphib, so, to);
    FlowStepTaylorModelType tphi =
        flow_function(dphi, domy, domt, doma, sweeper);

    auto differential_coefficient_mag =
        [](const ValidatedDifferential& d) {
            auto r = mag(d.value());
            for (const auto& term: d.expansion()) {
                r = max(r, mag(term.coefficient()));
            }
            return r;
        };
    auto graded_vector_mag =
        [&](const Vector<GradedValidatedDifferential>& w) {
            auto r = differential_coefficient_mag(w[0u][0u]);
            for (SizeType i = 0u; i != w.size(); ++i) {
                for (SizeType k = 0u; k != w[i].size(); ++k) {
                    r = max(r, differential_coefficient_mag(w[i][k]));
                }
            }
            return r;
        };

    if (diagnostics) {
        LOGGING_PRINTLN_AT(1, "[AffineProcedureFlowDiagnostic]"
                                  << " h=" << (domt.upper_bound() - domt.lower_bound())
                                  << " centre_dphi_coeff_mag=" << graded_vector_mag(dphic)
                                  << " bounding_dphi_coeff_mag=" << graded_vector_mag(dphib)
                                  << " tphi_errors=" << tphi.errors());
    }

    return tphi;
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

    SizeType nx = domx.dimension();

    StepSizeType t = static_cast<StepSizeType>(domt.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(domt.upper_bound()) - t;

    ExactIntervalType widt(t - h, t + h);

    Vector<ValidatedNumericType> dx = cast_singleton(domx);
    Scalar<ValidatedNumericType> dt = cast_singleton(domt);
    Scalar<ValidatedNumericType> wdt = cast_singleton(widt);
    Vector<ValidatedNumericType> da = cast_singleton(doma);
    Vector<ValidatedNumericType> bx = cast_singleton(bndx);

    Vector<ValidatedNumericType> mdx = midpoint(dx);
    Scalar<ValidatedNumericType> mdt = midpoint(widt);
    Vector<ValidatedNumericType> mda = midpoint(da);

    Vector<ValidatedNumericType> dc = midpoint(join(dx, wdt, da));
    Vector<ValidatedNumericType> db = join(bx, dt, da);
    ExactBoxType domc = join(domx, domt, doma);

    LOGGING_PRINTLN_AT(2, "dx=" << dx << ", dt=" << dt << ", da=" << da << ", wdt=" << wdt << ", bx=" << bx);

    ValidatedDifferential dzero(domx.dimension() + doma.dimension(), so, dx.element_characteristics());
    GradedValidatedDifferential null(0u, dzero);
    Vector<GradedValidatedDifferential> dphic(0u, null), fdphic(0u, null), dphib(0u, null), fdphib(0u, null);
    List<GradedValidatedDifferential> tmpdphic, tmpdphib;

    Ariadne::graded_flow_init(f, fdphic, tmpdphic, dphic, mdx, mdt, mda, so, to);
    Ariadne::graded_flow_init(f, fdphib, tmpdphib, dphib, bx, dt, da, so, to);

    for (DegreeType i = 0; i != to; ++i) {
        Ariadne::graded_flow_iterate(f, fdphic, tmpdphic, dphic);
        Ariadne::graded_flow_iterate(f, fdphib, tmpdphib, dphib);
    }
    LOGGING_PRINTLN_AT(3, "dphic=" << dphic);
    LOGGING_PRINTLN_AT(3, "dphib=" << dphib);

    dphic = project(dphic, range(0, nx));
    dphib = project(dphib, range(0, nx));
    LOGGING_PRINTLN_AT(3, "dphic=" << dphic);
    LOGGING_PRINTLN_AT(3, "dphib=" << dphib);

    Vector<ValidatedDifferential> dphi = flow_differential(dphic, dphib, so, to);
    LOGGING_PRINTLN_AT(2, "dphi=" << dphi);

    FlowStepTaylorModelType tphi = flow_function(dphi, domx, domt, doma, sweeper);

    LOGGING_PRINTLN("phi=" << tphi);

    return tphi;
}

// Flow step using graded differential with varying degree and specified maximum error
FlowStepModelType
    graded_series_flow_step(const Vector<ValidatedProcedure>& f,
                            const ExactBoxType& domx, const ExactIntervalType& domt, const ExactBoxType& doma, const UpperBoxType& bndx,
                            ExactDouble max_err, const Sweeper<FloatDP>& sweeper, DegreeType init_so, DegreeType init_to, DegreeType max_so, DegreeType max_to) {
    LOGGING_SCOPE_CREATE;
    LOGGING_PRINTLN_AT(1, "f=" << f);
    LOGGING_PRINTLN_AT(1, "domx=" << domx << ", domt=" << domt << ", doma=" << doma << ", bndx=" << bndx);
    LOGGING_PRINTLN_AT(1, "max_err=" << max_err << ", sweeper=" << sweeper << ", " << "init_so=" << init_so << ", init_to=" << init_to << ", max_so=" << max_so << ", max_to=" << max_to);

    static const ExactDouble TRY_SPACIAL_ORDER_INCREASE_FACTOR = 4;

    DegreeType so = init_so;
    DegreeType to = init_to;

    FlowStepTaylorModelType phi = graded_series_flow_step(f, domx, domt, doma, bndx, sweeper, so, to);

    LOGGING_PRINTLN_AT(1, "phi=" << phi);
    SizeType nnz = 0;
    for (SizeType i = 0; i != phi.size(); ++i) {
        nnz += phi.model(i).number_of_nonzeros();
    }
    LOGGING_PRINTLN_AT(1, "so=" << so << " to=" << to << " nnz=" << nnz << " err=" << phi.error());

    FloatDPError old_error = phi.error() * FloatDPError(TRY_SPACIAL_ORDER_INCREASE_FACTOR * two, dp);

    while (phi.error().raw() > max_err && (so < max_so || to < max_to)) {
        // Compare the current error with the error obtained at the previous
        // order.  The old code overwrote old_error immediately before this
        // comparison, making the spatial-order branch unconditionally true
        // for every positive error.
        const bool insufficient_temporal_improvement =
            (phi.error() * FloatDPError(TRY_SPACIAL_ORDER_INCREASE_FACTOR, dp)).raw() > old_error.raw();

        if (so < max_so && (to >= max_to || insufficient_temporal_improvement)) {
            // Try increasing spatial degree and restart the temporal order.
            ++so;
            to = init_to;
        } else {
            // The loop permits an increase. If time were already maximal,
            // the spatial-order branch above would have been selected.
            ++to;
        }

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

// FIXME: Should not be necessary, as should be able to construct FloatBounds<DP> from (Float<DP>,DP)
FloatBounds<DoublePrecision> cast_singleton(const ExactIntervalType& ivl, DoublePrecision) {
    return FloatBounds<DoublePrecision>(ivl.lower_bound(), ivl.upper_bound());
}

namespace {
// Compute the midpoint of x, and add the error to e
template<class F, class FE>
F med(const Bounds<F>& x, Error<FE>& e) {
    e += x.error();
    return x.value();
}
} // namespace

template<class FLT>
ValidatedVectorMultivariateTaylorFunctionModel<FLT>
    make_taylor_function_model(ExactBoxType domain, Vector<Differential<Bounds<FLT>>> centre_derivatives, Vector<Differential<Bounds<FLT>>> derivative_ranges, Sweeper<FLT> swp) {
    // Callers generate both flow differentials from the same field and order
    // on the same joined state/time/parameter domain.

    using PR = PrecisionType<FLT>;
    using X = FloatBounds<PR>;
    PR pr = swp.precision();

    const SizeType m = derivative_ranges.result_size();
    const SizeType n = derivative_ranges.argument_size();
    const DegreeType deg = derivative_ranges.degree();
    FloatBounds<PR> z = derivative_ranges.zero_element().zero_coefficient();

    auto scalings = Vector<Differential<FloatBounds<PR>>>(n, [&](SizeType i) { return Differential<X>::variable(n, deg, z, i) * rad(domain[i]); });
    auto scaled_centre_derivatives = compose(centre_derivatives, scalings);
    auto scaled_derivative_ranges = compose(derivative_ranges, scalings);

    // Make the models
    ValidatedVectorMultivariateTaylorFunctionModel<FLT> tf(m, domain, swp);

    for (SizeType i = 0; i != m; ++i) {
        const Differential<FloatBounds<PR>>& dc = scaled_centre_derivatives[i];
        const Differential<FloatBounds<PR>>& dr = scaled_derivative_ranges[i];
        ValidatedTaylorModel<FLT>& model = tf.model(i);

        Expansion<MultiIndex, FloatDP>& expansion = model.expansion();
        FloatError<PR>& error = model.error();
        error = 0u;
        expansion.reserve(centre_derivatives[i].expansion().number_of_nonzeros());

        auto riter = dr.begin();
        FloatBounds<PR> coef(pr);

        // Since coefficients are stored in increasing total degree, can first do centre and then ranges
        for (auto centre_iter = dc.begin(); centre_iter != dc.end() && centre_iter->index().degree() < deg; ++centre_iter) {
            expansion.append(centre_iter->index(), med(centre_iter->coefficient(), error));
        }

        // Flow differentials retain a constant term, including an explicit
        // zero. Composition and coefficient arithmetic preserve that term.
        if (dr.expansion().back().index().degree() >= deg) {
            auto range_iter = dr.begin();
            while (range_iter->index().degree() < deg) {
                ++range_iter;
            }
            for (; range_iter != dr.end(); ++range_iter) {
                expansion.append(range_iter->index(), med(range_iter->coefficient(), error));
            }
        }

        model.cleanup();
    }
    return tf;
}

template<class FLT>
ValidatedVectorMultivariateTaylorFunctionModel<FLT>
    make_taylor_flow_function_model(ExactBoxType domain, Vector<Differential<Bounds<FLT>>> centre_derivatives, Vector<Differential<Bounds<FLT>>> derivative_ranges, Sweeper<FLT> sweeper) {
    SizeType nx = derivative_ranges.size();
    ExactIntervalType domt = domain[nx];
    domain[nx] = forwards_backwards_time_domain(domt);
    ValidatedVectorMultivariateTaylorFunctionModel<FLT> phi = make_taylor_function_model(domain, centre_derivatives, derivative_ranges, sweeper);
    domain[nx] = domt;
    return restriction(phi, domain);
}

FlowStepModelType
    series_flow_step(const ValidatedVectorMultivariateFunction& f,
                     const ExactBoxType& domx,
                     const ExactIntervalType& domt,
                     const ExactBoxType& doma,
                     const UpperBoxType& bndbx,
                     Vector<Differential<Bounds<FloatDP>>> cdphi,
                     DegreeType deg,
                     Sweeper<FloatDP> swp,
                     Nat = 0) {
    using FLT = FloatDP;
    using X = Bounds<FLT>;
    auto pr = swp.precision();
    bool is_autonomous = (f.argument_size() == domx.size() + doma.size());

    auto fbdomt = forwards_backwards_time_domain(domt);
    ExactBoxType domxta = product(domx, fbdomt, doma);

    Vector<X> bndx = cast_singleton(bndbx);
    Vector<X> rngx = cast_singleton(domx, pr);
    Scalar<X> rngt = cast_singleton(domt, pr);
    Vector<X> rnga = cast_singleton(doma, pr);

    Vector<Differential<X>> rngdf = is_autonomous ? f.differential(join(bndx, rnga), deg) : f.differential(join(bndx, rngt, rnga), deg);
    Vector<Differential<X>> rngdphi = is_autonomous ? flow(rngdf, bndx, rnga) : flow(rngdf, bndx, rngt, rnga);

    FlowStepModelType phi = make_taylor_function_model(domxta, cdphi, rngdphi, swp);
    domxta[domx.size()] = domt;
    phi = restriction(phi, domxta);
    return phi;
}

// Solve \f$\dt{\phi}(x,t,a)=f(\phi(x,t),t,a)\f$ for x in domx, t in domt, and a in doma, assuming x remains in bndx.
FlowStepModelType
    series_flow_step(const ValidatedVectorMultivariateFunction& f,
                     const ExactBoxType& domx,
                     const ExactIntervalType& domt,
                     const ExactBoxType& doma,
                     const UpperBoxType& bndbx,
                     DegreeType deg,
                     Sweeper<FloatDP> swp) {
    ARIADNE_PRECONDITION(f.result_size() == domx.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == domx.dimension() + doma.dimension() || f.argument_size() == domx.dimension() + domt.dimension() + doma.dimension());
    ARIADNE_PRECONDITION(bndbx.dimension() == domx.dimension());
    const bool is_autonomous = f.argument_size() == domx.dimension() + doma.dimension();

    typedef DoublePrecision PR;
    typedef FloatBounds<PR> X;
    PR pr;

    // Extend time domain from [t:t+h] to [t-h:t+h]
    auto wide_domt = forwards_backwards_time_domain(domt);
    ExactBoxType domxta = product(domx, wide_domt, doma);

    Vector<X> cx(midpoint(domx), pr);
    X t0(domt.lower_bound(), pr);
    Vector<X> ca(midpoint(doma), pr);
    Vector<Differential<X>> cdf = is_autonomous ? f.differential(join(cx, ca), deg) : f.differential(join(cx, t0, ca), deg);
    Vector<Differential<X>> centre_flow_derivatives = is_autonomous ? flow(cdf, cx, ca) : flow(cdf, cx, t0, ca);

    Vector<X> bndx = cast_singleton(bndbx);
    Vector<X> rngx = cast_singleton(domx, pr);
    X rngt = cast_singleton(domt, pr);
    Vector<X> rnga = cast_singleton(doma, pr);
    Vector<Differential<X>> rngdf = is_autonomous ? f.differential(join(bndx, rnga), deg) : f.differential(join(bndx, rngt, rnga), deg);
    Vector<Differential<X>> range_flow_derivatives = is_autonomous ? flow(rngdf, bndx, rnga) : flow(rngdf, bndx, rngt, rnga);

    FlowStepModelType forwards_backwards_taylor_function_model = make_taylor_function_model(domxta, centre_flow_derivatives, range_flow_derivatives, swp);
    domxta[domx.size()] = ExactIntervalType(domt);
    FlowStepModelType forwards_taylor_function_model = restriction(forwards_backwards_taylor_function_model, domxta);
    return forwards_taylor_function_model;
}

FlowStepModelType
    TaylorSeriesIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx, const StepSizeType& h, const UpperBoxType& bndx) const {
    Interval<StepSizeType> domt(0, h);
    ExactBoxType doma;

    return this->flow_step(f, domx, domt, doma, bndx);
}

FlowStepModelType
    TaylorSeriesIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx, const Interval<StepSizeType>& rngt, const ExactBoxType& doma, const UpperBoxType& bndx) const {
    ExactIntervalType domt(rngt);
    FlowStepModelType tphi = Ariadne::series_flow_step(f, domx, domt, doma, bndx, this->order(), this->sweeper());
    if (this->has_step_maximum_error() && possibly(tphi.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException, "TaylorSeriesIntegrator::flow_step",
                      "Integration of " << f << " over " << domx << " for time interval " << domt
                                        << " has error " << tphi.error()
                                        << ", which exceeds maximum single-step error " << this->step_maximum_error())
    }
    return tphi;
}

OutputStream& TaylorSeriesIntegrator::_write(OutputStream& os) const {
    os << "TaylorSeriesIntegrator"
       << "( function_factory = " << this->function_factory();
    if (this->has_step_maximum_error()) {
        os << ", step_maximum_error = " << this->step_maximum_error();
    }
    os << ", sweeper = " << this->sweeper()
       << ", order = " << this->order()
       << " )";
    return os;
}

namespace {
template<class... DS>
inline decltype(auto) differential_flow(DS const&... ds) { return flow(ds...); }
} // namespace

FlowStepModelType
    TaylorSeriesBounderIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f,
                                             const ExactBoxType& domx, const Suggestion<StepSizeType>& hsug) const {
    Dyadic max_err = Dyadic(this->_step_maximum_error);
    auto deg = this->order();
    auto swp = this->sweeper();

    StepSizeType h = hsug.suggestion();
    ExactIntervalType domt(0, h);
    ExactBoxType doma;

    ARIADNE_PRECONDITION(f.result_size() == domx.dimension());
    ARIADNE_PRECONDITION(f.argument_size() == domx.dimension() + doma.dimension() || f.argument_size() == domx.dimension() + domt.dimension() + doma.dimension());
    const bool is_autonomous = f.argument_size() == domx.dimension() + doma.dimension();

    typedef DoublePrecision PR;
    typedef FloatBounds<PR> X;
    PR pr;

    Vector<X> cx(midpoint(domx), pr);
    X ct(domt.lower_bound(), pr);
    Vector<X> ca(midpoint(doma), pr);
    Vector<Differential<X>> cdf = is_autonomous ? f.differential(join(cx, ca), deg) : f.differential(join(cx, ct, ca), deg);
    Vector<Differential<X>> cdphi = is_autonomous ? differential_flow(cdf, cx, ca) : differential_flow(cdf, cx, ct, ca);

    // Use the centre series only to propose a bounding box. Recompute that
    // proposal at every smaller step: an unvalidated range must not be reused
    // as though it already certified a larger flow.
    ExactBoxType wdomx = cast_exact_box(domx + (cast_singleton(domx) - domx.midpoint()));
    StepSizeType hprev = h * 1.5_dy;
    for (;;) {
        domt = ExactIntervalType(0, h);
        ExactIntervalType wdomt(0, h + hlf(h));
        ExactBoxType wdomxta = join(wdomx, wdomt, doma);
        FlowStepModelType proposal = make_taylor_function_model(wdomxta, cdphi, cdphi, swp);
        UpperBoxType bndbx = proposal.range();
        FlowStepModelType phi = series_flow_step(f, domx, domt, doma, bndbx, cdphi, deg, swp);
        // Certify the range of this model, not a range saved before the
        // latest recomputation. Accuracy alone cannot certify existence.
        if (refines(phi.range(), bndbx) && definitely(phi.error() < max_err)) {
            return phi;
        }
        StepSizeType hnew = hlf(hprev);
        hprev = h;
        h = hnew;
    }
}

OutputStream& TaylorSeriesBounderIntegrator::_write(OutputStream& os) const {
    os << "TaylorSeriesBounderIntegrator"
       << "( function_factory = " << this->function_factory()
       << ", step_maximum_error = " << this->_step_maximum_error
       << ", sweeper = " << this->sweeper()
       << ", order = " << this->order()
       << " )";
    return os;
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
        if (candidate.has_value()) { return FlowStepModelType(*candidate); }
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
         request.has_explicit_time() || request.has_external_conditioning() ||
         (this->correction() != GradedTaylorSeriesCorrection::SERIES &&
          this->correction() != GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK) ||
         (this->correction() == GradedTaylorSeriesCorrection::SERIES &&
          this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT) ||
         this->minimum_spacial_order() != this->maximum_spacial_order() ||
         this->minimum_temporal_order() != this->maximum_temporal_order())) {
        throw std::invalid_argument("Original affine Procedure evaluation requires autonomous fixed-order SERIES or Gronwall with SERIES fallback");
    }
}

PreconditionedFlowStep GradedTaylorSeriesIntegrator::_affine_autonomous_step(
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedTaylorSeriesState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    TaylorSeriesPreconditioning strategy, const ExactDouble& physical_error,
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
    const PreconditionedTaylorSeriesState& previous,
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
            previous.local_domain(), time, local_bound, &previous, &physical_error, &field, initial_time);
        if (candidate.has_value()) {
            return validated_integration_step(FlowStepModelType(*candidate),
                Interval<StepSizeType>(StepSizeType(0u), duration), initial_time,
                std::nullopt, false, ExactBoxType(0u));
        }
    }
    IntegrationDetail::AffineProfileTimer preparation(IntegrationDetail::AffineProfileStage::ProcedurePreparation);
    const auto inverse_A = inverse(previous.linear_map());
    const Vector<ValidatedProcedure> physical_procedure(field);
    preparation.stop();
    const auto model = graded_series_flow_step_affine_procedure(
        physical_procedure, previous.centre(), previous.linear_map(), inverse_A,
        previous.local_domain(), time, local_bound, physical_bound, this->sweeper(),
        this->minimum_spacial_order(), this->minimum_temporal_order(), false);
    if (!definitely(model.error() <= this->step_maximum_error())) {
        throw FlowTimeStepException("Original affine Procedure SERIES exceeds local error tolerance");
    }
    return validated_integration_step(FlowStepModelType(model),
        Interval<StepSizeType>(StepSizeType(0u), duration), initial_time,
        std::nullopt, false, ExactBoxType(0u));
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
       << ", correction = " << (this->correction() == GradedTaylorSeriesCorrection::SERIES ? "SERIES" :
           this->correction() == GradedTaylorSeriesCorrection::GRONWALL ? "GRONWALL" : "GRONWALL_WITH_SERIES_FALLBACK")
       << ", gronwall_residual_evaluation_degree = " << this->gronwall_residual_evaluation_degree()
       << ", candidate_construction = " << (this->candidate_construction() == GradedTaylorSeriesCandidate::DIRECT ? "DIRECT" :
           this->candidate_construction() == GradedTaylorSeriesCandidate::TAYLOR_PATCH ? "TAYLOR_PATCH" : "PHYSICAL_AFFINE_PATCH")
       << ", affine_evaluation = " << (this->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE ? "ORIGINAL_PROCEDURE" : "TRANSFORMED_FUNCTION")
       << " )";
    return os;
}

PreconditionedGradedTaylorSeriesIntegrator::PreconditionedGradedTaylorSeriesIntegrator(
    StepMaximumError err)
    : GradedTaylorSeriesIntegrator(
          err,
          ThresholdSweeper<FloatDP>(DP(), err.value() * SWEEP_THRESHOLD_RATIO),
          DEFAULT_LIPSCHITZ_TOLERANCE,
          MinimumSpacialOrder(5), MinimumTemporalOrder(5),
          MaximumSpacialOrder(5), MaximumTemporalOrder(5)) {}

OutputStream& PreconditionedGradedTaylorSeriesIntegrator::_write(OutputStream& os) const {
    os << "PreconditionedGradedTaylorSeriesIntegrator"
       << "( function_factory = " << this->function_factory()
       << ", step_maximum_error = " << this->step_maximum_error()
       << ", sweeper = " << this->sweeper()
       << ", minimum_spacial_order = " << this->minimum_spacial_order()
       << ", minimum_temporal_order = " << this->minimum_temporal_order()
       << ", maximum_temporal_order = " << this->maximum_temporal_order()
       << ", maximum_spacial_order = " << this->maximum_spacial_order()
       << ", preconditioning = "
       << (this->preconditioning() == TaylorSeriesPreconditioning::QR ? "QR" : "IDENTITY")
       << " )";
    return os;
}

namespace {

// An exact constant must have no uncertain remainder and no nonconstant
// coefficients.  Checking only the value() or range() would not certify this.
Bool exact_constant_taylor_model_component(
    const ValidatedTaylorModelDP& model, const FloatDP& value) {
    if (model.error().raw().get_d() != 0.0 ||
        model.value().raw().get_d() != value.get_d()) {
        return false;
    }
    for (auto it = model.expansion().begin();
         it != model.expansion().end(); ++it) {
        if (it->index().degree() != 0u &&
            it->coefficient().get_d() != 0.0) {
            return false;
        }
    }
    return true;
}

} // namespace

PreconditionedTaylorSeriesState precondition_taylor_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    TaylorSeriesPreconditioning strategy) {
    const auto& state_taylor =
        dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(
            state.reference());

    const SizeType n = state_taylor.size();

    Vector<FloatDP> centre(n, FloatDP(dp));
    Vector<Bool> exactly_zero_centred(n, false);
    ValidatedVectorMultivariateFunctionPatch centred =
        factory.create_zeros(n, state.domain());
    for (SizeType i = 0u; i != n; ++i) {
        centre[i] = state_taylor.model(i).value().raw();
        exactly_zero_centred[i] =
            exact_constant_taylor_model_component(state_taylor.model(i), centre[i]);
        // Subtracting equal constants through general interval arithmetic can
        // introduce an artificial remainder.  Retain the certified zero.
        if (exactly_zero_centred[i]) {
            centred[i] = factory.create_zero(state.domain());
        } else {
            centred[i] = state[i] - FloatDPBounds(centre[i]);
        }
    }

    // QR preconditioning follows the linear part of the current local initial
    // Taylor map.  Flow* obtains an orthogonal matrix from these linear
    // coefficients; the same idea is used here.  If the parameter dimension
    // does not match the state dimension, retain the identity orientation.
    Matrix<FloatDP> rotation = Matrix<FloatDP>::identity(n, dp);
    if (strategy == TaylorSeriesPreconditioning::QR && state_taylor.argument_size() == n) {
        // Extract the first-order coefficients directly.  Calling the
        // jacobian_value template here would require a FloatDP instantiation
        // that is not exported by the algebra library.
        Matrix<FloatDPApproximation> approximate_J(n, n, dp);
        MultiIndex a(n);
        for (SizeType i = 0u; i != n; ++i) {
            for (SizeType j = 0u; j != n; ++j) {
                a[j] = 1u;
                approximate_J[i][j] =
                    FloatDPApproximation(state_taylor.model(i)[a]);
                a[j] = 0u;
            }
        }

        // Flow* sorts the linear-coefficient columns by decreasing
        // Euclidean size before QR.  With unpivoted Gram-Schmidt this makes
        // the first orthogonal direction follow the dominant dependency.
        for (SizeType j = 0u; j + 1u < n; ++j) {
            SizeType jmax = j;
            FloatDPApproximation max_norm_square(0, dp);
            for (SizeType i = 0u; i != n; ++i) {
                max_norm_square += sqr(approximate_J[i][j]);
            }
            for (SizeType k = j + 1u; k != n; ++k) {
                FloatDPApproximation norm_square(0, dp);
                for (SizeType i = 0u; i != n; ++i) {
                    norm_square += sqr(approximate_J[i][k]);
                }
                if (decide(norm_square > max_norm_square)) {
                    max_norm_square = norm_square;
                    jmax = k;
                }
            }
            if (jmax != j) {
                for (SizeType i = 0u; i != n; ++i) {
                    auto tmp = approximate_J[i][j];
                    approximate_J[i][j] = approximate_J[i][jmax];
                    approximate_J[i][jmax] = tmp;
                }
            }
        }

        const auto approximate_QR = orthogonal_decomposition(approximate_J);
        Matrix<FloatDPApproximation> approximate_Q = std::get<0>(approximate_QR);

        // Ariadne's public orthogonal_decomposition returns orthogonal
        // columns, but they are not required to have unit norm.  Turn them
        // into an actual rotation so that the coordinate change itself has
        // condition number one.
        for (SizeType j = 0u; j != n; ++j) {
            FloatDPApproximation norm_square(0, dp);
            for (SizeType i = 0u; i != n; ++i) {
                norm_square += sqr(approximate_Q[i][j]);
            }
            const FloatDPApproximation column_norm = sqrt(norm_square);
            // A positive finite sqrt of a double is normal: even the square
            // root of the least subnormal exceeds the least normal double.
            // Thus this rejects precisely zero and nonfinite column norms.
            if (std::isnormal(column_norm.get_d())) {
                for (SizeType i = 0u; i != n; ++i) {
                    approximate_Q[i][j] /= column_norm;
                }
            } else {
                // Degenerate linear direction: use the identity orientation
                // rather than introducing a singular preconditioner.
                approximate_Q = Matrix<FloatDPApproximation>::identity(n, dp);
                break;
            }
        }

        rotation = cast_exact(approximate_Q);
    }

    const Matrix<FloatDPBounds> inverse_rotation = inverse(rotation);
    ValidatedVectorMultivariateFunctionPatch rotated =
        factory.create_zeros(n, state.domain());
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            if (exactly_zero_centred[j]) {
                continue;
            }
            rotated[i] = rotated[i] + centred[j] * inverse_rotation[i][j];
        }
    }

    // Do not explicitly rescale the rotated variables to [-1,1].  A Taylor
    // FunctionPatch in Ariadne is already internally scaled to the unit box
    // of its external domain.  Repeating that scaling here divides the
    // accumulated remainder by the physical set radius at every step and was
    // the source of the rapid error growth seen in the QR diagnostic.
    Matrix<FloatDP> linear_map = rotation;
    ExactBoxType local_domain =
        cast_exact_box(widen(rotated.range()));

    return PreconditionedTaylorSeriesState(
        std::move(centre), std::move(linear_map), std::move(local_domain),
        std::move(rotated), state);
}

PreconditionedTaylorSeriesState
    PreconditionedGradedTaylorSeriesIntegrator::precondition(
        const ValidatedVectorMultivariateFunctionPatch& state) const {
    return precondition_taylor_state(state, this->function_factory(), this->preconditioning());
}

ExactBoxType affine_physical_state_box(
    const ExactBoxType& local, const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& linear_map, const ValidatedFunctionPatchFactory& factory) {
    const SizeType n = centre.size();
    ARIADNE_PRECONDITION(local.dimension() == n);
    ARIADNE_PRECONDITION(linear_map.row_size() == n && linear_map.column_size() == n);
    const auto identity = factory.create_identity(local);
    auto physical = factory.create_zeros(n, local);
    for (SizeType i = 0u; i != n; ++i) {
        physical[i] = factory.create_constant(local, centre[i]);
        for (SizeType j = 0u; j != n; ++j) {
            physical[i] = physical[i] + identity[j]*FloatDPBounds(linear_map[i][j]);
        }
    }
    return cast_exact_box(widen(physical.range()));
}

UpperBoxType precondition_state_box(const UpperBoxType& physical,
                                    const Vector<FloatDP>& centre,
                                    const Matrix<FloatDP>& linear_map) {
    const SizeType n = centre.size();
    ARIADNE_PRECONDITION(physical.dimension() == n);
    ARIADNE_PRECONDITION(linear_map.row_size() == n && linear_map.column_size() == n);
    const Matrix<FloatDPBounds> inverse_map = inverse(linear_map);
    UpperBoxType local(n);
    for (SizeType i = 0u; i != n; ++i) {
        FloatDPBounds value(0u, dp);
        for (SizeType j = 0u; j != n; ++j) {
            value += inverse_map[i][j] * (cast_singleton(physical[j]) - centre[j]);
        }
        local[i] = UpperIntervalType(value.lower(), value.upper());
    }
    return local;
}

ValidatedVectorMultivariateFunction precondition_vector_field(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& linear_map,
    bool insert_unused_time) {
    const SizeType n = centre.size();
    ARIADNE_PRECONDITION(n != 0u && field.result_size() == n && field.argument_size() >= n);
    ARIADNE_PRECONDITION(linear_map.row_size() == n && linear_map.column_size() == n);
    const Matrix<FloatDPBounds> inverse_map = inverse(linear_map);
    const SizeType offset = insert_unused_time ? 1u : 0u;
    const SizeType arity = field.argument_size() + offset;
    const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(arity);
    List<ValidatedScalarMultivariateFunction> arguments;
    for (SizeType i = 0u; i != n; ++i) {
        auto value = ValidatedScalarMultivariateFunction::constant(arity, FloatDPBounds(centre[i]));
        for (SizeType j = 0u; j != n; ++j) {
            value = value + coordinates[j] * FloatDPBounds(linear_map[i][j]);
        }
        arguments.append(value);
    }
    for (SizeType i = n; i != field.argument_size(); ++i) {
        arguments.append(coordinates[i + offset]);
    }
    const auto physical_field = compose(field, ValidatedVectorMultivariateFunction(arguments));
    List<ValidatedScalarMultivariateFunction> components;
    for (SizeType i = 0u; i != n; ++i) {
        auto value = ValidatedScalarMultivariateFunction::constant(arity, 0);
        for (SizeType j = 0u; j != n; ++j) {
            value = value + physical_field[j] * inverse_map[i][j];
        }
        components.append(value);
    }
    return ValidatedVectorMultivariateFunction(components);
}

PreconditionedTaylorSeriesStep
    PreconditionedGradedTaylorSeriesIntegrator::preconditioned_step(
        const ValidatedVectorMultivariateFunction& f,
        const PreconditionedTaylorSeriesState& state,
        const Suggestion<StepSizeType>& hsug) const {
    using IntegrationDetail::AffineProfileTimer;
    using IntegrationDetail::AffineProfileStage;
    AffineProfileTimer affine_phase(AffineProfileStage::Bounds);
    const SizeType n = state.centre().size();
    ARIADNE_PRECONDITION(f.result_size() == n);
    ARIADNE_PRECONDITION(f.argument_size() == n);
    ARIADNE_PRECONDITION(state.linear_map().row_size() == n);
    ARIADNE_PRECONDITION(state.linear_map().column_size() == n);

    ARIADNE_PRECONDITION(state.local_domain().dimension() == n);
    ARIADNE_PRECONDITION(state.normalised_mapping().result_size() == n);

    const auto& factory = this->function_factory();
    const ExactBoxType& domy = state.local_domain();
    const Vector<FloatDP>& centre = state.centre();
    const Matrix<FloatDP>& A = state.linear_map();
    const Matrix<FloatDPBounds> inverse_A = inverse(A);

    // First compute the flow bound in physical coordinates.  The bounder
    // deliberately enlarges the initial box; constructing the transformed
    // vector field only on domy would therefore make it invalid exactly where
    // the bounder needs to evaluate it.
    const ExactBoxType physical_initial_domain =
        affine_physical_state_box(domy, centre, A, factory);

    StepSizeType h;
    UpperBoxType physical_bounding_box;
    make_lpair(h, physical_bounding_box) =
        this->flow_bounds(f, physical_initial_domain, hsug);

    // Transform the validated physical flow bound to local coordinates.
    // For a future non-diagonal (QR) A this interval matrix product remains
    // conservative.
    const UpperBoxType local_bounding_box = precondition_state_box(physical_bounding_box, centre, A);
    affine_phase.switch_to(AffineProfileStage::FieldPreparation);

    // Build the transformed vector field on the whole validated local flow
    // bound, not merely on the local initial domain.
    const ExactBoxType local_vector_field_domain =
        cast_exact_box(local_bounding_box);
    ValidatedVectorMultivariateFunctionPatch y =
        factory.create_identity(local_vector_field_domain);
    ValidatedVectorMultivariateFunctionPatch x_of_y =
        factory.create_zeros(n, local_vector_field_domain);
    for (SizeType i = 0u; i != n; ++i) {
        x_of_y[i] = factory.create_constant(local_vector_field_domain, centre[i]);
        for (SizeType j = 0u; j != n; ++j) {
            x_of_y[i] = x_of_y[i] + y[j] * FloatDPBounds(A[i][j]);
        }
    }

    // y' = A^{-1} f(c+A*y).  This formulation already supports a full
    // non-diagonal A, so QR preconditioning can later reuse the same core.
    ValidatedVectorMultivariateFunctionPatch physical_vector_field =
        compose(f, x_of_y);
    // Certify stationary physical components before introducing local Taylor
    // rounding errors.  x_i = centre_i + sum_j A_ij*y_j(s) is exactly constant
    // if every nonzero A_ij multiplies an exactly zero Taylor model.  Combined
    // with f_i == 0 throughout the validated flow box, its entire exact
    // flowpipe remains the singleton centre_i.
    const auto& initial_taylor =
        dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP&>(
            state.normalised_mapping().reference());
    const auto physical_field_ranges = physical_vector_field.range();
    Vector<Bool> stationary_components(n, false);
    for (SizeType i = 0u; i != n; ++i) {
        Bool exact_initial_constant = true;
        for (SizeType j = 0u; j != n; ++j) {
            if (A[i][j].get_d() != 0.0 &&
                !exact_constant_taylor_model_component(
                    initial_taylor.model(j), FloatDP(0u, dp))) {
                exact_initial_constant = false;
                break;
            }
        }
        stationary_components[i] =
            exact_initial_constant &&
            definitely(subset(physical_field_ranges[i], ExactIntervalType(0, 0)));
    }

    ValidatedVectorMultivariateFunctionPatch local_vector_field =
        factory.create_zeros(n, local_vector_field_domain);
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            local_vector_field[i] = local_vector_field[i] + physical_vector_field[j] * inverse_A[i][j];
        }
    }
    ValidatedVectorMultivariateFunction g = cast_unrestricted(local_vector_field);

    if (this->diagnostics()) {
        LOGGING_PRINTLN_AT(1, "[PreconditionedSecondStepGeometry]"
                                  << " mode="
                                  << (this->preconditioning() == TaylorSeriesPreconditioning::QR ? "QR" : "IDENTITY")
                                  << " domy=" << domy
                                  << " A=" << A
                                  << " physical_initial_domain=" << physical_initial_domain
                                  << " physical_bounding_box=" << physical_bounding_box
                                  << " local_bounding_box=" << local_bounding_box
                                  << " local_vector_field_range=" << local_vector_field.range());
    }

    ExactBoxType doma;
    Vector<ValidatedProcedure> p(g);
    affine_phase.stop();

    // Match BoundedIntegratorBase's suggested-step semantics: the flow bound
    // was computed for the initially suggested h and is therefore also valid
    // for every smaller h.  The step tolerance is a tolerance in the physical
    // state coordinates, not in the arbitrarily scaled local coordinates y.
    // Testing local_flow.error() here would make the accepted step depend on
    // the choice of preconditioner A (for example a small diagonal entry
    // multiplies the corresponding normalised error by A when returning to x).
    StepSizeType hprev = h * 1.5_dy;
    FlowStepModelType local_flow;
    ValidatedVectorMultivariateFunctionPatch physical_local_flow;
    ValidatedVectorMultivariateFunctionPatch gronwall_physical_local_flow;
    Bool have_gronwall_flow = false;
    ExactIntervalType domt;
    Nat reductions = 0u;
    for (;;) {
        AffineProfileTimer local_attempt(AffineProfileStage::LocalAttempt);
        have_gronwall_flow = false;
        domt = ExactIntervalType(0, h);
        const Bool use_gronwall_path =
            this->preconditioning() == TaylorSeriesPreconditioning::QR && this->minimum_spacial_order() == this->maximum_spacial_order() && this->minimum_temporal_order() == this->maximum_temporal_order();

        if (this->diagnostics() || !use_gronwall_path) {
            // Diagnostics compare against the ordinary graded flow.  The same
            // validated path is also the production fallback for explicit
            // adaptive-order configurations, for which the specialised
            // fixed-order QR/Gronwall construction is not applicable.
            local_flow = Ariadne::graded_series_flow_step(
                p, domy, domt, doma, local_bounding_box,
                this->step_maximum_error(), this->sweeper(),
                this->minimum_spacial_order(), this->minimum_temporal_order(),
                this->maximum_spacial_order(), this->maximum_temporal_order());
        }

        if (use_gronwall_path) {
            CentrePolynomialRecurrenceResult centre_result =
                graded_series_centre_polynomial_step(
                    p, domy, domt, this->sweeper(),
                    this->minimum_spacial_order(),
                    this->minimum_temporal_order(),
                    this->diagnostics());
            FlowStepTaylorModelType centre_polynomial =
                std::move(centre_result.polynomial);
            if (this->diagnostics()) {
                const auto& defect = centre_result.defect.value();
                const SizeType time_index = centre_polynomial.argument_size() - 1u;

                // General Taylor-model residual experiment.  Define the candidate
                // P as exactly the polynomial part of centre_polynomial (drop its
                // enclosure error, which is not a differentiable function), then
                // evaluate the unrestricted vector field directly on the underlying
                // Taylor models.  TaylorModel elementary operations propagate their
                // own validated truncation/remainder, so this path is not restricted
                // to polynomial dynamics and avoids FunctionPatch composition.
                Vector<FloatDPBounds> general_tm_defect_range(
                    n, FloatDPBounds(0, dp));
                {
                    FlowStepTaylorModelType candidate_polynomial = centre_polynomial;
                    for (SizeType i = 0u; i != n; ++i) {
                        candidate_polynomial.model(i).clobber();
                    }
                    Vector<ValidatedTaylorModelDP> general_field_models =
                        g(candidate_polynomial.models());
                    for (SizeType i = 0u; i != n; ++i) {
                        ValidatedTaylorModelDP dmodel =
                            derivative(candidate_polynomial.get(i), time_index).model();
                        ValidatedTaylorModelDP rmodel =
                            dmodel - general_field_models[i];
                        general_tm_defect_range[i] = cast_singleton(rmodel.range());
                    }
                }

                ValidatedVectorMultivariateFunctionPatch generic_field;
                ValidatedVectorMultivariateFunctionPatch generic_defect;
                {
                    generic_field = compose(g, centre_polynomial);
                    generic_defect = factory.create_zeros(
                        n, centre_polynomial.domain());
                    for (SizeType i = 0u; i != n; ++i) {
                        ValidatedScalarMultivariateFunctionPatch dpoly =
                            derivative(centre_polynomial.get(i), time_index);
                        generic_defect[i] = dpoly - generic_field.get(i);
                    }
                }

                ValidatedVectorMultivariateFunctionPatch initial_polynomial =
                    partial_evaluate(centre_polynomial, time_index, StepSizeType(0.0));
                ValidatedVectorMultivariateFunctionPatch identity_on_domy =
                    factory.create_identity(domy);
                ValidatedVectorMultivariateFunctionPatch initial_defect =
                    initial_polynomial - identity_on_domy;

                // Crude infinity-norm Lipschitz bound on the whole validated
                // local flow box.  Together with the defect range this is enough
                // to form the a-posteriori Gronwall estimate
                //   |e(h)| <= exp(Lh)|e(0)| + (exp(Lh)-1)/L * sup|R|.
                // Print the ingredients first; keep this diagnostic independent
                // of any particular scalar-bound implementation.
                Vector<ValidatedNumericType> local_bounding_values =
                    cast_singleton(local_bounding_box);
                Vector<ValidatedDifferential> dg =
                    g.differential(local_bounding_values, 1u);
                auto lipschitz_inf = mag(dg[0u].gradient()[0u]);
                for (SizeType j = 1u; j != n; ++j) {
                    lipschitz_inf += mag(dg[0u].gradient()[j]);
                }
                for (SizeType i = 1u; i != n; ++i) {
                    auto row_sum = mag(dg[i].gradient()[0u]);
                    for (SizeType j = 1u; j != n; ++j) {
                        row_sum += mag(dg[i].gradient()[j]);
                    }
                    lipschitz_inf = max(lipschitz_inf, row_sum);
                }

                {
                    LOGGING_PRINTLN_AT(1, "[CentrePolynomialDefectDiagnostic]"
                                              << " h=" << h
                                              << " polynomial_errors=" << centre_polynomial.errors()
                                              << " polynomial_range=" << centre_polynomial.range()
                                              << " defect_range=" << generic_defect.range()
                                              << " recurrence_defect_range=" << defect.range()
                                              << " general_tm_defect_range="
                                              << general_tm_defect_range
                                              << " direct_differential_defect_range="
                                              << centre_result.direct_defect_range
                                              << " exact_polynomial_available="
                                              << centre_result.exact_polynomial_available
                                              << " exact_polynomial_degree="
                                              << centre_result.exact_polynomial_degree
                                              << " exact_polynomial_defect_range="
                                              << centre_result.exact_polynomial_defect_range
                                              << " generic_field_range=" << generic_field.range()
                                              << " validated_defect_range=" << defect.range()
                                              << " initial_defect_range=" << initial_defect.range()
                                              << " lipschitz_inf=" << lipschitz_inf);
                }

            }

            // Use the same validated polynomial certificate as the ordinary
            // graded solver. The previous rowwise exp(L*h)*q_i estimate did
            // not account for off-diagonal error transfer.
            const auto certified = certify_graded_gronwall_candidate(
                g, domy, domt, local_bounding_box, factory, std::move(centre_polynomial));
            if (certified.has_value()) {
                const auto& local_candidate = *certified;
                auto physical_candidate = factory.create_zeros(n, local_candidate.domain());
                for (SizeType i = 0u; i != n; ++i) {
                    physical_candidate[i] = factory.create_constant(local_candidate.domain(), centre[i]);
                    for (SizeType j = 0u; j != n; ++j) {
                        physical_candidate[i] = physical_candidate[i] + local_candidate[j]*FloatDPBounds(A[i][j]);
                    }
                }
                gronwall_physical_local_flow = physical_candidate;
                have_gronwall_flow = true;
            }
        }

        // Return to physical coordinates before deciding whether the local
        // approximation satisfies StepMaximumError.  This is the quantity
        // corresponding to the flow model returned by ordinary integrators.
        // Controlled comparison for the QR investigation.  Evaluate the same
        // local step with the original sparse physical Procedure and perform
        // c+A*y / A^{-1} only on graded Differential objects.  The returned
        // model is diagnostic only; acceptance below still uses the existing
        // dense transformed Procedure so this experiment does not alter the
        // integration semantics.
        if (this->diagnostics() && this->preconditioning() == TaylorSeriesPreconditioning::QR && this->minimum_spacial_order() == this->maximum_spacial_order() && this->minimum_temporal_order() == this->maximum_temporal_order()) {
            Vector<ValidatedProcedure> physical_p(f);
            FlowStepTaylorModelType affine_procedure_flow =
                graded_series_flow_step_affine_procedure(
                    physical_p, centre, A, inverse_A,
                    domy, domt, local_bounding_box, physical_bounding_box,
                    this->sweeper(),
                    this->minimum_spacial_order(),
                    this->minimum_temporal_order());
            LOGGING_PRINTLN_AT(1, "[AffineProcedureComparison]"
                                      << " h=" << h
                                      << " dense_local_errors=" << local_flow.errors()
                                      << " affine_procedure_errors="
                                      << affine_procedure_flow.errors());
        }

        if (!have_gronwall_flow && use_gronwall_path && !this->diagnostics()) {
            // The specialised fixed-order QR path can reject its Gronwall
            // candidate for the current step.  Build the ordinary validated
            // graded flow lazily before using it as the safety fallback.
            local_flow = Ariadne::graded_series_flow_step(
                p, domy, domt, doma, local_bounding_box,
                this->step_maximum_error(), this->sweeper(),
                this->minimum_spacial_order(), this->minimum_temporal_order(),
                this->maximum_spacial_order(), this->maximum_temporal_order());
        }

        if (this->diagnostics() || !have_gronwall_flow) {
            physical_local_flow =
                factory.create_zeros(n, local_flow.domain());
            for (SizeType i = 0u; i != n; ++i) {
                physical_local_flow[i] =
                    factory.create_constant(local_flow.domain(), centre[i]);
                for (SizeType j = 0u; j != n; ++j) {
                    physical_local_flow[i] = physical_local_flow[i] + local_flow[j] * FloatDPBounds(A[i][j]);
                }
            }

            if (this->diagnostics()) {
                LOGGING_PRINTLN_AT(1, "[PreconditionedSecondStepCandidate]"
                                          << " mode="
                                          << (this->preconditioning() == TaylorSeriesPreconditioning::QR ? "QR" : "IDENTITY")
                                          << " h=" << h
                                          << " local_errors=" << local_flow.errors()
                                          << " local_error=" << local_flow.error()
                                          << " physical_errors=" << physical_local_flow.errors()
                                          << " physical_error=" << physical_local_flow.error()
                                          << " local_flow_range=" << local_flow.range());
            }
        }

        const Bool gronwall_acceptable =
            have_gronwall_flow && definitely(gronwall_physical_local_flow.error() <= this->step_maximum_error());
        Bool dense_acceptable = false;
        if (!have_gronwall_flow) {
            dense_acceptable =
                definitely(physical_local_flow.error() <= this->step_maximum_error());
        }

        if (this->diagnostics() && have_gronwall_flow) {
            const auto dense_physical_error = physical_local_flow.error();
            LOGGING_PRINTLN_AT(1, "[GronwallAcceptanceComparison]"
                                      << " h=" << h
                                      << " gronwall_physical_error="
                                      << gronwall_physical_local_flow.error()
                                      << " dense_physical_error="
                                      << dense_physical_error
                                      << " gronwall_acceptable=" << gronwall_acceptable
                                      << " dense_acceptable=" << dense_acceptable);
        }

        if (have_gronwall_flow) {
            physical_local_flow = gronwall_physical_local_flow;
        }

        if (gronwall_acceptable) {
            break;
        }

        // If the specialised certification path is unavailable, retain
        // the ordinary validated graded-series result as the production
        // fallback.  This also keeps explicitly requested adaptive-order
        // configurations safe.
        if (dense_acceptable) {
            break;
        }

        const StepSizeType smaller(hlf(hprev).get_d());
        // A rounding or spatial truncation floor need not decrease with h.
        // Match the bounded retry discipline of the timed carried path.
        if (++reductions >= 64u || !(smaller > StepSizeType(0u)) || !(smaller < h)) {
            std::ostringstream message;
            message << "Carried QR could not meet physical error tolerance after "
                    << reductions << " attempts at h=" << h
                    << "; physical error=" << physical_local_flow.error()
                    << "; tolerance=" << this->step_maximum_error();
            throw FlowTimeStepException(message.str());
        }
        hprev = h;
        h = smaller;
        LOGGING_PRINTLN_AT(1,
                           "PreconditionedGradedTaylorSeriesIntegrator reduced h to " << h);
    }

    affine_phase.switch_to(AffineProfileStage::Reconstruction);

    // When both certificates hold, a generic reconstructed Taylor flow may
    // still carry a rounding remainder for this invariant.  Replace it with
    // the mathematically exact physical constant *before* composing.  This
    // does not discard an uncertified error: both the initial singleton and
    // zero derivative on the whole validated flow box have been proven.
    for (SizeType i = 0u; i != n; ++i) {
        if (stationary_components[i]) {
            physical_local_flow[i] =
                factory.create_constant(physical_local_flow.domain(), centre[i]);
        }
    }

    affine_phase.switch_to(AffineProfileStage::Composition);

    // Compose exactly once with the normalised local-initial-set TM y(s).
    // The resulting flowpipe is parameterised by the original enclosure
    // parameters s plus the local time variable.
    const ExactBoxType parameter_domain = state.parameter_domain();
    const ExactBoxType flowpipe_domain = product(parameter_domain, domt);
    ValidatedVectorMultivariateFunctionPatch embedded_mapping =
        embed(state.normalised_mapping(), domt);
    ValidatedScalarMultivariateFunctionPatch time_coordinate =
        factory.create_coordinate(flowpipe_domain, flowpipe_domain.size() - 1u);
    ValidatedVectorMultivariateFunctionPatch arguments =
        join(embedded_mapping, time_coordinate);
    ValidatedVectorMultivariateFunctionPatch flowpipe_mapping =
        compose(physical_local_flow, arguments);

    // For the evolved set, evaluate time before composing with the local
    // initial Taylor model.  Composing the complete space-time flowpipe first
    // and only then evaluating t=h introduces unnecessary mixed space/time
    // terms and substantially larger sweep/remainder errors.  This also
    // matches the TM-integration update X_{l+1}=p_l(X_l,delta_l)+I_l.
    ValidatedVectorMultivariateFunctionPatch local_endpoint =
        partial_evaluate(
            physical_local_flow,
            physical_local_flow.argument_size() - 1u, h);
    ValidatedVectorMultivariateFunctionPatch evolved_mapping =
        compose(local_endpoint, state.normalised_mapping());

    // A physical coordinate with exactly zero derivative is constant in time,
    // even when its initial Taylor model depends on parameters.  Carry its
    // original physical map rather than repeatedly reconstructing it through
    // c+A*y and rotating that approximation in later steps.  The validated
    // zero-range check is over the complete physical flow bound: no
    // nonzero derivative or uncertified remainder is discarded.
    if (state.has_physical_mapping()) {
        const auto& original_physical = state.physical_mapping();
        ARIADNE_PRECONDITION(original_physical.domain() == parameter_domain);
        for (SizeType i = 0u; i != n; ++i) {
            if (definitely(subset(physical_field_ranges[i],
                                  ExactIntervalType(0, 0)))) {
                evolved_mapping[i] = original_physical[i];
                flowpipe_mapping[i] =
                    embed(original_physical[i], domt);
            }
        }
    }

    // A constant composed with a Taylor map stays exactly constant.  Avoid
    // manufacturing an interval remainder in the generic compose pathway.
    for (SizeType i = 0u; i != n; ++i) {
        if (stationary_components[i]) {
            flowpipe_mapping[i] =
                factory.create_constant(flowpipe_domain, centre[i]);
            evolved_mapping[i] =
                factory.create_constant(parameter_domain, centre[i]);
        }
    }

    // Preserve the two-layer TM representation across steps.  Precondition
    // the fresh local endpoint Phi_l(y,h) first, while its remainder is still
    // a single-step remainder, and only then compose the resulting local
    // coordinate map with the accumulated y_l(s).  Re-preconditioning the
    // already-composed physical map rotates its axis-aligned accumulated
    // remainder at every step and causes an artificial wrapping explosion.
    affine_phase.switch_to(AffineProfileStage::Transition);
    PreconditionedTaylorSeriesState local_transition =
        this->precondition(local_endpoint);

    ValidatedVectorMultivariateFunctionPatch next_normalised_mapping =
        compose(
            local_transition.normalised_mapping(),
            state.normalised_mapping());

    ExactBoxType next_local_domain =
        cast_exact_box(widen(next_normalised_mapping.range()));

    PreconditionedTaylorSeriesState final_state(
        local_transition.centre(),
        local_transition.linear_map(),
        std::move(next_local_domain),
        std::move(next_normalised_mapping),
        evolved_mapping);

    return PreconditionedTaylorSeriesStep(
        h, std::move(flowpipe_mapping), std::move(evolved_mapping),
        std::move(final_state));
}

namespace {
// Integrate in local state coordinates while time and conditioning
// parameters keep their native axes. The caller supplies a physical bound.
FlowStepModelType parameter_preconditioned_flow(
    const PreconditionedGradedTaylorSeriesIntegrator& integrator,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedTaylorSeriesState& state,
    const Interval<StepSizeType>& time, const ExactBoxType& parameters,
    const UpperBoxType& physical_bound) {
    const SizeType n = state.centre().size(), np = parameters.dimension();
    ARIADNE_PRECONDITION(n != 0u && field.result_size() == n);
    ARIADNE_PRECONDITION(field.argument_size() == n + np || field.argument_size() == n + 1u + np);
    ARIADNE_PRECONDITION(physical_bound.dimension() == n);
    ARIADNE_PRECONDITION(state.linear_map().row_size() == n && state.linear_map().column_size() == n);
    ARIADNE_PRECONDITION(state.local_domain().dimension() == n);
    ARIADNE_PRECONDITION(time.upper_bound() > time.lower_bound());
    const auto& factory = integrator.function_factory();
    const auto local_bound = precondition_state_box(physical_bound, state.centre(), state.linear_map());
    // Retain the solver's legacy [state,time,parameters] argument order.
    const bool timed = field.argument_size() == n + 1u + np;
    const auto local_field = precondition_vector_field(
        field, state.centre(), state.linear_map(), !timed);
    const auto local_flow = Ariadne::graded_series_flow_step(
        local_field, state.local_domain(), time, parameters, local_bound,
        integrator.step_maximum_error(), integrator.sweeper(),
        integrator.minimum_spacial_order(), integrator.minimum_temporal_order(),
        integrator.maximum_spacial_order(), integrator.maximum_temporal_order());
    auto physical_flow = factory.create_zeros(n, local_flow.domain());
    for (SizeType i = 0u; i != n; ++i) {
        physical_flow[i] = factory.create_constant(local_flow.domain(), state.centre()[i]);
        for (SizeType j = 0u; j != n; ++j)
            physical_flow[i] = physical_flow[i] + local_flow[j] * FloatDPBounds(state.linear_map()[i][j]);
    }
    if (!definitely(physical_flow.error() <= integrator.step_maximum_error()))
        throw FlowTimeStepException("Preconditioned time/parameter flow exceeds physical state error tolerance");
    return FlowStepModelType(physical_flow);
}
} // namespace

PreconditionedTaylorSeriesStep PreconditionedGradedTaylorSeriesIntegrator::preconditioned_step(
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedTaylorSeriesState& state,
    const ValidatedScalarMultivariateFunctionPatch& initial_time,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step) const {
    const SizeType n = state.centre().size(), np = parameters.result_size();
    const auto domain = state.parameter_domain();
    ARIADNE_PRECONDITION(n != 0u && state.local_domain().dimension() == n);
    ARIADNE_PRECONDITION(state.linear_map().row_size() == n && state.linear_map().column_size() == n);
    ARIADNE_PRECONDITION(state.normalised_mapping().result_size() == n);
    ARIADNE_PRECONDITION(initial_time.domain() == domain && parameters.domain() == domain);
    ARIADNE_PRECONDITION(field.result_size() == n);
    ARIADNE_PRECONDITION(field.argument_size() == n + np || field.argument_size() == n + 1u + np);
    ARIADNE_PRECONDITION(static_cast<const StepSizeType&>(maximum_step) > StepSizeType(0u));
    const auto& factory = this->function_factory();
    const bool timed = field.argument_size() == n + 1u + np;
    // External clock t=t0(s)+tau. t0 and p are fixed conditioning axes
    // within this numerical step, composed with their original maps below.
    const auto coordinate = ValidatedScalarMultivariateFunction::coordinates(n + 2u + np);
    List<ValidatedScalarMultivariateFunction> field_arguments;
    for (SizeType i = 0u; i != n; ++i)
        field_arguments.append(coordinate[i]);
    if (timed)
        field_arguments.append(coordinate[n] + coordinate[n + 1u]);
    for (SizeType i = 0u; i != np; ++i)
        field_arguments.append(coordinate[n + 2u + i]);
    const auto clocked = compose(field, ValidatedVectorMultivariateFunction(field_arguments));
    const auto conditioning = join(initial_time, parameters);
    const auto conditioning_domain = cast_exact_box(UpperBoxType(conditioning.range()));
    ARIADNE_PRECONDITION(!conditioning_domain.is_empty() && conditioning_domain.is_bounded());
    // Reconstruct the complete local state box before asking the bounder.
    const auto local_identity = factory.create_identity(state.local_domain());
    auto physical_initial = factory.create_zeros(n, state.local_domain());
    for (SizeType i = 0u; i != n; ++i) {
        physical_initial[i] = factory.create_constant(state.local_domain(), state.centre()[i]);
        for (SizeType j = 0u; j != n; ++j)
            physical_initial[i] = physical_initial[i] + local_identity[j] * FloatDPBounds(state.linear_map()[i][j]);
    }
    auto bounded = this->flow_bounds(clocked, cast_exact_box(widen(physical_initial.range())),
                                     StepSizeType(0u), conditioning_domain, maximum_step);
    auto h = min(bounded.first, static_cast<const StepSizeType&>(maximum_step));
    FlowStepModelType local_flow;
    Nat reductions = 0u;
    for (;;) {
        try {
            local_flow = parameter_preconditioned_flow(*this, clocked, state,
                                                       Interval<StepSizeType>(StepSizeType(0u), h), conditioning_domain, bounded.second);
            break;
        } catch (const FlowTimeStepException&) {
            const auto smaller = hlf(h);
            // A physical-coordinate rounding floor need not improve with h.
            // Fail explicitly instead of halving an exact dyadic forever.
            if (++reductions >= 64u || smaller.get_d() == 0.0 || smaller == h)
                throw;
            h = smaller;
            LOGGING_PRINTLN_AT(1, "Preconditioned timed step reduced duration to " << h);
        }
    }
    const ExactIntervalType elapsed(0, h);
    const auto flow_domain = product(domain, elapsed);
    const auto flow_arguments = join(join(embed(state.normalised_mapping(), elapsed),
                                          factory.create_coordinate(flow_domain, domain.dimension())),
                                     embed(conditioning, elapsed));
    auto flow = compose(local_flow, flow_arguments);
    // Time is the state-dimension axis; fixed conditioning axes follow it.
    const auto local_endpoint = partial_evaluate(local_flow, n, h);
    const auto endpoint_arguments = join(state.normalised_mapping(), conditioning);
    auto endpoint = compose(local_endpoint, endpoint_arguments);
    // Preserve stationary physical components exactly, including correlations.
    if (state.has_physical_mapping()) {
        const auto field_box = product(product(cast_exact_box(bounded.second),
                                               ExactIntervalType(0, h)),
                                       conditioning_domain);
        const auto ranges = apply(clocked, field_box);
        for (SizeType i = 0u; i != n; ++i)
            if (definitely(subset(ranges[i], ExactIntervalType(0, 0)))) {
                endpoint[i] = state.physical_mapping()[i];
                flow[i] = embed(state.physical_mapping()[i], elapsed);
            }
    }
    // Choose the next frame from a parameter slice ONLY to select c,A.
    // The full parameter-dependent endpoint is retained and composed below.
    auto frame_seed = ValidatedVectorMultivariateFunctionPatch(local_endpoint);
    for (SizeType i = frame_seed.argument_size(); i > n; --i)
        frame_seed = partial_evaluate(frame_seed, i - 1u, FloatDPBounds(frame_seed.domain()[i - 1u].midpoint()));
    const auto frame = this->precondition(frame_seed);
    const auto inverse_map = inverse(frame.linear_map());
    auto local_coordinates = factory.create_zeros(n, local_endpoint.domain());
    for (SizeType i = 0u; i != n; ++i)
        for (SizeType j = 0u; j != n; ++j)
            local_coordinates[i] = local_coordinates[i] +
                                   (local_endpoint[j] - FloatDPBounds(frame.centre()[j])) * inverse_map[i][j];
    auto normalised = compose(local_coordinates, endpoint_arguments);
    PreconditionedTaylorSeriesState final(frame.centre(), frame.linear_map(),
                                          cast_exact_box(widen(normalised.range())), normalised, endpoint);
    return PreconditionedTaylorSeriesStep(h, flow, endpoint, final);
}

FlowStepModelType PreconditionedGradedTaylorSeriesIntegrator::flow_step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const Interval<StepSizeType>& time, const ExactBoxType& parameters,
    const UpperBoxType& bound) const {
    const auto state = this->precondition(this->function_factory().create_identity(initial));
    const auto local_flow = parameter_preconditioned_flow(*this, field, state, time, parameters, bound);
    const auto domain = product(product(initial, ExactIntervalType(time)), parameters);
    const auto coordinates = this->function_factory().create_identity(domain);
    auto arguments = this->function_factory().create_zeros(domain.dimension(), domain);
    const auto inverse_map = inverse(state.linear_map());
    for (SizeType i = 0u; i != initial.dimension(); ++i)
        for (SizeType j = 0u; j != initial.dimension(); ++j)
            arguments[i] = arguments[i] + (coordinates[j] - FloatDPBounds(state.centre()[j])) * inverse_map[i][j];
    for (SizeType i = initial.dimension(); i != domain.dimension(); ++i)
        arguments[i] = coordinates[i];
    const auto result = compose(local_flow, arguments);
    if (!definitely(result.error() <= this->step_maximum_error()))
        throw FlowTimeStepException("Preconditioned physical flow composition exceeds error tolerance");
    return FlowStepModelType(result);
}

FlowStepModelType
    PreconditionedGradedTaylorSeriesIntegrator::flow_step(
        const ValidatedVectorMultivariateFunction& f,
        const ExactBoxType& domx,
        const StepSizeType& h,
        const UpperBoxType& bndx) const {
    const SizeType n = domx.size();
    ARIADNE_PRECONDITION(f.result_size() == n);
    ARIADNE_PRECONDITION(f.argument_size() == n);

    ARIADNE_PRECONDITION(bndx.dimension() == n);

    Vector<FloatDP> centre(n, FloatDP(dp));
    Vector<FloatDP> radius(n, FloatDP(dp));
    for (SizeType i = 0u; i != n; ++i) {
        centre[i] = domx[i].midpoint().raw();
        radius[i] = domx[i].radius().upper().raw();
        if (radius[i] == FloatDP(0, dp)) {
            return GradedTaylorSeriesIntegrator::flow_step(f, domx, h, bndx);
        }
    }

    ExactBoxType unit_domain(n, ExactIntervalType(-1, +1));
    const auto& factory = this->function_factory();

    // x = c + R y, with diagonal R.  Build the transformed vector field
    // y' = R^{-1} f(c+Ry) as a validated function on the normalised domain.
    ValidatedVectorMultivariateFunctionPatch y = factory.create_identity(unit_domain);
    ValidatedVectorMultivariateFunctionPatch x_of_y = factory.create_zeros(n, unit_domain);
    for (SizeType i = 0u; i != n; ++i) {
        x_of_y[i] = factory.create_constant(unit_domain, centre[i]) + y[i] * FloatDPBounds(radius[i]);
    }

    ValidatedVectorMultivariateFunctionPatch gpatch = compose(f, x_of_y);
    for (SizeType i = 0u; i != n; ++i) {
        gpatch[i] = gpatch[i] / FloatDPBounds(radius[i]);
    }
    ValidatedVectorMultivariateFunction g = cast_unrestricted(gpatch);

    UpperBoxType normalized_bounding_box(n);
    for (SizeType i = 0u; i != n; ++i) {
        const FloatDPBounds bx = cast_singleton(bndx[i]);
        const FloatDPBounds nb = (bx - centre[i]) / radius[i];
        normalized_bounding_box[i] = UpperIntervalType(nb.lower(), nb.upper());
    }

    ExactIntervalType domt(0, h);
    ExactBoxType doma;
    Vector<ValidatedProcedure> p(g);
    FlowStepModelType yflow = Ariadne::graded_series_flow_step(
        p, unit_domain, domt, doma, normalized_bounding_box,
        this->step_maximum_error(), this->sweeper(),
        this->minimum_spacial_order(), this->minimum_temporal_order(),
        this->maximum_spacial_order(), this->maximum_temporal_order());

    if (possibly(yflow.error() > this->step_maximum_error())) {
        ARIADNE_THROW(FlowTimeStepException,
                      "PreconditionedGradedTaylorSeriesIntegrator::flow_step",
                      "Integration of " << f << " over " << domx
                                        << " for time interval " << domt
                                        << " has normalised-flow error " << yflow.errors()
                                        << ", which exceeds maximum single-step error "
                                        << this->step_maximum_error())
    }

    // Convert y(t) back to x(t)=c+Ry while the flow is still expressed over
    // the normalised state coordinates.
    ValidatedVectorMultivariateFunctionPatch physical_yflow = yflow;
    for (SizeType i = 0u; i != n; ++i) {
        physical_yflow[i] = factory.create_constant(yflow.domain(), centre[i]) + yflow[i] * FloatDPBounds(radius[i]);
    }

    // Re-express the model on the original physical state domain so callers
    // can use it exactly like any other IntegratorInterface flow model.
    ExactBoxType physical_flow_domain = product(domx, domt);
    ValidatedVectorMultivariateFunctionPatch physical_id =
        factory.create_identity(physical_flow_domain);
    ValidatedVectorMultivariateFunctionPatch normalising_arguments =
        factory.create_zeros(n + 1u, physical_flow_domain);
    for (SizeType i = 0u; i != n; ++i) {
        normalising_arguments[i] =
            (physical_id[i] - FloatDPBounds(centre[i])) / FloatDPBounds(radius[i]);
    }
    normalising_arguments[n] = physical_id[n];

    return FlowStepModelType(compose(physical_yflow, normalising_arguments));
}

template<class X>
Void truncate(Differential<X>& x, DegreeType spacial_order_, DegreeType temporal_order_) {
    SizeType n = x.argument_size() - 1;
    typename Differential<X>::Iterator write_iter = x.begin();
    typename Differential<X>::ConstIterator read_iter = x.begin();
    while (read_iter != x.end()) {
        UniformConstReference<MultiIndex> index = read_iter->index();
        if (index[n] > temporal_order_ || index[n] + spacial_order_ < index.degree()) {
        } else {
            *write_iter = *read_iter;
            ++write_iter;
        }
        ++read_iter;
    }
    x.expansion().resize(static_cast<SizeType>(write_iter - x.begin()));
}

template<class X>
Void truncate(Vector<Differential<X>>& x, DegreeType spacial_order_, DegreeType temporal_order_) {
    for (DegreeType i = 0; i != x.size(); ++i) {
        truncate(x[i], spacial_order_, temporal_order_);
    }
}

AffineIntegrator::AffineIntegrator(SpacialOrder spacial_order_, TemporalOrder temporal_order_)
    : BoundedIntegratorBase(Sweeper<FloatDP>(), lipschitz_tolerance = DEFAULT_LIPSCHITZ_TOLERANCE), _spacial_order(spacial_order_), _temporal_order(temporal_order_) {
    ARIADNE_PRECONDITION(static_cast<SizeType>(_spacial_order) + _temporal_order <= std::numeric_limits<DegreeType>::max());
}

Vector<ValidatedDifferential>
    AffineIntegrator::flow_derivative(const ValidatedVectorMultivariateFunction& f, const Vector<ValidatedNumericType>& dom) const {
    ARIADNE_PRECONDITION(f.result_size() == dom.size());
    ARIADNE_PRECONDITION(f.argument_size() == dom.size());
    const DegreeType deg = this->_spacial_order + this->_temporal_order;
    Vector<ValidatedDifferential> dx(f.result_size(), ValidatedDifferential(f.result_size() + 1, deg, FloatDP(0, dp)));
    for (SizeType i = 0; i < f.result_size(); ++i) {
        dx[i] = ValidatedDifferential::variable(f.result_size() + 1, deg, dom[i], i);
    }
    Vector<ValidatedDifferential> dphi = dx;

    for (DegreeType i = 0; i != _temporal_order; ++i) {
        dphi = antiderivative(f.evaluate(dphi), dom.size()) + dx;
    }
    truncate(dphi, this->_spacial_order, this->_temporal_order);
    return dphi;
}

FlowStepModelType
    AffineIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& dom, const StepSizeType& h, const UpperBoxType& bbox) const {
    return this->flow_step(f, dom, Interval<StepSizeType>(0, h), ExactBoxType(), bbox);
}

FlowStepModelType
    AffineIntegrator::flow_step(const ValidatedVectorMultivariateFunction& f, const ExactBoxType& domx,
                                const Interval<StepSizeType>& domt, const ExactBoxType& doma, const UpperBoxType& bndx) const {
    // The graded expansion retains mixed space/time terms and bounds the
    // highest spatial and temporal coefficients over the enclosing box.
    // Assembling only the constant and linear monomials loses both terms
    // and their remainder, even for x'=x.
    return Ariadne::graded_series_flow_step(Vector<ValidatedProcedure>(f),
                                            domx, ExactIntervalType(domt), doma, bndx, Sweeper<FloatDP>(),
                                            this->spacial_order(), this->temporal_order());
}

OutputStream& AffineIntegrator::_write(OutputStream& os) const {
    os << "AffineIntegrator"
       << "( function_factory = " << this->function_factory()
       << ", spacial_order = " << this->spacial_order()
       << ", temporal_order = " << this->temporal_order()
       << " )";
    return os;
}

} // namespace Ariadne
