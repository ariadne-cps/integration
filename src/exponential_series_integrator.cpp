/***************************************************************************
 *            src/exponential_series_integrator.cpp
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

/** @file src/exponential_series_integrator.cpp
 *  @brief A posteriori exponential series solver and residual refinement.
 */

#include "integration/exponential_series_integrator.hpp"

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "affine_step_profile.hpp"
#include "algebra/matrix_semigroup.hpp"
#include "exponential_polynomial.hpp"
#include "native_parameter_step.hpp"
#include "function/taylor_function.hpp"
#include "series_flow_evidence.hpp"
#include "numerical_producer.hpp"
#include "ordinary_additive_producer.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/posterior_correction.hpp"
#include "state_jacobian_bound.hpp"
#include "vector_posterior_correction.hpp"

namespace Ariadne {
namespace {

using DPExponentialBounds = FloatDPBounds;
using DPExponentialVectorModel = ValidatedVectorMultivariateTaylorFunctionModelDP;

using IntegrationDetail::certify_comparison_slab;
using IntegrationDetail::ComparisonSlabRadii;
using IntegrationDetail::CorrectionVector;
using IntegrationDetail::ExponentialProfileTimer;
using IntegrationDetail::finite_interval;

//! \brief Numerical metadata for the timed or autonomous equation.
//! \details The reference's internal time coordinate is last. Physical
//! field arguments always put the absolute time before fixed parameters.
struct EquationCoordinates {
    bool timed;
    StepSizeType initial_time;
    ExactBoxType parameters;
};

//! \brief Lift a state enclosure to the field's argument box on one slab.
ExactBoxType field_box(const ExactBoxType& state, const EquationCoordinates& coordinates,
                       const StepSizeType& left, const StepSizeType& right) {
    if (!coordinates.timed) {
        return state;
    }
    return product(state, IntegrationDetail::outward_time_domain(coordinates.initial_time + left, coordinates.initial_time + right), coordinates.parameters);
}

//! \brief The common precision-parametric nonlinear exponential numerical kernel.
//! \details All forcing and proof arithmetic has one implementation. The
//! surrounding producer owns only proposal order and the common acceptance policy.
template<class Raw>
struct NativeExponentialKernel {
    using X = Bounds<Raw>;
    using P = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using S = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    const typename Raw::PrecisionType precision;

    //! \brief Require the native representation produced by the reference kernel.
    const P& native_reference(const ValidatedVectorMultivariateFunctionPatch& patch) const {
        const auto* concrete = dynamic_cast<const P*>(patch.raw_pointer());
        if (concrete == nullptr || concrete->precision() != precision) {
            throw std::invalid_argument("Exponential reference has incompatible native representation or precision");
        }
        return *concrete;
    }

    //! \brief Bound the infinity norm of a native patch's entire range.
    Raw range_radius(const P& patch) const {
        const auto values = patch.range();
        Raw result(0u, precision);
        for (SizeType i = 0u; i != patch.result_size(); ++i) {
            const X value = cast_singleton(values[i]);
            if (value.precision() != precision || !finite_interval(value)) {
                throw FlowTimeStepException("Nonfinite or incompatible exponential residual range");
            }
            const auto entry = abs(value).upper_raw();
            if (entry > result) {
                result = entry;
            }
        }
        return result;
    }

    //! \brief Enclose the reference patch, its point polynomial and correction ball.
    //! \details Native symmetric remainder enclosures contain both the exact
    //! reference and its polynomial. The outward-expanded box is convex.
    Vector<X> correction_domain(const typename P::RangeType& reference, const Raw& radius) const {
        if (radius.precision() != precision)
            throw std::invalid_argument("Exponential correction radius precision mismatch");
        Vector<X> result(reference.dimension(), precision);
        for (SizeType i = 0u; i != reference.dimension(); ++i) {
            const X value = cast_singleton(reference[i]) + X(-radius, radius);
            if (value.precision() != precision || !finite_interval(value))
                throw FlowTimeStepException("Nonfinite exponential correction domain");
            result.set(i, value);
        }
        return result;
    }

    //! \brief Assemble native field arguments; only representation domains use DP.
    Vector<X> native_field_box(const Vector<X>& state, const EquationCoordinates& coordinates,
                               const StepSizeType& left, const StepSizeType& right) const {
        if (!coordinates.timed) return state;
        const auto clock = [&]() -> X {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return cast_singleton(IntegrationDetail::outward_time_domain(coordinates.initial_time + left,
                                                                            coordinates.initial_time + right));
            else return X(coordinates.initial_time + left, coordinates.initial_time + right, precision);
        }();
        Vector<X> arguments(state.size() + 1u + coordinates.parameters.dimension(), precision);
        for (SizeType i = 0u; i != state.size(); ++i) arguments.set(i, state[i]);
        arguments.set(state.size(), clock);
        for (SizeType j = 0u; j != coordinates.parameters.dimension(); ++j)
            arguments.set(state.size()+1u+j, X(Dyadic(coordinates.parameters[j].lower_bound()),
                                             Dyadic(coordinates.parameters[j].upper_bound()), precision));
        return arguments;
    }

    //! \brief Select the frozen linear part in the same arithmetic as the reference.
    Matrix<X> select_linear(const ValidatedVectorMultivariateFunction& field,
                            const ExactBoxType& initial, const EquationCoordinates& coordinates) const {
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            return exponential_linear_part(field, field_box(initial, coordinates, StepSizeType(0u), StepSizeType(0u)));
        } else {
            Vector<X> state(initial.dimension(), precision);
            for (SizeType i = 0u; i != state.size(); ++i)
                state.set(i, X(Dyadic(initial[i].lower_bound()), Dyadic(initial[i].upper_bound()), precision));
            return exponential_linear_part(field, native_field_box(state, coordinates, StepSizeType(0u), StepSizeType(0u)), precision);
        }
    }

    //! \brief Choose the exact polynomial represented by the native coefficients.
    //! \details This is candidate selection only. Every discarded remainder
    //! must be accounted for by a separate certificate when used for validation.
    P point_polynomial(P candidate) const {
        if (!is_finite(candidate.error().raw())) {
            throw FlowTimeStepException("Nonfinite exponential candidate approximation");
        }
        for (SizeType i = 0u; i != candidate.result_size(); ++i) {
            candidate.model(i).set_error(0u);
        }
        (void)range_radius(candidate);
        return candidate;
    }

    //! \brief Construct physical state coordinates on the state/parameter domain.
    P state_identity(const ExactBoxType& domain, SizeType dimension,
                     const Sweeper<Raw>& sweeper) const {
        return domain.dimension() == dimension ? P::identity(domain, sweeper)
                                               : P::projection(domain, range(0u, dimension), sweeper);
    }

    //! \brief Compose the physical field with a state patch and absolute clock.
    //! \details The clock and parameters are not perturbed by state corrections.
    //! Their original coordinate maps are used in each residual evaluation.
    P compose_equation_field(const ValidatedVectorMultivariateFunction& field,
                             const P& state, const EquationCoordinates& coordinates, const S& clock) const {
        if (!coordinates.timed) {
            return compose(field, state);
        }
        auto arguments = join(state, clock);
        const auto domain = state.domain();
        const SizeType n = state.result_size();
        for (SizeType j = 0u; j != coordinates.parameters.dimension(); ++j) {
            arguments = join(arguments, S::coordinate(domain, n + j, state.properties()));
        }
        return compose(field, arguments);
    }

    //! \brief Form the residual using a state patch and the corresponding absolute clock.
    P residual_value(const ValidatedVectorMultivariateFunction& field, const Matrix<X>& linear,
                     const P& state, const EquationCoordinates& coordinates, const S& clock) const {
        return compose_equation_field(field, state, coordinates, clock) - linear * state;
    }

    //! \brief Construct a polynomial candidate for the residual at one time node.
    //! \details No claim about its error between nodes is made here.
    P residual_sample(const ValidatedVectorMultivariateFunction& field,
                      const Matrix<X>& linear, P state,
                      const Sweeper<Raw>& spatial_sweeper,
                      const EquationCoordinates& coordinates, const StepSizeType& elapsed) const {
        state.set_properties(spatial_sweeper);
        if (!coordinates.timed) {
            return compose(field, state) - linear * state;
        }
        const auto clock = S::constant(state.domain(), X(coordinates.initial_time + elapsed, precision),
                                       spatial_sweeper);
        return residual_value(field, linear, state, coordinates, clock);
    }

    //! \brief Native constant-forcing reference proposal, shared by both paths.
    std::vector<P> prepare_constant_forcing(const ValidatedVectorMultivariateFunction& field,
        const Matrix<X>& linear, const ExactBoxType& argument_domain, SizeType n,
        const Sweeper<Raw>& spatial_sweeper, const EquationCoordinates& coordinates) const {
        ExponentialProfileTimer timing(ExponentialProfileStage::ConstantForcing);
        const auto spatial_identity = state_identity(argument_domain, n, spatial_sweeper);
        auto coefficient = residual_sample(field, linear, spatial_identity, spatial_sweeper,
                                           coordinates, StepSizeType(0u));
        const Sweeper<Raw> reference_sweeper = TrivialSweeper<Raw>(precision);
        coefficient.set_properties(reference_sweeper);
        return {point_polynomial(std::move(coefficient))};
    }

    //! \brief Independent native graded forcing proposal, shared by both paths.
    std::vector<P> prepare_graded_forcing(const ValidatedVectorMultivariateFunction& field,
        const Matrix<X>& linear, const ExactBoxType& initial, const ExactBoxType& parameters,
        const StepSizeType& initial_time, const StepSizeType& duration,
        DegreeType spatial_degree, unsigned residual_order) const {
        ExponentialProfileTimer timing(ExponentialProfileStage::GradedForcing);
        auto coefficients = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return graded_flow_residual_coefficients(field, linear, initial, parameters, initial_time, duration,
                    spatial_degree, static_cast<DegreeType>(residual_order));
            else
                return graded_flow_residual_coefficients(field, linear, initial, parameters, initial_time, duration,
                    spatial_degree, static_cast<DegreeType>(residual_order), precision);
        }();
        for (auto& entry : coefficients) entry = point_polynomial(std::move(entry));
        return coefficients;
    }

    //! \brief Interpolate residual samples in normalized time by Lagrange polynomials.
    //! \details Choose dyadic nodes including both endpoints. All coefficient
    //! computations are performed in native Taylor arithmetic. Only the point
    //! polynomial part of the resulting coefficients defines the next reference;
    //! the independent defect certificate, not interpolation accuracy, validates it.
    //! The returned coefficients are in the divided-power convention j!*[u^j].
    std::vector<P> interpolate_residual(
        const ValidatedVectorMultivariateFunction& field, const Matrix<X>& linear,
        const ExactBoxType& initial, const ValidatedIntegrationStep& reference,
        const Sweeper<Raw>& spatial_sweeper, unsigned forcing_degree,
        const EquationCoordinates& coordinates) const {
        const auto duration = reference.time_step();
        StepSizeType spacing = duration;
        for (unsigned count = 1u; count < forcing_degree; count *= 2u) {
            spacing = hlf(spacing);
        }
        std::vector<X> nodes;
        std::vector<P> samples;
        StepSizeType elapsed(0u);
        const auto identity = state_identity(initial, linear.row_size(), spatial_sweeper);
        for (unsigned j = 0u; j <= forcing_degree; ++j) {
            if (j == forcing_degree) {
                elapsed = duration;
            }
            nodes.push_back(X(elapsed, precision) / X(duration, precision));
            if (j == 0u) {
                samples.push_back(residual_sample(field, linear, identity, spatial_sweeper, coordinates, elapsed));
            } else if (j == forcing_degree) {
                samples.push_back(residual_sample(field, linear, native_reference(reference.evolve_model()),
                                                  spatial_sweeper, coordinates, elapsed));
            } else {
                const auto sections = reference.reach_sections(reference.initial_time() + elapsed);
                samples.push_back(residual_sample(field, linear, native_reference(sections[0u]),
                                                  spatial_sweeper, coordinates, elapsed));
            }
            elapsed += spacing;
        }
        const X zero(0u, precision);
        const X one(1u, precision);
        const SizeType count = static_cast<SizeType>(forcing_degree) + 1u;
        std::vector<P> coefficients(count, zero * identity);
        for (SizeType j = 0u; j != count; ++j) {
            std::vector<X> weights{one};
            for (SizeType i = 0u; i != count; ++i) {
                if (i == j) {
                    continue;
                }
                const X denominator = nodes[j] - nodes[i];
                if (!finite_interval(denominator) ||
                    (denominator.lower_raw() <= zero.lower_raw() &&
                     denominator.upper_raw() >= zero.upper_raw())) {
                    throw FlowTimeStepException("Exponential interpolation nodes are indistinguishable");
                }
                std::vector<X> next(weights.size() + 1u, zero);
                for (SizeType k = 0u; k != weights.size(); ++k) {
                    next[k] -= (nodes[i] * weights[k]) / denominator;
                    next[k + 1u] += weights[k] / denominator;
                }
                weights = std::move(next);
            }
            for (SizeType k = 0u; k != count; ++k) {
                coefficients[k] = coefficients[k] + weights[k] * samples[j];
            }
        }
        X factorial(1u, precision);
        const Sweeper<Raw> reference_sweeper = TrivialSweeper<Raw>(precision);
        for (SizeType k = 0u; k != count; ++k) {
            if (k != 0u) {
                factorial *= X(static_cast<unsigned>(k), precision);
            }
            auto coefficient = factorial * coefficients[k];
            coefficient.set_properties(reference_sweeper);
            coefficients[k] = point_polynomial(std::move(coefficient));
        }
        return coefficients;
    }

    //! \brief Evaluate the exact divided-power forcing polynomial on a reference slab.
    P forcing_on_slab(const std::vector<P>& forcing, const P& reference,
                      const StepSizeType& duration) const {
        const auto domain = reference.domain();
        const SizeType time_index = forcing.front().argument_size();
        const auto normalized_time = S::coordinate(domain, time_index, reference.properties()) / X(duration, precision);
        auto result = embed(forcing.back(), domain[time_index]);
        for (SizeType j = forcing.size() - 1u; j != 0u; --j) {
            result = embed(forcing[j - 1u], domain[time_index]) +
                     (normalized_time / X(static_cast<unsigned>(j), precision)) * result;
        }
        return result;
    }

    //! \brief Propagate nonnegative convolution bounds with outward arithmetic.
    //! \details For an upper bound W(a) at the left endpoint and a local
    //! integrand bound w, W(t) <= M*W(a)+K*w throughout the slab;
    //! M can be replaced by the endpoint semigroup bound at its right edge.
    TypedPosteriorCorrectionBounds<Raw> advance_correction(const TypedPosteriorCorrectionBounds<Raw>& previous,
                                                 const Raw& factor, const Raw& integral,
                                                 const Raw& defect, const Raw& lipschitz) const {
        const X next_defect = X(factor) * X(previous.defect) + X(integral) * X(defect);
        const X next_contraction = X(factor) * X(previous.contraction) + X(integral) * X(lipschitz);
        if (!finite_interval(next_defect) || !finite_interval(next_contraction)) {
            throw FlowTimeStepException("Nonfinite exponential correction convolution");
        }
        return {next_defect.upper_raw(), next_contraction.upper_raw()};
    }

    //! \brief Joint scalar and componentwise Jacobian bounds on the correction domain.
    //! \details residual_abs bounds |D(f-L*x)| entrywise. comparison is the
    //! point Metzler majorant of Df: upper diagonal, absolute off diagonal.
    //! The same state Jacobian evaluation supplies both certificates.
    struct ExponentialCorrectionJacobian {
        Raw infinity_norm;
        Matrix<X> residual_abs;
        Matrix<X> comparison;
    };

    //! \brief Bound the two Jacobians without evaluating the field twice.
    std::optional<ExponentialCorrectionJacobian> correction_jacobian(
        const ValidatedVectorMultivariateFunction& field, const Vector<X>& arguments,
        const Matrix<X>& linear) const {
        if (arguments.size() != field.argument_size() || linear.row_size() != field.result_size() ||
            linear.column_size() != field.result_size())
            throw std::invalid_argument("Invalid exponential correction Jacobian dimensions");
        for (SizeType i = 0u; i != arguments.size(); ++i)
            if (arguments[i].precision() != precision || !finite_interval(arguments[i]))
                return std::nullopt;
        const auto jac = field.jacobian(arguments);
        const SizeType n = linear.row_size();
        const X zero(0u, precision);
        ExponentialCorrectionJacobian result{
            zero.upper_raw(), Matrix<X>(n, n, zero), Matrix<X>(n, n, zero)};
        for (SizeType i = 0u; i != n; ++i) {
            X row_sum(zero);
            for (SizeType j = 0u; j != n; ++j) {
                const X entry = jac[i][j];
                if (entry.precision() != precision || linear[i][j].precision() != precision ||
                    !finite_interval(entry) || !finite_interval(linear[i][j])) {
                    return std::nullopt;
                }
                const X delta = entry - linear[i][j];
                if (!finite_interval(delta)) {
                    return std::nullopt;
                }
                const X magnitude = abs(delta);
                row_sum += magnitude;
                result.residual_abs[i][j] = X(magnitude.upper_raw());
                result.comparison[i][j] = X(i == j ? entry.upper_raw() : abs(entry).upper_raw());
            }
            if (!finite_interval(row_sum)) {
                return std::nullopt;
            }
            if (row_sum.upper_raw() > result.infinity_norm) {
                result.infinity_norm = row_sum.upper_raw();
            }
        }
        return result;
    }

    //! \brief Retain the native validated defect patch before taking its range.
    P prepare_reference_defect(const ValidatedVectorMultivariateFunction& field,
        const Matrix<X>& linear, const std::vector<P>& forcing, const P& native,
        const StepSizeType& duration, const EquationCoordinates& coordinates,
        const Sweeper<Raw>& evaluation_sweeper) const {
        const auto domain = native.domain();
        const SizeType time_index = forcing.front().argument_size();
        const auto polynomial = [&]() {
            ExponentialProfileTimer preparation_timing(ExponentialProfileStage::DefectPreparation);
            auto point = point_polynomial(native);
            point.set_properties(evaluation_sweeper);
            return point;
        }();
        const auto field_patch = [&]() {
            ExponentialProfileTimer composition_timing(ExponentialProfileStage::DefectFieldComposition);
            if (!coordinates.timed) {
                return compose(field, polynomial);
            }
            const auto clock = S::coordinate(domain, time_index, evaluation_sweeper) +
                               X(coordinates.initial_time, precision);
            return compose_equation_field(field, polynomial, coordinates, clock);
        }();
        const auto linear_patch = [&]() {
            ExponentialProfileTimer linear_timing(ExponentialProfileStage::DefectLinearProduct);
            return IntegrationDetail::coefficient_matrix_product(linear, polynomial);
        }();
        // Preserve the original left-associated validated subtraction.
        // Keep the forcing's original validated arithmetic and errors.
        const auto forcing_patch = [&]() {
            ExponentialProfileTimer forcing_timing(ExponentialProfileStage::DefectForcing);
            auto result = forcing_on_slab(forcing, native, duration);
            result.set_properties(evaluation_sweeper);
            return result;
        }();
        return (field_patch - linear_patch) - forcing_patch;
    }

    //! \brief Certify the exact forced reference against the nonlinear ODE.
    //! \details On each slab let Y be the native reference's point polynomial,
    //! E its uniform representation error, p the exact forcing and eta a
    //! validated bound for D(f-L*x) on the expanded reference range. Then
    //! ||g(y)-p|| <= ||g(Y)-p|| + eta*E. The first term is evaluated by
    //! validated Taylor composition, retaining dependencies and arithmetic errors.
    //! The second term uses only the residual Jacobian, not the stiff L.
    //! Accumulate both defect and Lipschitz convolutions with the semigroup.
    //! A global or sequential slab-wise correction-ball self-map and contraction
    //! certify every fixed initial point. Alternatively, componentwise differential
    //! comparison with a Metzler majorant of Df gives a strict no-exit certificate,
    //! using the same domain and defect. Both proofs are independent; take the
    //! smaller certified radius in each coordinate. Slabs do not restart the ODE
    //! or reference.
    std::optional<IntegrationDetail::TypedNativeParameterErrorEnvelope<Raw>> certify_reference_radii(
        const ValidatedVectorMultivariateFunction& field, const Matrix<X>& linear,
        const std::vector<P>& forcing, const ValidatedIntegrationStep& reference,
        const Raw& trial_radius, DegreeType evaluation_degree,
        const EquationCoordinates& coordinates,
        const std::vector<P>* retained_defects = nullptr,
        const std::optional<ExactBoxType>& observation = std::nullopt) const {
        if (trial_radius.precision() != precision || linear.zero_element().precision() != precision)
            throw std::invalid_argument("Exponential certificate precision mismatch");
        if (retained_defects != nullptr && retained_defects->size() != reference.reach_models().size())
            throw std::logic_error("Exponential defect/slab count mismatch");
        if (observation && !definitely(subset(*observation, reference.evolve_model().domain())))
            throw std::invalid_argument("Invalid exponential reference observation");
        const Raw zero(0u, precision);
        const auto logarithmic_norm = log_norm(linear);
        bool scalar_available = is_finite(logarithmic_norm.raw());
        // Retain the established scalar path for one-dimensional problems.
        bool comparison_available = linear.row_size() > 1u;
        std::vector<IntegrationDetail::TypedComparisonSlabRadii<Raw>> comparison_radii;
        comparison_radii.reserve(reference.reach_models().size());
        IntegrationDetail::TypedCorrectionVector<Raw> incoming(linear.row_size(), zero);
        const Sweeper<Raw> evaluation_sweeper = GradedSweeper<Raw>(precision, evaluation_degree);
        const auto duration = reference.time_step();
        const SizeType time_index = forcing.front().argument_size();
        std::vector<TypedPosteriorSlabBounds<Raw>> bounds;
        bounds.reserve(reference.reach_models().size());
        std::vector<TypedPosteriorSlabTransferBounds<Raw>> transfers;
        transfers.reserve(reference.reach_models().size());
        TypedPosteriorCorrectionBounds<Raw> previous{zero, zero};
        StepSizeType previous_end(0u);
        SizeType defect_index = 0u;
        for (const auto& patch: reference.reach_models()) {
            const P& native = native_reference(patch);
            const auto domain = native.domain();
            const StepSizeType left(domain[time_index].lower_bound());
            const StepSizeType right(domain[time_index].upper_bound());
            if (left != previous_end || !(right > left)) {
                throw std::logic_error("Exponential reference slabs must be a contiguous ordered partition");
            }
            const auto observed_domain = observation ? product(*observation, domain[time_index]) : domain;
            const auto jacobian = [&]() {
                ExponentialProfileTimer timing(ExponentialProfileStage::ResidualJacobian);
                const auto values = observation
                    ? native.range(observed_domain, BoundingMethod::Bernstein, 0u) : native.range();
                const auto state_box = correction_domain(values, trial_radius);
                return correction_jacobian(field, native_field_box(state_box, coordinates, left, right), linear);
            }();
            if (!jacobian.has_value()) {
                return std::nullopt;
            }
            IntegrationDetail::TypedCorrectionVector<Raw> component_defect;
            if (comparison_available) {
                component_defect.reserve(native.result_size());
            }
            const X local_defect = [&]() {
                ExponentialProfileTimer timing(ExponentialProfileStage::Defect);
                // The legacy path evaluates on demand; the producer supplies
                // the same validated global defect patch for every observation.
                std::optional<P> computed;
                if (retained_defects == nullptr)
                    computed.emplace(prepare_reference_defect(field, linear, forcing, native,
                        duration, coordinates, evaluation_sweeper));
                const auto& defect_patch = retained_defects == nullptr
                    ? *computed : (*retained_defects)[defect_index];
                ExponentialProfileTimer range_timing(ExponentialProfileStage::DefectRange);
                const auto values = observation
                    ? defect_patch.range(observed_domain, BoundingMethod::Bernstein, 0u)
                    : defect_patch.range();
                Raw polynomial_defect(zero);
                for (SizeType i = 0u; i != native.result_size(); ++i) {
                    const X value = cast_singleton(values[i]);
                    if (value.precision() != precision || !finite_interval(value)) {
                        throw FlowTimeStepException("Nonfinite exponential residual range");
                    }
                    const Raw magnitude = abs(value).upper_raw();
                    if (magnitude > polynomial_defect) {
                        polynomial_defect = magnitude;
                    }
                    if (comparison_available) {
                        X bound(magnitude);
                        for (SizeType j = 0u; j != native.result_size(); ++j) {
                            bound += jacobian->residual_abs[i][j] * X(native.model(j).error().raw());
                        }
                        if (!finite_interval(bound)) {
                            comparison_available = false;
                        } else {
                            component_defect.push_back(bound.upper_raw());
                        }
                    }
                }
                return X(polynomial_defect) + X(jacobian->infinity_norm) * X(native.error().raw());
            }();
            const X length(right - left, precision);
            if (!finite_interval(length) || length.lower_raw() <= zero) {
                return std::nullopt;
            }
            if (scalar_available) {
                ExponentialProfileTimer convolution_timing(ExponentialProfileStage::Semigroup);
                const auto uniform = semigroup_bound(logarithmic_norm, X(zero, length.upper_raw()));
                const auto endpoint = semigroup_bound(logarithmic_norm, length);
                const auto integral = semigroup_integral_bound(logarithmic_norm, length);
                if (!finite_interval(local_defect) || !is_finite(uniform.raw()) ||
                    !is_finite(endpoint.raw()) || !is_finite(integral.raw())) {
                    scalar_available = false;
                } else {
                    try {
                        const auto tube = advance_correction(previous, uniform.raw(), integral.raw(),
                                                             local_defect.upper_raw(), jacobian->infinity_norm);
                        const auto end = advance_correction(previous, endpoint.raw(), integral.raw(),
                                                            local_defect.upper_raw(), jacobian->infinity_norm);
                        const auto local = advance_correction({zero, zero}, uniform.raw(), integral.raw(),
                                                              local_defect.upper_raw(), jacobian->infinity_norm);
                        bounds.push_back({tube, end});
                        transfers.push_back({uniform.raw(), endpoint.raw(), local});
                        previous = end;
                    } catch (const FlowTimeStepException&) {
                        scalar_available = false;
                    }
                }
            }
            if (comparison_available) {
                ExponentialProfileTimer comparison_timing(ExponentialProfileStage::ComparisonSlabUncertified);
                const auto radii = certify_comparison_slab<Raw>(jacobian->comparison, incoming,
                                                           component_defect, length, trial_radius);
                if (radii.has_value()) {
                    incoming = radii->endpoint;
                    comparison_radii.push_back(radii.value());
                    comparison_timing.classify(ExponentialProfileStage::ComparisonSlabCertified);
                } else {
                    comparison_available = false;
                }
            }
            if (!scalar_available && !comparison_available) {
                return std::nullopt;
            }
            previous_end = right;
            ++defect_index;
        }
        if (reference.reach_models().size() == 0u || previous_end != duration) {
            throw std::logic_error("Exponential reference does not cover its complete step");
        }
        ExponentialProfileTimer correction_timing(ExponentialProfileStage::Correction);
        const auto certified_radius = scalar_available
                                        ? certify_contractive_correction<Raw>(bounds, trial_radius)
                                        : std::nullopt;
        // A single slab already has the sharp local contraction observation.
        // On multiple slabs, certify each incoming endpoint independently.
        const auto sequential = scalar_available && bounds.size() > 1u
                                  ? certify_sequential_correction<Raw>(transfers, trial_radius)
                                  : std::nullopt;
        if (!certified_radius.has_value() && !sequential.has_value() && !comparison_available) {
            return std::nullopt;
        }
        const auto local_radii = [&](SizeType slab_index, bool at_endpoint) -> IntegrationDetail::TypedCorrectionVector<Raw> {
            std::optional<Raw> radius;
            if (certified_radius.has_value()) {
                const auto& local = at_endpoint ? bounds[slab_index].endpoint : bounds[slab_index].tube;
                radius = localize_posterior_correction<Raw>(local, certified_radius.value());
            }
            if (sequential.has_value()) {
                const auto& slab = sequential.value()[slab_index];
                const auto& alternative = at_endpoint ? slab.endpoint : slab.tube;
                if (!radius.has_value()) {
                    radius = alternative;
                } else if (alternative < radius.value()) {
                    radius = alternative;
                }
            }
            if (comparison_available) {
                const auto& slab = comparison_radii[slab_index];
                auto result = at_endpoint ? slab.endpoint : slab.tube;
                if (radius.has_value()) {
                    for (auto& entry: result) {
                        if (radius.value() < entry) {
                            entry = radius.value();
                        }
                    }
                }
                return result;
            }
            if (!radius.has_value()) {
                throw FlowTimeStepException("Nonfinite exponential correction image");
            }
            return IntegrationDetail::TypedCorrectionVector<Raw>(linear.row_size(), radius.value());
        };

        IntegrationDetail::TypedNativeParameterErrorEnvelope<Raw> radii;
        radii.reach.reserve(reference.reach_models().size());
        for (SizeType i = 0u; i != reference.reach_models().size(); ++i)
            radii.reach.push_back(local_radii(i, false));
        radii.endpoint = local_radii(reference.reach_models().size() - 1u, true);
        return radii;
    }

};

const NativeExponentialKernel<FloatDP> dp_exponential_kernel{dp};

//! \brief Add a certified correction once, preserving native polynomial data.
ValidatedVectorMultivariateFunctionPatch corrected(
    const ValidatedVectorMultivariateFunctionPatch& patch,
    const CorrectionVector& radii, const FloatDP& tolerance) {
    auto result = dp_exponential_kernel.native_reference(patch);
    if (radii.size() != result.result_size()) {
        throw std::logic_error("Exponential correction dimension mismatch");
    }
    for (SizeType i = 0u; i != result.result_size(); ++i) {
        result.model(i).set_error(result.model(i).error() + DPExponentialVectorModel::ErrorType(radii[i]));
    }
    if (!is_finite(result.error().raw()) || result.error().raw() > tolerance) {
        throw FlowTimeStepException("Exponential flow exceeds the requested accuracy");
    }
    // A finite uniform error does not by itself ensure a finite range.
    (void)dp_exponential_kernel.range_radius(result);
    return ValidatedVectorMultivariateFunctionPatch(result);
}

//! \brief Sparsify only the selected, independently certified output maps.
//! \details Preserve original sweepers, domain, time metadata and independent
//! endpoint. Rebuild bounds from the compressed models. A request's explicit
//! bounding box is checked by the caller before replacing the original step.
ValidatedIntegrationStep compress_certified_output(
    const ValidatedIntegrationStep& original, const FloatDP& limit) {
    ExponentialProfileTimer timing(ExponentialProfileStage::OutputCompression);
    const FloatDP threshold = (DPExponentialBounds(limit) / DPExponentialBounds(1024u, dp)).lower_raw();
    if (!(threshold > FloatDP(0u, dp))) {
        return original;
    }
    const auto compress = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        auto result = dp_exponential_kernel.native_reference(patch);
        bool changed = false;
        for (SizeType i = 0u; i != result.result_size(); ++i) {
            if (IntegrationDetail::compress_output_model(result.model(i), threshold, limit)) {
                changed = true;
            }
        }
        if (!changed) {
            return patch;
        }
        try {
            (void)dp_exponential_kernel.range_radius(result);
        } catch (const FlowTimeStepException&) {
            return patch;
        }
        return ValidatedVectorMultivariateFunctionPatch(result);
    };
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& patch: original.reach_models()) {
        const auto reach = compress(patch);
        const UpperBoxType box(reach.range());
        tube = tube ? hull(*tube, box) : box;
        reaches.append(reach);
    }
    const auto endpoint = compress(original.evolve_model());
    return ValidatedIntegrationStep(original.time_step(), tube.value(), UpperBoxType(endpoint.range()),
                                    {}, std::move(reaches), endpoint, original.initial_time(), original.reach_time_index(),
                                    original.has_explicit_time(), original.constant_parameter_domain(), original.reach_time_offset());
}

//! \brief A successful independently certified candidate and its maximum model error.
struct CertifiedCandidate {
    ValidatedIntegrationStep result;
    FloatDP maximum_error;
};

//! \brief Legacy wrapper: keep native candidate ranking and final accuracy.
std::optional<CertifiedCandidate> certify_reference(
    const ValidatedVectorMultivariateFunction& field, const Matrix<DPExponentialBounds>& linear,
    const std::vector<DPExponentialVectorModel>& forcing, const ValidatedIntegrationStep& reference,
    const FloatDP& trial_radius, const FloatDP& limit, DegreeType evaluation_degree,
    const EquationCoordinates& coordinates) {
    const auto radii = dp_exponential_kernel.certify_reference_radii(field, linear, forcing, reference,
        trial_radius, evaluation_degree, coordinates);
    if (!radii) return std::nullopt;
    const auto duration = reference.time_step();
    const SizeType time_index = forcing.front().argument_size();
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube_box;
    FloatDP maximum_error(0u, dp);
    SizeType index = 0u;
    for (const auto& patch: reference.reach_models()) {
        const auto reach = corrected(patch, radii->reach[index], limit);
        const UpperBoxType reach_box(reach.range());
        tube_box = tube_box ? hull(*tube_box, reach_box) : reach_box;
        reaches.append(reach);
        const auto entry = dp_exponential_kernel.native_reference(reach).error().raw();
        if (entry > maximum_error) {
            maximum_error = entry;
        }
        ++index;
    }
    const auto endpoint = corrected(reference.evolve_model(),
                                    radii->endpoint, limit);
    const auto endpoint_error = dp_exponential_kernel.native_reference(endpoint).error().raw();
    if (endpoint_error > maximum_error) {
        maximum_error = endpoint_error;
    }
    return CertifiedCandidate{
        ValidatedIntegrationStep(duration, *tube_box, UpperBoxType(endpoint.range()),
                                 {}, std::move(reaches), endpoint, reference.initial_time(),
                                 time_index, coordinates.timed, coordinates.parameters, reference.reach_time_offset()),
        maximum_error};
}

} // namespace

ExponentialSeriesIntegrator::ExponentialSeriesIntegrator(
    StepMaximumError tolerance, SpacialOrder spatial_degree, TemporalOrder slab_degree,
    SizeType maximum_patches, MinimumStepSize minimum_step,
    TemporalOrder residual_order, unsigned refinement_iterations,
    ExponentialResidualConstruction residual_construction,
    ExponentialGradedCandidatePolicy graded_policy, unsigned defect_order, bool compress_output)
    : _tolerance(tolerance), _spatial_degree(spatial_degree), _slab_degree(slab_degree),
      _maximum_patches(maximum_patches), _minimum_step(minimum_step),
      _residual_order(residual_order), _refinement_iterations(refinement_iterations),
      _residual_construction(residual_construction), _graded_policy(graded_policy),
      _defect_order(defect_order), _compress_output(compress_output) {
    const FloatDP limit(cast_exact(tolerance.value()), dp);
    const FloatDP retry_limit(minimum_step.value(), dp);
    if (!is_finite(limit) || !(limit > FloatDP(0u, dp)) ||
        !is_finite(retry_limit) || !(retry_limit > FloatDP(0u, dp)) ||
        spatial_degree.value() == 0u || spatial_degree.value() > 64u ||
        slab_degree.value() == 0u || slab_degree.value() > 64u || maximum_patches == 0u ||
        residual_order.value() > slab_degree.value() || residual_order.value() > 8u ||
        refinement_iterations > 8u || defect_order > 128u ||
        (residual_construction != ExponentialResidualConstruction::INTERPOLATION &&
         residual_construction != ExponentialResidualConstruction::GRADED) ||
        (graded_policy != ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED &&
         graded_policy != ExponentialGradedCandidatePolicy::GRADED_ONLY) ||
        (graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY &&
         residual_construction != ExponentialResidualConstruction::GRADED) ||
        (residual_order.value() != 0u && refinement_iterations == 0u &&
         residual_construction == ExponentialResidualConstruction::INTERPOLATION)) {
        throw std::invalid_argument("Invalid exponential series configuration");
    }
}

ExponentialSeriesIntegrator* ExponentialSeriesIntegrator::clone() const {
    return new ExponentialSeriesIntegrator(*this);
}

std::optional<LocalAccuracySettings> ExponentialSeriesIntegrator::_local_accuracy_settings() const {
    // The method uses fixed-degree arithmetic, not an adjustable local
    // coefficient threshold. Optional output compression is independent.
    return LocalAccuracySettings{cast_exact(_tolerance.value()),
                                 GradedSweeper<FloatDP>(dp, _spatial_degree.value())};
}

Void ExponentialSeriesIntegrator::_apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                                                       const std::optional<Sweeper<FloatDP>>& sweeper) {
    if (sweeper)
        throw std::invalid_argument("Exponential series does not support local sweeping retuning");
    if (tolerance)
        _tolerance = StepMaximumError(FloatDP(*tolerance, dp).get_d());
}

OutputStream& ExponentialSeriesIntegrator::_write(OutputStream& os) const {
    os << "ExponentialSeriesIntegrator(tolerance=" << _tolerance.value()
       << ", spatial_degree=" << static_cast<unsigned>(_spatial_degree.value())
       << ", slab_degree=" << static_cast<unsigned>(_slab_degree.value())
       << ", maximum_patches=" << _maximum_patches
       << ", minimum_step=" << _minimum_step.value()
       << ", residual_order=" << static_cast<unsigned>(_residual_order.value())
       << ", refinement_iterations=" << _refinement_iterations
       << ", residual_construction=" << (_residual_construction == ExponentialResidualConstruction::GRADED ? "graded" : "interpolation")
       << ", graded_policy=" << (_graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY ? "graded-only" : "both")
       << ", defect_order=" << _defect_order
       << ", compress_output=" << (_compress_output ? "true" : "false")
       << ")";
    return os;
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time) const {
    auto result = _step(field, initial, duration, initial_time, ExactBoxType(0u), false);
    if (_compress_output) {
        return compress_certified_output(result, FloatDP(cast_exact(_tolerance.value()), dp));
    }
    return result;
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& initial_time, const StepSizeType& duration,
    const ExactBoxType& constant_parameters) const {
    auto result = _step(field, initial, duration, initial_time, constant_parameters, true);
    if (_compress_output) {
        return compress_certified_output(result, FloatDP(cast_exact(_tolerance.value()), dp));
    }
    return result;
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::_step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time,
    const ExactBoxType& constant_parameters, bool has_explicit_time) const {
    const SizeType n = initial.dimension();
    const SizeType np = constant_parameters.dimension();
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (has_explicit_time ? 1u + np : 0u) ||
        !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Exponential series field does not match state, time and parameters");
    }
    ExponentialProfileTimer attempt_timing(ExponentialProfileStage::AttemptRejected);
    const EquationCoordinates coordinates{has_explicit_time, initial_time, constant_parameters};
    const auto linear = [&]() {
        ExponentialProfileTimer timing(ExponentialProfileStage::Linearization);
        return exponential_linear_part(field,
                                       field_box(initial, coordinates, StepSizeType(0u), StepSizeType(0u)));
    }();
    const ExactBoxType argument_domain = np == 0u ? initial : product(initial, constant_parameters);
    const FloatDP limit(cast_exact(_tolerance.value()), dp);
    // Reserve room for the nonlinear correction and its outward addition.
    const FloatDP reference_limit = (DPExponentialBounds(limit) / DPExponentialBounds(8u, dp)).lower_raw();
    const FloatDP trial_radius = (DPExponentialBounds(limit) * DPExponentialBounds(3u, dp) / DPExponentialBounds(4u, dp)).lower_raw();
    if (!(reference_limit > FloatDP(0u, dp)) || !(trial_radius > FloatDP(0u, dp))) {
        throw FlowTimeStepException("Exponential accuracy budget underflow");
    }

    // Each forcing polynomial defines an exact deterministic reference.
    // Approximation errors in the candidate selection are not silently
    // discarded as certified errors: the per-slab defect is recomputed
    // against the actual vector field for every selected candidate.
    const Sweeper<FloatDP> spatial_sweeper = GradedSweeper<FloatDP>(dp, _spatial_degree.value());
    const auto constant_forcing = [&]() {
        return dp_exponential_kernel.prepare_constant_forcing(field, linear, argument_domain, n, spatial_sweeper, coordinates);
    };
    const auto graded_forcing = [&]() {
        return dp_exponential_kernel.prepare_graded_forcing(field, linear, initial, constant_parameters,
            initial_time, duration, _spatial_degree.value(), _residual_order.value());
    };
    const unsigned forcing_degree = _residual_order.value();
    const bool graded = _residual_construction == ExponentialResidualConstruction::GRADED;
    const unsigned iterations = forcing_degree == 0u ? 0u : (graded ? 1u : _refinement_iterations);
    // The defect is evaluated in the combined state-time space. A total
    // degree cutoff limits composition cost, but does not impose a spatial
    // cutoff on the temporal reference itself. All swept terms enter its error.
    const auto evaluation_degree = static_cast<DegreeType>(
        _defect_order == 0u ? static_cast<unsigned>(_spatial_degree.value()) +
                                  static_cast<unsigned>(_slab_degree.value())
                            : _defect_order);
    std::optional<CertifiedCandidate> best;
    std::vector<DPExponentialVectorModel> forcing;
    const unsigned first_iteration = graded && forcing_degree != 0u &&
                                             _graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY
                                       ? 1u
                                       : 0u;
    for (unsigned iteration = first_iteration; iteration <= iterations; ++iteration) {
        try {
            if (iteration == 0u) {
                forcing = constant_forcing();
            } else if (graded) {
                forcing = graded_forcing();
            }
            const auto reference = [&]() {
                ExponentialProfileTimer timing(iteration == 0u ? ExponentialProfileStage::BaselineReference
                                                               : ExponentialProfileStage::RefinedReference);
                return exponential_polynomial_step(
                    linear, forcing, duration, StepMaximumError(reference_limit.get_d()),
                    _slab_degree, _maximum_patches, initial_time, constant_parameters);
            }();
            auto candidate = [&]() {
                ExponentialProfileTimer timing(iteration == 0u ? ExponentialProfileStage::BaselineUncertified
                                                               : ExponentialProfileStage::RefinedUncertified);
                auto result = certify_reference(field, linear, forcing, reference, trial_radius,
                                                limit, evaluation_degree, coordinates);
                if (result.has_value()) {
                    timing.classify(iteration == 0u ? ExponentialProfileStage::BaselineCertified
                                                    : ExponentialProfileStage::RefinedCertified);
                }
                return result;
            }();
            // FloatDP comparisons return Ariadne::Boolean, whose overloaded
            // logical operators do not short-circuit. Establish engagement
            // using native control flow before reading either optional.
            if (candidate.has_value()) {
                if (!best.has_value()) {
                    best = std::move(candidate);
                } else if (candidate.value().maximum_error < best.value().maximum_error) {
                    best = std::move(candidate);
                }
            }
            if (iteration != iterations && !graded) {
                ExponentialProfileTimer timing(ExponentialProfileStage::InterpolatedForcing);
                forcing = dp_exponential_kernel.interpolate_residual(field, linear, argument_domain, reference,
                                               spatial_sweeper, forcing_degree, coordinates);
            }
        } catch (const FlowTimeStepException&) {
            // Graded coefficients do not depend on the baseline reference.
            // A numerical failure of that reference must not block their attempt.
            if (graded && iteration == 0u && iterations != 0u) {
                continue;
            }
            // Interpolation needs the preceding reference. Retain any
            // independently certified candidate after numerical failure.
            if (!best.has_value()) {
                throw;
            }
            break;
        }
    }
    if (!best.has_value()) {
        throw FlowTimeStepException("Exponential residual does not certify the requested step");
    }
    attempt_timing.classify(ExponentialProfileStage::AttemptAccepted);
    return std::move(best.value().result);
}

namespace {

template<class Raw>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_exponential_producer(
    const ExponentialSeriesIntegrator& solver, const Raw& limit,
    SpacialOrder spatial_degree, TemporalOrder slab_degree, SizeType maximum_patches,
    MinimumStepSize minimum_step, TemporalOrder residual_order, unsigned refinement_iterations,
    ExponentialResidualConstruction construction, ExponentialGradedCandidatePolicy graded_policy,
    unsigned defect_order, bool compress_output) {
    using namespace IntegrationDetail;
    using NativeBounds = Bounds<Raw>;
    using NativeVectorModel = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using Maps = TypedNativeParameterAdditiveMaps<NativeVectorModel>;
    using Envelope = TypedNativeParameterErrorEnvelope<Raw>;
    const auto precision = limit.precision();
    const NativeExponentialKernel<Raw> kernel{precision};
    const unsigned forcing_degree = residual_order.value();
    const bool graded = construction == ExponentialResidualConstruction::GRADED;
    const unsigned iterations = forcing_degree == 0u ? 0u : (graded ? 1u : refinement_iterations);
    const unsigned first_iteration = graded && forcing_degree != 0u &&
        graded_policy == ExponentialGradedCandidatePolicy::GRADED_ONLY ? 1u : 0u;
    const SizeType candidate_count = SizeType(iterations - first_iteration) + 1u;
    const Raw reference_limit = (NativeBounds(limit) / NativeBounds(8u, precision)).lower_raw();
    const Raw trial_radius = (NativeBounds(limit) * NativeBounds(3u, precision) / NativeBounds(4u, precision)).lower_raw();
    const auto evaluation_degree = static_cast<DegreeType>(defect_order == 0u
        ? static_cast<unsigned>(spatial_degree.value()) + static_cast<unsigned>(slab_degree.value())
        : defect_order);
    struct Candidate {
        ValidatedVectorMultivariateFunction field;
        ValidatedVectorMultivariateFunctionPatch mapping;
        EquationCoordinates coordinates;
        Matrix<NativeBounds> linear;
        std::vector<NativeVectorModel> forcing;
        ValidatedIntegrationStep reference;
        std::vector<NativeVectorModel> defects;
        Maps local;
        const NativeVectorModel& point() const { return local.reaches.front(); }
        const Maps& native_maps() const { return local; }
        const StepSizeType& time_step() const { return reference.time_step(); }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
    };
    auto prepare = [=, previous_reference = std::optional<ValidatedIntegrationStep>{}](
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping,
        const SeriesFlowChart& chart, SizeType proposal_index,
        const std::optional<TypedNativeProposalFeedback<Raw>>&) mutable -> std::optional<Candidate> {
        if (proposal_index == 0u) previous_reference.reset();
        const auto iteration = first_iteration + static_cast<unsigned>(proposal_index);
        if (!graded && iteration != 0u && !previous_reference) return std::nullopt;
        const SizeType n = chart.initial.dimension();
        const bool timed = field.argument_size() == n + 1u + chart.parameters.dimension();
        if (n == 0u || field.result_size() != n || (!timed &&
            (field.argument_size() != n || chart.parameters.dimension() != 0u)))
            throw std::invalid_argument("Invalid exponential equation chart");
        if (chart.affine || chart.mp_affine || kernel.native_reference(mapping).precision() != precision)
            throw std::invalid_argument("Invalid exponential reference provenance or precision");
        if (!(reference_limit > Raw(0u, precision)) || !(trial_radius > Raw(0u, precision)))
            return std::nullopt;
        if (!chart.elapsed_origin || StepSizeType(chart.time.lower_bound()) != StepSizeType(0u))
            throw std::logic_error("Elapsed-last proposal requires an exact clock origin");
        const auto& start = *chart.elapsed_origin;
        const auto duration = StepSizeType(chart.time.upper_bound());
        const EquationCoordinates coordinates{timed, start, chart.parameters};
        const auto argument_domain = product(chart.initial, chart.parameters);
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (chart.supplied_bound && !definitely(subset(chart.initial, cast_exact_box(*chart.supplied_bound))))
                return std::nullopt;
        } else {
            if (native_mp_supplied_flow_tube(chart, precision)) {
                Vector<NativeBounds> initial(n, precision);
                for (SizeType i = 0u; i != n; ++i)
                    initial.set(i, NativeBounds(Dyadic(chart.initial[i].lower_bound()), Dyadic(chart.initial[i].upper_bound()), precision));
                if (!native_mp_supplied_flow_tube_contains(chart, initial)) return std::nullopt;
            }
        }
        auto predecessor = std::move(previous_reference);
        previous_reference.reset();
        auto linear = kernel.select_linear(field, chart.initial, coordinates);
        const Sweeper<Raw> spatial_sweeper = GradedSweeper<Raw>(precision, spatial_degree.value());
        auto forcing = [&]() {
            if (iteration == 0u)
                return kernel.prepare_constant_forcing(field, linear, argument_domain, n, spatial_sweeper, coordinates);
            if (graded)
                return kernel.prepare_graded_forcing(field, linear, chart.initial, chart.parameters,
                    start, duration, spatial_degree.value(), forcing_degree);
            ExponentialProfileTimer timing(ExponentialProfileStage::InterpolatedForcing);
            return kernel.interpolate_residual(field, linear, argument_domain, *predecessor,
                spatial_sweeper, forcing_degree, coordinates);
        }();
        auto reference = [&]() {
            ExponentialProfileTimer timing(iteration == 0u ? ExponentialProfileStage::BaselineReference
                                                           : ExponentialProfileStage::RefinedReference);
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return exponential_polynomial_step(linear, forcing, duration,
                    StepMaximumError(reference_limit.get_d()), slab_degree, maximum_patches, start, chart.parameters);
            else
                return exponential_polynomial_step(linear, forcing, duration,
                    reference_limit, slab_degree, maximum_patches, start, chart.parameters);
        }();
        // Retain a numerical predecessor even when its nonlinear proof fails.
        if (!graded && proposal_index + 1u < candidate_count) previous_reference = reference;
        const Sweeper<Raw> evaluation_sweeper = GradedSweeper<Raw>(precision, evaluation_degree);
        std::vector<NativeVectorModel> defects, reaches;
        for (const auto& patch : reference.reach_models()) {
            const auto& native = kernel.native_reference(patch);
            defects.push_back(kernel.prepare_reference_defect(field, linear, forcing, native,
                duration, coordinates, evaluation_sweeper));
            reaches.push_back(native);
        }
        Maps local{std::move(reaches), kernel.native_reference(reference.evolve_model())};
        return Candidate{field, mapping, coordinates, std::move(linear), std::move(forcing),
            std::move(reference), std::move(defects), std::move(local)};
    };
    const auto certify = [=](const Candidate& candidate, const ExactBoxType& observation) -> std::optional<Envelope> {
        const auto observed = definitely(observation == candidate.reference.evolve_model().domain())
            ? std::optional<ExactBoxType>{} : std::optional<ExactBoxType>{observation};
        try {
            return kernel.certify_reference_radii(candidate.field, candidate.linear, candidate.forcing,
                candidate.reference, trial_radius, evaluation_degree, candidate.coordinates,
                &candidate.defects, observed);
        } catch (const FlowTimeStepException&) {
            return std::nullopt;
        }
    };
    const OrdinaryAdditiveLayout layout{true, true, StepSizeType(minimum_step.value()), 64u, false};
    const auto compression = compress_output
        ? std::optional(TypedNativeParameterOutputCompression<Raw>{(NativeBounds(limit)/NativeBounds(1024u, precision)).lower_raw(), limit})
        : std::nullopt;
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        const auto evaluate = [certify](const Candidate& candidate, const CarriedStateObservation& observation,
            const ExactBoxType* observed_parameters) {
            return certify(candidate, carried_state_parameter_observation_with_parameters(
                candidate.mapping, candidate.coordinates.parameters, observation, observed_parameters));
        };
        return make_ordinary_additive_producer<Candidate, Envelope, Raw>(limit,
            std::move(prepare), evaluate, candidate_count, false, true, nullptr, layout, compression);
    } else {
        const auto evaluate = [certify, precision](const Candidate& candidate, const typename NativeVectorModel::RangeType& states,
            const typename NativeVectorModel::RangeType& parameters) {
            // DP is only the outward restriction domain of the fixed reference.
            // Every range, Jacobian, correction and budget remains native.
            return certify(candidate, product(outward_function_chart(states, precision),
                                              outward_function_chart(parameters, precision)));
        };
        return make_ordinary_additive_producer<Candidate, Envelope, Raw>(limit,
            std::move(prepare), evaluate, candidate_count, false, true, &solver.function_factory(), layout, compression);
    }
}

} // namespace

std::unique_ptr<IntegrationDetail::NumericalProducer> ExponentialSeriesIntegrator::_numerical_producer() const {
    return make_exponential_producer(*this, FloatDP(cast_exact(_tolerance.value()), dp),
        _spatial_degree, _slab_degree, _maximum_patches, _minimum_step, _residual_order,
        _refinement_iterations, _residual_construction, _graded_policy, _defect_order, _compress_output);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
ExponentialSeriesIntegrator::_mp_numerical_producer(const FloatMP& limit) const {
    if (!is_finite(limit) || !(limit > FloatMP(0u, limit.precision())))
        throw std::invalid_argument("Native exponential SERIES requires a finite positive tolerance");
    return make_exponential_producer(*this, limit, _spatial_degree, _slab_degree,
        _maximum_patches, _minimum_step, _residual_order, _refinement_iterations,
        _residual_construction, _graded_policy, _defect_order, _compress_output);
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::_unconditioned_step(const ValidatedIntegrationRequest& request) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (field == nullptr) {
        throw std::invalid_argument("Exponential series requires a single-valued equation step");
    }
    const ExactBoxType current = request.has_initial_mapping()
                                   ? cast_exact_box(UpperBoxType(request.initial_mapping().range()))
                                   : request.initial();
    if (request.has_bounding_box()) {
        if (not definitely(subset(current, cast_exact_box(request.bounding_box())))) {
            throw std::invalid_argument("Exponential initial domain exceeds the supplied state bound");
        }
    }
    StepSizeType duration = request.time_step();
    if (request.step_size_is_maximum() && request.has_explicit_time()) {
        duration = StepSizeType(FloatDP(duration, FloatDP::ROUND_DOWNWARD, dp));
        if (!(duration > StepSizeType(0u))) {
            throw FlowTimeStepException("The timed step has no positive representable duration");
        }
    }
    const StepSizeType retry_limit(_minimum_step.value());
    for (unsigned retry = 0u;; ++retry) {
        try {
            auto result = [&]() {
                IntegrationDetail::AffineProfileTimer local_timer(IntegrationDetail::AffineProfileStage::LocalAttempt);
                return _step(*field, current, duration, request.initial_time(),
                             request.constant_parameter_domain(), request.has_explicit_time());
            }();
            if (request.has_state_bound_constraint()) {
                if (not definitely(subset(cast_exact_box(result.reach()), cast_exact_box(request.bounding_box())))) {
                    throw FlowTimeStepException("Exponential flow exceeds the supplied state bound");
                }
            }
            if (_compress_output) {
                auto compressed = compress_certified_output(result, FloatDP(cast_exact(_tolerance.value()), dp));
                if (!request.has_state_bound_constraint() ||
                    definitely(subset(cast_exact_box(compressed.reach()), cast_exact_box(request.bounding_box())))) {
                    result = std::move(compressed);
                }
            }
            if (request.has_initial_mapping()) {
                return compose_validated_flow_step(result, request.initial_mapping());
            }
            return result;
        } catch (const FlowTimeStepException&) {
            if (!request.step_size_is_maximum() || retry >= 64u) {
                throw;
            }
            duration = hlf(duration);
            if (duration < retry_limit) {
                throw;
            }
        }
    }
}

} // namespace Ariadne
