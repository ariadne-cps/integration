/***************************************************************************
 *            preconditioning.cpp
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

/** @file src/preconditioning.cpp
 *  @brief Affine state preconditioning and coordinate transformations.
 */

#include "integration/preconditioning.hpp"
#include "native_interval_affine_frame.hpp"
#include "integration/integrator.hpp"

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
#include "flow_box_arithmetic.hpp"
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

namespace Ariadne {

Bool PreconditionedState::has_physical_mapping() const { return static_cast<Bool>(_physical_mapping != nullptr); }

const ValidatedVectorMultivariateFunctionPatch& PreconditionedState::physical_mapping() const { return *_physical_mapping; }

const Vector<FloatDP>& PreconditionedState::centre() const { return native_centre<FloatDP>(); }

const Matrix<FloatDP>& PreconditionedState::linear_map() const { return native_linear_map<FloatDP>(); }

const ExactBoxType& PreconditionedState::local_domain() const { return _local_domain; }

const ValidatedVectorMultivariateFunctionPatch& PreconditionedState::normalised_mapping() const { return _normalised_mapping; }

const ExactBoxType PreconditionedState::parameter_domain() const { return _normalised_mapping.domain(); }

PreconditionedState::PreconditionedState(
    Vector<FloatDP> centre,
    Matrix<FloatDP> linear_map,
    ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping) : _geometry(Geometry<FloatDP>{std::move(centre), std::move(linear_map)}),
                                                                   _local_domain(std::move(local_domain)),
                                                                   _normalised_mapping(std::move(normalised_mapping)) {}

PreconditionedState::PreconditionedState(
    Vector<FloatDP> centre,
    Matrix<FloatDP> linear_map,
    ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping,
    ValidatedVectorMultivariateFunctionPatch physical_mapping) : _geometry(Geometry<FloatDP>{std::move(centre), std::move(linear_map)}),
                                                                 _local_domain(std::move(local_domain)),
                                                                 _normalised_mapping(std::move(normalised_mapping)),
                                                                 _physical_mapping(std::make_shared<const ValidatedVectorMultivariateFunctionPatch>(
                                                                     std::move(physical_mapping))) {}

PreconditionedState::PreconditionedState(
    Vector<FloatMP> centre, Matrix<FloatMP> linear_map, ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping,
    ValidatedVectorMultivariateFunctionPatch physical_mapping)
    : _geometry(Geometry<FloatMP>{std::move(centre), std::move(linear_map)}),
      _local_domain(std::move(local_domain)), _normalised_mapping(std::move(normalised_mapping)),
      _physical_mapping(std::make_shared<const ValidatedVectorMultivariateFunctionPatch>(std::move(physical_mapping))) {
    using Native = ValidatedVectorMultivariateTaylorFunctionModelMP;
    const auto& c = native_centre<FloatMP>();
    const auto& a = native_linear_map<FloatMP>();
    const auto precision = c.zero_element().precision();
    const auto n = c.size();
    const auto* normalized = dynamic_cast<const Native*>(_normalised_mapping.raw_pointer());
    const auto* physical = dynamic_cast<const Native*>(_physical_mapping->raw_pointer());
    if (normalized == nullptr || physical == nullptr ||
        normalized->precision() != precision || physical->precision() != precision ||
        a.zero_element().precision() != precision || a.row_size() != n || a.column_size() != n ||
        normalized->result_size() != n || physical->result_size() != n ||
        _local_domain.dimension() != n || !definitely(normalized->domain() == physical->domain()))
        throw std::invalid_argument("Incompatible native MP affine continuation geometry");
    const auto box = normalized->range();
    for (SizeType i = 0u; i != n; ++i) {
        if (c[i].precision() != precision || !is_finite(c[i]))
            throw std::invalid_argument("Invalid native MP affine continuation centre");
        if (!is_finite(box[i].lower_bound().raw()) || !is_finite(box[i].upper_bound().raw()) ||
            !(_local_domain[i].lower_bound() <= _local_domain[i].upper_bound()) ||
            Dyadic(box[i].lower_bound().raw()) < Dyadic(_local_domain[i].lower_bound()) ||
            Dyadic(box[i].upper_bound().raw()) > Dyadic(_local_domain[i].upper_bound()))
            throw std::invalid_argument("Native MP affine continuation exceeds local chart");
        for (SizeType j = 0u; j != n; ++j)
            if (a[i][j].precision() != precision || !is_finite(a[i][j]))
                throw std::invalid_argument("Invalid native MP affine continuation matrix");
    }
}

template<class Raw>
Matrix<Bounds<Raw>> IntegrationDetail::native_affine_inverse(const Matrix<Raw>& linear_map) {
    const auto n = linear_map.row_size();
    if (linear_map.column_size() != n)
        throw std::invalid_argument("Native affine map must be square");
    const auto precision = linear_map.zero_element().precision();
    Matrix<Bounds<Raw>> bounded(n, n, precision);
    for (SizeType i = 0u; i != n; ++i)
        for (SizeType j = 0u; j != n; ++j) {
            const Raw& entry = linear_map[i][j];
            if (entry.precision() != precision || !is_finite(entry))
                throw std::invalid_argument("Invalid native affine matrix coefficient");
            bounded[i][j] = Bounds<Raw>(entry);
        }
    return lu_inverse(bounded);
}

template<class Raw>
IntegrationDetail::NativeIntervalAffineFrame<Raw> IntegrationDetail::factor_native_interval_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
    using Native = typename NativeIntervalAffineFrame<Raw>::Model;
    using A = Approximation<Raw>;
    using B = Bounds<Raw>;
    const auto& state_taylor = dynamic_cast<const Native&>(state.reference());
    const auto precision = state_taylor.precision();
    const SizeType n = state_taylor.size();
    if (strategy != AffinePreconditioningStrategy::TRANSLATE &&
        strategy != AffinePreconditioningStrategy::QR)
        throw std::invalid_argument("Invalid native affine orientation");
    const auto zeros = [&]() {
        auto patch = factory.create_zeros(n, state.domain());
        const auto* native = dynamic_cast<const Native*>(patch.raw_pointer());
        if (native == nullptr || native->precision() != precision)
            throw std::invalid_argument("Incompatible native affine factory precision");
        return *native;
    };

    Vector<Raw> centre(n, Raw(0u, precision));
    Vector<Bool> exactly_zero_centred(n, false);
    auto centred = zeros();
    for (SizeType i = 0u; i != n; ++i) {
        const Raw value = state_taylor.model(i).value().raw();
        centre.set(i, value);
        exactly_zero_centred[i] =
            exact_constant_taylor_model_component<Raw>(state_taylor.model(i), value);
        // Subtracting equal constants through general interval arithmetic can
        // introduce an artificial remainder.  Retain the certified zero.
        if (!exactly_zero_centred[i]) {
            centred.set(i, state_taylor.get(i) - B(value));
        }
    }

    // QR preconditioning follows the linear part of the current local initial
    // Taylor map.  Flow* obtains an orthogonal matrix from these linear
    // coefficients; the same idea is used here.  If the parameter dimension
    // does not match the state dimension, retain the identity orientation.
    Matrix<Raw> rotation = Matrix<Raw>::identity(n, precision);
    if (strategy == AffinePreconditioningStrategy::QR && state_taylor.argument_size() == n) {
        // Extract the scaled first-order coefficients without a Jacobian
        // evaluation or a change of arithmetic.
        Matrix<A> approximate_J(n, n, precision);
        MultiIndex a(n);
        for (SizeType i = 0u; i != n; ++i) {
            for (SizeType j = 0u; j != n; ++j) {
                a[j] = 1u;
                approximate_J[i][j] =
                    A(state_taylor.model(i)[a]);
                a[j] = 0u;
            }
        }

        // Flow* sorts the linear-coefficient columns by decreasing
        // Euclidean size before QR.  With unpivoted Gram-Schmidt this makes
        // the first orthogonal direction follow the dominant dependency.
        for (SizeType j = 0u; j + 1u < n; ++j) {
            SizeType jmax = j;
            A max_norm_square(0, precision);
            for (SizeType i = 0u; i != n; ++i) {
                max_norm_square += sqr(approximate_J[i][j]);
            }
            for (SizeType k = j + 1u; k != n; ++k) {
                A norm_square(0, precision);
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
        Matrix<A> approximate_Q = std::get<0>(approximate_QR);

        // Ariadne's public orthogonal_decomposition returns orthogonal
        // columns, but they are not required to have unit norm.  Turn them
        // into an approximately orthonormal rotation. The validated inverse
        // below, not an assumed exact orthogonality, justifies the change.
        for (SizeType j = 0u; j != n; ++j) {
            A norm_square(0, precision);
            for (SizeType i = 0u; i != n; ++i) {
                norm_square += sqr(approximate_Q[i][j]);
            }
            const A column_norm = sqrt(norm_square);
            const auto native_norm = cast_exact(column_norm);
            if (is_finite(native_norm) && native_norm > Raw(0u, precision)) {
                for (SizeType i = 0u; i != n; ++i) {
                    approximate_Q[i][j] /= column_norm;
                }
            } else {
                // Degenerate linear direction: use the identity orientation
                // rather than introducing a singular preconditioner.
                approximate_Q = Matrix<A>::identity(n, precision);
                break;
            }
        }

        rotation = cast_exact(approximate_Q);
    }

    const auto inverse_rotation = native_affine_inverse<Raw>(rotation);
    auto rotated = zeros();
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            if (exactly_zero_centred[j]) {
                continue;
            }
            rotated.set(i, rotated.get(i) + centred.get(j) * inverse_rotation[i][j]);
        }
    }

    // Do not explicitly rescale the rotated variables to [-1,1].  A Taylor
    // FunctionPatch in Ariadne is already internally scaled to the unit box
    // of its external domain.  Repeating that scaling here divides the
    // accumulated remainder by the physical set radius at every step and was
    // the source of the rapid error growth seen in the QR diagnostic.
    // The local function chart is the sole DP boundary. Widen an
    // outward DP embedding of the native enclosure, not its midpoint.
    ExactBoxType local_domain = cast_exact_box(widen(UpperBoxType(rotated.range())));
    return {std::move(centre), std::move(rotation), std::move(local_domain),
        std::move(rotated), state_taylor};
}

template IntegrationDetail::NativeIntervalAffineFrame<FloatDP>
IntegrationDetail::factor_native_interval_state<FloatDP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedFunctionPatchFactory&,
    AffinePreconditioningStrategy);
template IntegrationDetail::NativeIntervalAffineFrame<FloatMP>
IntegrationDetail::factor_native_interval_state<FloatMP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedFunctionPatchFactory&,
    AffinePreconditioningStrategy);

template<class Raw>
IntegrationDetail::NativeIntervalAffineFrame<Raw> IntegrationDetail::native_interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map,
    const ValidatedFunctionPatchFactory& factory) {
    using Native = typename NativeIntervalAffineFrame<Raw>::Model;
    using B = Bounds<Raw>;
    const auto* physical = dynamic_cast<const Native*>(endpoint.raw_pointer());
    const SizeType n = endpoint.result_size();
    const auto precision = centre.zero_element().precision();
    if (physical == nullptr || physical->precision() != precision ||
        centre.size() != n || linear_map.row_size() != n ||
        linear_map.column_size() != n || linear_map.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible native affine continuation frame");
    for (SizeType i = 0u; i != n; ++i)
        if (centre[i].precision() != precision || !is_finite(centre[i]))
            throw std::invalid_argument("Invalid native affine continuation centre");
    const auto inverse_map = native_affine_inverse<Raw>(linear_map);
    const auto empty = factory.create_zeros(n, endpoint.domain());
    const auto* native = dynamic_cast<const Native*>(empty.raw_pointer());
    if (native == nullptr || native->precision() != precision)
        throw std::invalid_argument("Incompatible native affine continuation factory");
    auto normalized = *native;
    const Raw zero(0u, precision);
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            const B& coefficient = inverse_map[i][j];
            if (coefficient.lower_raw() == zero && coefficient.upper_raw() == zero)
                continue;
            const auto& model = physical->model(j);
            if (exact_constant_taylor_model_component<Raw>(model, centre[j]))
                continue;
            normalized.set(i, normalized.get(i) +
                (physical->get(j) - B(centre[j])) * coefficient);
        }
    }
    auto domain = cast_exact_box(widen(UpperBoxType(normalized.range())));
    return {centre, linear_map, std::move(domain), std::move(normalized), *physical};
}

template<class Raw>
IntegrationDetail::NativeIntervalAffineFrame<Raw> IntegrationDetail::factor_native_conditioned_endpoint(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
    using Native = typename NativeIntervalAffineFrame<Raw>::Model;
    const auto* physical = dynamic_cast<const Native*>(endpoint.raw_pointer());
    if (physical == nullptr)
        throw std::invalid_argument("Native affine orientation requires native Taylor maps");
    const auto precision = physical->precision();
    const SizeType n = endpoint.result_size();
    if (endpoint.argument_size() == n)
        return factor_native_interval_state<Raw>(endpoint, factory, strategy);
    auto seed = endpoint;
    while (seed.argument_size() > n) {
        const SizeType j = seed.argument_size() - 1u;
        // The midpoint selects an orientation only. Embed the DP chart
        // coordinate in native arithmetic, without changing its domain type.
        seed = partial_evaluate(seed, j, ValidatedNumber(
            Bounds<Raw>(Dyadic(seed.domain()[j].midpoint()), precision)));
    }
    const auto frame = factor_native_interval_state<Raw>(seed, factory, strategy);
    return native_interval_endpoint_in_frame<Raw>(endpoint, frame.centre, frame.linear_map, factory);
}

template<class Raw>
IntegrationDetail::NativeIntervalAffineFrame<Raw> IntegrationDetail::carry_native_interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedVectorMultivariateFunctionPatch& previous_normalised,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map) {
    using Native = typename NativeIntervalAffineFrame<Raw>::Model;
    const auto* carried = dynamic_cast<const Native*>(previous_normalised.raw_pointer());
    if (carried == nullptr || carried->precision() != centre.zero_element().precision())
        throw std::invalid_argument("Affine continuation requires a matching native carried frame");
    const ValidatedFunctionPatchFactory carried_factory(
        new ScaledFunctionPatchFactory<ValidatedTaylorModel<Raw>>(carried->properties()));
    return native_interval_endpoint_in_frame<Raw>(endpoint, centre, linear_map, carried_factory);
}

template IntegrationDetail::NativeIntervalAffineFrame<FloatDP>
IntegrationDetail::native_interval_endpoint_in_frame<FloatDP>(
    const ValidatedVectorMultivariateFunctionPatch&, const Vector<FloatDP>&,
    const Matrix<FloatDP>&, const ValidatedFunctionPatchFactory&);
template IntegrationDetail::NativeIntervalAffineFrame<FloatDP>
IntegrationDetail::factor_native_conditioned_endpoint<FloatDP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedFunctionPatchFactory&,
    AffinePreconditioningStrategy);
template IntegrationDetail::NativeIntervalAffineFrame<FloatDP>
IntegrationDetail::carry_native_interval_endpoint_in_frame<FloatDP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedVectorMultivariateFunctionPatch&,
    const Vector<FloatDP>&, const Matrix<FloatDP>&);

template IntegrationDetail::NativeIntervalAffineFrame<FloatMP>
IntegrationDetail::native_interval_endpoint_in_frame<FloatMP>(
    const ValidatedVectorMultivariateFunctionPatch&, const Vector<FloatMP>&,
    const Matrix<FloatMP>&, const ValidatedFunctionPatchFactory&);
template IntegrationDetail::NativeIntervalAffineFrame<FloatMP>
IntegrationDetail::factor_native_conditioned_endpoint<FloatMP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedFunctionPatchFactory&,
    AffinePreconditioningStrategy);
template IntegrationDetail::NativeIntervalAffineFrame<FloatMP>
IntegrationDetail::carry_native_interval_endpoint_in_frame<FloatMP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedVectorMultivariateFunctionPatch&,
    const Vector<FloatMP>&, const Matrix<FloatMP>&);

template<class Raw>
PreconditionedState IntegrationDetail::precondition_state_native(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
    auto frame = factor_native_interval_state<Raw>(state, factory, strategy);
    return PreconditionedState(std::move(frame.centre), std::move(frame.linear_map),
        std::move(frame.local_domain), ValidatedVectorMultivariateFunctionPatch(frame.normalised_mapping),
        state);
}

template PreconditionedState IntegrationDetail::precondition_state_native<FloatDP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedFunctionPatchFactory&,
    AffinePreconditioningStrategy);
template PreconditionedState IntegrationDetail::precondition_state_native<FloatMP>(
    const ValidatedVectorMultivariateFunctionPatch&, const ValidatedFunctionPatchFactory&,
    AffinePreconditioningStrategy);

PreconditionedState precondition_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
    return IntegrationDetail::precondition_state_native<FloatDP>(state, factory, strategy);
}

template<class Raw>
ValidatedVectorMultivariateFunctionPatch IntegrationDetail::reconstruct_native_affine_patch(
    const ValidatedVectorMultivariateFunctionPatch& local, const Vector<Raw>& centre,
    const Matrix<Raw>& linear_map, const ValidatedFunctionPatchFactory& factory) {
    using Native = typename NativeIntervalAffineFrame<Raw>::Model;
    using B = Bounds<Raw>;
    const SizeType n = centre.size();
    if (local.result_size() != n || linear_map.row_size() != n || linear_map.column_size() != n)
        throw std::invalid_argument("Preconditioned flow has incompatible output dimension");
    const auto precision = centre.zero_element().precision();
    if (linear_map.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible native reconstruction precision");
    const Raw zero(0u, precision);
    for (SizeType i = 0u; i != n; ++i) {
        if (centre[i].precision() != precision || !is_finite(centre[i]))
            throw std::invalid_argument("Invalid native reconstruction centre");
        for (SizeType j = 0u; j != n; ++j)
            if (linear_map[i][j].precision() != precision || !is_finite(linear_map[i][j]))
                throw std::invalid_argument("Invalid native reconstruction matrix");
    }
    auto physical = factory.create_zeros(n, local.domain());
    const auto check_precision = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        const auto* model = dynamic_cast<const Native*>(patch.raw_pointer());
        if (model != nullptr && model->precision() != precision)
            throw std::invalid_argument("Incompatible native reconstruction map precision");
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            if (model == nullptr)
                throw std::invalid_argument("MP reconstruction requires native Taylor maps");
        } else {
            if (dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelMP*>(patch.raw_pointer()) != nullptr)
                throw std::invalid_argument("MP map cannot be reconstructed in DP");
        }
    };
    check_precision(local);
    check_precision(physical);
    for (SizeType i = 0u; i != n; ++i) {
        physical[i] = factory.create_constant(local.domain(), ValidatedNumber(B(centre[i])));
        for (SizeType j = 0u; j != n; ++j) {
            if (linear_map[i][j] != zero)
                physical[i] = physical[i] + local[j] * ValidatedNumber(B(linear_map[i][j]));
        }
    }
    check_precision(physical);
    return physical;
}

template<class Raw>
Box<Interval<UpperBound<Raw>>> IntegrationDetail::native_affine_physical_box(
    const ExactBoxType& local, const Vector<Raw>& centre,
    const Matrix<Raw>& linear_map, const ValidatedFunctionPatchFactory& factory) {
    if (local.dimension() != centre.size())
        throw std::invalid_argument("Incompatible local affine chart dimension");
    const auto physical = reconstruct_native_affine_patch<Raw>(
        factory.create_identity(local), centre, linear_map, factory);
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        return UpperBoxType(physical.range());
    } else {
        using Native = typename NativeIntervalAffineFrame<Raw>::Model;
        return dynamic_cast<const Native&>(physical.reference()).range();
    }
}

template ValidatedVectorMultivariateFunctionPatch IntegrationDetail::reconstruct_native_affine_patch<FloatDP>(
    const ValidatedVectorMultivariateFunctionPatch&, const Vector<FloatDP>&,
    const Matrix<FloatDP>&, const ValidatedFunctionPatchFactory&);
template ValidatedVectorMultivariateFunctionPatch IntegrationDetail::reconstruct_native_affine_patch<FloatMP>(
    const ValidatedVectorMultivariateFunctionPatch&, const Vector<FloatMP>&,
    const Matrix<FloatMP>&, const ValidatedFunctionPatchFactory&);
template Box<Interval<UpperBound<FloatDP>>> IntegrationDetail::native_affine_physical_box<FloatDP>(
    const ExactBoxType&, const Vector<FloatDP>&, const Matrix<FloatDP>&, const ValidatedFunctionPatchFactory&);
template Box<Interval<UpperBound<FloatMP>>> IntegrationDetail::native_affine_physical_box<FloatMP>(
    const ExactBoxType&, const Vector<FloatMP>&, const Matrix<FloatMP>&, const ValidatedFunctionPatchFactory&);

ExactBoxType affine_physical_state_box(
    const ExactBoxType& local, const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& linear_map, const ValidatedFunctionPatchFactory& factory) {
    return cast_exact_box(widen(IntegrationDetail::native_affine_physical_box<FloatDP>(
        local, centre, linear_map, factory)));
}

template<class Raw>
Box<Interval<UpperBound<Raw>>> IntegrationDetail::precondition_native_state_box(
    const Box<Interval<UpperBound<Raw>>>& physical,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map) {
    using B = Bounds<Raw>;
    const SizeType n = centre.size();
    ARIADNE_PRECONDITION(physical.dimension() == n);
    ARIADNE_PRECONDITION(linear_map.row_size() == n && linear_map.column_size() == n);
    const auto precision = centre.zero_element().precision();
    if (linear_map.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible native affine matrix precision");
    for (SizeType j = 0u; j != n; ++j) {
        if (centre[j].precision() != precision || !is_finite(centre[j]) ||
            physical[j].lower_bound().raw().precision() != precision ||
            physical[j].upper_bound().raw().precision() != precision)
            throw std::invalid_argument("Incompatible native affine box precision");
    }
    const auto inverse_map = native_affine_inverse<Raw>(linear_map);
    Box<Interval<UpperBound<Raw>>> local(n, make_interval(B(0u, precision)));
    for (SizeType i = 0u; i != n; ++i) {
        B value(0u, precision);
        for (SizeType j = 0u; j != n; ++j) {
            value += inverse_map[i][j] * (cast_singleton(physical[j]) - centre[j]);
        }
        local[i] = make_interval(value);
    }
    return local;
}

template<class Raw>
ValidatedVectorMultivariateFunction IntegrationDetail::precondition_native_vector_field(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<Raw>& centre,
    const Matrix<Raw>& linear_map,
    bool insert_unused_time) {
    using B = Bounds<Raw>;
    const SizeType n = centre.size();
    ARIADNE_PRECONDITION(n != 0u && field.result_size() == n && field.argument_size() >= n);
    ARIADNE_PRECONDITION(linear_map.row_size() == n && linear_map.column_size() == n);
    const auto precision = centre.zero_element().precision();
    if (linear_map.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible native affine matrix precision");
    const Raw zero(0u, precision), one(1u, precision), minus_one(-1, precision);
    bool identity = true;
    bool translated = false;
    for (SizeType i = 0u; i != n; ++i) {
        if (centre[i].precision() != precision || !is_finite(centre[i]))
            throw std::invalid_argument("Invalid native affine centre coefficient");
        if (centre[i] != zero) {
            translated = true;
        }
        for (SizeType j = 0u; j != n; ++j) {
            if (linear_map[i][j].precision() != precision || !is_finite(linear_map[i][j]))
                throw std::invalid_argument("Invalid native affine matrix coefficient");
            if (linear_map[i][j] != (i == j ? one : zero)) {
                identity = false;
            }
        }
    }
    // With no change of chart or signature there is nothing to compose.
    if (identity && !translated && !insert_unused_time) {
        return field;
    }
    const SizeType offset = insert_unused_time ? 1u : 0u;
    const SizeType arity = field.argument_size() + offset;
    const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(arity);
    using ScalarFunction = ValidatedScalarMultivariateFunction;
    // Keep exact structural zeros and units out of the expression graph.
    // In particular, do not multiply a non-singleton inverse entry by
    // an approximate zero or replace it by its midpoint.
    const auto append_term = [&](std::optional<ScalarFunction>& sum,
                                 const ScalarFunction& variable, const B& weight) {
        if (weight.lower_raw() == zero && weight.upper_raw() == zero) {
            return;
        }
        const auto term = [&]() -> ScalarFunction {
            if (weight.lower_raw() == one && weight.upper_raw() == one) {
                return variable;
            }
            if (weight.lower_raw() == minus_one && weight.upper_raw() == minus_one) {
                return -variable;
            }
            return variable * ValidatedNumber(weight);
        }();
        if (sum) {
            *sum = *sum + term;
        } else {
            sum.emplace(term);
        }
    };
    List<ScalarFunction> arguments;
    for (SizeType i = 0u; i != n; ++i) {
        std::optional<ScalarFunction> value;
        if (centre[i] != zero) {
            value.emplace(ScalarFunction::constant(arity, ValidatedNumber(B(centre[i]))));
        }
        for (SizeType j = 0u; j != n; ++j) {
            append_term(value, coordinates[j], B(linear_map[i][j]));
        }
        arguments.append(value ? *value : ScalarFunction::constant(arity, 0));
    }
    for (SizeType i = n; i != field.argument_size(); ++i) {
        arguments.append(coordinates[i + offset]);
    }
    const auto physical_field = compose(field, ValidatedVectorMultivariateFunction(arguments));
    // For TRANSLATE the output coordinates are already the required ones;
    // avoid a second layer of vector component extraction and composition.
    if (identity) {
        return physical_field;
    }
    const auto inverse_map = native_affine_inverse<Raw>(linear_map);
    List<ScalarFunction> components;
    for (SizeType i = 0u; i != n; ++i) {
        std::optional<ScalarFunction> value;
        for (SizeType j = 0u; j != n; ++j) {
            append_term(value, physical_field[j], inverse_map[i][j]);
        }
        components.append(value ? *value : ScalarFunction::constant(arity, 0));
    }
    return ValidatedVectorMultivariateFunction(components);
}

template Matrix<FloatDPBounds> IntegrationDetail::native_affine_inverse<FloatDP>(const Matrix<FloatDP>&);
template Matrix<FloatMPBounds> IntegrationDetail::native_affine_inverse<FloatMP>(const Matrix<FloatMP>&);

template Box<Interval<UpperBound<FloatDP>>> IntegrationDetail::precondition_native_state_box<FloatDP>(
    const Box<Interval<UpperBound<FloatDP>>>&, const Vector<FloatDP>&, const Matrix<FloatDP>&);
template Box<Interval<UpperBound<FloatMP>>> IntegrationDetail::precondition_native_state_box<FloatMP>(
    const Box<Interval<UpperBound<FloatMP>>>&, const Vector<FloatMP>&, const Matrix<FloatMP>&);

template ValidatedVectorMultivariateFunction IntegrationDetail::precondition_native_vector_field<FloatDP>(
    const ValidatedVectorMultivariateFunction&, const Vector<FloatDP>&, const Matrix<FloatDP>&, bool);
template ValidatedVectorMultivariateFunction IntegrationDetail::precondition_native_vector_field<FloatMP>(
    const ValidatedVectorMultivariateFunction&, const Vector<FloatMP>&, const Matrix<FloatMP>&, bool);

UpperBoxType precondition_state_box(const UpperBoxType& physical,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& linear_map) {
    return IntegrationDetail::precondition_native_state_box<FloatDP>(physical, centre, linear_map);
}

ValidatedVectorMultivariateFunction precondition_vector_field(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& linear_map, bool insert_unused_time) {
    return IntegrationDetail::precondition_native_vector_field<FloatDP>(field, centre, linear_map, insert_unused_time);
}


// Native stationarity operates on the numerical tube, not a DP chart.
template<class Raw>
Vector<Bool> IntegrationDetail::native_stationary_physical_components(
    const ValidatedVectorMultivariateFunction& field,
    const Box<Interval<UpperBound<Raw>>>& tube, const ExactBoxType& trailing,
    typename Raw::PrecisionType precision) {
    using B = Bounds<Raw>;
    const SizeType n = tube.dimension(), extra = trailing.dimension();
    if (field.result_size() != n || field.argument_size() != n + extra)
        throw std::invalid_argument("Incompatible stationary physical field arity");
    Vector<Bool> stationary(n, false);
    Vector<B> arguments(n + extra, precision);
    for (SizeType i = 0u; i != n; ++i) {
        const auto lo = tube[i].lower_bound().raw(), hi = tube[i].upper_bound().raw();
        if (lo.precision() != precision || hi.precision() != precision)
            throw std::invalid_argument("Incompatible stationary physical tube precision");
        if (!is_finite(lo) || !is_finite(hi) || !(lo <= hi)) return stationary;
        arguments.set(i, B(lo, hi));
    }
    for (SizeType i = 0u; i != extra; ++i)
        arguments.set(n + i, B(Dyadic(trailing[i].lower_bound()),
            Dyadic(trailing[i].upper_bound()), precision));
    const auto values = field(arguments);
    const Raw zero(0u, precision);
    const auto exact_zero = [&](const B& value) {
        if (value.precision() != precision)
            throw std::logic_error("Stationary physical evaluation changed precision");
        return value.lower_raw() == zero && value.upper_raw() == zero;
    };
    for (SizeType i = 0u; i != n; ++i)
        stationary[i] = exact_zero(values[i]);

    // Interval evaluation can lose an exact cancellation (e.g. x-x).
    // An exact zero at an anchor and a certified zero derivative on the
    // entire convex state/time/parameter box prove a stationary row.
    bool ambiguous = false;
    for (SizeType i = 0u; i != n; ++i)
        if (!stationary[i] && values[i].lower_raw() <= zero && values[i].upper_raw() >= zero)
            ambiguous = true;
    if (ambiguous) {
        Vector<B> anchor(n + extra, precision);
        for (SizeType j = 0u; j != arguments.size(); ++j)
            anchor.set(j, B(arguments[j].lower_raw()));
        const auto anchor_values = field(anchor);
        const auto derivative = field.differential(arguments, 1u);
        for (SizeType i = 0u; i != n; ++i) {
            if (stationary[i] || !exact_zero(anchor_values[i])) continue;
            bool constant = true;
            for (SizeType j = 0u; j != arguments.size(); ++j)
                if (!exact_zero(derivative[i].gradient()[j])) { constant = false; break; }
            stationary[i] = constant;
        }
    }
    return stationary;
}

namespace {

// Keep the old non-Taylor DP compatibility path, but never project MP.
template<class Raw>
void check_stationary_patch_precision(const ValidatedVectorMultivariateFunctionPatch& patch,
    typename Raw::PrecisionType precision) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto* native = dynamic_cast<const Model*>(patch.raw_pointer());
    if (native != nullptr && native->precision() != precision)
        throw std::invalid_argument("Incompatible stationary map precision");
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        if (native == nullptr)
            throw std::invalid_argument("MP stationarity requires native Taylor maps");
    } else {
        if (dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelMP*>(patch.raw_pointer()) != nullptr)
            throw std::invalid_argument("MP stationary map cannot be restored in DP");
    }
}

} // namespace

template<class Raw>
void IntegrationDetail::restore_native_local_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& physical, const Vector<Bool>& stationary,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map,
    const ValidatedFunctionPatchFactory& factory) {
    using B = Bounds<Raw>;
    using Scalar = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    const SizeType n = centre.size();
    if (physical.result_size() != n || physical.argument_size() < n ||
        stationary.size() != n || linear_map.row_size() != n || linear_map.column_size() != n)
        throw std::invalid_argument("Incompatible local stationary coordinates");
    const auto precision = centre.zero_element().precision();
    if (linear_map.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible local stationary matrix precision");
    check_stationary_patch_precision<Raw>(physical, precision);
    const Raw zero(0u, precision);
    const auto domain = physical.domain();
    for (SizeType i = 0u; i != n; ++i) {
        if (!stationary[i]) continue;
        auto initial = factory.create_constant(domain, ValidatedNumber(B(centre[i])));
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            const auto* native = dynamic_cast<const Scalar*>(initial.raw_pointer());
            if (native == nullptr || native->precision() != precision)
                throw std::invalid_argument("Incompatible stationary factory precision");
        }
        for (SizeType j = 0u; j != n; ++j) {
            if (linear_map[i][j] != zero)
                initial = initial + factory.create_coordinate(domain, j) *
                    ValidatedNumber(B(linear_map[i][j]));
        }
        physical[i] = initial;
    }
}

template<class Raw>
void IntegrationDetail::restore_native_carried_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& patch, const Vector<Bool>& stationary,
    const ValidatedVectorMultivariateFunctionPatch& original) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto* native = dynamic_cast<const Model*>(original.raw_pointer());
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        if (native == nullptr)
            throw std::invalid_argument("MP stationarity requires native carried maps");
    }
    if (native != nullptr) {
        check_stationary_patch_precision<Raw>(original, native->precision());
        check_stationary_patch_precision<Raw>(patch, native->precision());
    } else if constexpr (std::is_same_v<Raw, FloatDP>) {
        check_stationary_patch_precision<FloatDP>(original, dp);
        check_stationary_patch_precision<FloatDP>(patch, dp);
    }
    const auto domain = patch.domain();
    const SizeType m = original.argument_size();
    if (patch.result_size() != original.result_size() || stationary.size() != original.result_size() ||
        domain.dimension() < m || !definitely(domain[range(0u, m)] == original.domain()))
        throw std::invalid_argument("Original physical map has incompatible continuation domain");
    const ExactBoxType suffix = domain[range(m, domain.dimension())];
    for (SizeType i = 0u; i != original.result_size(); ++i)
        if (stationary[i])
            patch[i] = suffix.dimension() ? embed(original[i], suffix) : original[i];
}

template<class Raw>
void IntegrationDetail::specialize_native_carried_constants(
    ValidatedVectorMultivariateFunctionPatch& endpoint, const Vector<Bool>& stationary,
    const ValidatedVectorMultivariateFunctionPatch& original,
    const ValidatedFunctionPatchFactory& factory) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using Scalar = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    const auto* native = dynamic_cast<const Model*>(original.raw_pointer());
    if (native == nullptr) {
        if constexpr (std::is_same_v<Raw, FloatMP>)
            throw std::invalid_argument("MP stationarity requires native carried maps");
        return;
    }
    const auto precision = native->precision();
    check_stationary_patch_precision<Raw>(endpoint, precision);
    if (stationary.size() != native->result_size() || endpoint.result_size() != native->result_size())
        throw std::invalid_argument("Incompatible stationary carried constant dimension");
    for (SizeType i = 0u; i != native->result_size(); ++i) {
        if (!stationary[i]) continue;
        const auto& model = native->model(i);
        const Raw value = model.value().raw();
        if (!exact_constant_taylor_model_component<Raw>(model, value)) continue;
        auto constant = factory.create_constant(endpoint.domain(), ValidatedNumber(Bounds<Raw>(value)));
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            const auto* scalar = dynamic_cast<const Scalar*>(constant.raw_pointer());
            if (scalar == nullptr || scalar->precision() != precision)
                throw std::invalid_argument("Incompatible stationary constant factory precision");
        }
        endpoint[i] = constant;
    }
}

template Vector<Bool> IntegrationDetail::native_stationary_physical_components<FloatDP>(
    const ValidatedVectorMultivariateFunction&, const Box<Interval<UpperBound<FloatDP>>>&,
    const ExactBoxType&, DoublePrecision);
template void IntegrationDetail::restore_native_local_stationary_components<FloatDP>(
    ValidatedVectorMultivariateFunctionPatch&, const Vector<Bool>&, const Vector<FloatDP>&,
    const Matrix<FloatDP>&, const ValidatedFunctionPatchFactory&);
template void IntegrationDetail::restore_native_carried_stationary_components<FloatDP>(
    ValidatedVectorMultivariateFunctionPatch&, const Vector<Bool>&, const ValidatedVectorMultivariateFunctionPatch&);
template void IntegrationDetail::specialize_native_carried_constants<FloatDP>(
    ValidatedVectorMultivariateFunctionPatch&, const Vector<Bool>&, const ValidatedVectorMultivariateFunctionPatch&,
    const ValidatedFunctionPatchFactory&);

template Vector<Bool> IntegrationDetail::native_stationary_physical_components<FloatMP>(
    const ValidatedVectorMultivariateFunction&, const Box<Interval<UpperBound<FloatMP>>>&,
    const ExactBoxType&, MultiplePrecision);
template void IntegrationDetail::restore_native_local_stationary_components<FloatMP>(
    ValidatedVectorMultivariateFunctionPatch&, const Vector<Bool>&, const Vector<FloatMP>&,
    const Matrix<FloatMP>&, const ValidatedFunctionPatchFactory&);
template void IntegrationDetail::restore_native_carried_stationary_components<FloatMP>(
    ValidatedVectorMultivariateFunctionPatch&, const Vector<Bool>&, const ValidatedVectorMultivariateFunctionPatch&);
template void IntegrationDetail::specialize_native_carried_constants<FloatMP>(
    ValidatedVectorMultivariateFunctionPatch&, const Vector<Bool>&, const ValidatedVectorMultivariateFunctionPatch&,
    const ValidatedFunctionPatchFactory&);

} // namespace Ariadne
