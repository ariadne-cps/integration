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
#include "graded_flow_candidate.hpp"
#include "series_flow_evidence.hpp"
#include "flow_box_arithmetic.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "inclusion_tube_evidence.hpp"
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

const Vector<FloatDP>& PreconditionedState::centre() const { return _centre; }

const Matrix<FloatDP>& PreconditionedState::linear_map() const { return _linear_map; }

const ExactBoxType& PreconditionedState::local_domain() const { return _local_domain; }

const ValidatedVectorMultivariateFunctionPatch& PreconditionedState::normalised_mapping() const { return _normalised_mapping; }

const ExactBoxType PreconditionedState::parameter_domain() const { return _normalised_mapping.domain(); }

PreconditionedState::PreconditionedState(
    Vector<FloatDP> centre,
    Matrix<FloatDP> linear_map,
    ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping) : _centre(std::move(centre)),
                                                                   _linear_map(std::move(linear_map)),
                                                                   _local_domain(std::move(local_domain)),
                                                                   _normalised_mapping(std::move(normalised_mapping)) {}

PreconditionedState::PreconditionedState(
    Vector<FloatDP> centre,
    Matrix<FloatDP> linear_map,
    ExactBoxType local_domain,
    ValidatedVectorMultivariateFunctionPatch normalised_mapping,
    ValidatedVectorMultivariateFunctionPatch physical_mapping) : _centre(std::move(centre)),
                                                                 _linear_map(std::move(linear_map)),
                                                                 _local_domain(std::move(local_domain)),
                                                                 _normalised_mapping(std::move(normalised_mapping)),
                                                                 _physical_mapping(std::make_shared<const ValidatedVectorMultivariateFunctionPatch>(
                                                                     std::move(physical_mapping))) {}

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

PreconditionedState precondition_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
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
    if (strategy == AffinePreconditioningStrategy::QR && state_taylor.argument_size() == n) {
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

    return PreconditionedState(
        std::move(centre), std::move(linear_map), std::move(local_domain),
        std::move(rotated), state);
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
            physical[i] = physical[i] + identity[j] * FloatDPBounds(linear_map[i][j]);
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
    const FloatDP zero(0u, dp), one(1u, dp), minus_one(-1, dp);
    bool identity = true;
    bool translated = false;
    for (SizeType i = 0u; i != n; ++i) {
        if (centre[i] != zero) {
            translated = true;
        }
        for (SizeType j = 0u; j != n; ++j) {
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
                                 const ScalarFunction& variable, const FloatDPBounds& weight) {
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
            return variable * weight;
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
            value.emplace(ScalarFunction::constant(arity, FloatDPBounds(centre[i])));
        }
        for (SizeType j = 0u; j != n; ++j) {
            append_term(value, coordinates[j], FloatDPBounds(linear_map[i][j]));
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
    const Matrix<FloatDPBounds> inverse_map = inverse(linear_map);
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

} // namespace Ariadne
