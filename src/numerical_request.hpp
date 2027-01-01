/***************************************************************************
 *            src/numerical_request.hpp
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

/** @file src/numerical_request.hpp
 *  @brief Prepared and fixed-duration numerical request contracts.
 */
#ifndef ARIADNE_NUMERICAL_REQUEST_HPP
#define ARIADNE_NUMERICAL_REQUEST_HPP

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <cstddef>

#include "affine_step_profile.hpp"
#include "flow_argument_coordinates.hpp"
#include "native_symbolic_flow.hpp"
#include "function/taylor_function.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/validated_integration_request.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Attach a separately certified existence tube to a fixed equation trial.
//! \details Only internal orchestration uses this operation, after proving the
//! full duration on the numerical initial rectangle. Never relabel a caller's
//! hard bound or use this mechanism for a differential inclusion.
struct CertifiedFlowBoundAccess {
    static ValidatedIntegrationRequest fixed(ValidatedIntegrationRequest request,
                                            const UpperBoxType& tube) {
        const auto exact = cast_exact_box(tube);
        if (request.has_bounding_box() || request.has_native_mp_bounding_box() ||
            request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
            exact.dimension() != request.initial().dimension() ||
            exact.is_empty() || !exact.is_bounded() ||
            !definitely(subset(request.initial(), exact)))
            throw std::invalid_argument("Invalid internal certified equation tube");
        request._bounding_box = tube;
        request._bounding_box_is_existence_evidence = true;
        request._maximum_step = false;
        request.validate();
        return request;
    }

    //! \brief Attach the same internal existence evidence in MP arithmetic.
    static ValidatedIntegrationRequest fixed(ValidatedIntegrationRequest request,
                                            const Box<Interval<UpperBound<FloatMP>>>& tube) {
        if (request.has_bounding_box() || request.has_native_mp_bounding_box() ||
            request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
            tube.dimension() == 0u || tube.dimension() != request.initial().dimension())
            throw std::invalid_argument("Invalid internal native MP equation tube");
        const auto precision = tube[0u].lower_bound().raw().precision();
        Vector<FloatMPBounds> bounds(tube.dimension(), precision);
        for (SizeType i = 0u; i != tube.dimension(); ++i) {
            const auto lo = tube[i].lower_bound().raw(), hi = tube[i].upper_bound().raw();
            if (lo.precision() != precision || hi.precision() != precision ||
                !is_finite(lo) || !is_finite(hi) || !(lo <= hi) ||
                Dyadic(lo) > Dyadic(request.initial()[i].lower_bound()) ||
                Dyadic(hi) < Dyadic(request.initial()[i].upper_bound()))
                throw std::invalid_argument("Invalid internal native MP equation tube");
            bounds.set(i, FloatMPBounds(lo, hi));
        }
        request._native_mp_bounding_box = std::move(bounds);
        request._bounding_box_is_existence_evidence = true;
        request._maximum_step = false;
        request.validate();
        return request;
    }
};

//! \brief Immutable provenance for a numerical equation expressed in an affine frame.
//! \details The transformed field remains the field used for existence
//! proofs. Producers may evaluate the original physical field instead,
//! retaining this frame through generation and leaf certification.
template<class Raw>
struct TypedAffineNumericalContext {
    ValidatedVectorMultivariateFunction physical_field;
    Vector<Raw> centre;
    Matrix<Raw> linear_map;
    Matrix<Bounds<Raw>> inverse_map;
    ValidatedFunctionPatchFactory factory;
};
using AffineNumericalContext = TypedAffineNumericalContext<FloatDP>;
using MPAffineNumericalContext = TypedAffineNumericalContext<FloatMP>;

//! \brief Check the representation produced by a configured patch factory.
//! \details Factory identity or provenance alone says nothing about native
//! compatibility. An implicit initial chart must be an exact projection;
//! other representations need an explicit evidence adapter, not a cast or
//! silent substitution of a default factory.
template<class Raw>
ValidatedVectorMultivariateFunctionPatch checked_typed_native_factory_projection(
    const ValidatedFunctionPatchFactory& factory, const ExactBoxType& chart, SizeType states,
    typename Raw::PrecisionType precision, bool require_exact = true) {
    auto mapping = factory.create_projection(chart, range(0u, states));
    using Native = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto* native = dynamic_cast<const Native*>(mapping.raw_pointer());
    if (native == nullptr || native->precision() != precision)
        throw std::invalid_argument("Common numerical producer requires a native Taylor patch factory at the selected precision");
    if (native->result_size() != states || !definitely(native->domain() == chart))
        throw std::logic_error("Configured factory changed the initial projection chart");
    for (SizeType i = 0u; require_exact && i != states; ++i) {
        if (native->model(i).error().raw() != Raw(0u, precision))
            throw std::invalid_argument("Common numerical producer requires an exact initial projection");
    }
    return mapping;
}

//! \brief Historical DP projection entry point.
inline ValidatedVectorMultivariateFunctionPatch checked_native_factory_projection(
    const ValidatedFunctionPatchFactory& factory, const ExactBoxType& chart, SizeType states,
    bool require_exact = true) {
    return checked_typed_native_factory_projection<FloatDP>(factory, chart, states, dp, require_exact);
}

//! \brief Own the symbolic source of a prepared observation at its actual precision.
//! \details The numerical observation is a separate map; only this source is
//! used to propagate correlations. The historical DP accessors reject MP.
class PreparedSymbolicState {
    using MPState = SymbolicRemainderPolicy::Function<FloatMP>;
    std::variant<std::monostate, std::shared_ptr<const SymbolicTaylorState>,
                 std::shared_ptr<const MPState>> _state;
  public:
    PreparedSymbolicState() = default;
    PreparedSymbolicState(std::nullptr_t) {}
    template<class State>
    PreparedSymbolicState(const State* state) {
        if (state != nullptr) _state = std::make_shared<const State>(*state);
    }
    template<class State>
    PreparedSymbolicState(std::shared_ptr<const State> state) {
        if (state != nullptr) _state = std::move(state);
    }
    bool present() const { return !std::holds_alternative<std::monostate>(_state); }

    template<class Raw>
    std::shared_ptr<const SymbolicRemainderPolicy::Function<Raw>> native() const {
        using State = SymbolicRemainderPolicy::Function<Raw>;
        const auto* value = std::get_if<std::shared_ptr<const State>>(&_state);
        return value != nullptr ? *value : nullptr;
    }
    std::shared_ptr<const SymbolicTaylorState> dp_state() const {
        if (native<FloatMP>())
            throw std::invalid_argument("Prepared symbolic source uses native MP arithmetic");
        return native<FloatDP>();
    }

    //! \brief Check the chart, observation arithmetic and optionally the segment enclosure.
    void validate(const ValidatedVectorMultivariateFunctionPatch& mapping,
                  const ExactBoxType* numerical_domain = nullptr) const {
        std::visit([&](const auto& source) {
            using Source = std::remove_cvref_t<decltype(source)>;
            if constexpr (!std::is_same_v<Source, std::monostate>) {
                using State = std::remove_cvref_t<decltype(*source)>;
                using ObservationPolynomial = typename State::Polynomial;
                const auto* native_mapping = dynamic_cast<const ObservationPolynomial*>(mapping.raw_pointer());
                if (native_mapping == nullptr || native_mapping->precision() != source->precision() ||
                    source->result_size() != mapping.result_size() ||
                    !definitely(source->domain() == mapping.domain()))
                    throw std::invalid_argument("Symbolic state must retain the prepared observation chart and precision");
                if (numerical_domain != nullptr &&
                    !definitely(subset(native_symbolic_flow_domain(*source), *numerical_domain)))
                    throw std::invalid_argument("Prepared numerical domain excludes symbolic composition segments");
            }
        }, _state);
    }
};

//! \brief Construct or recover a symbolic state in the selected native arithmetic.
//! \details Copy a carried state before adjusting its generator budget.
//! A new state uses the configured factory or supplied concrete map.
template<class Raw>
auto prepare_native_symbolic_initial_state(
    const ValidatedIntegrationRequest& request, const ValidatedFunctionPatchFactory& factory,
    SymbolicRemainderPolicy policy, typename Raw::PrecisionType precision) {
    using InitialSymbolicPatch = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    if (const auto* symbolic = request.template native_symbolic_initial_mapping<Raw>()) {
        if (symbolic->precision() != precision)
            throw std::invalid_argument("Symbolic initial state and selected precision differ");
        auto carried = *symbolic;
        if (carried.remainder_policy().max_generators != policy.max_generators)
            carried.reduce_remainder(policy.max_generators);
        return carried;
    }
    if (request.has_symbolic_initial_mapping())
        throw std::invalid_argument("Symbolic initial state and selected arithmetic differ");
    const auto mapping = request.has_initial_mapping() ? request.initial_mapping()
        : factory.create_projection(product(request.initial(), request.constant_parameter_domain()),
            range(0u, request.initial().dimension()));
    const auto* concrete = dynamic_cast<const InitialSymbolicPatch*>(mapping.raw_pointer());
    if (concrete == nullptr || concrete->precision() != precision)
        throw std::invalid_argument("Symbolic continuation requires a native Taylor patch at the selected precision");
    if (concrete->result_size() != request.initial().dimension())
        throw std::invalid_argument("Invalid native symbolic initial state dimension");
    if (!request.has_initial_mapping() &&
        !definitely(concrete->domain() == product(request.initial(), request.constant_parameter_domain())))
        throw std::invalid_argument("Invalid native symbolic projection chart");
    return make_taylor_function_with_remainder(*concrete, policy);
}

//! \brief Read-only numerical view at one exact duration.
//! \details No access to inherited geometry, refinement policy or retry budget.
class FixedNumericalRequest {
    const ValidatedIntegrationRequest& _request;
    const ValidatedVectorMultivariateFunctionPatch* _factory_projection = nullptr;
    const ValidatedVectorMultivariateFunctionPatch* _independent_mapping = nullptr;
    SizeType _carried_parameter_count = 0u;
    const ValidatedVectorMultivariateFunctionPatch* _conditioning = nullptr;
    PreparedSymbolicState _symbolic;
    std::shared_ptr<const AffineNumericalContext> _affine;
    std::optional<UpperBoxType> _physical_bound;
    std::shared_ptr<const MPAffineNumericalContext> _mp_affine;
    std::optional<Vector<FloatMPBounds>> _mp_physical_bound;
  public:
    explicit FixedNumericalRequest(const ValidatedIntegrationRequest& request,
        const ValidatedVectorMultivariateFunctionPatch* factory_projection = nullptr)
        : _request(request), _factory_projection(factory_projection) {
        if (request.step_size_is_maximum())
            throw std::logic_error("Numerical producer requires an exact duration");
        if (factory_projection != nullptr &&
            (request.has_initial_mapping() ||
             factory_projection->result_size() != request.initial().dimension() ||
             !definitely(factory_projection->domain() ==
                 product(request.initial(), request.constant_parameter_domain()))))
            throw std::invalid_argument("Invalid factory projection for fixed numerical request");
    }
    //! \brief Numerical subproblem on a prepared carried state map.
    //! \details The numerical request describes the local equation, while
    //! the map preserves its original carried chart. A prefix of the native
    //! parameter domain can be persistent; only the remaining suffix is fresh.
    //! The request and map need only live through generate(); the candidate
    //! owns any data it retains. No covering or acceptance is performed here.
    FixedNumericalRequest(const ValidatedIntegrationRequest& request,
                          const ValidatedVectorMultivariateFunctionPatch& mapping,
                          SizeType carried_parameter_count = 0u,
                          const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
                          PreparedSymbolicState symbolic = nullptr,
                          std::shared_ptr<const AffineNumericalContext> affine = nullptr,
                          std::optional<UpperBoxType> physical_bound = std::nullopt,
                          std::shared_ptr<const MPAffineNumericalContext> mp_affine = nullptr,
                          std::optional<Vector<FloatMPBounds>> mp_physical_bound = std::nullopt)
        : FixedNumericalRequest(request) {
        const bool conditioned_inclusion = conditioning != nullptr &&
            request.field_as<ValidatedTimedBoxMultifunctionInterface>() != nullptr;
        if (request.has_initial_mapping() ||
            (request.field_as<ValidatedVectorMultivariateFunction>() == nullptr && !conditioned_inclusion) ||
            mapping.result_size() != request.initial().dimension() ||
            carried_parameter_count > request.constant_parameter_domain().dimension()) {
            throw std::invalid_argument("Invalid prepared numerical subproblem");
        }
        if (conditioning != nullptr) {
            if (!request.has_explicit_time() ||
                conditioning->result_size() != carried_parameter_count ||
                !definitely(conditioning->domain() == mapping.domain()) ||
                !definitely(subset(cast_exact_box(UpperBoxType(conditioning->range())),
                    ExactBoxType(request.constant_parameter_domain()[range(0u, carried_parameter_count)])))) {
                throw std::invalid_argument("Invalid prepared numerical conditioning");
            }
        }
        symbolic.validate(mapping);
        const auto valid_affine = [&](const auto& context) {
            return !context ||
                (request.field_as<ValidatedVectorMultivariateFunction>() != nullptr &&
                 context->centre.size() == request.initial().dimension() &&
                 context->physical_field.result_size() == request.initial().dimension() &&
                 context->physical_field.argument_size() ==
                    request.field_as<ValidatedVectorMultivariateFunction>()->argument_size());
        };
        if ((affine && mp_affine) || !valid_affine(affine) || !valid_affine(mp_affine))
            throw std::invalid_argument("Invalid affine numerical field provenance");
        if (physical_bound) {
            const auto exact = cast_exact_box(*physical_bound);
            if (!affine || !request.has_bounding_box() || request.has_explicit_time() ||
                request.constant_parameter_domain().dimension() != 0u ||
                exact.dimension() != request.initial().dimension() ||
                exact.is_empty() || !exact.is_bounded()) {
                throw std::invalid_argument("Invalid certified physical trial tube");
            }
        }
        if (mp_physical_bound) {
            if (!mp_affine || !request.has_native_mp_bounding_box() || request.has_explicit_time() ||
                request.constant_parameter_domain().dimension() != 0u ||
                mp_physical_bound->size() != request.initial().dimension() ||
                mp_affine->centre.size() == 0u)
                throw std::invalid_argument("Invalid certified native MP physical trial tube");
            const auto precision = mp_affine->centre[0u].precision();
            for (SizeType i = 0u; i != mp_physical_bound->size(); ++i) {
                const auto& interval = (*mp_physical_bound)[i];
                if (interval.precision() != precision || !is_finite(interval.lower_raw()) ||
                    !is_finite(interval.upper_raw()) || interval.lower_raw() > interval.upper_raw())
                    throw std::invalid_argument("Invalid native MP physical tube arithmetic");
            }
        }
        _physical_bound = std::move(physical_bound);
        _affine = std::move(affine);
        _mp_affine = std::move(mp_affine);
        _mp_physical_bound = std::move(mp_physical_bound);
        _symbolic = std::move(symbolic);
        _conditioning = conditioning;
        _independent_mapping = &mapping;
        _carried_parameter_count = carried_parameter_count;
    }
    template<class Field>
    const Field* field_as() const { return _request.field_as<Field>(); }
    const ExactBoxType& initial() const { return _request.initial(); }
    const StepSizeType& time_step() const { return _request.time_step(); }
    const StepSizeType& initial_time() const { return _request.initial_time(); }
    bool has_explicit_time() const { return _request.has_explicit_time(); }
    const ExactBoxType& constant_parameter_domain() const { return _request.constant_parameter_domain(); }
    ExactBoxType carried_parameter_domain() const {
        return _independent_mapping == nullptr ? _request.constant_parameter_domain()
            : ExactBoxType(_request.constant_parameter_domain()[range(0u, _carried_parameter_count)]);
    }
    //! \brief Explicit maps replace the persistent native parameter prefix.
    //! \details The native proof domain is unchanged; the output has no
    //! independent parameter axes corresponding to these maps.
    const ValidatedVectorMultivariateFunctionPatch* conditioning() const { return _conditioning; }
    //! \brief The native symbolic state is retained independently of the range observation map.
    std::shared_ptr<const SymbolicTaylorState> symbolic_state() const { return _symbolic.dp_state(); }
    bool has_symbolic_state() const { return _symbolic.present(); }
    template<class Raw>
    auto native_symbolic_state() const { return _symbolic.native<Raw>(); }
    const std::shared_ptr<const AffineNumericalContext>& affine_context() const { return _affine; }
    const std::shared_ptr<const MPAffineNumericalContext>& mp_affine_context() const { return _mp_affine; }
    std::optional<Vector<FloatMPBounds>> certified_mp_physical_bound(const ExactBoxType& reference_initial) const {
        if (!_mp_physical_bound || !definitely(subset(reference_initial, _request.initial())))
            return std::nullopt;
        return _mp_physical_bound;
    }
    //! \brief The directly certified tube covers only trajectories from the
    //! prepared initial rectangle, at this fixed request's duration.
    std::optional<UpperBoxType> certified_physical_bound(const ExactBoxType& reference_initial) const {
        if (!_physical_bound || !definitely(subset(reference_initial, _request.initial())))
            return std::nullopt;
        return _physical_bound;
    }
    ExactBoxType result_parameter_domain() const {
        return _conditioning != nullptr ? ExactBoxType(0u) : carried_parameter_domain();
    }
    bool result_has_explicit_time() const { return _conditioning == nullptr && has_explicit_time(); }
    //! \brief Implicit exact projection, distinct from an inherited uncertain map.
    const ValidatedVectorMultivariateFunctionPatch* factory_projection() const { return _factory_projection; }
    bool has_initial_mapping() const { return _independent_mapping != nullptr || _request.has_initial_mapping(); }
    const ValidatedVectorMultivariateFunctionPatch& initial_mapping() const {
        return _independent_mapping != nullptr ? *_independent_mapping : _request.initial_mapping();
    }
    bool has_bounding_box() const { return _request.has_bounding_box(); }
    bool has_native_mp_bounding_box() const { return _request.has_native_mp_bounding_box(); }
    const Vector<FloatMPBounds>& native_mp_bounding_box() const { return _request.native_mp_bounding_box(); }
    bool has_state_bound_constraint() const { return _request.has_state_bound_constraint(); }
    const UpperBoxType& bounding_box() const { return _request.bounding_box(); }
};

//! \brief Borrow coordinate preparation while retaining the original geometry.
//! \details The local request may describe a transformed equation on a
//! rectangular numerical box, not the original trajectory coordinates.
//! The caller establishes the provenance of the prepared state map; no
//! chart change is inferred from equal numerical boxes. The request and
//! map live through the synchronous transaction. The geometry is immutable
//! and stays outside the producer's fixed-duration view.
class PreparedNumericalStep {
    const ValidatedIntegrationRequest& _numerical;
    ExactBoxType _chart;
    std::optional<ParameterPartition> _inherited;
    const ValidatedVectorMultivariateFunctionPatch* _mapping = nullptr;
    const ValidatedVectorMultivariateFunctionPatch* _conditioning = nullptr;
    const ValidatedIntegrationRequest* _result_request = nullptr;
    PreparedSymbolicState _symbolic;
    std::shared_ptr<const AffineNumericalContext> _affine;
    std::shared_ptr<const MPAffineNumericalContext> _mp_affine;

  public:
    explicit PreparedNumericalStep(const ValidatedIntegrationRequest& request)
        : _numerical(request), _chart(request.has_initial_mapping()
              ? request.initial_mapping().domain()
              : product(request.initial(), request.constant_parameter_domain())),
          _inherited(request.inherited_parameter_partition()) {}

    //! \brief Prepared equation state in numerical coordinates on the original chart.
    //! \details Fixed native parameters are either original independent
    //! coordinates or explicit conditioning maps on the same chart.
    //! The latter retain the local elapsed-time equation's proof domain,
    //! but publish metadata from the outer conditioned request. If a
    //! symbolic state is supplied, the map is only its range observation;
    //! the actual symbolic state is retained for composition.
    PreparedNumericalStep(const ValidatedIntegrationRequest& numerical,
                          const ExactBoxType& original_chart,
                          const std::optional<ParameterPartition>& inherited,
                          const ValidatedVectorMultivariateFunctionPatch& mapping,
                          const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
                          const ValidatedIntegrationRequest* result_request = nullptr,
                          PreparedSymbolicState symbolic = nullptr,
                          std::shared_ptr<const AffineNumericalContext> affine = nullptr,
                          std::shared_ptr<const MPAffineNumericalContext> mp_affine = nullptr)
        : _numerical(numerical), _chart(original_chart), _inherited(inherited), _mapping(&mapping),
          _conditioning(conditioning), _result_request(result_request),
          _symbolic(std::move(symbolic)),
          _affine(std::move(affine)), _mp_affine(std::move(mp_affine)) {
        if (_affine && _mp_affine) throw std::invalid_argument("Mixed affine provenance");
        const SizeType n = numerical.initial().dimension();
        const auto& parameters = numerical.constant_parameter_domain();
        const SizeType np = parameters.dimension();
        const bool conditioned_inclusion = _conditioning != nullptr &&
            numerical.field_as<ValidatedTimedBoxMultifunctionInterface>() != nullptr;
        if (numerical.has_initial_mapping() ||
            (numerical.field_as<ValidatedVectorMultivariateFunction>() == nullptr && !conditioned_inclusion) ||
            mapping.result_size() != n || !definitely(mapping.domain() == _chart)) {
            throw std::invalid_argument("Prepared numerical state must retain the original chart");
        }
        _symbolic.validate(mapping, &numerical.initial());
        if (_conditioning != nullptr) {
            if (_result_request == nullptr || !_result_request->has_external_conditioning() ||
                !numerical.has_explicit_time() || numerical.initial_time() != StepSizeType(0u) ||
                _conditioning->result_size() != np ||
                !definitely(_conditioning->domain() == _chart) ||
                _result_request->time_step() != numerical.time_step() ||
                _result_request->step_size_is_maximum() != numerical.step_size_is_maximum()) {
                throw std::invalid_argument("Prepared conditioning has incompatible numerical or result coordinates");
            }
        } else {
            if (_result_request != nullptr)
                throw std::invalid_argument("Unexpected separate result coordinates");
            if (np != 0u && (_chart.dimension() < n + np ||
                !definitely(ExactBoxType(_chart[range(n, n + np)]) == parameters))) {
                throw std::invalid_argument("Prepared numerical state must retain fixed parameter coordinates");
            }
        }
    }

    const ValidatedIntegrationRequest& numerical() const { return _numerical; }
    bool has_initial_mapping() const { return _mapping != nullptr || _numerical.has_initial_mapping(); }
    const SymbolicTaylorState* symbolic_state() const { return _symbolic.dp_state().get(); }
    bool has_symbolic_state() const { return _symbolic.present(); }
    template<class Raw>
    auto native_symbolic_state() const { return _symbolic.native<Raw>(); }
    const ExactBoxType& chart() const { return _chart; }
    const std::optional<ParameterPartition>& inherited() const { return _inherited; }
    const ValidatedVectorMultivariateFunctionPatch* conditioning() const { return _conditioning; }
    const ValidatedIntegrationRequest* result_request() const { return _result_request; }

    FixedNumericalRequest fixed(const ValidatedIntegrationRequest& request,
                                const std::optional<UpperBoxType>& physical_bound = std::nullopt,
                                const ValidatedVectorMultivariateFunctionPatch* factory_projection = nullptr,
                                const std::optional<Vector<FloatMPBounds>>& mp_physical_bound = std::nullopt) const {
        if (_mapping != nullptr)
            return FixedNumericalRequest(request, *_mapping, request.constant_parameter_domain().dimension(),
                                         _conditioning, _symbolic, _affine,
                                         _affine ? physical_bound : std::nullopt,
                                         _mp_affine, _mp_affine ? mp_physical_bound : std::nullopt);
        return FixedNumericalRequest(request, request.has_initial_mapping() ? nullptr : factory_projection);
    }
};

//! \brief Common ordinary numerical state map on the original carried chart.
inline ValidatedVectorMultivariateFunctionPatch native_initial_mapping(const FixedNumericalRequest& request) {
    using InitialDPProjection = ValidatedVectorMultivariateTaylorFunctionModelDP;
    if (request.has_initial_mapping()) return request.initial_mapping();
    if (request.factory_projection() != nullptr) return *request.factory_projection();
    const auto parameters = request.carried_parameter_domain();
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    if (parameters.dimension() == 0u)
        return ValidatedVectorMultivariateFunctionPatch(InitialDPProjection::identity(request.initial(), sweeper));
    return ValidatedVectorMultivariateFunctionPatch(InitialDPProjection::projection(product(request.initial(), parameters),
        range(0u, request.initial().dimension()), sweeper));
}

//! \brief Native proposal rectangle, independent of the carried proof chart.
//! \details The actual symbolic values are observed through the map. The
//! polynomial-to-perturbation segments must ALSO be in the local rectangle
//! for symbolic composition, even if the materialized map does not cover
//! its unperturbed polynomial (e.g. a shifted remainder centre).
inline ExactBoxType native_initial_domain(const FixedNumericalRequest& request,
    const ValidatedVectorMultivariateFunctionPatch& mapping,
    std::optional<ExactBoxType>& full_observation) {
    full_observation.reset();
    if (!request.has_initial_mapping()) return request.initial();
    const auto chart = mapping.domain();
    const auto default_range = [&]() {
        AffineProfileTimer timer(AffineProfileStage::ProducerInitialDefaultRange);
        return cast_exact_box(UpperBoxType(mapping.range()));
    }();
    {
        AffineProfileTimer timer(AffineProfileStage::ProducerInitialBernsteinObservation);
        full_observation = carried_argument_observation(mapping, chart, chart);
    }
    const auto observed = hull(default_range, *full_observation);
    return request.has_symbolic_state() ? hull(request.initial(), observed) : observed;
}

} // namespace Ariadne::IntegrationDetail

#endif
