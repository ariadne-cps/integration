/***************************************************************************
 *            src/numerical_producer.hpp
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

/** @file src/numerical_producer.hpp
 *  @brief Uniform, typed native numerical producer boundary.
 */
#ifndef ARIADNE_NUMERICAL_PRODUCER_HPP
#define ARIADNE_NUMERICAL_PRODUCER_HPP

#include <limits>

#include "native_parameter_step.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Immutable provenance for a numerical equation expressed in an affine frame.
//! \details The transformed field remains the field used for existence
//! proofs. Producers may evaluate the original physical field instead,
//! retaining this frame through generation and leaf certification.
struct AffineNumericalContext {
    ValidatedVectorMultivariateFunction physical_field;
    Vector<FloatDP> centre;
    Matrix<FloatDP> linear_map;
    Matrix<FloatDPBounds> inverse_map;
    ValidatedFunctionPatchFactory factory;
};

//! \brief Check the representation produced by a configured patch factory.
//! \details Factory identity or provenance alone says nothing about native
//! compatibility. An implicit initial chart must be an exact projection;
//! other representations need an explicit evidence adapter, not a cast or
//! silent substitution of a default factory.
inline ValidatedVectorMultivariateFunctionPatch checked_native_factory_projection(
    const ValidatedFunctionPatchFactory& factory, const ExactBoxType& chart, SizeType states) {
    auto mapping = factory.create_projection(chart, range(0u, states));
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const auto* native = dynamic_cast<const Native*>(mapping.raw_pointer());
    if (native == nullptr)
        throw std::invalid_argument("Common numerical producer requires a native DP Taylor patch factory; other representations need an explicit adapter");
    if (native->result_size() != states || !definitely(native->domain() == chart))
        throw std::logic_error("Configured factory changed the initial projection chart");
    for (SizeType i = 0u; i != states; ++i) {
        if (native->model(i).error().raw().get_d() != 0.0)
            throw std::invalid_argument("Common numerical producer requires an exact initial projection");
    }
    return mapping;
}

//! \brief Read-only numerical view at one exact duration.
//! \details No access to inherited geometry, refinement policy or retry budget.
class FixedNumericalRequest {
    const ValidatedIntegrationRequest& _request;
    const ValidatedVectorMultivariateFunctionPatch* _factory_projection = nullptr;
    const ValidatedVectorMultivariateFunctionPatch* _independent_mapping = nullptr;
    SizeType _carried_parameter_count = 0u;
    const ValidatedVectorMultivariateFunctionPatch* _conditioning = nullptr;
    std::shared_ptr<const SymbolicTaylorState> _symbolic;
    std::shared_ptr<const AffineNumericalContext> _affine;
    std::optional<UpperBoxType> _physical_bound;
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
                          std::shared_ptr<const SymbolicTaylorState> symbolic = nullptr,
                          std::shared_ptr<const AffineNumericalContext> affine = nullptr,
                          std::optional<UpperBoxType> physical_bound = std::nullopt)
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
        if (symbolic != nullptr && (symbolic->result_size() != mapping.result_size() ||
            !definitely(symbolic->domain() == mapping.domain()))) {
            throw std::invalid_argument("Symbolic state must retain the prepared observation chart");
        }
        if (affine != nullptr &&
            (request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
             affine->centre.size() != request.initial().dimension() ||
             affine->physical_field.result_size() != request.initial().dimension() ||
             affine->physical_field.argument_size() !=
                 request.field_as<ValidatedVectorMultivariateFunction>()->argument_size())) {
            throw std::invalid_argument("Invalid affine numerical field provenance");
        }
        if (physical_bound) {
            const auto exact = cast_exact_box(*physical_bound);
            if (!affine || !request.has_bounding_box() || request.has_explicit_time() ||
                request.constant_parameter_domain().dimension() != 0u ||
                exact.dimension() != request.initial().dimension() ||
                exact.is_empty() || !exact.is_bounded()) {
                throw std::invalid_argument("Invalid certified physical trial tube");
            }
        }
        _physical_bound = std::move(physical_bound);
        _affine = std::move(affine);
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
    const std::shared_ptr<const SymbolicTaylorState>& symbolic_state() const { return _symbolic; }
    const std::shared_ptr<const AffineNumericalContext>& affine_context() const { return _affine; }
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
    std::shared_ptr<const SymbolicTaylorState> _symbolic;
    std::shared_ptr<const AffineNumericalContext> _affine;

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
                          const SymbolicTaylorState* symbolic = nullptr,
                          std::shared_ptr<const AffineNumericalContext> affine = nullptr)
        : _numerical(numerical), _chart(original_chart), _inherited(inherited), _mapping(&mapping),
          _conditioning(conditioning), _result_request(result_request),
          _symbolic(symbolic != nullptr ? std::make_shared<const SymbolicTaylorState>(*symbolic) : nullptr),
          _affine(std::move(affine)) {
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
        if (_symbolic != nullptr && (_symbolic->result_size() != n ||
            !definitely(_symbolic->domain() == _chart) ||
            !definitely(subset(symbolic_flow_domain(*_symbolic), numerical.initial())))) {
            throw std::invalid_argument("Prepared numerical domain excludes symbolic composition segments");
        }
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
    const SymbolicTaylorState* symbolic_state() const { return _symbolic.get(); }
    const ExactBoxType& chart() const { return _chart; }
    const std::optional<ParameterPartition>& inherited() const { return _inherited; }
    const ValidatedVectorMultivariateFunctionPatch* conditioning() const { return _conditioning; }
    const ValidatedIntegrationRequest* result_request() const { return _result_request; }

    FixedNumericalRequest fixed(const ValidatedIntegrationRequest& request,
                                const std::optional<UpperBoxType>& physical_bound = std::nullopt,
                                const ValidatedVectorMultivariateFunctionPatch* factory_projection = nullptr) const {
        if (_mapping != nullptr)
            return FixedNumericalRequest(request, *_mapping, request.constant_parameter_domain().dimension(),
                                         _conditioning, _symbolic, _affine,
                                         _affine ? physical_bound : std::nullopt);
        return FixedNumericalRequest(request, request.has_initial_mapping() ? nullptr : factory_projection);
    }
};

//! \brief Common ordinary numerical state map on the original carried chart.
inline ValidatedVectorMultivariateFunctionPatch native_initial_mapping(const FixedNumericalRequest& request) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
    if (request.has_initial_mapping()) return request.initial_mapping();
    if (request.factory_projection() != nullptr) return *request.factory_projection();
    const auto parameters = request.carried_parameter_domain();
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    if (parameters.dimension() == 0u)
        return ValidatedVectorMultivariateFunctionPatch(Model::identity(request.initial(), sweeper));
    return ValidatedVectorMultivariateFunctionPatch(Model::projection(product(request.initial(), parameters),
        range(0u, request.initial().dimension()), sweeper));
}

//! \brief Native proposal rectangle, independent of the carried proof chart.
//! \details The actual symbolic values are observed through the map. The
//! polynomial-to-perturbation segments must ALSO be in the local rectangle
//! for symbolic composition, even if the materialized map does not cover
//! its unperturbed polynomial (e.g. a shifted remainder centre).
inline ExactBoxType native_initial_domain(const FixedNumericalRequest& request,
    const ValidatedVectorMultivariateFunctionPatch& mapping) {
    if (!request.has_initial_mapping()) return request.initial();
    const auto chart = mapping.domain();
    const auto observed = hull(cast_exact_box(UpperBoxType(mapping.range())),
                               carried_argument_observation(mapping, chart, chart));
    return request.symbolic_state() ? hull(request.initial(), observed) : observed;
}

//! \brief Immutable, method-specific global candidate through a checked handle.
class NumericalCandidate {
  public:
    virtual ~NumericalCandidate() = default;
    virtual const StepSizeType& time_step() const = 0;
    virtual const ValidatedVectorMultivariateFunctionPatch& splitting_map() const = 0;
};

template<class Raw>
using TypedNumericalCertificate = NativeParameterErrorProof<std::any, Raw>;

template<class Raw>
using TypedNumericalCovering = std::vector<NativeParameterLeafCertificate<TypedNumericalCertificate<Raw>>>;

using NumericalCertificate = TypedNumericalCertificate<FloatDP>;
using NumericalCovering = TypedNumericalCovering<FloatDP>;

//! \brief Generate, certify and assemble; never accept or select geometry.
template<class Raw>
class NumericalProducerInterface {
  public:
    virtual ~NumericalProducerInterface() = default;
    virtual StepSizeType minimum_duration() const = 0;
    virtual std::optional<Raw> maximum_error() const = 0;
    //! \brief Native accuracy relation, independent of geometry or retry policy.
    virtual bool strict_maximum_error() const = 0;
    virtual std::optional<SizeType> maximum_temporal_retries() const = 0;
    //! \brief Number of ordered native proposal slots at each duration.
    virtual SizeType candidate_count() const = 0;
    //! \brief A null candidate excludes only this slot, not its alternatives.
    //! \details The producer is transaction-local; its generation cursor
    //! may retain native numerical order/iteration state for this duration.
    virtual std::unique_ptr<const NumericalCandidate> generate(
        const FixedNumericalRequest&, SizeType proposal_index,
        const std::optional<TypedNativeProposalFeedback<Raw>>& previous) = 0;
    virtual std::optional<TypedNumericalCertificate<Raw>> certify(const NumericalCandidate&, const ExactBoxType&) const = 0;
    virtual TypedNativeParameterStepMaps<Raw> assemble(const NumericalCandidate&, const TypedNumericalCovering<Raw>&) const = 0;
};

//! \brief Ordered product of two independent native proposal sequences.
//! \details Only proposal enumeration and branch-local numerical feedback
//! belong here. The common transaction decides when to request another
//! product slot and certifies its complete covering from scratch. In
//! row-major order the first source stays fixed while the second advances;
//! at the next row restart the second source and advance the first.
//! No acceptance, geometric data, cached certificate or retry policy.
template<class Raw>
class TypedPairedNumericalProposals {
    using Producer = NumericalProducerInterface<Raw>;
    using Feedback = TypedNativeProposalFeedback<Raw>;
    using Certificate = TypedNumericalCertificate<Raw>;
    using CandidatePointer = std::shared_ptr<const NumericalCandidate>;
    struct Cursor {
        std::shared_ptr<Producer> producer;
        CandidatePointer candidate;
        std::optional<Feedback> feedback;

        explicit Cursor(std::shared_ptr<Producer> source)
            : producer(std::move(source)) {}

        void advance(const FixedNumericalRequest& request, SizeType index) {
            if (index == 0u) feedback.reset();
            else if (!feedback) throw std::logic_error("Missing native branch proposal feedback");
            candidate = producer->generate(request, index, feedback);
            feedback = Feedback{};
            feedback->generated = static_cast<bool>(candidate);
        }

        void observe_root(const NumericalCandidate& source,
                          const std::optional<Certificate>& proof) {
            // Diagnostics from another, no longer current, candidate must
            // never steer this cursor. Retain only numerical feedback.
            if (candidate.get() != &source) return;
            feedback->root_status = native_parameter_proof_status(
                proof, producer->maximum_error(), producer->strict_maximum_error());
            feedback->root_errors = proof ? std::optional<TypedNativeParameterErrorEnvelope<Raw>>(proof->errors)
                                          : std::nullopt;
        }
    };
    Cursor _first;
    Cursor _second;
    SizeType _count;

  public:
    TypedPairedNumericalProposals(std::shared_ptr<Producer> first,
                             std::shared_ptr<Producer> second)
        : _first(std::move(first)), _second(std::move(second)), _count(0u) {
        if (!_first.producer || !_second.producer || _first.producer == _second.producer)
            throw std::invalid_argument("Paired proposals require independent native cursors");
        const auto rows = _first.producer->candidate_count();
        const auto columns = _second.producer->candidate_count();
        if (rows == 0u || columns == 0u ||
            rows > std::numeric_limits<SizeType>::max() / columns)
            throw std::invalid_argument("Invalid paired numerical proposal count");
        _count = rows * columns;
    }

    SizeType candidate_count() const { return _count; }

    std::optional<std::pair<CandidatePointer, CandidatePointer>> generate(
        const FixedNumericalRequest& first, const FixedNumericalRequest& second,
        SizeType index, const std::optional<Feedback>& previous) {
        if (index >= _count || ((index == 0u) != !previous))
            throw std::logic_error("Invalid paired numerical proposal slot");
        const SizeType columns = _second.producer->candidate_count();
        const SizeType row = index / columns;
        const SizeType column = index % columns;
        if (column == 0u) _first.advance(first, row);
        // An unavailable first candidate excludes this row, not later
        // first candidates. No second candidate can repair a missing first.
        if (!_first.candidate) return std::nullopt;
        _second.advance(second, column);
        if (!_second.candidate) return std::nullopt;
        return std::make_pair(_first.candidate, _second.candidate);
    }

    void observe_root(const NumericalCandidate& first, const std::optional<Certificate>& first_proof,
                      const NumericalCandidate& second, const std::optional<Certificate>& second_proof) {
        _first.observe_root(first, first_proof);
        _second.observe_root(second, second_proof);
    }
};

using PairedNumericalProposals = TypedPairedNumericalProposals<FloatDP>;

//! \brief Own the immutable erased candidate in the existing covering transaction.
struct NumericalCandidateHandle {
    std::unique_ptr<const NumericalCandidate> value;
    // The existing column norm observes all carried numerical arguments
    // when the native parameter coordinates are explicit maps.
    std::optional<ValidatedVectorMultivariateFunctionPatch> conditioned_splitting_map = std::nullopt;
    const StepSizeType& time_step() const { return value->time_step(); }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const {
        return conditioned_splitting_map ? *conditioned_splitting_map : value->splitting_map();
    }
};

//! \brief Generate a candidate on the prepared carried chart at either native precision.
//! \details Preserve the optional physical proof and projection provenance.
//! The returned splitting map includes explicit conditioning coordinates,
//! independently of the producer's numerical method and proof arithmetic.
template<class Raw>
std::optional<NumericalCandidateHandle> generate_prepared_numerical_candidate(
    NumericalProducerInterface<Raw>& producer, const PreparedNumericalStep& prepared,
    const ValidatedIntegrationRequest& fixed, SizeType proposal_index,
    const std::optional<TypedNativeProposalFeedback<Raw>>& previous,
    const std::optional<UpperBoxType>& physical_bound = std::nullopt,
    const ValidatedVectorMultivariateFunctionPatch* factory_projection = nullptr) {
    auto candidate = producer.generate(prepared.fixed(fixed, physical_bound, factory_projection),
                                       proposal_index, previous);
    if (!candidate) return std::nullopt;
    auto splitting = prepared.conditioning() != nullptr
        ? std::optional<ValidatedVectorMultivariateFunctionPatch>(join(candidate->splitting_map(), *prepared.conditioning()))
        : std::nullopt;
    return NumericalCandidateHandle{std::move(candidate), std::move(splitting)};
}

//! \brief Keep native candidate and evidence types checked at the erasure boundary.
//! \details A producer supplies typed operations; no solver tags or casts
//! occur in the common acceptance driver. Evidence must be copyable.
template<class Candidate, class Evidence, class Generate, class Certify, class Assemble, class Raw = FloatDP>
class TypedNumericalProducer final : public NumericalProducerInterface<Raw> {
    using Feedback = TypedNativeProposalFeedback<Raw>;
    using Certificate = TypedNumericalCertificate<Raw>;
    using Covering = TypedNumericalCovering<Raw>;
    struct StoredCandidate final : NumericalCandidate {
        const Candidate native;
        explicit StoredCandidate(Candidate value) : native(std::move(value)) {}
        const StepSizeType& time_step() const override { return native.time_step(); }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const override { return native.splitting_map(); }
    };
    StepSizeType _minimum;
    std::optional<Raw> _limit;
    std::optional<SizeType> _retries;
    SizeType _candidate_count;
    bool _strict_maximum_error;
    Generate _generate;
    Certify _certify;
    Assemble _assemble;

    static const Candidate& checked(const NumericalCandidate& value) {
        const auto* typed = dynamic_cast<const StoredCandidate*>(&value);
        if (typed == nullptr) throw std::logic_error("Mismatched numerical candidate type");
        return typed->native;
    }

  public:
    TypedNumericalProducer(StepSizeType minimum, std::optional<Raw> limit,
                           std::optional<SizeType> retries, Generate generate,
                           Certify certify, Assemble assemble, SizeType candidate_count, bool strict_maximum_error)
        : _minimum(std::move(minimum)), _limit(std::move(limit)), _retries(retries),
          _candidate_count(candidate_count), _strict_maximum_error(strict_maximum_error), _generate(std::move(generate)),
          _certify(std::move(certify)), _assemble(std::move(assemble)) {
        if (_candidate_count == 0u) throw std::invalid_argument("Empty numerical proposal sequence");
        if constexpr (!NativeParameterStepDetail::indexed_preparation<Generate, FixedNumericalRequest, Raw>) {
            if (_candidate_count != 1u) throw std::invalid_argument("Alternatives require indexed generation");
        }
    }
    StepSizeType minimum_duration() const override { return _minimum; }
    std::optional<Raw> maximum_error() const override { return _limit; }
    bool strict_maximum_error() const override { return _strict_maximum_error; }
    std::optional<SizeType> maximum_temporal_retries() const override { return _retries; }
    SizeType candidate_count() const override { return _candidate_count; }
    std::unique_ptr<const NumericalCandidate> generate(
        const FixedNumericalRequest& request, SizeType proposal_index,
        const std::optional<Feedback>& previous) override {
        if (proposal_index >= _candidate_count) throw std::logic_error("Invalid numerical proposal index");
        auto result = NativeParameterStepDetail::prepare_candidate(_generate, request, proposal_index, previous);
        if (!result) return nullptr;
        return std::make_unique<StoredCandidate>(std::move(*result));
    }
    std::optional<Certificate> certify(const NumericalCandidate& candidate,
                                                const ExactBoxType& domain) const override {
        auto result = _certify(checked(candidate), domain);
        if (!result) return std::nullopt;
        return Certificate{std::any(std::move(result->native)), std::move(result->errors),
            std::move(result->carried_errors)};
    }
    TypedNativeParameterStepMaps<Raw> assemble(const NumericalCandidate& candidate,
                                     const Covering& covering) const override {
        const auto& native = checked(candidate);
        std::vector<NativeParameterLeafCertificate<NativeParameterErrorProof<Evidence, Raw>>> typed;
        typed.reserve(covering.size());
        for (const auto& leaf : covering) {
            const auto* evidence = std::any_cast<Evidence>(&leaf.evidence.native);
            if (evidence == nullptr) throw std::logic_error("Mismatched numerical certificate type");
            typed.push_back({leaf.domain, {*evidence, leaf.evidence.errors, leaf.evidence.carried_errors}});
        }
        return _assemble(native, typed);
    }
};

template<class Candidate, class Evidence, class Raw = FloatDP, class Generate, class Certify, class Assemble>
std::unique_ptr<NumericalProducerInterface<Raw>> make_numerical_producer(
    const StepSizeType& minimum, const std::type_identity_t<std::optional<Raw>>& limit,
    const std::optional<SizeType>& retries, Generate generate, Certify certify, Assemble assemble,
    SizeType candidate_count = 1u, bool strict_maximum_error = false) {
    return std::make_unique<TypedNumericalProducer<Candidate, Evidence, Generate, Certify, Assemble, Raw>>(
        minimum, limit, retries, std::move(generate), std::move(certify), std::move(assemble),
        candidate_count, strict_maximum_error);
}

//! \brief Fresh physical errors before composition with inherited uncertainty.
//! \details Transform the globally defined point maps using the existing
//! physical reconstruction. Transport only the covering-scoped correction
//! by the absolute affine matrix. Do not construct a rectangular flow
//! certificate or charge the carried mapping's error to this budget.
//! \brief Complete controlled interval branches on the accepted carried chart.
ValidatedIntegrationStep complete_prepared_interval_composition(
    const ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh,
    CoordinatedAccuracyCandidate& coordinated, const PreconditionedState* frame = nullptr,
    const Vector<Bool>* stationary = nullptr);

std::optional<NativeParameterErrorEnvelope> prepared_affine_fresh_errors(
    const NativeParameterFreshEvidence& fresh, const PreconditionedState& frame,
    const ValidatedFunctionPatchFactory& factory, const Vector<Bool>* stationary = nullptr);

//! \brief Internal regression access; not installed as a public policy API.
struct NumericalProducerTestAccess {
    //! \brief Exercise an exact-duration transaction without supplying a state bound.
    //! \details Mirrors IntegratorBase's internal fixed request construction;
    //! this is not a new public request constructor.
    static ValidatedIntegrationRequest fixed_request(ValidatedIntegrationRequest request) {
        request._maximum_step = false;
        request._inherited_parameter_partition.reset();
        request.validate();
        return request;
    }
    static std::unique_ptr<NumericalProducer> producer(const IntegratorBase& integrator) {
        return integrator._numerical_producer();
    }
    static ValidatedIntegrationStep accept_prepared(const IntegratorBase& integrator,
        const PreparedNumericalStep& prepared,
        const std::function<bool(ValidatedIntegrationStep&)>& complete = {},
        const std::function<bool(ValidatedIntegrationStep&, const NativeParameterFreshEvidence&)>& complete_fresh = {},
        CoordinatedAccuracyCandidate* coordinated = nullptr) {
        return integrator._accept_numerical_producer(prepared, complete, complete_fresh, coordinated);
    }
    //! \brief Exercise the actual common member transaction with a typed producer.
    template<class Raw, class... Args>
    static ValidatedIntegrationStep certify_native(const IntegratorBase& integrator, Args&&... args) {
        return integrator.template _certify_native_function<Raw>(std::forward<Args>(args)...);
    }
    static void enable(IntegratorBase& integrator, SizeType depth, ParameterPartitionPolicy policy) {
        integrator._qualify_numerical_producer = true;
        integrator._set_numerical_partition_policy(depth, policy);
    }
};

} // namespace Ariadne::IntegrationDetail

#endif
