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

#include <any>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <limits>

#include "native_parameter_step.hpp"
#include "numerical_request.hpp"

namespace Ariadne::IntegrationDetail {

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
    //! \brief Select numerical evidence using the current transaction budget.
    //! \details Existing producers need not use the budget. The driver
    //! still checks the returned complete error envelope before acceptance.
    virtual std::optional<TypedNumericalCertificate<Raw>> certify_with_budget(
        const NumericalCandidate& candidate, const ExactBoxType& domain,
        const std::optional<Raw>&, bool) const {
        return certify(candidate, domain);
    }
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
    const ValidatedVectorMultivariateFunctionPatch* factory_projection = nullptr,
    const std::optional<Vector<FloatMPBounds>>& mp_physical_bound = std::nullopt) {
    auto candidate = producer.generate(prepared.fixed(fixed, physical_bound, factory_projection, mp_physical_bound),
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
        return certify_with_budget(candidate, domain, _limit, _strict_maximum_error);
    }
    std::optional<Certificate> certify_with_budget(const NumericalCandidate& candidate,
        const ExactBoxType& domain, const std::optional<Raw>& limit, bool strict) const override {
        auto result = NativeParameterStepDetail::certify_candidate(_certify, checked(candidate), domain, limit, strict);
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
template<class Raw>
ValidatedIntegrationStep complete_prepared_interval_composition_native(
    const ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<Raw>& fresh,
    PreparedAccuracyCandidate<Raw>& coordinated, const PreconditionedState* frame = nullptr,
    const Vector<Bool>* stationary = nullptr);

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
    //! \brief Inspect the actual MP producer, including final concrete solvers.
    static std::unique_ptr<NumericalProducerInterface<FloatMP>> producer(
        const IntegratorBase& integrator, const FloatMP& limit) {
        return integrator._mp_numerical_producer(limit);
    }
    static ValidatedIntegrationStep accept_prepared(const IntegratorBase& integrator,
        const PreparedNumericalStep& prepared,
        const std::function<bool(ValidatedIntegrationStep&)>& complete = {},
        const std::function<bool(ValidatedIntegrationStep&, const NativeParameterFreshEvidence&)>& complete_fresh = {},
        CoordinatedAccuracyCandidate* coordinated = nullptr) {
        return integrator._accept_numerical_producer(prepared, complete, complete_fresh, coordinated);
    }
    //! \brief Exercise the actual MP dispatch including its scoped completion.
    static ValidatedIntegrationStep accept_mp_prepared(const IntegratorBase& integrator,
        const PreparedNumericalStep& prepared, const FloatMP& limit,
        const std::function<bool(ValidatedIntegrationStep&,
            const TypedNativeParameterFreshEvidence<FloatMP>&)>& complete_fresh,
        const TypedNativeLocalAccuracyProposal<FloatMP>* proposal = nullptr,
        TypedNativeCoordinatedAccuracyCandidate<FloatMP>* coordinated = nullptr) {
        return integrator._accept_mp_producer(prepared, limit, complete_fresh, {}, proposal, coordinated);
    }
    //! \brief Exercise the full native dispatch, without publishing controller history.
    static ValidatedIntegrationStep dispatch_mp_coordinated(const IntegratorBase& integrator,
        const ValidatedIntegrationRequest& request, const FloatMP& limit,
        TypedNativeCoordinatedAccuracyCandidate<FloatMP>& coordinated) {
        return integrator._dispatch_step(request, nullptr, &limit, &coordinated);
    }
    //! \brief Exercise the actual common member transaction with a typed producer.
    template<class Raw, class... Args>
    static ValidatedIntegrationStep certify_native(const IntegratorBase& integrator, Args&&... args) {
        return integrator.template _certify_native_function<Raw>(std::forward<Args>(args)...);
    }
    //! \brief Exercise the same prepared producer acceptance used by production dispatch.
    template<class Raw, class... Args>
    static ValidatedIntegrationStep accept_native_prepared(const IntegratorBase& integrator, Args&&... args) {
        return integrator.template _accept_prepared_producer<Raw>(std::forward<Args>(args)...);
    }
    static void set_retry_floor(IntegratorBase& integrator, std::optional<StepSizeType> floor) {
        integrator._set_numerical_retry_floor(std::move(floor));
    }
    static void enable(IntegratorBase& integrator, SizeType depth, ParameterPartitionPolicy policy) {
        integrator._qualify_numerical_producer = true;
        integrator._set_numerical_partition_policy(depth, policy);
    }
};

} // namespace Ariadne::IntegrationDetail

namespace Ariadne {

template<class Raw, class Producer, class Generate, class BeforeAssembly, class AfterAssembly>
ValidatedIntegrationStep IntegratorBase::_accept_prepared_producer(
    const IntegrationDetail::PreparedNumericalStep& prepared, Producer& producer,
    const StepSizeType& minimum, const std::type_identity_t<std::optional<Raw>>& limit,
    Generate&& generate, BeforeAssembly&& before_assembly, AfterAssembly&& after_assembly,
    const std::function<bool(ValidatedIntegrationStep&)>& complete,
    const std::optional<ParameterPartition>* inherited_geometry,
    const std::type_identity_t<std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::TypedNativeParameterFreshEvidence<Raw>&)>>& complete_fresh,
    const std::type_identity_t<IntegrationDetail::TypedNativeParameterRestartPolicy<Raw>>* restart_policy) const {
    using namespace IntegrationDetail;
    const auto certify = [&](const NumericalCandidateHandle& candidate, const ExactBoxType& domain,
                             const std::optional<Raw>& active_limit, bool strict) {
        AffineProfileTimer certification_timer(AffineProfileStage::ProducerCertification);
        return producer->certify_with_budget(*candidate.value, domain, active_limit, strict);
    };
    const auto assemble = [&](const NumericalCandidateHandle& candidate, const TypedNumericalCovering<Raw>& covering) {
        std::invoke(before_assembly);
        auto maps = producer->assemble(*candidate.value, covering);
        std::invoke(after_assembly, std::as_const(maps), covering);
        return maps;
    };
    return this->_certify_native_function<Raw>(prepared.numerical(), prepared.chart(), minimum,
        std::forward<Generate>(generate), certify, assemble, limit, producer->maximum_temporal_retries(),
        producer->candidate_count(), producer->strict_maximum_error(), complete,
        inherited_geometry != nullptr ? inherited_geometry : &prepared.inherited(),
        prepared.result_request(), complete_fresh, restart_policy,
        !prepared.numerical().has_explicit_time());
}

} // namespace Ariadne

#endif
