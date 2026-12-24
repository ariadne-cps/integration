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

typedef ValidatedVectorMultivariateTaylorFunctionModelDP FlowStepTaylorModelType;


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
    : _function_factory(make_taylor_function_patch_factory(s)), _native_taylor_factory(true) {}

IntegratorBase::IntegratorBase(const ValidatedFunctionPatchFactory& factory)
    : _function_factory(factory) {}

SingleFlowIntegratorBase::SingleFlowIntegratorBase(Sweeper<FloatDP> s)
    : IntegratorBase(s) {}

Void IntegratorBase::set_function_factory(const ValidatedFunctionPatchFactory& factory) {
    this->_function_factory = factory;
    this->_native_taylor_factory = false;
}

Void IntegratorBase::_set_native_taylor_factory(const Sweeper<FloatDP>& sweeper) {
    this->_function_factory = ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(sweeper));
    this->_native_taylor_factory = true;
}

std::optional<LocalAccuracySettings> IntegratorBase::local_accuracy_settings() const {
    if (!_native_taylor_factory) {
        return std::nullopt;
    }
    return _local_accuracy_settings();
}

Void IntegratorBase::_apply_local_accuracy(const std::optional<ExactDouble>&,
                                           const std::optional<Sweeper<FloatDP>>&) {
    throw std::invalid_argument("Local accuracy retuning is not supported by this integrator");
}

std::unique_ptr<IntegratorBase> IntegratorBase::with_local_accuracy(const LocalAccuracyProposal& proposal) const {
    const auto settings = local_accuracy_settings();
    if (!settings) {
        throw std::invalid_argument("Local accuracy retuning requires a supported native solver and factory");
    }
    if (proposal.absolute_sweep_threshold && proposal.ordinary_sweep_budget) {
        throw std::invalid_argument("Specify only one local sweeping parameter");
    }
    if (proposal.step_maximum_error) {
        const FloatDP tolerance(*proposal.step_maximum_error, dp);
        if (!is_finite(tolerance) || !(tolerance > FloatDP(0u, dp))) {
            throw std::invalid_argument("Local step accuracy tolerance must be finite and positive");
        }
    }
    std::optional<Sweeper<FloatDP>> sweeper;
    if (proposal.absolute_sweep_threshold) {
        sweeper = settings->sweeper.with_absolute_sweep_threshold(*proposal.absolute_sweep_threshold);
    } else if (proposal.ordinary_sweep_budget) {
        sweeper = settings->sweeper.with_ordinary_sweep_budget(*proposal.ordinary_sweep_budget);
    }
    std::unique_ptr<IntegratorBase> trial(this->clone());
    trial->_apply_local_accuracy(proposal.step_maximum_error, sweeper);
    return trial;
}

const ValidatedFunctionPatchFactory&
    IntegratorBase::function_factory() const {
    return this->_function_factory;
}

namespace {

//! \brief The Evolution covering-bound proof, on the full native rectangle.
//! \details Reuse the common partition tree and the selected bounder's
//! numerical proof. This adapter does not construct or restrict flow maps.
//! It is immutable, including when a configured integrator is cloned.
class PartitionedFlowBounder final : public BounderInterface {
    BounderHandle _native;
    SizeType _depth;

  public:
    PartitionedFlowBounder(const BounderInterface& native, SizeType depth)
        : _native(native), _depth(depth) {}

    PartitionedFlowBounder* clone() const override {
        return new PartitionedFlowBounder(*this);
    }

    Void _write(OutputStream& os) const override {
        os << "PartitionedFlowBounder(depth=" << _depth << ", native=";
        _native._write(os);
        os << ")";
    }

  private:
    struct CoveringProof {
        UpperBoxType bound;
        ParameterPartition partition;
    };

    //! \brief Reuse geometry only as a hint, never a previous proof.
    ParameterPartition initial_geometry(const BoxDomainType& D,
        const IntegrationDetail::ScopedBoundingSearch* context) const {
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::record_affine_profile_event;
        if (context == nullptr || !context->inherited()) return ParameterPartition(D);
        const auto& hint = *context->inherited();
        if (hint.partition.domain().dimension() != D.dimension() ||
            hint.partition.maximum_depth() > _depth) return ParameterPartition(D);
        if (!context->replay_geometry() && definitely(hint.partition.domain() == D)) {
            record_affine_profile_event(AffineProfileEvent::CoveringGeometryReused);
            return hint.partition;
        }
        record_affine_profile_event(AffineProfileEvent::CoveringGeometryReplayed);
        return hint.partition.replay_splits(D);
    }

    //! \brief Certify exactly h with optional previously accepted geometry.
    std::optional<CoveringProof> try_covering(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, bool timed,
        const StepSizeType& h, const ParameterPartition* inherited = nullptr,
        const IntegrationDetail::ScopedBoundingSearch* fixed_context = nullptr) const {
        // Fast path: do not even construct a partition when the original
        // proof can certify the full rectangle at the requested duration.
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::record_affine_profile_event;
        auto root = _native.try_compute_fixed(f, D, t, A, timed, h);
        if (root) {
            record_affine_profile_event(AffineProfileEvent::CoveringRootAccepted);
            return CoveringProof{std::move(*root), ParameterPartition(D)};
        }
        record_affine_profile_event(AffineProfileEvent::CoveringRootRejected);

        // Unlike a carried state's image, the identity chart covers
        // EVERY point of the native rectangle used by the global solver.
        const ValidatedVectorMultivariateFunctionPatch identity(
            FlowStepTaylorModelType::identity(D, TrivialSweeper<FloatDP>(dp)));
        std::optional<UpperBoxType> covering_bound;
        const auto seed = inherited != nullptr ? *inherited : initial_geometry(D, fixed_context);
        const auto certified = seed.certify(identity, _depth,
            [&](const ExactBoxType& leaf) {
                // The root was already tested. Only a genuinely failed
                // numerical proof triggers refinement of that region.
                if (definitely(leaf == D)) return false;
                record_affine_profile_event(AffineProfileEvent::CoveringRegionCalls);
                const auto proof = _native.try_compute_fixed(f, leaf, t, A, timed, h);
                if (!proof) {
                    record_affine_profile_event(AffineProfileEvent::CoveringRegionRejected);
                    return false;
                }
                covering_bound = covering_bound
                    ? hull(*covering_bound, *proof) : *proof;
                return true;
            }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        // With refinement-only, successful regions are exactly the final
        // leaves if and only if the complete partition succeeds.
        // Discard the partial hull on any failed covering transaction.
        if (!certified) {
            record_affine_profile_event(AffineProfileEvent::CoveringRejected);
            return std::nullopt;
        }
        if (!covering_bound) throw std::logic_error("Missing covering flow bound");
        record_affine_profile_event(AffineProfileEvent::CoveringAccepted);
        return CoveringProof{std::move(*covering_bound), *certified};
    }

    //! \brief Start with the actual native unsplit certificate, then grow h.
    //! \details Never discard a valid shorter certificate because a larger
    //! trial is inconclusive. The budget is the maximum leaf depth, not the
    //! number of calls. Reaching it in a successful proof does not stop
    //! the ascent: every trial re-certifies all leaves on current geometry.
    Pair<StepSizeType, UpperBoxType> ascend(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, bool timed,
        const Suggestion<StepSizeType>& hsug, Pair<StepSizeType, UpperBoxType> best) const {
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::record_affine_profile_event;
        const auto cap = hsug.suggestion();
        if (!is_finite(cap) || !(cap > StepSizeType(0u)) ||
            !is_finite(best.first) || !(best.first > StepSizeType(0u)) || best.first > cap)
            throw std::invalid_argument("Invalid native baseline for covering ascent");

        record_affine_profile_event(AffineProfileEvent::CoveringBaselineAccepted);
        const auto baseline = best.first;
        auto* context = IntegrationDetail::ScopedBoundingSearch::current();
        auto geometry = initial_geometry(D, context);
        const SizeType inherited_level = context != nullptr && context->inherited()
            ? context->inherited()->ascent_level : 0u;

        // Recreate the same geometric ladder from THIS certified baseline.
        // Clipping at the current cap never creates duplicate levels.
        std::vector<StepSizeType> ladder{baseline};
        while (ladder.back() < cap) {
            const auto next = IntegrationDetail::next_bounding_duration(ladder.back(), cap);
            if (!(next > ladder.back())) break;
            ladder.push_back(next);
        }
        SizeType accepted_level = 0u;
        if (ladder.size() > 1u) {
            SizeType trial = std::min(static_cast<SizeType>(ladder.size() - 1u), std::max(SizeType(1u), inherited_level));
            if (trial > 1u) record_affine_profile_event(AffineProfileEvent::CoveringWarmStart);
            for (;;) {
                record_affine_profile_event(AffineProfileEvent::CoveringAscentAttempt);
                auto proof = try_covering(f, D, t, A, timed, ladder[trial], &geometry);
                if (proof) {
                    best = std::make_pair(ladder[trial], std::move(proof->bound));
                    geometry = std::move(proof->partition);
                    accepted_level = trial;
                    record_affine_profile_event(AffineProfileEvent::CoveringAscentAccepted);
                    if (geometry.maximum_depth() == _depth)
                        record_affine_profile_event(AffineProfileEvent::CoveringBudgetReached);
                    if (trial + 1u == ladder.size()) break;
                    ++trial;
                } else {
                    // A warm-start failure may leave untested levels
                    // above the baseline. Search only those holes, in
                    // descending order, without retrying a failed level.
                    if (accepted_level != 0u || trial == 1u) break;
                    do {
                        --trial;
                        record_affine_profile_event(AffineProfileEvent::CoveringBacktrack);
                        record_affine_profile_event(AffineProfileEvent::CoveringAscentAttempt);
                        auto lower = try_covering(f, D, t, A, timed, ladder[trial], &geometry);
                        if (lower) {
                            best = std::make_pair(ladder[trial], std::move(lower->bound));
                            geometry = std::move(lower->partition);
                            accepted_level = trial;
                            record_affine_profile_event(AffineProfileEvent::CoveringAscentAccepted);
                            if (geometry.maximum_depth() == _depth)
                                record_affine_profile_event(AffineProfileEvent::CoveringBudgetReached);
                            break;
                        }
                    } while (trial > 1u);
                    break;
                }
            }
        }
        if (context != nullptr) {
            context->record(BoundingPartitionHistory{std::move(geometry), accepted_level, baseline, best.first});
        }
        return best;
    }

  public:
    std::optional<UpperBoxType> try_compute_fixed(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A, bool timed,
        const StepSizeType& h) const override {
        auto* context = IntegrationDetail::ScopedBoundingSearch::current();
        auto* proposal = context != nullptr && context->fixed_proposal_active() ? context : nullptr;
        auto proof = try_covering(f, D, t, A, timed, h, nullptr, proposal);
        if (!proof) return std::nullopt;
        // A fixed-duration proof has no adaptive ascent level. The
        // geometry is merely a warm-start hint for the next accepted
        // step, and must be certified again on its actual domain.
        if (proposal != nullptr)
            proposal->record(BoundingPartitionHistory{std::move(proof->partition), 0u, h, h});
        return std::move(proof->bound);
    }

    Pair<StepSizeType, UpperBoxType> compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const Suggestion<StepSizeType>& hsug) const override {
        return compute(f, D, BoxDomainType(0u), hsug);
    }

    Pair<StepSizeType, UpperBoxType> compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const Suggestion<StepSizeType>& hsug) const override {
        return compute(f, D, t, BoxDomainType(0u), hsug);
    }

    Pair<StepSizeType, UpperBoxType> compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const BoxDomainType& A, const Suggestion<StepSizeType>& hsug) const override {
        return ascend(f, D, StepSizeType(0u), A, false, hsug,
                      _native.compute(f, D, A, hsug));
    }

    Pair<StepSizeType, UpperBoxType> compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& D,
        const StepSizeType& t, const BoxDomainType& A,
        const Suggestion<StepSizeType>& hsug) const override {
        return ascend(f, D, t, A, true, hsug,
                      _native.compute(f, D, t, A, hsug));
    }
};

//! \brief Observe the original bound call without repeating or altering its proof.
template<class Compute>
auto profile_bounded_flow_bound(const Suggestion<StepSizeType>& suggestion, const Compute& compute) {
    using namespace IntegrationDetail;
    AffineProfileTimer timer(AffineProfileStage::Bounds);
    record_affine_profile_event(AffineProfileEvent::BoundedBoundCalls);
    auto result = compute();
    if (result.first < suggestion.suggestion()) record_affine_profile_event(AffineProfileEvent::BoundedBoundReduced);
    return result;
}

} // namespace

BoundedIntegratorBase::BoundedIntegratorBase(Sweeper<FloatDP> sweeper, LipschitzTolerance lipschitz) : SingleFlowIntegratorBase(sweeper), _bounder_ptr(new EulerBounder(lipschitz)) {
    ARIADNE_PRECONDITION(lipschitz > 0.0_x)
}

const BounderInterface&
    BoundedIntegratorBase::bounder() const {
    return _partitioned_bounder ? *_partitioned_bounder : *this->_bounder_ptr;
}

Void BoundedIntegratorBase::set_bounder(const BounderInterface& bounder) {
    this->_bounder_ptr = BounderPointer(bounder.clone());
    this->set_bounding_partition_depth(_bounding_partition_depth);
}

Void BoundedIntegratorBase::set_bounding_partition_depth(SizeType depth) {
    std::shared_ptr<const BounderInterface> configured;
    if (depth != 0u) {
        configured = std::make_shared<PartitionedFlowBounder>(*_bounder_ptr, depth);
    }
    _partitioned_bounder = std::move(configured);
    _bounding_partition_depth = depth;
}

Pair<StepSizeType, UpperBoxType>
    BoundedIntegratorBase::flow_bounds(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& D, const Suggestion<StepSizeType>& hsug) const {
    return profile_bounded_flow_bound(hsug, [&] { return this->bounder().compute(vf, D, hsug); });
}

Pair<StepSizeType, UpperBoxType>
    BoundedIntegratorBase::flow_bounds(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& D, const ExactBoxType& A, const Suggestion<StepSizeType>& hsug) const {
    return profile_bounded_flow_bound(hsug, [&] { return this->bounder().compute(vf, D, A, hsug); });
}

Pair<StepSizeType, UpperBoxType>
    BoundedIntegratorBase::flow_bounds(const ValidatedVectorMultivariateFunction& vf, const ExactBoxType& D, const StepSizeType& t, const ExactBoxType& A, const Suggestion<StepSizeType>& hsug) const {
    return profile_bounded_flow_bound(hsug, [&] { return this->bounder().compute(vf, D, t, A, hsug); });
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
    using IntegrationDetail::AffineProfileEvent;
    using IntegrationDetail::record_affine_profile_event;
    for (;;) {
        record_affine_profile_event(AffineProfileEvent::BoundedFlowAttempts);
        try {
            return this->flow_step(vf, dx, h, bx);
        } catch (const FlowTimeStepException&) {
            record_affine_profile_event(AffineProfileEvent::BoundedFlowRejected);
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


} // namespace Ariadne
