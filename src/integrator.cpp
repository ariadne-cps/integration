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
#include "picard_flow_evidence.hpp"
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

inline ExactDouble operator*(ExactDouble, TwoExp);
inline ExactDouble operator/(ExactDouble, TwoExp);

namespace {

//! \brief Native Picard iteration selection, not final step acceptance.
//! \details Test the PREVIOUS enclosure and still perform the next update.
//! The strict comparison is distinct from the final non-strict budget.
bool taylor_picard_stop_after_update(const FlowStepModelType& previous,
    DegreeType iteration, DegreeType minimum_order, const ExactDouble& tolerance) {
    return iteration >= minimum_order && definitely(previous.error() < tolerance);
}

} // namespace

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
        const bool stop_after_update = taylor_picard_stop_after_update(
            phi, k, this->_minimum_temporal_order, this->step_maximum_error());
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
        if (stop_after_update) {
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
    : TaylorSeriesIntegrator(err, swp, lip, ord) {}

TaylorSeriesBounderIntegrator::TaylorSeriesBounderIntegrator(StepMaximumError err, Order ord)
    : TaylorSeriesIntegrator(err, ord) {}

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

namespace {

// The native model builder and the pre-uniform error proof must consume
// exactly the same scaled interval coefficients, in the same order.
template<class Visit>
void visit_series_terms(const Differential<FloatDPBounds>& scaled, Visit&& visit) {
    for (const auto& term : scaled) visit(term.index(), term.coefficient());
}

template<class FLT, class Visit>
void visit_classical_series_terms(const Differential<Bounds<FLT>>& centre,
                                  const Differential<Bounds<FLT>>& ranges,
                                  DegreeType truncation_degree, Visit&& visit) {
    for (auto iter = centre.begin(); iter != centre.end() && iter->index().degree() < truncation_degree; ++iter) {
        visit(iter->index(), iter->coefficient());
    }
    // Preserve the native selection rule and order, including explicit zeros.
    if (ranges.expansion().back().index().degree() >= truncation_degree) {
        auto iter = ranges.begin();
        while (iter->index().degree() < truncation_degree) ++iter;
        for (; iter != ranges.end(); ++iter) visit(iter->index(), iter->coefficient());
    }
}

auto scaled_graded_series_derivatives(const Vector<Differential<FloatDPBounds>>& df,
                                      const ExactBoxType& domain) {
    const auto truncation_degree = df.degree();
    const auto scaling = scale(Differential<FloatDPBounds>::variables(
        truncation_degree, Vector<FloatDPBounds>(domain.dimension(), dp)), domain);
    LOGGING_PRINTLN_AT(1, "ds=" << scaling << "\rs");
    // Degree-zero differentials are constant under scaling.
    return truncation_degree == 0u ? df : compose(df, scaling);
}

template<class FLT>
auto scaled_classical_series_derivatives(const ExactBoxType& domain,
    const Vector<Differential<Bounds<FLT>>>& centre,
    const Vector<Differential<Bounds<FLT>>>& ranges) {
    using X = Bounds<FLT>;
    const auto truncation_degree = ranges.degree();
    const X zero_coefficient = ranges.zero_element().zero_coefficient();
    const auto scaling = Vector<Differential<X>>(ranges.argument_size(), [&](SizeType i) {
        return Differential<X>::variable(ranges.argument_size(), truncation_degree, zero_coefficient, i) * rad(domain[i]);
    });
    auto scaled_centre = compose(centre, scaling);
    auto scaled_ranges = compose(ranges, scaling);
    return std::make_pair(std::move(scaled_centre), std::move(scaled_ranges));
}

struct IgnoreSeriesCoefficient {
    template<class Index, class Coefficient>
    void operator()(SizeType, const Index&, const Coefficient&) const {}
};

// Capture only on request, and only from the actual assembly stream.
// The ordinary branch instantiates a no-op observer, with no evidence
// allocation or second scaling/recurrence.
template<class Make>
FlowStepTaylorModelType assemble_series_observed(
    const ExactBoxType& domain, SizeType result_size,
    std::optional<IntegrationDetail::SeriesAssemblyEvidence>* output, Make&& make) {
    if (output == nullptr) return make(IgnoreSeriesCoefficient{});
    output->reset();
    IntegrationDetail::SeriesCoefficientEvidence coefficients{domain, {}};
    coefficients.coefficients.resize(result_size);
    auto model = make([&](SizeType i, const auto& index, const FloatDPBounds& coefficient) {
        coefficients.coefficients[i].emplace_back(MultiIndex(index), coefficient);
    });
    auto point = model;
    for (SizeType i = 0u; i != point.result_size(); ++i) point.model(i).set_error(0u);
    output->emplace(IntegrationDetail::SeriesAssemblyEvidence{std::move(coefficients), std::move(point)});
    return model;
}

} // namespace

template<class Observe = IgnoreSeriesCoefficient>
FlowStepTaylorModelType make_taylor_function_model(const Vector<Differential<FloatBounds<DP>>>& df,
    const ExactBoxType& dom, Sweeper<FloatDP> swp, Observe observe = {}) {
    // Flow differentials and their joined domain are constructed with the same arguments.
    const SizeType rs = df.size();
    FlowStepTaylorModelType tf(rs, dom, swp);
    const auto dfs = scaled_graded_series_derivatives(df, dom);

    for (SizeType i = 0; i != rs; ++i) {
        ValidatedTaylorModelDP& model = tf.model(i);
        Expansion<MultiIndex, FloatDP>& expansion = model.expansion();
        FloatDPError& error = model.error();
        error = 0u;
        expansion.reserve(dfs[i].expansion().number_of_nonzeros());

        visit_series_terms(dfs[i], [&](const auto& index, const auto& coefficient) {
            const MultiIndex a(index);
            const FloatDPBounds coef(coefficient);
            observe(i, a, coef);
            FloatDP x = coef.value();
            error += coef.error();
            expansion.append(a, x);
        });
        model.cleanup();
    }
    return tf;
}

FlowStepTaylorModelType flow_function(const Vector<Differential<FloatBounds<DP>>>& dphi,
    const ExactBoxType& domx, const ExactIntervalType& domt, const ExactBoxType& doma,
    Sweeper<FloatDP> swp, std::optional<IntegrationDetail::SeriesAssemblyEvidence>* evidence = nullptr) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::FlowAssembly);
    StepSizeType t = static_cast<StepSizeType>(domt.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(domt.upper_bound()) - t;
    ExactIntervalType wdt(t - h, t + h);
    const auto domain = join(domx, wdt, doma);

    FlowStepTaylorModelType wide_model = assemble_series_observed(domain, dphi.size(), evidence,
        [&](const auto& observe) { return make_taylor_function_model(dphi, domain, swp, observe); });

    FlowStepTaylorModelType result =
        restriction(wide_model, join(domx, domt, doma));

    return result;
}

// Evaluator for an affine-preconditioned vector field which keeps
// the original physical Procedure intact.  Instead of first constructing the
// dense local function g(y)=A^{-1}f(c+Ay), transform the graded arguments to
// physical coordinates, evaluate the original sparse Procedure, and transform
// only its result back to local coordinates for the configured fixed-order SERIES capability.
Void graded_flow_iterate_affine_procedure(
    const Vector<ValidatedProcedure>& physical_p,
    const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& A,
    const Matrix<FloatDPBounds>& inverse_A,
    Vector<GradedValidatedDifferential>& local_fy,
    Vector<GradedValidatedDifferential>& physical_fy,
    List<GradedValidatedDifferential>& physical_tmp,
    Vector<GradedValidatedDifferential>& local_yta,
    const Vector<ValidatedNumericType>* direct_physical_values) {
    const SizeType n = physical_p.result_size();
    // graded_flow_init retains the original state/time/parameter signature.
    // Only the first n arguments and the n outputs are transformed.
    const SizeType spatial_arguments = local_yta[0u][0u].argument_size();
    const bool is_autonomous = physical_p.argument_size() == spatial_arguments;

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
                // zero-order box wrapping is avoided.
                Covector<FloatDPBounds> gradient(spatial_arguments, FloatDPBounds(0, dp));
                for (SizeType j = 0u; j != n; ++j) {
                    gradient[j] = FloatDPBounds(A[i][j]);
                }
                d = ValidatedDifferential::affine(
                    spatial_arguments, d.degree(), (*direct_physical_values)[i], gradient);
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

    for (SizeType i = 0u; i != n; ++i) {
        local_yta[i] = antidifferential(local_fy[i]);
    }

    // Match the ordinary graded recurrence: time advances with derivative
    // one; parameters retain their original spatial differential variables.
    const auto z = nul(local_yta[0u][0u]);
    SizeType parameter_begin = n;
    if (!is_autonomous) {
        auto& t = local_yta[n];
        if (t.degree() == 0u) {
            t.append(z + 1);
        } else {
            t.append(z);
        }
        ++parameter_begin;
    }
    for (SizeType i = parameter_begin; i != local_yta.size(); ++i) {
        local_yta[i].append(z);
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
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A,
    const Matrix<FloatDPBounds>& inverse_A, const UpperBoxType& bound) {
    const auto domain = cast_exact_box(bound);
    if (domain.is_empty() || !domain.is_bounded()) {
        throw FlowTimeStepException("Affine Taylor candidate requires a finite nonempty flow bound");
    }
    const auto& factory = solver.function_factory();
    const auto n = centre.size();
    const auto y = factory.create_identity(domain);
    auto x_of_y = factory.create_zeros(n, domain);
    for (SizeType i = 0u; i != n; ++i) {
        x_of_y[i] = factory.create_constant(domain, centre[i]);
        for (SizeType j = 0u; j != n; ++j) {
            x_of_y[i] = x_of_y[i] + y[j] * FloatDPBounds(A[i][j]);
        }
    }
    const ValidatedVectorMultivariateFunctionPatch physical_patch = compose(physical_field, x_of_y);
    auto local_patch = factory.create_zeros(n, domain);
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            local_patch[i] = local_patch[i] + physical_patch[j] * inverse_A[i][j];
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
struct GradedGronwallEvidence {
    FlowStepTaylorModelType point;
    ValidatedVectorMultivariateFunctionPatch initial_defect;
    FlowStepTaylorModelType residual;
};

GradedGronwallEvidence prepare_graded_gronwall_evidence(
    const ValidatedVectorMultivariateFunction& f,
    const ExactBoxType& initial, const ExactIntervalType& time,
    const ValidatedFunctionPatchFactory& factory, FlowStepTaylorModelType candidate,
    const Sweeper<FloatDP>* residual_sweeper) {
    const SizeType n = initial.dimension();
    for (SizeType i = 0u; i != n; ++i) {
        candidate.model(i).clobber();
    }
    const ValidatedVectorMultivariateFunctionPatch initial_polynomial =
        partial_evaluate(candidate, n, StepSizeType(time.lower_bound()));
    const ValidatedVectorMultivariateFunctionPatch initial_defect =
        initial_polynomial - factory.create_identity(initial);
    // Keep the output point unchanged, including its retained coefficients.
    std::optional<FlowStepTaylorModelType> evaluation;
    if (residual_sweeper != nullptr) {
        evaluation.emplace(candidate);
        evaluation->set_properties(*residual_sweeper);
    }
    const auto& polynomial = evaluation.has_value() ? *evaluation : candidate;
    const Vector<ValidatedTaylorModelDP> field_models = f(polynomial.models());
    Vector<ValidatedTaylorModelDP> residuals(field_models);
    for (SizeType i = 0u; i != n; ++i) {
        residuals[i] = derivative(polynomial.get(i), n).model() - field_models[i];
    }
    auto residual = FlowStepTaylorModelType(polynomial.domain(), residuals);
    return {std::move(candidate), initial_defect, std::move(residual)};
}

//! \brief The original componentwise Gronwall theorem, before attachment.
//! \details The optional observation is a state subbox of the global
//! reference, not a local candidate. Both defect ranges and the hull for
//! the Jacobian cover the complete forward slab.
std::optional<std::vector<FloatDP>> evaluate_graded_gronwall_radii(
    const ValidatedVectorMultivariateFunction& f,
    const GradedGronwallEvidence& evidence, const ExactBoxType& initial,
    const ExactIntervalType& time, const UpperBoxType& bound,
    const std::optional<ExactBoxType>& observation = std::nullopt) {
    const SizeType n = initial.dimension();
    if (observation && (observation->is_empty() || !observation->is_bounded() ||
                       !definitely(subset(*observation, initial)))) {
        throw std::invalid_argument("Invalid graded Gronwall observation");
    }
    const auto& states = observation ? *observation : initial;
    const auto exact_bound = cast_exact_box(bound);
    if (!definitely(subset(states, exact_bound))) return std::nullopt;
    const auto tube = product(states, time);
    // Preserve the native range evaluation in the unobserved legacy path.
    const UpperBoxType polynomial_range(observation
        ? evidence.point.range(tube, BoundingMethod::Bernstein, 0u) : evidence.point.range());
    const bool contained = definitely(subset(polynomial_range, exact_bound));
    const UpperBoxType jacobian_box = contained ? bound : hull(bound, polynomial_range);
    const auto exact_jacobian_box = cast_exact_box(jacobian_box);
    if (exact_jacobian_box.is_empty() || !exact_jacobian_box.is_bounded()) {
        return std::nullopt;
    }
    const auto initial_ranges = observation
        ? evidence.initial_defect.range(states, BoundingMethod::Bernstein, 0u)
        : evidence.initial_defect.range();
    const auto residual_ranges = observation
        ? evidence.residual.range(tube, BoundingMethod::Bernstein, 0u) : evidence.residual.range();
    const Vector<ValidatedNumericType> bound_values = cast_singleton(jacobian_box);
    const Vector<ValidatedDifferential> jacobian = f.differential(bound_values, 1u);
    const StepSizeType h = StepSizeType(time.upper_bound()) - StepSizeType(time.lower_bound());
    const FloatDP H = FloatDPBounds(h, dp).upper_raw();
    const FloatDP zero_bound(0u, dp);
    if (!(H > zero_bound) || !is_finite(H)) {
        return std::nullopt;
    }
    Vector<FloatDP> q(n, zero_bound), rows(n, zero_bound);
    FloatDP Q = zero_bound, L = zero_bound;
    for (SizeType i = 0u; i != n; ++i) {
        const FloatDP initial_error = mag(initial_ranges[i]).raw();
        const FloatDP residual_error = mag(residual_ranges[i]).raw();
        q[i] = add(up, initial_error, mul(up, H, residual_error));
        for (SizeType j = 0u; j != n; ++j) {
            const auto entry = jacobian[i].gradient()[j];
            rows[i] = add(up, rows[i], mag(entry).raw());
        }
        if (!is_finite(q[i]) || !is_finite(rows[i])) {
            return std::nullopt;
        }
        Q = max(Q, q[i]);
        L = max(L, rows[i]);
    }
    const FloatDP U = mul(up, exp(up, mul(up, L, H)), Q);
    if (!is_finite(U)) {
        return std::nullopt;
    }
    std::vector<FloatDP> radii;
    radii.reserve(n);
    for (SizeType i = 0u; i != n; ++i) {
        const FloatDP radius = min(U, add(up, q[i], mul(up, mul(up, H, rows[i]), U)));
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
    auto evidence = prepare_graded_gronwall_evidence(f, initial, time, factory,
        std::move(candidate), residual_sweeper);
    const auto radii = evaluate_graded_gronwall_radii(f, evidence, initial, time, bound);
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
                previous->centre(), previous->linear_map(), inverse(previous->linear_map()), bound);
        }
        return graded_gronwall_proposal_field(solver, field, bound);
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

//! \brief Evaluate exactly one graded branch using the existing recurrence.
//! \details The iteration callable selects ordinary or original affine
//! Procedure evaluation, not partitioning or a temporal retry policy.
template<class MakeIterator>
Vector<GradedValidatedDifferential> graded_series_branch(
    const Vector<ValidatedProcedure>& procedure,
    const Vector<ValidatedNumericType>& states,
    const Scalar<ValidatedNumericType>& clock,
    const Vector<ValidatedNumericType>& parameters,
    DegreeType spatial_degree, DegreeType temporal_degree,
    MakeIterator&& make_iterator) {
    ValidatedDifferential zero_jet(states.size() + parameters.size(), spatial_degree,
                                   states.element_characteristics());
    GradedValidatedDifferential null(0u, zero_jet);
    Vector<GradedValidatedDifferential> state_jet(0u, null), field_jet(0u, null);
    List<GradedValidatedDifferential> temporaries;
    graded_flow_init(procedure, field_jet, temporaries, state_jet, states, clock, parameters,
                     spatial_degree, temporal_degree);
    auto iterate = make_iterator(state_jet);
    for (DegreeType coefficient_index = 0u; coefficient_index != temporal_degree; ++coefficient_index) {
        iterate(field_jet, temporaries, state_jet);
    }
    return Vector<GradedValidatedDifferential>(project(state_jet, range(0u, states.size())));
}

} // namespace

namespace {

IntegrationDetail::GradedSeriesDerivatives graded_affine_series_branch(
    const Vector<ValidatedProcedure>& physical_p,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A,
    const Matrix<FloatDPBounds>& inverse_A,
    const Vector<ValidatedNumericType>& states,
    const Scalar<ValidatedNumericType>& clock,
    const Vector<ValidatedNumericType>& parameters,
    DegreeType so, DegreeType to,
    const Vector<ValidatedNumericType>* physical_values) {
    return graded_series_branch(physical_p, states, clock, parameters, so, to,
        [&](const auto& state_jet) {
            GradedValidatedDifferential physical_null(state_jet[0u].characteristics());
            return [&, physical_field_jet = Vector<GradedValidatedDifferential>(
                           states.size(), physical_null),
                       physical_temporaries = List<GradedValidatedDifferential>(
                           physical_p.temporaries_size(), physical_null)]
                (auto& field_jet, auto&, auto& local_state_jet) mutable {
                    graded_flow_iterate_affine_procedure(physical_p, centre, A, inverse_A,
                        field_jet, physical_field_jet, physical_temporaries, local_state_jet, physical_values);
                };
        });
}

} // namespace

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_affine_series_centre_derivatives(
    const Vector<ValidatedProcedure>& physical_p, const SeriesFlowChart& chart,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A, const Matrix<FloatDPBounds>& inverse_A,
    DegreeType so, DegreeType to) {
    const Vector<ValidatedNumericType> dy = cast_singleton(chart.initial);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const Scalar<ValidatedNumericType> clock = midpoint(cast_singleton(forwards_backwards_time_domain(chart.time)));
    return graded_affine_series_branch(physical_p, centre, A, inverse_A,
        midpoint(dy), clock, midpoint(da), so, to, nullptr);
}

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_affine_series_range_derivatives(
    const Vector<ValidatedProcedure>& physical_p, const SeriesFlowChart& chart,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A, const Matrix<FloatDPBounds>& inverse_A,
    const UpperBoxType& local_bound, const UpperBoxType& physical_bound, DegreeType so, DegreeType to) {
    const Vector<ValidatedNumericType> by = cast_singleton(local_bound);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const Scalar<ValidatedNumericType> clock = cast_singleton(chart.time);
    const Vector<ValidatedNumericType> physical_values = cast_singleton(physical_bound);
    return graded_affine_series_branch(physical_p, centre, A, inverse_A,
        by, clock, da, so, to, &physical_values);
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

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_series_centre_derivatives(
    const Vector<ValidatedProcedure>& procedure, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree) {
    const Vector<ValidatedNumericType> dx = cast_singleton(chart.initial);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const ExactIntervalType symmetric_time = forwards_backwards_time_domain(chart.time);
    const Vector<ValidatedNumericType> mdx = midpoint(dx);
    const Vector<ValidatedNumericType> mda = midpoint(da);
    const Scalar<ValidatedNumericType> clock = midpoint(symmetric_time);
    return graded_series_branch(procedure, mdx, clock, mda, spatial_degree, temporal_degree,
        [&](const auto&) {
            return [&](auto& field_jet, auto& temporaries, auto& state_jet) {
                graded_flow_iterate(procedure, field_jet, temporaries, state_jet);
            };
        });
}

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_series_range_derivatives(
    const Vector<ValidatedProcedure>& procedure, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType spatial_degree, DegreeType temporal_degree) {
    const Vector<ValidatedNumericType> bx = cast_singleton(bound);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const Scalar<ValidatedNumericType> clock = cast_singleton(chart.time);
    return graded_series_branch(procedure, bx, clock, da, spatial_degree, temporal_degree,
        [&](const auto&) {
            return [&](auto& field_jet, auto& temporaries, auto& state_jet) {
                graded_flow_iterate(procedure, field_jet, temporaries, state_jet);
            };
        });
}

ValidatedVectorMultivariateTaylorFunctionModelDP IntegrationDetail::assemble_graded_series(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree,
    std::optional<SeriesAssemblyEvidence>* evidence) {
    const auto derivatives = flow_differential(centre, ranges, spatial_degree, temporal_degree);
    return flow_function(derivatives, chart.initial, chart.time, chart.parameters, sweeper, evidence);
}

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

bool insufficient_graded_series_improvement(const FloatDPError& current, const FloatDPError& previous) {
    return (current * FloatDPError(TRY_SPACIAL_ORDER_INCREASE_FACTOR, dp)).raw() > previous.raw();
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

template<class FLT, class Observe = IgnoreSeriesCoefficient>
ValidatedVectorMultivariateTaylorFunctionModel<FLT>
    make_taylor_function_model(ExactBoxType domain, Vector<Differential<Bounds<FLT>>> centre_derivatives,
        Vector<Differential<Bounds<FLT>>> derivative_ranges, Sweeper<FLT> swp, Observe observe = {}) {
    // Callers generate both flow differentials from the same field and order
    // on the same joined state/time/parameter domain.

    using PR = PrecisionType<FLT>;
    const SizeType m = derivative_ranges.result_size();
    const DegreeType deg = derivative_ranges.degree();
    const auto [scaled_centre_derivatives, scaled_derivative_ranges] =
        scaled_classical_series_derivatives<FLT>(domain, centre_derivatives, derivative_ranges);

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

        visit_classical_series_terms<FLT>(dc, dr, deg, [&](const auto& index, const auto& coefficient) {
            observe(i, index, coefficient);
            expansion.append(index, med(coefficient, error));
        });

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

namespace {

// Shared fixed-duration tube evidence, independent of the native error
// theorem. SERIES and bounded Picard require different initial regions.
std::optional<UpperBoxType> try_fixed_flow_tube(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation) {
    const SizeType n = chart.initial.dimension(), np = chart.parameters.dimension();
    const StepSizeType start(chart.time.lower_bound());
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - start;
    if (chart.supplied_bound) {
        const auto supplied = cast_exact_box(*chart.supplied_bound);
        if (supplied.dimension() != n || supplied.is_empty() || !supplied.is_bounded()) {
            throw std::invalid_argument("Invalid supplied state tube");
        }
        if (!definitely(subset(observation, supplied))) return std::nullopt;
    }
    const auto certified = [&]() {
        if (field.argument_size() == n + 1u + np) {
            return bounder.try_compute_fixed(field, observation, start, chart.parameters, true, duration);
        }

        // Express autonomous and parameter-only equations in the existing
        // timed bounder convention by projection, without changing the ODE.
        const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(n + 1u + np);
        List<ValidatedScalarMultivariateFunction> arguments;
        for (SizeType i = 0u; i != n; ++i) {
            arguments.append(coordinates[i]);
        }
        for (SizeType i = 0u; i != np; ++i) {
            arguments.append(coordinates[n + 1u + i]);
        }
        const auto timed_field = compose(field, ValidatedVectorMultivariateFunction(arguments));
        return bounder.try_compute_fixed(timed_field, observation, start, chart.parameters, true, duration);
    }();
    if (!chart.supplied_bound) return certified;

    const auto& supplied = *chart.supplied_bound;
    const auto exact_supplied = cast_exact_box(supplied);
    if (certified && definitely(subset(*certified, exact_supplied))) return certified;

    // A prescribed tube does not impose an adaptive Euler duration cap.
    // Prove forward self-inclusion over the full native time and parameter
    // domains. The caller supplies the initial region required by its
    // native proof (including the expansion centre for SERIES).
    const auto arguments = field.argument_size() == n + 1u + np
        ? product(exact_supplied, chart.time, chart.parameters)
        : product(exact_supplied, chart.parameters);
    const auto values = field(Vector<FloatDPBounds>(cast_singleton(arguments)));
    const UpperBoxType velocities(values.size(), [&](SizeType i) {
        return UpperIntervalType(values[i].lower(), values[i].upper());
    });
    const auto exact_velocities = cast_exact_box(velocities);
    if (exact_velocities.is_empty() || !exact_velocities.is_bounded()) return std::nullopt;
    if (!IntegrationDetail::first_order_inclusion_holds(observation, duration, supplied, velocities))
        return std::nullopt;
    return supplied;
}
} // namespace

std::optional<UpperBoxType> IntegrationDetail::try_series_interpolation_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const ExactBoxType& initial_observation) {
    const SizeType n = chart.initial.dimension();
    const SizeType np = chart.parameters.dimension();
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    if (chart.initial.is_empty() || !chart.initial.is_bounded() ||
        chart.parameters.is_empty() || !chart.parameters.is_bounded() ||
        initial_observation.dimension() != n || initial_observation.is_empty() ||
        !initial_observation.is_bounded() || !definitely(subset(initial_observation, chart.initial)) ||
        field.result_size() != n || !(duration > StepSizeType(0u)) ||
        (field.argument_size() != n + np && field.argument_size() != n + 1u + np)) {
        throw std::invalid_argument("Invalid SERIES interpolation observation or reference chart");
    }

    // The Taylor theorem also needs trajectories from the segment joining
    // the fixed expansion centre to each possible observed initial state.
    // The rectangular hull overapproximates all those segments. Keep the
    // full fixed-parameter domain (including its interpolation centre).
    ExactBoxType interpolation_initial = initial_observation;
    for (SizeType i = 0u; i != n; ++i) {
        const auto centre = chart.initial[i].midpoint();
        interpolation_initial[i] = hull(initial_observation[i], ExactIntervalType(centre, centre));
    }
    return try_fixed_flow_tube(bounder, field, chart, interpolation_initial);
}

IntegrationDetail::SeriesDerivatives IntegrationDetail::classical_series_centre_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    DegreeType truncation_degree) {
    using X = FloatDPBounds;
    const bool autonomous = field.argument_size() == chart.initial.dimension() + chart.parameters.dimension();
    const Vector<X> centre(midpoint(chart.initial), dp);
    const X clock(chart.time.lower_bound(), dp);
    const Vector<X> parameters(midpoint(chart.parameters), dp);
    const auto field_jet = autonomous
        ? field.differential(join(centre, parameters), truncation_degree)
        : field.differential(join(centre, clock, parameters), truncation_degree);
    return autonomous ? flow(field_jet, centre, parameters)
                      : flow(field_jet, centre, clock, parameters);
}

IntegrationDetail::SeriesDerivatives IntegrationDetail::classical_series_range_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType truncation_degree) {
    using X = FloatDPBounds;
    const bool autonomous = field.argument_size() == chart.initial.dimension() + chart.parameters.dimension();
    const Vector<X> states = cast_singleton(bound);
    const X clock = cast_singleton(chart.time, dp);
    const Vector<X> parameters = cast_singleton(chart.parameters, dp);
    const auto field_jet = autonomous
        ? field.differential(join(states, parameters), truncation_degree)
        : field.differential(join(states, clock, parameters), truncation_degree);
    return autonomous ? flow(field_jet, states, parameters)
                      : flow(field_jet, states, clock, parameters);
}

ValidatedVectorMultivariateTaylorFunctionModelDP IntegrationDetail::assemble_classical_series(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    std::optional<SeriesAssemblyEvidence>* evidence) {
    auto wide_domain = product(chart.initial, forwards_backwards_time_domain(chart.time), chart.parameters);
    auto model = assemble_series_observed(wide_domain, ranges.result_size(), evidence,
        [&](const auto& observe) { return make_taylor_function_model(wide_domain, centre, ranges, sweeper, observe); });
    wide_domain[chart.initial.dimension()] = chart.time;
    return restriction(model, wide_domain);
}

namespace {

//! \brief Use the native scaling of the existing SERIES assembly.
ExactBoxType series_reference_domain(const IntegrationDetail::SeriesFlowChart& chart) {
    return product(chart.initial, forwards_backwards_time_domain(chart.time), chart.parameters);
}

//! \brief Strip only the error of the selected reference polynomial.
//! \details Never return this proposal as a certified flow.
template<class Model>
Model series_point_reference(Model proposal) {
    for (SizeType component_index = 0u; component_index != proposal.result_size(); ++component_index) {
        proposal.model(component_index).set_error(0u);
    }
    return proposal;
}

//! \brief Deterministic coefficient lookup independent of expansion ordering.
struct SeriesIndexLess {
    bool operator()(const MultiIndex& lhs, const MultiIndex& rhs) const {
        if (lhs.size() != rhs.size()) return lhs.size() < rhs.size();
        for (SizeType axis_index = 0u; axis_index != lhs.size(); ++axis_index) {
            if (lhs[axis_index] < rhs[axis_index]) return true;
            if (rhs[axis_index] < lhs[axis_index]) return false;
        }
        return false;
    }
};

} // namespace

IntegrationDetail::SeriesCoefficientEvidence IntegrationDetail::classical_series_coefficients(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& ranges) {
    using X = FloatDPBounds;
    const auto reference_domain = series_reference_domain(chart);
    const SizeType argument_count = reference_domain.dimension();
    const auto truncation_degree = ranges.degree();
    if (centre.argument_size() != argument_count || ranges.argument_size() != argument_count ||
        centre.result_size() != ranges.result_size() || centre.degree() != truncation_degree ||
        truncation_degree == 0u) {
        throw std::invalid_argument("Incompatible classical series derivative evidence");
    }
    // Use the actual native scaling and degree selection, without choosing
    // midpoints or accumulating uniform errors.
    const auto [scaled_centre, scaled_ranges] =
        scaled_classical_series_derivatives<FloatDP>(reference_domain, centre, ranges);
    SeriesCoefficientEvidence evidence{reference_domain, {}};
    evidence.coefficients.resize(ranges.result_size());
    for (SizeType component_index = 0u; component_index != ranges.result_size(); ++component_index) {
        auto& coefficients = evidence.coefficients[component_index];
        visit_classical_series_terms<FloatDP>(scaled_centre[component_index], scaled_ranges[component_index],
            truncation_degree, [&](const auto& index, const auto& coefficient) {
                coefficients.emplace_back(MultiIndex(index), X(coefficient));
            });
    }
    return evidence;
}

IntegrationDetail::SeriesCoefficientEvidence IntegrationDetail::graded_series_coefficients(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges, DegreeType spatial_degree, DegreeType temporal_degree) {
    using X = FloatDPBounds;
    const auto reference_domain = series_reference_domain(chart);
    const auto derivatives = flow_differential(centre, ranges, spatial_degree, temporal_degree);
    const SizeType argument_count = reference_domain.dimension();
    if (derivatives.argument_size() != argument_count) {
        throw std::invalid_argument("Incompatible graded series derivative evidence");
    }
    // Use the actual native coefficient scaling, including degree zero.
    const auto scaled = scaled_graded_series_derivatives(derivatives, reference_domain);
    SeriesCoefficientEvidence evidence{reference_domain, {}};
    evidence.coefficients.resize(derivatives.result_size());
    for (SizeType component_index = 0u; component_index != derivatives.result_size(); ++component_index) {
        auto& coefficients = evidence.coefficients[component_index];
        visit_series_terms(scaled[component_index], [&](const auto& index, const auto& coefficient) {
            coefficients.emplace_back(MultiIndex(index), X(coefficient));
        });
    }
    return evidence;
}

FlowStepTaylorModelType IntegrationDetail::classical_series_reference(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& reference_ranges, const Sweeper<FloatDP>& sweeper) {
    return series_point_reference(make_taylor_function_model(
        series_reference_domain(chart), centre, reference_ranges, sweeper));
}

FlowStepTaylorModelType IntegrationDetail::graded_series_reference(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& reference_ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree) {
    return series_point_reference(make_taylor_function_model(
        flow_differential(centre, reference_ranges, spatial_degree, temporal_degree),
        series_reference_domain(chart), sweeper));
}

IntegrationDetail::ClassicalSeriesStepCandidate IntegrationDetail::prepare_classical_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType field_jet_degree, const Sweeper<FloatDP>& sweeper,
    std::optional<FloatDP> maximum_error) {
    if (mapping.result_size() != chart.initial.dimension() ||
        field_jet_degree == 0u ||
        (maximum_error && (!is_finite(*maximum_error) || *maximum_error < FloatDP(0u, dp)))) {
        throw std::invalid_argument("Invalid classical SERIES candidate configuration");
    }
    const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    auto global_bound = try_series_interpolation_bound(bounder, field, chart, chart.initial);
    auto centre = classical_series_centre_derivatives(field, chart, field_jet_degree);
    // Retain native point selection if the global bound is available.
    // Otherwise use the centre recurrence for proposal data ONLY.
    // No globally valid derivative range is asserted in the latter case.
    auto point = global_bound
        ? classical_series_reference(chart, centre,
              classical_series_range_derivatives(field, chart, *global_bound, field_jet_degree), sweeper)
        : classical_series_reference(chart, centre, centre, sweeper);
    return {duration, field, mapping, chart, field_jet_degree, maximum_error,
            std::move(centre), std::move(global_bound), std::move(point)};
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::evaluate_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain, const ExactBoxType* observed_parameters) {
    const auto observation = cast_exact_box(UpperBoxType(
        candidate.mapping.range(leaf_domain, BoundingMethod::Bernstein, 0u)));
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial))) {
        throw std::invalid_argument("Classical SERIES observation outside the reference chart");
    }
    // A cached root proof is used only for the identical observation.
    auto bound = definitely(observation == chart.initial)
        ? candidate.global_bound
        : try_series_interpolation_bound(bounder, candidate.field, chart, observation);
    if (!bound) return std::nullopt;
    const auto ranges = classical_series_range_derivatives(
        candidate.field, chart, *bound, candidate.field_jet_degree);
    const auto evidence = classical_series_coefficients(chart, candidate.centre, ranges);
    // Interpolation coefficients retain the full native parameter domain.
    auto radii = series_polynomial_error(candidate.point, evidence,
        product(observation, chart.time, observed_parameters ? *observed_parameters : chart.parameters));
    if (!radii) return std::nullopt;
    return ClassicalSeriesLeafEvidence{std::move(*bound), std::move(*radii)};
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::certify_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain) {
    auto evidence = evaluate_classical_series_leaf(bounder, candidate, leaf_domain);
    if (!evidence.has_value()) return std::nullopt;
    if (candidate.maximum_error.has_value()) {
        for (const auto& radius : evidence->radii) {
            if (radius > *candidate.maximum_error) return std::nullopt;
        }
    }
    return evidence;
}

UpperBoxType IntegrationDetail::graded_affine_series_physical_bound(
    const SeriesFlowChart& chart, const UpperBoxType& local_bound) {
    if (!chart.affine)
        throw std::invalid_argument("Physical SERIES range requires affine provenance");
    const auto& affine = *chart.affine;
    auto physical = affine_physical_state_box(
        cast_exact_box(local_bound), affine.centre, affine.linear_map, affine.factory);
    if (chart.certified_physical_bound) {
        const auto direct = cast_exact_box(*chart.certified_physical_bound);
        if (direct.dimension() != physical.dimension())
            throw std::logic_error("Incompatible certified physical SERIES tube");
        // Both boxes enclose the same interpolation trajectories.
        for (SizeType i = 0u; i != physical.dimension(); ++i) {
            physical[i] = ExactIntervalType(max(physical[i].lower_bound(), direct[i].lower_bound()),
                                            min(physical[i].upper_bound(), direct[i].upper_bound()));
        }
        if (physical.is_empty())
            throw std::logic_error("Disjoint certified physical SERIES tubes");
    }
    return UpperBoxType(physical);
}

namespace {

// Both centre and leaf evidence use the selected Procedure arithmetic.
IntegrationDetail::GradedSeriesDerivatives graded_candidate_range_derivatives(
    const Vector<ValidatedProcedure>& procedure, const IntegrationDetail::SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType spatial_degree, DegreeType temporal_degree) {
    if (!chart.affine)
        return IntegrationDetail::graded_series_range_derivatives(
            procedure, chart, bound, spatial_degree, temporal_degree);
    const auto& affine = *chart.affine;
    const auto physical_bound = IntegrationDetail::graded_affine_series_physical_bound(chart, bound);
    return IntegrationDetail::graded_affine_series_range_derivatives(
        procedure, chart, affine.centre, affine.linear_map, affine.inverse_map,
        bound, physical_bound, spatial_degree, temporal_degree);
}

} // namespace

IntegrationDetail::GradedSeriesStepCandidate IntegrationDetail::prepare_graded_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree, const Sweeper<FloatDP>& sweeper,
    bool observe_order_error) {
    if (mapping.result_size() != chart.initial.dimension() ||
        spatial_degree == 0u || temporal_degree == 0u) {
        throw std::invalid_argument("Invalid graded SERIES candidate configuration");
    }
    const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    auto global_bound = try_series_interpolation_bound(bounder, field, chart, chart.initial);
    Vector<Procedure<ValidatedNumber>> procedure(chart.affine ? chart.affine->physical_field : field);
    auto centre = chart.affine
        ? graded_affine_series_centre_derivatives(procedure, chart, chart.affine->centre,
            chart.affine->linear_map, chart.affine->inverse_map, spatial_degree, temporal_degree)
        : graded_series_centre_derivatives(procedure, chart, spatial_degree, temporal_degree);
    const auto ranges = global_bound
        ? graded_candidate_range_derivatives(procedure, chart, *global_bound, spatial_degree, temporal_degree)
        : centre;
    // The same wide model is used by the legacy forward assembly and the
    // zero-error reference. Retain the native error metric before stripping
    // it, without generating a second candidate or an independent leaf map.
    auto wide = make_taylor_function_model(
        flow_differential(centre, ranges, spatial_degree, temporal_degree),
        series_reference_domain(chart), sweeper);
    std::optional<FloatDPError> native_order_error;
    if (observe_order_error && global_bound) {
        auto forward_domain = wide.domain();
        forward_domain[chart.initial.dimension()] = chart.time;
        const auto error = restriction(wide, forward_domain).error();
        if (is_finite(error.raw())) native_order_error = error;
    }
    auto point = series_point_reference(std::move(wide));
    return {duration, field, mapping, chart, spatial_degree, temporal_degree,
            std::move(procedure), std::move(centre), std::move(global_bound), std::move(point),
            std::move(native_order_error)};
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::evaluate_graded_series_leaf(
    const BounderInterface& bounder, const GradedSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain, const ExactBoxType* observed_parameters) {
    const auto observation = carried_argument_observation(candidate.mapping, candidate.mapping.domain(), leaf_domain);
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial))) {
        throw std::invalid_argument("Graded SERIES observation outside the reference chart");
    }
    auto bound = definitely(observation == chart.initial)
        ? candidate.global_bound
        : try_series_interpolation_bound(bounder, candidate.field, chart, observation);
    if (!bound) return std::nullopt;
    const auto ranges = graded_candidate_range_derivatives(candidate.procedure, chart, *bound,
        candidate.spatial_degree, candidate.temporal_degree);
    const auto evidence = graded_series_coefficients(chart, candidate.centre, ranges,
        candidate.spatial_degree, candidate.temporal_degree);
    // Interpolation coefficients retain the full native parameter domain.
    auto radii = series_polynomial_error(candidate.point, evidence,
        product(observation, chart.time, observed_parameters ? *observed_parameters : chart.parameters));
    if (!radii) return std::nullopt;
    return ClassicalSeriesLeafEvidence{std::move(*bound), std::move(*radii)};
}

std::optional<std::vector<FloatDP>> IntegrationDetail::series_polynomial_error(
    const FlowStepTaylorModelType& point, const SeriesCoefficientEvidence& evidence,
    const ExactBoxType& observation) {
    using X = FloatDPBounds;
    const auto& reference_domain = evidence.reference_domain;
    if (!definitely(point.domain() == reference_domain) ||
        point.result_size() != evidence.coefficients.size() ||
        observation.dimension() != reference_domain.dimension() ||
        definitely(observation.is_empty()) || !definitely(subset(observation, reference_domain))) {
        throw std::invalid_argument("Series polynomial evidence uses an incompatible observation or reference");
    }
    const FloatDP zero_value(0u, dp);
    std::vector<FloatDP> magnitudes;
    magnitudes.reserve(observation.dimension());
    for (SizeType axis_index = 0u; axis_index != observation.dimension(); ++axis_index) {
        const X normalized = unscale(cast_singleton(observation[axis_index]), reference_domain[axis_index]);
        if (!is_finite(normalized.lower_raw()) || !is_finite(normalized.upper_raw())) {
            return std::nullopt;
        }
        // Membership in the exact reference domain independently proves
        // |normalized coordinate| <= 1, even if outward rounding exceeds it.
        magnitudes.push_back(min(FloatDP(1u, dp), abs(normalized).upper_raw()));
    }
    std::vector<FloatDP> radii;
    radii.reserve(point.result_size());
    for (SizeType component_index = 0u; component_index != point.result_size(); ++component_index) {
        const auto& model = point.model(component_index);
        if (model.error().raw() != zero_value) {
            throw std::invalid_argument("Series polynomial evidence requires a zero-error point reference");
        }
        // Merge the supports; absence is a zero coefficient, not missing
        // uncertainty. In particular swept terms remain in the difference.
        std::map<MultiIndex, X, SeriesIndexLess> differences;
        for (const auto& entry : evidence.coefficients[component_index]) {
            if (entry.first.size() != observation.dimension()) {
                throw std::invalid_argument("Invalid series evidence coefficient index");
            }
            const auto inserted = differences.emplace(entry.first, entry.second);
            if (!inserted.second) {
                throw std::invalid_argument("Duplicate series evidence coefficient index");
            }
        }
        for (const auto& term : model.expansion()) {
            const MultiIndex coefficient_index(term.index());
            const X coefficient(term.coefficient());
            const auto found = differences.find(coefficient_index);
            if (found == differences.end()) {
                differences.emplace(coefficient_index, -coefficient);
            } else {
                found->second = found->second - coefficient;
            }
        }
        FloatDP radius(0u, dp);
        for (const auto& entry : differences) {
            const auto& coefficient = entry.second;
            if (!is_finite(coefficient.lower_raw()) || !is_finite(coefficient.upper_raw())) {
                return std::nullopt;
            }
            FloatDP term_bound = abs(coefficient).upper_raw();
            for (SizeType axis_index = 0u; axis_index != observation.dimension(); ++axis_index) {
                for (DegreeType exponent_index = 0u; exponent_index != entry.first[axis_index]; ++exponent_index) {
                    term_bound = mul(up, term_bound, magnitudes[axis_index]);
                }
            }
            radius = add(up, radius, term_bound);
            if (!is_finite(radius)) return std::nullopt;
        }
        radii.push_back(radius);
    }
    return radii;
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
    const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
    const auto ranges = IntegrationDetail::classical_series_range_derivatives(f, chart, bndbx, deg);
    return IntegrationDetail::assemble_classical_series(chart, cdphi, ranges, swp);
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
    const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
    const auto centre = IntegrationDetail::classical_series_centre_derivatives(f, chart, deg);
    const auto ranges = IntegrationDetail::classical_series_range_derivatives(f, chart, bndbx, deg);
    return IntegrationDetail::assemble_classical_series(chart, centre, ranges, swp);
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

namespace {

//! \brief One global Picard update and its validated arithmetic defect.
//! \details defect encloses x + integral f(P_k) - P_{k+1}.
using PicardUpdateEvidence = IntegrationDetail::TypedPicardUpdateEvidence<FlowStepTaylorModelType>;
using TaylorPicardStepCandidate = IntegrationDetail::TypedTaylorPicardStepCandidate<FlowStepTaylorModelType>;
using GradedPicardStepCandidate = IntegrationDetail::TypedGradedPicardStepCandidate<FlowStepTaylorModelType>;

//! \brief A certified solution box and finite Picard induction radii.
using TaylorPicardLeafEvidence = IntegrationDetail::TypedTaylorPicardLeafEvidence<FlowStepTaylorModelType>;

//! \brief Borrow the concrete representation directly from its owning patch.
//! \details Accept the common patch base, not FlowStepModelType: converting
//! a carried patch to that derived wrapper creates a temporary owner.
template<class Model>
const Model& native_picard_model(const ValidatedVectorMultivariateFunctionPatch& model) {
    const auto* native = dynamic_cast<const Model*>(model.raw_pointer());
    if (native == nullptr)
        throw std::invalid_argument("Taylor Picard proposal requires the selected native Taylor representation");
    return *native;
}

//! \brief Do not return a borrowed model from a temporary patch wrapper.
template<class Model>
const Model& native_picard_model(const ValidatedVectorMultivariateFunctionPatch&&) = delete;

//! \brief Reject inconsistent arithmetic before generating a native proposal.
//! \details The model's actual bit count, not the erased factory's identity,
//! defines the arithmetic. The MP limit is shared by order selection and
//! common acceptance; no legacy DP tolerance is substituted.
template<class Model>
void check_picard_precision(const ValidatedVectorMultivariateFunctionPatch& mapping,
    const ValidatedVectorMultivariateFunctionPatch& projection,
    const std::optional<IntegrationDetail::PicardRaw<Model>>& limit = std::nullopt) {
    const auto precision = native_picard_model<Model>(mapping).precision();
    if (native_picard_model<Model>(projection).precision() != precision)
        throw std::invalid_argument("Picard factory and carried model have different native precision");
    if (limit && (limit->precision() != precision || !is_finite(*limit) ||
                  !(*limit > IntegrationDetail::PicardRaw<Model>(0u, precision))))
        throw std::invalid_argument("Picard tolerance must be positive, finite and match native precision");
}

// The native Picard integral has state arguments followed by the
// optional physical clock and the complete fixed parameter domain.
Range picard_argument_suffix(const ValidatedVectorMultivariateFunction& field,
                             const IntegrationDetail::SeriesFlowChart& chart) {
    const SizeType n = chart.initial.dimension(), np = chart.parameters.dimension();
    return range(field.argument_size() == n + np ? n + 1u : n, n + 1u + np);
}

bool valid_picard_chart(const ValidatedVectorMultivariateFunction& field,
                        const IntegrationDetail::SeriesFlowChart& chart) {
    const SizeType n = chart.initial.dimension(), np = chart.parameters.dimension();
    return field.result_size() == n &&
        (field.argument_size() == n + np || field.argument_size() == n + 1u + np);
}

std::optional<UpperBoxType> try_native_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation) {
    if (chart.supplied_bound) return try_fixed_flow_tube(bounder, field, chart, observation);
    const StepSizeType start(chart.time.lower_bound());
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - start;
    return bounder.try_compute_fixed(field, observation, start, chart.parameters,
        field.argument_size() == chart.initial.dimension() + 1u + chart.parameters.dimension(), duration);
}

template<class Model = FlowStepTaylorModelType>
IntegrationDetail::TypedTaylorPicardStepCandidate<Model> prepare_taylor_picard_candidate(
    const TaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping,
    const IntegrationDetail::SeriesFlowChart& chart,
    const std::optional<IntegrationDetail::PicardRaw<Model>>& limit = std::nullopt) {
    const SizeType n = chart.initial.dimension();
    const auto h = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    const auto start = StepSizeType(chart.time.lower_bound());
    auto global_bound = try_native_solution_bound(solver.bounder(), field, chart, chart.initial);
    const auto wide_domain = product(chart.initial, ExactIntervalType(start - h, start + h), chart.parameters);
    const auto& factory = solver.function_factory();
    const FlowStepModelType phi0 = factory.create_projection(wide_domain, range(0u, n));
    const FlowStepModelType ta = factory.create_projection(wide_domain, picard_argument_suffix(field, chart));
    check_picard_precision<Model>(mapping, phi0, limit);
    // An uncertified seed is proposal data only, not a solution enclosure.
    const UpperBoxType seed = chart.supplied_bound ? *chart.supplied_bound
        : (global_bound ? *global_bound : UpperBoxType(chart.initial));
    FlowStepModelType phi = factory.create_constants(wide_domain, cast_singleton(seed));
    auto point = series_point_reference(native_picard_model<Model>(phi));
    std::vector<IntegrationDetail::TypedPicardUpdateEvidence<Model>> updates;
    updates.reserve(solver.maximum_temporal_order());
    for (DegreeType k = 0u; k != solver.maximum_temporal_order(); ++k) {
        // Preserve the original native selection metric on the symmetric
        // chart. An uncertified seed cannot justify early termination.
        const bool stop_after_update = global_bound && [&]() {
            if constexpr (std::is_same_v<Model, FlowStepTaylorModelType>) {
                return taylor_picard_stop_after_update(phi, k,
                    solver.minimum_temporal_order(), solver.step_maximum_error());
            } else {
                const auto& native = native_picard_model<Model>(phi);
                const auto tolerance = limit ? *limit :
                    IntegrationDetail::PicardRaw<Model>(solver.step_maximum_error(), native.precision());
                if (k < solver.minimum_temporal_order()) return false;
                for (SizeType i = 0u; i != native.result_size(); ++i)
                    if (!(native.model(i).error().raw() < tolerance)) return false;
                return true;
            }
        }();
        // Original global validated recurrence, factory and sweeper.
        FlowStepModelType fphi = compose(field, join(phi, ta));
        phi = antiderivative(fphi, n) + phi0;
        auto next = series_point_reference(native_picard_model<Model>(phi));
        // Retain arithmetic and swept terms in the point-update difference.
        const auto point_field = ta.result_size() == 0u ? compose(field, point)
            : compose(field, join(point, native_picard_model<Model>(ta)));
        const auto point_update = antiderivative(point_field, n) + native_picard_model<Model>(phi0);
        auto defect = point_update - next;
        updates.push_back({std::move(point), std::move(defect)});
        point = std::move(next);
        if (stop_after_update) break;
    }
    std::optional<std::vector<IntegrationDetail::PicardRaw<Model>>> global_errors;
    if (global_bound) {
        std::vector<IntegrationDetail::PicardRaw<Model>> errors;
        errors.reserve(n);
        bool finite = true;
        for (SizeType i = 0u; i != n; ++i) {
            const auto radius = native_picard_model<Model>(phi).model(i).error().raw();
            if (!is_finite(radius)) finite = false;
            errors.push_back(radius);
        }
        if (finite) global_errors = std::move(errors);
    }
    return {h, field, mapping, chart, std::move(global_bound),
        std::move(updates), std::move(point), std::move(global_errors)};
}

//! \brief One native Picard integral error propagation on a forward slab.
//! \details The Jacobian covers both the input point and every admissible
//! solution (or trial function) value. This bounds the integral difference,
//! not a differential residual or a Gronwall correction.
template<class Model>
std::optional<std::vector<IntegrationDetail::PicardRaw<Model>>> picard_propagate(
    const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::TypedPicardUpdateEvidence<Model>& update,
    const ExactBoxType& tube, const typename Model::RangeType& solution_box,
    const IntegrationDetail::PicardRaw<Model>& H,
    const std::vector<IntegrationDetail::PicardRaw<Model>>& errors,
    const typename Model::RangeType* native_parameters = nullptr) {
    using Raw = IntegrationDetail::PicardRaw<Model>;
    using RangeBox = typename Model::RangeType;
    using Bounds = typename Model::ValidatedNumericType;
    const auto precision = update.previous.precision();
    const SizeType n = errors.size();
    const RangeBox point_range(update.previous.range(tube, BoundingMethod::Bernstein, 0u));
    ARIADNE_PRECONDITION(solution_box.dimension() == n && point_range.dimension() == n);
    // Assemble the Jacobian arguments at the selected precision. The generic
    // box hull currently allocates its result at the default precision before
    // assigning the intervals, which can invalidate its UniformArray metadata.
    // Reuse the scalar hull and avoid that intermediate box altogether.
    Vector<Bounds> jacobian_state(n, precision);
    // An upper interval can certify emptiness, but its one-sided predicate
    // cannot certify non-emptiness. Check the represented outer rectangle
    // using its exact stored endpoints; singleton coordinates are admissible.
    for (SizeType i = 0u; i != n; ++i) {
        const auto component = hull(solution_box[i], point_range[i]);
        const auto lower = component.lower_bound().raw();
        const auto upper = component.upper_bound().raw();
        if (!is_finite(lower) || !is_finite(upper) || !(lower <= upper))
            return std::nullopt;
        ARIADNE_PRECONDITION(lower.precision() == precision && upper.precision() == precision);
        jacobian_state.set(i, cast_singleton(component));
    }
    // Keep the entire Jacobian evaluation in the model's arithmetic.
    // The exact time/parameter chart is embedded outward at that precision.
    const SizeType suffix_begin = field.argument_size() == tube.dimension() ? n : n + 1u;
    // The suffix is already an exact DP chart. Its DP upper-box view
    // represents the same endpoints; the supported upper-box conversion
    // then embeds those bounds outward at the actual model precision.
    // In particular, never convert the native Jacobian state hull to DP.
    auto suffix = cast_singleton(RangeBox(
        UpperBoxType(ExactBoxType(tube[range(suffix_begin, tube.dimension())])), precision));
    if (native_parameters != nullptr) {
        const SizeType offset = suffix_begin == n ? 1u : 0u;
        if (suffix.size() != offset + native_parameters->dimension())
            throw std::logic_error("Incompatible native Picard parameter evidence");
        for (SizeType j = 0u; j != native_parameters->dimension(); ++j)
            suffix.set(offset + j, cast_singleton((*native_parameters)[j]));
    }
    const auto values = suffix.size() == 0u ? jacobian_state : join(jacobian_state, suffix);
    const auto jacobian = field.differential(values, 1u);
    const auto defects = update.defect.range(tube, BoundingMethod::Bernstein, 0u);
    std::vector<Raw> next(n, Raw(0u, precision));
    for (SizeType i = 0u; i != n; ++i) {
        Raw composition_error(0u, precision);
        for (SizeType j = 0u; j != n; ++j) {
            const auto derivative_bound = mag(jacobian[i].gradient()[j]).raw();
            if (!is_finite(derivative_bound)) return std::nullopt;
            composition_error = add(up, composition_error, mul(up, derivative_bound, errors[j]));
        }
        next[i] = add(up, mag(defects[i]).raw(), mul(up, H, composition_error));
        if (!is_finite(next[i])) return std::nullopt;
    }
    return next;
}

//! \brief Finite Picard enclosure propagation on one observed state image.
//! \details Given a certified solution box B, inductively bound the error
//! of the SAME global iterates: e_{k+1,i} <= d_{k,i} + h sum_j L_{k,ij} e_{k,j}.
//! L bounds the Jacobian on the hull of B and P_k's observed range.
//! No contraction assumption, residual theorem or local flow recurrence.
template<class Model>
std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<Model>> evaluate_taylor_picard_observation(
    const BounderInterface& bounder,
    const IntegrationDetail::TypedTaylorPicardStepCandidate<Model>& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters,
    const typename Model::RangeType* native_parameters = nullptr) {
    using namespace IntegrationDetail;
    using Raw = PicardRaw<Model>;
    using RangeBox = typename Model::RangeType;
    using Bounds = typename Model::ValidatedNumericType;
    const auto precision = candidate.point.precision();
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Picard observation outside the reference chart");
    auto bound = definitely(observation == chart.initial) ? candidate.global_bound
        : try_native_solution_bound(bounder, candidate.field, chart, observation);
    if (!bound) bound = candidate.global_bound;
    if (!bound || candidate.updates.empty()) return std::nullopt;
    const auto exact_bound = cast_exact_box(*bound);
    if (exact_bound.is_empty() || !exact_bound.is_bounded() ||
        !definitely(subset(observation, exact_bound))) return std::nullopt;
    const auto tube = product(observation, chart.time,
        observed_parameters ? *observed_parameters : chart.parameters);
    const SizeType n = chart.initial.dimension();
    const Raw H = Bounds(candidate.duration, precision).upper_raw();
    const Raw zero(0u, precision);
    if (!(H > zero) || !is_finite(H)) return std::nullopt;
    // The existing existence proof is still supplied by the common DP
    // bounder. Embed it outward, without narrowing any native model range.
    const RangeBox native_bound(*bound, precision);
    const RangeBox initial_point(candidate.updates.front().previous.range(tube, BoundingMethod::Bernstein, 0u));
    std::vector<Raw> errors(n, zero);
    for (SizeType i = 0u; i != n; ++i) {
        errors[i] = mag(native_bound[i] - initial_point[i]).raw();
        if (!is_finite(errors[i])) return std::nullopt;
    }
    for (const auto& update : candidate.updates) {
        auto next = picard_propagate(candidate.field, update, tube, native_bound, H, errors, native_parameters);
        if (!next) return std::nullopt;
        errors = std::move(*next);
    }
    if (candidate.global_errors) {
        for (SizeType i = 0u; i != n; ++i)
            errors[i] = min(errors[i], (*candidate.global_errors)[i]);
    }
    return TypedTaylorPicardLeafEvidence<Model>{native_bound, std::move(errors)};
}

std::optional<TaylorPicardLeafEvidence> evaluate_taylor_picard_leaf(
    const BounderInterface& bounder, const TaylorPicardStepCandidate& candidate,
    const ExactBoxType& leaf, const ExactBoxType* observed_parameters) {
    const auto observation = IntegrationDetail::carried_argument_observation(
        candidate.mapping, candidate.mapping.domain(), leaf);
    return evaluate_taylor_picard_observation(bounder, candidate, observation, observed_parameters);
}

//! \brief Graded Picard's global validation point and subsequent updates.
//! \details The initial state box is only a proposal seed, as in the
//! ordinary adaptive native entry point. The validation point is selected
//! after the configured graded iterations; its native radii are a trial
//! tube, not a proof of existence. All subsequent points remain global.
//! \brief Validated integral of the fixed point, retaining swept monomials.
//! \details This auxiliary evaluation does not select coefficients of the
//! native graded candidate. Its remainder includes its own arithmetic.
template<class Model>
Model graded_picard_point_update(
    const ValidatedVectorMultivariateFunction& field, Model point,
    Model identity, Model suffix) {
    using Raw = IntegrationDetail::PicardRaw<Model>;
    const Sweeper<Raw> unswept = TrivialSweeper<Raw>(point.precision());
    point.set_properties(unswept);
    identity.set_properties(unswept);
    suffix.set_properties(unswept);
    const auto point_field = suffix.result_size() == 0u ? compose(field, point)
        : compose(field, join(point, suffix));
    return antiderivative(point_field, point.result_size()) + identity;
}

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
    const UpperBoxType seed = chart.supplied_bound ? *chart.supplied_bound : UpperBoxType(chart.initial);
    FlowStepModelType phi = factory.create_constants(wide_domain, cast_singleton(seed));
    const auto update = [&](const char* field_phase, const char* model_phase, SizeType iteration) {
        auto fphi = compose(field, join(phi, ta));
        if (field_phase != nullptr)
            graded_picard_diagnostic(diagnostics, field_phase, iteration, fphi);
        phi = antiderivative(fphi, n) + phi0;
        graded_picard_diagnostic(diagnostics, model_phase, iteration, phi);
    };
    if (diagnostics)
        graded_picard_diagnostic(true, "initial_fphi", 0u, compose(field, join(phi0, ta)));
    for (DegreeType k = 0u; k != solver.order(); ++k)
        update(nullptr, "picard", SizeType(k) + 1u);

    auto point = series_point_reference(native_picard_model<Model>(phi));
    std::vector<IntegrationDetail::PicardRaw<Model>> trial_radii;
    trial_radii.reserve(n);
    for (SizeType i = 0u; i != n; ++i)
        trial_radii.push_back(native_picard_model<Model>(phi).model(i).error().raw());

    using Raw = IntegrationDetail::PicardRaw<Model>;
    const Sweeper<Raw> unswept = TrivialSweeper<Raw>(point.precision());
    auto integral = graded_picard_point_update(field, point, native_picard_model<Model>(phi0), native_picard_model<Model>(ta));
    auto reference = point;
    reference.set_properties(unswept);
    IntegrationDetail::TypedPicardUpdateEvidence<Model> inclusion{point, integral - reference};
    std::vector<IntegrationDetail::TypedPicardUpdateEvidence<Model>> updates;
    const auto retain_update = [&](const char* field_phase, const char* model_phase, SizeType iteration) {
        update(field_phase, model_phase, iteration);
        auto next = series_point_reference(native_picard_model<Model>(phi));
        auto next_reference = next;
        next_reference.set_properties(unswept);
        updates.push_back({std::move(point), integral - next_reference});
        point = std::move(next);
    };
    // Mandatory native validation update. Its proof is deferred to the
    // observed domain, not inferred from global scalar error comparison.
    retain_update("validation_fphi", "validation_phi", 1u);
    auto errors = phi.errors();
    // Preserve the native global refinement selection, including its
    // mandatory first update and zero (unlimited) iteration cap.
    std::optional<MultiplePrecision> mp_precision;
    if constexpr (std::is_same_v<Model, ValidatedVectorMultivariateTaylorFunctionModelMP>)
        mp_precision = point.precision();
    SizeType iteration = 1u;
    for (;; ++iteration) {
        integral = graded_picard_point_update(field, point, native_picard_model<Model>(phi0), native_picard_model<Model>(ta));
        retain_update("refinement_fphi", "refinement_phi", iteration);
        const auto new_errors = phi.errors();
        if (solver.maximum_error_refinement_iterations() != 0u &&
            iteration >= solver.maximum_error_refinement_iterations()) break;
        if (!graded_picard_has_improved(errors, new_errors,
                solver.error_refinement_minimum_improvement_percentage(), mp_precision)) break;
        errors = new_errors;
    }
    graded_picard_diagnostic(diagnostics, "final", iteration, phi);
    return {h, field, mapping, chart, std::move(inclusion), std::move(trial_radii),
            std::move(updates), std::move(point)};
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
    using RangeBox = typename Model::RangeType;
    using Bounds = typename Model::ValidatedNumericType;
    using RangeInterval = typename RangeBox::IntervalType;
    const auto precision = candidate.point.precision();
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Graded Picard observation outside the reference chart");
    const auto tube = product(observation, chart.time,
        observed_parameters ? *observed_parameters : chart.parameters);
    const Raw H = Bounds(candidate.duration, precision).upper_raw();
    const Raw zero(0u, precision);
    if (!(H > zero) || !is_finite(H) || candidate.updates.empty()) return std::nullopt;
    RangeBox solution_box(candidate.inclusion.previous.range(tube, BoundingMethod::Bernstein, 0u));
    const RangeBox native_initial = native_states != nullptr
        ? *native_states : RangeBox(UpperBoxType(observation), precision);
    if (solution_box.dimension() != observation.dimension() ||
        solution_box.dimension() != candidate.trial_radii.size() ||
        (chart.supplied_bound && chart.supplied_bound->dimension() != solution_box.dimension()))
        return std::nullopt;
    for (SizeType i = 0u; i != solution_box.dimension(); ++i) {
        const auto radius = candidate.trial_radii[i];
        if (radius.precision() != precision || !is_finite(radius) || radius < zero)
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
        // The transitional supplied DP envelope is a hard boundary, not
        // an outward-rounded proposal. Compare exact represented endpoints
        // directly, without narrowing the native tube or widening the limit.
        // P3 will migrate the supplied enclosure itself to native precision.
        if (chart.supplied_bound) {
            if (!((*chart.supplied_bound)[i].lower_bound().raw() <= lower &&
                  upper <= (*chart.supplied_bound)[i].upper_bound().raw()))
                return std::nullopt;
        }
    }
    auto errors = picard_propagate(candidate.field, candidate.inclusion, tube,
        solution_box, H, candidate.trial_radii, native_parameters);
    if (!errors) return std::nullopt;
    for (SizeType i = 0u; i != errors->size(); ++i)
        if ((*errors)[i] > candidate.trial_radii[i]) return std::nullopt;

    // The invariant tube now encloses the true solution. Its image under
    // the integral operator gives the (possibly tighter) starting errors.
    for (SizeType k = 0u; k != candidate.updates.size(); ++k) {
        auto next = picard_propagate(candidate.field, candidate.updates[k], tube,
            solution_box, H, *errors, native_parameters);
        if (!next) return std::nullopt;
        if (k == 0u) {
            for (SizeType i = 0u; i != next->size(); ++i)
                if ((*next)[i] > candidate.trial_radii[i]) return std::nullopt;
        }
        errors = std::move(next);
    }
    return TypedTaylorPicardLeafEvidence<Model>{std::move(solution_box), std::move(*errors)};
}

std::optional<TaylorPicardLeafEvidence> evaluate_graded_picard_leaf(
    const GradedPicardStepCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters) {
    const auto observation = IntegrationDetail::carried_argument_observation(
        candidate.mapping, candidate.mapping.domain(), leaf);
    return evaluate_graded_picard_observation(candidate, observation, observed_parameters);
}

//! \brief Native self-bounding proposal domain, independent of proof acceptance.
ExactBoxType self_bounding_series_proposal_domain(const IntegrationDetail::SeriesFlowChart& chart) {
    const auto h = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    const auto start = StepSizeType(chart.time.lower_bound());
    const auto widened = cast_exact_box(chart.initial + (cast_singleton(chart.initial) - chart.initial.midpoint()));
    return product(widened, ExactIntervalType(start, start + h + hlf(h)), chart.parameters);
}

//! \brief One global centre-series bound proposal, not a validated flow.
FlowStepTaylorModelType self_bounding_series_proposal(
    const IntegrationDetail::SeriesFlowChart& chart, const IntegrationDetail::SeriesDerivatives& centre,
    const Sweeper<FloatDP>& sweeper) {
    return make_taylor_function_model(self_bounding_series_proposal_domain(chart), centre, centre, sweeper);
}

//! \brief Immutable self-bounding candidate and its separate bound proposal.
struct SelfBoundingSeriesCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    DegreeType degree;
    IntegrationDetail::SeriesDerivatives centre;
    FlowStepTaylorModelType proposal;
    FlowStepTaylorModelType point;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief The native inclusion test on the full interpolation region.
//! \details A range jet on a proposed box is conditional evidence until
//! self-inclusion is established. The hull with the fixed expansion centre
//! is essential: a leaf-only existence test would not justify the Taylor
//! remainder along the spatial interpolation segments.
std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> evaluate_self_bounding_series_leaf(
    const SelfBoundingSeriesCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters) {
    using namespace IntegrationDetail;
    const auto& chart = candidate.reference_chart;
    const auto observation = carried_argument_observation(candidate.mapping, candidate.mapping.domain(), leaf);
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Self-bounding SERIES observation outside reference chart");
    auto interpolation = observation;
    for (SizeType i = 0u; i != interpolation.dimension(); ++i) {
        const auto centre = chart.initial[i].midpoint();
        interpolation[i] = hull(interpolation[i], ExactIntervalType(centre, centre));
    }
    // Keep the entire reference parameter box in the self-inclusion
    // proof, including all interpolation segments from its midpoint.
    // A narrower correlated observation is used only for the final error.
    if (observed_parameters && !definitely(subset(*observed_parameters, chart.parameters)))
        throw std::invalid_argument("Self-bounding SERIES parameters outside reference chart");
    const SeriesFlowChart observed_chart{interpolation, chart.time, chart.parameters};
    const auto proposal_domain = self_bounding_series_proposal_domain(observed_chart);
    if (!definitely(subset(proposal_domain, candidate.proposal.domain()))) return std::nullopt;
    // Observe the SAME widened centre-series proposal; no new recurrence,
    // local integration, external bounder, or adaptive call is involved.
    const UpperBoxType bound(definitely(interpolation == chart.initial)
        ? candidate.proposal.range()
        : candidate.proposal.range(proposal_domain, BoundingMethod::Bernstein, 0u));
    const auto exact_bound = cast_exact_box(bound);
    if (exact_bound.is_empty() || !exact_bound.is_bounded() ||
        !definitely(subset(interpolation, exact_bound))) return std::nullopt;

    const auto ranges = classical_series_range_derivatives(candidate.field, chart, bound, candidate.degree);
    const auto coefficients = classical_series_coefficients(chart, candidate.centre, ranges);
    const auto interpolation_tube = product(interpolation, chart.time, chart.parameters);
    const auto inclusion_radii = series_polynomial_error(candidate.point, coefficients, interpolation_tube);
    if (!inclusion_radii) return std::nullopt;
    // Form only a range enclosure of the conditional Taylor series, not
    // a local flow patch. The original refines(range, proposed_box)
    // obligation must hold before any error certificate is returned.
    UpperBoxType enclosure(candidate.point.range(interpolation_tube, BoundingMethod::Bernstein, 0u));
    for (SizeType i = 0u; i != enclosure.dimension(); ++i) {
        const auto& radius = (*inclusion_radii)[i];
        enclosure[i] = enclosure[i] + UpperIntervalType(-radius, radius);
    }
    if (!refines(enclosure, bound)) return std::nullopt;
    // A caller's prescribed tube is an additional acceptance constraint,
    // never a substitute for the native existence certificate.
    if (chart.supplied_bound &&
        !definitely(subset(cast_exact_box(enclosure), cast_exact_box(*chart.supplied_bound))))
        return std::nullopt;
    // Only now is the range jet certified for this interpolation region.
    // The local accuracy certificate needs only the actual leaf image.
    auto radii = series_polynomial_error(candidate.point, coefficients,
        product(observation, chart.time, observed_parameters ? *observed_parameters : chart.parameters));
    if (!radii) return std::nullopt;
    return ClassicalSeriesLeafEvidence{bound, std::move(*radii)};
}

//! \brief Gronwall trial with its own flow-bound and residual evidence.
struct GradedGronwallStepCandidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunction field;
    ValidatedVectorMultivariateFunctionPatch mapping;
    IntegrationDetail::SeriesFlowChart reference_chart;
    GradedGronwallEvidence evidence;
    std::optional<UpperBoxType> global_bound;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

//! \brief A complete proposal uses exactly one native numerical theorem.
//! \details The common driver sees neither the proof tag nor the fallback.
struct GradedGronwallOrSeriesCandidate {
    std::variant<GradedGronwallStepCandidate, IntegrationDetail::GradedSeriesStepCandidate> native;
    const StepSizeType& time_step() const {
        return std::visit([](const auto& value) -> const StepSizeType& { return value.time_step(); }, native);
    }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const {
        return std::visit([](const auto& value) -> const ValidatedVectorMultivariateFunctionPatch& {
            return value.splitting_map();
        }, native);
    }
};

template<class NativeCandidate>
const auto& ordinary_native_point(const NativeCandidate& candidate) {
    return candidate.point;
}

const FlowStepTaylorModelType& ordinary_native_point(const GradedGronwallOrSeriesCandidate& candidate) {
    return std::visit([](const auto& value) -> const FlowStepTaylorModelType& {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>, GradedGronwallStepCandidate>)
            return value.evidence.point;
        else
            return value.point;
    }, candidate.native);
}

//! \brief Native Gronwall solution bound and its componentwise correction.
struct GradedGronwallLeafEvidence {
    UpperBoxType solution_bound;
    std::vector<FloatDP> radii;
};

//! \brief One selected correction proof, kept distinct until assembly.
struct GradedGronwallOrSeriesLeafEvidence {
    std::variant<GradedGronwallLeafEvidence, IntegrationDetail::ClassicalSeriesLeafEvidence> native;
    const std::vector<FloatDP>& radii() const {
        return std::visit([](const auto& value) -> const std::vector<FloatDP>& { return value.radii; }, native);
    }
};

template<class Evidence>
const auto& ordinary_native_radii(const Evidence& proof) { return proof.radii; }

const std::vector<FloatDP>& ordinary_native_radii(const GradedGronwallOrSeriesLeafEvidence& proof) {
    return proof.radii();
}

//! \brief Shared ordinary additive composition and complete local error budget.
//! \details The numerical recurrence and leaf proof remain native to each
//! method; this adapter knows only the fixed point and additive evidence.
template<class NativeCandidate, class LeafEvidence = IntegrationDetail::ClassicalSeriesLeafEvidence,
         class Raw = FloatDP, class PrepareNative, class EvaluateNative>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_ordinary_additive_producer(
    const std::type_identity_t<std::optional<Raw>>& limit,
    PrepareNative prepare_native, EvaluateNative evaluate_native, SizeType candidate_count = 1u,
    bool strict_maximum_error = false, bool extended_chart = false,
    const ValidatedFunctionPatchFactory* native_factory = nullptr) {
    using namespace IntegrationDetail;
    using Model = std::decay_t<decltype(ordinary_native_point(std::declval<const NativeCandidate&>()))>;
    using Maps = TypedNativeParameterAdditiveMaps<Model>;
    using Composition = TypedNativeParameterAdditiveComposition<Model>;
    using Envelope = TypedNativeParameterErrorEnvelope<Raw>;
    using Proof = NativeParameterErrorProof<LeafEvidence, Raw>;
    using Feedback = TypedNativeProposalFeedback<Raw>;
    static_assert(std::is_same_v<Raw, RawFloat<typename Model::PrecisionType>>);
    struct SeriesCandidate {
        NativeCandidate native;
        Maps local;
        Maps carried;
        std::shared_ptr<const Composition> interval_composition;
        StepSizeType initial_time;
        SizeType time_index;
        bool explicit_time;
        ExactBoxType parameters;
        StepSizeType time_offset;
        ExactBoxType native_parameters;
        ExactBoxType carried_parameters;
        std::optional<ValidatedVectorMultivariateFunctionPatch> conditioning;
        std::shared_ptr<const SymbolicTaylorState> symbolic;
        bool native_explicit_time;
        const StepSizeType& time_step() const { return native.time_step(); }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return native.splitting_map(); }
    };
    auto generate = [prepare_native, extended_chart, native_factory](const FixedNumericalRequest& request, SizeType proposal_index,
                      const std::optional<Feedback>& previous) mutable -> std::optional<SeriesCandidate> {
        const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
        if (field == nullptr || (!extended_chart && (request.has_explicit_time() || request.has_bounding_box() ||
            request.constant_parameter_domain().dimension() != 0u))) {
            throw std::invalid_argument("Unsupported additive numerical producer chart or supplied bound");
        }
        const auto& native_parameters = request.constant_parameter_domain();
        const auto parameters = request.carried_parameter_domain();
        if constexpr (!std::is_same_v<Raw, FloatDP>) {
            // These completion policies still consume DP fresh evidence.
            // Do not silently run a DP policy on an MP producer.
            if (request.symbolic_state() || request.affine_context())
                throw std::invalid_argument("Native MP additive producer requires ordinary interval continuation");
        }
        const auto mapping = [&]() {
            if (!request.has_initial_mapping() && request.factory_projection() == nullptr) {
                // A supplied native factory is usable at either precision.
                // Existing DP callers omit it and retain their original
                // projection; MP must never fall back to a DP projection.
                if (native_factory != nullptr)
                    return native_factory->create_projection(product(request.initial(), parameters),
                        range(0u, request.initial().dimension()));
                if constexpr (!std::is_same_v<Raw, FloatDP>)
                    throw std::logic_error("Missing native projection factory");
            }
            return native_initial_mapping(request);
        }();
        const auto initial = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                return native_initial_domain(request, mapping);
            } else {
                const auto& concrete = native_picard_model<Model>(mapping);
                if (!request.has_initial_mapping()) {
                    // A fresh factory projection has exact original coordinates.
                    if (!definitely(concrete.domain() == product(request.initial(), parameters)) ||
                        concrete.result_size() != request.initial().dimension())
                        throw std::invalid_argument("Invalid native projection chart");
                    for (SizeType i = 0u; i != concrete.result_size(); ++i)
                        if (concrete.model(i).error().raw() != Raw(0u, concrete.precision()))
                            throw std::invalid_argument("Inexact native factory projection");
                    return request.initial();
                }
                return hull(outward_function_chart(concrete.range(), concrete.precision()),
                    outward_function_chart(carried_argument_range(concrete, concrete.domain(), concrete.domain()),
                        concrete.precision()));
            }
        }();
        const StepSizeType native_start = request.has_explicit_time() ? request.initial_time() : StepSizeType(0u);
        const StepSizeType native_end = native_start + request.time_step();
        const SeriesFlowChart reference_chart{initial, ExactIntervalType(native_start, native_end), native_parameters,
            request.has_bounding_box() ? std::optional<UpperBoxType>(request.bounding_box()) : std::nullopt,
            request.affine_context(), request.certified_physical_bound(initial)};
        try {
            auto native = prepare_native(*field, mapping, reference_chart, proposal_index, previous);
            if (!native) return std::nullopt;
            const SizeType time_index = initial.dimension();
            // The immutable point lives on the symmetric reference chart.
            // Account for native forward restriction and endpoint arithmetic
            // before measuring the local budget, independently of composition.
            const auto& point = ordinary_native_point(*native);
            auto forward_domain = point.domain();
            forward_domain[time_index] = reference_chart.time;
            auto forward_point = restriction(point, forward_domain);
            Maps local{{forward_point},
                partial_evaluate(forward_point, time_index, native_end)};
            const auto composition = request.has_initial_mapping() && !request.symbolic_state()
                ? std::make_shared<const Composition>(Composition{
                    {native_additive_branch(point, mapping, parameters, time_index, reference_chart.time, request.conditioning())},
                    native_additive_branch(local.endpoint, mapping, parameters, std::nullopt, std::nullopt, request.conditioning())})
                : nullptr;
            auto carried = composition ? prepare_native_additive_maps(*composition) : local;
            const SizeType carried_time = request.has_initial_mapping() ? mapping.argument_size() : time_index;
            const StepSizeType offset = request.has_explicit_time() ? StepSizeType(0u) : request.initial_time();
            return SeriesCandidate{std::move(*native), std::move(local), std::move(carried), composition, request.initial_time(),
                carried_time, request.result_has_explicit_time(), request.result_parameter_domain(), offset,
                native_parameters, parameters, request.conditioning() != nullptr
                    ? std::optional<ValidatedVectorMultivariateFunctionPatch>(*request.conditioning()) : std::nullopt,
                request.symbolic_state(), request.has_explicit_time()};
        } catch (const FlowTimeStepException&) {
            return std::nullopt;
        }
    };
    const auto certify = [evaluate_native](const SeriesCandidate& candidate, const ExactBoxType& domain)
        -> std::optional<Proof> {
        auto proof = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                const auto observed = candidate.conditioning
                    ? std::optional<ExactBoxType>(carried_conditioning_with_suffix_observation(*candidate.conditioning,
                          candidate.native_parameters, candidate.splitting_map().domain(), domain))
                    : std::nullopt;
                if constexpr (std::is_invocable_v<const EvaluateNative&, const NativeCandidate&, const ExactBoxType&, const ExactBoxType*>) {
                    return evaluate_native(candidate.native, domain, observed ? &*observed : nullptr);
                } else {
                    if (observed) throw std::logic_error("Native proof does not support conditioned observations");
                    return evaluate_native(candidate.native, domain);
                }
            } else {
                const auto& mapping = native_picard_model<Model>(candidate.splitting_map());
                const Model* conditioning = candidate.conditioning
                    ? &native_picard_model<Model>(*candidate.conditioning) : nullptr;
                const auto combined = carried_state_parameter_range(mapping, candidate.carried_parameters, domain, conditioning);
                const auto precision = mapping.precision();
                using RangeBox = typename Model::RangeType;
                using RangeInterval = typename RangeBox::IntervalType;
                const SizeType n = mapping.result_size();
                RangeBox states(n, RangeInterval(0, 0, precision));
                RangeBox parameters(UpperBoxType(candidate.native_parameters), precision);
                for (SizeType i = 0u; i != n; ++i) states[i] = combined[i];
                for (SizeType j = 0u; j != candidate.carried_parameters.dimension(); ++j)
                    parameters[j] = combined[n + j];
                return evaluate_native(candidate.native, states, parameters);
            }
        }();
        if (!proof) return std::nullopt;
        const auto& radii = ordinary_native_radii(*proof);
        const Envelope correction{{radii}, radii};
        auto local_error = typed_native_additive_error_envelope(candidate.local, correction);
        if (!local_error) return std::nullopt;
        auto carried_error = candidate.symbolic ? std::nullopt
            : typed_native_additive_error_envelope(candidate.carried, correction);
        if (!candidate.symbolic && !carried_error) return std::nullopt;
        return Proof{std::move(*proof), std::move(*local_error),
            std::move(carried_error)};
    };
    const auto assemble = [](const SeriesCandidate& candidate, const auto& certificates) {
        const auto correction = covering_parameter_errors(certificates,
            [](const Proof& proof) {
                const auto& radii = ordinary_native_radii(proof.native);
                return Envelope{{radii}, radii};
            });
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (candidate.symbolic)
                return PreparedSymbolicComposition::assemble(candidate.local, correction, *candidate.symbolic,
                    candidate.conditioning ? &*candidate.conditioning : nullptr,
                    candidate.initial_time, candidate.time_step(), candidate.local.endpoint.result_size(),
                    candidate.native_explicit_time, candidate.native_parameters, candidate.time_offset);
        }
        auto maps = assemble_typed_native_additive_maps(candidate.carried, correction, candidate.initial_time,
            candidate.time_index, candidate.explicit_time, candidate.parameters, candidate.time_offset);
        maps.representation = FlowStepModelType(maps.reaches[0u]);
        return retain_native_fresh_evidence(std::move(maps), candidate.local, correction,
            std::nullopt, candidate.interval_composition);
    };
    // This is the common requested-duration-first qualification path;
    // the existing adaptive native flow_step remains unchanged.
    return make_numerical_producer<SeriesCandidate, LeafEvidence, Raw>(
        StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()), limit, SizeType(63u),
        std::move(generate), certify, assemble, candidate_count, strict_maximum_error);
}

} // namespace

IntegrationDetail::MPTaylorPicardStepCandidate IntegrationDetail::prepare_mp_taylor_picard_candidate(
    const TaylorPicardIntegrator& solver, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    const std::optional<FloatMP>& limit) {
    if (!valid_picard_chart(field, chart) || solver.maximum_temporal_order() == 0u)
        throw std::invalid_argument("Invalid MP Taylor Picard proposal chart or order");
    return prepare_taylor_picard_candidate<ValidatedVectorMultivariateTaylorFunctionModelMP>(
        solver, field, mapping, chart, limit);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_taylor_picard_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters) {
    return evaluate_taylor_picard_observation(bounder, candidate, observation, observed_parameters);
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

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_graded_picard_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ExactBoxType& observation, const ExactBoxType* observed_parameters) {
    return evaluate_graded_picard_observation(candidate, observation, observed_parameters);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_taylor_picard_native_observation(
    const BounderInterface& bounder, const MPTaylorPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto precision = candidate.point.precision();
    const auto initial = enclosing_function_chart(states, candidate.reference_chart.initial, precision);
    const auto parameter_chart = enclosing_function_chart(parameters, candidate.reference_chart.parameters, precision);
    return evaluate_taylor_picard_observation(bounder, candidate, initial, &parameter_chart, &parameters);
}

std::optional<IntegrationDetail::TypedTaylorPicardLeafEvidence<ValidatedVectorMultivariateTaylorFunctionModelMP>>
IntegrationDetail::evaluate_mp_graded_picard_native_observation(
    const MPGradedPicardStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto precision = candidate.point.precision();
    const auto initial = enclosing_function_chart(states, candidate.reference_chart.initial, precision);
    const auto parameter_chart = enclosing_function_chart(parameters, candidate.reference_chart.parameters, precision);
    return evaluate_graded_picard_observation(candidate, initial, &parameter_chart, &parameters, &states);
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
IntegrationDetail::make_mp_picard_producer(const TaylorPicardIntegrator& solver, const FloatMP& limit) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
    if (!is_finite(limit) || !(limit > FloatMP(0u, limit.precision())))
        throw std::invalid_argument("Native MP Picard requires a finite positive tolerance");
    const auto prepare = [&solver, limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<TypedNativeProposalFeedback<FloatMP>>&) -> std::optional<MPTaylorPicardStepCandidate> {
        return prepare_mp_taylor_picard_candidate(solver, field, mapping, chart, limit);
    };
    const auto evaluate = [&solver](const MPTaylorPicardStepCandidate& candidate,
        const Model::RangeType& states, const Model::RangeType& parameters) {
        return evaluate_mp_taylor_picard_native_observation(solver.bounder(), candidate, states, parameters);
    };
    return make_ordinary_additive_producer<MPTaylorPicardStepCandidate, TypedTaylorPicardLeafEvidence<Model>, FloatMP>(
        limit, prepare, evaluate, 1u, false, true, &solver.function_factory());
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
        limit, prepare, evaluate_mp_graded_picard_native_observation, 1u, false, true, &solver.function_factory());
}

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorPicardIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    // A positive iteration budget is required by the retained induction.
    // The native early-stop rule selects the single global proposal; only
    // common Accept may publish it or refine the covering/retry duration.
    if (this->maximum_temporal_order() == 0u) {
        throw std::invalid_argument("Taylor Picard producer requires a positive maximum iteration count");
    }
    const auto prepare = [this](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<TaylorPicardStepCandidate> {
        if (!valid_picard_chart(field, chart))
            throw std::invalid_argument("Invalid Taylor Picard field dimension");
        return prepare_taylor_picard_candidate(*this, field, mapping, chart);
    };
    const auto evaluate = [this](const TaylorPicardStepCandidate& candidate, const ExactBoxType& leaf,
        const ExactBoxType* observed_parameters) {
        return evaluate_taylor_picard_leaf(this->bounder(), candidate, leaf, observed_parameters);
    };
    return make_ordinary_additive_producer<TaylorPicardStepCandidate, TaylorPicardLeafEvidence>(
        FloatDP(this->step_maximum_error(), dp), prepare, evaluate, 1u, false, true);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> GradedTaylorPicardIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    if (this->order() == 0u)
        throw std::invalid_argument("Graded Picard producer requires positive order");
    const auto prepare = [this](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<GradedPicardStepCandidate> {
        if (!valid_picard_chart(field, chart))
            throw std::invalid_argument("Invalid graded Picard field dimension");
        return prepare_graded_picard_candidate(*this, field, mapping, chart, this->_diagnostics);
    };
    return make_ordinary_additive_producer<GradedPicardStepCandidate, TaylorPicardLeafEvidence>(
        FloatDP(this->step_maximum_error(), dp), prepare, evaluate_graded_picard_leaf, 1u, false, true);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorSeriesIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    const auto limit = this->has_step_maximum_error()
        ? std::optional<FloatDP>(FloatDP(this->step_maximum_error(), dp)) : std::nullopt;
    const auto prepare = [this, limit](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<ClassicalSeriesStepCandidate> {
        return prepare_classical_series_candidate(this->bounder(), field, mapping,
            chart, this->order(), this->sweeper(), limit);
    };
    const auto evaluate = [this](const ClassicalSeriesStepCandidate& candidate, const ExactBoxType& leaf,
        const ExactBoxType* observed_parameters) {
        return evaluate_classical_series_leaf(this->bounder(), candidate, leaf, observed_parameters);
    };
    return make_ordinary_additive_producer<ClassicalSeriesStepCandidate>(limit, prepare, evaluate, 1u, false, true);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> GradedTaylorSeriesIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    if (this->correction() == GradedTaylorSeriesCorrection::GRONWALL ||
        this->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK) {
        const bool original = this->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE;
        const bool physical_patch = this->candidate_construction() == GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH;
        const bool hybrid = this->correction() == GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK;
        if (this->minimum_spacial_order() == 0u || this->minimum_temporal_order() == 0u ||
            this->minimum_spacial_order() != this->maximum_spacial_order() ||
            this->minimum_temporal_order() != this->maximum_temporal_order() ||
            (this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT &&
             this->candidate_construction() != GradedTaylorSeriesCandidate::TAYLOR_PATCH && !physical_patch) ||
            (original && !hybrid) || (physical_patch && !original)) {
            throw std::invalid_argument("Graded Gronwall producer requires fixed orders and a supported proposal construction");
        }
        const SizeType slots = this->correction() == GradedTaylorSeriesCorrection::GRONWALL ? 1u : 2u;
        const auto prepare = [this, original, physical_patch](const ValidatedVectorMultivariateFunction& field,
            const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
            SizeType proposal_index, const std::optional<NativeProposalFeedback>&)
            -> std::optional<GradedGronwallOrSeriesCandidate> {
            if (original != static_cast<bool>(chart.affine))
                throw std::invalid_argument("Original affine Procedure requires prepared affine provenance");
            // The existing native Gronwall theorem supports autonomous
            // equations with fixed orders only, including supplied tubes.
            if (chart.parameters.dimension() != 0u ||
                field.argument_size() != chart.initial.dimension() ||
                field.result_size() != chart.initial.dimension())
                throw std::invalid_argument("Graded Gronwall correction requires an autonomous equation");
            if (proposal_index == 1u) {
                return GradedGronwallOrSeriesCandidate{prepare_graded_series_candidate(
                    this->bounder(), field, mapping, chart, this->minimum_spacial_order(),
                    this->minimum_temporal_order(), this->sweeper())};
            }
            const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
            auto global_bound = try_native_solution_bound(this->bounder(), field, chart, chart.initial);
            // DIRECT needs no global solution bound to generate its point.
            // Both patch constructions need one global materialization domain. Use the
            // prescribed admissible tube when present, as in flow_step;
            // otherwise use the native global bound. A supplied domain is
            // proposal data only until continuation has been proved.
            const auto proposal_field = [&]() -> std::optional<ValidatedVectorMultivariateFunction> {
                if (this->candidate_construction() == GradedTaylorSeriesCandidate::DIRECT)
                    return field;
                const auto& proposal_bound = chart.supplied_bound ? chart.supplied_bound : global_bound;
                if (!proposal_bound ||
                    !definitely(subset(chart.initial, cast_exact_box(*proposal_bound))))
                    return std::nullopt;
                if (physical_patch) {
                    const auto& affine = *chart.affine;
                    return graded_physical_affine_proposal_field(*this, affine.physical_field,
                        affine.centre, affine.linear_map, affine.inverse_map, *proposal_bound);
                }
                return graded_gronwall_proposal_field(*this, field, *proposal_bound);
            }();
            if (!proposal_field) return std::nullopt;
            const Vector<ValidatedProcedure> procedure(*proposal_field);
            auto recurrence = graded_series_centre_polynomial_step(procedure, chart.initial, chart.time,
                this->sweeper(), this->minimum_spacial_order(), this->minimum_temporal_order());
            std::optional<Sweeper<FloatDP>> residual_sweeper;
            if (this->gronwall_residual_evaluation_degree() != 0u)
                residual_sweeper.emplace(GradedSweeper<FloatDP>(dp, this->gronwall_residual_evaluation_degree()));
            auto evidence = prepare_graded_gronwall_evidence(field, chart.initial, chart.time,
                this->function_factory(), std::move(recurrence),
                residual_sweeper ? &*residual_sweeper : nullptr);
            return GradedGronwallOrSeriesCandidate{GradedGronwallStepCandidate{
                duration, field, mapping, chart, std::move(evidence), std::move(global_bound)}};
        };
        const auto evaluate = [this](const GradedGronwallOrSeriesCandidate& candidate, const ExactBoxType& leaf)
            -> std::optional<GradedGronwallOrSeriesLeafEvidence> {
            return std::visit([&](const auto& native) -> std::optional<GradedGronwallOrSeriesLeafEvidence> {
                if constexpr (std::is_same_v<std::decay_t<decltype(native)>, GradedSeriesStepCandidate>) {
                    auto proof = evaluate_graded_series_leaf(this->bounder(), native, leaf);
                    if (!proof) return std::nullopt;
                    return GradedGronwallOrSeriesLeafEvidence{std::move(*proof)};
                } else {
                    const auto observation = carried_argument_observation(native.mapping, native.mapping.domain(), leaf);
                    const auto& chart = native.reference_chart;
                    if (!definitely(subset(observation, chart.initial)))
                        throw std::invalid_argument("Graded Gronwall observation outside the reference chart");
                    auto bound = definitely(observation == chart.initial) ? native.global_bound
                        : try_native_solution_bound(this->bounder(), native.field, chart, observation);
                    if (!bound) return std::nullopt;
                    auto radii = evaluate_graded_gronwall_radii(native.field, native.evidence,
                        chart.initial, chart.time, *bound, observation);
                    if (!radii) return std::nullopt;
                    return GradedGronwallOrSeriesLeafEvidence{
                        GradedGronwallLeafEvidence{std::move(*bound), std::move(*radii)}};
                }
            }, candidate.native);
        };
        return make_ordinary_additive_producer<GradedGronwallOrSeriesCandidate, GradedGronwallOrSeriesLeafEvidence>(
            FloatDP(this->step_maximum_error(), dp), prepare, evaluate, slots, false, true);
    }
    if (this->correction() != GradedTaylorSeriesCorrection::SERIES ||
        this->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT) {
        throw std::invalid_argument("Graded SERIES producer currently requires direct SERIES correction");
    }
    const DegreeType min_so = this->minimum_spacial_order(), min_to = this->minimum_temporal_order();
    const DegreeType max_so = this->maximum_spacial_order(), max_to = this->maximum_temporal_order();
    if (min_so == 0u || min_to == 0u || min_so > max_so || min_to > max_to)
        throw std::invalid_argument("Invalid graded SERIES order range");
    const bool original = this->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE;
    if (original && (min_so != max_so || min_to != max_to))
        throw std::invalid_argument("Original affine Procedure requires fixed SERIES orders");
    const SizeType spatial_count = SizeType(max_so) - SizeType(min_so) + 1u;
    const SizeType temporal_count = SizeType(max_to) - SizeType(min_to) + 1u;
    if (spatial_count > std::numeric_limits<SizeType>::max() / temporal_count)
        throw std::invalid_argument("Graded SERIES order range is too large");
    const SizeType candidate_count = spatial_count * temporal_count;
    const FloatDP limit(this->step_maximum_error(), dp);
    // This state belongs to this producer, not the integrator or its clone.
    // The common driver invokes another slot only after rejection, and
    // resets its feedback at each new duration.
    auto prepare = [this, min_so, min_to, max_so, max_to, candidate_count, original,
                    so = min_so, to = min_to, exhausted = false,
                    old_error = std::optional<FloatDPError>{},
                    current_error = std::optional<FloatDPError>{}](
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType proposal_index, const std::optional<NativeProposalFeedback>& previous) mutable
        -> std::optional<GradedSeriesStepCandidate> {
        if (original != static_cast<bool>(chart.affine))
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
        auto candidate = prepare_graded_series_candidate(this->bounder(), field, mapping, chart,
            so, to, this->sweeper(), candidate_count > 1u);
        current_error = candidate.native_order_error;
        return candidate;
    };
    const auto evaluate = [this](const GradedSeriesStepCandidate& candidate, const ExactBoxType& leaf,
        const ExactBoxType* observed_parameters) {
        return evaluate_graded_series_leaf(this->bounder(), candidate, leaf, observed_parameters);
    };
    return make_ordinary_additive_producer<GradedSeriesStepCandidate>(limit,
        std::move(prepare), evaluate, candidate_count, false, true);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> TaylorSeriesBounderIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    const auto prepare = [this](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<NativeProposalFeedback>&) -> std::optional<SelfBoundingSeriesCandidate> {
        const auto n = chart.initial.dimension();
        const auto np = chart.parameters.dimension();
        if (this->order() == 0u || field.result_size() != n ||
            (field.argument_size() != n + np && field.argument_size() != n + np + 1u))
            throw std::invalid_argument("Invalid self-bounding SERIES configuration");
        const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
        auto centre = classical_series_centre_derivatives(field, chart, this->order());
        auto proposal = self_bounding_series_proposal(chart, centre, this->sweeper());
        const UpperBoxType bound(proposal.range());
        const auto exact_bound = cast_exact_box(bound);
        // Keep the native global reference selection where possible. If
        // the proposal is nonfinite, the centre still supplies a point;
        // it does not assert existence or a certified remainder.
        auto point = !exact_bound.is_empty() && exact_bound.is_bounded()
            ? classical_series_reference(chart, centre,
                classical_series_range_derivatives(field, chart, bound, this->order()), this->sweeper())
            : classical_series_reference(chart, centre, centre, this->sweeper());
        return SelfBoundingSeriesCandidate{duration, field, mapping, chart, this->order(),
            std::move(centre), std::move(proposal), std::move(point)};
    };
    return make_ordinary_additive_producer<SelfBoundingSeriesCandidate>(
        FloatDP(this->step_maximum_error(), dp), prepare, evaluate_self_bounding_series_leaf, 1u, true, true);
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
    Dyadic max_err = Dyadic(this->step_maximum_error());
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
    StepSizeType hprev = h * 1.5_dy;
    for (;;) {
        domt = ExactIntervalType(0, h);
        const IntegrationDetail::SeriesFlowChart chart{domx, domt, doma};
        FlowStepModelType proposal = self_bounding_series_proposal(chart, cdphi, swp);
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
       << ", step_maximum_error = " << this->step_maximum_error()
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
