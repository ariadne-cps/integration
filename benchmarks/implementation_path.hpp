/***************************************************************************
 *            implementation_path.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

//! @file implementation_path.hpp
//! @brief Select the legacy or common numerical-producer transaction in benchmarks.

#ifndef ARIADNE_BENCHMARK_IMPLEMENTATION_PATH_HPP
#define ARIADNE_BENCHMARK_IMPLEMENTATION_PATH_HPP

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/affine_step_profile.hpp"
#include "../src/numerical_producer.hpp"

namespace Ariadne::Benchmarking {

struct ImplementationPathTrial {
    std::string name;
    std::unique_ptr<IntegratorBase> solver;
};

//! \brief Clone a solver for the selected numerical-producer path.
//! \details Both paths retain the same method, numerical settings, carried
//! state and request sequence. The common path selects the qualified static
//! partition policy; it does not change approximation or remainder policy.
inline std::vector<ImplementationPathTrial> make_implementation_path_trials(
    const IntegratorInterface& prototype, const std::string& selection) {
    if (selection != "legacy" && selection != "common" && selection != "paired") {
        throw std::invalid_argument("Benchmark path must be legacy, common or paired");
    }
    std::vector<ImplementationPathTrial> result;
    const auto append = [&](const char* name) {
        std::unique_ptr<IntegratorInterface> erased(prototype.clone());
        auto* base = dynamic_cast<IntegratorBase*>(erased.get());
        if (base == nullptr) {
            throw std::invalid_argument("Benchmark path selection requires an IntegratorBase solver");
        }
        erased.release();
        std::unique_ptr<IntegratorBase> solver(base);
        if (std::string(name) == "common") {
            IntegrationDetail::NumericalProducerTestAccess::enable(
                *solver, 0u, ParameterPartitionPolicy::STATIC);
        }
        result.push_back(ImplementationPathTrial{name, std::move(solver)});
    };
    if (selection == "legacy" || selection == "paired") append("legacy");
    if (selection == "common" || selection == "paired") append("common");
    return result;
}

//! \brief Select ordinary carried trials from the exact supplied solver prototype.
//! \details Configure the requested remainder representation on independent clones,
//! without altering the method, order, local factory or error tolerance.
inline std::vector<ImplementationPathTrial> make_ordinary_carried_path_trials(
    const IntegratorInterface& prototype, const std::string& selection,
    bool symbolic, unsigned generator_budget) {
    auto trials = make_implementation_path_trials(prototype, selection);
    for (auto& trial : trials) {
        trial.solver->clear_affine_preconditioning();
        trial.solver->set_dynamic_directional_continuation(false);
        trial.solver->clear_directional_directions();
        if (symbolic)
            trial.solver->set_remainder_policy(SymbolicRemainderPolicy(generator_budget));
        else
            trial.solver->set_remainder_policy(IntervalRemainderPolicy{});
    }
    return trials;
}

//! \brief Refuse a mislabeled successful numerical or carried step.
//! \details Static common-path qualification publishes partition evidence;
//! legacy dispatch does not. Call outside the application stage timers.
inline void require_implementation_path(const ValidatedIntegrationStep& step, bool expected_common) {
    if (step.parameter_partition().has_value() != expected_common)
        throw std::logic_error("Benchmark dispatched through the wrong implementation path");
}

//! \brief Observable work per accepted step, retaining exact dyadic time.
//! \details Controller retries do not count every internal producer attempt.
struct CarriedStepWork {
    StepSizeType requested;
    StepSizeType dispatched;
    StepSizeType accepted;
    SizeType reach_patches;
    SizeType controller_retries;
};

//! \brief First zero-based schedule difference, including a different length.
inline std::optional<SizeType> first_carried_work_difference(
    const std::vector<CarriedStepWork>& legacy, const std::vector<CarriedStepWork>& common) {
    for (SizeType i = 0u; i != legacy.size() && i != common.size(); ++i) {
        const auto& lhs = legacy[i];
        const auto& rhs = common[i];
        if (lhs.requested != rhs.requested || lhs.dispatched != rhs.dispatched ||
            lhs.accepted != rhs.accepted || lhs.reach_patches != rhs.reach_patches ||
            lhs.controller_retries != rhs.controller_retries)
            return i;
    }
    if (legacy.size() != common.size())
        return legacy.size() < common.size() ? legacy.size() : common.size();
    return std::nullopt;
}

struct CarriedProfileCountComparison {
    std::size_t stage_differences = 0u;
    std::size_t event_differences = 0u;
    std::size_t legacy_stage_calls = 0u;
    std::size_t common_stage_calls = 0u;
    std::size_t legacy_event_calls = 0u;
    std::size_t common_event_calls = 0u;

    bool equal() const noexcept { return stage_differences == 0u && event_differences == 0u; }
};

//! \brief Add measured-round invocation/event counts without accumulating inclusive times.
inline void accumulate_carried_profile_counts(
    IntegrationDetail::AffineStepProfile& total,
    const IntegrationDetail::AffineStepProfile& sample) {
    for (std::size_t i = 0u; i != IntegrationDetail::AffineStepProfile::stage_count; ++i)
        total.measurements[i].calls += sample.measurements[i].calls;
    for (std::size_t i = 0u; i != IntegrationDetail::AffineStepProfile::event_count; ++i)
        total.events[i] += sample.events[i];
}

inline CarriedProfileCountComparison compare_carried_profile_counts(
    const IntegrationDetail::AffineStepProfile& legacy,
    const IntegrationDetail::AffineStepProfile& common) {
    CarriedProfileCountComparison result;
    for (std::size_t i = 0u; i != IntegrationDetail::AffineStepProfile::stage_count; ++i) {
        const auto lhs = legacy.measurements[i].calls;
        const auto rhs = common.measurements[i].calls;
        result.legacy_stage_calls += lhs;
        result.common_stage_calls += rhs;
        if (lhs != rhs) ++result.stage_differences;
    }
    for (std::size_t i = 0u; i != IntegrationDetail::AffineStepProfile::event_count; ++i) {
        const auto lhs = legacy.events[i];
        const auto rhs = common.events[i];
        result.legacy_event_calls += lhs;
        result.common_event_calls += rhs;
        if (lhs != rhs) ++result.event_differences;
    }
    return result;
}

//! \brief Compare invocation/event signatures while ignoring inclusive durations.
inline bool same_carried_profile_counts(
    const IntegrationDetail::AffineStepProfile& lhs,
    const IntegrationDetail::AffineStepProfile& rhs) {
    return compare_carried_profile_counts(lhs, rhs).equal();
}

//! \brief Compare physical boxes, not the underlying function enclosures.
//! \details Equal widths alone do not establish equal boxes, and box
//! containment does not establish fibrewise refinement.
inline const char* compare_carried_physical_boxes(
    const ExactBoxType& legacy, const ExactBoxType& common) {
    if (legacy.dimension() != common.dimension())
        return "incompatible-dimension";
    bool common_inside = true;
    bool legacy_inside = true;
    for (SizeType i = 0u; i != legacy.dimension(); ++i) {
        const auto lhs = cast_singleton(legacy[i]);
        const auto rhs = cast_singleton(common[i]);
        common_inside = common_inside && lhs.lower_raw() <= rhs.lower_raw() &&
                        rhs.upper_raw() <= lhs.upper_raw();
        legacy_inside = legacy_inside && rhs.lower_raw() <= lhs.lower_raw() &&
                        lhs.upper_raw() <= rhs.upper_raw();
    }
    if (common_inside && legacy_inside) return "equal";
    if (common_inside) return "common-inside-legacy";
    if (legacy_inside) return "legacy-inside-common";
    return "incomparable";
}

//! \brief Compare terminal physical boxes only at the same elapsed time.
inline const char* compare_carried_endpoint_boxes(
    const StepSizeType& legacy_time, const ExactBoxType& legacy,
    const StepSizeType& common_time, const ExactBoxType& common) {
    if (legacy_time != common_time)
        return "different-time";
    return compare_carried_physical_boxes(legacy, common);
}

//! \brief One observed physical reach range and its exact function chart.
struct CarriedReachBox {
    ExactBoxType domain;
    ExactBoxType bounds;
};

struct CarriedReachComparison {
    SizeType equal = 0u;
    SizeType common_inside = 0u;
    SizeType legacy_inside = 0u;
    SizeType incomparable = 0u;
};

//! \brief Compare corresponding physical reach boxes, not the reach functions.
//! \details Callers must establish matching accepted step schedules first,
//! since the reach charts may use step-relative time. Reject different slab
//! layouts rather than pairing ranges over different time intervals.
inline std::optional<CarriedReachComparison> compare_carried_reach_boxes(
    const std::vector<CarriedReachBox>& legacy,
    const std::vector<CarriedReachBox>& common) {
    if (legacy.size() != common.size())
        return std::nullopt;
    CarriedReachComparison counts;
    for (SizeType i = 0u; i != legacy.size(); ++i) {
        if (!(legacy[i].domain == common[i].domain) ||
            legacy[i].bounds.dimension() != common[i].bounds.dimension())
            return std::nullopt;
        const std::string relation = compare_carried_physical_boxes(legacy[i].bounds, common[i].bounds);
        if (relation == "equal") ++counts.equal;
        else if (relation == "common-inside-legacy") ++counts.common_inside;
        else if (relation == "legacy-inside-common") ++counts.legacy_inside;
        else if (relation == "incomparable") ++counts.incomparable;
        else return std::nullopt;
    }
    return counts;
}

//! \brief Test determinism of the observed reach boxes and their charts.
inline bool same_carried_reach_boxes(const std::vector<CarriedReachBox>& lhs,
                                     const std::vector<CarriedReachBox>& rhs) {
    const auto comparison = compare_carried_reach_boxes(lhs, rhs);
    return comparison.has_value() && comparison->equal == lhs.size();
}

} // namespace Ariadne::Benchmarking

#endif
