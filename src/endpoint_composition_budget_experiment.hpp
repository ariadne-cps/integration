/***************************************************************************
 *            src/endpoint_composition_budget_experiment.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/endpoint_composition_budget_experiment.hpp
 *  @brief Internal, opt-in physical endpoint composition experiment.
 */
#ifndef ARIADNE_ENDPOINT_COMPOSITION_BUDGET_EXPERIMENT_HPP
#define ARIADNE_ENDPOINT_COMPOSITION_BUDGET_EXPERIMENT_HPP

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "function/taylor_remainder_policy.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief The bounded endpoint retry did not meet its requested accuracy.
class EndpointCompositionBudgetExceeded : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

//! \brief Physical-output attempts belonging to one endpoint composition.
using EndpointCompositionBudgetRecord = TaylorRemainderDetail::CompositionBudgetReport<FloatDP::PrecisionType>;

//! \brief Install a trajectory-local target and retain diagnostic attempts.
//! \details No state in the solver, carried model or production settings.
class ScopedEndpointCompositionBudget {
    inline static thread_local ScopedEndpointCompositionBudget* _active = nullptr;
    ScopedEndpointCompositionBudget* _previous;
    std::optional<FloatDP> _target;

  public:
    std::vector<EndpointCompositionBudgetRecord> records;
    std::size_t outputs = 0u;
    std::size_t retries = 0u;
    std::size_t failures = 0u;
    std::size_t retry_evaluations = 0u;
    std::size_t baseline_accepts = 0u;
    std::size_t calibrated_attempts = 0u;
    std::size_t calibrated_accepts = 0u;
    std::size_t fallback_attempts = 0u;
    std::size_t fallback_accepts = 0u;

    explicit ScopedEndpointCompositionBudget(std::optional<FloatDP> target)
        : _previous(_active), _target(std::move(target)) {
        if (_target && (!is_finite(*_target) || *_target < FloatDP(0u, dp))) {
            throw std::invalid_argument("Invalid experimental endpoint composition budget");
        }
        _active = _target ? this : nullptr;
    }
    ~ScopedEndpointCompositionBudget() { _active = _previous; }
    ScopedEndpointCompositionBudget(const ScopedEndpointCompositionBudget&) = delete;
    ScopedEndpointCompositionBudget& operator=(const ScopedEndpointCompositionBudget&) = delete;
    static ScopedEndpointCompositionBudget* current() { return _active; }
    const FloatDP& target() const { return _target.value(); }

    void record(EndpointCompositionBudgetRecord entry) {
        for (std::size_t i = 0u; i != entry.attempts.size(); ++i) {
            const auto& attempts = entry.attempts[i];
            const auto& thresholds = entry.thresholds.at(i);
            if (attempts.empty() || thresholds.size() != attempts.size() ||
                entry.terms.at(i).size() != attempts.size()) {
                throw std::logic_error("Incomplete endpoint composition budget report");
            }
            ++outputs;
            if (attempts.size() > 1u) { ++retries; }
            retry_evaluations += attempts.size() - 1u;
            const auto accepted = !entry.failed_output || *entry.failed_output != i;
            if (attempts.size() == 1u && accepted) { ++baseline_accepts; }
            for (std::size_t a = 1u; a != attempts.size(); ++a) {
                const bool final_accept = accepted && a + 1u == attempts.size();
                if (thresholds[a] == FloatDP(0u, dp)) {
                    ++fallback_attempts;
                    if (final_accept) { ++fallback_accepts; }
                } else {
                    ++calibrated_attempts;
                    if (final_accept) { ++calibrated_accepts; }
                }
            }
        }
        if (entry.failed_output) { ++failures; }
        records.push_back(std::move(entry));
    }
};

//! \brief Budget only ordinary physical endpoint composition.
//! \details The pinned Function dependency provides the calibrated primitive.
template<class Patch, class State>
State compose_experimental_endpoint(const Patch& outer, const State& inner) {
    auto* experiment = ScopedEndpointCompositionBudget::current();
    if (experiment == nullptr) {
        return compose(outer, inner);
    }
    EndpointCompositionBudgetRecord report;
    try {
        auto result = compose_with_budget(outer, inner, experiment->target(), report);
        experiment->record(std::move(report));
        return result;
    } catch (const std::runtime_error& error) {
        if (report.failed_output) {
            experiment->record(std::move(report));
            throw EndpointCompositionBudgetExceeded(error.what());
        }
        throw;
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
