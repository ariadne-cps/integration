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

// Temporary compatibility with the pinned Function revision while dependency
// updates are frozen. Completeness is tested only for a dependent report type.
namespace Ariadne::TaylorRemainderDetail {
template<class PR>
struct CompositionBudgetReport;
}

namespace Ariadne::IntegrationDetail {

//! \brief Whether the checked-out Function provides the experimental primitive.
template<class State>
inline constexpr bool endpoint_composition_budget_available =
    requires { sizeof(TaylorRemainderDetail::CompositionBudgetReport<typename State::PR>); };

//! \brief The bounded endpoint retry did not meet its requested accuracy.
class EndpointCompositionBudgetExceeded : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

//! \brief Physical-output attempts belonging to one endpoint composition.
struct EndpointCompositionBudgetRecord {
    std::vector<std::vector<FloatError<FloatDP::PrecisionType>>> attempts;
    std::optional<std::size_t> failed_output;
};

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
        for (const auto& attempts: entry.attempts) {
            ++outputs;
            if (attempts.size() > 1u) { ++retries; }
        }
        if (entry.failed_output) { ++failures; }
        records.push_back(std::move(entry));
    }
};

//! \brief Budget only ordinary physical endpoint composition.
//! \details Explicitly reject an enabled experiment if its primitive is absent.
template<class Patch, class State>
State compose_experimental_endpoint(const Patch& outer, const State& inner) {
    auto* experiment = ScopedEndpointCompositionBudget::current();
    if (experiment == nullptr) {
        return compose(outer, inner);
    }
    if constexpr (endpoint_composition_budget_available<State>) {
        TaylorRemainderDetail::CompositionBudgetReport<typename State::PR> report;
        try {
            auto result = compose_with_budget(outer, inner, experiment->target(), report);
            experiment->record({std::move(report.attempts), report.failed_output});
            return result;
        } catch (const std::runtime_error& error) {
            if (report.failed_output) {
                experiment->record({std::move(report.attempts), report.failed_output});
                throw EndpointCompositionBudgetExceeded(error.what());
            }
            throw;
        }
    } else {
        throw std::invalid_argument("Endpoint composition budget requires the experimental Function revision");
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
