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
#include "integration/integrator_interface.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief The bounded endpoint retry did not meet its requested accuracy.
class EndpointCompositionBudgetExceeded : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

//! \brief Physical-output attempts belonging to one endpoint composition.
using EndpointCompositionBudgetRecord = TaylorRemainderDetail::CompositionBudgetReport<FloatDP::PrecisionType>;

//! \brief Failed local durations retained separately from the final candidate.
struct RejectedEndpointBudgetStep {
    StepSizeType duration;
    StepSizeType next_cap;
    std::vector<EndpointCompositionBudgetRecord> records;
};

//! \brief Install a trajectory-local target and retain diagnostic attempts.
//! \details No state in the solver, carried model or production settings.
class ScopedEndpointCompositionBudget {
    inline static thread_local ScopedEndpointCompositionBudget* _active = nullptr;
    ScopedEndpointCompositionBudget* _previous;
    std::optional<FloatDP> _target;
    bool _predict;
    unsigned _step_retry_limit;
    std::vector<FloatDP> _suggestions;

  public:
    std::vector<EndpointCompositionBudgetRecord> records;
    std::vector<RejectedEndpointBudgetStep> rejected_steps;
    std::optional<StepSizeType> local_duration;
    std::size_t temporal_retries = 0u;
    std::size_t recovered_steps = 0u;
    std::size_t outputs = 0u;
    std::size_t retries = 0u;
    std::size_t failures = 0u;
    std::size_t retry_evaluations = 0u;
    std::size_t baseline_accepts = 0u;
    std::size_t predicted_attempts = 0u;
    std::size_t predicted_accepts = 0u;
    std::size_t calibrated_attempts = 0u;
    std::size_t calibrated_accepts = 0u;
    std::size_t fallback_attempts = 0u;
    std::size_t fallback_accepts = 0u;

    explicit ScopedEndpointCompositionBudget(std::optional<FloatDP> target, bool predict = false,
                                             unsigned step_retry_limit = 0u)
        : _previous(_active), _target(std::move(target)), _predict(predict), _step_retry_limit(step_retry_limit) {
        if (_step_retry_limit > 16u || (_step_retry_limit != 0u && !_target)) {
            throw std::invalid_argument("Endpoint step retries require a budget and a limit of 0..16");
        }
        if (_predict && !_target) {
            throw std::invalid_argument("Endpoint threshold prediction requires a composition budget");
        }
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

    unsigned step_retry_limit() const { return _step_retry_limit; }

    //! \brief Archive a rejected candidate without publishing its threshold history.
    void reject_step(const StepSizeType& duration, const StepSizeType& next_cap) {
        rejected_steps.push_back({duration, next_cap, std::move(records)});
        records.clear();
        ++temporal_retries;
    }

    //! \brief Clear per-request telemetry, preserving accepted history and totals.
    void clear_step_records() {
        records.clear();
        rejected_steps.clear();
        local_duration.reset();
    }

    //! \brief Suggestions are read-only during a candidate step.
    const std::vector<FloatDP>& suggestions() const { return _suggestions; }

    //! \brief Extract the carried threshold from either supported policy.
    //! \details Unsupported policies cannot provide threshold prediction history.
    void accept_step(const Sweeper<FloatDP>& properties) {
        if (!_predict) {
            return;
        }
        const auto* sweeper = properties.raw_const_pointer();
        if (const auto* legacy = dynamic_cast<const GradedThresholdSweeper<FloatDP>*>(sweeper)) {
            accept_step(legacy->sweep_threshold());
        } else if (const auto* unified = dynamic_cast<const GradedPolicySweeper<FloatDP>*>(sweeper);
                   unified != nullptr && unified->mode() == GradedSweepMode::Threshold) {
            accept_step(unified->parameter());
        } else {
            _suggestions.clear();
        }
    }

    //! \brief Publish threshold history only after an accepted public step.
    //! \details The benchmark holds the field, carried degree and threshold,
    //! output ordering and physical frame fixed within a trajectory scope.
    //! Ambiguous multiple endpoint records reset prediction. A rejected
    //! request never calls this method; no candidate record modifies history.
    void accept_step(const FloatDP& carried_threshold) {
        if (!_predict) {
            return;
        }
        if (records.size() != 1u || records.front().failed_output) {
            _suggestions.clear();
            return;
        }
        const auto& report = records.front();
        const FloatDP zero(0u, dp), half(0.5_x, dp), maximum_factor(2u, dp);
        // Construct the non-dyadic goal using validated integer division.
        const FloatDPBounds goal = FloatDPBounds(target()) * (FloatDPBounds(7u, dp) / FloatDPBounds(10u, dp));
        std::vector<FloatDP> next;
        next.reserve(report.attempts.size());
        for (std::size_t i = 0u; i != report.attempts.size(); ++i) {
            const auto& thresholds = report.thresholds.at(i);
            const auto& attempts = report.attempts[i];
            const auto& actual = thresholds.back();
            const auto& error = attempts.back().raw();
            if (!is_finite(error) || error > target()) {
                throw std::logic_error("Cannot predict from an uncertified endpoint output");
            }
            if (actual == zero) {
                FloatDP proposal(zero);
                for (auto k = thresholds.rbegin(); k != thresholds.rend(); ++k) {
                    if (*k > zero) {
                        proposal = (FloatDPBounds(*k) * FloatDPBounds(half)).lower_raw();
                        break;
                    }
                }
                next.push_back(proposal);
            } else if (actual >= carried_threshold) {
                next.push_back(zero);
            } else {
                FloatDP factor(maximum_factor);
                if (error > zero) {
                    const auto ratio = goal / FloatDPBounds(error);
                    factor = ratio.lower_raw();
                    if (factor < half) {
                        factor = half;
                    }
                    if (!is_finite(factor) || factor > maximum_factor) {
                        factor = maximum_factor;
                    }
                }
                const auto proposal = (FloatDPBounds(actual) * FloatDPBounds(factor)).lower_raw();
                next.push_back(proposal >= carried_threshold ? zero : proposal);
            }
        }
        _suggestions = std::move(next);
    }

    void record(EndpointCompositionBudgetRecord entry) {
        for (std::size_t i = 0u; i != entry.attempts.size(); ++i) {
            const auto& attempts = entry.attempts[i];
            const auto& thresholds = entry.thresholds.at(i);
            if (attempts.empty() || thresholds.size() != attempts.size() ||
                entry.terms.at(i).size() != attempts.size() ||
                entry.suggested_start.size() != entry.attempts.size()) {
                throw std::logic_error("Incomplete endpoint composition budget report");
            }
            ++outputs;
            if (attempts.size() > 1u) {
                ++retries;
            }
            retry_evaluations += attempts.size() - 1u;
            const auto accepted = !entry.failed_output || *entry.failed_output != i;
            if (entry.suggested_start[i]) {
                ++predicted_attempts;
                if (attempts.size() == 1u && accepted) {
                    ++predicted_accepts;
                }
            } else if (attempts.size() == 1u && accepted) {
                ++baseline_accepts;
            }
            for (std::size_t a = 1u; a != attempts.size(); ++a) {
                const bool final_accept = accepted && a + 1u == attempts.size();
                if (thresholds[a] == FloatDP(0u, dp)) {
                    ++fallback_attempts;
                    if (final_accept) {
                        ++fallback_accepts;
                    }
                } else {
                    ++calibrated_attempts;
                    if (final_accept) {
                        ++calibrated_accepts;
                    }
                }
            }
        }
        if (entry.failed_output) {
            ++failures;
        }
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
        auto result = compose_with_budget(outer, inner, experiment->target(), report,
                                          experiment->suggestions());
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
