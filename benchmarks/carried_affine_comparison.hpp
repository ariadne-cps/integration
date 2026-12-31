/***************************************************************************
 *            benchmarks/carried_affine_comparison.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

//! @file carried_affine_comparison.hpp
//! @brief End-to-end common continuation comparison on the same initial map.

#ifndef ARIADNE_BENCHMARK_CARRIED_AFFINE_COMPARISON_HPP
#define ARIADNE_BENCHMARK_CARRIED_AFFINE_COMPARISON_HPP

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/affine_step_profile.hpp"
#include "../src/coordinated_accuracy_controller.hpp"
#include "application_accuracy.hpp"
#include "implementation_path.hpp"
#include "../src/sweeping_step_profile.hpp"
#include "function/taylor_function.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"

#include "ariadne-benchmarking.hpp"

namespace Ariadne::AffineBenchmark {

namespace Bench = Ariadne::Benchmarking;
using Patch = ValidatedVectorMultivariateFunctionPatch;
using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

inline std::string number(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(10) << value;
    return stream.str();
}

inline const NativePatch& native(const Patch& patch) {
    const auto* model = dynamic_cast<const NativePatch*>(patch.raw_pointer());
    if (model == nullptr) {
        throw std::runtime_error("Carried affine benchmark requires native DP Taylor patches");
    }
    return *model;
}

//! \brief Optional strict upper bound on one physical reach coordinate.
struct CoordinateUpperLimit {
    SizeType coordinate;
    FloatDP limit;
};

//! \brief Optional ordinary timed equation chart, with fixed original parameter axes.
//! \details The horizon and progress remain elapsed durations, not absolute times.
struct TimedChart {
    StepSizeType initial_time;
    ExactBoxType parameters;
};

struct Result {
    explicit Result(const Patch& initial) : endpoint(initial) {}
    Patch endpoint;
    StepSizeType elapsed{0u};
    StepSizeType minimum_step{0u};
    StepSizeType maximum_step{0u};
    SizeType steps = 0u;
    SizeType patches = 0u;
    SizeType retries = 0u;
    std::vector<Bench::CarriedStepWork> work;
    std::vector<Bench::CarriedReachBox> reach_boxes;
    std::optional<FloatDP> maximum_local_error;
    double nanoseconds = 0.0;
    std::string status = "ok";
    std::optional<FloatDP> reach_coordinate_upper;
    std::optional<ValidatedIntegrationStep> last;
    SizeType directional_steps = 0u;
    SizeType reconditionings = 0u;
};

//! \brief Validate the full carried result, never reinterpret accumulated error
//! as a local truncation error or compose a second time.
inline ExactBoxType check_map(const Patch& map, const ExactBoxType& domain, SizeType n) {
    if (map.result_size() != n || !(map.domain() == domain)) {
        throw std::runtime_error("Carried affine benchmark lost original parameterization");
    }
    if (!is_finite(native(map).error().raw())) {
        throw FlowTimeStepException("Nonfinite carried map remainder");
    }
    const auto bounds = cast_exact_box(UpperBoxType(map.range()));
    if (bounds.is_empty() || !bounds.is_bounded()) {
        throw FlowTimeStepException("Nonfinite carried map range");
    }
    return bounds;
}

//! \brief Accumulate a rigorous upper bound over the physical reach maps.
//! \details Does not decide safety from the endpoint alone or from samples.
inline void observe_coordinate(Result& result, const ExactBoxType& bounds,
                               const CoordinateUpperLimit* safety) {
    if (safety == nullptr) {
        return;
    }
    const auto upper = cast_singleton(bounds[safety->coordinate]).upper_raw();
    if (!result.reach_coordinate_upper || upper > *result.reach_coordinate_upper) {
        result.reach_coordinate_upper = upper;
    }
}

//! \brief Print the completed composition records belonging to one public step request.
//! \details Output is outside the numerical timer. Composition ordinals are
//! stage-local, not claims about which internal retry produced an accepted map.
inline void report_symbolic_samples(const std::string& label, SizeType step,
                                    const StepSizeType& start, const StepSizeType& proposal,
                                    const StepSizeType& accepted, const std::string& status) {
    auto* profile = IntegrationDetail::ScopedSweepingStepProfile::current();
    if (profile == nullptr) {
        return;
    }
    using IntegrationDetail::SweepingStage;
    for (const auto stage: {SweepingStage::Reach, SweepingStage::Endpoint}) {
        auto& samples = profile->composition(stage).symbolic_samples;
        for (std::size_t k = 0u; k != samples.size(); ++k) {
            const auto& sample = samples[k];
            const auto prefix = [&] {
                std::ostringstream stream;
                stream << label << " symbolic-composition-detail step=" << step
                       << " T=" << start << " proposal=" << proposal << " accepted-h=" << accepted
                       << " status=" << status
                       << " stage=" << IntegrationDetail::sweeping_stage_name(stage)
                       << " composition=" << k;
                return stream.str();
            }();
            if (sample.scalars.size() != sample.terms.size() ||
                sample.transported_bounds.size() != sample.terms.size() ||
                sample.result_bounds.size() != sample.terms.size()) {
                throw std::runtime_error("Incomplete symbolic composition component profile");
            }
            // Exact dyadic output preserves the native DP bounds, including
            // asymmetric affine hulls. Input indices refer to lifted arguments.
            for (std::size_t i = 0u; i != sample.input_bounds.size(); ++i) {
                const auto& input = sample.input_bounds[i];
                std::cerr << prefix << " input=" << i
                          << " remainder-lo=" << Dyadic(input.first)
                          << " remainder-hi=" << Dyadic(input.second) << std::endl;
            }
            for (std::size_t i = 0u; i != sample.terms.size(); ++i) {
                const auto& scalar = sample.scalars[i];
                const auto& transported = sample.transported_bounds[i];
                const auto& final = sample.result_bounds[i];
                std::cerr << prefix << " output=" << i
                          << " outer-error=" << Dyadic(scalar.outer_error.raw())
                          << " horner-error=" << Dyadic(scalar.evaluation_error.raw())
                          << " scalar-error=" << Dyadic(scalar.result_error.raw())
                          << " transported-lo=" << Dyadic(transported.first)
                          << " transported-hi=" << Dyadic(transported.second)
                          << " remainder-lo=" << Dyadic(final.first)
                          << " remainder-hi=" << Dyadic(final.second)
                          << " terms=" << sample.terms[i] << std::endl;
            }
        }
        samples.clear();
    }
}

//! \brief Harness for the configured public carried step.
//! \details Construct every reach map and the independent endpoint.
//! Timer includes first factorization, requests, internal retries and carried
//! composition; checks and progress reporting are outside it.
template<class Options>
Result trajectory(const ValidatedVectorMultivariateFunction& field,
                  const Patch& initial, const Options& options,
                  const IntegratorBase& configured, const std::string& label,
                  const CoordinateUpperLimit* safety = nullptr,
                  bool affine = true, bool symbolic = false, bool directional = false,
                  const std::optional<IntegrationDetail::CoordinatedAccuracyConfiguration>& accuracy = std::nullopt,
                  const std::optional<TimedChart>& timed_chart = std::nullopt,
                  const std::optional<AdaptiveReconditioningPolicy>& reconditioning = std::nullopt,
                  std::optional<bool> expected_common = std::nullopt) {
    if (timed_chart && (!symbolic || directional || (affine && !accuracy))) {
        throw std::invalid_argument("Timed benchmark requires ordinary symbolic continuation");
    }
    const StepSizeType initial_time = timed_chart ? timed_chart->initial_time : StepSizeType(0u);
    Result result(initial);
    auto original = initial.domain();
    if (options.profile_enabled && options.progress >= 2u) {
        std::cerr << label << " initial-sweeper=" << native(initial).properties() << std::endl;
    }
    const SizeType n = initial.result_size();
    if (safety != nullptr) {
        if (safety->coordinate >= n) {
            throw std::invalid_argument("Invalid reach safety coordinate");
        }
        observe_coordinate(result, check_map(initial, original, n), safety);
    }
    AdaptiveStepProposal history(options.maximum_step, options.growth_interval);
    std::optional<IntegrationDetail::CoordinatedAccuracyController> controller;
    if (accuracy) {
        if (directional || (!symbolic &&
            (!accuracy->local || accuracy->targets.reach || accuracy->targets.endpoint || reconditioning || timed_chart || affine))) {
            throw std::invalid_argument("Coordinated benchmark requires a symbolic trajectory or ordinary interval local-only control");
        }
        controller.emplace(*accuracy);
    }
    std::optional<ValidatedIntegrationStep> previous;
    while (result.elapsed < options.horizon && result.steps < options.maximum_steps) {
        if (options.time_budget_seconds != 0u &&
            result.nanoseconds >= static_cast<double>(options.time_budget_seconds) * 1e9) {
            result.status = "time-limit";
            break;
        }
        const StepSizeType remaining = options.horizon - result.elapsed;
        // In the coordinated path, only the controller owns adaptive
        // duration history. This outer cap enforces the exact horizon.
        auto proposal = !controller && options.step_strategy == "history" ? history.propose(remaining)
                                                                          : min(remaining, options.maximum_step);
        proposal = StepSizeType(FloatDP(proposal, FloatDP::ROUND_DOWNWARD, dp));
        if (!(proposal > StepSizeType(0u))) {
            result.status = "unrepresentable-step";
            break;
        }
        StepSizeType accepted(0u);
        SizeType patches = 0u;
        std::optional<ValidatedIntegrationStep> new_step;
        std::optional<ReconditioningDecision> decision;
        if (options.progress >= 2u || result.steps == 0u) {
            std::cerr << label << " attempting step=" << result.steps + 1u
                      << " T=" << result.elapsed << " cap=" << proposal << std::endl;
        }
        // Snapshot counters outside the measured region. Only emit per-step
        // details for the existing opt-in detailed profiling mode.
        const auto* step_profile = options.progress >= 2u ? IntegrationDetail::ScopedAffineStepProfile::current() : nullptr;
        const auto events_before = step_profile ? step_profile->events : decltype(step_profile->events){};
        // Catch expected numerical failures INSIDE the timer.
        result.nanoseconds += Bench::measure_ns([&] {
            try {
                const auto request = previous
                                       ? ValidatedIntegrationRequest(field, *previous, suggest(proposal))
                                   : timed_chart
                                       ? ValidatedIntegrationRequest(field, initial, initial_time, suggest(proposal), timed_chart->parameters)
                                       : ValidatedIntegrationRequest(field, initial, suggest(proposal), result.elapsed);
                if (reconditioning) {
                    auto prepared = controller->step_reconditioned(configured, request, *reconditioning);
                    decision.emplace(std::move(prepared.decision));
                    if (!prepared.step) {
                        result.status = "reconditioning-blocked";
                        return;
                    }
                    new_step.emplace(std::move(*prepared.step));
                } else {
                    new_step.emplace(controller ? controller->step(configured, request) : configured.step(request));
                }
                accepted = new_step->time_step();
                patches = new_step->reach_models().size();
                Bench::keep_alive(new_step->reach_models());
                Bench::keep_alive(new_step->evolve_model());
                previous = *new_step;
            } catch (const IntegrationDetail::CompositionAccuracyExceeded& error) {
                result.status = "coordinated-budget";
                std::cerr << label << ": " << error.what() << std::endl;
            } catch (const IncompleteFlowException&) {
                result.status = "incomplete";
            } catch (const FlowBoundsException&) {
                result.status = "bounds";
            } catch (const BoundingNotFoundException&) {
                result.status = "bounds";
            } catch (const DomainException& error) {
                result.status = "composition-domain";
                std::cerr << label << ": " << error.what() << std::endl;
            } catch (const FlowTimeStepException& error) {
                result.status = "uncertified";
                std::cerr << label << ": " << error.what() << std::endl;
            }
        });
        if (controller) {
            result.retries += controller->last_attempt().rejected_steps.size();
        }
        if (step_profile) {
            using Event = IntegrationDetail::AffineProfileEvent;
            const auto delta = [&](Event event) {
                const auto index = static_cast<std::size_t>(event);
                return step_profile->events[index] - events_before[index];
            };
            if (delta(Event::TimedBoundCall) != 0u) {
                std::cerr << label << " timed-attempt-profile step=" << result.steps + 1u;
                for (const auto event: {Event::TimedBoundCall, Event::TimedBoundReduced, Event::TimedClockRounded,
                                        Event::TimedNativeStepRejected, Event::TimedAttemptHalved,
                                        Event::PhysicalReachRejected, Event::PhysicalEndpointRejected}) {
                    std::cerr << " " << IntegrationDetail::affine_profile_event_name(event) << "=" << delta(event);
                }
                std::cerr << std::endl;
            }
        }
        if (decision) {
            const bool changed = decision->status == ReconditioningDecisionStatus::Ready;
            if (options.progress >= 2u || changed || result.status != "ok") {
                std::cerr << label << " reconditioning step=" << result.steps + 1u
                          << " status=" << (changed ? "ready" : decision->status == ReconditioningDecisionStatus::ParameterLimitBlocked ? "blocked"
                                                            : decision->status == ReconditioningDecisionStatus::Disabled                ? "disabled"
                                                                                                                                        : "not-required")
                          << " spatial-pressure=" << decision->spatial_pressure
                          << " parameter-pressure=" << decision->parameter_pressure
                          << " source-dimension=" << original.dimension()
                          << " state-error-axes=" << decision->state_error_axes;
                if (decision->plan) {
                    std::cerr << " target-dimension=" << decision->plan->target_domain().dimension()
                              << " retained=" << decision->plan->retained_axes().size()
                              << " appended=" << decision->plan->error_axes();
                }
                std::cerr << std::endl;
            }
            if (changed) {
                original = decision->plan->target_domain();
                ++result.reconditionings;
            }
        }
        if (controller && (options.progress >= 2u || result.status != "ok")) {
            const auto& attempt = controller->last_attempt();
            const auto report_candidate = [&](const IntegrationDetail::CoordinatedAccuracyStepRecord& record,
                                              const std::optional<IntegrationDetail::CoordinatedLocalAccuracyEvidence>& local,
                                              const std::optional<IntegrationDetail::CoordinatedAffineAccuracyStepRecord>& affine_record,
                                              std::size_t candidate_index, const char* status) {
                const auto prefix = label + " coordinated-candidate step=" + std::to_string(result.steps + 1u) +
                                    " candidate=" + std::to_string(candidate_index) + " status=" + status;
                if (local) {
                    const auto& settings = local->proposal;
                    std::cerr << prefix << " native-tolerance=" << settings.step_maximum_error.value()
                              << " sweep-threshold=";
                    if (settings.absolute_sweep_threshold) {
                        std::cerr << Dyadic(*settings.absolute_sweep_threshold);
                    } else {
                        std::cerr << "none";
                    }
                    std::cerr << " sweep-budget=";
                    if (settings.ordinary_sweep_budget) {
                        std::cerr << Dyadic(*settings.ordinary_sweep_budget);
                    } else {
                        std::cerr << "none";
                    }
                    std::cerr << std::endl;
                    const auto report_radii = [&](const std::vector<FloatDP>& radii, const char* branch, std::size_t slab) {
                        for (std::size_t i = 0u; i != radii.size(); ++i) {
                            std::cerr << prefix << " branch=" << branch << " slab=" << slab
                                      << " output=" << i << " native-radius=" << Dyadic(radii[i]) << std::endl;
                        }
                    };
                    for (std::size_t k = 0u; k != local->reaches.size(); ++k) {
                        report_radii(local->reaches[k], "reach", k);
                    }
                    report_radii(local->endpoint, "endpoint", 0u);
                }
                const auto report_branch = [&](const IntegrationDetail::CompositionAccuracyRecord& branch_record,
                                               const char* branch, std::size_t slab) {
                    const auto& allocation = branch_record.allocation;
                    for (std::size_t i = 0u; i != branch_record.composition.attempts.size(); ++i) {
                        const auto& attempts = branch_record.composition.attempts[i];
                        for (std::size_t k = 0u; k != attempts.size(); ++k) {
                            std::cerr << prefix << " branch=" << branch << " slab=" << slab
                                      << " output=" << i << " horner-attempt=" << k
                                      << " total-target=" << Dyadic(allocation.total_targets.at(i))
                                      << " local-radius=" << Dyadic(allocation.local_errors.at(i))
                                      << " horner-target=" << Dyadic(allocation.horner_targets.at(i))
                                      << " horner-error=" << Dyadic(attempts[k].raw())
                                      << " threshold=" << Dyadic(branch_record.composition.thresholds.at(i).at(k))
                                      << " terms=" << branch_record.composition.terms.at(i).at(k) << std::endl;
                        }
                    }
                    for (std::size_t i = 0u; i != branch_record.certified_scalar_errors.size(); ++i) {
                        std::cerr << prefix << " branch=" << branch << " slab=" << slab << " output=" << i
                                  << " certified-total=" << Dyadic(branch_record.certified_scalar_errors[i]) << std::endl;
                    }
                };
                for (std::size_t k = 0u; k != record.reaches.size(); ++k) {
                    report_branch(record.reaches[k], "reach", k);
                }
                if (record.endpoint) {
                    report_branch(*record.endpoint, "endpoint", 0u);
                }
                const auto report_affine = [&](const IntegrationDetail::AffineCompositionAccuracyRecord& branch_record,
                                               const char* branch, std::size_t slab) {
                    const auto& evidence = branch_record.composition;
                    const auto key = prefix + " branch=" + branch + " slab=" + std::to_string(slab);
                    for (std::size_t j = 0u; j != branch_record.native_local_errors.size(); ++j) {
                        std::cerr << key << " native-output=" << j
                                  << " native-local=" << Dyadic(branch_record.native_local_errors[j])
                                  << " native-horner-target=" << Dyadic(branch_record.native_horner_targets.at(j)) << std::endl;
                    }
                    for (std::size_t j = 0u; j != evidence.local.attempts.size(); ++j) {
                        const auto& attempts = evidence.local.attempts[j];
                        for (std::size_t k = 0u; k != attempts.size(); ++k) {
                            std::cerr << key << " native-output=" << j << " horner-attempt=" << k
                                      << " horner-error=" << Dyadic(attempts[k].raw())
                                      << " threshold=" << Dyadic(evidence.local.thresholds.at(j).at(k))
                                      << " terms=" << evidence.local.terms.at(j).at(k) << std::endl;
                        }
                    }
                    for (std::size_t i = 0u; i != branch_record.mapped_local_errors.size(); ++i) {
                        std::cerr << key << " physical-output=" << i
                                  << " total-target=" << Dyadic(branch_record.physical_targets.at(i))
                                  << " allocated-mapped-local=" << Dyadic(branch_record.mapped_local_errors[i]) << std::endl;
                    }
                    if (evidence.physical_certified) {
                        for (std::size_t i = 0u; i != evidence.physical_total_error.size(); ++i) {
                            std::cerr << key << " physical-output=" << i
                                      << " physical-local=" << Dyadic(evidence.physical_local_error.at(i))
                                      << " physical-horner=" << Dyadic(evidence.physical_horner_error.at(i))
                                      << " physical-mapped-scalar=" << Dyadic(evidence.physical_mapped_scalar_error.at(i))
                                      << " physical-arithmetic=" << Dyadic(evidence.physical_output_arithmetic.at(i))
                                      << " physical-conditioning=" << Dyadic(evidence.physical_conditioning_error.at(i))
                                      << " physical-total=" << Dyadic(evidence.physical_total_error[i])
                                      << " branch-accepted=" << branch_record.accepted << std::endl;
                        }
                    }
                };
                if (affine_record) {
                    for (std::size_t k = 0u; k != affine_record->reaches.size(); ++k) {
                        report_affine(affine_record->reaches[k], "reach", k);
                    }
                    if (affine_record->endpoint) {
                        report_affine(*affine_record->endpoint, "endpoint", 0u);
                    }
                }
            };
            for (std::size_t k = 0u; k != attempt.rejected_steps.size(); ++k) {
                const auto& rejected = attempt.rejected_steps[k];
                std::cerr << label << " coordinated-reject step=" << result.steps + 1u
                          << " candidate=" << k << " local-h=" << rejected.duration
                          << " next-cap=" << rejected.next_cap
                          << " retry=" << (rejected.retry == IntegrationDetail::CoordinatedAccuracyRetry::LocalRetuning ? "retune" : "shorter")
                          << " reason=" << (rejected.reason == IntegrationDetail::CompositionAccuracyFailure::LocalError ? "local" : rejected.reason == IntegrationDetail::CompositionAccuracyFailure::HornerError ? "horner"
                                                                                                                                                                                                                   : "physical")
                          << " output=" << rejected.output
                          << " coordinates=" << (rejected.coordinates == IntegrationDetail::CompositionAccuracyCoordinates::Native ? "native" : "physical") << std::endl;
                report_candidate(rejected.record, rejected.local, rejected.affine_record, k, "rejected");
            }
            std::cerr << label << " coordinated-step step=" << result.steps + 1u
                      << " T=" << result.elapsed << " requested-cap=" << proposal
                      << " dispatched-cap=" << attempt.dispatched_duration.value_or(StepSizeType(0u))
                      << " local-h=" << attempt.local_duration.value_or(StepSizeType(0u))
                      << " accepted-h=" << accepted << " status=" << result.status
                      << " retries=" << attempt.rejected_steps.size()
                      << " affine-prediction-reused=" << attempt.reused_affine_prediction
                      << " affine-prediction-published=" << attempt.published_affine_prediction
                      << " affine-scalar-reused=" << attempt.reused_affine_scalar
                      << " affine-scalar-published=" << attempt.published_affine_scalar << std::endl;
            report_candidate(attempt.record, attempt.local, attempt.affine_record, attempt.rejected_steps.size(),
                             attempt.accepted ? "accepted" : "failed");
        }
        if (options.profile_enabled && options.progress >= 2u && symbolic && !affine) {
            report_symbolic_samples(label, result.steps + 1u, result.elapsed, proposal, accepted, result.status);
        }
        if (result.status != "ok") {
            std::cerr << label << " failed at T=" << result.elapsed << " cap=" << proposal
                      << " status=" << result.status << std::endl;
            break;
        }
        if (!(accepted > StepSizeType(0u)) || accepted > proposal || patches == 0u) {
            throw std::runtime_error("Invalid accepted carried affine step");
        }
        if (expected_common.has_value())
            Bench::require_implementation_path(*new_step, *expected_common);
        if (controller && accuracy->local && !accuracy->targets.reach && !accuracy->targets.endpoint) {
            const auto radius = ApplicationBenchmark::certified_carried_local_error(*controller, n);
            if (!result.maximum_local_error || radius > *result.maximum_local_error)
                result.maximum_local_error = radius;
        }
        if (new_step->has_affine_continuation() != affine ||
            (new_step->symbolic_continuation() != nullptr) != symbolic ||
            new_step->initial_time() != initial_time + result.elapsed ||
            !new_step->reach_time_index() || *new_step->reach_time_index() != original.dimension() ||
            (timed_chart && (!new_step->has_explicit_time() ||
                             !(new_step->constant_parameter_domain() == timed_chart->parameters)))) {
            throw std::runtime_error("Configured result did not carry its requested frame, remainder or time");
        }
        if (affine) {
            const auto& frame = *new_step->affine_continuation();
            if (frame.strategy != configured.affine_preconditioning().value() ||
                !(frame.state.parameter_domain() == original)) {
                throw std::runtime_error("Configured affine frame changed the carried domain");
            }
        }
        if (!new_step->directional_continuations().empty()) {
            if (!directional) {
                throw std::runtime_error("Unexpected directional continuation");
            }
            ++result.directional_steps;
        }
        for (const auto& map: new_step->reach_models()) {
            const auto domain = map.domain();
            const auto reach_bounds = check_map(map, product(original, domain[original.dimension()]), n);
            observe_coordinate(result, reach_bounds, safety);
            if (expected_common.has_value())
                result.reach_boxes.push_back({domain, reach_bounds});
        }
        check_map(new_step->evolve_model(), original, n);
        result.endpoint = new_step->evolve_model();
        if (options.profile_enabled && options.progress >= 2u) {
            const auto& endpoint = native(result.endpoint);
            SizeType terms = 0u;
            SizeType maximum_total_degree = 0u;
            for (SizeType i = 0u; i != endpoint.result_size(); ++i) {
                terms += static_cast<SizeType>(endpoint.model(i).number_of_terms());
                maximum_total_degree = std::max(maximum_total_degree, static_cast<SizeType>(endpoint.model(i).degree()));
            }
            std::cerr << label << " endpoint step=" << result.steps + 1u
                      << " total-terms=" << terms << " max-total-degree=" << maximum_total_degree
                      << " parameters=" << original.dimension()
                      << " remainder=" << endpoint.error().raw()
                      << " sweeper=" << endpoint.properties() << std::endl;
            if (affine) {
                const auto& carried_frame = new_step->affine_continuation()->state;
                const auto& normalized = native(carried_frame.normalised_mapping());
                SizeType normalized_terms = 0u;
                SizeType normalized_degree = 0u;
                for (SizeType i = 0u; i != normalized.result_size(); ++i) {
                    normalized_terms += static_cast<SizeType>(normalized.model(i).number_of_terms());
                    normalized_degree = std::max(normalized_degree, static_cast<SizeType>(normalized.model(i).degree()));
                }
                std::cerr << label << " affine endpoint step=" << result.steps + 1u
                          << " normalized-terms=" << normalized_terms
                          << " normalized-max-total-degree=" << normalized_degree
                          << " normalized-remainder=" << normalized.error().raw()
                          << " normalized-sweeper=" << normalized.properties() << std::endl;
                if (const auto* symbolic_frame = carried_frame.symbolic_mapping()) {
                    std::cerr << label << " affine symbolic endpoint step=" << result.steps + 1u
                              << " native-local-sweeper=" << symbolic_frame->local.polynomial_part().properties()
                              << " local-generators=" << symbolic_frame->local.symbolic_remainder().number_of_generators()
                              << std::endl;
                }
            }
            if (const auto* symbolic_step = new_step->symbolic_continuation()) {
                const auto& carried = symbolic_step->evolve_model();
                const auto& polynomial = carried.polynomial_part();
                SizeType polynomial_terms = 0u;
                for (SizeType i = 0u; i != polynomial.result_size(); ++i) {
                    polynomial_terms += static_cast<SizeType>(polynomial.model(i).number_of_terms());
                }
                std::cerr << label << " symbolic endpoint step=" << result.steps + 1u
                          << " polynomial-terms=" << polynomial_terms
                          << " generators=" << carried.symbolic_remainder().number_of_generators()
                          << " sweeper=" << polynomial.properties() << std::endl;
            }
        }
        result.last = std::move(new_step);
        if (!controller && options.step_strategy == "history") {
            history.accept(proposal, accepted);
        }
        // Record outside the step timer; preserve the exact dyadic schedule.
        if (expected_common.has_value()) {
            const auto dispatched = controller ? controller->last_attempt().dispatched_duration.value_or(proposal) : proposal;
            const SizeType retries = controller ? controller->last_attempt().rejected_steps.size() : 0u;
            result.work.push_back({proposal, dispatched, accepted, patches, retries});
        }
        result.elapsed += accepted;
        ++result.steps;
        result.patches += patches;
        if (result.steps == 1u || accepted < result.minimum_step) {
            result.minimum_step = accepted;
        }
        if (accepted > result.maximum_step) {
            result.maximum_step = accepted;
        }
        if (options.progress >= 2u || (options.progress == 1u &&
                                       ((result.steps & (result.steps - 1u)) == 0u || result.elapsed == options.horizon))) {
            std::cerr << label << " steps=" << result.steps << " T=" << result.elapsed.get_d()
                      << " h=" << accepted.get_d() << " combined_s=" << result.nanoseconds / 1e9 << std::endl;
        }
    }
    if (result.status == "ok" && result.elapsed != options.horizon) {
        result.status = "step-limit";
    }
    return result;
}

struct Configuration {
    std::unique_ptr<IntegratorBase> solver;
    std::string name;
    bool affine;
    bool symbolic;
    bool directional;
    std::optional<bool> expected_common = std::nullopt;
    std::string pair_key{};
};

template<class Options>
void measure_configurations(const std::string& problem, const ValidatedVectorMultivariateFunction& field,
                            const Patch& initial, const Options& options, const Bench::Runner& runner,
                            bool check_mass, Bench::Report& timings, Bench::Table& quality,
                            const std::vector<Configuration>& configurations,
                            const CoordinateUpperLimit* safety = nullptr,
                            const std::optional<IntegrationDetail::CoordinatedAccuracyConfiguration>& accuracy = std::nullopt,
                            const std::optional<TimedChart>& timed_chart = std::nullopt,
                            const std::optional<AdaptiveReconditioningPolicy>& reconditioning = std::nullopt) {
    struct PairWork {
        std::string status;
        StepSizeType elapsed;
        std::vector<Bench::CarriedStepWork> work;
        ExactBoxType endpoint_box;
        std::optional<FloatDP> maximum_local_error;
        std::vector<Bench::CarriedReachBox> reach_boxes;
        IntegrationDetail::AffineStepProfile profile;
        unsigned profile_rounds = 0u;
        bool profile_signature_stable = true;
    };
    std::map<std::string, PairWork> legacy_work;
    for (const auto& configuration: configurations) {
        const std::string label = problem + "/" + configuration.name + (accuracy ? "/coordinated" : "");
        if (options.profile_enabled && options.progress >= 2u) {
            // The local patch factory is distinct from an explicitly supplied
            // initial patch; expose both policies outside the measured rounds.
            const auto local_identity = configuration.solver->function_factory().create_identity(initial.domain());
            std::cerr << label << " local-factory-sweeper=" << native(local_identity).properties()
                      << " carried-sweeper=" << native(initial).properties() << std::endl;
        }
        Result result(initial);
        std::optional<Result> expected;
        Bench::Samples samples;
        unsigned round = 0u;
        IntegrationDetail::AffineStepProfile affine_profile;
        IntegrationDetail::AffineStepProfile measured_profile;
        IntegrationDetail::AffineStepProfile first_measured_profile;
        unsigned profile_rounds = 0u;
        bool have_first_measured_profile = false;
        bool profile_signature_stable = true;
        IntegrationDetail::SweepingStepProfile sweeping_profile;
        (void)runner.run(label, options.samples, [&] {
                result = Result(initial);
                affine_profile = IntegrationDetail::AffineStepProfile{};
                sweeping_profile = IntegrationDetail::SweepingStepProfile{};
                if (options.profile_enabled && options.progress >= 2u &&
                    configuration.symbolic && !configuration.affine) {
                    sweeping_profile.enable_symbolic_samples();
                }
                std::cerr << label << " round=" << round+1u
                          << " horizon=" << options.horizon << " early-cutoff=on";
                if (timed_chart) {
                    std::cerr << " initial-time=" << timed_chart->initial_time
                              << " fixed-parameters=" << timed_chart->parameters;
                }
                std::cerr << " starting" << std::endl; }, [&] {
                const IntegrationDetail::ScopedAffineStepProfile scope(options.profile_enabled ? &affine_profile : nullptr);
                const IntegrationDetail::ScopedSweepingStepProfile sweeping_scope(options.profile_enabled ? &sweeping_profile : nullptr);
                result = trajectory(field, initial, options, *configuration.solver, label, safety,
                                    configuration.affine, configuration.symbolic, configuration.directional, accuracy, timed_chart,
                                    reconditioning, configuration.expected_common); }, [&] {
                if (expected && options.time_budget_seconds == 0u) {
                    if (expected->status != result.status || expected->elapsed != result.elapsed ||
                        expected->steps != result.steps || expected->patches != result.patches ||
                        expected->retries != result.retries ||
                        expected->maximum_local_error != result.maximum_local_error ||
                        !Bench::same_carried_reach_boxes(expected->reach_boxes, result.reach_boxes) ||
                        Bench::first_carried_work_difference(expected->work, result.work).has_value() ||
                        expected->directional_steps != result.directional_steps ||
                        expected->reconditionings != result.reconditionings ||
                        !(expected->endpoint.domain() == result.endpoint.domain()) ||
                        expected->reach_coordinate_upper.has_value() != result.reach_coordinate_upper.has_value() ||
                        (result.reach_coordinate_upper.has_value() &&
                         expected->reach_coordinate_upper->get_d() != result.reach_coordinate_upper->get_d()) ||
                        !(cast_exact_box(UpperBoxType(expected->endpoint.range())) ==
                          cast_exact_box(UpperBoxType(result.endpoint.range())))) {
                        throw std::runtime_error("Carried affine results changed across measured rounds");
                    }
                } else { expected = result; }
                std::cerr << label << " round=" << round+1u << " status=" << result.status
                          << " T=" << result.elapsed << " steps=" << result.steps
                          << " combined_s=" << result.nanoseconds/1e9
                          << " reconditionings=" << result.reconditionings
                          << " final-parameters=" << result.endpoint.argument_size() << std::endl;
                if (round >= runner.warmups()) {
                    samples.add(result.nanoseconds);
                    if (options.profile_enabled) {
                        for (std::size_t i = 0u; i != affine_profile.stage_count; ++i) {
                            const auto& measurement = affine_profile.measurements[i];
                            if (measurement.calls == 0u) { continue; }
                            std::cerr << label << " profile round=" << round-runner.warmups()+1u
                                << " stage=" << IntegrationDetail::affine_profile_stage_name(
                                    static_cast<IntegrationDetail::AffineProfileStage>(i))
                                << " calls=" << measurement.calls
                                << " seconds=" << number(measurement.seconds) << std::endl;
                        }
                        for (std::size_t i = 0u; i != sweeping_profile.stage_count; ++i) {
                            using SweepingDetail::Reason;
                            const auto& data = sweeping_profile.stages[i];
                            const auto& degree_bucket = data.bucket(Reason::Degree);
                            const auto& magnitude = data.bucket(Reason::Magnitude);
                            const auto& other = data.bucket(Reason::Other);
                            const auto& early = data.bucket(Reason::EarlyCutoff);
                            std::cerr << label << " sweeping-profile round=" << round-runner.warmups()+1u
                                << " stage=" << IntegrationDetail::sweeping_stage_name(static_cast<IntegrationDetail::SweepingStage>(i))
                                << " entries=" << sweeping_profile.entries[i]
                                << " sweeps=" << data.sweeps
                                << " sweep_charge=" << number(data.sweep_charge.raw().get_d())
                                << " degree_charge=" << number(degree_bucket.charge.raw().get_d())
                                << " degree_terms=" << degree_bucket.terms
                                << " magnitude_charge=" << number(magnitude.charge.raw().get_d())
                                << " magnitude_terms=" << magnitude.terms
                                << " other_charge=" << number(other.charge.raw().get_d())
                                << " other_terms=" << other.terms
                                << " early_charge=" << number(early.charge.raw().get_d())
                                << " early_seed_terms=" << early.terms
                                << " early_pairs=" << early.pairs
                                << " budget_sweeps=" << data.budget_sweeps
                                << " mandatory_budget_exceeded=" << data.mandatory_budget_exceeded
                                << " precision_mismatches=" << data.precision_mismatches << std::endl;
                            const auto& composition = sweeping_profile.compositions[i];
                            std::cerr << label << " composition-error-profile round=" << round-runner.warmups()+1u
                                << " stage=" << IntegrationDetail::sweeping_stage_name(static_cast<IntegrationDetail::SweepingStage>(i))
                                << " compositions=" << composition.compositions
                                << " input_error_max=" << number(composition.input_error_max.raw().get_d())
                                << " outer_error_max=" << number(composition.outer_error_max.raw().get_d())
                                << " evaluation_error_max=" << number(composition.evaluation_error_max.raw().get_d())
                                << " result_error_max=" << number(composition.result_error_max.raw().get_d())
                                << " fmas=" << composition.fmas
                                << " fma_product_roundoff=" << number(composition.fma_product_roundoff.raw().get_d())
                                << " fma_propagated_charge=" << number(composition.fma_propagated_charge.raw().get_d())
                                << " precision_mismatches=" << composition.precision_mismatches << std::endl;
                        }
                        for (std::size_t i = 0u; i != affine_profile.event_count; ++i) {
                            if (affine_profile.events[i] == 0u) { continue; }
                            std::cerr << label << " profile round=" << round-runner.warmups()+1u
                                << " event=" << IntegrationDetail::affine_profile_event_name(
                                    static_cast<IntegrationDetail::AffineProfileEvent>(i))
                                << " calls=" << affine_profile.events[i] << std::endl;
                        }
                        if (!have_first_measured_profile) {
                            first_measured_profile = affine_profile;
                            have_first_measured_profile = true;
                        } else if (!Bench::same_carried_profile_counts(first_measured_profile, affine_profile)) {
                            profile_signature_stable = false;
                        }
                        Bench::accumulate_carried_profile_counts(measured_profile, affine_profile);
                        ++profile_rounds;
                    }
                }
                ++round; });
        const auto bounds = UpperBoxType(result.endpoint.range());
        if (!configuration.pair_key.empty()) {
            const auto endpoint_box = cast_exact_box(bounds);
            if (!configuration.expected_common.has_value())
                throw std::logic_error("Paired carried configuration lacks a dispatch identity");
            if (!*configuration.expected_common) {
                if (!legacy_work.emplace(configuration.pair_key,
                    PairWork{result.status, result.elapsed, result.work, endpoint_box, result.maximum_local_error,
                             result.reach_boxes, measured_profile, profile_rounds, profile_signature_stable}).second)
                    throw std::logic_error("Duplicate legacy carried comparison key");
            } else {
                const auto legacy = legacy_work.find(configuration.pair_key);
                if (legacy == legacy_work.end())
                    throw std::logic_error("Missing legacy carried comparison partner");
                const auto difference = Bench::first_carried_work_difference(legacy->second.work, result.work);
                const bool complete = legacy->second.status == "ok" && result.status == "ok" &&
                                      legacy->second.elapsed == options.horizon && result.elapsed == options.horizon;
                std::cerr << problem << "/" << configuration.pair_key << " paired-work"
                          << " legacy-status=" << legacy->second.status << " common-status=" << result.status
                          << " legacy-T=" << legacy->second.elapsed << " common-T=" << result.elapsed
                          << " legacy-steps=" << legacy->second.work.size() << " common-steps=" << result.work.size()
                          << " schedule=" << (!complete ? "incomplete" : difference ? "different" : "matched-observed")
                          << " first-different-step=";
                if (difference) std::cerr << *difference + 1u;
                else std::cerr << "none";
                std::cerr << " internal-work-and-quality=not-established" << std::endl;
                const auto radius_text = [](const std::optional<FloatDP>& radius) {
                    return radius ? number(radius->get_d()) : std::string("unavailable");
                };
                std::cerr << problem << "/" << configuration.pair_key << " paired-quality"
                          << " endpoint-box=" << (complete
                              ? Bench::compare_carried_endpoint_boxes(legacy->second.elapsed,
                                    legacy->second.endpoint_box, result.elapsed, endpoint_box)
                              : "incomplete")
                          << " legacy-max-local-radius=" << radius_text(legacy->second.maximum_local_error)
                          << " common-max-local-radius=" << radius_text(result.maximum_local_error)
                          << " local-radius-scope=" << (complete && !difference ? "matched-observed-schedule" : "different-or-incomplete-schedule")
                          << " fibrewise-quality=not-established" << std::endl;
                std::cerr << problem << "/" << configuration.pair_key << " paired-reach-boxes";
                if (!complete) {
                    std::cerr << " status=incomplete";
                } else if (difference) {
                    std::cerr << " status=different-observed-schedule";
                } else {
                    const auto reach = Bench::compare_carried_reach_boxes(legacy->second.reach_boxes,
                                                                         result.reach_boxes);
                    if (!reach) {
                        std::cerr << " status=different-slab-layout";
                    } else {
                        std::cerr << " status=compared"
                                  << " equal=" << reach->equal
                                  << " common-inside-legacy=" << reach->common_inside
                                  << " legacy-inside-common=" << reach->legacy_inside
                                  << " incomparable=" << reach->incomparable;
                    }
                }
                std::cerr << " fibrewise-quality=not-established" << std::endl;
                std::cerr << problem << "/" << configuration.pair_key << " paired-instrumented-work";
                if (!options.profile_enabled) {
                    std::cerr << " status=profiling-disabled";
                } else if (!complete || difference) {
                    std::cerr << " status=unmatched-observed-schedule";
                } else if (options.time_budget_seconds != 0u) {
                    std::cerr << " status=time-budgeted-rounds";
                } else if (legacy->second.profile_rounds == 0u ||
                           legacy->second.profile_rounds != profile_rounds) {
                    std::cerr << " status=different-profile-round-count"
                              << " legacy-rounds=" << legacy->second.profile_rounds
                              << " common-rounds=" << profile_rounds;
                } else if (!legacy->second.profile_signature_stable || !profile_signature_stable) {
                    std::cerr << " status=unstable-profile-count-signature"
                              << " legacy-stable=" << legacy->second.profile_signature_stable
                              << " common-stable=" << profile_signature_stable
                              << " measured-rounds=" << profile_rounds;
                } else {
                    const auto counts = Bench::compare_carried_profile_counts(legacy->second.profile,
                                                                              measured_profile);
                    std::cerr << " status=" << (counts.equal() ? "matched-instrumented-counts"
                                                               : "different-instrumented-counts")
                              << " measured-rounds=" << profile_rounds
                              << " stage-differences=" << counts.stage_differences
                              << " event-differences=" << counts.event_differences
                              << " legacy-stage-calls=" << counts.legacy_stage_calls
                              << " common-stage-calls=" << counts.common_stage_calls
                              << " legacy-events=" << counts.legacy_event_calls
                              << " common-events=" << counts.common_event_calls
                              << " scope=instrumented-stage-invocations-and-events"
                              << " arithmetic-operations=untracked" << std::endl;
                    for (std::size_t i = 0u; i != IntegrationDetail::AffineStepProfile::stage_count; ++i) {
                        const auto lhs = legacy->second.profile.measurements[i].calls;
                        const auto rhs = measured_profile.measurements[i].calls;
                        if (lhs != rhs)
                            std::cerr << problem << "/" << configuration.pair_key
                                      << " paired-stage-count stage="
                                      << IntegrationDetail::affine_profile_stage_name(
                                             static_cast<IntegrationDetail::AffineProfileStage>(i))
                                      << " legacy=" << lhs << " common=" << rhs << std::endl;
                    }
                    for (std::size_t i = 0u; i != IntegrationDetail::AffineStepProfile::event_count; ++i) {
                        const auto lhs = legacy->second.profile.events[i];
                        const auto rhs = measured_profile.events[i];
                        if (lhs != rhs)
                            std::cerr << problem << "/" << configuration.pair_key
                                      << " paired-event-count event="
                                      << IntegrationDetail::affine_profile_event_name(
                                             static_cast<IntegrationDetail::AffineProfileEvent>(i))
                                      << " legacy=" << lhs << " common=" << rhs << std::endl;
                    }
                }
                legacy_work.erase(legacy);
            }
        }
        timings.add_row({problem, configuration.name, result.status, number(result.elapsed.get_d())},
                        Bench::summarize(samples));
        FloatDP width(0u, dp);
        for (SizeType i = 0u; i != bounds.dimension(); ++i) {
            const auto interval = cast_singleton(bounds[i]);
            width = max(width, sub(up, interval.upper_raw(), interval.lower_raw()));
        }
        std::ostringstream endpoint_text;
        endpoint_text << bounds;
        std::string mass_lower = "-", mass_upper = "-", mass_width = "-", verified = "-";
        if (check_mass) {
            const auto values = native(result.endpoint)(Vector<FloatDPBounds>(result.endpoint.argument_size(), FloatDPBounds(0u, dp)));
            const auto mass = values[0u] + values[1u] + values[2u];
            const auto mw = sub(up, mass.upper_raw(), mass.lower_raw());
            mass_lower = number(mass.lower_raw().get_d());
            mass_upper = number(mass.upper_raw().get_d());
            mass_width = number(mw.get_d());
            const FloatDP limit = (FloatDPBounds(1u, dp) / FloatDPBounds(100000u, dp)).lower_raw();
            verified = result.status == "ok" && definitely(refines(FloatDPBounds(1u, dp), mass)) &&
                               mw < limit
                         ? "yes"
                         : "no";
        }
        // The coordinate hull remains comparable with historical measurements.
        // In addition, evaluate the actual native linear observable before
        // boxing the remainder, and report any separately certified direction.
        using X = FloatDPBounds;
        const auto interval_width = [](const X& interval) {
            return number(sub(up, interval.upper_raw(), interval.lower_raw()).get_d());
        };
        std::string generators = "-", direction_text = "-", direction_width = "-", direct_width = "-";
        std::string projected_mass_width = "-", certified_mass_width = "-", certified_mass_verified = "-";
        const auto* symbolic_result = result.last ? result.last->symbolic_continuation() : nullptr;
        const List<DirectionalContinuation> empty_certificates;
        const auto& directional_results = result.last ? result.last->directional_continuations() : empty_certificates;
        if (symbolic_result != nullptr) {
            generators = std::to_string(symbolic_result->evolve_model().symbolic_remainder().number_of_generators());
        }
        const auto project = [&](const Matrix<X>& row) {
            if (symbolic_result != nullptr) {
                return cast_singleton(symbolic_result->evolve_model().linear_image(row).range()[0u]);
            }
            return cast_singleton((row * native(result.endpoint)).range()[0u]);
        };
        for (const auto& certificate: directional_results) {
            std::ostringstream stream;
            stream << certificate.direction;
            const auto enclosure = cast_singleton(certificate.evolve_model.range());
            const auto append = [](std::string& column, const std::string& value) {
                if (column == "-") {
                    column = value;
                } else {
                    column += "; " + value;
                }
            };
            append(direction_text, stream.str());
            append(direction_width, interval_width(enclosure));
            append(direct_width, interval_width(project(certificate.direction)));
        }
        if (check_mass) {
            Matrix<X> mass_row(1u, 3u, X(1u, dp));
            const X projected = project(mass_row);
            projected_mass_width = interval_width(projected);
            X certified = projected;
            for (const auto& certificate: directional_results) {
                const auto& row = certificate.direction;
                const X scale = row[0u][0u];
                if (scale.lower_raw() == scale.upper_raw() &&
                    scale.lower_raw() != FloatDP(0u, dp) &&
                    row[0u][1u].lower_raw() == scale.lower_raw() && row[0u][1u].upper_raw() == scale.upper_raw() &&
                    row[0u][2u].lower_raw() == scale.lower_raw() && row[0u][2u].upper_raw() == scale.upper_raw()) {
                    const X candidate = cast_singleton(certificate.evolve_model.range()) / scale;
                    if (sub(up, candidate.upper_raw(), candidate.lower_raw()) <
                        sub(up, certified.upper_raw(), certified.lower_raw())) {
                        certified = candidate;
                    }
                }
            }
            certified_mass_width = interval_width(certified);
            const FloatDP limit = (X(1u, dp) / X(100000u, dp)).lower_raw();
            certified_mass_verified = result.status == "ok" && definitely(refines(X(1u, dp), certified)) &&
                                              sub(up, certified.upper_raw(), certified.lower_raw()) < limit
                                        ? "yes"
                                        : "no";
        }
        std::string reach_upper = "-", safety_verified = "-";
        if (safety != nullptr) {
            const auto coordinate_bounds = cast_singleton(bounds[safety->coordinate]);
            const auto coordinate_width = sub(up, coordinate_bounds.upper_raw(), coordinate_bounds.lower_raw());
            const bool safe = result.status == "ok" && result.elapsed == options.horizon &&
                              result.reach_coordinate_upper.has_value() && *result.reach_coordinate_upper < safety->limit;
            if (result.reach_coordinate_upper) {
                reach_upper = number(result.reach_coordinate_upper->get_d());
            }
            safety_verified = safe ? "yes" : "not-proved";
            std::cerr << label << " reach-safety coordinate=" << safety->coordinate + 1u
                      << " upper=" << number(result.reach_coordinate_upper->get_d())
                      << " strict-limit=" << number(safety->limit.get_d())
                      << " endpoint-coordinate-width=" << number(coordinate_width.get_d())
                      << " verified=" << (safe ? "yes" : "not-proved") << std::endl;
        }
        const double mean = result.steps == 0u ? 0.0 : result.elapsed.get_d() / static_cast<double>(result.steps);
        quality.add_row({problem, configuration.name, result.status, number(result.elapsed.get_d()),
                         std::to_string(result.steps), std::to_string(result.retries), std::to_string(result.patches), number(result.minimum_step.get_d()),
                         number(mean), number(result.maximum_step.get_d()), number(width.get_d()),
                         number(native(result.endpoint).error().raw().get_d()),
                         result.maximum_local_error ? number(result.maximum_local_error->get_d()) : "-",
                         mass_lower, mass_upper, mass_width,
                         verified, endpoint_text.str(), generators, std::to_string(result.directional_steps),
                         direction_text, direct_width, direction_width, projected_mass_width,
                         certified_mass_width, certified_mass_verified, reach_upper, safety_verified});
    }
}

//! \brief Compare the complete ordinary carried transaction using the existing application solver.
template<class Options>
void compare_ordinary(const std::string& problem, const ValidatedVectorMultivariateFunction& field,
                      const Patch& initial, const Options& options, const Bench::Runner& runner,
                      const IntegratorInterface& prototype, const std::string& method,
                      double tolerance, bool check_mass, Bench::Report& timings, Bench::Table& quality) {
    std::vector<Configuration> configurations;
    for (bool symbolic : {false, true}) {
        if (options.policy != "all" && options.policy != (symbolic ? "symbolic" : "interval")) continue;
        auto paths = Bench::make_ordinary_carried_path_trials(prototype, options.path, symbolic, options.generator_budget);
        const std::string policy = symbolic ? "symbolic-" + std::to_string(options.generator_budget) : "interval";
        for (auto& path : paths) {
            configurations.push_back(Configuration{std::move(path.solver), method + "/" + path.name + "/" + policy,
                                                   false, symbolic, false, path.name == "common",
                                                   options.path == "paired" ? method + "/" + policy : std::string{}});
        }
    }
    std::optional<CoordinatedDurationConfiguration> duration;
    if (options.step_strategy == "history")
        duration.emplace(CoordinatedDurationConfiguration{options.maximum_step, options.growth_interval});
    const auto accuracy = ApplicationBenchmark::carried_local_accuracy(tolerance, duration);
    measure_configurations(problem, field, initial, options, runner, check_mass, timings, quality,
                           configurations, nullptr, accuracy);
}

template<class Options>
void compare(const std::string& problem, const ValidatedVectorMultivariateFunction& field,
             const Patch& initial, const Options& options, const Bench::Runner& runner,
             double tolerance, bool check_mass, Bench::Report& timings, Bench::Table& quality,
             const CoordinateUpperLimit* safety = nullptr, bool unified_sweeper = false,
             const Sweeper<FloatDP>* local_sweeper_override = nullptr,
             const std::optional<IntegrationDetail::CoordinatedAccuracyConfiguration>& accuracy = std::nullopt,
             const std::optional<TimedChart>& timed_chart = std::nullopt,
             const std::optional<AffinePreconditioningStrategy>& orientation = std::nullopt,
             const std::optional<AdaptiveReconditioningPolicy>& reconditioning = std::nullopt,
             GradedTaylorSeriesAffineEvaluation affine_evaluation = GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION) {
    const StepMaximumError error(tolerance);
    const ExactDouble physical_error(tolerance);
    GradedTaylorSeriesIntegrator gronwall(error), gronwall_patch(error), series(error),
        series_physical(error), series_original(error), series_original_physical(error),
        series_physical_endpoint(error), gronwall_series(error), gronwall_series_physical(error);
    for (auto* solver: {&gronwall, &gronwall_patch, &series, &series_physical, &series_original, &series_original_physical, &series_physical_endpoint, &gronwall_series, &gronwall_series_physical}) {
        solver->set_minimum_spacial_order(5u);
        solver->set_maximum_spacial_order(5u);
        solver->set_minimum_temporal_order(5u);
        solver->set_maximum_temporal_order(5u);
        solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, physical_error);
    }
    gronwall.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
    gronwall_patch.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
    gronwall_patch.set_candidate_construction(GradedTaylorSeriesCandidate::TAYLOR_PATCH);
    series_physical.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    series_original.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    series_original_physical.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    series_original_physical.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    series_physical_endpoint.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    series_physical_endpoint.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    series_physical_endpoint.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    gronwall_series.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
    gronwall_series.set_candidate_construction(GradedTaylorSeriesCandidate::TAYLOR_PATCH);
    gronwall_series.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    gronwall_series.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    gronwall_series.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    gronwall_series_physical.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
    gronwall_series_physical.set_candidate_construction(GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH);
    gronwall_series_physical.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    gronwall_series_physical.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    gronwall_series_physical.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    auto gronwall_series_degree15 = gronwall_series_physical;
    gronwall_series_degree15.set_gronwall_residual_evaluation_degree(15u);
    const GradedTaylorSeriesIntegrator* solvers[] = {&gronwall, &gronwall_patch, &series,
                                                     &series_physical, &series_original, &series_original_physical, &series_physical_endpoint, &gronwall_series,
                                                     &gronwall_series_physical, &gronwall_series_degree15};
    const char* names[] = {"configured-qr-gronwall", "configured-qr-gronwall-patch", "configured-qr-series",
                           "configured-qr-series-physical", "configured-qr-series-original", "configured-qr-series-original-physical",
                           "configured-qr-series-physical-endpoint", "configured-qr-gronwall-series", "configured-qr-gronwall-series-physical", "configured-qr-gronwall-series-degree15"};
    const char* selectors[] = {"affine-gronwall", "affine-gronwall-patch", "affine-series",
                               "affine-series-physical", "affine-series-original", "affine-series-original-physical", "affine-series-physical-endpoint", "affine-gronwall-series", "affine-gronwall-series-physical", "affine-gronwall-series-degree15"};
    std::vector<Configuration> configurations;
    const bool matrix = options.integrator == "continuation-comparison";
    const bool reference_matrix = options.integrator == "continuation-reference-comparison";
    const bool ordinary = options.integrator == "ordinary-comparison" ||
                          options.integrator == "taylor-picard" ||
                          options.integrator == "graded-taylor-picard" ||
                          options.integrator == "graded-taylor-series" ||
                          options.integrator == "exponential-series";
    const bool controlled_qr = options.integrator == "graded-taylor-series-qr";
    if (ordinary || controlled_qr) {
        const auto add = [&](const char* selector, const IntegratorBase& solver) {
            if (options.integrator != "ordinary-comparison" && options.integrator != selector) {
                return;
            }
            auto paths = Bench::make_implementation_path_trials(solver, options.path);
            for (auto& path : paths) {
                auto local = std::move(path.solver);
                if (orientation || controlled_qr) {
                    local->set_affine_preconditioning(orientation.value_or(AffinePreconditioningStrategy::QR), physical_error);
                } else {
                    local->clear_affine_preconditioning();
                }
                const bool symbolic_enabled = options.policy == "symbolic";
                if (symbolic_enabled) {
                    local->set_remainder_policy(SymbolicRemainderPolicy(options.generator_budget));
                } else {
                    local->set_remainder_policy(IntervalRemainderPolicy{});
                }
                local->set_dynamic_directional_continuation(false);
                local->clear_directional_directions();
                const std::string remainder_name = symbolic_enabled ? "symbolic-" + std::to_string(options.generator_budget) : "interval";
                const std::string geometry = orientation   ? (*orientation == AffinePreconditioningStrategy::QR ? "qr" : "translate")
                                           : controlled_qr ? "qr"
                                                           : "none";
                const std::string method_name = controlled_qr ? "graded-taylor-series/qr/" : std::string(selector) + "/" + geometry + "/";
                const std::string evaluation_name = std::string(selector) == "graded-taylor-series" &&
                                                             affine_evaluation == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE
                                                       ? "original-procedure/"
                                                       : "";
                const std::string path_name = path.name + "/";
                configurations.push_back(Configuration{std::move(local),
                    method_name + evaluation_name + path_name + remainder_name + "/ordinary",
                    orientation.has_value() || controlled_qr, symbolic_enabled, false, path.name == "common",
                    options.path == "paired" ? method_name + evaluation_name + remainder_name + "/ordinary" : std::string{}});
            }
        };
        const auto carried_properties = native(initial).properties();
        const auto* local_properties = local_sweeper_override != nullptr
                                         ? local_sweeper_override
                                         : (unified_sweeper ? &carried_properties : nullptr);
        const TaylorPicardIntegrator picard = local_properties != nullptr
                                                ? TaylorPicardIntegrator(error, *local_properties, DEFAULT_LIPSCHITZ_TOLERANCE,
                                                                         MinimumTemporalOrder(0), MaximumTemporalOrder(12))
                                                : TaylorPicardIntegrator(error);
        const GradedTaylorPicardIntegrator graded_picard(error, order = 8);
        const ExponentialSeriesIntegrator exponential(error, SpacialOrder(6u), TemporalOrder(8u),
                                                      4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(3u), 0u,
                                                      ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED);
        // Match the native LALO series screening, without the affine frame.
        auto graded_series = series;
        if (local_properties != nullptr) {
            graded_series.set_sweeper(*local_properties);
        }
        graded_series.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
        if (controlled_qr || orientation) {
            graded_series.set_affine_evaluation(affine_evaluation);
            graded_series.set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
            graded_series.set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
        }
        if (controlled_qr) {
            add("graded-taylor-series-qr", graded_series);
        } else {
            add("taylor-picard", picard);
            add("graded-taylor-picard", graded_picard);
            add("graded-taylor-series", graded_series);
            add("exponential-series", exponential);
        }
    } else if (matrix || reference_matrix) {
        // Use the same numerical correction and native recurrence throughout
        // the factorial comparison. Original-Procedure and physical-patch
        // options only have meaning in an affine frame.
        auto base = check_mass ? gronwall_series_degree15 : safety != nullptr ? series_physical_endpoint
                                                                              : gronwall;
        const std::string method_name = check_mass ? "hybrid15" : safety != nullptr ? "series"
                                                                                    : "gronwall";
        if (!reference_matrix) {
            base.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
            base.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION);
            base.set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
            base.set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
        }
        const ExponentialSeriesIntegrator exponential(error, SpacialOrder(6u), TemporalOrder(8u),
                                                      4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(3u), 0u,
                                                      ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED);
        for (const bool exponential_family: {false, true}) {
            if (reference_matrix && exponential_family) {
                continue;
            }
            for (const bool affine: {false, true}) {
                if (reference_matrix && !affine) {
                    continue;
                }
                for (const bool symbolic: {false, true}) {
                    for (const bool directional: {false, true}) {
                        std::unique_ptr<IntegratorBase> solver(exponential_family
                                                                   ? static_cast<IntegratorBase*>(exponential.clone())
                                                                   : static_cast<IntegratorBase*>(base.clone()));
                        if (affine) {
                            solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, physical_error);
                        } else {
                            solver->clear_affine_preconditioning();
                        }
                        if (symbolic) {
                            solver->set_remainder_policy(SymbolicRemainderPolicy(options.generator_budget));
                        }
                        solver->set_dynamic_directional_continuation(directional);
                        const std::string name = (exponential_family ? "exponential-graded" : "graded-" + method_name) +
                                                 (reference_matrix ? "/reference" : "/native") +
                                                 (affine ? "/qr" : "/none") +
                                                 (symbolic ? "/symbolic-" + std::to_string(options.generator_budget) : "/interval") +
                                                 (directional ? "/directional" : "/ordinary");
                        configurations.push_back(Configuration{std::move(solver), name, affine, symbolic, directional});
                    }
                }
            }
        }
    } else
        for (unsigned method = 0u; method != 10u; ++method) {
            const std::string selector(selectors[method]);
            const bool reference_method = selector == "affine-gronwall" ||
                                          selector == "affine-series-physical-endpoint" || selector == "affine-gronwall-series-degree15";
            if (options.integrator != "affine-comparison" && options.integrator != selector &&
                !(options.integrator == "affine-reference-comparison" && reference_method)) {
                continue;
            }
            configurations.push_back(Configuration{std::unique_ptr<IntegratorBase>(solvers[method]->clone()), names[method], true, false, false});
        }
    measure_configurations(problem, field, initial, options, runner, check_mass, timings, quality,
                           configurations, safety, accuracy, timed_chart, reconditioning);
}

inline Bench::Table quality_table() {
    return Bench::Table({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}, {"Steps"}, {"Retries"}, {"Patches"}, {"Min h"}, {"Mean h"}, {"Max h"}, {"Max width"}, {"Endpoint remainder"}, {"Max certified local radius"}, {"Mass lower"}, {"Mass upper"}, {"Mass width"}, {"Verified"}, {"Physical endpoint box"}, {"Generators"}, {"Directional steps"}, {"Direction"}, {"Direct direction width"}, {"Certified direction width"}, {"Projected mass width"}, {"Certified mass width"}, {"Certified mass verified"}, {"Reach safety upper"}, {"Safety verified"}}, Bench::TableOptions::ruled());
}

} // namespace Ariadne::AffineBenchmark

#endif
