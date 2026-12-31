/***************************************************************************
 *            benchmarks/benchmark_CVDP.cpp
 *
 *  Copyright  2026  Luca Geretti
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file benchmarks/benchmark_CVDP.cpp
 *  @brief Adaptive validated coupled van der Pol benchmark.
 */

#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../src/directional_flow.hpp"
#include "application_fixtures.hpp"
#include "carried_affine_comparison.hpp"
#include "common.hpp"
#include "implementation_path.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/flow_composition_profile.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"

#include "ariadne-benchmarking.hpp"
#include "logging/logging.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;

constexpr double tolerance_value = 1e-7;

//! \brief DP dyadic cap rounded downward from the ARCH limit 1/50.
StepSizeType arch_step_cap() {
    return StepSizeType((FloatDPBounds(1u, dp) / FloatDPBounds(50u, dp)).lower_raw());
}

//! \brief Positive integer or dyadic fraction, without a floating parse.
StepSizeType parse_duration(const String& value) {
    const std::string input(value);
    const auto slash = input.find('/');
    const unsigned numerator = Bench::parse_unsigned<unsigned>(String(input.substr(0, slash)));
    const unsigned denominator = slash == std::string::npos ? 1u : Bench::parse_unsigned<unsigned>(String(input.substr(slash + 1u)));
    if (numerator == 0u || denominator == 0u ||
        (denominator & (denominator - 1u)) != 0u) {
        throw std::invalid_argument("Duration must be a positive integer or a fraction with power-of-two denominator");
    }
    StepSizeType result(numerator);
    for (unsigned divisor = denominator; divisor > 1u; divisor /= 2u) {
        result = hlf(result);
    }
    return result;
}

struct Options {
    std::string integrator = "all";
    std::string policy = "all";
    std::string path = "legacy";
    std::string scope = "local";
    StepSizeType horizon{7u};
    StepSizeType maximum_step = arch_step_cap();
    unsigned maximum_steps = 1000000u;
    unsigned samples = 1u;
    unsigned time_budget_seconds = 0u;
    unsigned generator_budget = 32u;
    unsigned graded_order = 3u;
    unsigned picard_order = 8u;
    unsigned defect_order = 0u;
    bool compress_output = false;
    std::string graded_candidates = "both";
    unsigned interpolation_order = 2u;
    unsigned progress = 0u;
    bool profile_enabled = false;
    bool composition_profile_enabled = false;
    std::string step_strategy = "history";
    unsigned growth_interval = 4u;
};

using ApplicationBenchmark::coupled_van_der_pol;

//! \brief Printable names of the internal profiling categories.
const char* profile_stage_name(ExponentialProfileStage stage) {
    switch (stage) {
        case ExponentialProfileStage::AttemptAccepted:
            return "attempt accepted";
        case ExponentialProfileStage::AttemptRejected:
            return "attempt rejected";
        case ExponentialProfileStage::Linearization:
            return "linearization";
        case ExponentialProfileStage::ConstantForcing:
            return "constant forcing";
        case ExponentialProfileStage::GradedForcing:
            return "graded forcing";
        case ExponentialProfileStage::InterpolatedForcing:
            return "interpolated forcing";
        case ExponentialProfileStage::BaselineReference:
            return "baseline reference";
        case ExponentialProfileStage::RefinedReference:
            return "refined reference";
        case ExponentialProfileStage::BaselineCertified:
            return "baseline certification successful";
        case ExponentialProfileStage::BaselineUncertified:
            return "baseline certification unsuccessful";
        case ExponentialProfileStage::RefinedCertified:
            return "refined certification successful";
        case ExponentialProfileStage::RefinedUncertified:
            return "refined certification unsuccessful";
        case ExponentialProfileStage::MatrixPhi:
            return "matrix phi functions";
        case ExponentialProfileStage::SlabAccepted:
            return "polynomial slab accepted";
        case ExponentialProfileStage::SlabRejected:
            return "polynomial slab rejected";
        case ExponentialProfileStage::ResidualJacobian:
            return "residual Jacobian and domain";
        case ExponentialProfileStage::Defect:
            return "polynomial defect";
        case ExponentialProfileStage::Semigroup:
            return "semigroup convolution";
        case ExponentialProfileStage::Correction:
            return "correction and patch assembly";
        case ExponentialProfileStage::OutputCompression:
            return "certified output compression";
        case ExponentialProfileStage::ReferenceTemporalAssembly:
            return "reference temporal assembly";
        case ExponentialProfileStage::ReferenceSection:
            return "reference direct section";
        case ExponentialProfileStage::ReferenceRecurrence:
            return "reference coefficient recurrence";
        case ExponentialProfileStage::ReferenceRecurrenceWeights:
            return "reference recurrence weights";
        case ExponentialProfileStage::ReferenceRecurrenceProduct:
            return "reference recurrence fused product";
        case ExponentialProfileStage::ComparisonSlabCertified:
            return "comparison slab certified";
        case ExponentialProfileStage::ComparisonSlabUncertified:
            return "comparison slab uncertified";
        case ExponentialProfileStage::DefectPreparation:
            return "defect point polynomial preparation";
        case ExponentialProfileStage::DefectFieldComposition:
            return "defect field composition";
        case ExponentialProfileStage::DefectLinearProduct:
            return "defect linear matrix product";
        case ExponentialProfileStage::DefectForcing:
            return "defect forcing patch";
        case ExponentialProfileStage::DefectRange:
            return "defect subtraction and range";
        case ExponentialProfileStage::Count:
            break;
        default:
            break;
    }
    throw std::logic_error("Unknown exponential profiling stage");
}

std::string scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(10) << value;
    return stream.str();
}

const ApplicationBenchmark::ApplicationPatch& native_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const ApplicationBenchmark::ApplicationPatch*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Benchmark requires a native DP Taylor patch");
    }
    return *native;
}

FloatDP max_width(const Vector<FloatDPBounds>& values) {
    FloatDP result(0u, dp);
    for (SizeType i = 0u; i != values.size(); ++i) {
        const FloatDP width = sub(up, values[i].upper_raw(), values[i].lower_raw());
        if (width > result) {
            result = width;
        }
    }
    return result;
}

//! \brief Maximum native uniform error over all local reach patches.
FloatDP tube_error(const ValidatedIntegrationStep& local) {
    FloatDP result(0u, dp);
    for (const auto& model: local.reach_models()) {
        const auto error = native_patch(model).error().raw();
        if (!is_finite(error)) {
            throw FlowTimeStepException("Nonfinite local tube error");
        }
        if (error > result) {
            result = error;
        }
    }
    return result;
}

template<class Operation>
std::string numerical_status(Operation operation) {
    try {
        operation();
        return "ok";
    } catch (const IncompleteFlowException&) {
        return "incomplete";
    } catch (const FlowBoundsException&) {
        return "bounds";
    } catch (const FlowTimeStepException&) {
        return "uncertified";
    }
}

//! \brief Fixed-chart continuation with optional integral selection.
struct DirectionalState {
    ApplicationBenchmark::ApplicationPatch coordinates;
    std::optional<IntegrationDetail::DirectionalFlowChart> chart;
    bool guarded;
    SizeType integral_steps = 0u;

    explicit DirectionalState(ApplicationBenchmark::ApplicationPatch initial, bool guard)
        : coordinates(std::move(initial)), chart(), guarded(guard) {}
    auto domain() const { return coordinates.domain(); }
    SizeType result_size() const { return coordinates.result_size(); }
    ApplicationBenchmark::ApplicationPatch physical() const { return chart.has_value() ? chart->physical(coordinates) : coordinates; }
};

template<class State>
ExactBoxType carried_domain(const State& state) {
    if constexpr (std::is_same_v<State, ApplicationBenchmark::ApplicationPatch>) {
        return cast_exact_box(UpperBoxType(state.range()));
    } else if constexpr (std::is_same_v<State, DirectionalState>) {
        return cast_exact_box(UpperBoxType(state.physical().range()));
    } else {
        return symbolic_flow_domain(state);
    }
}

//! \brief Propagate full tube and independent endpoint with the chosen policy.
template<class State>
void trajectory_compose(State& state, const ValidatedIntegrationStep& local) {
    if constexpr (std::is_same_v<State, ApplicationBenchmark::ApplicationPatch>) {
        const auto result = compose_validated_flow_step(local,
                                                        ValidatedVectorMultivariateFunctionPatch(state));
        Bench::keep_alive(result.reach_models());
        state = native_patch(result.evolve_model());
    } else {
        const auto result = compose_symbolic_flow_step(local, state);
        Bench::keep_alive(result.reach_models());
        state = result.evolve_model();
    }
}

ApplicationBenchmark::ApplicationPatch initial_state() {
    return ApplicationBenchmark::cvdp_initial_state();
}

//! \brief Give singleton physical axes a small enclosing interval for local scaling.
//! \details This affects only the domain of the fresh local flow certificate.
//! The exact carried map is unchanged, and the same rule applies to all solvers.
template<class State>
ExactBoxType local_domain(const State& state) {
    auto domain = carried_domain(state);
    const FloatDP padding(0.0000000000009094947017729282379150390625_x, dp);
    for (SizeType i = 0u; i != domain.dimension(); ++i) {
        const FloatDPBounds bounds = cast_singleton(domain[i]);
        if (bounds.lower_raw() == bounds.upper_raw()) {
            const FloatDPBounds expanded = bounds + FloatDPBounds(-padding, padding);
            domain[i] = IntervalDomainType(expanded.lower_raw(), expanded.upper_raw());
        }
    }
    return domain;
}

//! \brief Return the endpoint model remainder, materializing symbolic generators.
template<class State>
FloatDP endpoint_error(const State& state) {
    if constexpr (std::is_same_v<State, ApplicationBenchmark::ApplicationPatch>) {
        return state.error().raw();
    } else if constexpr (std::is_same_v<State, DirectionalState>) {
        return state.physical().error().raw();
    } else {
        return state.materialize().error().raw();
    }
}

//! \brief Preserve the original four-dimensional parameterization and finite ranges.
template<class State>
void verify_state(const State& state, const ExactBoxType& original) {
    if (not(state.domain() == original) || state.result_size() != 4u) {
        throw std::runtime_error("CVDP changed the original box parameterization");
    }
    const auto box = carried_domain(state);
    for (SizeType i = 0u; i != box.dimension(); ++i) {
        const FloatDPBounds bounds = cast_singleton(box[i]);
        if (!is_finite(bounds.lower_raw()) || !is_finite(bounds.upper_raw())) {
            throw std::runtime_error("CVDP returned nonfinite endpoint values");
        }
    }
    if constexpr (std::is_same_v<State, SymbolicTaylorState>) {
        if (state.symbolic_remainder().number_of_generators() >
            state.remainder_policy().max_generators) {
            throw std::runtime_error("CVDP symbolic generator budget exceeded");
        }
    }
}

//! \brief Check the common adaptive local contract before continuation.
bool local_accurate(const ValidatedIntegrationStep& local, const ExactBoxType& domain,
                    const StepSizeType& start, const StepSizeType& cap) {
    if (!local.has_reach_models() || !local.has_evolve_model() ||
        !(local.time_step() > StepSizeType(0u)) || local.time_step() > cap ||
        local.initial_time() != start ||
        not(local.evolve_model().domain() == domain)) {
        throw std::runtime_error("CVDP solver violated the adaptive local-step contract");
    }
    const FloatDP limit(cast_exact(StepMaximumError(tolerance_value).value()), dp);
    const auto error = native_patch(local.evolve_model()).error().raw();
    if (!is_finite(error)) {
        throw FlowTimeStepException("Nonfinite local endpoint error");
    }
    return definitely(error <= limit) && definitely(tube_error(local) <= limit);
}

struct Result {
    StepSizeType elapsed{0u};
    StepSizeType minimum_step{0u};
    StepSizeType maximum_step{0u};
    SizeType steps = 0u;
    SizeType patches = 0u;
    SizeType extra_retries = 0u;
    FloatDP maximum_local_error{0u, dp};
    double local_ns = 0.0;
    double compose_ns = 0.0;
    std::string status = "ok";
};

//! \brief Run one trajectory with native adaptive integration and no box restart.
//! \details Each local domain is derived from the carried endpoint, every
//! tube patch is composed, and the independent endpoint is carried.
//! All local and composition costs, including failed attempts, are timed.
//! Error reporting and progress output are outside these stage timers.
template<class State>
Result run_trajectory(const IntegratorInterface& solver,
                      const ValidatedVectorMultivariateFunction& field, const Options& options,
                      State& current, const std::string& diagnostic, bool expected_common) {
    Result result;
    AdaptiveStepProposal step_history(options.maximum_step, options.growth_interval);
    const auto original = current.domain();
    const StepSizeType retry_limit(DEFAULT_MINIMUM_STEP_SIZE.value());
    while (result.elapsed < options.horizon && result.steps < options.maximum_steps) {
        const StepSizeType remaining = options.horizon - result.elapsed;
        StepSizeType proposal = options.step_strategy == "history" ? step_history.propose(remaining) : (remaining < options.maximum_step ? remaining : options.maximum_step);
        StepSizeType dispatched = proposal;
        std::optional<ValidatedIntegrationStep> local;
        std::string local_status;
        result.local_ns += Bench::measure_ns([&] {
            local_status = numerical_status([&] {
                const auto domain = local_domain(current);
                // The exact accumulated Dyadic time can require more than
                // 53 significand bits. Round only the proposed upper cap
                // down to a DP-representable duration, never the clock.
                proposal = StepSizeType(FloatDP(proposal, FloatDP::ROUND_DOWNWARD, dp));
                if (!(proposal > StepSizeType(0u))) {
                    throw FlowTimeStepException("Remaining CVDP duration cannot be represented as a positive DP step");
                }
                dispatched = proposal;
                for (unsigned retry = 0u;; ++retry) {
                    auto candidate = [&]() {
                        try {
                            return solver.step(ValidatedIntegrationRequest(
                                field, domain, suggest(proposal), result.elapsed));
                        } catch (const IncompleteFlowException&) {
                            throw;
                        } catch (const FlowBoundsException&) {
                            throw;
                        } catch (const FlowTimeStepException&) {
                            throw;
                        } catch (const std::exception& error) {
                            std::cerr << diagnostic << " unexpected local error at exact T="
                                      << result.elapsed << " proposal=" << proposal
                                      << " remaining=" << remaining << ": " << error.what() << std::endl;
                            throw;
                        }
                    }();
                    if (local_accurate(candidate, domain, result.elapsed, proposal)) {
                        local.emplace(std::move(candidate));
                        Bench::keep_alive(local.value());
                        break;
                    }
                    // Native adaptive strategies differ; enforce the same
                    // explicit full-map error cap if a legacy step exceeds it.
                    proposal = hlf(candidate.time_step());
                    if (retry >= 64u || proposal < retry_limit) {
                        throw FlowTimeStepException("Common local tolerance could not be met");
                    }
                    ++result.extra_retries;
                }
            });
        });
        if (local_status != "ok") {
            result.status = "local-" + local_status;
            break;
        }
        Bench::require_implementation_path(local.value(), expected_common);
        const auto duration = local.value().time_step();
        std::string compose_status;
        result.compose_ns += Bench::measure_ns([&] {
            compose_status = numerical_status([&] {
                if constexpr (std::is_same_v<State, DirectionalState>) {
                    auto chart = current.chart;
                    if (!chart.has_value()) {
                        const auto linear = exponential_linear_part(field,
                                                                    cast_exact_box(local.value().reach()));
                        const auto row = IntegrationDetail::choose_chart_direction(linear);
                        if (!row.has_value()) {
                            throw FlowTimeStepException("No CVDP directional chart candidate");
                        }
                        chart.emplace(row.value());
                    }
                    const auto certificate = IntegrationDetail::certify_directional_flow_error(
                        field, local.value(), chart->direction());
                    if (!certificate.has_value()) {
                        throw FlowTimeStepException("CVDP directional certificate unavailable");
                    }
                    const auto previous = current.chart.has_value()
                                            ? current.coordinates
                                            : chart->encode(current.coordinates);
                    const auto composed = IntegrationDetail::compose_directional_chart_step(
                        chart.value(), previous, local.value(), certificate.value(), current.guarded);
                    Bench::keep_alive(composed.reaches);
                    current.coordinates = composed.endpoint;
                    current.chart = std::move(chart);
                    if (composed.endpoint_integral_used) {
                        ++current.integral_steps;
                    }
                } else {
                    trajectory_compose(current, local.value());
                }
                Bench::keep_alive(current);
            });
        });
        if (compose_status != "ok") {
            result.status = "compose-" + compose_status;
            break;
        }
        if (options.step_strategy == "history") {
            step_history.accept(dispatched, duration);
        }
        const auto local_error = native_patch(local.value().evolve_model()).error().raw();
        const auto reach_error = tube_error(local.value());
        if (local_error > result.maximum_local_error) {
            result.maximum_local_error = local_error;
        }
        if (reach_error > result.maximum_local_error) {
            result.maximum_local_error = reach_error;
        }
        result.elapsed += duration;
        ++result.steps;
        result.patches += local.value().reach_models().size();
        if (result.steps == 1u || duration < result.minimum_step) {
            result.minimum_step = duration;
        }
        if (duration > result.maximum_step) {
            result.maximum_step = duration;
        }
        verify_state(current, original);
        if (options.progress >= 2u ||
            (options.progress == 1u && ((result.steps & (result.steps - 1u)) == 0u ||
                                        result.elapsed == options.horizon))) {
            std::cerr << diagnostic << " steps=" << result.steps
                      << " T=" << result.elapsed.get_d()
                      << " h=" << duration.get_d()
                      << " proposed=" << dispatched.get_d()
                      << " local_s=" << result.local_ns / 1e9
                      << " compose_s=" << result.compose_ns / 1e9 << std::endl;
        }
    }
    if (result.status == "ok" && result.elapsed != options.horizon) {
        result.status = "step-limit";
    }
    return result;
}

template<class State>
void measure(const Bench::ImplementationPathTrial& path,
             const ValidatedVectorMultivariateFunction& field,
             const std::string& method, const std::string& policy, const State& initial,
             const Options& options, const Bench::Runner& runner,
             Bench::Report& timings, Bench::Table& quality, Bench::Table& profile_report,
             Bench::Table& composition_report, Bench::Table& shape_report) {
    const std::string label = "CVDP/" + method + "/" + policy;
    State current(initial);
    Result measured;
    std::optional<Result> expected;
    Bench::Samples local_samples, compose_samples, combined_samples;
    ExponentialIntegrationProfile profile_collection;
    FlowCompositionProfile composition_collection;
    unsigned round_index = 0u;
    (void)runner.run(label, options.samples, [&] {
            current = initial;
            profile_collection = ExponentialIntegrationProfile{};
            composition_collection = FlowCompositionProfile{};
            if (options.progress != 0u) {
                std::cerr << label << " round " << round_index+1u << " started" << std::endl;
            } }, [&] {
            const ScopedExponentialIntegrationProfile profile_scope(options.profile_enabled ? &profile_collection : nullptr);
            const ScopedFlowCompositionProfile composition_scope(
                options.composition_profile_enabled && std::is_same_v<State,ApplicationBenchmark::ApplicationPatch> ? &composition_collection : nullptr);
            measured = run_trajectory(*path.solver,field,options,current,label,path.name == "common"); }, [&] {
            if (expected.has_value()) {
                const auto& prior = expected.value();
                if (prior.status != measured.status || prior.steps != measured.steps ||
                    prior.elapsed != measured.elapsed || prior.patches != measured.patches ||
                    prior.extra_retries != measured.extra_retries) {
                    throw std::runtime_error("CVDP termination changed across measured rounds");
                }
            } else {
                expected = measured;
            }
            verify_state(current,initial.domain());
            if (round_index >= runner.warmups()) {
                local_samples.add(measured.local_ns);
                compose_samples.add(measured.compose_ns);
                combined_samples.add(measured.local_ns+measured.compose_ns);
                if (options.profile_enabled) {
                    for (std::size_t i = 0u; i != ExponentialIntegrationProfile::stage_count; ++i) {
                        const auto stage = static_cast<ExponentialProfileStage>(i);
                        const auto& record = profile_collection.measurement(stage);
                        if (record.calls == 0u) { continue; }
                        profile_report.add_row({method,policy,
                            std::to_string(round_index-runner.warmups()+1u),profile_stage_name(stage),
                            std::to_string(record.calls),scientific(record.seconds)});
                    }
                }
                if (options.composition_profile_enabled && std::is_same_v<State,ApplicationBenchmark::ApplicationPatch>) {
                    const auto round = std::to_string(round_index-runner.warmups()+1u);
                    const auto report = [&](const char* role, const FlowCompositionMeasurement& record) {
                        composition_report.add_row({method,policy,round,role,
                            std::to_string(record.calls),scientific(record.arguments_seconds),
                            scientific(record.composition_seconds),scientific(record.range_seconds),
                            std::to_string(composition_collection.nonnative_patches)});
                    };
                    report("reach",composition_collection.reach);
                    report("endpoint",composition_collection.endpoint);
                    for (const auto& entry: composition_collection.shapes) {
                        const auto& shape = entry.second;
                        shape_report.add_row({method,policy,round,entry.first.first,entry.first.second,
                            std::to_string(shape.components),
                            std::to_string(shape.minimum_arguments),std::to_string(shape.maximum_arguments),
                            std::to_string(shape.minimum_degree),std::to_string(shape.maximum_degree),
                            std::to_string(shape.minimum_terms),std::to_string(shape.maximum_terms),
                            scientific(static_cast<double>(shape.total_terms)/static_cast<double>(shape.components))});
                    }
                }
            }
            if constexpr (std::is_same_v<State,DirectionalState>) {
                if (current.chart.has_value()) {
                    std::cerr << label << " direction=";
                    const auto& row = current.chart->direction();
                    for (SizeType j = 0u; j != row.column_size(); ++j) {
                        if (j != 0u) { std::cerr << ','; }
                        std::cerr << scientific(row[0u][j].lower_raw().get_d());
                    }
                    std::cerr << " endpoint_integral_steps=" << current.integral_steps
                              << "/" << measured.steps << std::endl;
                }
            }
            if (options.progress != 0u) {
                std::cerr << label << " completed steps=" << measured.steps
                          << " T=" << measured.elapsed.get_d()
                          << " status=" << measured.status << std::endl;
            }
            ++round_index; });
    const auto elapsed_label = scientific(measured.elapsed.get_d());
    for (const auto& entry: {std::make_pair(std::string("local"), &local_samples),
                             std::make_pair(std::string("compose"), &compose_samples),
                             std::make_pair(std::string("combined"), &combined_samples)}) {
        timings.add_row({method, policy, measured.status,
                         elapsed_label, entry.first},
                        Bench::summarize(*entry.second));
    }
    const auto endpoint = carried_domain(current);
    Vector<FloatDPBounds> values(4u, FloatDPBounds(0u, dp));
    for (SizeType i = 0u; i != values.size(); ++i) {
        values[i] = cast_singleton(endpoint[i]);
    }
    const auto remainder = endpoint_error(current);
    std::string generators = "-";
    if constexpr (std::is_same_v<State, SymbolicTaylorState>) {
        generators = std::to_string(current.symbolic_remainder().number_of_generators());
    }
    const auto mean_step = measured.steps == 0u ? 0.0 : measured.elapsed.get_d() / static_cast<double>(measured.steps);
    quality.add_row({method, policy, measured.status,
                     elapsed_label, std::to_string(measured.steps), std::to_string(measured.patches),
                     std::to_string(measured.extra_retries), scientific(measured.minimum_step.get_d()),
                     scientific(mean_step), scientific(measured.maximum_step.get_d()), generators,
                     scientific(values[0u].lower_raw().get_d()), scientific(values[0u].upper_raw().get_d()),
                     scientific(values[1u].lower_raw().get_d()), scientific(values[1u].upper_raw().get_d()),
                     scientific(values[2u].lower_raw().get_d()), scientific(values[2u].upper_raw().get_d()),
                     scientific(values[3u].lower_raw().get_d()), scientific(values[3u].upper_raw().get_d()),
                     scientific(max_width(values).get_d()), scientific(measured.maximum_local_error.get_d()),
                     scientific(remainder.get_d())});
}

void compare(const IntegratorInterface& solver,
             const ValidatedVectorMultivariateFunction& field,
             const std::string& method, const Options& options, const Bench::Runner& runner,
             Bench::Report& timings, Bench::Table& quality, Bench::Table& profile_report,
             Bench::Table& composition_report, Bench::Table& shape_report) {
    const auto initial = initial_state();
    if (options.scope == "carried") {
        AffineBenchmark::compare_ordinary("CVDP", field, initial, options, runner,
                                          solver, method, tolerance_value, false, timings, quality);
        return;
    }
    const auto paths = Bench::make_implementation_path_trials(solver, options.path);
    for (const auto& path : paths) {
        const std::string selected_method = method + "/" + path.name;
        if (options.policy == "interval" || options.policy == "all" ||
            options.policy == "interval-directional") {
            measure(path, field, selected_method, "interval", initial, options, runner,
                    timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.policy == "symbolic" || options.policy == "all" ||
            options.policy == "interval-directional") {
            const auto symbolic = make_taylor_function_with_remainder(initial,
                                                                      SymbolicRemainderPolicy(options.generator_budget));
            measure(path, field, selected_method,
                    "symbolic/" + std::to_string(options.generator_budget), symbolic, options, runner,
                    timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.policy == "directional" || options.policy == "interval-directional" ||
            options.policy == "directional-integral") {
            const bool guarded = options.policy != "directional-integral";
            measure(path, field, selected_method, guarded ? "directional" : "directional-integral",
                    DirectionalState(initial, guarded), options, runner, timings, quality, profile_report,
                    composition_report, shape_report);
        }
    }
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Ariadne::Logger::instance().configuration().set_handles_multiline_output(false);
        Bench::CommandLine command_line;
        Options options;
        command_line.add(CommandLineContribution("cvdp", {make_valued_argument_parser("", "integrator", "continuation-comparison, continuation-reference-comparison, graded-series, graded-gronwall, graded-picard, posterior-taylor, exponential-graded, exponential-interp, affine-comparison, affine-gronwall, affine-gronwall-patch, affine-series, affine-series-physical, affine-series-original, affine-series-original-physical, affine-series-physical-endpoint, affine-gronwall-series, affine-gronwall-series-physical, affine-gronwall-series-degree15 or all; carried scope also supports taylor-picard, taylor-series, taylor-series-bounder (included in carried all)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const std::string selected(value);
                                                                                          if (selected != "continuation-comparison" && selected != "continuation-reference-comparison" &&
                                                                                              selected != "all" && selected != "affine-comparison" &&
                                                                                              selected != "affine-gronwall" && selected != "affine-gronwall-patch" && selected != "affine-series" && selected != "affine-series-physical" &&
                                                                                              selected != "affine-series-original" && selected != "affine-series-original-physical" && selected != "affine-series-physical-endpoint" && selected != "affine-gronwall-series" && selected != "affine-gronwall-series-physical" && selected != "affine-gronwall-series-degree15" && selected != "graded-series" && selected != "graded-gronwall" &&
                                                                                              selected != "graded-picard" && selected != "posterior-taylor" &&
                                                                                              selected != "exponential-graded" && selected != "exponential-interp" &&
                                                                                              !IntegratorBenchmark::is_supplemental_application_integrator(selected)) {
                                                                                              throw std::invalid_argument("Unknown CVDP integrator");
                                                                                          }
                                                                                          return [&options, selected] { options.integrator = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "path", "legacy (default), common or paired implementation",
    [&options](const String& value) -> VoidFunction {
        const std::string selected(value);
        if (selected != "legacy" && selected != "common" && selected != "paired")
            throw std::invalid_argument("Unknown CVDP implementation path");
        return [&options, selected] { options.path = selected; };
    }),
make_valued_argument_parser("", "scope", "local (default, external composition) or carried (complete continuation)",
    [&options](const String& value) -> VoidFunction {
        const std::string selected(value);
        if (selected != "local" && selected != "carried")
            throw std::invalid_argument("Unknown application comparison scope");
        return [&options, selected] { options.scope = selected; };
    }),
make_valued_argument_parser("", "policy", "interval, symbolic, all, directional, interval-directional or directional-integral",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const std::string selected(value);
                                                                                          if (selected != "all" && selected != "interval" && selected != "symbolic" &&
                                                                                              selected != "directional" && selected != "interval-directional" &&
                                                                                              selected != "directional-integral") {
                                                                                              throw std::invalid_argument("Unknown CVDP remainder policy");
                                                                                          }
                                                                                          return [&options, selected] { options.policy = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "horizon", "Positive integer or dyadic fraction (default 7)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const auto selected = parse_duration(value);
                                                                                          return [&options, selected] { options.horizon = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "max-step", "Positive integer or dyadic fraction (default ARCH cap ~0.02)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const auto selected = parse_duration(value);
                                                                                          return [&options, selected] { options.maximum_step = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "max-steps", "Safety limit on successful steps (default 1000000)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected == 0u) {
                                                                                              throw std::invalid_argument("Positive step limit required");
                                                                                          }
                                                                                          return [&options, selected] { options.maximum_steps = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "time-budget", "Combined numerical seconds per trajectory; 0=unlimited (checked between steps)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          return [&options, selected] { options.time_budget_seconds = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "trajectory-samples", "Measured trajectories per case (default 1)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected == 0u) {
                                                                                              throw std::invalid_argument("Positive sample count required");
                                                                                          }
                                                                                          return [&options, selected] { options.samples = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "generator-budget", "Symbolic generator cap >=4 (default 32)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected < 4u) {
                                                                                              throw std::invalid_argument("Generator budget must be at least 4");
                                                                                          }
                                                                                          return [&options, selected] { options.generator_budget = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "picard-order", "Graded Taylor Picard total degree (default 8)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected == 0u || selected > 128u) {
                                                                                              throw std::invalid_argument("Picard order must be 1..128");
                                                                                          }
                                                                                          return [&options, selected] { options.picard_order = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "graded-order", "Graded residual degree 0..8 (default 3)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 8u) {
                                                                                              throw std::invalid_argument("Graded residual degree must be in 0..8");
                                                                                          }
                                                                                          return [&options, selected] { options.graded_order = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "graded-candidates", "both (default) or graded-only",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const std::string selected(value);
                                                                                          if (selected != "both" && selected != "graded-only") {
                                                                                              throw std::invalid_argument("Graded candidates must be both or graded-only");
                                                                                          }
                                                                                          return [&options, selected] { options.graded_candidates = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "compress-output", "Exponential certified output compression 0=off, 1=on",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 1u) {
                                                                                              throw std::invalid_argument("Output compression must be 0 or 1");
                                                                                          }
                                                                                          return [&options, selected] { options.compress_output = selected == 1u; };
                                                                                      }),
                                                          make_valued_argument_parser("", "defect-order", "Defect total degree 0..128 (0: automatic, default 14 for this benchmark)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 128u) {
                                                                                              throw std::invalid_argument("Defect degree must be in 0..128");
                                                                                          }
                                                                                          return [&options, selected] { options.defect_order = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "interp-order", "Interpolated residual degree 0..8 (default 2)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 8u) {
                                                                                              throw std::invalid_argument("Interpolated residual degree must be in 0..8");
                                                                                          }
                                                                                          return [&options, selected] { options.interpolation_order = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "step-strategy", "history (default) or maximum",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const std::string selected(value);
                                                                                          if (selected != "history" && selected != "maximum") {
                                                                                              throw std::invalid_argument("Step strategy must be history or maximum");
                                                                                          }
                                                                                          return [&options, selected] { options.step_strategy = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "growth-interval", "Consecutive full proposals before doubling (default 4)",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected == 0u) {
                                                                                              throw std::invalid_argument("Positive growth interval required");
                                                                                          }
                                                                                          return [&options, selected] { options.growth_interval = selected; };
                                                                                      }),
                                                          make_valued_argument_parser("", "profile", "Exponential or carried affine internal profiling 0=off, 1=on",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 1u) {
                                                                                              throw std::invalid_argument("Profile must be 0 or 1");
                                                                                          }
                                                                                          return [&options, selected] { options.profile_enabled = selected == 1u; };
                                                                                      }),
                                                          make_valued_argument_parser("", "composition-profile", "Ordinary interval continuation diagnostics 0=off, 1=on",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 1u) {
                                                                                              throw std::invalid_argument("Composition profile must be 0 or 1");
                                                                                          }
                                                                                          return [&options, selected] { options.composition_profile_enabled = selected == 1u; };
                                                                                      }),
                                                          make_valued_argument_parser("", "progress", "Benchmark progress 0=off, 1=checkpoints, 2=every step",
                                                                                      [&options](const String& value) -> VoidFunction {
                                                                                          const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                          if (selected > 2u) {
                                                                                              throw std::invalid_argument("Progress must be 0,1,2");
                                                                                          }
                                                                                          return [&options, selected] { options.progress = selected; };
                                                                                      })}));
        if (!command_line.acquire(argc, argv)) {
            return 0;
        }
        if (options.scope != "carried" &&
            IntegratorBenchmark::is_supplemental_application_integrator(options.integrator)) {
            throw std::invalid_argument("Selected additional method requires --scope carried");
        }
        if (options.scope == "carried" &&
            ((options.policy != "all" && options.policy != "interval" && options.policy != "symbolic") ||
             options.composition_profile_enabled)) {
            throw std::invalid_argument("Carried scope requires ordinary interval/symbolic policy and no external composition diagnostics");
        }
        const bool matrix = options.integrator == "continuation-comparison" || options.integrator == "continuation-reference-comparison";
        if (options.path != "legacy" &&
            (options.policy == "directional" || options.policy == "interval-directional" ||
             options.policy == "directional-integral"))
            throw std::invalid_argument("Common/paired comparison excludes directional configurations");
        if (matrix || options.integrator == "affine-comparison" ||
            options.integrator == "affine-gronwall" || options.integrator == "affine-gronwall-patch" ||
            options.integrator == "affine-series" || options.integrator == "affine-series-physical" ||
            options.integrator == "affine-series-original" || options.integrator == "affine-series-original-physical" ||
            options.integrator == "affine-series-physical-endpoint" || options.integrator == "affine-gronwall-series" || options.integrator == "affine-gronwall-series-physical" || options.integrator == "affine-gronwall-series-degree15") {
            if (options.path != "legacy" || options.scope != "local")
                throw std::invalid_argument("Explicit carried scope and common/paired selection exclude the separate affine continuation matrices");
            if (options.policy != (matrix ? "all" : "interval") || options.composition_profile_enabled) {
                throw std::invalid_argument("Continuation matrix requires --policy all; affine comparison requires --policy interval; disable separate diagnostics");
            }
            const Bench::Runner affine_runner(command_line, 2u);
            Bench::Report affine_timings("Common continuation comparison: combined step cost", command_line.summary_fields());
            affine_timings.set_dimension_columns({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}});
            affine_timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
            affine_timings.set_parameter_header("DP | Graded orders 5/5; Exponential 6/8 residual 3 | tolerance=" +
                                                AffineBenchmark::number(tolerance_value) + " | horizon=" + AffineBenchmark::number(options.horizon.get_d()) +
                                                " | max step=" + AffineBenchmark::number(options.maximum_step.get_d()) +
                                                " | step strategy=" + options.step_strategy + " | growth interval=" + std::to_string(options.growth_interval));
            auto affine_quality = AffineBenchmark::quality_table();
            AffineBenchmark::compare("CVDP", coupled_van_der_pol(), initial_state(), options,
                                     affine_runner, tolerance_value, false, affine_timings, affine_quality);
            affine_timings.print();
            LOGGING_PRINTLN(affine_quality.str())
            return 0;
        }
        if (options.composition_profile_enabled && options.policy != "interval") {
            throw std::invalid_argument("Composition profiling requires --policy interval");
        }
        const GradedTaylorSeriesIntegrator series{StepMaximumError(tolerance_value)};
        const IntegratorInterface& adapter = series;
        GradedTaylorSeriesIntegrator gronwall{StepMaximumError(tolerance_value)};
        gronwall.set_minimum_spacial_order(5u);
        gronwall.set_maximum_spacial_order(5u);
        gronwall.set_minimum_temporal_order(5u);
        gronwall.set_maximum_temporal_order(5u);
        gronwall.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
        const GradedTaylorPicardIntegrator picard{StepMaximumError(tolerance_value),
                                                  Order(static_cast<DegreeType>(options.picard_order))};
        const IntegratorInterface& picard_adapter = picard;
        const PosteriorTaylorIntegrator posterior{StepMaximumError(tolerance_value)};
        const ExponentialSeriesIntegrator graded{StepMaximumError(tolerance_value),
                                                 SpacialOrder(6u), TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE,
                                                 TemporalOrder(static_cast<DegreeType>(options.graded_order)), 0u,
                                                 ExponentialResidualConstruction::GRADED,
                                                 options.graded_candidates == "graded-only" ? ExponentialGradedCandidatePolicy::GRADED_ONLY : ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, options.defect_order, options.compress_output};
        const ExponentialSeriesIntegrator interpolated{StepMaximumError(tolerance_value),
                                                       SpacialOrder(6u), TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE,
                                                       TemporalOrder(static_cast<DegreeType>(options.interpolation_order)), 2u,
                                                       ExponentialResidualConstruction::INTERPOLATION,
                                                       ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, options.defect_order, options.compress_output};
        const Bench::Runner runner(command_line, 2u);
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u};
        Bench::Report timings(options.scope == "carried" ? "CVDP complete carried continuation: combined step cost" :
                              "CVDP adaptive integration: cumulative measured stages", command_line.summary_fields());
        if (options.scope == "carried")
            timings.set_dimension_columns({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}});
        else
            timings.set_dimension_columns({{"Method"}, {"Policy"}, {"Status"}, {"Reached T"}, {"Stage"}});
        timings.set_table_options(style);
        timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        timings.set_parameter_header("DP | b=1 | mu=2 | tolerance=1e-7 | horizon=" + scientific(options.horizon.get_d()) +
                                     " | max step=" + scientific(options.maximum_step.get_d()) +
                                     " | symbolic budget=" + std::to_string(options.generator_budget) +
                                     " | samples=" + std::to_string(options.samples) +
                                     " | profile=" + std::string(options.profile_enabled ? "on" : "off") +
                                     " | composition profile=" + std::string(options.composition_profile_enabled ? "on" : "off") +
                                     " | path=" + options.path +
                                     " | path scope=" + std::string(options.scope == "carried" ? "complete carried transaction" : "local numerical step (external carried composition)") +
                                     " | accuracy contract=" + std::string(options.scope == "carried" ? "native local radii; 16 temporal retries; no local retuning" : "historical full-map local limit; 64 temporal retries") +
                                     " | step strategy=" + options.step_strategy +
                                     " | growth interval=" + std::to_string(options.growth_interval) +
                                     " | picard order=" + std::to_string(options.picard_order) +
                                     " | posterior orders=6/6" +
                                     (options.scope == "carried" ? " | additional series order=8; TaylorPicard default orders" : "") +
                                     " | graded candidates=" + options.graded_candidates +
                                     " | compress output=" + std::string(options.compress_output ? "on" : "off") +
                                     " | defect order=" + (options.defect_order == 0u ? std::string("14 (auto)") : std::to_string(options.defect_order)));
        auto quality = options.scope == "carried" ? AffineBenchmark::quality_table() :
            Bench::Table({{"Method"}, {"Policy"}, {"Status"}, {"Reached T"}, {"Steps"}, {"Patches"}, {"Extra retries"}, {"Min h"}, {"Mean h"}, {"Max h"}, {"Generators"}, {"x1 lower"}, {"x1 upper"}, {"y1 lower"}, {"y1 upper"}, {"x2 lower"}, {"x2 upper"}, {"y2 lower"}, {"y2 upper"}, {"Max width"}, {"Max local error"}, {"Endpoint remainder"}}, style);
        Bench::Table profile_report({{"Method"}, {"Policy"}, {"Round"}, {"Inclusive stage"}, {"Calls"}, {"Seconds"}}, style);
        Bench::Table composition_report({{"Method"}, {"Policy"}, {"Round"}, {"Role"}, {"Calls"}, {"Arguments (s)"}, {"Composition (s)"}, {"Range (s)"}, {"Nonnative patches (round)"}}, style);
        Bench::Table shape_report({{"Method"}, {"Policy"}, {"Round"}, {"Role"}, {"Sweeper"}, {"Components"}, {"Min args"}, {"Max args"}, {"Min degree"}, {"Max degree"}, {"Min terms"}, {"Max terms"}, {"Mean terms"}}, style);
        const auto field = coupled_van_der_pol();
        if (options.scope == "carried" &&
            (options.integrator == "all" || IntegratorBenchmark::is_supplemental_application_integrator(options.integrator))) {
            for (const auto& entry : IntegratorBenchmark::make_supplemental_application_integrators(tolerance_value)) {
                if (options.integrator == "all" || options.integrator == entry.key) {
                    compare(*entry.integrator, field, entry.key, options, runner, timings, quality,
                            profile_report, composition_report, shape_report);
                }
            }
        }
        if (options.integrator == "all" || options.integrator == "graded-series") {
            compare(adapter, field, "graded-series", options, runner, timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.integrator == "graded-gronwall") {
            compare(gronwall, field, "graded-gronwall-5-5", options, runner, timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.integrator == "all" || options.integrator == "graded-picard") {
            compare(picard_adapter, field, "graded-picard-" + std::to_string(options.picard_order),
                    options, runner, timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.integrator == "all" || options.integrator == "posterior-taylor") {
            compare(posterior, field, "posterior-taylor-6-6", options, runner, timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.integrator == "all" || options.integrator == "exponential-graded") {
            compare(graded, field, "exponential-graded-" + std::to_string(options.graded_order),
                    options, runner, timings, quality, profile_report, composition_report, shape_report);
        }
        if (options.integrator == "all" || options.integrator == "exponential-interp") {
            compare(interpolated, field, "exponential-interp-" + std::to_string(options.interpolation_order),
                    options, runner, timings, quality, profile_report, composition_report, shape_report);
        }
        timings.print();
        LOGGING_PRINTLN("CVDP endpoint quality: width includes initial uncertainty; remainder bounds representation error")
        LOGGING_PRINTLN(quality.str())
        if (options.scope == "local" && options.profile_enabled && (options.integrator == "all" ||
                                        options.integrator == "exponential-graded" || options.integrator == "exponential-interp")) {
            LOGGING_PRINTLN("Exponential internal profiling: inclusive nested stages; do not sum rows")
            LOGGING_PRINTLN(profile_report.str())
        }
        if (options.composition_profile_enabled) {
            LOGGING_PRINTLN("CVDP ordinary continuation: exclusive successful-operation timings")
            LOGGING_PRINTLN(composition_report.str())
            LOGGING_PRINTLN("CVDP ordinary continuation: actual scalar model shapes by role and sweeper")
            LOGGING_PRINTLN(shape_report.str())
        }
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_CVDP: " << error.what())
        return 1;
    }
}
