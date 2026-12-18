/***************************************************************************
 *            benchmarks/benchmark_cvdp23_adaptive.cpp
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

/** @file benchmarks/benchmark_cvdp23_adaptive.cpp
 *  @brief Adaptive shared-map partition policies under the existing ARCH guard.
 */

#include "cvdp23_problem.hpp"

namespace {
using namespace Ariadne;
using namespace Ariadne::SplittingBenchmark;

struct AdaptiveOptions {
    Options numerical;
    unsigned depth_cap = 6u;
    std::string policy = "all";
    double maximum_step = 0.02;

    AdaptiveOptions() {
        numerical.duration = 0.1;
        numerical.samples = 1u;
        numerical.csv = "cvdp23_adaptive.csv";
        numerical.bernstein_depth = 0u;
    }
};

// Reuse the fixed-partition benchmark's numerical configuration names, but
// do not accept its mode/partition/range options in this separate executable.
List<ArgumentParser> adaptive_parsers(AdaptiveOptions& options) {
    List<ArgumentParser> parsers;
    const auto positive = [&](const String& option_name, const String& description, double& setting) {
        parsers.append(make_valued_argument_parser("", option_name, description,
            [&setting](const String& value) -> VoidFunction {
                const std::string input(value);
                std::size_t consumed = 0u;
                const auto parsed = std::stod(input, &consumed);
                if (consumed != input.size() || !std::isfinite(parsed) || parsed <= 0.0) {
                    throw std::invalid_argument("Expected a finite positive value");
                }
                return [&setting, parsed] { setting = parsed; };
            }));
    };
    positive("duration", "Time horizon (default 0.1)", options.numerical.duration);
    positive("maximum-step", "Time step cap (default 0.02)", options.maximum_step);
    positive("step-maximum-error", "Native local error budget", options.numerical.step_error);
    positive("qr-tolerance", "Independent QR error budget", options.numerical.qr_tolerance);
    const auto count = [&](const String& option_name, const String& description, unsigned& setting,
                           unsigned lower, unsigned upper) {
        parsers.append(make_valued_argument_parser("", option_name, description,
            [&setting, lower, upper](const String& value) -> VoidFunction {
                const auto parsed = Bench::parse_unsigned<unsigned>(value);
                if (parsed < lower || parsed > upper) {
                    throw std::invalid_argument("Count outside supported range");
                }
                return [&setting, parsed] { setting = parsed; };
            }));
    };
    count("samples", "Measured rounds", options.numerical.samples, 1u, 100000u);
    count("maximum-partition-depth", "Maximum adaptive depth", options.depth_cap, 1u, 16u);
    count("symbolic-remainder", "Generator capacity (0: interval)", options.numerical.symbolic_remainder, 0u, 100000u);
    count("spatial-order", "Fixed spatial order", options.numerical.spatial_order, 5u, 16u);
    count("temporal-order", "Fixed temporal order", options.numerical.temporal_order, 5u, 16u);
    parsers.append(make_valued_argument_parser("", "policy", "root, static, refinement-only, one-level-recombination or all",
        [&options](const String& value) -> VoidFunction {
            const std::string selected(value);
            if (selected != "all" && selected != "root" && selected != "static" &&
                selected != "refinement-only" && selected != "one-level-recombination") {
                throw std::invalid_argument("Unknown adaptive partition policy");
            }
            return [&options, selected] { options.policy = selected; };
        }));
    parsers.append(make_valued_argument_parser("", "csv", "Summary CSV (step trace uses the suffix .steps.csv)",
        [&options](const String& value) -> VoidFunction {
            const std::string filename(value);
            if (filename.empty()) throw std::invalid_argument("Expected a CSV filename");
            return [&options, filename] { options.numerical.csv = filename; };
        }));
    return parsers;
}

struct Plan {
    const char* label;
    SizeType depth_cap;
    ParameterPartitionPolicy policy;
};

struct Trace {
    double start = 0.0, duration = 0.0, requested = 0.0;
    SizeType retries = 0u, leaves = 0u, depth = 0u;
    SizeType certificate_calls = 0u, failed_certificates = 0u, range_queries = 0u;
    bool changed = false;
    double step_ms = 0.0, certificate_ms = 0.0, diagnostic_ms = 0.0;
    double hull_box_volume = 0.0, sum_leaf_box_volume = 0.0, max_leaf_box_volume = 0.0;
    Widths<5> hull_widths{}, leaf_widths{}, errors{};
};

struct AdaptiveMeasurement {
    bool completed = false;
    double accepted_time = 0.0, total_ms = 0.0;
    SizeType requests = 0u, certificate_calls = 0u, failed_certificates = 0u, range_queries = 0u;
    SizeType retries = 0u, max_leaves = 0u, max_depth = 0u, refinements = 0u, recombinations = 0u;
    double step_ms = 0.0, certificate_ms = 0.0, diagnostic_ms = 0.0;
    std::vector<Trace> steps;
    std::string failure;
};

//! \brief Product of four state bounding-box widths, excluding constant b.
//! \details Images of distinct leaves can overlap. This is a geometric
//! diagnostic, not a validated volume of the reachable set or an acceptance rule.
double box_volume(const Widths<5>& widths) {
    return widths[0u] * widths[1u] * widths[2u] * widths[3u];
}

bool same_partition(const std::vector<ExactBoxType>& before, const std::vector<ExactBoxType>& after) {
    if (before.size() != after.size()) return false;
    for (std::size_t leaf_index = 0u; leaf_index != before.size(); ++leaf_index) {
        if (!definitely(before[leaf_index] == after[leaf_index])) return false;
    }
    return true;
}

AdaptiveMeasurement adaptive_measure(const IntegratorBase& solver, const Problem<5>& problem,
                                     const AdaptiveOptions& options, const Plan& plan) {
    AdaptiveMeasurement measured;
    const auto started = Bench::Clock::now();
    const StepSizeType horizon(options.numerical.duration), hard_cap(options.maximum_step);
    const auto initial_map = solver.function_factory().create_identity(problem.initial);
    AdaptiveStepProposal history(hard_cap);
    StepSizeType accepted_time(0u);
    std::optional<ValidatedIntegrationStep> carried;
    std::vector<ExactBoxType> previous_leaves{problem.initial};
    try {
        while (accepted_time < horizon) {
            if (measured.requests >= 100000u) throw std::runtime_error("Native request limit reached");
            Trace trace;
            const auto proposed = history.propose(horizon - accepted_time);
            const StepSizeType cap(FloatDP(proposed, FloatDP::ROUND_DOWNWARD, dp));
            if (!(cap > StepSizeType(0u))) throw std::runtime_error("No representable positive cap");
            auto request = carried
                ? ValidatedIntegrationRequest(problem.field, *carried, suggest(cap))
                : ValidatedIntegrationRequest(problem.field, initial_map, suggest(cap), accepted_time);
            request.set_parameter_step_certification(plan.depth_cap,
                [&](const ValidatedIntegrationStep& candidate, const ExactBoxType& local_box) {
                    const auto check_started = Bench::Clock::now();
                    ++trace.certificate_calls;
                    ++measured.certificate_calls;
                    const bool certified = [&] {
                        for (SizeType slab_index = 0u; slab_index != candidate.reach_models().size(); ++slab_index) {
                            ++trace.range_queries;
                            ++measured.range_queries;
                            if (!problem.safe(candidate.reach_range(slab_index, local_box, BoundingMethod::Bernstein, 0u))) {
                                return false;
                            }
                        }
                        return true;
                    }();
                    if (!certified) {
                        ++trace.failed_certificates;
                        ++measured.failed_certificates;
                    }
                    const double check_ms = Bench::elapsed_ns(check_started, Bench::Clock::now()) / 1e6;
                    trace.certificate_ms += check_ms;
                    measured.certificate_ms += check_ms;
                    return certified;
                }, plan.policy);
            ++measured.requests;
            const auto step_started = Bench::Clock::now();
            auto result = [&] {
                try {
                    return solver.step(request);
                } catch (...) {
                    measured.step_ms += Bench::elapsed_ns(step_started, Bench::Clock::now()) / 1e6;
                    throw;
                }
            }();
            trace.step_ms = Bench::elapsed_ns(step_started, Bench::Clock::now()) / 1e6;
            measured.step_ms += trace.step_ms;
            const auto h = result.time_step();
            if (!(h > StepSizeType(0u)) || h > cap || result.final_time() > horizon ||
                result.initial_time() != accepted_time || !result.parameter_partition() ||
                !definitely(result.evolve_model().domain() == problem.initial) ||
                !result.has_affine_continuation() ||
                (options.numerical.symbolic_remainder != 0u && result.symbolic_continuation() == nullptr)) {
                throw std::runtime_error("Invalid adaptive common CVDP23 result");
            }
            const auto& accepted_partition = *result.parameter_partition();
            const auto leaves = accepted_partition.subdomains();
            if (!definitely(accepted_partition.domain() == problem.initial) ||
                accepted_partition.maximum_depth() > plan.depth_cap || leaves.empty()) {
                throw std::runtime_error("Invalid accepted CVDP23 partition");
            }
            trace.changed = !same_partition(previous_leaves, leaves);
            if (plan.policy == ParameterPartitionPolicy::STATIC && carried && trace.changed) {
                throw std::runtime_error("Static partition changed after acceptance");
            }
            if (plan.policy == ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY && leaves.size() < previous_leaves.size()) {
                throw std::runtime_error("Refinement-only partition coarsened");
            }

            // Diagnostics are not part of the certificate. Query each
            // accepted leaf of the global endpoint, never materialize it.
            const auto diagnostic_started = Bench::Clock::now();
            std::optional<UpperBoxType> endpoint_hull;
            for (const auto& leaf : leaves) {
                const auto endpoint_box = result.endpoint_range(leaf, BoundingMethod::Bernstein, 0u);
                Widths<5> widths{};
                observe_widths(widths, endpoint_box);
                merge_widths(trace.leaf_widths, widths);
                const double volume = box_volume(widths);
                trace.sum_leaf_box_volume += volume;
                trace.max_leaf_box_volume = std::max(trace.max_leaf_box_volume, volume);
                endpoint_hull = endpoint_hull ? UpperBoxType(hull(*endpoint_hull, endpoint_box)) : endpoint_box;
            }
            observe_widths(trace.hull_widths, *endpoint_hull);
            trace.hull_box_volume = box_volume(trace.hull_widths);
            const auto errors = result.evolve_model().errors();
            if (errors.size() != trace.errors.size()) throw std::runtime_error("Invalid endpoint error dimension");
            for (std::size_t component_index = 0u; component_index != trace.errors.size(); ++component_index) {
                trace.errors[component_index] = errors[component_index].get(dp).raw().get_d();
                if (!std::isfinite(trace.errors[component_index]) || trace.errors[component_index] < 0.0) {
                    throw std::runtime_error("Invalid endpoint error");
                }
            }
            trace.diagnostic_ms = Bench::elapsed_ns(diagnostic_started, Bench::Clock::now()) / 1e6;
            measured.diagnostic_ms += trace.diagnostic_ms;
            trace.start = accepted_time.get_d();
            trace.duration = h.get_d();
            trace.requested = cap.get_d();
            trace.retries = result.parameter_partition_retries();
            trace.leaves = static_cast<SizeType>(leaves.size());
            trace.depth = accepted_partition.maximum_depth();
            if (leaves.size() > previous_leaves.size()) ++measured.refinements;
            if (leaves.size() < previous_leaves.size()) ++measured.recombinations;
            measured.retries += trace.retries;
            measured.max_leaves = std::max(measured.max_leaves, trace.leaves);
            measured.max_depth = std::max(measured.max_depth, trace.depth);
            measured.steps.push_back(trace);
            previous_leaves = leaves;
            history.accept(cap, h);
            const StepSizeType retry_floor(DEFAULT_MINIMUM_STEP_SIZE.value());
            if (hard_cap > retry_floor && h < retry_floor) history = AdaptiveStepProposal(hard_cap);
            accepted_time = result.final_time();
            carried.emplace(std::move(result));
        }
    } catch (const std::exception& failure) {
        measured.failure = failure.what();
    }
    measured.completed = accepted_time == horizon;
    measured.accepted_time = accepted_time.get_d();
    measured.total_ms = Bench::elapsed_ns(started, Bench::Clock::now()) / 1e6;
    return measured;
}

void write_failure(std::ostream& out, const std::string& failure) {
    out << '"';
    for (const char character : failure) {
        if (character == '"') out << '"';
        out << character;
    }
    out << '"';
}

void write_measurement(std::ostream& summary, std::ostream& trace_csv, unsigned sample,
                       const AdaptiveOptions& options, const Plan& plan, const AdaptiveMeasurement& measured) {
    const auto& numerical = options.numerical;
    summary << sample << ',' << plan.label << ',' << plan.depth_cap << ',' << numerical.duration << ','
        << options.maximum_step << ',' << numerical.step_error << ',' << numerical.qr_tolerance << ','
        << numerical.spatial_order << ',' << numerical.temporal_order << ',' << numerical.symbolic_remainder << ','
        << measured.completed << ',' << measured.accepted_time << ',' << measured.requests << ',' << measured.steps.size() << ','
        << measured.retries << ',' << measured.certificate_calls << ',' << measured.failed_certificates << ',' << measured.range_queries << ','
        << measured.max_leaves << ',' << (measured.steps.empty() ? 0u : measured.steps.back().leaves) << ','
        << measured.max_depth << ',' << measured.refinements << ',' << measured.recombinations << ','
        << measured.step_ms << ',' << measured.certificate_ms << ',' << measured.diagnostic_ms << ',' << measured.total_ms << ',';
    write_failure(summary, measured.failure);
    summary << '\n';
    for (std::size_t step_index = 0u; step_index != measured.steps.size(); ++step_index) {
        const auto& trace = measured.steps[step_index];
        trace_csv << sample << ',' << plan.label << ',' << step_index + 1u << ',' << trace.start << ','
            << trace.requested << ',' << trace.duration << ',' << trace.retries << ',' << trace.leaves << ',' << trace.depth << ','
            << trace.changed << ',' << trace.certificate_calls << ',' << trace.failed_certificates << ',' << trace.range_queries << ','
            << trace.step_ms << ',' << trace.certificate_ms << ',' << trace.diagnostic_ms << ',' << trace.hull_box_volume << ','
            << trace.sum_leaf_box_volume << ',' << trace.max_leaf_box_volume;
        for (const auto& widths : {trace.hull_widths, trace.leaf_widths, trace.errors}) {
            for (const double value : widths) trace_csv << ',' << value;
        }
        trace_csv << '\n';
    }
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        AdaptiveOptions options;
        Bench::CommandLine cli;
        cli.add(CommandLineContribution("cvdp23-adaptive-benchmark", adaptive_parsers(options)));
        if (!cli.acquire(argc, argv)) return 0;
        const auto problem = cvdp23();
        const auto& numerical = options.numerical;
        GradedTaylorSeriesIntegrator solver{StepMaximumError(numerical.step_error)};
        solver.set_maximum_spacial_order(static_cast<DegreeType>(numerical.spatial_order));
        solver.set_minimum_spacial_order(static_cast<DegreeType>(numerical.spatial_order));
        solver.set_maximum_temporal_order(static_cast<DegreeType>(numerical.temporal_order));
        solver.set_minimum_temporal_order(static_cast<DegreeType>(numerical.temporal_order));
        if (numerical.symbolic_remainder != 0u) {
            solver.set_remainder_policy(SymbolicRemainderPolicy(numerical.symbolic_remainder));
        }
        solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(numerical.qr_tolerance));
        const std::array<Plan, 4u> available{{
            {"root", 0u, ParameterPartitionPolicy::STATIC},
            {"static", options.depth_cap, ParameterPartitionPolicy::STATIC},
            {"refinement-only", options.depth_cap, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY},
            {"one-level-recombination", options.depth_cap, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}
        }};
        std::vector<Plan> plans;
        for (const auto& plan : available) {
            if (options.policy == "all" || options.policy == plan.label) plans.push_back(plan);
        }
        std::ofstream summary(numerical.csv, std::ios::out | std::ios::trunc);
        std::ofstream trace_csv(numerical.csv + ".steps.csv", std::ios::out | std::ios::trunc);
        if (!summary || !trace_csv) throw std::runtime_error("Cannot open adaptive CVDP23 CSV outputs");
        summary << std::setprecision(17);
        trace_csv << std::setprecision(17);
        summary << "sample,policy,depth_cap,horizon,maximum_step,step_maximum_error,qr_tolerance,"
                   "spatial_order,temporal_order,symbolic_remainder,completed,accepted_time,requests,accepted_steps,"
                   "partition_retries,certificate_calls,failed_certificates,range_queries,max_leaves,final_leaves,"
                   "max_depth,refinement_steps,recombination_steps,step_ms,certificate_ms,diagnostic_ms,total_ms,failure\n";
        trace_csv << "sample,policy,step,start,requested,duration,partition_retries,leaves,depth,changed,"
                     "certificate_calls,failed_certificates,range_queries,step_ms,certificate_ms,diagnostic_ms,"
                     "hull_box_volume,sum_leaf_box_volume,max_leaf_box_volume";
        for (const char* column_prefix : {"hull_width", "max_leaf_width", "endpoint_error"}) {
            for (const auto* component : problem.components) trace_csv << ',' << column_prefix << '_' << component;
        }
        trace_csv << '\n';
        bool complete = true;
        unsigned round = 0u;
        std::vector<AdaptiveMeasurement> measured(plans.size());
        const Bench::Runner runner(cli);
        const auto samples = runner.run("CVDP23 adaptive ARCH guard", numerical.samples, [] {}, [&] {
            for (std::size_t position = 0u; position != plans.size(); ++position) {
                const auto plan_index = (position + round) % plans.size();
                measured[plan_index] = adaptive_measure(solver, problem, options, plans[plan_index]);
            }
        }, [&] {
            if (round >= cli.warmups()) {
                for (std::size_t plan_index = 0u; plan_index != plans.size(); ++plan_index) {
                    write_measurement(summary, trace_csv, round - cli.warmups() + 1u, options, plans[plan_index], measured[plan_index]);
                    complete = complete && measured[plan_index].completed;
                }
                summary.flush();
                trace_csv.flush();
                if (!summary || !trace_csv) throw std::runtime_error("Failed to write adaptive CVDP23 CSV");
            }
            ++round;
        });
        if (samples.size() != numerical.samples) throw std::runtime_error("Incorrect adaptive CVDP23 sample count");
        return complete ? 0 : 2;
    } catch (const std::exception& failure) {
        LOGGING_PRINTLN("benchmark_cvdp23_adaptive: " << failure.what())
        return 1;
    }
}
