/***************************************************************************
 *            benchmarks/splitting_comparison.hpp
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

/** @file benchmarks/splitting_comparison.hpp
 *  @brief Numerical shared/autonomous chart comparison with selectable bounds.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "function/box_function.hpp"
#include "function/function_patch.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator.hpp"
#include "integration/validated_integration_request.hpp"
#include "integration/validated_integration_step.hpp"
#include "logging/logging.hpp"
#include "threading/floating_point_environment.hpp"
#include "threading/thread_manager.hpp"
#include "threading/threading_command_line_interface.hpp"
#include "threading/workload.hpp"
#include "ariadne-benchmarking.hpp"
#include "../src/affine_step_profile.hpp"

namespace Ariadne::SplittingBenchmark {
namespace Bench = Ariadne::Benchmarking;
using Patch = ValidatedVectorMultivariateFunctionPatch;

struct Options {
    double duration = 7.0, fixed_step = 1.0, step_error = 1e-7, qr_tolerance = 1e-7;
    unsigned spatial_order = 5u, temporal_order = 5u, symbolic_remainder = 0u;
    std::optional<unsigned> partition_depth;
    unsigned samples = 1u, bernstein_depth = 2u, bounding_partition_depth = 0u;
    std::string mode = "both", range_evaluation = "apply", csv = "cvdp23.csv";
    bool parallel_patches = true, require_safe = false;
    std::optional<std::string> profile_csv;
};

template<std::size_t N>
struct Problem {
    const char* name;
    ValidatedVectorMultivariateFunction field;
    ExactBoxType initial;
    std::array<const char*, N> components;
    Options defaults;
    bool cvdp;
    bool (*safe)(const UpperBoxType&);
};

inline List<ArgumentParser> argument_parsers(Options& options) {
    List<ArgumentParser> parsers;
    const auto positive = [&](const String& name, const String& description, double& setting) {
        parsers.append(make_valued_argument_parser("", name, description,
            [&setting](const String& value) -> VoidFunction {
                std::size_t used = 0u;
                const std::string input(value);
                const double n = std::stod(input, &used);
                if (used != input.size() || !std::isfinite(n) || n <= 0.0)
                    throw std::invalid_argument("Expected a finite positive value");
                return [&setting, n] { setting = n; };
            }));
    };
    positive("duration", "Time horizon", options.duration);
    positive("fixed-step", "Common observation window (SPRE also uses it as step cap)", options.fixed_step);
    positive("step-maximum-error", "Local step error budget", options.step_error);
    positive("qr-tolerance", "Independent QR tolerance", options.qr_tolerance);
    const auto count = [&](const String& name, const String& description, unsigned& setting,
                           unsigned lower, unsigned upper) {
        parsers.append(make_valued_argument_parser("", name, description,
            [&setting, lower, upper](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n < lower || n > upper) throw std::invalid_argument("Count outside supported range");
                return [&setting, n] { setting = n; };
            }));
    };
    count("samples", "Measured runs", options.samples, 1u, 100000u);
    count("symbolic-remainder", "Generator capacity (0: interval)", options.symbolic_remainder, 0u, 100000u);
    count("spatial-order", "Fixed spatial order (0: default; otherwise 5-16)", options.spatial_order, 0u, 16u);
    count("temporal-order", "Fixed temporal order (0: default; otherwise 5-16)", options.temporal_order, 0u, 16u);
    count("bernstein-depth", "Binary subdivision depth for one selected method", options.bernstein_depth, 0u, 8u);
    count("bounding-partition-depth", "Numerical bounding subdivision depth (0: disabled)", options.bounding_partition_depth, 0u, 16u);
    parsers.append(make_valued_argument_parser("", "partition-depth", "Initial partition bisection depth",
        [&options](const String& value) -> VoidFunction {
            const auto n = Bench::parse_unsigned<unsigned>(value);
            if (n > 16u) throw std::invalid_argument("Partition depth must not exceed 16");
            return [&options, n] { options.partition_depth = n; };
        }));
    const auto flag = [&](const String& name, const String& description, bool& setting) {
        parsers.append(make_valued_argument_parser("", name, description,
            [&setting](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n > 1u) throw std::invalid_argument("Expected 0 or 1");
                return [&setting, n] { setting = n == 1u; };
            }));
    };
    flag("parallel-patches", "Parallel range batches in shared mode", options.parallel_patches);
    flag("require-safe", "Return failure if any selected bound fails the property", options.require_safe);
    const auto choice = [&](const String& name, const String& description, std::string& setting,
                            std::vector<std::string> values) {
        parsers.append(make_valued_argument_parser("", name, description,
            [&setting, values](const String& value) -> VoidFunction {
                const std::string input(value);
                if (std::find(values.begin(), values.end(), input) == values.end())
                    throw std::invalid_argument("Unsupported option value");
                return [&setting, input] { setting = input; };
            }));
    };
    choice("mode", "autonomous, shared or both", options.mode, {"autonomous", "shared", "both"});
    choice("range-evaluation", "apply, taylor, bernstein, taylor-bernstein or all", options.range_evaluation,
           {"apply", "taylor", "bernstein", "taylor-bernstein", "all"});
    parsers.append(make_valued_argument_parser("", "csv", "Per-sample CSV output",
        [&options](const String& value) -> VoidFunction {
            const std::string filename(value);
            if (filename.empty()) throw std::invalid_argument("Expected a CSV filename");
            return [&options, filename] { options.csv = filename; };
        }));
    parsers.append(make_valued_argument_parser("", "profile-csv", "Optional per-window numerical diagnostic CSV",
        [&options](const String& value) -> VoidFunction {
            const std::string filename(value);
            if (filename.empty()) throw std::invalid_argument("Expected a profile CSV filename");
            return [&options, filename] { options.profile_csv = filename; };
        }));
    return parsers;
}

struct RangePlan {
    const char* label;
    std::optional<BoundingSelection> method;
    SizeType depth;
};

inline std::vector<RangePlan> range_plans(const Options& options, bool cvdp) {
    std::vector<RangePlan> plans;
    const auto& selection = options.range_evaluation;
    // Keep the historical guard gate fixed for SPRE, independent of the diagnostic method.
    if (!cvdp || selection == "all" || selection == "apply")
        plans.push_back({"apply", std::nullopt, 0u});
    if (selection == "all" || selection == "taylor")
        plans.push_back({"taylor", BoundingSelection{BoundingMethod::Taylor}, 0u});
    const std::vector<SizeType> depths = selection == "all" ? std::vector<SizeType>{0u, 2u, 4u}
                                                           : std::vector<SizeType>{options.bernstein_depth};
    for (const auto depth: depths) {
        if (selection == "all" || selection == "bernstein")
            plans.push_back({"bernstein", BoundingSelection{BoundingMethod::Bernstein}, depth});
        if (selection == "all" || selection == "taylor-bernstein")
            plans.push_back({"taylor-bernstein", BoundingSelection{BoundingPolicy({BoundingMethod::Taylor, BoundingMethod::Bernstein})}, depth});
    }
    return plans;
}

inline UpperBoxType evaluate_range(const Patch& map, const ExactBoxType& domain, const RangePlan& plan) {
    if (!plan.method) return UpperBoxType(Ariadne::apply(map, domain));
    return std::visit([&](const auto& selected) {
        return UpperBoxType(map.range(domain, selected, plan.depth));
    }, *plan.method);
}

template<std::size_t N> using Widths = std::array<double, N>;

template<std::size_t N>
void merge_widths(Widths<N>& target, const Widths<N>& source) {
    for (std::size_t i = 0u; i < N; ++i) target[i] = std::max(target[i], source[i]);
}

template<std::size_t N>
void observe_widths(Widths<N>& widths, const UpperBoxType& box) {
    if (box.dimension() != N) throw std::runtime_error("Invalid range dimension");
    for (SizeType i = 0u; i < box.dimension(); ++i) {
        const double width = box[i].upper_bound().raw().get_d() - box[i].lower_bound().raw().get_d();
        if (!std::isfinite(width) || width < 0.0) throw std::runtime_error("Nonfinite or empty comparison range");
        widths[i] = std::max(widths[i], width);
    }
}

template<std::size_t N>
struct RangeWork {
    Widths<N> endpoint{}, reach{}, last{};
    double milliseconds = 0.0;
    SizeType violations = 0u, batches = 0u, tasks = 0u;
    bool safe = true;
};

// Each worker owns its own collection; merge only after the workers join.
struct StepDiagnostics {
    IntegrationDetail::AffineStepProfile numerical;
    double requested_sum = 0.0, accepted_sum = 0.0, maximum_accepted = 0.0;
    std::optional<double> minimum_accepted;

    void accept(double duration) {
        accepted_sum += duration;
        maximum_accepted = std::max(maximum_accepted, duration);
        if (!minimum_accepted || duration < *minimum_accepted) minimum_accepted = duration;
    }
    void merge(const StepDiagnostics& other) {
        requested_sum += other.requested_sum;
        accepted_sum += other.accepted_sum;
        maximum_accepted = std::max(maximum_accepted, other.maximum_accepted);
        if (other.minimum_accepted && (!minimum_accepted || *other.minimum_accepted < *minimum_accepted))
            minimum_accepted = other.minimum_accepted;
        for (std::size_t i = 0u; i < numerical.measurements.size(); ++i) {
            numerical.measurements[i].calls += other.numerical.measurements[i].calls;
            numerical.measurements[i].seconds += other.numerical.measurements[i].seconds;
        }
        for (std::size_t i = 0u; i < numerical.events.size(); ++i)
            numerical.events[i] += other.numerical.events[i];
    }
};

template<std::size_t N>
struct WindowDiagnostics {
    double start = 0.0, end = 0.0, integration_ms = 0.0;
    SizeType calls = 0u, steps = 0u;
    bool completed = false;
    StepDiagnostics step;
    Widths<N> errors{}, final_errors{}, final_widths{};
};

template<std::size_t N>
struct Work {
    explicit Work(std::size_t count, bool profile = false) : ranges(count) {
        if (profile) diagnostics.emplace();
    }
    SizeType calls = 0u, steps = 0u, slabs = 0u;
    double integration_ms = 0.0;
    Widths<N> errors{}, last_errors{};
    std::vector<RangeWork<N>> ranges;
    std::optional<StepDiagnostics> diagnostics;
};

struct Group {
    Patch initial;
    std::vector<ExactBoxType> domains;
    std::optional<ValidatedIntegrationStep> carried;
    std::optional<AdaptiveStepProposal> history;
};

template<std::size_t N>
struct Measurement {
    explicit Measurement(std::size_t count) : work(count), final_widths(count) {}
    Work<N> work;
    std::vector<Widths<N>> final_widths;
    std::vector<WindowDiagnostics<N>> profiles;
    Widths<N> final_errors{};
    std::size_t models = 0u, materializations = 0u;
    SizeType windows = 0u;
    double setup_ms = 0.0, total_ms = 0.0, accepted_time = 0.0;
    bool completed = false;
    std::string failure;
};

inline void arch_initial_domains(const ExactBoxType& domain, std::vector<ExactBoxType>& domains) {
    if (!possibly(UpperBoxType(domain).radius() > ExactDouble(0.08))) {
        domains.push_back(domain);
        return;
    }
    const auto children = domain.split();
    if (children.first == domain || children.second == domain)
        throw std::runtime_error("Initial bisection did not reduce the domain");
    arch_initial_domains(children.first, domains);
    arch_initial_domains(children.second, domains);
}

template<std::size_t N>
std::vector<ExactBoxType> partition(const Problem<N>& problem, const Options& options) {
    if (problem.cvdp && !options.partition_depth) {
        std::vector<ExactBoxType> domains;
        arch_initial_domains(problem.initial, domains);
        return domains;
    }
    std::vector<ExactBoxType> domains{problem.initial};
    const SizeType axes = problem.cvdp ? problem.initial.dimension() : 2u;
    for (unsigned level = 0u; level < options.partition_depth.value_or(2u); ++level) {
        std::vector<ExactBoxType> children;
        children.reserve(2u * domains.size());
        for (const auto& d: domains) {
            const auto halves = Ariadne::split(d, level % axes);
            children.push_back(halves.first);
            children.push_back(halves.second);
        }
        domains = std::move(children);
    }
    return domains;
}

template<std::size_t N>
void observe_ranges(const Problem<N>& problem, const Group& group, const ValidatedIntegrationStep& certificate,
                    const RangePlan& plan, bool parallel_patches, RangeWork<N>& work) {
    const auto started = Bench::Clock::now();
    const auto time_index = *certificate.reach_time_index();
    struct Batch {
        Widths<N> reach{}, endpoint{};
        bool safe = true;
        std::exception_ptr failure;
    };
    const SizeType task_count = parallel_patches
        ? std::max<SizeType>(1u, std::min<SizeType>(group.domains.size(), ThreadManager::instance().concurrency())) : 1u;
    std::vector<Batch> results(task_count);
    const int rounding_mode = std::fegetround();
    const auto run_batch = [&](const SizeType& task) {
        auto& local = results[task];
        try {
            ScopedRoundingMode rounding(rounding_mode);
            const SizeType begin = group.domains.size() * task / task_count;
            const SizeType end = group.domains.size() * (task + 1u) / task_count;
            for (SizeType j = begin; j < end; ++j) {
                const auto& d = group.domains[j];
                for (const auto& reach: certificate.reach_models()) {
                    auto tube_domain = reach.domain();
                    for (SizeType k = 0u; k < d.dimension(); ++k)
                        tube_domain[k < time_index ? k : k + 1u] = d[k];
                    const auto tube = evaluate_range(reach, tube_domain, plan);
                    observe_widths(local.reach, tube);
                    local.safe = local.safe && problem.safe(tube);
                }
                observe_widths(local.endpoint, evaluate_range(certificate.evolve_model(), d, plan));
            }
        } catch (...) {
            local.failure = std::current_exception();
        }
    };
    if (task_count <= 1u) {
        run_batch(0u);
    } else {
        StaticWorkload<SizeType> workload(run_batch);
        for (SizeType task = 0u; task < task_count; ++task) workload.append(task);
        ++work.batches;
        work.tasks += task_count;
        workload.process();
    }
    Widths<N> latest{};
    bool safe = true;
    for (const auto& local: results) {
        if (local.failure) std::rethrow_exception(local.failure);
        merge_widths(work.reach, local.reach);
        merge_widths(latest, local.endpoint);
        safe = safe && local.safe;
    }
    work.last = latest;
    merge_widths(work.endpoint, latest);
    work.safe = work.safe && safe;
    if (!safe) ++work.violations;
    work.milliseconds += Bench::elapsed_ns(started, Bench::Clock::now()) / 1e6;
}

template<std::size_t N>
void integrate_window(const Problem<N>& problem, const Options& options, const std::vector<RangePlan>& plans,
                      const GradedTaylorSeriesIntegrator& solver, Group& group,
                      const StepSizeType& start, const StepSizeType& duration, bool parallel_patches,
                      bool progress, Work<N>& work) {
    const auto master = group.initial.domain();
    const StepSizeType stop = start + duration;
    const StepSizeType cap = problem.cvdp ? StepSizeType(0.02) : duration;
    StepSizeType time = start;
    while (time < stop) {
        if (work.calls >= 100000u) throw std::runtime_error("Too many native requests in one observation window");
        const auto remaining = stop - time;
        if (problem.cvdp && !group.history) group.history.emplace(cap);
        const auto proposed = group.history ? group.history->propose(remaining) : (remaining < cap ? remaining : cap);
        const StepSizeType maximum_step(FloatDP(proposed, FloatDP::ROUND_DOWNWARD, dp));
        if (!(maximum_step > StepSizeType(0u))) throw std::runtime_error("Unrepresentable positive step cap");
        const auto request = group.carried
            ? ValidatedIntegrationRequest(problem.field, *group.carried, suggest(maximum_step))
            : ValidatedIntegrationRequest(problem.field, group.initial, suggest(maximum_step), time);
        if (progress && (work.calls == 0u || work.calls % 50u == 0u))
            std::cerr << problem.name << " native request " << work.calls + 1u << " at t=" << time.get_d() << std::endl;
        const auto step_started = Bench::Clock::now();
        ++work.calls;
        if (work.diagnostics) work.diagnostics->requested_sum += maximum_step.get_d();
        auto certificate = [&] {
            IntegrationDetail::ScopedAffineStepProfile profile(
                work.diagnostics ? &work.diagnostics->numerical : nullptr);
            return solver.step(request);
        }();
        work.integration_ms += Bench::elapsed_ns(step_started, Bench::Clock::now()) / 1e6;
        const auto h = certificate.time_step();
        if (!(h > StepSizeType(0u)) || h > maximum_step || h > remaining || certificate.initial_time() != time ||
            !certificate.has_evolve_model() || !certificate.has_reach_models() || !certificate.reach_time_index() ||
            !certificate.has_affine_continuation() || (options.symbolic_remainder != 0u && certificate.symbolic_continuation() == nullptr))
            throw std::runtime_error("Invalid or missing native continuation certificate");
        if (certificate.evolve_model().domain() != master || certificate.evolve_model().result_size() != N)
            throw std::runtime_error("Native endpoint changed the original chart");
        for (SizeType i = 0u; i < certificate.reach_models().size(); ++i) {
            const auto& reach = certificate.reach_models()[i];
            if (*certificate.reach_time_index() >= reach.argument_size() ||
                reach.argument_size() != master.dimension() + 1u || reach.result_size() != N ||
                certificate.reach_parameter_domain(i) != master)
                throw std::runtime_error("Native reach changed the original chart");
        }
        ++work.steps;
        if (work.diagnostics) work.diagnostics->accept(h.get_d());
        work.slabs += certificate.reach_models().size();
        for (std::size_t i = 0u; i < plans.size(); ++i)
            observe_ranges(problem, group, certificate, plans[i], parallel_patches, work.ranges[i]);
        const auto errors = certificate.evolve_model().errors();
        if (errors.size() != N) throw std::runtime_error("Invalid native endpoint error dimension");
        for (SizeType i = 0u; i < errors.size(); ++i) {
            const double value = errors[i].get(dp).raw().get_d();
            if (!std::isfinite(value) || value < 0.0) throw std::runtime_error("Invalid native endpoint error");
            work.errors[i] = std::max(work.errors[i], value);
            work.last_errors[i] = value;
        }
        if (!problem.cvdp && !work.ranges.front().safe)
            throw std::runtime_error("Cannot certify approaching throughout native reach step");
        if (group.history) {
            group.history->accept(maximum_step, h);
            const StepSizeType retry_floor(DEFAULT_MINIMUM_STEP_SIZE.value());
            if (cap > retry_floor && h < retry_floor) group.history.reset();
        }
        time = time + h;
        group.carried.emplace(std::move(certificate));
    }
}

template<std::size_t N>
Measurement<N> measure(const Problem<N>& problem, const Options& options,
                       const std::vector<ExactBoxType>& domains, const std::vector<RangePlan>& plans,
                       const GradedTaylorSeriesIntegrator& solver, bool shared) {
    Measurement<N> result(plans.size());
    const auto started = Bench::Clock::now();
    result.models = shared ? 1u : domains.size();
    try {
        std::vector<Group> groups;
        groups.reserve(result.models);
        const auto& factory = solver.function_factory();
        if (shared) {
            groups.push_back({factory.create_identity(problem.initial), domains, std::nullopt, std::nullopt});
        } else {
            const auto source = factory.create_identity(problem.initial);
            for (const auto& d: domains) {
                groups.push_back({problem.cvdp ? factory.create_identity(d) : restriction(source, d),
                                  {d}, std::nullopt, std::nullopt});
                if (d != problem.initial) ++result.materializations;
            }
        }
        result.setup_ms = Bench::elapsed_ns(started, Bench::Clock::now()) / 1e6;
        const StepSizeType horizon(options.duration), window(options.fixed_step);
        StepSizeType time(0u);
        while (time < horizon) {
            const auto remaining = horizon - time;
            const auto h = remaining < window ? remaining : window;
            std::vector<Work<N>> work;
            work.reserve(groups.size());
            for (std::size_t i = 0u; i < groups.size(); ++i) work.emplace_back(plans.size(), options.profile_csv.has_value());
            std::vector<std::exception_ptr> failures(groups.size());
            const int rounding_mode = std::fegetround();
            const auto run_group = [&](const SizeType& i) {
                try {
                    ScopedRoundingMode rounding(rounding_mode);
                    const GradedTaylorSeriesIntegrator local(solver);
                    integrate_window(problem, options, plans, local, groups[i], time, h,
                                     shared && options.parallel_patches, i == 0u, work[i]);
                } catch (...) {
                    failures[i] = std::current_exception();
                }
            };
            if (groups.size() == 1u) {
                run_group(0u);
            } else {
                StaticWorkload<SizeType> workload(run_group);
                for (SizeType i = 0u; i < groups.size(); ++i) workload.append(i);
                workload.process();
            }
            Widths<N> final_errors{};
            std::vector<Widths<N>> final_widths(plans.size());
            std::optional<WindowDiagnostics<N>> diagnostic;
            if (options.profile_csv) {
                diagnostic.emplace();
                diagnostic->start = time.get_d();
                diagnostic->end = (time + h).get_d();
                diagnostic->completed = std::none_of(failures.begin(), failures.end(),
                    [](const auto& failure) { return static_cast<bool>(failure); });
            }
            for (const auto& local: work) {
                if (diagnostic) {
                    diagnostic->calls += local.calls;
                    diagnostic->steps += local.steps;
                    diagnostic->integration_ms += local.integration_ms;
                    diagnostic->step.merge(*local.diagnostics);
                    merge_widths(diagnostic->errors, local.errors);
                }
                result.work.calls += local.calls;
                result.work.steps += local.steps;
                result.work.slabs += local.slabs;
                result.work.integration_ms += local.integration_ms;
                merge_widths(result.work.errors, local.errors);
                merge_widths(final_errors, local.last_errors);
                for (std::size_t i = 0u; i < plans.size(); ++i) {
                    const auto& observed = local.ranges[i];
                    auto& aggregate = result.work.ranges[i];
                    merge_widths(aggregate.endpoint, observed.endpoint);
                    merge_widths(aggregate.reach, observed.reach);
                    merge_widths(final_widths[i], observed.last);
                    aggregate.milliseconds += observed.milliseconds;
                    aggregate.batches += observed.batches;
                    aggregate.tasks += observed.tasks;
                    aggregate.violations += observed.violations;
                    aggregate.safe = aggregate.safe && observed.safe;
                }
            }
            if (diagnostic) {
                diagnostic->final_errors = final_errors;
                diagnostic->final_widths = final_widths.front();
                result.profiles.push_back(std::move(*diagnostic));
            }
            for (const auto& failure: failures)
                if (failure) std::rethrow_exception(failure);
            time = time + h;
            ++result.windows;
            result.accepted_time = time.get_d();
            result.final_widths = std::move(final_widths);
            result.final_errors = final_errors;
        }
        result.completed = true;
    } catch (const std::exception& failure) {
        result.failure = failure.what();
    }
    result.total_ms = Bench::elapsed_ns(started, Bench::Clock::now()) / 1e6;
    std::cerr << problem.name << ' ' << (shared ? "shared" : "autonomous")
              << ": completed=" << result.completed << ", accepted time=" << result.accepted_time
              << ", campaign ms=" << result.total_ms << ", " << result.failure << std::endl;
    return result;
}

inline std::string profile_column(const char* label) {
    std::string result(label);
    std::replace(result.begin(), result.end(), '-', '_');
    return result;
}

template<std::size_t N>
void write_profile_header(std::ostream& out, const Problem<N>& problem) {
    using namespace IntegrationDetail;
    out << std::setprecision(17)
        << "sample,mode,partition_depth,bounding_partition_depth,concurrency,range_evaluation,"
           "window_start,window_end,completed,native_calls,native_steps,native_work_ms,"
           "requested_duration_sum,accepted_duration_sum,min_accepted_duration,max_accepted_duration";
    for (std::size_t i = 0u; i < AffineStepProfile::stage_count; ++i) {
        const auto label = profile_column(affine_profile_stage_name(static_cast<AffineProfileStage>(i)));
        out << ",stage_" << label << "_calls,stage_" << label << "_ms";
    }
    for (std::size_t i = 0u; i < AffineStepProfile::event_count; ++i)
        out << ",event_" << profile_column(affine_profile_event_name(static_cast<AffineProfileEvent>(i)));
    for (const char* prefix: {"max_error", "final_error", "final_width"})
        for (const auto* component: problem.components) out << ',' << prefix << '_' << component;
    out << '\n';
}

template<std::size_t N>
void write_profiles(std::ostream& out, unsigned sample, const char* mode, const Options& options,
                    bool cvdp, const RangePlan& plan, const Measurement<N>& measurement) {
    for (const auto& window: measurement.profiles) {
        const auto& step = window.step;
        out << sample << ',' << mode << ','
            << (options.partition_depth ? std::to_string(*options.partition_depth) : (cvdp ? "arch-radius" : "2")) << ','
            << options.bounding_partition_depth << ',' << ThreadManager::instance().concurrency() << ',' << plan.label << ','
            << window.start << ',' << window.end << ',' << window.completed << ',' << window.calls << ',' << window.steps << ','
            << window.integration_ms << ',' << step.requested_sum << ',' << step.accepted_sum << ',';
        if (step.minimum_accepted) out << *step.minimum_accepted;
        out << ',';
        if (step.minimum_accepted) out << step.maximum_accepted;
        for (const auto& stage: step.numerical.measurements)
            out << ',' << stage.calls << ',' << stage.seconds * 1000.0;
        for (const auto count: step.numerical.events) out << ',' << count;
        for (const auto error: window.errors) out << ',' << error;
        for (const auto& widths: {window.final_errors, window.final_widths}) {
            for (const auto value: widths) {
                out << ',';
                if (window.completed) out << value;
            }
        }
        out << '\n';
    }
}

template<std::size_t N>
int run(const Problem<N>& problem, int argc, const char* argv[]) {
    try {
        Options options = problem.defaults;
        Bench::CommandLine cli;
        ThreadManager::instance().set_maximum_concurrency();
        cli.add(threading_command_line_contribution());
        cli.add(CommandLineContribution("integration-splitting-benchmark", argument_parsers(options)));
        if (!cli.acquire(argc, argv)) return 0;
        if (options.fixed_step > 1.0 || (!problem.cvdp && (options.duration >= 120.0 ||
            options.partition_depth.value_or(2u) > 8u)) ||
            (options.spatial_order != 0u && options.spatial_order < 5u) ||
            (options.temporal_order != 0u && options.temporal_order < 5u))
            throw std::invalid_argument("Invalid observation window, horizon, partition depth or order");
        GradedTaylorSeriesIntegrator solver{StepMaximumError(options.step_error)};
        solver.set_bounding_partition_depth(options.bounding_partition_depth);
        if (options.spatial_order != 0u) {
            solver.set_maximum_spacial_order(static_cast<DegreeType>(options.spatial_order));
            solver.set_minimum_spacial_order(static_cast<DegreeType>(options.spatial_order));
        }
        if (options.temporal_order != 0u) {
            solver.set_maximum_temporal_order(static_cast<DegreeType>(options.temporal_order));
            solver.set_minimum_temporal_order(static_cast<DegreeType>(options.temporal_order));
        }
        if (!problem.cvdp) solver.set_dynamic_directional_continuation(false);
        if (options.symbolic_remainder != 0u)
            solver.set_remainder_policy(SymbolicRemainderPolicy(options.symbolic_remainder));
        solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(options.qr_tolerance));
        const auto domains = partition(problem, options);
        const auto plans = range_plans(options, problem.cvdp);
        if (options.profile_csv && *options.profile_csv == options.csv)
            throw std::invalid_argument("Profile and comparison CSV paths must differ");
        std::ofstream csv(options.csv, std::ios::out | std::ios::trunc);
        if (!csv) throw std::runtime_error("Cannot open comparison CSV");
        std::ofstream profile_output;
        if (options.profile_csv) {
            profile_output.open(*options.profile_csv, std::ios::out | std::ios::trunc);
            if (!profile_output) throw std::runtime_error("Cannot open profile CSV");
            write_profile_header(profile_output, problem);
        }
        csv << std::setprecision(17);
        csv << "sample,mode,range_evaluation,bernstein_depth,duration,fixed_step,maximum_step,partition_depth,bounding_partition_depth,concurrency,parallel_patches,"
               "completed,accepted_time,accepted_windows,domains,models,materializations,setup_ms,campaign_total_ms,"
               "native_step_calls,native_steps,native_reach_slabs,native_step_work_ms,range_work_ms,parallel_patch_batches,parallel_patch_tasks,"
               "steps_with_possible_violations,safe,step_maximum_error,qr_tolerance,spatial_order,temporal_order,symbolic_remainder,max_endpoint_error";
        for (const char* prefix: {"max_endpoint_width", "max_reach_width", "final_width", "max_endpoint_error", "final_error"})
            for (const auto* component: problem.components) csv << ',' << prefix << '_' << component;
        csv << '\n';
        Bench::Runner runner(cli);
        unsigned round = 0u;
        bool complete = true;
        std::optional<Measurement<N>> autonomous, shared;
        const auto completed = runner.run(problem.name, options.samples, [] {}, [&] {
            const auto run_autonomous = [&] {
                if (options.mode != "shared") autonomous.emplace(measure(problem, options, domains, plans, solver, false));
            };
            const auto run_shared = [&] {
                if (options.mode != "autonomous") shared.emplace(measure(problem, options, domains, plans, solver, true));
            };
            if (round % 2u == 0u) { run_autonomous(); run_shared(); }
            else { run_shared(); run_autonomous(); }
        }, [&] {
            if (round >= cli.warmups()) {
                const auto write = [&](const char* mode, const Measurement<N>& m) {
                    complete = complete && m.completed;
                    if (options.profile_csv)
                        write_profiles(profile_output, round - cli.warmups() + 1u, mode, options, problem.cvdp, plans.front(), m);
                    for (std::size_t i = 0u; i < plans.size(); ++i) {
                        const auto& plan = plans[i];
                        const auto& observed = m.work.ranges[i];
                        complete = complete && (!options.require_safe || observed.safe);
                        csv << round - cli.warmups() + 1u << ',' << mode << ',' << plan.label << ',' << plan.depth << ','
                            << options.duration << ',' << options.fixed_step << ',' << (problem.cvdp ? 0.02 : options.fixed_step) << ','
                            << (options.partition_depth ? std::to_string(*options.partition_depth) : (problem.cvdp ? "arch-radius" : "2")) << ','
                            << options.bounding_partition_depth << ','
                            << ThreadManager::instance().concurrency() << ',' << options.parallel_patches << ','
                            << m.completed << ',' << m.accepted_time << ',' << m.windows << ',' << domains.size() << ','
                            << m.models << ',' << m.materializations << ',' << std::llround(m.setup_ms) << ',' << std::llround(m.total_ms) << ','
                            << m.work.calls << ',' << m.work.steps << ',' << m.work.slabs << ',' << std::llround(m.work.integration_ms) << ','
                            << std::llround(observed.milliseconds) << ',' << observed.batches << ',' << observed.tasks << ','
                            << observed.violations << ',' << (m.completed && observed.safe) << ','
                            << options.step_error << ',' << options.qr_tolerance << ',' << options.spatial_order << ','
                            << options.temporal_order << ',' << options.symbolic_remainder << ','
                            << *std::max_element(m.work.errors.begin(), m.work.errors.end());
                        for (const auto& widths: {observed.endpoint, observed.reach, m.final_widths[i], m.work.errors, m.final_errors})
                            for (const double value: widths) csv << ',' << value;
                        csv << '\n';
                    }
                };
                if (autonomous) write("autonomous", *autonomous);
                if (shared) write("shared", *shared);
                csv.flush();
                if (!csv) throw std::runtime_error("Failed to write comparison CSV");
                if (options.profile_csv) {
                    profile_output.flush();
                    if (!profile_output) throw std::runtime_error("Failed to write profile CSV");
                }
            }
            ++round;
        });
        if (completed.size() != options.samples) throw std::runtime_error("Incorrect comparison sample count");
        return complete ? 0 : 2;
    } catch (const std::exception& failure) {
        LOGGING_PRINTLN(problem.name << ": " << failure.what())
        return 1;
    }
}
} // namespace Ariadne::SplittingBenchmark
