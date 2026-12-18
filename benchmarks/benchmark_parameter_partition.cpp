/***************************************************************************
 *            benchmarks/benchmark_parameter_partition.cpp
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file benchmarks/benchmark_parameter_partition.cpp
 *  @brief Compare common physical step certification policies at matched accuracy.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <optional>
#include <stdexcept>
#include <string>

#include "ariadne-integration.hpp"
#include "ariadne-benchmarking.hpp"
#include "logging/logging.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
using X = FloatDPBounds;

constexpr double native_tolerance = 1e-7;
constexpr double physical_tolerance = 1e-7;

// The exact solution is x(t)=x0+a(1-a)(t-3t^2/4), 0<=t<=5/4.
// The fixed physical observation box [-1/32,7/32] contains every
// trajectory. Its exact upper support is 1/128+1/12 < 7/32.
// On a full first unit step, the quadratic tensor Bernstein hull can
// instead reach 1/128+1/4. Both parameter halves have upper bound
// 1/128+1/8. This is a containment workload, not a local error target.
struct Problem {
    ExactBoxType initial{{-0.0078125_x, 0.0078125_x}};
    ExactBoxType parameters{{0.0_x, 1.0_x}};
    ExactBoxType target{{-0.03125_x, 0.21875_x}};
    StepSizeType horizon{1.25_x};
    ValidatedVectorMultivariateFunction field;

    Problem() : field(make_field()) {}

  private:
    static ValidatedVectorMultivariateFunction make_field() {
        const auto clock = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        return EffectiveVectorMultivariateFunction{parameter * (1 - parameter) * (2 - 3 * clock) / 2};
    }
};

struct Options {
    unsigned samples = 3u;
    unsigned maximum_depth = 4u;
    unsigned symbolic_capacity = 0u;
    unsigned qr = 0u;
    StepSizeType maximum_step{1u};
    std::string solver = "all";
    std::string csv = "parameter_partition.csv";
};

StepSizeType parse_cap(const String& value) {
    const std::string input(value);
    const auto slash = input.find('/');
    const auto numerator = Bench::parse_unsigned<unsigned>(String(input.substr(0, slash)));
    const auto denominator = slash == std::string::npos ? 1u
        : Bench::parse_unsigned<unsigned>(String(input.substr(slash + 1u)));
    if (numerator == 0u || denominator == 0u || (denominator & (denominator - 1u)) != 0u) {
        throw std::invalid_argument("Maximum step must be a positive dyadic fraction");
    }
    StepSizeType result(numerator);
    for (unsigned divisor = denominator; divisor > 1u; divisor /= 2u) {
        result = hlf(result);
    }
    return result;
}

List<ArgumentParser> argument_parsers(Options& options) {
    List<ArgumentParser> parsers;
    const auto count = [&](const String& option_name, const String& description,
                           unsigned& setting, unsigned lower, unsigned upper) {
        parsers.append(make_valued_argument_parser("", option_name, description,
            [&setting, lower, upper](const String& value) -> VoidFunction {
                const auto parsed = Bench::parse_unsigned<unsigned>(value);
                if (parsed < lower || parsed > upper) {
                    throw std::invalid_argument("Count outside supported range");
                }
                return [&setting, parsed] { setting = parsed; };
            }));
    };
    count("samples", "Measured rounds", options.samples, 1u, 100000u);
    count("maximum-partition-depth", "Maximum depth for the three partition policies", options.maximum_depth, 1u, 16u);
    count("symbolic-remainder", "Generator capacity (0: interval)", options.symbolic_capacity, 0u, 100000u);
    count("qr", "Use QR preconditioning (0 or 1)", options.qr, 0u, 1u);
    parsers.append(make_valued_argument_parser("", "maximum-step", "Dyadic duration cap, e.g. 1/2",
        [&options](const String& value) -> VoidFunction {
            const auto parsed = parse_cap(value);
            return [&options, parsed] { options.maximum_step = parsed; };
        }));
    parsers.append(make_valued_argument_parser("", "solver", "taylor, graded or all",
        [&options](const String& value) -> VoidFunction {
            const std::string selected(value);
            if (selected != "taylor" && selected != "graded" && selected != "all") {
                throw std::invalid_argument("Unknown numerical solver");
            }
            return [&options, selected] { options.solver = selected; };
        }));
    parsers.append(make_valued_argument_parser("", "csv", "Per-sample CSV output",
        [&options](const String& value) -> VoidFunction {
            const std::string filename(value);
            if (filename.empty()) throw std::invalid_argument("Expected a CSV filename");
            return [&options, filename] { options.csv = filename; };
        }));
    return parsers;
}

struct Plan {
    const char* label;
    SizeType maximum_depth;
    ParameterPartitionPolicy policy;
};

struct Measurement {
    bool completed = false;
    StepSizeType accepted_time{0u};
    SizeType requests = 0u;
    SizeType accepted_steps = 0u;
    SizeType partition_retries = 0u;
    SizeType certificate_calls = 0u;
    SizeType failed_certificates = 0u;
    SizeType range_queries = 0u;
    SizeType maximum_leaves = 0u;
    SizeType final_leaves = 0u;
    SizeType maximum_depth = 0u;
    SizeType final_depth = 0u;
    double minimum_step = 0.0;
    double maximum_step = 0.0;
    double first_step = 0.0;
    double step_ms = 0.0;
    double certificate_ms = 0.0;
    double total_ms = 0.0;
    double final_endpoint_error = 0.0;
    std::string failure;
};

//! \brief An independent analytic endpoint sanity check, not an ODE proof.
void check_endpoint(const ValidatedIntegrationStep& step) {
    const X clock(step.final_time(), dp);
    for (const X& parameter : {X(0u, dp), X(0.5_x, dp), X(1u, dp)}) {
        const X expected = parameter * (X(1u, dp) - parameter)
            * (clock - X(0.75_x, dp) * sqr(clock));
        const auto value = step.evolve_model()(Vector<X>{X(0u, dp), parameter});
        const X actual = value[0u];
        if (!is_finite(actual.lower_raw()) || !is_finite(actual.upper_raw()) ||
            actual.lower_raw() > expected.lower_raw() || actual.upper_raw() < expected.upper_raw()) {
            throw std::runtime_error("Endpoint enclosure misses analytic reference");
        }
    }
}

Measurement measure(const IntegratorBase& solver, const Problem& problem,
                    const Options& options, const Plan& plan) {
    Measurement observed;
    const auto started = Bench::Clock::now();
    const auto chart = product(problem.initial, problem.parameters);
    std::optional<ValidatedIntegrationStep> carried;
    // The identical physical predicate is used for every policy, including
    // the root-only baseline. Its evaluation is counted for rejected trials.
    const ParameterStepCertificate condition = [&](
        const ValidatedIntegrationStep& candidate, const ExactBoxType& local_box) {
        const auto check_started = Bench::Clock::now();
        ++observed.certificate_calls;
        const bool certified = [&] {
            for (SizeType slab_index = 0u; slab_index != candidate.reach_models().size(); ++slab_index) {
                ++observed.range_queries;
                if (!definitely(subset(candidate.reach_range(slab_index, local_box), problem.target))) {
                    return false;
                }
            }
            ++observed.range_queries;
            return definitely(subset(candidate.endpoint_range(local_box), problem.target));
        }();
        if (!certified) ++observed.failed_certificates;
        observed.certificate_ms += Bench::elapsed_ns(check_started, Bench::Clock::now()) / 1e6;
        return certified;
    };

    while (observed.accepted_time < problem.horizon) {
        if (observed.requests >= 10000u) {
            observed.failure = "request-limit";
            break;
        }
        const auto remaining = problem.horizon - observed.accepted_time;
        const auto cap = remaining < options.maximum_step ? remaining : options.maximum_step;
        const StepSizeType maximum(FloatDP(cap, FloatDP::ROUND_DOWNWARD, dp));
        if (!(maximum > StepSizeType(0u))) {
            throw std::runtime_error("No representable positive duration");
        }
        auto request = carried
            ? ValidatedIntegrationRequest(problem.field, *carried, suggest(maximum))
            : ValidatedIntegrationRequest(problem.field, problem.initial, StepSizeType(0u),
                                          suggest(maximum), problem.parameters);
        request.set_parameter_step_certification(plan.maximum_depth, condition, plan.policy);
        ++observed.requests;
        const auto step_started = Bench::Clock::now();
        std::optional<ValidatedIntegrationStep> result;
        try {
            result.emplace(solver.step(request));
        } catch (const FlowTimeStepException& failure) {
            observed.step_ms += Bench::elapsed_ns(step_started, Bench::Clock::now()) / 1e6;
            observed.failure = failure.what();
            break;
        } catch (const FlowBoundsException& failure) {
            observed.step_ms += Bench::elapsed_ns(step_started, Bench::Clock::now()) / 1e6;
            observed.failure = failure.what();
            break;
        }
        observed.step_ms += Bench::elapsed_ns(step_started, Bench::Clock::now()) / 1e6;

        const auto& accepted = *result;
        const auto h = accepted.time_step();
        if (!(h > StepSizeType(0u)) || h > maximum || accepted.initial_time() != observed.accepted_time ||
            !accepted.parameter_partition() || !definitely(accepted.evolve_model().domain() == chart)) {
            throw std::runtime_error("Invalid accepted common parameter step");
        }
        const auto& partition = *accepted.parameter_partition();
        if (!definitely(partition.domain() == chart) || partition.maximum_depth() > plan.maximum_depth) {
            throw std::runtime_error("Accepted partition changed its chart or exceeded its depth cap");
        }
        if (plan.policy == ParameterPartitionPolicy::STATIC && carried) {
            const auto previous_leaves = carried->parameter_partition()->subdomains();
            const auto current_leaves = partition.subdomains();
            if (previous_leaves.size() != current_leaves.size()) {
                throw std::runtime_error("Static partition changed its leaf count");
            }
            for (std::size_t leaf_index = 0u; leaf_index != current_leaves.size(); ++leaf_index) {
                if (!definitely(previous_leaves[leaf_index] == current_leaves[leaf_index])) {
                    throw std::runtime_error("Static partition changed its geometry");
                }
            }
        }
        check_endpoint(accepted);
        const double step_duration = h.get_d();
        if (observed.accepted_steps == 0u) {
            observed.first_step = step_duration;
            observed.minimum_step = step_duration;
        }
        observed.minimum_step = std::min(observed.minimum_step, step_duration);
        observed.maximum_step = std::max(observed.maximum_step, step_duration);
        ++observed.accepted_steps;
        observed.partition_retries += accepted.parameter_partition_retries();
        observed.final_leaves = static_cast<SizeType>(partition.subdomains().size());
        observed.maximum_leaves = std::max(observed.maximum_leaves, observed.final_leaves);
        observed.final_depth = partition.maximum_depth();
        observed.maximum_depth = std::max(observed.maximum_depth, observed.final_depth);
        const auto errors = accepted.evolve_model().errors();
        if (errors.size() != 1u) throw std::runtime_error("Invalid endpoint error dimension");
        observed.final_endpoint_error = errors[0u].get(dp).raw().get_d();
        if (!std::isfinite(observed.final_endpoint_error) || observed.final_endpoint_error < 0.0) {
            throw std::runtime_error("Invalid endpoint error");
        }
        observed.accepted_time = accepted.final_time();
        carried = std::move(result);
    }

    observed.completed = observed.accepted_time == problem.horizon;
    observed.total_ms = Bench::elapsed_ns(started, Bench::Clock::now()) / 1e6;
    return observed;
}

void configure(IntegratorBase& solver, const Options& options) {
    if (options.qr != 0u) {
        solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(physical_tolerance));
    }
    if (options.symbolic_capacity != 0u) {
        solver.set_remainder_policy(SymbolicRemainderPolicy(options.symbolic_capacity));
    }
}

//! \brief Keep raw samples, including incomplete prefixes; never restart a failed run.
void write_csv(std::ostream& csv, unsigned sample, const char* solver_name,
               const Problem& problem, const Options& options, const Plan& plan,
               const Measurement& observed) {
    csv << sample << ',' << solver_name << ',' << plan.label << ',' << plan.maximum_depth << ','
        << problem.horizon.get_d() << ',' << options.maximum_step.get_d() << ','
        << native_tolerance << ',' << options.qr << ',' << physical_tolerance << ','
        << options.symbolic_capacity << ',' << observed.completed << ',' << observed.accepted_time.get_d() << ','
        << observed.requests << ',' << observed.accepted_steps << ',' << observed.partition_retries << ','
        << observed.certificate_calls << ',' << observed.failed_certificates << ',' << observed.range_queries << ','
        << observed.maximum_leaves << ',' << observed.final_leaves << ','
        << observed.maximum_depth << ',' << observed.final_depth << ','
        << observed.first_step << ',' << observed.minimum_step << ',' << observed.maximum_step << ','
        << observed.step_ms << ',' << observed.certificate_ms << ',' << observed.total_ms << ',';
    if (observed.accepted_steps != 0u) csv << observed.final_endpoint_error;
    csv << ",\"";
    for (const char character : observed.failure) {
        if (character == '"') csv << '"';
        csv << character;
    }
    csv << "\"\n";
}

bool campaign(const IntegratorBase& solver, const char* solver_name, const Problem& problem,
              const Options& options, const Bench::CommandLine& cli, std::ostream& csv) {
    const std::array<Plan, 4u> plans{{
        {"root", 0u, ParameterPartitionPolicy::STATIC},
        {"static", options.maximum_depth, ParameterPartitionPolicy::STATIC},
        {"refinement-only", options.maximum_depth, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY},
        {"one-level-recombination", options.maximum_depth, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}
    }};
    std::array<Measurement, 4u> results;
    unsigned round = 0u;
    bool complete = true;
    const Bench::Runner runner(cli);
    const auto samples = runner.run(solver_name, options.samples, [] {}, [&] {
        // Rotate the execution order between samples, avoiding a fixed
        // policy position while retaining the same configuration per row.
        for (std::size_t position = 0u; position != plans.size(); ++position) {
            const auto plan_index = (position + round) % plans.size();
            results[plan_index] = measure(solver, problem, options, plans[plan_index]);
        }
    }, [&] {
        if (round >= cli.warmups()) {
            for (std::size_t plan_index = 0u; plan_index != plans.size(); ++plan_index) {
                write_csv(csv, round - cli.warmups() + 1u, solver_name,
                          problem, options, plans[plan_index], results[plan_index]);
                complete = complete && results[plan_index].completed;
            }
        }
        ++round;
    });
    if (samples.size() != options.samples) throw std::runtime_error("Incorrect policy sample count");
    return complete;
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Options options;
        Bench::CommandLine cli;
        cli.add(CommandLineContribution("parameter-partition-benchmark", argument_parsers(options)));
        if (!cli.acquire(argc, argv)) return 0;
        const Problem problem;
        std::ofstream csv(options.csv, std::ios::out | std::ios::trunc);
        if (!csv) throw std::runtime_error("Cannot open partition benchmark CSV");
        csv << std::setprecision(17);
        csv << "sample,solver,policy,depth_cap,horizon,maximum_step,native_tolerance,qr,physical_tolerance,"
               "symbolic_capacity,completed,accepted_time,requests,accepted_steps,partition_retries,"
               "certificate_calls,failed_certificates,range_queries,max_leaves,final_leaves,max_depth,final_depth,"
               "first_step,min_step,max_step,step_ms,certificate_ms,total_ms,final_endpoint_error,failure\n";

        bool complete = true;
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, FloatDP(0x1p-30_x, dp));
        if (options.solver != "graded") {
            TaylorSeriesIntegrator solver(StepMaximumError(native_tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(6u));
            configure(solver, options);
            complete = campaign(solver, "taylor", problem, options, cli, csv) && complete;
        }
        if (options.solver != "taylor") {
            GradedTaylorSeriesIntegrator solver(StepMaximumError(native_tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumSpacialOrder(6u), MinimumTemporalOrder(6u), MaximumSpacialOrder(6u), MaximumTemporalOrder(6u));
            configure(solver, options);
            complete = campaign(solver, "graded", problem, options, cli, csv) && complete;
        }
        csv.flush();
        if (!csv) throw std::runtime_error("Failed to write partition benchmark CSV");
        return complete ? 0 : 2;
    } catch (const std::exception& failure) {
        LOGGING_PRINTLN("benchmark_parameter_partition: " << failure.what())
        return 1;
    }
}
