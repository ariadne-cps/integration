/***************************************************************************
 *            benchmarks/benchmark_posterior_integrators.cpp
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

/** @file benchmarks/benchmark_posterior_integrators.cpp
 *  @brief Compare local validation strategies and independent remainder propagation.
 */

#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ariadne-benchmarking.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;

constexpr double tolerance_value = 1e-7;
constexpr unsigned samples_per_case = 7u;
constexpr SizeType slab_budget = 4096u;

//! \brief Compare fixed configurations without changing solver defaults.
enum class Method { Series, Picard, Posterior, Constant, Interpolated, Graded };

//! \brief Stable row labels for the six configured solvers.
std::string method_name(Method method) {
    switch (method) {
        case Method::Series: return "graded-series";
        case Method::Picard: return "graded-picard";
        case Method::Posterior: return "posterior-taylor";
        case Method::Constant: return "exponential-0";
        case Method::Interpolated: return "exponential-interp-2";
        case Method::Graded: return "exponential-graded-2";
        default: throw std::logic_error("Unknown benchmark method");
    }
}

constexpr Method methods[] = {Method::Series, Method::Picard, Method::Posterior,
    Method::Constant, Method::Interpolated, Method::Graded};

//! \brief A rotated two-mode system, optionally with quadratic coupling.
//! \details In modal coordinates u=(x+y)/2, v=(x-y)/2, the equations are
//! u'=-rate*u+c*v^2, v'=-v, c=0 or 1/16. The solver receives only the
//! original physical equations. The analytic solution is for checks only.
struct Workload {
    bool nonlinear;
    unsigned rate;
    ValidatedVectorMultivariateFunction field;
    ExactBoxType domain;
};

Workload workload(bool nonlinear, unsigned rate) {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
    const auto u = (x+y)/2;
    const auto v = (x-y)/2;
    const auto du = nonlinear ? -static_cast<int>(rate)*u+sqr(v)/16
                              : -static_cast<int>(rate)*u;
    const EffectiveVectorMultivariateFunction field = {du-v, du+v};
    return {nonlinear, rate, field, ExactBoxType{{-0.25_x, 0.25_x}, {-0.25_x, 0.25_x}}};
}

std::string workload_name(const Workload& problem) {
    return problem.nonlinear ? "quadratic-rotated" : "affine-rotated";
}

//! \brief Construct solvers once, using independent spatial and temporal orders.
struct Solvers {
    GradedTaylorSeriesIntegrator series{StepMaximumError(tolerance_value),
        TrivialSweeper<FloatDP>(dp), DEFAULT_LIPSCHITZ_TOLERANCE,
        MinimumSpacialOrder(6u), MinimumTemporalOrder(6u),
        MaximumSpacialOrder(6u), MaximumTemporalOrder(6u)};
    GradedTaylorPicardIntegrator picard{StepMaximumError(tolerance_value), Order(6u)};
    PosteriorTaylorIntegrator posterior{StepMaximumError(tolerance_value),
        SpacialOrder(6u), TemporalOrder(6u)};
    ExponentialSeriesIntegrator constant{StepMaximumError(tolerance_value),
        SpacialOrder(6u), TemporalOrder(8u), slab_budget};
    ExponentialSeriesIntegrator interpolated{StepMaximumError(tolerance_value),
        SpacialOrder(6u), TemporalOrder(8u), slab_budget, DEFAULT_MINIMUM_STEP_SIZE,
        TemporalOrder(2u), 2u, ExponentialResidualConstruction::INTERPOLATION};
    ExponentialSeriesIntegrator graded{StepMaximumError(tolerance_value),
        SpacialOrder(6u), TemporalOrder(8u), slab_budget, DEFAULT_MINIMUM_STEP_SIZE,
        TemporalOrder(2u), 0u, ExponentialResidualConstruction::GRADED};
};

//! \brief Use the native prescribed-step API, including each legacy bounder.
//! \details Do not supply an analytic a priori box or use the adaptive
//! maximum-step interface. A shorter returned domain is a rejection of
//! this workload, not a successful faster full step.
ValidatedIntegrationStep legacy_step(const IntegratorInterface& solver,
        const Workload& problem, const StepSizeType& h) {
    const auto flow = solver.flow_step(problem.field, problem.domain, h);
    const auto domain = flow.domain();
    if (domain.dimension() != problem.domain.dimension()+1u ||
        not(domain[problem.domain.dimension()] == IntervalDomainType(StepSizeType(0u), h))) {
        throw FlowTimeStepException("Legacy solver did not return the full prescribed time domain");
    }
    return validated_integration_step(flow, Interval<StepSizeType>(StepSizeType(0u), h));
}

//! \brief Obtain the full certified local map for the selected method.
ValidatedIntegrationStep local_step(const Solvers& solvers, Method method,
        const Workload& problem, const StepSizeType& h) {
    switch (method) {
        case Method::Series: return legacy_step(solvers.series, problem, h);
        case Method::Picard: return legacy_step(solvers.picard, problem, h);
        case Method::Posterior: return solvers.posterior.step(problem.field, problem.domain, h);
        case Method::Constant: return solvers.constant.step(problem.field, problem.domain, h);
        case Method::Interpolated: return solvers.interpolated.step(problem.field, problem.domain, h);
        case Method::Graded: return solvers.graded.step(problem.field, problem.domain, h);
        default: throw std::logic_error("Unknown benchmark method");
    }
}

//! \brief Inspect native errors without changing patch representation.
const P& native_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const P*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Benchmark requires a native DP Taylor patch");
    }
    return *native;
}

//! \brief Independent analytic reference at a point in physical coordinates.
//! \details Rates are 1,16,128; the resonant rate 2 is not in this sweep.
Vector<X> reference(const Workload& problem, const Vector<X>& point, const StepSizeType& t) {
    const X two_bounds(2u, dp);
    const X rate(problem.rate, dp);
    const X dt(t, dp);
    const X u0 = (point[0u]+point[1u])/two_bounds;
    const X v0 = (point[0u]-point[1u])/two_bounds;
    const X fast = exp(-rate*dt);
    const X slow = exp(-dt);
    X u = u0*fast;
    if (problem.nonlinear) {
        u += (sqr(v0)/X(16u, dp))*(exp(-two_bounds*dt)-fast)/(rate-two_bounds);
    }
    const X v = v0*slow;
    return Vector<X>({u+v, u-v});
}

//! \brief An off-axis original point, exciting both modal directions.
Vector<X> sample_point() {
    return Vector<X>({X(0.0625_x, dp), X(-0.03125_x, dp)});
}

//! \brief Two independently validated enclosures must intersect.
//! \details This is an analytic sanity check, not an alternative solver
//! certificate or a test of the entire initial set.
void check_reference(const Vector<X>& actual, const Vector<X>& expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("Benchmark changed the state dimension");
    }
    for (SizeType i = 0u; i != actual.size(); ++i) {
        if (!is_finite(actual[i].lower_raw()) || !is_finite(actual[i].upper_raw()) ||
            actual[i].lower_raw() > expected[i].upper_raw() ||
            actual[i].upper_raw() < expected[i].lower_raw()) {
            throw std::runtime_error("Benchmark enclosure misses the analytic reference");
        }
    }
}

//! \brief Maximum coordinate width, rounded upwards.
FloatDP max_width(const Vector<X>& values) {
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

//! \brief Apply the same full-map quality contract to all six methods.
void verify_local(const Workload& problem, const StepSizeType& h,
                  const ValidatedIntegrationStep& local) {
    if (local.time_step() != h || !local.has_reach_models() || !local.has_evolve_model() ||
        not(local.evolve_model().domain() == problem.domain)) {
        throw std::runtime_error("Benchmark local solver violated the full-step contract");
    }
    const auto limit = FloatDP(cast_exact(StepMaximumError(tolerance_value).value()), dp);
    const auto error = native_patch(local.evolve_model()).error().raw();
    if (!is_finite(error) || error > limit || tube_error(local) > limit) {
        throw FlowTimeStepException("Full local map exceeds the common tolerance");
    }
    const auto point = sample_point();
    check_reference(native_patch(local.evolve_model())(point), reference(problem, point, h));
    for (const StepSizeType& time: {StepSizeType(0u), hlf(h), h}) {
        for (const auto& section: local.reach_sections(time)) {
            check_reference(native_patch(section)(point), reference(problem, point, time));
        }
    }
}

//! \brief Fixed-decimal display of positive bounds scaled by 10^9.
std::string scaled(const FloatDP& value) {
    return Bench::Table::number(value.get_d()*1e9, 9u);
}

std::string duration_label(const StepSizeType& duration) {
    return Bench::Table::number(duration.get_d(), 12u);
}

//! \brief Keep distinct numerical failure causes; unexpected errors fail the run.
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

//! \brief Measure full fixed steps, including candidate creation and validation.
//! \details Analytic checks and quality measurements are outside the timed region.
void measure_local(const Solvers& solvers, const Workload& problem, Method method,
        const StepSizeType& h, const Bench::Runner& runner, Bench::Report& timings,
        Bench::Table& quality) {
    const std::string kind = workload_name(problem);
    const std::string rate = std::to_string(problem.rate);
    const std::string label = method_name(method);
    const std::string step_label = duration_label(h);
    const std::string name = kind+"/"+rate+"/"+step_label+"/"+label;
    std::optional<ValidatedIntegrationStep> local;
    const auto status = numerical_status([&] {
        const auto samples = runner.run(name, samples_per_case,
            [&] { local.reset(); },
            [&] {
                local.emplace(local_step(solvers, method, problem, h));
                Bench::keep_alive(local.value());
            },
            [&] { verify_local(problem, h, local.value()); });
        const auto& endpoint = native_patch(local.value().evolve_model());
        FloatDP width(0u, dp);
        for (const auto& section: local.value().reach_sections(hlf(h))) {
            const auto candidate = max_width(native_patch(section)(sample_point()));
            if (candidate > width) {
                width = candidate;
            }
        }
        timings.add_row({kind, rate, step_label, label}, Bench::summarize(samples));
        quality.add_row({kind, rate, step_label, label, "ok",
            std::to_string(local.value().reach_models().size()),
            scaled(tube_error(local.value())), scaled(endpoint.error().raw()),
            scaled(width), scaled(max_width(endpoint(sample_point())))});
    });
    if (status != "ok") {
        quality.add_row({kind, rate, step_label, label, status, "-", "-", "-", "-", "-"});
    }
}

//! \brief Compute support of the conventional independent uniform remainder.
FloatDP remainder_support(const P& state, const Vector<FloatDP>& direction) {
    X support(0u, dp);
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        support += abs(X(direction[i]))*X(state.model(i).error().raw());
    }
    return support.upper_raw();
}

//! \brief Inspect the correlated remainder without materializing it.
FloatDP remainder_support(const SymbolicTaylorState& state, const Vector<FloatDP>& direction) {
    return state.symbolic_remainder().support(direction).raw();
}

//! \brief Compose every reach patch and endpoint on identical precomputed maps.
//! \details Every policy starts with the same identity and original domain.
//! No artificial errors are injected. The local physical domain is held
//! fixed; failure to fit it is reported, not repaired by box restarting.
//! The native common ordinary compositor includes hull construction; the
//! symbolic compositor retains native symbolic tube maps without materializing.
template<class State>
void measure_propagation(const Workload& problem, Method method,
        const std::vector<ValidatedIntegrationStep>& local_steps,
        const State& initial, const std::string& policy, const Bench::Runner& runner,
        Bench::Report& timings, Bench::Table& quality) {
    const std::string rate = std::to_string(problem.rate);
    const std::string step_label = duration_label(local_steps.front().time_step());
    const std::string label = method_name(method);
    const std::string name = "propagation/"+rate+"/"+step_label+"/"+label+"/"+policy;
    State current(initial);
    const auto status = numerical_status([&] {
        const auto samples = runner.run(name, samples_per_case,
            [&] { current = initial; },
            [&] {
                for (const auto& local: local_steps) {
                    if constexpr (std::is_same_v<State,P>) {
                        if (not definitely(subset(current.range(), problem.domain))) {
                            throw FlowBoundsException("Ordinary carried state exceeds the shared local domain");
                        }
                        const auto propagated = compose_validated_flow_step(local,
                            ValidatedVectorMultivariateFunctionPatch(current));
                        Bench::keep_alive(propagated.reach_models());
                        current = native_patch(propagated.evolve_model());
                    } else {
                        if (not definitely(subset(symbolic_flow_domain(current), problem.domain))) {
                            throw FlowBoundsException("Symbolic carried state exceeds the shared local domain");
                        }
                        const auto propagated = compose_symbolic_flow_step(local, current);
                        Bench::keep_alive(propagated.reach_models());
                        current = propagated.evolve_model();
                    }
                }
                Bench::keep_alive(current);
            },
            [&] {
                if (not(current.domain() == initial.domain())) {
                    throw std::runtime_error("Propagation changed the original initial domain");
                }
                check_reference(current(sample_point()),
                    reference(problem, sample_point(), local_steps.back().final_time()));
                if constexpr (!std::is_same_v<State,P>) {
                    if (current.symbolic_remainder().number_of_generators() >
                        current.remainder_policy().max_generators) {
                        throw std::runtime_error("Symbolic generator budget exceeded");
                    }
                }
            });
        const Vector<FloatDP> axis_x({FloatDP(1u, dp), FloatDP(0u, dp)});
        const Vector<FloatDP> axis_y({FloatDP(0u, dp), FloatDP(1u, dp)});
        const Vector<FloatDP> diagonal(2u, FloatDP(1u, dp));
        const Vector<FloatDP> antidiagonal({FloatDP(1u, dp), FloatDP(-1, dp)});
        std::string generators = "-";
        if constexpr (!std::is_same_v<State,P>) {
            generators = std::to_string(current.symbolic_remainder().number_of_generators());
        }
        timings.add_row({rate, step_label, label, policy}, Bench::summarize(samples));
        quality.add_row({rate, step_label, label, policy, "ok",
            std::to_string(local_steps.size()), generators,
            scaled(remainder_support(current,axis_x)), scaled(remainder_support(current,axis_y)),
            scaled(remainder_support(current,diagonal)), scaled(remainder_support(current,antidiagonal)),
            scaled(max_width(current(sample_point())))});
    });
    if (status != "ok") {
        quality.add_row({rate, step_label, label, policy, status, "-", "-", "-", "-", "-", "-", "-"});
    }
}

//! \brief Prepare one stationary certified local map outside all policy timings.
//! \details Autonomous dynamics allow reusing it for every time interval.
//! Only the absolute start and the offset are relabeled; no numerical
//! certificate or representation changes between policies.
void propagation_workload(const Solvers& solvers, const Workload& problem, Method method,
        const StepSizeType& h, unsigned steps, const Bench::Runner& runner,
        Bench::Report& timings, Bench::Table& quality) {
    std::optional<ValidatedIntegrationStep> local;
    const auto status = numerical_status([&] {
        local.emplace(local_step(solvers, method, problem, h));
        verify_local(problem,h,local.value());
    });
    if (status != "ok") {
        for (const std::string policy: {"interval", "symbolic/32"}) {
            quality.add_row({std::to_string(problem.rate), duration_label(h), method_name(method),
                policy, "local-"+status, "-", "-", "-", "-", "-", "-", "-"});
        }
        return;
    }
    const auto& certificate = local.value();
    std::vector<ValidatedIntegrationStep> local_steps;
    local_steps.reserve(steps);
    StepSizeType start(0u);
    for (unsigned k = 0u; k != steps; ++k) {
        local_steps.emplace_back(h, certificate.reach(), certificate.evolve(), std::any{},
            certificate.reach_models(), certificate.evolve_model(), start,
            certificate.reach_time_index(), false, ExactBoxType(0u), start);
        start += h;
    }
    const ExactBoxType original{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
    const P initial = P::identity(original, GradedSweeper<FloatDP>(dp,6u));
    measure_propagation(problem, method, local_steps, initial, "interval", runner, timings, quality);
    const auto symbolic = make_taylor_function_with_remainder(initial, SymbolicRemainderPolicy(32u));
    measure_propagation(problem, method, local_steps, symbolic, "symbolic/32", runner, timings, quality);
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine command_line;
        if (!command_line.acquire(argc, argv)) {
            return 0;
        }
        const Bench::Runner runner(command_line, 2u);
        const Solvers solvers;
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u,1u};
        Bench::Report local_times("Full local step: validation strategies",command_line.summary_fields());
        local_times.set_dimension_columns({{"Workload"},{"Rate"},{"h"},{"Method"}});
        local_times.set_table_options(style);
        local_times.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        local_times.set_parameter_header("DP | tolerance=1e-7 | 7 samples | Taylor 6/6, Picard total 6, exponential space 6/slab 8/residual 0 or 2");
        Bench::Table local_quality({{"Workload"},{"Rate"},{"h"},{"Method"},{"Status"},
            {"Patches"},{"Tube err x1e9"},{"End err x1e9"},{"Mid width x1e9"},{"End width x1e9"}},style);
        for (bool nonlinear: {false,true}) {
            for (unsigned rate: {1u,16u,128u}) {
                const auto problem = workload(nonlinear,rate);
                for (const StepSizeType& h: {StepSizeType(0.0009765625_x), StepSizeType(0.0078125_x),
                                              StepSizeType(0.0625_x), StepSizeType(0.25_x)}) {
                    for (Method method: methods) {
                        measure_local(solvers,problem,method,h,runner,local_times,local_quality);
                    }
                }
            }
        }
        local_times.print();
        LOGGING_PRINTLN("Local full-step statuses and certified bounds (widths at one fixed off-axis initial point)")
        LOGGING_PRINTLN(local_quality.str())

        Bench::Report propagation_times("Fixed-horizon propagation: local solve excluded",command_line.summary_fields());
        propagation_times.set_dimension_columns({{"Rate"},{"h"},{"Method"},{"Policy"}});
        propagation_times.set_table_options(style);
        propagation_times.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        propagation_times.set_parameter_header("DP | quadratic rotated | horizon=1/8 | shared local maps | 7 samples | symbolic budget 32");
        Bench::Table propagation_quality({{"Rate"},{"h"},{"Method"},{"Policy"},{"Status"},
            {"Steps"},{"Generators"},{"h(1,0) x1e9"},{"h(0,1) x1e9"},{"h(1,1) x1e9"},
            {"h(1,-1) x1e9"},{"End width x1e9"}},style);
        for (unsigned rate: {16u,128u}) {
            const auto problem = workload(true,rate);
            for (Method method: methods) {
                propagation_workload(solvers,problem,method,StepSizeType(0.00390625_x),32u,
                    runner,propagation_times,propagation_quality);
                propagation_workload(solvers,problem,method,StepSizeType(0.015625_x),8u,
                    runner,propagation_times,propagation_quality);
            }
        }
        propagation_times.print();
        LOGGING_PRINTLN("Final remainder directional supports and point widths (not full reachable-set widths)")
        LOGGING_PRINTLN(propagation_quality.str())
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_posterior_integrators: " << error.what())
        return 1;
    }
}
