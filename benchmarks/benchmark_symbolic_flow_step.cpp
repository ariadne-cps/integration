/***************************************************************************
 *            benchmarks/benchmark_symbolic_flow_step.cpp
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

/** @file benchmark_symbolic_flow_step.cpp
 *  @brief Compare propagation policies on certified Taylor flow maps.
 */

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "integration/symbolic_flow_step.hpp"

#include "ariadne-benchmarking.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;

constexpr unsigned continuation_steps = 32u;
constexpr unsigned samples_per_case = 7u;
using TaylorPatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

//! \brief Conventional remainder support, using outward interval arithmetic.
FloatDPUpperBound remainder_support(const TaylorPatch& state, const Vector<FloatDP>& direction) {
    FloatDPBounds total(0u, dp);
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        total += abs(FloatDPBounds(direction[i])) * FloatDPBounds(state.model(i).error().raw());
    }
    return FloatDPUpperBound(total.upper_raw());
}

//! \brief Support without materializing the symbolic state.
FloatDPUpperBound remainder_support(const SymbolicTaylorState& state, const Vector<FloatDP>& direction) {
    return state.symbolic_remainder().support(direction);
}

//! \brief Measure both reach and independently composed endpoint on the same local flow.
//! \details Local ODE solves and construction of their common metadata are
//! outside the timed region. The ordinary path uses native patch composition,
//! not a symbolic state with budget zero. Keeping the reach map alive prevents
//! the endpoint-only path from becoming an artificially cheap baseline.
template<class State>
void measure_case(const std::string& workload, const std::string& policy_label,
                  const State& initial, const std::vector<ValidatedIntegrationStep>& local_steps,
                  const TaylorPatch& local_tube, const TaylorPatch& local_endpoint,
                  const Bench::Runner& runner, Bench::Report& timings, Bench::Table& quality) {
    using ScalarPatch = ValidatedScalarMultivariateTaylorFunctionModelDP;
    State current(initial);
    const auto name = workload + "/" + policy_label;
    const auto samples = runner.run(name, samples_per_case, [&] { current = initial; }, [&] {
        for (const auto& local: local_steps) {
            if constexpr (std::is_same_v<State, TaylorPatch>) {
                // The ordinary path reuses the native patches extracted before timing.
                (void)local;
                const auto embedded = embed(current, local_tube.domain()[2u]);
                const auto time = ScalarPatch::coordinate(embedded.domain(), current.argument_size(), current.properties());
                const auto reach = compose(local_tube, join(embedded, time));
                Bench::keep_alive(reach);
                current = compose(local_endpoint, current);
            } else {
                const auto propagated = compose_symbolic_flow_step(local, current);
                Bench::keep_alive(propagated.reach_model());
                current = propagated.evolve_model();
            }
        }
        Bench::keep_alive(current); }, [&] {
        if (current.result_size() != initial.result_size() || current.argument_size() != initial.argument_size()) {
            throw std::runtime_error("Flow continuation changed dimension: " + name);
        }
        if constexpr (!std::is_same_v<State, TaylorPatch>) {
            if (current.symbolic_remainder().number_of_generators() > current.remainder_policy().max_generators) {
                throw std::runtime_error("Generator budget exceeded: " + name);
            }
        } }, static_cast<double>(continuation_steps));
    timings.add_row({workload, policy_label}, Bench::summarize(samples));

    const Vector<FloatDP> axis_x({FloatDP(1u, dp), FloatDP(0u, dp)});
    const Vector<FloatDP> axis_y({FloatDP(0u, dp), FloatDP(1u, dp)});
    const Vector<FloatDP> diagonal(2u, FloatDP(1u, dp));
    const Vector<FloatDP> antidiagonal({FloatDP(1u, dp), FloatDP(-1, dp)});
    const auto values = current(Vector<FloatDPBounds>(2u, FloatDPBounds(0u, dp)));
    const FloatDPBounds width_x = FloatDPBounds(values[0u].upper_raw()) - FloatDPBounds(values[0u].lower_raw());
    const FloatDPBounds width_y = FloatDPBounds(values[1u].upper_raw()) - FloatDPBounds(values[1u].lower_raw());
    std::string generators = "-";
    if constexpr (!std::is_same_v<State, TaylorPatch>) {
        generators = std::to_string(current.symbolic_remainder().number_of_generators());
    }
    quality.add_row({workload, policy_label, generators,
                     Bench::Table::number(remainder_support(current, axis_x).raw().get_d(), 12u),
                     Bench::Table::number(remainder_support(current, axis_y).raw().get_d(), 12u),
                     Bench::Table::number(remainder_support(current, diagonal).raw().get_d(), 12u),
                     Bench::Table::number(remainder_support(current, antidiagonal).raw().get_d(), 12u),
                     Bench::Table::number(width_x.upper_raw().get_d(), 12u),
                     Bench::Table::number(width_y.upper_raw().get_d(), 12u)});
}

//! \brief Generate actual certified local flows for rotating affine and quadratic fields.
//! \details A common certified physical domain is used by every policy.
//! For [-1/4,1/4]^2 and h=1/32, [-1/2,1/2]^2 is a sufficient
//! a priori state bound: the maximum component speed on it is at most
//! 65/64 and h*65/64 is strictly less than the 1/4 margin.
//! Use identical initial independent errors and never inject new artificial
//! local errors into the solver-produced maps.
void measure_workload(bool nonlinear, const Bench::Runner& runner,
                      Bench::Report& timings, Bench::Table& quality) {
    const std::string workload = nonlinear ? "quadratic" : "affine";
    const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
    const EffectiveVectorMultivariateFunction field = nonlinear
                                                        ? EffectiveVectorMultivariateFunction({-x - y + sqr(x) / 16, x - y + x * y / 16})
                                                        : EffectiveVectorMultivariateFunction({-x - y, x - y});
    const BoxDomainType local_domain{
        {-0.25_x, 0.25_x},
        {-0.25_x, 0.25_x}
    };
    const UpperBoxType bound{
        {-0.5_x, 0.5_x},
        {-0.5_x, 0.5_x}
    };
    const StepSizeType h(0.03125_x);
    const TaylorSeriesIntegrator solver(step_maximum_error = 1e-6, order = 8);
    const auto flow = solver.flow_step(field, local_domain, h, bound);
    std::vector<ValidatedIntegrationStep> local_steps;
    local_steps.reserve(continuation_steps);
    StepSizeType start(0u);
    for (unsigned k = 0u; k != continuation_steps; ++k) {
        local_steps.push_back(validated_integration_step(flow,
                                                         Interval<StepSizeType>(StepSizeType(0u), h), start));
        start += h;
    }
    const auto* local_tube = dynamic_cast<const TaylorPatch*>(local_steps.front().reach_models()[0u].raw_pointer());
    const auto* local_endpoint = dynamic_cast<const TaylorPatch*>(local_steps.front().evolve_model().raw_pointer());
    if (local_tube == nullptr || local_endpoint == nullptr) {
        throw std::runtime_error("Benchmark requires native DP Taylor local flow patches");
    }
    const BoxDomainType original_domain{
        {-0.125_x, 0.125_x},
        {-0.125_x, 0.125_x}
    };
    const Sweeper<FloatDP> sweeper = GradedSweeper<FloatDP>(dp, 4u);
    TaylorPatch initial = TaylorPatch::identity(original_domain, sweeper);
    for (SizeType i = 0u; i != 2u; ++i) {
        initial.model(i).set_error(initial.model(i).error() + TaylorPatch::ErrorType(FloatDP(0.015625_x, dp)));
    }
    measure_case(workload, "interval", initial, local_steps, *local_tube, *local_endpoint, runner, timings, quality);
    for (const SizeType budget: {SizeType(0u), SizeType(8u), SizeType(32u), SizeType(194u)}) {
        const auto symbolic = make_taylor_function_with_remainder(initial, SymbolicRemainderPolicy(budget));
        measure_case(workload, "symbolic/" + std::to_string(budget), symbolic,
                     local_steps, *local_tube, *local_endpoint, runner, timings, quality);
    }
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine command_line;
        if (!command_line.acquire(argc, argv)) {
            return 0;
        }
        const Bench::Runner runner(command_line, 10u);
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u};
        Bench::Report timings("Taylor flow continuation: time per step", command_line.summary_fields());
        timings.set_dimension_columns({{"Workload"}, {"Policy"}});
        timings.set_table_options(style);
        timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        timings.set_parameter_header("DP | 32 steps | h=1/32 | 7 samples | TaylorSeries order 8 | carried degree 4 | local solve excluded");
        Bench::Table quality({
                                 {"Workload"},
                                 {"Policy"},
                                 {"Generators", 0u, Bench::TableAlignment::Right},
                                 {"h(1,0)", 0u, Bench::TableAlignment::Right},
                                 {"h(0,1)", 0u, Bench::TableAlignment::Right},
                                 {"h(1,1)", 0u, Bench::TableAlignment::Right},
                                 {"h(1,-1)", 0u, Bench::TableAlignment::Right},
                                 {"width x", 0u, Bench::TableAlignment::Right},
                                 {"width y", 0u, Bench::TableAlignment::Right}
        },
                             style);
        measure_workload(false, runner, timings, quality);
        measure_workload(true, runner, timings, quality);
        timings.print();
        LOGGING_PRINTLN("Final remainder supports and widths at original-domain centre (approximate display)")
        LOGGING_PRINTLN(quality.str())
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_symbolic_flow_step: " << error.what())
        return 1;
    }
}
