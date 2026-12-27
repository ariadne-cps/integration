/***************************************************************************
 *            benchmark_p8_integrators.cpp
 *
 *  Copyright  2026  Luca Geretti
 *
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

/** @file benchmarks/benchmark_p8_integrators.cpp
 *  @brief Local matched legacy/common DP and native MP integration comparisons.
 */

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../src/numerical_producer.hpp"
#include "native_precision_csv.hpp"
#include "ariadne-integration.hpp"
#include "function/taylor_function.hpp"

using namespace Ariadne;

namespace {

using Clock = std::chrono::steady_clock;
using IntegrationBenchmark::csv_error;
constexpr unsigned samples = 5u;
constexpr unsigned repetitions = 2u;

//! \brief Escape the diagnostic column without breaking the CSV record.
std::string quoted(std::string value) {
    std::string escaped = "\"";
    for (char c : value) {
        if (c == '\n' || c == '\r') c = ' ';
        if (c == '"') escaped += '"';
        escaped += c;
    }
    return escaped + '"';
}

//! \brief Matched numerical settings within each method, not across methods.
template<class Check>
void for_each_method(const Check& check) {
    const StepMaximumError tolerance(0.0078125);
    const Sweeper<FloatDP> sweeper = GradedThresholdSweeper<FloatDP>(dp, 8u, FloatDP(0x1p-40_x, dp));
    const auto lip = DEFAULT_LIPSCHITZ_TOLERANCE;
    TaylorSeriesIntegrator series(tolerance, sweeper, lip, Order(4u));
    TaylorSeriesBounderIntegrator bounder(tolerance, sweeper, lip, Order(4u));
    GradedTaylorSeriesIntegrator graded(tolerance, sweeper, lip,
        MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
    TaylorPicardIntegrator picard(tolerance, sweeper, lip, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
    GradedTaylorPicardIntegrator graded_picard(tolerance, Order(4u));
    graded_picard.set_maximum_error_refinement_iterations(1u);
    PosteriorTaylorIntegrator posterior(tolerance, SpacialOrder(2u), TemporalOrder(2u));
    ExponentialSeriesIntegrator exponential(tolerance, SpacialOrder(4u), TemporalOrder(8u),
        4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
        ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
    check("TaylorSeries", series);
    check("TaylorSeriesBounder", bounder);
    check("GradedTaylorSeries", graded);
    check("TaylorPicard", picard);
    check("GradedTaylorPicard", graded_picard);
    check("PosteriorTaylor", posterior);
    check("ExponentialSeries", exponential);
}

//! \brief An independent solver and its measured trajectory samples.
struct Trial {
    std::string path;
    std::size_t bits;
    std::unique_ptr<IntegratorBase> solver;
    std::optional<FloatMP> limit;
    std::optional<ValidatedIntegrationStep> result;
    std::vector<double> timings;
    std::string diagnostic;
    std::string endpoint_error;

    Trial(const char* label, std::size_t width, const IntegratorBase& prototype)
        : path(label), bits(width), solver(prototype.clone()) {}

    ValidatedIntegrationStep step(const ValidatedIntegrationRequest& request) const {
        return limit ? solver->step_native(request, *limit) : solver->step(request);
    }
};

//! \brief Configure common policies outside the measured region.
void configure(Trial& trial, const std::string& policy) {
    if (trial.path == "legacy_dp") return;
    IntegrationDetail::NumericalProducerTestAccess::enable(*trial.solver, 0u, ParameterPartitionPolicy::STATIC);
    if (policy == "symbolic" || policy == "symbolic-translate")
        trial.solver->set_remainder_policy(SymbolicRemainderPolicy(16u));
    else
        trial.solver->set_remainder_policy(IntervalRemainderPolicy{});
    if (policy == "translate" || policy == "symbolic-translate")
        trial.solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.0009765625));
}

//! \brief Hold the horizon and actual carried map fixed across precision paths.
ValidatedIntegrationStep trajectory(const Trial& trial, const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationRequest& first, const StepSizeType& h, unsigned steps) {
    auto result = trial.step(first);
    if (result.initial_time() != StepSizeType(0u) || result.time_step() != h)
        throw std::runtime_error("initial step shortened");
    for (unsigned i = 1u; i != steps; ++i) {
        const auto start = result.final_time();
        result = trial.step(ValidatedIntegrationRequest(field, result, suggest(h)));
        if (result.initial_time() != start || result.time_step() != h)
            throw std::runtime_error("continuation step shortened");
    }
    return result;
}

//! \brief Check every original-chart corner on the native endpoint and time section.
//! \details Report the native model error, not a DP projection of an MP error.
template<class Raw, class Oracle>
std::string verify(const ValidatedIntegrationStep& result, const ExactBoxType& chart,
    const StepSizeType& horizon, const typename Raw::PrecisionType& precision, const Oracle& oracle,
    bool common, bool symbolic) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using B = Bounds<Raw>;
    if (result.final_time() != horizon || result.parameter_partition().has_value() != common ||
        result.has_symbolic_continuation() != symbolic)
        throw std::runtime_error("unexpected horizon, dispatch geometry or remainder policy");
    const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& time) {
        const auto* native = dynamic_cast<const Model*>(patch.raw_pointer());
        if (!native || native->precision() != precision || !definitely(native->domain() == chart))
            throw std::runtime_error("unexpected chart or native precision");
        const B elapsed(Dyadic(time), precision);
        const SizeType corners = SizeType(1u) << chart.dimension();
        for (SizeType corner = 0u; corner != corners; ++corner) {
            Vector<B> point(chart.dimension(), B(0u, precision));
            for (SizeType j = 0u; j != chart.dimension(); ++j) {
                const auto bound = (corner & (SizeType(1u) << j))
                    ? chart[j].upper_bound() : chart[j].lower_bound();
                point[j] = B(Dyadic(bound), precision);
            }
            const auto actual = (*native)(point);
            const auto expected = oracle(point, elapsed);
            if (actual.size() != expected.size())
                throw std::runtime_error("unexpected result dimension");
            for (SizeType j = 0u; j != actual.size(); ++j)
                if (!definitely(refines(expected[j], actual[j])))
                    throw std::runtime_error("analytic inclusion failed");
        }
        return csv_error(native->error().raw());
    };
    const auto endpoint = result.evolve_model();
    const auto error = check(endpoint, horizon);
    const auto middle = result.initial_time() + hlf(result.time_step());
    const auto sections = result.reach_sections(middle);
    if (sections.empty()) throw std::runtime_error("missing intermediate section");
    for (const auto& section : sections) (void)check(section, middle);
    return error;
}

//! \brief Keep non-completion visible instead of dropping a slow or failing case.
template<class Work>
void attempt(Trial& trial, const Work& work) {
    if (!trial.diagnostic.empty()) return;
    try {
        work();
    } catch (const std::exception& e) {
        trial.diagnostic = e.what();
        if (trial.diagnostic.empty()) trial.diagnostic = "empty exception diagnostic";
    } catch (...) {
        trial.diagnostic = "non-standard exception";
    }
}

//! \brief Measure complete trajectories, alternating the order of paths each round.
template<class Oracle>
void compare(const char* method, const IntegratorBase& prototype, const char* workload,
    const std::string& policy, bool extended, const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationRequest& first, const ExactBoxType& chart, const StepSizeType& h,
    unsigned steps, const Oracle& oracle) {
    std::vector<Trial> trials;
    if (policy == "interval") trials.emplace_back("legacy_dp", 53u, prototype);
    trials.emplace_back("common_dp", 53u, prototype);
    const auto add_mp = [&](MultiplePrecision precision) {
        trials.emplace_back("common_mp", precision.bits(), prototype);
        auto& trial = trials.back();
        attempt(trial, [&] {
            trial.limit.emplace(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedThresholdSweeper<FloatMP>(precision, 8u, FloatMP(0x1p-40_x, precision));
            trial.solver->set_function_factory(ValidatedFunctionPatchFactory(
                new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
        });
    };
    add_mp(MultiplePrecision(53_bits));
    if (extended) {
        add_mp(MultiplePrecision(64_bits));
        add_mp(MultiplePrecision(128_bits));
        add_mp(MultiplePrecision(256_bits));
    }
    StepSizeType horizon(0u);
    for (unsigned i = 0u; i != steps; ++i) horizon = horizon + h;
    const auto run = [&](const Trial& trial) { return trajectory(trial, field, first, h, steps); };
    const auto check = [&](Trial& trial) {
        const bool common = trial.path != "legacy_dp";
        const bool symbolic = policy == "symbolic" || policy == "symbolic-translate";
        if (trial.limit)
            trial.endpoint_error = verify<FloatMP>(*trial.result, chart, horizon, trial.limit->precision(), oracle, common, symbolic);
        else
            trial.endpoint_error = verify<FloatDP>(*trial.result, chart, horizon, dp, oracle, common, symbolic);
    };
    for (auto& trial : trials) {
        attempt(trial, [&] {
            configure(trial, policy);
            trial.result = run(trial);
            check(trial);
        });
    }
    for (unsigned round = 0u; round != samples; ++round) {
        for (SizeType i = 0u; i != trials.size(); ++i) {
            auto& trial = trials[round % 2u == 0u ? i : trials.size() - 1u - i];
            attempt(trial, [&] {
                const auto start = Clock::now();
                for (unsigned r = 0u; r != repetitions; ++r) trial.result = run(trial);
                const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
                trial.timings.push_back(elapsed / repetitions);
                check(trial); // outside the measured region
            });
        }
    }
    for (auto& trial : trials) {
        const bool complete = trial.diagnostic.empty() && trial.timings.size() == samples;
        std::cout << method << ',' << workload << ',' << policy << ',' << trial.path << ',' << trial.bits
                  << ',' << steps << ',' << horizon << ',' << trial.timings.size() << ',' << repetitions << ','
                  << (complete ? "ok" : "failed") << ',';
        if (complete) {
            std::sort(trial.timings.begin(), trial.timings.end());
            std::cout << trial.timings[trial.timings.size()/2u] << ',' << trial.timings.front() << ','
                      << trial.timings.back() << ',' << trial.endpoint_error;
        } else {
            std::cout << ",,,";
        }
        std::cout << ',' << quoted(trial.diagnostic) << std::endl;
    }
}

//! \brief Autonomous nonlinear flow with an exact scalar solution.
void scalar(const char* method, const IntegratorBase& prototype, const std::string& policy, bool extended) {
    const ExactBoxType chart{{0.0625_x, 0.125_x}};
    const StepSizeType h(0.03125_x);
    const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
    const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
    const ValidatedIntegrationRequest first(field, chart, suggest(h));
    const auto oracle = [](const auto& point, const auto& elapsed) {
        using B = std::decay_t<decltype(elapsed)>;
        return Vector<B>{point[0u]/(B(1u, elapsed.precision())-point[0u]*elapsed)};
    };
    compare(method, prototype, "scalar", policy, extended, field, first, chart, h, 8u, oracle);
}

//! \brief Coupled polynomial flow with a fixed, carried parameter.
void coupled(const char* method, const IntegratorBase& prototype, const std::string& policy, bool extended) {
    const ExactBoxType initial{{0.0625_x, 0.125_x}, {0.0625_x, 0.125_x}};
    const ExactBoxType parameters{{0.125_x, 0.25_x}};
    const auto chart = product(initial, parameters);
    const StepSizeType h(0.03125_x);
    const auto x = EffectiveScalarMultivariateFunction::coordinate(4u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(4u, 1u);
    const auto p = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
    const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{p*x, 2*p*y+sqr(x)});
    const ValidatedIntegrationRequest first(field, initial, StepSizeType(0u), suggest(h), parameters);
    const auto oracle = [](const auto& point, const auto& elapsed) {
        using B = std::decay_t<decltype(elapsed)>;
        const auto e = exp(point[2u]*elapsed);
        return Vector<B>{point[0u]*e, sqr(e)*(point[1u]+sqr(point[0u])*elapsed)};
    };
    compare(method, prototype, "coupled", policy, extended, field, first, chart, h, 4u, oracle);
}

} // namespace

int main(int argc, char** argv) {
    const std::string policy = argc > 1 ? argv[1] : "interval";
    const std::string precision = argc > 2 ? argv[2] : "primary";
    const std::string workload = argc > 3 ? argv[3] : "all";
    const std::string selected_method = argc > 4 ? argv[4] : "all";
    if (argc > 5 || (policy != "interval" && policy != "symbolic" && policy != "translate" && policy != "symbolic-translate") ||
        (precision != "primary" && precision != "extended") ||
        (workload != "all" && workload != "scalar" && workload != "coupled")) {
        std::cerr << "Usage: benchmark_p8_integrators [interval|symbolic|translate|symbolic-translate] "
                     "[primary|extended] [all|scalar|coupled] [all|method]\n";
        return 2;
    }
    std::cout << std::setprecision(17)
              << "method,workload,policy,path,precision_bits,steps,horizon,samples,repetitions,status,"
                 "median_trajectory_us,min_trajectory_us,max_trajectory_us,endpoint_model_error,diagnostic\n";
    bool matched = false;
    for_each_method([&](const char* method, const IntegratorBase& prototype) {
        if (selected_method != "all" && selected_method != method) return;
        matched = true;
        if (workload != "coupled") scalar(method, prototype, policy, precision == "extended");
        if (workload != "scalar") coupled(method, prototype, policy, precision == "extended");
    });
    if (!matched) {
        std::cerr << "Unknown method: " << selected_method << '\n';
        return 2;
    }
    return 0;
}
