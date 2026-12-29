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
#include <typeinfo>
#include <vector>

#include "../src/affine_step_profile.hpp"
#include "../src/numerical_producer.hpp"
#include "native_precision_csv.hpp"
#include "ariadne-integration.hpp"
#include "algebra/sweeper.hpp"
#include "function/taylor_function.hpp"

using namespace Ariadne;

namespace {

using Clock = std::chrono::steady_clock;
using IntegrationBenchmark::csv_error;
constexpr unsigned samples = 5u;
constexpr unsigned repetitions = 2u;
constexpr DegreeType carried_degree = 8u;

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

//! \brief Read the actual factory policy, not the method's local retuning hints.
Sweeper<FloatDP> dp_factory_sweeper(const IntegratorBase& solver) {
    using Factory = ScaledFunctionPatchFactory<ValidatedTaylorModelDP>;
    const auto& interface = static_cast<const ValidatedFunctionPatchFactory::Interface&>(
        solver.function_factory());
    const auto* factory = dynamic_cast<const Factory*>(&interface);
    if (!factory)
        throw std::invalid_argument("Benchmark requires a DP Taylor factory");
    return factory->properties();
}

//! \brief Rebind only the concrete absolute/graded policies used by the DP prototypes.
//! \details All source thresholds are exact DP dyadics, representable at MP53 and above.
//! Reject unrecognized policies rather than silently substitute a different approximation.
Sweeper<FloatMP> matched_mp_sweeper(const Sweeper<FloatDP>& source, MultiplePrecision precision) {
    const auto& policy = static_cast<const Sweeper<FloatDP>::Interface&>(source);
    const auto cap = source.hard_degree_cap();
    const auto threshold = source.absolute_sweep_threshold();
    if (typeid(policy) == typeid(GradedThresholdSweeper<FloatDP>) && cap && threshold)
        return GradedThresholdSweeper<FloatMP>(precision, *cap, FloatMP(Dyadic(*threshold), precision));
    if (typeid(policy) == typeid(ThresholdSweeper<FloatDP>) && threshold)
        return ThresholdSweeper<FloatMP>(precision, FloatMP(Dyadic(*threshold), precision));
    if (typeid(policy) == typeid(GradedSweeper<FloatDP>) && cap)
        return GradedSweeper<FloatMP>(precision, *cap);
    if (typeid(policy) == typeid(TrivialSweeper<FloatDP>))
        return TrivialSweeper<FloatMP>(precision);
    throw std::invalid_argument("Unsupported DP factory sweeper in matched precision benchmark");
}

//! \brief An independent solver and its measured trajectory samples.
struct Trial {
    std::string path;
    std::size_t bits;
    std::unique_ptr<IntegratorBase> solver;
    std::optional<FloatMP> limit;
    std::optional<ValidatedIntegrationRequest> capped_initial;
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

//! \brief Construct an explicit carried chart without changing local solver settings.
template<class Raw>
ValidatedIntegrationRequest capped_initial_request(const ValidatedIntegrationRequest& first,
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& chart,
    const typename Raw::PrecisionType& precision) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const Sweeper<Raw> sweeper = GradedPolicySweeper<Raw>(
        precision, carried_degree, GradedSweepMode::Threshold, Raw(0x1p-40_x, precision));
    const auto n = field.result_size();
    const auto map = chart.dimension() == n ? Model::identity(chart, sweeper)
                                           : Model::projection(chart, range(0u, n), sweeper);
    const ValidatedVectorMultivariateFunctionPatch mapping(map);
    if (first.has_explicit_time())
        return ValidatedIntegrationRequest(field, mapping, first.initial_time(),
            suggest(first.time_step()), first.constant_parameter_domain());
    return ValidatedIntegrationRequest(field, mapping, suggest(first.time_step()), first.initial_time());
}

//! \brief Validate the actual carried policies and degrees, not factory hints.
template<class Raw>
void verify_carried_cap(const ValidatedIntegrationStep& result,
    const typename Raw::PrecisionType& precision) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const Raw threshold(0x1p-40_x, precision);
    const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        const auto* model = dynamic_cast<const Model*>(patch.raw_pointer());
        if (!model || model->precision() != precision)
            throw std::runtime_error("Capped trajectory lost its native representation");
        for (SizeType i = 0u; i != model->result_size(); ++i) {
            const auto policy = model->model(i).sweeper();
            const auto cap = policy.hard_degree_cap();
            const auto actual_threshold = policy.absolute_sweep_threshold();
            if (!cap || *cap != carried_degree || !actual_threshold ||
                *actual_threshold != threshold || model->model(i).degree() > carried_degree)
                throw std::runtime_error("Capped trajectory lost its carried sweeping policy or degree bound");
        }
    };
    check(result.evolve_model());
    for (const auto& patch : result.reach_models()) check(patch);
}

void verify_carried_cap(const Trial& trial, const ValidatedIntegrationStep& result) {
    if (!trial.capped_initial) return;
    if (trial.limit)
        verify_carried_cap<FloatMP>(result, trial.limit->precision());
    else
        verify_carried_cap<FloatDP>(result, dp);
}

//! \brief Observe degree and stored terms of actual carried models without resweeping.
template<class Raw>
void report_complexity(const ValidatedVectorMultivariateFunctionPatch& patch, const char* role,
    SizeType index, const typename Raw::PrecisionType& precision) {
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto* model = dynamic_cast<const Model*>(patch.raw_pointer());
    if (!model || model->precision() != precision) {
        std::cerr << " " << role << "[" << index << "]=unexpected-representation";
        return;
    }
    DegreeType maximum_degree = 0u;
    SizeType terms = 0u;
    for (SizeType i = 0u; i != model->result_size(); ++i) {
        maximum_degree = std::max(maximum_degree, model->model(i).degree());
        terms += model->model(i).number_of_terms();
    }
    std::cerr << " " << role << "[" << index << "].degree=" << maximum_degree
              << " " << role << "[" << index << "].terms=" << terms;
}

void report_step(const Trial& trial, const ValidatedIntegrationStep& result,
    unsigned index, double elapsed_us) {
    std::cerr << "# completed step=" << index << " t=" << result.final_time()
              << " elapsed_us=" << elapsed_us;
    const auto report = [&](const ValidatedVectorMultivariateFunctionPatch& patch,
                            const char* role, SizeType patch_index) {
        if (trial.limit)
            report_complexity<FloatMP>(patch, role, patch_index, trial.limit->precision());
        else
            report_complexity<FloatDP>(patch, role, patch_index, dp);
    };
    report(result.evolve_model(), "endpoint", 0u);
    const auto& reaches = result.reach_models();
    for (SizeType i = 0u; i != reaches.size(); ++i) report(reaches[i], "reach", i);
    std::cerr << std::endl;
}

//! \brief Hold the horizon and actual carried map fixed across precision paths.
ValidatedIntegrationStep trajectory(const Trial& trial, const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationRequest& first, const StepSizeType& h, unsigned steps, bool trace = false) {
    const auto advance = [&](const ValidatedIntegrationRequest& request, unsigned index) {
        if (trace) std::cerr << "# begin step=" << index << " t=" << request.initial_time() << std::endl;
        const auto started = trace ? Clock::now() : Clock::time_point{};
        auto result = trial.step(request);
        if (trace) {
            const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now()-started).count();
            report_step(trial, result, index, elapsed);
            verify_carried_cap(trial, result);
        }
        return result;
    };
    auto result = advance(trial.capped_initial ? *trial.capped_initial : first, 1u);
    if (result.initial_time() != StepSizeType(0u) || result.time_step() != h)
        throw std::runtime_error("initial step shortened");
    for (unsigned i = 1u; i != steps; ++i) {
        const auto start = result.final_time();
        result = advance(ValidatedIntegrationRequest(field, result, suggest(h)), i+1u);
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
    const std::string& policy, bool extended, const std::string& selected_path, bool profile_enabled,
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationRequest& first, const ExactBoxType& chart, const StepSizeType& h,
    unsigned steps, const Oracle& oracle) {
    std::vector<Trial> trials;
    const auto selected = [&](const char* path) {
        return selected_path == "all" || selected_path == path ||
            (selected_path == "paired_dp" && std::string(path) != "common_mp");
    };
    const bool capped = policy == "interval-capped";
    if ((policy == "interval" || capped) && selected("legacy_dp")) trials.emplace_back("legacy_dp", 53u, prototype);
    if (selected("common_dp")) trials.emplace_back("common_dp", 53u, prototype);
    const auto add_mp = [&](MultiplePrecision precision) {
        if (!selected("common_mp")) return;
        trials.emplace_back("common_mp", precision.bits(), prototype);
        auto& trial = trials.back();
        attempt(trial, [&] {
            trial.limit.emplace(0.0078125_x, precision);
            const auto sweeper = matched_mp_sweeper(dp_factory_sweeper(prototype), precision);
            trial.solver->set_native_mp_sweeper(sweeper);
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
        verify_carried_cap(trial, *trial.result);
        const bool common = trial.path != "legacy_dp";
        const bool symbolic = policy == "symbolic" || policy == "symbolic-translate";
        if (trial.limit)
            trial.endpoint_error = verify<FloatMP>(*trial.result, chart, horizon, trial.limit->precision(), oracle, common, symbolic);
        else
            trial.endpoint_error = verify<FloatDP>(*trial.result, chart, horizon, dp, oracle, common, symbolic);
    };
    const auto progress = [&](const Trial& trial, const char* phase) {
        std::cerr << "# " << phase << " method=" << method << " workload=" << workload
                  << " policy=" << policy << " path=" << trial.path << " bits=" << trial.bits << std::endl;
    };
    std::cerr << "# DP factory policy: " << dp_factory_sweeper(prototype) << std::endl;
    for (auto& trial : trials) {
        attempt(trial, [&] {
            configure(trial, policy);
            if (capped) {
                trial.capped_initial = trial.limit
                    ? capped_initial_request<FloatMP>(first, field, chart, trial.limit->precision())
                    : capped_initial_request<FloatDP>(first, field, chart, dp);
                std::cerr << "# explicit carried policy: degree=" << carried_degree
                          << " threshold=2^-40" << std::endl;
            }
            progress(trial, "warmup");
            if (trial.limit) {
                using Factory = ScaledFunctionPatchFactory<ValidatedTaylorModelMP>;
                const auto& interface = static_cast<const ValidatedFunctionPatchFactory::Interface&>(
                    trial.solver->function_factory());
                const auto* factory = dynamic_cast<const Factory*>(&interface);
                if (!factory) throw std::runtime_error("Unexpected MP factory");
                std::cerr << "# MP factory policy: " << factory->properties() << std::endl;
            }
            trial.result = trajectory(trial, field, first, h, steps, true);
            check(trial);
        });
        if (!trial.diagnostic.empty()) std::cerr << "# warmup failed: " << trial.diagnostic << std::endl;
    }
    for (unsigned round = 0u; round != samples; ++round) {
        for (SizeType i = 0u; i != trials.size(); ++i) {
            auto& trial = trials[round % 2u == 0u ? i : trials.size() - 1u - i];
            attempt(trial, [&] {
                progress(trial, "sample");
                std::cerr << "# round=" << round+1u << "/" << samples << std::endl;
                const auto start = Clock::now();
                for (unsigned r = 0u; r != repetitions; ++r) trial.result = run(trial);
                const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
                const double sample = elapsed / repetitions;
                trial.timings.push_back(sample);
                check(trial); // outside the measured region
                std::cerr << "# timing-sample method=" << method << " workload=" << workload
                          << " policy=" << policy << " path=" << trial.path << " bits=" << trial.bits
                          << " round=" << round+1u << " trajectory_us=" << std::setprecision(17) << sample
                          << " endpoint_error=" << trial.endpoint_error << std::endl;
            });
        }
    }
    // Profile separately from the uninstrumented timing samples.
    if (profile_enabled) {
        for (auto& trial : trials) {
            attempt(trial, [&] {
                progress(trial, "profile");
                IntegrationDetail::AffineStepProfile phase_profile;
                const auto expected_error = trial.endpoint_error;
                trial.result = [&]() {
                    const IntegrationDetail::ScopedAffineStepProfile scope(&phase_profile);
                    return run(trial);
                }();
                check(trial);
                if (trial.endpoint_error != expected_error)
                    throw std::runtime_error("Profile changed the endpoint model error");
                for (std::size_t k = 0u; k != phase_profile.stage_count; ++k) {
                    const auto& measurement = phase_profile.measurements[k];
                    // Keep the zero counts: they distinguish the absence of
                    // expensive lazy Picard evidence from an omitted stage.
                    if (measurement.calls == 0u && selected_path != "paired_dp") continue;
                    std::cerr << "# profile-stage="
                              << IntegrationDetail::affine_profile_stage_name(static_cast<IntegrationDetail::AffineProfileStage>(k))
                              << " calls=" << measurement.calls << " inclusive_us=" << measurement.seconds*1e6 << std::endl;
                }
            });
            if (!trial.diagnostic.empty()) std::cerr << "# profile failed: " << trial.diagnostic << std::endl;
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
void scalar(const char* method, const IntegratorBase& prototype, const std::string& policy, bool extended,
    const std::string& selected_path, bool profile_enabled) {
    const ExactBoxType chart{{0.0625_x, 0.125_x}};
    const StepSizeType h(0.03125_x);
    const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
    const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
    const ValidatedIntegrationRequest first(field, chart, suggest(h));
    const auto oracle = [](const auto& point, const auto& elapsed) {
        using B = std::decay_t<decltype(elapsed)>;
        return Vector<B>{point[0u]/(B(1u, elapsed.precision())-point[0u]*elapsed)};
    };
    compare(method, prototype, "scalar", policy, extended, selected_path, profile_enabled, field, first, chart, h, 8u, oracle);
}

//! \brief Coupled polynomial flow with a fixed, carried parameter.
void coupled(const char* method, const IntegratorBase& prototype, const std::string& policy, bool extended,
    const std::string& selected_path, bool profile_enabled) {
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
    compare(method, prototype, "coupled", policy, extended, selected_path, profile_enabled, field, first, chart, h, 4u, oracle);
}

} // namespace

int main(int argc, char** argv) {
    const std::string policy = argc > 1 ? argv[1] : "interval";
    const std::string precision = argc > 2 ? argv[2] : "primary";
    const std::string workload = argc > 3 ? argv[3] : "all";
    const std::string selected_method = argc > 4 ? argv[4] : "all";
    const std::string selected_path = argc > 5 ? argv[5] : "all";
    const bool profile_enabled = argc > 6 && std::string(argv[6]) == "profile";
    if (argc > 7 || (argc > 6 && !profile_enabled) || (policy != "interval" && policy != "interval-capped" &&
        policy != "symbolic" && policy != "translate" && policy != "symbolic-translate") ||
        (precision != "primary" && precision != "extended") ||
        (workload != "all" && workload != "scalar" && workload != "coupled") ||
        (selected_path != "all" && selected_path != "legacy_dp" && selected_path != "common_dp" &&
            selected_path != "common_mp" && selected_path != "paired_dp") ||
        ((selected_path == "legacy_dp" || selected_path == "paired_dp") && policy != "interval" && policy != "interval-capped")) {
        std::cerr << "Usage: benchmark_p8_integrators [interval|interval-capped|symbolic|translate|symbolic-translate] "
                     "[primary|extended] [all|scalar|coupled] [all|method] [all|paired_dp|legacy_dp|common_dp|common_mp] [profile]\n";
        return 2;
    }
    std::cout << std::setprecision(17)
              << "method,workload,policy,path,precision_bits,steps,horizon,samples,repetitions,status,"
                 "median_trajectory_us,min_trajectory_us,max_trajectory_us,endpoint_model_error,diagnostic\n";
    bool matched = false;
    for_each_method([&](const char* method, const IntegratorBase& prototype) {
        if (selected_method != "all" && selected_method != method) return;
        matched = true;
        if (workload != "coupled") scalar(method, prototype, policy, precision == "extended", selected_path, profile_enabled);
        if (workload != "scalar") coupled(method, prototype, policy, precision == "extended", selected_path, profile_enabled);
    });
    if (!matched) {
        std::cerr << "Unknown method: " << selected_method << '\n';
        return 2;
    }
    return 0;
}
