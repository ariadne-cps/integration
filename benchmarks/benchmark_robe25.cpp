/***************************************************************************
 *            benchmarks/benchmark_robe25.cpp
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

/** @file benchmarks/benchmark_robe25.cpp
 *  @brief Adaptive validated Robertson chemical reaction benchmarks.
 */

#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "ariadne-benchmarking.hpp"
#include "function/taylor_multiplication_profile.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/symbolic_flow_step.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;

constexpr double tolerance_value = 1e-10;

//! \brief Exact dyadic cap rounded down from the ARCH limit 0.004.
StepSizeType arch_step_cap() {
    return StepSizeType(0.003999999724328517913818359375_x);
}

//! \brief Positive integer or dyadic fraction, without a floating parse.
StepSizeType parse_duration(const String& value) {
    const std::string input(value);
    const auto slash = input.find('/');
    const unsigned numerator = Bench::parse_unsigned<unsigned>(String(input.substr(0,slash)));
    const unsigned denominator = slash == std::string::npos ? 1u :
        Bench::parse_unsigned<unsigned>(String(input.substr(slash+1u)));
    if (numerator == 0u || denominator == 0u ||
        (denominator & (denominator-1u)) != 0u) {
        throw std::invalid_argument("Duration must be a positive integer or a fraction with power-of-two denominator");
    }
    StepSizeType result(numerator);
    for (unsigned divisor = denominator; divisor > 1u; divisor /= 2u) {
        result = hlf(result);
    }
    return result;
}

struct Options {
    unsigned instance = 0u;
    std::string integrator = "all";
    std::string policy = "all";
    StepSizeType horizon{40u};
    StepSizeType maximum_step = arch_step_cap();
    unsigned maximum_steps = 1000000u;
    unsigned samples = 1u;
    unsigned generator_budget = 32u;
    unsigned graded_order = 3u;
    unsigned picard_order = 8u;
    unsigned defect_order = 0u;
    std::string graded_candidates = "both";
    unsigned interpolation_order = 2u;
    unsigned progress = 0u;
    bool profile_enabled = false;
    bool early_truncation = false;
    std::string step_strategy = "history";
    unsigned growth_interval = 4u;
};

//! \brief Original ROBE25 field in physical coordinates, without conservation projection.
//! \details ARCH suite/nln/ROBE25.hpp at 34297f3ef876a5f0434364df90180cbc0b47b475.
ValidatedVectorMultivariateFunction robertson(unsigned instance) {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(3u,0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(3u,1u);
    const auto z = EffectiveScalarMultivariateFunction::coordinate(3u,2u);
    const int beta = instance == 1u ? 100 : 1000;
    const int gamma = instance == 1u ? 1000 : (instance == 2u ? 100000 : 10000000);
    const auto decay = 2*x/5;
    const auto transfer = beta*y*z;
    const auto reaction = gamma*sqr(y);
    const EffectiveVectorMultivariateFunction field = {
        -decay+transfer, decay-transfer-reaction, reaction};
    return field;
}

//! \brief Printable names of the internal profiling categories.
const char* profile_stage_name(ExponentialProfileStage stage) {
    switch (stage) {
        case ExponentialProfileStage::AttemptAccepted: return "attempt accepted";
        case ExponentialProfileStage::AttemptRejected: return "attempt rejected";
        case ExponentialProfileStage::Linearization: return "linearization";
        case ExponentialProfileStage::ConstantForcing: return "constant forcing";
        case ExponentialProfileStage::GradedForcing: return "graded forcing";
        case ExponentialProfileStage::InterpolatedForcing: return "interpolated forcing";
        case ExponentialProfileStage::BaselineReference: return "baseline reference";
        case ExponentialProfileStage::RefinedReference: return "refined reference";
        case ExponentialProfileStage::BaselineCertified: return "baseline certification successful";
        case ExponentialProfileStage::BaselineUncertified: return "baseline certification unsuccessful";
        case ExponentialProfileStage::RefinedCertified: return "refined certification successful";
        case ExponentialProfileStage::RefinedUncertified: return "refined certification unsuccessful";
        case ExponentialProfileStage::MatrixPhi: return "matrix phi functions";
        case ExponentialProfileStage::SlabAccepted: return "polynomial slab accepted";
        case ExponentialProfileStage::SlabRejected: return "polynomial slab rejected";
        case ExponentialProfileStage::ResidualJacobian: return "residual Jacobian and domain";
        case ExponentialProfileStage::Defect: return "polynomial defect";
        case ExponentialProfileStage::Semigroup: return "semigroup convolution";
        case ExponentialProfileStage::Correction: return "correction and patch assembly";
        case ExponentialProfileStage::DefectPreparation: return "defect point polynomial preparation";
        case ExponentialProfileStage::DefectFieldComposition: return "defect field composition";
        case ExponentialProfileStage::DefectLinearProduct: return "defect linear matrix product";
        case ExponentialProfileStage::DefectForcing: return "defect forcing patch";
        case ExponentialProfileStage::DefectRange: return "defect subtraction and range";
        case ExponentialProfileStage::Count: break;
        default: break;
    }
    throw std::logic_error("Unknown exponential profiling stage");
}

//! \brief Printable names of the native Taylor multiplication profiling categories.
const char* multiplication_stage_name(TaylorMultiplicationStage stage) {
    switch (stage) {
        case TaylorMultiplicationStage::DenseProduct: return "dense product";
        case TaylorMultiplicationStage::SparseProduct: return "sparse product";
        case TaylorMultiplicationStage::DegreeScan: return "degree scan";
        case TaylorMultiplicationStage::DenseSetup: return "dense setup";
        case TaylorMultiplicationStage::DenseNearest: return "dense nearest";
        case TaylorMultiplicationStage::DenseRoundoff: return "dense roundoff";
        case TaylorMultiplicationStage::DenseCombined: return "dense combined";
        case TaylorMultiplicationStage::DenseMaterialize: return "dense materialize";
        case TaylorMultiplicationStage::SparseGenerate: return "sparse generate";
        case TaylorMultiplicationStage::SparseAggregate: return "sparse aggregate";
        case TaylorMultiplicationStage::Sweep: return "sweep";
        case TaylorMultiplicationStage::Remainder: return "remainder";
        case TaylorMultiplicationStage::Count: break;
        default: break;
    }
    throw std::logic_error("Unknown Taylor multiplication profiling stage");
}

std::string scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(10) << value;
    return stream.str();
}

const P& native_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const P*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Benchmark requires a native DP Taylor patch");
    }
    return *native;
}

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

template<class State>
ExactBoxType carried_domain(const State& state) {
    if constexpr (std::is_same_v<State,P>) {
        return cast_exact_box(UpperBoxType(state.range()));
    } else {
        return symbolic_flow_domain(state);
    }
}

//! \brief Propagate full tube and independent endpoint with the chosen policy.
template<class State>
void trajectory_compose(State& state, const ValidatedIntegrationStep& local) {
    if constexpr (std::is_same_v<State,P>) {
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

//! \brief Exact initial point represented by a constant map on a dummy argument domain.
//! \details A nondegenerate argument domain avoids singular normalizations.
//! Every argument maps to (1,0,0), so this is not an uncertain initial box.
P initial_state() {
    const ExactBoxType arguments{{-1,1},{-1,1},{-1,1}};
    return P::constant(arguments,Vector<X>({X(1u,dp),X(0u,dp),X(0u,dp)}),
        GradedSweeper<FloatDP>(dp,6u));
}

Vector<X> probe() {
    return Vector<X>(3u,X(0u,dp));
}

//! \brief Give singleton physical axes a small enclosing interval for local scaling.
//! \details This affects only the domain of the fresh local flow certificate.
//! The exact carried map is unchanged, and the same rule applies to all solvers.
template<class State>
ExactBoxType local_domain(const State& state) {
    auto domain = carried_domain(state);
    const FloatDP padding(0.0000000000009094947017729282379150390625_x,dp);
    for (SizeType i = 0u; i != domain.dimension(); ++i) {
        const X bounds = cast_singleton(domain[i]);
        if (bounds.lower_raw() == bounds.upper_raw()) {
            const X expanded = bounds + X(-padding,padding);
            domain[i] = IntervalDomainType(expanded.lower_raw(),expanded.upper_raw());
        }
    }
    return domain;
}

//! \brief Bound the physical sum at the original point, preserving symbolic correlations.
//! \details The invariant is used only for checking/reporting; no solver receives it.
template<class State>
X mass_enclosure(const State& state) {
    if constexpr (std::is_same_v<State,P>) {
        const auto values = state(probe());
        return values[0u]+values[1u]+values[2u];
    } else {
        const auto values = state.polynomial_part()(probe());
        const auto radius = state.symbolic_remainder().support(
            Vector<FloatDP>(3u,FloatDP(1u,dp))).raw();
        return values[0u]+values[1u]+values[2u]+X(-radius,radius);
    }
}

template<class State>
void verify_state(const State& state, const ExactBoxType& original) {
    if (not(state.domain() == original) || state.result_size() != 3u) {
        throw std::runtime_error("ROBE25 changed the original point parameterization");
    }
    const auto values = state(probe());
    for (SizeType i = 0u; i != values.size(); ++i) {
        if (!is_finite(values[i].lower_raw()) || !is_finite(values[i].upper_raw())) {
            throw std::runtime_error("ROBE25 returned nonfinite endpoint values");
        }
    }
    const auto mass = mass_enclosure(state);
    const FloatDP unit_mass(1u,dp);
    if (!is_finite(mass.lower_raw()) || !is_finite(mass.upper_raw()) ||
        mass.lower_raw() > unit_mass || mass.upper_raw() < unit_mass) {
        throw std::runtime_error("ROBE25 certified endpoint misses the exact mass invariant");
    }
    if constexpr (!std::is_same_v<State,P>) {
        if (state.symbolic_remainder().number_of_generators() >
            state.remainder_policy().max_generators) {
            throw std::runtime_error("ROBE25 symbolic generator budget exceeded");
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
        throw std::runtime_error("ROBE25 solver violated the adaptive local-step contract");
    }
    const FloatDP limit(cast_exact(StepMaximumError(tolerance_value).value()),dp);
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
    double local_ns = 0.0;
    double compose_ns = 0.0;
    std::string status = "ok";
};

//! \brief Run one trajectory with native adaptive integration and no box restart.
//! \details Each local domain is derived from the carried endpoint, every
//! tube patch is composed, and the independent endpoint is carried.
//! All local and composition costs, including failed attempts, are timed.
//! Mass checks and progress output are outside these stage timers.
template<class State>
Result run_trajectory(const ValidatedStepIntegratorInterface& solver,
        const ValidatedVectorMultivariateFunction& field, const Options& options,
        State& current, const std::string& diagnostic,
        TaylorMultiplicationProfile* local_multiplication,
        TaylorMultiplicationProfile* compose_multiplication) {
    Result result;
    AdaptiveStepProposal step_history(options.maximum_step,options.growth_interval);
    const auto original = current.domain();
    const StepSizeType retry_limit(DEFAULT_MINIMUM_STEP_SIZE.value());
    while (result.elapsed < options.horizon && result.steps < options.maximum_steps) {
        const StepSizeType remaining = options.horizon-result.elapsed;
        StepSizeType proposal = options.step_strategy == "history" ? step_history.propose(remaining) :
            (remaining < options.maximum_step ? remaining : options.maximum_step);
        StepSizeType dispatched = proposal;
        std::optional<ValidatedIntegrationStep> local;
        std::string local_status;
        result.local_ns += Bench::measure_ns([&] {
            const ScopedTaylorMultiplicationProfile multiplication_scope(local_multiplication);
            local_status = numerical_status([&] {
                const auto domain = local_domain(current);
                // The exact accumulated Dyadic time can require more than
                // 53 significand bits. Round only the proposed upper cap
                // down to a DP-representable duration, never the clock.
                proposal = StepSizeType(FloatDP(proposal,FloatDP::ROUND_DOWNWARD,dp));
                if (!(proposal > StepSizeType(0u))) {
                    throw FlowTimeStepException("Remaining ROBE25 duration cannot be represented as a positive DP step");
                }
                dispatched = proposal;
                for (unsigned retry = 0u; ; ++retry) {
                    auto candidate = [&]() {
                        try {
                            return solver.step(ValidatedIntegrationRequest(
                                field,domain,suggest(proposal),result.elapsed));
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
                    if (local_accurate(candidate,domain,result.elapsed,proposal)) {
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
            result.status = "local-"+local_status;
            break;
        }
        const auto duration = local.value().time_step();
        std::string compose_status;
        result.compose_ns += Bench::measure_ns([&] {
            const ScopedTaylorMultiplicationProfile multiplication_scope(compose_multiplication);
            compose_status = numerical_status([&] {
                trajectory_compose(current,local.value());
                Bench::keep_alive(current);
            });
        });
        if (compose_status != "ok") {
            result.status = "compose-"+compose_status;
            break;
        }
        if (options.step_strategy == "history") {
            step_history.accept(dispatched,duration);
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
        verify_state(current,original);
        if (options.progress >= 2u ||
            (options.progress == 1u && ((result.steps & (result.steps-1u)) == 0u ||
                result.elapsed == options.horizon))) {
            std::cerr << diagnostic << " steps=" << result.steps
                      << " T=" << result.elapsed.get_d()
                      << " h=" << duration.get_d()
                      << " proposed=" << dispatched.get_d()
                      << " local_s=" << result.local_ns/1e9
                      << " compose_s=" << result.compose_ns/1e9 << std::endl;
        }
    }
    if (result.status == "ok" && result.elapsed != options.horizon) {
        result.status = "step-limit";
    }
    return result;
}

template<class State>
void measure(const ValidatedStepIntegratorInterface& solver,
        const ValidatedVectorMultivariateFunction& field, unsigned instance,
        const std::string& method, const std::string& policy, const State& initial,
        const Options& options, const Bench::Runner& runner,
        Bench::Report& timings, Bench::Table& quality, Bench::Table& profile_report,
        Bench::Table& multiplication_report, Bench::Table& truncation_report) {
    const std::string label = "ROBE25-"+std::to_string(instance)+"/"+method+"/"+policy;
    State current(initial);
    Result measured;
    std::optional<Result> expected;
    Bench::Samples local_samples, compose_samples, combined_samples;
    ExponentialIntegrationProfile profile_collection;
    TaylorMultiplicationProfile local_multiplication, compose_multiplication;
    unsigned round_index = 0u;
    (void)runner.run(label,options.samples,
        [&] {
            current = initial;
            profile_collection = ExponentialIntegrationProfile{};
            local_multiplication = TaylorMultiplicationProfile{};
            compose_multiplication = TaylorMultiplicationProfile{};
            if (options.progress != 0u) {
                std::cerr << label << " round " << round_index+1u << " started" << std::endl;
            }
        },
        [&] {
            const ScopedTaylorEarlyTruncation early_scope(options.early_truncation);
            const ScopedExponentialIntegrationProfile profile_scope(options.profile_enabled ? &profile_collection : nullptr);
            measured = run_trajectory(solver,field,options,current,label,
                options.profile_enabled ? &local_multiplication : nullptr,
                options.profile_enabled ? &compose_multiplication : nullptr);
        },
        [&] {
            if (expected.has_value()) {
                const auto& prior = expected.value();
                if (prior.status != measured.status || prior.steps != measured.steps ||
                    prior.elapsed != measured.elapsed || prior.patches != measured.patches ||
                    prior.extra_retries != measured.extra_retries) {
                    throw std::runtime_error("ROBE25 termination changed across measured rounds");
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
                        profile_report.add_row({std::to_string(instance),method,policy,
                            std::to_string(round_index-runner.warmups()+1u),profile_stage_name(stage),
                            std::to_string(record.calls),scientific(record.seconds)});
                    }
                    const auto report_multiplication = [&](const char* phase, const TaylorMultiplicationProfile& collection) {
                        for (std::size_t i = 0u; i != TaylorMultiplicationProfile::stage_count; ++i) {
                            const auto stage = static_cast<TaylorMultiplicationStage>(i);
                            const auto& record = collection.measurement(stage);
                            if (record.calls == 0u) { continue; }
                            std::string pairs = "-";
                            if (stage == TaylorMultiplicationStage::DenseProduct) { pairs = std::to_string(collection.dense_pairs); }
                            if (stage == TaylorMultiplicationStage::SparseProduct) { pairs = std::to_string(collection.sparse_pairs); }
                            multiplication_report.add_row({std::to_string(instance),method,policy,
                                std::to_string(round_index-runner.warmups()+1u),phase,multiplication_stage_name(stage),
                                std::to_string(record.calls),pairs,scientific(record.seconds())});
                        }
                        const auto& tail = collection.graded_tail;
                        truncation_report.add_row({std::to_string(instance),method,policy,
                            std::to_string(round_index-runner.warmups()+1u),phase,
                            std::to_string(tail.calls),std::to_string(tail.calls_with_tail),
                            std::to_string(collection.dense_pairs),std::to_string(tail.total_pairs),
                            std::to_string(tail.omitted_pairs),std::to_string(tail.seed_tail_terms),
                            std::to_string(tail.aggregate_tail_terms),
                            std::to_string(tail.zero_aggregate_nonzero_candidate_calls),
                            scientific(tail.candidate_tail_upper),
                            scientific(tail.aggregate_tail_upper),
                            scientific(tail.full_roundoff_upper),
                            std::to_string(collection.early_calls),
                            std::to_string(collection.early_omitted_pairs)});
                    };
                    report_multiplication("local",local_multiplication);
                    report_multiplication("compose",compose_multiplication);
                }
            }
            if (options.progress != 0u) {
                std::cerr << label << " completed steps=" << measured.steps
                          << " T=" << measured.elapsed.get_d()
                          << " status=" << measured.status << std::endl;
            }
            ++round_index;
        });
    const auto elapsed_label = scientific(measured.elapsed.get_d());
    for (const auto& entry: {std::make_pair(std::string("local"),&local_samples),
                             std::make_pair(std::string("compose"),&compose_samples),
                             std::make_pair(std::string("combined"),&combined_samples)}) {
        timings.add_row({std::to_string(instance),method,policy,measured.status,
            elapsed_label,entry.first},Bench::summarize(*entry.second));
    }
    const auto mass = mass_enclosure(current);
    const FloatDP mass_width = sub(up,mass.upper_raw(),mass.lower_raw());
    const FloatDP mass_limit = (X(1u,dp)/X(100000u,dp)).lower_raw();
    const bool verified = measured.status == "ok" && definitely(mass_width < mass_limit);
    const auto values = current(probe());
    std::string generators = "-";
    if constexpr (!std::is_same_v<State,P>) {
        generators = std::to_string(current.symbolic_remainder().number_of_generators());
    }
    const auto mean_step = measured.steps == 0u ? 0.0 :
        measured.elapsed.get_d()/static_cast<double>(measured.steps);
    quality.add_row({std::to_string(instance),method,policy,measured.status,
        elapsed_label,std::to_string(measured.steps),std::to_string(measured.patches),
        std::to_string(measured.extra_retries),scientific(measured.minimum_step.get_d()),
        scientific(mean_step),scientific(measured.maximum_step.get_d()),generators,
        scientific(values[0u].lower_raw().get_d()),scientific(values[0u].upper_raw().get_d()),
        scientific(values[1u].lower_raw().get_d()),scientific(values[1u].upper_raw().get_d()),
        scientific(values[2u].lower_raw().get_d()),scientific(values[2u].upper_raw().get_d()),
        scientific(max_width(values).get_d()),scientific(mass.lower_raw().get_d()),
        scientific(mass.upper_raw().get_d()),scientific(mass_width.get_d()),verified?"yes":"no"});
}

void compare(const ValidatedStepIntegratorInterface& solver,
        const ValidatedVectorMultivariateFunction& field, unsigned instance,
        const std::string& method, const Options& options, const Bench::Runner& runner,
        Bench::Report& timings, Bench::Table& quality, Bench::Table& profile_report,
        Bench::Table& multiplication_report, Bench::Table& truncation_report) {
    const auto initial = initial_state();
    if (options.policy != "symbolic") {
        measure(solver,field,instance,method,"interval",initial,options,runner,timings,quality,profile_report,multiplication_report,truncation_report);
    }
    if (options.policy != "interval") {
        const auto symbolic = make_taylor_function_with_remainder(initial,
            SymbolicRemainderPolicy(options.generator_budget));
        measure(solver,field,instance,method,"symbolic/"+std::to_string(options.generator_budget),
            symbolic,options,runner,timings,quality,profile_report,multiplication_report,truncation_report);
    }
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine command_line;
        Options options;
        command_line.add(CommandLineContribution("robe25",{
            make_valued_argument_parser("","instance","ROBE25 instance 1,2,3 or all",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = value == "all" ? 0u : Bench::parse_unsigned<unsigned>(value);
                    if (selected > 3u || (selected == 0u && value != "all")) {
                        throw std::invalid_argument("ROBE25 instance must be 1,2,3 or all");
                    }
                    return [&options,selected] { options.instance = selected; };
                }),
            make_valued_argument_parser("","integrator","graded-series, graded-picard, posterior-taylor, exponential-graded, exponential-interp or all",
                [&options](const String& value) -> VoidFunction {
                    const std::string selected(value);
                    if (selected != "all" && selected != "graded-series" &&
                        selected != "graded-picard" && selected != "posterior-taylor" &&
                        selected != "exponential-graded" && selected != "exponential-interp") {
                        throw std::invalid_argument("Unknown ROBE25 integrator");
                    }
                    return [&options,selected] { options.integrator = selected; };
                }),
            make_valued_argument_parser("","policy","interval, symbolic or all",
                [&options](const String& value) -> VoidFunction {
                    const std::string selected(value);
                    if (selected != "all" && selected != "interval" && selected != "symbolic") {
                        throw std::invalid_argument("Unknown ROBE25 remainder policy");
                    }
                    return [&options,selected] { options.policy = selected; };
                }),
            make_valued_argument_parser("","horizon","Positive integer or dyadic fraction (default 40)",
                [&options](const String& value) -> VoidFunction {
                    const auto selected = parse_duration(value);
                    return [&options,selected] { options.horizon = selected; };
                }),
            make_valued_argument_parser("","max-step","Positive integer or dyadic fraction (default ARCH cap ~0.004)",
                [&options](const String& value) -> VoidFunction {
                    const auto selected = parse_duration(value);
                    return [&options,selected] { options.maximum_step = selected; };
                }),
            make_valued_argument_parser("","max-steps","Safety limit on successful steps (default 1000000)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected == 0u) { throw std::invalid_argument("Positive step limit required"); }
                    return [&options,selected] { options.maximum_steps = selected; };
                }),
            make_valued_argument_parser("","trajectory-samples","Measured trajectories per case (default 1)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected == 0u) { throw std::invalid_argument("Positive sample count required"); }
                    return [&options,selected] { options.samples = selected; };
                }),
            make_valued_argument_parser("","generator-budget","Symbolic generator cap >=3 (default 32)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected < 3u) { throw std::invalid_argument("Generator budget must be at least 3"); }
                    return [&options,selected] { options.generator_budget = selected; };
                }),
            make_valued_argument_parser("","picard-order","Graded Taylor Picard total degree (default 8)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected == 0u || selected > 128u) { throw std::invalid_argument("Picard order must be 1..128"); }
                    return [&options,selected] { options.picard_order = selected; };
                }),
            make_valued_argument_parser("","graded-order","Graded residual degree 0..8 (default 3)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected > 8u) { throw std::invalid_argument("Graded residual degree must be in 0..8"); }
                    return [&options,selected] { options.graded_order = selected; };
                }),
            make_valued_argument_parser("","graded-candidates","both (default) or graded-only",
                [&options](const String& value) -> VoidFunction {
                    const std::string selected(value);
                    if (selected != "both" && selected != "graded-only") {
                        throw std::invalid_argument("Graded candidates must be both or graded-only");
                    }
                    return [&options,selected] { options.graded_candidates = selected; };
                }),
            make_valued_argument_parser("","defect-order","Defect total degree 0..128 (0: automatic, default 14 for this benchmark)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected > 128u) { throw std::invalid_argument("Defect degree must be in 0..128"); }
                    return [&options,selected] { options.defect_order = selected; };
                }),
            make_valued_argument_parser("","interp-order","Interpolated residual degree 0..8 (default 2)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected > 8u) { throw std::invalid_argument("Interpolated residual degree must be in 0..8"); }
                    return [&options,selected] { options.interpolation_order = selected; };
                }),
            make_valued_argument_parser("","step-strategy","history (default) or maximum",
                [&options](const String& value) -> VoidFunction {
                    const std::string selected(value);
                    if (selected != "history" && selected != "maximum") {
                        throw std::invalid_argument("Step strategy must be history or maximum");
                    }
                    return [&options,selected] { options.step_strategy = selected; };
                }),
            make_valued_argument_parser("","growth-interval","Consecutive full proposals before doubling (default 4)",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected == 0u) { throw std::invalid_argument("Positive growth interval required"); }
                    return [&options,selected] { options.growth_interval = selected; };
                }),
            make_valued_argument_parser("","profile","Exponential and Taylor multiplication profiling 0=off, 1=on",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected > 1u) { throw std::invalid_argument("Profile must be 0 or 1"); }
                    return [&options,selected] { options.profile_enabled = selected == 1u; };
                }),
            make_valued_argument_parser("","early-truncation","Experimental validated degree cutoff 0=off, 1=on",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected > 1u) { throw std::invalid_argument("Early truncation must be 0 or 1"); }
                    return [&options,selected] { options.early_truncation = selected == 1u; };
                }),
            make_valued_argument_parser("","progress","Benchmark progress 0=off, 1=checkpoints, 2=every step",
                [&options](const String& value) -> VoidFunction {
                    const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                    if (selected > 2u) { throw std::invalid_argument("Progress must be 0,1,2"); }
                    return [&options,selected] { options.progress = selected; };
                })
        }));
        if (!command_line.acquire(argc,argv)) { return 0; }
        const GradedTaylorSeriesIntegrator series{StepMaximumError(tolerance_value)};
        const FlowStepIntegratorAdapter adapter(series);
        const GradedTaylorPicardIntegrator picard{StepMaximumError(tolerance_value),
            Order(static_cast<DegreeType>(options.picard_order))};
        const FlowStepIntegratorAdapter picard_adapter(picard);
        const PosteriorTaylorIntegrator posterior{StepMaximumError(tolerance_value)};
        const ExponentialSeriesIntegrator graded{StepMaximumError(tolerance_value),
            SpacialOrder(6u),TemporalOrder(8u),4096u,DEFAULT_MINIMUM_STEP_SIZE,
            TemporalOrder(static_cast<DegreeType>(options.graded_order)),0u,
            ExponentialResidualConstruction::GRADED,
            options.graded_candidates == "graded-only" ? ExponentialGradedCandidatePolicy::GRADED_ONLY :
                ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, options.defect_order};
        const ExponentialSeriesIntegrator interpolated{StepMaximumError(tolerance_value),
            SpacialOrder(6u),TemporalOrder(8u),4096u,DEFAULT_MINIMUM_STEP_SIZE,
            TemporalOrder(static_cast<DegreeType>(options.interpolation_order)),2u,
            ExponentialResidualConstruction::INTERPOLATION,
            ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, options.defect_order};
        const Bench::Runner runner(command_line,2u);
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u,1u};
        Bench::Report timings("ROBE25 adaptive integration: cumulative measured stages",command_line.summary_fields());
        timings.set_dimension_columns({{"Instance"},{"Method"},{"Policy"},{"Status"},{"Reached T"},{"Stage"}});
        timings.set_table_options(style);
        timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        timings.set_parameter_header("DP | tolerance=1e-10 | horizon="+scientific(options.horizon.get_d())+
            " | max step="+scientific(options.maximum_step.get_d())+
            " | symbolic budget="+std::to_string(options.generator_budget)+
            " | samples="+std::to_string(options.samples)+
            " | profile="+std::string(options.profile_enabled ? "on" : "off")+
            " | early truncation="+std::string(options.early_truncation ? "on" : "off")+
            " | step strategy="+options.step_strategy+
            " | growth interval="+std::to_string(options.growth_interval)+
            " | picard order="+std::to_string(options.picard_order)+
            " | posterior orders=6/6"+
            " | graded candidates="+options.graded_candidates+
            " | defect order="+(options.defect_order == 0u ? std::string("14 (auto)") :
                std::to_string(options.defect_order)));
        Bench::Table quality({{"Instance"},{"Method"},{"Policy"},{"Status"},{"Reached T"},{"Steps"},
            {"Patches"},{"Extra retries"},{"Min h"},{"Mean h"},{"Max h"},{"Generators"},
            {"x lower"},{"x upper"},{"y lower"},{"y upper"},{"z lower"},{"z upper"},
            {"Max width"},{"Mass lower"},{"Mass upper"},{"Mass width"},{"Verified"}},style);
        Bench::Table profile_report({{"Instance"},{"Method"},{"Policy"},{"Round"},{"Inclusive stage"},
            {"Calls"},{"Seconds"}},style);
        Bench::Table multiplication_report({{"Instance"},{"Method"},{"Policy"},{"Round"},{"Phase"},
            {"Inclusive stage"},{"Calls"},{"Pairs"},{"Seconds"}},style);
        Bench::Table truncation_report({{"Instance"},{"Method"},{"Policy"},{"Round"},{"Phase"},
            {"Graded calls"},{"Tail calls"},{"Dense pairs"},{"Graded pairs"},{"Omitted pairs"},
            {"Seed tail terms"},{"Aggregate tail terms"},{"Zero aggregate calls"},
            {"Candidate tail sum"},{"Aggregate tail sum"},{"Full roundoff sum"},
            {"Early calls"},{"Early omitted pairs"}},style);
        for (unsigned instance: {1u,2u,3u}) {
            if (options.instance != 0u && options.instance != instance) { continue; }
            const auto field = robertson(instance);
            if (options.integrator == "all" || options.integrator == "graded-series") {
                compare(adapter,field,instance,"graded-series",options,runner,timings,quality,profile_report,multiplication_report,truncation_report);
            }
            if (options.integrator == "all" || options.integrator == "graded-picard") {
                compare(picard_adapter,field,instance,"graded-picard-"+std::to_string(options.picard_order),
                    options,runner,timings,quality,profile_report,multiplication_report,truncation_report);
            }
            if (options.integrator == "all" || options.integrator == "posterior-taylor") {
                compare(posterior,field,instance,"posterior-taylor-6-6",options,runner,timings,quality,
                    profile_report,multiplication_report,truncation_report);
            }
            if (options.integrator == "all" || options.integrator == "exponential-graded") {
                compare(graded,field,instance,"exponential-graded-"+std::to_string(options.graded_order),
                    options,runner,timings,quality,profile_report,multiplication_report,truncation_report);
            }
            if (options.integrator == "all" || options.integrator == "exponential-interp") {
                compare(interpolated,field,instance,"exponential-interp-"+std::to_string(options.interpolation_order),
                    options,runner,timings,quality,profile_report,multiplication_report,truncation_report);
            }
        }
        timings.print();
        LOGGING_PRINTLN("ROBE25 endpoint quality: Verified requires reaching requested T and mass width < 1e-5")
        LOGGING_PRINTLN(quality.str())
        if (options.profile_enabled && (options.integrator == "all" ||
            options.integrator == "exponential-graded" || options.integrator == "exponential-interp")) {
            LOGGING_PRINTLN("Exponential internal profiling: inclusive nested stages; do not sum rows")
            LOGGING_PRINTLN(profile_report.str())
        }
        if (options.profile_enabled) {
            LOGGING_PRINTLN("Taylor multiplication profiling: inclusive nested stages; do not sum rows")
            LOGGING_PRINTLN(multiplication_report.str())
            LOGGING_PRINTLN("Early degree cutoff diagnostics: dense DP only; full-convolution tail statistics exclude active early products")
            LOGGING_PRINTLN("Tail sums are upward cumulative sums, not propagated errors; Early omitted pairs counts actual skipped pairs")
            LOGGING_PRINTLN(truncation_report.str())
        }
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_robe25: " << error.what())
        return 1;
    }
}
