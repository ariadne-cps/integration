/** @file benchmarks/benchmark_affine_evidence_trajectory.cpp
 * @brief DP end-to-end comparison of guarded affine composition evidence.
 */
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>
#include "../src/coordinated_accuracy_controller.hpp"
#include "integration/integrator.hpp"
#include "native_precision_csv.hpp"

using namespace Ariadne;
using namespace Ariadne::IntegrationDetail;
namespace {
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;
using Experiment = AffineEvidenceExperiment<FloatDP>;
using Clock = std::chrono::steady_clock;

struct Observation {
    double us;
    SizeType calls, captures, hits, misses, patches, operand_misses, budget_misses, certificate_misses;
    FloatDP radius;
    std::vector<StepSizeType> durations;
};

Observation run(bool nonlinear, bool symbolic, unsigned mode) {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
    const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
        nonlinear ? -x + sqr(x)/16 : -x});
    const ExactBoxType domain{{-0.125_x, 0.125_x}};
    const StepSizeType h(0.03125_x);
    const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
        dp, 6u, GradedSweepMode::Threshold, FloatDP(0x1p-30_x, dp));
    auto initial = P::identity(domain, carried);
    initial.model(0u).set_error(P::ErrorType(FloatDP(0.015625_x, dp)));
    const ValidatedVectorMultivariateFunctionPatch mapping(initial);
    GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(4u));
    solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
    if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
    else solver.set_remainder_policy(IntervalRemainderPolicy{});
    const std::vector<FloatDP> targets{FloatDP(0.015625_x, dp)};
    const CoordinatedAccuracyConfiguration settings{
        CoordinatedAccuracyTargets{targets, targets}, 1u, true,
        CoordinatedDurationConfiguration{h, 2u}, std::nullopt, true};
    CoordinatedAccuracyController controller(settings);
    std::optional<ValidatedIntegrationStep> previous;
    std::optional<Experiment> experiment;
    Observation result{0.0,0u,0u,0u,0u,0u,0u,0u,0u,FloatDP(0u,dp),{}};
    const auto start = Clock::now();
    if (mode != 0u) experiment.emplace(mode == 1u ? AffineEvidenceExperimentMode::Capture : AffineEvidenceExperimentMode::Replay);
    for (unsigned k=0u; k!=16u; ++k) {
        const auto request = previous ? ValidatedIntegrationRequest(field,*previous,suggest(h))
                                      : ValidatedIntegrationRequest(field,mapping,suggest(h));
        auto step = controller.step(solver,request);
        if (!controller.last_attempt().accepted || step.time_step()!=h || !step.has_reach_models())
            throw std::runtime_error("Incomplete matched trajectory");
        result.patches += step.reach_models().size();
        result.durations.push_back(step.time_step());
        previous.emplace(std::move(step));
    }
    if (experiment) {
        result.calls=experiment->calls; result.captures=experiment->captures;
        result.hits=experiment->hits; result.misses=experiment->misses;
        result.operand_misses=experiment->operand_misses;
        result.budget_misses=experiment->budget_misses;
        result.certificate_misses=experiment->certificate_misses;
        experiment.reset();
    }
    result.us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    const auto* endpoint=dynamic_cast<const P*>(previous->evolve_model().raw_pointer());
    if (!endpoint || endpoint->domain()!=domain || !is_finite(endpoint->error().raw()))
        throw std::runtime_error("Invalid native endpoint");
    result.radius=endpoint->error().raw();
    if (mode!=0u && result.calls==0u) throw std::runtime_error("Experiment did not reach affine allocator");
    return result;
}
}
int main() {
    std::cout << std::setprecision(17)
              << "# SAMPLE,workload,policy,mode,sample,us,calls,captures,hits,misses,patches,operand_misses,budget_misses,certificate_misses,endpoint_radius\n";
    for (bool nonlinear:{false,true}) for (bool symbolic:{false,true}) {
        for (unsigned sample=0u;sample!=7u;++sample) {
            for (unsigned rotation=0u;rotation!=3u;++rotation) {
                const unsigned mode=(sample+rotation)%3u;
                const auto v=run(nonlinear,symbolic,mode);
                std::cout << "SAMPLE," << (nonlinear?"quadratic":"linear") << ','
                          << (symbolic?"symbolic":"interval") << ',' << mode << ',' << sample << ','
                          << v.us << ',' << v.calls << ',' << v.captures << ',' << v.hits << ','
                          << v.misses << ',' << v.patches << ',' << v.operand_misses << ',' << v.budget_misses << ',' << v.certificate_misses << ','
                          << Ariadne::IntegrationBenchmark::csv_error(v.radius) << std::endl;
            }
        }
    }
}
