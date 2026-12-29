/** @file benchmarks/benchmark_picard_refinement_measurement.cpp
 * @brief DP end-to-end comparison of guarded affine composition evidence.
 */
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>
#include "../src/picard_flow_evidence.hpp"
#include "../src/numerical_producer.hpp"
#include "integration/integrator.hpp"
#include "native_precision_csv.hpp"

using namespace Ariadne;
using namespace Ariadne::IntegrationDetail;
namespace {
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;
using Experiment = PicardRefinementMeasurement;
using Clock = std::chrono::steady_clock;

struct Observation {
    double us = 0.0, field_us = 0.0, refinement_us = 0.0, unchanged_us = 0.0;
    SizeType evaluations = 0u, refinements = 0u, unchanged = 0u, skipped = 0u, patches = 0u;
    FloatDP radius{0u, dp};
    AffineStepProfile profile;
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
    NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
    solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
    if (symbolic) solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
    else solver.set_remainder_policy(IntervalRemainderPolicy{});
    std::optional<ValidatedIntegrationStep> previous;
    std::optional<Experiment> experiment;
    Observation result;
    const auto start = Clock::now();
    if (mode != 0u) experiment.emplace();
    std::optional<ScopedAffineStepProfile> profile_scope;
    if (mode != 0u) profile_scope.emplace(&result.profile);
    for (unsigned k=0u; k!=16u; ++k) {
        const auto request = previous ? ValidatedIntegrationRequest(field,*previous,suggest(h))
                                      : ValidatedIntegrationRequest(field,mapping,suggest(h));
        auto step = solver.step(request);
        if (step.time_step()!=h || !step.has_reach_models())
            throw std::runtime_error("Incomplete matched trajectory");
        result.patches += step.reach_models().size();
        previous.emplace(std::move(step));
    }
    if (experiment) {
        result.evaluations=experiment->evaluations;
        result.refinements=experiment->refinement_evaluations;
        result.unchanged=experiment->unchanged_points;
        result.skipped=experiment->skipped_fixed_images;
        result.field_us=experiment->field_us;
        result.refinement_us=experiment->refinement_field_us;
        result.unchanged_us=experiment->unchanged_field_us;
        experiment.reset();
    }
    profile_scope.reset();
    result.us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    const auto* endpoint=dynamic_cast<const P*>(previous->evolve_model().raw_pointer());
    if (!endpoint || endpoint->domain()!=domain || !is_finite(endpoint->error().raw()))
        throw std::runtime_error("Invalid native endpoint");
    result.radius=endpoint->error().raw();
    if (mode!=0u && result.evaluations==0u) throw std::runtime_error("Experiment did not reach primary recurrence");
    return result;
}
}
int main() {
    std::cout << std::setprecision(17)
              << "# SAMPLE,workload,policy,mode,sample,us,evaluations,refinements,unchanged,skipped,field_us,refinement_us,unchanged_us,patches,endpoint_radius\n";
    std::cout << "# STAGE,workload,policy,sample,stage,calls,us\n";
    for (bool nonlinear:{false,true}) for (bool symbolic:{false,true}) {
        for (unsigned sample=0u;sample!=7u;++sample) {
            for (unsigned rotation=0u;rotation!=2u;++rotation) {
                const unsigned mode=(sample+rotation)%2u;
                const auto v=run(nonlinear,symbolic,mode);
                std::cout << "SAMPLE," << (nonlinear?"quadratic":"linear") << ','
                          << (symbolic?"symbolic":"interval") << ',' << mode << ',' << sample << ','
                          << v.us << ',' << v.evaluations << ',' << v.refinements << ',' << v.unchanged << ',' << v.skipped << ','
                          << v.field_us << ',' << v.refinement_us << ',' << v.unchanged_us << ',' << v.patches << ','
                          << Ariadne::IntegrationBenchmark::csv_error(v.radius) << std::endl;
                if (mode != 0u) {
                    for (std::size_t i = 0u; i != AffineStepProfile::stage_count; ++i) {
                        const auto& m = v.profile.measurements[i];
                        std::cout << "STAGE," << (nonlinear?"quadratic":"linear") << ','
                                  << (symbolic?"symbolic":"interval") << ',' << sample << ','
                                  << affine_profile_stage_name(static_cast<AffineProfileStage>(i)) << ','
                                  << m.calls << ',' << m.seconds * 1e6 << '\n';
                    }
                }
            }
        }
    }
}
