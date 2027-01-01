/***************************************************************************
 *            tests/test_symbolic_continuation.cpp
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

/** @file tests/test_symbolic_continuation.cpp
 *  @brief Unconditioned symbolic continuation and native producer evidence regressions.
 */

#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../src/coordinated_accuracy_controller.hpp"
#include "../src/native_parameter_step.hpp"
#include "../src/native_interval_affine_frame.hpp"
#include "../src/native_affine_completion.hpp"
#include "../src/step_orchestration.hpp"
#include "../src/numerical_producer.hpp"
#include "../src/affine_step_profile.hpp"
#include "../src/bounding_search_context.hpp"
#include "../src/posterior_flow_evidence.hpp"
#include "../src/series_flow_evidence.hpp"
#include "../src/picard_flow_evidence.hpp"
#include "function/formula.hpp"
#include "function/taylor_function.hpp"
#include "integration/posterior_correction.hpp"
#include "integration/coordinated_integration_controller.hpp"
#include "ariadne-integration.hpp"
#include "ariadne-testing.hpp"
#include "logging/test_runner.hpp"
#include "common_equation_producers.hpp"
#include "native_parameter_test_support.hpp"
#include "native_proof_test_fixture.hpp"
#include "step_orchestration_test_support.hpp"

using namespace Ariadne;

namespace {

using Ariadne::Testing::for_each_common_equation_producer;

using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPBounds;
using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPModel;
using Ariadne::Testing::NativeParameterSupport::native_test_error;
using Ariadne::Testing::NativeParameterSupport::BoundingCandidate;

using IntegrationDetail::NativeParameterStepTrial;
using IntegrationDetail::certify_native_parameter_step;

using Ariadne::Testing::NativeParameterSupport::NativeProofFixture;

using Ariadne::Testing::NativeParameterSupport::AlternativeProducerFixture;
using Ariadne::Testing::NativeParameterSupport::Candidate;
using Ariadne::Testing::NativeParameterSupport::make_candidate;
using Ariadne::Testing::NativeParameterSupport::certify_correction;

class TestSymbolicContinuation : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Identical two-step symbolic continuation fixture for each native backend.
    void check_prepared_symbolic_equation(IntegratorBase* solver) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto polynomial = NativeParameterTestDPModel::identity(chart, sweeper);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicTaylorState initial(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
            SymbolicRemainderPolicy(32u));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1, y - y + 1});
        const StepSizeType start(0.5_x), h(0.125_x);
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        const Vector<NativeParameterTestDPBounds> sample(2u, NativeParameterTestDPBounds(0u, dp));
        solver->set_remainder_policy(initial.remainder_policy());
        NumericalProducerTestAccess::enable(*solver, 1u, ParameterPartitionPolicy::STATIC);
        const auto first = [&]() {
            try {
                return solver->step(ValidatedIntegrationRequest(field, initial, suggest(h), start));
            } catch (const std::bad_alloc&) {
                throw std::runtime_error("Prepared symbolic equation: allocation failure during first public step");
            }
        }();
        ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
        const auto second = [&]() {
            try {
                return solver->step(ValidatedIntegrationRequest(field, first, suggest(h)));
            } catch (const std::bad_alloc&) {
                throw std::runtime_error("Prepared symbolic equation: allocation failure during second public step");
            }
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
        for (const auto* result : {&first, &second}) {
            // A suggestion is an upper bound, not a prescribed duration.
            // Keep the requested-duration-first obligation: if a step
            // shortened, every larger dyadic trial must fail with the
            // same symbolic input, native settings and inherited tree.
            ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(result->time_step() <= h);
            const auto& prior = result == &first ? initial : first.symbolic_continuation()->evolve_model();
            const auto inherited = result == &first ? std::optional<ParameterPartition>{} : first.parameter_partition();
            const ValidatedVectorMultivariateFunctionPatch observation(prior.materialize());
            auto trial_duration = h;
            while (trial_duration > result->time_step()) {
                const auto fixed = NumericalProducerTestAccess::fixed_request(
                    ValidatedIntegrationRequest(field, symbolic_flow_domain(prior),
                        suggest(trial_duration), result->initial_time()));
                const PreparedNumericalStep prepared(fixed, chart, inherited,
                    observation, nullptr, nullptr, &prior);
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    NumericalProducerTestAccess::accept_prepared(*solver, prepared));
                trial_duration = hlf(trial_duration);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(trial_duration, result->time_step());
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            const auto* symbolic = result->symbolic_continuation();
            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), result->initial_time());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result->time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->final_time(), result->final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
            const auto& remainder = symbolic->evolve_model().symbolic_remainder();
            ARIADNE_TESTING_PROVE(remainder.support(difference).raw() < FloatDP(0.0009765625_x, dp));
            const auto value = symbolic->evolve_model()(sample);
            const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
            for (SizeType j = 0u; j != 2u; ++j) {
                ARIADNE_TESTING_PROVE(refines(elapsed - NativeParameterTestDPBounds(radius), value[j]));
                ARIADNE_TESTING_PROVE(refines(elapsed + NativeParameterTestDPBounds(radius), value[j]));
            }
            const auto middle_time = result->initial_time() + hlf(result->time_step());
            const auto sections = symbolic->reach_sections(middle_time);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            const NativeParameterTestDPBounds middle_elapsed(middle_time - start, dp);
            for (const auto& middle : sections) {
                ARIADNE_TESTING_PROVE(middle.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto middle_value = middle(sample);
                for (SizeType j = 0u; j != 2u; ++j) {
                    ARIADNE_TESTING_PROVE(refines(middle_elapsed - NativeParameterTestDPBounds(radius), middle_value[j]));
                    ARIADNE_TESTING_PROVE(refines(middle_elapsed + NativeParameterTestDPBounds(radius), middle_value[j]));
                }
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
    }

    void test_prepared_symbolic_classical() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_symbolic_equation(&classical);
    }

    void test_prepared_symbolic_graded() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator graded(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        check_prepared_symbolic_equation(&graded);
    }

    void test_prepared_symbolic_picard() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator picard(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_prepared_symbolic_equation(&picard);
    }

    void test_prepared_symbolic_graded_picard() {
        GradedTaylorPicardIntegrator graded_picard(StepMaximumError(1e-8), Order(4u));
        graded_picard.set_maximum_error_refinement_iterations(1u);
        check_prepared_symbolic_equation(&graded_picard);
    }

    void test_prepared_symbolic_posterior() {
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_symbolic_equation(&posterior);
    }

    void test_prepared_symbolic_exponential() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_symbolic_equation(&exponential);
    }

    //! \brief The production compression offer must preserve inherited generators.
    void test_prepared_symbolic_exponential_compression() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY,
            0u, true);
        check_prepared_symbolic_equation(&exponential);
    }

    //! \brief Localize the two-dimensional constant-drift proof without a carried composition.
    //! \details The native posterior and exponential methods must be tested separately
    //! from the new symbolic path. Reuse exactly its domain, field and configuration.
    void check_prepared_symbolic_native_stages(IntegratorBase& solver) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)),
            SymbolicRemainderPolicy(32u));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1, y - y + 1});
        const StepSizeType start(0.5_x), h(0.125_x);
        const ValidatedVectorMultivariateFunctionPatch observation(initial.materialize());
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), suggest(h), start));
        const PreparedNumericalStep prepared(fixed, chart, std::nullopt, observation, nullptr, nullptr, &initial);
        // Keep the diagnostic stages separate. A failed native proof is not
        // evidence of an allocation problem; it must never be assembled.
        const auto probe = [&](const FixedNumericalRequest& numerical, bool symbolic) {
            auto producer = NumericalProducerTestAccess::producer(solver);
            ARIADNE_TESTING_REQUIRE(producer != nullptr);
            const auto stage = [&](const char* message, auto operation) {
                try {
                    return operation();
                } catch (const std::bad_alloc&) {
                    throw std::runtime_error(message);
                }
            };
            const auto candidate = stage(symbolic
                ? "Allocation failure in symbolic native Generate"
                : "Allocation failure in ordinary native Generate",
                [&]() { return producer->generate(numerical, 0u, std::nullopt); });
            ARIADNE_TESTING_REQUIRE(candidate != nullptr);
            const auto domain = candidate->splitting_map().domain();
            const auto proof = stage(symbolic
                ? "Allocation failure in symbolic native Certify"
                : "Allocation failure in ordinary native Certify",
                [&]() { return producer->certify(*candidate, domain); });
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            // Symbolic composition occurs only at assembly. The certificate
            // must preserve the absence of an interval carried envelope.
            ARIADNE_TESTING_EXPECT_EQUAL(proof->carried_errors.has_value(), !symbolic);
            ARIADNE_TESTING_REQUIRE(native_parameter_proof_status(proof, producer->maximum_error(),
                producer->strict_maximum_error()) == NativeParameterProofStatus::Certified);
            const auto maps = stage(symbolic
                ? "Allocation failure in symbolic native Assemble"
                : "Allocation failure in ordinary native Assemble",
                [&]() { return producer->assemble(*candidate, NumericalCovering{{domain, *proof}}); });
            ARIADNE_TESTING_EXPECT_EQUAL(maps.endpoint.domain(), domain);
            ARIADNE_TESTING_EXPECT_EQUAL(static_cast<bool>(maps.symbolic), symbolic);
            const Vector<NativeParameterTestDPBounds> sample(2u, NativeParameterTestDPBounds(0u, dp));
            const auto value = maps.endpoint(sample);
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp), value[i]));
                if (symbolic) {
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) - NativeParameterTestDPBounds(radius), value[i]));
                    ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) + NativeParameterTestDPBounds(radius), value[i]));
                }
            }
        };
        probe(FixedNumericalRequest(fixed), false);
        probe(prepared.fixed(fixed), true);
    }

    void test_prepared_symbolic_posterior_native_stages() {
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_symbolic_native_stages(posterior);
    }

    void test_prepared_symbolic_exponential_native_stages() {
        ExponentialSeriesIntegrator exponential(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_symbolic_native_stages(exponential);
    }

    //! \brief Exercise the common affine transaction through public MP dispatch.
    //! \brief Public native affine symbolic dispatch, both endpoint policies.
    //! \brief Prescribed native symbolic tubes remain hard constraints after composition.
    void check_mp_public_symbolic_prescribed_tube(const IntegratorBase& prototype) {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const State initial(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            const auto request = ValidatedIntegrationRequest(field, initial, suggest(h), start);
            const Vector<B> wide{B(-1, 1, precision), B(-1, 1, precision)};
            const auto bounded = request.with_native_mp_bounding_box(wide);
            ARIADNE_TESTING_PROVE(!bounded.step_size_is_maximum());
            ARIADNE_TESTING_PROVE(bounded.has_state_bound_constraint());
            ARIADNE_TESTING_REQUIRE(bounded.native_symbolic_initial_mapping<FloatMP>() != nullptr);
            const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, request.with_native_mp_bounding_box(
                Vector<B>{B(-1, 1, other), B(-1, 1, other)}));
            const Vector<B> excludes_initial{B(zero), B(-1, 1, precision)};
            // The first row admits all initial values but cannot contain
            // the exact endpoint of the positive constant derivative.
            const Vector<B> excludes_future{B(-0.15625_x, 0.15625_x, precision),
                                            B(-1, 1, precision)};
            const FloatMP limit(0.0009765625_x, precision);
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            solver->set_remainder_policy(policy);
            for (const bool affine : {false, true}) {
                if (affine)
                    solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.0009765625));
                else
                    solver->clear_affine_preconditioning();
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(bounded));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(request.with_native_mp_bounding_box(excludes_initial), limit));
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver->step_native(request.with_native_mp_bounding_box(excludes_future), limit));
                const auto first = solver->step_native(bounded, limit);
                const auto continuation = ValidatedIntegrationRequest(field, first, suggest(h));
                // The exact maximum at the second endpoint is 7/32.
                // This hard physical bound contains the entire first endpoint,
                // but excludes that future value by a native dyadic increment.
                const Dyadic delta(FloatMP(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision));
                const Vector<B> excludes_second{B(Dyadic(-1), Dyadic(0.21875_x)-delta, precision),
                                                B(-1, 1, precision)};
                const auto* original = first.evolve_model().raw_pointer();
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                    solver->step_native(continuation.with_native_mp_bounding_box(excludes_second), limit));
                ARIADNE_TESTING_PROVE(first.evolve_model().raw_pointer() == original);
                const auto second = solver->step_native(continuation.with_native_mp_bounding_box(wide), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                for (const auto* result : {&first, &second}) {
                    ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                    const auto* flow = result->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->evolve_model().domain(), chart);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(refines(cast_singleton(result->native_reach<FloatMP>()[i]), wide[i]));
                        ARIADNE_TESTING_PROVE(refines(cast_singleton(result->native_evolve<FloatMP>()[i]), wide[i]));
                    }
                    const B elapsed(result->final_time()-start, precision);
                    for (const B& sample : {B(-0.125_x, precision), B(0.125_x, precision)}) {
                        const auto value = result->evolve_model()(Vector<B>{sample, sample});
                        for (const B& sign : {B(-1, precision), B(1u, precision)}) {
                            const B physical = sample + sign * B(radius);
                            ARIADNE_TESTING_PROVE(refines(physical + elapsed, value[0u]));
                            ARIADNE_TESTING_PROVE(refines(physical, value[1u]));
                        }
                    }
                }
            }
        }
    }

    //! \brief Check caller-imposed symbolic state tubes across all seven equation methods.
    void test_mp_public_symbolic_prescribed_tube() {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_public_symbolic_prescribed_tube(ordinary);
        check_mp_public_symbolic_prescribed_tube(graded);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_public_symbolic_prescribed_tube(prototype);
        });
    }

    void test_mp_picard_prepared_symbolic_producer() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u]-x[0u]+1, x[1u]-x[1u]+1});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(16u));
            const ValidatedVectorMultivariateFunctionPatch observation(initial.materialize());
            const auto domain = native_symbolic_flow_domain(initial);
            const auto fixed = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, domain, suggest(duration), start));
            const PreparedNumericalStep prepared(fixed, chart, std::nullopt, observation,
                nullptr, nullptr, &initial);
            ARIADNE_TESTING_REQUIRE(prepared.native_symbolic_state<FloatMP>() != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(prepared.native_symbolic_state<FloatMP>()->precision(), precision);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, prepared.symbolic_state());
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0x1p-10_x, precision);
            for (const IntegratorBase* solver : {static_cast<const IntegratorBase*>(&ordinary),
                                                static_cast<const IntegratorBase*>(&graded)}) {
                SizeType completions = 0u;
                const auto result = NumericalProducerTestAccess::accept_mp_prepared(*solver, prepared, limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>& evidence) {
                        ++completions;
                        ARIADNE_TESTING_PROVE(tentative.has_symbolic_continuation());
                        ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.precision(), precision);
                        ARIADNE_TESTING_PROVE(evidence.symbolic_native_time_index.has_value());
                        ARIADNE_TESTING_PROVE(!evidence.interval_composition);
                        return true;
                    });
                ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                const auto* flow = result.native_symbolic_continuation<FloatMP>();
                ARIADNE_TESTING_REQUIRE(flow != nullptr);
                const auto check = [&](const State& branch, const StepSizeType& elapsed) {
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                    const Vector<B> sample(2u, B(zero));
                    const B exact(elapsed, precision);
                    const auto value = branch(sample);
                    for (SizeType i = 0u; i != 2u; ++i) {
                        ARIADNE_TESTING_PROVE(refines(exact - B(radius), value[i]));
                        ARIADNE_TESTING_PROVE(refines(exact + B(radius), value[i]));
                    }
                    const Vector<FloatMP> difference{one, -one};
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < radius);
                };
                check(flow->reach_section(start + hlf(duration)), hlf(duration));
                check(flow->evolve_model(), duration);
            }
        }
    }

    //! \brief Exercise the ordinary native Picard producer transaction.
    //! \brief Public native symbolic dispatch shares the qualified producer transaction.
    void test_mp_public_symbolic_picard() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), duration(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]+1});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            ordinary.set_function_factory(factory);
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(2u));
            graded.set_function_factory(factory);
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0x1p-10_x, precision);
            const ValidatedIntegrationRequest request(field, initial, suggest(duration), start);
            for (IntegratorBase* solver : {static_cast<IntegratorBase*>(&ordinary),
                                          static_cast<IntegratorBase*>(&graded)}) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_remainder_policy(policy);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step(request));
                const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(request, FloatMP(0x1p-10_x, other)));
                const auto first = solver->step_native(request, limit);
                const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(duration)), limit);
                ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                for (const auto* step : {&first, &second}) {
                    ARIADNE_TESTING_PROVE(step->time_step() > StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(step->time_step() <= duration);
                    ARIADNE_TESTING_REQUIRE(step->parameter_partition().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(step->parameter_partition()->domain(), chart);
                    const auto* flow = step->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    const auto check = [&](const State& branch, const StepSizeType& instant) {
                        ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                        const B elapsed(instant - start, precision);
                        const auto value = branch(Vector<B>(2u, B(zero)));
                        for (SizeType i = 0u; i != 2u; ++i) {
                            ARIADNE_TESTING_PROVE(refines(elapsed - B(radius), value[i]));
                            ARIADNE_TESTING_PROVE(refines(elapsed + B(radius), value[i]));
                        }
                        ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one, -one}).raw() < radius);
                    };
                    const auto midpoint = step->initial_time() + hlf(step->time_step());
                    check(flow->reach_section(midpoint), midpoint);
                    check(flow->evolve_model(), step->final_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(step->native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                }
                const auto fresh = solver->step_native(ValidatedIntegrationRequest(field, chart,
                    suggest(duration), start), limit);
                ARIADNE_TESTING_REQUIRE(fresh.native_symbolic_continuation<FloatMP>() != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(fresh.evolve_model().domain(), chart);
            }
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    // Each CTest invocation registers a complete one-case suite, rather
    // than treating a filtered (partial) Testing run as a full success.
    std::string selected;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && std::string_view(argv[1]) == "--case") {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << "--case requires an exact symbolic-continuation test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_symbolic_continuation"
        : "test_symbolic_continuation." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define SYMBOLIC_CONTINUATION_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestSymbolicContinuation, method);    \
        ++registered;                                                            \
    }
#include "symbolic_continuation_cases.inc"
#undef SYMBOLIC_CONTINUATION_CASE
    if (registered == 0u) {
        std::cerr << "Unknown symbolic-continuation test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
