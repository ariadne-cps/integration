/***************************************************************************
 *            test_bounder.cpp
 *
 *  Copyright  2018-20  Luca Geretti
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

/** @file tests/test_bounder.cpp
 *  @brief Test bounder behavior.
 */

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "../src/affine_step_profile.hpp"
#include "function/formula.hpp"
#include "function/taylor_model.hpp"
#include "integration/bounder.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;
using namespace std;

class TestBounder : public Ariadne::Testing::ContextFixture {
  private:
    std::unique_ptr<BounderInterface> bounder_ptr;
    EffectiveScalarMultivariateFunction x, y;

  public:
    unsigned _saved_verbosity;

  public:
    TestBounder(Ariadne::Testing::Context& context, const BounderInterface& b, unsigned verbosity)
        : ContextFixture(context), bounder_ptr(b.clone()),
          _saved_verbosity(Logger::instance().configuration().verbosity()) {
        Logger::instance().configuration().set_verbosity(verbosity);
        x = EffectiveScalarMultivariateFunction::coordinate(2, 0);
        y = EffectiveScalarMultivariateFunction::coordinate(2, 1);
    }

    ~TestBounder() { Logger::instance().configuration().set_verbosity(_saved_verbosity); }

    Void test_print_name() {
        ARIADNE_TESTING_NOTE(*bounder_ptr);
    }

    Void test_D_mismatch() {
        EffectiveVectorMultivariateFunction f = {x, -y};
        ExactBoxType D = {ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType hsug(0.25_x);

        ARIADNE_TESTING_EXPECT_EXCEPTION(bounder_ptr->compute(f, D, suggest(hsug)));
    }

    Void test_DA_mismatch() {
        EffectiveVectorMultivariateFunction f = {x, -y};
        ExactBoxType D = {ExactIntervalType(-0.25_x, 0.25_x), ExactIntervalType(-0.25_x, 0.25_x)};
        ExactBoxType A = {ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType hsug(0.25_x);

        ARIADNE_TESTING_EXPECT_EXCEPTION(bounder_ptr->compute(f, D, A, suggest(hsug)));
    }

    Void test_suggested_step_acceptable() {
        EffectiveVectorMultivariateFunction f = {x, -y};
        ExactBoxType dom = {ExactIntervalType(-0.25_x, 0.25_x), ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType hsug(0.25_x);

        StepSizeType h;
        UpperBoxType B;
        std::tie(h, B) = bounder_ptr->compute(f, dom, suggest(hsug));

        ARIADNE_TESTING_NOTE(h);
        ARIADNE_TESTING_NOTE(B);
        ARIADNE_TESTING_EXPECT_EQUAL(h, hsug);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(B)));
    }

    Void test_suggested_step_not_acceptable() {
        EffectiveVectorMultivariateFunction f = {x, -y};
        ExactBoxType dom = {ExactIntervalType(-0.25_x, 0.25_x), ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType hsug(1.0_x);

        StepSizeType h;
        UpperBoxType B;
        std::tie(h, B) = bounder_ptr->compute(f, dom, suggest(hsug));

        ARIADNE_TESTING_NOTE(h);
        ARIADNE_TESTING_NOTE(B);
        ARIADNE_TESTING_EXPECT_LESS(h, hsug);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(B)));
    }

    Void test_unbounded() {
        EffectiveVectorMultivariateFunction f = {pow(x, 3), -pow(y, 5)};
        ExactBoxType dom = {ExactIntervalType(-20.0_x, 20.0_x), ExactIntervalType(-20.0_x, 20.0_x)};
        StepSizeType hsug(10.0_x);

        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, bounder_ptr->compute(f, dom, suggest(hsug)));
    }

    Void test_overflowing_vector_field() {
        // The binary endpoints 2^500 are exactly representable on every
        // supported platform. The Jacobian (3*2^1000) is finite, while the
        // cubic field (2^1500) overflows double-precision bounds. No enclosure
        // can be found above the bounder's minimum admissible step.
        EffectiveVectorMultivariateFunction f = {pow(x, 3), -y};
        ExactBoxType dom = {
            {-0x1p500_x, 0x1p500_x},
            {    -1.0_x,     1.0_x}
        };
        StepSizeType step(0.125_x);
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, bounder_ptr->compute(f, dom, suggest(step)));
    }

    Void test_time_invariant_with_parameter() {
        EffectiveScalarMultivariateFunction x0 = EffectiveScalarMultivariateFunction::coordinate(3, 0);
        EffectiveScalarMultivariateFunction x1 = EffectiveScalarMultivariateFunction::coordinate(3, 1);
        EffectiveScalarMultivariateFunction a0 = EffectiveScalarMultivariateFunction::coordinate(3, 2);

        EffectiveVectorMultivariateFunction f = {x0 + a0, -x1};
        ExactBoxType D = {ExactIntervalType(-0.25_x, 0.25_x), ExactIntervalType(-0.25_x, 0.25_x)};
        ExactBoxType A = {ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType td(1.0_x);
        StepSizeType hsug(1.0_x);

        StepSizeType h;
        UpperBoxType B;

        std::tie(h, B) = bounder_ptr->compute(f, D, A, suggest(hsug));

        ARIADNE_TESTING_EXPECT_LESS_EQUAL(h, hsug);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(B)));
    }

    Void test_time_variant_without_parameter() {
        EffectiveScalarMultivariateFunction x0 = EffectiveScalarMultivariateFunction::coordinate(3, 0);
        EffectiveScalarMultivariateFunction x1 = EffectiveScalarMultivariateFunction::coordinate(3, 1);
        EffectiveScalarMultivariateFunction t = EffectiveScalarMultivariateFunction::coordinate(3, 2);

        EffectiveVectorMultivariateFunction f = {x0, -x1 + 2 * t};
        ExactBoxType D = {ExactIntervalType(-0.25_x, 0.25_x), ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType td(1.0_x);
        StepSizeType hsug(1.0_x);

        StepSizeType h;
        UpperBoxType B;

        std::tie(h, B) = bounder_ptr->compute(f, D, td, suggest(hsug));

        ARIADNE_TESTING_EXPECT_LESS_EQUAL(h, hsug);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(B)));
    }

    Void test_time_variant_with_parameter() {
        EffectiveScalarMultivariateFunction x0 = EffectiveScalarMultivariateFunction::coordinate(4, 0);
        EffectiveScalarMultivariateFunction x1 = EffectiveScalarMultivariateFunction::coordinate(4, 1);
        EffectiveScalarMultivariateFunction t = EffectiveScalarMultivariateFunction::coordinate(4, 2);
        EffectiveScalarMultivariateFunction a0 = EffectiveScalarMultivariateFunction::coordinate(4, 3);

        EffectiveVectorMultivariateFunction f = {x0 + a0, -x1 + 2 * t};
        ExactBoxType D = {ExactIntervalType(-0.25_x, 0.25_x), ExactIntervalType(-0.25_x, 0.25_x)};
        ExactBoxType A = {ExactIntervalType(-0.25_x, 0.25_x)};
        StepSizeType td(1.0_x);
        StepSizeType hsug(1.0_x);

        StepSizeType h;
        UpperBoxType B;

        std::tie(h, B) = bounder_ptr->compute(f, D, td, A, suggest(hsug));

        ARIADNE_TESTING_EXPECT_LESS_EQUAL(h, hsug);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(B)));
    }

    Void test_handle_forwarding() {
        BounderHandle original{EulerBounder()};
        BounderHandle assigned{EulerBounder()};
        assigned = original;
        const BounderHandle& self = assigned;
        assigned = self;
        std::unique_ptr<BounderHandle> cloned(assigned.clone());
        std::ostringstream printed;
        cloned->_write(printed);
        ARIADNE_TESTING_EXPECT_EQUAL(printed.str(), "EulerBounder");
        const BounderInterface& as_interface = original;
        std::ostringstream via_interface;
        as_interface._write(via_interface);
        ARIADNE_TESTING_EXPECT_EQUAL(via_interface.str(), "EulerBounder");

        ExactBoxType D = {
            {0.0_x, 0.0_x}
        };
        ExactBoxType A = {
            {0.0_x, 0.25_x}
        };
        StepSizeType step(0.125_x);
        Suggestion<StepSizeType> suggestion = suggest(step);
        static_cast<StepSizeType&>(suggestion) = step;
        ARIADNE_TESTING_EXPECT_EQUAL(static_cast<const StepSizeType&>(suggestion), step);
        auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        auto xp = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        auto p = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        auto xt = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        auto t = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        auto xtp = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        auto tp = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        auto ap = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);

        // Both logging configurations must preserve the computed enclosure.
        auto previous_verbosity = Logger::instance().configuration().verbosity();
        for (unsigned verbosity: {0u, 3u}) {
            Logger::instance().configuration().set_verbosity(verbosity);
            auto autonomous = cloned->compute(EffectiveVectorMultivariateFunction({x0}), D, suggestion);
            auto parametric = cloned->compute(EffectiveVectorMultivariateFunction({xp + p}), D, A, suggestion);
            auto timed = cloned->compute(EffectiveVectorMultivariateFunction({xt + t}), D, step, suggestion);
            auto full = cloned->compute(EffectiveVectorMultivariateFunction({xtp + tp + ap}), D, step, A, suggestion);
            for (const auto& computed: {autonomous, parametric, timed, full}) {
                ARIADNE_TESTING_EXPECT_LESS_EQUAL(computed.first, step);
                ARIADNE_TESTING_PROVE(definitely(is_bounded(computed.second)));
                ARIADNE_TESTING_EXPECT_EQUAL(computed.second.dimension(), 1u);
                ARIADNE_TESTING_PROVE(refines(UpperBoxType(D), computed.second));
            }
        }
        Logger::instance().configuration().set_verbosity(previous_verbosity);
    }

    //! \brief Fixed native proof retains sub-binary64 offsets in both inputs.
    Void test_fixed_native_mp() {
        EulerBounder bounder;
        const StepSizeType start(0.25_x), duration(0.125_x);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{parameter});
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const FloatMP offset(precision.bits() == 53u ? 0x1p-40_x :
                                 precision.bits() == 128u ? 0x1p-80_x : 0x1p-160_x, precision);
            const auto initial = B(FloatMP(1u, precision)) + B(offset);
            const auto value = B(FloatMP(1u, precision)) + B(offset);
            const Vector<B> states{initial}, parameters{value};
            const auto proof = bounder.try_compute_fixed_mp(field, states, start, parameters, true, duration, precision);
            ARIADNE_TESTING_REQUIRE(proof.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(proof->size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL((*proof)[0u].lower_raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL((*proof)[0u].upper_raw().precision(), precision);
            const B expected = initial + B(Dyadic(0u), Dyadic(duration), precision) * value;
            ARIADNE_TESTING_PROVE(refines(expected, (*proof)[0u]));
            // Constant velocity makes the first-order image exact here:
            // a DP round trip would widen the interval at MP128/256.
            ARIADNE_TESTING_PROVE(refines((*proof)[0u], expected));
            const MultiplePrecision wrong(precision.bits() == 53u ? 128_bits : 53_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                bounder.try_compute_fixed_mp(field, states, start, parameters, true, duration, wrong));
            const auto rejected = bounder.try_compute_fixed_mp(field, states, start, parameters, true, StepSizeType(1u), precision);
            ARIADNE_TESTING_PROVE(!rejected.has_value());
        }
    }

    //! \brief Padding is proposal data only; refine the actual initial rectangle.
    Void test_fixed_euler_unpadded_refinement() {
        EulerBounder bounder;
        const StepSizeType start(0.25_x), duration(0.125_x);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{parameter});
        const ExactBoxType states{{1, 2}}, parameters{{1, 1}};
        const UpperBoxType expected{{1, 2.125_x}};
        const auto proof = bounder.try_compute_fixed(field, states, start, parameters, true, duration);
        ARIADNE_TESTING_REQUIRE(proof.has_value());
        ARIADNE_TESTING_PROVE(refines(expected, *proof));
        ARIADNE_TESTING_PROVE(refines(*proof, expected));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const Vector<B> initial{B(Dyadic(1u), Dyadic(2u), precision)};
            const Vector<B> values{B(1u, precision)};
            const auto native = bounder.try_compute_fixed_mp(field, initial, start, values, true, duration, precision);
            ARIADNE_TESTING_REQUIRE(native.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(native->size(), 1u);
            const B exact(Dyadic(1u), Dyadic(2.125_x), precision);
            ARIADNE_TESTING_PROVE(refines(exact, (*native)[0u]));
            ARIADNE_TESTING_PROVE(refines((*native)[0u], exact));
            ARIADNE_TESTING_EXPECT_EQUAL((*native)[0u].lower_raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL((*native)[0u].upper_raw().precision(), precision);
        }
    }

    //! \brief Fixed and adaptive Euler use the same directed Lipschitz cap.
    Void test_native_lipschitz_cap() {
        EulerBounder bounder;
        const StepSizeType start(0.25_x), h(0.25_x), too_long(0.5_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + p});
        const ExactBoxType states{{1, 2}}, parameters{{1, 1}};
        ARIADNE_TESTING_PROVE(bounder.try_compute_fixed(field, states, start, parameters, true, h).has_value());
        ARIADNE_TESTING_PROVE(!bounder.try_compute_fixed(field, states, start, parameters, true, too_long).has_value());
        const auto adaptive = bounder.compute(field, states, start, parameters, suggest(too_long));
        ARIADNE_TESTING_EXPECT_EQUAL(adaptive.first, h);

        // Isolate the zero Jacobian duration cap from interval dependency
        // in the subsequent Euler inclusion proof. A literal constant has
        // exact range [1,1], unlike the unsimplified expression x-x+1.
        const auto one = EffectiveScalarMultivariateFunction::constant(1u, 1);
        const ValidatedVectorMultivariateFunction constant(EffectiveVectorMultivariateFunction{one});
        const auto constant_proof = bounder.try_compute_fixed(constant, states, start,
            ExactBoxType(0u), false, too_long);
        ARIADNE_TESTING_REQUIRE(constant_proof.has_value());
        const UpperBoxType exact_constant_tube{{1, 2.5_x}};
        ARIADNE_TESTING_PROVE(refines(exact_constant_tube, *constant_proof));
        ARIADNE_TESTING_PROVE(refines(*constant_proof, exact_constant_tube));

        // Preserve the dependent expression at a duration for which the
        // interval Euler operator can certify a finite rectangle. A zero
        // analytic Jacobian does not imply exact interval evaluation.
        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction dependent(EffectiveVectorMultivariateFunction{x0-x0+1});
        const StepSizeType dependency_duration(0.125_x);
        const auto dependency_proof = bounder.try_compute_fixed(dependent, states, start,
            ExactBoxType(0u), false, dependency_duration);
        ARIADNE_TESTING_REQUIRE(dependency_proof.has_value());
        ARIADNE_TESTING_PROVE(refines(UpperBoxType(ExactBoxType{{1, 2.125_x}}), *dependency_proof));
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const Vector<B> initial{B(Dyadic(1u), Dyadic(2u), precision)};
            const Vector<B> values{B(1u, precision)};
            const Vector<B> no_parameters(0u, precision);
            ARIADNE_TESTING_PROVE(bounder.try_compute_fixed_mp(field, initial, start, values, true, h, precision).has_value());
            ARIADNE_TESTING_PROVE(!bounder.try_compute_fixed_mp(field, initial, start, values, true, too_long, precision).has_value());
            const auto native_constant = bounder.try_compute_fixed_mp(constant, initial, start,
                no_parameters, false, too_long, precision);
            ARIADNE_TESTING_REQUIRE(native_constant.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(native_constant->size(), 1u);
            const B exact_constant(Dyadic(1u), Dyadic(2.5_x), precision);
            ARIADNE_TESTING_PROVE(refines(exact_constant, (*native_constant)[0u]));
            ARIADNE_TESTING_PROVE(refines((*native_constant)[0u], exact_constant));
            const auto native_dependency = bounder.try_compute_fixed_mp(dependent, initial, start,
                no_parameters, false, dependency_duration, precision);
            ARIADNE_TESTING_REQUIRE(native_dependency.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(native_dependency->size(), 1u);
            ARIADNE_TESTING_PROVE(refines(B(Dyadic(1u), Dyadic(2.125_x), precision),
                (*native_dependency)[0u]));

            // For x'=p^2/2 the complete Jacobian norm is p on p>0.
            // At h=1/2, p=1 is admissible and p=1+epsilon is not.
            // MP128/256 offsets deliberately disappear in binary64.
            const ValidatedVectorMultivariateFunction quadratic(EffectiveVectorMultivariateFunction{sqr(p)/2});
            const FloatMP epsilon(precision.bits() == 53u ? 0x1p-40_x :
                                  precision.bits() == 128u ? 0x1p-80_x : 0x1p-160_x, precision);
            const Vector<B> shifted{B(1u, precision) + B(epsilon)};
            ARIADNE_TESTING_PROVE(bounder.try_compute_fixed_mp(quadratic, initial, start, values, true, too_long, precision).has_value());
            ARIADNE_TESTING_PROVE(!bounder.try_compute_fixed_mp(quadratic, initial, start, shifted, true, too_long, precision).has_value());
        }
    }

    //! \brief Adaptive retries preserve dyadic offsets below a binary64 ulp.
    Void test_exact_adaptive_euler_duration() {
        EulerBounder bounder;
        const StepSizeType start(0u);
        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        // Analytically constant, but interval evaluation of this dependent
        // expression requires contraction retries at the initial duration.
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x0-x0+1});
        const ExactBoxType states{{1, 2}}, parameters(0u);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));
        for (const StepSizeType& cap : {StepSizeType(0.5_x) - delta, StepSizeType(0.5_x) + delta}) {
            ARIADNE_TESTING_PROVE(!bounder.try_compute_fixed(field, states, start, parameters, false, cap).has_value());
            // Determine the first certifiable duration with independent
            // fixed-duration calls on the historical exact retry ladder:
            // 3h/4, h/2, 3h/8, h/4, ...
            auto expected = cap;
            StepSizeType previous = cap * 1.5_dy;
            std::optional<UpperBoxType> fixed;
            for (SizeType retry = 0u; retry != 8u; ++retry) {
                const StepSizeType next = hlf(previous);
                previous = expected;
                expected = next;
                fixed = bounder.try_compute_fixed(field, states, start, parameters, false, expected);
                if (fixed) break;
            }
            ARIADNE_TESTING_REQUIRE(fixed.has_value());
            // The chosen duration is not exactly representable in binary64.
            ARIADNE_TESTING_PROVE(expected != StepSizeType(expected.get_d()));
            const auto adaptive = bounder.compute(field, states, parameters, suggest(cap));
            ARIADNE_TESTING_EXPECT_EQUAL(adaptive.first, expected);
            ARIADNE_TESTING_PROVE(refines(*fixed, adaptive.second));
            ARIADNE_TESTING_PROVE(refines(adaptive.second, *fixed));
            // The analytic solution is x(t)=x(0)+t; verify containment of
            // the entire tube with directed endpoint embedding.
            const FloatDPBounds initial(Dyadic(1u), Dyadic(2u) + expected, dp);
            ARIADNE_TESTING_PROVE(refines(UpperBoxType{UpperIntervalType(initial.lower(), initial.upper())},
                adaptive.second));
        }
    }

    //! \brief Native adaptive Euler preserves its MP cap and rectangle.
    Void test_adaptive_native_mp() {
        const EulerBounder bounder;
        const BounderHandle handle(bounder);
        const StepSizeType start(0u), cap(0.5_x);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(p)/2});
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const B state(Dyadic(1u), Dyadic(2u), precision);
            const B parameter = B(1u, precision) + B(precision.bits() == 53u ? 0x1p-40_x : 0x1p-80_x, precision);
            const Vector<B> states{state}, parameters{parameter};
            const FloatMP limit(0.5_x, precision);
            const auto expected = StepSizeType(Dyadic(div(FloatMP::ROUND_DOWNWARD, limit, parameter.upper_raw())));
            ARIADNE_TESTING_PROVE(expected < cap);
            ARIADNE_TESTING_PROVE(!bounder.try_compute_fixed_mp(field, states, start, parameters, false, cap, precision).has_value());
            const auto fixed = bounder.try_compute_fixed_mp(field, states, start, parameters, false, expected, precision);
            ARIADNE_TESTING_REQUIRE(fixed.has_value());
            const auto adaptive = handle.compute_mp(field, states, start, parameters, false, suggest(cap), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(adaptive.first, expected);
            ARIADNE_TESTING_REQUIRE(adaptive.second.size() == 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(adaptive.second[0u].lower_raw().precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(adaptive.second[0u].upper_raw().precision(), precision);
            ARIADNE_TESTING_PROVE(refines((*fixed)[0u], adaptive.second[0u]));
            ARIADNE_TESTING_PROVE(refines(adaptive.second[0u], (*fixed)[0u]));
            const B elapsed(Dyadic(0u), Dyadic(expected), precision);
            ARIADNE_TESTING_PROVE(refines(state + elapsed * sqr(parameter)/2, adaptive.second[0u]));
            const MultiplePrecision other(precision.bits() == 128u ? 256_bits : 128_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                handle.compute_mp(field, states, start, parameters, false, suggest(cap), other));
        }
    }

    //! \brief The common Euler kernel counts work without changing certificates.
    Void test_euler_kernel_profile() {
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::AffineStepProfile;
        using IntegrationDetail::ScopedAffineStepProfile;
        const EulerBounder bounder;
        const StepSizeType start(0u), duration(0.125_x);
        const auto velocity = EffectiveScalarMultivariateFunction::constant(1u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{velocity});
        const ExactBoxType states{{1, 2}}, parameters(0u);
        const auto count = [](const AffineStepProfile& profile, AffineProfileEvent kind) {
            return profile.events[static_cast<std::size_t>(kind)];
        };
        // One initial formula, one inclusion check, four refinement attempts.
        const auto check = [&](const AffineStepProfile& profile) {
            ARIADNE_TESTING_EXPECT_EQUAL(count(profile, AffineProfileEvent::EulerFieldEvaluations), 6u);
            ARIADNE_TESTING_EXPECT_EQUAL(count(profile, AffineProfileEvent::EulerExpansionAttempts), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(count(profile, AffineProfileEvent::EulerRefinementAttempts), 4u);
        };
        AffineStepProfile dp_profile;
        const auto ordinary = bounder.try_compute_fixed(field, states, start, parameters, false, duration);
        const auto measured = [&] {
            const ScopedAffineStepProfile scope(&dp_profile);
            return bounder.try_compute_fixed(field, states, start, parameters, false, duration);
        }();
        ARIADNE_TESTING_REQUIRE(ordinary.has_value() && measured.has_value());
        ARIADNE_TESTING_PROVE(refines(*ordinary, *measured));
        ARIADNE_TESTING_PROVE(refines(*measured, *ordinary));
        check(dp_profile);
        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const Vector<B> native_states{B(Dyadic(1u), Dyadic(2u), precision)};
            const Vector<B> native_parameters(0u, precision);
            AffineStepProfile mp_profile;
            const auto native = [&] {
                const ScopedAffineStepProfile scope(&mp_profile);
                return bounder.compute_mp(field, native_states, start, native_parameters,
                    false, suggest(duration), precision);
            }();
            ARIADNE_TESTING_EXPECT_EQUAL(native.first, duration);
            check(mp_profile);
            const auto fixed = bounder.try_compute_fixed_mp(field, native_states, start,
                native_parameters, false, duration, precision);
            ARIADNE_TESTING_REQUIRE(fixed.has_value());
            ARIADNE_TESTING_PROVE(refines((*fixed)[0u], native.second[0u]));
            ARIADNE_TESTING_PROVE(refines(native.second[0u], (*fixed)[0u]));
        }
        const auto coordinate = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction dependent(EffectiveVectorMultivariateFunction{coordinate-coordinate+1});
        AffineStepProfile rejected_profile;
        const auto rejected = [&] {
            const ScopedAffineStepProfile scope(&rejected_profile);
            return bounder.try_compute_fixed(dependent, states, start, parameters, false, StepSizeType(0.5_x));
        }();
        ARIADNE_TESTING_PROVE(!rejected.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(count(rejected_profile, AffineProfileEvent::EulerFixedContractionRejected), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(rejected_profile, AffineProfileEvent::EulerFieldEvaluations), 9u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(rejected_profile, AffineProfileEvent::EulerExpansionAttempts), 4u);
        ARIADNE_TESTING_EXPECT_EQUAL(count(rejected_profile, AffineProfileEvent::EulerRefinementAttempts), 0u);
    }

    //! \brief Retry floors distinguish exact durations even below a DP ulp.
    Void test_exact_euler_retry_floor() {
        const EulerBounder baseline;
        const StepSizeType start(0u), cap(0.5_x);
        const auto x0 = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x0-x0+1});
        const ExactBoxType states{{1, 2}}, parameters(0u);
        const Dyadic tolerance(0.5_x);
        const Dyadic delta(FloatMP(0x1p-80_x, MultiplePrecision(128_bits)));

        const auto first = baseline.compute(field, states, parameters, suggest(cap));
        ARIADNE_TESTING_REQUIRE(first.first < cap);
        const auto below = EulerBounder::with_exact_configuration(tolerance, first.first - delta);
        const auto equal = EulerBounder::with_exact_configuration(tolerance, first.first);
        const auto above = EulerBounder::with_exact_configuration(tolerance, first.first + delta);
        std::unique_ptr<BounderInterface> cloned(above.clone());
        ARIADNE_TESTING_EXPECT_EQUAL(below.compute(field, states, parameters, suggest(cap)).first, first.first);
        ARIADNE_TESTING_EXPECT_EQUAL(equal.compute(field, states, parameters, suggest(cap)).first, first.first);
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
            cloned->compute(field, states, parameters, suggest(cap)));
        // A fixed proof and a successful initial proposal do not consume
        // a retry; the floor is not an absolute prohibition on small steps.
        ARIADNE_TESTING_PROVE(above.try_compute_fixed(field, states, start, parameters, false, first.first).has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(above.compute(field, states, parameters, suggest(first.first)).first, first.first);

        for (const MultiplePrecision precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const Vector<B> native_states{B(Dyadic(1u), Dyadic(2u), precision)};
            const Vector<B> native_parameters(0u, precision);
            const auto native = baseline.compute_mp(field, native_states, start, native_parameters,
                false, suggest(cap), precision);
            ARIADNE_TESTING_REQUIRE(native.first < cap);
            const auto allowed = EulerBounder::with_exact_configuration(tolerance, native.first);
            const auto rejected = EulerBounder::with_exact_configuration(tolerance, native.first + delta);
            const BounderHandle handle(rejected);
            const auto result = allowed.compute_mp(field, native_states, start, native_parameters,
                false, suggest(cap), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(result.first, native.first);
            ARIADNE_TESTING_PROVE(refines(result.second[0u], native.second[0u]));
            ARIADNE_TESTING_PROVE(refines(native.second[0u], result.second[0u]));
            ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException,
                handle.compute_mp(field, native_states, start, native_parameters, false, suggest(cap), precision));
            ARIADNE_TESTING_PROVE(rejected.try_compute_fixed_mp(field, native_states, start, native_parameters,
                false, native.first, precision).has_value());
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            EulerBounder::with_exact_configuration(tolerance, Dyadic(0u)));
    }

    //! \brief Exact configuration offsets must survive MP bounder cloning.
    Void test_exact_lipschitz_configuration() {
        const StepSizeType start(0u), h(0.5_x);
        const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{p});
        for (const MultiplePrecision precision : {MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            using B = FloatMPBounds;
            const FloatMP epsilon(precision.bits() == 128u ? 0x1p-80_x : 0x1p-160_x, precision);
            const Dyadic delta(epsilon);
            const Dyadic below = h - delta, above = h + delta;
            const auto stricter = EulerBounder::with_exact_lipschitz_tolerance(below);
            const auto looser = EulerBounder::with_exact_lipschitz_tolerance(above);
            std::unique_ptr<BounderInterface> strict_clone(stricter.clone());
            std::unique_ptr<BounderInterface> loose_clone(looser.clone());
            const Vector<B> states{B(1u, precision)}, parameters{B(1u, precision)};
            ARIADNE_TESTING_PROVE(!strict_clone->try_compute_fixed_mp(field, states, start, parameters, true, h, precision).has_value());
            ARIADNE_TESTING_PROVE(strict_clone->try_compute_fixed_mp(field, states, start, parameters, true, below, precision).has_value());
            ARIADNE_TESTING_PROVE(loose_clone->try_compute_fixed_mp(field, states, start, parameters, true, above, precision).has_value());
            ARIADNE_TESTING_PROVE(!stricter.try_compute_fixed(field, ExactBoxType{{1,1}}, start,
                ExactBoxType{{1,1}}, true, h).has_value());
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            EulerBounder::with_exact_lipschitz_tolerance(Dyadic(0u)));
    }

    Void test_time_variant_dimension_errors() {
        EulerBounder bounder;
        StepSizeType step(0.125_x);
        ExactBoxType D = {
            {0.0_x, 1.0_x}
        };
        auto x0 = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        EffectiveVectorMultivariateFunction timed = {x0};
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, bounder.compute(timed, ExactBoxType(0u), step, ExactBoxType(0u), suggest(step)));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, bounder.compute(timed, D, step, D, suggest(step)));
    }
};

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_bounder");
    auto bounder_v0 = Ariadne::Testing::fixture_variant<TestBounder>(ariadne_test_suite, "EulerBounder/verbosity=0", [](Ariadne::Testing::Context& ctx) { return TestBounder(ctx, EulerBounder(), 0u); });
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_print_name);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_D_mismatch);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_DA_mismatch);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_suggested_step_acceptable);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_suggested_step_not_acceptable);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_unbounded);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_overflowing_vector_field);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_time_invariant_with_parameter);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_time_variant_without_parameter);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_time_variant_with_parameter);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_handle_forwarding);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_time_variant_dimension_errors);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_fixed_native_mp);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_fixed_euler_unpadded_refinement);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_native_lipschitz_cap);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_exact_lipschitz_configuration);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_exact_adaptive_euler_duration);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_adaptive_native_mp);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_euler_kernel_profile);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v0, test_exact_euler_retry_floor);
    auto bounder_v3 = Ariadne::Testing::fixture_variant<TestBounder>(ariadne_test_suite, "EulerBounder/verbosity=3", [](Ariadne::Testing::Context& ctx) { return TestBounder(ctx, EulerBounder(), 3u); });
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_print_name);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_D_mismatch);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_DA_mismatch);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_suggested_step_acceptable);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_suggested_step_not_acceptable);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_unbounded);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_overflowing_vector_field);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_time_invariant_with_parameter);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_time_variant_without_parameter);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_time_variant_with_parameter);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_handle_forwarding);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_time_variant_dimension_errors);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_fixed_native_mp);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_fixed_euler_unpadded_refinement);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_native_lipschitz_cap);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_exact_lipschitz_configuration);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_exact_adaptive_euler_duration);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_adaptive_native_mp);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_euler_kernel_profile);
    ARIADNE_TESTING_ADD_VARIANT_TEST(bounder_v3, test_exact_euler_retry_floor);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
