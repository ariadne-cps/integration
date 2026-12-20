/***************************************************************************
 *            test_inclusion_integrator.cpp
 *
 *  Copyright  2008-20  Pieter Collins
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

/** @file tests/test_inclusion_integrator.cpp
 *  @brief Test inclusion integrator behavior.
 */

#include <array>
#include <cmath>
#include <memory>
#include <sstream>

#include "function/formula.tpl.hpp"
#include "function/taylor_function.hpp"
#include "integration/inclusion_integrator.hpp"
#include "integration/integrator.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {
class TestInclusionIntegrator : public Ariadne::Testing::ContextFixture {
  private:
    unsigned _saved_verbosity;

  public:
    explicit TestInclusionIntegrator(Ariadne::Testing::Context& context)
        : ContextFixture(context),
          _saved_verbosity(Logger::instance().configuration().verbosity()) {}

  public:
    explicit TestInclusionIntegrator(Ariadne::Testing::Context& context, unsigned verbosity)
        : ContextFixture(context), _saved_verbosity(Logger::instance().configuration().verbosity()) {
        Logger::instance().configuration().set_verbosity(verbosity);
    }
    ~TestInclusionIntegrator() { Logger::instance().configuration().set_verbosity(_saved_verbosity); }

    List<InputApproximation> approximations() {
        return {InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()),
                InputApproximation(AffineApproximation()), InputApproximation(SinusoidalApproximation()),
                InputApproximation(PiecewiseApproximation())};
    }

    //! \brief Type dispatch accepts the stored approximation and rejects the others.
    Void test_approximation_type_dispatch() {
        const InputApproximation zero_input{ZeroApproximation()};
        ARIADNE_TESTING_PROVE(zero_input.handles(ZeroApproximation()));
        ARIADNE_TESTING_PROVE(!zero_input.handles(ConstantApproximation()));
        ARIADNE_TESTING_PROVE(!zero_input.handles(AffineApproximation()));
        const InputApproximation piecewise_input{PiecewiseApproximation()};
        ARIADNE_TESTING_PROVE(piecewise_input.handles(PiecewiseApproximation()));
        ARIADNE_TESTING_PROVE(!piecewise_input.handles(SinusoidalApproximation()));
    }

    Void test_approximation_metadata() {
        auto x = EffectiveFormula::coordinate(0u);
        auto u = EffectiveFormula::coordinate(1u);
        EffectiveVectorMultivariateFunction field = EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{x + u});
        BoxDomainType inputs = {
            {-0.125_x, 0.125_x}
        };
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        InclusionIntegratorFactory factory(base);
        std::unique_ptr<InclusionIntegratorFactory> cloned_factory(factory.clone());
        List<InclusionIntegrator> integrators;
        Nat index = 0u;
        for (const auto& approximation: approximations()) {
            std::unique_ptr<InputApproximationInterface> owned_approximation(approximation.reference().clone());
            ARIADNE_TESTING_EXPECT_EQUAL(owned_approximation->index(), index);
            ARIADNE_TESTING_EXPECT_EQUAL(owned_approximation->is_reach_rigorous(), index < 2u);
            auto integrator = cloned_factory->create(field, inputs, approximation);
            ARIADNE_TESTING_EXPECT_EQUAL(integrator.index(), index);
            ARIADNE_TESTING_EXPECT_EQUAL(integrator.num_params_per_input(), index == 0u ? 0u : (index == 1u ? 1u : 2u));
            ARIADNE_TESTING_EXPECT_EQUAL(integrator.is_reach_rigorous(), index < 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(approximation.is_reach_rigorous(), index < 2u);
            std::ostringstream expected, actual;
            expected << approximation;
            actual << integrator;
            ARIADNE_TESTING_EXPECT_EQUAL(actual.str(), expected.str());
            std::unique_ptr<InclusionIntegrator> cloned(integrator.clone());
            ARIADNE_TESTING_PROVE(*cloned == integrator);
            const InclusionIntegratorInterface& interface = *cloned;
            ARIADNE_TESTING_EXPECT_EQUAL(interface.index(), index);
            integrators.append(integrator);
            ++index;
        }
        for (SizeType i = 0u; i < integrators.size(); ++i) {
            for (SizeType j = 0u; j < integrators.size(); ++j) {
                ARIADNE_TESTING_EXPECT_EQUAL(integrators[i] == integrators[j], i == j);
                ARIADNE_TESTING_EXPECT_EQUAL(integrators[i] < integrators[j], i < j);
            }
        }
        for (auto relation: {InputsRelationKind::AFFINE, InputsRelationKind::SINGULAR,
                             InputsRelationKind::DUAL, InputsRelationKind::ADDITIVE}) {
            std::ostringstream text;
            text << relation;
            ARIADNE_TESTING_PROVE(not text.str().empty());
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, (std::ostringstream{} << static_cast<InputsRelationKind>(99)));
    }

    template<class A>
    Void check_error_processor(const EffectiveVectorMultivariateFunction& f, const BoxDomainType& inputs) {
        ApproximationErrorProcessorFactory<A> factory;
        auto processor = factory.create(f, inputs);
        UpperBoxType bound = {
            {0.25_x, 0.5_x},
            {0.25_x, 0.5_x}
        };
        auto errors = processor->process(PositiveFloatDP(0.0078125_x, dp), bound);
        auto smaller = processor->process(PositiveFloatDP(0.00390625_x, dp), bound);
        ARIADNE_TESTING_EXPECT_EQUAL(errors.size(), 2u);
        for (SizeType j = 0u; j < errors.size(); ++j) {
            ARIADNE_TESTING_PROVE(std::isfinite(errors[j].raw().get_d()));
            ARIADNE_TESTING_PROVE(errors[j].raw() >= FloatDP(0, dp));
            ARIADNE_TESTING_PROVE(smaller[j].raw() <= errors[j].raw());
        }
    }

    Void test_error_processor_relations() {
        // Each relation selects a different mathematical error bound. Nonlinear
        // state dependence exercises first and second state derivatives.
        for (SizeType m: {1u, 2u, 3u}) {
            ARIADNE_TESTING_NOTE("State-dependent noise with " << m << " inputs");
            auto x = EffectiveFormula::coordinate(0u);
            auto y = EffectiveFormula::coordinate(1u);
            auto f0 = x + x * x + x * y;
            auto f1 = y + x * y + y * y;
            BoxDomainType inputs(m, ExactIntervalType(-0.125_x, 0.125_x));
            for (SizeType i = 0u; i < m; ++i) {
                auto u = EffectiveFormula::coordinate(2u + i);
                f0 = f0 + (1 + x + y * y) * u;
                f1 = f1 + (1 + y + x * x) * u;
            }
            EffectiveVectorMultivariateFunction f = EffectiveVectorMultivariateFormulaFunction(2u + m, Vector<EffectiveFormula>{f0, f1});
            check_error_processor<ZeroApproximation>(f, inputs);
            check_error_processor<ConstantApproximation>(f, inputs);
            check_error_processor<AffineApproximation>(f, inputs);
            check_error_processor<SinusoidalApproximation>(f, inputs);
            check_error_processor<PiecewiseApproximation>(f, inputs);
        }
        auto x = EffectiveFormula::coordinate(0u);
        auto y = EffectiveFormula::coordinate(1u);
        auto u = EffectiveFormula::coordinate(2u);
        auto v = EffectiveFormula::coordinate(3u);
        EffectiveVectorMultivariateFunction additive = EffectiveVectorMultivariateFormulaFunction(4u, Vector<EffectiveFormula>{x + x * x + x * y + u, y + x * y + y * y + v});
        BoxDomainType inputs = {
            {-0.125_x, 0.125_x},
            {-0.125_x, 0.125_x}
        };
        check_error_processor<ZeroApproximation>(additive, inputs);
        check_error_processor<ConstantApproximation>(additive, inputs);
        check_error_processor<AffineApproximation>(additive, inputs);
        check_error_processor<SinusoidalApproximation>(additive, inputs);
        check_error_processor<PiecewiseApproximation>(additive, inputs);
    }

    Void test_nominal_solution_in_reach_and_evolve() {
        auto x = EffectiveFormula::coordinate(0u);
        auto u = EffectiveFormula::coordinate(1u);
        EffectiveVectorMultivariateFunction field = EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{x + u});
        BoxDomainType inputs = {
            {-0.125_x, 0.125_x}
        };
        BoxDomainType domain = {
            {0.0_x, 0.125_x}
        };
        UpperBoxType bound = {
            {-1.0_x, 1.0_x}
        };
        // Verify enclosure semantics independently of an optional accuracy budget.
        TaylorSeriesIntegrator base(ThresholdSweeper<FloatDP>(dp, 1e-10), lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory factory(base);
        auto initial = base.function_factory().create_identity(domain);
        StepSizeType h(0.03125_x);
        auto expected = FloatDPBounds(0.0625_x, dp) * exp(FloatDPBounds(h, dp));
        UpperIntervalType expected_interval(expected.lower(), expected.upper());
        for (ExactDouble amplitude: {0.125_x, 0.0_x}) {
            BoxDomainType current_inputs = {
                {-amplitude, amplitude}
            };
            for (const auto& approximation: approximations()) {
                ARIADNE_TESTING_NOTE("Nominal trajectory under " << approximation << ", amplitude " << amplitude);
                auto integrator = factory.create(field, current_inputs, approximation);
                auto reaches = integrator.reach(domain, initial, bound, TimeStepType(0), h);
                ARIADNE_TESTING_PROVE(not reaches.empty());
                for (const auto& reach: reaches) {
                    ARIADNE_TESTING_EXPECT_EQUAL(reach.result_size(), 1u);
                    ARIADNE_TESTING_PROVE(definitely(is_bounded(reach.range())));
                    auto evolved = integrator.evolve(reach, h);
                    ARIADNE_TESTING_EXPECT_EQUAL(evolved.result_size(), 1u);
                    ARIADNE_TESTING_PROVE(refines(expected_interval, evolved.range()[0u]));
                }
            }
        }
    }

    class UnsupportedApproximation : public InputApproximationInterface {
      public:
        bool is_reach_rigorous() const override { return false; }
        Void write(OutputStream& os) const override { os << "UNSUPPORTED"; }
        UnsupportedApproximation* clone() const override { return new UnsupportedApproximation(*this); }
        Nat index() const override { return 99u; }
    };

    Void test_unsupported_approximation() {
        auto x = EffectiveFormula::coordinate(0u), u = EffectiveFormula::coordinate(1u);
        EffectiveVectorMultivariateFunction field = EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{x + u});
        BoxDomainType inputs = {
            {-0.125_x, 0.125_x}
        };
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        InclusionIntegratorFactory factory(base);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, factory.create(field, inputs, InputApproximation(UnsupportedApproximation())));
    }

    ErrorConstants make_constants(const std::array<Vector<ErrorType>, 12u>& v) {
        ErrorType z(0u, dp);
        return ErrorConstants(z, v[0u], z, z, z, v[1u], v[2u], v[3u],
                              z, v[4u], z, z, z, v[5u], v[6u], v[7u],
                              z, v[8u], z, z, z, v[9u], v[10u], v[11u],
                              FloatDPUpperBound(1, dp), ErrorType(2u, dp), ErrorType(3u, dp));
    }

    Void test_error_constant_dimensions_and_values() {
        std::array<Vector<ErrorType>, 12u> vectors;
        for (auto& v: vectors) {
            v = Vector<ErrorType>(2u, ErrorType(0u, dp));
        }
        auto constants = make_constants(vectors);
        ARIADNE_TESTING_EXPECT_EQUAL(constants.dimension(), 2u);
        auto values = constants.values();
        ARIADNE_TESTING_EXPECT_EQUAL(std::get<1u>(values).size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(std::get<25u>(values).raw(), FloatDP(2, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(std::get<26u>(values).raw(), FloatDP(3, dp));
        std::ostringstream text;
        text << constants;
        ARIADNE_TESTING_PROVE(text.str().find("Lambda=") != std::string::npos);
        // Kj establishes the dimension; each of the remaining eleven vectors
        // must agree, and a caller can supply each mismatch independently.
        for (SizeType j = 1u; j < vectors.size(); ++j) {
            auto invalid = vectors;
            invalid[j] = Vector<ErrorType>(1u, ErrorType(0u, dp));
            ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, make_constants(invalid));
        }
    }

    //! \brief Each input-relation branch of the processor factory is dispatched.
    Void test_processor_factory_relation_dispatch() {
        const ZeroApproximation zero;
        ARIADNE_TESTING_PROVE(instance_of<ZeroApproximation>(&zero));
        ARIADNE_TESTING_PROVE(!instance_of<ConstantApproximation>(&zero));
        ApproximationErrorProcessorFactory<ZeroApproximation> factory;
        const BoxDomainType one_input{
            {-1, 1}
        };
        const BoxDomainType two_inputs{
            {-1, 1},
            {-1, 1}
        };
        const BoxDomainType three_inputs{
            {-1, 1},
            {-1, 1},
            {-1, 1}
        };
        const auto f_add = EffectiveVectorMultivariateFormulaFunction(
            2u, Vector<EffectiveFormula>{EffectiveFormula::coordinate(0u) + EffectiveFormula::coordinate(1u)});
        // Additive input relation takes the first branch.
        ARIADNE_TESTING_PROVE(factory.create(f_add, one_input) != nullptr);
        // A single non-additive input takes the singular branch.
        const auto f_mul = EffectiveVectorMultivariateFormulaFunction(
            2u, Vector<EffectiveFormula>{EffectiveFormula::coordinate(0u) * EffectiveFormula::coordinate(1u)});
        ARIADNE_TESTING_PROVE(factory.create(f_mul, one_input) != nullptr);
        // Two non-additive inputs take the dual branch.
        const auto f_dual = EffectiveVectorMultivariateFormulaFunction(
            3u, Vector<EffectiveFormula>{EffectiveFormula::coordinate(0u) * EffectiveFormula::coordinate(1u) *
                                         EffectiveFormula::coordinate(2u)});
        ARIADNE_TESTING_PROVE(factory.create(f_dual, two_inputs) != nullptr);
        // Three or more non-additive inputs take the affine branch.
        const auto f_affine = EffectiveVectorMultivariateFormulaFunction(
            4u, Vector<EffectiveFormula>{EffectiveFormula::coordinate(0u) * EffectiveFormula::coordinate(1u) *
                                         EffectiveFormula::coordinate(2u) * EffectiveFormula::coordinate(3u)});
        ARIADNE_TESTING_PROVE(factory.create(f_affine, three_inputs) != nullptr);
    }

    Void test_error_dimension_contracts() {
        auto x = EffectiveFormula::coordinate(0u), u = EffectiveFormula::coordinate(1u);
        EffectiveVectorMultivariateFunction field = EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{x + u});
        BoxDomainType wrong_inputs(0u);
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, ApproximationErrorProcessorFactory<ZeroApproximation>().create(field, wrong_inputs));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, ApproximationErrorProcessorFactory<ConstantApproximation>().create(field, wrong_inputs));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, ApproximationErrorProcessorFactory<AffineApproximation>().create(field, wrong_inputs));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, ApproximationErrorProcessorFactory<SinusoidalApproximation>().create(field, wrong_inputs));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, ApproximationErrorProcessorFactory<PiecewiseApproximation>().create(field, wrong_inputs));
        TaylorSeriesIntegrator base(step_maximum_error = 1e-6, order = 8);
        BoxDomainType domain = {
            {0.0_x, 0.125_x}
        };
        auto patch = base.function_factory().create_identity(domain);
        Vector<ErrorType> wrong_errors(2u, ErrorType(0u, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, add_errors(patch, wrong_errors));
        ARIADNE_TESTING_EXPECT_EQUAL(patch.result_size(), 1u);
    }

    Void test_contracting_drift_zero_approximation() {
        auto x = EffectiveFormula::coordinate(0u), u = EffectiveFormula::coordinate(1u);
        EffectiveVectorMultivariateFunction field = EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{-x + u});
        BoxDomainType inputs = {
            {-0.125_x, 0.125_x}
        };
        UpperBoxType bound = {
            {-1.0_x, 1.0_x}
        };
        auto processor = ApproximationErrorProcessorFactory<ZeroApproximation>().create(field, inputs);
        // Additive inputs are also affine. The general processor must preserve
        // the result when this special case is selected explicitly by a caller.
        ApproximationErrorProcessor<ZeroApproximation, AffineInputs> general(field, inputs);
        PositiveFloatDP h(0.03125_x, dp);
        auto errors = processor->process(h, bound);
        auto general_errors = general.process(h, bound);
        ARIADNE_TESTING_EXPECT_EQUAL(general_errors[0u].raw(), errors[0u].raw());
        auto exact_error = FloatDPBounds(0.125_x, dp) * (1 - exp(-FloatDPBounds(h)));
        ARIADNE_TESTING_EXPECT_EQUAL(errors.size(), 1u);
        ARIADNE_TESTING_PROVE(errors[0u].raw() >= exact_error.upper().raw());
    }

    //! \brief Retain input-approximation provenance before adding Taylor errors.
    Void test_separated_local_approximation() {
        using X = FloatDPBounds;
        using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const auto x = EffectiveFormula::coordinate(0u);
        const auto u = EffectiveFormula::coordinate(1u);
        const EffectiveVectorMultivariateFunction field =
            EffectiveVectorMultivariateFormulaFunction(2u, Vector<EffectiveFormula>{x + u});
        const BoxDomainType inputs{
            {-0.125_x, 0.125_x}
        };
        const BoxDomainType domain{
            {-0.125_x, 0.125_x}
        };
        const UpperBoxType bound{
            {-1, 1}
        };
        const StepSizeType h(0.03125_x);
        const TimeStepType start(0u);
        TaylorSeriesIntegrator base(step_maximum_error = 1e-8, order = 8);
        InclusionIntegratorFactory factory(base);
        // Keep the same order and sweeper for both configurations.
        // The uncapped solver is used only to inspect a valid but
        // insufficiently accurate sinusoidal surrogate certificate.
        TaylorSeriesIntegrator uncapped(base.sweeper(), lipschitz_tolerance = 0.5_x, order = 8);
        InclusionIntegratorFactory uncapped_factory(uncapped);
        const auto identity = base.function_factory().create_identity(domain);
        for (const auto& approximation: approximations()) {
            ARIADNE_TESTING_NOTE("Separated local certificate under " << approximation);
            const bool sinusoidal = approximation.handles(SinusoidalApproximation());
            if (sinusoidal) {
                const auto capped = factory.create(field, inputs, approximation);
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                              capped.local_approximation(domain, bound, start, h));
            }
            const auto method = (sinusoidal ? uncapped_factory : factory).create(field, inputs, approximation);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          method.local_approximation(domain, bound, start, StepSizeType(0u)));
            const auto local = method.local_approximation(domain, bound, start, h);
            // Proposal construction and input-error evaluation are independent
            // of the numerical solver. The capped sinusoidal proposal exists
            // even though its numerical accuracy is insufficient.
            const Interval<TimeStepType> time(start, start + h);
            const auto equation = method.single_stage_surrogate(time);
            ARIADNE_TESTING_EXPECT_EQUAL(equation.has_value(), !approximation.handles(PiecewiseApproximation()));
            const auto piecewise = method.piecewise_surrogate(start, h);
            ARIADNE_TESTING_EXPECT_EQUAL(piecewise.has_value(), approximation.handles(PiecewiseApproximation()));
            if (piecewise) {
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->parameters, product(inputs, inputs));
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->first_time.lower_bound(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->first_time.upper_bound(), start + hlf(h));
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->second_time.lower_bound(), start + hlf(h));
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->second_time.upper_bound(), start + h);
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->first_field.argument_size(), 4u);
                ARIADNE_TESTING_EXPECT_EQUAL(piecewise->second_field.argument_size(), 4u);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    method.piecewise_surrogate(start, StepSizeType(0u)));

                // The two stages must retain the SAME p0 and p1. Test the
                // proposal at nonzero absolute time and nonzero coefficients:
                // w1 = p0 - (1-p0^2/V^2)*p1; w2 = p0 + (1-p0^2/V^2)*p1.
                const TimeStepType shifted_start(0.5_x);
                const auto shifted = method.piecewise_surrogate(shifted_start, h);
                ARIADNE_TESTING_REQUIRE(shifted.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(shifted->first_time.lower_bound(), shifted_start);
                ARIADNE_TESTING_EXPECT_EQUAL(shifted->second_time.upper_bound(), shifted_start + h);
                const X x0(0.0625_x, dp), p0(0.0625_x, dp), p1(0.125_x, dp);
                const X w1 = p0 - (X(1u, dp) - sqr(p0 / X(0.125_x, dp))) * p1;
                const X w2 = p0 + (X(1u, dp) - sqr(p0 / X(0.125_x, dp))) * p1;
                const ValidatedVectorMultivariateFunction f1(shifted->first_field), f2(shifted->second_field);
                ARIADNE_TESTING_PROVE(refines(x0 + w1,
                    f1(Vector<X>{x0, X(shifted_start, dp), p0, p1})[0u]));
                ARIADNE_TESTING_PROVE(refines(x0 + w2,
                    f2(Vector<X>{x0, X(shifted_start + hlf(h), dp), p0, p1})[0u]));

                // Integrate the exposed equations independently through
                // the existing configured solver. The midpoint range is
                // numerical evidence, not a new independent initial axis.
                const auto first = factory.integrate_surrogate(
                    InclusionSurrogateEquation{shifted->first_field, shifted->parameters},
                    domain, shifted->first_time, bound);
                const auto midpoint = partial_evaluate(first, 1u, shifted->first_time.upper_bound());
                const auto second = factory.integrate_surrogate(
                    InclusionSurrogateEquation{shifted->second_field, shifted->parameters},
                    cast_exact_box(UpperBoxType(midpoint.range())), shifted->second_time, bound);
                const auto second_endpoint = partial_evaluate(second, 1u, shifted->second_time.upper_bound());
                const X half(hlf(h), dp);
                const X exact_mid = (x0 + w1) * exp(half) - w1;
                const X exact_end = (exact_mid + w2) * exp(half) - w2;
                const X certified_mid = midpoint(Vector<X>{x0, p0, p1})[0u];
                ARIADNE_TESTING_PROVE(refines(exact_mid, certified_mid));
                ARIADNE_TESTING_PROVE(refines(exact_end,
                    second_endpoint(Vector<X>{certified_mid, p0, p1})[0u]));
                const auto composed = method.local_approximation(domain, bound, shifted_start, h);
                const auto composed_endpoint = partial_evaluate(composed.surrogate_flow, 1u, shifted_start + h);
                ARIADNE_TESTING_EXPECT_EQUAL(composed_endpoint.domain(), product(domain, inputs, inputs));
                ARIADNE_TESTING_PROVE(refines(exact_end, composed_endpoint(Vector<X>{x0, p0, p1})[0u]));
                ARIADNE_TESTING_PROVE(!composed.reach_rigorous);
            }
            const auto input_errors = method.input_approximation_errors(h, bound);
            ARIADNE_TESTING_EXPECT_EQUAL(input_errors.size(), local.input_approximation_errors.size());
            for (SizeType i = 0u; i != input_errors.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(input_errors[i].raw(), local.input_approximation_errors[i].raw());
            if (equation) {
                ARIADNE_TESTING_EXPECT_EQUAL(equation->parameters.dimension(), method.num_params_per_input());
                ARIADNE_TESTING_EXPECT_EQUAL(equation->field.argument_size(), 2u + equation->parameters.dimension());
                ARIADNE_TESTING_EXPECT_EQUAL(equation->field.result_size(), 1u);
                const auto independent = (sinusoidal ? uncapped_factory : factory).integrate_surrogate(*equation, domain, time, bound);
                ARIADNE_TESTING_EXPECT_EQUAL(independent.domain(), local.surrogate_flow.domain());
                const Vector<X> zero_arguments(independent.argument_size(), X(0u, dp));
                const auto independent_value = independent(zero_arguments)[0u];
                const auto local_value = local.surrogate_flow(zero_arguments)[0u];
                ARIADNE_TESTING_PROVE(refines(independent_value, local_value));
                ARIADNE_TESTING_PROVE(refines(local_value, independent_value));
                if (sinusoidal) {
                    const auto capped_method = factory.create(field, inputs, approximation);
                    const auto capped_equation = capped_method.single_stage_surrogate(time);
                    ARIADNE_TESTING_REQUIRE(capped_equation.has_value());
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        factory.integrate_surrogate(*capped_equation, domain, time, bound));
                }
            }
            ARIADNE_TESTING_EXPECT_EQUAL(local.reach_rigorous, method.is_reach_rigorous());
            ARIADNE_TESTING_EXPECT_EQUAL(local.surrogate_flow.result_size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(local.surrogate_flow.argument_size(), 2u + method.num_params_per_input());
            ARIADNE_TESTING_EXPECT_EQUAL(local.input_approximation_errors.size(), 1u);
            const auto& native = dynamic_cast<const P&>(local.surrogate_flow.reference());
            const auto numerical_radius = native.model(0u).error().raw();
            const auto input_radius = local.input_approximation_errors[0u].raw();
            ARIADNE_TESTING_PROVE(std::isfinite(numerical_radius.get_d()) && numerical_radius >= FloatDP(0u, dp));
            ARIADNE_TESTING_PROVE(std::isfinite(input_radius.get_d()) && input_radius >= FloatDP(0u, dp));
            if (sinusoidal) {
                // A valid enclosure is not necessarily accurate enough.
                // Never reclassify this excess numerical radius as input error.
                ARIADNE_TESTING_PROVE(numerical_radius > FloatDP(base.step_maximum_error(), dp));
            } else if (!approximation.handles(PiecewiseApproximation())) {
                ARIADNE_TESTING_PROVE(numerical_radius <= FloatDP(base.step_maximum_error(), dp));
            } else {
                // Both certified stages and their composition contribute
                // to the final surrogate radius; a per-stage cap is not
                // a whole-step cap. Verify its endpoint below.
                ARIADNE_TESTING_PROVE(!local.reach_rigorous);
                ARIADNE_TESTING_EXPECT_EQUAL(local.surrogate_flow.domain()[1u].lower_bound(), hlf(h));
            }
            if (approximation.handles(ZeroApproximation())) {
                ARIADNE_TESTING_PROVE(input_radius > FloatDP(0.00390625_x, dp));
                ARIADNE_TESTING_PROVE(input_radius > numerical_radius);
            }
            const auto direct = partial_evaluate(local.surrogate_flow, 1u, h);
            const auto reaches = method.reach(domain, identity, bound, start, h);
            ARIADNE_TESTING_REQUIRE(reaches.size() == 1u);
            const auto merged = method.evolve(reaches.front(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(direct.domain(), merged.domain());
            const Vector<X> sample(direct.argument_size(), X(0u, dp));
            const auto centre = direct(sample)[0u];
            const auto enclosure = merged(sample)[0u];
            ARIADNE_TESTING_PROVE(refines(centre - X(input_radius), enclosure));
            ARIADNE_TESTING_PROVE(refines(centre + X(input_radius), enclosure));
            ARIADNE_TESTING_PROVE(native.model(0u).error().raw() == numerical_radius);
        }
    }

    Void test_numeric_helpers() {
        ARIADNE_TESTING_EXPECT_EQUAL(lower_bound(Real(0.125_x)), TimeStepType(0.125_x));
        Vector<ErrorType> errors({ErrorType(1u, dp), ErrorType(2u, dp)});
        const auto& raw = cast_exact(errors);
        ARIADNE_TESTING_EXPECT_EQUAL(raw.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(raw[0u], FloatDP(1, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(raw[1u], FloatDP(2, dp));
        errors[0u] = ErrorType(4u, dp);
        ARIADNE_TESTING_EXPECT_EQUAL(raw[0u], FloatDP(1, dp));
        Vector<ErrorType> empty_errors(0u, dp);
        ARIADNE_TESTING_EXPECT_EQUAL(cast_exact(empty_errors).size(), 0u);
        const auto& from_temporary = cast_exact(Vector<ErrorType>({ErrorType(3u, dp)}));
        ARIADNE_TESTING_EXPECT_EQUAL(from_temporary[0u], FloatDP(3, dp));
        for (Int value: {-1, 1}) {
            FloatDPBounds point(value, dp);
            auto expected = (exp(point) - 1) / point;
            auto computed = dexp(point);
            ARIADNE_TESTING_PROVE(refines(expected, computed));
        }
        ARIADNE_TESTING_PROVE(refines(FloatDPBounds(1, dp), dexp(FloatDPBounds(0, dp))));
        FloatDPBounds crossing(FloatDP(-1, dp), FloatDP(1, dp));
        auto range = dexp(crossing);
        ARIADNE_TESTING_PROVE(refines(dexp(FloatDPBounds(-1, dp)), range));
        ARIADNE_TESTING_PROVE(refines(dexp(FloatDPBounds(1, dp)), range));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_inclusion_integrator");
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_approximation_metadata);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_approximation_type_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_numeric_helpers);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_separated_local_approximation);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_error_constant_dimensions_and_values);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_error_dimension_contracts);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_processor_factory_relation_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_contracting_drift_zero_approximation);
    ARIADNE_TESTING_ADD_TEST(TestInclusionIntegrator, test_unsupported_approximation);
    auto verbosity_0 = Ariadne::Testing::fixture_variant<TestInclusionIntegrator>(ariadne_test_suite, "verbosity=0", [](Ariadne::Testing::Context& ctx) { return TestInclusionIntegrator(ctx, 0u); });
    ARIADNE_TESTING_ADD_VARIANT_TEST(verbosity_0, test_error_processor_relations);
    ARIADNE_TESTING_ADD_VARIANT_TEST(verbosity_0, test_nominal_solution_in_reach_and_evolve);
    auto verbosity_3 = Ariadne::Testing::fixture_variant<TestInclusionIntegrator>(ariadne_test_suite, "verbosity=3", [](Ariadne::Testing::Context& ctx) { return TestInclusionIntegrator(ctx, 3u); });
    ARIADNE_TESTING_ADD_VARIANT_TEST(verbosity_3, test_error_processor_relations);
    ARIADNE_TESTING_ADD_VARIANT_TEST(verbosity_3, test_nominal_solution_in_reach_and_evolve);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
