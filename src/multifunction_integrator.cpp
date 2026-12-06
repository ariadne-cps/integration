/***************************************************************************
 *            src/multifunction_integrator.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/multifunction_integrator.cpp
 *  @brief Validated box multifunction adapter and first-order integration methods.
 */

#include <vector>

#include "integration/multifunction_integrator.hpp"
#include "integration/preconditioning.hpp"
#include "integration/validated_step_integrator.hpp"
#include "numeric/rational.hpp"

namespace Ariadne {

ValidatedIntervalTaylorBoxMultifunctionDP::ValidatedIntervalTaylorBoxMultifunctionDP(const ValidatedVectorIntervalTaylorFunctionModel<FloatDP>& model)
    : _model(model) {}

SizeType ValidatedIntervalTaylorBoxMultifunctionDP::argument_size() const { return _model.argument_size(); }

SizeType ValidatedIntervalTaylorBoxMultifunctionDP::result_size() const { return _model.result_size(); }

BoxDomainType ValidatedIntervalTaylorBoxMultifunctionDP::domain() const { return _model.domain(); }

UpperBoxType ValidatedIntervalTaylorBoxMultifunctionDP::evaluate(const UpperBoxType& box) const {
    if (box.dimension() != this->argument_size() || not definitely(subset(box, this->domain()))) {
        throw std::invalid_argument("Multifunction box evaluation is outside its domain");
    }
    Vector<FloatDPBounds> arguments(box.dimension(), [&](SizeType i) {
        return FloatDPBounds(box[i].lower_bound(), box[i].upper_bound());
    });
    return _model(arguments);
}

InclusionIntegratorFieldData ValidatedIntervalTaylorBoxMultifunctionDP::inclusion_integrator_field() const {
    const auto polynomials = _model.polynomials();
    const SizeType n = _model.argument_size();
    List<IntervalDomainType> input_bounds;
    Vector<EffectiveFormula> expressions(_model.result_size(), EffectiveFormula::zero());

    for (SizeType i = 0u; i != _model.result_size(); ++i) {
        for (auto it = polynomials[i].begin(); it != polynomials[i].end(); ++it) {
            const auto& coefficient = it->coefficient();
            const SizeType parameter_index = n + input_bounds.size();
            input_bounds.append(IntervalDomainType(coefficient.lower_bound().raw(),
                                                   coefficient.upper_bound().raw()));

            EffectiveFormula monomial = EffectiveFormula::coordinate(parameter_index);
            for (SizeType j = 0u; j != n; ++j) {
                for (DegreeType p = 0u; p != it->index()[j]; ++p) {
                    monomial = monomial * EffectiveFormula::coordinate(j);
                }
            }
            expressions[i] = expressions[i] + monomial;
        }
    }
    if (input_bounds.empty()) {
        // Keep the structural representation nonempty even for the zero
        // polynomial, without adding any artificial uncertainty.
        input_bounds.append(IntervalDomainType(0.0_x, 0.0_x));
    }
    BoxDomainType inputs{Vector<IntervalDomainType>(input_bounds)};
    const SizeType arguments = n + inputs.dimension();
    return InclusionIntegratorFieldData{
        EffectiveVectorMultivariateFunction(
            EffectiveVectorMultivariateFormulaFunction(arguments, expressions)),
        inputs};
}

namespace {

// Forward interval image of a local box. This is intentionally a box
// extension, not a claim that the inverse image of a box is a box.
UpperBoxType physical_state_box(const UpperBoxType& local,
                               const Vector<FloatDP>& centre,
                               const Matrix<FloatDP>& linear_map) {
    const SizeType n = centre.size();
    UpperBoxType physical(n);
    for (SizeType i = 0u; i != n; ++i) {
        FloatDPBounds value(centre[i]);
        for (SizeType j = 0u; j != n; ++j) {
            value += FloatDPBounds(linear_map[i][j]) * cast_singleton(local[j]);
        }
        physical[i] = UpperIntervalType(value.lower(), value.upper());
    }
    return physical;
}

// Exact rational inverse of the finite floating-point affine map.
// Do not use the transpose of a rounded QR matrix, or turn the
// validated inverse's interval entries into nominal coefficients.
using RationalRows = std::vector<std::vector<Rational>>;
RationalRows exact_affine_inverse(const Matrix<FloatDP>& linear_map) {
    const SizeType n = linear_map.row_size();
    RationalRows rows(n, std::vector<Rational>(2u*n, Rational(0u)));
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            if (!is_finite(linear_map[i][j])) {
                throw std::invalid_argument("Nonfinite inclusion preconditioner");
            }
            rows[i][j] = Rational(linear_map[i][j]);
        }
        rows[i][n+i] = Rational(1u);
    }
    for (SizeType j = 0u; j != n; ++j) {
        SizeType pivot = j;
        while (pivot != n && is_zero(rows[pivot][j])) {
            ++pivot;
        }
        if (pivot == n) {
            throw std::invalid_argument("Singular inclusion preconditioner");
        }
        std::swap(rows[j], rows[pivot]);
        const Rational divisor = rows[j][j];
        for (SizeType k = 0u; k != 2u*n; ++k) {
            rows[j][k] /= divisor;
        }
        for (SizeType i = 0u; i != n; ++i) {
            if (i == j) {
                continue;
            }
            const Rational factor = rows[i][j];
            if (is_zero(factor)) {
                continue;
            }
            for (SizeType k = 0u; k != 2u*n; ++k) {
                rows[i][k] -= factor * rows[j][k];
            }
        }
    }
    RationalRows inverse_rows(n, std::vector<Rational>(n, Rational(0u)));
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            inverse_rows[i][j] = rows[i][n+j];
        }
    }
    return inverse_rows;
}

void check_affine_multifunction(SizeType arguments, SizeType results,
                                const BoxDomainType& physical_domain,
                                const Vector<FloatDP>& centre,
                                const Matrix<FloatDP>& linear_map,
                                const BoxDomainType& local_domain) {
    const SizeType n = centre.size();
    if (n == 0u || arguments != n || results != n ||
        local_domain.dimension() != n || physical_domain.dimension() != n ||
        linear_map.row_size() != n || linear_map.column_size() != n ||
        local_domain.is_empty() || !local_domain.is_bounded()) {
        throw std::invalid_argument("Incompatible affine inclusion geometry");
    }
    for (SizeType i = 0u; i != n; ++i) {
        if (!is_finite(centre[i])) {
            throw std::invalid_argument("Nonfinite inclusion centre");
        }
    }
    // Prove nonsingularity independently of any numerical solver.
    static_cast<void>(exact_affine_inverse(linear_map));
    if (!definitely(subset(physical_state_box(UpperBoxType(local_domain), centre, linear_map),
                           physical_domain))) {
        throw std::invalid_argument("Local inclusion domain exceeds physical field domain");
    }
}

InclusionIntegratorFieldData transform_inclusion_data(
    const InclusionIntegratorFieldData& data,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& linear_map,
    SizeType fixed_arguments) {
    const SizeType n = centre.size(), arity = data.field.argument_size();
    if (data.field.result_size() != n ||
        arity != n + fixed_arguments + data.inputs.dimension()) {
        throw std::invalid_argument("Incompatible structured inclusion field data");
    }
    const auto inverse_rows = exact_affine_inverse(linear_map);
    Vector<EffectiveFormula> arguments(arity, [&](SizeType i) {
        return EffectiveFormula::coordinate(i);
    });
    for (SizeType i = 0u; i != n; ++i) {
        arguments[i] = EffectiveFormula::constant(EffectiveNumber(Rational(centre[i])));
        for (SizeType j = 0u; j != n; ++j) {
            if (linear_map[i][j].get_d() != 0.0) {
                arguments[i] = arguments[i] +
                    EffectiveFormula::constant(EffectiveNumber(Rational(linear_map[i][j]))) *
                    EffectiveFormula::coordinate(j);
            }
        }
    }
    const Vector<EffectiveFormula> physical = data.field(arguments);
    Vector<EffectiveFormula> local(n, EffectiveFormula::zero());
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            if (!is_zero(inverse_rows[i][j])) {
                local[i] = local[i] +
                    EffectiveFormula::constant(EffectiveNumber(inverse_rows[i][j])) * physical[j];
            }
        }
    }
    return InclusionIntegratorFieldData{
        EffectiveVectorMultivariateFunction(EffectiveVectorMultivariateFormulaFunction(arity, local)),
        data.inputs};
}

} // namespace

PreconditionedBoxMultifunction::PreconditionedBoxMultifunction(
    const ValidatedBoxMultifunctionInterface& field,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& linear_map,
    const BoxDomainType& local_domain)
    : _field(field), _centre(centre), _linear_map(linear_map), _local_domain(local_domain) {
    check_affine_multifunction(field.argument_size(), field.result_size(),
        field.domain(), centre, linear_map, local_domain);
}

SizeType PreconditionedBoxMultifunction::argument_size() const { return _centre.size(); }
SizeType PreconditionedBoxMultifunction::result_size() const { return _centre.size(); }
BoxDomainType PreconditionedBoxMultifunction::domain() const { return _local_domain; }

UpperBoxType PreconditionedBoxMultifunction::evaluate(const UpperBoxType& box) const {
    if (box.dimension() != argument_size() || !definitely(subset(box, _local_domain))) {
        throw std::invalid_argument("Local multifunction evaluation outside its domain");
    }
    const auto values = _field.evaluate(physical_state_box(box, _centre, _linear_map));
    return precondition_state_box(values, Vector<FloatDP>(_centre.size(), FloatDP(0u, dp)),
                                  _linear_map);
}

InclusionIntegratorFieldData PreconditionedBoxMultifunction::inclusion_integrator_field() const {
    const auto* provider = dynamic_cast<const InclusionIntegratorFieldProvider*>(&_field);
    if (!provider) {
        throw std::invalid_argument("Original multifunction lacks structured inclusion field data");
    }
    return transform_inclusion_data(provider->inclusion_integrator_field(), _centre, _linear_map, 0u);
}

PreconditionedTimedBoxMultifunction::PreconditionedTimedBoxMultifunction(
    const ValidatedTimedBoxMultifunctionInterface& field,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& linear_map,
    const BoxDomainType& local_domain)
    : _field(field), _centre(centre), _linear_map(linear_map), _local_domain(local_domain) {
    check_affine_multifunction(field.argument_size(), field.result_size(),
        field.domain(), centre, linear_map, local_domain);
}

SizeType PreconditionedTimedBoxMultifunction::argument_size() const { return _centre.size(); }
SizeType PreconditionedTimedBoxMultifunction::result_size() const { return _centre.size(); }
BoxDomainType PreconditionedTimedBoxMultifunction::domain() const { return _local_domain; }
IntervalDomainType PreconditionedTimedBoxMultifunction::time_domain() const { return _field.time_domain(); }
BoxDomainType PreconditionedTimedBoxMultifunction::parameter_domain() const { return _field.parameter_domain(); }

UpperBoxType PreconditionedTimedBoxMultifunction::evaluate(
    const UpperBoxType& states, const UpperIntervalType& time, const UpperBoxType& parameters) const {
    if (states.dimension() != argument_size() || !definitely(subset(states, _local_domain)) ||
        parameters.dimension() != parameter_domain().dimension() ||
        !definitely(subset(time, time_domain())) || !definitely(subset(parameters, parameter_domain()))) {
        throw std::invalid_argument("Local timed multifunction evaluation outside its domain");
    }
    const auto values = _field.evaluate(physical_state_box(states, _centre, _linear_map), time, parameters);
    return precondition_state_box(values, Vector<FloatDP>(_centre.size(), FloatDP(0u, dp)),
                                  _linear_map);
}

InclusionIntegratorFieldData PreconditionedTimedBoxMultifunction::timed_inclusion_integrator_field() const {
    const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(&_field);
    if (!provider) {
        throw std::invalid_argument("Original timed multifunction lacks structured inclusion field data");
    }
    return transform_inclusion_data(provider->timed_inclusion_integrator_field(),
        _centre, _linear_map, 1u+parameter_domain().dimension());
}

ValidatedTimedInputFieldBoxAdapterDP::ValidatedTimedInputFieldBoxAdapterDP(const EffectiveVectorMultivariateFunction& field,
                                                                           const BoxDomainType& states,
                                                                           const IntervalDomainType& time,
                                                                           const BoxDomainType& parameters,
                                                                           const BoxDomainType& inputs)
    : _field(field), _states(states), _time(time),
      _parameters(parameters), _inputs(inputs) {
    if (field.result_size() != states.dimension() ||
        field.argument_size() != states.dimension() + 1u +
                                     parameters.dimension() + inputs.dimension()) {
        throw std::invalid_argument("Timed multifunction field arguments must be [state,time,parameters,inputs]");
    }
}

SizeType ValidatedTimedInputFieldBoxAdapterDP::argument_size() const { return _states.dimension(); }

SizeType ValidatedTimedInputFieldBoxAdapterDP::result_size() const { return _field.result_size(); }

BoxDomainType ValidatedTimedInputFieldBoxAdapterDP::domain() const { return _states; }

IntervalDomainType ValidatedTimedInputFieldBoxAdapterDP::time_domain() const { return _time; }

BoxDomainType ValidatedTimedInputFieldBoxAdapterDP::parameter_domain() const { return _parameters; }

InclusionIntegratorFieldData ValidatedTimedInputFieldBoxAdapterDP::timed_inclusion_integrator_field() const {
    return InclusionIntegratorFieldData{_field, _inputs};
}

UpperBoxType ValidatedTimedInputFieldBoxAdapterDP::evaluate(const UpperBoxType& states, const UpperIntervalType& time,
                                                            const UpperBoxType& parameters) const {
    if (states.dimension() != _states.dimension() ||
        parameters.dimension() != _parameters.dimension() ||
        not definitely(subset(states, _states)) ||
        not definitely(subset(time, _time)) ||
        not definitely(subset(parameters, _parameters))) {
        throw std::invalid_argument("Timed multifunction evaluation outside its state, time or parameter domain");
    }
    const SizeType n = _states.dimension();
    const SizeType p = _parameters.dimension();
    Vector<FloatDPBounds> arguments(_field.argument_size(), [&](SizeType i) {
        if (i < n) {
            return FloatDPBounds(states[i].lower_bound(), states[i].upper_bound());
        }
        if (i == n) {
            return FloatDPBounds(time.lower_bound(), time.upper_bound());
        }
        if (i < n + 1u + p) {
            const auto& param = parameters[i - n - 1u];
            return FloatDPBounds(param.lower_bound(), param.upper_bound());
        }
        const auto& input = _inputs[i - n - 1u - p];
        return FloatDPBounds(input.lower_bound(), input.upper_bound());
    });
    const Vector<FloatDPBounds> values = _field(arguments);
    return UpperBoxType(values.size(), [&](SizeType i) {
        return UpperIntervalType(values[i].lower(), values[i].upper());
    });
}

namespace {

// Shared numerical proof for the Taylor step and explicit box projection.
ValidatedMultiflowStep certify_first_order_inclusion(
    const ExactBoxType& initial, const StepSizeType& h,
    const UpperBoxType& bound, const UpperBoxType& values) {
    if (values.dimension() != initial.dimension() || !values.is_bounded() || values.is_empty()) {
        throw std::invalid_argument("Invalid first-order inclusion velocity enclosure");
    }
    const UpperIntervalType duration(0u, h), final_duration(h);
    UpperBoxType reach(initial.dimension()), evolve(initial.dimension());
    for (SizeType i = 0u; i != initial.dimension(); ++i) {
        const UpperIntervalType x(initial[i]);
        reach[i] = x + duration*values[i];
        evolve[i] = x + final_duration*values[i];
    }
    if (!definitely(inside(reach, cast_exact_box(bound)))) {
        std::ostringstream message;
        message << "Cannot certify multifunction tube: reach=" << reach
                << " bound=" << bound << " field_values=" << values << " step=" << h;
        throw FlowBoundsException(message.str());
    }
    return ValidatedMultiflowStep{h, reach, evolve};
}

UpperBoxType first_order_velocities(const ValidatedBoxMultifunctionInterface& field,
    const ExactBoxType& initial, const StepSizeType& h, const UpperBoxType& bound) {
    if (!(h > StepSizeType(0u)) || field.argument_size() != field.result_size() ||
        initial.dimension() != field.argument_size() || bound.dimension() != initial.dimension()) {
        throw std::invalid_argument("Invalid first-order inclusion dimensions or duration");
    }
    if (!definitely(subset(bound, field.domain()))) {
        throw std::invalid_argument("Multifunction integration bound must lie inside the field domain");
    }
    return field.evaluate(bound);
}

UpperBoxType first_order_velocities(const ValidatedTimedBoxMultifunctionInterface& field,
    const ExactBoxType& initial, const StepSizeType& start, const StepSizeType& h,
    const ExactBoxType& parameters, const UpperBoxType& bound) {
    if (!(h > StepSizeType(0u)) || field.argument_size() != field.result_size() ||
        initial.dimension() != field.argument_size() || bound.dimension() != initial.dimension() ||
        parameters.dimension() != field.parameter_domain().dimension()) {
        throw std::invalid_argument("Invalid timed first-order inclusion dimensions or duration");
    }
    const IntervalDomainType times(start, start+h);
    if (!definitely(subset(bound, field.domain())) ||
        !definitely(subset(times, field.time_domain())) ||
        !definitely(subset(parameters, field.parameter_domain()))) {
        throw std::invalid_argument("Timed multifunction step is outside its numerical field domain");
    }
    return field.evaluate(bound, UpperIntervalType(start, start+h), UpperBoxType(parameters));
}

// Parameterize the integral enclosure itself, never a reconstructed
// endpoint box. At every positive elapsed time the mean velocity of
// each actual solution belongs to V by convexity. Different sections
// can require different v; this is not a trajectory derivative model.
ValidatedIntegrationStep first_order_inclusion_maps(
    const ValidatedFunctionPatchFactory& factory,
    const ValidatedVectorMultivariateFunctionPatch& initial,
    const UpperBoxType& values, const ValidatedIntegrationRequest& request) {
    const SizeType n = initial.result_size(), m = initial.argument_size();
    const auto velocity = cast_exact_box(values);
    SizeType count = 0u;
    for (SizeType i = 0u; i != n; ++i) {
        if (!(velocity[i].lower_bound() == velocity[i].upper_bound())) {
            ++count;
        }
    }
    ExactBoxType axes(count);
    SizeType next = 0u;
    for (SizeType i = 0u; i != n; ++i) {
        if (!(velocity[i].lower_bound() == velocity[i].upper_bound())) {
            axes[next++] = velocity[i];
        }
    }
    const IntervalDomainType times(0u, request.time_step());
    const auto reach_suffix = product(ExactBoxType(1u, times), axes);
    auto reach = embed(initial, reach_suffix);
    auto endpoint = count ? embed(initial, axes) : initial;
    const auto reach_domain = reach.domain(), endpoint_domain = endpoint.domain();
    const auto elapsed = factory.create_coordinate(reach_domain, m);
    const FloatDPBounds duration(request.time_step(), dp);
    next = 0u;
    for (SizeType i = 0u; i != n; ++i) {
        if (velocity[i].lower_bound() == velocity[i].upper_bound()) {
            const FloatDPBounds v(velocity[i].lower_bound());
            // Keep structurally stationary rows exactly.
            if (!(velocity[i].lower_bound() == FloatDP(0u, dp))) {
                reach[i] = reach.get(i) + elapsed*v;
                endpoint[i] = endpoint.get(i) + duration*v;
            }
        } else {
            const auto v_reach = factory.create_coordinate(reach_domain, m+1u+next);
            const auto v_end = factory.create_coordinate(endpoint_domain, m+next);
            reach[i] = reach.get(i) + elapsed*v_reach;
            endpoint[i] = endpoint.get(i) + duration*v_end;
            ++next;
        }
    }
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    reaches.append(reach);
    return ValidatedIntegrationStep(request.time_step(), UpperBoxType(reach.range()),
        UpperBoxType(endpoint.range()), {}, std::move(reaches), endpoint,
        request.initial_time(), m, request.has_explicit_time(), request.constant_parameter_domain(),
        request.initial_time());
}

} // namespace

ValidatedMultiflowStep TaylorMultifunctionIntegrator::flow_step(
    const ValidatedBoxMultifunctionInterface& field,
    const ExactBoxType& initial, const StepSizeType& time_step,
    const UpperBoxType& state_bound) const {
    return certify_first_order_inclusion(initial, time_step, state_bound,
        first_order_velocities(field, initial, time_step, state_bound));
}

ValidatedMultiflowStep TaylorMultifunctionIntegrator::flow_step(
    const ValidatedTimedBoxMultifunctionInterface& field,
    const ExactBoxType& initial, const StepSizeType& initial_time,
    const StepSizeType& time_step, const ExactBoxType& parameters,
    const UpperBoxType& state_bound) const {
    return certify_first_order_inclusion(initial, time_step, state_bound,
        first_order_velocities(field, initial, initial_time, time_step, parameters, state_bound));
}

ValidatedIntegrationStep TaylorMultifunctionIntegrator::step(
    const ValidatedIntegrationRequest& request) const {
    if (request.step_size_is_maximum() || !request.has_bounding_box()) {
        throw std::invalid_argument("Taylor inclusion requires a prescribed step and state bound");
    }
    const auto& factory = function_factory();
    const auto parameters = request.constant_parameter_domain();
    const auto initial = request.has_initial_mapping() ? request.initial_mapping()
        : factory.create_projection(product(request.initial(), parameters),
                                    range(0u, request.initial().dimension()));
    // The carried map's range, not its original domain, is the current state.
    const auto current = cast_exact_box(UpperBoxType(initial.range()));
    const auto& bound = request.bounding_box();
    UpperBoxType velocities(current.dimension());
    if (const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>()) {
        velocities = first_order_velocities(*timed, current, request.initial_time(),
            request.time_step(), parameters, bound);
    } else if (const auto* field = request.field_as<ValidatedBoxMultifunctionInterface>()) {
        if (parameters.dimension() != 0u || request.has_explicit_time()) {
            throw std::invalid_argument("Autonomous inclusion cannot consume timed conditioning");
        }
        velocities = first_order_velocities(*field, current, request.time_step(), bound);
    } else {
        throw std::invalid_argument("Taylor integration requires a validated multifunction");
    }
    static_cast<void>(certify_first_order_inclusion(current, request.time_step(), bound, velocities));
    return first_order_inclusion_maps(factory, initial, velocities, request);
}

} // namespace Ariadne
