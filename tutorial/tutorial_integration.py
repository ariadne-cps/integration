#!/usr/bin/python3

from pyariadne_integration import *


def section(title):
    print(f"\n== {title} ==")


def show(label, value):
    print(f"{label}: {value}")


def exact_box(bounds):
    return FloatDPExactBox([
        {exact(lower): exact(upper)}
        for lower, upper in bounds
    ])


def tutorial_integration():
    section("Validated ODE integration with Taylor-Picard")

    integrator = TaylorPicardIntegrator(1e-8)
    integrator.set_minimum_temporal_order(2)
    integrator.set_maximum_temporal_order(16)
    integrator.set_step_maximum_error(1e-8)

    show("integrator", integrator)
    show("minimum temporal order", integrator.minimum_temporal_order())
    show("maximum temporal order", integrator.maximum_temporal_order())
    show("step maximum error", integrator.step_maximum_error())

    state = EffectiveScalarMultivariateFunction.coordinate(1, 0)
    logistic = EffectiveVectorMultivariateFunction([
        state * (1 - state),
    ])
    initial_states = exact_box([
        (0.25, 0.5),
    ])
    step = Dyadic("0.125")

    flow = integrator.flow_step(logistic, initial_states, step)

    show("vector field", logistic)
    show("initial-state box", initial_states)
    show("requested step", step)
    show("validated flow patch", flow)
    show("flow domain", flow.domain())
    show("flow range", flow.range())

    section("Common validated step interface and two-step continuation")
    initial = exact_box([(0.0, 0.125)])
    bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
    h1, h2 = Dyadic("0.03125"), Dyadic("0.015625")
    solver = integrator
    constant = EffectiveVectorMultivariateFunction([
        EffectiveScalarMultivariateFunction.constant(1, 1)])
    first = solver.step(ValidatedIntegrationRequest(constant, initial, h1, bound))
    second = solver.step(ValidatedIntegrationRequest(constant, first, h2, bound))
    show("absolute final time", second.final_time())
    show("endpoint", second.evolve())
    show("endpoint domain", second.evolve_model().domain())
    show("reach sections", len(second.reach_sections(second.final_time())))

    section("Configured affine continuation for a rotating state")
    rx = EffectiveScalarMultivariateFunction.coordinate(2, 0)
    ry = EffectiveScalarMultivariateFunction.coordinate(2, 1)
    rotation = EffectiveVectorMultivariateFunction([-ry, rx])
    rotation_initial = exact_box([(0.875, 1.125), (0.875, 1.125)])
    graded = GradedTaylorSeriesIntegrator(1e-6)
    # Fixed orders are required by Gronwall; geometry is a separate setting.
    graded.set_minimum_spacial_order(5)
    graded.set_maximum_spacial_order(5)
    graded.set_minimum_temporal_order(5)
    graded.set_maximum_temporal_order(5)
    graded.set_correction(GradedTaylorSeriesCorrection.GRONWALL)
    graded.set_affine_preconditioning(AffinePreconditioningStrategy.QR, 1e-6)
    rotated_first = graded.step(ValidatedIntegrationRequest.with_maximum_step(
        rotation, rotation_initial, h1))
    # Continue with the full result, not its endpoint box.
    rotated_second = graded.step(ValidatedIntegrationRequest.with_maximum_step(
        rotation, rotated_first, h1))
    show("accepted first duration", rotated_first.time_step())
    show("accepted second duration", rotated_second.time_step())
    show("absolute final time", rotated_second.final_time())
    show("carried affine frame", rotated_second.has_affine_continuation())
    show("original endpoint domain", rotated_second.evolve_model().domain())
    show("physical endpoint", rotated_second.evolve())

    section("Prescribed timed equation with trajectory-constant parameters")
    clock = EffectiveScalarMultivariateFunction.coordinate(3, 1)
    parameter = EffectiveScalarMultivariateFunction.coordinate(3, 2)
    timed = EffectiveVectorMultivariateFunction([clock + parameter])
    parameters = exact_box([(0.125, 0.25)])
    origin = Dyadic("0.5")
    timed_solver = TaylorPicardIntegrator(1e-6)
    timed_solver.set_affine_preconditioning(AffinePreconditioningStrategy.QR, 1e-5)
    timed_first = timed_solver.step(ValidatedIntegrationRequest(
        timed, initial, origin, h1, parameters, bound))
    timed_second = timed_solver.step(ValidatedIntegrationRequest(
        timed, timed_first, h1, bound))
    show("absolute final time", timed_second.final_time())
    show("fixed parameter domain", timed_second.constant_parameter_domain())
    show("state and parameter endpoint domain", timed_second.evolve_model().domain())
    show("physical endpoint", timed_second.evolve())

    section("Correlated external clock and parameter maps")
    # All maps share the same original uncertainty coordinates.
    uncertainty = exact_box([(-1, 1), (-1, 1)])
    factory = timed_solver.function_factory()
    s0 = EffectiveScalarMultivariateFunction.coordinate(2, 0)
    s1 = EffectiveScalarMultivariateFunction.coordinate(2, 1)
    mapped_initial = factory.create(uncertainty,
        EffectiveVectorMultivariateFunction([1 + s0 + s1]))
    clock_map = factory.create(uncertainty, 2 + s0 / 8)
    parameter_map = factory.create(uncertainty,
        EffectiveVectorMultivariateFunction([1 + s1 / 4]))
    conditioned_first = timed_solver.step(ValidatedIntegrationRequest.with_conditioning(
        timed, mapped_initial, clock_map, parameter_map, h1))
    advanced_clock = clock_map + factory.create_constant(uncertainty, conditioned_first.time_step())
    conditioned_second = timed_solver.step(ValidatedIntegrationRequest.with_conditioning(
        timed, conditioned_first, advanced_clock, parameter_map, h1))
    show("total certified elapsed time", conditioned_first.time_step() + conditioned_second.time_step())
    show("original correlated domain", conditioned_second.evolve_model().domain())
    show("physical endpoint", conditioned_second.evolve())

    section("Differential inclusion with one configured reach/evolve pair")
    u = EffectiveScalarMultivariateFunction.coordinate(2, 1)
    field = ValidatedInputFieldBoxAdapterDP(
        EffectiveVectorMultivariateFunction([u]),
        BoxDomainType(exact_box([(-1.0, 1.0)])),
        BoxDomainType(exact_box([(-1.0, 1.0)])))
    inclusion_solver = SelectedParametricMultifunctionIntegrator(
            integrator, InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation()))
    first = inclusion_solver.step(ValidatedIntegrationRequest(field, initial, h1, bound))
    second = inclusion_solver.step(ValidatedIntegrationRequest(field, first, h2, bound))
    show("inclusion endpoint", second.evolve())
    show("retained state and input domain", second.evolve_model().domain())

    section("An unsupported capability fails explicitly")
    try:
        solver.step(ValidatedIntegrationRequest(field, initial, h1, bound))
    except ValueError as error:
        show("rejected request", error)
    else:
        raise AssertionError("An equation solver accepted a multifunction")


if __name__ == "__main__":
    tutorial_integration()
