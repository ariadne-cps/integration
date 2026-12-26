import gc
import unittest

from pyariadne_integration import *


def test_integration():
    integrator = TaylorPicardIntegrator(1e-8)
    integrator.minimum_temporal_order()
    integrator.maximum_temporal_order()


# unittest also permits running these regressions without installing pytest;
# the repository's pytest runner discovers the same cases in CI.
def exact_box(bounds):
    return FloatDPExactBox([{exact(lower): exact(upper)} for lower, upper in bounds])


class TestTreeDependency(unittest.TestCase):
    def test_derivation_tree_registration(self):
        tree = DerivationTree()
        root = tree.create_root("domain", {"split_axis": 0})
        left = tree.add_child(root, "left", {})
        right = tree.add_child(root, "right", {})
        self.assertEqual(tree.children(root), [left, right])
        self.assertEqual(tree.metadata(root), {"split_axis": 0})
        self.assertEqual(tree.prune(root), 2)
        self.assertEqual(tree.children(root), [])
        self.assertFalse(tree.contains(left))
        self.assertFalse(tree.contains(right))


class TestValidatedSteps(unittest.TestCase):
    def assert_encloses(self, box, lower, upper):
        expected = FloatDPBounds(exact(lower), exact(upper), dp)
        actual = FloatDPBounds(box[0].lower_bound(), box[0].upper_bound())
        self.assertTrue(refines(expected, actual))

    def test_native_precision_and_coordinated_continuation(self):
        x = EffectiveScalarMultivariateFunction.coordinate(2, 0)
        field = EffectiveVectorMultivariateFunction([x-x+1, x-x-1])
        chart = exact_box([(-0.125, 0.125), (-0.125, 0.125)])
        h = Dyadic("0.03125")
        solver = TaylorPicardIntegrator(1e-6)
        request = ValidatedIntegrationRequest.with_maximum_step(field, chart, h)
        ordinary = solver.step_at_precision(request, IntegrationStepSelection(dp))
        self.assertIsInstance(ordinary.native_precision(), DoublePrecision)
        dp_controller = CoordinatedIntegrationController(CoordinatedAccuracyConfiguration(
            duration=CoordinatedDurationConfiguration(h)))
        self.assertEqual(dp_controller.step(solver, request).time_step(), h)
        self.assertTrue(dp_controller.last_attempt_summary().accepted)
        for bits in (53, 128, 256):
            precision = MultiplePrecision(bits)
            limit = FloatMP(exact(0.125), precision)
            threshold = FloatMP(exact(0.000030517578125), precision)
            tighter = FloatMP(exact(0.0000152587890625), precision)
            solver.set_native_mp_sweeper(precision, degree=4, threshold=threshold)
            solver.set_native_directional_directions(FloatMPBoundsMatrix([[1, 1]], precision))
            selection = IntegrationStepSelection(limit)
            trial, trial_limit = solver.with_native_local_accuracy(
                limit, NativeMPLocalAccuracyProposal(absolute_sweep_threshold=tighter))
            self.assertEqual(trial.native_local_accuracy_settings(trial_limit).absolute_sweep_threshold, tighter)
            self.assertEqual(solver.native_local_accuracy_settings(limit).absolute_sweep_threshold, threshold)
            for symbolic in (False, True):
                with self.subTest(bits=bits, symbolic=symbolic):
                    trial.set_remainder_policy(SymbolicRemainderPolicy(8) if symbolic else IntervalRemainderPolicy())
                    first = trial.step_at_precision(request, selection)
                    self.assertIsInstance(first.native_precision(), MultiplePrecision)
                    self.assertEqual(first.native_evolve_model_mp().precision(), precision)
                    self.assertEqual(first.native_reach_mp().dimension(), 2)
                    self.assertEqual(first.has_symbolic_continuation(), symbolic)
                    self.assertEqual(first.native_symbolic_continuation_mp() is not None, symbolic)
                    point = FloatMPBoundsVector(2, FloatMPBounds(0, precision))
                    row = first.native_directional_continuations_mp()[0]
                    self.assertFalse(row.dynamically_selected)
                    self.assertTrue(refines(FloatMPBounds(0, precision), row.evolve_model(point)))
                    with self.assertRaises(ValueError):
                        first.directional_continuations()
                    # Recondition an auxiliary uniform error, independently of
                    # the physical-state budget, and continue the same invariant.
                    auxiliary = ValidatedScalarMultivariateTaylorFunctionModelMP.coordinate(
                        first.native_evolve_model_mp().domain(), 0, precision)
                    auxiliary.set_error(FloatMPError(FloatMP(exact(0.015625), precision)))
                    policy = AdaptiveReconditioningPolicyMP(AdaptiveReconditioningConfigurationMP(limit))
                    controller = CoordinatedIntegrationControllerMP(CoordinatedAccuracyConfigurationMP(
                        duration=CoordinatedDurationConfiguration(h)), trial_limit)
                    next_request = ValidatedIntegrationRequest.with_maximum_step(field, first, h)
                    accepted = controller.step_reconditioned(trial, next_request, policy, [True, True],
                        [ReconditioningAuxiliaryMapMP(auxiliary, True, tighter)])
                    self.assertEqual(accepted.decision.status, ReconditioningDecisionStatus.Ready)
                    self.assertIsNotNone(accepted.step)
                    self.assertEqual(accepted.auxiliary[0].precision(), precision)
                    self.assertEqual(accepted.initial_state.domain(), accepted.decision.plan.target_domain())
                    self.assertTrue(controller.last_attempt_summary().accepted)
                    self.assertEqual(accepted.step.native_evolve_model_mp().precision(), precision)
                    third = controller.step(trial, ValidatedIntegrationRequest.with_maximum_step(field, accepted.step, h))
                    self.assertEqual(third.native_evolve_model_mp().precision(), precision)
                    self.assertEqual(len(third.native_directional_continuations_mp()), 1)
                    self.assertTrue(controller.last_attempt_summary().accepted)
                    with self.assertRaises(ValueError):
                        trial.step(next_request)
                    wrong = MultiplePrecision(128 if bits == 53 else 53)
                    with self.assertRaises(ValueError):
                        trial.step_at_precision(next_request, IntegrationStepSelection(FloatMP(exact(0.125), wrong)))

    def test_single_integrator_interface_and_native_solvers(self):
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h = Dyadic("0.03125")
        origin = Dyadic(2)
        request = ValidatedIntegrationRequest(field, initial, h, bound, initial_time=origin)
        self.assertFalse(request.has_explicit_time())
        solvers = (TaylorSeriesIntegrator(1e-6, 8),
                   ExponentialSeriesIntegrator(tolerance=1e-6),
                   PosteriorTaylorIntegrator(tolerance=1e-6))
        for solver in solvers:
            self.assertIsInstance(solver, IntegratorInterface)
            self.assertIsInstance(solver, IntegratorBase)
            self.assertEqual(isinstance(solver, SingleFlowIntegratorBase), isinstance(solver, TaylorSeriesIntegrator))
            self.assertEqual(solver.reconditioning_strategy(), ReconditioningStrategy.KUHN)
            solver.set_reconditioning_strategy(ReconditioningStrategy.KUHN)
            self.assertEqual(solver.reconditioning_strategy(), ReconditioningStrategy.KUHN)
            result = solver.step(request)
            self.assertEqual(result.time_step(), h)
            self.assertEqual(result.initial_time(), origin)
            self.assertEqual(result.final_time(), origin + h)
            self.assertFalse(result.has_explicit_time())
            self.assertTrue(result.has_evolve_model())
            self.assertTrue(result.has_reach_models())
            self.assert_encloses(result.evolve(), 0.03125, 0.15625)
        self.assertIsInstance(TaylorMultifunctionIntegrator(), IntegratorInterface)
        self.assertIsInstance(SelectedParametricMultifunctionIntegrator(
            TaylorSeriesIntegrator(1e-6, 8),
            InputApproximation(ZeroApproximation()),
            InputApproximation(ConstantApproximation())), IntegratorInterface)

    def test_adaptive_request_preserves_origin_and_mapping(self):
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        initial = exact_box([(0.0, 0.125)])
        maximum, origin = Dyadic("0.03125"), Dyadic(2)
        request = ValidatedIntegrationRequest.with_maximum_step(field, initial, maximum, origin)
        self.assertTrue(request.step_size_is_maximum())
        self.assertFalse(request.has_bounding_box())
        with self.assertRaises(RuntimeError):
            request.bounding_box()
        solver = TaylorPicardIntegrator(1e-6)
        first = solver.step(request)
        self.assertEqual(first.initial_time(), origin)
        self.assertLessEqual(first.time_step(), maximum)
        second = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, first, maximum))
        self.assertEqual(second.initial_time(), first.final_time())
        self.assertEqual(second.evolve_model().domain(), BoxDomainType(initial))
        self.assert_encloses(second.evolve(), 0.0625, 0.1875)

    def test_directional_interval_continuation(self):
        x = EffectiveScalarMultivariateFunction.coordinate(2, 0)
        conservative = EffectiveVectorMultivariateFunction([-x, x])
        drifting = EffectiveVectorMultivariateFunction([-x, x + 1])
        initial = exact_box([(1.0, 1.125), (0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-2.0, 2.0), (-2.0, 2.0)]))
        h = Dyadic("0.125")
        solver = TaylorSeriesIntegrator(1e-6, 8)
        self.assertFalse(solver.directional_continuation_enabled())
        solver.set_dynamic_directional_continuation(True)
        self.assertIsNone(solver.affine_preconditioning())
        first = solver.step(ValidatedIntegrationRequest(conservative, initial, h, bound))
        second = solver.step(ValidatedIntegrationRequest(drifting, first, h, bound))
        self.assertFalse(second.has_affine_continuation())
        certificates = second.directional_continuations()
        self.assertEqual(len(certificates), 1)
        directional = certificates[0]
        self.assertEqual(len(directional.reach_models), len(second.reach_models()))
        self.assertEqual(directional.evolve_model.domain(), second.evolve_model().domain())
        point = FloatDPBoundsVector([1, 0], dp)
        observed = directional.evolve_model(point)
        physical = second.evolve_model()(point)
        ordinary_sum = physical[0] + physical[1]
        self.assertTrue(refines(FloatDPBounds(exact(1.125), dp), observed))
        self.assertGreater(observed.lower().raw(), ordinary_sum.lower().raw())
        self.assertLess(observed.upper().raw(), ordinary_sum.upper().raw())

    def test_explicit_directional_rows(self):
        x = EffectiveScalarMultivariateFunction.coordinate(2, 0)
        y = EffectiveScalarMultivariateFunction.coordinate(2, 1)
        field = EffectiveVectorMultivariateFunction([-x, -y])
        initial = exact_box([(1.0, 1.125), (0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-2.0, 2.0), (-2.0, 2.0)]))
        h = Dyadic("0.125")
        solver = TaylorSeriesIntegrator(1e-6, 8)
        solver.set_directional_directions(FloatDPBoundsMatrix([[1, 0], [0, 1], [1, 0]], dp))
        self.assertTrue(solver.directional_continuation_enabled())
        self.assertFalse(solver.dynamic_directional_continuation_enabled())
        first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound))
        self.assertEqual(len(first.directional_continuations()), 2)
        point = FloatDPBoundsVector([1, 0], dp)
        self.assertTrue(refines(FloatDPBounds(0, dp), first.directional_continuations()[1].evolve_model(point)))
        solver.set_directional_directions(FloatDPBoundsMatrix([[0, 1], [1, 0]], dp))
        second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
        self.assertEqual(len(second.directional_continuations()), 2)
        self.assertTrue(refines(FloatDPBounds(0, dp), second.directional_continuations()[0].evolve_model(point)))
        solver.clear_directional_directions()
        self.assertFalse(solver.directional_continuation_enabled())

    def test_configured_symbolic_remainder(self):
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h, origin = Dyadic("0.03125"), Dyadic(2)
        solver = TaylorSeriesIntegrator(1e-6, 8)
        self.assertIsInstance(solver.remainder_policy(), IntervalRemainderPolicy)
        solver.set_remainder_policy(SymbolicRemainderPolicy(8))
        self.assertEqual(solver.remainder_policy().max_generators, 8)
        request = ValidatedIntegrationRequest(field, initial, h, bound, initial_time=origin)
        first = solver.step(request)
        second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
        self.assertIsInstance(second, ValidatedIntegrationStep)
        self.assertEqual(second.initial_time(), first.final_time())
        self.assertFalse(second.has_affine_continuation())
        self.assertEqual(len(second.directional_continuations()), 0)
        symbolic = second.symbolic_continuation()
        self.assertIsNotNone(symbolic)
        self.assertEqual(symbolic.evolve_model().domain(), second.evolve_model().domain())
        self.assertEqual(len(symbolic.reach_models()), len(second.reach_models()))
        self.assertEqual(symbolic.evolve_model().remainder_policy().max_generators, 8)
        self.assert_encloses(second.evolve(), 0.0625, 0.1875)

        reduced = discard_terms(symbolic.evolve_model(), [MultiIndex([1])])
        adjusted = expose_remainder(reduced, 1)
        restarted = solver.step(ValidatedIntegrationRequest(
            field, adjusted, h, bound, initial_time=second.final_time()))
        self.assertEqual(restarted.initial_time(), second.final_time())
        self.assertEqual(restarted.symbolic_continuation().evolve_model().domain(), adjusted.domain())
        self.assert_encloses(restarted.evolve(), 0.09375, 0.21875)

        for qr in (False, True):
            if qr:
                solver.set_affine_preconditioning(AffinePreconditioningStrategy.QR, 1e-5)
            for symbolic_enabled in (False, True):
                solver.set_remainder_policy(
                    SymbolicRemainderPolicy(8) if symbolic_enabled else IntervalRemainderPolicy())
                for directional in (False, True):
                    with self.subTest(qr=qr, symbolic=symbolic_enabled, directional=directional):
                        solver.set_dynamic_directional_continuation(directional)
                        result = solver.step(ValidatedIntegrationRequest(field, restarted, h, bound))
                        self.assertEqual(result.has_affine_continuation(), qr)
                        self.assertEqual(result.symbolic_continuation() is not None, symbolic_enabled)
                        self.assertEqual(len(result.directional_continuations()), int(directional))
                        self.assert_encloses(result.evolve(), 0.125, 0.25)

        solver.set_remainder_policy(IntervalRemainderPolicy())
        interval = solver.step(ValidatedIntegrationRequest(field, result, h, bound))
        self.assertTrue(interval.has_affine_continuation())
        self.assertIsNone(interval.symbolic_continuation())
        self.assertEqual(len(interval.directional_continuations()), 1)
        self.assert_encloses(interval.evolve(), 0.15625, 0.28125)

    def test_externally_conditioned_symbolic_state(self):
        solver = TaylorSeriesIntegrator(1e-6, 8)
        factory = solver.function_factory()
        domain = BoxDomainType(exact_box([(-0.125, 0.125)]))
        s = EffectiveScalarMultivariateFunction.coordinate(1, 0)
        clock = factory.create(domain, 2 + s)
        parameters = factory.create(domain, EffectiveVectorMultivariateFunction([1 - s]))
        initial = ValidatedVectorMultivariateTaylorFunctionModelDP.identity(
            domain, ThresholdSweeperDP(dp, 0.0))
        policy = SymbolicRemainderPolicy(8)
        state = make_taylor_function_with_remainder(initial, policy)
        t = EffectiveScalarMultivariateFunction.coordinate(3, 1)
        p = EffectiveScalarMultivariateFunction.coordinate(3, 2)
        field = EffectiveVectorMultivariateFunction([t + p])
        h = Dyadic("0.03125")
        request = ValidatedIntegrationRequest.with_conditioning(field, state, clock, parameters, h)
        with self.assertRaises(ValueError):
            solver.step(request)

        solver.set_remainder_policy(policy)
        first = solver.step(request)
        next_clock = factory.create(domain, 2 + s + first.time_step())
        second = solver.step(ValidatedIntegrationRequest.with_conditioning(field, first, next_clock, parameters, h))
        self.assertEqual(second.initial_time(), Dyadic(0))
        self.assertEqual(second.evolve_model().domain(), domain)
        self.assertIsNotNone(second.symbolic_continuation())
        elapsed = FloatDPBounds(first.time_step() + second.time_step(), dp)
        expected = 3 * elapsed + elapsed * elapsed / 2
        value = second.evolve_model()(FloatDPBoundsVector([0], dp))[0]
        self.assertTrue(refines(expected, value))

    def test_configured_affine_continuation(self):
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h = Dyadic("0.03125")
        solver = GradedTaylorSeriesIntegrator(1e-6)
        self.assertIsNone(solver.affine_preconditioning())
        self.assertIs(AffinePreconditioning, AffinePreconditioningStrategy)
        for mode in (AffinePreconditioningStrategy.TRANSLATE, AffinePreconditioningStrategy.QR):
            solver.set_affine_preconditioning(mode, 1e-5)
            self.assertEqual(solver.affine_preconditioning(), mode)
            first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound))
            self.assertTrue(first.has_affine_continuation())
            second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
            self.assertTrue(second.has_affine_continuation())
            self.assertEqual(second.final_time(), h + h)
            self.assertEqual(second.evolve_model().domain(), BoxDomainType(initial))
            self.assert_encloses(second.evolve(), 0.0625, 0.1875)
            third = solver.step(ValidatedIntegrationRequest.with_maximum_step(
                field, second.evolve_model(), h, second.final_time()))
            self.assertTrue(third.has_affine_continuation())
            self.assertEqual(third.final_time(), h + h + h)
            self.assertEqual(third.evolve_model().domain(), BoxDomainType(initial))
            self.assert_encloses(third.evolve(), 0.09375, 0.21875)
            solver.clear_affine_preconditioning()
            self.assertIsNone(solver.affine_preconditioning())

    def test_equation_request_survives_temporary_function_and_solver(self):
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h = Dyadic("0.03125")
        request = ValidatedIntegrationRequest(
            EffectiveVectorMultivariateFunction([
                EffectiveScalarMultivariateFunction.constant(1, 1)]),
            initial, h, bound)
        solver = TaylorSeriesIntegrator(1e-6, 8)
        gc.collect()
        first = solver.step(request)
        self.assert_encloses(first.evolve(), 0.03125, 0.15625)
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
        self.assertEqual(second.final_time(), Dyadic("0.0625"))
        self.assert_encloses(second.evolve(), 0.0625, 0.1875)
        self.assertEqual(len(second.reach_sections(second.final_time())), 1)
        model = second.evolve_model()
        del first, second, solver
        gc.collect()
        self.assertEqual(model.domain(), BoxDomainType(initial))

    def test_structured_inclusion_retains_fields_solvers_and_input_choices(self):
        u = EffectiveScalarMultivariateFunction.coordinate(2, 1)
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h1, h2 = Dyadic("0.03125"), Dyadic("0.015625")
        # Both the field and the configured backend are Python temporaries.
        # The request retains its field; the selected solver owns a clone of its backend.
        request = ValidatedIntegrationRequest(
            ValidatedInputFieldBoxAdapterDP(
                EffectiveVectorMultivariateFunction([u]),
                BoxDomainType(exact_box([(-1.0, 1.0)])), BoxDomainType(exact_box([(-1.0, 1.0)]))),
            initial, h1, bound)
        solver = SelectedParametricMultifunctionIntegrator(
                TaylorSeriesIntegrator(1e-6, 8),
                InputApproximation(ZeroApproximation()),
                InputApproximation(ConstantApproximation()))
        gc.collect()
        first = solver.step(request)
        field = ValidatedInputFieldBoxAdapterDP(
            EffectiveVectorMultivariateFunction([u]),
            BoxDomainType(exact_box([(-1.0, 1.0)])), BoxDomainType(exact_box([(-1.0, 1.0)])))
        second = solver.step(ValidatedIntegrationRequest(field, first, h2, bound))
        self.assertEqual(second.final_time(), Dyadic("0.046875"))
        self.assert_encloses(second.evolve(), -0.046875, 0.171875)
        self.assertGreater(second.evolve_model().argument_size(), first.evolve_model().argument_size())
        self.assertTrue(second.has_reach_models())
        self.assertGreaterEqual(len(second.reach_sections(second.final_time())), 1)

    def test_graded_gronwall_configuration(self):
        solver = GradedTaylorSeriesIntegrator(0.01)
        self.assertEqual(solver.correction(), GradedTaylorSeriesCorrection.SERIES)
        self.assertEqual(solver.candidate_construction(), GradedTaylorSeriesCandidate.DIRECT)
        solver.set_minimum_spacial_order(1)
        solver.set_maximum_spacial_order(1)
        solver.set_minimum_temporal_order(1)
        solver.set_maximum_temporal_order(1)
        solver.set_correction(GradedTaylorSeriesCorrection.GRONWALL)
        self.assertEqual(solver.correction(), GradedTaylorSeriesCorrection.GRONWALL)
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        for construction in (GradedTaylorSeriesCandidate.DIRECT, GradedTaylorSeriesCandidate.TAYLOR_PATCH):
            solver.set_candidate_construction(construction)
            self.assertEqual(solver.candidate_construction(), construction)
            result = solver.step(ValidatedIntegrationRequest(field, initial, Dyadic("0.03125"), bound))
            self.assertTrue(result.has_evolve_model())
            self.assert_encloses(result.evolve(), 0.03125, 0.15625)

    def test_configured_original_affine_procedure(self):
        solver = GradedTaylorSeriesIntegrator(1e-6)
        self.assertEqual(solver.affine_bounding_coordinates(), AffineBoundingCoordinates.NATIVE)
        self.assertEqual(solver.affine_evaluation(), GradedTaylorSeriesAffineEvaluation.TRANSFORMED_FUNCTION)
        self.assertEqual(solver.affine_endpoint_evaluation(), AffineEndpointEvaluation.NATIVE_ENDPOINT)
        solver.set_minimum_spacial_order(3)
        solver.set_maximum_spacial_order(3)
        solver.set_minimum_temporal_order(3)
        solver.set_maximum_temporal_order(3)
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation.ORIGINAL_PROCEDURE)
        solver.set_affine_preconditioning(AffinePreconditioningStrategy.QR, 1e-6)
        field = EffectiveVectorMultivariateFunction([
            EffectiveScalarMultivariateFunction.constant(1, 1)])
        initial = exact_box([(0.0, 0.125)])
        h = Dyadic("0.03125")
        for coordinates in (AffineBoundingCoordinates.NATIVE, AffineBoundingCoordinates.PHYSICAL):
            solver.set_affine_bounding_coordinates(coordinates)
            self.assertEqual(solver.affine_bounding_coordinates(), coordinates)
            for endpoint in (AffineEndpointEvaluation.NATIVE_ENDPOINT, AffineEndpointEvaluation.PHYSICAL_FLOW_SECTION):
                solver.set_affine_endpoint_evaluation(endpoint)
                self.assertEqual(solver.affine_endpoint_evaluation(), endpoint)
                first = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, initial, h))
                second = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, first, h))
                self.assertTrue(second.has_affine_continuation())
                self.assertEqual(second.final_time(), h + h)
                self.assert_encloses(second.evolve(), 0.0625, 0.1875)

        solver.set_correction(GradedTaylorSeriesCorrection.GRONWALL_WITH_SERIES_FALLBACK)
        self.assertEqual(solver.gronwall_residual_evaluation_degree(), 0)
        for construction in (GradedTaylorSeriesCandidate.TAYLOR_PATCH, GradedTaylorSeriesCandidate.PHYSICAL_AFFINE_PATCH):
            solver.set_candidate_construction(construction)
            self.assertEqual(solver.candidate_construction(), construction)
            self.assertEqual(solver.correction(), GradedTaylorSeriesCorrection.GRONWALL_WITH_SERIES_FALLBACK)
            first = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, initial, h))
            second = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, first, h))
            self.assertTrue(second.has_affine_continuation())
            self.assertEqual(second.final_time(), h + h)
            self.assert_encloses(second.evolve(), 0.0625, 0.1875)
        solver.set_gronwall_residual_evaluation_degree(15)
        self.assertEqual(solver.gronwall_residual_evaluation_degree(), 15)
        first = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, initial, h))
        second = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, first, h))
        self.assertTrue(second.has_affine_continuation())
        self.assertEqual(second.final_time(), h + h)
        self.assert_encloses(second.evolve(), 0.0625, 0.1875)
        solver.set_gronwall_residual_evaluation_degree(0)
        self.assertEqual(solver.gronwall_residual_evaluation_degree(), 0)

    def test_configured_timed_equation(self):
        t = EffectiveScalarMultivariateFunction.coordinate(3, 1)
        p = EffectiveScalarMultivariateFunction.coordinate(3, 2)
        field = EffectiveVectorMultivariateFunction([t + p])
        initial = exact_box([(0.0, 0.125)])
        parameters = exact_box([(0.125, 0.25)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h = Dyadic("0.03125")
        solver = TaylorPicardIntegrator(1e-6)
        solver.set_affine_bounder(EulerBounder())
        for mode in (AffinePreconditioningStrategy.TRANSLATE, AffinePreconditioningStrategy.QR):
            solver.set_affine_preconditioning(mode, 1e-5)
            first = solver.step(ValidatedIntegrationRequest(field, initial, Dyadic("0.5"), h, parameters, bound))
            second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
            self.assertTrue(second.has_affine_continuation())
            self.assertTrue(second.has_explicit_time())
            self.assertEqual(second.constant_parameter_domain(), parameters)
            self.assertEqual(second.final_time(), Dyadic("0.5625"))
            self.assert_encloses(second.evolve(), 0.041015625, 0.173828125)

    def test_adaptive_timed_equation(self):
        t = EffectiveScalarMultivariateFunction.coordinate(3, 1)
        p = EffectiveScalarMultivariateFunction.coordinate(3, 2)
        field = EffectiveVectorMultivariateFunction([t + p])
        initial = exact_box([(0.0, 0.125)])
        parameters = exact_box([(0.125, 0.25)])
        h = Dyadic("0.03125")
        start = Dyadic("0.5")
        for solver in (TaylorPicardIntegrator(1e-6),
                       PosteriorTaylorIntegrator(tolerance=1e-6),
                       ExponentialSeriesIntegrator(tolerance=1e-6)):
            solver.set_dynamic_directional_continuation(True)
            first = solver.step(ValidatedIntegrationRequest.with_maximum_step(
                field, initial, h, start, parameters))
            second = solver.step(ValidatedIntegrationRequest.with_maximum_step(field, first, h))
            self.assertTrue(second.has_explicit_time())
            self.assertEqual(second.constant_parameter_domain(), parameters)
            self.assertEqual(second.initial_time(), first.final_time())
            self.assertGreater(second.time_step(), Dyadic(0))
            self.assertLessEqual(second.time_step(), h)
            self.assertEqual(len(second.directional_continuations()), 1)

    def test_prescribed_parameter_only_equation(self):
        p = EffectiveScalarMultivariateFunction.coordinate(2, 1)
        field = EffectiveVectorMultivariateFunction([p])
        initial = exact_box([(0.0, 0.125)])
        parameters = exact_box([(0.125, 0.25)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        h = Dyadic("0.03125")
        solver = TaylorPicardIntegrator(1e-7)
        for mode in (None, AffinePreconditioningStrategy.TRANSLATE, AffinePreconditioningStrategy.QR):
            if mode is None:
                solver.clear_affine_preconditioning()
            else:
                solver.set_affine_preconditioning(mode, 1e-6)
            first = solver.step(ValidatedIntegrationRequest(field, initial, Dyadic("0.5"), h, parameters, bound))
            second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
            self.assertTrue(second.has_explicit_time())
            self.assertEqual(second.constant_parameter_domain(), parameters)
            self.assertEqual(second.final_time(), Dyadic("0.5625"))
            self.assertEqual(second.has_affine_continuation(), mode is not None)
            self.assert_encloses(second.evolve(), 0.0078125, 0.140625)

    def test_timed_inclusion_parameters_and_absolute_time(self):
        t = EffectiveScalarMultivariateFunction.coordinate(4, 1)
        p = EffectiveScalarMultivariateFunction.coordinate(4, 2)
        u = EffectiveScalarMultivariateFunction.coordinate(4, 3)
        field = ValidatedTimedInputFieldBoxAdapterDP(
            EffectiveVectorMultivariateFunction([t + p + u]),
            BoxDomainType(exact_box([(-1.0, 1.0)])),
            IntervalDomainType(exact(0.0), exact(1.0)),
            BoxDomainType(exact_box([(0.125, 0.25)])),
            BoxDomainType(exact_box([(-0.125, 0.125)])))
        initial = exact_box([(0.0, 0.0)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        parameters = exact_box([(0.125, 0.25)])
        h = Dyadic("0.03125")
        taylor_solver = TaylorMultifunctionIntegrator()
        structured_solver = SelectedParametricMultifunctionIntegrator(TaylorSeriesIntegrator(1e-6, 8),
                InputApproximation(ZeroApproximation()), InputApproximation(ConstantApproximation()))
        for solver in (taylor_solver, structured_solver):
            for mode in (None, AffinePreconditioningStrategy.TRANSLATE, AffinePreconditioningStrategy.QR):
                if mode is None:
                    solver.clear_affine_preconditioning()
                else:
                    solver.set_affine_preconditioning(mode, 1e-6)
                first = solver.step(ValidatedIntegrationRequest(
                    field, initial, Dyadic("0.5"), h, parameters, bound))
                second = solver.step(ValidatedIntegrationRequest(field, first, h, bound))
                self.assertEqual(second.initial_time(), Dyadic("0.53125"))
                self.assertEqual(second.final_time(), Dyadic("0.5625"))
                self.assertTrue(second.has_explicit_time())
                self.assertEqual(second.constant_parameter_domain(), parameters)
                # Exact integral of t+p+u(t) for t in [1/2,9/16].
                self.assert_encloses(second.evolve(), 0.033203125, 0.056640625)
                self.assertTrue(second.has_evolve_model())
                self.assertTrue(second.has_reach_models())
                self.assertGreater(second.evolve_model().argument_size(), first.evolve_model().argument_size())
                self.assertEqual(second.has_affine_continuation(), mode is not None)

    def test_unsupported_capability_and_failed_certification_raise(self):
        u = EffectiveScalarMultivariateFunction.coordinate(2, 1)
        field = ValidatedInputFieldBoxAdapterDP(
            EffectiveVectorMultivariateFunction([u]),
            BoxDomainType(exact_box([(-1.0, 1.0)])), BoxDomainType(exact_box([(-1.0, 1.0)])))
        initial = exact_box([(0.0, 0.125)])
        bound = FloatDPUpperBox(exact_box([(-1.0, 1.0)]))
        request = ValidatedIntegrationRequest(field, initial, Dyadic("0.03125"), bound)
        solver = TaylorSeriesIntegrator(1e-6, 8)
        with self.assertRaises(ValueError):
            solver.step(request)
        with self.assertRaises(ValueError):
            SelectedParametricMultifunctionIntegrator(TaylorSeriesIntegrator(1e-6, 8),
                InputApproximation(AffineApproximation()), InputApproximation(ConstantApproximation()))
        with self.assertRaises(RuntimeError):
            TaylorMultifunctionIntegrator().step(
                ValidatedIntegrationRequest(field, initial, Dyadic("0.03125"), FloatDPUpperBox(initial)))
