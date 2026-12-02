/***************************************************************************
 *            runge_kutta_integrator.cpp
 *
 *  Copyright  2010-20  Pieter Collins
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

/** @file src/runge_kutta_integrator.cpp
 *  @brief Implement runge kutta integrator operations.
 */

#include "integration/runge_kutta_integrator.hpp"

#include <iostream>

#include "algebra/algebra.hpp"
#include "algebra/vector.hpp"
#include "function/formula.hpp"
#include "function/function.hpp"
#include "function/taylor_model.hpp"
#include "numeric/numeric.hpp"
#include "utility/container.hpp"
#include "utility/standard.hpp"

namespace Ariadne {

RungeKutta4Integrator::RungeKutta4Integrator(ApproximateDouble step_size)
    : _step_size(step_size) {
}

namespace {
template<class Evaluate>
FloatDPApproximationVector rk4_step(const Evaluate& evaluate, const FloatDPApproximationVector& x,
                                    const FloatDPApproximation& h) {
    const auto k1 = evaluate(x, FloatDPApproximation(0, dp));
    const auto k2 = evaluate(FloatDPApproximationVector(x + (h / 2) * k1), h / 2);
    const auto k3 = evaluate(FloatDPApproximationVector(x + (h / 2) * k2), h / 2);
    const auto k4 = evaluate(FloatDPApproximationVector(x + h * k3), h);
    return x + (h / 6) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}
} // namespace

FloatDPApproximationVector
    RungeKutta4Integrator::step(const ApproximateVectorMultivariateFunction& f, const FloatDPApproximationVector& x, const FloatDPApproximation& h) const {
    return rk4_step([&](const auto& point, const auto&) { return f(point); }, x, h);
}

FloatDPApproximationVector RungeKutta4Integrator::step(const ApproximateVectorMultivariateFunction& f,
                                                       const FloatDPApproximationVector& x, const FloatDPApproximation& time, const FloatDPApproximation& h) const {
    ARIADNE_PRECONDITION(f.argument_size() == x.size() + 1u && f.result_size() == x.size());
    return rk4_step([&](const auto& point, const auto& elapsed) {
        return f(join(point, FloatDPApproximationVector({time + elapsed})));
    },
                    x, h);
}

List<Pair<FloatDPApproximation, FloatDPApproximationVector> >
    RungeKutta4Integrator::evolve(const ApproximateVectorMultivariateFunction& f, const FloatDPApproximationVector& x0, const FloatDPApproximation& tmax) const {
    const FloatDPApproximation h(this->_step_size, dp);

    List<Pair<FloatDPApproximation, FloatDPApproximationVector> > res;
    FloatDPApproximation t(0.0, dp);
    FloatDPApproximationVector x = x0;

    res.push_back(make_pair(t, x));
    while (decide(t < tmax)) {
        x = this->step(f, x, h);
        t += h;
        res.push_back(make_pair(t, x));
    }
    return res;
}

} // namespace Ariadne
