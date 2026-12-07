/***************************************************************************
 *            src/directional_flow_chart.hpp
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

/** @file src/directional_flow_chart.hpp
 *  @brief Experimental fixed-chart continuation with a certified directional coordinate.
 */
#ifndef ARIADNE_DIRECTIONAL_FLOW_CHART_HPP
#define ARIADNE_DIRECTIONAL_FLOW_CHART_HPP

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "directional_flow_certificate.hpp"
#include "integration/validated_integration_request.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Experimental direction for a general, possibly nonsingular field.
//! \details Prefer the existing near-null selector. Otherwise compare
//! every two-coordinate sum and difference by the L1 norm of l*J,
//! with global scaling to avoid overflow. This deliberately inexpensive
//! heuristic is NOT a certificate or a claim of conservation. Unit
//! dyadic weights give an exact invertible chart. No model-specific row.
//! A full-rank field can have no useful direction; measure that explicitly.
inline std::optional<Matrix<FloatDPBounds>> choose_chart_direction(
    const Matrix<FloatDPBounds>& linear) {
    using X = FloatDPBounds;
    const auto near_null = choose_near_null_direction(linear);
    if (near_null.has_value()) {
        return near_null;
    }
    const SizeType n = linear.row_size();
    if (n < 2u || linear.column_size() != n) {
        return std::nullopt;
    }
    double scale = 0.0;
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = linear[i][j];
            if (!finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                return std::nullopt;
            }
            scale = std::max(scale, std::abs(entry.lower_raw().get_d()));
        }
    }
    if (!(scale > 0.0)) {
        return std::nullopt;
    }
    double best = std::numeric_limits<double>::infinity();
    std::optional<Matrix<X>> result;
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = i + 1u; j != n; ++j) {
            for (const int sign: {-1, 1}) {
                double score = 0.0;
                for (SizeType k = 0u; k != n; ++k) {
                    score += std::abs(linear[i][k].lower_raw().get_d() / scale +
                                      sign * linear[j][k].lower_raw().get_d() / scale);
                }
                if (score < best) {
                    best = score;
                    Matrix<X> candidate(1u, n, X(0u, dp));
                    candidate[0u][i] = X(1u, dp);
                    candidate[0u][j] = X(sign, dp);
                    result = std::move(candidate);
                }
            }
        }
    }
    return result;
}

//! \brief Fixed exact linear chart replacing one state coordinate by l*x.
//! \details Require a unit pivot in the point row. The inverse is the
//! identity except for that row, which has negative off-pivot weights and
//! unit diagonal. Both matrices are exact dyadic point matrices. This
//! construction never assumes the direction is a conserved quantity.
class DirectionalFlowChart {
  public:
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using X = FloatDPBounds;

    explicit DirectionalFlowChart(const Matrix<X>& direction)
        : _direction(direction), _forward(direction.column_size(), direction.column_size(), X(0u, dp)),
          _inverse(_forward), _pivot(direction.column_size()) {
        const SizeType n = direction.column_size();
        const FloatDP one(1u, dp);
        if (n == 0u || direction.row_size() != 1u) {
            throw std::invalid_argument("Directional chart requires a nonempty row");
        }
        for (SizeType i = 0u; i != n; ++i) {
            const X weight = direction[0u][i];
            if (!finite_interval(weight) || weight.lower_raw() != weight.upper_raw()) {
                throw std::invalid_argument("Directional chart requires finite point weights");
            }
            if (_pivot == n && weight.lower_raw() == one) {
                _pivot = i;
            }
            _forward[i][i] = X(one);
            _inverse[i][i] = X(one);
        }
        if (_pivot == n) {
            throw std::invalid_argument("Directional chart requires a positive unit pivot");
        }
        for (SizeType j = 0u; j != n; ++j) {
            _forward[_pivot][j] = direction[0u][j];
            if (j != _pivot) {
                _inverse[_pivot][j] = -direction[0u][j];
            }
        }
    }

    SizeType pivot() const { return _pivot; }
    const Matrix<X>& direction() const { return _direction; }
    const Matrix<X>& inverse() const { return _inverse; }

    //! \brief Encode a physical patch, including all its native errors.
    P encode(const P& physical) const {
        return coefficient_matrix_product(_forward, physical);
    }

    //! \brief Materialize a conservative physical patch without altering the chart.
    P physical(const P& coordinates) const {
        return coefficient_matrix_product(_inverse, coordinates);
    }

    //! \brief Evaluate a linear physical observable directly in chart coordinates.
    //! \details Never box the physical components before applying the row.
    P observable(const Matrix<X>& row, const P& coordinates) const {
        const Matrix<X> projected(row * _inverse);
        return coefficient_matrix_product(projected, coordinates);
    }

  private:
    Matrix<X> _direction;
    Matrix<X> _forward;
    Matrix<X> _inverse;
    SizeType _pivot;
};

//! \brief A chart-valued tube and independently composed endpoint.
//! \details The coordinate maps share the original arguments. The
//! chart inverse, not their componentwise physical box, defines the
//! represented set. No common physical step is fabricated from them.
struct DirectionalChartStep {
    std::vector<DirectionalFlowChart::P> reaches;
    DirectionalFlowChart::P endpoint;
    bool endpoint_integral_used = true;
};

//! \brief Replace a single output model by the old directional map plus a certified integral.
//! \details A genuine signed interval increment is added in validated
//! Taylor arithmetic. For a conservative field no exact-zero assumption
//! is made. The other coordinates retain the independently composed
//! ordinary flow bounds. The two certificates hold for the same exact
//! trajectory and original parameter, hence their conjunction is sound.
inline DirectionalFlowChart::P directional_chart_update(
    DirectionalFlowChart::P physical,
    DirectionalFlowChart::P previous,
    SizeType pivot,
    const FloatDPBounds& increment) {
    if (not(physical.domain() == previous.domain()) ||
        physical.result_size() != previous.result_size() ||
        pivot >= physical.result_size() || !finite_interval(increment)) {
        throw std::invalid_argument("Incompatible directional coordinate update");
    }
    const auto sweeper = physical.model(pivot).sweeper();
    previous.set_properties(sweeper);
    const auto change = ValidatedTaylorModelDP::constant(
        physical.argument_size(), increment, sweeper);
    physical.model(pivot) = previous.model(pivot) + change;
    return physical;
}

//! \brief Continue a validated autonomous step in fixed chart coordinates.
//! \pre Local maps and integral certificate certify the same physical
//! field, initial domain, and direction. The caller must compute the
//! certificate from this very step. The previous chart map must
//! represent the carried physical state in that initial domain.
//! \details Ordinary composition on a conservative inverse image supplies
//! all nonpivot coordinates. The pivot is propagated independently by
//! integrating its derivative on the certified tube, not by projecting
//! the rounded local endpoint polynomial. Every reach patch uses the
//! same previous chart, never the preceding slab's endpoint.
inline DirectionalChartStep compose_directional_chart_step(
    const DirectionalFlowChart& chart,
    const DirectionalFlowChart::P& previous,
    const ValidatedIntegrationStep& local,
    const DirectionalFlowCertificate& certificate,
    bool prefer_smaller_error = false) {
    using P = DirectionalFlowChart::P;
    const auto physical = chart.physical(previous);
    const auto composed = compose_validated_flow_step(local,
                                                      ValidatedVectorMultivariateFunctionPatch(physical));
    if (composed.reach_models().size() != certificate.tube_increments.size() ||
        !composed.reach_time_index().has_value() ||
        composed.reach_time_index().value() != previous.argument_size()) {
        throw std::invalid_argument("Incompatible directional chart reach partition");
    }
    const auto native = [](const ValidatedVectorMultivariateFunctionPatch& patch) -> const P& {
        const auto* result = dynamic_cast<const P*>(patch.raw_pointer());
        if (result == nullptr) {
            throw std::invalid_argument("Directional chart requires native DP Taylor patches");
        }
        return *result;
    };
    // A nonconservative field can have a large, parameter-dependent
    // increment. Replacing the projected ordinary map by a uniform
    // integral then destroys dependence on the original arguments.
    // In the guarded experiment compare two independently certified
    // coordinate models and retain the one with smaller native error.
    // This is a selection heuristic, not a proof of smaller range.
    const auto update = [&](const P& ordinary, const P& prior,
                            const FloatDPBounds& increment, bool& used_integral) {
        auto updated = directional_chart_update(ordinary, prior, chart.pivot(), increment);
        used_integral = true;
        if (prefer_smaller_error) {
            const auto projected = coefficient_matrix_product(chart.direction(), ordinary);
            if (projected.model(0u).error().raw() < updated.model(chart.pivot()).error().raw()) {
                updated.model(chart.pivot()) = projected.model(0u);
                used_integral = false;
            }
        }
        return updated;
    };
    std::vector<P> reaches;
    reaches.reserve(composed.reach_models().size());
    SizeType index = 0u;
    for (const auto& model: composed.reach_models()) {
        const auto domain = model.domain();
        const auto lifted = embed(previous, domain[previous.argument_size()]);
        bool used_integral = false;
        reaches.push_back(update(native(model), lifted, certificate.tube_increments[index],
                                 used_integral));
        ++index;
    }
    bool endpoint_integral_used = false;
    auto endpoint = update(native(composed.evolve_model()), previous,
                           certificate.endpoint_increment, endpoint_integral_used);
    return {std::move(reaches), std::move(endpoint), endpoint_integral_used};
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_DIRECTIONAL_FLOW_CHART_HPP
