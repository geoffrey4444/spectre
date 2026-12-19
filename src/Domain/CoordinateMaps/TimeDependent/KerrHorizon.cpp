// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/CoordinateMaps/TimeDependent/KerrHorizon.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <pup.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "NumericalAlgorithms/RootFinding/TOMS748.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/EqualWithinRoundoff.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace domain::CoordinateMaps::TimeDependent {
namespace {
struct Ellipsoid {
  double radius;
  double dr;
  double dmu;
};

// mu is the cosine of the Euclidean polar angle about the spin axis.
Ellipsoid ellipsoid(const double r, const double a, const double mu) {
  const double perpendicular = 1. / (square(r) + square(a));
  const double parallel = 1. / square(r);
  const double m = square(mu);
  const double h = 1. / sqrt((1. - m) * perpendicular + m * parallel);
  return {
      h,
      cube(h) * r * ((1. - m) * square(perpendicular) + m * square(parallel)),
      cube(h) * mu * (perpendicular - parallel)};
}
}  // namespace

KerrHorizon::KerrHorizon(const double mass,
                         const std::array<double, 3>& dimensionless_spin,
                         const double excision_x,
                         const double first_shell_end_x,
                         const double inner_radius,
                         const double first_shell_end,
                         const double transition_start,
                         const double outer_radius, const bool interior)
    : inner_(inner_radius),
      start_(transition_start),
      outer_(outer_radius),
      interior_(interior) {
  const auto& [x, y, z] = dimensionless_spin;
  const double chi = std::hypot(x, y, z);
  if (not(mass > 0. and std::isfinite(mass) and chi < 1. and
          -1. < excision_x and excision_x < 0. and first_shell_end_x > 0. and
          0. < inner_ and inner_ < first_shell_end and
          first_shell_end <= start_ and start_ < outer_ and
          std::isfinite(outer_))) {
    ERROR(
        "KerrHorizon requires positive mass, subextremal spin, "
        "-1 < ExcisionX < 0 < FirstShellEndX and ordered positive grid radii "
        "InnerRadius < first partition <= TransitionStart < shape outer "
        "radius.");
  }
  axis_ = chi == 0. ? std::array{0., 0., 1.}
                    : std::array{x / chi, y / chi, z / chi};
  a_ = mass * chi;
  const double gap = 2. * mass * sqrt((1. - chi) * (1. + chi));
  horizon_ = mass + 0.5 * gap;
  excision_ = horizon_ + gap * excision_x;
  slope_ = gap * (first_shell_end_x - excision_x) / (first_shell_end - inner_);
  // The largest h is at the equator. By convexity, checking both endpoints
  // guarantees q >= h throughout the taper, so the switch adds a nonnegative
  // term to the radial derivative. The interior cubic must also be monotone.
  for (const double q : {start_, outer_}) {
    if (not(std::hypot(excision_ + slope_ * (q - inner_), a_) <= q)) {
      ERROR(
          "KerrHorizon would compress the taper. Increase TransitionStart "
          "or reduce FirstShellEndX.");
    }
  }
  if (not(3. * excision_ > 2. * inner_)) {
    ERROR(
        "KerrHorizon needs a smaller InnerRadius for an invertible "
        "interior excision map.");
  }
  reference_scale_ = mean_radius(excision_) / mean_radius(horizon_);
}

double KerrHorizon::mean_radius(const double r) const {
  return a_ == 0. ? r : std::hypot(r, a_) * std::asinh(a_ / r) / (a_ / r);
}

double KerrHorizon::excision_mean_radius() const {
  return mean_radius(excision_);
}

KerrHorizon::Displacement KerrHorizon::displacement(const double q,
                                                    const double mu) const {
  const auto reference = ellipsoid(horizon_, a_, mu);
  const double reference_shift = reference_scale_ * reference.radius - inner_;
  const double reference_dmu = reference_scale_ * reference.dmu;
  if (interior_) {
    // Match SphereTransition's cubic continuation inside the excision sphere.
    const auto surface = ellipsoid(excision_, a_, mu);
    const double shift = surface.radius - inner_ - reference_shift;
    const double t = q / inner_;
    return {cube(t) * shift, 3. * square(t) * shift / inner_,
            cube(t) * (surface.dmu - reference_dmu)};
  }
  const auto h = ellipsoid(excision_ + slope_ * (q - inner_), a_, mu);
  const double width = outer_ - start_;
  const double u = std::clamp((q - start_) / width, 0., 1.);
  // Evaluate the smaller tail of the degree-nine switch directly.
  const double v = std::min(u, 1. - u);
  const double s = cube(v) * square(v) *
                   (126. + v * (-420. + v * (540. + v * (-315. + 70. * v))));
  const double keep = u <= 0.5 ? 1. - s : s;
  const double ds = 630. * square(square(u * (1. - u))) / width;
  const double f = (outer_ - q) / (outer_ - inner_);
  return {keep * (h.radius - q) - f * reference_shift,
          keep * (slope_ * h.dr - 1.) - ds * (h.radius - q) +
              reference_shift / (outer_ - inner_),
          keep * h.dmu - f * reference_dmu};
}

template <typename T>
void KerrHorizon::add_displacement(
    const std::array<T, 3>& source, std::array<T, 3>* const coords,
    tnsr::Ij<T, 3, Frame::NoFrame>* const jac) const {
  for (size_t k = 0; k < get_size(source[0]); ++k) {
    const double x = get_element(source[0], k);
    const double y = get_element(source[1], k);
    const double z = get_element(source[2], k);
    const double q = sqrt(square(x) + square(y) + square(z));
    if (q == 0.) {
      continue;
    }
    const std::array<double, 3> n{x / q, y / q, z / q};
    const double mu = n[0] * axis_[0] + n[1] * axis_[1] + n[2] * axis_[2];
    const auto delta = displacement(q, mu);
    for (size_t i = 0; i < 3; ++i) {
      const double ni = gsl::at(n, i);
      if (coords != nullptr) {
        get_element(gsl::at(*coords, i), k) += ni * delta.value;
      }
      if (jac != nullptr) {
        for (size_t j = 0; j < 3; ++j) {
          const double nj = gsl::at(n, j);
          // Differentiate n^i Delta(q,mu) along Cartesian grid direction j.
          get_element(jac->get(i, j), k) +=
              (delta.value / q) * ((i == j ? 1. : 0.) - ni * nj) +
              ni * (delta.dq * nj +
                    delta.dmu * (gsl::at(axis_, j) - mu * nj) / q);
        }
      }
    }
  }
}

std::optional<double> KerrHorizon::original_radius_over_radius(
    const std::array<double, 3>& target, const double distortion) const {
  const auto& [x, y, z] = target;
  const double radius = std::hypot(x, y, z);
  if (radius == 0.) {
    return interior_ ? std::optional{1.} : std::nullopt;
  }
  const double mu = (x * axis_[0] + y * axis_[1] + z * axis_[2]) / radius;
  const auto residual = [this, mu, distortion, radius](const double q) {
    const double f =
        interior_ ? cube(q / inner_) : (outer_ - q) / (outer_ - inner_);
    return q - f * distortion + displacement(q, mu).value - radius;
  };
  const double lower = interior_ ? 0. : inner_;
  const double upper = interior_ ? inner_ : outer_;
  const double at_lower = residual(lower);
  const double at_upper = residual(upper);
  if (lower > 0. and equal_within_roundoff(at_lower, 0., 1.e-14, outer_)) {
    return lower / radius;
  }
  if (equal_within_roundoff(at_upper, 0., 1.e-14, outer_)) {
    return upper / radius;
  }
  if (at_lower > 0. or at_upper < 0.) {
    return std::nullopt;
  }
  const auto q =
      RootFinder::toms748(residual, lower, upper, 1.e-15 * inner_, 1.e-15);
  if (not q.has_value()) {
    return std::nullopt;
  }
  return q.value() / radius;
}

void KerrHorizon::pup(PUP::er& p) {
  p | axis_;
  p | a_;
  p | horizon_;
  p | excision_;
  p | slope_;
  p | inner_;
  p | start_;
  p | outer_;
  p | reference_scale_;
  p | interior_;
}

template void KerrHorizon::add_displacement(
    const std::array<double, 3>&, std::array<double, 3>*,
    tnsr::Ij<double, 3, Frame::NoFrame>*) const;
template void KerrHorizon::add_displacement(
    const std::array<DataVector, 3>&, std::array<DataVector, 3>*,
    tnsr::Ij<DataVector, 3, Frame::NoFrame>*) const;
}  // namespace domain::CoordinateMaps::TimeDependent
