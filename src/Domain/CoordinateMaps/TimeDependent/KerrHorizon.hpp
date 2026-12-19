// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <optional>

#include "DataStructures/Tensor/TypeAliases.hpp"

/// \cond
namespace PUP {
class er;
}
/// \endcond

namespace domain::CoordinateMaps::TimeDependent {
/*!
 * \brief Static radial displacement for a Shape map around a Kerr hole.
 *
 * At fixed Euclidean direction \f$n\f$, let \f$h(r,n)\f$ be the distance
 * to the Kerr-Schild ellipsoid of oblate radius \f$r\f$. In the first
 * shells the target radius is \f$h(r_++x(q)(r_+-r_-),n)\f$, where \f$q\f$
 * is the grid radius and \f$x\f$ is affine in \f$q\f$. A ninth-degree
 * smoothstep blends this radius back to \f$q\f$ over the transition shells.
 *
 * Shape control follows a rescaled copy of the horizon, whereas a constant
 * Kerr radius at excision has a different eccentricity. We subtract the
 * reference Shape displacement from this profile. The live Shape and Size
 * coefficients then add it back, including any subsequent corrections.
 * The scale preserves the excision monopole. There is no frame velocity
 * from this static part.
 */
class KerrHorizon {
 public:
  KerrHorizon() = default;
  KerrHorizon(double mass, const std::array<double, 3>& dimensionless_spin,
              double excision_x, double first_shell_end_x, double inner_radius,
              double first_shell_end, double transition_start,
              double outer_radius, bool interior = false);

  double reference_scale() const { return reference_scale_; }
  double reference_polar_radius() const { return reference_scale_ * horizon_; }
  double excision_mean_radius() const;
  double inner_radius() const { return inner_; }
  double outer_radius() const { return outer_; }
  bool interior() const { return interior_; }

  /// Add the static contribution to the coordinates and/or Jacobian.
  /// The source is relative to the map center.
  template <typename T>
  void add_displacement(const std::array<T, 3>& source,
                        std::array<T, 3>* coords,
                        tnsr::Ij<T, 3, Frame::NoFrame>* jac) const;

  /// Invert the full radial map at fixed angles, including Shape and Size.
  std::optional<double> original_radius_over_radius(
      const std::array<double, 3>& target, double distortion) const;

  void pup(PUP::er& p);
  friend bool operator==(const KerrHorizon&, const KerrHorizon&) = default;

 private:
  struct Displacement {
    double value;
    double dq;
    double dmu;
  };
  Displacement displacement(double q, double mu) const;
  double mean_radius(double r) const;

  std::array<double, 3> axis_{};
  double a_{};
  double horizon_{};
  double excision_{};
  double slope_{};
  double inner_{};
  double start_{};
  double outer_{};
  double reference_scale_{};
  bool interior_{false};
};
}  // namespace domain::CoordinateMaps::TimeDependent
