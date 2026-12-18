// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <optional>
#include <utility>

#include "Options/Auto.hpp"
#include "Options/Options.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"

namespace gr::Solutions {
/*!
 * \brief Unboosted Kerr in Cartesian coordinates with a freely specified
 * separation of the inner and outer horizons in the oblate radius.
 *
 * The time coordinate is ingoing Kerr-Schild time. At fixed oblate
 * colatitude and Cartesian azimuth the old Kerr radius is
 * \f$r=M+(R-M)[s+(1-s)S(u)]\f$, with \f$s=(r_+-r_-)/D\f$.
 * The new horizons are oblate ellipsoids at \f$R=M\pm D/2\f$. Choose
 * \f$r_+-r_-\le D<2M\f$ so that both radii are positive. Both switches
 * extend by zero for \f$u\le0\f$ and one for \f$u\ge1\f$.
 *
 * - 'TransitionStart' and 'TransitionEnd' specify oblate radii
 *   \f$R_+\le R_0<R_1\f$. With \f$u=(R-R_0)/(R_1-R_0)\f$ the switch is
 *   \f$S=1/(1+\exp[1/u-1/(1-u)])\f$.
 * - 'SphericalPolynomial' specifies Euclidean radii
 *   \f$\sqrt{R_+^2+a^2}\le\rho_0<\rho_1\f$ relative to the center.
 *   With \f$u=(\rho-\rho_0)/(\rho_1-\rho_0)\f$ the switch is
 *   \f$S=u^5(126-420u+540u^2-315u^3+70u^4)\f$. Its first four
 *   derivatives vanish at the endpoints. Choose spherical shell boundaries
 *   at both radii to keep each polynomial piece within its own elements.
 *   At fixed oblate angles \f$\partial_R\rho=R/\rho\f$, so
 *   \f$\partial_R r\ge s>0\f$ throughout the transition.
 *
 * Relative to the center, the Cartesian coordinates parallel to the spin
 * are scaled by \f$r/R\f$ and those perpendicular to it by
 * \f$\sqrt{(r^2+a^2)/(R^2+a^2)}\f$ to evaluate the original solution.
 * The gap is a difference in oblate radius (also the polar coordinate
 * distance). A purely spatial map preserves the characteristic speeds along
 * the unit normal to a given stationary physical excision surface.
 * The positive-radius chart is intended for an excised, subextremal hole.
 */
class RadiallyStretchedKerrSchild : public AnalyticSolution<3>,
                                    public MarkAsAnalyticSolution {
 public:
  using Mass = KerrSchild::Mass;
  using Spin = KerrSchild::Spin;
  using Center = KerrSchild::Center;
  struct HorizonGap {
    using type = Options::Auto<double>;
    static constexpr Options::String help =
        "Full gap in oblate radius. Auto gives ordinary Kerr-Schild.";
  };
  struct TransitionStart {
    using type = double;
    static constexpr Options::String help =
        "Oblate radius where the transition to Kerr-Schild begins.";
  };
  struct TransitionEnd {
    using type = double;
    static constexpr Options::String help =
        "Oblate radius beyond which the coordinates are Kerr-Schild.";
  };
  struct SphericalPolynomial {
    using type = std::array<double, 2>;
    static constexpr Options::String help =
        "Inner and outer spherical radii for the C4 polynomial transition.";
  };
  using options = tmpl::list<
      Mass, Spin, Center, HorizonGap,
      Options::Alternatives<tmpl::list<TransitionStart, TransitionEnd>,
                            tmpl::list<SphericalPolynomial>>>;
  static constexpr Options::String help =
      "Stationary Kerr with a prescribed gap between oblate horizons.";

  RadiallyStretchedKerrSchild() = default;
  explicit RadiallyStretchedKerrSchild(CkMigrateMessage* /*msg*/) {}
  RadiallyStretchedKerrSchild(double mass, const std::array<double, 3>& spin,
                              const std::array<double, 3>& center,
                              std::optional<double> horizon_gap,
                              double transition_start, double transition_end,
                              const Options::Context& context = {});
  RadiallyStretchedKerrSchild(double mass, const std::array<double, 3>& spin,
                              const std::array<double, 3>& center,
                              std::optional<double> horizon_gap,
                              const std::array<double, 2>& spherical_polynomial,
                              const Options::Context& context = {});

  template <typename T, typename Fr, typename... Tags>
  tuples::TaggedTuple<Tags...> variables(const tnsr::I<T, 3, Fr>& x, double t,
                                         tmpl::list<Tags...> /*meta*/) const {
    if (slope_ == 1.) {
      return kerr_.variables(x, t, tmpl::list<Tags...>{});
    }
    auto fields = all_variables(x, t);
    return {std::move(get<Tags>(fields))...};
  }

  void pup(PUP::er& p);  // NOLINT

  friend bool operator==(const RadiallyStretchedKerrSchild& lhs,
                         const RadiallyStretchedKerrSchild& rhs) {
    return lhs.kerr_ == rhs.kerr_ and lhs.slope_ == rhs.slope_ and
           lhs.start_ == rhs.start_ and lhs.end_ == rhs.end_ and
           lhs.spherical_polynomial_ == rhs.spherical_polynomial_;
  }

 private:
  template <typename T, typename Fr>
  using Fields = tuples::tagged_tuple_from_typelist<tags<T, Fr>>;
  template <typename T, typename Fr>
  Fields<T, Fr> all_variables(const tnsr::I<T, 3, Fr>& x, double t) const;

  KerrSchild kerr_{};
  double slope_{1.};
  double start_{};
  double end_{};
  bool spherical_polynomial_{false};
};
}  // namespace gr::Solutions
