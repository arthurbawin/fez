#ifndef CHNS_PROFILE_CORRECTION_H
#define CHNS_PROFILE_CORRECTION_H

#include <cahn_hilliard.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>
#include <deal.II/lac/vector_type_traits.h>

#include <cmath>
#include <vector>

/**
 * Reconstructed interfacial profile correction for the quasi-incompressible
 * CHNS model. An implicit flux C, which vanishes for the equilibrium tanh
 * profile, is added to the diffusive flux J shared by the phase and
 * continuity rows, so the affine density stays locally conserved.
 *
 * C is evaluated on phi_r = tanh(s_h), where s_h interpolates atanh of the
 * nodal phase values; the CH equation and the mobility still use phi_h.
 * Ported from chns_brunk_ten_eikelder_energy_stable (commits aaed0d9 to
 * 9c37cc6), where the derivation is documented in
 * examples/incompressible_chns/quasi_incompressible/profile_correction.tex.
 */
namespace CahnHilliard
{
  constexpr double profile_correction_tail = 1. - 0.999 * 0.999;

  struct ProfileInverse
  {
    double value;
    double derivative;
  };

  /** Inverse tanh at phase nodes, with an odd C2 continuation near +/-1.
   * The continuation has bounded positive slope, so pure phases and nodal
   * overshoots remain finite without clipping the transported phase.
   */
  inline ProfileInverse inverse_profile(const double phi)
  {
    const double cutoff = std::sqrt(1. - 0.25 * profile_correction_tail);
    if (std::abs(phi) <= cutoff)
      return {std::atanh(phi), 1. / (1. - phi * phi)};
    const double slope  = 1. / (1. - cutoff * cutoff);
    const double length = (1. - cutoff * cutoff) / cutoff;
    const double offset = std::abs(phi) - cutoff;
    return {std::copysign(std::atanh(cutoff) +
                            slope *
                              (3. * offset +
                               2. * length * std::expm1(-offset / length)),
                          phi),
            slope * (3. - 2. * std::exp(-offset / length))};
  }

  template <int dim>
  struct ProfileVariation
  {
    double                 value;
    dealii::Tensor<1, dim> gradient;
    dealii::Tensor<2, dim> hessian;
  };

  /** The correction uses phi_r=tanh(s_h), where s_h interpolates the inverse
   * phase values at the nodes. The CH equation and mobility still use phi_h.
   * Store derivatives of s_h to differentiate the reconstruction without
   * allocating another set of shape-function tables.
   */
  template <int dim>
  struct ReconstructedProfile
  {
    double                 value = 0.;
    dealii::Tensor<1, dim> inverse_gradient;
    dealii::Tensor<2, dim> inverse_hessian;

    dealii::Tensor<1, dim> gradient() const
    {
      return (1. - value * value) * inverse_gradient;
    }

    dealii::Tensor<2, dim> hessian() const
    {
      return (1. - value * value) *
             (inverse_hessian -
              2. * value * outer_product(inverse_gradient, inverse_gradient));
    }

    ProfileVariation<dim> variation(const double                  ds,
                                    const dealii::Tensor<1, dim> &dg,
                                    const dealii::Tensor<2, dim> &dh,
                                    const bool with_hessian) const
    {
      const double          first  = 1. - value * value;
      const double          second = -2. * value * first;
      ProfileVariation<dim> result{first * ds,
                                   first * dg + second * ds * inverse_gradient,
                                   {}};
      if (with_hessian)
      {
        const double third = -2. * (1. - 3. * value * value) * first;
        result.hessian =
          first * dh + second * ds * inverse_hessian +
          third * ds * outer_product(inverse_gradient, inverse_gradient) +
          second * (outer_product(dg, inverse_gradient) +
                    outer_product(inverse_gradient, dg));
      }
      return result;
    }
  };

  /** Read raw constrained phase coefficients from the current ghosted state. */
  template <int dim, typename CellIterator, typename VectorType>
  std::vector<ProfileInverse>
  profile_inverse_values(const CellIterator &cell,
                         const VectorType   &solution,
                         const unsigned int  phase_component)
  {
    const auto                                  &fe = cell->get_fe();
    std::vector<dealii::types::global_dof_index> indices(fe.n_dofs_per_cell());
    cell->get_dof_indices(indices);
    std::vector<ProfileInverse> nodal(indices.size());
    for (unsigned int j = 0; j < indices.size(); ++j)
      if (fe.system_to_component_index(j).first == phase_component)
      {
        if constexpr (!dealii::is_serial_vector<VectorType>::value)
        {
          AssertThrow(solution.in_local_range(indices[j]) ||
                        solution.has_ghost_elements(),
                      dealii::ExcMessage("Profile reconstruction requires "
                                         "locally relevant ghost values."));
#if defined(FEZ_WITH_PETSC)
          AssertThrow(solution.in_local_range(indices[j]) ||
                        solution.ghost_elements().is_element(indices[j]),
                      dealii::ExcMessage("Missing phase ghost value in "
                                         "profile reconstruction."));
#endif
        }
        nodal[j] = inverse_profile(solution[indices[j]]);
      }
    return nodal;
  }

  /** Shared cell-local reconstruction for assembly and diagnostics. */
  template <int dim>
  ReconstructedProfile<dim>
  reconstruct_profile(const std::vector<ProfileInverse>         &nodal,
                      const std::vector<double>                 &shape,
                      const std::vector<dealii::Tensor<1, dim>> &gradients)
  {
    AssertDimension(nodal.size(), shape.size());
    AssertDimension(nodal.size(), gradients.size());
    ReconstructedProfile<dim> profile;
    double                    inverse_value = 0.;
    for (unsigned int j = 0; j < nodal.size(); ++j)
    {
      inverse_value += nodal[j].value * shape[j];
      profile.inverse_gradient += nodal[j].value * gradients[j];
    }
    profile.value = std::tanh(inverse_value);
    return profile;
  }

  /** Width of the C2 positive part of the one-sided correction. */
  constexpr double profile_correction_one_sided_width = 0.1;

  struct SmoothPositivePart
  {
    double value;
    double first;
    double second;
  };

  /** C2 positive part g of b and its first two derivatives: g = 0 for
   * b <= 0, g = b for b >= width, and g = width * P(b/width) in between, with
   * P(x) = 6x^3 - 8x^4 + 3x^5, so that g, g' and g'' are continuous at both
   * ends. g and g' are non-negative.
   */
  inline SmoothPositivePart smooth_positive_part(const double b,
                                                 const double width)
  {
    if (b <= 0.)
      return {0., 0., 0.};
    if (b >= width)
      return {b, 1., 0.};
    const double x = b / width;
    return {width * x * x * x * (6. + x * (-8. + 3. * x)),
            x * x * (18. + x * (-32. + 15. * x)),
            x * (36. + x * (-96. + 60. * x)) / width};
  }

  template <int dim>
  struct ProfileCorrection
  {
    dealii::Tensor<1, dim> flux;
    double                 divergence = 0.;
  };

  /** Derivatives of the profile flux and its divergence at one quadrature
   * point. The global mobility amplitude is held constant during linearization.
   */
  template <int dim>
  struct ProfileCorrectionLinearization
  {
    dealii::Tensor<1, dim> flux_phi;
    dealii::Tensor<2, dim> flux_gradient;
    double                 divergence_phi = 0.;
    dealii::Tensor<1, dim> divergence_gradient;

    ProfileCorrection<dim>
    variation(const double                  dphi,
              const dealii::Tensor<1, dim> &dgradient,
              const dealii::Tensor<2, dim> &dhessian) const
    {
      return {dphi * flux_phi + flux_gradient * dgradient,
              divergence_phi * dphi + divergence_gradient * dgradient +
                scalar_product(flux_gradient, dhessian)};
    }
  };

  /**
   * Regularized profile flux F = a(phi)*g(b)*grad(phi), b = 1-c*q/R, where
   * q=(1-phi^2)/(sqrt(2)*epsilon), R^2=|grad(phi)|^2+beta^2*q^2 and
   * c=sqrt(1+beta^2). Thus F vanishes for the equilibrium tanh profile.
   * The C2 activation a turns the correction off near the pure phases;
   * beta regularizes the normal where the phase gradient vanishes.
   * Two-sided (default): g(b) = b. The flux then has the tangential
   * diffusivity a*b, negative where the profile is flatter than tanh.
   * One-sided: g = smooth_positive_part(b), so the flux only acts where the
   * profile is steeper than tanh (compressed), and both its tangential
   * (a*g) and normal (a*(g + 2 g' b_s |grad phi|^2)) diffusivities are
   * non-negative.
   * The caller supplies the global mobility amplitude separately.
   * When requested, compute the derivatives once for all trial functions.
   */
  template <int dim>
  ProfileCorrection<dim> evaluate_profile_correction(
    const double                         phi,
    const dealii::Tensor<1, dim>        &gradient,
    const dealii::Tensor<2, dim>        &hessian,
    const double                         epsilon,
    const bool                           compute_divergence = true,
    ProfileCorrectionLinearization<dim> *linearization      = nullptr,
    const bool                           one_sided          = false)
  {
    if (linearization)
      *linearization = {};
    constexpr double beta         = 0.05;
    constexpr double tail         = profile_correction_tail;
    const double     phase_factor = 1. - phi * phi;
    if (phase_factor <= 0.25 * tail)
      return {};

    double a = 1., da = 0., dda = 0.;
    if (phase_factor < 0.5 * tail)
    {
      const double width = 0.25 * tail;
      const double t     = (phase_factor - width) / width;
      const double dt    = -2. * phi / width;
      const double first = 30. * t * t * (t - 1.) * (t - 1.);
      a                  = t * t * t * (10. + t * (-15. + 6. * t));
      da                 = first * dt;
      if (linearization && compute_divergence)
        dda =
          60. * t * (2. * t * t - 3. * t + 1.) * dt * dt - 2. * first / width;
    }
    const double q = phase_factor / (std::sqrt(2.) * epsilon);
    const double s = gradient.norm_square();
    const double R = std::sqrt(s + beta * beta * q * q);
    const double c = std::sqrt(1. + beta * beta);
    const double b = 1. - c * q / R;
    // g(b) and its derivatives; g = b for the two-sided correction.
    const SmoothPositivePart g =
      one_sided ? smooth_positive_part(b, profile_correction_one_sided_width) :
                  SmoothPositivePart{b, 1., 0.};
    if (one_sided && b <= 0.)
      return {};
    const double           f = a * g.value;
    ProfileCorrection<dim> result;
    result.flux = f * gradient;
    if (!compute_divergence && !linearization)
      return result;

    // With F = f(phi,s)*grad(phi), s=|grad(phi)|^2, its divergence is
    // f*tr(H) + f_phi*s + 2*f_s*grad(phi).H.grad(phi).
    const double dq     = -2. * phi / (std::sqrt(2.) * epsilon);
    const double inv_R3 = 1. / (R * R * R);
    const double b_phi  = -c * dq * s * inv_R3;
    const double b_s    = 0.5 * c * q * inv_R3;
    const double g_phi  = g.first * b_phi;
    const double g_s    = g.first * b_s;
    const double f_phi  = da * g.value + a * g_phi;
    const double f_s    = a * g_s;
    const auto   Hg     = hessian * gradient;
    const double gHg    = gradient * Hg;
    if (compute_divergence)
      result.divergence = f * trace(hessian) + f_phi * s + 2. * f_s * gHg;
    if (linearization)
    {
      linearization->flux_phi = f_phi * gradient;
      linearization->flux_gradient =
        2. * f_s * outer_product(gradient, gradient);
      for (unsigned int d = 0; d < dim; ++d)
        linearization->flux_gradient[d][d] += f;
      if (compute_divergence)
      {
        const double ddq    = -2. / (std::sqrt(2.) * epsilon);
        const double inv_R5 = inv_R3 / (R * R);
        const double b_pp =
          -c * s * (ddq * inv_R3 - 3. * beta * beta * q * dq * dq * inv_R5);
        const double b_ps = -c * dq * (inv_R3 - 1.5 * s * inv_R5);
        const double b_ss = -0.75 * c * q * inv_R5;
        const double g_pp = g.second * b_phi * b_phi + g.first * b_pp;
        const double g_ps = g.second * b_phi * b_s + g.first * b_ps;
        const double g_ss = g.second * b_s * b_s + g.first * b_ss;
        const double f_pp = dda * g.value + 2. * da * g_phi + a * g_pp;
        const double f_ps = da * g_s + a * g_ps;
        const double f_ss = a * g_ss;
        linearization->divergence_phi =
          f_phi * trace(hessian) + f_pp * s + 2. * f_ps * gHg;
        linearization->divergence_gradient =
          (2. * f_s * trace(hessian) + 2. * f_ps * s + 2. * f_phi +
           4. * f_ss * gHg) *
            gradient +
          4. * f_s * Hg;
      }
    }
    return result;
  }


  /** Gradient floor of the profile flux, in 1/length units.
   * Fixed internal numerical scale; there is no user-facing parameter.
   */
  inline double profile_correction_gradient_floor(const double epsilon)
  {
    return 1e-4 / epsilon;
  }

  // Regularization of the denominator of the profile flux below.
  constexpr double profile_correction_beta = 0.05;

  /**
   * Linear gain q^2/Q^2 of the profile flux at the equilibrium profile:
   * (1 - Q/R) grad(phi) = gain * eta * grad(phi) for |grad(phi)| = q (1 + eta).
   * The correction of coefficient K restores the isoline phi at the rate
   * 2 K gain(phi) / eps^2, which is the normal strain it can hold there.
   * With the frozen normal, the gain is the weight q^2/(q^2+delta^2) of the
   * normal: beta does not enter.
   */
  inline double profile_correction_gain(const double phi,
                                        const double epsilon,
                                        const bool   frozen_normal = false)
  {
    const double q     = (1. - phi * phi) / (std::sqrt(2.) * epsilon);
    const double delta = profile_correction_gradient_floor(epsilon);
    const double beta  = frozen_normal ? 0. : profile_correction_beta;
    return q * q / ((1. + beta * beta) * q * q + delta * delta);
  }

  /**
   * Regularized profile flux F = (1-Q/R)*grad(phi), where
   * q=(1-phi^2)/(sqrt(2)*epsilon), R^2=|grad(phi)|^2+beta^2*q^2+delta^2 and
   * Q^2=(1+beta^2)*q^2+delta^2. Thus F vanishes whenever |grad(phi)|=|q|,
   * in particular for the equilibrium tanh profile, and in uniform phases.
   * beta regularizes the normal where the phase gradient vanishes, and delta is
   * the gradient floor above: the anti-diffusive slope 1-Q/R at grad(phi)=0
   * tends to zero in the pure phases instead of the q-independent value
   * 1-sqrt(1+beta^2)/beta. Beyond |phi|=1, q is replaced by zero: the flux is
   * purely diffusive there, so overshoots are never sharpened. As only q^2
   * enters, F and its divergence are continuous across |phi|=1.
   * The caller supplies the global mobility amplitude separately.
   * When requested, compute the derivatives once for all trial functions.
   */
  template <int dim>
  ProfileCorrection<dim> evaluate_regularized_profile_correction(
    const double                         phi,
    const dealii::Tensor<1, dim>        &gradient,
    const dealii::Tensor<2, dim>        &hessian,
    const double                         epsilon,
    const bool                           compute_divergence = true,
    ProfileCorrectionLinearization<dim> *linearization      = nullptr)
  {
    if (linearization)
      *linearization = {};
    constexpr double beta     = profile_correction_beta;
    constexpr double c2       = 1. + beta * beta;
    const double     delta    = profile_correction_gradient_floor(epsilon);
    const bool       interior = phi * phi < 1.;
    const double     q =
      interior ? (1. - phi * phi) / (std::sqrt(2.) * epsilon) : 0.;
    const double s = gradient.norm_square();
    const double R = std::sqrt(s + beta * beta * q * q + delta * delta);
    const double Q = std::sqrt(c2 * q * q + delta * delta);
    const double f = 1. - Q / R;
    ProfileCorrection<dim> result;
    result.flux = f * gradient;
    if (!compute_divergence && !linearization)
      return result;

    // With F = f(phi,s)*grad(phi), s=|grad(phi)|^2, its divergence is
    // f*tr(H) + f_phi*s + 2*f_s*grad(phi).H.grad(phi).
    // u=q*dq/dphi; Q_phi=c2*u/Q and R_phi=beta^2*u/R.
    const double dq     = interior ? -2. * phi / (std::sqrt(2.) * epsilon) : 0.;
    const double u      = q * dq;
    const double Q_phi  = c2 * u / Q;
    const double R_phi  = beta * beta * u / R;
    const double inv_R3 = 1. / (R * R * R);
    const double f_phi  = -Q_phi / R + Q * R_phi / (R * R);
    const double f_s    = 0.5 * Q * inv_R3;
    const auto   Hg     = hessian * gradient;
    const double gHg    = gradient * Hg;
    if (compute_divergence)
      result.divergence = f * trace(hessian) + f_phi * s + 2. * f_s * gHg;
    if (linearization)
    {
      linearization->flux_phi = f_phi * gradient;
      linearization->flux_gradient =
        2. * f_s * outer_product(gradient, gradient);
      for (unsigned int d = 0; d < dim; ++d)
        linearization->flux_gradient[d][d] += f;
      if (compute_divergence)
      {
        // Only the second phi-derivative jumps at |phi|=1.
        const double ddq    = interior ? -2. / (std::sqrt(2.) * epsilon) : 0.;
        const double inv_R5 = inv_R3 / (R * R);
        const double du     = dq * dq + q * ddq;
        const double Q_pp   = c2 * du / Q - c2 * c2 * u * u / (Q * Q * Q);
        const double R_pp =
          beta * beta * du / R - std::pow(beta, 4) * u * u * inv_R3;
        const double f_pp = -Q_pp / R + 2. * Q_phi * R_phi / (R * R) +
                            Q * R_pp / (R * R) -
                            2. * Q * R_phi * R_phi * inv_R3;
        const double f_ps = 0.5 * Q_phi * inv_R3 - 1.5 * Q * R_phi * inv_R3 / R;
        const double f_ss = -0.75 * Q * inv_R5;
        linearization->divergence_phi =
          f_phi * trace(hessian) + f_pp * s + 2. * f_ps * gHg;
        linearization->divergence_gradient =
          (2. * f_s * trace(hessian) + 2. * f_ps * s + 2. * f_phi +
           4. * f_ss * gHg) *
            gradient +
          4. * f_s * Hg;
      }
    }
    return result;
  }

  /**
   * Normal of the profile flux taken from the previous time step: direction
   * e = g/|g| of the phase gradient g there, weight w = |g|^2/(|g|^2+delta^2)
   * and their gradients from the Hessian of the same state. The weight
   * switches the flux off where the gradient falls below the floor delta.
   */
  template <int dim>
  struct FrozenNormal
  {
    dealii::Tensor<1, dim> direction;
    double                 weight = 0.;
    // direction_gradient[i][j] = d e_i / d x_j.
    dealii::Tensor<2, dim> direction_gradient;
    dealii::Tensor<1, dim> weight_gradient;
  };

  template <int dim>
  FrozenNormal<dim> frozen_normal(const dealii::Tensor<1, dim> &gradient,
                                  const dealii::Tensor<2, dim> &hessian,
                                  const double                  epsilon,
                                  const bool with_gradients = true)
  {
    FrozenNormal<dim> result;
    const double      s2 = gradient.norm_square();
    if (s2 == 0.)
      return result;
    const double delta2 =
      std::pow(profile_correction_gradient_floor(epsilon), 2);
    const double s   = std::sqrt(s2);
    result.direction = gradient / s;
    result.weight    = s2 / (s2 + delta2);
    if (with_gradients)
    {
      // grad(e) = (I - e e) H / |g| and grad(w) = 2 delta^2 H g / (|g|^2 +
      // delta^2)^2.
      dealii::Tensor<2, dim> projector = dealii::unit_symmetric_tensor<dim>();
      projector -= dealii::outer_product(result.direction, result.direction);
      result.direction_gradient = projector * hessian / s;
      result.weight_gradient =
        2. * delta2 / ((s2 + delta2) * (s2 + delta2)) * (hessian * gradient);
    }
    return result;
  }

  /**
   * Profile flux with the frozen normal of the previous step:
   * F = w (grad(phi).e - q(phi)) e, with q = (1-phi^2)/(sqrt(2)*epsilon).
   * It vanishes on the tanh profile along e, like the flux above. As e no
   * longer depends on the unknown, F is a diffusion along e only (tensor
   * w e e, never negative) plus a compression q(phi) e. The flux above has the
   * tangential diffusion (1-Q/R) instead, negative wherever |grad(phi)| < q:
   * anti-diffusive along a stretched interface or a filament core, where it
   * makes the implicit step ill-conditioned. q is continued smoothly beyond
   * |phi|=1, where the compression pushes overshoots back to the interface,
   * so that F is smooth in phi.
   */
  template <int dim>
  ProfileCorrection<dim> evaluate_frozen_normal_correction(
    const double                         phi,
    const dealii::Tensor<1, dim>        &gradient,
    const dealii::Tensor<2, dim>        &hessian,
    const double                         epsilon,
    const FrozenNormal<dim>             &normal,
    const bool                           compute_divergence = true,
    ProfileCorrectionLinearization<dim> *linearization      = nullptr)
  {
    if (linearization)
      *linearization = {};
    const double c    = 1. / (std::sqrt(2.) * epsilon);
    const double q    = c * (1. - phi * phi);
    const double dq   = -2. * c * phi;
    const double ddq  = -2. * c;
    const auto  &e    = normal.direction;
    const double w    = normal.weight;
    const double ge   = gradient * e;
    const double gap  = ge - q;
    const double tr_e = trace(normal.direction_gradient);
    const auto   de_e = normal.direction_gradient * e;
    const double dw_e = normal.weight_gradient * e;

    ProfileCorrection<dim> result;
    result.flux = w * gap * e;
    // div(F) = gap grad(w).e + w (e.H.e + g.grad(e).e - q' g.e) + w gap div(e).
    if (compute_divergence)
      result.divergence = gap * dw_e +
                          w * (e * (hessian * e) + gradient * de_e - dq * ge) +
                          w * gap * tr_e;
    if (linearization)
    {
      linearization->flux_phi      = -w * dq * e;
      linearization->flux_gradient = w * dealii::outer_product(e, e);
      if (compute_divergence)
      {
        linearization->divergence_phi =
          -dq * dw_e - w * ddq * ge - w * dq * tr_e;
        linearization->divergence_gradient =
          (dw_e - w * dq + w * tr_e) * e + w * de_e;
      }
    }
    return result;
  }

  // Evaluate the enhanced correction on the transported phase field.
  template <int dim>
  ProfileCorrection<dim> enhanced_profile_correction(
    double                               phi,
    const dealii::Tensor<1, dim>        &gradient,
    const dealii::Tensor<2, dim>        &hessian,
    double                               epsilon,
    const FrozenNormal<dim>             *normal,
    bool                                 divergence,
    ProfileCorrectionLinearization<dim> *linearization = nullptr)
  {
    if (normal)
      return evaluate_frozen_normal_correction(
        phi, gradient, hessian, epsilon, *normal, divergence, linearization);
    return evaluate_regularized_profile_correction(
      phi, gradient, hessian, epsilon, divergence, linearization);
  }

  /**
   * Constant amplitude of the correction flux:
   *   2 * strength * sigma~ / eps * M_ref,
   * with M_ref = mobility (constant law) or m0 eps^2 (degenerate_absolute).
   * M_ref is the base mobility: the density compensation, if enabled, does
   * not scale the correction. No quadrature maximum or state-dependent
   * scaling is involved.
   */
  template <int dim>
  inline double
  profile_correction_amplitude(const Parameters::CahnHilliard<dim> &param)
  {
    if (!param.enable_profile_correction)
      return 0.;
    AssertThrow(is_quasi_incompressible_model(param),
                dealii::ExcMessage("Profile correction is only implemented for "
                                   "CHNS model = quasi_incompressible."));
    AssertThrow(param.epsilon_interface > 0. && param.surface_tension > 0.,
                dealii::ExcMessage("Profile correction requires positive "
                                   "interface thickness and surface tension."));
    using Model = typename Parameters::CahnHilliard<dim>::MobilityModel;
    const double reference =
      param.mobility_model == Model::degenerate_absolute ?
        param.degenerate_absolute_mobility_prefactor * param.epsilon_interface *
          param.epsilon_interface :
        param.mobility;
    return 2. * param.profile_correction_strength *
           (sigma_tilde_from_surface_tension(param) / param.epsilon_interface) *
           reference;
  }

} // namespace CahnHilliard

#endif
