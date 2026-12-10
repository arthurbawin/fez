#ifndef QUASI_INCOMPRESSIBLE_CHNS_ASSEMBLER_H
#define QUASI_INCOMPRESSIBLE_CHNS_ASSEMBLER_H

#include <assembly/assembler.h>
#include <cahn_hilliard.h>
#include <chns_surface_tension.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <parameter_reader.h>
#include <stabilization_tools.h>

#include <cmath>
#include <vector>

namespace Assembly
{
  namespace IncompressibleCHNS
  {
    /**
     * Energy-stable Galerkin scheme for the quasi-incompressible
     * Cahn-Hilliard Navier-Stokes model with mass-averaged velocity v.
     *
     * Notation: phase 0 (phi = 1) has density rho_1 and viscosity eta_1,
     * phase 1 (phi = -1) has rho_2 and eta_2, and
     *
     *   rho(phi)  = (1+phi)/2 rho_1 + (1-phi)/2 rho_2   (affine density),
     *   rho~, eta~: the same laws evaluated at clip(phi, -1, 1),
     *   alpha     = (rho_2 - rho_1) / (rho_1 + rho_2),
     *   sigma~    = 3 sigma / (2 sqrt(2)),
     *   J         = M(phi) (grad mu + alpha grad p)     (diffusive flux).
     *
     * With BDF1, the unknowns (v, p, phi, mu)^{n+1} satisfy, for all test
     * functions (z, q, psi, chi):
     *
     *   momentum:
     *     (rho~(phi^n) (v - v^n)/dt + (rho~(phi) - rho~(phi^n))/(2 dt) v, z)
     *     + 1/2 (rho(phi) (v.grad) v, z) - 1/2 (rho(phi) (v.grad) z, v)
     *     + (eta~(phi) (grad v + grad v^T), grad z)
     *     - 2/d (eta~(phi) div v, div z)
     *     - (p, div z) + (phi grad mu, z) - (rho(phi) g, z) = 0,
     *
     *   continuity:
     *     -(div v, q) - alpha (J, grad q) = 0,
     *
     *   phase:
     *     ((phi - phi^n)/dt, psi) - (phi v, grad psi) + (J, grad psi) = 0,
     *
     *   potential:
     *     (mu, chi) - sigma~/eps (F'(phi, phi^n), chi)
     *     - sigma~ eps (grad phi, grad chi) = 0,
     *
     * where every coefficient without superscript is evaluated at t^{n+1} and
     * F'(a, b) = (a + b)(a^2 + b^2 - 2)/4 is the exact divided difference of
     * F(s) = (s^2 - 1)^2/4. Testing with (v, p, mu, phi - phi^n) gives the
     * discrete energy identity documented in
     * examples/incompressible_chns/quasi_incompressible/README.md.
     *
     * The convective terms cancel for z = v, and the continuity row is the
     * opposite of the strong equation, to keep the usual symmetric Stokes
     * pressure-velocity block.
     *
     * BDF2 variant (no proved energy inequality): the inertia becomes
     * c0 rho~ v + sqrt(rho~) sum_{i>=1} c_i sqrt(rho~^{n+1-i}) v^{n+1-i}, i.e.
     * the BDF2 derivative of sqrt(rho~) v multiplied by sqrt(rho~), and the
     * potential uses the implicit F'(phi) = phi^3 - phi.
     *
     * Optional residual-based stabilization (SUPG/PSPG, see
     * stabilization_residual()) adds element terms built on the strong
     * residuals of the momentum and phase equations. It is consistent, but
     * the discrete energy identity above then holds only up to the work of
     * these terms.
     *
     * Optional profile correction (chns_profile_correction.h): J is replaced
     * by J + C in the continuity and phase rows. The energy identity then
     * contains the work dt (C, grad mu + alpha grad p). Two variants:
     * - reconstructed: C is evaluated on the nodal tanh reconstruction of
     *   phi. It is incompatible with the tracer SUPG, whose strong residual
     *   would need div C.
     * - enhanced (subsection "profile correction"): C is the regularized
     *   flux evaluated on phi_h itself, with an optional frozen normal and
     *   strain scaling. The tracer SUPG residual then contains -div C.
     *
     * Combining the phase and continuity rows gives
     * Dphi/Dt = (rho/rho_bar) div(J + C): in the light phase the correction is
     * throttled like J (rho/rho_bar = 0.002 in the gas at a density ratio of
     * 1000). With "in continuity = false" (enhanced correction with frozen
     * normal), C enters the phase row only:
     *
     *   continuity: -(div v, q) - alpha (J, grad q) = 0,
     *   phase:      ((phi - phi^n)/dt, psi) - (phi v, grad psi)
     *               + (J + C, grad psi) = 0,
     *
     * so that Dphi/Dt = (rho/rho_bar) div J + div C. beta (phase) + rho_bar
     * (continuity) then gives d rho/dt + div(rho v - beta C) = 0, beta =
     * rho'(phi): the momentum is convected by this mass flux in skew form,
     *
     *   - beta/2 [((grad v) C, z) - ((grad z) C, v)],
     *
     * which does no work on v. The energy identity contains the work
     * dt (C, grad mu - beta g) instead of dt (C, grad mu + alpha grad p).
     * The physical flux J and its coupling are unchanged.
     */
    namespace EnergyStable
    {
      using namespace dealii;

      /**
       * A state, test function, or Newton direction at one quadrature point.
       * Velocity gradients follow deal.II: (grad v)_ij = d_j v_i.
       */
      template <int dim>
      struct Field
      {
        Tensor<1, dim> velocity;
        Tensor<2, dim> velocity_gradient;
        double         pressure = 0.;
        Tensor<1, dim> pressure_gradient;
        double         phase = 0.;
        Tensor<1, dim> phase_gradient;
        double         potential = 0.;
        Tensor<1, dim> potential_gradient;
        // Second derivatives, only used by the strong residuals of the
        // stabilization terms (zero otherwise).
        Tensor<1, dim> velocity_laplacian  = {};
        Tensor<1, dim> velocity_grad_div   = {};
        double         pressure_laplacian  = 0.;
        double         potential_laplacian = 0.;
        Tensor<2, dim> phase_hessian       = {};
        // Directions only: variation of the profile correction flux C along
        // this shape function (zero without profile correction).
        Tensor<1, dim> profile_flux_variation       = {};
        double         profile_divergence_variation = 0.;
      };

      /**
       * Exact divided difference (F(a) - F(b)) / (a - b) of
       * F(s) = (s^2 - 1)^2 / 4, extended continuously to a = b. The polynomial
       * form also avoids cancellation when a ~ b.
       */
      inline double averaged_potential_derivative(const double a,
                                                  const double b)
      {
        return 0.25 * (a + b) * (a * a + b * b - 2.);
      }

      /**
       * Derivative of averaged_potential_derivative() with respect to a.
       */
      inline double averaged_potential_second_derivative(const double a,
                                                         const double b)
      {
        return 0.25 * (3. * a * a + 2. * a * b + b * b - 2.);
      }

      /**
       * Material coefficients and frozen history at one quadrature point.
       */
      template <int dim>
      struct PointData
      {
        // Affine density rho(phi) and its derivative.
        double density, density_derivative;
        // TEST ONLY: mass-balance continuity row, see residual().
        bool   mass_continuity = false;
        double mean_density    = 1.;
        // Positive extension rho~(phi), its derivative, and rho~(phi^n).
        double positive_density, positive_density_derivative,
          old_positive_density;
        // Positive viscosity extension eta~(phi) and its derivative.
        double viscosity, viscosity_derivative;
        double mobility, mobility_derivative;
        double mobility_second_derivative = 0.;
        // Continuous extensions of eta~' and M' outside [-1, 1], and the
        // derivative of the latter, used by the strong residuals only (see
        // strong_residual_mobility_derivatives()).
        double strong_viscosity_derivative       = 0.;
        double strong_mobility_derivative        = 0.;
        double strong_mobility_second_derivative = 0.;
        double alpha;
        // Physical sigma in the CSS representation, zero for Korteweg.
        double css_sigma = 0.;
        // Leading BDF coefficient (1/dt for BDF1).
        double c0;
        double well_coefficient, gradient_coefficient;
        double old_phase;
        // sum_{i>=1} c_i phi^{n+1-i}.
        double phase_history;
        bool   second_order = false;
        // BDF2 only: sum_{i>=1} c_i sqrt(rho~^{n+1-i}) v^{n+1-i}.
        Tensor<1, dim> weighted_velocity_history;
        Tensor<1, dim> old_velocity, body_force, source_velocity;
        double source_pressure = 0., source_phase = 0., source_potential = 0.;
        // Profile correction flux C at the current state, added to J in the
        // phase and continuity rows (zero without profile correction).
        Tensor<1, dim> profile_flux       = {};
        double         profile_divergence = 0.;
        // False: C in the phase row only, see residual().
        bool profile_flux_in_continuity = true;
        // Residual-based stabilization, see stabilization_residual(). The
        // parameters tau are data: the assembler evaluates them at t^n.
        bool momentum_stabilization = false, phase_stabilization = false,
             mass_consistency = false;
        double tau_momentum = 0., tau_phase = 0.;
      };

      /**
       * Mobility derivatives for the strong phase residual of the
       * stabilization: M' evaluated at clip(phi) with the derivative from
       * inside [-1, 1] (polynomial branch m0 eps^2 (1 - phi^2) of the
       * degenerate law), and the derivative of that function with respect to
       * phi, i.e. M''(clip(phi)) clip'(phi).
       *
       * The Galerkin derivative of M jumps at phi = +-1 (sign change of the
       * degenerate law, zero slope of the clipped compensation). In the
       * Galerkin form it only enters the Jacobian, but the strong residual
       * contains M' itself: a jump there makes the stabilized residual a
       * discontinuous function of the unknowns wherever an overshoot crosses
       * |phi| = 1, which stalls Newton. Inside [-1, 1] both derivatives
       * coincide, so the stabilization stays consistent. A density
       * compensation cap still makes M' jump where it activates.
       */
      template <int dim>
      CahnHilliard::MobilityEvaluation strong_residual_mobility_derivatives(
        const Parameters::CahnHilliard<dim> &param,
        const double                         phase,
        const double                         rho0,
        const double                         rho1)
      {
        using MobilityModel =
          typename Parameters::CahnHilliard<dim>::MobilityModel;
        const double clipped = CahnHilliard::tracer_limiter(phase);
        double       value = param.mobility, first = 0., second = 0.;
        if (param.mobility_model == MobilityModel::degenerate_absolute)
        {
          const double amplitude =
            param.degenerate_absolute_mobility_prefactor *
            param.epsilon_interface * param.epsilon_interface;
          value  = amplitude * (1. - clipped * clipped);
          first  = -2. * amplitude * clipped;
          second = -2. * amplitude;
        }
        if (param.enable_density_mobility_compensation)
        {
          const double rho   = CahnHilliard::linear_mixing(clipped, rho0, rho1);
          const double ratio = (0.5 * (rho0 + rho1)) / rho;
          const double factor = ratio * ratio;
          if (factor >= param.density_mobility_compensation_cap)
          {
            first *= param.density_mobility_compensation_cap;
            second *= param.density_mobility_compensation_cap;
          }
          else
          {
            const double slope = 0.5 * (rho0 - rho1) / rho;
            second             = factor *
                     (second - 4. * first * slope + 6. * value * slope * slope);
            first = factor * (first - 2. * value * slope);
            value *= factor;
          }
        }
        return {value,
                first,
                second * CahnHilliard::tracer_limiter_derivative(phase, true)};
      }

      template <int dim>
      PointData<dim> make_point_data(const Parameters::CahnHilliard<dim> &param,
                                     const double                         rho0,
                                     const double                         rho1,
                                     const double                         eta0,
                                     const double                         eta1,
                                     const std::vector<double> &coefficients,
                                     const double               phase,
                                     const double               old_phase,
                                     const Tensor<1, dim>      &old_velocity,
                                     const Tensor<1, dim>      &body_force,
                                     const double          older_phase    = 0.,
                                     const Tensor<1, dim> &older_velocity = {})
      {
        AssertThrow(
          coefficients.size() == 2 || coefficients.size() == 3,
          ExcMessage(
            "Quasi-incompressible CHNS expects BDF1/BDF2 coefficients."));
        PointData<dim> d;
        if (CahnHilliard::uses_laplace_beltrami(param))
          d.css_sigma = param.surface_tension;
        d.density            = CahnHilliard::linear_mixing(phase, rho0, rho1);
        d.density_derivative = 0.5 * (rho0 - rho1);
        d.mass_continuity    = param.quasi_incompressible_mass_continuity;
        d.mean_density       = 0.5 * (rho0 + rho1);
        const double clipped = CahnHilliard::tracer_limiter(phase);
        const double clip_derivative =
          CahnHilliard::tracer_limiter_derivative(phase, true);
        d.positive_density = CahnHilliard::linear_mixing(clipped, rho0, rho1);
        d.positive_density_derivative = d.density_derivative * clip_derivative;
        d.old_positive_density =
          CahnHilliard::linear_mixing(CahnHilliard::tracer_limiter(old_phase),
                                      rho0,
                                      rho1);
        d.viscosity = CahnHilliard::linear_mixing(clipped, eta0, eta1);
        d.viscosity_derivative = 0.5 * (eta0 - eta1) * clip_derivative;
        const auto mobility =
          CahnHilliard::evaluate_mobility(param, phase, rho0, rho1);
        AssertThrow(
          mobility.value >= 0.,
          ExcMessage("Quasi-incompressible CHNS requires non-negative mobility "
                     "at every quadrature point, including overshoots."));
        d.mobility                   = mobility.value;
        d.mobility_derivative        = mobility.first_derivative;
        d.mobility_second_derivative = mobility.second_derivative;
        // eta~' without the clip factor: constant, hence continuous.
        d.strong_viscosity_derivative = 0.5 * (eta0 - eta1);
        const auto strong_mobility =
          strong_residual_mobility_derivatives(param, phase, rho0, rho1);
        d.strong_mobility_derivative        = strong_mobility.first_derivative;
        d.strong_mobility_second_derivative = strong_mobility.second_derivative;
        d.alpha                             = (rho1 - rho0) / (rho0 + rho1);
        d.c0                                = coefficients[0];
        // The third coefficient is zero during the BDF1 startup of a BDF2
        // run, even though two history vectors are allocated.
        d.second_order  = coefficients.size() == 3 && coefficients[2] != 0.;
        d.phase_history = coefficients[1] * old_phase;
        if (d.second_order)
        {
          const double older_density = CahnHilliard::linear_mixing(
            CahnHilliard::tracer_limiter(older_phase), rho0, rho1);
          d.phase_history += coefficients[2] * older_phase;
          d.weighted_velocity_history =
            coefficients[1] * std::sqrt(d.old_positive_density) * old_velocity +
            coefficients[2] * std::sqrt(older_density) * older_velocity;
        }
        const double sigma =
          CahnHilliard::sigma_tilde_from_surface_tension(param);
        d.well_coefficient     = sigma / param.epsilon_interface;
        d.gradient_coefficient = sigma * param.epsilon_interface;
        d.old_phase            = old_phase;
        d.old_velocity         = old_velocity;
        d.body_force           = body_force;
        return d;
      }

      /**
       * Discrete inertia. BDF1:
       *   rho~^n (v - v^n)/dt + (rho~ - rho~^n)/(2 dt) v.
       */
      template <int dim>
      Tensor<1, dim> inertia(const Tensor<1, dim> &velocity,
                             const PointData<dim> &d)
      {
        if (d.second_order)
          return d.c0 * d.positive_density * velocity +
                 std::sqrt(d.positive_density) * d.weighted_velocity_history;
        return d.c0 *
               (0.5 * (d.positive_density - d.old_positive_density) * velocity +
                d.old_positive_density * (velocity - d.old_velocity));
      }

      template <int dim>
      double potential_derivative(const double phase, const PointData<dim> &d)
      {
        return d.second_order ?
                 phase * (phase * phase - 1.) :
                 averaged_potential_derivative(phase, d.old_phase);
      }

      template <int dim>
      double potential_second_derivative(const double          phase,
                                         const PointData<dim> &d)
      {
        return d.second_order ?
                 3. * phase * phase - 1. :
                 averaged_potential_second_derivative(phase, d.old_phase);
      }

      /**
       * Residual R(s; t) of the four equations at state @p s, tested with
       * @p t. The assembler stores -R in the right-hand side. The test fields
       * and history are held fixed during Newton differentiation.
       */
      template <int dim>
      double residual(const Field<dim>     &s,
                      const Field<dim>     &t,
                      const PointData<dim> &d)
      {
        const auto  &v     = s.velocity;
        const double div_v = trace(s.velocity_gradient);
        const double div_w = trace(t.velocity_gradient);
        // J + C: the profile correction shares both flux rows, so the affine
        // density rho = rho_bar + beta phi stays locally conserved.
        const auto flux =
          d.mobility * (s.potential_gradient + d.alpha * s.pressure_gradient) +
          d.profile_flux;

        // Momentum
        double r = (inertia(v, d) - d.density * d.body_force +
                    s.phase * s.potential_gradient + d.source_velocity) *
                   t.velocity;
        r += 0.5 * d.density *
             ((s.velocity_gradient * v) * t.velocity -
              (t.velocity_gradient * v) * v);
        r += 2. * d.viscosity *
               scalar_product(symmetrize(s.velocity_gradient),
                              symmetrize(t.velocity_gradient)) -
             (2. / dim) * d.viscosity * div_v * div_w;
        r -= s.pressure * div_w;
        if (d.css_sigma != 0.)
          r += s.potential * (s.phase_gradient * t.velocity) +
               scalar_product(CHNSSurfaceTension::stress(s.phase_gradient,
                                                         d.css_sigma),
                              t.velocity_gradient);
        if (!d.profile_flux_in_continuity)
          // C in the phase row only: the mass flux is rho v - rho'(phi) C.
          // Skew convection by the relative part -rho'(phi) C, which does no
          // work on v (rho'(phi) is constant for the affine density).
          r -= 0.5 * d.density_derivative *
               ((s.velocity_gradient * d.profile_flux) * t.velocity -
                (t.velocity_gradient * d.profile_flux) * v);

        // Continuity
        if (d.mass_continuity)
          // TEST ONLY: -(1/rho_bar) (d rho/dt + div(rho v), q), with the BDF
          // derivative of the affine density (sum_i c_i = 0) and the
          // non-integrated convective term. Same sign and scale as the
          // default row, so the Stokes block and PSPG are unchanged.
          r += (-(d.density_derivative * (d.c0 * s.phase + d.phase_history) +
                  d.density * div_v +
                  d.density_derivative * (v * s.phase_gradient)) /
                  d.mean_density +
                d.source_pressure) *
               t.pressure;
        else if (d.profile_flux_in_continuity)
          r += (-div_v + d.source_pressure) * t.pressure -
               d.alpha * (flux * t.pressure_gradient);
        else
        {
          // J only: C does not dilate the mixture.
          const Tensor<1, dim> chemical_flux =
            d.mobility * (s.potential_gradient + d.alpha * s.pressure_gradient);
          r += (-div_v + d.source_pressure) * t.pressure -
               d.alpha * (chemical_flux * t.pressure_gradient);
        }

        // Phase
        r += (d.c0 * s.phase + d.phase_history + d.source_phase) * t.phase -
             s.phase * (v * t.phase_gradient) + flux * t.phase_gradient;

        // Potential
        r +=
          (s.potential - d.well_coefficient * potential_derivative(s.phase, d) +
           d.source_potential) *
            t.potential -
          d.gradient_coefficient * (s.phase_gradient * t.potential_gradient);
        return r;
      }

      /**
       * Exact Gateaux derivative D R(s; t)[z], including both appearances of
       * v in the convective mass flux rho(phi) v, and M'(phi) in both flux
       * rows. At the clipping and absolute-value corners, the constitutive
       * helpers specify a generalized derivative; finite differences match
       * away from them.
       */
      template <int dim>
      double jacobian(const Field<dim>     &s,
                      const Field<dim>     &t,
                      const Field<dim>     &z,
                      const PointData<dim> &d)
      {
        const auto  &v      = s.velocity;
        const auto  &dv     = z.velocity;
        const double div_v  = trace(s.velocity_gradient);
        const double div_w  = trace(t.velocity_gradient);
        const double div_dv = trace(z.velocity_gradient);
        const double drho   = d.density_derivative * z.phase;
        const double deta   = d.viscosity_derivative * z.phase;
        const auto   dflux =
          d.mobility_derivative * z.phase *
            (s.potential_gradient + d.alpha * s.pressure_gradient) +
          d.mobility * (z.potential_gradient + d.alpha * z.pressure_gradient) +
          z.profile_flux_variation;
        const auto dinertia =
          d.second_order ?
            d.c0 * d.positive_density * dv +
              d.positive_density_derivative * z.phase *
                (d.c0 * v + d.weighted_velocity_history /
                              (2. * std::sqrt(d.positive_density))) :
            0.5 * d.c0 *
              ((d.positive_density + d.old_positive_density) * dv +
               d.positive_density_derivative * z.phase * v);

        // Momentum
        double r =
          (dinertia - drho * d.body_force + z.phase * s.potential_gradient +
           s.phase * z.potential_gradient) *
          t.velocity;
        r += 0.5 * drho *
             ((s.velocity_gradient * v) * t.velocity -
              (t.velocity_gradient * v) * v);
        r +=
          0.5 * d.density *
          ((z.velocity_gradient * v + s.velocity_gradient * dv) * t.velocity -
           (t.velocity_gradient * dv) * v - (t.velocity_gradient * v) * dv);
        r += 2. * deta *
               scalar_product(symmetrize(s.velocity_gradient),
                              symmetrize(t.velocity_gradient)) +
             2. * d.viscosity *
               scalar_product(symmetrize(z.velocity_gradient),
                              symmetrize(t.velocity_gradient)) -
             (2. / dim) * (deta * div_v + d.viscosity * div_dv) * div_w;
        r -= z.pressure * div_w;
        if (d.css_sigma != 0.)
          r +=
            (z.potential * s.phase_gradient + s.potential * z.phase_gradient) *
              t.velocity +
            scalar_product(CHNSSurfaceTension::stress_variation(
                             s.phase_gradient, z.phase_gradient, d.css_sigma),
                           t.velocity_gradient);
        if (!d.profile_flux_in_continuity)
          // Relative convection by -rho'(phi) C, see residual().
          r -= 0.5 * d.density_derivative *
               ((z.velocity_gradient * d.profile_flux +
                 s.velocity_gradient * z.profile_flux_variation) *
                  t.velocity -
                (t.velocity_gradient * z.profile_flux_variation) * v -
                (t.velocity_gradient * d.profile_flux) * dv);

        // Continuity
        if (d.mass_continuity)
          r -= (d.density_derivative *
                  (d.c0 * z.phase + z.phase * div_v + dv * s.phase_gradient +
                   v * z.phase_gradient) +
                d.density * div_dv) /
               d.mean_density * t.pressure;
        else if (d.profile_flux_in_continuity)
          r -= div_dv * t.pressure + d.alpha * (dflux * t.pressure_gradient);
        else
        {
          const Tensor<1, dim> chemical_dflux =
            d.mobility_derivative * z.phase *
              (s.potential_gradient + d.alpha * s.pressure_gradient) +
            d.mobility * (z.potential_gradient + d.alpha * z.pressure_gradient);
          r -= div_dv * t.pressure +
               d.alpha * (chemical_dflux * t.pressure_gradient);
        }

        // Phase
        r += d.c0 * z.phase * t.phase -
             (z.phase * v + s.phase * dv) * t.phase_gradient +
             dflux * t.phase_gradient;

        // Potential
        r +=
          (z.potential - d.well_coefficient *
                           potential_second_derivative(s.phase, d) * z.phase) *
            t.potential -
          d.gradient_coefficient * (z.phase_gradient * t.potential_gradient);
        return r;
      }

      /**
       * Strong residuals of the momentum and phase equations, for the
       * residual-based stabilization.
       */
      template <int dim>
      struct StrongResiduals
      {
        Tensor<1, dim> momentum;
        double         phase = 0.;
      };

      /**
       * Strong residuals at state @p s, with the discrete time derivatives of
       * the Galerkin form and the manufactured sources, beta = drho/dphi:
       *
       *   R_m   = inertia(v) + rho (grad v) v
       *           + 1/2 (rho div v + beta v.grad phi) v
       *           - eta~ (lap v + (1 - 2/d) grad div v)
       *           - 2 eta~' (D(v) - (div v / d) I) grad phi
       *           + grad p + phi grad mu - rho g + f_v,
       *   R_phi = c0 phi + sum_{i>=1} c_i phi^{n+1-i} + v.grad phi
       *           + phi div v - div J + f_phi,
       *   div J = M' grad phi.(grad mu + alpha grad p)
       *           + M (lap mu + alpha lap p).
       *
       * On simplices, lap p = 0 for a P1 pressure and lap mu = 0 for a P1
       * potential.
       *
       * eta~' and M' multiply grad phi here, so their jumps at phi = +-1
       * would make R a discontinuous function of the unknowns. They are
       * replaced by continuous extensions that coincide with them inside
       * [-1, 1]: eta' = (eta_0 - eta_1)/2 and M'(clip(phi)), see
       * strong_residual_mobility_derivatives(). eta~ and M, which are
       * continuous, keep their Galerkin values.
       */
      template <int dim>
      StrongResiduals<dim> strong_residuals(const Field<dim>     &s,
                                            const PointData<dim> &d)
      {
        const auto  &v     = s.velocity;
        const double div_v = trace(s.velocity_gradient);
        const auto   deviatoric_strain =
          symmetrize(s.velocity_gradient) -
          (div_v / dim) * unit_symmetric_tensor<dim>();
        const auto w = s.potential_gradient + d.alpha * s.pressure_gradient;

        StrongResiduals<dim> R;
        R.momentum = inertia(v, d) + d.density * (s.velocity_gradient * v) +
                     0.5 *
                       (d.density * div_v +
                        d.density_derivative * (v * s.phase_gradient)) *
                       v -
                     d.viscosity * (s.velocity_laplacian +
                                    (1. - 2. / dim) * s.velocity_grad_div) -
                     2. * d.strong_viscosity_derivative *
                       (deviatoric_strain * s.phase_gradient) +
                     s.pressure_gradient + s.phase * s.potential_gradient -
                     d.density * d.body_force + d.source_velocity;
        if (d.css_sigma != 0. && d.momentum_stabilization)
          R.momentum += s.potential * s.phase_gradient -
                        CHNSSurfaceTension::force(s.phase_gradient,
                                                  s.phase_hessian,
                                                  d.css_sigma);
        R.phase = d.c0 * s.phase + d.phase_history + v * s.phase_gradient +
                  s.phase * div_v -
                  d.strong_mobility_derivative * (s.phase_gradient * w) -
                  d.mobility *
                    (s.potential_laplacian + d.alpha * s.pressure_laplacian) +
                  d.source_phase - d.profile_divergence;
        return R;
      }

      /**
       * Gateaux derivative of strong_residuals() at @p s in the direction
       * @p z. rho~ and eta~ are piecewise linear in phi (zero second
       * derivative) and the extension of eta' is constant; M'' enters
       * through div J. The Galerkin derivatives (deta, M') multiply the
       * continuous coefficients eta~ and M, the extensions differentiate
       * the terms of strong_residuals() that use them.
       */
      template <int dim>
      StrongResiduals<dim> strong_residuals_derivative(const Field<dim>     &s,
                                                       const Field<dim>     &z,
                                                       const PointData<dim> &d)
      {
        const auto  &v        = s.velocity;
        const auto  &dv       = z.velocity;
        const double div_v    = trace(s.velocity_gradient);
        const double div_dv   = trace(z.velocity_gradient);
        const double drho     = d.density_derivative * z.phase;
        const double deta     = d.viscosity_derivative * z.phase;
        const auto   identity = unit_symmetric_tensor<dim>();
        const auto   deviatoric_strain =
          symmetrize(s.velocity_gradient) - (div_v / dim) * identity;
        const auto ddeviatoric_strain =
          symmetrize(z.velocity_gradient) - (div_dv / dim) * identity;
        const double mass_flux_divergence =
          d.density * div_v + d.density_derivative * (v * s.phase_gradient);
        const double dmass_flux_divergence =
          drho * div_v + d.density * div_dv +
          d.density_derivative * (dv * s.phase_gradient + v * z.phase_gradient);
        const auto w  = s.potential_gradient + d.alpha * s.pressure_gradient;
        const auto dw = z.potential_gradient + d.alpha * z.pressure_gradient;
        // Same linearization of the inertia as in jacobian().
        const auto dinertia =
          d.second_order ?
            d.c0 * d.positive_density * dv +
              d.positive_density_derivative * z.phase *
                (d.c0 * v + d.weighted_velocity_history /
                              (2. * std::sqrt(d.positive_density))) :
            0.5 * d.c0 *
              ((d.positive_density + d.old_positive_density) * dv +
               d.positive_density_derivative * z.phase * v);

        StrongResiduals<dim> dR;
        dR.momentum =
          dinertia + drho * (s.velocity_gradient * v) +
          d.density * (z.velocity_gradient * v + s.velocity_gradient * dv) +
          0.5 * (dmass_flux_divergence * v + mass_flux_divergence * dv) -
          deta *
            (s.velocity_laplacian + (1. - 2. / dim) * s.velocity_grad_div) -
          d.viscosity *
            (z.velocity_laplacian + (1. - 2. / dim) * z.velocity_grad_div) -
          2. * d.strong_viscosity_derivative *
            (ddeviatoric_strain * s.phase_gradient +
             deviatoric_strain * z.phase_gradient) +
          z.pressure_gradient + z.phase * s.potential_gradient +
          s.phase * z.potential_gradient - drho * d.body_force;
        if (d.css_sigma != 0. && d.momentum_stabilization)
          dR.momentum += z.potential * s.phase_gradient +
                         s.potential * z.phase_gradient -
                         CHNSSurfaceTension::force_variation(s.phase_gradient,
                                                             s.phase_hessian,
                                                             z.phase_gradient,
                                                             z.phase_hessian,
                                                             d.css_sigma);
        dR.phase = d.c0 * z.phase + dv * s.phase_gradient +
                   v * z.phase_gradient + z.phase * div_v + s.phase * div_dv -
                   d.strong_mobility_second_derivative * z.phase *
                     (s.phase_gradient * w) -
                   d.strong_mobility_derivative *
                     (z.phase_gradient * w + s.phase_gradient * dw) -
                   d.mobility_derivative * z.phase *
                     (s.potential_laplacian + d.alpha * s.pressure_laplacian) -
                   d.mobility *
                     (z.potential_laplacian + d.alpha * z.pressure_laplacian) -
                   z.profile_divergence_variation;
        return dR;
      }

      /**
       * Residual-based stabilization terms, added to residual(s; t) when
       * enabled, with R = strong_residuals(s, d). With the fine scales
       * v' = -(tau_m / rho~) R_m and phi' = -tau_phi R_phi:
       *
       *   momentum SUPG      + tau_m (R_m, (grad z) v),
       *   PSPG               - tau_m / rho~ (R_m, grad q),
       *   mass consistency   + tau_m / rho~ (phi R_m, grad psi),
       *   phase SUPG         + tau_phi (R_phi, v.grad psi).
       *
       * The continuity row is the opposite of the strong equation, hence the
       * sign of the PSPG term. The mass consistency term is the flux phi v'
       * in the phase equation: with it, beta (phase) - rho_bar (continuity)
       * transports the affine density rho = rho_bar + beta phi with v + v',
       * instead of rho_bar. All terms vanish for q = 1 and psi = 1.
       * The tau are data; rho~ is evaluated at the current phase.
       */
      template <int dim>
      double stabilization_residual(const Field<dim>           &s,
                                    const Field<dim>           &t,
                                    const StrongResiduals<dim> &R,
                                    const PointData<dim>       &d)
      {
        double r = 0.;
        if (d.momentum_stabilization)
        {
          const double tau_over_rho = d.tau_momentum / d.positive_density;
          r +=
            d.tau_momentum * (R.momentum * (t.velocity_gradient * s.velocity)) -
            tau_over_rho * (R.momentum * t.pressure_gradient);
          if (d.mass_consistency)
            r += tau_over_rho * s.phase * (R.momentum * t.phase_gradient);
        }
        if (d.phase_stabilization)
          r += d.tau_phase * R.phase * (s.velocity * t.phase_gradient);
        return r;
      }

      /**
       * Exact Gateaux derivative of stabilization_residual() in the direction
       * @p z, with dR = strong_residuals_derivative(s, z, d). It includes the
       * variation of the SUPG test functions (grad z) v and v.grad psi with v,
       * and of 1/rho~ with phi.
       */
      template <int dim>
      double stabilization_jacobian(const Field<dim>           &s,
                                    const Field<dim>           &t,
                                    const Field<dim>           &z,
                                    const StrongResiduals<dim> &R,
                                    const StrongResiduals<dim> &dR,
                                    const PointData<dim>       &d)
      {
        double r = 0.;
        if (d.momentum_stabilization)
        {
          const double tau_over_rho  = d.tau_momentum / d.positive_density;
          const double dtau_over_rho = -tau_over_rho *
                                       d.positive_density_derivative * z.phase /
                                       d.positive_density;
          r +=
            d.tau_momentum * (dR.momentum * (t.velocity_gradient * s.velocity) +
                              R.momentum * (t.velocity_gradient * z.velocity));
          r -= (dtau_over_rho * R.momentum + tau_over_rho * dR.momentum) *
               t.pressure_gradient;
          if (d.mass_consistency)
            r +=
              ((dtau_over_rho * s.phase + tau_over_rho * z.phase) * R.momentum +
               tau_over_rho * s.phase * dR.momentum) *
              t.phase_gradient;
        }
        if (d.phase_stabilization)
          r += d.tau_phase * (dR.phase * (s.velocity * t.phase_gradient) +
                              R.phase * (z.velocity * t.phase_gradient));
        return r;
      }

      /**
       * Volume assembler of the energy-stable scheme, on a non-moving mesh
       * (possibly with hanging nodes), with optional SUPG/PSPG stabilization.
       */
      template <int dim, typename ScratchData, typename CopyData>
      class VolumeAssembler : public AssemblerBase<ScratchData, CopyData>
      {
      public:
        explicit VolumeAssembler(const ParameterReader<dim> &param)
          : param(param)
        {}

        void assemble_rhs(const ScratchData &sd, CopyData &copy) const override
        {
          auto &rhs = copy.local_rhs();
          for (unsigned int q = 0; q < sd.n_q_points; ++q)
          {
            const auto s = state(sd, q);
            const auto d = data(sd, q);
            const bool stabilized =
              d.momentum_stabilization || d.phase_stabilization;
            const auto R =
              stabilized ? strong_residuals(s, d) : StrongResiduals<dim>();
            for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
            {
              const auto t = shape(sd, q, i);
              double     r = residual(s, t, d);
              if (stabilized)
                r += stabilization_residual(s, t, R, d);
              rhs(i) -= sd.JxW_moving[q] * r;
            }
          }
        }

        void assemble_matrix(const ScratchData &sd,
                             CopyData          &copy) const override
        {
          auto                             &matrix = copy.local_matrix();
          std::vector<Field<dim>>           shapes(sd.dofs_per_cell);
          std::vector<StrongResiduals<dim>> dR(sd.dofs_per_cell);
          for (unsigned int q = 0; q < sd.n_q_points; ++q)
          {
            const auto s = state(sd, q);
            const auto d = data(sd, q);
            const bool stabilized =
              d.momentum_stabilization || d.phase_stabilization;
            for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
              shapes[i] = shape(sd, q, i);
            StrongResiduals<dim> R;
            if (stabilized)
            {
              R = strong_residuals(s, d);
              for (unsigned int j = 0; j < sd.dofs_per_cell; ++j)
                dR[j] = strong_residuals_derivative(s, shapes[j], d);
            }
            for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
              for (unsigned int j = 0; j < sd.dofs_per_cell; ++j)
              {
                double a = jacobian(s, shapes[i], shapes[j], d);
                if (stabilized)
                  a += stabilization_jacobian(
                    s, shapes[i], shapes[j], R, dR[j], d);
                matrix(i, j) += sd.JxW_moving[q] * a;
              }
          }
        }

      private:
        static Field<dim> state(const ScratchData &sd, const unsigned int q)
        {
          Field<dim> s{sd.present_velocity_values[q],
                       sd.present_velocity_gradients[q],
                       sd.present_pressure_values[q],
                       sd.present_pressure_gradients[q],
                       sd.tracer_values[q],
                       sd.tracer_gradients[q],
                       sd.potential_values[q],
                       sd.potential_gradients[q]};
          if (sd.enable_stabilization)
          {
            s.velocity_laplacian = sd.present_velocity_laplacians[q];
            s.velocity_grad_div  = sd.present_velocity_grad_div[q];
          }
          if (sd.enable_tracer_stabilization)
          {
            s.pressure_laplacian  = sd.present_pressure_laplacians[q];
            s.potential_laplacian = sd.potential_laplacians[q];
          }
          if (!sd.tracer_hessians.empty())
            s.phase_hessian = sd.tracer_hessians[q];
          return s;
        }

        static Field<dim>
        shape(const ScratchData &sd, const unsigned int q, const unsigned int i)
        {
          Field<dim> t{sd.phi_u[q][i],
                       sd.grad_phi_u[q][i],
                       sd.phi_p[q][i],
                       sd.grad_phi_p[q][i],
                       sd.shape_phi[q][i],
                       sd.grad_shape_phi[q][i],
                       sd.shape_mu[q][i],
                       sd.grad_shape_mu[q][i]};
          if (sd.enable_stabilization)
          {
            t.velocity_laplacian = sd.laplacian_phi_u[q][i];
            t.velocity_grad_div  = sd.grad_div_phi_u[q][i];
          }
          if (sd.enable_tracer_stabilization)
          {
            t.pressure_laplacian  = sd.laplacian_phi_p[q][i];
            t.potential_laplacian = sd.laplacian_shape_mu[q][i];
          }
          if (!sd.tracer_hessians.empty())
            t.phase_hessian = sd.hessian_shape_phi[q][i];
          if (!sd.profile_flux_variation.empty())
            t.profile_flux_variation = sd.profile_flux_variation[q][i];
          if (!sd.profile_divergence_variation.empty())
            t.profile_divergence_variation =
              sd.profile_divergence_variation[q][i];
          return t;
        }

        PointData<dim> data(const ScratchData &sd, const unsigned int q) const
        {
          const auto &coefficients = sd.time_handler.get_bdf_coefficients();
          const bool  bdf2 = coefficients.size() == 3 && coefficients[2] != 0.;
          auto        d =
            make_point_data(param.cahn_hilliard,
                            sd.density0,
                            sd.density1,
                            sd.dynamic_viscosity0,
                            sd.dynamic_viscosity1,
                            coefficients,
                            sd.tracer_values[q],
                            sd.previous_tracer_values.at(0)[q],
                            sd.previous_velocity_values.at(0)[q],
                            sd.body_force,
                            bdf2 ? sd.previous_tracer_values.at(1)[q] : 0.,
                            bdf2 ? sd.previous_velocity_values.at(1)[q] :
                                   Tensor<1, dim>());
          d.source_velocity  = sd.source_term_velocity[q];
          d.source_pressure  = sd.source_term_pressure[q];
          d.source_phase     = sd.source_term_tracer[q];
          d.source_potential = sd.source_term_potential[q];
          if (!sd.profile_correction_flux.empty())
            d.profile_flux = sd.profile_correction_flux[q];
          if (!sd.profile_divergence.empty())
            d.profile_divergence = sd.profile_divergence[q];
          d.profile_flux_in_continuity =
            param.cahn_hilliard.profile_correction_in_continuity;

          // The stabilization parameters are evaluated on the state at t^n:
          // they do not depend on the unknowns, so the Jacobian stays exact.
          const auto &stabilization = param.stabilization;
          if (stabilization.enable_supg || stabilization.enable_tracer_supg)
          {
            const double old_phase    = sd.previous_tracer_values.at(0)[q];
            const auto  &old_velocity = sd.previous_velocity_values.at(0)[q];
            if (stabilization.enable_supg)
            {
              const double clipped = CahnHilliard::tracer_limiter(old_phase);
              const double kinematic_viscosity =
                CahnHilliard::linear_mixing(clipped,
                                            sd.dynamic_viscosity0,
                                            sd.dynamic_viscosity1) /
                CahnHilliard::linear_mixing(clipped, sd.density0, sd.density1);
              // Scalar shape functions of the first velocity component, at q.
              std::vector<Tensor<1, dim>> grad_scalar_shape(sd.dofs_per_cell);
              for (unsigned int k = 0; k < sd.dofs_per_cell; ++k)
                grad_scalar_shape[k] = sd.grad_phi_u[q][k][0];
              d.tau_momentum = StabilizationTools::compute_tau_supg(
                sd.time_handler,
                sd.dofs_per_cell,
                sd.cell_diameter,
                param.finite_elements.velocity_degree,
                kinematic_viscosity,
                old_velocity,
                grad_scalar_shape);
              d.momentum_stabilization = true;
              d.mass_consistency =
                stabilization.enable_quasi_incompressible_mass_consistency;
            }
            if (stabilization.enable_tracer_supg)
            {
              // Diffusivity of phi in the Cahn-Hilliard flux near the pure
              // phases: M F''(+-1) sigma~/eps = 2 M sigma~/eps.
              const double old_mobility =
                CahnHilliard::evaluate_mobility(param.cahn_hilliard,
                                                old_phase,
                                                sd.density0,
                                                sd.density1)
                  .value;
              d.tau_phase = StabilizationTools::compute_tau_supg(
                sd.time_handler,
                sd.dofs_per_cell,
                sd.cell_diameter,
                param.finite_elements.tracer_degree,
                2. * old_mobility * d.well_coefficient,
                old_velocity,
                sd.grad_shape_phi[q]);
              d.phase_stabilization = true;
            }
          }
          return d;
        }

        const ParameterReader<dim> &param;
      };
      template <int dim, typename ScratchData, typename CopyData>
      class CapillaryBoundaryAssembler
        : public AssemblerBase<ScratchData, CopyData>
      {
      public:
        explicit CapillaryBoundaryAssembler(double sigma)
          : sigma(sigma)
        {}

        // The boundary traction needs the face values of ScratchData, which
        // are computed only if an assembler requests them.
        bool uses_face_data() const override { return true; }

        void assemble_rhs(const ScratchData &sd, CopyData &copy) const override
        {
          if (!copy.cell_is_at_boundary)
            return;
          auto &rhs = copy.local_rhs();
          for (unsigned int f = 0; f < sd.n_faces; ++f)
            if (sd.face_at_boundary[f])
              for (unsigned int q = 0; q < sd.n_faces_q_points; ++q)
              {
                const auto traction =
                  CHNSSurfaceTension::stress(sd.face_tracer_gradients[f][q],
                                             sigma) *
                  sd.face_normals_moving[f][q];
                for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
                  rhs(i) += (sd.phi_u_face[f][q][i] * traction) *
                            sd.face_JxW_moving[f][q];
              }
        }

        void assemble_matrix(const ScratchData &sd,
                             CopyData          &copy) const override
        {
          if (!copy.cell_is_at_boundary)
            return;
          auto &matrix = copy.local_matrix();
          for (unsigned int f = 0; f < sd.n_faces; ++f)
            if (sd.face_at_boundary[f])
              for (unsigned int q = 0; q < sd.n_faces_q_points; ++q)
                for (unsigned int j = 0; j < sd.dofs_per_cell; ++j)
                {
                  const auto traction_variation =
                    CHNSSurfaceTension::stress_variation(
                      sd.face_tracer_gradients[f][q],
                      sd.face_grad_shape_phi[f][q][j],
                      sigma) *
                    sd.face_normals_moving[f][q];
                  for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
                    matrix(i, j) -=
                      (sd.phi_u_face[f][q][i] * traction_variation) *
                      sd.face_JxW_moving[f][q];
                }
        }

      private:
        const double sigma;
      };
    } // namespace EnergyStable
  }   // namespace IncompressibleCHNS
} // namespace Assembly

#endif
