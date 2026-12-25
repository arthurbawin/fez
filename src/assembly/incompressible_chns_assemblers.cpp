
#include <assembly/incompressible_chns_assemblers.h>
#include <components_ordering.h>
#include <copy_data.h>
#include <parameter_reader.h>
#include <scratch_data.h>

namespace Assembly
{
  namespace IncompressibleCHNS
  {
    namespace
    {
      /**
       * Scratch data for VolumeAssembler::assemble_matrix(). Each thread keeps
       * one instance across calls, so that these vectors are only reallocated
       * when the number of dofs per cell grows.
       *
       * Entries are not reset between calls: every entry read by the
       * assembler is first written on the same quadrature point.
       */
      template <int dim>
      struct MatrixWorkspace
      {
        void reinit(const unsigned int n)
        {
          to_mult_by_phi_u_i_momentum.resize(n);
          to_mult_by_phi_u_i_potential.resize(n);
          phi_u_j_x_grad_phi.resize(n);
          to_mult_by_phi_phi_i.resize(n);
          strong_residual_momentum_variation.resize(n);
          pspg_residual_variation.resize(n);
          strong_residual_tracer_variation.resize(n);

          strong_residual_momentum_x_variation.resize(n);
          strong_residual_tracer_x_variation.resize(n);
          trace_grad_phi_x_moving.resize(n);
          supg_velocity_x_variation.resize(n);
          grad_phi_x_moving_times_residual.resize(n);
          to_mult_by_phi_u_i_moving_mesh.resize(n);
          to_mult_by_grad_phi_u_i_moving_mesh.resize(n);
          p_x_tr_G_j.resize(n);
          to_mult_by_phi_p_i_moving_mesh.resize(n);
          to_mult_by_phi_phi_i_moving_mesh.resize(n);
          to_mult_by_grad_phi_phi_i_moving_mesh.resize(n);
          to_mult_by_phi_mu_i_moving_mesh.resize(n);
          to_mult_by_grad_phi_mu_i_moving_mesh.resize(n);
        }

        std::vector<Tensor<1, dim>> to_mult_by_phi_u_i_momentum;
        std::vector<Tensor<1, dim>> to_mult_by_phi_u_i_potential;
        std::vector<double>         phi_u_j_x_grad_phi;
        std::vector<double>         to_mult_by_phi_phi_i;
        std::vector<Tensor<1, dim>> strong_residual_momentum_variation;
        std::vector<Tensor<1, dim>> pspg_residual_variation;
        std::vector<double>         strong_residual_tracer_variation;

        // Moving mesh
        std::vector<Tensor<1, dim>> strong_residual_momentum_x_variation;
        std::vector<double>         strong_residual_tracer_x_variation;
        std::vector<double>         trace_grad_phi_x_moving;
        std::vector<Tensor<1, dim>> supg_velocity_x_variation;
        std::vector<Tensor<1, dim>> grad_phi_x_moving_times_residual;
        std::vector<Tensor<1, dim>> to_mult_by_phi_u_i_moving_mesh;
        std::vector<Tensor<2, dim>> to_mult_by_grad_phi_u_i_moving_mesh;
        std::vector<double>         p_x_tr_G_j;
        std::vector<double>         to_mult_by_phi_p_i_moving_mesh;
        std::vector<double>         to_mult_by_phi_phi_i_moving_mesh;
        std::vector<Tensor<1, dim>> to_mult_by_grad_phi_phi_i_moving_mesh;
        std::vector<double>         to_mult_by_phi_mu_i_moving_mesh;
        std::vector<Tensor<1, dim>> to_mult_by_grad_phi_mu_i_moving_mesh;
      };
    } // namespace

    template <int dim,
              typename ScratchData,
              typename CopyData,
              AssemblyFlags assembly_flags>
    void
    VolumeAssembler<dim, ScratchData, CopyData, assembly_flags>::assemble_rhs(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      auto &sd = scratch_data;

      if constexpr (BaseType::with_stabilization)
        Assert(
          sd.enable_stabilization,
          ExcMessage(
            "The assemblers for the incompressible Cahn-Hilliard Navier-Stokes "
            "equations are "
            "set to assemble SUPG-PSPG stabilization terms, but computation of "
            "the required data was not enabled in the provided ScratchData."));
      if constexpr (BaseType::with_tracer_stabilization)
        Assert(
          sd.enable_tracer_stabilization,
          ExcMessage(
            "The assemblers for the incompressible Cahn-Hilliard Navier-Stokes "
            "equations are "
            "set to assemble SUPG stabilization term for the tracer equation, "
            "but computation of "
            "the required data was not enabled in the provided ScratchData."));

      auto &local_rhs = copy_data.local_rhs(sd.active_fe_index);

      const double mobility              = sd.mobility;
      const double sigma_tilde_over_eps  = sd.sigma_tilde / sd.epsilon;
      const double sigma_tilde_times_eps = sd.sigma_tilde * sd.epsilon;
      const auto  &body_force            = sd.body_force;

      Tensor<1, dim> strong_residual_momentum;
      double         strong_residual_tracer;
      double         tau, tau_tracer;

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW_moving = sd.JxW_moving[q];
        const double rho        = sd.density[q];
        const double eta        = sd.dynamic_viscosity[q];

        const auto  &dudt       = sd.present_velocity_time_derivatives[q];
        const auto  &u          = sd.present_velocity_values[q];
        const auto  &grad_u     = sd.present_velocity_gradients[q];
        const auto  &sym_grad_u = sd.present_velocity_sym_gradients[q];
        const double div_u      = sd.present_velocity_divergence[q];
        const auto  &lap_u      = sd.present_velocity_laplacians[q];
        const auto  &grad_div_u = sd.present_velocity_grad_div[q];
        const auto  &source_u   = sd.source_term_velocity[q];

        auto u_conv = u;
        if constexpr (BaseType::with_moving_mesh)
        {
          // ALE contribution
          const auto &dxdt = sd.present_mesh_velocity_values[q];
          u_conv -= dxdt;
        }

        const auto &p        = sd.present_pressure_values[q];
        const auto &grad_p   = sd.present_pressure_gradients[q];
        const auto &source_p = sd.source_term_pressure[q];

        const auto &diffusive_flux = sd.diffusive_flux[q];
        const auto &dphidt         = sd.tracer_time_derivatives[q];
        const auto &phi            = sd.tracer_values[q];
        const auto &grad_phi       = sd.tracer_gradients[q];
        const auto &mu             = sd.potential_values[q];
        const auto &grad_mu        = sd.potential_gradients[q];
        const auto &source_phi     = sd.source_term_tracer[q];
        const auto &source_mu      = sd.source_term_potential[q];

        const auto to_mult_by_phi_u_i =
          rho * (dudt + grad_u * u_conv - body_force) + diffusive_flux +
          phi * grad_mu + source_u;
        const auto to_mult_by_phi_phi_i =
          dphidt + u_conv * grad_phi + source_phi;
        const auto to_mult_by_phi_mu_i =
          mu - sigma_tilde_over_eps * phi * (phi * phi - 1.) + source_mu;

        const auto &phi_u          = sd.phi_u[q];
        const auto &grad_phi_u     = sd.grad_phi_u[q];
        const auto &sym_grad_phi_u = sd.sym_grad_phi_u[q];
        const auto &div_phi_u      = sd.div_phi_u[q];
        const auto &phi_p          = sd.phi_p[q];
        const auto &grad_phi_p     = sd.grad_phi_p[q];
        const auto &phi_phi        = sd.shape_phi[q];
        const auto &grad_phi_phi   = sd.grad_shape_phi[q];
        const auto &phi_mu         = sd.shape_mu[q];
        const auto &grad_phi_mu    = sd.grad_shape_mu[q];

        double inv_rho = 0.;
        if constexpr (BaseType::with_stabilization)
        {
          tau                   = sd.tau_supg_velocity[q];
          inv_rho               = 1. / rho;
          const double detadphi = sd.derivative_dynamic_viscosity_wrt_tracer[q];

          // Compute strong residual of the momentum equation, in force units
          // (i.e. multiplied by the density). The consistent SUPG and PSPG test
          // operators are then (u_conv . grad(v)) and grad(q) / rho.
          strong_residual_momentum =
            rho * (dudt + grad_u * u_conv - body_force) + diffusive_flux +
            phi * grad_mu + grad_p + source_u - eta * (lap_u + grad_div_u) -
            2. * detadphi * (sym_grad_u * grad_phi);
        }

        if constexpr (BaseType::with_tracer_stabilization)
        {
          tau_tracer          = sd.tau_supg_tracer[q];
          const double lap_mu = sd.potential_laplacians[q];

          // Compute strong residual of the tracer equation
          strong_residual_tracer =
            dphidt + u_conv * grad_phi - mobility * lap_mu + source_phi;
        }

        for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
        {
          const unsigned int comp_i   = sd.components[i];
          const bool         i_is_u   = this->ordering.is_velocity(comp_i);
          const bool         i_is_p   = this->ordering.is_pressure(comp_i);
          const bool         i_is_phi = this->ordering.is_tracer(comp_i);
          const bool         i_is_mu  = this->ordering.is_potential(comp_i);

          double local_rhs_i = i_is_p ? -phi_p[i] * (-div_u + source_p) : 0.;

          // Momentum equation
          if (i_is_u)
          {
            local_rhs_i -=
              phi_u[i] * to_mult_by_phi_u_i - div_phi_u[i] * p +
              2. * eta * scalar_product(sym_grad_phi_u[i], sym_grad_u);

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization
              local_rhs_i -=
                tau * (strong_residual_momentum * (grad_phi_u[i] * u_conv));
          }

          // Continuity equation
          else if (i_is_p)
          {
            if constexpr (BaseType::with_stabilization)
              // PSPG stabilization
              local_rhs_i +=
                tau * inv_rho * (strong_residual_momentum * grad_phi_p[i]);
          }

          // Tracer equation
          else if (i_is_phi)
          {
            local_rhs_i -= phi_phi[i] * to_mult_by_phi_phi_i +
                           mobility * (grad_phi_phi[i] * grad_mu);

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization
              local_rhs_i -= tau_tracer * (u_conv * grad_phi_phi[i]) *
                             strong_residual_tracer;
          }

          // Potential equation
          else if (i_is_mu)
          {
            local_rhs_i -= phi_mu[i] * to_mult_by_phi_mu_i -
                           sigma_tilde_times_eps * (grad_phi_mu[i] * grad_phi);
          }

          local_rhs(i) += local_rhs_i * JxW_moving;
        }
      }
    }

    template <int dim,
              typename ScratchData,
              typename CopyData,
              AssemblyFlags assembly_flags>
    void VolumeAssembler<dim, ScratchData, CopyData, assembly_flags>::
      assemble_matrix(const ScratchData &scratch_data,
                      CopyData          &copy_data) const
    {
      auto &sd           = scratch_data;
      auto &local_matrix = copy_data.local_matrix(sd.active_fe_index);

      const double bdf_c0                = sd.bdf_c0;
      const double mobility              = sd.mobility;
      const double sigma_tilde_over_eps  = sd.sigma_tilde / sd.epsilon;
      const double sigma_tilde_times_eps = sd.sigma_tilde * sd.epsilon;
      const double diffusive_flux_factor = sd.diffusive_flux_factor;
      const auto   body_force            = sd.body_force;

      thread_local MatrixWorkspace<dim> ws;
      ws.reinit(sd.dofs_per_cell);

      auto &to_mult_by_phi_u_i_momentum  = ws.to_mult_by_phi_u_i_momentum;
      auto &to_mult_by_phi_u_i_potential = ws.to_mult_by_phi_u_i_potential;
      auto &phi_u_j_x_grad_phi           = ws.phi_u_j_x_grad_phi;
      auto &to_mult_by_phi_phi_i         = ws.to_mult_by_phi_phi_i;
      auto &strong_residual_momentum_variation =
        ws.strong_residual_momentum_variation;

      // Variation of strong_residual_momentum / rho, tested by PSPG
      auto &pspg_residual_variation = ws.pspg_residual_variation;
      auto &strong_residual_tracer_variation =
        ws.strong_residual_tracer_variation;

      Tensor<1, dim> strong_residual_momentum;
      Tensor<1, dim> strong_residual_momentum_variation_phi_phi;
      double         strong_residual_tracer;
      Tensor<1, dim> u_conv_dot_grad_phi_u_i, residual_dot_grad_phi_u_i;
      double         tracer_variation_momentum_i;
      double         residual_dot_u_conv_dot_grad_phi_u_i;
      double         residual_dot_grad_phi_p_i;
      double         u_conv_dot_grad_phi_phi_i;
      Tensor<1, dim> residual_tracer_dot_grad_phi_phi_i;
      double         tau, tau_tracer;

      const auto u_lower = this->ordering.u_lower;

      const SymmetricTensor<2, dim> identity_tensor =
        unit_symmetric_tensor<dim>();

      //
      // Moving mesh related data
      //
      const std::vector<Tensor<1, dim>> *phi_x;
      const std::vector<Tensor<2, dim>> *grad_phi_x_moving;
      const std::vector<Tensor<3, dim>> *hessian_phi_x_moving;

      // x-variation of the SUPG/PSPG strong residuals (at constant tau), used
      // by the momentum, continuity and tracer rows.
      auto &strong_residual_momentum_x_variation =
        ws.strong_residual_momentum_x_variation;
      auto &strong_residual_tracer_x_variation =
        ws.strong_residual_tracer_x_variation;

      // x-variation of the SUPG/PSPG test operators, written so that the
      // position columns only need dot products with per-row quantities:
      // trace(G_j), the velocity w_j such that (u_conv . grad) v varies as
      // grad(v) w_j, and G_j times the strong momentum residual.
      auto &trace_grad_phi_x_moving   = ws.trace_grad_phi_x_moving;
      auto &supg_velocity_x_variation = ws.supg_velocity_x_variation;
      auto &grad_phi_x_moving_times_residual =
        ws.grad_phi_x_moving_times_residual;
      auto &to_mult_by_phi_u_i_moving_mesh = ws.to_mult_by_phi_u_i_moving_mesh;
      auto &to_mult_by_grad_phi_u_i_moving_mesh =
        ws.to_mult_by_grad_phi_u_i_moving_mesh;
      auto &p_x_tr_G_j                     = ws.p_x_tr_G_j;
      auto &to_mult_by_phi_p_i_moving_mesh = ws.to_mult_by_phi_p_i_moving_mesh;
      auto &to_mult_by_phi_phi_i_moving_mesh =
        ws.to_mult_by_phi_phi_i_moving_mesh;
      auto &to_mult_by_grad_phi_phi_i_moving_mesh =
        ws.to_mult_by_grad_phi_phi_i_moving_mesh;
      auto &to_mult_by_phi_mu_i_moving_mesh =
        ws.to_mult_by_phi_mu_i_moving_mesh;
      auto &to_mult_by_grad_phi_mu_i_moving_mesh =
        ws.to_mult_by_grad_phi_mu_i_moving_mesh;

#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
      const Tensor<2, dim> *grad_source_term_velocity;
      const Tensor<1, dim> *grad_source_pressure;
      const Tensor<1, dim> *grad_source_tracer;
      const Tensor<1, dim> *grad_source_potential;
#endif

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW_moving = sd.JxW_moving[q];
        const double rho        = sd.density[q];
        const double eta        = sd.dynamic_viscosity[q];
        const double drhodphi   = sd.derivative_density_wrt_tracer[q];
        const double detadphi   = sd.derivative_dynamic_viscosity_wrt_tracer[q];

        // Quadrature point data is copied rather than referenced: stores to
        // the local matrix and to the per-j vectors below could otherwise
        // alias it, forcing reloads in the j loops.
        const auto   dudt       = sd.present_velocity_time_derivatives[q];
        const auto   u          = sd.present_velocity_values[q];
        const auto   grad_u     = sd.present_velocity_gradients[q];
        const auto   sym_grad_u = sd.present_velocity_sym_gradients[q];
        const double div_u      = sd.present_velocity_divergence[q];
        const auto   lap_u      = sd.present_velocity_laplacians[q];
        const auto   grad_div_u = sd.present_velocity_grad_div[q];
        const auto   source_u   = sd.source_term_velocity[q];

        auto u_conv = u;
        if constexpr (BaseType::with_moving_mesh)
        {
          const auto &dxdt = sd.present_mesh_velocity_values[q];
          u_conv -= dxdt;
        }
        const auto u_dot_grad_u_ale = grad_u * u_conv;

        const double p        = sd.present_pressure_values[q];
        const auto   grad_p   = sd.present_pressure_gradients[q];
        const double source_p = sd.source_term_pressure[q];

        const auto   diffusive_flux = sd.diffusive_flux[q];
        const double dphidt         = sd.tracer_time_derivatives[q];
        const double phi            = sd.tracer_values[q];
        const auto   grad_phi       = sd.tracer_gradients[q];
        const double mu             = sd.potential_values[q];
        const auto   grad_mu        = sd.potential_gradients[q];
        const double source_phi     = sd.source_term_tracer[q];
        const double source_mu      = sd.source_term_potential[q];

        const auto &phi_u            = sd.phi_u[q];
        const auto &grad_phi_u       = sd.grad_phi_u[q];
        const auto &sym_grad_phi_u   = sd.sym_grad_phi_u[q];
        const auto &div_phi_u        = sd.div_phi_u[q];
        const auto &laplacian_phi_u  = sd.laplacian_phi_u[q];
        const auto &grad_div_phi_u   = sd.grad_div_phi_u[q];
        const auto &phi_p            = sd.phi_p[q];
        const auto &grad_phi_p       = sd.grad_phi_p[q];
        const auto &phi_phi          = sd.shape_phi[q];
        const auto &grad_phi_phi     = sd.grad_shape_phi[q];
        const auto &phi_mu           = sd.shape_mu[q];
        const auto &grad_phi_mu      = sd.grad_shape_mu[q];
        const auto &laplacian_phi_mu = sd.laplacian_shape_mu[q];

        //
        // Moving mesh related data
        //
        if constexpr (BaseType::with_moving_mesh)
        {
          phi_x             = &sd.phi_x[q];
          grad_phi_x_moving = &sd.grad_phi_x_moving[q];
          if constexpr (BaseType::with_ale_stabilization)
            hessian_phi_x_moving = &sd.hessian_phi_x_moving[q];

#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
          grad_source_term_velocity = &sd.grad_source_velocity[q];
          grad_source_pressure      = &sd.grad_source_pressure[q];
          grad_source_tracer        = &sd.grad_source_tracer[q];
          grad_source_potential     = &sd.grad_source_potential[q];
#endif
        }

        // Precompute shape functions-independent terms
        const auto to_mult_by_phi_u_i_phi_phi_j =
          (drhodphi * (dudt + u_dot_grad_u_ale - body_force) + grad_mu);

        const auto momentum_partial_residual =
          rho * (dudt - body_force + u_dot_grad_u_ale) + phi * grad_mu +
          source_u;
        const auto phi_partial_residual =
          dphidt + u_conv * grad_phi + source_phi;
        const auto mu_partial_residual =
          mu - sigma_tilde_over_eps * phi * (phi * phi - 1.) + source_mu;

        // Derivative w.r.t. phi of sigma_tilde_over_eps * phi * (phi^2 - 1)
        const double double_well_derivative =
          sigma_tilde_over_eps * (3. * phi * phi - 1.);

        double inv_rho      = 0.;
        double dinvrho_dphi = 0.;

        if constexpr (BaseType::with_stabilization)
        {
          tau          = sd.tau_supg_velocity[q];
          inv_rho      = 1. / rho;
          dinvrho_dphi = -drhodphi * inv_rho * inv_rho;

          // Compute strong residual of the momentum equation, in force units
          // (i.e. multiplied by the density); see the rhs assembler for the
          // corresponding test operators.
          strong_residual_momentum =
            rho * (dudt + grad_u * u_conv - body_force) + diffusive_flux +
            phi * grad_mu + grad_p + source_u - eta * (lap_u + grad_div_u) -
            2. * detadphi * (sym_grad_u * grad_phi);

          strong_residual_momentum_variation_phi_phi =
            to_mult_by_phi_u_i_phi_phi_j - detadphi * (lap_u + grad_div_u);
        }

        if constexpr (BaseType::with_tracer_stabilization)
        {
          tau_tracer          = sd.tau_supg_tracer[q];
          const double lap_mu = sd.potential_laplacians[q];

          // Compute strong residual of the tracer equation
          strong_residual_tracer =
            dphidt + u_conv * grad_phi - mobility * lap_mu + source_phi;
        }

        /**
         * Precompute the quantities depending only on j. Each one is the
         * variation w.r.t. one variable, and is only computed (and read) for
         * the dofs of that variable, since it vanishes for the other dofs.
         */
        for (const unsigned int j : sd.velocity_dofs)
        {
          const auto &phi_u_j = phi_u[j];

          // Read by the velocity columns of the momentum equation in the
          // generic variant, and by the SUPG strong residual
          if constexpr (!BaseType::with_lagrange ||
                        BaseType::with_stabilization)
          {
            const auto &grad_phi_u_j = grad_phi_u[j];
            to_mult_by_phi_u_i_momentum[j] =
              rho *
                (bdf_c0 * phi_u_j + grad_phi_u_j * u_conv + grad_u * phi_u_j) +
              diffusive_flux_factor * grad_phi_u_j * grad_mu;
          }

          phi_u_j_x_grad_phi[j] = phi_u_j * grad_phi;
        }

        for (const unsigned int j : sd.tracer_dofs)
          to_mult_by_phi_phi_i[j] =
            bdf_c0 * phi_phi[j] + u_conv * grad_phi_phi[j];

        for (const unsigned int j : sd.potential_dofs)
          to_mult_by_phi_u_i_potential[j] =
            diffusive_flux_factor * grad_u * grad_phi_mu[j] +
            phi * grad_phi_mu[j];

        if constexpr (BaseType::with_stabilization)
        {
          // As in the stabilized NS assembler, tau is kept constant in the
          // Newton Jacobian; only the residual and test operator are
          // linearized. The variation of strong_residual_momentum / rho,
          // tested by PSPG, also accounts for the variation of the density
          // with the tracer. The variations w.r.t. position are computed
          // separately below.

          // Variation w.r.t. velocity
          for (const unsigned int j : sd.velocity_dofs)
          {
            strong_residual_momentum_variation[j] =
              to_mult_by_phi_u_i_momentum[j] -
              eta * (laplacian_phi_u[j] + grad_div_phi_u[j]) -
              2. * detadphi * (sym_grad_phi_u[j] * grad_phi);
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j];
          }

          // Variation w.r.t. pressure
          for (const unsigned int j : sd.pressure_dofs)
          {
            strong_residual_momentum_variation[j] = grad_phi_p[j];
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j];
          }

          // Variation w.r.t. tracer
          for (const unsigned int j : sd.tracer_dofs)
          {
            strong_residual_momentum_variation[j] =
              phi_phi[j] * strong_residual_momentum_variation_phi_phi -
              2. * detadphi * (sym_grad_u * grad_phi_phi[j]);
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j] +
              dinvrho_dphi * phi_phi[j] * strong_residual_momentum;
          }

          // Variation w.r.t. potential
          for (const unsigned int j : sd.potential_dofs)
          {
            strong_residual_momentum_variation[j] =
              to_mult_by_phi_u_i_potential[j];
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j];
          }
        }

        if constexpr (BaseType::with_tracer_stabilization)
        {
          // Variations w.r.t. velocity, tracer and potential
          for (const unsigned int j : sd.velocity_dofs)
            strong_residual_tracer_variation[j] = phi_u[j] * grad_phi;
          for (const unsigned int j : sd.tracer_dofs)
            strong_residual_tracer_variation[j] =
              bdf_c0 * phi_phi[j] + u_conv * grad_phi_phi[j];
          for (const unsigned int j : sd.potential_dofs)
            strong_residual_tracer_variation[j] =
              -mobility * laplacian_phi_mu[j];
        }

        // Variations w.r.t. mesh position, for the position dofs
        if constexpr (BaseType::with_moving_mesh)
          for (const unsigned int j : sd.position_dofs)
          {
            const auto  &phi_x_j     = (*phi_x)[j];
            const auto  &G           = (*grad_phi_x_moving)[j];
            const auto   transpose_G = transpose(G);
            const double trG         = trace(G);

            const auto grad_u_x_G_j = grad_u * G;

            p_x_tr_G_j[j] = p * trG;

            /**
             * Weak laplacian-like products (e.g., grad_phi_mu \cdot grad_phi in
             * the potential equation) vary like this with the mesh position:
             *
             * delta_x_j ((grad_phi_mu \cdot grad_phi) * dx) =
             *   (-G_j^T * grad_phi_mu) * grad_phi + grad_phi_mu * (-G_j^T *
             *   grad_phi)
             *     + (grad_phi_mu * grad_phi) * trace(G_j),
             *
             * which can be written as
             *   grad_phi_mu * ((-G_j - G_j^T + trace(G_j) * I) * grad_phi
             * = grad_phi_mu * ((- 2*sym(G_j) + trace(G_j) * I) * grad_phi.
             *
             * The quantity below is the one in parentheses.
             */
            const Tensor<2, dim> val =
              trG * identity_tensor - 2. * symmetrize(G);

            // Variation of momentum
            to_mult_by_phi_u_i_moving_mesh[j] =
              momentum_partial_residual * trG +
              rho * (grad_u * (-bdf_c0 * phi_x_j - G * u_conv)) -
              phi * transpose_G * grad_mu +
              diffusive_flux_factor * grad_u * val * grad_mu;

            to_mult_by_grad_phi_u_i_moving_mesh[j] =
              p * transpose_G +
              2. * eta *
                (sym_grad_u * (trG * identity_tensor - transpose_G) -
                 symmetrize(grad_u_x_G_j));

            // Variation of continuity
            to_mult_by_phi_p_i_moving_mesh[j] =
              trace(grad_u_x_G_j) + (-div_u + source_p) * trG;

            // Variation of tracer
            to_mult_by_phi_phi_i_moving_mesh[j] =
              phi_partial_residual * trG - bdf_c0 * (phi_x_j * grad_phi) -
              u_conv * (transpose_G * grad_phi);

            to_mult_by_grad_phi_phi_i_moving_mesh[j] =
              mobility * (val * grad_mu);

            // Variation of potential
            to_mult_by_phi_mu_i_moving_mesh[j] = mu_partial_residual * trG;

            to_mult_by_grad_phi_mu_i_moving_mesh[j] =
              -sigma_tilde_times_eps * (val * grad_phi);

#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
            to_mult_by_phi_u_i_moving_mesh[j] +=
              (*grad_source_term_velocity) * phi_x_j;
            to_mult_by_phi_p_i_moving_mesh[j] +=
              (*grad_source_pressure) * phi_x_j;
            to_mult_by_phi_phi_i_moving_mesh[j] +=
              (*grad_source_tracer) * phi_x_j;
            to_mult_by_phi_mu_i_moving_mesh[j] +=
              (*grad_source_potential) * phi_x_j;
#endif

            // x-variation of the SUPG/PSPG strong residuals (frozen tau).
            // Gradients transform as grad -> grad - G^T grad, the velocity
            // gradient as grad_u -> grad_u - grad_u G, and the ALE convective
            // velocity as u_conv -> u_conv - bdf_c0 phi_x.
            if constexpr (BaseType::with_ale_stabilization)
            {
              const auto du_conv_dx   = -bdf_c0 * phi_x_j;
              const auto dgrad_u_dx   = -grad_u_x_G_j; // -(grad_u * G)
              const auto dgrad_mu_dx  = -(transpose_G * grad_mu);
              const auto dgrad_phi_dx = -(transpose_G * grad_phi);

              trace_grad_phi_x_moving[j] = trG;

              // (u_conv . grad) v varies with both u_conv and grad(v):
              // grad(v) du_conv_dx - (grad(v) G) u_conv = grad(v) w_j.
              supg_velocity_x_variation[j] = du_conv_dx - G * u_conv;

              // Variation of the momentum stabilization term w.r.t. position
              if constexpr (BaseType::with_stabilization)
              {
                const auto &H          = sd.present_velocity_hessians[q];
                const auto &K          = (*hessian_phi_x_moving)[j];
                const auto  dgrad_p_dx = -(transpose_G * grad_p);

                grad_phi_x_moving_times_residual[j] =
                  G * strong_residual_momentum;

                // d(lap_u + grad_div_u)/dx_j, with H[c][i][k] = d^2 u_c.
                // Here dx_j is the scalar mesh DoF coefficient, not a spatial
                // coordinate: this directional variation is still a vector.
                Tensor<1, dim> dlap_plus_graddiv_u_dx;
                for (unsigned int c = 0; c < dim; ++c)
                  for (unsigned int i = 0; i < dim; ++i)
                    for (unsigned int k = 0; k < dim; ++k)
                    {
                      double dH = 0.;
                      for (unsigned int m = 0; m < dim; ++m)
                        dH -= G[m][i] * H[c][m][k] + G[m][k] * H[c][i][m] +
                              K[m][i][k] * grad_u[c][m];
                      if (i == k)
                        dlap_plus_graddiv_u_dx[c] += dH;
                      if (i == c)
                        dlap_plus_graddiv_u_dx[k] += dH;
                    }

                const auto dsym_grad_u_dx = symmetrize(dgrad_u_dx);
                const auto dviscous_divergence_dx =
                  eta * dlap_plus_graddiv_u_dx +
                  2. * detadphi *
                    (dsym_grad_u_dx * grad_phi + sym_grad_u * dgrad_phi_dx);

                const auto ddiffusive_flux_dx =
                  diffusive_flux_factor *
                  (dgrad_u_dx * grad_mu + grad_u * dgrad_mu_dx);
                const auto dcapillary_dx = phi * dgrad_mu_dx;

                strong_residual_momentum_x_variation[j] =
                  rho * (dgrad_u_dx * u_conv + grad_u * du_conv_dx) +
                  dgrad_p_dx + ddiffusive_flux_dx + dcapillary_dx -
                  dviscous_divergence_dx;
#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
                strong_residual_momentum_x_variation[j] +=
                  (*grad_source_term_velocity) * phi_x_j;
#endif
              }

              // Variation of the tracer stabilization term w.r.t. position
              if constexpr (BaseType::with_tracer_stabilization)
              {
                const auto &h = sd.potential_hessians[q];
                const auto &K = (*hessian_phi_x_moving)[j];

                // d(laplacian mu)/dx_j = trace of the scalar hessian variation.
                double dlap_mu_dx = 0.;
                for (unsigned int i = 0; i < dim; ++i)
                  for (unsigned int k = 0; k < dim; ++k)
                    dlap_mu_dx -= G[k][i] * h[k][i] + G[k][i] * h[i][k] +
                                  K[k][i][i] * grad_mu[k];

                strong_residual_tracer_x_variation[j] = du_conv_dx * grad_phi +
                                                        u_conv * dgrad_phi_dx -
                                                        mobility * dlap_mu_dx;
#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
                strong_residual_tracer_x_variation[j] +=
                  (*grad_source_tracer) * phi_x_j;
#endif
              }
            }
          }

        /**
         * Assemble the local matrix, one equation at a time.
         */

        /**
         * Momentum equation
         */
        for (const unsigned int i : sd.velocity_dofs)
        {
          const unsigned int comp_i = sd.components[i];

          // Iterator to the current matrix row
          auto matrix_row = local_matrix[i];

          // Copied for the same aliasing reason as the quadrature point data
          const auto   phi_u_i          = phi_u[i];
          const auto   grad_phi_u_i     = grad_phi_u[i];
          const auto   sym_grad_phi_u_i = sym_grad_phi_u[i];
          const double div_phi_u_i      = div_phi_u[i];

          // Tracer columns: everything but phi_phi_j depends only on i
          tracer_variation_momentum_i =
            phi_u_i * to_mult_by_phi_u_i_phi_phi_j +
            2. * detadphi * scalar_product(sym_grad_phi_u_i, sym_grad_u);

          if constexpr (BaseType::with_stabilization)
          {
            u_conv_dot_grad_phi_u_i   = grad_phi_u_i * u_conv;
            residual_dot_grad_phi_u_i = strong_residual_momentum * grad_phi_u_i;
            if constexpr (BaseType::with_moving_mesh)
              residual_dot_u_conv_dot_grad_phi_u_i =
                strong_residual_momentum * u_conv_dot_grad_phi_u_i;
          }

          [[maybe_unused]] const unsigned int c_i = comp_i - u_lower;

          /**
           * Products of a vector with phi_u_i, and with the SUPG test operator
           * grad_phi_u_i u_conv. For primitive shape functions (e.g.,
           * Lagrange), phi_u_i = N_i e_{c_i} and grad_phi_u_i = e_{c_i} \otimes
           * grad(N_i), so both are parallel to e_{c_i}, and only the c_i-th
           * component of the vector is needed.
           */
          const auto phi_u_i_dot = [&](const Tensor<1, dim> &v) {
            if constexpr (BaseType::with_lagrange)
              return phi_u_i[c_i] * v[c_i];
            else
              return phi_u_i * v;
          };

          [[maybe_unused]] const auto u_conv_dot_grad_phi_u_i_dot =
            [&](const Tensor<1, dim> &v) {
              if constexpr (BaseType::with_lagrange)
                return v[c_i] * u_conv_dot_grad_phi_u_i[c_i];
              else
                return v * u_conv_dot_grad_phi_u_i;
            };

          // Velocity columns. With the lagrange flag, they are
          // assembled separately below, by pairs of scalar shape functions.
          if constexpr (!BaseType::with_lagrange)
            for (const unsigned int j : sd.velocity_dofs)
            {
              double local_matrix_ij =
                phi_u_i * to_mult_by_phi_u_i_momentum[j] +
                2. * eta * scalar_product(sym_grad_phi_u_i, sym_grad_phi_u[j]);

              if constexpr (BaseType::with_stabilization)
                // SUPG stabilization : variation w.r.t. u, of the strong
                // residual and of the test operator
                local_matrix_ij +=
                  tau * (strong_residual_momentum_variation[j] *
                           u_conv_dot_grad_phi_u_i +
                         residual_dot_grad_phi_u_i * phi_u[j]);

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }

          // Pressure columns
          for (const unsigned int j : sd.pressure_dofs)
          {
            double local_matrix_ij = -div_phi_u_i * phi_p[j];

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization : variation w.r.t. p
              local_matrix_ij += tau * u_conv_dot_grad_phi_u_i_dot(
                                         strong_residual_momentum_variation[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Tracer columns
          for (const unsigned int j : sd.tracer_dofs)
          {
            double local_matrix_ij = phi_phi[j] * tracer_variation_momentum_i;

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization : variation w.r.t. phi
              local_matrix_ij += tau * u_conv_dot_grad_phi_u_i_dot(
                                         strong_residual_momentum_variation[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Potential columns
          for (const unsigned int j : sd.potential_dofs)
          {
            double local_matrix_ij =
              phi_u_i_dot(to_mult_by_phi_u_i_potential[j]);

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization : variation w.r.t. mu
              local_matrix_ij += tau * u_conv_dot_grad_phi_u_i_dot(
                                         strong_residual_momentum_variation[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              // Double contraction grad_phi_u_i : T, with
              // T = to_mult_by_grad_phi_u_i_moving_mesh[j]. With the lagrange
              // flag, only the c_i-th row of grad_phi_u_i is nonzero.
              double grad_phi_u_i_contraction;
              if constexpr (BaseType::with_lagrange)
                grad_phi_u_i_contraction =
                  grad_phi_u_i[c_i] *
                  to_mult_by_grad_phi_u_i_moving_mesh[j][c_i];
              else
                grad_phi_u_i_contraction =
                  scalar_product(grad_phi_u_i,
                                 to_mult_by_grad_phi_u_i_moving_mesh[j]);

              double local_matrix_ij =
                phi_u_i_dot(to_mult_by_phi_u_i_moving_mesh[j]) +
                -div_phi_u_i * p_x_tr_G_j[j] + grad_phi_u_i_contraction;

              // SUPG : variation w.r.t. mesh position (frozen tau). The trace
              // term accounts for the variation of JxW_moving, which multiplies
              // local_matrix_ij below. With r the strong residual,
              // r . (grad_phi_u_i w_j) is computed as (r grad_phi_u_i) . w_j.
              if constexpr (BaseType::with_stabilization)
                local_matrix_ij +=
                  tau *
                  (u_conv_dot_grad_phi_u_i_dot(
                     strong_residual_momentum_x_variation[j]) +
                   residual_dot_grad_phi_u_i * supg_velocity_x_variation[j] +
                   residual_dot_u_conv_dot_grad_phi_u_i *
                     trace_grad_phi_x_moving[j]);

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }

        /**
         * Momentum equation, velocity columns, with the lagrange flag: for a
         * velocity space made of dim copies of the same scalar element, with
         * shape functions phi_u = N e_c, this rearranges the tensor forms of
         * the velocity columns above (reference implementation). The block
         * coupling the velocity dofs of two scalar shape functions N_a and N_b
         * has the entries
         *
         *   A(N_a e_ci, N_b e_cj) = delta_{ci,cj} D_ab
         *                         + rho N_a N_b (grad_u)_{ci,cj}
         *                         + eta (grad N_a)_{cj} (grad N_b)_{ci}
         *                         + SUPG terms,
         *
         * where D_ab gathers the mass, convection and diffusive flux terms,
         * and the diagonal part of the viscous term. These are the same for
         * all components, and are computed once for each pair (a, b).
         */
        if constexpr (BaseType::with_lagrange)
          for (unsigned int a = 0; a < sd.n_velocity_nodes; ++a)
          {
            // N_a is read from the shape function of its first component
            const unsigned int            i_a = sd.velocity_node_dofs[a * dim];
            const double                  N_a = phi_u[i_a][0];
            const Tensor<1, dim>          grad_N_a = grad_phi_u[i_a][0];
            [[maybe_unused]] const double u_conv_dot_grad_N_a =
              grad_N_a * u_conv;

            for (unsigned int b = 0; b < sd.n_velocity_nodes; ++b)
            {
              const unsigned int    j_b      = sd.velocity_node_dofs[b * dim];
              const double          N_b      = phi_u[j_b][0];
              const Tensor<1, dim> &grad_N_b = grad_phi_u[j_b][0];

              const double diagonal_ab =
                N_a * (rho * (bdf_c0 * N_b + grad_N_b * u_conv) +
                       diffusive_flux_factor * (grad_N_b * grad_mu)) +
                eta * (grad_N_a * grad_N_b);
              const double rho_N_a_N_b = rho * N_a * N_b;

              for (unsigned int ci = 0; ci < dim; ++ci)
              {
                auto matrix_row =
                  local_matrix[sd.velocity_node_dofs[a * dim + ci]];

                for (unsigned int cj = 0; cj < dim; ++cj)
                {
                  const unsigned int j = sd.velocity_node_dofs[b * dim + cj];

                  double local_matrix_ij = rho_N_a_N_b * grad_u[ci][cj] +
                                           eta * (grad_N_a[cj] * grad_N_b[ci]);
                  if (ci == cj)
                    local_matrix_ij += diagonal_ab;

                  if constexpr (BaseType::with_stabilization)
                    // SUPG stabilization : variation w.r.t. u, of the strong
                    // residual and of the test operator
                    local_matrix_ij +=
                      tau * (strong_residual_momentum_variation[j][ci] *
                               u_conv_dot_grad_N_a +
                             strong_residual_momentum[ci] * grad_N_a[cj] * N_b);

                  matrix_row[j] += local_matrix_ij * JxW_moving;
                }
              }
            }
          }

        /**
         * Continuity equation
         */
        for (const unsigned int i : sd.pressure_dofs)
        {
          auto matrix_row = local_matrix[i];

          const double phi_p_i      = phi_p[i];
          const auto   grad_phi_p_i = grad_phi_p[i];

          if constexpr (BaseType::with_stabilization &&
                        BaseType::with_moving_mesh)
            residual_dot_grad_phi_p_i = strong_residual_momentum * grad_phi_p_i;

          // Velocity columns
          for (const unsigned int j : sd.velocity_dofs)
          {
            double local_matrix_ij = -phi_p_i * div_phi_u[j];

            if constexpr (BaseType::with_stabilization)
              // PSPG stabilization : variation w.r.t. u
              local_matrix_ij -=
                tau * (pspg_residual_variation[j] * grad_phi_p_i);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Pressure, tracer and potential columns: PSPG stabilization only
          if constexpr (BaseType::with_stabilization)
          {
            const auto add_pspg_variation =
              [&](const std::vector<unsigned int> &dofs) {
                for (const unsigned int j : dofs)
                {
                  const double local_matrix_ij =
                    -tau * (pspg_residual_variation[j] * grad_phi_p_i);
                  matrix_row[j] += local_matrix_ij * JxW_moving;
                }
              };
            add_pspg_variation(sd.pressure_dofs);
            add_pspg_variation(sd.tracer_dofs);
            add_pspg_variation(sd.potential_dofs);
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              double local_matrix_ij =
                phi_p_i * to_mult_by_phi_p_i_moving_mesh[j];

              // PSPG : variation w.r.t. mesh position (frozen tau).
              if constexpr (BaseType::with_stabilization)
              {
                // d(grad_phi_p_i)/dx_j = -(G^T grad_phi_p_i), and
                // r . (G^T grad_phi_p_i) = grad_phi_p_i . (G r).
                // Density depends on the tracer coefficients, held fixed
                // in position columns; its tracer variation is above.
                local_matrix_ij -=
                  tau * inv_rho *
                  (grad_phi_p_i * (strong_residual_momentum_x_variation[j] -
                                   grad_phi_x_moving_times_residual[j]) +
                   residual_dot_grad_phi_p_i * trace_grad_phi_x_moving[j]);
              }

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }

        /**
         * Tracer equation
         */
        for (const unsigned int i : sd.tracer_dofs)
        {
          auto matrix_row = local_matrix[i];

          const double phi_phi_i      = phi_phi[i];
          const auto   grad_phi_phi_i = grad_phi_phi[i];

          if constexpr (BaseType::with_tracer_stabilization)
          {
            u_conv_dot_grad_phi_phi_i = u_conv * grad_phi_phi_i;
            residual_tracer_dot_grad_phi_phi_i =
              strong_residual_tracer * grad_phi_phi_i;
          }

          // Velocity columns
          for (const unsigned int j : sd.velocity_dofs)
          {
            double local_matrix_ij = phi_phi_i * phi_u_j_x_grad_phi[j];

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization : variation w.r.t. u
              local_matrix_ij +=
                tau_tracer * (strong_residual_tracer_variation[j] *
                                u_conv_dot_grad_phi_phi_i +
                              residual_tracer_dot_grad_phi_phi_i * phi_u[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Tracer columns
          for (const unsigned int j : sd.tracer_dofs)
          {
            double local_matrix_ij = phi_phi_i * to_mult_by_phi_phi_i[j];

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization : variation w.r.t. phi
              local_matrix_ij +=
                tau_tracer * (strong_residual_tracer_variation[j] *
                              u_conv_dot_grad_phi_phi_i);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Potential columns
          for (const unsigned int j : sd.potential_dofs)
          {
            double local_matrix_ij =
              mobility * (grad_phi_mu[j] * grad_phi_phi_i);

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization : variation w.r.t. mu
              local_matrix_ij +=
                tau_tracer * (strong_residual_tracer_variation[j] *
                              u_conv_dot_grad_phi_phi_i);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              double local_matrix_ij =
                phi_phi_i * to_mult_by_phi_phi_i_moving_mesh[j] +
                grad_phi_phi_i * to_mult_by_grad_phi_phi_i_moving_mesh[j];

              // Tracer-SUPG : variation w.r.t. mesh position (frozen tau).
              if constexpr (BaseType::with_tracer_stabilization)
                local_matrix_ij +=
                  tau_tracer *
                  (u_conv_dot_grad_phi_phi_i *
                     strong_residual_tracer_x_variation[j] +
                   strong_residual_tracer *
                     (grad_phi_phi_i * supg_velocity_x_variation[j] +
                      u_conv_dot_grad_phi_phi_i * trace_grad_phi_x_moving[j]));

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }

        /**
         * Potential equation
         */
        for (const unsigned int i : sd.potential_dofs)
        {
          auto matrix_row = local_matrix[i];

          const double phi_mu_i      = phi_mu[i];
          const auto   grad_phi_mu_i = grad_phi_mu[i];

          // Potential columns (mass)
          for (const unsigned int j : sd.potential_dofs)
          {
            const double local_matrix_ij = phi_mu_i * phi_mu[j];
            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Tracer columns
          for (const unsigned int j : sd.tracer_dofs)
          {
            const double local_matrix_ij =
              -double_well_derivative * phi_mu_i * phi_phi[j] -
              sigma_tilde_times_eps * (grad_phi_mu_i * grad_phi_phi[j]);
            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              const double local_matrix_ij =
                phi_mu_i * to_mult_by_phi_mu_i_moving_mesh[j] +
                grad_phi_mu_i * to_mult_by_grad_phi_mu_i_moving_mesh[j];
              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }
      }
    }
  } // namespace IncompressibleCHNS
} // namespace Assembly

// Explicit instantiations
#include "incompressible_chns_assemblers.inst"
