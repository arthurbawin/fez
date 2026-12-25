
#include <assembly/compressible_ns_assemblers.h>
#include <components_ordering.h>
#include <copy_data.h>
#include <deal.II/base/symmetric_tensor.h>
#include <parameter_reader.h>
#include <scratch_data.h>

namespace Assembly
{
  namespace CompressibleNavierStokes
  {
    template <int dim, typename ScratchData, typename CopyData>
    void VolumeAssembler<dim, ScratchData, CopyData>::assemble_rhs(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      auto &sd        = scratch_data;
      auto &local_rhs = copy_data.local_rhs(sd.active_fe_index);

      const double mu = param.physical_properties.fluids[0].dynamic_viscosity;
      const double k = param.physical_properties.fluids[0].thermal_conductivity;
      const double cp =
        param.physical_properties.fluids[0].heat_capacity_at_constant_pressure;

      const auto body_force = param.physical_properties.body_force;

      const SymmetricTensor<2, dim> identity_tensor =
        unit_symmetric_tensor<dim>();

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW_moving = sd.JxW_moving[q];

        const auto  &dudt       = sd.present_velocity_time_derivatives[q];
        const auto  &u          = sd.present_velocity_values[q];
        const auto  &grad_u     = sd.present_velocity_gradients[q];
        const auto  &sym_grad_u = sd.present_velocity_sym_gradients[q];
        const double div_u      = sd.present_velocity_divergence[q];
        const auto  &source_u   = sd.source_term_velocity[q];

        const double dpdt     = sd.present_pressure_time_derivatives[q];
        const double p        = sd.present_pressure_values[q];
        const auto  &grad_p   = sd.present_pressure_gradients[q];
        const double source_p = sd.source_term_pressure[q];

        const double dTdt     = sd.present_temperature_time_derivatives[q];
        const auto  &grad_T   = sd.present_temperature_gradients[q];
        const double source_T = sd.source_term_temperature[q];

        const double rho = sd.density[q];
        const double a_p = sd.a_p[q];
        const double b_T = sd.b_T[q];

        const auto &phi_u      = sd.phi_u[q];
        const auto &grad_phi_u = sd.grad_phi_u[q];
        const auto &phi_p      = sd.phi_p[q];
        const auto &phi_T      = sd.phi_T[q];
        const auto &grad_phi_T = sd.grad_phi_T[q];

        // Precompute shape functions-independent terms
        const double material_derivative_p = dpdt + u * grad_p;
        const double material_derivative_T = dTdt + u * grad_T;

        const SymmetricTensor<2, dim> sigma =
          2.0 * mu * sym_grad_u -
          (2.0 / 3.0 * mu * div_u + p) * identity_tensor;

        const Tensor<1, dim> to_mult_by_phi_u_i =
          rho * (dudt + grad_u * u - body_force) + source_u;

        const double to_mult_by_phi_p_i = div_u + a_p * material_derivative_p -
                                          b_T * material_derivative_T +
                                          source_p;

        const double to_mult_by_phi_T_i =
          rho * cp * material_derivative_T - material_derivative_p -
          2.0 * mu * scalar_product(sym_grad_u, sym_grad_u) +
          2.0 / 3.0 * mu * div_u * div_u + source_T;

        // Momentum
        for (const unsigned int i : sd.velocity_dofs)
          local_rhs(i) -= (to_mult_by_phi_u_i * phi_u[i] +
                           scalar_product(sigma, grad_phi_u[i])) *
                          JxW_moving;

        // Continuity
        for (const unsigned int i : sd.pressure_dofs)
          local_rhs(i) -= to_mult_by_phi_p_i * phi_p[i] * JxW_moving;

        // Energy
        for (const unsigned int i : sd.temperature_dofs)
          local_rhs(i) -=
            (to_mult_by_phi_T_i * phi_T[i] + k * grad_phi_T[i] * grad_T) *
            JxW_moving;
      }
    }

    template <int dim, typename ScratchData, typename CopyData>
    void VolumeAssembler<dim, ScratchData, CopyData>::assemble_matrix(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      auto &sd           = scratch_data;
      auto &local_matrix = copy_data.local_matrix(sd.active_fe_index);

      const double mu = param.physical_properties.fluids[0].dynamic_viscosity;
      const double k = param.physical_properties.fluids[0].thermal_conductivity;
      const double cp =
        param.physical_properties.fluids[0].heat_capacity_at_constant_pressure;

      const auto body_force = param.physical_properties.body_force;

      const double bdf_c0 = sd.bdf_c0;

      // Factors of the test functions phi_u_i, phi_p_i and phi_T_i in the
      // variations of the residuals with respect to each dof j
      std::vector<Tensor<1, dim>> to_mult_by_phi_u_i(sd.dofs_per_cell);
      std::vector<double>         to_mult_by_phi_p_i(sd.dofs_per_cell);
      std::vector<double>         to_mult_by_phi_T_i(sd.dofs_per_cell);

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW_moving = sd.JxW_moving[q];

        const auto  &dudt       = sd.present_velocity_time_derivatives[q];
        const auto  &u          = sd.present_velocity_values[q];
        const auto  &grad_u     = sd.present_velocity_gradients[q];
        const auto  &sym_grad_u = sd.present_velocity_sym_gradients[q];
        const double div_u      = sd.present_velocity_divergence[q];

        const double dpdt   = sd.present_pressure_time_derivatives[q];
        const auto  &grad_p = sd.present_pressure_gradients[q];

        const double dTdt   = sd.present_temperature_time_derivatives[q];
        const auto  &grad_T = sd.present_temperature_gradients[q];

        const double rho = sd.density[q];
        const double a_p = sd.a_p[q];
        const double b_T = sd.b_T[q];

        const auto &phi_u          = sd.phi_u[q];
        const auto &grad_phi_u     = sd.grad_phi_u[q];
        const auto &sym_grad_phi_u = sd.sym_grad_phi_u[q];
        const auto &div_phi_u      = sd.div_phi_u[q];
        const auto &phi_p          = sd.phi_p[q];
        const auto &grad_phi_p     = sd.grad_phi_p[q];
        const auto &phi_T          = sd.phi_T[q];
        const auto &grad_phi_T     = sd.grad_phi_T[q];

        // Precompute shape functions-independent terms. The variations of the
        // thermodynamic coefficients are:
        //
        //  d(rho)/dp =  rho * a_p,  d(a_p)/dp = - a_p^2,
        //  d(rho)/dT = -rho * b_T,  d(b_T)/dT = - b_T^2.
        const double         rho_cp                = rho * cp;
        const Tensor<1, dim> acceleration          = dudt + grad_u * u;
        const double         material_derivative_p = dpdt + u * grad_p;
        const double         material_derivative_T = dTdt + u * grad_T;

        const Tensor<1, dim> to_mult_by_phi_u_i_phi_p_j =
          rho * a_p * (acceleration - body_force);
        const Tensor<1, dim> to_mult_by_phi_u_i_phi_T_j =
          -rho * b_T * (acceleration - body_force);
        const Tensor<1, dim> to_mult_by_phi_p_i_phi_u_j =
          a_p * grad_p - b_T * grad_T;
        const Tensor<1, dim> to_mult_by_phi_T_i_phi_u_j =
          rho_cp * grad_T - grad_p;

        // Precompute quantities depending only on j
        for (const unsigned int j : sd.velocity_dofs)
        {
          to_mult_by_phi_u_i[j] =
            rho * (bdf_c0 * phi_u[j] + grad_phi_u[j] * u + grad_u * phi_u[j]);

          to_mult_by_phi_p_i[j] =
            div_phi_u[j] + to_mult_by_phi_p_i_phi_u_j * phi_u[j];

          to_mult_by_phi_T_i[j] =
            to_mult_by_phi_T_i_phi_u_j * phi_u[j] -
            4.0 * mu * scalar_product(sym_grad_u, sym_grad_phi_u[j]) +
            4.0 / 3.0 * mu * div_u * div_phi_u[j];
        }

        for (const unsigned int j : sd.pressure_dofs)
        {
          const double material_derivative_phi_p_j =
            bdf_c0 * phi_p[j] + u * grad_phi_p[j];

          to_mult_by_phi_u_i[j] = to_mult_by_phi_u_i_phi_p_j * phi_p[j];

          to_mult_by_phi_p_i[j] =
            a_p * (material_derivative_phi_p_j -
                   a_p * material_derivative_p * phi_p[j]);

          to_mult_by_phi_T_i[j] =
            rho_cp * a_p * material_derivative_T * phi_p[j] -
            material_derivative_phi_p_j;
        }

        for (const unsigned int j : sd.temperature_dofs)
        {
          const double material_derivative_phi_T_j =
            bdf_c0 * phi_T[j] + u * grad_phi_T[j];

          to_mult_by_phi_u_i[j] = to_mult_by_phi_u_i_phi_T_j * phi_T[j];

          // Common factor of the variations of -b_T * (dTdt + u * grad_T) in
          // the continuity equation and rho_cp * (dTdt + u * grad_T) in the
          // energy equation
          const double variation = material_derivative_phi_T_j -
                                   b_T * material_derivative_T * phi_T[j];

          to_mult_by_phi_p_i[j] = -b_T * variation;
          to_mult_by_phi_T_i[j] = rho_cp * variation;
        }

        /**
         * Momentum equation
         */
        for (const unsigned int i : sd.velocity_dofs)
        {
          // Iterator to the current matrix row
          auto matrix_row = local_matrix[i];

          const auto  &phi_u_i      = phi_u[i];
          const auto  &grad_phi_u_i = grad_phi_u[i];
          const double div_phi_u_i  = div_phi_u[i];

          for (const unsigned int j : sd.velocity_dofs)
            matrix_row[j] +=
              (phi_u_i * to_mult_by_phi_u_i[j] +
               2.0 * mu * scalar_product(sym_grad_phi_u[j], grad_phi_u_i) -
               2.0 / 3.0 * mu * div_phi_u[j] * div_phi_u_i) *
              JxW_moving;

          for (const unsigned int j : sd.pressure_dofs)
            matrix_row[j] +=
              (phi_u_i * to_mult_by_phi_u_i[j] - div_phi_u_i * phi_p[j]) *
              JxW_moving;

          for (const unsigned int j : sd.temperature_dofs)
            matrix_row[j] += phi_u_i * to_mult_by_phi_u_i[j] * JxW_moving;
        }

        /**
         * Continuity equation
         */
        for (const unsigned int i : sd.pressure_dofs)
        {
          auto         matrix_row = local_matrix[i];
          const double phi_p_i    = phi_p[i];

          for (unsigned int j = 0; j < sd.dofs_per_cell; ++j)
            matrix_row[j] += phi_p_i * to_mult_by_phi_p_i[j] * JxW_moving;
        }

        /**
         * Energy equation
         */
        for (const unsigned int i : sd.temperature_dofs)
        {
          auto         matrix_row   = local_matrix[i];
          const double phi_T_i      = phi_T[i];
          const auto  &grad_phi_T_i = grad_phi_T[i];

          for (unsigned int j = 0; j < sd.dofs_per_cell; ++j)
            matrix_row[j] += phi_T_i * to_mult_by_phi_T_i[j] * JxW_moving;

          for (const unsigned int j : sd.temperature_dofs)
            matrix_row[j] += k * grad_phi_T_i * grad_phi_T[j] * JxW_moving;
        }
      }
    }

    template <int dim, typename ScratchData, typename CopyData>
    void TractionAssembler<dim, ScratchData, CopyData>::assemble_rhs(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      if (!copy_data.cell_is_at_boundary)
        return;

      using namespace BoundaryConditions;

      auto &sd        = scratch_data;
      auto &local_rhs = copy_data.local_rhs(sd.active_fe_index);

      const double mu = param.physical_properties.fluids[0].dynamic_viscosity;
      const SymmetricTensor<2, dim> identity_tensor =
        unit_symmetric_tensor<dim>();

      for (unsigned int i_face = 0; i_face < sd.n_faces; ++i_face)
        if (sd.face_at_boundary[i_face])
        {
          const auto &fluid_bc = param.fluid_bc.at(sd.face_boundary_id[i_face]);

          // Traction prescribed on the free components of a partial Dirichlet
          // condition (exact solution or user data)
          if (fluid_bc.dirichlet_components != DirichletComponents::all)
          {
            for (unsigned int q = 0; q < sd.n_faces_q_points; ++q)
            {
              const double face_JxW_moving = sd.face_JxW_moving[i_face][q];
              const auto  &n               = sd.face_normals_moving[i_face][q];

              // Traction sigma n = (-p I + tau) n
              Tensor<1, dim> sigma_dot_n;
              if (fluid_bc.type == FluidBCType::input_function)
                sigma_dot_n = sd.face_input_traction_values[i_face][q];
              else
              {
                const auto &grad_u_exact =
                  sd.exact_face_velocity_gradients[i_face][q];
                const double div_u_exact =
                  sd.exact_face_velocity_divergences[i_face][q];
                const double p_exact = sd.exact_face_pressure_values[i_face][q];

                const SymmetricTensor<2, dim> sym_grad_u_exact =
                  symmetrize(grad_u_exact);
                const SymmetricTensor<2, dim> tau =
                  2.0 * mu * sym_grad_u_exact -
                  2.0 / 3.0 * mu * div_u_exact * identity_tensor;

                sigma_dot_n = (tau - p_exact * identity_tensor) * n;
              }

              sigma_dot_n =
                project_onto_free_components(fluid_bc.dirichlet_components,
                                             n,
                                             sigma_dot_n);

              const auto &phi_u = sd.phi_u_face[i_face][q];

              for (const unsigned int i : sd.velocity_dofs)
                local_rhs(i) -= -(sigma_dot_n * phi_u[i]) * face_JxW_moving;
            }
          }

          // Pressure condition on a face (traction)
          if (fluid_bc.type == FluidBCType::weak_pressure ||
              fluid_bc.type ==
                FluidBCType::no_tangential_flow_with_weak_pressure)
          {
            for (unsigned int q = 0; q < sd.n_faces_q_points; ++q)
            {
              const double face_JxW_moving = sd.face_JxW_moving[i_face][q];
              const auto  &n               = sd.face_normals_moving[i_face][q];

              const auto &grad_u =
                sd.present_face_velocity_gradients[i_face][q];
              const double div_u =
                sd.present_face_velocity_divergence[i_face][q];
              const double p_in = sd.face_input_pressure_values[i_face][q];

              const SymmetricTensor<2, dim> sym_grad_u = symmetrize(grad_u);
              const SymmetricTensor<2, dim> tau =
                2.0 * mu * sym_grad_u -
                2.0 / 3.0 * mu * div_u * identity_tensor;

              const Tensor<1, dim> sigma_dot_n =
                (tau - p_in * identity_tensor) * n;

              const auto &phi_u = sd.phi_u_face[i_face][q];

              for (const unsigned int i : sd.velocity_dofs)
                local_rhs(i) -= -(sigma_dot_n * phi_u[i]) * face_JxW_moving;
            }
          }
        }
    }

    template <int dim, typename ScratchData, typename CopyData>
    void TractionAssembler<dim, ScratchData, CopyData>::assemble_matrix(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      if (!copy_data.cell_is_at_boundary)
        return;

      using namespace BoundaryConditions;

      auto &sd           = scratch_data;
      auto &local_matrix = copy_data.local_matrix(sd.active_fe_index);

      const double mu = param.physical_properties.fluids[0].dynamic_viscosity;

      std::vector<Tensor<1, dim>> to_mult_by_phi_u_i(sd.dofs_per_cell);

      for (unsigned int i_face = 0; i_face < sd.n_faces; ++i_face)
        if (sd.face_at_boundary[i_face])
        {
          const auto &fluid_bc = param.fluid_bc.at(sd.face_boundary_id[i_face]);

          if (fluid_bc.type == FluidBCType::weak_pressure ||
              fluid_bc.type ==
                FluidBCType::no_tangential_flow_with_weak_pressure)
          {
            for (unsigned int q = 0; q < sd.n_faces_q_points; ++q)
            {
              const double face_JxW_moving = sd.face_JxW_moving[i_face][q];
              const auto  &n               = sd.face_normals_moving[i_face][q];

              const auto &phi_u          = sd.phi_u_face[i_face][q];
              const auto &sym_grad_phi_u = sd.sym_grad_phi_u_face[i_face][q];
              const auto &div_phi_u      = sd.div_phi_u_face[i_face][q];

              // Precompute the viscous traction of the shape functions
              for (const unsigned int j : sd.velocity_dofs)
                to_mult_by_phi_u_i[j] = -2.0 * mu * (sym_grad_phi_u[j] * n) +
                                        2.0 / 3.0 * mu * div_phi_u[j] * n;

              for (const unsigned int i : sd.velocity_dofs)
              {
                auto        matrix_row = local_matrix[i];
                const auto &phi_u_i    = phi_u[i];

                for (const unsigned int j : sd.velocity_dofs)
                  matrix_row[j] +=
                    phi_u_i * to_mult_by_phi_u_i[j] * face_JxW_moving;
              }
            }
          }
        }
    }

    template <int dim, typename ScratchData, typename CopyData>
    void HeatFluxAssembler<dim, ScratchData, CopyData>::assemble_rhs(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      if (!copy_data.cell_is_at_boundary)
        return;

      using namespace BoundaryConditions;

      auto &sd        = scratch_data;
      auto &local_rhs = copy_data.local_rhs(sd.active_fe_index);

      for (unsigned int i_face = 0; i_face < sd.n_faces; ++i_face)
        if (sd.face_at_boundary[i_face])
        {
          const auto &heat_bc = param.heat_bc.at(sd.face_boundary_id[i_face]);

          if (heat_bc.type == HeatBCType::heat_flux)
          {
            for (unsigned int q = 0; q < sd.n_faces_q_points; ++q)
            {
              const double face_JxW_moving = sd.face_JxW_moving[i_face][q];
              const double q_n   = sd.face_input_heat_flux_values[i_face][q];
              const auto  &phi_T = sd.phi_T_face[i_face][q];

              for (const unsigned int i : sd.temperature_dofs)
                local_rhs(i) -= q_n * phi_T[i] * face_JxW_moving;
            }
          }
        }
    }
  } // namespace CompressibleNavierStokes
} // namespace Assembly

// Explicit instantiations
#include "compressible_ns_assemblers.inst"
