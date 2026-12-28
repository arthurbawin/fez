#include <assembly/heat_assemblers.h>
#include <boundary_conditions.h>
#include <copy_data.h>
#include <parameter_reader.h>
#include <scratch_data.h>
#include <scratch_data_heat.h>

namespace Assembly
{
  namespace Heat
  {
    template <int dim, typename ScratchData, typename CopyData>
    void VolumeAssembler<dim, ScratchData, CopyData>::assemble_matrix(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      auto &sd           = scratch_data;
      auto &local_matrix = copy_data.local_matrix(sd.active_fe_index);

      const double bdf_c0 = sd.bdf_c0;

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW        = sd.JxW[q];
        const auto  &phi_t      = sd.phi_t[q];
        const auto  &grad_phi_t = sd.grad_phi_t[q];

        for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
        {
          const auto &phi_t_i      = phi_t[i];
          const auto &grad_phi_t_i = grad_phi_t[i];

          for (unsigned int j = 0; j < sd.dofs_per_cell; ++j)
          {
            local_matrix(i, j) +=
              (bdf_c0 * phi_t_i * phi_t[j] + grad_phi_t_i * grad_phi_t[j]) *
              JxW;
          }
        }
      }
    }

    template <int dim, typename ScratchData, typename CopyData>
    void VolumeAssembler<dim, ScratchData, CopyData>::assemble_rhs(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      auto &sd        = scratch_data;
      auto &local_rhs = copy_data.local_rhs(sd.active_fe_index);

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW = sd.JxW[q];

        const auto  &grad_T        = sd.temperature_gradients[q];
        const double dTdt          = sd.temperature_time_derivatives[q];
        const double source_term_T = sd.source_term_temperature[q];

        const auto &phi_t      = sd.phi_t[q];
        const auto &grad_phi_t = sd.grad_phi_t[q];

        for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
        {
          local_rhs(i) -=
            (phi_t[i] * (dTdt + source_term_T) + grad_phi_t[i] * grad_T) * JxW;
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
  } // namespace Heat
} // namespace Assembly

// Explicit instantiation
#include "heat_assemblers.inst"
