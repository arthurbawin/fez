#ifndef COMPRESSIBLE_NS_ASSEMBLERS_H
#define COMPRESSIBLE_NS_ASSEMBLERS_H

#include <assembly/assembler.h>
#include <boundary_conditions.h>
#include <components_ordering.h>
#include <parameter_reader.h>

#include <memory>
#include <vector>

namespace Assembly
{
  /**
   * A namespace gathering the assembly routines for the nonstabilized
   * compressible Navier-Stokes equations, including the energy equation.
   */
  namespace CompressibleNavierStokes
  {
    /**
     * Create the volume and relevant boundary assemblers, and store them as
     * unique pointers in @p assemblers.
     */
    template <int dim, typename ScratchData, typename CopyData>
    void setup_assemblers(
      const ParameterReader<dim> &param,
      const ComponentOrdering    &ordering,
      std::vector<std::unique_ptr<AssemblerBase<ScratchData, CopyData>>>
        &assemblers);

    /**
     * Assembler for the continuity, momentum and energy equations in the
     * volume.
     */
    template <int dim, typename ScratchData, typename CopyData>
    class VolumeAssembler : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      VolumeAssembler(const ParameterReader<dim> &param,
                      const ComponentOrdering    &ordering)
        : param(param)
        , ordering(ordering)
      {}

      /**
       * Assemble local matrix.
       */
      virtual void assemble_matrix(const ScratchData &scratch_data,
                                   CopyData          &copy_data) const override;

      /**
       * Assemble local right-hand side vector.
       */
      virtual void assemble_rhs(const ScratchData &scratch_data,
                                CopyData          &copy_data) const override;

    public:
      const ParameterReader<dim> &param;
      const ComponentOrdering    &ordering;
    };

    /**
     * Assembler for the natural boundary term of the momentum equation. The
     * assembled weak form writes:
     *
     * (\phi_{u,i}, - t)_\Gamma,
     *
     * where t is the traction:
     *
     * - on the boundaries with a partial Dirichlet condition, t is the
     *   projection onto the free components of the user-provided traction (for
     *   input_function) or of the traction of the exact solution (for
     *   exact_solution),
     *
     * - on the boundaries with a weakly enforced pressure p_in,
     *   t = - p_in n + tau(u) n, with tau(u) the viscous stress of the
     * solution.
     */
    template <int dim, typename ScratchData, typename CopyData>
    class TractionAssembler : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      TractionAssembler(const ParameterReader<dim> &param,
                        const ComponentOrdering    &ordering)
        : param(param)
        , ordering(ordering)
      {}

      /**
       * Assemble local matrix. Only the viscous stress on the boundaries with a
       * weakly enforced pressure depends on the solution.
       */
      virtual void assemble_matrix(const ScratchData &scratch_data,
                                   CopyData          &copy_data) const override;

      /**
       * Assemble local right-hand side vector.
       */
      virtual void assemble_rhs(const ScratchData &scratch_data,
                                CopyData          &copy_data) const override;

      virtual bool uses_face_data() const override { return true; }

    public:
      const ParameterReader<dim> &param;
      const ComponentOrdering    &ordering;
    };

    /**
     * Assembler for the prescribed heat flux q_n, the natural boundary term of
     * the energy equation. The assembled weak form writes:
     *
     * (\phi_{T,i}, q_n)_\Gamma.
     */
    template <int dim, typename ScratchData, typename CopyData>
    class HeatFluxAssembler : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      HeatFluxAssembler(const ParameterReader<dim> &param,
                        const ComponentOrdering    &ordering)
        : param(param)
        , ordering(ordering)
      {}

      /**
       * This form has no local matrix to assemble.
       */
      virtual void assemble_matrix(const ScratchData &,
                                   CopyData &) const override
      {}

      /**
       * Assemble local right-hand side vector.
       */
      virtual void assemble_rhs(const ScratchData &scratch_data,
                                CopyData          &copy_data) const override;

      virtual bool uses_face_data() const override { return true; }

    public:
      const ParameterReader<dim> &param;
      const ComponentOrdering    &ordering;
    };
  } // namespace CompressibleNavierStokes
} // namespace Assembly

/* ---------------- Template functions ----------------- */

namespace Assembly
{
  namespace CompressibleNavierStokes
  {
    template <int dim, typename ScratchData, typename CopyData>
    void setup_assemblers(
      const ParameterReader<dim> &param,
      const ComponentOrdering    &ordering,
      std::vector<std::unique_ptr<AssemblerBase<ScratchData, CopyData>>>
        &assemblers)
    {
      static_assert(
        ScratchData::enable_compressible,
        "The assemblers for the compressible Navier-Stokes equations require "
        "data whose computation was not enabled in the provided ScratchData.");

      using namespace BoundaryConditions;

      // Assign the volume assembler
      assemblers.emplace_back(
        std::make_unique<VolumeAssembler<dim, ScratchData, CopyData>>(
          param, ordering));

      // Assign the relevant boundary assemblers
      if (has_partial_dirichlet_condition(param.fluid_bc) ||
          has_boundary_condition(param.fluid_bc, FluidBCType::weak_pressure) ||
          has_boundary_condition(
            param.fluid_bc, FluidBCType::no_tangential_flow_with_weak_pressure))
        assemblers.emplace_back(
          std::make_unique<TractionAssembler<dim, ScratchData, CopyData>>(
            param, ordering));

      if (has_boundary_condition(param.heat_bc, HeatBCType::heat_flux))
        assemblers.emplace_back(
          std::make_unique<HeatFluxAssembler<dim, ScratchData, CopyData>>(
            param, ordering));
    }
  } // namespace CompressibleNavierStokes
} // namespace Assembly

#endif
