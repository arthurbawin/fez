#ifndef HEAT_ASSEMBLERS_H
#define HEAT_ASSEMBLERS_H

#include <assembly/assembler.h>
#include <parameter_reader.h>

namespace Assembly
{
  /**
   * A namespace gathering the assembly routines for the heat equation, and the
   * boundary terms shared with the other equations for the temperature, such as
   * the energy equation of the compressible Navier-Stokes solver.
   */
  namespace Heat
  {
    /**
     * Assembler for the unsteady heat equation in the volume. The assembled
     * weak form writes:
     *
     * (\phi_{T,i}, dT/dt + f) + (\nabla \phi_{T,i}, \nabla T).
     */
    template <int dim, typename ScratchData, typename CopyData>
    class VolumeAssembler : public AssemblerBase<ScratchData, CopyData>
    {
    public:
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
    };

    /**
     * Assembler for the prescribed heat flux q_n = - k \nabla T \cdot n, the
     * natural boundary term of the equations for the temperature. The assembled
     * weak form writes:
     *
     * (\phi_{T,i}, q_n)_\Gamma.
     */
    template <int dim, typename ScratchData, typename CopyData>
    class HeatFluxAssembler : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      HeatFluxAssembler(const ParameterReader<dim> &param)
        : param(param)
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
    };
  } // namespace Heat
} // namespace Assembly

#endif
