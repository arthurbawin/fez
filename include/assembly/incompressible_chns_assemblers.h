#ifndef INCOMPRESSIBLE_CHNS_ASSEMBLERS_H
#define INCOMPRESSIBLE_CHNS_ASSEMBLERS_H

#include <assembly/assembler.h>
#include <boundary_conditions.h>
#include <components_ordering.h>
#include <deal.II/base/table.h>
#include <parameter_reader.h>

#include <type_traits>

namespace Assembly
{
  /**
   * A namespace gathering the assembly routines for the (quasi-)incompressible
   * Cahn-Hilliard Navier-Stokes models.
   */
  namespace IncompressibleCHNS
  {
    /**
     * These flags are used to specify which terms to assemble in addition to
     * the base incompressible CHNS system.
     */
    enum AssemblyFlags : unsigned int
    {
      /**
       * Assemble the incompressible CHNS system without any stabilization.
       */
      chns = 0,

      /**
       * Add SUPG/PSPG stabilization forms for the Navier-Stokes equations.
       */
      stabilization = 1 << 0,

      /**
       * Add SUPG stabilization form for the phase tracer equation.
       */
      tracer_stabilization = 1 << 1,

      /**
       * Account for moving mesh contributions (ALE).
       */
      moving_mesh = 1 << 2,

      /**
       * Optimize assembly for primitive velocity shape functions, whose
       * velocity space is dim copies of the same scalar space (e.g., Lagrange
       * elements): each shape function is a scalar shape function N times a
       * unit vector e_c. The momentum equation is then assembled with the
       * corresponding scalar forms, e.g., phi_u_i . v = N_i v[c_i], instead of
       * the tensor forms, and its velocity-velocity block by pairs of scalar
       * shape functions.
       */
      lagrange = 1 << 3
    };

    /**
     * Create the volume and relevant boundary assemblers, and store them as
     * unique pointers in @p assemblers.
     */
    template <int dim,
              typename ScratchData,
              typename CopyData,
              bool with_moving_mesh>
    void setup_assemblers(
      const ParameterReader<dim>         &param,
      const ComponentOrdering            &ordering,
      const Table<2, DoFTools::Coupling> &coupling_table,
      std::vector<std::unique_ptr<AssemblerBase<ScratchData, CopyData>>>
        &assemblers);

    /**
     * Abstract base class for the incompressible CHNS forms.
     */
    template <typename ScratchData,
              typename CopyData,
              unsigned int assembly_flags>
    class Base : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      /**
       * Constructor
       */
      Base(const ComponentOrdering &ordering)
        : ordering(ordering)
      {}

    public:
      static constexpr bool with_stabilization =
        (assembly_flags & stabilization) != 0;
      static constexpr bool with_tracer_stabilization =
        (assembly_flags & tracer_stabilization) != 0;
      static constexpr bool with_moving_mesh =
        (assembly_flags & moving_mesh) != 0;
      static constexpr bool with_ale_stabilization =
        with_moving_mesh && (with_stabilization || with_tracer_stabilization);
      static constexpr bool with_lagrange = (assembly_flags & lagrange) != 0;

      const ComponentOrdering &ordering;
    };

    /**
     * Assembler for the incompressible CHNS system in the volume.
     *
     * TODO: Add expression of the weak form.
     *
     * Without the "lagrange" flag, the matrix is assembled by writing the
     * momentum equation with the tensor forms of the vector-valued velocity
     * shape functions, e.g., phi_u_i * v and 2 * eta * sym_grad(phi_u_i) :
     * sym_grad(phi_u_j), as in the deal.II tutorials. This is very readable,
     * but not the most efficient, since the shape functions in phi_u_i are
     * nonzero for only one component, and a lot of trivial zero computations
     * are thus performed.
     *
     * With "lagrange", this property is used to optimize assembly: dot products
     * and double contractions are rewritten in terms of scalar shape functions,
     * and the velocity-velocity block is assembled by pairs of scalar shape
     * functions. This is only possible if the velocity finite element space is
     * made of dim copies of the same scalar element.
     */
    template <int dim,
              typename ScratchData,
              typename CopyData,
              unsigned int assembly_flags = chns>
    class VolumeAssembler : public Base<ScratchData, CopyData, assembly_flags>
    {
      using BaseType = Base<ScratchData, CopyData, assembly_flags>;

    public:
      VolumeAssembler(const ComponentOrdering            &ordering,
                      const Table<2, DoFTools::Coupling> &coupling_table)
        : Base<ScratchData, CopyData, assembly_flags>(ordering)
        , coupling_table(coupling_table)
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
      const Table<2, DoFTools::Coupling> &coupling_table;
    };
  } // namespace IncompressibleCHNS
} // namespace Assembly

/* ---------------- Template functions ----------------- */

namespace Assembly
{
  namespace IncompressibleCHNS
  {
    template <int dim,
              typename ScratchData,
              typename CopyData,
              bool with_moving_mesh>
    void setup_assemblers(
      const ParameterReader<dim>         &param,
      const ComponentOrdering            &ordering,
      const Table<2, DoFTools::Coupling> &coupling_table,
      std::vector<std::unique_ptr<AssemblerBase<ScratchData, CopyData>>>
        &assemblers)
    {
      // Perform some static checks where possible:
      static_assert(with_moving_mesh == ScratchData::enable_pseudo_solid,
                    "To enable moving_mesh computations in the CHNS "
                    "assemblers, the provided ScratchData should be "
                    "initialized with a pseudo-solid update flag.");

      using namespace BoundaryConditions;

      // There is no traction boundary assembler for the CHNS equations for now
      AssertThrow(!has_boundary_condition(param.fluid_bc, Type::open_mms),
                  ExcMessage(
                    "The open_mms boundary condition is not implemented for "
                    "the Cahn-Hilliard Navier-Stokes solver."));

      const bool supg        = param.stabilization.enable_supg;
      const bool tracer_supg = param.stabilization.enable_tracer_supg;
      constexpr unsigned int moving_mesh_flag =
        with_moving_mesh ? moving_mesh : chns;

      // Assign the volume assembler with the flags in @p base_flags (an
      // std::integral_constant), the moving mesh flag and the stabilization
      // flags enabled in the parameters
      const auto add_volume_assembler = [&](auto base_flags) {
        constexpr unsigned int flags =
          decltype(base_flags)::value | moving_mesh_flag;

        if (supg && tracer_supg)
          assemblers.emplace_back(
            std::make_unique<
              VolumeAssembler<dim,
                              ScratchData,
                              CopyData,
                              flags | stabilization | tracer_stabilization>>(
              ordering, coupling_table));
        else if (supg)
          assemblers.emplace_back(
            std::make_unique<VolumeAssembler<dim,
                                             ScratchData,
                                             CopyData,
                                             flags | stabilization>>(
              ordering, coupling_table));
        else if (tracer_supg)
          assemblers.emplace_back(
            std::make_unique<VolumeAssembler<dim,
                                             ScratchData,
                                             CopyData,
                                             flags | tracer_stabilization>>(
              ordering, coupling_table));
        else
          assemblers.emplace_back(
            std::make_unique<
              VolumeAssembler<dim, ScratchData, CopyData, flags>>(
              ordering, coupling_table));
      };

      if (param.debug.reference_assemblers)
        add_volume_assembler(std::integral_constant<unsigned int, chns>());
      else
        add_volume_assembler(std::integral_constant<unsigned int, lagrange>());

      // Assign the relevant boundary assemblers
      // ...
    }
  } // namespace IncompressibleCHNS
} // namespace Assembly

#endif
