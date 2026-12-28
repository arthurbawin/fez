#ifndef FE_VALUES_DRIVER_H
#define FE_VALUES_DRIVER_H

#include <assembly/assembler.h>
#include <assembly/driver.h>
#include <compare_matrix.h>
#include <copy_data.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/work_stream.h>
#include <source_terms.h>

#include <algorithm>
#include <memory>
#include <vector>

namespace Assembly
{
  /**
   * Assembly driver computing the local matrix and right-hand side of each cell
   * with a ScratchData, which evaluates the FEValues data on the cell, and a
   * list of assemblers, which add the terms of the weak form.
   *
   * With hp solvers (n_hp_partitions > 1), the local data of each cell are
   * stored in the CopyData partition of its active fe index.
   */
  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions = 1>
  class FEValuesDriver : public DriverBase<dim>
  {
  public:
    using ScratchData  = ScratchDataType;
    using CopyData     = CopyDataBase<n_hp_partitions>;
    using Assembler    = AssemblerBase<ScratchData, CopyData>;
    using CellIterator = typename DoFHandler<dim>::active_cell_iterator;

    /**
     * Constructor. This also sets up @p scratch_data:
     *
     * - with manufactured solutions, whose source terms are expensive to
     *   evaluate, @p source_term_cache is attached to it, so that the source
     *   terms are evaluated once per time step on a fixed mesh instead of at
     *   each assembly. This pointer is null otherwise.
     * - the data on the boundary faces are computed only if at least one of the
     *   @p assemblers reads them.
     */
    FEValuesDriver(std::unique_ptr<ScratchData>            scratch_data,
                   std::vector<std::unique_ptr<Assembler>> assemblers,
                   SourceTermCache<dim>                   *source_term_cache);

    /**
     * Add the local matrices to the system matrix. If the analytic Jacobian is
     * disabled in the parameters, the local matrices are computed by finite
     * differences of the local right-hand sides.
     */
    virtual void assemble_matrix(const Context<dim> &context) override;

    virtual void assemble_rhs(const Context<dim> &context) override;

    virtual void
    compare_analytical_matrix_with_fd(const Context<dim> &context) override;

    /**
     * Compute the local matrix of @p cell and store it in @p copy_data. This
     * does nothing if the cell is not locally owned.
     */
    void assemble_local_matrix(const CellIterator &cell,
                               ScratchData        &scratch_data,
                               CopyData           &copy_data,
                               const Context<dim> &context) const;

    /**
     * Same as above, for the local right-hand side.
     */
    void assemble_local_rhs(const CellIterator &cell,
                            ScratchData        &scratch_data,
                            CopyData           &copy_data,
                            const Context<dim> &context) const;

    /**
     * Return the scratch data, for the solvers evaluating fields on the cells
     * outside of the assembly.
     */
    ScratchData &get_scratch_data();

  private:
    /**
     * Prepare @p scratch_data and @p copy_data to assemble on @p cell. Return
     * false if there is nothing to assemble, i.e., if the cell is not locally
     * owned.
     */
    bool reinit(const CellIterator &cell,
                ScratchData        &scratch_data,
                CopyData           &copy_data,
                const Context<dim> &context) const;

    /**
     * Add the local matrix in @p copy_data to the system matrix.
     */
    void copy_local_to_global_matrix(const CopyData     &copy_data,
                                     const Context<dim> &context) const;

    /**
     * Add the local right-hand side in @p copy_data to the system right-hand
     * side.
     */
    void copy_local_to_global_rhs(const CopyData     &copy_data,
                                  const Context<dim> &context) const;

  private:
    std::unique_ptr<ScratchData>            scratch_data;
    std::vector<std::unique_ptr<Assembler>> assemblers;
  };
} // namespace Assembly

/* ---------------- template and inline functions ----------------- */

namespace Assembly
{
  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::FEValuesDriver(
    std::unique_ptr<ScratchData>            scratch_data_in,
    std::vector<std::unique_ptr<Assembler>> assemblers_in,
    SourceTermCache<dim>                   *source_term_cache)
    : scratch_data(std::move(scratch_data_in))
    , assemblers(std::move(assemblers_in))
  {
    scratch_data->set_source_term_cache(source_term_cache);
    scratch_data->set_enable_face_data(std::any_of(
      assemblers.begin(), assemblers.end(), [](const auto &assembler) {
        return assembler->uses_face_data();
      }));
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::assemble_matrix(
    const Context<dim> &context)
  {
#if defined(FEZ_WITH_PETSC)
    AssertThrow(
      MultithreadInfo::n_threads() == 1,
      ExcMessage(
        "Assembly is running with more than 1 thread, but uses PETSc wrappers "
        "for parallel matrix and vectors, which are not thread safe."));
#endif

    const auto    &dof_handler = context.dof_handler;
    const CopyData sample_copy_data(dof_handler.get_fe_collection());

    const auto copier = [&](const CopyData &copy_data) {
      this->copy_local_to_global_matrix(copy_data, context);
    };

    if (context.param.nonlinear_solver.analytic_jacobian)
    {
      const auto worker = [&](const CellIterator &cell,
                              ScratchData        &scratch_data,
                              CopyData           &copy_data) {
        this->assemble_local_matrix(cell, scratch_data, copy_data, context);
      };

      // Assemble matrix (multithreaded if supported)
      WorkStream::run(dof_handler.begin_active(),
                      dof_handler.end(),
                      worker,
                      copier,
                      *scratch_data,
                      sample_copy_data);
    }
    else
    {
      const auto local_rhs_function = [&](const CellIterator &cell,
                                          ScratchData        &scratch_data,
                                          CopyData           &copy_data) {
        this->assemble_local_rhs(cell, scratch_data, copy_data, context);
      };

      // Serial loop: the finite differences perturb the shared ghosted vector
      // in place, so concurrent threads would race on shared dofs.
      ScratchData fd_scratch_data = *scratch_data;
      CopyData    fd_copy_data    = sample_copy_data;
      for (const auto &cell : dof_handler.active_cell_iterators())
      {
        Verification::compute_local_matrix_finite_differences(
          cell,
          context.evaluation_point,
          local_rhs_function,
          fd_scratch_data,
          fd_copy_data,
          context.param.nonlinear_solver.finite_difference_scheme);
        copier(fd_copy_data);
      }
    }
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::assemble_rhs(
    const Context<dim> &context)
  {
    const auto    &dof_handler = context.dof_handler;
    const CopyData sample_copy_data(dof_handler.get_fe_collection());

    const auto worker = [&](const CellIterator &cell,
                            ScratchData        &scratch_data,
                            CopyData           &copy_data) {
      this->assemble_local_rhs(cell, scratch_data, copy_data, context);
    };

    const auto copier = [&](const CopyData &copy_data) {
      this->copy_local_to_global_rhs(copy_data, context);
    };

    // Assemble RHS (multithreaded if supported)
    WorkStream::run(dof_handler.begin_active(),
                    dof_handler.end(),
                    worker,
                    copier,
                    *scratch_data,
                    sample_copy_data);
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::
    compare_analytical_matrix_with_fd(const Context<dim> &context)
  {
    Verification::compare_analytical_matrix_with_fd(*this, context);
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void
  FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::assemble_local_matrix(
    const CellIterator &cell,
    ScratchData        &scratch_data,
    CopyData           &copy_data,
    const Context<dim> &context) const
  {
    if (!reinit(cell, scratch_data, copy_data, context))
      return;

    copy_data.local_matrix(copy_data.last_active_fe_index) = 0;
    for (const auto &assembler : assemblers)
      assembler->assemble_matrix(scratch_data, copy_data);
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void
  FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::assemble_local_rhs(
    const CellIterator &cell,
    ScratchData        &scratch_data,
    CopyData           &copy_data,
    const Context<dim> &context) const
  {
    if (!reinit(cell, scratch_data, copy_data, context))
      return;

    copy_data.local_rhs(copy_data.last_active_fe_index) = 0;
    for (const auto &assembler : assemblers)
      assembler->assemble_rhs(scratch_data, copy_data);
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  inline typename FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::
    ScratchData &
    FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::get_scratch_data()
  {
    return *scratch_data;
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  bool FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::reinit(
    const CellIterator &cell,
    ScratchData        &scratch_data,
    CopyData           &copy_data,
    const Context<dim> &context) const
  {
    copy_data.cell_is_locally_owned = cell->is_locally_owned();
    copy_data.cell_is_at_boundary   = cell->at_boundary();

    if (!cell->is_locally_owned())
      return false;

    scratch_data.reinit(cell,
                        context.evaluation_point,
                        context.previous_solutions,
                        context.source_terms,
                        context.exact_solution);

    const unsigned int fe_index    = cell->active_fe_index();
    copy_data.last_active_fe_index = fe_index;
    cell->get_dof_indices(copy_data.dof_indices(fe_index));

    return true;
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::
    copy_local_to_global_matrix(const CopyData     &copy_data,
                                const Context<dim> &context) const
  {
    if (!copy_data.cell_is_locally_owned)
      return;

    const auto i = copy_data.last_active_fe_index;
    context.zero_constraints.distribute_local_to_global(
      copy_data.local_matrix(i),
      copy_data.dof_indices(i),
      context.system_matrix);
  }

  template <int dim, typename ScratchDataType, unsigned int n_hp_partitions>
  void FEValuesDriver<dim, ScratchDataType, n_hp_partitions>::
    copy_local_to_global_rhs(const CopyData     &copy_data,
                             const Context<dim> &context) const
  {
    if (!copy_data.cell_is_locally_owned)
      return;

    const auto i = copy_data.last_active_fe_index;
    context.zero_constraints.distribute_local_to_global(
      copy_data.local_rhs(i), copy_data.dof_indices(i), context.system_rhs);
  }
} // namespace Assembly

#endif
