#ifndef COMPARE_MATRIX_H
#define COMPARE_MATRIX_H

#include <petscvec.h>

#include <assembly/driver.h>
#include <copy_data.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping_fe_field.h>
#include <deal.II/lac/petsc_vector.h>
#include <parameter_reader.h>
#include <types.h>
#include <utilities.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>

using namespace dealii;

namespace Verification
{
  /**
   * Compute the local matrix (stored in @p copy_data) on the given @p cell,
   * using first-order forward or second-order centered finite differences,
   * depending on @p scheme. This function evaluates n_dofs_per_cell + 1
   * (forward) or 2 n_dofs_per_cell + 1 (centered) Newton residuals to compute
   * the system matrix, and is thus typically slower than a direct matrix
   * computation. It is intended for prototyping.
   *
   * Because the modifications of the solution vector are only applied locally,
   * this function is allowed to modify both owned and ghosted dof
   * entries stored in the @p evaluation_point, which is usually read-only.
   * Thus, the partitions will temporarily disagree on the stored values of
   * ghost dofs, but the original value is restored straightaway.
   *
   * Note: If the solver calling this function uses SUPG stabilization, no
   * additional treatment is applied, and the stabilization parameters are
   * recomputed for each perturbed solution. This contrasts with the analytical
   * computation, in which these stabilization parameters are typically kept
   * constant.
   */
  template <typename CellIterator,
            typename VectorType,
            typename LocalRhsFunction,
            typename ScratchData,
            typename CopyData>
  void compute_local_matrix_finite_differences(
    const CellIterator     &cell,
    VectorType             &evaluation_point,
    const LocalRhsFunction &assemble_local_rhs,
    ScratchData            &scratch_data,
    CopyData               &copy_data,
    const Parameters::NonLinearSolver::FiniteDifferenceScheme scheme);

  /**
   * Compute the analytic Jacobian matrix on each mesh element
   * and compare it to its finite differences approximation by
   * perturing the Newton residual.
   *
   * The FSI solver has the mesh position as unknown, so it is
   * my understanding that we cannot use automatic differentiation (AD)
   * in that case, although this would be the preferred way.
   *
   * As in the analytic Jacobian, the stabilization parameters tau are treated
   * as constants. They are computed from the unperturbed solution and kept
   * unchanged during the finite differences. This allows the analytic and
   * numerical Jacobians to be compared using the same assumption about tau.
   *
   * The local matrices and right-hand sides are computed by @p assembly_driver, at the evaluation point of the @p context.
   */
  template <int dim, typename AssemblyDriverType>
  void compare_analytical_matrix_with_fd(AssemblyDriverType &assembly_driver,
                                         const Assembly::Context<dim> &context);
} // namespace Verification

/* ---------------- Template functions ----------------- */

namespace Verification
{
  // Write an owned *or ghost* entry of a ghosted PETSc vector, locally,
  // without any communication. Returns the previous value.
  inline double set_local_entry(PETScWrappers::MPI::Vector   &v,
                                const types::global_dof_index i,
                                const double                  value)
  {
    Assert(v.has_ghost_elements(), ExcMessage("Expected a ghosted vector."));

    // Position of i in the local form: [owned entries | ghost entries]
    const auto [begin, end] = v.local_range();
    PetscInt local_index;
    if (i >= begin && i < end)
      local_index = static_cast<PetscInt>(i - begin);
    else
    {
      const IndexSet &ghosts = v.ghost_elements();
      Assert(ghosts.is_element(i), ExcMessage("DoF is not locally relevant."));
      local_index =
        static_cast<PetscInt>((end - begin) + ghosts.index_within_set(i));
    }

    Vec            local_form;
    PetscScalar   *array;
    PetscErrorCode ierr = VecGhostGetLocalForm(v, &local_form);
    AssertThrow(ierr == 0, ExcPETScError(ierr));
    ierr = VecGetArray(local_form, &array);
    AssertThrow(ierr == 0, ExcPETScError(ierr));

    const double old_value = PetscRealPart(array[local_index]);
    array[local_index]     = value;

    ierr = VecRestoreArray(local_form, &array);
    AssertThrow(ierr == 0, ExcPETScError(ierr));
    ierr = VecGhostRestoreLocalForm(v, &local_form);
    AssertThrow(ierr == 0, ExcPETScError(ierr));

    return old_value;
  }

  template <typename CellIterator,
            typename VectorType,
            typename LocalRhsFunction,
            typename ScratchData,
            typename CopyData>
  void compute_local_matrix_finite_differences(
    const CellIterator     &cell,
    VectorType             &evaluation_point,
    const LocalRhsFunction &assemble_local_rhs,
    ScratchData            &scratch_data,
    CopyData               &copy_data,
    const Parameters::NonLinearSolver::FiniteDifferenceScheme scheme)
  {
    copy_data.cell_is_locally_owned = cell->is_locally_owned();
    if (!cell->is_locally_owned())
      return;

    const auto fe_index          = cell->active_fe_index();
    auto      &local_matrix      = copy_data.local_matrix(fe_index);
    auto      &local_dof_indices = copy_data.dof_indices(fe_index);
    cell->get_dof_indices(local_dof_indices);

    const unsigned int n = local_matrix.m();
    local_matrix         = 0;

    const bool centered =
      scheme == Parameters::NonLinearSolver::FiniteDifferenceScheme::centered;

    // Compute non-perturbed RHS
    assemble_local_rhs(cell, scratch_data, copy_data);

    const Vector<double> ref_local_rhs = copy_data.local_rhs(fe_index);
    Vector<double>       plus_local_rhs(ref_local_rhs.size());

    // Now perturb each dof one at a time and recompute residual
    for (unsigned int j = 0; j < n; ++j)
    {
      const auto   gj  = local_dof_indices[j];
      const double u_0 = evaluation_point[gj]; // reading ghosts is fine

      // Optimal steps for each scheme
      const double eps = std::numeric_limits<double>::epsilon();
      const double h   = (centered ? std::cbrt(eps) : std::sqrt(eps)) *
                       std::max(1., std::abs(u_0));
      const double u_p = u_0 + h;
      const double u_m = centered ? u_0 - h : u_0;

      set_local_entry(evaluation_point, gj, u_p);
      assemble_local_rhs(cell, scratch_data, copy_data);
      plus_local_rhs = copy_data.local_rhs(fe_index);

      // The residual at u_m (the unperturbed one for forward differences)
      const Vector<double> *minus_local_rhs = &ref_local_rhs;
      if (centered)
      {
        set_local_entry(evaluation_point, gj, u_m);
        assemble_local_rhs(cell, scratch_data, copy_data);
        minus_local_rhs = &copy_data.local_rhs(fe_index);
      }

      // Divide by the step actually taken, u_p - u_m, which can differ from
      // the nominal one h by the rounding of u_p and u_m
      for (unsigned int i = 0; i < n; ++i)
        local_matrix(i, j) =
          -(plus_local_rhs(i) - (*minus_local_rhs)(i)) / (u_p - u_m);

      // Restore OG value
      set_local_entry(evaluation_point, gj, u_0);
    }

    copy_data.local_rhs(fe_index) = ref_local_rhs;
  }

  template <int dim, typename AssemblyDriverType>
  void compare_analytical_matrix_with_fd(AssemblyDriverType &assembly_driver,
                                         const Assembly::Context<dim> &context)
  {
    using ScratchData = typename AssemblyDriverType::ScratchData;
    using CopyData    = typename AssemblyDriverType::CopyData;

    const auto &param       = context.param;
    const auto &dof_handler = context.dof_handler;
    const auto  comm        = dof_handler.get_mpi_communicator();
    const bool  print_problematic_elements =
      param.nonlinear_solver.write_problematic_elements;

    ScratchData &scratch_data = assembly_driver.get_scratch_data();
    CopyData     copy_data(dof_handler.get_fe_collection());

    std::vector<types::global_dof_index> local_dof_indices;
    FullMatrix<double> local_matrix, local_matrix_fd, error_matrix;

    std::unique_ptr<std::ofstream> outfile;
    if (print_problematic_elements)
    {
      // Write problematic elements to a Gmsh pos file
      outfile = std::make_unique<std::ofstream>(
        param.output.output_dir + "elements_with_mismatched_matrix.pos");
      *outfile << "View \"elements_with_mismatched_matrix\"{" << std::endl;
    }

    const double abs_tol =
      param.nonlinear_solver.analytical_jacobian_absolute_tolerance;
    const double rel_tol =
      param.nonlinear_solver.analytical_jacobian_relative_tolerance;

    double max_absolute_error_over_all_elements = 0.;
    double max_relative_error_over_all_elements = 0.;

    // Whether no entry exceeds both tolerances
    bool matrices_match = true;

    // Loop over mesh elements
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (!cell->is_locally_owned())
        continue;

      const unsigned int fe_index        = cell->active_fe_index();
      const auto        &fe              = dof_handler.get_fe(fe_index);
      const unsigned int n_dofs_per_cell = fe.n_dofs_per_cell();

      if (local_dof_indices.size() != n_dofs_per_cell)
        local_dof_indices.resize(n_dofs_per_cell);
      if (error_matrix.m() != n_dofs_per_cell)
        error_matrix.reinit(n_dofs_per_cell, n_dofs_per_cell);

      cell->get_dof_indices(local_dof_indices);

      {
        // Compute analytic matrix
        assembly_driver.assemble_local_matrix(cell,
                                              scratch_data,
                                              copy_data,
                                              context);
        local_matrix = copy_data.local_matrix(fe_index);
        error_matrix.equ(1.0, local_matrix);
      }

      const auto assemble_local_rhs =
        [&](const typename DoFHandler<dim>::active_cell_iterator &cell,
            ScratchData                                          &scratch_data,
            CopyData                                             &copy_data) {
          assembly_driver.assemble_local_rhs(cell,
                                             scratch_data,
                                             copy_data,
                                             context);
        };

      {
        // Compute matrix with finite differences
        // Keep tau constant during the finite-difference comparison.
        scratch_data.set_keep_tau_constant(true);
        compute_local_matrix_finite_differences(
          cell,
          context.evaluation_point,
          assemble_local_rhs,
          scratch_data,
          copy_data,
          param.nonlinear_solver.finite_difference_scheme);
        scratch_data.set_keep_tau_constant(false);
        local_matrix_fd = copy_data.local_matrix(fe_index);
        error_matrix.add(-1.0, local_matrix_fd);
      }

      // Compute absolute and relative error
      double max_abs_err = 0., max_rel_err = 0.;
      for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
        for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
        {
          const double val_an = local_matrix(i, j);
          const double val_fd = local_matrix_fd(i, j);
          auto error_pair     = compute_relative_error(val_an, val_fd, abs_tol);
          const double abs_err = error_pair.first;
          const double rel_err = error_pair.second;
          max_abs_err          = std::max(max_abs_err, abs_err);
          max_rel_err          = std::max(max_rel_err, rel_err);

          // Show the problematic components of the FESystem
          if (abs_err > abs_tol && rel_err > rel_tol)
          {
            matrices_match        = false;
            const unsigned int ci = fe.system_to_component_index(i).first;
            const unsigned int cj = fe.system_to_component_index(j).first;
            std::cout << "Entry (" << i << ", " << j << ") - components (" << ci
                      << ", " << cj << ") : an: " << val_an << " fd: " << val_fd
                      << " abs_err: " << abs_err << " - rel_err: " << rel_err
                      << std::endl;
          }
        }

      max_absolute_error_over_all_elements =
        std::max(max_absolute_error_over_all_elements, max_abs_err);
      // Update the overall max relative error only if the associated absolute
      // error is large enough, to prevent false positives.
      if (max_abs_err > abs_tol)
        max_relative_error_over_all_elements =
          std::max(max_relative_error_over_all_elements, max_rel_err);

      if (max_abs_err > abs_tol && max_rel_err > rel_tol)
      {
        std::cout << "Max abs error on elem : " << max_abs_err
                  << " - max rel error : " << max_rel_err << std::endl;

        std::cout << "Analytic Jacobian  matrix is " << std::endl;
        local_matrix.print(std::cout, 12, 3);
        std::cout << "Finite differences matrix is " << std::endl;
        local_matrix_fd.print(std::cout, 12, 3);

        std::cout << "Error matrix is " << std::endl;
        error_matrix.print(std::cout, 12, 3);
        // std::cout << "Non-perturbed residual (2) is " << std::endl;
        // ref_local_rhs.print(std::cout, 12, 3);
        // std::cout << "Max difference on element is " << diff << std::endl;
        std::cout << "On element with measure " << cell->measure() << std::endl;

        if (print_problematic_elements)
        {
          // Draw the problematic element
          *outfile << ((dim == 2) ? "ST(" : "SS(");
          for (unsigned int iv = 0; iv < cell->n_vertices(); ++iv)
          {
            if constexpr (dim == 2)
              *outfile << cell->vertex(iv)[0] << "," << cell->vertex(iv)[1]
                       << ",0." << ((iv == cell->n_vertices() - 1) ? "" : ",");
            else
              *outfile << cell->vertex(iv)[0] << "," << cell->vertex(iv)[1]
                       << "," << cell->vertex(iv)[2]
                       << ((iv == cell->n_vertices() - 1) ? "" : ",");
          }
          *outfile << ((dim == 2) ? "){1., 1., 1.};" : "){1., 1., 1., 1.};")
                   << std::endl;
        }
      }
    }

    max_absolute_error_over_all_elements =
      Utilities::MPI::max(max_absolute_error_over_all_elements, comm);
    max_relative_error_over_all_elements =
      Utilities::MPI::max(max_relative_error_over_all_elements, comm);
    matrices_match = Utilities::MPI::min(matrices_match ? 1u : 0u, comm) == 1u;

    if (print_problematic_elements)
    {
      *outfile << "};" << std::endl;
      outfile->close();
    }

    // The errors are dominated by the round-off of the finite differences,
    // whose digits depend on the platform (compiler, FMA, BLAS of the linear
    // solver), so they are only printed if the matrices do not match.
    if (Utilities::MPI::this_mpi_process(comm) == 0)
    {
      if (matrices_match)
        std::cout << "Analytical and finite differences matrices match"
                  << std::endl;
      else
      {
        std::cout << "Analytical and finite differences matrices do not match"
                  << std::endl
                  << "Max absolute error analytical vs fd matrix is "
                  << max_absolute_error_over_all_elements << std::endl;

        // Only print relative error if absolute is too large
        if (max_absolute_error_over_all_elements > abs_tol)
          std::cout << "Max relative error analytical vs fd matrix is "
                    << max_relative_error_over_all_elements << std::endl;
      }
    }
  }
} // namespace Verification

#endif
