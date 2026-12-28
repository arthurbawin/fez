#ifndef ASSEMBLY_DRIVER_H
#define ASSEMBLY_DRIVER_H

#include <deal.II/base/function.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>
#include <parameter_reader.h>
#include <types.h>

#include <vector>

namespace Assembly
{
  using namespace dealii;

  /**
   * References to the data of a solver which are read from or written to when
   * assembling its linear system.
   *
   * This data structure is created by the solver and depends on the mesh, so it
   * must be re-created after mesh adaptation or modification.
   *
   * FIXME: This structure should be removed after the GenericSolver base class
   * is refactored to store this data.
   */
  template <int dim>
  struct Context
  {
    const ParameterReader<dim>      &param;
    const DoFHandler<dim>           &dof_handler;
    const AffineConstraints<double> &zero_constraints;

    // The evaluation point is not const because the finite differences perturb
    // its entries, then restore them.
    LA::ParVectorType                    &evaluation_point;
    const std::vector<LA::ParVectorType> &previous_solutions;

    const Function<dim> &source_terms;
    const Function<dim> &exact_solution;

    LA::ParMatrixType &system_matrix;
    LA::ParVectorType &system_rhs;
  };

  /**
   * Interface of the assembly drivers.
   *
   * A driver computes the contributions of the mesh cells to the linear system
   * of a solver. It owns the data needed to do so (e.g., the scratch data and
   * the assemblers), which depend on the solver and on how the cell integrals
   * are evaluated. A driver is created for a given mesh and its dofs,
   * constraints and sparsity pattern, and must be created again when these
   * change.
   *
   * This interface only depends on the dimension, so that the solvers' base
   * class can own a driver and implement the assembly of the system once for
   * all the derived solvers.
   *
   * The functions below add to the system matrix and right-hand side of the
   * given context. Setting these to zero beforehand and calling compress()
   * afterwards is up to the solver, so that several drivers can contribute to
   * the same system.
   */
  template <int dim>
  class DriverBase
  {
  public:
    /**
     * Destructor
     */
    virtual ~DriverBase() = default;

    /**
     * Add the cell contributions to the system matrix, i.e., to the Jacobian
     * matrix of the nonlinear problem at the evaluation point.
     */
    virtual void assemble_matrix(const Context<dim> &context) = 0;

    /**
     * Add the cell contributions to the system right-hand side, i.e., to the
     * Newton residual at the evaluation point.
     */
    virtual void assemble_rhs(const Context<dim> &context) = 0;

    /**
     * Compare the local matrices computed by this driver at the evaluation
     * point to their finite differences approximation, obtained by perturbing
     * the local right-hand sides.
     */
    virtual void
    compare_analytical_matrix_with_fd(const Context<dim> &context) = 0;
  };
} // namespace Assembly

#endif
