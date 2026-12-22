#ifndef INCOMPRESSIBLE_NS_SOLVER_H
#define INCOMPRESSIBLE_NS_SOLVER_H

#include <assembly/assembler.h>
#include <copy_data.h>
#include <deal.II/fe/fe_values_extractors.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <linear_solver.h>
#include <navier_stokes_solver.h>
#include <scratch_data.h>

using namespace dealii;

/**
 * Incompressible Navier-Stokes solver.
 * Solves the nonstabilized incompressible Navier-Stokes equations :
 *
 *                                                   - div(u) = 0,
 *
 *          dudt + (u dot grad) u + grad(p) - nu * lap(u) + f = 0,
 *
 * where the fluid density rho is absorbed in the pressure, that is, we
 * actually solve for p/rho instead of p.
 *
 * Note that since div(u) = 0, the grad(div(u)) term obtained by expanding
 * div(sigma(u,p)) has been removed. This should be kept in mind when:
 *
 *    - Writing source terms for test verification with manufactured solutions.
 *      In particular, the implemented source term is
 *
 *  f = -(du_mms/dt + (u_mms dot grad) u_mms + grad_p_mms - nu * lap_u_mms)
 *
 *    - Enforcing natural boundary conditions. The natural boundary condition
 *      arising from the solved equations is the open boundary condition:
 *
 *                   (-pI + nu*grad(u)) \cdot n = g,
 *
 *      rather than the traction boundary condition:
 *
 *              (-pI + nu*(grad(u) + grad(u)^T)) \cdot n = g.
 *
 * Because the system is not stabilized with e.g. PSPG terms, LBB stable mixed
 * finite elements should be used, the most straightforward being the P2-P1
 * Taylor-Hood element.
 */
template <int dim>
class NSSolver : public NavierStokesSolver<dim>
{
  using ScratchData = NavierStokesScratch::ScratchDataIncompressibleNS<dim>;
  using CopyData    = CopyDataBase<1>;
  using Assembler   = Assembly::AssemblerBase<ScratchData, CopyData>;

public:
  /**
   * Constructor
   */
  NSSolver(const ParameterReader<dim> &param);

  /**
   * Destructor
   */
  virtual ~NSSolver() = default;

  /**
   * Reset data specific to this solver (e.g., the preconditioner).
   */
  virtual void reset_solver_specific_data() override;

  /**
   * Create the scratch data structure for this solver.
   */
  virtual void create_scratch_data() override;

  /**
   * Create the volume and boundary assemblers for this solver.
   */
  virtual void setup_assemblers() override;

  /**
   * Create the matrix sparsity pattern, given the finite element spaces and
   * constraints.
   */
  virtual void create_sparsity_pattern() override;

  /**
   * Add to @dsp some additional matrix couplings that are not created by the
   * cell-wise couplings of create_sparsity_pattern(). This is used for instance
   * to add the rows of global unknowns coupled to a whole boundary. Does
   * nothing by default.
   */
  virtual void
  add_solver_specific_sparsity_entries(DynamicSparsityPattern & /* dsp */)
  {}

  /**
   * Assemble the linearized Jacobian matrix at the current evaluation point
   */
  virtual void assemble_matrix() override;

  /**
   * Compute the element-wise matrix. This function is passed to
   * WorkStream::run to perform multithreaded assembly if supported
   * (i.e., if using thread-safe matrix and vector wrappers).
   */
  void assemble_local_matrix(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    ScratchData                                          &scratchData,
    CopyData                                             &copy_data);

  /**
   * Assemble the element-wise matrix computed with assemble_local_matrix
   * into the global matrix. Passed to WorkStream::run (see above).
   */
  void copy_local_to_global_matrix(const CopyData &copy_data);

  virtual void compare_analytical_matrix_with_fd() override;

  /**
   * Assemble the Newton residual at the current evaluation point
   */
  virtual void assemble_rhs() override;

  /**
   * See assemble_local_matrix.
   */
  void
  assemble_local_rhs(const typename DoFHandler<dim>::active_cell_iterator &cell,
                     ScratchData &scratchData,
                     CopyData    &copy_data);

  /**
   * See copy_local_to_global_matrix.
   */
  void copy_local_to_global_rhs(const CopyData &copy_data);

  /**
   * Create and initialize the chosen preconditioner.
   */
  void create_preconditioner();

  /**
   * Preconditioner update heuristic, returns true if the preconditioner should
   * be (re)built before the next linear solve. The preconditioner is rebuilt
   * - if it does not exist yet, or if the mesh or dof numbering has changed,
   * - for steady problems, at each linear solve, as the Jacobian matrix may
   *   change significantly between Newton iterations,
   * - for unsteady problems, the preconditioner is reused across Newton
   * iterations and time steps, unless:
   *   - the leading BDF coefficient changed (time step or BDF order),
   *   - the last GMRES solve did not converge,
   *   - the number of GMRES iterations of the last solve has grown too much
   *     compared to the first solve with the current preconditioner.
   */
  bool should_rebuild_preconditioner() const;

  /**
   * Solve the linear system for a single nonlinear solver iteration.
   * GMRES is currently the only iterative solver supported for this solver.
   * The preconditioner is rebuilt according to should_rebuild_preconditioner().
   * If GMRES does not converge with a reused preconditioner, the preconditioner
   * is rebuilt and the system is solved again once.
   */
  virtual void solve_linear_system_iterative() override;

protected:
  /**
   * Get the descriptions (name and number of components) of the variables
   * solved for in the derived solvers, aside from velocity, pressure and mesh
   * position.
   */
  virtual std::vector<std::pair<std::string, unsigned int>>
  get_additional_variables_description() const override
  {
    return std::vector<std::pair<std::string, unsigned int>>();
  }

  /**
   * Return the FESystem used by this solver.
   */
  virtual const FESystem<dim> &get_fe_system() const override { return *fe; }

  /**
   * Return whether this solver uses hp capabilities.
   */
  virtual bool uses_hp_capabilities() const override { return false; };

  virtual bool supports_semi_implicit_schemes() const override { return true; }

protected:
  std::unique_ptr<FESystem<dim>> fe;

  // Non-owning pointer to base class fixed_mapping, used for convenience.
  const Mapping<dim> *mapping;

  std::unique_ptr<ScratchData> scratch_data;

  std::vector<std::unique_ptr<Assembler>> assemblers;

  /**
   * PETSc-based preconditioner (e.g. ILU or AMG through BoomerAMG)
   */
  std::unique_ptr<PETScWrappers::PreconditionBase> preconditioner;

  /**
   * Data used by should_rebuild_preconditioner(): the leading BDF coefficient
   * when the preconditioner was last created, the number of GMRES iterations
   * of the first solve with this preconditioner (0 if no solve was performed
   * yet), and the outcome of the last solve.
   */
  double                            bdf_c0_at_preconditioner_setup;
  unsigned int                      n_iterations_after_preconditioner_setup;
  LinearSolvers::IterativeSolveInfo last_solve_info;

  /**
   * Exact solution when performing a convergence study with a manufactured
   * solution.
   */
  class MMSSolution : public Function<dim>
  {
  public:
    MMSSolution(const double             time,
                const ComponentOrdering &ordering,
                const ManufacturedSolutions::ManufacturedSolution<dim> &mms)
      : Function<dim>(ordering.n_components, time)
      , n_components(ordering.n_components)
      , u_lower(ordering.u_lower)
      , p_lower(ordering.p_lower)
      , mms(mms)
    {}

    // Update time in the mms functions
    virtual void set_time(const double new_time) override
    {
      FunctionTime<double>::set_time(new_time);
      mms.set_time(new_time);
    }

    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override
    {
      Assert(component < n_components, ExcMessage("Component mismatch"));
      if (component >= u_lower && component < u_lower + dim)
        return mms.exact_velocity->value(p, component - u_lower);
      Assert(component == p_lower, ExcMessage("Component mismatch"));
      return mms.exact_pressure->value(p);
    }

    virtual void vector_value(const Point<dim> &p,
                              Vector<double>   &values) const override
    {
      Assert(values.size() == n_components, ExcMessage("Component mismatch"));
      for (unsigned int d = 0; d < dim; ++d)
        values[u_lower + d] = mms.exact_velocity->value(p, d);
      values[p_lower] = mms.exact_pressure->value(p);
    }

    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override
    {
      Assert(component < n_components, ExcMessage("Component mismatch"));
      if (component >= u_lower && component < u_lower + dim)
        return mms.exact_velocity->gradient(p, component - u_lower);
      Assert(component == p_lower, ExcMessage("Component mismatch"));
      return mms.exact_pressure->gradient(p);
    }

  protected:
    const unsigned int n_components;
    const unsigned int u_lower;
    const unsigned int p_lower;
    // MMS cannot be const since its internal time must be updated
    ManufacturedSolutions::ManufacturedSolution<dim> mms;
  };

  /**
   * Source term called when performing a convergence study.
   * This function calls the derivatives functions from the given
   * pre-set manufactured solution.
   */
  class MMSSourceTerm : public Function<dim>
  {
  public:
    MMSSourceTerm(
      const double                               time,
      const ComponentOrdering                   &ordering,
      const Parameters::PhysicalProperties<dim> &physical_properties,
      const Parameters::NavierStokes            &navier_stokes,
      const ManufacturedSolutions::ManufacturedSolution<dim> &mms)
      : Function<dim>(ordering.n_components, time)
      , n_components(ordering.n_components)
      , u_lower(ordering.u_lower)
      , p_lower(ordering.p_lower)
      , physical_properties(physical_properties)
      , navier_stokes(navier_stokes)
      , mms(mms)
    {}

    // Update time in the mms functions
    virtual void set_time(const double new_time) override
    {
      FunctionTime<double>::set_time(new_time);
      mms.set_time(new_time);
    }

    /**
     * Evaluate the combined velocity-pressure source term for the
     * incompressible Navier-Stokes momentum-mass equations.
     */
    virtual void vector_value(const Point<dim> &p,
                              Vector<double>   &values) const override;

  protected:
    const unsigned int                         n_components;
    const unsigned int                         u_lower;
    const unsigned int                         p_lower;
    const Parameters::PhysicalProperties<dim> &physical_properties;
    const Parameters::NavierStokes            &navier_stokes;
    // MMS cannot be const since its internal time must be updated
    ManufacturedSolutions::ManufacturedSolution<dim> mms;
  };
};

#endif
