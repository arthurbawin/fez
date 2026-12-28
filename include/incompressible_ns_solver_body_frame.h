#ifndef INCOMPRESSIBLE_NS_SOLVER_BODY_FRAME_H
#define INCOMPRESSIBLE_NS_SOLVER_BODY_FRAME_H

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <incompressible_ns_solver.h>

using namespace dealii;

/**
 * Incompressible Navier-Stokes solver for the flow past a rigid body that
 * translates without rotating, solved in the frame of reference attached to the
 * body. Used as a fluid-structure interaction solver on fixed mesh, for a
 * single solid body.
 *
 *
 * <h3> Fluid equations </h3>
 *
 * Instead of solving for the velocity and scaled pressure, the unknowns are:
 *
 * - the relative velocity u_r := u - V, where V is the velocity of the body,
 * - the modified pressure p_tilde := p + A \cdot (x - x_c), where A = dV/dt is
 *   the acceleration of the body and x_c a fixed reference point (the cylinder
 *   center of the FSI parameters, typically the initial center of the body).
 *
 * In the frame of the body, which translates with acceleration A, the momentum
 * equation contains the fictitious force -A = -grad(A \cdot (x - x_c)), which
 * the modified pressure absorbs. The momentum and mass equations are then the
 * standard incompressible Navier-Stokes equations, assembled by NSSolver, from
 * which this class is derived:
 *
 *                                                         - div(u_r) = 0,
 *
 *   du_r/dt + (u_r dot grad) u_r + grad(p_tilde) - div(tau(u_r)) + f = 0,
 *
 * with tau(u_r) the viscous stress whose expression depends on the
 * viscous term parameter (laplace: nu grad(u_r), divergence: 2 nu D(u_r)).
 * Both yield nu lap(u_r) for a divergence-free velocity, but differ in the
 * natural boundary condition. Since V is uniform, tau(u_r) = tau(u).
 *
 * The rigid motion only enters the boundary conditions:
 *
 * - at the surface of the solid body (no_slip): u_r = 0,
 *
 * - in the far field (body_frame_far_field): u_r = U_inf - V, with U_inf the
 *   uniform far-field velocity in the inertial frame, given by the functions of
 *   these boundaries. The prescribed function must be constant, and the same on
 *   all body_frame_far_field boundaries.
 *
 * - outflow: the natural boundary condition (-p I + tau(u)) n = 0 with the
 *   physical pressure (a zero traction with the divergence form only), that
 *   is, (-p_tilde I + tau(u_r)) n = -(A \cdot (x - x_c)) n with the modified
 *   pressure.
 *
 *
 * <h3> Rigid-body equation </h3>
 *
 * In physical units and in the inertial frame, the motion of the body is
 * governed by
 *
 *   m A + c V + k X = F,
 *
 * where m, c and k are the mass, damping and spring constant of the body, X its
 * displacement (V = dX/dt, A = dV/dt), and F = -int_body sigma n the force
 * exerted by the fluid on the body (sigma is computed with the physical
 * pressure).
 *
 * Once divided by the fluid density, m, c and k are the mass, damping and
 * spring constant of the FSI parameters, m has units of an area/volume, and F
 * is computed with the scaled pressure p/rho_f. In the body frame, the force
 * F_tilde is computed with the modified pressure instead:
 *
 *   F_tilde = -int_body sigma(u_r, p_tilde) n
 *           = -int_body (tau(u) - p I - (A \cdot (x - x_c)) I) n
 *           = F + int_body (A \cdot (x - x_c)) n
 *           = F - B A,
 *
 * with B the displaced-volume tensor of the body:
 *
 *   B_ij = -int_body (x - x_c)_j n_i.
 *
 * For a closed body surface, B = vol_b I with vol_b the area/volume of the body
 * (divergence theorem), so that F = F_tilde + vol_b A: vol_b A is the force of
 * the pressure gradient created in the fluid by the fictitious force -A, the
 * counterpart of buoyancy for gravity. The surface of a body spanning the
 * domain, e.g., a cylinder between periodic or slip planes z = const, is not
 * closed: without the end caps, B = vol_b diag(1, 1, 0), since the pressure has
 * no cap to act on along z. B is still diagonal in both cases, and the solver
 * computes its diagonal B_dd on the mesh. The rigid-body equation becomes,
 * along each direction d,
 *
 *   (m - B_dd) A_d + c V_d + k X_d = F_tilde_d.
 *
 * For a closed body, the coefficient m - vol_b = (m* - 1) vol_b, with m* the
 * mass ratio, vanishes for m* = 1 and is negative for m* < 1, without making
 * the system singular: the added mass of the fluid is in F_tilde.
 *
 *
 * <h3> Implementation and auxiliary states </h3>
 *
 * The velocity of the body is stored in the solution vector: for each
 * direction d, one far-field velocity dof of component d is chosen as master
 * dof u_m,d, and the other far-field dofs of component d are constrained to be
 * equal to it, so that V_d = U_inf,d - u_m,d. The Newton solver, the time
 * history of V (in the previous solutions) and the solution transfer after
 * mesh adaptation are thus those of NSSolver.
 *
 * Along the directions which are not free (all directions without FSI
 * coupling), the master dof is constrained to U_inf,d - V_d(t), with V(t) the
 * prescribed velocity of the FSI parameters (zero by default, for a fixed
 * body). Along the free directions, the master dof is an unknown, whose matrix
 * row and right-hand side are replaced by the rigid-body equation in the body
 * frame. Its force F_tilde_d is computed as the sum of the momentum residuals
 * of the velocity dofs of component d on the body surface (the reaction force),
 * so that the rigid-body row is linearized consistently with the fluid rows,
 * and B_dd is computed on the mesh. The reaction force approximates the
 * physical force with both forms of the viscous term: since u_r = 0 on the
 * whole body surface and div(u_r) = 0, grad(u_r)^T n vanishes there, and both
 * forms give the same traction on the body.
 *
 * The outflow condition adds -int_out (A \cdot (x - x_c)) (n \cdot v) to the
 * momentum equations, which couples the outflow velocity dofs to the master
 * dofs through A.
 *
 * The acceleration and displacement of the body are obtained with the BDF
 * formula of the time handler:
 *
 *   A^{n+1} = c_0 V^{n+1} + sum_{i>=1} c_i V^{n+1-i},
 *   X^{n+1} = (V^{n+1} - sum_{i>=1} c_i X^{n+1-i}) / c_0.
 *
 * The history of X is the only data stored outside the solution vectors: it
 * is the auxiliary state of the base solver, which rotates and checkpoints it
 * with the solutions and makes it follow the extrapolated BDF start.
 *
 * Manufactured solutions only add the source terms of the fluid equations:
 * the exact solution must satisfy the boundary conditions (uniform far-field
 * velocity U_inf - V(t), zero velocity on the body, zero physical pressure and
 * velocity gradient on the outflow) and the rigid-body equation exactly, with
 * the force computed from the exact fields, and its initial velocity must be
 * that of the FSI parameters.
 *
 *
 * <h3> Limitations </h3>
 *
 * - A single rigid body (intrinsic to the approach), the union of the no_slip
 * boundaries, translating without rotation. With a rotation, the laplace
 * viscous term would still give the physical force, but not the physical
 * torque: the traction it misses, nu grad(u)^T n, no longer vanishes on the
 * body.
 * - The far-field velocity U_inf must be uniform and constant in time, and the
 * same on all body_frame_far_field boundaries.
 * - The displaced-volume tensor B must be diagonal, which holds for a closed
 *   body, and for a body extruded along a coordinate axis and spanning the
 *   domain between planes normal to that axis.
 * - Only MUMPS is supported as linear solver for now.
 * - No boundary condition prescribing the pressure or the traction: it would
 *   apply to the modified pressure, not to the physical one.
 * - No metric-based mesh adaptation (several time intervals) yet, as the
 *   history of X is not transferred between intervals (must be added in the NS
 *   base class).
 * - With manufactured solutions, neither the applied exact solution nor the
 *   exact BDF start: the history of X would not follow them.
 */
template <int dim>
class NSSolverBodyFrame : public NSSolver<dim>
{
  using ScratchData    = NavierStokesScratch::ScratchDataIncompressibleNS<dim>;
  using AssemblyDriver = Assembly::FEValuesDriver<dim, ScratchData>;
  using CopyData       = typename AssemblyDriver::CopyData;

public:
  /**
   * Constructor
   */
  NSSolverBodyFrame(const ParameterReader<dim> &param);

  /**
   * Destructor
   */
  virtual ~NSSolverBodyFrame() = default;

  /**
   * Find the far-field, body and outflow data on the current mesh, including
   * the displaced-volume tensor of the body, and choose the master dofs hosting
   * the velocity
   * of the body. The master dofs are
   * added to the locally relevant dofs of every process, so that all processes
   * can read V from the ghosted solution vectors.
   */
  virtual void create_solver_specific_constraints_data() override;

  /**
   * Add the far-field constraints u_j = u_m,d, and constrain the master dofs
   * which are not free (homogeneous constraints).
   */
  virtual void create_solver_specific_zero_constraints() override;

  /**
   * Same as above, with the master dofs which are not free constrained to
   * U_inf,d - V_d(t).
   */
  virtual void create_solver_specific_nonzero_constraints() override;

  /**
   * Along the free directions, add the entries of the rigid-body rows (coupled
   * to the dofs of the cells touching the body) and of the master columns of
   * the outflow rows (outflow term, linear in A).
   */
  virtual void
  add_solver_specific_sparsity_entries(DynamicSparsityPattern &dsp) override;

  /**
   * Assemble the Navier-Stokes Jacobian with NSSolver, then, along the free
   * directions, add the derivative of the outflow term with respect to the
   * master dofs, and replace the master rows by the linearized rigid-body
   * equation.
   */
  virtual void assemble_matrix() override;

  /**
   * Assemble the Navier-Stokes residual with NSSolver, then add the outflow
   * term, and along the free directions, replace the master entries by the
   * residual of the rigid-body equation.
   */
  virtual void assemble_rhs() override;

  /**
   * Compare the cell-wise analytical Jacobian with finite differences (see
   * NSSolver), then compare the global Jacobian with finite differences of the
   * global residual along a few random directions. The cell-wise check does not
   * see the rigid-body rows and the master columns, which are only assembled
   * globally.
   */
  virtual void compare_analytical_matrix_with_fd() override;

  /**
   * Set the master dofs to U_inf - V_0, and reset the history of the
   * displacement to zero.
   */
  virtual void set_solver_specific_initial_conditions() override;

  /**
   * Return the displacement of the body at the current time step, computed
   * from the present solution.
   */
  virtual std::vector<double> compute_auxiliary_state() const override;

  /**
   * If the rigid body motion postprocessing is enabled, add the displacement,
   * velocity, acceleration and forces of the body to its table.
   */
  virtual void solver_specific_post_processing() override;

private:
  /**
   * Check that the parameters are supported by this solver.
   */
  void check_parameters() const;

  /**
   * Return true if the master dof of direction d is an unknown, that is, if the
   * coupling is enabled and the body is free to move along d.
   */
  bool is_free_direction(const unsigned int d) const;

  /**
   * Return true if at least one master dof is an unknown.
   */
  bool has_free_direction() const;

  /**
   * Add the far-field and master constraints to @p constraints.
   *
   * The far-field constraints are handled by AffineConstraints, which condenses
   * both the trial and the test spaces: the columns of the far-field dofs are
   * moved to the master column, which substitutes u_j = u_m,d in the fluid
   * equations as intended, but their rows are also added to the master row. The
   * far-field dofs being Dirichlet dofs, the resulting master row (sum of the
   * far-field momentum residuals) is not a meaningful equation. It is never
   * solved: the master dof is either free, and its row is replaced by the
   * rigid-body equation, or constrained, and its row is discarded. This differs
   * from the position-lambda constraints of the FSI solvers, whose rows are
   * replaced manually, since condensing them would add the position equations
   * to the lambda rows.
   */
  void add_far_field_constraints(const bool                 homogeneous,
                                 AffineConstraints<double> &constraints) const;

  /**
   * Prescribed velocity of the body at the current time, used for the master
   * dofs which are not free.
   */
  Tensor<1, dim> get_prescribed_body_velocity() const;

  /**
   * Velocity of the body V = U_inf - u_m read from the (ghosted) @p solution.
   */
  Tensor<1, dim> get_body_velocity(const LA::ParVectorType &solution) const;

  /**
   * Acceleration of the body at the current time step, from the BDF formula
   * applied to V, with V^{n+1} read from @p solution.
   */
  Tensor<1, dim> get_body_acceleration(const LA::ParVectorType &solution) const;

  /**
   * Displacement of the body at the current time step, from the BDF formula
   * applied to X, with V^{n+1} read from @p solution.
   */
  Tensor<1, dim> get_body_displacement(const LA::ParVectorType &solution) const;

  /**
   * Force F_tilde / rho exerted by the fluid on the body, computed as the sum
   * over the velocity dofs on the body surface of the momentum right-hand side
   * (minus the residual) at the current evaluation point.
   */
  Tensor<1, dim> compute_reaction_force();

  /**
   * Add the outflow term -int_out (A \cdot (x - x_c)) (n \cdot v) to the
   * right-hand side.
   */
  void add_outflow_term_to_rhs();

  /**
   * Add the derivative of the outflow term with respect to the free master
   * dofs to the matrix.
   */
  void add_outflow_term_to_matrix();

  /**
   * Replace the right-hand side entries of the free master dofs by the residual
   * of the rigid-body equation (with a minus sign, as for the fluid rows).
   */
  void set_rigid_body_rhs();

  /**
   * Replace the matrix rows of the free master dofs by the linearized
   * rigid-body equation.
   */
  void set_rigid_body_matrix_rows();

  /**
   * Compare J w with (R(u + eps w) - R(u)) / eps for a few random directions w
   * satisfying the homogeneous constraints, on the unconstrained rows.
   */
  void compare_global_jacobian_with_directional_fd();

private:
  // Diagonal B_dd of the displaced-volume tensor of the body, computed from the
  // body surface of the current mesh (see the class documentation)
  Tensor<1, dim> displaced_volume;

  // Far-field velocity U_inf in the inertial frame
  Tensor<1, dim> far_field_velocity;

  // Master dof of each velocity component
  std::vector<types::global_dof_index> master_dofs;

  // Locally relevant far-field velocity dofs, per component
  std::vector<IndexSet> far_field_dofs;

  // Locally relevant velocity dofs on the body surface
  IndexSet body_dofs;

  // Locally owned cells with at least one velocity dof on the body surface
  std::vector<typename DoFHandler<dim>::active_cell_iterator> body_cells;

  /**
   * Precomputed outflow integrals of a locally owned cell with at least one
   * outflow face: for each direction d and local dof i,
   * integrals[d][i] = int_{out, cell} (x - x_c)_d (n \cdot phi_i).
   */
  struct OutflowCellData
  {
    std::vector<types::global_dof_index> dof_indices;
    std::vector<Vector<double>>          integrals;
  };
  std::vector<OutflowCellData> outflow_cells;
};

/* ---------------- template and inline functions ----------------- */

template <int dim>
inline bool
NSSolverBodyFrame<dim>::is_free_direction(const unsigned int d) const
{
  return this->param.fsi.enable_coupling && this->param.fsi.free_directions[d];
}

#endif
