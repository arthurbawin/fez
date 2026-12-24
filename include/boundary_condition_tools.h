#ifndef BOUNDARY_CONDITION_TOOLS_H
#define BOUNDARY_CONDITION_TOOLS_H

#include <boundary_conditions.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/component_mask.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools_interpolate.h>
#include <utilities.h>

/**
 * Functions applying the boundary conditions of boundary_conditions.h as
 * constraints on the dofs of a DoFHandler, and the pressure constraints
 * (pinned pressure dof, zero mean pressure).
 */
namespace BoundaryConditions
{
  /**
   * Constrain the dofs of the periodic boundaries @p pairs, for all fields, to
   * their counterpart on the paired boundary.
   *
   * This should be called before applying the other boundary conditions, which
   * skip already constrained dofs: where a periodic boundary meets e.g. a wall,
   * only the counterpart then receives the wall condition, and both dofs stay
   * equal. In the reverse order, the periodicity constraint would be skipped.
   */
  template <int dim>
  void
  apply_periodic_boundary_conditions(const DoFHandler<dim> &dof_handler,
                                     const std::vector<PeriodicPair> &pairs,
                                     AffineConstraints<double> &constraints);

  /**
   * Return the locally relevant dofs of the components of @p component_mask
   * on the periodic boundaries @p pairs.
   *
   * Which dof of a periodic pair is constrained to the other depends on the
   * dof numbering, thus on the partition. A dof which must not be constrained,
   * such as the pinned pressure dof, is chosen outside of these boundaries, so
   * that the choice does not depend on the partition.
   */
  template <int dim>
  IndexSet
  extract_periodic_boundary_dofs(const DoFHandler<dim> &dof_handler,
                                 const ComponentMask   &component_mask,
                                 const std::vector<PeriodicPair> &pairs);

  /**
   * Add to @p constraints the velocity constraints of the fluid boundary
   * conditions @p fluid_bc, for the velocity components starting at
   * @p u_lower.
   */
  template <int dim>
  void apply_velocity_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     u_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>>
                              &fluid_bc,
    const Function<dim>       &exact_solution,
    const Function<dim>       &exact_velocity,
    AffineConstraints<double> &constraints);


  /**
   * Add to @p constraints the pressure constraints of the fluid boundary
   * conditions @p fluid_bc, for the pressure components starting at
   * @p p_lower.
   */
  template <int dim>
  void apply_pressure_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     p_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>>
                              &fluid_bc,
    const Function<dim>       &exact_solution,
    AffineConstraints<double> &constraints);


  /**
   * Add to @p constraints the mesh position constraints of the pseudosolid
   * boundary conditions @p pseudosolid_bc, for the position components
   * starting at @p x_lower.
   */
  template <int dim>
  void apply_mesh_position_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     x_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<dim>>
                              &pseudosolid_bc,
    const Function<dim>       &exact_solution,
    const Function<dim>       &exact_mesh_position,
    AffineConstraints<double> &constraints);

  /**
   * Add to @p constraints the temperature constraints of the heat boundary
   * conditions @p heat_bc, for the temperature component @p t_lower.
   */
  template <int dim>
  void apply_temperature_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     t_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::HeatBC<dim>>
                              &heat_bc,
    const Function<dim>       &exact_solution,
    AffineConstraints<double> &constraints);

  /**
   * Add to @p constraints the tracer and potential constraints of the
   * Cahn-Hilliard boundary conditions @p cahn_hilliard_bc, for the tracer
   * component @p phi_lower and the potential component @p mu_lower.
   */
  template <int dim>
  void apply_cahn_hilliard_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     phi_lower,
    const unsigned int     mu_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::CahnHilliardBC<dim>>
                              &cahn_hilliard_bc,
    const Function<dim>       &exact_solution,
    AffineConstraints<double> &constraints);

  /**
   * Return the imbalance (int g_h \cdot n - int f_p) between the net discrete
   * flux through the non-periodic boundaries of @p fluid_bc of the velocity g
   * that the (closed) @p constraints impose on the boundary, and the integral
   * of the pressure component f_p of @p source, the right-hand side of
   * div u = f_p. Also return the scale (int |g_h| + int |f_p|) of these terms.
   *
   * When every non-periodic boundary prescribes the normal velocity, a nonzero
   * imbalance violates the incompressibility constraint, so this function can
   * be used to check the compatibility of these boundary conditions.
   */
  template <int dim>
  std::pair<double, double> compute_flux_imbalance(
    const DoFHandler<dim>                            &dof_handler,
    const hp::MappingCollection<dim>                 &mapping_collection,
    const hp::QCollection<dim>                       &quadrature_collection,
    const hp::QCollection<dim - 1>                   &face_quadrature_collection,
    const unsigned int                                u_lower,
    const unsigned int                                p_lower,
    const std::map<types::boundary_id, FluidBC<dim>> &fluid_bc,
    const AffineConstraints<double>                  &constraints,
    const Function<dim>                              &source);

  /**
   * Fix the pressure level by constraining a single pressure dof. This dof is
   * constrained to zero if @p set_to_zero, or to the value of
   * @p exact_solution at its support point otherwise.
   *
   * On the first call, @p constrained_pressure_dof is invalid: the dof is then
   * chosen as the pressure dof closest to @p reference_point over all
   * processes, excluding those on the periodic boundaries @p periodic_pairs,
   * and returned in @p constrained_pressure_dof, with its support point in
   * @p constrained_pressure_support_point on the processes where it is locally
   * relevant. The next calls reuse it.
   *
   * The constraint is only added on the processes where this dof is locally
   * relevant, and if it is not already constrained.
   */
  template <int dim>
  void
  constrain_pressure_point(const DoFHandler<dim> &dof_handler,
                           const IndexSet        &locally_relevant_dofs,
                           const Mapping<dim>    &mapping,
                           const Function<dim>   &exact_solution,
                           const unsigned int     p_lower,
                           const std::vector<PeriodicPair> &periodic_pairs,
                           const bool                       set_to_zero,
                           AffineConstraints<double>       &constraints,
                           types::global_dof_index &constrained_pressure_dof,
                           Point<dim>       &constrained_pressure_support_point,
                           const Point<dim> &reference_point = Point<dim>());

  /**
   * Enforcing zero-mean pressure yields the linear constraint:
   *
   *  int_\Omega p dx = 0  -> sum_j a_j * p_j = 0,
   *
   * where the c_j are obtained from integrating the pressure shape functions
   * over \Omega. This is satisfied by constraining a single pressure DoF to
   *
   *  p_0 = - sum_{j != 0} a_j/a_0 * p_j := sum_{j != 0} c_j * p_j.
   *
   * This function computes the weights c_j and sets the pressure dof to
   * constrain "constrained_pressure_dof", which is simply the (globally) first
   * pressure DoF, excluding those on the periodic boundaries @p periodic_pairs,
   * which may be constrained to their periodic counterpart.
   *
   * Important: since this is a global constraint, this pressure dof will be
   * coupled to *all* other pressure dofs (on MPI processes which have this dof
   * as owned or ghost). This fills the sparsity pattern and is thus highly
   * inefficient. Enforcing zero-mean this way is only meant for verification on
   * corner-case (pun intended, see further) convergence studies, in particular
   * for 3D tests with some specific non-divergence-free velocity fields, which
   * show either reduced convergence order for the pressure or even no
   * convergence at all when setting a corner pressure DoF to zero.
   *
   * Also important: Note that this function adds all the non-local pressure
   * dofs to the vector of locally relevant dofs on ranks for which the
   * constrained pressure dof is relevant. This should be kept in mind when
   * performing operations on locally_relevant_dofs. For example, newly added
   * relevant pressure dofs do not have a matching support point in the map
   * retrieved from map_dofs_to_support_points.
   */
  template <int dim>
  void create_zero_mean_pressure_constraints_data(
    const Triangulation<dim>        &tria,
    const DoFHandler<dim>           &dof_handler,
    IndexSet                        &locally_relevant_dofs,
    std::vector<unsigned char>      &dofs_to_component,
    const Mapping<dim>              &mapping,
    const Quadrature<dim>           &quadrature,
    const unsigned int               p_lower,
    const std::vector<PeriodicPair> &periodic_pairs,
    types::global_dof_index         &constrained_pressure_dof,
    std::vector<std::pair<types::global_dof_index, double>>
      &constraint_weights);

  /**
   * Given the weights and dof computed with the function above,
   * add the single zero-mean constraint on the specified pressure dof to
   * the passed constraints.
   *
   * Important: this yields a very inefficient sparsity pattern and should only
   * be used for specific verification tests, see above.
   */
  void add_zero_mean_pressure_constraints(
    AffineConstraints<double>     &constraints,
    const IndexSet                &locally_relevant_dofs,
    const types::global_dof_index &constrained_pressure_dof,
    const std::vector<std::pair<types::global_dof_index, double>>
      &constraint_weights);

  /**
   * Subtract @p mean_pressure from the pressure dofs of @p solution owned by
   * this process.
   */
  template <int dim, typename VectorType>
  void remove_mean_pressure(const ComponentMask   &pressure_mask,
                            const DoFHandler<dim> &dof_handler,
                            const double           mean_pressure,
                            VectorType            &solution);

  /**
   * Apply the given field name as solution for the whole volume and boundaries.
   * Not a boundary condition per se, but a similar constraint on the field
   * dofs.
   */
  template <int dim, typename VectorType>
  void apply_field_as_solution_on_volume_and_boundaries(
    const DoFHandler<dim>      &dof_handler,
    const Mapping<dim>         &mapping,
    const Function<dim>        &exact_solution,
    VectorType                 &present_solution,
    VectorType                 &local_present_solution,
    const IndexSet             &locally_relevant_dofs,
    std::vector<unsigned char> &dofs_to_component,
    const ComponentMask        &component_mask,
    const bool                  homogeneous,
    AffineConstraints<double>  &constraints);

} // namespace BoundaryConditions


/* ---------------- template and inline functions ----------------- */

template <int dim, typename VectorType>
void BoundaryConditions::remove_mean_pressure(
  const ComponentMask   &pressure_mask,
  const DoFHandler<dim> &dof_handler,
  const double           mean_pressure,
  VectorType            &solution)
{
  const IndexSet owned_pressure_dofs =
    DoFTools::extract_dofs(dof_handler, pressure_mask);
  for (const auto i : owned_pressure_dofs)
    solution[i] -= mean_pressure;
  solution.compress(VectorOperation::add);
}

template <int dim, typename VectorType>
void BoundaryConditions::apply_field_as_solution_on_volume_and_boundaries(
  const DoFHandler<dim>      &dof_handler,
  const Mapping<dim>         &mapping,
  const Function<dim>        &exact_solution,
  VectorType                 &present_solution,
  VectorType                 &local_present_solution,
  const IndexSet             &locally_relevant_dofs,
  std::vector<unsigned char> &dofs_to_component,
  const ComponentMask        &component_mask,
  const bool                  homogeneous,
  AffineConstraints<double>  &constraints)
{
  const auto zero_fun =
    Functions::ZeroFunction<dim>(exact_solution.n_components);
  const Function<dim> &f = homogeneous ? zero_fun : exact_solution;
  VectorTools::interpolate(
    mapping, dof_handler, f, local_present_solution, component_mask);

  present_solution = local_present_solution;

  if (dofs_to_component.empty())
    fill_dofs_to_component(dof_handler,
                           locally_relevant_dofs,
                           dofs_to_component);

  for (const auto &dof : locally_relevant_dofs)
  {
    const unsigned char comp =
      dofs_to_component[locally_relevant_dofs.index_within_set(dof)];

    /**
     * Non-local dofs may have been added to locally_relevant_dofs after its
     * creation : for these dofs, the component index cannot be determined by
     * looping over the local cells, thus we cannot decide here if the missing
     * component index is the field currently being constrained... The map
     * dofs_to_component should be updated when adding these dofs to
     * locally_relevant_dofs.
     *
     * Currently, this happens when enforcing a zero mean pressure (which adds
     * all pressure dofs to some ranks), and when adding lambda dofs as relevant
     * in the FSI solver. The first case is prevented by checking the options in
     * parameter_reader.cpp, the other should not come up because it does not
     * make too much sense to set an exact Lagrange multiplier (and there is no
     * currently no way to do it in the parameter file).
     */
    Assert(
      comp != static_cast<unsigned char>(-1),
      ExcMessage(
        "You are trying to apply a prescribed exact field in parallel, but the "
        "component index for some dofs on this partition could not be "
        "determined, and "
        "thus the constraints for this field may be incomplete. This is likely "
        "because at some point, non-local dofs for this field were added to "
        "the vector of locally relevant dofs, but their components in the "
        "dofs_to_component map were not updated accordingly. To solve this, "
        "the dofs_to_component should be updated whenever ghost dofs are added "
        "to locally_relevant_dofs."));
    if (component_mask[comp])
      if (constraints.can_store_line(dof) && !constraints.is_constrained(dof))
        constraints.add_constraint(dof, {}, present_solution[dof]);
  }
}

#endif
