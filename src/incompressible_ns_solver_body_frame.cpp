#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/full_matrix.h>
#include <incompressible_ns_solver_body_frame.h>
#include <utilities.h>

#include <algorithm>
#include <array>
#include <map>
#include <random>
#include <set>
#include <sstream>

template <int dim>
NSSolverBodyFrame<dim>::NSSolverBodyFrame(const ParameterReader<dim> &param)
  : NSSolver<dim>(param)
  , master_dofs(dim, numbers::invalid_dof_index)
  , far_field_dofs(dim)
{
  check_parameters();

  // Far-field velocity from the (constant) functions of the far-field
  // boundaries, evaluated at the center of the body
  bool is_first_far_field = true;
  for (const auto &[id, bc] : param.fluid_bc)
    if (bc.type == BoundaryConditions::FluidBCType::body_frame_far_field)
    {
      const std::array<const Function<dim> *, 3> functions = {
        {bc.u.get(), bc.v.get(), bc.w.get()}};
      Tensor<1, dim> velocity;
      for (unsigned int d = 0; d < dim; ++d)
        velocity[d] = functions[d]->value(param.fsi.cylinder_center);

      AssertThrow(is_first_far_field || velocity == far_field_velocity,
                  ExcMessage("The functions of the body_frame_far_field "
                             "boundaries should all give the same constant "
                             "far-field velocity."));
      far_field_velocity = velocity;
      is_first_far_field = false;
    }
}

template <int dim>
void NSSolverBodyFrame<dim>::check_parameters() const
{
  const auto &param = this->param;

  AssertThrow(!param.time_integration.is_steady(),
              ExcMessage("The body-frame solver requires an unsteady time "
                         "integration scheme."));
  AssertThrow(param.linear_solver.at(this->solver_type).method ==
                Parameters::LinearSolver::Method::direct_mumps,
              ExcMessage("The body-frame solver only supports the direct "
                         "solver MUMPS for now."));
  // Manufactured solutions are supported, with an exact solution satisfying
  // the far-field, body and outflow conditions and the rigid-body equation
  // exactly: there is no source term on the boundaries and on the rigid-body
  // equation.
  AssertThrow(!param.debug.apply_exact_solution &&
                param.time_integration.bdfstart !=
                  Parameters::TimeIntegration::BDFStart::exact_solution,
              ExcMessage("The body-frame solver does not support applying the "
                         "exact solution, nor the exact-solution BDF start: "
                         "the displacement of the body would not follow it."));
  AssertThrow(!param.with_metric_based_adaptation() &&
                param.time_integration.n_time_intervals == 1,
              ExcMessage("The body-frame solver does not support metric-based "
                         "mesh adaptation and several time intervals yet: the "
                         "displacement history is not transferred between "
                         "intervals."));

  bool has_far_field = false;
  bool has_body      = false;
  for (const auto &[id, bc] : param.fluid_bc)
  {
    if (bc.type == BoundaryConditions::FluidBCType::body_frame_far_field)
      has_far_field = true;
    if (bc.type == BoundaryConditions::FluidBCType::no_slip)
      has_body = true;

    // With a moving body, a prescribed pressure or traction would apply to
    // the modified pressure, not to the physical pressure. Partial Dirichlet
    // conditions prescribe the traction on their free components.
    AssertThrow(
      bc.type != BoundaryConditions::FluidBCType::weak_pressure &&
        bc.type != BoundaryConditions::FluidBCType::dirichlet_pressure &&
        bc.type != BoundaryConditions::FluidBCType::
                     no_tangential_flow_with_weak_pressure &&
        bc.dirichlet_components == BoundaryConditions::DirichletComponents::all,
      ExcMessage("The fluid boundary condition on boundary " +
                 std::to_string(bc.id) +
                 " prescribes the pressure or the traction, which is not "
                 "supported by the body-frame solver. Use outflow boundaries "
                 "instead."));
  }

  AssertThrow(has_far_field,
              ExcMessage("The body-frame solver requires at least one fluid "
                         "boundary condition of type body_frame_far_field."));
  AssertThrow(has_body,
              ExcMessage("The body-frame solver requires at least one fluid "
                         "boundary condition of type no_slip, with zero "
                         "velocity functions, on the surface of the body."));
}

template <int dim>
bool NSSolverBodyFrame<dim>::has_free_direction() const
{
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d))
      return true;
  return false;
}

template <int dim>
void NSSolverBodyFrame<dim>::create_solver_specific_constraints_data()
{
  const auto        &dof_handler = *this->dof_handler;
  const unsigned int u_lower     = this->ordering->u_lower;

  const auto &fluid_bc      = this->param.fluid_bc;
  const auto  far_field_ids = BoundaryConditions::get_boundary_ids(
    fluid_bc, BoundaryConditions::FluidBCType::body_frame_far_field);
  const auto outflow_ids = BoundaryConditions::get_boundary_ids(
    fluid_bc, BoundaryConditions::FluidBCType::outflow);
  const auto body_ids = BoundaryConditions::get_boundary_ids(
    fluid_bc, BoundaryConditions::FluidBCType::no_slip);

  for (unsigned int d = 0; d < dim; ++d)
    far_field_dofs[d] = DoFTools::extract_boundary_dofs(
      dof_handler,
      this->fe->component_mask(FEValuesExtractors::Scalar(u_lower + d)),
      far_field_ids);
  body_dofs = DoFTools::extract_boundary_dofs(
    dof_handler, this->fe->component_mask(this->velocity_extractor), body_ids);

  /**
   * Choose the master dof of each component: the far-field dof with the
   * smallest global index among those which are not constrained by the base
   * constraints (hanging nodes, other boundary conditions).
   */
  {
    AffineConstraints<double> base_constraints;
    this->create_base_constraints(true, base_constraints);

    for (unsigned int d = 0; d < dim; ++d)
    {
      types::global_dof_index candidate = numbers::invalid_dof_index;
      for (const auto dof : far_field_dofs[d])
        if (this->locally_owned_dofs.is_element(dof) &&
            !base_constraints.is_constrained(dof))
        {
          // IndexSet elements are sorted
          candidate = dof;
          break;
        }
      master_dofs[d] = Utilities::MPI::min(candidate, this->mpi_communicator);
      AssertThrow(master_dofs[d] != numbers::invalid_dof_index,
                  ExcMessage("Could not find an unconstrained far-field "
                             "velocity dof of component " +
                             std::to_string(d) + "."));
    }
  }

  /**
   * Add the master dofs to the locally relevant dofs of every process, so that
   * V can be read from the ghosted vectors and the master rows can be
   * assembled on every process.
   */
  {
    const auto n_prev_relevant_dofs = this->locally_relevant_dofs.n_elements();
    for (unsigned int d = 0; d < dim; ++d)
      this->locally_relevant_dofs.add_index(master_dofs[d]);
    this->locally_relevant_dofs.compress();

    if (this->locally_relevant_dofs.n_elements() != n_prev_relevant_dofs)
    {
      // (Re-)create the dofs_to_component map and specify that the added
      // non-local dofs are velocity dofs
      fill_dofs_to_component(dof_handler,
                             this->locally_relevant_dofs,
                             this->dofs_to_component);
      for (unsigned int d = 0; d < dim; ++d)
        this->dofs_to_component[this->locally_relevant_dofs.index_within_set(
          master_dofs[d])] = u_lower + d;
    }
    this->reinit_ghosted_vectors();
  }

  /**
   * Locally owned cells touching the body, diagonal of the displaced-volume
   * tensor of the body, and outflow integrals.
   */
  body_cells.clear();
  outflow_cells.clear();
  displaced_volume = 0.;

  const Point<dim>  &x_c             = this->param.fsi.cylinder_center;
  const unsigned int n_dofs_per_cell = this->fe->n_dofs_per_cell();
  std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);

  FEFaceValues<dim> fe_face_values(*this->mapping,
                                   *this->fe,
                                   *this->face_quadrature,
                                   update_values | update_quadrature_points |
                                     update_normal_vectors | update_JxW_values);

  for (const auto &cell : dof_handler.active_cell_iterators())
  {
    if (!cell->is_locally_owned())
      continue;

    cell->get_dof_indices(dof_indices);

    if (std::any_of(dof_indices.begin(),
                    dof_indices.end(),
                    [&](const auto dof) { return body_dofs.is_element(dof); }))
      body_cells.push_back(cell);

    if (!cell->at_boundary())
      continue;

    OutflowCellData data;
    for (const auto f : cell->face_indices())
    {
      const auto &face = cell->face(f);
      if (!face->at_boundary())
        continue;
      const bool is_body    = body_ids.count(face->boundary_id()) > 0;
      const bool is_outflow = outflow_ids.count(face->boundary_id()) > 0;
      if (!is_body && !is_outflow)
        continue;

      fe_face_values.reinit(cell, f);

      // B_dd = -int_body (x - x_c)_d n_d, with n pointing into the body
      if (is_body)
        for (const unsigned int q : fe_face_values.quadrature_point_indices())
          for (unsigned int d = 0; d < dim; ++d)
            displaced_volume[d] -=
              (fe_face_values.quadrature_point(q)[d] - x_c[d]) *
              fe_face_values.normal_vector(q)[d] * fe_face_values.JxW(q);

      if (!is_outflow)
        continue;

      if (data.integrals.empty())
      {
        data.dof_indices = dof_indices;
        data.integrals.assign(dim, Vector<double>(n_dofs_per_cell));
      }

      for (const unsigned int q : fe_face_values.quadrature_point_indices())
      {
        const Point<dim>     &x   = fe_face_values.quadrature_point(q);
        const Tensor<1, dim> &n   = fe_face_values.normal_vector(q);
        const double          JxW = fe_face_values.JxW(q);
        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
        {
          const double n_dot_phi =
            fe_face_values[this->velocity_extractor].value(i, q) * n;
          if (n_dot_phi == 0.)
            continue;
          for (unsigned int d = 0; d < dim; ++d)
            data.integrals[d][i] += (x[d] - x_c[d]) * n_dot_phi * JxW;
        }
      }
    }
    if (!data.integrals.empty())
      outflow_cells.push_back(std::move(data));
  }

  displaced_volume =
    Utilities::MPI::sum(displaced_volume, this->mpi_communicator);
}

template <int dim>
Tensor<1, dim> NSSolverBodyFrame<dim>::get_prescribed_body_velocity() const
{
  const auto    &fsi = this->param.fsi;
  Vector<double> velocity(dim);
  fsi.prescribed_velocity->set_time(this->time_handler.current_time);
  fsi.prescribed_velocity->vector_value(fsi.cylinder_center, velocity);
  return Tensor<1, dim>(make_array_view(velocity));
}

template <int dim>
void NSSolverBodyFrame<dim>::add_far_field_constraints(
  const bool                 homogeneous,
  AffineConstraints<double> &constraints) const
{
  const Tensor<1, dim> prescribed_velocity = get_prescribed_body_velocity();

  for (unsigned int d = 0; d < dim; ++d)
  {
    const types::global_dof_index master = master_dofs[d];

    // Far-field dofs follow the master dof, unless they are already
    // constrained (hanging nodes, other boundary conditions)
    for (const auto dof : far_field_dofs[d])
      if (dof != master && !constraints.is_constrained(dof))
        constraints.add_constraint(dof, {{master, 1.}}, 0.);

    // The master row holds the far-field rows condensed into it, which do not
    // form a meaningful equation (see the class documentation). It must be
    // either replaced by the rigid-body equation (free direction) or discarded
    // (constrained master, below), so the master dof cannot be constrained by
    // other constraints.
    AssertThrow(!constraints.is_constrained(master), ExcInternalError());

    if (!is_free_direction(d))
    {
      const double value =
        homogeneous ? 0. : far_field_velocity[d] - prescribed_velocity[d];
      constraints.add_constraint(master, {}, value);
    }
  }
}

template <int dim>
void NSSolverBodyFrame<dim>::create_solver_specific_zero_constraints()
{
  add_far_field_constraints(true, this->zero_constraints);
}

template <int dim>
void NSSolverBodyFrame<dim>::create_solver_specific_nonzero_constraints()
{
  add_far_field_constraints(false, this->nonzero_constraints);
}

template <int dim>
void NSSolverBodyFrame<dim>::add_solver_specific_sparsity_entries(
  DynamicSparsityPattern &dsp)
{
  if (!has_free_direction())
    return;

  AffineConstraints<double> no_constraints;
  no_constraints.close();

  std::vector<types::global_dof_index> free_masters;
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d))
      free_masters.push_back(master_dofs[d]);

  // Rigid-body rows: coupled to the dofs of the cells touching the body
  std::vector<types::global_dof_index> dof_indices(this->fe->n_dofs_per_cell());
  for (const auto &cell : body_cells)
  {
    cell->get_dof_indices(dof_indices);
    no_constraints.add_entries_local_to_global(free_masters,
                                               this->nonzero_constraints,
                                               dof_indices,
                                               dsp);
  }

  // Outflow rows: coupled to the acceleration of the body
  for (const auto &data : outflow_cells)
    this->nonzero_constraints.add_entries_local_to_global(data.dof_indices,
                                                          no_constraints,
                                                          free_masters,
                                                          dsp);

  for (const auto master : free_masters)
    dsp.add(master, master);
}

template <int dim>
Tensor<1, dim> NSSolverBodyFrame<dim>::get_body_velocity(
  const LA::ParVectorType &solution) const
{
  Tensor<1, dim> velocity;
  for (unsigned int d = 0; d < dim; ++d)
    velocity[d] =
      far_field_velocity[d] - static_cast<double>(solution(master_dofs[d]));
  return velocity;
}

template <int dim>
Tensor<1, dim> NSSolverBodyFrame<dim>::get_body_acceleration(
  const LA::ParVectorType &solution) const
{
  const auto    &bdf_coefficients = this->time_handler.get_bdf_coefficients();
  Tensor<1, dim> acceleration =
    bdf_coefficients[0] * get_body_velocity(solution);
  for (unsigned int i = 1; i < bdf_coefficients.size(); ++i)
    acceleration += bdf_coefficients[i] *
                    get_body_velocity((*this->previous_solutions)[i - 1]);
  return acceleration;
}

template <int dim>
Tensor<1, dim> NSSolverBodyFrame<dim>::get_body_displacement(
  const LA::ParVectorType &solution) const
{
  const auto &bdf_coefficients = this->time_handler.get_bdf_coefficients();
  const auto &previous_displacements = this->previous_auxiliary_states;
  AssertThrow(previous_displacements.size() + 1 >= bdf_coefficients.size(),
              ExcInternalError());
  Tensor<1, dim> displacement = get_body_velocity(solution);
  for (unsigned int i = 1; i < bdf_coefficients.size(); ++i)
    displacement -=
      bdf_coefficients[i] *
      Tensor<1, dim>(make_array_view(previous_displacements[i - 1]));
  return displacement / bdf_coefficients[0];
}

template <int dim>
std::vector<double> NSSolverBodyFrame<dim>::compute_auxiliary_state() const
{
  const Tensor<1, dim> displacement =
    get_body_displacement(*this->present_solution);
  std::vector<double> auxiliary_state(dim);
  displacement.unroll(auxiliary_state.begin(), auxiliary_state.end());
  return auxiliary_state;
}

template <int dim>
Tensor<1, dim> NSSolverBodyFrame<dim>::compute_reaction_force()
{
  Tensor<1, dim> force;
  CopyData       copy_data(*this->fe);

  auto      &driver = dynamic_cast<AssemblyDriver &>(*this->assembly_driver);
  auto      &scratch_data = driver.get_scratch_data();
  const auto context      = this->get_assembly_context();

  for (const auto &cell : body_cells)
  {
    driver.assemble_local_rhs(cell, scratch_data, copy_data, context);
    const auto &local_rhs   = copy_data.local_rhs();
    const auto &dof_indices = copy_data.dof_indices();
    for (unsigned int i = 0; i < dof_indices.size(); ++i)
      if (body_dofs.is_element(dof_indices[i]))
        force[this->fe->system_to_component_index(i).first -
              this->ordering->u_lower] += local_rhs(i);
  }

  for (unsigned int d = 0; d < dim; ++d)
    force[d] = Utilities::MPI::sum(force[d], this->mpi_communicator);
  return force;
}

template <int dim>
void NSSolverBodyFrame<dim>::add_outflow_term_to_rhs()
{
  const Tensor<1, dim> acceleration =
    get_body_acceleration(this->evaluation_point);

  Vector<double> local_rhs(this->fe->n_dofs_per_cell());
  for (const auto &data : outflow_cells)
  {
    local_rhs = 0.;
    for (unsigned int i = 0; i < local_rhs.size(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        local_rhs(i) -= acceleration[d] * data.integrals[d][i];
    this->zero_constraints.distribute_local_to_global(local_rhs,
                                                      data.dof_indices,
                                                      this->system_rhs);
  }
  this->system_rhs.compress(VectorOperation::add);
}

template <int dim>
void NSSolverBodyFrame<dim>::add_outflow_term_to_matrix()
{
  // dA_d / du_m,d = -c_0, since V_d = U_inf,d - u_m,d
  const double c0 = this->time_handler.get_bdf_coefficients()[0];

  AffineConstraints<double> no_constraints;
  no_constraints.close();

  std::vector<unsigned int>            free_directions;
  std::vector<types::global_dof_index> free_masters;
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d))
    {
      free_directions.push_back(d);
      free_masters.push_back(master_dofs[d]);
    }

  FullMatrix<double> local_matrix(this->fe->n_dofs_per_cell(),
                                  free_masters.size());
  for (const auto &data : outflow_cells)
  {
    for (unsigned int i = 0; i < local_matrix.m(); ++i)
      for (unsigned int k = 0; k < free_directions.size(); ++k)
        local_matrix(i, k) = -c0 * data.integrals[free_directions[k]][i];
    this->zero_constraints.distribute_local_to_global(local_matrix,
                                                      data.dof_indices,
                                                      no_constraints,
                                                      free_masters,
                                                      this->system_matrix);
  }
  this->system_matrix.compress(VectorOperation::add);
}

template <int dim>
void NSSolverBodyFrame<dim>::set_rigid_body_rhs()
{
  // Collective
  const Tensor<1, dim> fluid_force = compute_reaction_force();

  const Tensor<1, dim> velocity = get_body_velocity(this->evaluation_point);
  const Tensor<1, dim> acceleration =
    get_body_acceleration(this->evaluation_point);
  const Tensor<1, dim> displacement =
    get_body_displacement(this->evaluation_point);

  const auto &fsi = this->param.fsi;
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d) &&
        this->locally_owned_dofs.is_element(master_dofs[d]))
      this->system_rhs(master_dofs[d]) =
        -((fsi.mass - displaced_volume[d]) * acceleration[d] +
          fsi.damping * velocity[d] + fsi.spring_constant * displacement[d]) +
        fluid_force[d];

  this->system_rhs.compress(VectorOperation::insert);
}

template <int dim>
void NSSolverBodyFrame<dim>::set_rigid_body_matrix_rows()
{
  /**
   * Clear the master rows, which hold the momentum rows of the master dofs and
   * the rows of the far-field dofs condensed into them. The columns of all
   * master rows are read before any of them is cleared, since PETSc only
   * reads the rows of an assembled matrix, and setting entries makes it
   * unassembled until the next compress().
   */
  std::map<types::global_dof_index, std::vector<types::global_dof_index>>
    columns_to_clear;
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d) &&
        this->locally_owned_dofs.is_element(master_dofs[d]))
    {
      auto &columns = columns_to_clear[master_dofs[d]];
      for (const auto &it :
           get_matrix_rows(this->system_matrix, master_dofs[d]))
        columns.push_back(it->column());
    }
  for (const auto &[row, columns] : columns_to_clear)
    this->system_matrix.set(row,
                            columns,
                            std::vector<double>(columns.size(), 0.),
                            false);
  this->system_matrix.compress(VectorOperation::insert);

  /**
   * Add the derivative of the fluid force, -sum_{j on body} dR_j/du, with
   * R_j the momentum residual of the body velocity dofs of component d. The
   * columns are condensed with the homogeneous constraints, as for the fluid
   * rows.
   */
  AffineConstraints<double> no_constraints;
  no_constraints.close();

  std::vector<unsigned int>            free_directions;
  std::vector<types::global_dof_index> free_masters;
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d))
    {
      free_directions.push_back(d);
      free_masters.push_back(master_dofs[d]);
    }

  CopyData           copy_data(*this->fe);
  FullMatrix<double> rigid_rows(free_masters.size(),
                                this->fe->n_dofs_per_cell());

  auto      &driver = dynamic_cast<AssemblyDriver &>(*this->assembly_driver);
  auto      &scratch_data = driver.get_scratch_data();
  const auto context      = this->get_assembly_context();

  for (const auto &cell : body_cells)
  {
    driver.assemble_local_matrix(cell, scratch_data, copy_data, context);
    const auto &local_matrix = copy_data.local_matrix();
    const auto &dof_indices  = copy_data.dof_indices();

    rigid_rows = 0.;
    for (unsigned int i = 0; i < dof_indices.size(); ++i)
    {
      if (!body_dofs.is_element(dof_indices[i]))
        continue;
      const unsigned int d =
        this->fe->system_to_component_index(i).first - this->ordering->u_lower;
      for (unsigned int k = 0; k < free_directions.size(); ++k)
        if (free_directions[k] == d)
          for (unsigned int j = 0; j < dof_indices.size(); ++j)
            rigid_rows(k, j) += local_matrix(i, j);
    }

    no_constraints.distribute_local_to_global(rigid_rows,
                                              free_masters,
                                              this->zero_constraints,
                                              dof_indices,
                                              this->system_matrix);
  }

  /**
   * Derivative of the structure terms (m - B_dd) A_d + c V_d + k X_d with
   * respect to u_m,d, with dV_d/du_m,d = -1, dA_d/du_m,d = -c_0 and
   * dX_d/du_m,d = -1/c_0.
   */
  const auto  &fsi = this->param.fsi;
  const double c0  = this->time_handler.get_bdf_coefficients()[0];
  for (unsigned int k = 0; k < free_directions.size(); ++k)
    if (this->locally_owned_dofs.is_element(free_masters[k]))
      this->system_matrix.add(
        free_masters[k],
        free_masters[k],
        -((fsi.mass - displaced_volume[free_directions[k]]) * c0 + fsi.damping +
          fsi.spring_constant / c0));

  this->system_matrix.compress(VectorOperation::add);
}

template <int dim>
void NSSolverBodyFrame<dim>::assemble_matrix()
{
  NSSolver<dim>::assemble_matrix();

  if (!has_free_direction())
    return;

  TimerOutput::Scope t(this->computing_timer, "Assemble rigid-body matrix");
  add_outflow_term_to_matrix();
  set_rigid_body_matrix_rows();
}

template <int dim>
void NSSolverBodyFrame<dim>::assemble_rhs()
{
  NSSolver<dim>::assemble_rhs();

  TimerOutput::Scope t(this->computing_timer, "Assemble rigid-body RHS");
  add_outflow_term_to_rhs();
  if (has_free_direction())
    set_rigid_body_rhs();
}

template <int dim>
void NSSolverBodyFrame<dim>::compare_analytical_matrix_with_fd()
{
  NSSolver<dim>::compare_analytical_matrix_with_fd();
  compare_global_jacobian_with_directional_fd();
}

template <int dim>
void NSSolverBodyFrame<dim>::compare_global_jacobian_with_directional_fd()
{
  const auto &comm  = this->mpi_communicator;
  const auto &owned = this->locally_owned_dofs;

  LA::ParVectorType u0(owned, comm), r0(owned, comm);
  u0 = this->evaluation_point;

  this->assemble_matrix();
  this->assemble_rhs();
  r0 = this->system_rhs;

  const double eps = 1e-7 * std::max(1., u0.linfty_norm());

  std::mt19937 generator(1234 + Utilities::MPI::this_mpi_process(comm));
  std::uniform_real_distribution<double> distribution(-1., 1.);

  const double tolerance =
    this->param.nonlinear_solver.analytical_jacobian_relative_tolerance;
  bool               all_directions_match = true;
  std::ostringstream report;

  for (unsigned int k = 0; k < 3; ++k)
  {
    // Random direction satisfying the homogeneous constraints
    LA::ParVectorType w(owned, comm);
    for (const auto i : owned)
      w(i) = distribution(generator);
    w.compress(VectorOperation::insert);
    this->zero_constraints.distribute(w);

    LA::ParVectorType jacobian_w(owned, comm);
    this->system_matrix.vmult(jacobian_w, w);

    // The right-hand side is minus the residual:
    // (R(u + eps w) - R(u)) / eps = (r0 - r(u + eps w)) / eps
    LA::ParVectorType perturbed(owned, comm);
    perturbed = u0;
    perturbed.add(eps, w);
    this->evaluation_point = perturbed;
    this->assemble_rhs();

    LA::ParVectorType fd(owned, comm);
    fd = r0;
    fd -= this->system_rhs;
    fd /= eps;

    // Constrained rows hold the constraint equations, not linearized
    // residuals: their right-hand side is zero, while J w is not zero for the
    // far-field dofs following a perturbed master dof.
    this->zero_constraints.set_zero(jacobian_w);
    this->zero_constraints.set_zero(fd);

    LA::ParVectorType difference(owned, comm);
    difference = jacobian_w;
    difference -= fd;

    const double relative_error = difference.l2_norm() / fd.l2_norm();
    if (relative_error > tolerance)
      all_directions_match = false;

    report << "  direction " << k << ": |Jw - FD| / |FD| = " << relative_error;
    for (unsigned int d = 0; d < dim; ++d)
      if (is_free_direction(d))
      {
        double jw_m = 0., fd_m = 0.;
        if (owned.is_element(master_dofs[d]))
        {
          jw_m = jacobian_w(master_dofs[d]);
          fd_m = fd(master_dofs[d]);
        }
        jw_m = Utilities::MPI::sum(jw_m, comm);
        fd_m = Utilities::MPI::sum(fd_m, comm);
        report << ", rigid row " << d << ": Jw = " << jw_m << ", FD = " << fd_m;
      }
    report << std::endl;
  }

  // Restore the evaluation point
  this->evaluation_point = u0;

  // As for the cell-wise check, the errors are dominated by the round-off of
  // the finite differences, whose digits depend on the platform, so they are
  // only printed if the Jacobian and the finite differences do not match.
  if (all_directions_match)
    this->pcout << "Global Jacobian and directional finite differences match"
                << std::endl;
  else
    this->pcout << "Global Jacobian and directional finite differences do not "
                   "match (relative tolerance "
                << tolerance << "):" << std::endl
                << report.str();
}

template <int dim>
void NSSolverBodyFrame<dim>::set_solver_specific_initial_conditions()
{
  Tensor<1, dim> initial_velocity = get_prescribed_body_velocity();
  for (unsigned int d = 0; d < dim; ++d)
    if (is_free_direction(d))
      initial_velocity[d] = this->param.fsi.initial_velocity[d];

  for (unsigned int d = 0; d < dim; ++d)
    if (this->locally_owned_dofs.is_element(master_dofs[d]))
      this->newton_update(master_dofs[d]) =
        far_field_velocity[d] - initial_velocity[d];
  this->newton_update.compress(VectorOperation::insert);

  // Zero displacement at the initial condition, for all previous time steps
  this->previous_auxiliary_states.assign(this->previous_solutions->size(),
                                         std::vector<double>(dim, 0.));
}

template <int dim>
void NSSolverBodyFrame<dim>::solver_specific_post_processing()
{
  // Skip the initial condition, for which the BDF coefficients are not defined
  if (!this->param.postprocessing.rigid_body_motion.enable ||
      this->time_handler.current_time_iteration == 0)
    return;

  // Evaluate the reaction force at the accepted solution
  this->evaluation_point = *this->present_solution;

  const Tensor<1, dim> acceleration =
    get_body_acceleration(*this->present_solution);

  // Forces in physical units, as for the forces postprocessing
  const double density = this->param.physical_properties.fluids[0].density;
  const Tensor<1, dim> force_modified_pressure =
    density * compute_reaction_force();

  this->postproc_handler->add_rigid_body_motion(
    Tensor<1, dim>(make_array_view(this->get_current_auxiliary_state())),
    get_body_velocity(*this->present_solution),
    acceleration,
    force_modified_pressure,
    force_modified_pressure +
      density * schur_product(displaced_volume, acceleration),
    this->time_handler);
}

// Explicit instantiation
template class NSSolverBodyFrame<2>;
template class NSSolverBodyFrame<3>;
