#include <reaction_coupling_fsi_solver.h>
#include <assembly/elasticity_assemblers.h>
#include <compare_matrix.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/exceptions.h>
#include <utilities.h>

namespace
{
  using Vec = Tensor<1, 3>;
  using Quat = Tensor<1, 4>;

  template <int n>
  Tensor<1, n> sum_modes(const Tensor<1, n> &local, MPI_Comm comm)
  {
    Tensor<1, n> total;
    AssertThrowMPI(MPI_Allreduce(&local[0], &total[0], n, MPI_DOUBLE, MPI_SUM, comm));
    return total;
  }

  Vec vector_part(const Quat &p)
  {
    return Vec({p[1], p[2], p[3]});
  }

  Quat product(const Quat &p, const Quat &q)
  {
    const auto a = vector_part(p), b = vector_part(q);
    const auto v = p[0] * b + q[0] * a + cross_product_3d(a, b);
    return Quat({p[0] * q[0] - a * b, v[0], v[1], v[2]});
  }

  // R(p)x = x + 2 a x (p0 x + a x x), for unit p = (p0,a).
  Vec rotate(const Quat &p, const Vec &x)
  {
    const auto a = vector_part(p);
    return x + 2. * cross_product_3d(a, p[0] * x + cross_product_3d(a, x));
  }

  Vec variation(const Quat &p, const Quat &dp, const Vec &x)
  {
    const auto a = vector_part(p), da = vector_part(dp);
    return 2. * (cross_product_3d(da, p[0] * x + cross_product_3d(a, x)) +
                 cross_product_3d(a, dp[0] * x + cross_product_3d(da, x)));
  }
}

template <int dim>
ReactionCouplingFSISolver<dim>::ReactionCouplingFSISolver(
  const ParameterReader<dim> &param)
  : NavierStokesSolver<dim, true>(param)
{
  AssertThrow(param.linear_solver.at(this->solver_type).method ==
                Parameters::LinearSolver::Method::direct_mumps,
              ExcMessage("Reaction-coupled FSI requires direct_mumps."));
  AssertThrow(!param.mms_param.enable && !param.fsi.rotation.enable,
              ExcMessage("Use -fsi_legacy_lm for MMS or legacy pivot settings. "
                         "Select rigid motion with FSI / motion."));
  AssertThrow(!this->time_handler.is_steady() && !param.checkpoint_restart.restart &&
                !param.with_tree_based_adaptation(),
              ExcMessage("Reaction-coupled FSI requires transient BDF without restart or AMR."));
  using Motion = typename Parameters::FSI<dim>::Motion;
  PetscBool translation_only = PETSC_FALSE;
  AssertThrow(!PetscOptionsGetBool(nullptr, nullptr, "-fsi_translation_only",
                                   &translation_only, nullptr),
              ExcMessage("Cannot read -fsi_translation_only."));
  AssertThrow(!translation_only || param.fsi.motion != Motion::rotation,
              ExcMessage("Conflicting -fsi_translation_only and motion = rotation."));
  if (translation_only || param.fsi.motion == Motion::translation)
    end_mode = dim;
  else if (param.fsi.motion == Motion::rotation)
    first_mode = dim;
  AssertThrow(dim == 2 || first_mode == dim || !param.fsi.fix_z_component,
              ExcMessage("Set fix z component = false for free 3D translation."));
  AssertThrow(!param.bc_data.enforce_zero_mean_pressure,
              ExcMessage("Zero mean pressure is unsupported on moving meshes."));
  for (const auto &[id, bc] : param.fluid_bc)
    if (bc.type == BoundaryConditions::Type::weak_no_slip)
    {
      AssertThrow(boundary == numbers::invalid_boundary_id &&
                    !bc.enable_rigid_body_rotation,
                  ExcMessage("Expected a single free rigid interface."));
      boundary = bc.id;
    }
  AssertThrow(boundary != numbers::invalid_boundary_id &&
                param.pseudosolid_bc.at(boundary).type ==
                  BoundaryConditions::Type::coupled_to_fluid,
              ExcMessage("Match weak_no_slip and coupled_to_fluid on Gamma."));
  for (const auto &[id, bc] : param.pseudosolid_bc)
    AssertThrow(bc.type != BoundaryConditions::Type::coupled_to_fluid ||
                  bc.id == boundary, ExcMessage("Multiple FSI boundaries."));

  // Accept historical parameter files when comparing the two formulations.
  using Method = Parameters::PostProcessing::Forces::ComputationMethod;
  auto &method = this->param.postprocessing.forces.method;
  if (method == Method::lagrange_multiplier)
    method = Method::nodal_reaction;

  const auto &degrees = param.finite_elements;
  const auto make_system = [&](auto element) {
    using Element = decltype(element);
    return std::make_unique<FESystem<dim>>(
      Element(degrees.velocity_degree) ^ dim,
      Element(degrees.pressure_degree),
      Element(degrees.mesh_position_degree) ^ dim);
  };
  if (degrees.use_quads)
    fe = make_system(FE_Q<dim>(1));
  else
    fe = make_system(FE_SimplexP<dim>(1));

  auto &o = this->ordering;
  o = std::make_unique<ComponentOrderingNS<dim>>();
  o->x_lower = dim + 1;
  o->x_upper = o->n_components = 2 * dim + 1;
  this->velocity_extractor = FEValuesExtractors::Vector(o->u_lower);
  this->pressure_extractor = FEValuesExtractors::Scalar(o->p_lower);
  this->position_extractor = FEValuesExtractors::Vector(o->x_lower);
  this->velocity_mask = fe->component_mask(this->velocity_extractor);
  this->pressure_mask = fe->component_mask(this->pressure_extractor);
  this->position_mask = fe->component_mask(this->position_extractor);
  this->field_names_and_masks = {{"velocity", this->velocity_mask},
                                 {"pressure", this->pressure_mask},
                                 {"mesh position", this->position_mask}};
  this->param.initial_conditions.create_initial_velocity(o->u_lower,
                                                         o->n_components);
  this->source_terms = std::make_shared<typename FSISolver<dim>::SourceTerm>(
    this->time_handler.current_time, *o, param.source_terms);
  this->exact_solution =
    std::make_shared<Functions::ZeroFunction<dim>>(o->n_components);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::setup_assemblers()
{
  using namespace Assembly::IncompressibleNavierStokes;
  assemblers.clear();
  Assembly::IncompressibleNavierStokes::setup_assemblers<
    dim, Scratch, Copy, divergence_form | pseudo_solid>(
    this->param, *this->ordering, this->coupling_table, assemblers);
  Assembly::Elasticity::setup_assemblers<dim, Scratch, Copy>(
    this->param, *this->ordering, assemblers);
  this->postproc_handler->interface_reaction =
    [this](types::boundary_id id) { return recover_interface_force(id); };
}

template <int dim>
void ReactionCouplingFSISolver<dim>::create_scratch_data()
{
  scratch = std::make_unique<Scratch>(*this->ordering, *fe,
                                      *this->fixed_mapping, *this->moving_mapping,
                                      *this->quadrature, *this->face_quadrature,
                                      this->time_handler, this->param);
  this->setup_scratch_data(*scratch, assemblers);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::create_solver_specific_constraints_data()
{
  const auto comm = this->mpi_communicator;
  relevant = this->locally_relevant_dofs;
  trace.clear();
  slots.clear();
  const auto points = DoFTools::map_dofs_to_support_points(*this->fixed_mapping,
                                                           *this->dof_handler);
  for (bool velocity : {true, false})
    for (unsigned int d = 0; d < dim; ++d)
    {
      const auto component = (velocity ? this->ordering->u_lower :
                                         this->ordering->x_lower) + d;
      const auto local = DoFTools::extract_boundary_dofs(
        *this->dof_handler,
        fe->component_mask(FEValuesExtractors::Scalar(component)), {boundary});
      // The owner of an edge in 3D need not own an incident boundary face.
      IndexSet global(local.size());
      for (const auto &ids : Utilities::MPI::all_gather(comm, local.get_index_vector()))
        global.add_indices(ids.begin(), ids.end());
      AssertThrow(global.n_elements(), ExcMessage("Empty FSI trace."));
      // Reuse eliminated indices as algebraic labels only. Their physical
      // values are restored before any FE evaluation.
      if (velocity)
        for (const auto i : global)
          if (slots.size() < n_modes())
            slots.push_back(i);
      const auto nodes = global & this->locally_relevant_dofs;
      for (const auto i : nodes)
      {
        auto &t = trace[i];
        t.velocity = velocity;
        t.component = d;
        for (unsigned int k = 0; k < dim; ++k)
          t.offset[k] = points.at(i)[k] - this->param.fsi.cylinder_center[k];
      }
    }
  AssertThrow(slots.size() == n_modes(), ExcMessage("Insufficient FSI trace."));
  relevant.add_indices(slots.begin(), slots.end());
  relevant.compress();
  reactions.reinit(this->locally_owned_dofs, comm);
  reactions = 0.;
  update_body(Twist{});
  history.fill(body);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::update_body(const Twist &q)
{
  const auto &fsi = this->param.fsi;
  const auto &bdf = this->time_handler.get_bdf_coefficients();
  const bool initial = this->time_handler.current_time_iteration == 0;
  const double inv = initial ? 0. : 1. / bdf.front();
  const double mass = fsi.zero_mass_model ? 0. : fsi.mass;
  const double damping = fsi.zero_mass_model ? 0. : fsi.damping;
  const double axial = 0.5 * mass * fsi.cylinder_radius * fsi.cylinder_radius;
  const double transverse = axial / 2. + mass * fsi.cylinder_length *
                                            fsi.cylinder_length / 12.;
  const Vec z({0., 0., 1.});
  Vec v, omega;
  std::array<Vec, modes> axes{};
  for (unsigned int k = 0; k < dim; ++k)
    v[k] = q[k];
  for (unsigned int k = dim; k < end_mode; ++k)
  {
    axes[k][dim == 2 ? 2 : k - dim] = 1.;
    omega += q[k] * axes[k];
  }

  body = Body{};
  body.q = q;
  body.displacement = inv * v;
  Quaternion past;
  past[0] = initial ? 1. : 0.;
  load.clear();
  if (!initial)
    for (unsigned int j = 1; j < bdf.size(); ++j)
    {
      const auto &old = history.at(j - 1);
      body.displacement -= (inv * bdf[j]) * old.displacement;
      past -= (inv * bdf[j]) * old.orientation;
      load += bdf[j] * old.momentum;
    }
  // Invert the implicit quaternion BDF equation locally, then normalize.
  // The scalar denominator cancels. Differentiate the normalization too.
  const Vec w = (0.5 * inv) * omega;
  const auto raw = product(Quat({1., w[0], w[1], w[2]}), past);
  const auto p = body.orientation = raw / raw.norm();
  const Vec axis = rotate(p, z);
  const Vec angular = transverse * omega +
                      (axial - transverse) * (axis * omega) * axis;
  tangent.clear();
  std::array<Quaternion, modes> dp{};
  for (unsigned int k = 0; k < dim; ++k)
  {
    body.momentum[k] = mass * v[k];
    load[k] += damping * v[k] + fsi.spring_constant * body.displacement[k];
    tangent[k][k] = mass * bdf.front() + damping + fsi.spring_constant * inv;
  }
  for (unsigned int k = dim; k < end_mode; ++k)
  {
    body.momentum[k] = axes[k] * angular;
    const auto a = (0.5 * inv) * axes[k];
    const auto dr = product(Quat({0., a[0], a[1], a[2]}), past);
    dp[k] = (dr - (p * dr) * p) / raw.norm();
    const Vec da = variation(p, dp[k], z);
    const Vec dh = transverse * axes[k] + (axial - transverse) *
      ((da * omega + axis * axes[k]) * axis + (axis * omega) * da);
    for (unsigned int l = dim; l < end_mode; ++l)
      tangent[l][k] = bdf.front() * (axes[l] * dh);
  }
  load += bdf.front() * body.momentum;

  for (auto &[i, t] : trace)
  {
    const auto d = t.component;
    const Vec r = rotate(p, t.offset);
    t.value = t.velocity ? (v + cross_product_3d(omega, r))[d] :
      fsi.cylinder_center[d] + body.displacement[d] + r[d];
    t.test[d] = t.velocity ? 1. : 0.;
    t.trial[d] = t.velocity ? 1. : inv;
    for (unsigned int k = dim; k < end_mode; ++k)
    {
      const Vec dr = variation(p, dp[k], t.offset);
      t.test[k] = t.velocity ? cross_product_3d(axes[k], r)[d] : 0.;
      t.trial[k] = t.velocity ?
        t.test[k] + cross_product_3d(omega, dr)[d] : dr[d];
      if (t.velocity)
        for (unsigned int l = dim; l < end_mode; ++l)
          t.dtest[l][k] = cross_product_3d(axes[l], dr)[d];
    }
  }
}

template <int dim>
void ReactionCouplingFSISolver<dim>::filter_trace(
  AffineConstraints<double> &constraints,
  bool homogeneous)
{
  AffineConstraints<double> filtered;
  filtered.reinit(this->locally_owned_dofs, relevant);
  for (const auto &line : constraints.get_lines())
    if (!trace.count(line.index))
      filtered.add_constraint(line.index, line.entries, line.inhomogeneity);
  if (!homogeneous)
    for (const auto &[i, t] : trace)
    {
      filtered.add_line(i);
      filtered.set_inhomogeneity(i, t.value);
    }
  constraints = std::move(filtered);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::create_solver_specific_zero_constraints()
{
  filter_trace(this->zero_constraints, true);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::create_solver_specific_nonzero_constraints()
{
  // Start Newton at the accepted pose, with the interior ALE mesh still
  // at that same time. Invert the BDF lift for the predictor only.
  Twist predictor;
  if (this->time_handler.current_time_iteration != 0)
  {
    const auto &bdf = this->time_handler.get_bdf_coefficients();
    Vec v = bdf.front() * history.front().displacement;
    Quaternion past;
    for (unsigned int j = 1; j < bdf.size(); ++j)
    {
      v += bdf[j] * history.at(j - 1).displacement;
      past -= bdf[j] * history.at(j - 1).orientation;
    }
    for (unsigned int k = first_mode; k < dim; ++k)
      predictor[k] = v[k];
    // (1,w) * past is parallel to the accepted unit quaternion.
    for (unsigned int k = 1; k < 4; ++k)
      past[k] *= -1.;
    const auto relative = product(history.front().orientation, past);
    for (unsigned int k = dim; k < end_mode; ++k)
      predictor[k] = 2. * bdf.front() * relative[dim == 2 ? 3 : 1 + k - dim] /
                     relative[0];
  }
  update_body(predictor);
  filter_trace(this->nonzero_constraints, false);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::distribute_nonzero_constraints()
{
  // Newton has added alpha * delta_q at the algebraic labels. Recover it
  // relative to the last accepted iterate, including on backtracking trials.
  auto &u = this->local_evaluation_point;
  Twist dq;
  for (unsigned int k = first_mode; k < end_mode; ++k)
    if (this->locally_owned_dofs.is_element(slot(k)))
      dq[k] = u[slot(k)] - (*this->present_solution)[slot(k)];
  update_body(base + sum_modes(dq, this->mpi_communicator));
  this->nonzero_constraints.distribute(u);
  for (const auto &[i, t] : trace)
    if (this->locally_owned_dofs.is_element(i))
      u[i] = t.value;
  u.compress(VectorOperation::insert);
}

template <int dim>
std::vector<types::global_dof_index>
ReactionCouplingFSISolver<dim>::reduced_indices(const std::vector<Index> &ids) const
{
  std::vector<Index> result;
  for (const auto i : ids)
    if (!trace.count(i))
      result.push_back(i);
  if (result.size() != ids.size())
    result.insert(result.end(), slots.begin(), slots.end());
  return result;
}

template <int dim>
void ReactionCouplingFSISolver<dim>::create_sparsity_pattern()
{
  const auto &owned = this->locally_owned_dofs;
  const auto comm = this->mpi_communicator;
  const auto &o = *this->ordering;
  auto &table = this->coupling_table;
  table.reinit(o.n_components, o.n_components);
  for (unsigned int i = 0; i < o.n_components; ++i)
    for (unsigned int j = 0; j < o.n_components; ++j)
      table[i][j] = o.is_velocity(i) ||
                      (o.is_pressure(i) && !o.is_pressure(j)) ||
                      (o.is_position(i) && o.is_position(j)) ?
                      DoFTools::always : DoFTools::none;
  DynamicSparsityPattern dsp(relevant);
  DoFTools::make_sparsity_pattern(*this->dof_handler, table, dsp,
                                  this->zero_constraints, false);
  std::vector<Index> ids(fe->n_dofs_per_cell());
  unsigned int remote = 0;
  for (const auto &cell : this->dof_handler->active_cell_iterators())
    if (cell->is_locally_owned())
    {
      cell->get_dof_indices(ids);
      if (std::none_of(ids.begin(), ids.end(),
                       [&](Index i) { return trace.count(i); }))
        continue;
      const auto reduced = reduced_indices(ids);
      this->zero_constraints.add_entries_local_to_global(slots, reduced, dsp, false);
      this->zero_constraints.add_entries_local_to_global(reduced, slots, dsp, false);
      for (const auto i : slots)
        remote += !owned.is_element(i);
    }
  SparsityTools::distribute_sparsity_pattern(dsp, owned, comm, relevant);
  this->system_matrix.reinit(owned, owned, dsp, comm);
  AssertThrow(MatSetOption(this->system_matrix, MAT_NEW_NONZERO_ALLOCATION_ERR,
                           PETSC_TRUE) == 0,
              ExcMessage("Cannot enable the PETSc preallocation check."));
  reduced_matrix.reset();
  independent.clear();
  for (const auto i : owned)
    if (!this->zero_constraints.is_constrained(i) &&
        (!trace.count(i) || std::find(slots.begin(), slots.end(), i) != slots.end()))
      independent.push_back(i);
  const auto n = Utilities::MPI::sum(independent.size(), comm);
  const auto off_rank = Utilities::MPI::sum(remote, comm);
  this->pcout << "Reaction-coupled FSI: " << n << " independent unknowns ("
              << owned.size() << " FE dofs), direct_mumps, rigid=" << n_modes()
              << " remote_cell_rows=" << off_rank << std::endl;
}

template <int dim>
void ReactionCouplingFSISolver<dim>::assemble_local_matrix(
  const Cell &cell, Scratch &scratch_data, Copy &copy_data)
{
  copy_data.cell_is_locally_owned = cell->is_locally_owned();
  copy_data.cell_is_at_boundary   = cell->at_boundary();

  if (!cell->is_locally_owned())
    return;

  scratch_data.reinit(cell,
                      this->evaluation_point,
                      *this->previous_solutions,
                      *this->source_terms,
                      *this->exact_solution);

  auto &local_matrix      = copy_data.local_matrix();
  auto &local_dof_indices = copy_data.dof_indices();
  local_matrix            = 0;

  for (const auto &assembler : assemblers)
    assembler->assemble_matrix(scratch_data, copy_data);

  cell->get_dof_indices(local_dof_indices);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::copy_local_to_global_matrix(
  const Copy &copy_data)
{
  if (!copy_data.cell_is_locally_owned)
    return;

  const auto &ids = copy_data.dof_indices();
  const auto &A = copy_data.local_matrix();
  if (std::none_of(ids.begin(), ids.end(),
                   [&](Index i) { return trace.count(i); }))
  {
    this->zero_constraints.distribute_local_to_global(A, ids, this->system_matrix);
    return;
  }

  // Local Q^T J P. Position rows have no test weight. Position columns
  // retain the ALE sensitivities, including those in the fluid equations.
  const auto reduced = reduced_indices(ids);
  const unsigned int n = reduced.size(), first = n - n_modes();
  FullMatrix<double> right(ids.size(), n), projected(n, n);
  unsigned int col = 0;
  for (unsigned int j = 0; j < ids.size(); ++j)
  {
    const auto it = trace.find(ids[j]);
    if (it == trace.end())
    {
      for (unsigned int i = 0; i < ids.size(); ++i)
        right(i, col) = A(i, j);
      ++col;
    }
    else
      for (unsigned int k = first_mode; k < end_mode; ++k)
        for (unsigned int i = 0; i < ids.size(); ++i)
          right(i, first + (k - first_mode)) += A(i, j) * it->second.trial[k];
  }
  unsigned int row = 0;
  for (unsigned int i = 0; i < ids.size(); ++i)
  {
    const auto it = trace.find(ids[i]);
    if (it == trace.end())
    {
      for (unsigned int j = 0; j < n; ++j)
        projected(row, j) = right(i, j);
      ++row;
    }
    else if (it->second.velocity)
      for (unsigned int k = first_mode; k < end_mode; ++k)
        for (unsigned int j = 0; j < n; ++j)
          projected(first + (k - first_mode), j) += it->second.test[k] * right(i, j);
  }
  this->zero_constraints.distribute_local_to_global(projected, reduced,
                                                    this->system_matrix);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::compare_analytical_matrix_with_fd()
{
  Copy copy_data(*fe);
  Verification::compare_analytical_matrix_with_fd<dim>(
    *this,
    *scratch,
    copy_data,
    this->param.nonlinear_solver.write_problematic_elements);
}


template <int dim>
void ReactionCouplingFSISolver<dim>::assemble_local_rhs(
  const Cell &cell, Scratch &scratch_data, Copy &copy_data)
{
  copy_data.cell_is_locally_owned = cell->is_locally_owned();
  copy_data.cell_is_at_boundary   = cell->at_boundary();

  if (!cell->is_locally_owned())
    return;

  scratch_data.reinit(cell,
                      this->evaluation_point,
                      *this->previous_solutions,
                      *this->source_terms,
                      *this->exact_solution);

  auto &local_rhs         = copy_data.local_rhs();
  auto &local_dof_indices = copy_data.dof_indices();
  local_rhs               = 0;

  for (const auto &assembler : assemblers)
    assembler->assemble_rhs(scratch_data, copy_data);

  cell->get_dof_indices(local_dof_indices);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::copy_local_to_global_rhs(const Copy &copy_data)
{
  if (!copy_data.cell_is_locally_owned)
    return;

  const auto &ids = copy_data.dof_indices();
  const auto &rhs = copy_data.local_rhs();
  const auto reduced = reduced_indices(ids);
  Vector<double> projected(reduced.size());
  unsigned int row = 0;
  for (unsigned int i = 0; i < ids.size(); ++i)
  {
    const auto it = trace.find(ids[i]);
    if (it == trace.end())
      projected[row++] = rhs[i];
    else if (it->second.velocity)
    {
      // Capture -R_f before the transpose scatter for independent diagnostics.
      reactions[ids[i]] += rhs[i];
      for (unsigned int k = first_mode; k < end_mode; ++k)
        projected[reduced.size() - n_modes() + (k - first_mode)] += it->second.test[k] * rhs[i];
    }
  }
  this->zero_constraints.distribute_local_to_global(projected, reduced,
                                                    this->system_rhs);
}

template <int dim>
void ReactionCouplingFSISolver<dim>::assemble_matrix()
{
  TimerOutput::Scope timer(this->computing_timer, "Assemble matrix");
  auto &A = this->system_matrix;
  A = 0.;
  Copy copy(*fe);
  this->do_matrix_assembly(*this, this->dof_handler->begin_active(),
                           this->dof_handler->end(), *scratch, copy,
                           this->param.nonlinear_solver.analytic_jacobian);
  // Derivative of the moment arms times R_f. The nodal RHS stores -R_f.
  const auto &owned = this->locally_owned_dofs;
  for (const auto &[i, t] : trace)
    if (t.velocity && owned.is_element(i))
      for (unsigned int l = dim; l < end_mode; ++l)
        for (unsigned int k = dim; k < end_mode; ++k)
          A.add(slot(l), slot(k), -t.dtest[l][k] * reactions[i]);
  for (unsigned int l = first_mode; l < end_mode; ++l)
    if (owned.is_element(slot(l)))
      for (unsigned int k = first_mode; k < end_mode; ++k)
        A.add(slot(l), slot(k), tangent[l][k]);
  A.compress(VectorOperation::add);
  if (this->param.nonlinear_solver.compare_jacobian_with_finite_differences)
    check_reduced_jacobian();
}

template <int dim>
void ReactionCouplingFSISolver<dim>::check_reduced_jacobian()
{
  // Test each rigid column and a mixed fluid/pressure/ALE direction.
  // The RHS is -R. Rebuild both nonlinear traces for every trial.
  const auto &options = this->param.nonlinear_solver;
  const auto saved_q = body.q;
  const auto saved_base = base;
  base = saved_q;
  LA::ParVectorType direction(this->system_rhs), action(direction), fd(direction);
  const double h = 1e-6;
  for (unsigned int k = first_mode; k <= end_mode; ++k)
  {
    direction = 0.;
    for (const auto i : independent)
      if (k == end_mode)
        direction[i] = std::sin(1. + i);
      else if (static_cast<Index>(i) == slot(k))
        direction[i] = 1.;
    direction.compress(VectorOperation::insert);
    this->system_matrix.vmult(action, direction);
    this->zero_constraints.set_zero(action);
    for (const double sign : {-1., 1.})
    {
      this->local_evaluation_point = *this->present_solution;
      this->local_evaluation_point.add(sign * h, direction);
      distribute_nonzero_constraints();
      this->evaluation_point = this->local_evaluation_point;
      assemble_rhs();
      if (sign < 0.)
        fd = this->system_rhs;
      else
        fd -= this->system_rhs;
    }
    fd *= 0.5 / h;
    const double scale = std::max(fd.linfty_norm(), action.linfty_norm());
    fd -= action;
    const double error = fd.linfty_norm();
    AssertThrow(error <= options.analytical_jacobian_absolute_tolerance +
                           options.analytical_jacobian_relative_tolerance * scale,
                ExcMessage("Reduced Jacobian mismatch in direction " +
                           std::to_string(k) + ", error=" + std::to_string(error) +
                           ", scale=" + std::to_string(scale)));
  }
  base = saved_base;
  update_body(saved_q);
  this->local_evaluation_point = *this->present_solution;
  this->evaluation_point = this->local_evaluation_point;
  assemble_rhs();
  this->pcout << "Reduced Jacobian check passed" << std::endl;
}

template <int dim>
void ReactionCouplingFSISolver<dim>::assemble_rhs()
{
  TimerOutput::Scope timer(this->computing_timer, "Assemble RHS");
  auto &rhs = this->system_rhs;
  rhs = 0.;
  reactions = 0.;
  Copy copy(*fe);
  WorkStream::run(this->dof_handler->begin_active(), this->dof_handler->end(),
                  *this, &ReactionCouplingFSISolver::assemble_local_rhs,
                  &ReactionCouplingFSISolver::copy_local_to_global_rhs,
                  *scratch, copy);
  reactions.compress(VectorOperation::add);
  for (unsigned int k = first_mode; k < end_mode; ++k)
    if (this->locally_owned_dofs.is_element(slot(k)))
      rhs[slot(k)] -= load[k];
  rhs.compress(VectorOperation::add);
}

template <int dim>
auto ReactionCouplingFSISolver<dim>::resultant() const -> Twist
{
  Twist local;
  for (const auto &[i, t] : trace)
    if (t.velocity && this->locally_owned_dofs.is_element(i))
    {
      Vec f;
      f[t.component] = reactions[i];
      local[t.component] += f[t.component];
      const auto torque = cross_product_3d(rotate(body.orientation, t.offset), f);
      for (unsigned int k = dim; k < modes; ++k)
        local[k] += torque[dim == 2 ? 2 : k - dim];
    }
  return this->param.physical_properties.fluids[0].density *
         sum_modes(local, this->mpi_communicator);
}

template <int dim>
Tensor<1, dim> ReactionCouplingFSISolver<dim>::recover_interface_force(
  types::boundary_id id) const
{
  AssertThrow(id == boundary, ExcMessage("Reactions require the FSI boundary."));
  const auto total = resultant();
  Tensor<1, dim> force;
  for (unsigned int d = 0; d < dim; ++d)
    force[d] = total[d];
  return force;
}

template <int dim>
void ReactionCouplingFSISolver<dim>::solver_specific_post_processing()
{
  if (this->time_handler.current_time_iteration == 0)
    return;
  history[2] = history[1];
  history[1] = history[0];
  history[0] = body;
  if (this->param.fsi.verbosity != Parameters::Verbosity::verbose)
    return;

  const auto force = resultant();
  const auto defect = this->param.physical_properties.fluids[0].density * load - force;
  double slip = 0., balance = 0., torque_balance = 0.;
  // Check the physical ALE support points independently of the imposed map.
  const auto points = DoFTools::map_dofs_to_support_points(*this->moving_mapping,
                                                           *this->dof_handler);
  Vec omega;
  for (unsigned int k = dim; k < end_mode; ++k)
    omega[dim == 2 ? 2 : k - dim] = body.q[k];
  for (const auto &[i, t] : trace)
    if (t.velocity && this->locally_owned_dofs.is_element(i))
    {
      Vec r;
      for (unsigned int d = 0; d < dim; ++d)
        r[d] = points.at(i)[d] - this->param.fsi.cylinder_center[d] -
               body.displacement[d];
      const auto d = t.component;
      const double speed = body.q[d] + cross_product_3d(omega, r)[d];
      slip = std::max(slip, std::abs((*this->present_solution)[i] - speed));
    }
  slip = Utilities::MPI::max(slip, this->mpi_communicator);
  for (unsigned int k = first_mode; k < dim; ++k)
    balance = std::max(balance, std::abs(defect[k]));
  for (unsigned int k = dim; k < end_mode; ++k)
    torque_balance = std::max(torque_balance, std::abs(defect[k]));
  this->pcout << std::scientific << std::setprecision(12)
              << "Reaction-coupled FSI slip_linf=" << slip << " balance_linf=" << balance
              << " torque_balance_linf=" << torque_balance << std::endl;
  for (unsigned int k = 0; k < modes; ++k)
    this->pcout << (k < dim ? "F" : "T") << "xyz"[dim == 2 && k == 2 ? 2 : k % dim]
                << "_reaction=" << force[k] << " q=" << body.q[k] << std::endl;
}

template <int dim>
void ReactionCouplingFSISolver<dim>::solve_linear_system()
{
  TimerOutput::Scope timer(this->computing_timer, "Solve direct");
  const auto comm = this->mpi_communicator;
  const auto check = [](PetscErrorCode code) {
    AssertThrow(code == 0, ExcPETScError(code));
  };
  // Exclude the eliminated trace and constrained rows from factorization.
  // The nonlinear trace is restored after Newton scales the increment.
  IS keep = nullptr;
  Mat sub = reduced_matrix ? static_cast<Mat>(*reduced_matrix) : nullptr;
  check(ISCreateGeneral(comm, independent.size(), independent.data(),
                        PETSC_USE_POINTER, &keep));
  check(MatCreateSubMatrix(this->system_matrix, keep, keep,
                           reduced_matrix ? MAT_REUSE_MATRIX : MAT_INITIAL_MATRIX,
                           &sub));
  check(ISDestroy(&keep));
  if (!reduced_matrix)
  {
    reduced_matrix = std::make_unique<LA::ParMatrixType>(sub);
    check(MatDestroy(&sub));
  }
  auto &A = *reduced_matrix;
  const auto owned = A.locally_owned_range_indices();
  LA::ParVectorType b(owned, comm), delta(owned, comm);
  unsigned int j = 0;
  for (const auto i : owned)
    b[i] = this->system_rhs[independent[j++]];
  b.compress(VectorOperation::insert);
  const auto &linear = this->param.linear_solver.at(this->solver_type);
  if (linear.reuse)
    this->direct_solver_reuse->solve(A, delta, b);
  else
  {
    PETScWrappers::SparseDirectMUMPS solver(this->solver_control);
    solver.solve(A, delta, b);
  }
  if (linear.verbosity == Parameters::Verbosity::verbose)
  {
    LA::ParVectorType residual(owned, comm);
    const double error = A.residual(residual, delta, b);
    this->pcout << "MUMPS ||J delta - b|| = " << error << std::endl;
  }
  base = body.q;
  this->newton_update = 0.;
  j = 0;
  for (const auto i : owned)
    this->newton_update[independent[j++]] = delta[i];
  this->newton_update.compress(VectorOperation::insert);
  this->zero_constraints.distribute(this->newton_update);
}

template class ReactionCouplingFSISolver<2>;
template class ReactionCouplingFSISolver<3>;
