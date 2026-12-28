
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/serialization/vector.hpp>
#include <boundary_condition_tools.h>
#include <checkpoint_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools_interpolate.h>
#include <error_estimation/patches.h>
#include <error_estimation/recovery_tools.h>
#include <error_estimation/solution_recovery.h>
#include <errors.h>
#include <linear_solver.h>
#include <mesh.h>
#include <mesh_and_dof_tools.h>
#include <navier_stokes_solver.h>
#include <post_processing_handler.h>
#include <solver_info.h>
#include <utilities.h>

template <int dim, bool with_moving_mesh>
NavierStokesSolver<dim, with_moving_mesh>::NavierStokesSolver(
  const ParameterReader<dim> &param)
  : GenericSolver<LA::ParVectorType>(param.output,
                                     param.nonlinear_solver,
                                     param.timer,
                                     param.mesh,
                                     param.time_integration,
                                     param.mms_param,
                                     SolverInfo::SolverType::main_physics)
  , param(param)
  , time_handler(param.time_integration)
  , transient_fixed_point_data(this->param,
                               computing_timer,
                               param.time_integration.n_time_intervals,
                               mpi_communicator,
                               triangulation,
                               dof_handler,
                               present_solution,
                               previous_solutions,
                               metric_for_adaptation)
  , should_assemble_preconditioner(true)
{
#if !DEAL_II_VERSION_GTE(9, 9, 0)
  if constexpr (with_moving_mesh)
    AssertThrow(
      !param.stabilization.enable_supg &&
        !param.stabilization.enable_tracer_supg,
      ExcMessage(
        "SUPG stabilization on moving meshes requires MappingFEField Hessian "
        "transformations, available in deal.II v9.9 onward."));
#endif

  if constexpr (with_moving_mesh)
  {
    AssertThrow(param.time_integration.initial_guess_extrapolation_degree == 0,
                ExcMessage("The extrapolated initial guess is not implemented "
                           "for moving-mesh solvers. Set \"initial guess "
                           "extrapolation degree = 0\"."));
    AssertThrow(param.time_integration.bdfstart !=
                  Parameters::TimeIntegration::BDFStart::BDF1_extrapolated,
                ExcMessage("The \"BDF1 extrapolated\" starting method is not "
                           "implemented for moving-mesh solvers."));
  }

  create_quadrature_rules(param.finite_elements,
                          quadrature,
                          face_quadrature,
                          error_quadrature,
                          error_face_quadrature);

  if (param.finite_elements.use_quads)
    fixed_mapping =
      std::make_unique<MappingQ<dim>>(param.finite_elements.mapping_degree);
  else
    fixed_mapping = std::make_unique<MappingFE<dim>>(
      FE_SimplexP<dim>(param.finite_elements.mapping_degree));

  if (param.mms_param.enable)
    for (auto &[norm, handler] : error_handlers)
    {
      handler.create_entry("u");
      handler.create_entry("p");
      if constexpr (with_moving_mesh)
        handler.create_entry("x");
    }
}


template <int dim, bool with_moving_mesh>
std::vector<std::pair<std::string, unsigned int>>
NavierStokesSolver<dim, with_moving_mesh>::get_variables_description() const
{
  std::vector<std::pair<std::string, unsigned int>> description;
  description.emplace_back("velocity", dim);
  description.emplace_back("pressure", 1);
  if constexpr (with_moving_mesh)
    description.emplace_back("mesh_position", dim);
  const auto additional_description = get_additional_variables_description();
  for (const auto &additional : additional_description)
    description.push_back(additional);
  return description;
};

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::reset()
{
  // FIXME: This is not very clean: the derived class has the full parameters,
  // and the base class GenericSolver has a mesh and time param to be able to
  // modify the mesh file and/or time step in a convergence loop.
  param.mms_param        = mms_param;
  param.mesh             = mesh_param;
  param.time_integration = time_param;

  // Clear list of files in pvd
  if (postproc_handler)
    postproc_handler->clear();

  // Clear mesh(es) and dof handler(s), and reassign immediately the
  // pointers for the first interval.
  if (!param.with_tree_based_adaptation())
    if (mms_param.current_step > 0)
      transient_fixed_point_data.reinit(param.time_integration.n_time_intervals,
                                        triangulation,
                                        dof_handler,
                                        present_solution,
                                        previous_solutions,
                                        metric_for_adaptation);

  dofs_to_component.clear();

  // Time handler (move assign a new time handler)
  time_handler = TimeHandler(param.time_integration);
  this->set_time();

  reset_solver_specific_data();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::set_time()
{
  for (auto &[id, bc] : param.fluid_bc)
    bc.set_time(time_handler.current_time);

  if constexpr (with_moving_mesh)
    for (auto &[id, bc] : param.pseudosolid_bc)
      bc.set_time(time_handler.current_time);

  source_terms->set_time(time_handler.current_time);
  exact_solution->set_time(time_handler.current_time);
  param.physical_properties.set_time(time_handler.current_time);

  for (auto &metric_field : param.metric_fields)
    metric_field.set_time(time_handler.current_time);

  set_solver_specific_time();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::check_solver_parameters() const
{
  // Semi-implicit schemes
  if (param.time_integration.is_semi_implicit())
    AssertThrow(
      supports_semi_implicit_schemes() && !with_moving_mesh,
      ExcMessage(
        "This solver does not have a specific treatment for semi-implicit "
        "schemes (SBDFk). Use an implicit BDFk instead."));

  // Pressure nullspace
  if (is_incompressible())
  {
    const bool has_nullspace   = pressure_has_nullspace();
    const bool fixes_nullspace = param.bc_data.fix_pressure_constant ||
                                 param.bc_data.enforce_zero_mean_pressure;
    AssertThrow(
      !has_nullspace || fixes_nullspace,
      ExcMessage(
        "The fluid boundary conditions prescribe the normal velocity on "
        "every non-periodic boundary, so the pressure is only defined up to "
        "a constant. Set \"fix pressure constant\" or \"enforce zero mean "
        "pressure\" in the fluid boundary conditions."));
    AssertThrow(
      has_nullspace || !fixes_nullspace,
      ExcMessage(
        "\"fix pressure constant\" or \"enforce zero mean pressure\" is set, "
        "but the pressure level is already determined, by a fluid boundary "
        "condition which does not prescribe the normal velocity (outflow, "
        "pressure or traction condition) or by the exact pressure set as "
        "solution. Disable both options."));
  }

  // Periodic boundaries
  AssertThrow(!with_moving_mesh || param.get_periodic_boundary_pairs().empty(),
              ExcMessage("Periodic boundaries are not supported with a "
                         "moving mesh, whose position is not periodic."));
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim,
                        with_moving_mesh>::check_boundary_flux_compatibility()
  const
{
  if constexpr (running_in_debug_mode())
  {
    // The flux through weak_no_slip boundaries is not in the constraints,
    // so don't check when there are such boundaries
    if (!pressure_has_nullspace() ||
        BoundaryConditions::has_boundary_condition(
          param.fluid_bc, BoundaryConditions::FluidBCType::weak_no_slip))
      return;

    const auto [imbalance, scale] = BoundaryConditions::compute_flux_imbalance(
      *dof_handler,
      uses_hp_capabilities() ? *get_moving_mapping_collection() :
                               hp::MappingCollection<dim>(*moving_mapping),
      uses_hp_capabilities() ? *get_cell_quadrature_collection() :
                               hp::QCollection<dim>(*quadrature),
      uses_hp_capabilities() ? *get_face_quadrature_collection() :
                               hp::QCollection<dim - 1>(*face_quadrature),
      ordering->u_lower,
      ordering->p_lower,
      param.fluid_bc,
      nonzero_constraints,
      *source_terms);

    AssertThrow(std::abs(imbalance) <= 1e-2 * scale,
                ExcMessage("The net flux of the prescribed velocity through "
                           "the boundary, which prescribes the normal velocity "
                           "everywhere, differs from the integral of the mass "
                           "source by " +
                           std::to_string(imbalance) + " (scale " +
                           std::to_string(scale) +
                           "). This might violate the incompressibility "
                           "constraint, which requires int u.n = int f_p: "
                           "check the velocity boundary conditions and the "
                           "source term."));
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::initialize()
{
  time_handler.validate_parameters(*ordering);

  // Create the post-processing handler once the full list of variables is known
  const auto description = get_variables_description();
  postproc_handler       = std::make_unique<PostProcessingHandler<dim>>(
    *ordering, param, *triangulation, *dof_handler, description);

  // Set up data to create the names of the visualization files
  prefix_data.is_convergence_step = param.mms_param.enable;
  prefix_data.convergence_step    = param.mms_param.current_step;
  prefix_data.is_fixed_point_step = param.with_metric_based_adaptation();
  prefix_data.fixed_point_step =
    param.mesh.adaptation.metric.current_fixed_point_iteration;
  // Interval index is set in set_interval_data()
  prefix_data.is_time_subinterval =
    param.transient_fixed_point_adaptation_enabled();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::initialize_interval(
  const unsigned interval_index)
{
  // (Re)create the dof-based postprocessed fields
  postproc_handler->create_field_postprocessors(param,
                                                *moving_mapping,
                                                *quadrature,
                                                with_moving_mesh);

  if (param.bc_data.n_metric_fields > 0)
    metric_for_adaptation->reinit(param.metrics.metric_for_adaptation,
                                  param,
                                  *triangulation);

  /**
   * Create the relevant patch handler and reconstruction data for each metric
   */
  ErrorEstimation::initialize_reconstruction_data(param,
                                                  *triangulation,
                                                  *moving_mapping,
                                                  *dof_handler,
                                                  *present_solution,
                                                  *ordering,
                                                  metrics,
                                                  patch_handlers,
                                                  recoveries);

  initialize_interval_solver_specific(interval_index);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::finalize_interval(
  const unsigned interval_index)
{
  // Copy the metrics from the metric field chosen for adaptation into the
  // one in the transient fixed point data.
  // FIXME: ideally one of these is simply a non-owning pointer to the other,
  // probably the local metric here is a raw pointer to the metric for
  // adaptation

  if (param.bc_data.n_metric_fields > 0)
    for (unsigned int id = 0; id < param.metric_fields.size(); ++id)
      if (param.metric_fields[id].use_for_adaptation)
      {
        metric_for_adaptation->copy_metrics_from(*metrics[id]);
      }

  // Preconditioner will have to be assembled on next mesh
  should_assemble_preconditioner = true;

  finalize_interval_solver_specific(interval_index);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::set_interval_data(
  const unsigned int interval_index)
{
  param.mesh.filename =
    transient_fixed_point_data.get_meshfile_name(interval_index);
  mesh_param.filename = param.mesh.filename;
  time_handler.set_time_interval(interval_index);

  // Reset dof to component map
  dofs_to_component.clear();

  // Reset initial mesh position
  initial_positions.clear();

  // Reset pressure DOF
  constrained_pressure_dof = numbers::invalid_dof_index;

  if (param.time_integration.n_time_intervals > 1 &&
      param.time_integration.verbosity == Parameters::Verbosity::verbose)
  {
    pcout << std::endl;
    pcout << "Time sub-interval " << interval_index + 1 << "/"
          << param.time_integration.n_time_intervals << " : t in ["
          << time_handler.initial_time << ", " << time_handler.final_time << "]"
          << std::endl;
    pcout << "Reading mesh file: " << param.mesh.filename << std::endl;
    pcout << std::endl;
  }

  // Get the triangulation, dof handler, solution vectors and metric
  // for this time subinterval.
  transient_fixed_point_data.set_interval_data(interval_index,
                                               triangulation,
                                               dof_handler,
                                               present_solution,
                                               previous_solutions,
                                               metric_for_adaptation);

  // Update the post-processing handler.
  postproc_handler->attach_triangulation_and_dof_handler(*triangulation,
                                                         *dof_handler);
  prefix_data.interval_index = interval_index;

  // Create a direct solver for each interval
  direct_solver_reuse =
    std::make_unique<PETScWrappers::SparseDirectMUMPSReuse>(solver_control,
                                                            mpi_communicator);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::run_time_subinterval(
  const unsigned int interval_index)
{
  set_interval_data(interval_index);

  /**
   * If starting from zero, read the mesh then setup the dof_handler and
   * vectors. If restarting, setup_dofs() is called in the restart() function,
   * after loading the mesh.
   */
  if (!param.checkpoint_restart.restart)
  {
    if (should_create_triangulation())
      MeshTools::read_mesh(*triangulation, param);
    setup_dofs();
  }
  else
  {
    // AMR was not yet tested with restart
    AssertThrow(!param.with_tree_based_adaptation(),
                ExcMessage("Simulation restart with adaptive mesh refinement "
                           "(AMR) it currently not implemented."));
    restart();
  }

  setup_mappings();
  initialize_interval(interval_index);

  if (param.bc_data.enforce_zero_mean_pressure)
    create_zero_mean_pressure_constraints_data();
  create_solver_specific_constraints_data();

  create_zero_constraints();
  create_nonzero_constraints();
  check_boundary_flux_compatibility();
  create_sparsity_pattern();
  setup_assembly_driver();

  /**
   * Apply initial refinement.
   */
  if (!time_handler.is_steady() && param.with_tree_based_adaptation())
  {
    prefix_data.is_prerefinement_step = true;
    for (unsigned int step = 0;
         step < param.mesh.adaptation.tree_amr.n_prerefinement_steps;
         ++step)
    {
      update_boundary_conditions();
      set_initial_conditions(false);
      adapt_mesh();
      prefix_data.prerefinement_step = step;
      output_results();
    }
    prefix_data.is_prerefinement_step = false;
  }

  if (!param.checkpoint_restart.restart)
  {
    if (interval_index == 0)
      set_initial_conditions();
    else
      // FIXME: For moving-mesh solvers, moving_mapping is a MappingFEField
      // built on the dof handler and evaluation point of the *current*
      // interval, but the transfer also uses it to evaluate the solution on
      // the *previous* interval's dof handler (another triangulation), which
      // is invalid. Either use the fixed mapping for the previous interval
      // (if the transfer is meant to be done in the reference configuration),
      // or forbid transfer_solution with a moving mesh and several intervals.
      transient_fixed_point_data.transfer_solution_between_intervals(
        interval_index,
        *moving_mapping,
        *exact_solution,
        time_handler,
        locally_relevant_dofs,
        dofs_to_component);
  }

  // For unsteady simulations, postprocess either the initial condition, or the
  // initial solution on this time interval. For unsteady simulations with mesh
  // adaptation with a Riemannian metric, this is needed to obtain an adapted
  // mesh that includes the initial condition.
  //
  // If the postprocessing data were restored from a checkpoint, the restored
  // solution was already postprocessed before writing the checkpoint, and is
  // not postprocessed again, as in an uninterrupted simulation. Only the
  // errors, which are not checkpointed, are computed again.
  if (time_handler.continues_checkpointed_simulation())
  {
    if (should_compute_errors(time_handler))
      compute_errors();
  }
  else
    postprocess_solution();

  while (!time_handler.is_finished())
  {
    do
    {
      time_handler.advance(pcout);
      set_time();
      update_boundary_conditions();

      if (time_handler.is_starting_step() &&
          param.time_integration.bdfstart ==
            Parameters::TimeIntegration::BDFStart::exact_solution)
        set_exact_solution();
      else if (time_handler.is_starting_step() &&
               param.time_integration.bdfstart ==
                 Parameters::TimeIntegration::BDFStart::BDF1_extrapolated &&
               !param.debug.apply_exact_solution)
        solve_extrapolated_starting_step();
      else
      {
        set_extrapolated_initial_guess();

        if (param.nonlinear_solver.compare_jacobian_with_finite_differences)
          compare_analytical_matrix_with_fd();

        if (param.debug.apply_exact_solution)
          set_exact_solution();
        else
          solve_nonlinear_problem(time_handler);
      }

      compute_max_cfl();
    }
    while (!time_handler.is_timestep_accepted(*present_solution,
                                              *previous_solutions));

    postprocess_solution();

    /**
     * Adapt the tree-based mesh during an unsteady simulation, if the current
     * time step iteration matches the prescribed frequency.
     *
     * For steady-state simulations, the mesh is adapted after the finalize()
     * function is called, so that the registered number of mesh elements
     * and dofs matches the computed error for convergence studies.
     */
    if (should_adapt_tree_based_mesh(time_handler))
      adapt_mesh();

    // Rotate solutions and auxiliary states, if any.
    // The current auxiliary state is computed before the rotation, as it may
    // depend on the previous solutions.
    time_handler.rotate_solutions(*present_solution,
                                  *previous_solutions,
                                  get_current_auxiliary_state(),
                                  &previous_auxiliary_states);
    extrapolated_auxiliary_state.clear();

    if (param.checkpoint_restart.enable &&
        (time_handler.current_time_iteration %
           param.checkpoint_restart.checkpoint_frequency ==
         0))
    {
      /**
       * Write checkpoint.
       * Checkpoint is written *after* the solutions were rotated, which amounts
       * to writing the current solution twice... For some applications or
       * postprocessing, maybe it would be useful to checkpoint before rotating,
       * to actually save the last N solutions. In that case, the solutions
       * would need to be rotated right after restart().
       */
      checkpoint();
    }
  }

  finalize_interval(interval_index);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::run()
{
  reset();
  check_solver_parameters();
  initialize();

  for (unsigned int i = 0; i < param.time_integration.n_time_intervals; ++i)
    run_time_subinterval(i);

  finalize();

  /**
   * If using a riemannian metric to adapt the mesh(es), perform all the
   * adaptations at the end of all time intervals (as it requires a global
   * scaling factor).
   *
   * If using tree-based adaptation with a steady-state convergence study,
   * adapt the mesh here.
   */
  if (should_scale_and_grade_riemannian_metric(param, time_handler))
  {
    transient_fixed_point_data.scale_metrics(
      param.metrics.metric_for_adaptation, time_handler);
    transient_fixed_point_data.apply_gradation_to_metrics();
  }
  if (should_adapt_mesh_at_end_of_intervals(time_handler))
    adapt_mesh();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::setup_dofs()
{
  TimerOutput::Scope t(computing_timer, "Setup dofs");

  auto &comm = mpi_communicator;

  // Initialize dof handler
  dof_handler->distribute_dofs(this->get_fe_system());

  pcout << "Number of degrees of freedom: " << dof_handler->n_dofs()
        << std::endl;

  locally_owned_dofs    = dof_handler->locally_owned_dofs();
  locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(*dof_handler);

  // Setup the dofs_to_component vector
  fill_dofs_to_component(*dof_handler,
                         locally_relevant_dofs,
                         dofs_to_component);

  // Reinit the time error estimator
  time_handler.reinit_error_estimator(*ordering,
                                      locally_owned_dofs,
                                      locally_relevant_dofs,
                                      dofs_to_component,
                                      comm);

  // Initialize parallel vectors
  present_solution->reinit(locally_owned_dofs, locally_relevant_dofs, comm);
  evaluation_point.reinit(locally_owned_dofs, locally_relevant_dofs, comm);

  local_evaluation_point.reinit(locally_owned_dofs, comm);
  newton_update.reinit(locally_owned_dofs, comm);
  system_rhs.reinit(locally_owned_dofs, comm);

  // Allocate for previous BDF solutions
  previous_solutions->clear();
  previous_solutions->resize(time_handler.n_previous_solutions);
  for (auto &previous_sol : *previous_solutions)
    previous_sol.reinit(locally_owned_dofs, locally_relevant_dofs, comm);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::setup_mappings()
{
  TimerOutput::Scope t(computing_timer, "Setup mappings");

  if constexpr (with_moving_mesh)
  {
    // Initialize mesh position directly from the triangulation.
    // The parallel vector storing the mesh position is local_evaluation_point,
    // because this is the one to modify when computing finite differences.
    // If the solution was restarted, the evaluation point already stores
    // the current solution, so don't overwrite it.
    if (!param.checkpoint_restart.restart)
    {
      VectorTools::get_position_vector(*fixed_mapping,
                                       *dof_handler,
                                       local_evaluation_point,
                                       position_mask);
      local_evaluation_point.compress(VectorOperation::insert);
      evaluation_point = local_evaluation_point;
    }

    // Also store them in initial_positions, for postprocessing:
    initial_positions = map_dofs_to_support_points_by_component(*fixed_mapping,
                                                                *dof_handler,
                                                                position_mask);

    // Create the solution-dependent mapping
    moving_mapping =
      std::make_unique<MappingFEField<dim, dim, LA::ParVectorType>>(
        *dof_handler, evaluation_point, position_mask);
  }
  else
  {
    // Moving_mapping and fixed_mapping are identical
    if (param.finite_elements.use_quads)
      moving_mapping =
        std::make_unique<MappingQ<dim>>(param.finite_elements.mapping_degree);
    else
      moving_mapping = std::make_unique<MappingFE<dim>>(
        FE_SimplexP<dim>(param.finite_elements.mapping_degree));
  }
}

template <int dim, bool with_moving_mesh>
bool NavierStokesSolver<dim, with_moving_mesh>::evaluation_point_is_valid()
  const
{
  if constexpr (with_moving_mesh)
    return mesh_is_valid(*moving_mapping, *triangulation, *quadrature);
  return true;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::reinit_ghosted_vectors()
{
  present_solution->reinit(locally_owned_dofs,
                           locally_relevant_dofs,
                           mpi_communicator);
  evaluation_point.reinit(locally_owned_dofs,
                          locally_relevant_dofs,
                          mpi_communicator);
  *present_solution = local_evaluation_point;
  evaluation_point  = local_evaluation_point;

  for (auto &previous_sol : *previous_solutions)
  {
    // Create a temporary, fully distributed copy of the previous solution to
    // reapply after resizing. This is needed for checkpointing, because the
    // previous solutions won't be zero when restarting.
    LA::ParVectorType tmp_prev_sol(locally_owned_dofs, mpi_communicator);
    tmp_prev_sol = previous_sol;
    previous_sol.reinit(locally_owned_dofs,
                        locally_relevant_dofs,
                        mpi_communicator);
    previous_sol = tmp_prev_sol;
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::
  create_zero_mean_pressure_constraints_data()
{
  // Not yet implemented in hp context
  AssertThrow(!dof_handler->has_hp_capabilities(),
              ExcMessage(
                "The create_zero_mean_pressure_constraints_data() function has "
                "not yet been implemented for the hp case."));

  BoundaryConditions::create_zero_mean_pressure_constraints_data(
    *triangulation,
    *dof_handler,
    locally_relevant_dofs,
    dofs_to_component,
    *moving_mapping,
    *quadrature,
    ordering->p_lower,
    param.get_periodic_boundary_pairs(),
    constrained_pressure_dof,
    zero_mean_pressure_weights);

  // The mean pressure constraint added pressure ghost dofs,
  // so parallel vectors should be reinitialized to account for them.
  reinit_ghosted_vectors();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::create_base_constraints(
  const bool                 homogeneous,
  AffineConstraints<double> &constraints)
{
  constraints.clear();
  constraints.reinit(locally_owned_dofs, locally_relevant_dofs);

  if (param.with_tree_based_adaptation())
    DoFTools::make_hanging_node_constraints(*dof_handler, constraints);

  // Apply periodicity constraints before other boundary conditions
  BoundaryConditions::apply_periodic_boundary_conditions(
    *dof_handler, param.get_periodic_boundary_pairs(), constraints);

  /**
   * Set whole field from exact solution if required, and add the associated
   * constraints for the volume and boundary dofs.
   *
   * Do this before applying other constraints (e.g., fluxes).
   */
  for (const auto &[field_name, mask] : field_names_and_masks)
  {
    if (param.mms.set_field_as_solution.at(field_name))
    {
      /**
       * Setting mesh position first is already accounted for in
       * update_boundary_conditions(). During the second run, the moving mapping
       * has been updated with the exact position at the current time, and the
       * other fields can be constrained based on the exact solution evaluated
       * on the moving mapping.
       */
      BoundaryConditions::apply_field_as_solution_on_volume_and_boundaries(
        *dof_handler,
        field_name == "mesh position" ? *fixed_mapping : *moving_mapping,
        *exact_solution,
        evaluation_point,
        local_evaluation_point,
        locally_relevant_dofs,
        dofs_to_component,
        mask,
        homogeneous,
        constraints);
    }
  }

  /**
   * If relevant, apply mesh boundary conditions first, as they affect
   * the evaluation of the fields on the moving mesh.
   */
  if constexpr (with_moving_mesh)
  {
    BoundaryConditions::apply_mesh_position_boundary_conditions(
      homogeneous,
      ordering->x_lower,
      ordering->n_components,
      *dof_handler,
      *fixed_mapping,
      param.pseudosolid_bc,
      *exact_solution,
      *param.mms.exact_mesh_position,
      constraints);
  }

  BoundaryConditions::apply_velocity_boundary_conditions(
    homogeneous,
    ordering->u_lower,
    ordering->n_components,
    *dof_handler,
    *moving_mapping,
    param.fluid_bc,
    *exact_solution,
    *param.mms.exact_velocity,
    constraints);

  apply_pressure_constraints(homogeneous, constraints);

  /**
   * Do not close the constraints here, as derived solvers may need
   * to add boundary conditions on their own fields (e.g., Cahn Hilliard)
   */
  // constraints.close();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::apply_pressure_constraints(
  const bool                 homogeneous,
  AffineConstraints<double> &constraints)
{
  if (param.bc_data.fix_pressure_constant)
  {
    // The pressure DOF is set to 0 by default for the nonzero constraints too,
    // unless there is a prescribed manufactured solution, in which case it is
    // prescribed to p_mms.
    bool set_to_zero = true;
    if (!homogeneous && param.mms_param.enable)
      set_to_zero = false;

    if constexpr (with_moving_mesh)
    {
      // Update the location of the support point of constrained pressure dof
      // FIXME: this calls map_dofs_to_support_points, but is only done for MMS
      if (!set_to_zero &&
          constrained_pressure_dof != numbers::invalid_dof_index &&
          locally_relevant_dofs.is_element(constrained_pressure_dof))
      {
        const auto support_points =
          DoFTools::map_dofs_to_support_points(*moving_mapping, *dof_handler);
        constrained_pressure_support_point =
          support_points.at(constrained_pressure_dof);
      }
    }

    BoundaryConditions::constrain_pressure_point(
      *dof_handler,
      locally_relevant_dofs,
      *moving_mapping,
      *exact_solution,
      ordering->p_lower,
      param.get_periodic_boundary_pairs(),
      set_to_zero,
      constraints,
      constrained_pressure_dof,
      constrained_pressure_support_point);
  }

  if (param.bc_data.enforce_zero_mean_pressure)
    BoundaryConditions::add_zero_mean_pressure_constraints(
      constraints,
      locally_relevant_dofs,
      constrained_pressure_dof,
      zero_mean_pressure_weights);

  BoundaryConditions::apply_pressure_boundary_conditions(homogeneous,
                                                         ordering->p_lower,
                                                         ordering->n_components,
                                                         *dof_handler,
                                                         *moving_mapping,
                                                         param.fluid_bc,
                                                         *exact_solution,
                                                         constraints);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::create_zero_constraints()
{
  create_base_constraints(true, zero_constraints);
  create_solver_specific_zero_constraints();
  close_constraints(zero_constraints);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::create_nonzero_constraints()
{
  create_base_constraints(false, nonzero_constraints);
  create_solver_specific_nonzero_constraints();
  close_constraints(nonzero_constraints);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::close_constraints(
  AffineConstraints<double> &constraints) const
{
  if (param.bc_data.enforce_zero_mean_pressure)
    constraints.make_consistent_in_parallel(locally_owned_dofs,
                                            locally_relevant_dofs,
                                            mpi_communicator);
  else
    constraints.close();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::set_initial_conditions(
  const bool rotate_solutions)
{
  /**
   * Mesh position should be evaluated and updated *BEFORE* evaluating fields on
   * moving mapping. This matters in the rare cases when the initial mesh
   * position is *not* the fixed_mapping.
   */

  const Function<dim> *velocity_fun =
    param.initial_conditions.set_to_mms ?
      exact_solution.get() :
      param.initial_conditions.initial_velocity.get();

  if constexpr (with_moving_mesh)
  {
    FixedMeshPosition<dim> fixed_mesh(ordering->x_lower,
                                      ordering->n_components);

    const Function<dim> *mesh_fun =
      param.initial_conditions.set_to_mms ? exact_solution.get() : &fixed_mesh;

    // Set mesh position with fixed mapping
    VectorTools::interpolate(
      *fixed_mapping, *dof_handler, *mesh_fun, newton_update, position_mask);

    // Update MappingFEField *BEFORE* interpolating velocity
    evaluation_point = newton_update;
  }

  // Set velocity with moving mapping
  VectorTools::interpolate(
    *moving_mapping, *dof_handler, *velocity_fun, newton_update, velocity_mask);

  // Set other solver-specific fields on moving mesh (e.g., CHNS tracer)
  set_solver_specific_initial_conditions();

  // Apply non-homogeneous Dirichlet BC and set as current solution
  nonzero_constraints.distribute(newton_update);
  *present_solution = newton_update;
  evaluation_point  = newton_update;

  if (rotate_solutions)
    // FIXME: WHAT ABOUT THIS ROTATION?????????
    time_handler.rotate_solutions(*present_solution, *previous_solutions);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::set_exact_solution()
{
  if constexpr (with_moving_mesh)
  {
    // Update mesh position *BEFORE* evaluating fields on moving mapping.
    VectorTools::interpolate(*fixed_mapping,
                             *dof_handler,
                             *exact_solution,
                             local_evaluation_point,
                             position_mask);

    // Update MappingFEField *BEFORE* interpolating velocity/pressure
    evaluation_point = local_evaluation_point;
  }

  // Set velocity and pressure with moving mapping
  VectorTools::interpolate(*moving_mapping,
                           *dof_handler,
                           *exact_solution,
                           local_evaluation_point,
                           velocity_mask);
  VectorTools::interpolate(*moving_mapping,
                           *dof_handler,
                           *exact_solution,
                           local_evaluation_point,
                           pressure_mask);

  if (param.bc_data.enforce_zero_mean_pressure)
  {
    *present_solution       = local_evaluation_point;
    const double p_mean     = VectorTools::compute_mean_value(*moving_mapping,
                                                          *dof_handler,
                                                          *quadrature,
                                                          *present_solution,
                                                          ordering->p_lower);
    const double p_mms_mean = compute_global_mean_value(*exact_solution,
                                                        ordering->p_lower,
                                                        *dof_handler,
                                                        *moving_mapping);

    pcout << "Before removing pressure: " << p_mean << std::endl;
    pcout << "Analytic mean is        : " << p_mms_mean << std::endl;
    BoundaryConditions::remove_mean_pressure(pressure_mask,
                                             *dof_handler,
                                             p_mean,
                                             local_evaluation_point);
    *present_solution    = local_evaluation_point;
    const double p_mean2 = VectorTools::compute_mean_value(*moving_mapping,
                                                           *dof_handler,
                                                           *quadrature,
                                                           *present_solution,
                                                           ordering->p_lower);
    pcout << "After  removing pressure: " << p_mean2 << std::endl;
  }

  set_solver_specific_exact_solution();

  evaluation_point  = local_evaluation_point;
  *present_solution = local_evaluation_point;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::update_boundary_conditions()
{
  local_evaluation_point = *present_solution;

  if constexpr (with_moving_mesh)
  {
    // Create and apply the inhomogeneous constraints a first time
    // to apply mesh position boundary conditions.
    // Then update the moving mapping (through the evaluation point),
    // and evaluate the inhomogeneous velocity (and other) BC on the
    // updated mapping.
    create_nonzero_constraints();

    // Update the moving mapping
    nonzero_constraints.distribute(local_evaluation_point);
    evaluation_point = local_evaluation_point;
  }

  // Create and apply inhomogeneous BC for non-position fields.
  // The position BC are re-applied, but did not change.
  create_nonzero_constraints();
  nonzero_constraints.distribute(local_evaluation_point);
  evaluation_point  = local_evaluation_point;
  *present_solution = local_evaluation_point;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::set_extrapolated_initial_guess()
{
  // Nothing to do if the extrapolation is the previous solution (degree 0, or
  // lowered to 0 during the first steps): it already is the initial guess
  if (!time_handler.extrapolate_previous_solutions(*previous_solutions,
                                                   local_evaluation_point))
    return;

  nonzero_constraints.distribute(local_evaluation_point);
  evaluation_point  = local_evaluation_point;
  *present_solution = local_evaluation_point;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim,
                        with_moving_mesh>::solve_extrapolated_starting_step()
{
  const std::vector<double> weights =
    time_handler.get_starting_extrapolation_weights();

  // Solution and auxiliary state at t_n: previous ones of the first sub-step of
  // each sequence
  const LA::ParVectorType solution_at_t_n((*previous_solutions)[0]);
  const bool has_auxiliary_states = !previous_auxiliary_states.empty();
  const std::vector<double> auxiliary_state_at_t_n =
    has_auxiliary_states ? previous_auxiliary_states[0] : std::vector<double>();
  std::vector<double> auxiliary_extrapolation(auxiliary_state_at_t_n.size(),
                                              0.);

  // Fully distributed vectors, as adding a ghosted vector to a fully
  // distributed one is not supported by all backends
  LA::ParVectorType distributed_solution(locally_owned_dofs, mpi_communicator);
  LA::ParVectorType extrapolation(locally_owned_dofs, mpi_communicator);
  extrapolation = 0.;

  for (unsigned int j = 0; j < weights.size(); ++j)
  {
    // Each sequence starts from u^n, and each sub-step from the result of the
    // previous one
    *present_solution                   = solution_at_t_n;
    std::vector<double> auxiliary_state = auxiliary_state_at_t_n;
    for (unsigned int i = 0; i < (1u << j); ++i)
    {
      (*previous_solutions)[0] = *present_solution;
      if (has_auxiliary_states)
        previous_auxiliary_states[0] = auxiliary_state;
      time_handler.begin_starting_substep(j, i, pcout);
      set_time();
      update_boundary_conditions();
      solve_nonlinear_problem(time_handler);
      // With the BDF coefficients of the sub-step
      auxiliary_state = compute_auxiliary_state();
    }

    distributed_solution = *present_solution;
    extrapolation.add(weights[j], distributed_solution);
    for (unsigned int k = 0; k < auxiliary_state.size(); ++k)
      auxiliary_extrapolation[k] += weights[j] * auxiliary_state[k];
  }

  // Back to the step from t_n to t_{n+1}, with the extrapolations as solution
  // and auxiliary state
  (*previous_solutions)[0] = solution_at_t_n;
  if (has_auxiliary_states)
    previous_auxiliary_states[0] = auxiliary_state_at_t_n;
  extrapolated_auxiliary_state = auxiliary_extrapolation;
  time_handler.end_starting_substeps();
  set_time();
  *present_solution = extrapolation;
  update_boundary_conditions();
}

template <int dim, bool with_moving_mesh>
std::vector<double>
NavierStokesSolver<dim, with_moving_mesh>::get_current_auxiliary_state() const
{
  if (!extrapolated_auxiliary_state.empty())
    return extrapolated_auxiliary_state;
  return compute_auxiliary_state();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::setup_assembly_driver()
{
  if (param.mms_param.enable)
  {
    source_term_cache.clear();
    source_term_cache.reinit(triangulation->n_active_cells());
  }

  assembly_driver = create_assembly_driver();
}

template <int dim, bool with_moving_mesh>
Assembly::Context<dim>
NavierStokesSolver<dim, with_moving_mesh>::get_assembly_context()
{
  return {param,
          *dof_handler,
          zero_constraints,
          evaluation_point,
          *previous_solutions,
          *source_terms,
          *exact_solution,
          system_matrix,
          system_rhs};
}

template <int dim, bool with_moving_mesh>
SourceTermCache<dim> *
NavierStokesSolver<dim, with_moving_mesh>::get_source_term_cache()
{
  return param.mms_param.enable ? &source_term_cache : nullptr;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::assemble_matrix()
{
  TimerOutput::Scope t(computing_timer, "Assemble matrix");

  system_matrix = 0;
  assembly_driver->assemble_matrix(get_assembly_context());
  system_matrix.compress(VectorOperation::add);

  add_algebraic_terms_to_matrix();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::assemble_rhs()
{
  TimerOutput::Scope t(computing_timer, "Assemble RHS");

  system_rhs = 0;
  assembly_driver->assemble_rhs(get_assembly_context());
  system_rhs.compress(VectorOperation::add);

  add_algebraic_terms_to_rhs();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim,
                        with_moving_mesh>::compare_analytical_matrix_with_fd()
{
  // Compare the matrices at the present solution
  local_evaluation_point = *present_solution;
  evaluation_point       = *present_solution;
  assembly_driver->compare_analytical_matrix_with_fd(get_assembly_context());
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::solve_linear_system()
{
  const auto &linear_solver_param = param.linear_solver.at(this->solver_type);

  if (linear_solver_param.method ==
      Parameters::LinearSolver::Method::direct_mumps)
  {
    LinearSolvers::solve_mumps(this,
                               linear_solver_param,
                               system_matrix,
                               locally_owned_dofs,
                               zero_constraints,
                               linear_solver_param.reuse ?
                                 direct_solver_reuse.get() :
                                 nullptr);
  }
  else
    // The choice of appropriate iterative solver and preconditioner is
    // delegated to each derived solver
    solve_linear_system_iterative();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_and_add_errors(
  const Mapping<dim>                 &mapping,
  const Function<dim>                &exact_solution,
  Vector<double>                     &cellwise_errors,
  const ComponentSelectFunction<dim> &comp_function,
  const std::string                  &field_name)
{
  const double time = time_handler.current_time;
  for (auto &[norm, handler] : error_handlers)
  {
    const double err =
      compute_error_norm<dim, LA::ParVectorType>(*triangulation,
                                                 mapping,
                                                 *dof_handler,
                                                 *present_solution,
                                                 exact_solution,
                                                 cellwise_errors,
                                                 *error_quadrature,
                                                 norm,
                                                 &comp_function);
    handler.add_error(field_name, err, time);
  }
}


template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_errors()
{
  TimerOutput::Scope t(this->computing_timer, "Compute errors");

  const unsigned int n_components = ordering->n_components;
  const unsigned int u_lower      = ordering->u_lower;
  const unsigned int p_lower      = ordering->p_lower;

  const unsigned int n_active_cells = triangulation->n_active_cells();
  Vector<double>     cellwise_errors(n_active_cells);

  /**
   * Set the function pointer to use, depending on whether the mean pressure
   * should be subtracted or not.
   */
  std::shared_ptr<Function<dim>> used_exact_solution = exact_solution;

  if (param.bc_data.enforce_zero_mean_pressure)
  {
    // Mean pressure value
    const double p_mean = VectorTools::compute_mean_value(
      *moving_mapping, *dof_handler, *quadrature, *present_solution, p_lower);

    AssertThrow(std::abs(p_mean) < 1e-10,
                ExcMessage(
                  "Mean pressure should be zero, but it's not : p_mean = " +
                  std::to_string(p_mean)));

    if (param.mms_param.enable)
    {
      // Use a function wrapper where the pressure mean is subtracted
      const double p_mms_mean = compute_global_mean_value(*exact_solution,
                                                          p_lower,
                                                          *dof_handler,
                                                          *moving_mapping);

      if (param.mms_param.subtract_mean_pressure)
        used_exact_solution =
          std::make_shared<PressureMeanSubtractedFunction<dim>>(*exact_solution,
                                                                p_mms_mean,
                                                                p_lower);
      else
        // Use the manufactured pressure which is then assumed to have zero
        // mean. Throw an error if it's not the case.
        AssertThrow(
          std::abs(p_mms_mean) < 1e-6,
          ExcMessage(
            "You are comparing a discrete zero-mean pressure with a "
            "manufactured "
            "pressure which is not zero-mean. The mean exact pressure is " +
            std::to_string(p_mms_mean)));
    }
  }

  /**
   * Compute errors on velocity, pressure and position if applicable
   */
  const ComponentSelectFunction<dim> velocity_comp_select(
    std::make_pair(u_lower, u_lower + dim), n_components);
  const ComponentSelectFunction<dim> pressure_comp_select(p_lower,
                                                          n_components);

  compute_and_add_errors(*moving_mapping,
                         *used_exact_solution,
                         cellwise_errors,
                         velocity_comp_select,
                         "u");
  compute_and_add_errors(*moving_mapping,
                         *used_exact_solution,
                         cellwise_errors,
                         pressure_comp_select,
                         "p");
  if constexpr (with_moving_mesh)
  {
    // Error on mesh position
    const unsigned int                 x_lower = ordering->x_lower;
    const ComponentSelectFunction<dim> position_comp_select(
      std::make_pair(x_lower, x_lower + dim), n_components);
    compute_and_add_errors(*fixed_mapping,
                           *exact_solution,
                           cellwise_errors,
                           position_comp_select,
                           "x");
  }

  compute_solver_specific_errors();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::output_results()
{
  TimerOutput::Scope t(computing_timer, "Write outputs");

  // Compute the postprocessed fields added to the visualization file
  compute_dof_based_postprocessing();

  // Let the derived solvers add their own relevant cell and/or dof-based
  // data, to output either in the volume or on the prescribed boundary (skin).
  add_solver_specific_postprocessing_data();

  // Then finally output the fields. This function already checks whether
  // we should output at this time step or not.
  postproc_handler->output_fields(*moving_mapping,
                                  *present_solution,
                                  time_handler,
                                  prefix_data);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_max_cfl()
{
  if (param.time_integration.adaptation.strategy ==
      Parameters::TimeIntegration::Adaptation::AdaptationStrategy::CFL)
  {
    TimerOutput::Scope               t(computing_timer, "Compute CFL");
    const FEValuesExtractors::Vector velocity_extractor(ordering->u_lower);
    const double                     cfl =
      PostProcessingTools::compute_max_cfl(time_handler.current_dt,
                                           *moving_mapping,
                                           *dof_handler,
                                           *quadrature,
                                           *present_solution,
                                           velocity_extractor);
    time_handler.set_max_cfl(cfl);
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_forces()
{
  TimerOutput::Scope t(computing_timer, "Compute forces");

  if (uses_hp_capabilities())
  {
    postproc_handler->compute_forces(*ordering,
                                     *dof_handler,
                                     *get_moving_mapping_collection(),
                                     *get_face_quadrature_collection(),
                                     *present_solution,
                                     time_handler);
  }
  else
  {
    postproc_handler->compute_forces(*ordering,
                                     *dof_handler,
                                     *moving_mapping,
                                     *face_quadrature,
                                     *present_solution,
                                     time_handler);
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim,
                        with_moving_mesh>::compute_structure_mean_position()
{
  if (uses_hp_capabilities())
  {
    postproc_handler->compute_structure_mean_position(
      *ordering,
      *dof_handler,
      *get_moving_mapping_collection(),
      *get_face_quadrature_collection(),
      *present_solution,
      time_handler);
  }
  else
  {
    postproc_handler->compute_structure_mean_position(*ordering,
                                                      *dof_handler,
                                                      *moving_mapping,
                                                      *face_quadrature,
                                                      *present_solution,
                                                      time_handler);
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_reconstructions()
{
  TimerOutput::Scope t(computing_timer, "Compute reconstructions");

  // Compute the reconstructions for this time step
  for (unsigned int i = 0; i < recoveries.size(); ++i)
  {
    Assert(recoveries[i], ExcInternalError());
    recoveries[i]->reconstruct_fields(*present_solution);
    // recoveries[i]->write_pvtu(*moving_mapping, "recovery");
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_riemannian_metric()
{
  TimerOutput::Scope t(computing_timer, "Compute Riemannian metric");

  Assert(param.bc_data.n_metric_fields > 0, ExcInternalError());

  // Update metric with its matching reconstruction operator
  for (unsigned int i = 0; i < metrics.size(); ++i)
  {
    Assert(metrics[i], ExcInternalError());
    Assert(recoveries[i], ExcInternalError());
    metrics[i]->increment_anisotropic_measure(*recoveries[i], time_handler);
  }

  // Intersect one at a time (order dependent!)
  for (unsigned int id = 0; id < param.metric_fields.size(); ++id)
    for (const unsigned int other_id :
         param.metric_fields[id].intersection.intersect_with)
      metrics[id]->intersect_with(*metrics[other_id]);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim,
                        with_moving_mesh>::compute_dof_based_postprocessing()
{
  postproc_handler->compute_field_postprocessors(computing_timer,
                                                 *present_solution,
                                                 *previous_solutions,
                                                 time_handler);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_field_integrals()
{
  postproc_handler->compute_field_integrals(*moving_mapping,
                                            *quadrature,
                                            *present_solution,
                                            time_handler);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::postprocess_solution()
{
  output_results();

  if (param.postprocessing.field_integral.enable)
    compute_field_integrals();

  if (param.postprocessing.forces.enable)
    compute_forces();

  if constexpr (with_moving_mesh)
    if (param.postprocessing.structure_position.enable)
      compute_structure_mean_position();

  if (should_compute_errors(time_handler))
    compute_errors();

  if (should_compute_reconstructions(param, time_handler))
    compute_reconstructions();

  if (should_compute_riemannian_metric(param, time_handler))
    compute_riemannian_metric();

  solver_specific_post_processing();
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::compute_error_estimate()
{
  cellwise_refinement_criterion.reinit(triangulation->n_active_cells());

  const auto &tree_amr = param.mesh.adaptation.tree_amr;

  switch (tree_amr.error_estimator)
  {
    case Parameters::Mesh::Adaptation::TreeAMR::ErrorEstimator::kelly:
    {
      TimerOutput::Scope t(computing_timer, "Compute Kelly error estimate");

      // FIXME: Implement adaptation with multiple variables
      AssertThrow(tree_amr.variables_for_adaptation.size() == 1,
                  ExcMessage(
                    "Adaptation is limited to a single variable for now"));

      for (const auto variable : tree_amr.variables_for_adaptation)
      {
        KellyErrorEstimator<dim>::estimate(
          *moving_mapping,
          *dof_handler,
          *error_face_quadrature,
          std::map<types::boundary_id, const Function<dim> *>(),
          *present_solution,
          cellwise_refinement_criterion,
          get_component_mask(variable));
      }
      break;
    }
    case Parameters::Mesh::Adaptation::TreeAMR::ErrorEstimator::vorticity:
    {
      TimerOutput::Scope t(computing_timer, "Compute vorticity indicator");
      const FEValuesExtractors::Vector velocity_extractor(ordering->u_lower);
      // FIXME: hp handling has to be reworked to avoid these branches
      if (uses_hp_capabilities())
        PostProcessingTools::compute_vorticity_indicator(
          *get_moving_mapping_collection(),
          *dof_handler,
          *get_cell_quadrature_collection(),
          *present_solution,
          velocity_extractor,
          cellwise_refinement_criterion);
      else
        PostProcessingTools::compute_vorticity_indicator(
          *moving_mapping,
          *dof_handler,
          *quadrature,
          *present_solution,
          velocity_extractor,
          cellwise_refinement_criterion);
      break;
    }
    default:
      DEAL_II_ASSERT_UNREACHABLE();
  }
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::adapt_mesh()
{
  if (param.with_tree_based_adaptation())
    compute_error_estimate();

  // Adapt the mesh(es): either with a riemannian metric, or with the cellwise
  // error criteria.
  transient_fixed_point_data.adapt_meshes(cellwise_refinement_criterion);

  // Re-setup up the dof_handler, constraints and linear algebra structures.
  // For steady-state convergence studies, we're doing the work twice, here
  // and at the beginning of the next convergence step, but it's OK.
  if (param.with_tree_based_adaptation())
  {
    setup_dofs();
    setup_mappings();
    constrained_pressure_dof = numbers::invalid_dof_index;
    if (param.bc_data.enforce_zero_mean_pressure)
      create_zero_mean_pressure_constraints_data();
    create_solver_specific_constraints_data();
    create_zero_constraints();
    create_nonzero_constraints();
    create_sparsity_pattern();
    setup_assembly_driver();
    direct_solver_reuse =
      std::make_unique<PETScWrappers::SparseDirectMUMPSReuse>(solver_control,
                                                              mpi_communicator);
    postproc_handler->attach_triangulation_and_dof_handler(*triangulation,
                                                           *dof_handler);
    postproc_handler->create_field_postprocessors(param,
                                                  *moving_mapping,
                                                  *quadrature,
                                                  with_moving_mesh);
    transient_fixed_point_data.transfer_solution_between_refinements(
      locally_relevant_dofs, nonzero_constraints);

    // The transferred solutions are not discretely divergence-free: do not
    // extrapolate them with a semi-implicit scheme, run a few BDFk steps
    // instead
    time_handler.reset_semi_implicit_history();
  }

  // Preconditioner should be assembled again since mesh has changed
  should_assemble_preconditioner = true;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::finalize()
{
  // Add the reference data to the error handlers.
  // This is done at the end to have the number of time steps effectively done
  // available, when the simulation uses adaptive time stepping.
  if (should_add_error_reference_data(time_handler))
    for (auto &[norm, handler] : error_handlers)
    {
      // FIXME: Remove the dofs from the convergence table in 3d as long as the
      // hp bug is in deal.II, to allow tests with the docker
      const bool set_zero_dofs =
        (dim == 3 && dof_handler->has_hp_capabilities());
      handler.add_reference_data(time_handler,
                                 transient_fixed_point_data,
                                 *triangulation,
                                 *dof_handler,
                                 set_zero_dofs);
    }

  // Write a summary of each time subinterval
  if (param.transient_fixed_point_adaptation_enabled() &&
      param.mesh.adaptation.verbosity == Parameters::Verbosity::verbose)
    transient_fixed_point_data.write_summary(time_handler, std::cout);

  postproc_handler->write_pvd(prefix_data);
}

template <int dim, bool with_moving_mesh>
template <class Archive>
void NavierStokesSolver<dim, with_moving_mesh>::save(
  Archive &ar,
  const unsigned int /* version */) const
{
  ar &(*present_solution);
  // Saved with the same type as it is loaded in load(), which binary archives
  // require
  const unsigned int n_previous_solutions = previous_solutions->size();
  ar                &n_previous_solutions;
  for (const auto &previous_solution : *previous_solutions)
    ar &previous_solution;
  ar &previous_auxiliary_states;
}

template <int dim, bool with_moving_mesh>
template <class Archive>
void NavierStokesSolver<dim, with_moving_mesh>::load(
  Archive &ar,
  const unsigned int /* version */)
{
  ar &(*present_solution);
  present_solution->update_ghost_values();

  unsigned int n_previous_solutions;
  ar          &n_previous_solutions;

  // Allow restarting an unsteady simulation from a stationary checkpoint: the
  // stationary checkpoint contains no previous solutions, so the present
  // (steady) solution is duplicated into all slots of the unsteady previous
  // solutions array to serve as the initial condition for the unsteady run.
  if (n_previous_solutions == 0 && !time_handler.is_steady())
  {
    for (auto &previous_solution : *previous_solutions)
    {
      previous_solution = *present_solution;
      previous_solution.update_ghost_values();
    }
  }
  else
  {
    AssertThrow(n_previous_solutions == previous_solutions->size(),
                ExcMessage(
                  "The number of previous solutions to read from checkpointed "
                  "data does not match the number of previous solutions used "
                  "for the current simulation. This probably indicates that "
                  "you changed the time integration method, which is not "
                  "supported."));

    for (auto &previous_solution : *previous_solutions)
    {
      ar &previous_solution;
      previous_solution.update_ghost_values();
    }
  }

  // Empty for a solver without auxiliary state
  ar &previous_auxiliary_states;
  AssertThrow(previous_auxiliary_states.empty() ||
                previous_auxiliary_states.size() == previous_solutions->size(),
              ExcMessage("The number of previous auxiliary states read from "
                         "checkpointed data does not match the number of "
                         "previous solutions."));

  local_evaluation_point = *present_solution;
  evaluation_point       = *present_solution;
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::checkpoint()
{
  TimerOutput::Scope t(computing_timer, "Write checkpoint");

  const auto        &checkpoint_param = param.checkpoint_restart;
  const unsigned int time_step        = time_handler.current_time_iteration;

  pcout << std::endl;
  pcout << "--- Writing checkpoint to "
        << CheckpointTools::checkpoint_directory(param.output.output_dir,
                                                 checkpoint_param.prefix,
                                                 time_step)
        << " ---" << std::endl
        << std::endl;

  // The checkpoint is written to a temporary directory, which is renamed in
  // finalize_checkpoint_directory() once all ranks are done writing
  const std::string directory =
    CheckpointTools::create_temporary_checkpoint_directory(
      param.output.output_dir,
      checkpoint_param.prefix,
      time_step,
      mpi_communicator);

  {
    // Write a checkpoint file for each rank
    // All ranks will read the same local range for their PETSc vector otherwise
    std::ofstream checkpoint_file(directory + "state_rank" +
                                    std::to_string(mpi_rank),
                                  std::ios::binary);
    AssertThrow(checkpoint_file,
                ExcMessage("Could not write to the checkpoint file."));
    boost::archive::binary_oarchive archive(checkpoint_file);

    archive << *this;
    archive << time_handler;
    archive << *postproc_handler;
  }

  triangulation->save(directory + "triangulation");

  CheckpointTools::write_checkpoint_info(directory,
                                         time_step,
                                         time_handler.current_time,
                                         mpi_communicator);

  CheckpointTools::finalize_checkpoint_directory(
    param.output.output_dir,
    checkpoint_param.prefix,
    time_step,
    checkpoint_param.n_checkpoints_to_keep,
    mpi_communicator);
}

template <int dim, bool with_moving_mesh>
void NavierStokesSolver<dim, with_moving_mesh>::restart()
{
  const auto       &checkpoint_param = param.checkpoint_restart;
  const std::string directory =
    CheckpointTools::find_restart_directory(param.output.output_dir,
                                            checkpoint_param.prefix,
                                            checkpoint_param.restart_from,
                                            mpi_communicator);

  pcout << std::endl;
  pcout << "--- Reading checkpoint from " << directory << " ---" << std::endl
        << std::endl;

  CheckpointTools::check_checkpoint_info(directory, mpi_communicator);

  MeshTools::load_mesh(*triangulation, directory + "triangulation", param);

  // Setup up the dof handler and allocate parallel vectors before loading
  // the stored solutions
  setup_dofs();

  std::ifstream checkpoint_file(directory + "state_rank" +
                                  std::to_string(mpi_rank),
                                std::ios::binary);
  AssertThrow(checkpoint_file,
              ExcMessage("Could not read from the checkpoint file."));
  boost::archive::binary_iarchive archive(checkpoint_file);

  archive >> *this;
  archive >> time_handler;
  archive >> *postproc_handler;

  // Update the time handler with the parameters of the current simulation
  time_handler.update_parameters_after_restart(param.time_integration);

  // The postprocessing data of a new simulation start from scratch. They are
  // read above anyway, so that the content of the archive does not depend on
  // the restarted simulation.
  if (!time_handler.continues_checkpointed_simulation())
    postproc_handler->clear_serialized_data();
}

// Explicit instantiation
template class NavierStokesSolver<2, false>;
template class NavierStokesSolver<3, false>;
template class NavierStokesSolver<2, true>;
template class NavierStokesSolver<3, true>;
