#include <assembly/compressible_ns_assemblers.h>
#include <boundary_condition_tools.h>
#include <compare_matrix.h>
#include <compressible_ns_solver.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/work_stream.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools_interpolate.h>
#include <errors.h>
#include <linear_solver.h>
#include <mesh.h>
#include <scratch_data.h>
#include <utilities.h>

template <int dim>
CompressibleNSSolver<dim>::CompressibleNSSolver(
  const ParameterReader<dim> &param)
  : NavierStokesSolver<dim>(param)
{
  if (param.finite_elements.use_quads)
    fe = std::make_unique<FESystem<dim>>(
      FE_Q<dim>(param.finite_elements.velocity_degree) ^ dim, // Velocity
      FE_Q<dim>(param.finite_elements.pressure_degree),       // Pressure
      FE_Q<dim>(param.finite_elements.temperature_degree));   // Temperature
  else
    fe = std::make_unique<FESystem<dim>>(
      FE_SimplexP<dim>(param.finite_elements.velocity_degree) ^ dim, // Velocity
      FE_SimplexP<dim>(param.finite_elements.pressure_degree),       // Pressure
      FE_SimplexP<dim>(
        param.finite_elements.temperature_degree)); // Temperature

  this->ordering = std::make_unique<ComponentOrderingCompressibleNS<dim>>();

  this->velocity_extractor =
    FEValuesExtractors::Vector(this->ordering->u_lower);
  this->pressure_extractor =
    FEValuesExtractors::Scalar(this->ordering->p_lower);
  temperature_extractor = FEValuesExtractors::Scalar(this->ordering->t_lower);

  this->velocity_mask = fe->component_mask(this->velocity_extractor);
  this->pressure_mask = fe->component_mask(this->pressure_extractor);
  temperature_mask    = fe->component_mask(temperature_extractor);

  this->field_names_and_masks["velocity"]    = this->velocity_mask;
  this->field_names_and_masks["pressure"]    = this->pressure_mask;
  this->field_names_and_masks["temperature"] = temperature_mask;

  /**
   * This solver uses a fixed mapping only.
   */
  mapping = this->fixed_mapping.get();

  // Create the initial condition functions for this problem, once the layout of
  // the variables is known (and in particular, the number of components).
  // FIXME: Is there a better way to create the functions?
  this->param.initial_conditions.create_initial_velocity(
    this->ordering->u_lower, this->ordering->n_components);
  this->param.initial_conditions.create_initial_pressure(
    this->ordering->p_lower, this->ordering->n_components);
  this->param.initial_conditions.create_initial_temperature(
    this->ordering->t_lower, this->ordering->n_components);

  if (param.mms_param.enable)
  {
    // Assign the manufactured solution
    this->exact_solution =
      std::make_shared<CompressibleNSSolver<dim>::MMSSolution>(
        this->time_handler.current_time, *this->ordering, param.mms);

    if (param.mms_param.force_source_term)
    {
      // Use the provided source term instead of the source term computed from
      // symbolic differentiation.
      // FIXME: fluid_source only has dim+1 components (velocity and pressure),
      // but this solver has dim+2 (with temperature), so the scratch data
      // evaluates it with a vector of the wrong size, and the temperature
      // source is never set. Wrap the parameters in a SourceTerm instead.
      this->source_terms = param.source_terms.fluid_source;
    }
    else
    {
      // Create the source term function for the given MMS and override source
      // terms
      this->source_terms =
        std::make_shared<CompressibleNSSolver<dim>::MMSSourceTerm>(
          this->time_handler.current_time,
          *this->ordering,
          param.physical_properties,
          param.mms);
    }

    // Create entry in error handler for temperature
    for (auto &[norm, handler] : this->error_handlers)
      handler.create_entry("T");
  }
  else
  {
    this->source_terms = as_constant_function_if(
      param.source_terms.fluid_source_is_constant &&
        param.source_terms.temperature_source_is_constant,
      std::make_shared<CompressibleNSSolver<dim>::SourceTerm>(
        this->time_handler.current_time, *this->ordering, param.source_terms));
    this->exact_solution = std::make_shared<Functions::ZeroFunction<dim>>(
      this->ordering->n_components);
  }
}

template <int dim>
void CompressibleNSSolver<dim>::MMSSourceTerm::vector_value(
  const Point<dim> &p,
  Vector<double>   &values) const
{
  const double mu      = physical_properties.fluids[0].dynamic_viscosity;
  const double k       = physical_properties.fluids[0].thermal_conductivity;
  const double rho_ref = physical_properties.fluids[0].density;
  const double cp =
    physical_properties.fluids[0].heat_capacity_at_constant_pressure;
  const double p_ref      = physical_properties.fluids[0].pressure_ref;
  const double T_ref      = physical_properties.fluids[0].temperature_ref;
  const auto   body_force = physical_properties.body_force;

  Tensor<1, dim> u, dudt_eulerian;
  for (unsigned int d = 0; d < dim; ++d)
  {
    dudt_eulerian[d] = mms.exact_velocity->time_derivative(p, d);
    u[d]             = mms.exact_velocity->value(p, d);
  }

  const double p_ex    = mms.exact_pressure->value(p);
  const double dpdt_ex = mms.exact_pressure->time_derivative(p);

  const double T_ex    = mms.exact_temperature->value(p);
  const double dTdt_ex = mms.exact_temperature->time_derivative(p);

  Tensor<2, dim> grad_u = mms.exact_velocity->gradient_vi_xj(p);
  Tensor<1, dim> lap_u, grad_div_u;
  mms.exact_velocity->vector_laplacian_and_grad_div(p, lap_u, grad_div_u);
  double         div_u        = trace(grad_u);
  Tensor<1, dim> grad_p       = mms.exact_pressure->gradient(p);
  Tensor<1, dim> grad_T       = mms.exact_temperature->gradient(p);
  double         lap_T        = mms.exact_temperature->laplacian(p);
  Tensor<1, dim> grad_u_dot_u = grad_u * u;
  double         u_dot_grad_p = u * grad_p;
  double         u_dot_grad_T = u * grad_T;

  double alpha_r = 1.0 / p_ref;
  double beta_r  = 1.0 / T_ref;

  const double a_p = alpha_r / (alpha_r * p_ex + 1.0);
  const double b_T = beta_r / (beta_r * T_ex + 1.0);

  {
    double rho = rho_ref * (alpha_r * p_ex + 1.0) / (beta_r * T_ex + 1.0);

    // Navier-Stokes momentum (velocity) source term
    Tensor<1, dim> f =
      -(rho * (dudt_eulerian + grad_u_dot_u) + grad_p -
        mu * (lap_u + 1.0 / 3.0 * grad_div_u) - rho * body_force);

    for (unsigned int d = 0; d < dim; ++d)
      values[u_lower + d] = f[d];

    // Mass conservation (pressure) source term,
    // for div(u) + alpha_r/(alpha_r p^* + 1)[dp^*dt + u dot gradp^*] -
    // beta_r/(beta_r T^* + 1)[dT^*dt + u dot gradT^*] - f = 0
    // -> f = div(u_mms) + alpha_r/(alpha_r p^*_mms + 1)[dp^*_mmsdt + u_mms dot
    // gradp^_mms*] - beta_r/(beta_r T^*_mms + 1)[dT^_mms*dt + u_mms dot
    // gradT^*_mms]
    values[p_lower] = -(div_u + a_p * (dpdt_ex + u_dot_grad_p) -
                        b_T * (dTdt_ex + u_dot_grad_T));

    // Energy equation (temperature) source term
    Tensor<2, dim> D        = symmetrize(grad_u);
    const double   d_ddot_d = scalar_product(D, D);

    double source_energy =
      rho * cp * (dTdt_ex + u_dot_grad_T) - (dpdt_ex + u_dot_grad_p) -
      k * lap_T - 2.0 * mu * d_ddot_d + (2.0 / 3.0) * mu * div_u * div_u;

    values[t_lower] = -source_energy;
  }
}

template <int dim>
void CompressibleNSSolver<dim>::create_scratch_data()
{
  scratch_data = std::make_unique<ScratchData>(*this->ordering,
                                               *fe,
                                               *mapping,
                                               *mapping,
                                               *this->quadrature,
                                               *this->face_quadrature,
                                               this->time_handler,
                                               this->param);
  this->setup_scratch_data(*scratch_data, assemblers);
}

template <int dim>
void CompressibleNSSolver<dim>::setup_assemblers()
{
  assemblers.clear();

  Assembly::CompressibleNavierStokes::
    setup_assemblers<dim, ScratchData, CopyData>(this->param,
                                                 *this->ordering,
                                                 assemblers);
}

template <int dim>
void CompressibleNSSolver<dim>::create_solver_specific_zero_constraints()
{
  BoundaryConditions::apply_temperature_boundary_conditions(
    true,
    this->ordering->t_lower,
    this->ordering->n_components,
    *this->dof_handler,
    *mapping,
    this->param.heat_bc,
    *this->exact_solution,
    this->zero_constraints);
}

template <int dim>
void CompressibleNSSolver<dim>::create_solver_specific_nonzero_constraints()
{
  BoundaryConditions::apply_temperature_boundary_conditions(
    false,
    this->ordering->t_lower,
    this->ordering->n_components,
    *this->dof_handler,
    *mapping,
    this->param.heat_bc,
    *this->exact_solution,
    this->nonzero_constraints);
}

template <int dim>
void CompressibleNSSolver<dim>::set_solver_specific_initial_conditions()
{
  const Function<dim> *temperature_fun =
    this->param.initial_conditions.set_to_mms ?
      this->exact_solution.get() :
      this->param.initial_conditions.initial_temperature.get();

  // Set temperature
  VectorTools::interpolate(*mapping,
                           *this->dof_handler,
                           *temperature_fun,
                           this->newton_update,
                           temperature_mask);

  // Set pressure
  const Function<dim> *pressure_fun =
    this->param.initial_conditions.set_to_mms ?
      this->exact_solution.get() :
      this->param.initial_conditions.initial_pressure.get();

  VectorTools::interpolate(*mapping,
                           *this->dof_handler,
                           *pressure_fun,
                           this->newton_update,
                           this->pressure_mask);
}

template <int dim>
void CompressibleNSSolver<dim>::set_solver_specific_exact_solution()
{
  // Set temperature
  VectorTools::interpolate(*mapping,
                           *this->dof_handler,
                           *this->exact_solution,
                           this->local_evaluation_point,
                           temperature_mask);

  // Set pressure
  VectorTools::interpolate(*mapping,
                           *this->dof_handler,
                           *this->exact_solution,
                           this->local_evaluation_point,
                           this->pressure_mask);
}

template <int dim>
void CompressibleNSSolver<dim>::create_sparsity_pattern()
{
  //
  // Sparsity pattern and allocate matrix after the constraints have been
  // defined
  //
  DynamicSparsityPattern dsp(this->locally_relevant_dofs);
  DoFTools::make_sparsity_pattern(*this->dof_handler,
                                  dsp,
                                  this->nonzero_constraints,
                                  /* keep_constrained_dofs = */ false);
  SparsityTools::distribute_sparsity_pattern(dsp,
                                             this->locally_owned_dofs,
                                             this->mpi_communicator,
                                             this->locally_relevant_dofs);
  this->system_matrix.reinit(this->locally_owned_dofs,
                             this->locally_owned_dofs,
                             dsp,
                             this->mpi_communicator);
  this->matrix_is_up_to_date = false;
}

template <int dim>
void CompressibleNSSolver<dim>::assemble_matrix()
{
  TimerOutput::Scope t(this->computing_timer, "Assemble matrix");

  CopyData copy_data(*fe);

  this->system_matrix = 0;
  this->do_matrix_assembly(*this,
                           this->dof_handler->begin_active(),
                           this->dof_handler->end(),
                           *scratch_data,
                           copy_data,
                           this->param.nonlinear_solver.analytic_jacobian);
  this->system_matrix.compress(VectorOperation::add);
}

template <int dim>
void CompressibleNSSolver<dim>::assemble_local_matrix(
  const typename DoFHandler<dim>::active_cell_iterator &cell,
  ScratchData                                          &scratch_data,
  CopyData                                             &copy_data)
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

  auto &local_matrix = copy_data.local_matrix();
  local_matrix       = 0;

  for (const auto &assembler : assemblers)
    assembler->assemble_matrix(scratch_data, copy_data);

  cell->get_dof_indices(copy_data.dof_indices());
}

template <int dim>
void CompressibleNSSolver<dim>::copy_local_to_global_matrix(
  const CopyData &copy_data)
{
  if (!copy_data.cell_is_locally_owned)
    return;

  this->zero_constraints.distribute_local_to_global(copy_data.local_matrix(),
                                                    copy_data.dof_indices(),
                                                    this->system_matrix);
}

template <int dim>
void CompressibleNSSolver<dim>::compare_analytical_matrix_with_fd()
{
  CopyData copy_data(*fe);
  Verification::compare_analytical_matrix_with_fd<dim>(
    *this,
    *scratch_data,
    copy_data,
    this->param.nonlinear_solver.write_problematic_elements);
}

template <int dim>
void CompressibleNSSolver<dim>::assemble_rhs()
{
  TimerOutput::Scope t(this->computing_timer, "Assemble RHS");

  this->system_rhs = 0;

  CopyData copy_data(*fe);

  // Assemble RHS (multithreaded if supported)
  WorkStream::run(this->dof_handler->begin_active(),
                  this->dof_handler->end(),
                  *this,
                  &CompressibleNSSolver::assemble_local_rhs,
                  &CompressibleNSSolver::copy_local_to_global_rhs,
                  *scratch_data,
                  copy_data);

  this->system_rhs.compress(VectorOperation::add);
}

template <int dim>
void CompressibleNSSolver<dim>::assemble_local_rhs(
  const typename DoFHandler<dim>::active_cell_iterator &cell,
  ScratchData                                          &scratch_data,
  CopyData                                             &copy_data)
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

  auto &local_rhs = copy_data.local_rhs();
  local_rhs       = 0;

  for (const auto &assembler : assemblers)
    assembler->assemble_rhs(scratch_data, copy_data);

  cell->get_dof_indices(copy_data.dof_indices());
}

template <int dim>
void CompressibleNSSolver<dim>::copy_local_to_global_rhs(
  const CopyData &copy_data)
{
  if (!copy_data.cell_is_locally_owned)
    return;

  this->zero_constraints.distribute_local_to_global(copy_data.local_rhs(),
                                                    copy_data.dof_indices(),
                                                    this->system_rhs);
}

template <int dim>
void CompressibleNSSolver<dim>::compute_solver_specific_errors()
{
  const unsigned int n_active_cells = this->triangulation->n_active_cells();
  Vector<double>     cellwise_errors(n_active_cells);

  const ComponentSelectFunction<dim> temperature_comp_select(
    this->ordering->t_lower, this->ordering->n_components);

  this->compute_and_add_errors(*mapping,
                               *this->exact_solution,
                               cellwise_errors,
                               temperature_comp_select,
                               "T");
}

// Explicit instantiation
template class CompressibleNSSolver<2>;
template class CompressibleNSSolver<3>;
