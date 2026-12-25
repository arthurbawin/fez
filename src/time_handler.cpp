
#include <components_ordering.h>
#include <solver_info.h>
#include <time_handler.h>
#include <timestep_adaptation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

constexpr auto STAT = Parameters::TimeIntegration::Scheme::stationary;

TimeHandler::TimeHandler(const Parameters::TimeIntegration &time_parameters)
  : time_parameters(time_parameters)
  , steady_scheme(time_parameters.scheme == STAT)
  , n_time_intervals(time_parameters.n_time_intervals)
  , current_time_interval(0)
  , inverse_time_step_integrals(n_time_intervals, 0.)
  , n_steps_on_each_interval(n_time_intervals, 0)
  , current_time(time_parameters.t_initial)
  , current_time_iteration(0)
  , current_time_iteration_in_interval(0)
  , time_iteration_at_last_restart(0)
  , continues_checkpoint(false)
  , initial_time(time_parameters.t_initial)
  , final_time(time_parameters.t_end)
  , initial_times(n_time_intervals)
  , final_times(n_time_intervals)
  , initial_dt(time_parameters.dt)
  , current_dt(time_parameters.dt)
  , scheme(time_parameters.scheme)
  , with_adaptive_timestep(time_parameters.adaptation.enable)
  , rolledback_step(false)
  , n_consecutive_rejected_steps(0)
  , n_rejected_steps(0)
  , n_steps_since_timestep_change(0)
  , last_nonlinear_solver_converged(true)
  , max_cfl_number(0.)
  , semi_implicit_reset_iteration(0)
  , in_starting_substeps(false)
  , step_time(0.)
  , step_time_step(0.)
{
  if (!steady_scheme)
  {
    // Set starting and final times for each time subinterval (default is 1).
    const double interval_size =
      (time_parameters.t_end - time_parameters.t_initial) / n_time_intervals;
    double t0 = time_parameters.t_initial;
    for (unsigned int i = 0; i < n_time_intervals; ++i)
    {
      initial_times[i] = t0;
      final_times[i]   = t0 + interval_size;
      t0 += interval_size;
    }

    // If adaptive time step is disabled (using constant time step), the number
    // of time subintervals should be compatible with the prescribed time step,
    // i.e., it should be an integer multiple of dt.
    if (!with_adaptive_timestep)
    {
      const double ratio   = interval_size / initial_dt;
      const double nearest = std::round(ratio);
      const double diff    = std::abs(ratio - nearest);
      AssertThrow(
        diff < 1e-10,
        ExcMessage(
          "The prescribed constant time step is not compatible with the "
          "prescribed number of time subintervals. When using a constant time "
          "step, the length of a subinterval should be an integer multiple of "
          "the time step. In this case, one time subinterval is " +
          std::to_string(ratio) + " time steps long."));
    }
  }

  bdf_order            = time_parameters.get_bdf_order();
  n_previous_solutions = bdf_order;

  // Set the initial time step if using BDF1 as starting method
  if (bdf_order >= 2 &&
      time_parameters.bdfstart == Parameters::TimeIntegration::BDFStart::BDF1)
    current_dt = initial_dt * time_parameters.bdf_starting_step_ratio;

  simulation_times.resize(n_previous_solutions + 1, initial_time);
  all_simulation_times.push_back(initial_time);
  time_steps.resize(n_previous_solutions + 1, initial_dt);
  bdf_coefficients.resize(n_previous_solutions + 1, 0.);

  using Strategy = Parameters::TimeIntegration::Adaptation::AdaptationStrategy;
  if (!is_steady() && with_adaptive_timestep &&
      time_parameters.adaptation.strategy == Strategy::BDFTruncationError)
    error_estimator =
      std::make_shared<BDFErrorEstimator>(time_parameters, *this);
}

TimeHandler::~TimeHandler() = default;

void TimeHandler::set_time_interval(const unsigned int interval_index)
{
  Assert(initial_times.size() > 0, ExcInternalError());
  Assert(final_times.size() > 0, ExcInternalError());
  AssertIndexRange(interval_index, n_time_intervals);

  initial_time = initial_times[interval_index];
  final_time   = final_times[interval_index];

  current_time_iteration_in_interval = 0;

  // Solutions are transferred from the previous interval
  reset_semi_implicit_history();

  // Could also simply increment the current interval when the previous is done
  current_time_interval = interval_index;
}

void TimeHandler::validate_parameters(const ComponentOrdering &ordering) const
{
  // Safety checks depending on the solver
  if (time_parameters.adaptation.strategy ==
      Parameters::TimeIntegration::Adaptation::AdaptationStrategy::CFL)
    AssertThrow(
      ordering.has_variable(SolverInfo::VariableType::velocity),
      ExcMessage(
        "You are trying to adapt the time step based on the maximum "
        "Courant-Fredrichs-Lewy (CFL) number, which requires a velocity field, "
        "with a solver which does not solve for the velocity variable. "
        "The alternative is to adapt based on the BDF truncation error, "
        "by setting \"set adaptation strategy = bdf truncation error\"."));
}

bool TimeHandler::is_steady() const
{
  return steady_scheme;
}

bool TimeHandler::continues_checkpointed_simulation() const
{
  return continues_checkpoint;
}

bool TimeHandler::is_starting_step() const
{
  return current_time_iteration < n_previous_solutions;
}

bool TimeHandler::last_step_was_starting_step() const
{
  return ((int)current_time_iteration - 1) < (int)n_previous_solutions &&
         ((int)current_time_iteration - 1) > 0;
}

bool TimeHandler::is_finished() const
{
  if (scheme == STAT)
  {
    // Stop after a single "time step".
    // If adapting the tree-based mesh, instead stop after the prescribed
    // number of adaptation steps have been performed.
    return current_time_iteration > time_parameters.n_steady_adaptation_steps;
  }
  return current_time >= final_time - 1e-10;
}

double TimeHandler::get_current_timestep() const
{
  return time_steps[0];
}

unsigned int TimeHandler::get_order_of_current_step() const
{
  using BDFStart = Parameters::TimeIntegration::BDFStart;
  if (scheme == STAT)
    return 0;
  if (in_starting_substeps)
    return 1;
  if (time_parameters.bdfstart == BDFStart::BDF1 ||
      time_parameters.bdfstart == BDFStart::BDF1_extrapolated)
    return std::min(bdf_order, std::max(1u, current_time_iteration));
  return bdf_order;
}

std::vector<double> TimeHandler::get_starting_extrapolation_weights() const
{
  const unsigned int n_levels =
    time_parameters.bdf_start_extrapolation_levels > 0 ?
      time_parameters.bdf_start_extrapolation_levels :
      (bdf_order > 1 ? bdf_order - 1 : 1);

  // Sub-step fractions 1, 1/2, ..., 1/2^L of the sequences, extrapolated to 0
  std::vector<double> fractions(n_levels + 1);
  for (unsigned int j = 0; j <= n_levels; ++j)
    fractions[j] = 1. / (1u << j);
  return compute_extrapolation_weights(0., fractions);
}

void TimeHandler::begin_starting_substep(const unsigned int        sequence,
                                         const unsigned int        substep,
                                         const ConditionalOStream &pcout)
{
  Assert(is_starting_step(), ExcInternalError());
  if (!in_starting_substeps)
  {
    step_time             = current_time;
    step_time_step        = time_steps[0];
    step_bdf_coefficients = bdf_coefficients;
    in_starting_substeps  = true;
  }

  // Sequence j: 2^j sub-steps of size dt / 2^j from t_n
  const unsigned int n_substeps = 1u << sequence;
  AssertIndexRange(substep, n_substeps);
  const double substep_size = step_time_step / n_substeps;
  const double start_time   = simulation_times[1] + substep * substep_size;

  if (substep == 0 &&
      time_parameters.verbosity == Parameters::Verbosity::verbose)
    pcout << "Extrapolated start: " << n_substeps << " BDF1 sub-step"
          << (n_substeps > 1 ? "s" : "") << " of size " << substep_size
          << std::endl;

  // BDF1 coefficients of the sub-step:
  // get_order_of_current_step() returns 1 when in_starting_substeps is true
  current_time  = start_time + substep_size;
  time_steps[0] = substep_size;
  set_bdf_coefficients();
}

void TimeHandler::end_starting_substeps()
{
  Assert(in_starting_substeps, ExcInternalError());
  current_time         = step_time;
  time_steps[0]        = step_time_step;
  bdf_coefficients     = step_bdf_coefficients;
  in_starting_substeps = false;
}

void TimeHandler::set_bdf_coefficients()
{
  const unsigned int order = get_order_of_current_step();
  AssertIndexRange(order, n_previous_solutions + 1);

  // Zero out the coefficients above the order of the step, as they can be used
  // in loops during starting steps or substeps
  AssertDimension(bdf_coefficients.size(), n_previous_solutions + 1);
  std::fill(bdf_coefficients.begin(), bdf_coefficients.end(), 0.);
  if (order == 0)
    return;

  // Compute variable step BDF coefficients
  const auto &dt = time_steps;
  // s[j] := t_{n+1} − t_{n+1−j}, written as sums of time steps
  std::array<double, 4> s = {{0., 0., 0., 0.}};
  for (unsigned int j = 1; j <= order; ++j)
    s[j] = s[j - 1] + dt[j - 1];

  auto &c = bdf_coefficients;
  switch (order)
  {
    case 1:
      c[0] = 1. / s[1];
      c[1] = -1. / s[1];
      break;
    case 2:
      c[0] = 1. / s[1] + 1. / s[2];
      c[1] = -s[2] / (s[1] * dt[1]);
      c[2] = s[1] / (s[2] * dt[1]);
      break;
    case 3:
      c[0] = 1. / s[1] + 1. / s[2] + 1. / s[3];
      c[1] = -s[2] * s[3] / (s[1] * dt[1] * (dt[1] + dt[2]));
      c[2] = s[1] * s[3] / (s[2] * dt[1] * dt[2]);
      c[3] = -s[1] * s[2] / (s[3] * (dt[1] + dt[2]) * dt[2]);
      break;
    default:
      DEAL_II_NOT_IMPLEMENTED();
  }
}

std::vector<double>
TimeHandler::get_extrapolation_weights(const unsigned int n_points) const
{
  AssertIndexRange(n_points, n_previous_solutions + 1);

  // Lagrange weights at 0 on the nodes -s_j, s_j = t_{n+1} - t_{n+1-j}
  std::vector<double> nodes(n_points);
  double              s = 0.;
  for (unsigned int j = 0; j < n_points; ++j)
  {
    s += time_steps[j];
    nodes[j] = -s;
  }
  return compute_extrapolation_weights(0., nodes);
}

std::vector<double>
compute_extrapolation_weights(const double t, const std::vector<double> &nodes)
{
  const auto          n = nodes.size();
  std::vector<double> weights(n, 1.);
  for (unsigned int i = 0; i < n; ++i)
    for (unsigned int j = 0; j < n; ++j)
      if (j != i)
      {
        Assert(nodes[i] != nodes[j], ExcInternalError());
        weights[i] *= (t - nodes[j]) / (nodes[i] - nodes[j]);
      }
  return weights;
}

void TimeHandler::advance(const ConditionalOStream &pcout)
{
  current_time_iteration++;
  current_time_iteration_in_interval++;

  if (scheme == STAT)
    return;

  // Rotate the times and time steps
  if (!rolledback_step)
    for (unsigned int i = n_previous_solutions; i >= 1; --i)
    {
      simulation_times[i] = simulation_times[i - 1];
      time_steps[i]       = time_steps[i - 1];
    }

  // Update the tables and BDF coefficients
  current_time += current_dt;
  simulation_times[0] = current_time;
  time_steps[0]       = current_dt;
  set_bdf_coefficients();

  if (time_parameters.verbosity == Parameters::Verbosity::verbose)
  {
    pcout << std::endl
          << "Time step " << current_time_iteration
          << " - Advancing to t = " << current_time;
    if (with_adaptive_timestep &&
        time_parameters.adaptation.verbosity == Parameters::Verbosity::verbose)
      pcout << " with time step " << current_dt;
    pcout << '.' << std::endl;
  }

  // Advance the time tables in the error estimator
  if (error_estimator)
    error_estimator->advance(*this);

  rolledback_step = false;
}

void TimeHandler::rotate_solutions(
  const LA::ParVectorType          &present_solution,
  std::vector<LA::ParVectorType>   &previous_solutions,
  const std::vector<double>        &present_auxiliary_state,
  std::vector<std::vector<double>> *previous_auxiliary_states) const
{
  if (!this->is_steady())
  {
    // Rotate the additional solution vector in the error estimator
    // Do this first, before overwriting the last solution
    if (error_estimator)
      error_estimator->rotate_additional_solution(previous_solutions.back());

    const bool with_auxiliary_states =
      previous_auxiliary_states && !previous_auxiliary_states->empty();
    if (with_auxiliary_states)
      AssertDimension(previous_auxiliary_states->size(),
                      previous_solutions.size());

    for (unsigned int j = previous_solutions.size() - 1; j >= 1; --j)
    {
      previous_solutions[j] = previous_solutions[j - 1];
      if (with_auxiliary_states)
        (*previous_auxiliary_states)[j] = (*previous_auxiliary_states)[j - 1];
    }
    previous_solutions[0] = present_solution;
    if (with_auxiliary_states)
      (*previous_auxiliary_states)[0] = present_auxiliary_state;
  }
}

const std::vector<double> &TimeHandler::get_bdf_coefficients() const
{
  return bdf_coefficients;
}

std::vector<double> TimeHandler::get_extrapolation_coefficients() const
{
  return get_extrapolation_weights(get_order_of_current_step());
}

bool TimeHandler::is_semi_implicit_step() const
{
  return time_parameters.is_semi_implicit() &&
         current_time_iteration > semi_implicit_reset_iteration + bdf_order;
}

void TimeHandler::reset_semi_implicit_history()
{
  semi_implicit_reset_iteration = current_time_iteration;
}

bool TimeHandler::extrapolate_previous_solutions(
  const std::vector<LA::ParVectorType> &previous_solutions,
  LA::ParVectorType                    &extrapolated_solution) const
{
  const unsigned int degree =
    time_parameters.initial_guess_extrapolation_degree;

  // Number of previous solutions available
  const unsigned int n_available =
    std::min(n_previous_solutions, current_time_iteration);
  if (degree == 0 || n_available < 2)
    return false;
  const unsigned int k = std::min(degree, n_available - 1);
  AssertIndexRange(k, previous_solutions.size());

  // Lagrange weights on the times t_n, ..., t_{n-k} of the previous solutions
  const std::vector<double> weights = get_extrapolation_weights(k + 1);

  // Fully distributed copy of each solution, as adding a ghosted vector to a
  // fully distributed one is not supported by all backends
  LA::ParVectorType distributed_solution;
  distributed_solution.reinit(extrapolated_solution);

  extrapolated_solution = 0.;
  for (unsigned int i = 0; i < weights.size(); ++i)
  {
    distributed_solution = previous_solutions[i];
    extrapolated_solution.add(weights[i], distributed_solution);
  }
  return true;
}

void TimeHandler::reinit_error_estimator(
  const ComponentOrdering          &ordering,
  const IndexSet                   &locally_owned_dofs,
  const IndexSet                   &locally_relevant_dofs,
  const std::vector<unsigned char> &dofs_to_component,
  const MPI_Comm                    comm)
{
  if (error_estimator)
    error_estimator->reinit(ordering,
                            locally_owned_dofs,
                            locally_relevant_dofs,
                            dofs_to_component,
                            comm);
}

const LA::ParVectorType &TimeHandler::get_error_estimator_as_solution() const
{
  Assert(error_estimator, ExcInternalError());
  return error_estimator->get_error_estimator_as_solution();
}

void TimeHandler::set_last_nonlinear_solve_status(const bool flag) const
{
  last_nonlinear_solver_converged = flag;
}

void TimeHandler::increment_inverse_time_step_integral()
{
  // inverse_time_step_integrals[current_time_interval] += (1./ current_dt) * ;
  n_steps_on_each_interval[current_time_interval]++;
}

bool TimeHandler::is_timestep_accepted(
  LA::ParVectorType                    &present_solution,
  const std::vector<LA::ParVectorType> &previous_solutions)
{
  using Strategy = Parameters::TimeIntegration::Adaptation::AdaptationStrategy;

  const unsigned int mpi_rank =
    Utilities::MPI::this_mpi_process(present_solution.get_mpi_communicator());

  // Nonlinear solver failed to find a solution.
  if (!last_nonlinear_solver_converged)
  {
    // First check that it threw correctly from there, if it was needed
    AssertThrow(!is_steady(), ExcInternalError());
    AssertThrow(with_adaptive_timestep, ExcInternalError());
    AssertThrow(!is_starting_step(), ExcInternalError());
    AssertThrow(!last_step_was_starting_step(), ExcInternalError());

    // Then reject the step
    if (mpi_rank == 0)
      std::cout << "Rejecting time step because nonlinear solver failed to "
                   "find a solution"
                << std::endl;
    goto reject_step;
  }

  // Always accept steady-state step or unsteady step without adaptation
  if (is_steady() || !with_adaptive_timestep)
    goto accept_step;

  // Also always accept BDF starting steps for now
  if (is_starting_step() || last_step_was_starting_step())
  {
    // Print a warning if the CFL was too high
    if (time_parameters.adaptation.strategy == Strategy::CFL)
    {
      const auto  &cfl_param = time_parameters.adaptation.cfl;
      const double cfl_ratio = max_cfl_number / cfl_param.target_cfl;
      if (cfl_ratio > cfl_param.reject_cfl_factor)
        if (mpi_rank == 0)
          std::cout
            << "\nWarning : The CFL number at this time steps exceeds the "
               "ratio for step rejection,\nbut this time step was not rejected "
               "as it is a starting step for the chosen BDF time\nintegration "
               "scheme. Consider reducing the initial time step to limit the "
               "CFL\nnumber during the initial steps.\n"
            << std::endl;
    }
    goto accept_step;
  }

  if (time_parameters.adaptation.strategy == Strategy::BDFTruncationError)
  {
    // FIXME: Clarify this.
    // We need bdf_order + 2 solutions to compute the error estimate,
    // and for methods with starting steps, we also want to start the error
    // estimation with steps which are not the initial condition.
    // Thus, start error estimation at step n_starting_steps + bdf_order + 1.
    const unsigned int n_starting_steps = bdf_order - 1;
    if (current_time_iteration <= bdf_order + n_starting_steps)
      return true;

    // Compute the error estimator for this time step
    error_estimator->compute_error_estimator(*this,
                                             present_solution,
                                             previous_solutions);

    const auto &bdf_error = time_parameters.adaptation.bdf_error;
    if (bdf_error.reject_timestep_with_large_error)
    {
      const double error_ratio = error_estimator->get_error_ratio();
      if (error_ratio > bdf_error.reject_error_factor)
      {
        if (mpi_rank == 0)
          std::cout << "Rejecting step because error ratio is = " << error_ratio
                    << std::endl;
        goto reject_step;
      }
    }
  }

  if (time_parameters.adaptation.strategy == Strategy::CFL)
  {
    //
    const auto &cfl_param = time_parameters.adaptation.cfl;
    if (cfl_param.reject_timestep_with_large_cfl)
    {
      const double cfl_ratio = max_cfl_number / cfl_param.target_cfl;

      if (cfl_ratio > cfl_param.reject_cfl_factor)
      {
        if (mpi_rank == 0)
          std::cout << "Rejecting time step because CFL ratio is too large : "
                    << cfl_ratio << " > " << cfl_param.target_cfl << std::endl;
        goto reject_step;
      }
    }
  }

accept_step:
  // Accepting step : reset counter and update time step
  n_consecutive_rejected_steps = 0;
  ++n_steps_since_timestep_change;
  all_simulation_times.push_back(current_time);
  increment_inverse_time_step_integral();
  set_next_timestep(true);
  return true;

reject_step:
  rolledback_step = true;
  n_consecutive_rejected_steps++;
  n_rejected_steps++;

  // Exit with failure if we already rejected too many steps
  const unsigned int max_rejections = 5;
  if (n_consecutive_rejected_steps > max_rejections)
  {
    throw std::runtime_error("Could not find an acceptable time step after " +
                             std::to_string(max_rejections) +
                             " step rejections. Aborting simulation.");
  }

  // Get next time step
  const double timestep_copy = current_dt;
  set_next_timestep(false);

  // Rollback the changes from this time step
  present_solution = previous_solutions[0];
  current_time -= timestep_copy;
  current_time_iteration--;
  current_time_iteration_in_interval--;

  if (mpi_rank == 0)
    std::cout << "Trying again with time step = " << current_dt << std::endl;
  return false;
}

unsigned int TimeHandler::get_n_rejected_steps() const
{
  return n_rejected_steps;
}

void TimeHandler::set_max_cfl(const double max_cfl)
{
  max_cfl_number = max_cfl;
}

double get_max_timestep_ratio(const unsigned int bdf_order)
{
  switch (bdf_order)
  {
    case 0:
    case 1:
      return std::numeric_limits<double>::infinity();
    case 2:
      return 1. + std::sqrt(2.);
    case 3:
      return 1.476;
    default:
      DEAL_II_NOT_IMPLEMENTED();
  }
  return 0.;
}

double clamp_timestep(const double                       current_timestep,
                      const double                       next_timestep,
                      const Parameters::TimeIntegration &time_parameters)
{
  double clamped_timestep = next_timestep;

  // Bound the increase/decrease ratio
  double ratio = next_timestep / current_timestep;
  ratio        = std::min(time_parameters.adaptation.max_timestep_increase,
                   std::max(time_parameters.adaptation.max_timestep_reduction,
                            ratio));

  // Bound by the stability limit of the variable-step BDF scheme
  // For BDF2, this bound is strict, so apply a small margin
  ratio =
    std::min(0.99 * get_max_timestep_ratio(time_parameters.get_bdf_order()),
             ratio);
  clamped_timestep = ratio * current_timestep;

  // Bound the absolute time step
  clamped_timestep = std::min(time_parameters.adaptation.max_timestep,
                              std::max(time_parameters.adaptation.min_timestep,
                                       clamped_timestep));

  return clamped_timestep;
}

void TimeHandler::set_next_timestep(const bool step_was_accepted)
{
  // BDF starting steps are not modified, even when time step adaptation is
  // enabled. Set the next time step depending on the current iteration number.
  if (!with_adaptive_timestep || is_starting_step() ||
      last_step_was_starting_step())
  {
    if (bdf_order >= 2 &&
        time_parameters.bdfstart == Parameters::TimeIntegration::BDFStart::BDF1)
    {
      if (current_time_iteration == 1)
      {
        // The first (BDF1) step was dt * ratio: the second step completes dt
        current_dt =
          initial_dt * (1. - time_parameters.bdf_starting_step_ratio);
      }
      else if (current_time_iteration == 2)
      {
        // Continue simulation with the prescribed constant time step.
        // If time adaptation is enabled and this step is too large, it may
        // be rejected starting at the next time step.
        current_dt = initial_dt;
      }
    }

    // Make sure the last time step is the prescribed end time
    if (current_time_interval == n_time_intervals - 1)
      current_dt = std::min(current_dt, final_time - current_time);

    return;
  }

  using Strategy = Parameters::TimeIntegration::Adaptation::AdaptationStrategy;

  // Ratio between the time step reaching the target (error or CFL) and the
  // current time step
  const auto get_target_ratio = [&]() -> double {
    switch (time_parameters.adaptation.strategy)
    {
      case Strategy::BDFTruncationError:
        // Error estimator was already computed when checking for whether or
        // not the last time step should be accepted.
        // Simply compute the next time step from the stored errors.
        return std::pow(1. / error_estimator->get_error_ratio(),
                        1. / (bdf_order + 1));
      case Strategy::CFL:
        return time_parameters.adaptation.cfl.target_cfl / max_cfl_number;
    }
    DEAL_II_ASSERT_UNREACHABLE();
  };

  double next_timestep = current_dt;

  if (step_was_accepted)
  {
    if (time_parameters.adaptation.strategy == Strategy::BDFTruncationError)
    {
      const unsigned int n_starting_steps = bdf_order - 1;
      if (current_time_iteration <= bdf_order + n_starting_steps)
        return;
    }

    next_timestep = current_dt * filter_timestep_ratio(get_target_ratio());

    // Make sure the last time step is the prescribed end time
    // FIXME: adjust time step to match the end of the current subinterval
    if (current_time_interval == n_time_intervals - 1)
      next_timestep = std::min(next_timestep, final_time - current_time);
  }
  else
  {
    const double reduction_factor = 0.9;

    if (!last_nonlinear_solver_converged)
    {
      // Heuristic for when the nonlinear solver failed
      // Simply halve the last time step
      // FIXME: better heuristic?
      next_timestep = 0.5 * current_dt;
    }
    else
    {
      // Reduce the time step based on the error estimate or the CFL from this
      // rejected step, and apply a slight safety factor to avoid multiple
      // rejections in a row.
      next_timestep = reduction_factor * current_dt * get_target_ratio();
    }

    AssertThrow(next_timestep < current_dt, ExcInternalError());
  }

  // Bound progression ratio and absolute time step
  next_timestep = clamp_timestep(current_dt, next_timestep, time_parameters);

  // TODO: Do not account for required times right now, as this comes
  // with a plethora of corner cases to ensure we do not reach tiny time steps
  // if the next required time is just before/after the next predicted time.
  // The tiny time steps should be merged, and if not possible, maybe the
  // accepted time step should be halved, to obtain a time step within bounds
  // at the next step.

  if (next_timestep != current_dt)
    n_steps_since_timestep_change = 0;
  current_dt = next_timestep;
}

double TimeHandler::filter_timestep_ratio(const double target_ratio) const
{
  const auto  &adaptation = time_parameters.adaptation;
  const double ratio      = adaptation.safety_factor * target_ratio;

  // The target is exceeded: always decrease
  if (target_ratio < 1.)
    return ratio;

  // Increase only if large enough and if enough steps were done since the last
  // change, otherwise keep the current time step
  if (ratio < adaptation.min_timestep_increase ||
      n_steps_since_timestep_change < adaptation.min_steps_between_increases)
    return 1.;

  return ratio;
}

double TimeHandler::compute_time_derivative_at_quadrature_node(
  const unsigned int                      quadrature_node_index,
  const double                            present_solution,
  const std::vector<std::vector<double>> &previous_solutions) const
{
  if (scheme == Parameters::TimeIntegration::Scheme::stationary)
    return 0.;
  double value_dot = bdf_coefficients[0] * present_solution;
  for (unsigned int i = 1; i < bdf_coefficients.size(); ++i)
    value_dot +=
      bdf_coefficients[i] * previous_solutions[i - 1][quadrature_node_index];
  return value_dot;
}

void TimeHandler::write_timestep_history(std::ostream &out) const
{
  for (unsigned int i = 0; i < all_simulation_times.size(); ++i)
  {
    const double time = all_simulation_times[i];
    if (i > 0)
      out << time << " " << time - all_simulation_times[i - 1] << std::endl;
    else
      out << time << " " << std::endl;
  }
}

void TimeHandler::save() const
{
  // TODO
  DEAL_II_NOT_IMPLEMENTED();
}

void TimeHandler::load()
{
  // TODO
  DEAL_II_NOT_IMPLEMENTED();
}

void TimeHandler::update_parameters_after_restart(
  const Parameters::TimeIntegration &new_parameters)
{
  // 'steady_scheme' was loaded from the checkpoint
  // Save it before overwriting with the new simulation's scheme.
  const bool is_checkpoint_steady = steady_scheme;
  steady_scheme                   = new_parameters.scheme == STAT;
  continues_checkpoint            = is_checkpoint_steady == steady_scheme;

  // Nothing to update if current solver is steady-state
  if (steady_scheme)
    return;

  // Detect a restart from a stationary checkpoint into an unsteady simulation.
  if (is_checkpoint_steady)
  {
    // Overwrite the serialized parameters that were loaded from the stationary
    // checkpoint with their new values.
    initial_time           = new_parameters.t_initial;
    final_time             = new_parameters.t_end;
    current_time           = initial_time;
    current_time_iteration = 0;
    current_dt             = initial_dt;
    with_adaptive_timestep = new_parameters.adaptation.enable;

    // Set the initial time step if using BDF1 as BDF2 or BDF3 starting method
    if (bdf_order >= 2 &&
        new_parameters.bdfstart == Parameters::TimeIntegration::BDFStart::BDF1)
    {
      current_dt = initial_dt * new_parameters.bdf_starting_step_ratio;
    }

    simulation_times.assign(n_previous_solutions + 1, initial_time);
    time_steps.assign(n_previous_solutions + 1, initial_dt);
    bdf_coefficients.assign(n_previous_solutions + 1, 0.);

    set_bdf_coefficients();
    return;
  }

  // For now, both the interrupted and restarted simulation should agree
  // on whether adaptive time stepping is used.
  AssertThrow(
    with_adaptive_timestep == new_parameters.adaptation.enable,
    ExcMessage(
      "When restarting a simulation from a checkpoint, both the interrupted "
      "and the restarted simulations should agree on whether adaptive time "
      "stepping is used. The parameters used for this restarted simulation do "
      "not agree with the those from the checkpointed one (one was using "
      "adaptive time stepping and this one does not, or vice versa)."));

  time_iteration_at_last_restart = current_time_iteration;

  // Update time step and final time, then update BDF coefficients
  final_time = new_parameters.t_end;

  // If time step adaptation is enabled, keep the predicted time step
  // stored in the checkpointed data. Otherwise, use the new dt.
  // Keep time_steps unchanged: they are the accepted past steps, and advance()
  // needs the last one to compute the variable-step BDF coefficients.
  if (!with_adaptive_timestep)
    current_dt = new_parameters.dt;

  set_bdf_coefficients();
}
