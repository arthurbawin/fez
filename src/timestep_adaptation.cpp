
#include <components_ordering.h>
#include <parameters.h>
#include <timestep_adaptation.h>

#include <algorithm>
#include <cmath>

using ErrorNorm =
  Parameters::TimeIntegration::Adaptation::BDFTruncationError::ErrorNorm;

DeclExceptionMsg(ExcEstimatorNotInitialized,
                 "You are trying to use a BDFErrorEstimator which has "
                 "uninitialized data. Call reinit_error_estimator() "
                 "from the TimeHandler before using the error estimator.");

BDFErrorEstimator::BDFErrorEstimator(
  const Parameters::TimeIntegration &time_parameters,
  const TimeHandler                 &time_handler)
  : time_parameters(time_parameters)
  , n_previous_solutions(time_handler.n_previous_solutions + 1)
  , simulation_times(time_handler.simulation_times.size() + 1)
  , weighted_rms_error(0.)
  , save_full_error_estimator(
      time_parameters.adaptation.bdf_error.compute_error_on_estimator)
{
  bdf_order = time_parameters.get_bdf_order();
  AssertThrow(bdf_order > 0,
              ExcMessage("The BDF error estimator requires a BDF scheme."));
}

void BDFErrorEstimator::reinit(
  const ComponentOrdering          &ordering,
  const IndexSet                   &locally_owned_dofs,
  const IndexSet                   &locally_relevant_dofs,
  const std::vector<unsigned char> &dofs_to_component,
  const MPI_Comm                    comm)
{
  this->ordering              = &ordering;
  this->locally_owned_dofs    = &locally_owned_dofs;
  this->locally_relevant_dofs = &locally_relevant_dofs;
  this->dofs_to_component     = &dofs_to_component;

  // Keep the values of the additional solution if the locally owned dofs did
  // not change, i.e., if only ghost dofs were added
  const bool keep_values =
    additional_solution.size() > 0 &&
    additional_solution.locally_owned_elements() == locally_owned_dofs;
  LA::ParVectorType tmp_solution;
  if (keep_values)
  {
    tmp_solution.reinit(locally_owned_dofs, comm);
    tmp_solution = additional_solution;
  }
  additional_solution.reinit(locally_owned_dofs, locally_relevant_dofs, comm);
  if (keep_values)
    additional_solution = tmp_solution;

  if (save_full_error_estimator)
  {
    locally_owned_elements = locally_owned_dofs;
    error_estimator.reinit(locally_owned_dofs, locally_relevant_dofs, comm);
    fully_distributed_error_estimator.reinit(locally_owned_dofs, comm);
  }
}

void BDFErrorEstimator::advance(const TimeHandler &time_handler)
{
  // Rotate the times
  if (!time_handler.rolledback_step)
    for (unsigned int i = n_previous_solutions; i >= 1; --i)
      simulation_times[i] = simulation_times[i - 1];
  simulation_times[0] = time_handler.simulation_times[0];
}

void BDFErrorEstimator::rotate_additional_solution(
  const LA::ParVectorType &solution)
{
  additional_solution = solution;
}

void BDFErrorEstimator::compute_error_estimator(
  const TimeHandler                    &time_handler,
  const LA::ParVectorType              &present_solution,
  const std::vector<LA::ParVectorType> &previous_solutions)
{
  // Check that reinit() was called
  Assert(ordering, ExcEstimatorNotInitialized());
  Assert(locally_relevant_dofs, ExcEstimatorNotInitialized());
  Assert(dofs_to_component, ExcEstimatorNotInitialized());
  AssertDimension(dofs_to_component->size(),
                  locally_relevant_dofs->n_elements());

  Assert(additional_solution.size() > 0, ExcInternalError());
  Assert(dofs_to_component->size() > 0,
         ExcMessage("The vector dofs_to_component should be filled before "
                    "entering this function."));

  // Set the handled variables the first time we enter here
  if (handled_variables.empty())
  {
    for (const auto var : SolverInfo::variable_types)
      if (ordering->has_variable(var))
      {
        handled_variables.push_back(var);
        max_error[var] = 0.;
      }

    // Variables of the weighted RMS norm: all variables if none is given
    error_variables = time_parameters.adaptation.bdf_error.error_variables;
    if (error_variables.empty())
      error_variables = handled_variables;
    for (const auto var : error_variables)
      AssertThrow(ordering->has_variable(var),
                  ExcMessage("The error variable \"" +
                             SolverInfo::to_string(var) +
                             "\" for time step adaptation is not a variable of "
                             "this solver."));
  }

  Assert(!handled_variables.empty(), ExcInternalError());

  for (const auto var : handled_variables)
    max_error[var] = 0.;

  const unsigned int n_sol = bdf_order + 2;

  AssertDimension(simulation_times.size(), n_sol);
  AssertDimension(previous_solutions.size(), bdf_order);

  std::vector<double> times(n_sol), values(n_sol);
  for (unsigned int i = 0; i < n_sol; ++i)
    times[i] = simulation_times[i];

  // Compute the coefficient (-1)^{p+1} * sum_i BDF_coeff_i * (t_{n+1} -
  // t_{n+1-i})^{p+1} multiplying the divided difference
  const auto &alpha = time_handler.bdf_coefficients;
  double      coeff = 0.;
  for (unsigned int i = 0; i <= bdf_order; ++i)
  {
    const double Hi = simulation_times[0] - simulation_times[i];
    coeff += alpha[i] * std::pow(Hi, bdf_order + 1);
  }
  // FIXME: Probalby useless if taking the abs below
  coeff *= (bdf_order % 2 == 0) ? -1. : 1.;

  // Current time step
  const double h = simulation_times[0] - simulation_times[1];

  const auto &bdf_error = time_parameters.adaptation.bdf_error;
  const bool  with_weighted_rms =
    bdf_error.error_norm == ErrorNorm::weighted_rms;
  const double rtol = bdf_error.relative_tolerance;
  const double atol = bdf_error.absolute_tolerance;

  // Sum of the squared weighted errors and number of dofs in this sum, over
  // the locally owned dofs of the error variables
  double                  local_sum_squares = 0.;
  types::global_dof_index local_n_dofs      = 0;

  // Compute trunaction error for each relevant dof
  for (const auto &dof : *locally_relevant_dofs)
  {
    // Solution at times t_{n+1} through t_{n+1-(p+1)}.
    values[0] = present_solution[dof];
    for (unsigned int i = 0; i < n_sol - 2; ++i)
      values[i + 1] = previous_solutions[i][dof];
    values[n_sol - 1] = additional_solution[dof];

    // Compute the divided difference of order p + 1
    double dd = 0.;
    if (time_parameters.scheme == Parameters::TimeIntegration::Scheme::BDF1)
      dd = divided_difference<2>(times, values);
    else if (time_parameters.scheme ==
             Parameters::TimeIntegration::Scheme::BDF2)
      dd = divided_difference<3>(times, values);

    const double error = std::abs(h * coeff * dd);

    if (save_full_error_estimator)
      if (locally_owned_elements.is_element(dof))
        fully_distributed_error_estimator[dof] = error;

    // Get dof component, then variable associated with this component
    const auto comp =
      (*dofs_to_component)[locally_relevant_dofs->index_within_set(dof)];
    const auto var    = ordering->component_to_variable_type(comp);
    max_error.at(var) = std::max(max_error.at(var), error);

    if (with_weighted_rms && locally_owned_dofs->is_element(dof) &&
        std::find(error_variables.begin(), error_variables.end(), var) !=
          error_variables.end())
    {
      const double weight =
        atol + rtol * std::max(std::abs(values[0]), std::abs(values[1]));
      local_sum_squares += (error / weight) * (error / weight);
      ++local_n_dofs;
    }
  }

  if (save_full_error_estimator)
  {
    fully_distributed_error_estimator.compress(VectorOperation::insert);
    error_estimator = fully_distributed_error_estimator;
  }

  // Synchronize the max errors across ranks
  for (const auto var : handled_variables)
  {
    auto *const comm  = present_solution.get_mpi_communicator();
    max_error.at(var) = Utilities::MPI::max(max_error.at(var), comm);
    if (Utilities::MPI::this_mpi_process(comm) == 0 &&
        time_parameters.adaptation.verbosity == Parameters::Verbosity::verbose)
      std::cout << "Max error for variable " + SolverInfo::to_string(var)
                << " is " << max_error.at(var) << std::endl;
  }

  if (with_weighted_rms)
  {
    auto *const  comm        = present_solution.get_mpi_communicator();
    const double sum_squares = Utilities::MPI::sum(local_sum_squares, comm);
    const types::global_dof_index n_dofs =
      Utilities::MPI::sum(local_n_dofs, comm);
    AssertThrow(n_dofs > 0, ExcInternalError());
    weighted_rms_error = std::sqrt(sum_squares / n_dofs);
    if (Utilities::MPI::this_mpi_process(comm) == 0 &&
        time_parameters.adaptation.verbosity == Parameters::Verbosity::verbose)
      std::cout << "Weighted rms error is " << weighted_rms_error << std::endl;
  }
}

const std::map<SolverInfo::VariableType, double> &
BDFErrorEstimator::get_max_errors() const
{
  Assert(!max_error.empty(), ExcInternalError());
  return max_error;
}

double BDFErrorEstimator::get_error_ratio() const
{
  Assert(!handled_variables.empty(), ExcInternalError());
  Assert(!max_error.empty(), ExcInternalError());

  // Lower bound on the error, to avoid dividing by zero for the next time step
  constexpr double min_error = 1e-15;

  const auto &bdf_error = time_parameters.adaptation.bdf_error;
  if (bdf_error.error_norm == ErrorNorm::weighted_rms)
    return std::max(min_error, weighted_rms_error);

  // Max norm: most critical variable
  double ratio = 0.;
  for (const auto var : handled_variables)
  {
    const double eps = bdf_error.target_error.at(var);
    ratio = std::max(ratio, std::max(min_error, max_error.at(var)) / eps);
  }
  return ratio;
}

const LA::ParVectorType &
BDFErrorEstimator::get_error_estimator_as_solution() const
{
  Assert(save_full_error_estimator, ExcInternalError());
  return fully_distributed_error_estimator;
}
