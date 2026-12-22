#ifndef TIME_HANDLER_H
#define TIME_HANDLER_H

#include <components_ordering.h>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/types.h>
#include <parameters.h>
#include <types.h>

// Forward declaration
class BDFErrorEstimator;

using namespace dealii;

/**
 * This class takes care of the time integration-related data:
 *
 * - updating the current time and time step count
 * - update the BDF coefficients if using a BDF method
 *
 * TODO: Implement this class as a derived DiscreteTime
 */
class TimeHandler
{
public:
  /**
   * Constructor.
   */
  TimeHandler(const Parameters::TimeIntegration &time_parameters);

  /**
   * The destructor is the default destructor, but because this class stores a
   * pointer to a forward declared BDFErrorEstimator, the destructor is declared
   * here but implemented in time_handler.cpp. This is because the pointer's
   * destructor needs to know the sizeof the object it is pointing to, which is
   * not known in this file.
   */
  ~TimeHandler();

  /**
   * Set the initial and final times for the @p interval_index-th time subinterval.
   */
  void set_time_interval(const unsigned int interval_index);

  /**
   * Validate the parameters depending on the derived solver using this object.
   * This prevents for instance using CFL as a time step adaptation criterion
   * with solvers that do not have the fluid velocity as a variable.
   */
  void validate_parameters(const ComponentOrdering &ordering) const;

  /**
   * Returns true if the time integration scheme is "stationary"
   */
  bool is_steady() const;

  /**
   * Returns true if this simulation was restarted from a checkpoint and
   * continues the checkpointed simulation, i.e., if both are steady or both
   * are unsteady. Restarting an unsteady simulation from a stationary
   * checkpoint, or the other way around, starts a new simulation from the
   * checkpointed solution, and this function returns false. It also returns
   * false if the simulation was not restarted.
   */
  bool continues_checkpointed_simulation() const;

  /**
   * For BDF methods, return true if the current time step is a
   * "starting step" (the first k - 1 steps for BDF of order k).
   */
  bool is_starting_step() const;

  /**
   * For BDF methods, return true if the previous time step was a
   * "starting step".
   */
  bool last_step_was_starting_step() const;

  /**
   * Returns true if the simulation should stop:
   * - always true if simulation is steady
   * - if t >= t_end if unsteady
   */
  bool is_finished() const;

  /**
   * Return the time step used to advance for this time iteration.
   *
   * Note: the time step rejection mechanism works by trying nonlinear solves
   * until a solution is found, and decrease the time step otherwise. Thus, the
   * time step (current_dt) is updated to the next time step as soon as the
   * solver leaves the nonlinear solver, meaning that all evaluations of
   * time_handler.current_dt *after* calling is_timestep_accepted() will read
   * the time step for the next time iteration. Instead, this function returns
   * time_steps[0], which is updated in the advance() function. Similarly to the
   * issue with current_dt, this also means that calling this function before
   * calling advance() will return a lagged time step, so be cautions.
   * Currently, nothing is done in the time integration loops before calling the
   * advance() function, which is why this choice has been done.
   */
  double get_current_timestep() const;

  /**
   * Rotate the computed time step i+1 to position i.
   */
  void advance(const ConditionalOStream &pcout);

  /**
   * Return the weights w_j, j = 0, ..., L, of the Richardson extrapolation of
   * the starting BDF steps. These weights are used to extrapolate to 0 substep
   * the results of the sequences of 2^j BDF1 sub-steps, at the sub-step
   * fractions 1, 1/2, ..., 1/2^L. The number of levels L is the parameter "bdf
   * start extrapolation levels", or the BDF order minus 1 if L = 0.
   */
  std::vector<double> get_starting_extrapolation_weights() const;

  /**
   * Set the time, time step and BDF1 coefficients of the sub-step @p substep of
   * the sequence @p sequence, within the current starting step, for the
   * extrapolated start: sequence j splits the step from t_n to t_{n+1} into 2^j
   * sub-steps of size dt / 2^j, and sub-step i goes from t_n + i dt / 2^j to
   * t_n + (i + 1) dt / 2^j. Sub-steps are not counted or postprocessed as time
   * steps.
   *
   * The state of the step is saved during the first call, and restored by
   * end_starting_substeps().
   *
   * @note This is called once for each sub-step, whereas end_starting_substeps
   * is called only once.
   */
  void begin_starting_substep(const unsigned int        sequence,
                              const unsigned int        substep,
                              const ConditionalOStream &pcout);

  /**
   * Restore the time, time step and coefficients of the current step after its
   * sub-steps.
   */
  void end_starting_substeps();

  /**
   * Shift the BDF solutions by one (u^{n-1} becomes u^n, etc.), and the
   * auxiliary states of the solver along with them, if any.
   */
  void rotate_solutions(const LA::ParVectorType        &present_solution,
                        std::vector<LA::ParVectorType> &previous_solutions,
                        const std::vector<double> &present_auxiliary_state = {},
                        std::vector<std::vector<double>>
                          *previous_auxiliary_states = nullptr) const;

  /**
   * Return a copy of the current BDF coefficients.
   */
  const std::vector<double> &get_bdf_coefficients() const;

  /**
   * Return the coefficients e_i of the extrapolation of the k previous
   * solutions to the current time, u* = sum_{i=0}^{k-1} e_i u^{n-i}, with k the
   * order of the current step, for the explicit terms of the SBDFk schemes,
   * e.g., u* = (1 + r) u^n - r u^{n-1} for k = 2, with r the step ratio.
   */
  std::vector<double> get_extrapolation_coefficients() const;

  /**
   * Return true if the current step of an SBDFk scheme is semi-implicit, i.e.,
   * after the first k steps following the start or the last call to
   * reset_semi_implicit_history().
   */
  bool is_semi_implicit_step() const;

  /**
   * Make the next k steps of an SBDFk scheme BDFk steps.
   *
   * Used after transferring solutions to another mesh.
   */
  void reset_semi_implicit_history();

  /**
   * Set the fully distributed vector @p extrapolated_solution to the
   * polynomial extrapolation of degree k to the current time t_{n+1} of the
   * previous solutions u^{n-i}, i = 0, ..., k:
   *
   *   u(t_{n+1}) ~ sum_{i=0}^{k} w_i u^{n-i},
   *
   * with the Lagrange weights w_i on the times t_n, ..., t_{n-k} (see
   * compute_extrapolation_weights()). k is reduced during the first steps until
   * enough solutions are available.
   *
   * If k > 0, then extrapolated_solution is modified and this returns true. If
   * not, extrapolated_solution is not modified (it is expected to be the
   * previous solution), and this returns false.
   */
  bool extrapolate_previous_solutions(
    const std::vector<LA::ParVectorType> &previous_solutions,
    LA::ParVectorType                    &extrapolated_solution) const;

  /**
   * Reinitialize the error estimator with the solver's dof data.
   * If the time step is adapted based on the BDF truncation error, this
   * function must be called before the first call to is_timestep_accepted(),
   * which relies on the error estimates to accept or reject a step, and again
   * each time the dofs are redistributed, so that the vectors stored in the
   * error estimator have the same parallel layout as the solution vectors.
   */
  void
  reinit_error_estimator(const ComponentOrdering &ordering,
                         const IndexSet          &locally_owned_dofs,
                         const IndexSet          &locally_relevant_dofs,
                         const std::vector<unsigned char> &dofs_to_component,
                         const MPI_Comm                    comm);

  /**
   * Return the vector of the last computed error estimator at each dof.
   *
   * The goal of this function is to provide the error estimator in a format
   * compatible with the L^p error norm routines, e.g., to compute the
   * discrepancy between the error estimator and the true error. Consequently,
   * this function is only available if compute_error_on_estimator is enabled in
   * the parameter file.
   */
  const LA::ParVectorType &get_error_estimator_as_solution() const;

  /**
   * Inform this object of the sucess of the last nonlinear solve.
   */
  void set_last_nonlinear_solve_status(const bool flag) const;

  /**
   * Checks if the solution obtained at this step after the nonlinear solve is
   * acceptable or not.
   *
   * If adaptive time stepping is disabled or if the simulation is steady-state,
   * this function always returns true.
   *
   * If adaptive time stepping is enabled, this compares the estimated
   * truncation error to the specified target error for each variable. If the
   * estimated error is too high, the step is rejected and we try again with a
   * smaller time step. The passed @p present_solution is set to first vector in
   * @p previous_solutions, and the current time, time step and step counter are
   * rolled back to their previous values. If the estimated error is low enough,
   * the step is accepted and the next time step is set based on the most
   * critical truncation error estimate.
   *
   * Since truncation error is not computed during the starting steps, these
   * steps are always accepted and the time step is not modified.
   *
   * If the time step is rejected too many times in a row, the simulation stops.
   *
   * FIXME: Maybe set the maximum number of rejections as a user parameter.
   * FIXME: Also allow reducing the time step if the Newton method did not
   * converge.
   */
  bool is_timestep_accepted(
    LA::ParVectorType                    &present_solution,
    const std::vector<LA::ParVectorType> &previous_solutions);

  /**
   * Return the total number of rejected time steps so far.
   */
  unsigned int get_n_rejected_steps() const;

  /**
   * Update the max CFL number.
   */
  void set_max_cfl(const double max_cfl);

  /**
   * Compute the approximation of the time derivative of the field associated to
   * the index-th dof, e.g. the sum c_i * u^(n - i) where c_i are the BDF
   * coefficients. This only makes sense for nodal finite elements, for which
   * the dof represents an actual field value.
   */
  template <typename VectorType>
  double compute_time_derivative(
    const types::global_dof_index  index,
    const VectorType              &present_solution,
    const std::vector<VectorType> &previous_solutions) const;

  /**
   * Same as above but for the time derivative of a scalar,
   * given the current and previous vectors, at index-th quadrature node.
   *
   * This is tailored for a previous_solutions vector stored in a scratch data.
   */
  double compute_time_derivative_at_quadrature_node(
    const unsigned int                      quadrature_node_index,
    const double                            present_solution,
    const std::vector<std::vector<double>> &previous_solutions) const;

  /**
   * Same as above but for the time derivative of a vector (Tensor<1, dim>).
   */
  template <int dim>
  Tensor<1, dim> compute_time_derivative_at_quadrature_node(
    const unsigned int                              quadrature_node_index,
    const Tensor<1, dim>                           &present_solution,
    const std::vector<std::vector<Tensor<1, dim>>> &previous_solutions) const;

  /**
   * Write the complete times and time steps history to the given stream.
   */
  void write_timestep_history(std::ostream &out = std::cout) const;

  /**
   * Save the time integration data to a file.
   */
  void save() const;

  /**
   * Load time integration data from existing file.
   */
  void load();

  /**
   *
   */
  template <class Archive>
  void serialize(Archive &ar, const unsigned int version);

  /**
   * Update time-integration parameters after loading a checkpoint.
   *
   * For a stationary checkpoint, initialize the transient time history and
   * resize and initialize the BDF coefficients for the configured scheme.
   * For a transient checkpoint, update the final time and time step according
   * to the time-step adaptation configuration.
   */
  void update_parameters_after_restart(
    const Parameters::TimeIntegration &new_parameters);

private:
  /**
   * Return the order of the BDF scheme effectively used for the current time
   * step. This is the order of the scheme, except during the starting steps
   * with simple or extrapolated BDF1.
   */
  unsigned int get_order_of_current_step() const;

  /**
   * Update the BDF coefficients of the current step, based on the order given
   * by get_order_of_current_step().
   */
  void set_bdf_coefficients();

  /**
   * Return the Lagrange weights of the extrapolation to the current time of
   * values at the @p n_points previous times t_n, t_{n-1}, ..., computed from
   * sums of time steps, as the BDF coefficients.
   */
  std::vector<double>
  get_extrapolation_weights(const unsigned int n_points) const;

  /**
   * Determine and apply the next time step.
   */
  void set_next_timestep(const bool step_was_accepted);

  /**
   * Return the ratio effectively used between the next and current time steps
   * after an accepted step, from the ratio @p target_ratio of the time step
   * reaching the target (error or CFL) to the current one, scaled by the safety
   * factor. Decreases are always applied. Increases are applied only if at
   * greater than "min timestep increase", and only after "min steps between
   * increases" accepted steps since the last change, since each change usually
   * costs a new matrix assembly and factorization.
   */
  double filter_timestep_ratio(const double target_ratio) const;

  /**
   * Increment the integral of dt(t)^-1 over the current time subinterval.
   * This is actually done by simply incrementing the time steps count for that
   * interval, which is equivalent.
   */
  void increment_inverse_time_step_integral();

public:
  // A copy of the associated parameters
  Parameters::TimeIntegration time_parameters;

  // This value is true if the chosen time stepping scheme actually solves for
  // a steady-state solution, and is false otherwise.
  bool steady_scheme;

  // The number of time subintervals in the simulation.
  // If not using the transient fixed point mesh adaptation method, this value
  // is 1, i.e., the simulation time interval is split into a single subinterval
  // (itself). Otherwise, this is the prescribed number of (equal) subintervals.
  unsigned int n_time_intervals;

  // Current time subinterval
  unsigned int current_time_interval;

  // Integral of the time step on each time subinterval
  std::vector<double> inverse_time_step_integrals;

  std::vector<unsigned int> n_steps_on_each_interval;

  // Current simulation time
  double current_time;

  // Current (global) time step counter of the simulation
  unsigned int current_time_iteration;

  // Current time step counter for the current time interval
  unsigned int current_time_iteration_in_interval;

  // Time step counter at which the last restart happened
  unsigned int time_iteration_at_last_restart;

  // True if this simulation continues a checkpointed simulation
  bool continues_checkpoint;

  // Initial time (for this subinterval)
  double initial_time;

  // Final time (for this subinterval)
  double final_time;

  // Initial times of all subintervals
  std::vector<double> initial_times;

  // Final times of all subintervals
  std::vector<double> final_times;

  // The simulation times for the current and last N time steps
  // FIXME: misnomer, this only includes the recent times
  std::vector<double> simulation_times;

  // Log of all simulation times
  std::vector<double> all_simulation_times;

  // Initial simulation time step
  double initial_dt;

  // Current time step
  double current_dt;

  // Log of the last N time steps, used to compute BDF coefficients
  std::vector<double> time_steps;

  // Time stepping scheme
  Parameters::TimeIntegration::Scheme scheme;

  // Number of previous solutions required to compute time derivatives.
  // For BDF schemes, this is equal to the BDF order.
  unsigned int n_previous_solutions;

  // If the time stepping scheme is a BDF method, this vector stores the
  // coefficients of the BDF expansion.
  std::vector<double> bdf_coefficients;

  // If the time stepping scheme is a BDF method, the order of the method
  unsigned int bdf_order;

  // A flag specifying whether the simulation uses adaptive time steps
  bool with_adaptive_timestep;

  // This value is true if the current step is a step that has been "rolled
  // back", that is, that is being re-tried with a smaller time step because the
  // nonlinear solver failed to find a solution during the previous attempt.
  bool rolledback_step;

  // The number of time steps that were rejected consecutively.
  // The simulation will abort if too many steps are rejected in a row, to avoid
  // progressing with very small time steps.
  unsigned int n_consecutive_rejected_steps;

  // Total number of time steps that were rejected during the simulation.
  unsigned int n_rejected_steps;

  // Number of accepted time steps since the last change of time step
  unsigned int n_steps_since_timestep_change;

  // This value is true if the last nonlinear solve found a solution for this
  // time step, and is false otherwise (i.e., if the solver either diverged or
  // ran out of iterations without converging).
  mutable bool last_nonlinear_solver_converged;

  // The maximum CFL number computed for the current mesh and solution
  double max_cfl_number;

  // Time step counter at the last call to reset_semi_implicit_history()
  unsigned int semi_implicit_reset_iteration;

  // True between begin_starting_substep() and end_starting_substeps(), and the
  // state of the current step saved during its sub-steps
  bool                in_starting_substeps;
  double              step_time;
  double              step_time_step;
  std::vector<double> step_bdf_coefficients;

  // A pointer to the error estimator, used to compute BDF truncation error and
  // provide the next time step based on the error on all fields.
  std::shared_ptr<BDFErrorEstimator> error_estimator;
};

/**
 * Return the weights w_i of the Lagrange extrapolation (or interpolation) to
 * the time @p t of values given at the distinct times @p nodes:
 *
 *   u(t) ~ sum_i w_i u(nodes[i]),
 *   w_i = prod_{j != i} (t - t_j) / (t_i - t_j).
 *
 * The weights sum to 1.
 */
std::vector<double>
compute_extrapolation_weights(const double t, const std::vector<double> &nodes);

/**
 * Return the largest ratio r = h_{n+1} / h_n between consecutive time steps
 * for which the variable-step BDF scheme of order @p bdf_order is zero-stable
 * (no bound if stationary or BDF1):
 * - BDF2: r < 1 + sqrt(2);
 * - BDF3: r < 1.476, combined with BDF2 steps of ratio r < 2.391 (Calvo,
 *   Grande and Grigorieff, Numer. Math. 57, 1990).
 *
 * Semi-implicit schemes SBDFk have the same bounds.
 */
double get_max_timestep_ratio(const unsigned int bdf_order);

/* ---------------- Template functions ----------------- */

template <typename VectorType>
double TimeHandler::compute_time_derivative(
  const types::global_dof_index  index,
  const VectorType              &present_solution,
  const std::vector<VectorType> &previous_solutions) const
{
  if (scheme == Parameters::TimeIntegration::Scheme::stationary)
    return 0.;
  double value_dot = bdf_coefficients[0] * present_solution[index];
  for (unsigned int i = 1; i < bdf_coefficients.size(); ++i)
    value_dot += bdf_coefficients[i] * previous_solutions[i - 1][index];
  return value_dot;
}

template <int dim>
Tensor<1, dim> TimeHandler::compute_time_derivative_at_quadrature_node(
  const unsigned int                              quadrature_node_index,
  const Tensor<1, dim>                           &present_solution,
  const std::vector<std::vector<Tensor<1, dim>>> &previous_solutions) const
{
  if (scheme == Parameters::TimeIntegration::Scheme::stationary)
    return Tensor<1, dim>();
  Tensor<1, dim> value_dot = bdf_coefficients[0] * present_solution;
  for (unsigned int i = 1; i < bdf_coefficients.size(); ++i)
    value_dot +=
      bdf_coefficients[i] * previous_solutions[i - 1][quadrature_node_index];
  return value_dot;
}

template <class Archive>
void TimeHandler::serialize(Archive &ar, const unsigned int /*version*/)
{
  ar &initial_time;
  ar &final_time;
  ar &current_time;
  ar &current_time_iteration;
  ar &simulation_times;
  ar &current_dt;
  ar &time_steps;
  ar &bdf_coefficients;
  ar &with_adaptive_timestep;
  ar &steady_scheme;
}

#endif
