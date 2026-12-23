#ifndef NEWTON_SOLVER_H
#define NEWTON_SOLVER_H

/**
 * This structure and solve function are borrowed from the Lethe project.
 */

#include <nonlinear_solver.h>
#include <time_handler.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

/**
 * Generic Newton nonlinear solver.
 */
template <typename VectorType>
class NewtonSolver : public NonLinearSolver<VectorType>
{
public:
  /**
   * Constructor
   */
  NewtonSolver(const Parameters::NonLinearSolver &param,
               GenericSolver<VectorType>         *solver)
    : NonLinearSolver<VectorType>(param, solver)
  {}

public:
  /**
   * Solve the nonlinear problem with Newton-Raphson's method.
   */
  void solve(const TimeHandler &time_handler) override
  {
    bool         solution_found = false;
    unsigned int iter           = 0;
    // double       norm_increment = 0;
    double norm_residual = 0;
    double last_residual;
    bool   recompute_rhs          = true;
    bool   assemble               = false;
    bool   preconditioner_rebuilt = false;

    // True if the line search accepted the last Newton step with alpha < 1
    bool last_step_was_damped = false;

    auto       solver = this->solver;
    const bool verbose =
      this->param.verbosity == Parameters::Verbosity::verbose;

    auto &present_solution = solver->get_present_solution();

    // Throw on failure for these cases:
    // - simulation is steady-state
    // - time adaptation is disabled
    // - this step or the previous was a BDF starting step
    const bool throw_on_failure =
      time_handler.is_steady() ||
      !(solver->get_time_parameters().adaptation.enable) ||
      time_handler.is_starting_step() ||
      time_handler.last_step_was_starting_step();

    solver->evaluation_point = present_solution;

    // Small convenience lambda to clearly indicate that the previous iterate is
    // restored. Currently this simply re-assigns the last accepted iterate in
    // evaluation_point, but additional operations could be needed at some
    // point.
    const auto restore_last_accepted_iterate = [&]() {
      solver->evaluation_point = present_solution;
    };

    // History of accepted residuals, to allow the comparison to increase in
    // line search
    std::deque<double> residual_history;

    while (true)
    {
      // Assemble residual and check if tolerance is reached
      // FIXME: Maybe use Linfty norm, which does not scale with the number of
      // RHS entries
      if (recompute_rhs)
      {
        // Fail if this evaluation_point would yield an ill-formed RHS (i.e.,
        // non-finite or with NaNs)
        if (!solver->evaluation_point_is_valid())
        {
          restore_last_accepted_iterate();
          if (throw_on_failure)
            throw std::runtime_error(
              "Nonlinear solver: the Newton residual (RHS) was not computed "
              "because the current solution would yield a vector with "
              "non-finite vlues or NaNs. If the solver solves for a position "
              "field, this can indicate that the associated mapping is invalid "
              "in at least one mesh element.");
          else
            break;
        }
        solver->assemble_rhs();
        norm_residual = solver->system_rhs.l2_norm();
      }

      if (verbose)
      {
        solver->pcout
          << "Newton iter. " << std::setw(2) << iter << ": " << std::scientific
          << std::setprecision(8)
          // << "incr. = "  << norm_increment << " "
          << "         nonlinear residual = "
          << norm_residual
          // Print (M) if the matrix was assembled, and (P) if the
          // preconditioner was rebuilt, to obtain this residual norm
          << (assemble || preconditioner_rebuilt ?
                std::string("\t(") + (assemble ? "M" : "") +
                  (preconditioner_rebuilt ? "P" : "") + ")" :
                "")
          << std::endl;
      }

      // Abort if residual too high or not finite
      if (!std::isfinite(norm_residual) ||
          (iter > 0 && norm_residual > this->param.divergence_tolerance))
      {
        restore_last_accepted_iterate();
        if (throw_on_failure)
          throw std::runtime_error("Nonlinear solver diverged");
        else
          break;
      }

      // Iterate is accepted
      present_solution = solver->evaluation_point;
      if (this->param.line_search.enable)
      {
        residual_history.push_back(norm_residual);
        if (residual_history.size() > this->param.line_search.memory)
          residual_history.pop_front();
      }

      if (iter == 0)
        last_residual = norm_residual;
      else
        // Contraction of the last Newton step, which was solved with the
        // current matrix. A damped step indicates a poor Newton direction.
        contraction_with_current_matrix =
          last_step_was_damped ? std::numeric_limits<double>::infinity() :
                                 norm_residual / last_residual;

      if (norm_residual <= this->param.tolerance)
      {
        if (verbose)
          solver->pcout
            << "Stopping because residual is below prescribed tolerance ("
            << std::setprecision(2) << this->param.tolerance << ")"
            << std::endl;
        solution_found = true;
        break;
      }

      // Stop if the maximum number of Newton iterations is reached
      if (iter >= this->param.max_iterations)
      {
        if (verbose)
          solver->pcout << "Stopping because the maximum number of iterations ("
                        << this->param.max_iterations << ") is reached"
                        << std::endl;
        break;
      }

      // Assemble matrix and solve
      assemble = this->reassembly_heuristic(time_handler,
                                            iter,
                                            norm_residual,
                                            last_residual);
      if (assemble)
      {
        solver->assemble_matrix();
        solver->matrix_is_up_to_date   = true;
        bdf_c0_at_last_assembly        = time_handler.get_bdf_coefficients()[0];
        semi_implicit_at_last_assembly = time_handler.is_semi_implicit_step();
        n_time_steps_since_assembly    = 0;
      }
      solver->solve_linear_system();
      preconditioner_rebuilt = solver->preconditioner_rebuilt_at_last_solve;
      // norm_increment = solver->newton_update.linfty_norm();

      if (this->param.line_search.enable)
      {
        // Fraction of the residual decrease predicted by the linearization
        // that a step must achieve to be accepted (Armijo condition)
        constexpr double armijo_coeff = 1e-4;

        double norm_ls_residual;
        bool   step_accepted = false;
        last_residual        = norm_residual;

        // Nonmonotone reference (Grippo, Lampariello and Lucidi, 1986): the
        // largest of the last accepted residual norms. It is fixed during
        // backtracking, and allows the residual to rise above norm_residual.
        const double reference_residual =
          *std::max_element(residual_history.begin(), residual_history.end());

        double alpha = 1.;
        for (unsigned int trial = 0;
             trial < this->param.line_search.max_backtrack_steps;
             ++trial, alpha /= 2.)
        {
          // Compute NL(u + alpha * du) and check if residual decreases
          solver->local_evaluation_point = present_solution;
          solver->local_evaluation_point.add(alpha, solver->newton_update);
          solver->distribute_nonzero_constraints();
          solver->evaluation_point = solver->local_evaluation_point;

          // If damped step would yield an invalid RHS, keep on backtracking.
          if (!solver->evaluation_point_is_valid())
          {
            if (verbose)
              solver->pcout << "\tLine search with alpha = " << std::fixed
                            << std::setprecision(3) << alpha << std::scientific
                            << " : invalid trial" << std::endl;
            continue;
          }
          solver->assemble_rhs(); // NL(u + alpha * du)
          norm_ls_residual = solver->system_rhs.l2_norm();

          // Accept step if the residual is below tolerance, or if the
          // nonmonotone Armijo condition is satisfied: the residual is below
          // the reference residual minus a fraction armijo_coeff of the
          // decrease alpha * norm_residual predicted by the linearization.
          // With a memory of 1, the reference is norm_residual and this is the
          // monotone Armijo condition.
          // Reject a non-finite (e.g., with NaNs) residual or one above the
          // divergence tolerance, and try again with a smaller alpha.
          const bool accepted =
            std::isfinite(norm_ls_residual) &&
            norm_ls_residual <= this->param.divergence_tolerance &&
            (norm_ls_residual <= this->param.tolerance ||
             norm_ls_residual <=
               reference_residual - armijo_coeff * alpha * norm_residual);

          // An accepted full step is reported by the next Newton iteration
          // summary. Otherwise the same residual is printed twice, which is
          // just noise.
          if (verbose && !(accepted && alpha == 1.))
          {
            solver->pcout << "\tLine search with alpha = " << std::fixed
                          << std::setprecision(3) << alpha << std::scientific
                          << std::setprecision(8)
                          << " : res = " << norm_ls_residual << std::endl;
          }

          // Exit line search and continue Newton iterations
          if (accepted)
          {
            step_accepted        = true;
            last_step_was_damped = alpha < 1.;
            break;
          }
        }

        if (!step_accepted)
        {
          // No valid trial step length decreases the residual enough, e.g.,
          // because the initial guess is too far from the solution.
          // Restore the last iterate and exit with nonconverged solution.
          if (verbose)
            solver->pcout << "\tLine search failed: no step length satisfies "
                             "the Armijo condition"
                          << std::endl;
          restore_last_accepted_iterate();
          if (throw_on_failure)
            throw std::runtime_error("Nonlinear solver line search failed");
          else
            break;
        }

        // RHS was last assembled at the accepted solution: reuse its norm
        // instead of reassembling.
        recompute_rhs = false;
        norm_residual = norm_ls_residual;
      }
      else
      {
        // Line search disabled:
        // Increment solution and go to next iteration
        solver->local_evaluation_point = solver->evaluation_point;
        solver->local_evaluation_point.add(1., solver->newton_update);
        solver->distribute_nonzero_constraints();
        solver->evaluation_point = solver->local_evaluation_point;
        last_residual            = norm_residual;
      }

      ++iter;
    }

    // Update present solution
    present_solution = solver->evaluation_point;

    if (!time_handler.is_steady())
      ++n_time_steps_since_assembly;

    if (!solution_found && throw_on_failure)
      throw std::runtime_error("Nonlinear solver did not converge");

    time_handler.set_last_nonlinear_solve_status(solution_found);
  }

private:
  /**
   * A heuristic to determine whether the matrix should be (re)assembled.
   *
   * <h3>Matrix reuse across nonlinear iterations</h3>
   *
   * For steady problems, the matrix is assembled at each Newton iteration.
   *
   * For unsteady problems, the matrix from a previous iteration is reused if
   * the last Newton step reduced the residual norm by at least the factor
   * "decrease tolerance". It is reassembled otherwise.
   *
   * <h3>Matrix reuse across time steps</h3>
   *
   * For unsteady problems, the matrix can also be reused across time steps if
   * the parameter "reuse across time steps" is enabled. At the first iteration
   * of a time step however, the residual has not been reduced yet, and it
   * differs from the last residual of the previous time step because time has
   * advanced, so it does not say much about the matrix. Instead of checking
   * the residual decrease, we check if the predicted contraction of the *next*
   * Newton step is at most the decrease tolerance. The matrix is reassembled if
   *
   *          rho + |c0 / c0_assembly - 1| > tol,
   *
   * where rho = r_k / r_{k-1} is the contraction of the last Newton step solved
   * with this matrix, possibly in a previous time step (infinity if that step
   * was damped by the line search), and c0 and c0_assembly are the leading BDF
   * coefficients of the current time step and of the last assembly. On fixed
   * meshes, the Jacobian depends on c0 through the mass matrix, and the second
   * term is a heuristic measure of this change, relative to the mass term of
   * the reused matrix. Depending on the decrease tolerance, the small time step
   * changes of adaptive time stepping can thus allow reusing the matrix, but
   * not changes of the BDF order or large time step changes (e.g., after a
   * rejected time step).
   *
   * For a linear problem at constant time step, Newton converges in one
   * iteration, so that rho is close to zero. With a positive decrease
   * tolerance and the linear solver parameter "reuse" (MUMPS reusing its
   * factorization), enabling "reuse across time steps" thus assembles and
   * factorizes the matrix only once per mesh and BDF order.
   *
   * <h3>Semi-implicit steps</h3>
   *
   * At the semi-implicit steps of the SBDFk schemes, the problem is affine and
   * its matrix only depends on c0, so one iteration converges with the matrix
   * of the current c0. The predicted contraction would keep a matrix with a
   * slightly different c0, and several iterations per step. Instead, the
   * matrix is reassembled exactly when c0 changes, and when the type of step
   * (fully implicit or semi-implicit) differs from that of the last assembly.
   *
   * The parameter "max time steps with same matrix" limits the number of time
   * steps solved with the same matrix (0: no limit).
   *
   * If "reuse across time steps" is disabled, the current and previous
   * residual norms are the same at the first iteration, and the decrease
   * tolerance is below 1, so that the matrix is always assembled at the first
   * iteration of each time step.
   *
   * Regardless of the parameters, the matrix is always assembled if it is not
   * up to date for the current mesh. Other time dependencies of the matrix,
   * e.g., time-dependent physical properties, are not detected.
   */
  bool reassembly_heuristic(const TimeHandler &time_handler,
                            const unsigned int iteration,
                            const double       current_residual_norm,
                            const double       previous_residual_norm) const
  {
    const auto time_param = this->solver->get_time_parameters();

    // Always (re)assemble if solving for steady state
    if (time_param.is_steady())
      return true;

    if (!this->solver->matrix_is_up_to_date)
      return true;

    const auto &reassembly_param = this->param.matrix_reassembly;

    if (iteration == 0 && reassembly_param.reuse_across_time_steps)
    {
      const unsigned int max_time_steps = reassembly_param.max_time_steps;
      if (max_time_steps > 0 && n_time_steps_since_assembly >= max_time_steps)
        return true;

      const double bdf_c0 = time_handler.get_bdf_coefficients()[0];
      Assert(bdf_c0_at_last_assembly > 0., ExcInternalError());
      const double c0_relative_change =
        std::abs(bdf_c0 / bdf_c0_at_last_assembly - 1.);

      // Semi-implicit steps
      const bool semi_implicit = time_handler.is_semi_implicit_step();
      if (semi_implicit != semi_implicit_at_last_assembly)
        return true;
      if (semi_implicit)
        return c0_relative_change > 1e-12;

      // Predicted contraction: that of the last step solved with this matrix,
      // plus the relative change of the leading BDF coefficient.
      return !(contraction_with_current_matrix + c0_relative_change <=
               reassembly_param.decrease_tolerance);
    }

    // Assemble if, during the last solve, the residual norm did not decrease
    // enough w.r.t. the previous residual norm
    if (current_residual_norm >
        reassembly_param.decrease_tolerance * previous_residual_norm)
      return true;

    return false;
  }

  /**
   * Leading BDF coefficient used for the last matrix assembly.
   */
  double bdf_c0_at_last_assembly = 0.;

  /**
   * Whether the last matrix assembly was at a semi-implicit step.
   */
  bool semi_implicit_at_last_assembly = false;

  /**
   * Ratio of residual norms after and before the last Newton step solved
   * with the current matrix, possibly in a previous time step (infinity if
   * that step was damped by the line search, or if there was no such step).
   */
  double contraction_with_current_matrix =
    std::numeric_limits<double>::infinity();

  /**
   * Number of nonlinear solves (time steps) since the last assembly of the
   * matrix, including the one during which it was assembled once it ends.
   */
  unsigned int n_time_steps_since_assembly = 0;
};

#endif
