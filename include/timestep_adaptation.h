#ifndef TIMESTEP_ADAPTATION_H
#define TIMESTEP_ADAPTATION_H

#include <components_ordering.h>
// #include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/index_set.h>
// #include <deal.II/base/types.h>
#include <parameters.h>
#include <solver_info.h>
#include <time_handler.h>
#include <types.h>
#include <utilities.h>

using namespace dealii;

/**
 * The purpose of this class is to compute the next time step of an unsteady
 * simulation based on the trunaction error of the BDF time stepping methods.
 * For a method of order p, the truncation error of order p + 1 writes :
 *
 * e \simeq (-1)^{p+1} h (\sum_{i=0}^p \alpha_i H_i^{p+1}) [u^{n+1}, \ldots,
 * u^{n+1-(p+1)}],
 *
 * where h is the current time step, the \alpha_i are the BDF coefficients,
 * H_i := t_{n+1} - t_{n+1-i} and the brackets [., ..., .] are the (forward)
 * divided differences of the solution u at times n+1 to n+1-(p+1).
 *
 * This error estimate is combined with the a priori relation e_n \propto
 * h_n^{p+1} to obtain an estimation of the next time step :
 *
 *  \frac{e_{n+1}}{e_n} \approx \left(\frac{h_{n+1}}{h_n}\right)^{p+1}.
 *
 * Letting \epsilon denote the target error e_{n+1}, this yield the time step
 *
 *  h_{n+1} \approx h_n * \left(\frac{\epsilon}{e_n}\right)^{\frac{1}{p+1}}.
 *
 * The estimation of e_n requires an additional solution vector, which is
 * stored in this class.
 */
class BDFErrorEstimator
{
public:
  /**
   * Constructor.
   */
  BDFErrorEstimator(const Parameters::TimeIntegration &time_parameters,
                    const TimeHandler                 &time_handler);

  /**
   * Store pointers to the solver's dof data, and initialize vectors with the
   * parallel layout given by @p locally_owned_dofs and @p locally_relevant_dofs.
   * The stored simulation times are kept, so that the error estimation can
   * continue after mesh adaptation.
   *
   * This function is called by reinit_error_estimator in the TimeHandler, which
   * must be called before computing the first error estimates, and again each
   * time the dofs are redistributed (e.g., after mesh adaptation), as the
   * parallel layout may change even if the number of dofs does not. It must
   * also be called when ghost dofs are added to @p locally_relevant_dofs, since
   * the estimate reads the additional solution at all locally relevant dofs.
   * The values of the additional solution are kept if the locally owned dofs
   * did not change.
   */
  void reinit(const ComponentOrdering          &ordering,
              const IndexSet                   &locally_owned_dofs,
              const IndexSet                   &locally_relevant_dofs,
              const std::vector<unsigned char> &dofs_to_component,
              const MPI_Comm                    comm);

  /**
   * Rotate the stored simulation times t_{n+1} through t_{n+1-(p+1)}.
   */
  void advance(const TimeHandler &time_handler);

  /**
   * Rotate the solution vector u^{n+1-(p+1)}, that is, perform the assignment
   * u^{n+1-(p+1)} := u^{n+1-p}. @p solution should be u^{n+1-p}.
   */
  void rotate_additional_solution(const LA::ParVectorType &solution);

  /**
   * Compute the truncation error estimate at each dof, and its norm.
   *
   * The maximum error over the dofs is always computed and stored
   * independently for each variable. With the weighted RMS norm, the root mean
   * square over the locally owned dofs of the error variables
   *
   *   e_wrms = sqrt( 1/N sum_i (e_i / w_i)^2 ),
   *   w_i    = atol + rtol max(|u_i^{n+1}|, |u_i^n|),
   *
   * is also computed. Its target value is 1, so that the tolerances are the
   * only parameters, and the mean over the dofs makes it much less sensitive
   * to a few dofs (and to mesh refinement) than the maximum.
   */
  void compute_error_estimator(
    const TimeHandler                    &time_handler,
    const LA::ParVectorType              &present_solution,
    const std::vector<LA::ParVectorType> &previous_solutions);

  /**
   * Return the maximum error estimate for each variable.
   */
  const std::map<SolverInfo::VariableType, double> &get_max_errors() const;

  /**
   * Return the ratio between the estimated error and its target, for the
   * chosen error norm: the largest ratio max_error / target_error over the
   * variables for the max norm, and the weighted RMS error for the weighted
   * RMS norm.
   *
   * Since the error behaves as h^{p+1}, the time step reaching the target is
   *
   *   h_{n+1} = h_n * (1 / ratio)^{1 / (p + 1)},
   *
   * which the TimeHandler then adjusts (safety factor, threshold on increases,
   * bounds).
   */
  double get_error_ratio() const;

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

private:
  const Parameters::TimeIntegration &time_parameters;

  // Non-owning pointers
  const ComponentOrdering          *ordering              = nullptr;
  const IndexSet                   *locally_owned_dofs    = nullptr;
  const IndexSet                   *locally_relevant_dofs = nullptr;
  const std::vector<unsigned char> *dofs_to_component     = nullptr;

  // Order p of the used BDF method
  unsigned int bdf_order;

  // Store here the additional vector needed to compute the truncation error for
  // the BDF scheme of order p + 1.
  // Alternatively, we could increment n_previous_solutions by 1 in the time
  // handler, but that would mean that we can no longer use
  // previous_solutions.size() whenever time adaptation is enabled...
  LA::ParVectorType additional_solution;

  const unsigned int n_previous_solutions;

  // Simulation times at step n+1 through n+1-(p+1)
  std::vector<double> simulation_times;

  // Variables present in the solution vector
  std::vector<SolverInfo::VariableType> handled_variables;

  // For each variable, the maximum error over the dofs of this variable
  std::map<SolverInfo::VariableType, double> max_error;

  // Variables included in the weighted RMS error norm
  std::vector<SolverInfo::VariableType> error_variables;

  // Weighted RMS error over the dofs of the error variables
  double weighted_rms_error;

  // Tracks whether a full vector of estimator should be stored
  bool save_full_error_estimator;

  // The IndexSet of locally owned dofs, needed to initialize the vectors below
  IndexSet locally_owned_elements;

  // The ghosted and fully distributed vectors of error estimator at each dof
  LA::ParVectorType error_estimator;
  LA::ParVectorType fully_distributed_error_estimator;
};

#endif
