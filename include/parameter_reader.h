#ifndef PARAMETER_READER_H
#define PARAMETER_READER_H

#include <boundary_conditions.h>
#include <initial_conditions.h>
#include <manufactured_solution.h>
#include <metric_field_parameters.h>
#include <parameters.h>
#include <solver_info.h>
#include <source_terms.h>

using namespace dealii;

/**
 * This class stores the complete set of parameters and callbacks used in the
 * various solvers.
 */
template <int dim>
class ParameterReader : public EnableObserverPointer
{
public:
  //
  // Parameters
  //
  Parameters::DummyDimension          dummy_dimension;
  Parameters::Timer                   timer;
  Parameters::Mesh                    mesh;
  Parameters::Output                  output;
  Parameters::PostProcessing          postprocessing;
  Parameters::FiniteElements<dim>     finite_elements;
  Parameters::PhysicalProperties<dim> physical_properties;
  Parameters::FSI<dim>                fsi;
  Parameters::TimeIntegration         time_integration;
  Parameters::CheckpointRestart       checkpoint_restart;
  std::map<SolverInfo::SolverType, Parameters::LinearSolver> linear_solver;
  Parameters::NonLinearSolver                                nonlinear_solver;
  Parameters::Stabilization                                  stabilization;
  Parameters::NavierStokes                                   navier_stokes;
  Parameters::CahnHilliard<dim>                              cahn_hilliard;
  Parameters::Elasticity                                     elasticity;
  Parameters::MMS                                            mms_param;
  Parameters::SolutionRecovery                               recovery;
  Parameters::Debug                                          debug;

  /**
   * Generic parameters for all metric fields
   */
  Parameters::MetricFields metrics;

  /**
   * Parameters for each metric field.
   */
  std::vector<Parameters::MetricField<dim>> metric_fields;

  //
  // Initial and boundary conditions
  //
  Parameters::InitialConditions<dim> initial_conditions;
  Parameters::BoundaryConditionsData bc_data;
  std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> fluid_bc;
  std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<dim>>
    pseudosolid_bc;
  std::map<types::boundary_id, BoundaryConditions::CahnHilliardBC<dim>>
    cahn_hilliard_bc;
  std::map<types::boundary_id, BoundaryConditions::HeatBC<dim>> heat_bc;

  //
  // Source terms
  //
  Parameters::SourceTerms<dim> source_terms;

  //
  // Manufactured solution
  //
  ManufacturedSolutions::ManufacturedSolution<dim> mms;

public:
  /**
   * Constructor
   */
  ParameterReader(const Parameters::BoundaryConditionsData &bc_data)
    : bc_data(bc_data)
  {}

  /**
   * Check that the given parameters are consistent.
   */
  void check_parameters() const;

  /**
   * Check that the boundary conditions are consistent. Solver-dependent checks
   * are done in each solver.
   */
  void check_boundary_conditions() const;

  /**
   * Return the pairs of periodic boundaries, which are the same in the
   * boundary conditions of all the physics.
   */
  std::vector<BoundaryConditions::PeriodicPair>
  get_periodic_boundary_pairs() const
  {
    if (!fluid_bc.empty())
      return BoundaryConditions::get_periodic_boundary_pairs(fluid_bc);
    if (!cahn_hilliard_bc.empty())
      return BoundaryConditions::get_periodic_boundary_pairs(cahn_hilliard_bc);
    return BoundaryConditions::get_periodic_boundary_pairs(heat_bc);
  }

  /**
   * Return true if mesh adaptation using a Riemannian metric is enabled.
   */
  bool with_metric_based_adaptation() const
  {
    return mesh.adaptation.with_metric_based_adaptation();
  }

  /**
   * Return true if mesh adaptation using deal.II and p4est routines is enabled.
   */
  bool with_tree_based_adaptation() const
  {
    return mesh.adaptation.with_tree_based_adaptation();
  }

  /**
   * Return true if the so-called transient fixed-point mesh adaptation method,
   * which converges N solution-mesh pairs on time sub-intervals in a
   * fixed-point loop, is enabled. This requires information from both the mesh
   * adaptation and time integration parameters.
   */
  bool transient_fixed_point_adaptation_enabled() const
  {
    return mesh.adaptation.with_metric_based_adaptation() &&
           !time_integration.is_steady();
  }

  /**
   * Declare (initialize) all the possible parameters
   */
  void declare(ParameterHandler &prm)
  {
    dummy_dimension.declare_parameters(prm);
    timer.declare_parameters(prm);
    mesh.declare_parameters(prm, dim);
    output.declare_parameters(prm);
    postprocessing.declare_parameters(prm);
    finite_elements.declare_parameters(prm);
    physical_properties.declare_parameters(prm);
    fsi.declare_parameters(prm);
    time_integration.declare_parameters(prm);
    checkpoint_restart.declare_parameters(prm);

    std::vector<std::string> solvers = {"main physics", "elasticity"};
    for (const auto &s : solvers)
      linear_solver[SolverInfo::to_solver_type(s)].declare_parameters(prm, s);

    nonlinear_solver.declare_parameters(prm);
    initial_conditions.declare_parameters(prm);
    bc_data.declare_parameters(prm);
    BoundaryConditions::declare_boundary_conditions<
      BoundaryConditions::FluidBC<dim>>(prm, bc_data.n_fluid_bc, "Fluid");
    BoundaryConditions::declare_boundary_conditions<
      BoundaryConditions::PseudosolidBC<dim>>(prm,
                                              bc_data.n_pseudosolid_bc,
                                              "Pseudosolid");
    BoundaryConditions::declare_boundary_conditions<
      BoundaryConditions::CahnHilliardBC<dim>>(prm,
                                               bc_data.n_cahn_hilliard_bc,
                                               "CahnHilliard");
    BoundaryConditions::declare_boundary_conditions<
      BoundaryConditions::HeatBC<dim>>(prm, bc_data.n_heat_bc, "Heat");
    stabilization.declare_parameters(prm);
    navier_stokes.declare_parameters(prm);
    cahn_hilliard.declare_parameters(prm);
    elasticity.declare_parameters(prm);
    source_terms.declare_parameters(prm);
    mms_param.declare_parameters(prm);
    mms.declare_parameters(prm);
    recovery.declare_parameters(prm);
    debug.declare_parameters(prm);
    metric_fields.resize(bc_data.n_metric_fields);
    Parameters::declare_metric_fields<dim>(prm,
                                           bc_data.n_metric_fields,
                                           metrics);
  }

  /**
   * Read the parameters given for this computation in the parameter file
   */
  void read(ParameterHandler &prm)
  {
    dummy_dimension.read_parameters(prm);
    timer.read_parameters(prm);
    mesh.read_parameters(prm);
    output.read_parameters(prm);
    postprocessing.read_parameters(prm);
    finite_elements.read_parameters(prm);
    physical_properties.read_parameters(prm);
    fsi.read_parameters(prm);
    time_integration.read_parameters(prm);
    checkpoint_restart.read_parameters(prm);

    std::vector<std::string> solvers = {"main physics", "elasticity"};
    for (const auto &s : solvers)
      linear_solver.at(SolverInfo::to_solver_type(s)).read_parameters(prm, s);

    nonlinear_solver.read_parameters(prm);
    initial_conditions.read_parameters(prm);
    bc_data.read_parameters(prm);
    BoundaryConditions::read_boundary_conditions<
      BoundaryConditions::FluidBC<dim>>(prm,
                                        bc_data.n_fluid_bc,
                                        "Fluid",
                                        fluid_bc);
    BoundaryConditions::read_boundary_conditions(prm,
                                                 bc_data.n_pseudosolid_bc,
                                                 "Pseudosolid",
                                                 pseudosolid_bc);
    BoundaryConditions::read_boundary_conditions(prm,
                                                 bc_data.n_cahn_hilliard_bc,
                                                 "CahnHilliard",
                                                 cahn_hilliard_bc);
    BoundaryConditions::read_boundary_conditions(prm,
                                                 bc_data.n_heat_bc,
                                                 "Heat",
                                                 heat_bc);
    stabilization.read_parameters(prm);
    navier_stokes.read_parameters(prm);
    cahn_hilliard.read_parameters(prm);
    elasticity.read_parameters(prm);
    source_terms.read_parameters(prm);
    mms_param.read_parameters(prm);
    mms.read_parameters(prm);
    recovery.read_parameters(prm);
    debug.read_parameters(prm);
    Parameters::read_metric_fields(prm,
                                   bc_data.n_metric_fields,
                                   metrics,
                                   metric_fields);

    // Copy info coming from mesh adaptation that affects time integration
    time_integration.n_time_intervals = mesh.adaptation.metric.n_time_intervals;
    time_integration.n_steady_adaptation_steps =
      mesh.adaptation.tree_amr.n_steady_adaptation_steps;

    check_parameters();
  }
};

#endif
