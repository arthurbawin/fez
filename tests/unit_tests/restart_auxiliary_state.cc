
#include <iostream>
#include <string>
#include <vector>

#include "../tests.h"

#include "incompressible_ns_solver_body_frame.h"
#include "parameter_reader.h"
#include "utilities.h"

/**
 * Tests the checkpoint/restart functions with the body-frame N-S solver, whose
 * displacement history is an auxiliary state stored outside the solution
 * vectors.
 *
 * The manufactured solution of
 * incompressible_ns_body_frame/mms_2d_radial_free_laplacian.prm is solved from
 * t = 0 to 0.5, checkpointing once at t = 0.3. The simulation is then restarted
 * from t = 0.3 and finished, and the errors on velocity and pressure are
 * compared. Through the spring force, an error on the restored displacement
 * would change the velocity of the body, and thus the errors.
 */
template <int dim>
void test_restart_body_frame()
{
  remove_checkpoint_directories("checkpoint", MPI_COMM_WORLD);

  const std::string parameter_file =
    std::string(SOURCE_DIR) +
    "/../incompressible_ns_body_frame/mms_2d_radial_free_laplacian.prm";

  Parameters::BoundaryConditionsData bc_data;
  read_number_of_boundary_conditions(parameter_file, bc_data);

  ParameterHandler     prm;
  ParameterReader<dim> dummy_param(bc_data);
  dummy_param.declare(prm);
  parse_parameter_file(prm, parameter_file);

  // The checkpoint files are written in the current test directory
  prm.enter_subsection("Output");
  prm.set("output directory", "./");
  prm.leave_subsection();

  prm.enter_subsection("Time integration");
  prm.set("t_end", "0.5");
  prm.leave_subsection();

  // The restarted mesh is linear (the manifolds of the preset mesh are not
  // restored), so both runs use a linear mapping
  prm.enter_subsection("FiniteElements");
  prm.set("mapping degree", "1");
  prm.leave_subsection();

  prm.enter_subsection("Checkpoint Restart");
  prm.set("enable checkpoint", "true");
  prm.set("restart", "false");
  prm.set("checkpoint prefix", "checkpoint");
  prm.set("checkpoint frequency", "3");
  prm.leave_subsection();

  std::vector<std::pair<double, double>> e_u, e_u_restart, e_p, e_p_restart;

  // Run the full computation from t = 0 to 0.5, checkpointing once at t = 0.3
  {
    ParameterReader<dim> param(bc_data);
    ParameterHandler     dummy_prm;
    param.declare(dummy_prm);
    param.read(prm);
    NSSolverBodyFrame<dim> problem(param);
    problem.run();
    problem.compute_errors();

    const ErrorHandler &eh =
      problem.get_error_handler(VectorTools::NormType::L2_norm);
    e_u = eh.get_unsteady_errors("u");
    e_p = eh.get_unsteady_errors("p");

    deallog << "Error without restart" << std::endl;
    for (unsigned int i = 0; i < e_u.size(); ++i)
      deallog << "t = " << e_u[i].first << " : e_u = " << e_u[i].second
              << " - e_p = " << e_p[i].second << std::endl;
  }

  // Restart at t = 0.3 and continue to 0.5, then compare errors
  const unsigned int time_steps_shift = 3;
  {
    prm.enter_subsection("Checkpoint Restart");
    prm.set("enable checkpoint", "false");
    prm.set("restart", "true");
    prm.set("restart from", "checkpoint_000003.chk");
    prm.leave_subsection();

    ParameterReader<dim> param(bc_data);
    ParameterHandler     dummy_prm;
    param.declare(dummy_prm);
    param.read(prm);
    NSSolverBodyFrame<dim> problem(param);
    problem.run();
    problem.compute_errors();

    const ErrorHandler &eh =
      problem.get_error_handler(VectorTools::NormType::L2_norm);
    e_u_restart = eh.get_unsteady_errors("u");
    e_p_restart = eh.get_unsteady_errors("p");

    deallog << "Error with restart" << std::endl;
    for (unsigned int i = 0; i < e_u_restart.size(); ++i)
      deallog << "t = " << e_u_restart[i].first
              << " : e_u = " << e_u_restart[i].second
              << " - e_p = " << e_p_restart[i].second << std::endl;
  }

  AssertThrow(e_u.size() == 6, ExcMessage("Size mismatch"));
  AssertThrow(e_p.size() == 6, ExcMessage("Size mismatch"));
  AssertThrow(e_u_restart.size() == 6 - time_steps_shift,
              ExcMessage("Size mismatch"));
  AssertThrow(e_p_restart.size() == 6 - time_steps_shift,
              ExcMessage("Size mismatch"));
  for (unsigned int i = 0; i < time_steps_shift; ++i)
  {
    AssertThrow(std::abs(e_u[i + time_steps_shift].second -
                         e_u_restart[i].second) < 1e-12,
                ExcMessage("Error mismatch"));
    AssertThrow(std::abs(e_p[i + time_steps_shift].second -
                         e_p_restart[i].second) < 1e-12,
                ExcMessage("Error mismatch"));
  }
  deallog << "OK" << std::endl;
}

int main(int argc, char *argv[])
{
  try
  {
    Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
    MPILogInitAll                    log;
    test_restart_body_frame<2>();
  }
  catch (const std::exception &exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------"
              << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------"
              << std::endl;

    return 1;
  }
  catch (...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------"
              << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------"
              << std::endl;
    return 1;
  }

  return 0;
}
