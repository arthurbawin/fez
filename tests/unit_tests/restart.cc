
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../tests.h"

#include "boundary_conditions.h"
#include "incompressible_ns_solver.h"
#include "parameter_reader.h"
#include "parameters.h"
#include "utilities.h"

/**
 * Tests the checkpoint/restart functions with the incompressible N-S solver.
 * First, solve the manufactured solution of incompressible_ns/mms_2d_bdf2.prm
 * from t = 0 to 0.5, checkpointing once at t = 0.3. Then, restart from t = 0.3,
 * finish the computation and compare the errors on velocity and pressure.
 *
 * With @p curved_mesh, the problem is solved on the uniform channel with
 * cylinder mesh instead of the cube, with a mapping of degree 2. The manifolds
 * curving the cells are not saved with the triangulation, and are attached
 * again on restart.
 *
 * With @p use_quads, the channel has one shell around the cylinder and the
 * transfinite region. The support points of the curved cells are computed from
 * the polar manifold of the cylinder and shell and from the transfinite
 * manifold around them, on the fully distributed triangulation.
 *
 * With triangles, the conversion to simplices does not keep the transfinite
 * manifold, and the channel has no shell, to avoid possibly negative jacobians.
 * Only the cylinder boundary is curved, by the polar manifold.
 *
 * With @p periodic, the x_min and x_max boundaries of the cube are periodic,
 * with a manufactured solution which is 1-periodic in x.
 *
 * The restarted simulation checkpoints again at t = 0.4, from the loaded
 * triangulation, and is restarted a second time from there. The manifolds and
 * the periodic faces, which are not saved, must be restored on the loaded
 * triangulation for this second checkpoint to be valid.
 */
template <int dim>
void test_restart(const bool curved_mesh,
                  const bool use_quads,
                  const bool periodic = false)
{
  if (curved_mesh)
    deallog << "Uniform channel with cylinder"
            << (use_quads ? " (quads)" : " (triangles)") << std::endl;
  if (periodic)
    deallog << "Cube with periodic x_min and x_max" << std::endl;

  remove_checkpoint_directories("checkpoint", MPI_COMM_WORLD);

  const std::string parameter_file =
    std::string(SOURCE_DIR) + "/../incompressible_ns/mms_2d_bdf2.prm";

  Parameters::BoundaryConditionsData bc_data;
  read_number_of_boundary_conditions(parameter_file, bc_data);

  // The channel has a fifth boundary, the cylinder
  if (curved_mesh)
    bc_data.n_fluid_bc = 5;

  ParameterHandler     prm;
  ParameterReader<dim> dummy_param(bc_data);
  dummy_param.declare(prm);
  prm.parse_input(parameter_file);

  // Output
  prm.enter_subsection("Output");
  prm.set("write vtu results", "true");
  prm.enter_subsection("skin");
  prm.set("write vtu results", "true");
  prm.set("boundary id", "1");
  prm.leave_subsection();
  /**
   * The checkpoint files will be written in the current test directory
   */
  prm.set("output directory", "./");
  prm.leave_subsection();

  prm.enter_subsection("Manufactured solution");
  prm.set("convergence steps", "1");
  prm.leave_subsection();

  if (curved_mesh)
  {
    // Channel [-2, 2] x [-2, 2] around the cylinder of diameter 1, with the
    // transfinite region, and one shell on quads (shell region radius 0.75)
    // or none on triangles (shell region radius = cylinder radius 0.5)
    prm.enter_subsection("Mesh");
    prm.set("dealii preset mesh", "uniform channel with cylinder");
    prm.set("dealii mesh parameters",
            use_quads ? "2, 2, 2, 2 : 1 : 1 : 0.75 : 1 : 2. : true : true" :
                        "2, 2, 2, 2 : 1 : 1 : 0.5 : 1 : 2. : true : true");
    prm.leave_subsection();

    prm.enter_subsection("Manufactured solution");
    prm.enter_subsection("Space convergence");
    prm.set("use dealii cube mesh", "false");
    prm.leave_subsection();
    prm.leave_subsection();

    prm.enter_subsection("FiniteElements");
    prm.set("use quads", use_quads ? "true" : "false");
    prm.set("mapping degree", "2");
    prm.leave_subsection();

    // Boundary ids of the channel
    prm.enter_subsection("Fluid boundary conditions");
    prm.set("number", "5");
    const std::vector<std::string> names = {
      "inlet", "outlet", "cylinder", "bottom", "top"};
    for (unsigned int i = 0; i < names.size(); ++i)
    {
      prm.enter_subsection("boundary " + std::to_string(i));
      prm.set("id", std::to_string(i));
      prm.set("name", names[i]);
      prm.set("type", "exact_solution");
      prm.leave_subsection();
    }
    // The pinned pressure dof is the closest to the origin, here the center of
    // the cylinder, at the same distance from all the pressure dofs on the
    // cylinder: the pinned one depends on the partition. Enforce a zero mean
    // pressure instead, which is the mean of the exact pressure x + y on the
    // channel.
    prm.set("fix pressure constant", "false");
    prm.set("enforce zero mean pressure", "true");
    prm.leave_subsection();
  }

  if (periodic)
  {
    // Boundaries 0 and 1 are x_min (id 1) and x_max (id 2)
    prm.enter_subsection("Fluid boundary conditions");
    for (const auto &[boundary, periodic_id] :
         {std::pair{"0", "2"}, std::pair{"1", "1"}})
    {
      prm.enter_subsection(std::string("boundary ") + boundary);
      prm.set("type", "periodic");
      prm.set("periodic id", periodic_id);
      prm.set("periodic direction", "x");
      prm.leave_subsection();
    }
    prm.leave_subsection();

    // The solution of mms_2d_periodic.prm, with the time dependence of
    // mms_2d_bdf2.prm. The 2x2 mesh does not resolve it, hence the large
    // errors: only their equality with and without restart is tested.
    prm.enter_subsection("Exact solution");
    prm.enter_subsection("exact velocity");
    prm.set("Function expression",
            "sin(pi*x)*sin(pi*x)*cos(pi*y)*sin(pi*y)*cos(t); "
            "cos(pi*x)*sin(pi*x)*sin(pi*y)*sin(pi*y)/(1 + t^2)");
    prm.leave_subsection();
    prm.enter_subsection("exact pressure");
    prm.set("Function expression", "sin(pi*x)*sin(pi*x)*cos(pi*y)*sin(pi*y)");
    prm.leave_subsection();
    prm.leave_subsection();
  }

  // Checkpoint Restart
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
    NSSolver<dim> problem(param);
    problem.run();
    problem.compute_errors();

    const ErrorHandler &eh =
      problem.get_error_handler(VectorTools::NormType::L2_norm);
    e_u = eh.get_unsteady_errors("u");
    e_p = eh.get_unsteady_errors("p");

    deallog << "Error without restart" << std::endl;
    for (unsigned int i = 0; i < e_u.size(); ++i)
    {
      const auto &eu = e_u[i];
      const auto &ep = e_p[i];
      deallog << "t = " << eu.first << " : e_u = " << eu.second
              << " - e_p = " << ep.second << std::endl;
    }
  }

  // Update the restart parameters, then
  // restart at t = 0.3 and continue to 0.5, checkpointing again at t = 0.4,
  // then compare errors
  const unsigned int time_steps_shift = 3;
  {
    prm.enter_subsection("Checkpoint Restart");
    prm.set("enable checkpoint", "true");
    prm.set("restart", "true");
    prm.set("checkpoint prefix", "checkpoint");
    // Restart from an explicit checkpoint directory, rather than the latest
    prm.set("restart from", "checkpoint_000003.chk");
    prm.set("checkpoint frequency", "4");
    prm.leave_subsection();

    ParameterReader<dim> param(bc_data);
    ParameterHandler     dummy_prm;
    param.declare(dummy_prm);
    param.read(prm);
    NSSolver<dim> problem(param);
    problem.run();
    problem.compute_errors();

    const ErrorHandler &eh =
      problem.get_error_handler(VectorTools::NormType::L2_norm);
    e_u_restart = eh.get_unsteady_errors("u");
    e_p_restart = eh.get_unsteady_errors("p");

    deallog << "Error with restart" << std::endl;
    for (unsigned int i = 0; i < e_u_restart.size(); ++i)
    {
      const auto &eu = e_u_restart[i];
      const auto &ep = e_p_restart[i];
      deallog << "t = " << eu.first << " : e_u = " << eu.second
              << " - e_p = " << ep.second << std::endl;
    }
  }

  // Restart a second time at t = 0.4, from the checkpoint of the restarted
  // simulation, and continue to 0.5
  const unsigned int                     time_steps_shift_2 = 4;
  std::vector<std::pair<double, double>> e_u_restart_2, e_p_restart_2;
  {
    prm.enter_subsection("Checkpoint Restart");
    prm.set("enable checkpoint", "false");
    prm.set("restart from", "checkpoint_000004.chk");
    prm.leave_subsection();

    ParameterReader<dim> param(bc_data);
    ParameterHandler     dummy_prm;
    param.declare(dummy_prm);
    param.read(prm);
    NSSolver<dim> problem(param);
    problem.run();
    problem.compute_errors();

    const ErrorHandler &eh =
      problem.get_error_handler(VectorTools::NormType::L2_norm);
    e_u_restart_2 = eh.get_unsteady_errors("u");
    e_p_restart_2 = eh.get_unsteady_errors("p");

    deallog << "Error with second restart" << std::endl;
    for (unsigned int i = 0; i < e_u_restart_2.size(); ++i)
    {
      const auto &eu = e_u_restart_2[i];
      const auto &ep = e_p_restart_2[i];
      deallog << "t = " << eu.first << " : e_u = " << eu.second
              << " - e_p = " << ep.second << std::endl;
    }
  }

  // Both collections must retain every output before the checkpoint.
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    for (const auto &prefix :
         {std::string("solution"), std::string("solution_skin")})
    {
      std::ifstream input(prefix + "_convergence_step_0.pvd");
      AssertThrow(input.good(), ExcMessage("Missing restart PVD: " + prefix));
      const std::string text{std::istreambuf_iterator<char>(input), {}};
      unsigned int      count = 0;
      for (std::size_t pos = text.find("<DataSet"); pos != std::string::npos;
           pos             = text.find("<DataSet", pos + 1))
        ++count;
      AssertThrow(count == 6,
                  ExcMessage("Restart lost or duplicated PVD history"));
      for (unsigned int i = 0; i < 6; ++i)
        AssertThrow(text.find("_" + Utilities::int_to_string(i, 2) + ".pvtu") !=
                      std::string::npos,
                    ExcMessage("Missing PVD timestep after restart"));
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
  AssertThrow(e_u_restart_2.size() == 6 - time_steps_shift_2,
              ExcMessage("Size mismatch"));
  AssertThrow(e_p_restart_2.size() == 6 - time_steps_shift_2,
              ExcMessage("Size mismatch"));
  for (unsigned int i = 0; i < 6 - time_steps_shift_2; ++i)
  {
    AssertThrow(std::abs(e_u[i + time_steps_shift_2].second -
                         e_u_restart_2[i].second) < 1e-12,
                ExcMessage("Error mismatch after the second restart"));
    AssertThrow(std::abs(e_p[i + time_steps_shift_2].second -
                         e_p_restart_2[i].second) < 1e-12,
                ExcMessage("Error mismatch after the second restart"));
  }
  deallog << "OK" << std::endl;
}

int main(int argc, char *argv[])
{
  try
  {
    Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
    MPILogInitAll                    log;
    test_restart<2>(false, false);
    test_restart<2>(true, false);
    test_restart<2>(true, true);
    test_restart<2>(false, false, true);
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
