#include <monolithic_fsi_solver.h>
#include <reaction_coupling_fsi_solver.h>
#include <parameter_reader.h>
#include <utilities.h>

// Keep the direct LM residual available for the reaction coupling regression.
template <int dim>
class ReferenceFSISolver : public FSISolver<dim>
{
public:
  explicit ReferenceFSISolver(const ParameterReader<dim> &param)
    : FSISolver<dim>(param)
  {
    AssertThrow(param.linear_solver.at(this->solver_type).method ==
                  Parameters::LinearSolver::Method::direct_mumps,
                ExcMessage("The FSI reference requires direct_mumps."));
    using Coupling = typename Parameters::FSI<dim>::CouplingStrategy;
    AssertThrow(!param.fsi.enable_coupling || param.fsi.zero_mass_model ||
                  param.fsi.coupling ==
                    Coupling::local_position_master_to_lambda_accumulators,
                ExcMessage("The dynamic LM reference requires coupling 3."));
  }

private:
  void solve_linear_system() override
  {
    FSISolver<dim>::solve_linear_system();
    const auto &linear = this->param.linear_solver.at(this->solver_type);
    if (linear.verbosity == Parameters::Verbosity::verbose)
    {
      // Remove the prolongated entries before checking the algebraic solve.
      LA::ParVectorType delta(this->newton_update), residual(delta);
      this->zero_constraints.set_zero(delta);
      const double error =
        this->system_matrix.residual(residual, delta, this->system_rhs);
      this->pcout << "MUMPS ||J delta - b|| = " << error << std::endl;
    }
  }
};

template <int dim>
void run_fsi(const ParameterReader<dim> &param, const bool legacy)
{
  if (!legacy && param.fsi.enable_coupling)
  {
    ReactionCouplingFSISolver<dim> problem(param);
    problem.run();
    return;
  }

  ReferenceFSISolver<dim> problem(param);
  if (param.mms_param.enable)
    problem.template run_convergence_loop<dim>();
  else
    problem.run();
}

int main(int argc, char *argv[])
{
  try
  {
    using namespace dealii;

    Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
    ConditionalOStream               pcout(
      std::cout, (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0));

    if (argc < 2)
    {
      std::cerr << "Usage: " << argv[0] << " <parameter_file>" << std::endl;
      return 1;
    }

    const std::string parameter_file = argv[1];

    pcout << "Number of MPI processes: "
          << Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) << std::endl;

    const unsigned int dim = read_problem_dimension(parameter_file);
    Parameters::BoundaryConditionsData bc_data;
    read_number_of_boundary_conditions(parameter_file, bc_data);

    PetscBool legacy = PETSC_FALSE;
    AssertThrow(PetscOptionsGetBool(nullptr, nullptr, "-fsi_legacy_lm",
                                    &legacy, nullptr) == 0,
                ExcMessage("Cannot read -fsi_legacy_lm."));

    if (dim == 2)
    {
      ParameterHandler   prm;
      ParameterReader<2> param(bc_data);
      param.fsi.legacy_initial_velocity = legacy;
      param.declare(prm);

      prm.parse_input(parameter_file);
      param.read(prm);

      run_fsi(param, legacy);
    }
    else if (dim == 3)
    {
      ParameterHandler   prm;
      ParameterReader<3> param(bc_data);
      param.fsi.legacy_initial_velocity = legacy;
      param.declare(prm);

      prm.parse_input(parameter_file);
      param.read(prm);

      run_fsi(param, legacy);
    }
    else
    {
      throw std::runtime_error("Can only run solver for dim = 2 or 3.");
    }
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
