
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "error_estimation/patches.h"
#include "mesh.h"
#include "parameter_reader.h"
#include "types.h"

/**
 * This tests that the patches of dof support points, used for least-squares
 * recovery of more accurate solution, are identical in sequential and parallel.
 *
 * Create a uniform rectangle 2D mesh, then check that the patches containing
 * the dofs from the first N layers of mesh cells are identical across a
 * different number of mesh partitions.
 *
 * For this particular mesh and with simplices, the partitioning with 9 ranks is
 * particularly pathological, but the build_patches() function should work
 * nonetheless.
 */

template <int dim>
class ScalarField : public Function<dim>
{
public:
  ScalarField()
    : Function<dim>(1)
  {}

  virtual double value(const Point<dim>  &p,
                       const unsigned int component = 0) const override
  {
    if constexpr (dim == 2)
      return sin(M_PI * p[0]) * cos(M_PI * p[1]);
    else
      return sin(M_PI * p[0]) * cos(M_PI * p[1]) * sin(M_PI * p[2]);
  }
};

template <int dim>
void test_patches(const unsigned int field_polynomial_degree,
                  const unsigned int n_layers)
{
  MPI_Comm mpi_communicator(MPI_COMM_WORLD);

  MappingFE<dim> mapping(FE_SimplexP<dim>(1));
  FESystem<dim>  fe(FE_SimplexP<dim>(field_polynomial_degree), 1);

  // Create dummy parameters to mesh a rectangle with deal.II's routines
  Parameters::BoundaryConditionsData dummy_bc;
  ParameterHandler                   prm;
  ParameterReader<dim>               param(dummy_bc);
  param.declare(prm);
  param.read(prm);

  auto &mesh_param               = param.mesh;
  mesh_param.deal_ii_preset_mesh = "rectangle";
  mesh_param.deal_ii_mesh_param  = "8, 8 : 0., 0. : 1., 1. : true";
  mesh_param.refinement_level    = 1;

  parallel::fullydistributed::Triangulation<dim> triangulation(
    mpi_communicator);
  MeshTools::read_mesh(triangulation, param);
  DoFHandler<dim> dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  // Initialize solution vectors
  IndexSet locally_owned_dofs = dof_handler.locally_owned_dofs();
  IndexSet locally_relevant_dofs =
    DoFTools::extract_locally_relevant_dofs(dof_handler);
  LA::ParVectorType solution, local_solution;
  solution.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
  local_solution.reinit(locally_owned_dofs, mpi_communicator);
  VectorTools::interpolate(mapping,
                           dof_handler,
                           ScalarField<dim>(),
                           local_solution);
  solution = local_solution;

  // Create and print the patches.
  ErrorEstimation::PatchHandler patch_handler(triangulation,
                                              mapping,
                                              dof_handler,
                                              solution,
                                              field_polynomial_degree,
                                              fe.component_mask(
                                                FEValuesExtractors::Scalar(0)));

  const bool enforce_full_rank_least_squares_matrices = false;
  patch_handler.build_patches(enforce_full_rank_least_squares_matrices,
                              n_layers);

  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    deallog << "Patches for solution of degree " << field_polynomial_degree
            << " and " << n_layers << " cell layers" << std::endl;
  patch_handler.write_support_points_patch(".",
                                           solution,
                                           deallog.get_file_stream());
}

int main(int argc, char *argv[])
{
  try
  {
    initlog();
    Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    // Test for linear and quadratic solution, for up to 3 layers of mesh cells.
    const unsigned int max_solution_degree  = 2;
    const unsigned int max_number_of_layers = 3;

    for (unsigned int d = 1; d <= max_solution_degree; ++d)
      for (unsigned int l = 1; l <= max_number_of_layers; ++l)
        test_patches<2>(d, l);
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
