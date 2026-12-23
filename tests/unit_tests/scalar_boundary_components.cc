#include <boundary_condition_tools.h>
#include <boundary_conditions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>

#include <cmath>
#include <map>

#include "../tests.h"

/**
 * Check the constraints of a dirichlet_pressure boundary on a Taylor-Hood
 * system. The pressure function is wrapped in a ScalarFunctionFromComponents,
 * which VectorTools::interpolate_boundary_values() evaluates for all the
 * components of the system, before applying the pressure mask: the pressure
 * dofs of the boundary, and only those, must be constrained to the value of
 * the function at their support point.
 */
template <int dim>
void check_dirichlet_pressure()
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria, 0., 1., /*colorize=*/true);
  tria.refine_global(1);

  const FESystem<dim> fe(FE_Q<dim>(2), dim, FE_Q<dim>(1), 1);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingQ1<dim> mapping;

  // Pressure 1 + x + 2y (+ 3z) on x_max (id 1)
  std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> fluid_bc;
  auto &bc = fluid_bc[1];
  bc.id    = 1;
  bc.type  = BoundaryConditions::FluidBCType::dirichlet_pressure;
  ParameterHandler prm;
  bc.p->declare_parameters(prm);
  prm.set("Function expression",
          dim == 2 ? "1 + x + 2*y" : "1 + x + 2*y + 3*z");
  bc.p->parse_parameters(prm);

  AffineConstraints<double> constraints;

  // This calls ScalarFunctionFromComponents
  BoundaryConditions::apply_pressure_boundary_conditions(
    false,
    dim,
    dim + 1,
    dof_handler,
    mapping,
    fluid_bc,
    Functions::ZeroFunction<dim>(dim + 1),
    constraints);
  constraints.close();

  // Check that only pressure dofs were constrained, to the right value
  const IndexSet pressure_dofs = DoFTools::extract_boundary_dofs(
    dof_handler, fe.component_mask(FEValuesExtractors::Scalar(dim)), {1});
  const auto support_points =
    DoFTools::map_dofs_to_support_points(mapping, dof_handler);

  bool values_match = constraints.n_constraints() == pressure_dofs.n_elements();
  for (const auto i : pressure_dofs)
    values_match = values_match &&
                   constraints.is_inhomogeneously_constrained(i) &&
                   std::abs(constraints.get_inhomogeneity(i) -
                            bc.p->value(support_points.at(i))) < 1e-12;

  deallog << dim << "D: " << constraints.n_constraints()
          << " constrained dofs, values match: "
          << (values_match ? "yes" : "no") << std::endl;
}

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  initlog();
  check_dirichlet_pressure<2>();
  check_dirichlet_pressure<3>();
}
