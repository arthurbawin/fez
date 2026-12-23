#include <boundary_condition_tools.h>
#include <boundary_conditions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>

#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../tests.h"

/**
 * Check BoundaryConditions::pressure_is_defined_up_to_a_constant() for several
 * combinations of fluid boundary conditions on the unit square and cube,
 * assuming an incompressible flow.
 *
 * The pressure enters the momentum equation as -p div(v), and the continuity
 * equation and the PSPG term vanish for u = 0 and a constant p. Thus the
 * constant pressure (u = 0, p = 1) is in the nullspace of the Jacobian iff
 *
 *  - it satisfies the homogeneous constraints (periodic, velocity and
 *    pressure constraints, built as in NavierStokesSolver), and
 *  - the vector b_i = integral of div(phi_i), condensed with these
 *    constraints, vanishes for all velocity shape functions phi_i. It
 *    reduces to the integral of phi_i.n over the boundary, which vanishes iff
 *    the normal velocity is constrained wherever phi_i is nonzero.
 *
 * The types imposed by additional fields of the solvers (weak_no_slip with a
 * Lagrange multiplier, body_frame_far_field with the rigid-body velocity) are
 * not covered here.
 */

using BCType     = BoundaryConditions::FluidBCType;
using Components = BoundaryConditions::DirichletComponents;

/**
 * A combination of boundary conditions: a description, the type on each
 * boundary of the colorized hypercube (x_min, x_max, y_min, y_max, z_min,
 * z_max), and the Dirichlet components of input_function and exact_solution
 * (all by default). Periodic boundaries are paired with the opposite boundary.
 */
template <int dim>
struct Case
{
  std::string                    name;
  std::array<BCType, 2 * dim>    types;
  std::array<Components, 2 *dim> components = {};
};

template <int dim>
void check_case(const Case<dim> &c)
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria, 0., 1., /*colorize=*/true);
  tria.refine_global(dim == 2 ? 2 : 1);

  // Taylor-Hood elements
  const FESystem<dim> fe(FE_Q<dim>(2), dim, FE_Q<dim>(1), 1);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingQ1<dim>             mapping;
  const unsigned int               n_components = dim + 1;
  const FEValuesExtractors::Vector velocity(0);
  const FEValuesExtractors::Scalar pressure(dim);

  std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> fluid_bc;
  for (unsigned int id = 0; id < 2 * dim; ++id)
  {
    fluid_bc[id].id                   = id;
    fluid_bc[id].type                 = c.types[id];
    fluid_bc[id].dirichlet_components = c.components[id];

    // Periodic faces
    if (c.types[id] == BCType::periodic)
    {
      fluid_bc[id].periodic_id        = id ^ 1;
      fluid_bc[id].periodic_direction = id / 2;
    }
  }

  // Homogeneous constraints, in the order of
  // NavierStokesSolver::create_base_constraints()
  const IndexSet            all_dofs = complete_index_set(dof_handler.n_dofs());
  AffineConstraints<double> constraints;
  constraints.reinit(all_dofs, all_dofs);
  BoundaryConditions::apply_periodic_boundary_conditions(
    dof_handler,
    BoundaryConditions::get_periodic_boundary_pairs(fluid_bc),
    constraints);
  const Functions::ZeroFunction<dim> zero_solution(n_components);
  const Functions::ZeroFunction<dim> zero_velocity(dim);
  BoundaryConditions::apply_velocity_boundary_conditions(true,
                                                         0,
                                                         n_components,
                                                         dof_handler,
                                                         mapping,
                                                         fluid_bc,
                                                         zero_solution,
                                                         zero_velocity,
                                                         constraints);
  BoundaryConditions::apply_pressure_boundary_conditions(true,
                                                         dim,
                                                         n_components,
                                                         dof_handler,
                                                         mapping,
                                                         fluid_bc,
                                                         zero_solution,
                                                         constraints);
  constraints.close();

  // The constant pressure satisfies the constraints if distributing them
  // leaves it unchanged
  const IndexSet pressure_dofs =
    DoFTools::extract_dofs(dof_handler, fe.component_mask(pressure));
  Vector<double> constant_pressure(dof_handler.n_dofs());
  for (const auto i : pressure_dofs)
    constant_pressure[i] = 1.;
  Vector<double> distributed = constant_pressure;
  constraints.distribute(distributed);
  distributed -= constant_pressure;
  const bool admissible = distributed.linfty_norm() < 1e-12;

  // Condensed b_i = integral of div(phi_i)
  const QGauss<dim>                    quadrature(3);
  FEValues<dim>                        fe_values(mapping,
                          fe,
                          quadrature,
                          update_gradients | update_JxW_values);
  Vector<double>                       b(dof_handler.n_dofs());
  Vector<double>                       cell_b(fe.n_dofs_per_cell());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
  {
    fe_values.reinit(cell);
    cell_b = 0.;
    for (const unsigned int q : fe_values.quadrature_point_indices())
      for (const unsigned int i : fe_values.dof_indices())
        cell_b(i) += fe_values[velocity].divergence(i, q) * fe_values.JxW(q);
    cell->get_dof_indices(dof_indices);
    constraints.distribute_local_to_global(cell_b, dof_indices, b);
  }
  const bool in_kernel = b.linfty_norm() < 1e-12;

  const bool discrete_nullspace = admissible && in_kernel;
  const bool predicted_nullspace =
    BoundaryConditions::pressure_is_defined_up_to_a_constant(fluid_bc);

  const auto yes_no = [](const bool value) { return value ? "yes" : "no"; };
  deallog << dim << "D " << c.name << ": constant pressure admissible "
          << yes_no(admissible) << ", in kernel " << yes_no(in_kernel)
          << ", nullspace " << yes_no(discrete_nullspace) << ", predicted "
          << yes_no(predicted_nullspace) << std::endl;
  AssertThrow(discrete_nullspace == predicted_nullspace,
              ExcMessage("pressure_is_defined_up_to_a_constant() does not "
                         "match the discrete system for " +
                         c.name));
}

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  deal_II_exceptions::disable_abort_on_exception();
  initlog();

  // Boundaries: x_min, x_max, y_min, y_max
  const std::vector<Case<2>> cases_2d = {
    {"no_slip everywhere",
     {BCType::no_slip, BCType::no_slip, BCType::no_slip, BCType::no_slip}},
    {"slip everywhere",
     {BCType::slip, BCType::slip, BCType::slip, BCType::slip}},
    {"exact_solution in x, exact_normal_tangential in y",
     {BCType::exact_solution,
      BCType::exact_solution,
      BCType::exact_normal_tangential,
      BCType::exact_normal_tangential}},
    {"input_function, exact_solution, no_slip, slip",
     {BCType::input_function,
      BCType::exact_solution,
      BCType::no_slip,
      BCType::slip}},
    {"channel with outflow",
     {BCType::input_function, BCType::outflow, BCType::no_slip, BCType::slip}},
    {"channel with no_tangential_flow",
     {BCType::input_function,
      BCType::no_tangential_flow,
      BCType::no_slip,
      BCType::no_slip}},
    {"channel with no_tangential_flow_with_weak_pressure",
     {BCType::input_function,
      BCType::no_tangential_flow_with_weak_pressure,
      BCType::no_slip,
      BCType::no_slip}},
    {"channel with weak_pressure",
     {BCType::input_function,
      BCType::weak_pressure,
      BCType::no_slip,
      BCType::no_slip}},
    {"channel with exact_neumann",
     {BCType::exact_solution,
      BCType::exact_neumann,
      BCType::exact_solution,
      BCType::exact_solution}},
    {"channel with dirichlet_pressure",
     {BCType::no_slip,
      BCType::dirichlet_pressure,
      BCType::no_slip,
      BCType::no_slip}},
    {"periodic in x, no_slip and slip in y",
     {BCType::periodic, BCType::periodic, BCType::no_slip, BCType::slip}},
    {"periodic in x, no_slip and outflow in y",
     {BCType::periodic, BCType::periodic, BCType::no_slip, BCType::outflow}},
    {"periodic in x and y",
     {BCType::periodic, BCType::periodic, BCType::periodic, BCType::periodic}},
    {"channel with normal input_function",
     {BCType::input_function,
      BCType::input_function,
      BCType::no_slip,
      BCType::no_slip},
     {Components::all, Components::normal, Components::all, Components::all}},
    {"channel with tangential input_function",
     {BCType::input_function,
      BCType::input_function,
      BCType::no_slip,
      BCType::no_slip},
     {Components::all,
      Components::tangential,
      Components::all,
      Components::all}},
    {"channel with none input_function",
     {BCType::input_function,
      BCType::input_function,
      BCType::no_slip,
      BCType::no_slip},
     {Components::all, Components::none, Components::all, Components::all}},
    {"normal exact_solution everywhere",
     {BCType::exact_solution,
      BCType::exact_solution,
      BCType::exact_solution,
      BCType::exact_solution},
     {Components::normal,
      Components::normal,
      Components::normal,
      Components::normal}}};
  for (const auto &c : cases_2d)
    check_case(c);

  // Boundaries: x_min, x_max, y_min, y_max, z_min, z_max
  const std::vector<Case<3>> cases_3d = {
    {"no_slip everywhere",
     {BCType::no_slip,
      BCType::no_slip,
      BCType::no_slip,
      BCType::no_slip,
      BCType::no_slip,
      BCType::no_slip}},
    {"slip everywhere",
     {BCType::slip,
      BCType::slip,
      BCType::slip,
      BCType::slip,
      BCType::slip,
      BCType::slip}},
    {"channel with outflow",
     {BCType::input_function,
      BCType::outflow,
      BCType::no_slip,
      BCType::no_slip,
      BCType::slip,
      BCType::slip}},
    {"periodic in x, slip in y, no_slip in z",
     {BCType::periodic,
      BCType::periodic,
      BCType::slip,
      BCType::slip,
      BCType::no_slip,
      BCType::no_slip}},
    {"periodic in x and y, no_slip and no_tangential_flow in z",
     {BCType::periodic,
      BCType::periodic,
      BCType::periodic,
      BCType::periodic,
      BCType::no_slip,
      BCType::no_tangential_flow}},
    {"periodic in x, y and z",
     {BCType::periodic,
      BCType::periodic,
      BCType::periodic,
      BCType::periodic,
      BCType::periodic,
      BCType::periodic}},
    {"channel with tangential input_function",
     {BCType::input_function,
      BCType::input_function,
      BCType::no_slip,
      BCType::no_slip,
      BCType::slip,
      BCType::slip},
     {Components::all,
      Components::tangential,
      Components::all,
      Components::all,
      Components::all,
      Components::all}}};
  for (const auto &c : cases_3d)
    check_case(c);

  return 0;
}
