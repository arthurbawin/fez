
#include <deal.II/base/quadrature_lib.h>
#include <mpi.h>
#include <utilities.h>

#include <filesystem>
#include <system_error>

template <int dim>
void create_quadrature_rules(
  const Parameters::FiniteElements<dim> &fe_param,
  std::unique_ptr<Quadrature<dim>>      &quadrature,
  std::unique_ptr<Quadrature<dim - 1>>  &face_quadrature,
  std::unique_ptr<Quadrature<dim>>      &error_quadrature,
  std::unique_ptr<Quadrature<dim - 1>>  &error_face_quadrature)
{
  using RuleType =
    typename Parameters::FiniteElements<dim>::QuadratureRule::Type;

  // Rules for quads are hardcoded to n_points_1d = 4 for now.
  if (fe_param.use_quads)
  {
    quadrature            = std::make_unique<QGauss<dim>>(4);
    error_quadrature      = std::make_unique<QGauss<dim>>(4);
    face_quadrature       = std::make_unique<QGauss<dim - 1>>(4);
    error_face_quadrature = std::make_unique<QGauss<dim - 1>>(4);
    return;
  }

  const auto make_simplex_quadrature = [](auto  rule_type,
                                          auto  n_cell,
                                          auto  n_face,
                                          auto &cell_quad,
                                          auto &face_quad) {
    switch (rule_type)
    {
      case RuleType::GaussSimplex:
        cell_quad = std::make_unique<QGaussSimplex<dim>>(n_cell);
        face_quad = std::make_unique<QGaussSimplex<dim - 1>>(n_face);
        break;
      case RuleType::WitherdenVincent:
        cell_quad = std::make_unique<QWitherdenVincentSimplex<dim>>(n_cell);
        face_quad = std::make_unique<QWitherdenVincentSimplex<dim - 1>>(n_face);
        break;
      default:
        AssertThrow(false,
                    ExcMessage("Could not assign a valid quadrature rule!"));
    }
  };

  make_simplex_quadrature(fe_param.rule.type,
                          fe_param.rule.n_pts_1D_simplex_cell_quad,
                          fe_param.rule.n_pts_1D_simplex_face_quad,
                          quadrature,
                          face_quadrature);

  make_simplex_quadrature(fe_param.rule_for_error.type,
                          fe_param.rule_for_error.n_pts_1D_simplex_cell_quad,
                          fe_param.rule_for_error.n_pts_1D_simplex_face_quad,
                          error_quadrature,
                          error_face_quadrature);
}

template void create_quadrature_rules(const Parameters::FiniteElements<3> &,
                                      std::unique_ptr<Quadrature<3>> &,
                                      std::unique_ptr<Quadrature<2>> &,
                                      std::unique_ptr<Quadrature<3>> &,
                                      std::unique_ptr<Quadrature<2>> &);
template void create_quadrature_rules(const Parameters::FiniteElements<2> &,
                                      std::unique_ptr<Quadrature<2>> &,
                                      std::unique_ptr<Quadrature<1>> &,
                                      std::unique_ptr<Quadrature<2>> &,
                                      std::unique_ptr<Quadrature<1>> &);

template <int dim>
void fill_dofs_to_component(const DoFHandler<dim>      &dof_handler,
                            const IndexSet             &locally_relevant_dofs,
                            std::vector<unsigned char> &dofs_to_component)
{
  /**
   * Note that non-local dofs may have been added to locally_relevant_dofs
   * (e.g., to add a mean pressure constraint). Because dofs_to_component is
   * filled by looping over relevant cells, and since these non-local dofs do
   * not belong to ghost cells, dofs_to_component will have the default value at
   * these dofs.
   */
  const unsigned int n_relevant_dofs = locally_relevant_dofs.n_elements();
  dofs_to_component.resize(n_relevant_dofs, static_cast<unsigned char>(-1));
  std::vector<types::global_dof_index> dof_indices;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial())
    {
      dof_indices.resize(cell->get_fe().n_dofs_per_cell());
      cell->get_dof_indices(dof_indices);

      for (unsigned int i = 0; i < dof_indices.size(); ++i)
      {
        const types::global_dof_index dof = dof_indices[i];
        AssertThrow(locally_relevant_dofs.is_element(dof), ExcInternalError());
        dofs_to_component[locally_relevant_dofs.index_within_set(dof)] =
          cell->get_fe().system_to_component_index(i).first;
      }
    }
}

template void fill_dofs_to_component(const DoFHandler<2> &,
                                     const IndexSet &,
                                     std::vector<unsigned char> &);
template void fill_dofs_to_component(const DoFHandler<3> &,
                                     const IndexSet &,
                                     std::vector<unsigned char> &);

void parse_parameter_file(ParameterHandler  &prm,
                          const std::string &parameter_file,
                          const bool         skip_undefined,
                          const bool         assert_mandatory_entries_are_found)
{
  namespace fs = std::filesystem;

  const fs::path file = fs::absolute(parameter_file);
  AssertThrow(fs::is_regular_file(file),
              ExcMessage("Could not find the parameter file " + file.string()));

  // Restore the working directory when leaving this function. The overload
  // with an error code does not throw, as required in a destructor.
  struct WorkingDirectoryRestorer
  {
    const fs::path path = fs::current_path();
    ~WorkingDirectoryRestorer()
    {
      std::error_code error;
      fs::current_path(path, error);
    }
  } restorer;

  fs::current_path(file.parent_path());
  prm.parse_input(file.string(),
                  /*last_line=*/"",
                  skip_undefined,
                  assert_mandatory_entries_are_found);
}

unsigned int read_problem_dimension(const std::string &parameter_file)
{
  ParameterHandler prm;

  // Declare
  prm.enter_subsection("Dimension");
  prm.declare_entry("dimension",
                    "2",
                    Patterns::Integer(2, 3),
                    "Problem dimension (2 or 3)",
                    true);
  prm.leave_subsection();

  // Read only this structure from the file
  // Parse will fail if the "Dimension" block is not specified
  parse_parameter_file(prm,
                       parameter_file,
                       /*skip_undefined=*/true,
                       /*assert_mandatory_entries_are_found=*/true);

  // Parse
  prm.enter_subsection("Dimension");
  unsigned int dim = prm.get_integer("dimension");
  prm.leave_subsection();

  return dim;
}

void read_number_of_boundary_conditions(
  const std::string                  &parameter_file,
  Parameters::BoundaryConditionsData &bc_data)
{
  ParameterHandler prm;

  // Declare all possible boundary conditions.
  // They do not all need to be present in the parameter file.
  prm.enter_subsection("Fluid boundary conditions");
  {
    prm.declare_entry("number",
                      "0",
                      Patterns::Integer(),
                      "Number of boundary conditions for the flow problem "
                      "(Navier-Stokes equations)");
  }
  prm.leave_subsection();

  prm.enter_subsection("Pseudosolid boundary conditions");
  {
    prm.declare_entry("number",
                      "0",
                      Patterns::Integer(),
                      "Number of boundary conditions for the pseudosolid mesh "
                      "movement problem");
  }
  prm.leave_subsection();

  prm.enter_subsection("CahnHilliard boundary conditions");
  {
    prm.declare_entry("number",
                      "0",
                      Patterns::Integer(),
                      "Number of boundary conditions for two-phase flows with "
                      "the Cahn-Hilliard Navier-Stokes model");
  }
  prm.leave_subsection();

  prm.enter_subsection("Heat boundary conditions");
  {
    prm.declare_entry("number",
                      "0",
                      Patterns::Integer(),
                      "Number of boundary conditions for the heat equation");
  }
  prm.leave_subsection();

  prm.enter_subsection("Metric tensor fields");
  {
    prm.declare_entry("number",
                      "0",
                      Patterns::Integer(),
                      "Number of metric tensor fields");
  }
  prm.leave_subsection();

  // Read only these structures from the file
  parse_parameter_file(prm, parameter_file, /*skip_undefined=*/true);

  // Parse
  prm.enter_subsection("Fluid boundary conditions");
  bc_data.n_fluid_bc = prm.get_integer("number");
  prm.leave_subsection();

  prm.enter_subsection("Pseudosolid boundary conditions");
  bc_data.n_pseudosolid_bc = prm.get_integer("number");
  prm.leave_subsection();

  prm.enter_subsection("CahnHilliard boundary conditions");
  bc_data.n_cahn_hilliard_bc = prm.get_integer("number");
  prm.leave_subsection();

  prm.enter_subsection("Heat boundary conditions");
  bc_data.n_heat_bc = prm.get_integer("number");
  prm.leave_subsection();

  prm.enter_subsection("Metric tensor fields");
  bc_data.n_metric_fields = prm.get_integer("number");
  prm.leave_subsection();
}
