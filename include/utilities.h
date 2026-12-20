#ifndef UTILITIES_H
#define UTILITIES_H

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/utilities.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/hp/fe_values.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>
#include <parameters.h>
#include <types.h>

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

using namespace dealii;

/**
 * Error message for functions requiring deal.II installed with p4est.
 */
DeclExceptionMsg(
  ExcDealiiNeedsP4EST,
  "You are attempting to use functionality that is only available if deal.II "
  "was configured with p4est, but it was not."
  "\n\n"
  "You will have to ensure that your system has a usable p4est "
  "installation and re-install deal.II, making sure that cmake finds the p4est "
  "installation. You can check this by looking at the summary printed at the "
  "end of the cmake output."
  "\n\n"
  "You will then have to re-compile fez with the updated deal.II "
  "installation.");

template <int dim>
struct PointComparator
{
  bool operator()(const Point<dim> &a, const Point<dim> &b) const
  {
    for (unsigned int d = 0; d < dim; ++d)
    {
      if (a[d] < b[d])
        return true;
      if (a[d] > b[d])
        return false;
    }
    return false;
  }
};

template <int dim>
struct PointEdgeComparator
{
  bool operator()(const std::pair<Point<dim>, Point<dim>> &a,
                  const std::pair<Point<dim>, Point<dim>> &b) const
  {
    PointComparator<dim> comp;
    if (comp(a.first, b.first))
      return true;
    if (comp(b.first, a.first))
      return false;
    return comp(a.second, b.second);
  }
};

template <int dim>
struct PointEdgeCoordComparator
{
  const std::vector<Point<dim>> &vertices;

  PointEdgeCoordComparator(const std::vector<Point<dim>> &vertices)
    : vertices(vertices)
  {}

  bool operator()(
    const std::pair<types::global_vertex_index, types::global_vertex_index> &a,
    const std::pair<types::global_vertex_index, types::global_vertex_index> &b)
    const
  {
    const PointComparator<dim> comp;

    const Point<dim> &a0 = vertices[a.first];
    const Point<dim> &a1 = vertices[a.second];
    const Point<dim> &b0 = vertices[b.first];
    const Point<dim> &b1 = vertices[b.second];

    if (comp(a0, b0))
      return true;
    if (comp(b0, a0))
      return false;

    return comp(a1, b1);
  }
};

template <int dim>
struct PointEdgeEquality
{
  bool operator()(const std::pair<Point<dim>, Point<dim>> &a,
                  const std::pair<Point<dim>, Point<dim>> &b) const
  {
    PointEdgeComparator<dim> comp;
    return !comp(a, b) && !comp(b, a);
  }
};

template <int dim, typename PairType>
struct PointMetricComparator
{
  bool operator()(const PairType &a, const PairType &b) const
  {
    return PointComparator<dim>()(a.first, b.first);
  }
};

template <int dim>
struct PointEquality
{
  bool operator()(const Point<dim> &a, const Point<dim> &b) const
  {
    return a.distance(b) < 1e-14;
  }
};

/**
 * Perform a dry run to read the run-time problem dimension set in the
 * "Dimension" block of the given parameter file.
 */
inline unsigned int read_problem_dimension(const std::string &parameter_file)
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
  prm.parse_input(parameter_file,
                  /*last_line=*/"",
                  /*skip_undefined=*/true,
                  /*assert_mandatory_entries_are_found=*/true);

  // Parse
  prm.enter_subsection("Dimension");
  unsigned int dim = prm.get_integer("dimension");
  prm.leave_subsection();

  return dim;
}

/**
 * Perform a dry run to read the number of boundary conditions of each type.
 */
inline void
read_number_of_boundary_conditions(const std::string &parameter_file,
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
  prm.parse_input(parameter_file, /*last_line=*/"", /*skip_undefined=*/true);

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

template <int dim>
inline Tensor<1, dim> parse_rank_1_tensor(const std::string &values,
                                          const std::string &delimiter = ",")
{
  const std::vector<double> parsed = Utilities::string_to_double(
    Utilities::split_string_list(values, delimiter));

  AssertThrow(parsed.size() == dim,
              ExcMessage("Could not read rank-1 tensor from input " + values));

  Tensor<1, dim> res;
  for (unsigned int d = 0; d < dim; ++d)
    res[d] = parsed[d];
  return res;
}

/**
 * Create quadrature rules according to the information in fe_param.
 */
template <int dim>
void create_quadrature_rules(
  const Parameters::FiniteElements<dim> &fe_param,
  std::unique_ptr<Quadrature<dim>>      &quadrature,
  std::unique_ptr<Quadrature<dim - 1>>  &face_quadrature,
  std::unique_ptr<Quadrature<dim>>      &error_quadrature,
  std::unique_ptr<Quadrature<dim - 1>>  &error_face_quadrature);

/**
 *
 */
inline std::pair<double, double>
compute_relative_error(const double A,
                       const double B,
                       const double tol_to_ignore = 1e-14)
{
  AssertThrow(
    std::isfinite(A) && std::isfinite(B),
    ExcMessage(
      "Taking relative error of values which are not finite or numbers."));

  const double abs_err = std::abs(B - A);

  // If both values are small enough, return 0 as relative error
  if (std::abs(A) < tol_to_ignore && std::abs(B) < tol_to_ignore)
    return std::make_pair(abs_err, 0.);

  const double rel_err = abs_err / std::max({std::abs(A), DBL_EPSILON});
  return std::make_pair(abs_err, rel_err);
}

/**
 * Compute the mean value of the given function f on the mesh, with a Gauss
 * quadrature of @p n_q_points per direction (or its simplex counterpart)
 * matching the reference cell of the finite element.
 */
template <int dim>
double compute_global_mean_value(const Function<dim>   &f,
                                 const unsigned int     component,
                                 const DoFHandler<dim> &dof_handler,
                                 const Mapping<dim>    &mapping,
                                 const unsigned int     n_q_points = 4)
{
  double I_local = 0., vol_local = 0.;
  // Get quadrature rule from the reference cell
#if defined(REFERENCE_CELL_WITH_TEMPLATE_PARAMETER)
  const Quadrature<dim> quadrature =
    dof_handler.get_fe().reference_cell().get_gauss_type_quadrature(n_q_points);
#else
  const Quadrature<dim> quadrature =
    dof_handler.get_fe()
      .reference_cell()
      .template get_gauss_type_quadrature<dim>(n_q_points);
#endif
  FEValues<dim> fe_values(mapping,
                          dof_handler.get_fe(),
                          quadrature,
                          update_quadrature_points | update_JxW_values);

  for (auto cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
    {
      fe_values.reinit(cell);
      for (unsigned int q = 0; q < quadrature.size(); ++q)
      {
        const Point<dim> &p = fe_values.quadrature_point(q);
        I_local += f.value(p, component) * fe_values.JxW(q);
        vol_local += fe_values.JxW(q);
      }
    }

  // Reduce across all processes
  const double I_global =
    Utilities::MPI::sum(I_local, dof_handler.get_mpi_communicator());
  const double vol_global =
    Utilities::MPI::sum(vol_local, dof_handler.get_mpi_communicator());

  return I_global / vol_global;
}

/**
 * A wrapper to subtract the mean pressure from a given function,
 * typically the exact solution.
 */
template <int dim>
class PressureMeanSubtractedFunction : public Function<dim>
{
public:
  PressureMeanSubtractedFunction(const Function<dim> &base_function,
                                 const double         mean_pressure,
                                 const unsigned int   p_lower)
    : Function<dim>(base_function.n_components)
    , base(base_function)
    , mean_pressure(mean_pressure)
    , p_lower(p_lower)
  {}

  virtual double value(const Point<dim>  &p,
                       const unsigned int component = 0) const override
  {
    if (component == p_lower)
      return base.value(p, component) - mean_pressure;
    else
      return base.value(p, component);
  }

  virtual Tensor<1, dim>
  gradient(const Point<dim> &p, const unsigned int component = 0) const override
  {
    return base.gradient(p, component);
  }

private:
  const Function<dim> &base;
  const double         mean_pressure;
  const unsigned int   p_lower;
};

/**
 * Compute the measure (surface or length) of a given boundary.
 */
template <int dim>
double compute_boundary_volume(const DoFHandler<dim>     &dof_handler,
                               const Mapping<dim>        &mapping,
                               const Quadrature<dim - 1> &face_quadrature,
                               const types::boundary_id   boundary_id)
{
  double I = 0.;

  FEFaceValues<dim> fe_face_values(mapping,
                                   dof_handler.get_fe(),
                                   face_quadrature,
                                   update_JxW_values);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      for (unsigned int f = 0; f < cell->n_faces(); ++f)
        if (cell->face(f)->at_boundary() &&
            cell->face(f)->boundary_id() == boundary_id)
        {
          fe_face_values.reinit(cell, f);
          for (unsigned int q = 0; q < face_quadrature.size(); ++q)
            I += fe_face_values.JxW(q);
        }
  return Utilities::MPI::sum(I, dof_handler.get_mpi_communicator());
}

/**
 * Same as above but in a hp context
 */
template <int dim>
double compute_boundary_volume(const DoFHandler<dim>            &dof_handler,
                               const hp::MappingCollection<dim> &mapping,
                               const hp::QCollection<dim - 1> &face_quadrature,
                               const types::boundary_id        boundary_id)
{
  double I = 0.;

  hp::FEFaceValues<dim> hp_fe_face_values(mapping,
                                          dof_handler.get_fe_collection(),
                                          face_quadrature,
                                          update_JxW_values);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      for (unsigned int f = 0; f < cell->n_faces(); ++f)
        if (cell->face(f)->at_boundary() &&
            cell->face(f)->boundary_id() == boundary_id)
        {
          const unsigned int fe_index = cell->active_fe_index();
          hp_fe_face_values.reinit(cell, f);
          const FEFaceValues<dim> &fe_face_values =
            hp_fe_face_values.get_present_fe_values();
          for (unsigned int q = 0; q < face_quadrature[fe_index].size(); ++q)
            I += fe_face_values.JxW(q);
        }
  return Utilities::MPI::sum(I, dof_handler.get_mpi_communicator());
}

/**
 * Call @p function on the root process of @p comm only, e.g., to write a file,
 * then throw on all processes the exception it threw, if any, after @p context.
 * If only the root process threw, the other processes would wait for it
 * indefinitely at their next collective operation. The other processes also
 * wait for @p function to return, e.g., before reading the written file.
 */
template <typename Function>
void call_on_root_and_share_errors(const MPI_Comm     comm,
                                   const Function    &function,
                                   const std::string &context)
{
  std::string error_on_root;
  if (Utilities::MPI::this_mpi_process(comm) == 0)
    try
    {
      function();
    }
    catch (const std::exception &exc)
    {
      error_on_root = exc.what();
      if (error_on_root.empty())
        error_on_root = "Unknown error";
    }

  error_on_root = Utilities::MPI::broadcast(comm, error_on_root, 0);
  AssertThrow(error_on_root.empty(),
              ExcMessage(context + " failed on the root process:\n" +
                         error_on_root));
}

/**
 * Fill the vector dofs_to_component, which contains for each relevant dof its
 * component index, similarly to what is done in
 * DoFTools::internal::get_component_association.
 */
template <int dim>
void fill_dofs_to_component(const DoFHandler<dim>      &dof_handler,
                            const IndexSet             &locally_relevant_dofs,
                            std::vector<unsigned char> &dofs_to_component);

/**
 * Return iterators to the entries of the locally owned row @p dof_index of
 * @p matrix.
 */
inline std::vector<LA::ConstMatrixIterator>
get_matrix_rows(const LA::ParMatrixType      &matrix,
                const types::global_dof_index dof_index)
{
  std::vector<LA::ConstMatrixIterator> row_entries;

  // Create the end iterator of the row once: with PETSc, end(row) queries the
  // length of the following rows and copies the next nonempty one, so that
  // creating it at each entry costs the length of the row times the length of
  // the next one, which is large for long rows (e.g. rows into which many
  // constrained dofs are condensed).
  const auto end = matrix.end(dof_index);
  for (auto it = matrix.begin(dof_index); it != end; ++it)
    // If row is empty, iterator is equal to end
    row_entries.push_back(it);
  return row_entries;
}

/**
 * Add the constraint dof_index + coupling_coefficient * coupled_entry = 0
 * to the given matrix, where dof_index is coupled to a single other entry.
 * This only accounts for the matrix modification of the row associated to
 * dof_index, thus RHS(dof_index) should also be set to zero.
 */
inline void
constrain_matrix_row(LA::ParMatrixType                          &matrix,
                     const types::global_dof_index               dof_index,
                     const std::vector<LA::ConstMatrixIterator> &row_indices,
                     const types::global_dof_index               coupled_entry,
                     const double coupling_coefficient)
{
  // Set all column entries (i,j) to zero
  for (const auto &it : row_indices)
    matrix.set(dof_index, it->column(), 0.0);

  // Set (i,i) to 1
  matrix.set(dof_index, dof_index, 1.);

  // Set relevant (i,j) to prescribed coefficient
  matrix.set(dof_index, coupled_entry, coupling_coefficient);
}

/**
 * Same as above, but here dof_index is coupled to a vector of entries. The
 * coupling coefficients are multiplied by coupling_multiplier.
 *
 * FIXME, maybe
 * Important : it is assumed here that the coupling coefficients are given
 * to represent as in deal.II the affine constraint :
 *
 * dof_index = coupling_multiplier *
 *             sum_i coupling_coefficients_i * coupled_entry_i,
 *
 * and not
 *
 * dof_index + coupling_multiplier *
 *             sum_i coupling_coefficients_i * coupled_entry_i = 0.
 *
 * Thus, the entry (i,j) receives -coupling_coefficients_i, contrary to the
 * function above.
 */
inline void constrain_matrix_row(
  LA::ParMatrixType                          &matrix,
  const types::global_dof_index               dof_index,
  const std::vector<LA::ConstMatrixIterator> &row_indices,
  const std::vector<std::pair<types::global_dof_index, double>>
              &coupling_coefficients,
  const double coupling_multiplier = 1.)
{
  // Set all column entries (i,j) to zero
  for (const auto &it : row_indices)
    matrix.set(dof_index, it->column(), 0.0);

  // Set (i,i) to 1
  matrix.set(dof_index, dof_index, 1.);

  // Set relevant (i,j) to prescribed coefficients
  for (const auto &[coupled_entry, coeff] : coupling_coefficients)
    matrix.set(dof_index, coupled_entry, -coupling_multiplier * coeff);
}

/**
 * Compute the divided difference associated with the vectors @p times and
 * @p values. The base template is deleted, and one must call one of the
 * specializations below.
 */
template <int order>
double divided_difference(const std::vector<double> &times,
                          const std::vector<double> &values) = delete;

/**
 * Compute the divided difference of order 2 associated with the vectors
 * @p times and @p values.
 */
template <>
inline double divided_difference<2>(const std::vector<double> &times,
                                    const std::vector<double> &values)
{
  AssertDimension(times.size(), 3);
  AssertDimension(values.size(), 3);
  const double d01 = (values[1] - values[0]) / (times[1] - times[0]);
  const double d12 = (values[2] - values[1]) / (times[2] - times[1]);

  return (d12 - d01) / (times[2] - times[0]);
}

/**
 * Compute the divided difference of order 3 associated with the vectors
 * @p times and @p values.
 */
template <>
inline double divided_difference<3>(const std::vector<double> &times,
                                    const std::vector<double> &values)
{
  AssertDimension(times.size(), 4);
  AssertDimension(values.size(), 4);
  const double d01 = (values[1] - values[0]) / (times[1] - times[0]);
  const double d12 = (values[2] - values[1]) / (times[2] - times[1]);
  const double d23 = (values[3] - values[2]) / (times[3] - times[2]);

  const double d012 = (d12 - d01) / (times[2] - times[0]);
  const double d123 = (d23 - d12) / (times[3] - times[1]);

  return (d123 - d012) / (times[3] - times[0]);
}

/**
 * Compute the divided difference of order 4 associated with the vectors
 * @p times and @p values.
 */
template <>
inline double divided_difference<4>(const std::vector<double> &times,
                                    const std::vector<double> &values)
{
  AssertDimension(times.size(), 5);
  AssertDimension(values.size(), 5);
  const double d01 = (values[1] - values[0]) / (times[1] - times[0]);
  const double d12 = (values[2] - values[1]) / (times[2] - times[1]);
  const double d23 = (values[3] - values[2]) / (times[3] - times[2]);
  const double d34 = (values[4] - values[3]) / (times[4] - times[3]);

  const double d012 = (d12 - d01) / (times[2] - times[0]);
  const double d123 = (d23 - d12) / (times[3] - times[1]);
  const double d234 = (d34 - d23) / (times[4] - times[2]);

  const double d0123 = (d123 - d012) / (times[3] - times[0]);
  const double d1234 = (d234 - d123) / (times[4] - times[1]);

  return (d1234 - d0123) / (times[4] - times[0]);
}

/**
 * Compute the Q-criterion from the given @p velocity_gradient.
 * The Q-criterion is defined as the second invariant of grad(u),
 * which also writes
 *
 *  Q = 0.5 * (||\Omega||^2 - ||D||^2),
 *
 * where \Omega and D are the anti-symmetric and symmetric parts of grad(u),
 * respectively, and ||.|| is the Frobenius norm.
 *
 * This function is a template over DoubleArrayType, which should be indexable
 * with two indices, to accomodate both Tensor<2, dim> as well as
 * std::vector<Vector<double>>, the latter being the input data for the classes
 * derived from DataPostprocessor.
 *
 * @p u_lower should be 0 if velocity_gradient is a Tensor<2, dim>, and should
 * be the first velocity component if it is a std::vector<Vector<double>>.
 */
template <int dim, typename DoubleArrayType>
inline double compute_q_criterion(const DoubleArrayType &velocity_gradient,
                                  const unsigned int     u_lower = 0)
{
  if constexpr (running_in_debug_mode())
  {
    // Some checks
    if constexpr (std::is_same_v<DoubleArrayType, Tensor<2, dim>>)
      Assert(u_lower == 0,
             ExcMessage(
               "u_lower must be 0 if the input gradient is a Tensor<2, dim>"));
    else if constexpr (std::is_same_v<DoubleArrayType,
                                      std::vector<Vector<double>>>)
      Assert(
        u_lower + dim < velocity_gradient.size(),
        ExcMessage(
          "u_lower + dim exceeds the size of the given velocity gradient"));
  }

  double norm_sym_squared     = 0;
  double norm_antisym_squared = 0;

  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
    {
      const double sym_ij = 0.5 * (velocity_gradient[u_lower + i][j] +
                                   velocity_gradient[u_lower + j][i]);

      const double antisym_ij = 0.5 * (velocity_gradient[u_lower + i][j] -
                                       velocity_gradient[u_lower + j][i]);

      norm_sym_squared += sym_ij * sym_ij;
      norm_antisym_squared += antisym_ij * antisym_ij;
    }

  return 0.5 * (norm_antisym_squared - norm_sym_squared);
}

/**
 * Check that the mesh described by @p moving_mapping is valid, that is, that
 * the Jacobian determinant of the mapping is positive at the points of
 * @p quadrature, on all locally owned cells of @p triangulation. Only the provided
 * quadrature points are checked, so the mesh cells can of course be invalid at
 * other points.
 *
 * This function is intended for a MappingFEField whose Euler vector is (part
 * of) the solution, to detect intermediary solutions (e.g., in the nonlinear
 * solver) that tangle the mesh.
 *
 * @note Only the Jacobians are requested from the mapping: requesting the JxW values
 * triggers an assertion in debug on distorted cells, which is exactly what this
 * function reports instead.
 *
 * @note The determinant must exceed the threshold of that assertion,
 * 1e-12 * (h / sqrt(dim))^dim with h the diameter of the cell on the
 * triangulation, rather than zero. A mesh accepted by this function can thus
 * be assembled on in debug mode without triggering the assertion.
 */
template <int dim>
bool mesh_is_valid(const Mapping<dim>       &moving_mapping,
                   const Triangulation<dim> &triangulation,
                   const Quadrature<dim>    &quadrature)
{
  // Only geometric quantities are needed, so no finite element is required.
  const FE_Nothing<dim> fe;
  FEValues<dim> fe_values(moving_mapping, fe, quadrature, update_jacobians);

  bool valid = true;
  for (const auto &cell : triangulation.active_cell_iterators())
  {
    if (!cell->is_locally_owned())
      continue;
    fe_values.reinit(cell);
    const double det_min =
      1e-12 * Utilities::fixed_power<dim>(cell->diameter() /
                                          std::sqrt(static_cast<double>(dim)));
    for (const unsigned int q : fe_values.quadrature_point_indices())
    {
      const double det = fe_values.jacobian(q).determinant();
      if (!std::isfinite(det) || det <= det_min)
      {
        valid = false;
        break;
      }
    }
    if (!valid)
      break;
  }

  return Utilities::MPI::min(static_cast<unsigned int>(valid),
                             triangulation.get_mpi_communicator()) == 1;
}

/**
 * Check that the position field x(X), given by the @p position components of
 * @p evaluation_point, describes a valid mesh, that is, that det(grad_X x) is
 * positive at the points of @p quadrature on all locally owned cells of
 * @p dof_handler.
 *
 * This function does the same as mesh_is_valid(), but does so for a position
 * field that would describe a MappingFEField, such as the solution of the
 * elasticity solver.
 */
template <int dim, typename VectorType>
bool position_field_is_valid(const Mapping<dim>               &mapping,
                             const DoFHandler<dim>            &dof_handler,
                             const Quadrature<dim>            &quadrature,
                             const FEValuesExtractors::Vector &position,
                             const VectorType                 &evaluation_point)
{
  FEValues<dim>               fe_values(mapping,
                          dof_handler.get_fe(),
                          quadrature,
                          update_gradients);
  std::vector<Tensor<2, dim>> position_gradients(quadrature.size());

  bool valid = true;
  for (const auto &cell : dof_handler.active_cell_iterators())
  {
    if (!cell->is_locally_owned())
      continue;
    fe_values.reinit(cell);
    fe_values[position].get_function_gradients(evaluation_point,
                                               position_gradients);
    for (const auto &grad_x : position_gradients)
    {
      const double det = determinant(grad_x);
      if (!std::isfinite(det) || det <= 0.)
      {
        valid = false;
        break;
      }
    }
    if (!valid)
      break;
  }

  return Utilities::MPI::min(
           static_cast<unsigned int>(valid),
           dof_handler.get_triangulation().get_mpi_communicator()) == 1;
}

#endif
