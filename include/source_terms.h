#ifndef SOURCE_TERMS_H
#define SOURCE_TERMS_H

#include <deal.II/base/function.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/utilities.h>
#include <deal.II/lac/vector.h>

#include <memory>
#include <string>
#include <vector>

using namespace dealii;

namespace Parameters
{
  /**
   * This class contains all the possible source terms.
   */
  template <int dim>
  class SourceTerms
  {
  public:
    SourceTerms()
      : fluid_source(std::make_shared<Functions::ParsedFunction<dim>>(dim + 1))
      , pseudosolid_source(
          std::make_shared<Functions::ParsedFunction<dim>>(dim))
      , elasticity_source(std::make_shared<Functions::ParsedFunction<dim>>(dim))
      , cahnhilliard_source(std::make_shared<Functions::ParsedFunction<dim>>(2))
      , temperature_source(std::make_shared<Functions::ParsedFunction<dim>>(1))
    {}

    void set_time(const double new_time)
    {
      fluid_source->set_time(new_time);
      pseudosolid_source->set_time(new_time);
      // Shouldn't be required as the ElasticitySolver is steady-state
      elasticity_source->set_time(new_time);
      cahnhilliard_source->set_time(new_time);
      temperature_source->set_time(new_time);
    }

  public:
    /**
     * Source term for the Navier-Stokes momentum and mass equations.
     * Combined vector + scalar source term, thus dim + 1 components :
     * u-v-(w-)p.
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> fluid_source;

    /**
     * Source term for the pseudosolid (linear elasticity) equation.
     * Vector-valued source term, thus dim components : x-y-(z).
     *
     * This source term is called from all solvers having the pseudosolid
     * equation as an additional, coupled equation to the model, as opposed to
     * elasticity_source below, which is only called from the dedicated
     * ElasticitySolver.
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> pseudosolid_source;

    /**
     * Source term for the elasticity equation, when solved alone
     * in the dedicated solver. This source term can be used, e.g., to adapt
     * the mesh to an initial source term, before continuing with another
     * solver, which may or may not have a user-defined pseudosolid_source term
     * for the pseudosolid equation.
     *
     * This source term is thus only called from the ElasticitySolver.
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> elasticity_source;

    /**
     * Source term for the pseudosolid (linear elasticity) equation.
     * Two scalar-valued source terms, thus 2 components : phi-mu.
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> cahnhilliard_source;

    /**
     *
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> temperature_source;

    /**
     * Whether each source term above is constant in space and time, as
     * detected by is_constant_expression() from its parsed expression. Solvers
     * use this to replace constant source terms (e.g., the default zero source
     * terms) by a Functions::ConstantFunction, which is much cheaper to
     * evaluate at each quadrature point than a parsed function.
     */
    bool fluid_source_is_constant        = false;
    bool pseudosolid_source_is_constant  = false;
    bool elasticity_source_is_constant   = false;
    bool cahnhilliard_source_is_constant = false;
    bool temperature_source_is_constant  = false;

    /**
     * Return true if each component of @p expression (separated by
     * semicolons) is a number, e.g., "0; 0; 0". Expressions that are constant
     * without being written as numbers (e.g., "a" with the constant a = 2) are
     * not detected.
     */
    static bool is_constant_expression(const std::string &expression)
    {
      for (const auto &component :
           Utilities::split_string_list(expression, ';'))
      {
        if (component.empty())
          return false;
        try
        {
          std::size_t n_parsed_characters;
          std::stod(component, &n_parsed_characters);
          if (n_parsed_characters != component.size())
            return false;
        }
        catch (const std::exception &)
        {
          return false;
        }
      }
      return true;
    }


    void declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Source terms");
      {
        prm.enter_subsection("fluid");
        fluid_source->declare_parameters(prm, dim + 1);
        prm.leave_subsection();
        prm.enter_subsection("pseudosolid");
        pseudosolid_source->declare_parameters(prm, dim);
        prm.leave_subsection();
        prm.enter_subsection("cahn hilliard");
        cahnhilliard_source->declare_parameters(prm, 2);
        prm.leave_subsection();
        prm.enter_subsection("temperature");
        temperature_source->declare_parameters(prm, 1);
        prm.leave_subsection();
      }
      prm.leave_subsection();

      // Elasticity source term is in the Elasticity section
      prm.enter_subsection("Elasticity");
      {
        prm.enter_subsection("source term");
        elasticity_source->declare_parameters(prm, dim);
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    void read_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Source terms");
      {
        prm.enter_subsection("fluid");
        fluid_source->parse_parameters(prm);
        fluid_source_is_constant =
          is_constant_expression(prm.get("Function expression"));
        prm.leave_subsection();
        prm.enter_subsection("pseudosolid");
        pseudosolid_source->parse_parameters(prm);
        pseudosolid_source_is_constant =
          is_constant_expression(prm.get("Function expression"));
        prm.leave_subsection();
        prm.enter_subsection("cahn hilliard");
        cahnhilliard_source->parse_parameters(prm);
        cahnhilliard_source_is_constant =
          is_constant_expression(prm.get("Function expression"));
        prm.leave_subsection();
        prm.enter_subsection("temperature");
        temperature_source->parse_parameters(prm);
        temperature_source_is_constant =
          is_constant_expression(prm.get("Function expression"));
        prm.leave_subsection();
      }
      prm.leave_subsection();

      prm.enter_subsection("Elasticity");
      {
        prm.enter_subsection("source term");
        elasticity_source->parse_parameters(prm);
        elasticity_source_is_constant =
          is_constant_expression(prm.get("Function expression"));
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }
  };
} // namespace Parameters

/**
 * Return @p function, or if @p is_constant is true, a
 * Functions::ConstantFunction with its values, which is much cheaper to
 * evaluate at each quadrature point than a parsed function. @p is_constant is
 * one of the *_is_constant flags of Parameters::SourceTerms, or their
 * conjunction for a function gathering several source terms.
 */
template <typename FunctionType>
std::shared_ptr<Function<FunctionType::dimension>>
as_constant_function_if(const bool                           is_constant,
                        const std::shared_ptr<FunctionType> &function)
{
  constexpr int dim = FunctionType::dimension;
  if (!is_constant)
    return function;

  Vector<double> values(function->n_components);
  function->vector_value(Point<dim>(), values);
  return std::make_shared<Functions::ConstantFunction<dim>>(values);
}

/**
 * Cache of the values of a source term at the quadrature points of each
 * active cell.
 *
 * Evaluating the source terms of manufactured solutions is expensive, and on a
 * fixed mesh, every assembly within a time step (Newton iterations, line
 * search) evaluates the same values. For a given cell, get_values() returns
 * the stored values if the source term, its time and the quadrature points are
 * the same as when they were stored, and evaluates and stores them otherwise.
 * Changes of the mesh, or of the position of a moving mesh, are thus detected
 * through the quadrature points. The cache must however be sized for the
 * current mesh with reinit(), after each change of the mesh.
 *
 * Changes of the source term which do not change its time, e.g., changes of
 * the physical parameters it depends on, must be signaled by calling clear().
 *
 * The entries of a cell are only written by the thread assembling that cell,
 * so get_values() can be called concurrently on different cells. reinit() and
 * clear() must not be called during assembly.
 */
template <int dim>
class SourceTermCache
{
public:
  /**
   * The configurations in which the source terms are evaluated, each with
   * its own stored values for each cell: at the quadrature points of the
   * current configuration (moving mesh), and of the reference configuration
   * (fixed mesh, for the pseudo-solid).
   */
  enum Configuration : unsigned int
  {
    moving_mesh,
    fixed_mesh,
    n_configurations
  };

  /**
   * Size the cache for @p n_active_cells cells. Nothing is done if the size
   * does not change: the stored entries are kept, since they are checked
   * against the quadrature points anyway.
   */
  void reinit(const unsigned int n_active_cells)
  {
    if (entries.size() != n_active_cells * n_configurations)
    {
      entries.clear();
      entries.resize(n_active_cells * n_configurations);
    }
  }

  /**
   * Invalidate all stored values.
   */
  void clear()
  {
    for (auto &entry : entries)
      entry.valid = false;
  }

  /**
   * Fill @p values with the values of @p source_terms at @p points, the
   * quadrature points of the cell with index @p active_cell_index in
   * @p configuration, either from the cache or by evaluating (and storing)
   * them.
   */
  void get_values(const Function<dim>           &source_terms,
                  const unsigned int             active_cell_index,
                  const Configuration            configuration,
                  const std::vector<Point<dim>> &points,
                  std::vector<Vector<double>>   &values)
  {
    AssertIndexRange(static_cast<unsigned int>(configuration),
                     static_cast<unsigned int>(n_configurations));
    const unsigned int index =
      active_cell_index * n_configurations + configuration;

    // The cache is sized for the current mesh by the owner of the cache (see
    // NavierStokesSolver::setup_source_term_cache()), after each change of the
    // mesh. A cell outside of the cache causes a miss and an evaluation of the
    // source term: this is not a bug per se as it does not change the results,
    // but this indicates that the cache was not resized correctly somewhere, so
    // it still throws in debug.
    Assert(index < entries.size(),
           ExcMessage("The source term cache is not sized for the current "
                      "mesh: reinit() must be called after each change of "
                      "the mesh."));
    if (index >= entries.size())
    {
      source_terms.vector_value_list(points, values);
      return;
    }

    Entry &entry = entries[index];
    if (entry.valid && entry.function == &source_terms &&
        entry.time == source_terms.get_time() && entry.points == points)
    {
      values = entry.values;
      return;
    }

    source_terms.vector_value_list(points, values);
    entry.valid    = true;
    entry.function = &source_terms;
    entry.time     = source_terms.get_time();
    entry.points   = points;
    entry.values   = values;
  }

private:
  struct Entry
  {
    bool                        valid    = false;
    const Function<dim>        *function = nullptr;
    double                      time     = 0.;
    std::vector<Point<dim>>     points;
    std::vector<Vector<double>> values;
  };

  std::vector<Entry> entries;
};

#endif
