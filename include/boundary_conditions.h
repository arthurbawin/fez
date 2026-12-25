#ifndef BOUNDARY_CONDITIONS_H
#define BOUNDARY_CONDITIONS_H

#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>
#include <utilities.h>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

using namespace dealii;

/**
 * A namespace to handle the various types of boundary conditions.
 */
namespace BoundaryConditions
{
  /**
   * Fluid (velocity and pressure) boundary conditions.
   */
  enum class FluidBCType
  {
    none,

    // Strongly enforced

    // Velocity set to the functions u, v, w
    input_function,
    // Velocity set to the exact solution
    exact_solution,
    // Periodic pair
    periodic,
    // Zero velocity
    no_slip,
    // Zero normal velocity and zero tangential (pseudo-)traction: shorthand for
    // input_function with "dirichlet components = normal" and zero data
    slip,
    // Zero tangential velocity and zero normal (pseudo-)traction: shorthand for
    // input_function with "dirichlet components = tangential" and zero data
    no_tangential_flow,
    // Velocity equal to the far-field velocity (given constant functions) minus
    // the rigid-body velocity
    body_frame_far_field,
    // Impose p strongly via interpolation constraint
    dirichlet_pressure,

    // Strongly and weakly enforced

    // No tangential flow + enforce -p*n weakly
    no_tangential_flow_with_weak_pressure,

    // Weakly enforced

    // Zero velocity enforced with a Lagrange multiplier
    weak_no_slip,
    // Zero traction or do-nothing, depending on the viscous term: shorthand
    // for input_function with "dirichlet components = none" and zero data,
    // except in the body-frame solver, which adds its outflow term on it
    outflow,
    // Impose -p*n weakly via surface integral (traction)
    weak_pressure
  };

  /**
   * Pseudosolid (mesh position) boundary conditions.
   */
  enum class PseudosolidBCType
  {
    none,

    // Strongly enforced

    // Position set to the functions x, y, z
    input_function,
    // Position set to the exact solution
    exact_solution,
    // Initial position, x = X
    fixed,
    // Initial normal position, x.n = X.n
    slip,
    // Normal position set to that of the exact position
    exact_slip,
    // Position set to the initial position displaced by the fluid force,
    // through constraints on the Lagrange multiplier of the weak_no_slip fluid
    // boundary
    coupled_to_fluid
  };

  /**
   * Cahn-Hilliard (tracer and potential) boundary conditions.
   */
  enum class CahnHilliardBCType
  {
    none,

    // Strongly enforced

    // Tracer and potential set to the exact solution
    exact_solution,
    // Periodic pair
    periodic,

    // Weakly enforced

    // Zero normal flux of tracer and potential (natural)
    no_flux
  };

  /**
   * Temperature boundary conditions.
   */
  enum class HeatBCType
  {
    none,

    // Strongly enforced

    // Temperature set to the function "temperature"
    input_function,
    // Temperature set to the exact solution
    exact_solution,
    // Periodic pair
    periodic,

    // Weakly enforced

    // Zero heat flux (natural)
    no_flux,
    // -k grad(T) * n = q_n, with q_n the function "temperature"
    heat_flux
  };

  /**
   * Which component(s) of a vector field should be strongly prescribed by a
   * Dirichlet condition, when using an input_function or exact_solution.
   *
   * For the velocity, the free components get the natural boundary condition
   * from either the prescribed traction, or the traction of the exact solution.
   * The pseudosolid is fictitious, so its stress has no physical meaning, and
   * only homogeneous natural condition are set for the mesh position's free
   * components (i.e., nothing is done).
   */
  enum class DirichletComponents
  {
    // The whole vector: u = g
    all,
    // The normal component: u dot n = g dot n.
    normal,
    // The tangential components: u x n = g x n.
    tangential,
    // No component (velocity only): traction is prescribed for all components.
    none
  };

  /**
   * Return the name of the physics whose boundary condition types are the
   * values of @p BCEnumType.
   */
  template <typename BCEnumType>
  constexpr const char *get_physics_name();

  /**
   * Base class for the boundary conditions of a physics, whose types are the
   * values of @p BCEnumType.
   */
  template <typename BCEnumType>
  class BoundaryCondition
  {
  public:
    using Type = BCEnumType;

    /**
     * Virtual destructor.
     */
    virtual ~BoundaryCondition() = default;

    /**
     * Declare the parameters of this boundary condition. The base class
     * declares those common to all physics (id, name, type, periodic pairing,
     * Dirichlet components of a vector-valued physics), and the derived classes
     * add those of their physics.
     */
    virtual void declare_parameters(ParameterHandler &prm);

    /**
     * Read the parameters declared by declare_parameters().
     */
    virtual void read_parameters(ParameterHandler &prm);

    /**
     * Update the time in the underlying functions, if applicable.
     */
    virtual void set_time(const double new_time) = 0;

    // Type of boundary condition
    Type type = Type::none;

    // Name of the physics, for the parameter documentation and error messages
    static inline const std::string physics_str =
      get_physics_name<BCEnumType>();

    // Id of the associated boundary
    types::boundary_id id;

    // The Gmsh name of the boundary entity
    std::string gmsh_name;

    // For a periodic boundary: the id of the paired boundary, and the
    // coordinate direction of the translation between the two
    types::boundary_id periodic_id;
    unsigned int       periodic_direction;

    // Components set by input_function and exact_solution, for vector-valued
    // fields. Unused for scalar fields.
    DirichletComponents dirichlet_components = DirichletComponents::all;
  };

  /**
   * A boundary condition for the Navier-Stokes equations.
   */
  template <int dim>
  class FluidBC : public BoundaryCondition<FluidBCType>
  {
  public:
    FluidBC();
    virtual void declare_parameters(ParameterHandler &prm) override;
    virtual void read_parameters(ParameterHandler &prm) override;
    virtual void set_time(const double new_time) override;

    /**
     * The flow components imposed by a user function. Only used for bc of type
     * input_function and body_frame_far_field. When declaring the possible
     * entries of the parameter file, we do not know beforehand which bc will be
     * associated to a user function. For now, *all* boundary conditions have
     * functions.
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> u;
    std::shared_ptr<Functions::ParsedFunction<dim>> v;
    std::shared_ptr<Functions::ParsedFunction<dim>> w;
    std::shared_ptr<Functions::ParsedFunction<dim>> p;

    /**
     * Imposed traction on the free components of an input_function boundary.
     *
     * The traction is the natural boundary term of the momentum equation,
     * which depends on the form of the viscous term: (-p I + nu grad(u)) n in
     * Laplacian form, the traction sigma(u, p) n in divergence form.
     */
    std::shared_ptr<Functions::ParsedFunction<dim>> traction;

    // Tolerance on no slip enforcement with a Lagrange multiplier
    double weak_no_slip_tolerance;

    // Angular velocity when rotation is prescribed on boundary
    bool                                            enable_rigid_body_rotation;
    Point<dim>                                      center_of_rotation;
    std::shared_ptr<Functions::ParsedFunction<dim>> angular_velocity;
  };

  /**
   * A boundary condition for the linear elasticity equations,
   * for the mesh movement analogy.
   */
  template <int dim>
  class PseudosolidBC : public BoundaryCondition<PseudosolidBCType>
  {
  public:
    PseudosolidBC();
    virtual void declare_parameters(ParameterHandler &prm) override;
    virtual void read_parameters(ParameterHandler &prm) override;
    virtual void set_time(const double new_time) override;

    /// Prescribed mesh position (used only for input_function)
    std::shared_ptr<Functions::ParsedFunction<dim>> x;
    std::shared_ptr<Functions::ParsedFunction<dim>> y;
    std::shared_ptr<Functions::ParsedFunction<dim>> z;
  };

  /**
   * A boundary condition for the Cahn-Hilliard tracer and potential.
   * This class does not need additional declare/read_parameters() for now.
   */
  template <int dim>
  class CahnHilliardBC : public BoundaryCondition<CahnHilliardBCType>
  {
  public:
    virtual void set_time(const double new_time) override;
  };

  /**
   * A boundary condition for the heat equation.
   */
  template <int dim>
  class HeatBC : public BoundaryCondition<HeatBCType>
  {
  public:
    HeatBC();
    virtual void declare_parameters(ParameterHandler &prm) override;
    virtual void read_parameters(ParameterHandler &prm) override;
    virtual void set_time(const double new_time) override;

    // User-defined temperature function for input_function boundary
    std::shared_ptr<Functions::ParsedFunction<dim>> temperature;
  };

  /**
   * Declare a family of boundary conditions (fluid, pseudosolid, ...)
   */
  template <typename BCType>
  void declare_boundary_conditions(ParameterHandler  &prm,
                                   const unsigned int n_bc,
                                   const std::string &bc_type_name);
  /**
   * Parse a family of boundary conditions from the parameter file
   */
  template <typename BCType>
  void read_boundary_conditions(
    ParameterHandler                     &prm,
    const unsigned int                    n_bc,
    const std::string                    &bc_type_name,
    std::map<types::boundary_id, BCType> &boundary_conditions);

  /**
   * Return true if @p boundary_conditions contains at least one boundary condition
   * matching the provided @p type.
   */
  template <typename BCType>
  bool has_boundary_condition(
    const std::map<types::boundary_id, BCType> &boundary_conditions,
    const typename BCType::Type                 type);

  /**
   * Return true if @p boundary_conditions contains at least one Dirichlet
   * condition prescribing only some components of the vector-valued field, or
   * none of them ("dirichlet components" normal, tangential or none).
   */
  template <typename BCType>
  bool has_partial_dirichlet_condition(
    const std::map<types::boundary_id, BCType> &boundary_conditions);

  /**
   * Return the ids of the boundaries of @p boundary_conditions with a boundary
   * condition of the provided @p type.
   */
  template <typename BCType>
  std::set<types::boundary_id> get_boundary_ids(
    const std::map<types::boundary_id, BCType> &boundary_conditions,
    const typename BCType::Type                 type);

  /**
   * Return true if the fluid boundary condition @p bc prescribes the
   * normal velocity, strongly or weakly. The boundary conditions which do not
   * prescribe it, except periodic, set the pressure level through a natural
   * traction term or a Dirichlet pressure.
   */
  template <int dim>
  bool constrains_normal_velocity(const FluidBC<dim> &bc);

  /**
   * Return true if the fluid boundary conditions @p fluid_bc leave the pressure
   * of an incompressible flow defined up to a constant.
   *
   * A constant pressure c enters the weak form as c times the boundary integral
   * of v \cdot n. If all non-periodic boundaries prescribe the normal velocity,
   * then the normal component of the test functions v vanishes, and pressure is
   * thus defined up to a constant. Otherwise, some test function has a nonzero
   * integral of v \cdot n, and the boundary conditions set the pressure level.
   * The contributions of int v \cdot n over periodic faces cancel, so a fully
   * periodic domain leaves the pressure undetermined as well.
   */
  template <int dim>
  bool pressure_is_defined_up_to_a_constant(
    const std::map<types::boundary_id, FluidBC<dim>> &fluid_bc);

  /**
   * Return the orthogonal projection of the boundary vector @p t onto the
   * components left free by a Dirichlet condition prescribing @p components.
   * This is the part of a traction t that a partial Dirichlet condition
   * prescribes weakly, through the natural boundary term of the momentum
   * equation.
   */
  template <int dim>
  Tensor<1, dim>
  project_onto_free_components(const DirichletComponents components,
                               const Tensor<1, dim>     &n,
                               const Tensor<1, dim>     &t);

  /**
   * A pair of periodic boundaries, and their periodic direction.
   */
  struct PeriodicPair
  {
    bool operator==(const PeriodicPair &other) const;

    types::boundary_id first_id;
    types::boundary_id second_id;
    unsigned int       direction;
  };

  /**
   * Return the pairs of periodic boundaries of @p boundary_conditions, once
   * each, with the smaller id first, or an empty vector if there is none.
   */
  template <typename BCType>
  std::vector<PeriodicPair> get_periodic_boundary_pairs(
    const std::map<types::boundary_id, BCType> &boundary_conditions);
} // namespace BoundaryConditions

/**
 * A function with @p n_components, which returns for the component
 * @p field_component the value returned by the given callback @p field_fun
 * (0 for the other components).
 */
template <int dim>
class ScalarFunctionFromComponents : public Function<dim>
{
public:
  ScalarFunctionFromComponents(const unsigned int field_component,
                               const unsigned int n_components,
                               const Functions::ParsedFunction<dim> &field_fun);

  virtual double value(const Point<dim>  &p,
                       const unsigned int component = 0) const override;

  const unsigned int                    field_component;
  const Functions::ParsedFunction<dim> &field_fun;
};

/**
 * Vector-valued function described by up to 3 individual ParsedFunctions.
 * The parameter @p lower is the first vector component in the solution vector.
 *
 * This Function does no override the set_time function, instead it assumes
 * that time has been correctly updated in each underlying ParsedFunction.
 */
template <int dim>
class VectorFunctionFromComponents : public Function<dim>
{
public:
  VectorFunctionFromComponents(
    const unsigned int                    lower,
    const unsigned int                    n_components,
    const Functions::ParsedFunction<dim> &x_component,
    const Functions::ParsedFunction<dim> &y_component,
    const Functions::ParsedFunction<dim> &z_component);

  virtual double value(const Point<dim> &p,
                       unsigned int      component) const override;

  const unsigned int                    lower;
  const Functions::ParsedFunction<dim> &x_component;
  const Functions::ParsedFunction<dim> &y_component;
  const Functions::ParsedFunction<dim> &z_component;
};

/* ---------------- template and inline functions ----------------- */

namespace BoundaryConditions
{
  template <typename BCEnumType>
  constexpr const char *get_physics_name()
  {
    if constexpr (std::is_same_v<BCEnumType, FluidBCType>)
      return "fluid";
    else if constexpr (std::is_same_v<BCEnumType, PseudosolidBCType>)
      return "pseudosolid";
    else if constexpr (std::is_same_v<BCEnumType, CahnHilliardBCType>)
      return "cahn_hilliard";
    else if constexpr (std::is_same_v<BCEnumType, HeatBCType>)
      return "heat";
    else
      // Always false, but depends on BCEnumType to be portable
      static_assert(!std::is_same_v<BCEnumType, BCEnumType>,
                    "No physics name for this boundary condition type enum.");
  }

  template <typename BCType>
  inline void declare_boundary_conditions(ParameterHandler  &prm,
                                          const unsigned int n_bc,
                                          const std::string &bc_type_name)
  {
    // These boundary conditions are used to declare the generic parameters
    // (problem is that map keys are immutable after they are created, although
    // we could alternatively move or swap the map entries).
    std::vector<BCType> tmp_bc(n_bc);

    prm.enter_subsection(bc_type_name + " boundary conditions");
    {
      // The number was already parsed in a first dry run
      prm.declare_entry("number",
                        "0",
                        Patterns::Integer(),
                        "Number of " + bc_type_name + " boundary conditions");

      for (unsigned int i = 0; i < n_bc; ++i)
      {
        prm.enter_subsection("boundary " + std::to_string(i));
        {
          tmp_bc[i].declare_parameters(prm);
        }
        prm.leave_subsection();
      }
    }
    prm.leave_subsection();
  }

  template <typename BCType>
  inline void read_boundary_conditions(
    ParameterHandler                     &prm,
    const unsigned int                    n_bc,
    const std::string                    &bc_type_name,
    std::map<types::boundary_id, BCType> &boundary_conditions)
  {
    /**
     * FIXME: If the number of bc actually added in the parameter file is
     * greater than the specified number, deal.ii throws a parse error.
     * Ideally, we should be able to return an error here if the user specified
     * too few boundary conditions.
     */
    prm.enter_subsection(bc_type_name + " boundary conditions");
    {
      for (unsigned int i = 0; i < n_bc; ++i)
      {
        prm.enter_subsection("boundary " + std::to_string(i));
        {
          unsigned int id = prm.get_integer("id");
          AssertThrow(
            id != numbers::invalid_unsigned_int,
            ExcMessage(
              bc_type_name + " boundary condition " + std::to_string(i) +
              " could not be read, possibly because a boundary condition "
              "sequential number (not the id) is repeated, for instance:\n\n"
              "subsection boundary 1\n"
              "  set id   = 2\n"
              "  set name = boundary_2\n"
              "  set type = type\n"
              "  end\n"
              "subsection boundary 1 <====== 1 is repeated\n"
              "  set id   = 3\n"
              "  set name = boundary_3\n"
              "  set type = type\n"
              "end"));
          boundary_conditions[id].read_parameters(prm);
        }
        prm.leave_subsection();
      }
    }
    prm.leave_subsection();
  }

  template <typename BCType>
  inline bool has_boundary_condition(
    const std::map<types::boundary_id, BCType> &boundary_conditions,
    const typename BCType::Type                 type)
  {
    for (const auto &[id, bc] : boundary_conditions)
      if (bc.type == type)
        return true;
    return false;
  }

  template <typename BCType>
  inline bool has_partial_dirichlet_condition(
    const std::map<types::boundary_id, BCType> &boundary_conditions)
  {
    for (const auto &[id, bc] : boundary_conditions)
      if (bc.dirichlet_components != DirichletComponents::all)
        return true;
    return false;
  }

  template <typename BCType>
  inline std::set<types::boundary_id> get_boundary_ids(
    const std::map<types::boundary_id, BCType> &boundary_conditions,
    const typename BCType::Type                 type)
  {
    std::set<types::boundary_id> ids;
    for (const auto &[id, bc] : boundary_conditions)
      if (bc.type == type)
        ids.insert(id);
    return ids;
  }

  template <int dim>
  inline bool pressure_is_defined_up_to_a_constant(
    const std::map<types::boundary_id, FluidBC<dim>> &fluid_bc)
  {
    for (const auto &[id, bc] : fluid_bc)
      if (bc.type != FluidBCType::periodic && !constrains_normal_velocity(bc))
        return false;
    return true;
  }

  template <int dim>
  inline Tensor<1, dim>
  project_onto_free_components(const DirichletComponents components,
                               const Tensor<1, dim>     &n,
                               const Tensor<1, dim>     &t)
  {
    switch (components)
    {
      case DirichletComponents::all:
        return Tensor<1, dim>();
      case DirichletComponents::normal:
        // (I - n \otimes n) * t
        return t - (t * n) * n;
      case DirichletComponents::tangential:
        // (t \cdot n) * n
        return (t * n) * n;
      case DirichletComponents::none:
        return t;
    }
    DEAL_II_ASSERT_UNREACHABLE();
    return Tensor<1, dim>();
  }

  inline bool PeriodicPair::operator==(const PeriodicPair &other) const
  {
    return first_id == other.first_id && second_id == other.second_id &&
           direction == other.direction;
  }

  template <typename BCType>
  inline std::vector<PeriodicPair> get_periodic_boundary_pairs(
    const std::map<types::boundary_id, BCType> &boundary_conditions)
  {
    std::vector<PeriodicPair> pairs;
    for (const auto &[id, bc] : boundary_conditions)
      if (bc.type == BCType::Type::periodic && id < bc.periodic_id)
        pairs.push_back({id, bc.periodic_id, bc.periodic_direction});
    return pairs;
  }
} // namespace BoundaryConditions

template <int dim>
inline ScalarFunctionFromComponents<dim>::ScalarFunctionFromComponents(
  const unsigned int                    field_component,
  const unsigned int                    n_components,
  const Functions::ParsedFunction<dim> &field_fun)
  : Function<dim>(n_components)
  , field_component(field_component)
  , field_fun(field_fun)
{}

template <int dim>
inline double
ScalarFunctionFromComponents<dim>::value(const Point<dim>  &p,
                                         const unsigned int component) const
{
  if (component == field_component)
    return field_fun.value(p);
  return 0.;
}

template <int dim>
inline VectorFunctionFromComponents<dim>::VectorFunctionFromComponents(
  const unsigned int                    lower,
  const unsigned int                    n_components,
  const Functions::ParsedFunction<dim> &x_component,
  const Functions::ParsedFunction<dim> &y_component,
  const Functions::ParsedFunction<dim> &z_component)
  : Function<dim>(n_components)
  , lower(lower)
  , x_component(x_component)
  , y_component(y_component)
  , z_component(z_component)
{}

template <int dim>
inline double
VectorFunctionFromComponents<dim>::value(const Point<dim> &p,
                                         unsigned int      component) const
{
  if (component == lower + 0)
    return x_component.value(p);
  if (component == lower + 1)
    return y_component.value(p);
  if (component == lower + 2)
    return z_component.value(p);
  return 0.;
}

#endif
