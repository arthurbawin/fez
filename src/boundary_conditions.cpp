
#include <boundary_conditions.h>
#include <utilities.h>

#include <algorithm>
#include <stdexcept>

namespace BoundaryConditions
{
  namespace
  {
    // Name-to-type map. Several names can refer to the same BCType, to allow
    // for aliases.
    template <typename BCEnumType>
    using TypeNames = std::vector<std::pair<std::string, BCEnumType>>;

    /**
     * Return the table of type names of the physics of @p BCEnumType.
     */
    template <typename BCEnumType>
    TypeNames<BCEnumType> get_bc_type_names()
    {
      if constexpr (std::is_same_v<BCEnumType, FluidBCType>)
        return {{"input_function", FluidBCType::input_function},
                {"exact_solution", FluidBCType::exact_solution},
                {"periodic", FluidBCType::periodic},
                {"no_slip", FluidBCType::no_slip},
                {"slip", FluidBCType::slip},
                {"no_tangential_flow", FluidBCType::no_tangential_flow},
                {"body_frame_far_field", FluidBCType::body_frame_far_field},
                {"dirichlet_pressure", FluidBCType::dirichlet_pressure},
                {"no_tangential_flow_with_weak_pressure",
                 FluidBCType::no_tangential_flow_with_weak_pressure},
                {"weak_no_slip", FluidBCType::weak_no_slip},
                {"outflow", FluidBCType::outflow},
                {"weak_pressure", FluidBCType::weak_pressure},
                // Former names
                {"velocity_mms", FluidBCType::exact_solution}};
      else if constexpr (std::is_same_v<BCEnumType, PseudosolidBCType>)
        return {{"input_function", PseudosolidBCType::input_function},
                {"exact_solution", PseudosolidBCType::exact_solution},
                {"fixed", PseudosolidBCType::fixed},
                {"slip", PseudosolidBCType::slip},
                {"exact_slip", PseudosolidBCType::exact_slip},
                {"coupled_to_fluid", PseudosolidBCType::coupled_to_fluid},
                // Former names
                {"position_mms", PseudosolidBCType::exact_solution},
                {"position_flux_mms", PseudosolidBCType::exact_slip},
                {"no_flux", PseudosolidBCType::slip}};
      else if constexpr (std::is_same_v<BCEnumType, CahnHilliardBCType>)
        return {{"exact_solution", CahnHilliardBCType::exact_solution},
                {"periodic", CahnHilliardBCType::periodic},
                {"no_flux", CahnHilliardBCType::no_flux},
                // Former names
                {"dirichlet_mms", CahnHilliardBCType::exact_solution}};
      else if constexpr (std::is_same_v<BCEnumType, HeatBCType>)
        return {{"input_function", HeatBCType::input_function},
                {"exact_solution", HeatBCType::exact_solution},
                {"periodic", HeatBCType::periodic},
                {"no_flux", HeatBCType::no_flux},
                {"heat_flux", HeatBCType::heat_flux},
                // Former names
                {"dirichlet_mms", HeatBCType::exact_solution}};
      else
        // Always false, but depends on BCEnumType to be portable
        static_assert(!std::is_same_v<BCEnumType, BCEnumType>,
                      "No type names for this boundary condition type enum.");
    }

    /**
     * Return true if the physics of @p BCEnumType has a vector-valued unknown,
     * whose Dirichlet conditions can prescribe only some components.
     */
    template <typename BCEnumType>
    constexpr bool is_vector_valued()
    {
      return std::is_same_v<BCEnumType, FluidBCType> ||
             std::is_same_v<BCEnumType, PseudosolidBCType>;
    }
  } // namespace

  template <int dim>
  bool constrains_normal_velocity(const FluidBC<dim> &bc)
  {
    switch (bc.type)
    {
      case FluidBCType::input_function:
      case FluidBCType::exact_solution:
        return bc.dirichlet_components == DirichletComponents::all ||
               bc.dirichlet_components == DirichletComponents::normal;
      case FluidBCType::no_slip:
      case FluidBCType::slip:
      case FluidBCType::body_frame_far_field:
      case FluidBCType::weak_no_slip:
        return true;
      case FluidBCType::periodic:
      case FluidBCType::no_tangential_flow:
      case FluidBCType::dirichlet_pressure:
      case FluidBCType::no_tangential_flow_with_weak_pressure:
      case FluidBCType::outflow:
      case FluidBCType::weak_pressure:
        return false;
      case FluidBCType::none:
        break;
    }
    DEAL_II_ASSERT_UNREACHABLE();
    return false;
  }

  template <typename BCEnumType>
  void BoundaryCondition<BCEnumType>::declare_parameters(ParameterHandler &prm)
  {
    prm.declare_entry(
      "id",
      "-1",
      Patterns::Integer(),
      "Gmsh tag of the physical entity associated to this boundary");
    prm.declare_entry(
      "name",
      "",
      Patterns::Anything(),
      "Name of the Gmsh physical entity associated to this boundary");
    prm.declare_entry("periodic id",
                      "-1",
                      Patterns::Integer(),
                      "If periodic, id of the paired periodic boundary.");
    prm.declare_entry(
      "periodic direction",
      "none",
      Patterns::Selection("none|x|y|z"),
      "If periodic, coordinate direction of the translation which "
      "maps it onto the paired boundary");

    std::string names = "none";
    for (const auto &[name, value] : get_bc_type_names<BCEnumType>())
      names += "|" + name;
    prm.declare_entry("type",
                      "none",
                      Patterns::Selection(names),
                      "Type of " + physics_str + " boundary condition");

    if constexpr (is_vector_valued<BCEnumType>())
      prm.declare_entry(
        "dirichlet components",
        "all",
        Patterns::Selection("all|normal|tangential|none"),
        "Components of the vector prescribed strongly by an input_function or "
        "exact_solution boundary condition (none: velocity only).");
  }

  template <typename BCEnumType>
  void BoundaryCondition<BCEnumType>::read_parameters(ParameterHandler &prm)
  {
    id        = prm.get_integer("id");
    gmsh_name = prm.get("name");
    periodic_id =
      static_cast<types::boundary_id>(prm.get_integer("periodic id"));
    const std::string direction = prm.get("periodic direction");
    periodic_direction          = (direction == "x") ? 0 :
                                  (direction == "y") ? 1 :
                                  (direction == "z") ? 2 :
                                                       numbers::invalid_unsigned_int;

    const std::string parsed_type = prm.get("type");
    if (parsed_type == "none")
      throw std::runtime_error(
        "The " + physics_str + " boundary condition for boundary " +
        std::to_string(id) +
        " is set to \"none\".\n"
        "Either you specified this type by mistake, or the number of \n"
        "prescribed " +
        physics_str +
        " boundary conditions is smaller than "
        "the specified \"number\" field.");
    const TypeNames<BCEnumType> type_names = get_bc_type_names<BCEnumType>();
    const auto                  type_name  = std::find_if(type_names.begin(),
                                        type_names.end(),
                                        [&](const auto &entry) {
                                          return entry.first == parsed_type;
                                        });
    // The Selection pattern of the "type" entry only accepts the names above
    Assert(type_name != type_names.end(), ExcInternalError());
    type = type_name->second;

    if constexpr (is_vector_valued<BCEnumType>())
    {
      const std::string components = prm.get("dirichlet components");
      AssertThrow(components == "all" || type == Type::input_function ||
                    type == Type::exact_solution,
                  ExcMessage("The " + physics_str +
                             " boundary condition for boundary " +
                             std::to_string(id) +
                             " sets \"dirichlet components = " + components +
                             "\", which is only supported for the "
                             "input_function and exact_solution types."));
      // Without any strong component, the mesh position would be free on
      // this boundary
      AssertThrow(
        (components != "none" || std::is_same_v<BCEnumType, FluidBCType>),
        ExcMessage("The " + physics_str + " boundary condition for boundary " +
                   std::to_string(id) +
                   " sets \"dirichlet components = none\", which is "
                   "only supported for the fluid velocity."));
      dirichlet_components =
        (components == "normal")     ? DirichletComponents::normal :
        (components == "tangential") ? DirichletComponents::tangential :
        (components == "none")       ? DirichletComponents::none :
                                       DirichletComponents::all;
    }
  }

  template <int dim>
  FluidBC<dim>::FluidBC()
  {
    u        = std::make_shared<Functions::ParsedFunction<dim>>();
    v        = std::make_shared<Functions::ParsedFunction<dim>>();
    w        = std::make_shared<Functions::ParsedFunction<dim>>();
    p        = std::make_shared<Functions::ParsedFunction<dim>>();
    traction = std::make_shared<Functions::ParsedFunction<dim>>(dim);
    angular_velocity =
      std::make_shared<Functions::ParsedFunction<dim>>((dim == 2) ? 1 : dim);
  }

  template <int dim>
  void FluidBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);

    // Imposed functions, if any
    prm.enter_subsection("u");
    u->declare_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("v");
    v->declare_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("w");
    w->declare_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("p");
    p->declare_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("traction");
    traction->declare_parameters(prm, dim);
    prm.leave_subsection();

    prm.declare_entry(
      "weak no slip tolerance",
      "1e-12",
      Patterns::Double(),
      "Throw an error if the velocity constraint on a no-slip boundary "
      "enforced with a Lagrange multiplier exceeds this tolerance");

    prm.enter_subsection("rigid body rotation");
    {
      prm.declare_entry("enable",
                        "false",
                        Patterns::Bool(),
                        "Enable/disable rigid-body rotation on this boundary");
      const std::string default_point = (dim == 2) ? "0, 0" : "0, 0, 0";
      prm.declare_entry("center of rotation",
                        default_point,
                        Patterns::List(Patterns::Double(), dim, dim, ","),
                        "Center of rotation");
      prm.enter_subsection("angular velocity");
      angular_velocity->declare_parameters(prm, (dim == 2) ? 1 : dim);
      prm.leave_subsection();
    }
    prm.leave_subsection();
  }

  template <int dim>
  void FluidBC<dim>::read_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::read_parameters(prm);

    prm.enter_subsection("u");
    u->parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("v");
    v->parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("w");
    w->parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("p");
    p->parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("traction");
    traction->parse_parameters(prm);
    const bool has_traction_data =
      Utilities::split_string_list(prm.get("Function expression"), ';') !=
      std::vector<std::string>(dim, "0");
    prm.leave_subsection();

    // Only provide traction if there are free components
    AssertThrow(!has_traction_data ||
                  (type == FluidBCType::input_function &&
                   dirichlet_components != DirichletComponents::all),
                ExcMessage("The fluid boundary condition for boundary " +
                           std::to_string(id) +
                           " sets a nonzero traction, which is only used by "
                           "the input_function type with \"dirichlet "
                           "components\" normal, tangential or none."));

    weak_no_slip_tolerance = prm.get_double("weak no slip tolerance");

    prm.enter_subsection("rigid body rotation");
    {
      enable_rigid_body_rotation = prm.get_bool("enable");
      center_of_rotation =
        parse_rank_1_tensor<dim>(prm.get("center of rotation"));
      prm.enter_subsection("angular velocity");
      angular_velocity->parse_parameters(prm);
      prm.leave_subsection();
    }
    prm.leave_subsection();
  }

  template <int dim>
  void FluidBC<dim>::set_time(const double new_time)
  {
    u->set_time(new_time);
    v->set_time(new_time);
    w->set_time(new_time);
    p->set_time(new_time);
    traction->set_time(new_time);
    angular_velocity->set_time(new_time);
  }

  template <int dim>
  PseudosolidBC<dim>::PseudosolidBC()
  {
    x = std::make_shared<Functions::ParsedFunction<dim>>();
    y = std::make_shared<Functions::ParsedFunction<dim>>();
    z = std::make_shared<Functions::ParsedFunction<dim>>();
  }

  template <int dim>
  void PseudosolidBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);

    // Input component functions, same pattern as FluidBC u/v/w
    prm.enter_subsection("x");
    x->declare_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("y");
    y->declare_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("z");
    z->declare_parameters(prm);
    prm.leave_subsection();
  }

  template <int dim>
  void PseudosolidBC<dim>::read_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::read_parameters(prm);

    prm.enter_subsection("x");
    x->parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("y");
    y->parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("z");
    z->parse_parameters(prm);
    prm.leave_subsection();
  }

  template <int dim>
  void PseudosolidBC<dim>::set_time(const double new_time)
  {
    x->set_time(new_time);
    y->set_time(new_time);
    z->set_time(new_time);
  }

  template <int dim>
  void CahnHilliardBC<dim>::set_time(const double)
  {}

  template <int dim>
  HeatBC<dim>::HeatBC()
    : temperature(std::make_shared<Functions::ParsedFunction<dim>>())
  {}

  template <int dim>
  void HeatBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);
    prm.enter_subsection("temperature");
    temperature->declare_parameters(prm);
    prm.leave_subsection();
  }

  template <int dim>
  void HeatBC<dim>::read_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::read_parameters(prm);
    prm.enter_subsection("temperature");
    temperature->parse_parameters(prm);
    prm.leave_subsection();
  }

  template <int dim>
  void HeatBC<dim>::set_time(const double new_time)
  {
    temperature->set_time(new_time);
  }

  // Explicit instantiations
  template class BoundaryCondition<FluidBCType>;
  template class BoundaryCondition<PseudosolidBCType>;
  template class BoundaryCondition<CahnHilliardBCType>;
  template class BoundaryCondition<HeatBCType>;
  template class FluidBC<2>;
  template class FluidBC<3>;
  template class PseudosolidBC<2>;
  template class PseudosolidBC<3>;
  template class CahnHilliardBC<2>;
  template class CahnHilliardBC<3>;
  template class HeatBC<2>;
  template class HeatBC<3>;
  template bool constrains_normal_velocity(const FluidBC<2> &);
  template bool constrains_normal_velocity(const FluidBC<3> &);
} // namespace BoundaryConditions
