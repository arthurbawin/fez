
#include <boundary_conditions.h>
#include <utilities.h>

#include <stdexcept>

namespace BoundaryConditions
{
  void BoundaryCondition::declare_parameters(ParameterHandler &prm)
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
  }

  void BoundaryCondition::read_parameters(ParameterHandler &prm)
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
  }

  template <int dim>
  void FluidBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);
    prm.declare_entry(
      "type",
      "none",
      Patterns::Selection(
        "none|input_function|outflow|no_slip|weak_no_slip|slip|"
        "body_frame_far_field|weak_pressure|dirichlet_pressure|"
        "velocity_mms|velocity_flux_mms|pressure_mms|open_mms|"
        "no_tangential_flow|no_tangential_flow_with_weak_pressure|periodic"),
      "Type of fluid boundary condition");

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
    physics_type                  = PhysicsType::fluid;
    physics_str                   = "fluid";
    const std::string parsed_type = prm.get("type");
    if (parsed_type == "input_function")
      type = Type::input_function;
    else if (parsed_type == "outflow")
      type = Type::outflow;
    else if (parsed_type == "no_tangential_flow")
      type = Type::no_tangential_flow;
    else if (parsed_type == "no_slip")
      type = Type::no_slip;
    else if (parsed_type == "weak_no_slip")
      type = Type::weak_no_slip;
    else if (parsed_type == "slip")
      type = Type::slip;
    else if (parsed_type == "body_frame_far_field")
      type = Type::body_frame_far_field;
    else if (parsed_type == "velocity_mms")
      type = Type::velocity_mms;
    else if (parsed_type == "velocity_flux_mms")
      type = Type::velocity_flux_mms;
    else if (parsed_type == "pressure_mms")
      type = Type::pressure_mms;
    else if (parsed_type == "open_mms")
      type = Type::open_mms;
    else if (parsed_type == "weak_pressure")
      type = Type::weak_pressure;
    else if (parsed_type == "dirichlet_pressure")
      type = Type::dirichlet_pressure;
    else if (parsed_type == "no_tangential_flow_with_weak_pressure")
      type = Type::no_tangential_flow_with_weak_pressure;
    else if (parsed_type == "periodic")
      type = Type::periodic;
    else if (parsed_type == "none")
      throw std::runtime_error(
        "Fluid boundary condition for boundary " + std::to_string(this->id) +
        " is set to \"none\".\n"
        "Either you specified this type by mistake, or the number of \n"
        "prescribed fluid boundary conditions is smaller than "
        "the specified \"number\" field.");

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
  void PseudosolidBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);
    prm.declare_entry("type",
                      "none",
                      Patterns::Selection(
                        "none|fixed|coupled_to_fluid|no_flux|input_function|"
                        "position_mms|position_flux_mms"),
                      "Type of pseudosolid boundary condition");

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
    physics_type = PhysicsType::pseudosolid;
    physics_str  = "pseudosolid";

    const std::string parsed_type = prm.get("type");
    if (parsed_type == "fixed")
      type = Type::fixed;
    else if (parsed_type == "coupled_to_fluid")
      type = Type::coupled_to_fluid;
    else if (parsed_type == "no_flux")
      type = Type::no_flux;
    else if (parsed_type == "input_function")
      type = Type::input_function;
    else if (parsed_type == "position_mms")
      type = Type::position_mms;
    else if (parsed_type == "position_flux_mms")
      type = Type::position_flux_mms;
    else if (parsed_type == "none")
      throw std::runtime_error(
        "Pseudosolid boundary condition for boundary " +
        std::to_string(this->id) +
        " is set to \"none\".\n"
        "Either you specified this type by mistake, or the number of \n"
        "prescribed pseudosolid boundary conditions is smaller than "
        "the specified \"number\" field.");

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
  void CahnHilliardBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);
    prm.declare_entry("type",
                      "none",
                      Patterns::Selection(
                        "none|no_flux|dirichlet_mms|periodic"),
                      "Type of Cahn-Hilliard boundary condition");
  }

  template <int dim>
  void CahnHilliardBC<dim>::read_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::read_parameters(prm);
    physics_type                  = PhysicsType::cahn_hilliard;
    physics_str                   = "cahn_hilliard";
    const std::string parsed_type = prm.get("type");
    if (parsed_type == "no_flux")
      type = Type::no_flux;
    if (parsed_type == "dirichlet_mms")
      type = Type::dirichlet_mms;
    if (parsed_type == "periodic")
      type = Type::periodic;
    if (parsed_type == "none")
      throw std::runtime_error(
        "Cahn-Hilliard boundary condition for boundary " +
        std::to_string(this->id) +
        " is set to \"none\".\n"
        "Either you specified this type by mistake, or the number of \n"
        "prescribed Cahn-Hilliard boundary conditions is smaller than "
        "the specified \"number\" field.");
  }

  template <int dim>
  void HeatBC<dim>::declare_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::declare_parameters(prm);
    prm.declare_entry("type",
                      "none",
                      Patterns::Selection(
                        "none|input_function|dirichlet_mms|no_flux|heat_flux|"
                        "periodic"),
                      "Type of temperature boundary condition");
    prm.enter_subsection("temperature");
    temperature->declare_parameters(prm);
    prm.leave_subsection();
  }

  template <int dim>
  void HeatBC<dim>::read_parameters(ParameterHandler &prm)
  {
    BoundaryCondition::read_parameters(prm);
    physics_type                  = PhysicsType::heat;
    physics_str                   = "heat";
    const std::string parsed_type = prm.get("type");
    if (parsed_type == "input_function")
      type = Type::input_function;
    if (parsed_type == "dirichlet_mms")
      type = Type::dirichlet_mms;
    if (parsed_type == "no_flux")
      type = Type::no_flux;
    if (parsed_type == "heat_flux")
      type = Type::heat_flux;
    if (parsed_type == "periodic")
      type = Type::periodic;
    if (parsed_type == "none")
      throw std::runtime_error(
        "Temperature boundary condition for boundary " +
        std::to_string(this->id) +
        " is set to \"none\".\n"
        "Either you specified this type by mistake, or the number of \n"
        "prescribed temperature boundary conditions is smaller than "
        "the specified \"number\" field.");
    prm.enter_subsection("temperature");
    temperature->parse_parameters(prm);
    prm.leave_subsection();
  }

  // Explicit instantiation
  template class FluidBC<2>;
  template class FluidBC<3>;
  template class PseudosolidBC<2>;
  template class PseudosolidBC<3>;
  template class CahnHilliardBC<2>;
  template class CahnHilliardBC<3>;
  template class HeatBC<2>;
  template class HeatBC<3>;
} // namespace BoundaryConditions
