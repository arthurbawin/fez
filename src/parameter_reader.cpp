
#include <parameter_reader.h>

namespace
{
  /**
   * Check that each periodic boundary of @p boundary_conditions is paired with
   * a periodic boundary which is paired with it, in the same direction.
   */
  template <int dim, typename BCType>
  void check_periodic_boundary_conditions(
    const std::map<types::boundary_id, BCType> &boundary_conditions)
  {
    for (const auto &[id, bc] : boundary_conditions)
      if (bc.type == BCType::Type::periodic)
      {
        const auto paired = boundary_conditions.find(bc.periodic_id);
        AssertThrow(
          bc.periodic_direction < dim && bc.periodic_id != id &&
            paired != boundary_conditions.end() &&
            paired->second.type == BCType::Type::periodic &&
            paired->second.periodic_id == id &&
            paired->second.periodic_direction == bc.periodic_direction,
          ExcMessage(
            "The periodic " + bc.physics_str + " boundary " +
            std::to_string(id) + " must set a \"periodic direction\" (x, y" +
            (dim == 3 ? ", z" : "") +
            ") and a \"periodic id\": the id of another periodic boundary, "
            "whose \"periodic id\" is " +
            std::to_string(id) + ", with the same direction."));
      }
  }
} // namespace

template <int dim>
void ParameterReader<dim>::check_parameters() const
{
  // Pressure nullspace
  AssertThrow(
    !(bc_data.fix_pressure_constant && bc_data.enforce_zero_mean_pressure),
    ExcMessage(
      "\n Both fixing a pressure DoF *and* enforcing zero-mean pressure "
      "may be ill-posed. Please choose one or the other."));

  bool has_strong_pressure_bc = false;
  for (const auto &[id, bc] : fluid_bc)
    if (bc.type == BoundaryConditions::FluidBCType::dirichlet_pressure)
    {
      has_strong_pressure_bc = true;
      break;
    }

  AssertThrow(
    !(has_strong_pressure_bc && bc_data.fix_pressure_constant),
    ExcMessage(
      "Incompatible pressure constraints: a Dirichlet pressure boundary "
      "condition is prescribed while 'fix pressure constant = true'. "
      "Disable 'fix pressure constant' when pressure is imposed "
      "on a boundary with a Dirichlet condition."));
  AssertThrow(
    !(has_strong_pressure_bc && bc_data.enforce_zero_mean_pressure),
    ExcMessage(
      "Incompatible pressure constraints: a Dirichlet pressure boundary "
      "condition is prescribed while 'enforce zero mean pressure = true'. "
      "Disable 'enforce zero mean pressure' when pressure is imposed "
      "on a boundary with a Dirichlet condition."));

  /**
   * Do not allow to apply both an exact pressure field and a zero-mean
   * constraint, as in general, these conditions won't agree. As an alternative,
   * we could *not* enforce the zero-mean constraint and apply only the exact
   * pressure field, but that would bypass an option, which seems ill advised.
   */
  if (mms.set_field_as_solution.count("pressure") > 0)
    AssertThrow(
      !(bc_data.enforce_zero_mean_pressure &&
        mms.set_field_as_solution.at("pressure")),
      ExcMessage(
        "\n You are trying to enforce zero mean pressure, while also setting "
        "an "
        "exact pressure field. This is not compatible in general, so this is "
        "currently disallowed."));

  // Check that all physics agree on the periodic faces (if one physics is
  // periodic, they all must be, except for the position).
  check_periodic_boundary_conditions<dim>(fluid_bc);
  check_periodic_boundary_conditions<dim>(cahn_hilliard_bc);
  check_periodic_boundary_conditions<dim>(heat_bc);
  const auto periodic_pairs = get_periodic_boundary_pairs();
  if (!periodic_pairs.empty())
  {
    const auto has_periodic_pairs = [&](const auto &boundary_conditions) {
      return boundary_conditions.empty() ||
             BoundaryConditions::get_periodic_boundary_pairs(
               boundary_conditions) == periodic_pairs;
    };
    AssertThrow(has_periodic_pairs(fluid_bc) &&
                  has_periodic_pairs(cahn_hilliard_bc) &&
                  has_periodic_pairs(heat_bc),
                ExcMessage("The fluid, Cahn-Hilliard and heat boundary "
                           "conditions must be periodic on the same pairs of "
                           "boundaries, with the same directions."));
    AssertThrow(pseudosolid_bc.empty(),
                ExcMessage("Periodic boundaries are not supported with a "
                           "moving mesh or for the elasticity solver: the "
                           "mesh position is not periodic."));
    AssertThrow(!mesh.adaptation.with_metric_based_adaptation(),
                ExcMessage(
                  "Periodic boundaries are not supported yet with metric-based "
                  "adaptation (MMG does not enforce periodicity)."));
  }

  // Initial conditions
  AssertThrow(
    !(initial_conditions.set_to_mms && !mms_param.enable),
    ExcMessage(
      "\n The initial conditions should be prescribed by the manufactured "
      "solution, but either no manufactured solution was provided or it was "
      "not enabled."));

  if (!time_integration.is_steady() && !initial_conditions.set_to_mms &&
      mms_param.enable)
  {
    throw std::runtime_error(
      "\n A manufactured solution is prescribed, but the initial conditions "
      "for "
      "this unsteady problem are "
      "not set to be prescribed by this solution. Set \"set to mms = true\" "
      "for the initial conditions.");
  }

  // Extrapolated initial guess: the extrapolation of degree k uses the k + 1
  // previous solutions of the BDF scheme
  if (!time_integration.is_steady())
    AssertThrow(time_integration.initial_guess_extrapolation_degree <
                  time_integration.get_bdf_order(),
                ExcMessage(
                  "The initial guess extrapolation degree k uses the k + 1 "
                  "previous solutions of the BDF scheme, so it can be at most "
                  "the order of the scheme minus 1 (0 with BDF1, 1 with BDF2, "
                  "2 with BDF3). "
                  "Got \"initial guess extrapolation degree = " +
                  std::to_string(
                    time_integration.initial_guess_extrapolation_degree) +
                  "\"."));

  // The exact solution is only known for manufactured solutions
  if (time_integration.get_bdf_order() > 1 &&
      time_integration.bdfstart ==
        Parameters::TimeIntegration::BDFStart::exact_solution)
    AssertThrow(mms_param.enable || debug.apply_exact_solution,
                ExcMessage(
                  "The \"exact solution\" BDF starting method requires a "
                  "manufactured solution (or \"apply exact solution\"). Use "
                  "\"bdf start method = BDF1\" or \"BDF1 extrapolated\"."));

  // SUPG/PSPG terms depend on the velocity, which would change the matrix
  // of the semi-implicit steps at each time step
  AssertThrow(!(time_integration.is_semi_implicit() &&
                stabilization.enable_supg),
              ExcMessage("Semi-implicit schemes (SBDFk) are not "
                         "implemented with SUPG/PSPG stabilization."));

  // The time step of the semi-implicit schemes is limited by a CFL condition,
  // which the truncation error estimate of the BDF scheme ignores
  AssertThrow(!(time_integration.is_semi_implicit() &&
                time_integration.adaptation.enable &&
                time_integration.adaptation.strategy ==
                  Parameters::TimeIntegration::Adaptation::AdaptationStrategy::
                    BDFTruncationError),
              ExcMessage(
                "Semi-implicit schemes (SBDFk) only support the \"cfl\" "
                "time step adaptation strategy."));

  // Postprocessing
  if (postprocessing.slices.enable)
  {
    AssertThrow(dim == 3,
                ExcMessage("Boundary slicing is only available in 3D"));
    if (postprocessing.slices.compute_forces_on_slices)
      AssertThrow(postprocessing.forces.enable,
                  ExcMessage("Forces computation must be enabled to compute "
                             "forces on slices of a given boundary"));
  }

  // FSI
  if (!fsi.enable_coupling)
  {
    for (const auto &[id, bc] : pseudosolid_bc)
      AssertThrow(
        bc.type != BoundaryConditions::PseudosolidBCType::coupled_to_fluid,
        ExcMessage(
          "\n A pseudosolid boundary condition is set to \"coupled_to_fluid\", "
          "but the fluid-structure interaction coupling was not enabled."));
  }
  // With a moving mesh, the solid is coupled through the mesh position. The
  // body-frame solver couples it without moving the mesh (no pseudosolid).
  if (fsi.enable_coupling && !pseudosolid_bc.empty())
  {
    bool at_least_one_coupled_boundary = false;
    for (const auto &[id, bc] : pseudosolid_bc)
      if (bc.type == BoundaryConditions::PseudosolidBCType::coupled_to_fluid)
      {
        at_least_one_coupled_boundary = true;
        break;
      }
    AssertThrow(at_least_one_coupled_boundary,
                ExcMessage(
                  "\n Fluid-structure interaction coupling is enabled, but no "
                  "pseudosolid "
                  "boundary condition is set to \"coupled_to_fluid\"."));
  }

  // Elasticity
  AssertThrow(
    !(elasticity.enable_source_term_on_current_mesh && mms_param.enable),
    ExcMessage(
      "The parameter file specifies that the elasticity solver should "
      "evaluate the given source term on the current mesh (not the reference "
      "mesh), but a convergence study with a manufactured solution should also "
      "be run. This is not compatible, as the source term for the "
      "elasticity equation and based on the manufactured solution is expected "
      "to be evaluated on the reference mesh."));

  // Mesh adaptation
  if (mesh.adaptation.with_metric_based_adaptation())
  {
    if (time_integration.is_steady())
      AssertThrow(time_integration.n_time_intervals == 1,
                  ExcMessage(
                    "When solving for steady-state solution, a single time "
                    "subinterval is expected."));


    // If adapting with a fixed-point loop and modifying some parameters every
    // few iterations, check that these parameters exist in the relevant
    // function objects before running any computation.
    const auto &fpu = mesh.adaptation.metric.fixed_point_updates;

    if (fpu.chns_interface_thickness.enable)
    {
      // Check for existence of interface thickness variable in tracer initial
      // condition, which will need to be updated.
      const auto &constants =
        initial_conditions.initial_chns_tracer_callback->get_constants();
      const auto &s = fpu.chns_interface_thickness.constant_name;
      if (constants.count(s) == 0)
      {
        std::ostringstream oss;
        oss << "The prescribed updates in the fixed-point mesh adaptation loop "
               "require replacing the constant \""
            << s
            << "\" in the initial condition of the CHNS tracer, but that "
               "function does not contain this constant. Instead, it contains "
               "the following constants:\n";
        for (const auto &[name, value] : constants)
          oss << "  " << name << " = " << value << '\n';
        AssertThrow(false, ExcMessage(oss.str()));
      }
    }
  }

  if (mesh.adaptation.with_metric_based_adaptation() || metrics.always_compute)
    AssertThrow(
      bc_data.n_metric_fields > 0,
      ExcMessage(
        "A Riemannian metric for mesh adaptation should be computed, but no "
        "metric field parameters were provided (set number = 0)."));
  if (mesh.adaptation.with_tree_based_adaptation())
  {
    // Only available for quads/hexes
    AssertThrow(finite_elements.use_quads,
                ExcMessage(
                  "Mesh adaptation using p4est and deal.II's routines is only "
                  "available for quad/hex finite elements. Howwver, mesh "
                  "adaptation with remeshing is available for simplices using "
                  "the \"riemannian metric\" strategy."));

    // Not available with the transient-fixed point method for now: limit to a
    // single time subinterval
    AssertThrow(time_integration.n_time_intervals == 1,
                ExcMessage(
                  "The transient fixed-point method is not implemented for "
                  "tree-based meshes. Please use a single time interval."));
  }
}

template class ParameterReader<2>;
template class ParameterReader<3>;
