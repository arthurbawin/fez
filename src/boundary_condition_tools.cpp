
#include <boundary_condition_tools.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/utilities.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_tools_geometry.h>
#include <deal_ii_overrides/vector_tools_constraints.h>

#include <algorithm>
#include <limits>
#include <set>

namespace BoundaryConditions
{
  namespace
  {
    // Wrapper around a Function that evaluates the wrapped function and records
    // the maximum L1 norm of the evaluated values.
    template <int dim>
    class FunctionWithMagnitude : public Function<dim>
    {
    public:
      FunctionWithMagnitude(const Function<dim> &function)
        : Function<dim>(function.n_components)
        , function(function)
      {}

      void vector_value(const Point<dim> &point,
                        Vector<double>   &values) const override
      {
        function.vector_value(point, values);
        magnitude = std::max(magnitude, values.l1_norm());
      }

      double get_magnitude() const { return magnitude; }

    private:
      const Function<dim> &function;
      mutable double       magnitude = 0.;
    };

    /**
     * Adds the flux constraints stored in @p boundary_constraints to
     * @p flux_constraints, an existing set of constraints. This set may already
     * store flux constraints involving the same vector components, in which
     * case the new constraints are inserted into the existing ones, resolving
     * chains of constraints if needed.
     *
     * By default, the behavior of deal.II's
     * VectorTools::compute_*_normal_flux_constraints is as follows:
     * - when providing the full list of boundaries with flux BC, the normal
     * vectors at corners are averaged if these corners lie on different cells
     * (they are not if the corner lies in a single cell).
     * - when providing individual boundaries one at a time, already constrained
     * vector components ("pivots") are skipped, and the subsequent flux
     * constraints are silently ignored.
     *
     * None of these are satisfactory when enforcing e.g. two zero flux
     * conditions on touching boundaries, which should yield a fully constrained
     * vector at the corner, which motivates the use of this function.
     *
     * Each deal.II affine constraint is written as
     *
     *     x_i = b + sum_j a_j x_j.
     *
     * Before combining boundary conditions, rewrite it as
     *
     *     x_i - sum_j a_j x_j = b.
     *
     * If one of these DoFs is already constrained by a previously processed
     * boundary, substitute its existing affine relation into the new equation.
     * This eliminates previously constrained pivots and leaves an equation
     * involving the remaining DoFs. If no independent equation remains, check
     * that the right-hand side is compatible with the existing constraints.
     */
    void add_independent_flux_constraints(
      AffineConstraints<double> &boundary_constraints,
      AffineConstraints<double> &flux_constraints,
      const double               prescribed_value_scale = 0.)
    {
      boundary_constraints.close();

      constexpr double epsilon = std::numeric_limits<double>::epsilon();
      // As in deal.II, break near-ties consistently between MPI ranks.
      // Compare relative to the largest remaining coefficient below.
      constexpr double pivot_tolerance = 1e-10;

      std::vector<std::pair<types::global_dof_index, double>> coefficients,
        pending;
      for (const auto &line : boundary_constraints.get_lines())
      {
        coefficients.clear();
        pending.clear();
        pending.emplace_back(line.index, 1.);
        for (const auto &[index, weight] : line.entries)
          pending.emplace_back(index, -weight);
        double       rhs               = line.inhomogeneity;
        double       rhs_scale         = std::abs(rhs);
        double       coefficient_scale = 0.;
        unsigned int n_operations      = 1;
        while (!pending.empty())
        {
          // Not a structured binding: index is captured by a lambda below.
          const types::global_dof_index index  = pending.back().first;
          const double                  weight = pending.back().second;
          pending.pop_back();
          coefficient_scale += std::abs(weight);
          if (flux_constraints.is_constrained(index))
          {
            const double shift =
              weight * flux_constraints.get_inhomogeneity(index);
            rhs -= shift;
            rhs_scale += std::abs(shift);
            n_operations += 2;
            for (const auto &[other, coefficient] :
                 *flux_constraints.get_constraint_entries(index))
            {
              pending.emplace_back(other, weight * coefficient);
              ++n_operations;
            }
          }
          else
          {
            const auto existing = std::find_if(coefficients.begin(),
                                               coefficients.end(),
                                               [index](const auto &entry) {
                                                 return entry.first == index;
                                               });
            if (existing == coefficients.end())
              coefficients.emplace_back(index, weight);
            else
            {
              existing->second += weight;
              ++n_operations;
            }
          }
        }
        // Estimate cancellation roundoff from the number of operations and
        // the sizes of their terms. For prescribed positions, also account
        // for cancellation in deal.II's projection onto the normal.
        // A redundant equation must have a compatible right-hand side.
        const double roundoff =
          n_operations * epsilon / (1. - n_operations * epsilon);
        double largest_coefficient = 0.;
        for (const auto &[index, coefficient] : coefficients)
          largest_coefficient =
            std::max(largest_coefficient, std::abs(coefficient));
        if (largest_coefficient <= roundoff * coefficient_scale)
        {
          AssertThrow(
            std::abs(rhs) <= roundoff * (rhs_scale + coefficient_scale *
                                                       prescribed_value_scale),
            ExcMessage(
              "Incompatible flux conditions at a boundary intersection."));
          continue;
        }
        // Scaling the comparison keeps a small but independent equation from
        // selecting a much smaller pivot just because both coefficients are
        // tiny.
        std::sort(coefficients.begin(), coefficients.end());
        auto pivot =
          std::find_if(coefficients.begin(),
                       coefficients.end(),
                       [largest_coefficient](const auto &entry) {
                         return std::abs(entry.second) / largest_coefficient >=
                                1. - pivot_tolerance;
                       });
        // Preserve deal.II's original pivot when it is still a largest entry.
        // Elimination can make a previously good pivot arbitrarily small.
        const auto original = std::find_if(coefficients.begin(),
                                           coefficients.end(),
                                           [&line](const auto &entry) {
                                             return entry.first == line.index;
                                           });
        if (original != coefficients.end() &&
            std::abs(original->second) / largest_coefficient >=
              1. - pivot_tolerance)
          pivot = original;
        flux_constraints.add_line(pivot->first);
        flux_constraints.set_inhomogeneity(pivot->first, rhs / pivot->second);
        for (const auto &[index, coefficient] : coefficients)
          if (index != pivot->first &&
              std::abs(coefficient / pivot->second) > epsilon)
            flux_constraints.add_entry(pivot->first,
                                       index,
                                       -coefficient / pivot->second);
      }
    }
  } // namespace

  template <int dim>
  void
  apply_periodic_boundary_conditions(const DoFHandler<dim> &dof_handler,
                                     const std::vector<PeriodicPair> &pairs,
                                     AffineConstraints<double> &constraints)
  {
    for (const auto &pair : pairs)
      DoFTools::make_periodicity_constraints(dof_handler,
                                             pair.first_id,
                                             pair.second_id,
                                             pair.direction,
                                             constraints);
  }

  template <int dim>
  IndexSet
  extract_periodic_boundary_dofs(const DoFHandler<dim> &dof_handler,
                                 const ComponentMask   &component_mask,
                                 const std::vector<PeriodicPair> &pairs)
  {
    std::set<types::boundary_id> periodic_ids;
    for (const auto &pair : pairs)
      periodic_ids.insert({pair.first_id, pair.second_id});
    if (periodic_ids.empty())
      // Return an empty IndexSet, passing an empty periodic_ids below would
      // extract *all* boundary dofs
      return IndexSet(dof_handler.n_dofs());
    return DoFTools::extract_boundary_dofs(dof_handler,
                                           component_mask,
                                           periodic_ids);
  }

  template <int dim>
  void apply_velocity_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     u_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>>
                              &fluid_bc,
    const Function<dim>       &exact_solution,
    const Function<dim>       &exact_velocity,
    AffineConstraints<double> &constraints)
  {
    const FEValuesExtractors::Vector velocity(u_lower);
    const ComponentMask              velocity_mask =
      dof_handler.get_fe().component_mask(velocity);

    // Prescribed flux data, storing its scale as for the mesh position flux
    const Functions::ZeroFunction<dim> zero_velocity(dim);
    FunctionWithMagnitude<dim>         mms_velocity(exact_velocity);

    std::set<types::boundary_id> no_flux_boundaries;
    std::set<types::boundary_id> no_tangential_flow_boundaries;
    std::map<types::boundary_id, const Function<dim> *>
      velocity_normal_flux_functions;
    std::map<types::boundary_id, const Function<dim> *>
      velocity_tangential_flux_functions;

    for (const auto &[id, bc] : fluid_bc)
      switch (bc.type)
      {
        case FluidBCType::no_slip:
          VectorTools::interpolate_boundary_values(mapping,
                                                   dof_handler,
                                                   bc.id,
                                                   Functions::ZeroFunction<dim>(
                                                     n_components),
                                                   constraints,
                                                   velocity_mask);
          break;
        case FluidBCType::input_function:
          if (homogeneous)
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              bc.id,
              Functions::ZeroFunction<dim>(n_components),
              constraints,
              velocity_mask);
          else
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              bc.id,
              VectorFunctionFromComponents<dim>(
                u_lower, n_components, *bc.u, *bc.v, *bc.w),
              constraints,
              velocity_mask);
          break;
        case FluidBCType::exact_solution:
          if (homogeneous)
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              bc.id,
              Functions::ZeroFunction<dim>(n_components),
              constraints,
              velocity_mask);
          else
            VectorTools::interpolate_boundary_values(mapping,
                                                     dof_handler,
                                                     bc.id,
                                                     exact_solution,
                                                     constraints,
                                                     velocity_mask);
          break;
        case FluidBCType::slip:
          no_flux_boundaries.insert(bc.id);
          break;
        case FluidBCType::no_tangential_flow:
        case FluidBCType::no_tangential_flow_with_weak_pressure:
          no_tangential_flow_boundaries.insert(bc.id);
          break;
        case FluidBCType::exact_normal_tangential:
        {
          // Enforce both the normal and tangential flux to be well-posed
          const Function<dim> *fun =
            homogeneous ? static_cast<const Function<dim> *>(&zero_velocity) :
                          &mms_velocity;
          velocity_normal_flux_functions[bc.id]     = fun;
          velocity_tangential_flux_functions[bc.id] = fun;
          break;
        }
        // The following boundary conditions are treated elsewhere:
        case FluidBCType::periodic:
          // Added by apply_periodic_boundary_conditions()
        case FluidBCType::dirichlet_pressure:
          // Added by apply_pressure_boundary_conditions()
        case FluidBCType::weak_no_slip:
          // Handled by the Lagrange multiplier assembler
        case FluidBCType::body_frame_far_field:
          // Handled by the solver
        case FluidBCType::outflow:
          // Weak imposition (nothing to do)
        case FluidBCType::weak_pressure:
          // Weak imposition
        case FluidBCType::exact_neumann:
          // Weak imposition
          break;
        case FluidBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }

    // Add no velocity flux constraints.
    // Do this one boundary at a time, and substitute new constraints into
    // existing ones to prevent skipping already constrained dofs and guarantee
    // compatible flux constraints at corners.
    AffineConstraints<double> flux_constraints, boundary_constraints;
    flux_constraints.reinit(constraints.get_locally_owned_indices(),
                            constraints.get_local_lines());
    for (const auto boundary_id : no_flux_boundaries)
    {
      boundary_constraints.reinit(constraints.get_locally_owned_indices(),
                                  constraints.get_local_lines());
      VectorTools::compute_no_normal_flux_constraints(
        dof_handler,
        u_lower,
        {boundary_id},
        boundary_constraints,
        mapping,
        /*use_manifold_for_normal=*/false);
      add_independent_flux_constraints(boundary_constraints, flux_constraints);
    }

    // Add normal velocity constraints
    for (const auto boundary_id : no_tangential_flow_boundaries)
    {
      boundary_constraints.reinit(constraints.get_locally_owned_indices(),
                                  constraints.get_local_lines());
      VectorTools::compute_normal_flux_constraints(
        dof_handler,
        u_lower,
        {boundary_id},
        boundary_constraints,
        mapping,
        /*use_manifold_for_normal=*/false);
      add_independent_flux_constraints(boundary_constraints, flux_constraints);
    }

    // Use the same tolerance scale on all ranks so they agree on whether shared
    // boundary constraints are compatible.
    const auto prescribed_velocity_scale = [&]() {
      return Utilities::MPI::max(mms_velocity.get_magnitude(),
                                 dof_handler.get_mpi_communicator());
    };

    // Add prescribed normal flux constraints
    for (const auto &[id, fun] : velocity_normal_flux_functions)
    {
      boundary_constraints.reinit(constraints.get_locally_owned_indices(),
                                  constraints.get_local_lines());
      VectorTools::compute_nonzero_normal_flux_constraints(
        dof_handler,
        u_lower,
        {id},
        {{id, fun}},
        boundary_constraints,
        mapping,
        /*use_manifold_for_normal=*/false);
      add_independent_flux_constraints(boundary_constraints,
                                       flux_constraints,
                                       prescribed_velocity_scale());
    }

    // Add prescribed tangential flux constraints
    for (const auto &[id, fun] : velocity_tangential_flux_functions)
    {
      boundary_constraints.reinit(constraints.get_locally_owned_indices(),
                                  constraints.get_local_lines());
      DealIIOverrides::VectorTools::compute_nonzero_tangential_flux_constraints(
        dof_handler,
        u_lower,
        {id},
        {{id, fun}},
        boundary_constraints,
        mapping,
        /*use_manifold_for_normal=*/false);
      add_independent_flux_constraints(boundary_constraints,
                                       flux_constraints,
                                       prescribed_velocity_scale());
    }

    // Keep the existing precedence of strong Dirichlet constraints.
    if (flux_constraints.n_constraints() > 0)
      constraints.merge(flux_constraints,
                        AffineConstraints<double>::left_object_wins);
  }

  template <int dim>
  void apply_pressure_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     p_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>>
                              &fluid_bc,
    const Function<dim>       &exact_solution,
    AffineConstraints<double> &constraints)
  {
    (void)exact_solution;

    const FEValuesExtractors::Scalar pressure(p_lower);
    const ComponentMask              pressure_mask =
      dof_handler.get_fe().component_mask(pressure);

    for (const auto &[boundary_id, bc] : fluid_bc)
    {
      (void)boundary_id;

      switch (bc.type)
      {
        case FluidBCType::dirichlet_pressure:
          if (homogeneous)
          {
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              bc.id,
              Functions::ZeroFunction<dim>(n_components),
              constraints,
              pressure_mask);
          }
          else
          {
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              bc.id,
              ScalarFunctionFromComponents<dim>(p_lower, n_components, *bc.p),
              constraints,
              pressure_mask);
          }
          break;
        // The following boundary conditions are either treated elsewhere,
        // or determine the pressure level through velocity conditions:
        case FluidBCType::input_function:
        case FluidBCType::exact_solution:
        case FluidBCType::periodic:
        case FluidBCType::no_slip:
        case FluidBCType::slip:
        case FluidBCType::no_tangential_flow:
        case FluidBCType::body_frame_far_field:
        case FluidBCType::exact_normal_tangential:
        case FluidBCType::no_tangential_flow_with_weak_pressure:
        case FluidBCType::weak_no_slip:
        case FluidBCType::outflow:
        case FluidBCType::weak_pressure:
        case FluidBCType::exact_neumann:
          break;
        case FluidBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }
    }
  }

  template <int dim>
  void apply_mesh_position_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     x_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<dim>>
                              &pseudosolid_bc,
    const Function<dim>       &exact_solution,
    const Function<dim>       &exact_mesh_position,
    AffineConstraints<double> &constraints)
  {
    const FEValuesExtractors::Vector position(x_lower);
    const ComponentMask              position_mask =
      dof_handler.get_fe().component_mask(position);

    Functions::ZeroFunction<dim> zero_fun(n_components);
    FixedMeshPosition<dim>       fixed_mesh(x_lower, n_components);
    FixedMeshPosition<dim>       fixed_mesh_for_flux(0, dim);
    const Function<dim>         *fun_ptr;

    // Function objects used when enforcing a prescribed position flux (i.e.,
    // movement is only allowed to slide along the boundary). These functions
    // store the position scale, to check compatibility of nearly cancelling
    // normal constraints. See also the translated-wall case in the
    // boundary_flux_constraints.cc test.
    FunctionWithMagnitude<dim> fixed_position(fixed_mesh_for_flux);
    FunctionWithMagnitude<dim> mms_position(exact_mesh_position);

    std::map<types::boundary_id, const Function<dim> *> position_flux_functions;
    std::map<types::boundary_id, const Function<dim> *>
      mms_position_flux_functions;
    for (const auto &[id, bc] : pseudosolid_bc)
      switch (bc.type)
      {
        case PseudosolidBCType::fixed:
          if (homogeneous)
            fun_ptr = &zero_fun;
          else
            fun_ptr = &fixed_mesh;
          VectorTools::interpolate_boundary_values(
            mapping, dof_handler, bc.id, *fun_ptr, constraints, position_mask);
          break;
        case PseudosolidBCType::input_function:
          if (homogeneous)
            VectorTools::interpolate_boundary_values(mapping,
                                                     dof_handler,
                                                     bc.id,
                                                     zero_fun,
                                                     constraints,
                                                     position_mask);
          else
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              bc.id,
              VectorFunctionFromComponents<dim>(
                x_lower, n_components, *bc.x, *bc.y, *bc.z),
              constraints,
              position_mask);
          break;
        case PseudosolidBCType::exact_solution:
          fun_ptr = homogeneous ? &zero_fun : &exact_solution;
          VectorTools::interpolate_boundary_values(
            mapping, dof_handler, bc.id, *fun_ptr, constraints, position_mask);
          break;
        case PseudosolidBCType::slip:
          position_flux_functions[bc.id] = &fixed_position;
          break;
        case PseudosolidBCType::exact_slip:
          mms_position_flux_functions[bc.id] = &mms_position;
          break;
        case PseudosolidBCType::coupled_to_fluid:
          // Handled through Lagrange multiplier
          break;
        case PseudosolidBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }

    AffineConstraints<double> flux_constraints, boundary_constraints;
    flux_constraints.reinit(constraints.get_locally_owned_indices(),
                            constraints.get_local_lines());

    // As for velocity, apply each wall separately to preserve corner
    // conditions.
    const auto add_position_flux_constraints =
      [&](
        const std::map<types::boundary_id, const Function<dim> *> &functions) {
        for (const auto &[boundary_id, function] : functions)
        {
          boundary_constraints.reinit(constraints.get_locally_owned_indices(),
                                      constraints.get_local_lines());
          VectorTools::compute_nonzero_normal_flux_constraints(
            dof_handler,
            x_lower,
            {boundary_id},
            {{boundary_id, function}},
            boundary_constraints,
            mapping,
            /*use_manifold_for_normal=*/false);
          // Use the same tolerance scale on all ranks so they agree on
          // whether shared boundary constraints are compatible.
          const double local_scale = std::max(fixed_position.get_magnitude(),
                                              mms_position.get_magnitude());
          const double prescribed_value_scale =
            Utilities::MPI::max(local_scale,
                                dof_handler.get_mpi_communicator());
          add_independent_flux_constraints(boundary_constraints,
                                           flux_constraints,
                                           prescribed_value_scale);
        }
      };

    // Add position nonzero flux constraints (tangential movement)
    add_position_flux_constraints(position_flux_functions);

    // Add position nonzero flux constraints from manufactured solution
    // (tangential movement)
    add_position_flux_constraints(mms_position_flux_functions);

    if (flux_constraints.n_constraints() > 0)
      constraints.merge(flux_constraints,
                        AffineConstraints<double>::left_object_wins);
  }

  template <int dim>
  void apply_temperature_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     t_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::HeatBC<dim>>
                              &heat_bc,
    const Function<dim>       &exact_solution,
    AffineConstraints<double> &constraints)
  {
    const FEValuesExtractors::Scalar temperature(t_lower);
    const ComponentMask              temperature_mask =
      dof_handler.get_fe().component_mask(temperature);
    const Functions::ZeroFunction<dim> zero_fun(n_components);
    const Function<dim>               &exact_fun =
      homogeneous ? static_cast<const Function<dim> &>(zero_fun) :
                                  exact_solution;

    for (const auto &[id, bc] : heat_bc)
      switch (bc.type)
      {
        case HeatBCType::input_function:
          if (homogeneous)
            VectorTools::interpolate_boundary_values(mapping,
                                                     dof_handler,
                                                     id,
                                                     zero_fun,
                                                     constraints,
                                                     temperature_mask);
          else
            VectorTools::interpolate_boundary_values(
              mapping,
              dof_handler,
              id,
              ScalarFunctionFromComponents<dim>(t_lower,
                                                n_components,
                                                *bc.temperature),
              constraints,
              temperature_mask);
          break;
        case HeatBCType::exact_solution:
          VectorTools::interpolate_boundary_values(
            mapping, dof_handler, id, exact_fun, constraints, temperature_mask);
          break;
        case HeatBCType::periodic:
          // Added in apply_periodic_boundary_conditions()
        case HeatBCType::no_flux:
          // Weak imposition (nothing to do)
        case HeatBCType::heat_flux:
          // Weak imposition
          break;
        case HeatBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }
  }

  template <int dim>
  void apply_cahn_hilliard_boundary_conditions(
    const bool             homogeneous,
    const unsigned int     phi_lower,
    const unsigned int     mu_lower,
    const unsigned int     n_components,
    const DoFHandler<dim> &dof_handler,
    const Mapping<dim>    &mapping,
    const std::map<types::boundary_id, BoundaryConditions::CahnHilliardBC<dim>>
                              &cahn_hilliard_bc,
    const Function<dim>       &exact_solution,
    AffineConstraints<double> &constraints)
  {
    const FEValuesExtractors::Scalar tracer(phi_lower);
    const FEValuesExtractors::Scalar potential(mu_lower);
    const ComponentMask              tracer_mask =
      dof_handler.get_fe().component_mask(tracer);
    const ComponentMask potential_mask =
      dof_handler.get_fe().component_mask(potential);
    const Functions::ZeroFunction<dim> zero_fun(n_components);
    const Function<dim>               &exact_fun =
      homogeneous ? static_cast<const Function<dim> &>(zero_fun) :
                                  exact_solution;

    for (const auto &[id, bc] : cahn_hilliard_bc)
      switch (bc.type)
      {
        case CahnHilliardBCType::exact_solution:
          VectorTools::interpolate_boundary_values(
            mapping, dof_handler, id, exact_fun, constraints, tracer_mask);
          VectorTools::interpolate_boundary_values(
            mapping, dof_handler, id, exact_fun, constraints, potential_mask);
          break;
        case CahnHilliardBCType::periodic:
          // Added by apply_periodic_boundary_conditions()
        case CahnHilliardBCType::no_flux:
          // Weak imposition (nothing to do)
          break;
        case CahnHilliardBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }
  }

  template <int dim>
  void
  constrain_pressure_point(const DoFHandler<dim> &dof_handler,
                           const IndexSet        &locally_relevant_dofs,
                           const Mapping<dim>    &mapping,
                           const Function<dim>   &exact_solution,
                           const unsigned int     p_lower,
                           const std::vector<PeriodicPair> &periodic_pairs,
                           const bool                       set_to_zero,
                           AffineConstraints<double>       &constraints,
                           types::global_dof_index &constrained_pressure_dof,
                           Point<dim>       &constrained_pressure_support_point,
                           const Point<dim> &reference_point)
  {
    // Determine the pressure dof the first time
    if (constrained_pressure_dof == numbers::invalid_dof_index)
    {
      const FEValuesExtractors::Scalar pressure(p_lower);
      const ComponentMask              pressure_mask =
        dof_handler.get_fe().component_mask(pressure);

      IndexSet pressure_dofs =
        DoFTools::extract_dofs(dof_handler, pressure_mask);
      const IndexSet periodic_pressure_dofs =
        extract_periodic_boundary_dofs(dof_handler,
                                       pressure_mask,
                                       periodic_pairs);

      // Get support points for locally relevant DoFs
      std::map<types::global_dof_index, Point<dim>> support_points =
        DoFTools::map_dofs_to_support_points(mapping, dof_handler);

      double local_min_dist             = std::numeric_limits<double>::max();
      types::global_dof_index local_dof = numbers::invalid_dof_index;

      for (auto idx : pressure_dofs)
      {
        if (!locally_relevant_dofs.is_element(idx))
          continue;

        // A dof on a periodic boundary may be constrained to its counterpart
        if (periodic_pressure_dofs.is_element(idx))
          continue;

        const double dist = support_points[idx].distance(reference_point);
        if (dist < local_min_dist)
        {
          local_min_dist = dist;
          local_dof      = idx;
        }
      }

      // Prepare for MPI_MINLOC reduction
      struct MinLoc
      {
        double                  dist;
        types::global_dof_index dof;
      } local_pair{local_min_dist, local_dof}, global_pair;

      // MPI reduction to find the global closest DoF
      MPI_Allreduce(&local_pair,
                    &global_pair,
                    1,
                    MPI_DOUBLE_INT,
                    MPI_MINLOC,
                    dof_handler.get_mpi_communicator());

      constrained_pressure_dof = global_pair.dof;

      // Set support point for MMS evaluation
      if (locally_relevant_dofs.is_element(constrained_pressure_dof))
      {
        constrained_pressure_support_point =
          support_points[constrained_pressure_dof];
      }
    }

    // Constrain that DoF if owned or ghosted
    if (locally_relevant_dofs.is_element(constrained_pressure_dof))
    {
      if (constraints.can_store_line(constrained_pressure_dof) &&
          !constraints.is_constrained(constrained_pressure_dof))
      {
        constraints.add_line(constrained_pressure_dof);
        if (set_to_zero)
          constraints.constrain_dof_to_zero(constrained_pressure_dof);
        else
        {
          const double pAnalytic =
            exact_solution.value(constrained_pressure_support_point, p_lower);
          constraints.set_inhomogeneity(constrained_pressure_dof, pAnalytic);
        }
      }
    }
  }

  template <int dim>
  void create_zero_mean_pressure_constraints_data(
    const Triangulation<dim>        &tria,
    const DoFHandler<dim>           &dof_handler,
    IndexSet                        &locally_relevant_dofs,
    std::vector<unsigned char>      &dofs_to_component,
    const Mapping<dim>              &mapping,
    const Quadrature<dim>           &quadrature,
    const unsigned int               p_lower,
    const std::vector<PeriodicPair> &periodic_pairs,
    types::global_dof_index         &constrained_pressure_dof,
    std::vector<std::pair<types::global_dof_index, double>> &constraint_weights)
  {
    const FEValuesExtractors::Scalar pressure(p_lower);
    const ComponentMask              pressure_mask =
      dof_handler.get_fe().component_mask(pressure);

    /**
     * One pressure dof will be coupled with all other pressure dofs,
     * which are not in the list of locally relevant dofs. Add them.
     */
    IndexSet local_pressure_dofs =
      DoFTools::extract_dofs(dof_handler, pressure_mask);

    // const unsigned int n_local_pressure_dofs =
    // local_pressure_dofs.n_elements();

    // Gather all lists to all processes
    std::vector<std::vector<types::global_dof_index>> gathered_dofs =
      Utilities::MPI::all_gather(dof_handler.get_mpi_communicator(),
                                 local_pressure_dofs.get_index_vector());

    std::vector<types::global_dof_index> gathered_dofs_flattened;
    for (const auto &vec : gathered_dofs)
      gathered_dofs_flattened.insert(gathered_dofs_flattened.end(),
                                     vec.begin(),
                                     vec.end());

    std::sort(gathered_dofs_flattened.begin(), gathered_dofs_flattened.end());

    // Add the pressure DoFs to the list of locally relevant dofs
    // FIXME: do this only if the proc has the constrained pressure dof has
    // owned or relevant?
    locally_relevant_dofs.add_indices(gathered_dofs_flattened.begin(),
                                      gathered_dofs_flattened.end());
    locally_relevant_dofs.compress();

    // (Re-)create the dofs_to_component map and specify that
    // the added non-local dofs are pressure dofs
    fill_dofs_to_component(dof_handler,
                           locally_relevant_dofs,
                           dofs_to_component);
    AssertDimension(dofs_to_component.size(),
                    locally_relevant_dofs.n_elements());
    for (const auto dof : gathered_dofs_flattened)
      dofs_to_component[locally_relevant_dofs.index_within_set(dof)] = p_lower;

    //
    // Compute integral of p over partition
    //
    std::map<types::global_dof_index, double> coeffs;

    const auto   &fe = dof_handler.get_fe();
    FEValues<dim> fe_values(mapping,
                            fe,
                            quadrature,
                            update_values | update_JxW_values);

    const unsigned int                   n_dofs_per_cell = fe.n_dofs_per_cell();
    std::vector<types::global_dof_index> local_dofs(n_dofs_per_cell);
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        cell->get_dof_indices(local_dofs);

        for (unsigned int q = 0; q < quadrature.size(); ++q)
        {
          const double JxW = fe_values.JxW(q);

          for (unsigned int i_dof = 0; i_dof < n_dofs_per_cell; ++i_dof)
          {
            const unsigned int comp = fe.system_to_component_index(i_dof).first;

            // Here we need to account for ghost DoF (not only owned), which
            // contribute to the integral on this element
            if (!locally_relevant_dofs.is_element(local_dofs[i_dof]))
              continue;

            if (comp == p_lower)
            {
              const types::global_dof_index pressure_dof = local_dofs[i_dof];
              const double phi_i = fe_values.shape_value(i_dof, q);
              coeffs[pressure_dof] += phi_i * JxW;
            }
          }
        }
      }
    }

    //
    // Gather the constraint weights
    //
    {
      std::vector<std::pair<types::global_dof_index, double>> coeffs_vec(
        coeffs.begin(), coeffs.end());
      std::vector<std::vector<std::pair<unsigned int, double>>> gathered =
        Utilities::MPI::all_gather(dof_handler.get_mpi_communicator(),
                                   coeffs_vec);

      // Sum contributions to same DoF from different processes
      coeffs.clear();
      for (const auto &vec : gathered)
        for (const auto &[p_dof, partial_weight] : vec)
          coeffs[p_dof] += partial_weight;
    }

    // Sanity check : sum of coefficients should be measure of domain
    const double vol = GridTools::volume(tria, mapping);
    double       sum = 0.;
    for (const auto &[p_dof, val] : coeffs)
      sum += val;
    AssertThrow(
      (std::abs(sum - vol) / std::abs(vol)) < 1e-5,
      ExcMessage(
        "Sum of the constraints weights to enforce zero-mean pressure should "
        "be equal to the domain's volume, but it's not: sum of weights = " +
        std::to_string(sum) + " and domain volume = " + std::to_string(vol)));

    // The pressure dofs on the periodic boundaries, gathered from all processes
    std::set<types::global_dof_index> periodic_pressure_dofs;
    for (const auto &dofs : Utilities::MPI::all_gather(
           dof_handler.get_mpi_communicator(),
           extract_periodic_boundary_dofs(dof_handler,
                                          pressure_mask,
                                          periodic_pairs)
             .get_index_vector()))
      periodic_pressure_dofs.insert(dofs.begin(), dofs.end());

    // First global pressure dof which is not on a periodic boundary will be
    // constrained, on the procs for which it is owned or ghosted
    std::vector<std::pair<types::global_dof_index, double>> coeffs_vec(
      coeffs.begin(), coeffs.end());
    const auto constrained = std::find_if(
      coeffs_vec.begin(), coeffs_vec.end(), [&](const auto &dof_and_weight) {
        return periodic_pressure_dofs.count(dof_and_weight.first) == 0;
      });
    AssertThrow(constrained != coeffs_vec.end(),
                ExcMessage("All the pressure dofs are on periodic boundaries: "
                           "the zero-mean pressure constraint cannot be "
                           "enforced."));
    constrained_pressure_dof = constrained->first;
    const double a_0         = constrained->second;

    coeffs_vec.erase(constrained);

    for (auto &[p_dof, val] : coeffs_vec)
      val /= -a_0;

    constraint_weights = coeffs_vec;
  }

  void add_zero_mean_pressure_constraints(
    AffineConstraints<double>     &constraints,
    const IndexSet                &locally_relevant_dofs,
    const types::global_dof_index &constrained_pressure_dof,
    const std::vector<std::pair<types::global_dof_index, double>>
      &constraint_weights)
  {
    if (locally_relevant_dofs.is_element(constrained_pressure_dof))
    {
      constraints.add_line(constrained_pressure_dof);
      constraints.add_entries(constrained_pressure_dof, constraint_weights);
    }
  }

} // namespace BoundaryConditions

// Explicit instantiations
#include "boundary_condition_tools.inst"
