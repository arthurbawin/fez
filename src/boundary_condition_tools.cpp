
#include <boundary_condition_tools.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/utilities.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_tools_geometry.h>
#include <deal.II/hp/fe_values.h>
#include <deal_ii_overrides/vector_tools_constraints.h>

#include <algorithm>
#include <deque>
#include <limits>
#include <set>
#include <utility>
#include <vector>

namespace BoundaryConditions
{
  namespace
  {
    // Wrapper around a Function that evaluates the wrapped function and records
    // in @p magnitude, which may be shared by several wrappers, the maximum L1
    // norm of the evaluated values.
    template <int dim>
    class FunctionWithMagnitude : public Function<dim>
    {
    public:
      FunctionWithMagnitude(const Function<dim> &function, double &magnitude)
        : Function<dim>(function.n_components)
        , function(function)
        , magnitude(magnitude)
      {}

      void vector_value(const Point<dim> &point,
                        Vector<double>   &values) const override
      {
        function.vector_value(point, values);
        magnitude = std::max(magnitude, values.l1_norm());
      }

    private:
      const Function<dim> &function;
      double              &magnitude;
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

    /**
     * A class to accumulate the normal (u dot n = g dot n) and tangential flux
     * (u x n = g x n) constraints of a vector field u, then apply them one at a
     * time, in boundary id order and using add_independent_flux_constraints().
     * If @p homogeneous is true, g is the zero function.
     */
    template <int dim>
    class BoundaryFluxConstraints
    {
    public:
      // Constructor
      BoundaryFluxConstraints(const bool homogeneous)
        : homogeneous(homogeneous)
        , zero(dim)
      {}

      // Not copyable or assignable
      BoundaryFluxConstraints(const BoundaryFluxConstraints &) = delete;
      BoundaryFluxConstraints &
      operator=(const BoundaryFluxConstraints &) = delete;

      /**
       * Prescribe the @p components (normal or tangential) of the data @p g,
       * with dim components, on the boundary @p boundary_id. @p g must outlive
       * apply().
       */
      void add(const types::boundary_id  boundary_id,
               const Function<dim>      &g,
               const DirichletComponents components)
      {
        Assert(components == DirichletComponents::normal ||
                 components == DirichletComponents::tangential,
               ExcInternalError());
        AssertDimension(g.n_components, dim);
        boundaries[{boundary_id,
                    components == DirichletComponents::tangential}] =
          homogeneous ? static_cast<const Function<dim> *>(&zero) :
                        &data.emplace_back(g, magnitude);
      }

      /**
       * Same, with data g = (x, y, z).
       */
      void add(const types::boundary_id              boundary_id,
               const Functions::ParsedFunction<dim> &x,
               const Functions::ParsedFunction<dim> &y,
               const Functions::ParsedFunction<dim> &z,
               const DirichletComponents             components)
      {
        add(boundary_id,
            component_data.emplace_back(0, dim, x, y, z),
            components);
      }

      /**
       * Merge the flux constraints of the vector field starting at
       * @p first_vector_component into @p constraints. Existing
       * constraints (e.g., from Dirichlet conditions) keep precedence
       * (left_object_wins).
       */
      void apply(const DoFHandler<dim>     &dof_handler,
                 const Mapping<dim>        &mapping,
                 const unsigned int         first_vector_component,
                 AffineConstraints<double> &constraints)
      {
        AffineConstraints<double> flux_constraints, boundary_constraints;
        flux_constraints.reinit(constraints.get_locally_owned_indices(),
                                constraints.get_local_lines());
        for (const auto &[key, function] : boundaries)
        {
          const auto [boundary_id, is_tangential] = key;
          boundary_constraints.reinit(constraints.get_locally_owned_indices(),
                                      constraints.get_local_lines());
          const auto compute_flux_constraints =
            is_tangential ?
              &DealIIOverrides::VectorTools::
                compute_nonzero_tangential_flux_constraints<dim> :
              &VectorTools::compute_nonzero_normal_flux_constraints<dim, dim>;
          compute_flux_constraints(dof_handler,
                                   first_vector_component,
                                   {boundary_id},
                                   {{boundary_id, function}},
                                   boundary_constraints,
                                   mapping,
                                   /*use_manifold_for_normal=*/false);
          add_independent_flux_constraints(
            boundary_constraints,
            flux_constraints,
            Utilities::MPI::max(magnitude, dof_handler.get_mpi_communicator()));
        }

        if (flux_constraints.n_constraints() > 0)
          constraints.merge(flux_constraints,
                            AffineConstraints<double>::left_object_wins);
      }

    private:
      const bool                         homogeneous;
      const Functions::ZeroFunction<dim> zero;

      // Largest magnitude of the data evaluated so far, on this rank
      double magnitude = 0.;

      // The data built from components, and the wrappers recording the
      // magnitude of the data. Deques keep the addresses of their elements.
      std::deque<VectorFunctionFromComponents<dim>> component_data;
      std::deque<FunctionWithMagnitude<dim>>        data;

      // The data of each boundary, normal (false) or tangential (true)
      std::map<std::pair<types::boundary_id, bool>, const Function<dim> *>
        boundaries;
    };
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

    const Functions::ZeroFunction<dim> zero_fun(n_components);
    const Functions::ZeroFunction<dim> zero_velocity(dim);

    BoundaryFluxConstraints<dim> flux_constraints(homogeneous);

    for (const auto &[id, bc] : fluid_bc)
    {
      const VectorFunctionFromComponents<dim> input_velocity(
        u_lower, n_components, *bc.u, *bc.v, *bc.w);
      const Function<dim> *dirichlet_fun = nullptr;

      switch (bc.type)
      {
        case FluidBCType::no_slip:
          dirichlet_fun = &zero_fun;
          break;
        case FluidBCType::input_function:
          switch (bc.dirichlet_components)
          {
            case DirichletComponents::all:
              dirichlet_fun = &input_velocity;
              break;
            case DirichletComponents::normal:
            case DirichletComponents::tangential:
              flux_constraints.add(
                bc.id, *bc.u, *bc.v, *bc.w, bc.dirichlet_components);
              break;
            case DirichletComponents::none:
              // Traction only, assembled weakly
              break;
          }
          break;
        case FluidBCType::exact_solution:
          switch (bc.dirichlet_components)
          {
            case DirichletComponents::all:
              dirichlet_fun = &exact_solution;
              break;
            case DirichletComponents::normal:
            case DirichletComponents::tangential:
              flux_constraints.add(bc.id,
                                   exact_velocity,
                                   bc.dirichlet_components);
              break;
            case DirichletComponents::none:
              // Traction only, assembled weakly
              break;
          }
          break;
        case FluidBCType::slip:
          flux_constraints.add(bc.id,
                               zero_velocity,
                               DirichletComponents::normal);
          break;
        case FluidBCType::no_tangential_flow:
        case FluidBCType::no_tangential_flow_with_weak_pressure:
          flux_constraints.add(bc.id,
                               zero_velocity,
                               DirichletComponents::tangential);
          break;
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
          break;
        case FluidBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }

      // Apply Dirichlet constraints
      if (dirichlet_fun)
        VectorTools::interpolate_boundary_values(mapping,
                                                 dof_handler,
                                                 bc.id,
                                                 homogeneous ? zero_fun :
                                                               *dirichlet_fun,
                                                 constraints,
                                                 velocity_mask);
    }

    // Then apply flux constraints (Dirichlet take precedence)
    flux_constraints.apply(dof_handler, mapping, u_lower, constraints);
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
        case FluidBCType::no_tangential_flow_with_weak_pressure:
        case FluidBCType::weak_no_slip:
        case FluidBCType::outflow:
        case FluidBCType::weak_pressure:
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

    BoundaryFluxConstraints<dim> flux_constraints(homogeneous);

    for (const auto &[id, bc] : pseudosolid_bc)
    {
      const VectorFunctionFromComponents<dim> input_position(
        x_lower, n_components, *bc.x, *bc.y, *bc.z);
      const Function<dim> *dirichlet_fun = nullptr;

      switch (bc.type)
      {
        case PseudosolidBCType::fixed:
          dirichlet_fun = &fixed_mesh;
          break;
        case PseudosolidBCType::input_function:
          switch (bc.dirichlet_components)
          {
            case DirichletComponents::all:
              dirichlet_fun = &input_position;
              break;
            case DirichletComponents::normal:
            case DirichletComponents::tangential:
              flux_constraints.add(
                bc.id, *bc.x, *bc.y, *bc.z, bc.dirichlet_components);
              break;
            case DirichletComponents::none:
              // Rejected when reading the parameters
              DEAL_II_ASSERT_UNREACHABLE();
          }
          break;
        case PseudosolidBCType::exact_solution:
          switch (bc.dirichlet_components)
          {
            case DirichletComponents::all:
              dirichlet_fun = &exact_solution;
              break;
            case DirichletComponents::normal:
            case DirichletComponents::tangential:
              flux_constraints.add(bc.id,
                                   exact_mesh_position,
                                   bc.dirichlet_components);
              break;
            case DirichletComponents::none:
              // Rejected when reading the parameters
              DEAL_II_ASSERT_UNREACHABLE();
          }
          break;
        case PseudosolidBCType::slip:
          flux_constraints.add(bc.id,
                               fixed_mesh_for_flux,
                               DirichletComponents::normal);
          break;
        case PseudosolidBCType::exact_slip:
          flux_constraints.add(bc.id,
                               exact_mesh_position,
                               DirichletComponents::normal);
          break;
        case PseudosolidBCType::coupled_to_fluid:
          // Handled through Lagrange multiplier
          break;
        case PseudosolidBCType::none:
          DEAL_II_ASSERT_UNREACHABLE();
      }

      // Apply Dirichlet constraints
      if (dirichlet_fun)
        VectorTools::interpolate_boundary_values(mapping,
                                                 dof_handler,
                                                 bc.id,
                                                 homogeneous ? zero_fun :
                                                               *dirichlet_fun,
                                                 constraints,
                                                 position_mask);
    }

    // Then apply flux constraints (Dirichlet take precedence)
    flux_constraints.apply(dof_handler, mapping, x_lower, constraints);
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
  std::pair<double, double> compute_flux_imbalance(
    const DoFHandler<dim>                            &dof_handler,
    const hp::MappingCollection<dim>                 &mapping_collection,
    const hp::QCollection<dim>                       &quadrature_collection,
    const hp::QCollection<dim - 1>                   &face_quadrature_collection,
    const unsigned int                                u_lower,
    const unsigned int                                p_lower,
    const std::map<types::boundary_id, FluidBC<dim>> &fluid_bc,
    const AffineConstraints<double>                  &constraints,
    const Function<dim>                              &source)
  {
    hp::FEValues<dim>     hp_fe_values(mapping_collection,
                                   dof_handler.get_fe_collection(),
                                   quadrature_collection,
                                   update_quadrature_points |
                                     update_JxW_values);
    hp::FEFaceValues<dim> hp_fe_face_values(mapping_collection,
                                            dof_handler.get_fe_collection(),
                                            face_quadrature_collection,
                                            update_values |
                                              update_normal_vectors |
                                              update_JxW_values);
    const FEValuesExtractors::Vector velocity(u_lower);

    std::vector<types::global_dof_index> dof_indices;
    std::vector<double>                  dof_values;
    std::vector<Tensor<1, dim>>          g;
    Vector<double>                       source_values(source.n_components);
    Tensor<1, 2>                         balance; // Imbalance and scale
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        hp_fe_values.reinit(cell);
        const auto &fe_values = hp_fe_values.get_present_fe_values();
        for (const auto q : fe_values.quadrature_point_indices())
        {
          source.vector_value(fe_values.quadrature_point(q), source_values);
          balance[0] -= source_values[p_lower] * fe_values.JxW(q);
          balance[1] += std::abs(source_values[p_lower]) * fe_values.JxW(q);
        }

        if (!cell->at_boundary())
          continue;

        dof_indices.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(dof_indices);
        dof_values.resize(dof_indices.size());
        
        // Get g's dof values by distributing into a zero vector:
        // each dof takes its inhomogeneity if constrained, and zero otherwise.
        for (unsigned int i = 0; i < dof_indices.size(); ++i)
          dof_values[i] = constraints.get_inhomogeneity(dof_indices[i]);

        for (const auto i_face : cell->face_indices())
          if (cell->face(i_face)->at_boundary() &&
              fluid_bc.at(cell->face(i_face)->boundary_id()).type !=
                FluidBCType::periodic)
          {
            hp_fe_face_values.reinit(cell, i_face);
            const auto &fe_face_values =
              hp_fe_face_values.get_present_fe_values();
            g.resize(fe_face_values.n_quadrature_points);
            fe_face_values[velocity]
              .get_function_values_from_local_dof_values(dof_values, g);
            for (const auto q : fe_face_values.quadrature_point_indices())
            {
              balance[0] += g[q] * fe_face_values.normal_vector(q) *
                            fe_face_values.JxW(q);
              balance[1] += g[q].norm() * fe_face_values.JxW(q);
            }
          }
      }

    balance = Utilities::MPI::sum(balance, dof_handler.get_mpi_communicator());
    return {balance[0], balance[1]};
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
